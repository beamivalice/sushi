//! Build-time Metal source generator for Sushi Cooler's precompiled kernels (`sushi.metallib`).
//! Invoked by `build.zig:addSushiMetallib`: writes one `.metal` file per requested `(unit_name, out_path)`
//! pair, derived directly from `src/tensor/metallib_spec.zig` (ops/chains) and `src/metallib_catalog.zig`
//! (shared, Trellis, and enabled arch custom kernels).
//!
//! Usage: gen-metallib <unit_name> <out_path> [<unit_name> <out_path> ...]

const std = @import("std");
const spec = @import("tensor/metallib_spec.zig");
const catalog = @import("metallib_catalog.zig");

const Dtype = spec.Dtype;
const OpsUnit = spec.OpsUnit;
const ElemVariant = spec.ElemVariant;
const FoldedCase = spec.FoldedCase;
const OpKernel = spec.OpKernel;

const OpsBuffers = struct {
    a: std.mem.Allocator,
    ops: [std.enums.values(OpsUnit).len]std.ArrayList(u8),
    built: bool = false,

    fn init(a: std.mem.Allocator) !OpsBuffers {
        var self: OpsBuffers = .{ .a = a, .ops = undefined };
        for (&self.ops) |*buf| {
            buf.* = .empty;
            try buf.appendSlice(a, spec.ops_metal_helpers);
        }
        return self;
    }

    fn deinit(self: *OpsBuffers) void {
        for (&self.ops) |*buf| buf.deinit(self.a);
    }

    fn opsBuf(self: *OpsBuffers, unit: OpsUnit) *std.ArrayList(u8) {
        return &self.ops[@backingInt(unit)];
    }

    fn ensureBuilt(self: *OpsBuffers) !void {
        if (self.built) return;
        try spec.visitOps(self, emitOpKernel);
        self.built = true;
    }
};

fn appendSubst(out: *std.ArrayList(u8), a: std.mem.Allocator, text: []const u8, in_types: []const Dtype, out_type: Dtype) !void {
    var at: usize = 0;
    while (at < text.len) {
        if (text[at] == '$' and at + 1 < text.len) {
            const c = text[at + 1];
            const name: ?[]const u8 = if (c == 'O')
                out_type.metalType()
            else if (c >= '0' and c <= '9' and c - '0' < in_types.len)
                in_types[c - '0'].metalType()
            else
                null;
            if (name) |n| {
                try out.appendSlice(a, n);
                at += 2;
                continue;
            }
        }
        try out.append(a, text[at]);
        at += 1;
    }
}

fn vecOkDtype(d: Dtype) bool {
    return d != .bool_ and spec.ByteWidth.of(d) != .w8;
}

fn emitElemSignature(
    out: *std.ArrayList(u8),
    a: std.mem.Allocator,
    fn_name: []const u8,
    variant: ElemVariant,
    in_metal: []const []const u8,
    out_metal: []const u8,
) !void {
    const n_in = in_metal.len;
    switch (variant) {
        .flat => {
            try out.print(a, "[[kernel]] void {s}(\n", .{fn_name});
            for (0..n_in) |i| {
                try out.print(a, "  const device {s}* in{d} [[buffer({d})]],\n", .{ in_metal[i], i, i });
            }
            try out.print(a,
                \\  device {s}* out [[buffer({d})]],
                \\  const constant uint& n [[buffer({d})]],
                \\  uint at [[thread_position_in_grid]]) {{
                \\
            , .{ out_metal, n_in, n_in + 1 });
        },
        .i32, .wide => {
            const wide = variant == .wide;
            const idx = if (wide) "long" else "int";
            const base = 2 * n_in;
            try out.print(a, "[[kernel]] void {s}(\n", .{fn_name});
            for (0..n_in) |i| {
                try out.print(a,
                    \\  const device {s}* in{d} [[buffer({d})]],
                    \\  const constant {s}* s{d} [[buffer({d})]],
                    \\
                , .{ in_metal[i], i, 2 * i, idx, i, 2 * i + 1 });
            }
            try out.print(a,
                \\  device {s}* out [[buffer({d})]],
                \\  const constant int* shape [[buffer({d})]],
                \\  const constant int& ndim [[buffer({d})]],
                \\  uint3 at [[thread_position_in_grid]],
                \\  uint3 grid [[threads_per_grid]]) {{
                \\
            , .{ out_metal, base, base + 1, base + 2 });
        },
    }
}

fn emitElemPrologue(
    out: *std.ArrayList(u8),
    a: std.mem.Allocator,
    fn_name: []const u8,
    variant: ElemVariant,
    in_metal: []const []const u8,
    out_metal: []const u8,
) !void {
    try emitElemSignature(out, a, fn_name, variant, in_metal, out_metal);
    try emitElemScalarSetup(out, a, variant, in_metal);
}

fn emitElemScalarSetup(
    out: *std.ArrayList(u8),
    a: std.mem.Allocator,
    variant: ElemVariant,
    in_metal: []const []const u8,
) !void {
    const names = [_][]const u8{ "x", "y", "z" };
    const n_in = in_metal.len;
    switch (variant) {
        .flat => {
            try out.print(a,
                \\  for (uint e = at * {d}u; e < min(n, at * {d}u + {d}u); ++e) {{
                \\
            , .{ spec.flat_per_thread, spec.flat_per_thread, spec.flat_per_thread });
            for (0..n_in) |i| {
                try out.print(a, "    const {s} {s} = in{d}[FC_B{d} ? 0u : e];\n", .{ in_metal[i], names[i], i, i });
            }
        },
        .i32, .wide => {
            const wide = variant == .wide;
            for (0..n_in) |i| {
                if (wide) {
                    try out.print(a, "  const {s} {s} = in{d}[sushi_loc(at, shape, s{d}, ndim)];\n", .{ in_metal[i], names[i], i, i });
                } else {
                    try out.print(a, "  const {s} {s} = in{d}[FC_G3 ? (int(at.x) * s{d}[2] + int(at.y) * s{d}[1] + int(at.z) * s{d}[0]) : sushi_loc32(at, shape, s{d}, ndim)];\n", .{ in_metal[i], names[i], i, i, i, i, i });
                }
            }
            if (wide) {
                try out.appendSlice(a, "  const long dst = sushi_flat(at, grid);\n");
            } else {
                try out.appendSlice(a, "  const uint dst = at.x + grid.x * (at.y + grid.y * at.z);\n");
            }
        },
    }
}

fn emitFoldedSwitch(
    out: *std.ArrayList(u8),
    a: std.mem.Allocator,
    indent: []const u8,
    lhs: []const u8,
    in_types: []const Dtype,
    out_type: Dtype,
    cases: []const FoldedCase,
) !void {
    const d = in_types[0];
    try out.print(a, "{s}switch (FC_OP) {{\n", .{indent});
    for (cases) |c| {
        if (!d.matchesRule(c.rule)) continue;
        const expr = if (d.isUnsignedInt()) (c.unsigned_expr orelse c.expr) else c.expr;
        try out.print(a, "{s}  case {d}: {s} = ", .{ indent, c.op_id, lhs });
        try appendSubst(out, a, expr, in_types, out_type);
        try out.appendSlice(a, "; break;\n");
    }
    try out.print(a, "{s}}}\n", .{indent});
}

fn emitFoldedElem(
    out: *std.ArrayList(u8),
    a: std.mem.Allocator,
    fn_name: []const u8,
    variant: ElemVariant,
    in_types: []const Dtype,
    out_type: Dtype,
    cases: []const FoldedCase,
) !void {
    const names = [_][]const u8{ "x", "y", "z" };
    var in_metal: [3][]const u8 = undefined;
    for (in_types, 0..) |d, i| in_metal[i] = d.metalType();
    const out_m = out_type.metalType();
    const vec4_ok = (variant == .flat or variant == .i32) and vecOkDtype(out_type) and blk: {
        for (in_types) |it| if (it != out_type) break :blk false;
        break :blk true;
    };
    try emitElemSignature(out, a, fn_name, variant, in_metal[0..in_types.len], out_m);
    if (vec4_ok and variant == .flat) {
        try out.print(a,
            \\  const uint dst0 = at * {d}u;
            \\  if (dst0 + 4u <= n && (ulong(out) & (ulong(sizeof(vec<{s}, 4>)) - 1u)) == 0u
        , .{ spec.flat_per_thread, out_m });
        for (0..in_types.len) |i| {
            try out.print(a, " && (FC_B{d} || (ulong(in{d}) & (ulong(sizeof(vec<{s}, 4>)) - 1u)) == 0u)", .{ i, i, out_m });
        }
        try out.appendSlice(a, ") {\n");
        for (0..in_types.len) |i| {
            try out.print(a, "    const vec<{s}, 4> {s}v = FC_B{d} ? vec<{s}, 4>(in{d}[0]) : *(const device vec<{s}, 4>*)(in{d} + dst0);\n", .{ out_m, names[i], i, out_m, i, out_m, i });
        }
        try out.print(a, "    vec<{s}, 4> ov;\n    for (uint lane = 0u; lane < 4u; ++lane) {{\n", .{out_m});
        for (0..in_types.len) |i| {
            try out.print(a, "      const {s} {s} = {s}v[lane];\n", .{ out_m, names[i], names[i] });
        }
        try emitFoldedSwitch(out, a, "      ", "ov[lane]", in_types, out_type, cases);
        try out.print(a, "    }}\n    *(device vec<{s}, 4>*)(out + dst0) = ov;\n    return;\n  }}\n", .{out_m});
    } else if (vec4_ok and variant == .i32) {
        try out.appendSlice(a,
            \\  if (ulong(grid.x) * 4ul == ulong(uint(shape[ndim - 1]))) {
            \\    const uint3 at4 = uint3(at.x * 4u, at.y, at.z);
            \\
        );
        for (0..in_types.len) |i| {
            try out.print(a,
                \\    const int loc{d} = FC_G3 ? (int(at4.x) * s{d}[2] + int(at4.y) * s{d}[1] + int(at4.z) * s{d}[0]) : sushi_loc32(at4, shape, s{d}, ndim);
                \\    const vec<{s}, 4> {s}v = (s{d}[ndim - 1] == 0) ? vec<{s}, 4>(in{d}[loc{d}]) : *(const device vec<{s}, 4>*)(in{d} + loc{d});
                \\
            , .{ i, i, i, i, i, out_m, names[i], i, out_m, i, i, out_m, i, i });
        }
        try out.print(a, "    vec<{s}, 4> ov;\n    for (uint lane = 0u; lane < 4u; ++lane) {{\n", .{out_m});
        for (0..in_types.len) |i| {
            try out.print(a, "      const {s} {s} = {s}v[lane];\n", .{ out_m, names[i], names[i] });
        }
        try emitFoldedSwitch(out, a, "      ", "ov[lane]", in_types, out_type, cases);
        try out.print(a,
            \\    }}
            \\    const uint dst4 = (at.x + grid.x * (at.y + grid.y * at.z)) * 4u;
            \\    *(device vec<{s}, 4>*)(out + dst4) = ov;
            \\    return;
            \\  }}
            \\
        , .{out_m});
    }
    try emitElemScalarSetup(out, a, variant, in_metal[0..in_types.len]);
    const indent = if (variant == .flat) "    " else "  ";
    const lhs = if (variant == .flat) "out[e]" else "out[dst]";
    try emitFoldedSwitch(out, a, indent, lhs, in_types, out_type, cases);
    if (variant == .flat) try out.appendSlice(a, "  }\n");
    try out.appendSlice(a, "}\n");
}

fn emitCast(out: *std.ArrayList(u8), a: std.mem.Allocator, fn_name: []const u8, variant: ElemVariant, in_dtype: Dtype) !void {
    const in_metal = [_][]const u8{in_dtype.metalType()};
    try emitElemPrologue(out, a, fn_name, variant, &in_metal, "uchar");
    const indent = if (variant == .flat) "    " else "  ";
    const dst = if (variant == .flat) "e" else "dst";
    try out.print(a, "{s}switch (FC_OP) {{\n", .{indent});
    for (Dtype.all) |to| {
        if (Dtype.sameBits(in_dtype, to)) continue;
        const rhs = if (to == .bool_ and (in_dtype == .float32 or in_dtype == .bfloat16))
            "sushi_true(x)"
        else
            null;
        if (rhs) |expr| {
            try out.print(a, "{s}  case {d}: reinterpret_cast<device {s}*>(out)[{s}] = {s}; break;\n", .{ indent, @backingInt(to), to.metalType(), dst, expr });
        } else {
            try out.print(a, "{s}  case {d}: reinterpret_cast<device {s}*>(out)[{s}] = {s}(x); break;\n", .{ indent, @backingInt(to), to.metalType(), dst, to.metalType() });
        }
    }
    if (in_dtype == .bool_) {
        try out.print(a, "{s}  case {d}: reinterpret_cast<device uint8_t*>(out)[{s}] = uint8_t(!x); break;\n", .{ indent, spec.cast_op_all_miss, dst });
    }
    if (in_dtype == .uint8) {
        try out.print(a, "{s}  case {d}: reinterpret_cast<device bool*>(out)[{s}] = (x == 0); break;\n", .{ indent, spec.cast_op_all_none, dst });
    }
    if (in_dtype.isFloat()) {
        try out.print(a, "{s}  case {d}: reinterpret_cast<device bool*>(out)[{s}] = bool(metal::isfinite(float(x))); break;\n", .{ indent, spec.cast_op_isfinite, dst });
    }
    try out.print(a, "{s}}}\n", .{indent});
    if (variant == .flat) try out.appendSlice(a, "  }\n");
    try out.appendSlice(a, "}\n");
}

fn emitOpKernel(ub: *OpsBuffers, unit: OpsUnit, fn_name: []const u8, k: OpKernel) !void {
    const a = ub.a;
    const out = ub.opsBuf(unit);
    switch (k) {
        .bin_same => |s| {
            const ins = [_]Dtype{ s.dtype, s.dtype };
            try emitFoldedElem(out, a, fn_name, s.variant, &ins, s.dtype, &spec.bin_same_cases);
        },
        .bin_cmp => |s| {
            const ins = [_]Dtype{ s.dtype, s.dtype };
            try emitFoldedElem(out, a, fn_name, s.variant, &ins, .bool_, &spec.bin_cmp_cases);
        },
        .un_same => |s| {
            const ins = [_]Dtype{s.dtype};
            try emitFoldedElem(out, a, fn_name, s.variant, &ins, s.dtype, &spec.un_same_cases);
        },
        .where => |s| {
            const t = s.width.metalType();
            const in_metal = [_][]const u8{ "bool", t, t };
            try emitElemPrologue(out, a, fn_name, s.variant, &in_metal, t);
            if (s.variant == .flat) {
                try out.appendSlice(a, "    out[e] = x ? y : z;\n  }\n}\n");
            } else {
                try out.appendSlice(a, "  out[dst] = x ? y : z;\n}\n");
            }
        },
        .tern_same => |s| {
            const ins = [_]Dtype{ s.dtype, s.dtype, s.dtype };
            try emitFoldedElem(out, a, fn_name, s.variant, &ins, s.dtype, &spec.tern_same_cases);
        },
        .cast => |s| try emitCast(out, a, fn_name, s.variant, s.in_dtype),
        .copy_into => |in_d| {
            const im = in_d.metalType();
            const vec_ok = vecOkDtype(in_d);
            try out.print(a,
                \\[[kernel]] void {s}(
                \\  const device {s}* in [[buffer(0)]],
                \\  const constant long* s0 [[buffer(1)]],
                \\  device uchar* out [[buffer(2)]],
                \\  const constant long* so [[buffer(3)]],
                \\  const constant int* shape [[buffer(4)]],
                \\  const constant int& ndim [[buffer(5)]],
                \\  uint3 at [[thread_position_in_grid]]{s}) {{
                \\
            , .{ fn_name, im, if (vec_ok) ",\n  uint3 grid [[threads_per_grid]]" else "" });
            if (vec_ok) {
                try out.print(a,
                    \\  if (FC_OP == {d} && ulong(grid.x) * 4ul == ulong(uint(shape[ndim - 1]))) {{
                    \\    const uint3 at4 = uint3(at.x * 4u, at.y, at.z);
                    \\    const long src4 = sushi_loc(at4, shape, s0, ndim);
                    \\    const long dst4 = sushi_loc(at4, shape, so, ndim);
                    \\    *(device vec<{s}, 4>*)(reinterpret_cast<device {s}*>(out) + dst4) =
                    \\      (s0[ndim - 1] == 0) ? vec<{s}, 4>(in[src4]) : *(const device vec<{s}, 4>*)(in + src4);
                    \\    return;
                    \\  }}
                    \\
                , .{ @backingInt(in_d), im, im, im, im });
            }
            try out.print(a,
                \\  const {s} x = in[sushi_loc(at, shape, s0, ndim)];
                \\  const long dst = sushi_loc(at, shape, so, ndim);
                \\  switch (FC_OP) {{
                \\
            , .{im});
            for (Dtype.all) |to| {
                if (to == .bool_ and (in_d == .float32 or in_d == .bfloat16)) {
                    try out.print(a, "    case {d}: reinterpret_cast<device bool*>(out)[dst] = sushi_true(x); break;\n", .{@backingInt(to)});
                } else {
                    try out.print(a, "    case {d}: reinterpret_cast<device {s}*>(out)[dst] = {s}(x); break;\n", .{ @backingInt(to), to.metalType(), to.metalType() });
                }
            }
            try out.appendSlice(a, "  }\n}\n");
        },
        .zeros => |bw| {
            try out.print(a,
                \\[[kernel]] void {s}(
                \\  device {s}* out [[buffer(0)]],
                \\  const constant uint& n [[buffer(1)]],
                \\  uint at [[thread_position_in_grid]]) {{
                \\  for (uint e = at * {d}u; e < min(n, at * {d}u + {d}u); ++e) {{
                \\    out[e] = 0;
                \\  }}
                \\}}
                \\
            , .{ fn_name, bw.metalType(), spec.flat_per_thread, spec.flat_per_thread, spec.flat_per_thread });
        },
        .red => |d| {
            const mt = d.metalType();
            const sum_id = @backingInt(spec.RedOp.sum);
            const is64 = d == .uint64 or d == .int64;
            const is_signed = d.isSignedInt();
            try out.print(a,
                \\[[kernel]] void {s}(
                \\  const device {s}* in [[buffer(0)]],
                \\  const constant long* s0 [[buffer(1)]],
                \\  device {s}* out [[buffer(2)]],
                \\  const constant int* shape [[buffer(3)]],
                \\  const constant int& ndim [[buffer(4)]],
                \\  const constant long& step [[buffer(5)]],
                \\  const constant int& count [[buffer(6)]],
                \\  uint3 at [[thread_position_in_grid]],
                \\  uint3 grid [[threads_per_grid]],
                \\  uint3 tgp [[threadgroup_position_in_grid]],
                \\  uint3 ltid [[thread_position_in_threadgroup]],
                \\  uint3 tgsz [[threads_per_threadgroup]],
                \\  uint3 ntg [[threadgroups_per_grid]]{s}) {{
            , .{ fn_name, mt, mt, if (is64) "" else ",\n  uint lane [[thread_index_in_simdgroup]],\n  uint sg [[simdgroup_index_in_threadgroup]]" });
            // Threadgroup-parallel fast path: the host dispatches one threadgroup of
            // tg_w threads per output element (grid.x == out.x * tg_w, which never equals
            // shape[ndim-1] on that dispatch) and tgp is the output coordinate. The scalar
            // loop below stays exact for the original one-thread-per-output dispatch.
            if (is64) {
                const neut64: []const u8 = if (d == .uint64) "uint64_t(0)" else "metal::numeric_limits<int64_t>::min()";
                try out.print(a,
                    \\  threadgroup {s} sm[1024];
                    \\  if (tgsz.y == 1u && tgsz.z == 1u && tgsz.x > 1u && tgsz.x <= 1024u && (tgsz.x & (tgsz.x - 1u)) == 0u && grid.x != uint(shape[ndim - 1])) {{
                    \\    const uint tid = ltid.x;
                    \\    const uint nthreads = tgsz.x;
                    \\    const long base_loc = sushi_loc(tgp, shape, s0, ndim);
                    \\    const long cnt = long(count);
                    \\    const bool is_sum = (FC_OP == {d});
                    \\    {s} acc = is_sum ? {s}(0) : {s};
                    \\    for (long kk = long(tid); kk < cnt; kk += long(nthreads)) {{
                    \\      const {s} elem = in[base_loc + kk * step];
                    \\      if (is_sum) {{ acc += elem; }} else {{ acc = max(acc, elem); }}
                    \\    }}
                    \\    sm[tid] = acc;
                    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
                    \\    for (uint stride = nthreads >> 1u; stride > 0u; stride >>= 1u) {{
                    \\      if (tid < stride) {{
                    \\        sm[tid] = is_sum ? (sm[tid] + sm[tid + stride]) : max(sm[tid], sm[tid + stride]);
                    \\      }}
                    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
                    \\    }}
                    \\    if (tid == 0u) {{ out[sushi_flat(tgp, ntg)] = sm[0]; }}
                    \\    return;
                    \\  }}
                    \\
                , .{ mt, sum_id, mt, mt, neut64, mt });
            } else {
                const combine: []const u8 = if (is_signed)
                    "if (is_sum) { acc += uint32_t(elem); } else { acc = max(acc, uint32_t(int32_t(elem)) ^ 0x80000000u); }"
                else
                    "if (is_sum) { acc += uint32_t(elem); } else { acc = max(acc, uint32_t(elem)); }";
                try out.print(a,
                    \\  threadgroup uint sm[32];
                    \\  if (tgsz.y == 1u && tgsz.z == 1u && tgsz.x > 1u && tgsz.x <= 1024u && (tgsz.x & 31u) == 0u && grid.x != uint(shape[ndim - 1])) {{
                    \\    const uint tid = ltid.x;
                    \\    const uint nthreads = tgsz.x;
                    \\    const long base_loc = sushi_loc(tgp, shape, s0, ndim);
                    \\    const long cnt = long(count);
                    \\    const bool is_sum = (FC_OP == {d});
                    \\    uint acc = 0u;
                    \\    bool vec_done = false;
                    \\    if (step == 1 && cnt >= long(nthreads) * 4l && (ulong(in + base_loc) & (ulong(sizeof(vec<{s}, 4>)) - 1ul)) == 0ul) {{
                    \\      const long chunk = long(nthreads) * 4l;
                    \\      const long vec_end = (cnt / chunk) * chunk;
                    \\      for (long k = long(tid) * 4l; k < vec_end; k += chunk) {{
                    \\        const vec<{s}, 4> vv = *(const device vec<{s}, 4>*)(in + base_loc + k);
                    \\        for (uint lane4 = 0u; lane4 < 4u; ++lane4) {{
                    \\          const {s} elem = vv[lane4];
                    \\          {s}
                    \\        }}
                    \\      }}
                    \\      for (long kk = vec_end + long(tid); kk < cnt; kk += long(nthreads)) {{
                    \\        const {s} elem = in[base_loc + kk];
                    \\        {s}
                    \\      }}
                    \\      vec_done = true;
                    \\    }}
                    \\    if (!vec_done) {{
                    \\      for (long kk = long(tid); kk < cnt; kk += long(nthreads)) {{
                    \\        const {s} elem = in[base_loc + kk * step];
                    \\        {s}
                    \\      }}
                    \\    }}
                    \\    const uint partial = is_sum ? simd_sum(acc) : simd_max(acc);
                    \\    if (lane == 0u) {{ sm[sg] = partial; }}
                    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
                    \\    if (sg == 0u) {{
                    \\      const uint v = (lane < (nthreads >> 5u)) ? sm[lane] : 0u;
                    \\      const uint fin = is_sum ? simd_sum(v) : simd_max(v);
                    \\      if (lane == 0u) {{
                    \\        const long dst = sushi_flat(tgp, ntg);
                , .{ sum_id, mt, mt, mt, mt, combine, mt, combine, mt, combine });
                if (is_signed) {
                    try out.print(a,
                        \\        if (is_sum) {{ out[dst] = {s}(as_type<int32_t>(fin)); }} else {{ out[dst] = {s}(as_type<int32_t>(fin ^ 0x80000000u)); }}
                        \\
                    , .{ mt, mt });
                } else {
                    try out.print(a, "        out[dst] = {s}(fin);\n", .{mt});
                }
                try out.appendSlice(a,
                    \\      }
                    \\    }
                    \\    return;
                    \\  }
                    \\
                );
            }
            try out.print(a,
                \\  long loc = sushi_loc(at, shape, s0, ndim);
                \\  {s} acc = in[loc];
                \\  for (int k = 1; k < count; ++k) {{
                \\    loc += step;
                \\    if (FC_OP == {d}) {{
                \\      acc += in[loc];
                \\    }} else {{
                \\      acc = max(acc, in[loc]);
                \\    }}
                \\  }}
                \\  out[sushi_flat(at, grid)] = acc;
                \\}}
                \\
            , .{ mt, sum_id });
        },
        .concat => |c| {
            const names = [_][]const u8{ "a", "b", "c", "d", "e", "f", "g", "h", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15" };
            const t = c.width.metalType();
            try out.print(a, "[[kernel]] void {s}(\n", .{fn_name});
            for (0..c.k) |i| {
                try out.print(a, "  const device {s}* {s} [[buffer({d})]],\n", .{ t, names[i], i });
            }
            try out.print(a,
                \\  device {s}* out [[buffer({d})]],
                \\  const constant uint& inner [[buffer({d})]],
                \\  const constant uint* ext [[buffer({d})]],
                \\  const constant uint& n [[buffer({d})]],
                \\  uint i [[thread_position_in_grid]]) {{
                \\  if (i >= n) return;
                \\  uint total = 0;
                \\  for (uint j = 0; j < {d}u; ++j) total += ext[j];
                \\  uint within = i % inner;
                \\  uint row = i / inner;
                \\  uint pos = row % total;
                \\  uint outer = row / total;
                \\  uint start = 0u;
                \\
            , .{ t, c.k, c.k + 1, c.k + 2, c.k + 3, c.k });
            for (0..c.k) |i| {
                if (i + 1 < c.k) {
                    try out.print(a, "  if (pos < start + ext[{d}]) {{ out[i] = {s}[(outer * ext[{d}] + pos - start) * inner + within]; return; }}\n  start += ext[{d}];\n", .{ i, names[i], i, i });
                } else {
                    try out.print(a, "  out[i] = {s}[(outer * ext[{d}] + pos - start) * inner + within];\n", .{ names[i], i });
                }
            }
            try out.appendSlice(a, "}\n");
        },
        .take => |bw| {
            const t = bw.metalType();
            try out.print(a,
                \\[[kernel]] void {s}(
                \\  const device {s}* table [[buffer(0)]],
                \\  const constant long* st [[buffer(1)]],
                \\  const device uchar* index [[buffer(2)]],
                \\  const constant long* si [[buffer(3)]],
                \\  device {s}* out [[buffer(4)]],
                \\  const constant int* shape [[buffer(5)]],
                \\  const constant int& ndim [[buffer(6)]],
                \\  const constant long& axis_stride [[buffer(7)]],
                \\  const constant int& axis_len [[buffer(8)]],
                \\  uint3 at [[thread_position_in_grid]],
                \\  uint3 grid [[threads_per_grid]]) {{
                \\  long pick = sushi_read_index(index, sushi_loc(at, shape, si, ndim), FC_OP, axis_len);
                \\  out[sushi_flat(at, grid)] = table[sushi_loc(at, shape, st, ndim) + pick * axis_stride];
                \\}}
                \\
            , .{ fn_name, t, t });
        },
        .put_along => |bw| {
            const t = bw.metalType();
            try out.print(a,
                \\[[kernel]] void {s}(
                \\  const device {s}* upd [[buffer(0)]],
                \\  const constant long* su [[buffer(1)]],
                \\  const device uchar* index [[buffer(2)]],
                \\  const constant long* si [[buffer(3)]],
                \\  device {s}* out [[buffer(4)]],
                \\  const constant long* so [[buffer(5)]],
                \\  const constant int* shape [[buffer(6)]],
                \\  const constant int& ndim [[buffer(7)]],
                \\  const constant long& axis_stride [[buffer(8)]],
                \\  const constant int& axis_len [[buffer(9)]],
                \\  uint3 at [[thread_position_in_grid]]) {{
                \\  long pick = sushi_read_index(index, sushi_loc(at, shape, si, ndim), FC_OP, axis_len);
                \\  out[sushi_loc(at, shape, so, ndim) + pick * axis_stride] = upd[sushi_loc(at, shape, su, ndim)];
                \\}}
                \\
            , .{ fn_name, t, t });
        },
        .pad => |bw| {
            const t = bw.metalType();
            try out.print(a,
                \\[[kernel]] void {s}(
                \\  const device {s}* in [[buffer(0)]],
                \\  const constant long* ist [[buffer(1)]],
                \\  const constant int* lo [[buffer(2)]],
                \\  const constant int* extent [[buffer(3)]],
                \\  const device {s}* value [[buffer(4)]],
                \\  device {s}* out [[buffer(5)]],
                \\  const constant int* shape [[buffer(6)]],
                \\  const constant int& ndim [[buffer(7)]],
                \\  uint3 at [[thread_position_in_grid]],
                \\  uint3 grid [[threads_per_grid]]) {{
                \\  long loc = 0;
                \\  bool inside = true;
                \\  int c = int(at.x) - lo[ndim - 1];
                \\  inside = inside && c >= 0 && c < extent[ndim - 1];
                \\  loc += long(c) * ist[ndim - 1];
                \\  c = int(at.y) - lo[ndim - 2];
                \\  inside = inside && c >= 0 && c < extent[ndim - 2];
                \\  loc += long(c) * ist[ndim - 2];
                \\  uint z = at.z;
                \\  for (int d = ndim - 3; d >= 0; --d) {{
                \\    c = int(z % uint(shape[d])) - lo[d];
                \\    z /= uint(shape[d]);
                \\    inside = inside && c >= 0 && c < extent[d];
                \\    loc += long(c) * ist[d];
                \\  }}
                \\  out[sushi_flat(at, grid)] = inside ? in[loc] : value[0];
                \\}}
                \\
            , .{ fn_name, t, t, t });
        },
    }
}

const WorkItem = struct {
    unit_name: []const u8,
    out_path: []const u8,
};

fn emitOneUnit(io: std.Io, gpa: std.mem.Allocator, item: WorkItem) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const cwd = std.Io.Dir.cwd();

    if (std.mem.eql(u8, item.unit_name, "ops_all")) {
        var ops_bufs = try OpsBuffers.init(a);
        defer ops_bufs.deinit();
        try ops_bufs.ensureBuilt();
        var combined: std.ArrayList(u8) = .empty;
        defer combined.deinit(a);
        try combined.appendSlice(a, spec.ops_metal_helpers);
        for (ops_bufs.ops) |buf| {
            try combined.appendSlice(a, buf.items[spec.ops_metal_helpers.len..]);
        }
        try cwd.writeFile(io, .{ .sub_path = item.out_path, .data = combined.items });
        return;
    }
    if (std.meta.stringToEnum(OpsUnit, item.unit_name)) |ops_unit| {
        var ops_bufs = try OpsBuffers.init(a);
        defer ops_bufs.deinit();
        try ops_bufs.ensureBuilt();
        try cwd.writeFile(io, .{ .sub_path = item.out_path, .data = ops_bufs.opsBuf(ops_unit).items });
        return;
    }
    var custom_buf: std.ArrayList(u8) = .empty;
    defer custom_buf.deinit(a);
    if (try catalog.emitCustomUnit(&custom_buf, a, item.unit_name)) {
        try cwd.writeFile(io, .{ .sub_path = item.out_path, .data = custom_buf.items });
        return;
    }
    return error.UnknownUnit;
}

fn emitSingleKernelFile(io: std.Io, gpa: std.mem.Allocator, host_name: []const u8, out_path: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const cwd = std.Io.Dir.cwd();

    // 1) Try custom/Trellis/shared/arch kernel specs first (fast 4-15 KB single-instantiation slice).
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    if (try catalog.emitSingleKernel(&buf, a, host_name)) {
        try cwd.writeFile(io, .{ .sub_path = out_path, .data = buf.items });
        return;
    }

    // 2) Try ops kernels (`spec.visitOps`) by matching `fn_name`.
    const OpMatch = struct {
        a: std.mem.Allocator,
        want: []const u8,
        out: std.ArrayList(u8) = .empty,
        found: bool = false,

        fn onOp(self: *@This(), unit: OpsUnit, fn_name: []const u8, op: OpKernel) !void {
            if (self.found) return;
            if (!std.mem.eql(u8, fn_name, self.want)) return;
            var single_ops = try OpsBuffers.init(self.a);
            defer single_ops.deinit();
            try emitOpKernel(&single_ops, unit, fn_name, op);
            try self.out.appendSlice(self.a, single_ops.opsBuf(unit).items);
            self.found = true;
        }
    };
    var matcher: OpMatch = .{ .a = a, .want = host_name };
    try spec.visitOps(&matcher, OpMatch.onOp);
    if (matcher.found) {
        try cwd.writeFile(io, .{ .sub_path = out_path, .data = matcher.out.items });
        return;
    }
    std.debug.print("gen-metallib: kernel not found: {s}\n", .{host_name});
    return error.KernelNotFound;
}

fn emitManifestFile(io: std.Io, gpa: std.mem.Allocator, out_path: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const cwd = std.Io.Dir.cwd();

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try out.appendSlice(a,
        \\{
        \\  "version": 1,
        \\  "gen_metallib": "../bin/gen-metallib",
        \\  "metallib": "sushi.metallib",
        \\  "custom_flags": ["-x", "metal", "-fmetal-math-mode=safe", "-mmacosx-version-min=26.2"],
        \\  "stock_flags": ["-x", "metal", "-fno-fast-math", "-mmacosx-version-min=26.2", "-Isrc/tensor/metallib"],
        \\  "stock_units": [
        \\    "src/tensor/metallib/quantized.metal",
        \\    "src/tensor/metallib/quantized_nax.metal",
        \\    "src/tensor/metallib/steel_gemm_splitk.metal",
        \\    "src/tensor/metallib/steel_gemm_fused_nax.metal",
        \\    "src/tensor/metallib/steel_gemm_fused.metal",
        \\    "src/tensor/metallib/steel_gemm_splitk_nax.metal",
        \\    "src/tensor/metallib/fp_quantized_nax.metal",
        \\    "src/tensor/metallib/fp_quantized.metal",
        \\    "src/tensor/metallib/sort.metal",
        \\    "src/tensor/metallib/gemv.metal",
        \\    "src/tensor/metallib/steel_attention_nax.metal",
        \\    "src/tensor/metallib/stock_small_a.metal",
        \\    "src/tensor/metallib/sdpa_vector.metal",
        \\    "src/tensor/metallib/reduce.metal",
        \\    "src/tensor/metallib/stock_small_b.metal",
        \\    "src/tensor/metallib/rdma_coherent.metal",
        \\    "src/tensor/metallib/mlx/backend/metal/kernels/fence.metal"
        \\  ],
        \\  "generated_kernels": [
        \\
    );

    const Collector = struct {
        out: *std.ArrayList(u8),
        a: std.mem.Allocator,
        first: bool = true,

        fn addName(self: *@This(), name: []const u8) !void {
            if (!self.first) try self.out.appendSlice(self.a, ",\n");
            self.first = false;
            try self.out.print(self.a, "    \"{s}\"", .{name});
        }

        fn onOp(self: *@This(), _: OpsUnit, fn_name: []const u8, _: OpKernel) !void {
            try self.addName(fn_name);
        }
    };
    var col: Collector = .{ .out = &out, .a = a };
    try spec.visitOps(&col, Collector.onOp);
    // Manifest describes shipping `sushi.metallib`, which excludes `test_kernels` even though
    // `gen-metallib` is compiled with `include_test_kernels = true` to also build `sushi-ubench.metallib`.
    try catalog.visitShipping(&col, Collector.addName);
    try out.appendSlice(a, "\n  ]\n}\n");
    try cwd.writeFile(io, .{ .sub_path = out_path, .data = out.items });
}

fn hashLenPrefixed(hasher: *std.crypto.hash.Blake3, bytes: []const u8) void {
    const len_le = std.mem.nativeToLittle(u64, bytes.len);
    hasher.update(std.mem.asBytes(&len_le));
    hasher.update(bytes);
}

fn hashFileContents(io: std.Io, hasher: *std.crypto.hash.Blake3, path: []const u8) !void {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const st = try file.stat(io);
    const size_le = std.mem.nativeToLittle(u64, st.size);
    hasher.update(std.mem.asBytes(&size_le));
    var read_buf: [64 * 1024]u8 = undefined;
    var reader = file.reader(io, &.{});
    var total: u64 = 0;
    while (true) {
        const n = reader.interface.readSliceShort(&read_buf) catch |err| switch (err) {
            error.ReadFailed => return reader.err.?,
        };
        if (n == 0) break;
        hasher.update(read_buf[0..n]);
        total += n;
    }
    if (total != st.size) return error.FileSizeChanged;
}

fn toolVersionKey(io: std.Io, a: std.mem.Allocator, tool_args: []const []const u8) ![]const u8 {
    if (tool_args.len == 0) return error.MissingToolCommand;
    var ver_argv: std.ArrayList([]const u8) = .empty;
    if (std.mem.eql(u8, tool_args[0], "xcrun") and tool_args.len >= 4 and std.mem.eql(u8, tool_args[1], "-sdk")) {
        try ver_argv.appendSlice(a, tool_args[0..4]);
    } else {
        try ver_argv.append(a, tool_args[0]);
    }
    try ver_argv.append(a, "--version");
    const res = try std.process.run(a, io, .{ .argv = ver_argv.items });
    switch (res.term) {
        .exited => |code| if (code != 0) {
            if (res.stderr.len > 0) std.debug.print("{s}", .{res.stderr});
            return error.ToolVersionFailed;
        },
        else => return error.ToolVersionFailed,
    }
    return std.fmt.allocPrint(a, "{s}\x00{s}", .{ res.stdout, res.stderr });
}

fn runTool(io: std.Io, a: std.mem.Allocator, argv: []const []const u8) !void {
    const res = try std.process.run(a, io, .{ .argv = argv });
    if (res.stdout.len > 0) std.debug.print("{s}", .{res.stdout});
    if (res.stderr.len > 0) std.debug.print("{s}", .{res.stderr});
    switch (res.term) {
        .exited => |code| if (code != 0) return error.ToolFailed,
        else => return error.ToolFailed,
    }
}

fn publishCasAtomic(
    io: std.Io,
    a: std.mem.Allocator,
    cwd: std.Io.Dir,
    out_path: []const u8,
    cas_path: []const u8,
) !void {
    var rand_bytes: [8]u8 = undefined;
    io.random(&rand_bytes);
    const rand = std.fmt.bytesToHex(rand_bytes, .lower);
    const tmp_path = try std.fmt.allocPrint(a, "{s}.tmp.{d}.{s}", .{ cas_path, std.c.getpid(), &rand });
    errdefer cwd.deleteFile(io, tmp_path) catch {};
    try cwd.copyFile(out_path, cwd, tmp_path, io, .{ .make_path = true, .replace = true });
    try cwd.rename(tmp_path, cwd, cas_path, io);
}

fn compileCached(
    io: std.Io,
    gpa: std.mem.Allocator,
    cache_root: []const u8,
    metal_src: []const u8,
    out_path: []const u8,
    tool_args: []const []const u8,
) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const cwd = std.Io.Dir.cwd();

    if (tool_args.len == 0) return error.MissingToolCommand;
    var hasher = std.crypto.hash.Blake3.init(.{});
    hasher.update("sushi-metal-cas-v1\x00");
    hashLenPrefixed(&hasher, try toolVersionKey(io, a, tool_args));
    for (tool_args) |tok| hashLenPrefixed(&hasher, tok);
    try hashFileContents(io, &hasher, metal_src);
    var digest: [std.crypto.hash.Blake3.digest_length]u8 = undefined;
    hasher.final(&digest);
    const hex = std.fmt.bytesToHex(digest, .lower);
    const cas_path = try std.fmt.allocPrint(a, "{s}/metal-cas/compile-{s}.metallib", .{ cache_root, &hex });

    if (cwd.copyFile(cas_path, cwd, out_path, io, .{ .replace = true })) {
        return;
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }

    var argv: std.ArrayList([]const u8) = .empty;
    try argv.appendSlice(a, tool_args);
    try argv.append(a, metal_src);
    try argv.append(a, "-o");
    try argv.append(a, out_path);
    try runTool(io, a, argv.items);
    try publishCasAtomic(io, a, cwd, out_path, cas_path);
}

fn stitchCached(
    io: std.Io,
    gpa: std.mem.Allocator,
    cache_root: []const u8,
    out_path: []const u8,
    tool_args: []const []const u8,
    input_paths: []const []const u8,
) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const cwd = std.Io.Dir.cwd();

    if (tool_args.len == 0) return error.MissingToolCommand;
    var hasher = std.crypto.hash.Blake3.init(.{});
    hasher.update("sushi-metallib-stitch-cas-v1\x00");
    hashLenPrefixed(&hasher, try toolVersionKey(io, a, tool_args));
    for (tool_args) |tok| hashLenPrefixed(&hasher, tok);
    const count_le = std.mem.nativeToLittle(u64, input_paths.len);
    hasher.update(std.mem.asBytes(&count_le));
    for (input_paths) |p| try hashFileContents(io, &hasher, p);
    var digest: [std.crypto.hash.Blake3.digest_length]u8 = undefined;
    hasher.final(&digest);
    const hex = std.fmt.bytesToHex(digest, .lower);
    const cas_path = try std.fmt.allocPrint(a, "{s}/metal-cas/stitch-{s}.metallib", .{ cache_root, &hex });

    if (cwd.copyFile(cas_path, cwd, out_path, io, .{ .replace = true })) {
        return;
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }

    var argv: std.ArrayList([]const u8) = .empty;
    try argv.appendSlice(a, tool_args);
    try argv.appendSlice(a, input_paths);
    try argv.append(a, "-o");
    try argv.append(a, out_path);
    try runTool(io, a, argv.items);
    try publishCasAtomic(io, a, cwd, out_path, cas_path);
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    var arena = std.heap.ArenaAllocator.init(init.gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, a);
    _ = args.next();

    var items: std.ArrayList(WorkItem) = .empty;
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--single-kernel")) {
            const host_name = args.next() orelse return error.MissingKernelName;
            const out_path = args.next() orelse return error.MissingOutPath;
            try emitSingleKernelFile(io, init.gpa, host_name, out_path);
            return;
        }
        if (std.mem.eql(u8, arg, "--manifest")) {
            const out_path = args.next() orelse return error.MissingOutPath;
            try emitManifestFile(io, init.gpa, out_path);
            return;
        }
        if (std.mem.eql(u8, arg, "--compile-cached")) {
            const cache_root = args.next() orelse return error.MissingCacheRoot;
            const metal_src = args.next() orelse return error.MissingInputPath;
            const out_path = args.next() orelse return error.MissingOutPath;
            const sep = args.next() orelse return error.MissingToolCommand;
            if (!std.mem.eql(u8, sep, "--")) return error.ExpectedSeparator;
            var tool_args: std.ArrayList([]const u8) = .empty;
            while (args.next()) |tok| try tool_args.append(a, tok);
            try compileCached(io, init.gpa, cache_root, metal_src, out_path, tool_args.items);
            return;
        }
        if (std.mem.eql(u8, arg, "--stitch-cached")) {
            const cache_root = args.next() orelse return error.MissingCacheRoot;
            const out_path = args.next() orelse return error.MissingOutPath;
            const sep = args.next() orelse return error.MissingToolCommand;
            if (!std.mem.eql(u8, sep, "--")) return error.ExpectedSeparator;
            var tool_args: std.ArrayList([]const u8) = .empty;
            var input_paths: std.ArrayList([]const u8) = .empty;
            var in_inputs = false;
            while (args.next()) |tok| {
                if (!in_inputs and std.mem.eql(u8, tok, "--inputs")) {
                    in_inputs = true;
                    continue;
                }
                if (in_inputs) {
                    try input_paths.append(a, tok);
                } else {
                    try tool_args.append(a, tok);
                }
            }
            try stitchCached(io, init.gpa, cache_root, out_path, tool_args.items, input_paths.items);
            return;
        }
        const out_path = args.next() orelse return error.MissingOutPath;
        try items.append(a, .{ .unit_name = arg, .out_path = out_path });
    }
    if (items.items.len <= 1) {
        for (items.items) |it| try emitOneUnit(io, init.gpa, it);
        return;
    }

    const WorkerCtx = struct {
        io: std.Io,
        gpa: std.mem.Allocator,
        items: []const WorkItem,
        next: std.atomic.Value(usize) = .init(0),
        failed: std.atomic.Value(bool) = .init(false),

        fn run(ctx: *@This()) void {
            while (true) {
                const idx = ctx.next.fetchAdd(1, .monotonic);
                if (idx >= ctx.items.len) return;
                emitOneUnit(ctx.io, ctx.gpa, ctx.items[idx]) catch |e| {
                    std.debug.print("gen-metallib: unit {s}: {s}\n", .{ ctx.items[idx].unit_name, @errorName(e) });
                    ctx.failed.store(true, .release);
                    return;
                };
            }
        }
    };
    var ctx: WorkerCtx = .{ .io = io, .gpa = init.gpa, .items = items.items };
    const n_threads = @max(@as(usize, 1), @min(items.items.len, @min(std.Thread.getCpuCount() catch 4, 16)));
    var threads: [16]std.Thread = undefined;
    var spawned: usize = 0;
    var joined = false;
    defer if (!joined) for (threads[0..spawned]) |t| t.join();
    for (0..n_threads - 1) |i| {
        threads[i] = std.Thread.spawn(.{}, WorkerCtx.run, .{&ctx}) catch |e| {
            ctx.next.store(ctx.items.len, .release);
            ctx.failed.store(true, .release);
            return e;
        };
        spawned += 1;
    }
    ctx.run();
    for (threads[0..spawned]) |t| t.join();
    joined = true;
    if (ctx.failed.load(.acquire)) return error.EmitUnitFailed;
}
