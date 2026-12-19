//! Dense and shared FFNs. All projection weights are [out, in].
const std = @import("std");
const api = @import("../tensor/api.zig");
const mm = @import("../tensor/matmul.zig");
const core = api.core_mod;
const A = api.Arr;
pub const custom = @import("../tensor/metallib_custom.zig");

pub fn input(name: []const u8, dt: custom.Dtype) custom.InputSlot {
    return .{ .name = name, .ty = .{ .fixed = dt } };
}
pub fn output(name: []const u8, dt: custom.Dtype) custom.OutputSlot {
    return .{ .name = name, .ty = .{ .fixed = dt } };
}

fn KernelCache(comptime name: []const u8) type {
    return struct {
        const tag = name;
        var def: ?api.Kernel = null;
    };
}

/// Keep the runtime bindings and the precompiled catalog in lockstep.
pub fn kernel(comptime spec: custom.KernelSpec) !api.Kernel {
    const Cache = KernelCache(spec.name);
    _ = Cache.tag;
    if (Cache.def) |d| return d;
    var ins: [spec.inputs.len][]const u8 = undefined;
    var outs: [spec.outputs.len][]const u8 = undefined;
    inline for (spec.inputs, 0..) |slot, i| ins[i] = slot.name;
    inline for (spec.outputs, 0..) |slot, i| outs[i] = slot.name;
    const d = try api.createKernel(spec.name, &ins, &outs, spec.source, spec.header, true, false);
    Cache.def = d;
    return d;
}

pub fn check(a: A, dt: api.Dtype, shape: []const c_int) !void {
    if (api.dtype(a) != dt or !std.mem.eql(c_int, api.getShape(a), shape)) return error.TensorShape;
}

pub fn rows(x: A, width: c_int) !c_int {
    const dims = api.getShape(x);
    if (dims.len != 2 or dims[0] <= 0 or dims[1] != width or api.dtype(x) != .bfloat16) return error.TensorShape;
    return dims[0];
}

pub fn linear(x: A, w: A) !A {
    if (rowsFit(x, w)) return linearRows(x, w);
    return stockLinear(x, w);
}

fn stockLinear(x: A, w: A) !A {
    const a = try core.take(x);
    defer core.release(a);
    const b = try core.take(w);
    defer core.release(b);
    if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]) return error.TensorShape;
    const wt = try api.ops_mod.transpose(b, &.{ 1, 0 });
    defer core.release(wt);
    const guard = mm.exactF32();
    defer guard.end();
    return core.handle(try mm.matmul(a, wt));
}

// Extend the packed Fast8 signs through the widest dense FFN.
const extra_signs = blk: {
    @setEvalBranchQuota(1000000);
    var words: [(16896 - 8192) / 32 * 12]u8 = undefined;
    for (0..words.len / 12) |i| {
        var bits: u32 = 0;
        for (0..32) |j| {
            var rng = std.Random.SplitMix64.init(8192 + i * 32 + j);
            bits |= @as(u32, @intCast(rng.next() & 1)) << @intCast(j);
        }
        _ = std.fmt.bufPrint(words[i * 12 ..][0..12], "0x{x:0>8}u,", .{bits}) catch unreachable;
    }
    break :blk words;
};

// Match the BF16 store/load boundary of the separate Fast8 dispatch.
pub const rotation_header = if (custom.is_codegen) @import("../fast8_dense.zig").HAD128_HEADER ++ "\nconstant uint extra_signs[] = {" ++ extra_signs ++ "};\n" ++
    \\static inline float4 rotate_f32(bfloat4 raw, uint col, ushort lane) {
    \\  float4 v;
    \\  if (col < 16896u) {
    \\    uint bits = (col < 8192u ? fast8_signs[col >> 5] : extra_signs[(col-8192u) >> 5]) >> (col & 31u);
    \\    ushort4 signs = (ushort4(bits) << ushort4(15,14,13,12)) & ushort4(0x8000);
    \\    v = float4(as_type<bfloat4>(as_type<ushort4>(raw) ^ signs));
    \\  } else {
    \\    v = float4(raw);
    \\    #pragma unroll
    \\    for (uint i=0; i<4; ++i) v[i] *= sm64_sign_f32(col+i);
    \\  }
    \\  return fwht128_f32(v, lane);
    \\}
    \\static inline bfloat4 rotate_bf16(bfloat4 raw, uint col, ushort lane) {
    \\  return bfloat4(rotate_f32(raw, col, lane));
    \\}
else "";

pub const fast6 = @import("../fast6_dense.zig");
pub const producer_out = [_]custom.OutputSlot{.{ .name = "out", .ty = .{ .param = "Out" } }};
pub const producer_type = custom.ParamSpec{ .name = "Out", .kind = .io_dtype, .dtypes = &.{ .bfloat16, .int8 } };

// The single output stores padded INT8 rows followed by aligned FP32 scales.
pub const producer_header = rotation_header ++ "\n" ++
    \\template<int Count>
    \\static inline void store_a8(thread float4 (&rot)[Count], device char* out, uint row,
    \\    uint rpad, uint d, uint tid, uint threads, threadgroup float* maxima) {
    \\  float4 peak = 0.f;
    \\  #pragma unroll
    \\  for (int j=0; j<Count; ++j) peak = max(peak, abs(rot[j]));
    \\  float sm = simd_max(max(max(peak.x,peak.y),max(peak.z,peak.w)));
    \\  uint lane = tid % 32;
    \\  if (!lane) maxima[tid/32] = sm;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float amax = simd_max(lane < threads/32 ? maxima[lane] : 0.f);
    \\  float scale = amax > 0.f ? max(amax / 127.f, 1e-20f) : 0.f;
    \\  float inv = scale > 0.f ? 1.f / scale : 0.f;
    \\  if (!tid) reinterpret_cast<device float*>(out + rpad*d)[row] = scale;
    \\  #pragma unroll
    \\  for (int j=0; j<Count; ++j) {
    \\    uint col = (tid + j*threads)*4;
    \\    if (col < d) *(device char4*)(out + row*d + col) =
    \\        scale > 0.f ? char4(clamp(rint(rot[j]*inv), -127.f, 127.f)) : char4(0);
    \\  }
    \\}
;

pub fn launchQuantized(k: api.Kernel, inputs: []const A, cfg: *api.KernelConfig, n: c_int, d: c_int) !fast6.QuantizedActivation {
    if (n <= 8 or d <= 0 or @rem(d, 128) != 0 or d > 16896) return error.TensorShape;
    const pad = try fast6.paddedRowsG1(n);
    const bytes = std.math.cast(c_int, @as(i64, pad) * (d + 4)) orelse return error.TensorShape;
    cfg.grid[0] = std.math.mul(c_int, pad, cfg.group[0]) catch return error.TensorShape;
    try cfg.addOutput(&.{bytes}, .int8);
    const buf = try api.launch1(k, inputs, cfg);
    defer api.free(buf);
    const q = try api.slice(buf, &.{0}, &.{pad * d}, &.{1});
    defer api.free(q);
    const scales = try api.slice(buf, &.{pad * d}, &.{bytes}, &.{1});
    defer api.free(scales);
    const t = try core.take(scales);
    defer core.release(t);
    const xs = core.handle(try api.ops_mod.reinterpret(t, .float32));
    defer api.free(xs);
    const xq = try api.reshape(q, &.{ 1, pad, d });
    errdefer api.free(xq);
    return .{ .xq = xq, .xs = try api.reshape(xs, &.{ 1, pad }), .batch = 1, .rows = n, .rpad = pad, .k = d };
}

pub fn activateScaledQuantized(x: A, clamp_scale: f32) !fast6.QuantizedActivation {
    const dims = api.getShape(x);
    if (dims.len != 2 or api.dtype(x) != .bfloat16 or !(clamp_scale > 0) or !std.math.isFinite(clamp_scale)) return error.TensorShape;
    const d = dims[1];
    const threads: c_int = if (d <= 4096) 256 else if (d <= 8192) 512 else 1024;
    var cfg: api.KernelConfig = .{ .grid = .{ 1, 1, 1 }, .group = .{ threads, 1, 1 } };
    try cfg.addTemplate("ROTATE", .{ .boolean = true });
    try cfg.addTemplate("CLAMP", .{ .int = @bitCast(clamp_scale) });
    try cfg.addTemplate("D", .{ .int = d });
    return launchQuantized(try kernel(specs[0]), &.{x}, &cfg, dims[0], d);
}

pub const activation_source =
    \\const uint i = thread_position_in_grid.x;
    \\const float sc = as_type<float>(CLAMP);
    \\if constexpr (sizeof(*out) == 1) {
    \\  uint row = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
    \\  uint threads = threads_per_threadgroup.x;
    \\  threadgroup float maxima[32];
    \\  float4 rot[5] = {};
    \\  #pragma unroll
    \\  for (uint j=0; j<5; ++j) {
    \\    uint col = (tid + j*threads)*4;
    \\    if (row >= uint(x_shape[0]) || col >= uint(D)) continue;
    \\    float4 v = float4(*(const device bfloat4*)(x + row*D + col));
    \\    float4 c = sc * precise::tanh(v / sc);
    \\    bfloat4 raw = bfloat4(select(c*c, float4(0.f), c < 0.f));
    \\    rot[j] = rotate_f32(raw, col, thread_index_in_simdgroup);
    \\  }
    \\  store_a8(rot, (device char*)out, row, threads_per_grid.x/threads, D, tid, threads, maxima);
    \\} else if (ROTATE) {
    \\  const uint off = thread_position_in_grid.y * threads_per_grid.x + i;
    \\  float4 v = float4(reinterpret_cast<const device bfloat4*>(x)[off]);
    \\  float4 c = sc * precise::tanh(v / sc);
    \\  bfloat4 raw = bfloat4(select(c*c, float4(0.f), c < 0.f));
    \\  reinterpret_cast<device bfloat4*>(out)[off] = rotate_bf16(raw, i*4, thread_index_in_simdgroup);
    \\} else if (D == 8) {
    \\  if ((((reinterpret_cast<size_t>(x) | reinterpret_cast<size_t>(out)) & 15u) == 0u)) {
    \\    const uint4 raw = reinterpret_cast<const device uint4*>(x)[i];
    \\    const bfloat4 v0 = as_type<bfloat4>(raw.xy);
    \\    const bfloat4 v1 = as_type<bfloat4>(raw.zw);
    \\    const float4 c0 = sc * precise::tanh(float4(v0) / sc);
    \\    const float4 c1 = sc * precise::tanh(float4(v1) / sc);
    \\    const bfloat4 o0 = bfloat4(select(c0 * c0, float4(0.f), c0 < 0.0f));
    \\    const bfloat4 o1 = bfloat4(select(c1 * c1, float4(0.f), c1 < 0.0f));
    \\    reinterpret_cast<device uint4*>(out)[i] = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
    \\  } else {
    \\    const size_t base = size_t(i) * 8u;
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0; j < 8u; ++j) {
    \\      const float c = sc * precise::tanh(float(x[base + j]) / sc);
    \\      out[base + j] = bfloat16_t(c < 0.0f ? 0.0f : c * c);
    \\    }
    \\  }
    \\} else {
    \\  const float c = sc * precise::tanh(float(x[i]) / sc);
    \\  out[i] = bfloat16_t(c < 0.0f ? 0.0f : c*c);
    \\}
;
pub const specs: []const custom.KernelSpec = &.{
    .{
        .header = producer_header,
        .name = "sushi_m5_relu2",
        .source = activation_source,
        .inputs = &.{input("x", .bfloat16)},
        .outputs = &producer_out,
        .params = &.{ producer_type, .{ .name = "D", .kind = .fc_int, .default_int = 0 }, .{ .name = "ROTATE", .kind = .fc_bool }, .{ .name = "CLAMP", .kind = .fc_int, .default_int = @bitCast(@as(f32, 16.0)) } },
    },
    .{
        .name = "sushi_m5_split_qkv",
        .inputs = &.{input("x", .bfloat16)},
        .outputs = &.{ output("q", .bfloat16), output("k", .bfloat16), output("v", .bfloat16) },
        .params = &.{.{ .name = "Q4", .kind = .fc_int }},
        .source =
        \\const uint c = thread_position_in_grid.x;
        \\const size_t t = thread_position_in_grid.y;
        \\const size_t q8 = size_t(uint(Q4) >> 1);
        \\const size_t stride8 = q8 + 64u;
        \\if ((((reinterpret_cast<size_t>(x) | reinterpret_cast<size_t>(q) | reinterpret_cast<size_t>(k) | reinterpret_cast<size_t>(v)) & 15u) == 0u)) {
        \\  const uint4 value = reinterpret_cast<const device uint4*>(x)[t * stride8 + c];
        \\  if (c < q8) reinterpret_cast<device uint4*>(q)[t * q8 + c] = value;
        \\  else if (c < q8 + 32u) reinterpret_cast<device uint4*>(k)[t * 32u + c - q8] = value;
        \\  else reinterpret_cast<device uint4*>(v)[t * 32u + c - q8 - 32u] = value;
        \\} else {
        \\  const size_t q1 = size_t(uint(Q4)) * 4u;
        \\  const size_t stride1 = q1 + 512u;
        \\  const size_t c1 = size_t(c) * 8u;
        \\  const device ushort* xs = reinterpret_cast<const device ushort*>(x) + t * stride1 + c1;
        \\  device ushort* dst = c1 < q1
        \\      ? reinterpret_cast<device ushort*>(q) + t * q1 + c1
        \\      : (c1 < q1 + 256u
        \\          ? reinterpret_cast<device ushort*>(k) + t * 256u + (c1 - q1)
        \\          : reinterpret_cast<device ushort*>(v) + t * 256u + (c1 - q1 - 256u));
        \\  #pragma clang loop unroll(full)
        \\  for (uint j = 0; j < 8u; ++j) dst[j] = xs[j];
        \\}
        ,
    },
    .{
        .name = "sushi_m5_linear_rows",
        .source = linear_rows_source,
        .inputs = &.{ input("x", .bfloat16), input("w", .bfloat16) },
        .outputs = &.{output("out", .bfloat16)},
        .params = &.{.{ .name = "ROWS", .kind = .fc_int }},
    },
    .{
        .name = "sushi_m5_mxfp8_rows",
        .source = mxfp8_rows_source,
        .inputs = &.{ input("x", .bfloat16), input("w", .uint8), input("scales", .uint8) },
        .outputs = &.{output("out", .bfloat16)},
        .params = &.{.{ .name = "ROWS", .kind = .fc_int }},
    },
    .{
        .name = "sushi_m5_linear_rows6",
        .source = linear_rows6_source,
        .inputs = &.{ input("x", .bfloat16), input("w0", .bfloat16), input("w1", .bfloat16), input("w2", .bfloat16), input("w3", .bfloat16), input("w4", .bfloat16), input("w5", .bfloat16) },
        .outputs = &.{ output("o0", .bfloat16), output("o1", .bfloat16), output("o2", .bfloat16), output("o3", .bfloat16), output("o4", .bfloat16), output("o5", .bfloat16) },
        .params = &.{.{ .name = "ROWS", .kind = .fc_int }},
    },
};

/// Rows `linearRows` takes in one launch.
pub const rows_max: c_int = 8;
/// Weight rows a SIMD group sums, and SIMD groups a threadgroup.
const rows_tm: c_int = 4;
const rows_nsg: c_int = 4;

/// GPUs without NAX: decode and verify rows (1 to `rows_max`) read a weight once, where the
/// stock product drops from its one-row GEMV to a tiled GEMM. Each lane sums fixed columns of a
/// weight row in FP32, so a row's bits do not depend on how many rows share the launch.
const rows_constants =
    \\using B4 = metal::vec<bfloat16_t, 4>;
++ std.fmt.comptimePrint("constexpr int MAX_ROWS = {d};\nconstexpr int TM = {d};\nconstexpr int NSG = {d};\n", .{ rows_max, rows_tm, rows_nsg }) ++
    \\const int K = x_shape[1];
    \\const uint lane = thread_index_in_simdgroup;
    \\
;
const rows_prologue = rows_constants ++
    \\const int N = w_shape[0];
    \\const int n0 = (int(threadgroup_position_in_grid.x) * NSG + int(simdgroup_index_in_threadgroup)) * TM;
++ "\n" ++ rows_sums;

const rows_sums =
    \\if (n0 >= N) return;
    \\float acc[MAX_ROWS][TM];
    \\#pragma clang loop unroll(full)
    \\for (int t = 0; t < MAX_ROWS; ++t)
    \\  #pragma clang loop unroll(full)
    \\  for (int m = 0; m < TM; ++m) acc[t][m] = 0.0f;
    \\for (int c = int(lane) * 8; c < K; c += 256) {
    \\  float4 xa[MAX_ROWS], xb[MAX_ROWS];
    \\  #pragma clang loop unroll(full)
    \\  for (int t = 0; t < MAX_ROWS; ++t) {
    \\    if (t >= ROWS) break;
    \\    const device bfloat16_t* xr = x + size_t(t) * size_t(K) + size_t(c);
    \\    xa[t] = float4(*(const device B4*)xr);
    \\    xb[t] = float4(*(const device B4*)(xr + 4));
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int m = 0; m < TM; ++m) {
    \\    const size_t row = size_t(metal::min(n0 + m, N - 1));
;

const rows_epilogue =
    \\    #pragma clang loop unroll(full)
    \\    for (int t = 0; t < MAX_ROWS; ++t) {
    \\      if (t >= ROWS) break;
    \\      float s = acc[t][m];
    \\      s = metal::fma(wa.x, xa[t].x, s);
    \\      s = metal::fma(wa.y, xa[t].y, s);
    \\      s = metal::fma(wa.z, xa[t].z, s);
    \\      s = metal::fma(wa.w, xa[t].w, s);
    \\      s = metal::fma(wb.x, xb[t].x, s);
    \\      s = metal::fma(wb.y, xb[t].y, s);
    \\      s = metal::fma(wb.z, xb[t].z, s);
    \\      s = metal::fma(wb.w, xb[t].w, s);
    \\      acc[t][m] = s;
    \\    }
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int t = 0; t < MAX_ROWS; ++t) {
    \\  if (t >= ROWS) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int m = 0; m < TM; ++m) {
    \\    const float s = metal::simd_sum(acc[t][m]);
    \\    if (lane == 0u && n0 + m < N) out[size_t(t) * size_t(N) + size_t(n0 + m)] = OutT(s);
    \\  }
    \\}
;

const bf16_rows_body = rows_prologue ++
    \\    const float4 wa = float4(*(const device B4*)(w + row * size_t(K) + c));
    \\    const float4 wb = float4(*(const device B4*)(w + row * size_t(K) + c + 4));
++ "\n" ++ rows_epilogue;
pub const linear_rows_source = "using OutT = bfloat16_t;\n" ++ bf16_rows_body;

/// Weights `w0..w5` in one launch: the threadgroups run over their row tiles in turn, each row summed as
/// `linear_rows_source` sums it, so every output keeps the bits its own launch gives.
const projections_max = 6;
pub const linear_rows6_source = blk: {
    var pick: []const u8 = "int tile = int(threadgroup_position_in_grid.x);\n" ++
        "const device bfloat16_t* w = w0;\ndevice bfloat16_t* out = o0;\nint N = w0_shape[0];\n";
    for (1..projections_max) |i| pick = pick ++ std.fmt.comptimePrint(
        "if (tile >= (N + TM * NSG - 1) / (TM * NSG)) {{ tile -= (N + TM * NSG - 1) / (TM * NSG); w = w{d}; out = o{d}; N = w{d}_shape[0]; }}\n",
        .{ i, i, i },
    );
    break :blk "using OutT = bfloat16_t;\n" ++ rows_constants ++ pick ++
        "const int n0 = (tile * NSG + int(simdgroup_index_in_threadgroup)) * TM;\n" ++ rows_sums ++
        \\    const float4 wa = float4(*(const device B4*)(w + row * size_t(K) + c));
        \\    const float4 wb = float4(*(const device B4*)(w + row * size_t(K) + c + 4));
    ++ "\n" ++ rows_epilogue;
};
/// The same sums kept FP32 (the LM head's logits).
pub const linear_rows_f32_source = "using OutT = float;\n" ++ bf16_rows_body;

/// E4M3 codes with one E8M0 exponent per 32 columns, each weight decoded to its exact value
/// (`code * 2^(s - 127)`) before the same FP32 sums.
pub const mxfp8_rows_source = "using OutT = bfloat16_t;\n" ++ rows_prologue ++
    \\    const uint2 q = *(const device uint2*)(w + row * size_t(K) + c);
    \\    const uchar e = scales[row * size_t(K / 32) + size_t(c / 32)];
    \\    const float sc = (e == 255u) ? NAN : as_type<float>(e ? uint(e) << 23 : 0x00400000u);
    \\    const ushort4 lo = ushort4(q.x, q.x >> 8, q.x >> 16, q.x >> 24) & ushort4(0xff);
    \\    const ushort4 hi = ushort4(q.y, q.y >> 8, q.y >> 16, q.y >> 24) & ushort4(0xff);
    \\    const float max_bf16 = as_type<float>(0x7f7f0000u);
    \\    const float4 ua = select(float4(as_type<half4>(((lo & ushort4(0x7f)) << 7) | ((lo & ushort4(0x80)) << 8))) * 256.0f, float4(NAN), (lo & ushort4(0x7f)) == ushort4(0x7f));
    \\    const float4 ub = select(float4(as_type<half4>(((hi & ushort4(0x7f)) << 7) | ((hi & ushort4(0x80)) << 8))) * 256.0f, float4(NAN), (hi & ushort4(0x7f)) == ushort4(0x7f));
    \\    const float4 pa = ua * sc;
    \\    const float4 pb = ub * sc;
    \\    const float4 wa = select(clamp(pa, float4(-max_bf16), float4(max_bf16)), pa, isnan(pa));
    \\    const float4 wb = select(clamp(pb, float4(-max_bf16), float4(max_bf16)), pb, isnan(pb));
++ "\n" ++ rows_epilogue;

fn rowsKernelFits(x: A, w: A, w_dtype: api.Dtype) bool {
    const xs = api.getShape(x);
    const ws = api.getShape(w);
    return xs.len == 2 and ws.len == 2 and xs[0] >= 1 and xs[1] == ws[1] and @rem(xs[1], 8) == 0 and
        api.dtype(x) == .bfloat16 and api.dtype(w) == w_dtype and !@import("sushi_device").current().has(.matrix_g17);
}

fn rowsShape(x: A, w: A, w_dtype: api.Dtype) bool {
    return rowsKernelFits(x, w, w_dtype) and api.getShape(x)[0] <= rows_max;
}

/// BF16 `x [T, K]` and `w [N, K]` the rows kernels take in launches of `rows_max` rows.
pub fn rowsShapeAny(x: A, w: A) bool {
    return rowsKernelFits(x, w, .bfloat16);
}

pub fn rowsFit(x: A, w: A) bool {
    return rowsShape(x, w, .bfloat16);
}

/// `x [T, K] @ w [N, K]^T` as BF16 for `rowsFit` inputs: FP32 products and sums, one rounding.
pub fn linearRows(x: A, w: A) !A {
    return rowsLaunch(specs[2], &.{ x, w }, .bfloat16);
}

/// E4M3 codes `w [N, K]` with E8M0 `scales [N, K/32]`.
pub fn mxfp8RowsFit(x: A, w: A, scales: A) bool {
    if (!rowsShape(x, w, .uint8)) return false;
    const k = api.getShape(x)[1];
    return @rem(k, 32) == 0 and api.dtype(scales) == .uint8 and
        std.mem.eql(c_int, api.getShape(scales), &.{ api.getShape(w)[0], @divExact(k, 32) });
}

/// `linearRows` of `x` against six weights in one launch, for inputs each `rowsFit`.
pub fn linearRows6(x: A, ws: [projections_max]A) ![projections_max]A {
    const t = api.getShape(x)[0];
    const per_group = rows_tm * rows_nsg;
    var groups: c_int = 0;
    for (ws) |w| groups += @divTrunc(api.getShape(w)[0] + per_group - 1, per_group);
    var cfg: api.KernelConfig = .{ .grid = .{ groups * 32 * rows_nsg, 1, 1 }, .group = .{ 32 * rows_nsg, 1, 1 } };
    for (ws) |w| try cfg.addOutput(&.{ t, api.getShape(w)[0] }, .bfloat16);
    try cfg.addTemplate("ROWS", .{ .int = t });
    var inputs: [projections_max + 1]A = undefined;
    inputs[0] = x;
    @memcpy(inputs[1..], &ws);
    var out: [projections_max]A = undefined;
    try api.launch(try kernel(specs[4]), &inputs, &cfg, &out);
    return out;
}

/// `x [T, K] @ (codes * scale) [N, K]^T` as BF16 for `mxfp8RowsFit` inputs.
pub fn mxfp8Rows(x: A, w: A, scales: A) !A {
    return rowsLaunch(specs[3], &.{ x, w, scales }, .bfloat16);
}

/// Builds every row count's pipeline of the rows kernels (and `head`, their FP32-logits form) at load:
/// a verify, a copy round or a joined decode may reach any width up to `rows_max`.
pub fn warmRows(comptime head: custom.KernelSpec) !void {
    const k = 32;
    const w = try api.zeros(&.{ 4, k }, .bfloat16);
    defer api.free(w);
    if (!rowsShapeAny(w, w)) return;
    const codes = try api.zeros(&.{ 4, k }, .uint8);
    defer api.free(codes);
    const scales = try api.zeros(&.{ 4, 1 }, .uint8);
    defer api.free(scales);
    var t: c_int = 1;
    while (t <= rows_max) : (t += 1) {
        const x = try api.zeros(&.{ t, k }, .bfloat16);
        defer api.free(x);
        const a = try linearRows(x, w);
        defer api.free(a);
        const b = try mxfp8Rows(x, codes, scales);
        defer api.free(b);
        const c = try rowsLaunch(head, &.{ x, w }, .float32);
        defer api.free(c);
        const six = try linearRows6(x, @splat(w));
        defer for (six) |o| api.free(o);
        try api.evalAll(&.{ a, b, c, six[0] });
    }
}

pub fn rowsLaunch(comptime spec: custom.KernelSpec, inputs: []const A, out: api.Dtype) !A {
    const t = api.getShape(inputs[0])[0];
    const n = api.getShape(inputs[1])[0];
    const per_group = rows_tm * rows_nsg;
    var cfg: api.KernelConfig = .{ .grid = .{ @divTrunc(n + per_group - 1, per_group) * 32 * rows_nsg, 1, 1 }, .group = .{ 32 * rows_nsg, 1, 1 } };
    try cfg.addOutput(&.{ t, n }, out);
    try cfg.addTemplate("ROWS", .{ .int = t });
    return api.launch1(try kernel(spec), inputs, &cfg);
}

pub fn splitQkv(x: A) ![3]A {
    const shape = api.getShape(x);
    if (shape.len != 2 or shape[1] <= 512 or @rem(shape[1], 256) != 0) return error.TensorShape;
    const t = try rows(x, shape[1]);
    const q = shape[1] - 512;
    const width = @divExact(shape[1], 8);
    var cfg: api.KernelConfig = .{ .grid = .{ width, t, 1 }, .group = .{ @min(width, 64), 1, 1 } };
    try cfg.addTemplate("Q4", .{ .int = @divExact(q, 4) });
    try cfg.addOutput(&.{ t, q }, .bfloat16);
    try cfg.addOutput(&.{ t, 256 }, .bfloat16);
    try cfg.addOutput(&.{ t, 256 }, .bfloat16);
    return api.launch3(try kernel(specs[1]), &.{x}, &cfg);
}

pub fn activate(x: A) !A {
    return activateScaled(x, 16.0);
}

pub fn activateScaled(x: A, clamp_scale: f32) !A {
    return activateScaledRotated(x, clamp_scale, false);
}

pub fn activateScaledRotated(x: A, clamp_scale: f32, rotate: bool) !A {
    if (api.dtype(x) != .bfloat16 or api.size(x) == 0 or api.size(x) > std.math.maxInt(c_int) or !(clamp_scale > 0) or !std.math.isFinite(clamp_scale)) return error.TensorShape;
    const n: c_int = @intCast(api.size(x));
    var cfg: api.KernelConfig = .{ .grid = .{ n, 1, 1 }, .group = .{ @min(n, 256), 1, 1 } };
    if (rotate) {
        const dims = api.getShape(x);
        if (dims.len < 2) return error.TensorShape;
        const d = dims[dims.len - 1];
        if (d <= 0 or @rem(d, 128) != 0) return error.TensorShape;
        const groups = @divExact(d, 4);
        cfg.grid = .{ groups, @divExact(n, d), 1 };
        cfg.group = .{ @min(groups, 256), 1, 1 };
    } else if (@rem(n, 8) == 0) {
        const groups = @divExact(n, 8);
        cfg.grid = .{ groups, 1, 1 };
        cfg.group = .{ @min(groups, 256), 1, 1 };
        try cfg.addTemplate("D", .{ .int = 8 });
    }
    try cfg.addOutput(api.getShape(x), .bfloat16);
    try cfg.addTemplate("ROTATE", .{ .boolean = rotate });
    try cfg.addTemplate("CLAMP", .{ .int = @bitCast(clamp_scale) });
    return api.launch1(try kernel(specs[0]), &.{x}, &cfg);
}

pub const Weights = struct { w1: A, w2: A };
pub fn forward(x: A, w: Weights) !A {
    const h = try linear(x, w.w1);
    defer api.free(h);
    const y = try activate(h);
    defer api.free(y);
    return linear(y, w.w2);
}

pub fn bf(x: f32) f32 {
    if (!std.math.isFinite(x)) return x;
    const b: u32 = @bitCast(x);
    return @bitCast((b +% 0x7fff +% ((b >> 16) & 1)) & 0xffff0000);
}

pub fn activationRef(x: f32, routed: bool) f32 {
    return activationRefScaled(x, 16, routed);
}

pub fn activationRefScaled(x: f32, clamp_scale: f32, routed: bool) f32 {
    const c = clamp_scale * std.math.tanh(bf(x) / clamp_scale);
    if (c < 0) return 0;
    const y = if (routed) bf(c) else c;
    return bf(y * y);
}

pub fn linearRef(x: []const f32, w: []const f32, out: []f32) void {
    std.debug.assert(w.len == x.len * out.len);
    for (out, 0..) |*v, i| {
        var acc: f32 = 0;
        for (x, w[i * x.len ..][0..x.len]) |a, b| acc += bf(a) * bf(b);
        v.* = bf(acc);
    }
}
pub fn denseRef(x: []const f32, w1: []const f32, w2: []const f32, tmp: []f32, out: []f32) void {
    linearRef(x, w1, tmp);
    for (tmp) |*v| v.* = activationRef(v.*, false);
    linearRef(tmp, w2, out);
}

test "mistral5 dense square rounds once after tanh and square" {
    try std.testing.expectEqual(@as(f32, 0.99609375), activationRef(1, false));
    try std.testing.expectEqual(@as(f32, 0), activationRef(-4, false));
    try std.testing.expectEqual(@as(f32, 256), activationRef(200, false));
    var tmp: [2]f32 = undefined;
    var out: [1]f32 = undefined;
    denseRef(&.{1}, &.{ 1, -1 }, &.{ 2, 3 }, &tmp, &out);
    try std.testing.expectEqual(@as(f32, 1.9921875), out[0]);
}

test "mistral5 FAST6 projection splits DSA rows bit exactly" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    var data: [2][1024]u16 = undefined;
    for (&data, 0..) |*row, t| for (row, 0..) |*v, c| {
        v.* = @intCast(t * 1024 + c);
    };
    const x = try api.newData(&data, &.{ 2, 1024 }, .bfloat16);
    defer api.free(x);
    const out = try splitQkv(x);
    defer for (out) |a| api.free(a);
    for (out, [_]usize{ 0, 512, 768 }, [_]usize{ 512, 256, 256 }) |a, start, width| {
        const values = try api.data(u16, a);
        for (&data, 0..) |*row, t| try std.testing.expectEqualSlices(u16, row[start..][0..width], values[t * width ..][0..width]);
    }
}

test "mistral5 splitQkv handles aligned and unaligned contiguous offsets" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const total = 2 * 1024;
    var backing: [total + 4]u16 = undefined;
    for (&backing, 0..) |*v, i| v.* = @intCast((i * 13 + 7) & 0x7fff);
    const flat = try api.newData(&backing, &.{backing.len}, .bfloat16);
    defer api.free(flat);
    for ([_]c_int{ 0, 1, 2, 4 }) |off| {
        const view = try api.slice(flat, &.{off}, &.{off + total}, &.{1});
        defer api.free(view);
        const x = try api.reshape(view, &.{ 2, 1024 });
        defer api.free(x);
        const out = try splitQkv(x);
        defer for (out) |a| api.free(a);
        const off_u: usize = @intCast(off);
        for (out, [_]usize{ 0, 512, 768 }, [_]usize{ 512, 256, 256 }) |a, start, width| {
            const values = try api.data(u16, a);
            for (0..2) |t| {
                const row_start = off_u + t * 1024 + start;
                try std.testing.expectEqualSlices(u16, backing[row_start..][0..width], values[t * width ..][0..width]);
            }
        }
    }
}

test "mistral5 activateScaled D=8 matches scalar kernel on aligned and offset views" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const clamp_scale: f32 = 7.5;
    inline for (.{ 64, 67 }) |n| {
        var backing: [n + 4]f32 = undefined;
        for (&backing, 0..) |*v, i| v.* = (@as(f32, @floatFromInt((i * 37) % 521)) - 260) / 31;
        const f = try api.newData(&backing, &.{backing.len}, .float32);
        defer api.free(f);
        const flat = try api.astype(f, .bfloat16);
        defer api.free(flat);
        for ([_]c_int{ 0, 1, 2, 4 }) |off| {
            const x = try api.slice(flat, &.{off}, &.{off + n}, &.{1});
            defer api.free(x);
            const got = try activateScaled(x, clamp_scale);
            defer api.free(got);
            var cfg: api.KernelConfig = .{ .grid = .{ n, 1, 1 }, .group = .{ @min(n, 256), 1, 1 } };
            try cfg.addOutput(&.{n}, .bfloat16);
            try cfg.addTemplate("ROTATE", .{ .boolean = false });
            try cfg.addTemplate("D", .{ .int = 0 });
            try cfg.addTemplate("CLAMP", .{ .int = @bitCast(clamp_scale) });
            const want = try api.launch1(try kernel(specs[0]), &.{x}, &cfg);
            defer api.free(want);
            try std.testing.expectEqualSlices(u16, try api.data(u16, want), try api.data(u16, got));
        }
    }
}

pub fn expectRotation(plain: A, fused: A) !void {
    const expected = try @import("../fast8_dense.zig").rotateA16Rows(api.stream(), plain);
    defer api.free(expected);
    try std.testing.expectEqualSlices(u16, try api.data(u16, expected), try api.data(u16, fused));
}

test "mistral5 activate H128 matches standalone Fast8 on Nano and Flash" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    inline for (.{ 3, 7 }) |t| {
        inline for (.{ 2048, 3072, 5632, 16896, 17024 }) |d| {
            var data: [t * d]f32 = undefined;
            for (&data, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i * 37 % 521)) - 260) / 31;
            const f = try api.newData(&data, &.{ t, d }, .float32);
            defer api.free(f);
            const x = try api.astype(f, .bfloat16);
            defer api.free(x);
            const plain = try activateScaled(x, 7.5);
            defer api.free(plain);
            const fused = try activateScaledRotated(x, 7.5, true);
            defer api.free(fused);
            try expectRotation(plain, fused);
        }
    }
}

test "Fast6 producer accepts packed A8 output with H128 width" {
    var resolved: custom.Resolved = undefined;
    try std.testing.expect(custom.resolveSpecs(specs, "sushi_m5_relu2", &.{.{ .name = "x", .dtype = .bfloat16 }}, &.{.int8}, &.{
        .{ .name = "ROTATE", .value = .{ .boolean = true } },
        .{ .name = "D", .value = .{ .int = 16896 } },
    }, &resolved));
}

test "mistral5 rows kernels match the stock products and give a row the same bits alone" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const k = 320;
    const n = 37;
    const t = rows_max;
    var rng = std.Random.DefaultPrng.init(29);
    const r = rng.random();
    var xs: [t * k]u16 = undefined;
    var wb: [n * k]u16 = undefined;
    var codes: [n * k]u8 = undefined;
    var sc: [n * k / 32]u8 = undefined;
    for (&xs) |*b| b.* = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt(r.int(i8))) / 32)) >> 16);
    for (&wb) |*b| b.* = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt(r.int(i8))) / 64)) >> 16);
    for (&codes) |*c| c.* = r.int(u8) & 0xf7;
    for (&sc) |*e| e.* = 118 + r.uintLessThan(u8, 6);
    const x = try api.newData(&xs, &.{ t, k }, .bfloat16);
    defer api.free(x);
    const w = try api.newData(&wb, &.{ n, k }, .bfloat16);
    defer api.free(w);
    const q = try api.newData(&codes, &.{ n, k }, .uint8);
    defer api.free(q);
    const s = try api.newData(&sc, &.{ n, k / 32 }, .uint8);
    defer api.free(s);
    const qt = try core.take(q);
    defer core.release(qt);
    const qw = core.handle(try api.ops_mod.reinterpret(qt, .uint32));
    defer api.free(qw);
    const pairs = [_][2]A{
        .{ try linearRows(x, w), try stockLinear(x, w) },
        .{ try mxfp8Rows(x, q, s), try api.quantizedMatmul(x, qw, s, api.none, true, 32, 8, .mxfp8) },
    };
    defer for (pairs) |p| for (p) |a| api.free(a);
    for (pairs, 0..) |p, which| {
        const got = try api.data(u16, p[0]);
        const want = try api.data(u16, p[1]);
        for (got, want) |g, h| {
            const gf: f32 = @bitCast(@as(u32, g) << 16);
            const hf: f32 = @bitCast(@as(u32, h) << 16);
            try std.testing.expect(@abs(gf - hf) <= 1e-2 * @max(1, @abs(hf)));
        }
        for (0..t) |row| {
            const xr = try api.newData(xs[row * k ..][0..k], &.{ 1, k }, .bfloat16);
            defer api.free(xr);
            const one = if (which == 0) try linearRows(xr, w) else try mxfp8Rows(xr, q, s);
            defer api.free(one);
            try std.testing.expectEqualSlices(u16, got[row * n ..][0..n], try api.data(u16, one));
        }
    }
    // Six weights of uneven heights in one launch keep each weight's own bits, at every row count.
    var ws: [6]A = undefined;
    for (&ws, [_]c_int{ 37, 1, 16, 5, 33, 24 }) |*dst, rows_n| dst.* = try api.slice(w, &.{ 0, 0 }, &.{ rows_n, k }, &.{ 1, 1 });
    defer for (ws) |a| api.free(a);
    for ([_]c_int{ 1, 3, rows_max }) |rows_t| {
        const xt = try api.slice(x, &.{ 0, 0 }, &.{ rows_t, k }, &.{ 1, 1 });
        defer api.free(xt);
        const six = try linearRows6(xt, ws);
        defer for (six) |a| api.free(a);
        for (ws, six) |wi, got| {
            const want = try linearRows(xt, wi);
            defer api.free(want);
            try std.testing.expectEqualSlices(u16, try api.data(u16, want), try api.data(u16, got));
        }
    }
}
