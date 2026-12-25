const std = @import("std");
const mlx = @import("tensor.zig");
const log = @import("log.zig");
const testing = std.testing;
const prefill_plan = @import("prefill_plan.zig");
const rep_stage = @import("rep_stage.zig");

const settings_resolve = @import("settings_resolve.zig");
const expectError = @import("test_expect.zig").expectError;
const naxAvailable = @import("nax_gate.zig").verifyQmmNaxAvailable;
const MAX_BATCH_ROWS = @import("kv_cache.zig").MAX_BATCH_ROWS;

var kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
/// The NAX up projection with the mix in its epilogue (`upMix`), built once.
var upmix_kernel: ?mlx.mlx_fast_metal_kernel = null;
/// One a side: an array belongs to the side that made it (1 the engine's, 0 MLX's).
/// Backed by `sushi_trellis.side_cache.hc_sigmoid_cell` (owned by `trellis.o`) so pre-warming
/// from `qwen4.o` (`qwen4_plan.prepareSharedCaches`) shares the exact table read in `qwen4_forward.o`.
const sigmoid_tables_cell = @import("sushi_trellis").side_cache.hc_sigmoid_cell;
var announced = false;
var upmix_announced = false;

// Include the final remainder that the chunker may merge into the widest chunk rung.
pub const max_seq: c_int = @as(c_int, @intCast(settings_resolve.max_chunk_rung)) + @as(c_int, @intCast(prefill_plan.TAIL_MERGE_MAX)) - 1;

pub fn eligible(batch: c_int, seq: c_int, hc: u32, hidden: u32, inject: mlx.mlx_array, dtype: mlx.mlx_dtype) bool {
    return inject.ctx != null and dtype == .bfloat16 and mlx.mlx_array_dtype(inject) == .bfloat16 and geometry(batch, seq) and hc >= 1 and hc <= 8 and hidden >= 128 and hidden <= 4096 and hidden % 128 == 0;
}

fn geometry(batch: c_int, seq: c_int) bool {
    // Batched-decode admission (mlx-serve #1673): B=17..64 S=1 rows ride the same
    // norm/mix kernels on NAX; non-NAX keeps the prefill geometry below.
    if (seq == 1) return naxAvailable() and batch > 16 and batch <= MAX_BATCH_ROWS;
    return batch >= 1 and batch <= 2 and seq > 16 and seq <= @divTrunc(max_seq, batch);
}

pub const Pending = struct { out: mlx.mlx_array, inj: mlx.mlx_array };
pub const Norm = struct {
    normalized: mlx.mlx_array,
    raw_inject: mlx.mlx_array,
    stream: mlx.mlx_array,

    pub fn deinit(self: Norm) void {
        _ = mlx.mlx_array_free(self.normalized);
        _ = mlx.mlx_array_free(self.raw_inject);
        _ = mlx.mlx_array_free(self.stream);
    }
};

fn getKernel(which: usize) !mlx.mlx_fast_metal_kernel {
    if (kernels[which]) |k| return k;
    const ni = [_][*:0]const u8{ "x", "w", "eps", "wo", "wi" };
    const no = [_][*:0]const u8{ "normed", "stream" };
    const mi = [_][*:0]const u8{ "up", "normed", "sigtab", "rows" };
    const mo = [_][*:0]const u8{"out"};
    const ins = if (which == 0) mlx.mlx_vector_string_new_data(&ni, ni.len) else mlx.mlx_vector_string_new_data(&mi, mi.len);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = if (which == 0) mlx.mlx_vector_string_new_data(&no, no.len) else mlx.mlx_vector_string_new_data(&mo, mo.len);
    defer _ = mlx.mlx_vector_string_free(outs);
    const k = mlx.mlx_fast_metal_kernel_new(if (which == 0) "sushi_hc_prefill_norm" else "sushi_hc_prefill_mix", ins, outs, if (which == 0) @embedFile("kernels/hc_prefill_norm.metal") else @embedFile("kernels/hc_prefill_mix.metal"), "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    kernels[which] = k;
    return k;
}

pub fn norm(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, iw: mlx.mlx_array, eps: mlx.mlx_array, batch: c_int, seq: c_int, pending: ?Pending) !?Norm {
    if (!geometry(batch, seq) or iw.ctx == null or eps.ctx == null) return null;
    const ws = mlx.getShape(w);
    if (ws.len != 2) return null;
    const hc = ws[0];
    const hidden = ws[1];
    if (hc < 1 or hc > 8 or hidden < 128 or hidden > 4096 or @mod(hidden, 128) != 0) return null;
    const width = hc * hidden;
    if (mlx.mlx_array_size(x) != @as(usize, @intCast(batch * seq * width)) or mlx.mlx_array_size(iw) != @as(usize, @intCast(width * hc))) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16 or mlx.mlx_array_dtype(iw) != .bfloat16) return null;
    if (pending) |p| if (mlx.mlx_array_dtype(p.out) != .bfloat16 or mlx.mlx_array_dtype(p.inj) != .bfloat16) return null;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const shape = [_]c_int{ batch, seq, hc, hidden };
    const xsh = if (pending != null) [_]c_int{ batch, seq, width } else [_]c_int{ 1, 1, 1 };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &xsh, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, batch * seq * hc * @divTrunc(hidden, 4), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @divTrunc(hidden, 4), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", hidden));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", hc));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WR", @intFromBool(pending != null)));
    const arrays = [_]mlx.mlx_array{ x, w, eps, if (pending) |p| p.out else x, if (pending) |p| p.inj else x };
    const ins = mlx.mlx_vector_array_new_data(&arrays, arrays.len);
    defer _ = mlx.mlx_vector_array_free(ins);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    {
        const rep = rep_stage.enter(.hc_prefill);
        defer rep.end();
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, try getKernel(0), ins, cfg, s));
    }
    var normalized = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(normalized);
    var stream = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(stream);
    try mlx.check(mlx.mlx_vector_array_get(&normalized, outs, 0));
    if (pending != null) try mlx.check(mlx.mlx_vector_array_get(&stream, outs, 1)) else try mlx.check(mlx.mlx_array_set(&stream, x));
    var raw = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(raw);
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, normalized, &[_]c_int{ batch, seq, width }, 3, s));
    // Preserve the native inject reduction order for near-boundary BF16 gates.
    try mlx.check(mlx.mlx_matmul(&raw, flat, iw, s));
    // Keep the prefill engagement visible after a short server readiness probe.
    if (!announced and seq >= 512) {
        announced = true;
        log.info("[hc-prefill] engaged: S={d} B={d} pending={} native_inject=true\n", .{ seq, batch, pending != null });
    }
    return .{ .normalized = normalized, .raw_inject = raw, .stream = stream };
}

// Use MLX sigmoid for every BF16 bit pattern, including rounding-boundary inputs.
pub fn sigmoidTable(s: mlx.mlx_stream) !mlx.mlx_array {
    const side: u1 = @intFromBool(mlx.engine.isStream(s));
    const cache = sigmoid_tables_cell.get();
    if (cache.get(side, {})) |table| return table;
    if (mlx.engine.dryOn() or (mlx.engine.isStream(s) and mlx.engine.planActive())) return error.CacheFillDry;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    var bits: [65536]u16 = undefined;
    for (&bits, 0..) |*v, i| v.* = @intCast(i);
    const x = try mlx.newData(&bits, &.{65536}, .bfloat16);
    defer _ = mlx.mlx_array_free(x);
    const table = blk: {
        var t = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(t);
        try mlx.check(mlx.mlx_sigmoid(&t, x, s));
        break :blk t;
    };
    return cache.put(side, {}, table);
}

pub fn mix(s: mlx.mlx_stream, up: mlx.mlx_array, normalized: mlx.mlx_array, batch: c_int, seq: c_int) !?mlx.mlx_array {
    if (!geometry(batch, seq) or mlx.mlx_array_dtype(up) != .bfloat16 or mlx.mlx_array_dtype(normalized) != .bfloat16) return null;
    const shape4 = mlx.getShape(normalized);
    if (shape4.len != 4) return null;
    const hc = shape4[2];
    const hidden = shape4[3];
    if (hc < 1 or hc > 8 or hidden < 128 or hidden > 4096 or @mod(hidden, 128) != 0) return null;
    const count = @as(usize, @intCast(batch * seq * hc * hidden));
    if (mlx.mlx_array_size(up) != count or mlx.mlx_array_size(normalized) != count) return null;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const shape = [_]c_int{ batch, seq, hidden };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, batch * seq * hidden, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", hc));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", hidden));
    const rows = try mlx.newInt(batch * seq);
    defer _ = mlx.mlx_array_free(rows);
    const ins = mlx.mlx_vector_array_new_data(&.{ up, normalized, try sigmoidTable(s), rows }, 4);
    defer _ = mlx.mlx_vector_array_free(ins);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    {
        const rep = rep_stage.enter(.hc_prefill);
        defer rep.end();
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, try getKernel(1), ins, cfg, s));
    }
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}

/// Whether MLX's quantized matmul takes its unsplit NAX tile loop at this shape (MLX splits K for few output tiles,
/// which sums in another order): only there does `upMix` reproduce its bits.
pub fn plainQmmNax(rows: c_int, n: c_int) bool {
    if (rows <= 64 or n <= 0) return false;
    const t64 = @divTrunc(n + 63, 64) * @divTrunc(rows + 63, 64);
    const t32 = @divTrunc(n + 31, 32) * @divTrunc(rows + 31, 32);
    return t64 >= 256 and @divTrunc(512, t32) <= 1;
}

/// The up projection with `mix` in its epilogue on the tensor units (4 streams, group 64): MLX's qmm_t_nax tile loop
/// in its K order, so the result is bit-equal to `qmatmul` then `mix` and the `[rows, 4 * hidden]` product is never
/// written. Null where MLX itself would take another kernel or the layout is not served.
pub fn upMix(s: mlx.mlx_stream, act: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, normalized: mlx.mlx_array, bits: u32, group: u32, batch: c_int, seq: c_int) !?mlx.mlx_array {
    const nax_gate = @import("nax_gate.zig");
    if (!mlx.streamIsGpu(s) or !geometry(batch, seq) or !nax_gate.verifyQmmNaxAvailable() or !nax_gate.qsaNaxOsOk()) return null;
    if (group != 64 or (bits != 4 and bits != 5 and bits != 6 and bits != 8) or bi.ctx == null) return null;
    const n4 = mlx.getShape(normalized);
    const as = mlx.getShape(act);
    if (n4.len != 4 or n4[0] != batch or n4[1] != seq or n4[2] != 4 or as.len < 2) return null;
    const hidden = n4[3];
    const r = as[as.len - 1];
    const rows = batch * seq;
    if (hidden <= 0 or r <= 0 or @mod(hidden, 16) != 0 or @mod(r, 64) != 0 or mlx.mlx_array_size(act) != @as(usize, @intCast(rows * r))) return null;
    if (!plainQmmNax(rows, 4 * hidden)) return null;
    if (mlx.mlx_array_dtype(act) != .bfloat16 or mlx.mlx_array_dtype(normalized) != .bfloat16 or mlx.mlx_array_dtype(w) != .uint32 or
        mlx.mlx_array_dtype(sc) != .bfloat16 or mlx.mlx_array_dtype(bi) != .bfloat16) return null;
    const ws = mlx.getShape(w);
    const ss = mlx.getShape(sc);
    const bs = mlx.getShape(bi);
    if (ws.len != 2 or ws[0] != 4 * hidden or @as(i64, ws[1]) * 32 != @as(i64, r) * bits or
        ss.len != 2 or ss[0] != 4 * hidden or ss[1] != @divExact(r, 64) or
        bs.len != 2 or bs[0] != ss[0] or bs[1] != ss[1]) return null;
    if (upmix_kernel == null) {
        const ins = [_][*:0]const u8{ "act", "w", "scales", "biases", "xn", "sigtab" };
        const outs = [_][*:0]const u8{"mixed"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("sushi_hc_prefill_upmix", iv, ov, @embedFile("kernels/hc_prefill_upmix.metal"), @embedFile("kernels/hc_prefill_nax_header.metal"), true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        upmix_kernel = k;
    }
    var a2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a2);
    try mlx.check(mlx.mlx_reshape(&a2, act, &[_]c_int{ rows, r }, 2, s));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, seq, hidden }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128 * @divExact(hidden, 16), @divTrunc(rows + 63, 64), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(bits)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", r));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", hidden));
    const ins = mlx.mlx_vector_array_new_data(&.{ a2, w, sc, bi, normalized, try sigmoidTable(s) }, 6);
    defer _ = mlx.mlx_vector_array_free(ins);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, upmix_kernel.?, ins, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    if (!upmix_announced and seq >= 512) {
        upmix_announced = true;
        log.info("[hc-prefill] up+mix NAX engaged: S={d} H={d} R={d} bits={d}\n", .{ seq, hidden, r, bits });
    }
    return out;
}

test "hc prefill up+mix: bit-equal to the quantized up projection then the mix, declines off its shapes" {
    try testing.expect(!plainQmmNax(65, 0));
    try testing.expect(!plainQmmNax(64, 8192));
    try testing.expect(plainQmmNax(65, 8192));
    try testing.expect(plainQmmNax(65, 10240));
    try mlx.requireGpu();
    const nax_gate = @import("nax_gate.zig");
    if (!nax_gate.verifyQmmNaxAvailable() or !nax_gate.qsaNaxOsOk()) return error.SkipZigTest;
    const rand = @import("test_support.zig").attn256RandBf16;
    const maxDiff = @import("test_support.zig").attn256MaxDiff;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x7e5d);
    const rnd = prng.random();
    // batch, seq, hidden, low rank, bits: Qwen4 (4x2048, 256) and Flash-Next (4x2560, 320) across 4/5/6/8-bit and batch=2.
    for ([_][5]c_int{ .{ 1, 65, 2048, 256, 8 }, .{ 1, 300, 2048, 256, 4 }, .{ 1, 129, 2560, 320, 5 }, .{ 2, 70, 2560, 320, 8 }, .{ 1, 1025, 2048, 256, 6 } }) |c| {
        const batch = c[0];
        const seq = c[1];
        const hidden = c[2];
        const r = c[3];
        const bits: u32 = @intCast(c[4]);
        const act = try rand(rnd, &.{ batch, seq, r }, s);
        defer _ = mlx.mlx_array_free(act);
        const normed = try rand(rnd, &.{ batch, seq, 4, hidden }, s);
        defer _ = mlx.mlx_array_free(normed);
        const wf = try rand(rnd, &.{ 4 * hidden, r }, s);
        defer _ = mlx.mlx_array_free(wf);
        var qv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(qv);
        try mlx.check(mlx.mlx_quantize(&qv, wf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
        var q: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
        defer for (q) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (&q, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, qv, i));
        var up = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up);
        try mlx.check(mlx.mlx_quantized_matmul(&up, act, q[0], q[1], q[2], true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(@intCast(bits)), "affine", s));
        var up4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up4);
        try mlx.check(mlx.mlx_reshape(&up4, up, &[_]c_int{ batch, seq, 4, hidden }, 4, s));
        const want = (try mix(s, up4, normed, batch, seq)).?;
        defer _ = mlx.mlx_array_free(want);
        const got = (try upMix(s, act, q[0], q[1], q[2], normed, bits, 64, batch, seq)) orelse return error.UpMixDeclined;
        defer _ = mlx.mlx_array_free(got);
        try testing.expectEqual(@as(f32, 0), try maxDiff(got, want, s));
        try testing.expect((try upMix(s, act, q[0], q[1], q[2], normed, bits, 32, batch, seq)) == null);
        // Non-NAX / mismatched normalized seq decline cleanly.
        try testing.expect((try upMix(s, act, q[0], q[1], q[2], normed, bits, 64, batch, seq + 1)) == null);
        const no_nax = @import("sushi_trellis").device.forceMatrix(false);
        defer no_nax.end();
        try testing.expect((try upMix(s, act, q[0], q[1], q[2], normed, bits, 64, batch, seq)) == null);
    }
}

test "hc prefill: unsupported configuration and coalesced chunk bounds decline" {
    const hp = @import("hc_prefill.zig");
    const inject = mlx.mlx_array_new_data(&[_]u16{0}, &.{1}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(inject);
    const half_max: c_int = @divTrunc(hp.max_seq, 2);
    try testing.expect(hp.eligible(2, half_max, 4, 128, inject, .bfloat16));
    try testing.expect(!hp.eligible(2, half_max + 1, 4, 128, inject, .bfloat16));
    try testing.expect(hp.eligible(1, hp.max_seq, 4, 2560, inject, .bfloat16));
    // Batched-decode admission: B=32/64 S=1 ride on NAX only; B=16 S=1 and B=65 never.
    const nax = @import("nax_gate.zig").verifyQmmNaxAvailable();
    try testing.expectEqual(nax, hp.eligible(32, 1, 4, 2048, inject, .bfloat16));
    try testing.expectEqual(nax, hp.eligible(64, 1, 4, 2048, inject, .bfloat16));
    try testing.expect(!hp.eligible(16, 1, 4, 2048, inject, .bfloat16));
    try testing.expect(!hp.eligible(65, 1, 4, 2048, inject, .bfloat16));
    for ([_][4]u32{ .{ 0, 17, 4, 2560 }, .{ 3, 17, 4, 2560 }, .{ 1, 16, 4, 2560 }, .{ 1, @intCast(hp.max_seq + 1), 4, 2560 }, .{ 1, 17, 0, 2560 }, .{ 1, 17, 9, 2560 }, .{ 1, 17, 4, 64 }, .{ 1, 17, 4, 4097 }, .{ 1, 17, 4, 129 } }) |shape| {
        try testing.expect(!hp.eligible(@intCast(shape[0]), @intCast(shape[1]), shape[2], shape[3], inject, .bfloat16));
    }
    try testing.expectEqual(@as(usize, @intCast(hp.max_seq)), prefill_plan.nextChunkEnd(0, @intCast(hp.max_seq), settings_resolve.max_chunk_rung, false, 0, 0, true));
}

test "hc prefill: B=32 and B=64 S=1 batched decode match unfused hcGroupNorm + mix on NAX" {
    try mlx.requireGpu();
    const nax_gate = @import("nax_gate.zig");
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const hp = @import("hc_prefill.zig");
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x64B1);
    const rnd = prng.random();
    const rand = @import("test_support.zig").attn256RandBf16;
    const maxDiff = @import("test_support.zig").attn256MaxDiff;
    const HC: c_int = 4;
    const H: c_int = 128;
    const nw = try rand(rnd, &.{ HC, H }, s);
    defer _ = mlx.mlx_array_free(nw);
    const iw = try rand(rnd, &.{ HC * H, HC }, s);
    defer _ = mlx.mlx_array_free(iw);
    const eps = try mlx.newFloat(1e-6);
    defer _ = mlx.mlx_array_free(eps);
    for ([_]c_int{ 32, 64 }) |B| {
        const x = try rand(rnd, &.{ B, 1, HC * H }, s);
        defer _ = mlx.mlx_array_free(x);
        const up = try rand(rnd, &.{ B, 1, HC * H }, s);
        defer _ = mlx.mlx_array_free(up);
        var normed = (try hp.norm(s, x, nw, iw, eps, B, 1, null)) orelse return error.HcPrefillDeclined;
        defer normed.deinit();
        const mixed = (try hp.mix(s, up, normed.normalized, B, 1)) orelse return error.HcPrefillDeclined;
        defer _ = mlx.mlx_array_free(mixed);
        var x4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x4);
        try mlx.check(mlx.mlx_reshape(&x4, x, &.{ B, 1, HC, H }, 4, s));
        var ones = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ones);
        try mlx.check(mlx.mlx_ones(&ones, &.{H}, 1, .bfloat16, s));
        var n_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(n_ref);
        try mlx.check(mlx.mlx_fast_rms_norm(&n_ref, x4, ones, 1e-6, s));
        var nw_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(nw_ref);
        try mlx.check(mlx.mlx_multiply(&nw_ref, n_ref, nw, s));
        try testing.expect((try maxDiff(normed.normalized, nw_ref, s)) <= 0.0625);
        var up4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up4);
        try mlx.check(mlx.mlx_reshape(&up4, up, &.{ B, 1, HC, H }, 4, s));
        var sig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sig);
        try mlx.check(mlx.mlx_sigmoid(&sig, up4, s));
        var prod = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prod);
        try mlx.check(mlx.mlx_multiply(&prod, sig, normed.normalized, s));
        var ref_mix = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_mix);
        try mlx.check(mlx.mlx_mean_axis(&ref_mix, prod, 2, false, s));
        try testing.expect((try maxDiff(mixed, ref_mix, s)) <= 0.0625);
    }
}

test "hc_prefill: sigmoidTable refuses active arena miss without double-free or capture" {
    try mlx.requireGpu();
    const core = @import("tensor/core.zig");
    const side_cache = @import("sushi_trellis").side_cache;
    const was = mlx.engine.enabled;
    mlx.engine.enable();
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    side_cache.dropAll(1);
    const dr0 = core.doubleReleases();
    {
        try core.beginNarrow();
        errdefer core.abortNarrow();
        try expectError(error.CacheFillDry, sigmoidTable(s));
        try testing.expect(side_cache.hc_sigmoid_cell.get().get(1, {}) == null);
        try core.endNarrow();
    }
    try testing.expectEqual(dr0, core.doubleReleases());
}
