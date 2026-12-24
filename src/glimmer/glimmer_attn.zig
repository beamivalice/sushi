//! Precompiled Metal 4 kernel launchers for Muse-Glimmer-1.5:
//! - RMSNorm (weightless / centered 1+w / standard w) & fused post-norm residual add
//! - Fused QK-norm + asymmetric Q*3.87 + optional half-split RoPE
//! - Gated output multiply, SwiGLU, FP32 logit softcap
//! - Hybrid KV write & BD=128 GQA<=16 attention (M5 NAX + M1–M4 SIMD fallback + Split-K + chunked prefill budget)
const std = @import("std");
const api = @import("../tensor/api.zig");
const device = @import("sushi_device");
const nax_gate = @import("../nax_gate.zig");
const attn_kernels = @import("../attn_kernels.zig");
const qad_int4 = @import("../qad_int4.zig");
const types = @import("glimmer_types.zig");
const testing = std.testing;

pub const Arr = api.Arr;
pub const GlobalKvMode = types.GlobalKvMode;

/// Chunked prefill dispatch budget (prevents macOS IOGPU watchdog preemption on 128K–1M prefills).
pub const prefill_dispatch_budget: i64 = attn_kernels.ATTN_PD_NAX_DISPATCH_BUDGET;

var k_rmsnorm: ?api.Kernel = null;
var k_post_norm_add: ?api.Kernel = null;
var k_post_norm_add_rmsnorm: ?api.Kernel = null;
var k_post_norm_add_rmsnorm_quant_a8: ?api.Kernel = null;
var k_qknorm_rope: ?api.Kernel = null;
var k_qknorm_rope_kv_write: ?api.Kernel = null;
var k_swiglu: ?api.Kernel = null;
var k_swiglu_quant_a8: ?api.Kernel = null;
var k_softcap: ?api.Kernel = null;
var k_swa_write: ?api.Kernel = null;
var k_global_write: ?api.Kernel = null;
var k_attn_nax: ?api.Kernel = null;
var k_attn_simd: ?api.Kernel = null;
var k_attn_reduce: ?api.Kernel = null;
var k_kv_compact: ?api.Kernel = null;

fn getKernel(
    slot: *?api.Kernel,
    name: []const u8,
    ins: []const []const u8,
    outs: []const []const u8,
    shape_hint: []const u8,
) !api.Kernel {
    if (slot.*) |k| return k;
    const k = try api.createKernel(name, ins, outs, shape_hint, "", true, false);
    slot.* = k;
    return k;
}

pub fn naxAttnAvailable() bool {
    return device.current().has(.matrix_g17) and nax_gate.qsaNaxOsOk();
}

pub const NormMode = enum(i32) {
    weightless = 0,
    centered = 1,
    standard = 2,
};

pub fn rmsnorm(x: Arr, w: ?Arr, eps: f32, mode: NormMode) !Arr {
    const sh = api.getShape(x);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0 or @mod(sh[1], 4) != 0) return error.TensorShape;
    const eps_arr = try api.newData(&eps, &.{1}, .float32);
    defer api.free(eps_arr);
    const w_in = w orelse x;
    var cfg: api.KernelConfig = .{
        .grid = .{ 256, sh[0], 1 },
        .group = .{ 256, 1, 1 },
    };
    try cfg.addOutput(sh, .bfloat16);
    try cfg.addTemplate("MODE", .{ .int = @backingInt(mode) });
    const mk = try getKernel(&k_rmsnorm, "sushi_glimmer_rmsnorm", &.{ "x", "w", "eps_buf" }, &.{"out"}, "x_shape");
    return api.launch1(mk, &.{ x, w_in, eps_arr }, &cfg);
}

pub fn postNormAdd(res: Arr, sub: Arr, w: Arr, eps: f32) !Arr {
    const sh = api.getShape(sub);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0 or @mod(sh[1], 4) != 0) return error.TensorShape;
    const eps_arr = try api.newData(&eps, &.{1}, .float32);
    defer api.free(eps_arr);
    var cfg: api.KernelConfig = .{
        .grid = .{ 256, sh[0], 1 },
        .group = .{ 256, 1, 1 },
    };
    try cfg.addOutput(sh, .bfloat16);
    const mk = try getKernel(&k_post_norm_add, "sushi_glimmer_post_norm_add", &.{ "res", "sub", "w", "eps_buf" }, &.{"out"}, "sub_shape");
    return api.launch1(mk, &.{ res, sub, w, eps_arr }, &cfg);
}

/// Fused centered post-norm residual add (`w1`, `eps1`) + next centered RMSNorm (`w2`, `eps2`).
/// Returns `{ res_out, norm_out }` matching `postNormAdd` followed by `rmsnorm(..., .centered)`.
pub fn postNormAddRmsnorm(res: Arr, sub: Arr, w1: Arr, w2: Arr, eps1: f32, eps2: f32) ![2]Arr {
    const sh = api.getShape(sub);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0 or @mod(sh[1], 4) != 0) return error.TensorShape;
    const params = [_]f32{ eps1, eps2 };
    const p_arr = try api.newData(&params, &.{2}, .float32);
    defer api.free(p_arr);
    var cfg: api.KernelConfig = .{
        .grid = .{ 256, sh[0], 1 },
        .group = .{ 256, 1, 1 },
    };
    try cfg.addOutput(sh, .bfloat16);
    try cfg.addOutput(sh, .bfloat16);
    const mk = try getKernel(&k_post_norm_add_rmsnorm, "sushi_glimmer_post_norm_add_rmsnorm", &.{ "res", "sub", "w1", "w2", "params" }, &.{ "res_out", "norm_out" }, "sub_shape");
    return api.launch2(mk, &.{ res, sub, w1, w2, p_arr }, &cfg);
}

fn padRowsForW4A8(rows: c_int) !c_int {
    const pad_unit: i64 = if (rows > 32) 64 else 16;
    const padded = @divTrunc(@as(i64, rows) + pad_unit - 1, pad_unit) * pad_unit;
    return std.math.cast(c_int, padded) orelse return error.TensorShape;
}

pub const PostNormQuantResult = struct {
    res_out: Arr,
    qa: qad_int4.QuantizedAct,

    pub fn deinit(self: *PostNormQuantResult) void {
        api.free(self.res_out);
        self.res_out = api.none;
        self.qa.deinit();
    }
};

/// Fused centered post-norm residual add (`w1`, `eps1`) + next centered RMSNorm (`w2`, `eps2`)
/// + dynamic per-token symmetric INT8 quantization (`qad_int4.QuantizedAct`).
/// Eliminates writing and re-reading the intermediate BF16 `norm_out` tensor.
pub fn postNormAddRmsnormQuantA8(res: Arr, sub: Arr, w1: Arr, w2: Arr, eps1: f32, eps2: f32) !PostNormQuantResult {
    const sh = api.getShape(sub);
    const rsh = api.getShape(res);
    const w1sh = api.getShape(w1);
    const w2sh = api.getShape(w2);
    if (sh.len != 2 or rsh.len != 2 or w1sh.len != 1 or w2sh.len != 1 or
        sh[0] <= 0 or sh[1] <= 0 or rsh[0] != sh[0] or rsh[1] != sh[1] or
        w1sh[0] != sh[1] or w2sh[0] != sh[1] or
        @mod(sh[1], @as(c_int, qad_int4.GROUP_SIZE)) != 0) return error.TensorShape;
    if (api.dtype(res) != .bfloat16 or api.dtype(sub) != .bfloat16 or
        api.dtype(w1) != .bfloat16 or api.dtype(w2) != .bfloat16) return error.TensorDtype;
    const rows = sh[0];
    const d = sh[1];
    const rpad = try padRowsForW4A8(rows);
    const kg: c_int = @divExact(d, @as(c_int, qad_int4.GROUP_SIZE));
    const params = [_]f32{ eps1, eps2 };
    const p_arr = try api.newData(&params, &.{2}, .float32);
    defer api.free(p_arr);
    var cfg: api.KernelConfig = .{
        .grid = .{ 256, rpad, 1 },
        .group = .{ 256, 1, 1 },
    };
    try cfg.addOutput(sh, .bfloat16);
    try cfg.addOutput(&.{ rpad, d }, .int8);
    try cfg.addOutput(&.{rpad}, .float16);
    try cfg.addOutput(&.{ rpad, kg }, .float32);
    const mk = try getKernel(
        &k_post_norm_add_rmsnorm_quant_a8,
        "sushi_glimmer_post_norm_add_rmsnorm_quant_a8",
        &.{ "res", "sub", "w1", "w2", "params" },
        &.{ "res_out", "xq", "xs", "xsum" },
        "sub_shape",
    );
    var outs = [4]Arr{ api.none, api.none, api.none, api.none };
    try api.launch(mk, &.{ res, sub, w1, w2, p_arr }, &cfg, &outs);
    return .{
        .res_out = outs[0],
        .qa = .{
            .xq = outs[1],
            .xs = outs[2],
            .xsum = outs[3],
            .rows = rows,
            .rpad = rpad,
            .k = d,
        },
    };
}

pub fn qknormRope(q_in: Arr, k_in: Arr, positions: Arr, eps: f32, q_scale: f32, rope_theta: f32) ![2]Arr {
    const qsh = api.getShape(q_in);
    const ksh = api.getShape(k_in);
    if (qsh.len != 2 or ksh.len != 2 or qsh[0] != ksh[0] or qsh[0] <= 0) return error.TensorShape;
    if (@mod(qsh[1], 128) != 0 or @mod(ksh[1], 128) != 0) return error.TensorShape;
    const hq = @divExact(qsh[1], 128);
    const hkv = @divExact(ksh[1], 128);
    const do_rope = rope_theta > 0.0;
    const log_theta: f32 = if (do_rope) @floatCast(@log(@as(f64, rope_theta))) else 0.0;
    const params = [_]f32{ eps, q_scale, log_theta };
    const p_arr = try api.newData(&params, &.{3}, .float32);
    defer api.free(p_arr);

    var cfg: api.KernelConfig = .{
        .grid = .{ (hq + hkv) * 32, qsh[0], 1 },
        .group = .{ 32, 1, 1 },
    };
    try cfg.addOutput(qsh, .bfloat16);
    try cfg.addOutput(ksh, .bfloat16);
    try cfg.addTemplate("DO_ROPE", .{ .boolean = do_rope });
    const mk = try getKernel(&k_qknorm_rope, "sushi_glimmer_qknorm_rope", &.{ "q_in", "k_in", "positions", "params" }, &.{ "q_out", "k_out" }, "q_in_shape k_in_shape");
    return api.launch2(mk, &.{ q_in, k_in, positions, p_arr }, &cfg);
}

/// Shared destination buffer for writing multiple request slots' rotated Q rows directly
/// into one contiguous `[total_rows, H_q*128]` tensor without `k_rot` or `concat`.
pub const QSlot = struct {
    buf: Arr = api.none,
    total_rows: usize = 0,

    pub fn take(self: *QSlot) Arr {
        const out = self.buf;
        self.buf = api.none;
        return out;
    }
};

/// Fused QK-norm + asymmetric Q*q_scale + optional half-split RoPE + KV cache write.
/// Eliminates the intermediate `k_rot` buffer and merges `qknormRope` + `swaWrite`/`globalWrite`.
pub fn qknormRopeKvWrite(
    q_in: Arr,
    k_in: Arr,
    v_in: Arr,
    positions: Arr,
    cache: Arr,
    eps: f32,
    q_scale: f32,
    rope_theta: f32,
    is_swa: bool,
    ring_cap: u32,
    kv_mode: GlobalKvMode,
) !Arr {
    const qsh = api.getShape(q_in);
    if (qsh.len != 2 or qsh[0] <= 0) return error.TensorShape;
    var slot: QSlot = .{ .total_rows = @intCast(qsh[0]) };
    errdefer api.free(slot.buf);
    try qknormRopeKvWriteInto(q_in, k_in, v_in, positions, cache, eps, q_scale, rope_theta, is_swa, ring_cap, kv_mode, &slot, 0);
    return slot.take();
}

/// Fused QK-norm + Q*q_scale + optional RoPE + KV write, placing rotated Q rows directly into
/// `q_slot.buf[q_row_off..q_row_off+T]` (allocating `q_slot.buf` on the first call).
pub fn qknormRopeKvWriteInto(
    q_in: Arr,
    k_in: Arr,
    v_in: Arr,
    positions: Arr,
    cache: Arr,
    eps: f32,
    q_scale: f32,
    rope_theta: f32,
    is_swa: bool,
    ring_cap: u32,
    kv_mode: GlobalKvMode,
    q_slot: *QSlot,
    q_row_off: usize,
) !void {
    return qknormRopeKvWriteIntoEx(q_in, k_in, v_in, positions, 0, cache, eps, q_scale, rope_theta, is_swa, ring_cap, kv_mode, q_slot, q_row_off, false);
}

fn qknormRopeKvWriteIntoEx(
    q_in: Arr,
    k_in: Arr,
    v_in: Arr,
    positions: Arr,
    slot_pos_off: usize,
    cache: Arr,
    eps: f32,
    q_scale: f32,
    rope_theta: f32,
    is_swa: bool,
    ring_cap: u32,
    kv_mode: GlobalKvMode,
    q_slot: *QSlot,
    q_row_off: usize,
    in_place: bool,
) !void {
    const qsh = api.getShape(q_in);
    const ksh = api.getShape(k_in);
    const vsh = api.getShape(v_in);
    const psh = api.getShape(positions);
    const csh = api.getShape(cache);
    if (qsh.len != 2 or ksh.len != 2 or vsh.len != 2 or csh.len != 2 or psh.len != 1) return error.TensorShape;
    if (api.dtype(q_in) != .bfloat16 or api.dtype(k_in) != .bfloat16 or api.dtype(v_in) != .bfloat16) return error.TensorDtype;
    if (qsh[0] <= 0 or qsh[0] != ksh[0] or qsh[0] != vsh[0]) return error.TensorShape;
    const t_len: usize = @intCast(qsh[0]);
    const need_pos = std.math.add(usize, slot_pos_off, t_len) catch return error.TensorShape;
    const need_pos_c = std.math.cast(c_int, need_pos) orelse return error.TensorShape;
    if (psh[0] < need_pos_c) return error.TensorShape;
    if (ksh[1] <= 0 or ksh[1] != vsh[1] or @mod(qsh[1], 128) != 0 or @mod(ksh[1], 128) != 0) return error.TensorShape;
    if (q_slot.total_rows == 0 or q_row_off > q_slot.total_rows or t_len > q_slot.total_rows - q_row_off) return error.TensorShape;
    const hq = @divExact(qsh[1], 128);
    const hkv = @divExact(ksh[1], 128);
    if (is_swa) {
        if (ring_cap == 0 or ring_cap > @as(u32, @intCast(csh[0]))) return error.TensorShape;
        if (csh[1] != hkv * 512) return error.TensorShape;
    } else {
        const exp_rb: c_int = @intCast(kv_mode.rowBytes(@intCast(hkv), 128));
        if (csh[0] <= 0 or csh[1] != exp_rb) return error.TensorShape;
    }
    const do_rope = rope_theta > 0.0;
    const log_theta: f32 = if (do_rope) @floatCast(@log(@as(f64, rope_theta))) else 0.0;
    const params = [_]f32{ eps, q_scale, log_theta };
    const p_arr = try api.newData(&params, &.{3}, .float32);
    defer api.free(p_arr);
    const meta = [_]i32{
        if (is_swa) @intCast(ring_cap) else 0,
        std.math.cast(i32, q_row_off) orelse return error.TensorShape,
        std.math.cast(i32, slot_pos_off) orelse return error.TensorShape,
        hq,
    };
    const meta_arr = try api.newData(&meta, &.{4}, .int32);
    defer api.free(meta_arr);

    const q_out_shape = [2]c_int{ std.math.cast(c_int, q_slot.total_rows) orelse return error.TensorShape, qsh[1] };
    var cfg: api.KernelConfig = .{
        .grid = .{ (hq + hkv * 2) * 32, qsh[0], 1 },
        .group = .{ 32, 1, 1 },
    };
    try cfg.addOutput(&q_out_shape, .bfloat16);
    try cfg.addOutput(csh, .uint8);
    try cfg.addTemplate("DO_ROPE", .{ .boolean = do_rope });
    try cfg.addTemplate("IS_SWA", .{ .boolean = is_swa });
    try cfg.addTemplate("KV_MODE", .{ .int = if (is_swa) 0 else kv_mode.kernelMode() });
    try cfg.addTemplate("IN_PLACE", .{ .boolean = in_place });
    const mk = try getKernel(
        &k_qknorm_rope_kv_write,
        "sushi_glimmer_qknorm_rope_kv_write",
        &.{ "q_in", "k_in", "v_in", "positions", "params", "meta" },
        &.{ "q_out", "cache" },
        "k_in_shape",
    );
    if (q_slot.buf.ctx == null) {
        q_slot.buf = try api.zerosOnGpu(&q_out_shape, .bfloat16);
    }
    // When transforming `q_slot.buf` in-place, bind a dummy input (`k_in`) to `q_in` so `api.launchInPlace`
    // does not take a second store ref on `q_slot.buf` (which would defeat `core.sole` and force a GPU copy!).
    const q_in_bind = if (in_place) k_in else q_in;
    try api.launchInPlace(mk, &.{ q_in_bind, k_in, v_in, positions, p_arr, meta_arr }, &cfg, &.{ q_slot.buf, cache });
}

/// Fused QK-norm + asymmetric Q*q_scale + optional half-split RoPE + KV write,
/// transforming `q_in_out` in place (zero `zerosOnGpu` allocation and zero COW copy when caller owns `q_in_out`).
pub fn qknormRopeKvWriteInPlace(
    q_in_out: Arr,
    k_in: Arr,
    v_in: Arr,
    positions: Arr,
    cache: Arr,
    eps: f32,
    q_scale: f32,
    rope_theta: f32,
    is_swa: bool,
    ring_cap: u32,
    kv_mode: GlobalKvMode,
) !void {
    const qsh = api.getShape(q_in_out);
    if (qsh.len != 2 or qsh[0] <= 0) return error.TensorShape;
    var slot: QSlot = .{ .buf = q_in_out, .total_rows = @intCast(qsh[0]) };
    try qknormRopeKvWriteIntoEx(q_in_out, k_in, v_in, positions, 0, cache, eps, q_scale, rope_theta, is_swa, ring_cap, kv_mode, &slot, 0, true);
}

/// Fused in-place QK-norm + tree-depth RoPE + contiguous-slot KV write (`positions_2t = [rope_pos[0..T], slot_pos[0..T]]`).
/// Eliminates the 39 split `qknormRope` + `swaWrite` dispatches and 78 temp allocations on speculative tree verify.
pub fn qknormRopeKvWriteInPlaceTree(
    q_in_out: Arr,
    k_in: Arr,
    v_in: Arr,
    positions_2t: Arr,
    cache: Arr,
    eps: f32,
    q_scale: f32,
    rope_theta: f32,
    is_swa: bool,
    ring_cap: u32,
    kv_mode: GlobalKvMode,
) !void {
    const qsh = api.getShape(q_in_out);
    if (qsh.len != 2 or qsh[0] <= 0) return error.TensorShape;
    const t_len: usize = @intCast(qsh[0]);
    var slot: QSlot = .{ .buf = q_in_out, .total_rows = t_len };
    try qknormRopeKvWriteIntoEx(q_in_out, k_in, v_in, positions_2t, t_len, cache, eps, q_scale, rope_theta, is_swa, ring_cap, kv_mode, &slot, 0, true);
}

fn elemGrid4(n: usize) !struct { grid: [3]c_int, group: [3]c_int } {
    const groups4: i64 = std.math.cast(i64, (n +| 3) / 4) orelse return error.TensorShape;
    const tg: c_int = 256;
    const gx: c_int = std.math.cast(c_int, @divTrunc(groups4 + tg - 1, tg) * tg) orelse return error.TensorShape;
    return .{ .grid = .{ @max(gx, tg), 1, 1 }, .group = .{ tg, 1, 1 } };
}

fn elemGrid8(n: usize) !struct { grid: [3]c_int, group: [3]c_int } {
    const groups8: i64 = std.math.cast(i64, (n +| 7) / 8) orelse return error.TensorShape;
    const tg: c_int = 256;
    const gx: c_int = std.math.cast(c_int, @divTrunc(groups8 + tg - 1, tg) * tg) orelse return error.TensorShape;
    return .{ .grid = .{ @max(gx, tg), 1, 1 }, .group = .{ tg, 1, 1 } };
}

pub fn swiglu(gate: Arr, up: Arr) !Arr {
    const sh = api.getShape(gate);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0) return error.TensorShape;
    const g = try elemGrid8(api.size(gate));
    var cfg: api.KernelConfig = .{ .grid = g.grid, .group = g.group };
    try cfg.addOutput(sh, .bfloat16);
    const mk = try getKernel(&k_swiglu, "sushi_glimmer_swiglu", &.{ "gate", "up" }, &.{"out"}, "gate_shape");
    return api.launch1(mk, &.{ gate, up }, &cfg);
}

/// Fused SwiGLU (`silu(gate) * up`) + dynamic per-token symmetric INT8 quantization (`qad_int4.QuantizedAct`).
/// Eliminates the intermediate BF16 `mlp_act` DRAM round-trip before `mlp_down_proj`.
pub fn swigluQuantA8(gate: Arr, up: Arr) !qad_int4.QuantizedAct {
    const sh = api.getShape(gate);
    const ush = api.getShape(up);
    if (sh.len != 2 or ush.len != 2 or sh[0] <= 0 or sh[1] <= 0 or ush[0] != sh[0] or ush[1] != sh[1] or
        @mod(sh[1], @as(c_int, qad_int4.GROUP_SIZE)) != 0) return error.TensorShape;
    if (api.dtype(gate) != .bfloat16 or api.dtype(up) != .bfloat16) return error.TensorDtype;
    const rows = sh[0];
    const k = sh[1];
    const rpad = try padRowsForW4A8(rows);
    const kg: c_int = @divExact(k, @as(c_int, qad_int4.GROUP_SIZE));
    var cfg: api.KernelConfig = .{
        .grid = .{ 512, rpad, 1 },
        .group = .{ 512, 1, 1 },
    };
    try cfg.addOutput(&.{ rpad, k }, .int8);
    try cfg.addOutput(&.{rpad}, .float16);
    try cfg.addOutput(&.{ rpad, kg }, .float32);
    const mk = try getKernel(
        &k_swiglu_quant_a8,
        "sushi_glimmer_swiglu_quant_a8",
        &.{ "gate", "up" },
        &.{ "xq", "xs", "xsum" },
        "gate_shape",
    );
    const outs = try api.launch3(mk, &.{ gate, up }, &cfg);
    return .{
        .xq = outs[0],
        .xs = outs[1],
        .xsum = outs[2],
        .rows = rows,
        .rpad = rpad,
        .k = k,
    };
}

pub fn softcap(logits: Arr, output_multiplier: f32, cap: f32) !Arr {
    if (!(cap > 0.0) or !std.math.isFinite(cap) or !std.math.isFinite(output_multiplier)) {
        return error.InvalidGlimmerInput;
    }
    const sh = api.getShape(logits);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0) return error.TensorShape;
    const params = [_]f32{ output_multiplier / cap, cap };
    const p_arr = try api.newData(&params, &.{2}, .float32);
    defer api.free(p_arr);
    const g = try elemGrid4(api.size(logits));
    var cfg: api.KernelConfig = .{ .grid = g.grid, .group = g.group };
    try cfg.addOutput(sh, .float32);
    const mk = try getKernel(&k_softcap, "sushi_glimmer_softcap", &.{ "logits", "params" }, &.{"out"}, "logits_shape");
    return api.launch1(mk, &.{ logits, p_arr }, &cfg);
}

pub fn swaWrite(k: Arr, v: Arr, positions: Arr, cache: Arr) !void {
    const ksh = api.getShape(k);
    const vsh = api.getShape(v);
    const psh = api.getShape(positions);
    const csh = api.getShape(cache);
    if (ksh.len != 2 or vsh.len != 2 or csh.len != 2 or psh.len != 1) return error.TensorShape;
    if (ksh[0] <= 0 or ksh[1] <= 0 or @mod(ksh[1], 128) != 0) return error.TensorShape;
    if (vsh[0] != ksh[0] or vsh[1] != ksh[1] or psh[0] != ksh[0]) return error.TensorShape;
    const hkv = @divExact(ksh[1], 128);
    if (csh[0] <= 0 or csh[1] != hkv * 512) return error.TensorShape;
    const ring_meta = [_]i32{csh[0]};
    const meta_arr = try api.newData(&ring_meta, &.{1}, .int32);
    defer api.free(meta_arr);
    var cfg: api.KernelConfig = .{
        .grid = .{ hkv * 2 * 32, ksh[0], 1 },
        .group = .{ 32, 1, 1 },
    };
    try cfg.addOutput(csh, .uint8);
    const mk = try getKernel(&k_swa_write, "sushi_glimmer_swa_write", &.{ "k", "v", "positions", "meta" }, &.{"cache"}, "k_shape");
    try api.launchInPlace(mk, &.{ k, v, positions, meta_arr }, &cfg, &.{cache});
}

pub fn globalWrite(k: Arr, v: Arr, positions: Arr, cache: Arr, kv_mode: GlobalKvMode) !void {
    const ksh = api.getShape(k);
    const vsh = api.getShape(v);
    const psh = api.getShape(positions);
    const csh = api.getShape(cache);
    if (ksh.len != 2 or vsh.len != 2 or csh.len != 2 or psh.len != 1) return error.TensorShape;
    if (ksh[0] <= 0 or ksh[1] <= 0 or @mod(ksh[1], 128) != 0) return error.TensorShape;
    if (vsh[0] != ksh[0] or vsh[1] != ksh[1] or psh[0] != ksh[0]) return error.TensorShape;
    const hkv = @divExact(ksh[1], 128);
    const exp_rb: c_int = @intCast(kv_mode.rowBytes(@intCast(hkv), 128));
    if (csh[0] <= 0 or csh[1] != exp_rb) return error.TensorShape;
    var cfg: api.KernelConfig = .{
        .grid = .{ hkv * 2 * 32, ksh[0], 1 },
        .group = .{ 32, 1, 1 },
    };
    try cfg.addOutput(csh, .uint8);
    try cfg.addTemplate("KV_MODE", .{ .int = kv_mode.kernelMode() });
    const mk = try getKernel(&k_global_write, "sushi_glimmer_global_write", &.{ "k", "v", "positions" }, &.{"cache"}, "k_shape");
    try api.launchInPlace(mk, &.{ k, v, positions }, &cfg, &.{cache});
}

fn chooseSplits(q_len: c_int, max_k_len: i64, use_nax: bool) c_int {
    if (use_nax) {
        if (q_len > 32 or max_k_len < 512) return 1;
        if (q_len == 1) {
            // hkv=2: 32 splits -> 64 TGs (measured -11.5% SWA ctx=2008 & -18.4% Global I8 ctx=4983 vs 20 splits).
            if (max_k_len >= 1536) return 32;
            if (max_k_len >= 1024) return 16;
            return 8;
        }
        if (q_len <= 8) {
            if (max_k_len >= 4096) return 16;
            if (max_k_len >= 1024) return 8;
            return 4;
        }
        if (q_len <= 16) {
            if (max_k_len >= 8192) return 16;
            if (max_k_len >= 1024) return 8;
            return 4;
        }
        if (max_k_len >= 4096) return 4;
        if (max_k_len >= 1024) return 2;
        return 1;
    }
    // Non-NAX SIMD is GQA-16 packed (grid.x = hkv * gqa_tiles * splits * 128), matching NAX's
    // Split-K need for q_len=1..32 on hkv=2.
    if (q_len > 32 or max_k_len < 512) return 1;
    if (q_len == 1) {
        if (max_k_len >= 1536) return 32;
        if (max_k_len >= 1024) return 16;
        return 8;
    }
    if (q_len <= 16) {
        if (max_k_len >= 4096) return 16;
        if (max_k_len >= 1024) return 8;
        return 4;
    }
    if (max_k_len >= 4096) return 4;
    if (max_k_len >= 1024) return 2;
    return 1;
}

/// Shared destination buffer for writing multiple request slots' attention outputs directly
/// into one contiguous `[total_rows, H_q*128]` tensor without a trailing `concat`.
pub const OutSlot = struct {
    buf: Arr = api.none,
    total_rows: usize = 0,
    dummy_p: Arr = api.none,
    dummy_ml: Arr = api.none,

    pub fn deinit(self: *OutSlot) void {
        api.free(self.dummy_p);
        api.free(self.dummy_ml);
        self.dummy_p = api.none;
        self.dummy_ml = api.none;
    }

    pub fn take(self: *OutSlot) Arr {
        const out = self.buf;
        self.buf = api.none;
        return out;
    }
};

/// Dispatch work budget matching `attn_kernels.zig` units: `batch * H_q * q_len * k_span`.
fn dispatchBudget(use_nax: bool) i64 {
    return if (use_nax) attn_kernels.ATTN_PD_NAX_DISPATCH_BUDGET else attn_kernels.FUSED256_DEFAULT_DISPATCH_BUDGET;
}

fn maxRowsPerDispatch(hq: u32, max_k_span: i64, use_nax: bool) usize {
    const budget = dispatchBudget(use_nax);
    const work_per_row: i64 = @max(std.math.mul(i64, @as(i64, hq), max_k_span) catch budget, 1);
    return @intCast(@max(@divTrunc(budget, work_per_row), 1));
}

fn prefillChunkCount(total_t: usize, p0: usize, hq: u32, is_swa: bool, sliding_window: u32, use_nax: bool) usize {
    const end_pos: i64 = @intCast(std.math.add(usize, p0, total_t) catch return total_t);
    const max_k_span: i64 = if (is_swa and sliding_window > 0)
        @min(end_pos, @as(i64, sliding_window))
    else
        end_pos;
    const max_rows = maxRowsPerDispatch(hq, max_k_span, use_nax);
    return (total_t + max_rows - 1) / max_rows;
}

/// Computes attention over `q [T, H_q*128]` against `cache [cap, row_bytes] uint8` starting at `p0`.
/// Respects `ATTN_PD_NAX_DISPATCH_BUDGET` by chunking very long prefill dispatches along `T`.
pub fn attention(
    q: Arr,
    cache: Arr,
    p0: usize,
    n_kv_heads: u32,
    is_swa: bool,
    sliding_window: u32,
    ring_cap: u32,
    kv_mode: GlobalKvMode,
) !Arr {
    return attentionGated(q, null, cache, p0, n_kv_heads, is_swa, sliding_window, ring_cap, kv_mode);
}

/// Compacts accepted speculative tree KV slots `p0 + path[i]` -> `p0 + i` in-place.
/// `path` must be strictly increasing with `path[0] == 0`. No-op if already contiguous.
pub fn compactKv(cache: Arr, p0: usize, ring_cap: u32, path: []const u32) !void {
    if (path.len == 0) return;
    if (path.len > types.dflash2_max_block or path[0] != 0) return error.InvalidGlimmerTree;
    if (path.len == 1) return;
    var need_copy = false;
    for (1..path.len) |i| {
        if (path[i] <= path[i - 1]) return error.InvalidGlimmerTree;
        if (path[i] != @as(u32, @intCast(i))) need_copy = true;
    }
    if (!need_copy) return;
    const csh = api.getShape(cache);
    if (csh.len != 2 or csh[0] <= 0 or csh[1] <= 0) return error.TensorShape;
    const max_src = std.math.add(usize, p0, path[path.len - 1]) catch return error.GlimmerContextExceeded;
    if (ring_cap > 0) {
        if (ring_cap > @as(u32, @intCast(csh[0])) or path[path.len - 1] >= ring_cap) return error.TensorShape;
    } else {
        if (max_src >= @as(usize, @intCast(csh[0]))) return error.GlimmerContextExceeded;
    }
    var meta: [4 + types.dflash2_max_block]i32 = @splat(0);
    meta[0] = std.math.cast(i32, p0) orelse return error.GlimmerContextExceeded;
    meta[1] = @intCast(ring_cap);
    meta[2] = @intCast(path.len);
    meta[3] = csh[1];
    for (path, 0..) |idx, i| meta[4 + i] = @intCast(idx);
    const meta_arr = try api.newData(&meta, &.{@intCast(4 + path.len)}, .int32);
    defer api.free(meta_arr);

    var cfg: api.KernelConfig = .{
        .grid = .{ 256, 1, 1 },
        .group = .{ 256, 1, 1 },
    };
    try cfg.addOutput(csh, .uint8);
    const mk = try getKernel(&k_kv_compact, "sushi_glimmer_kv_compact", &.{"meta"}, &.{"cache"}, "");
    try api.launchInPlace(mk, &.{meta_arr}, &cfg, &.{cache});
}

/// Computes attention with optional fused `* sigmoid(gate)` epilogue (eliminates `gate_mul` dispatch).
pub fn attentionGated(
    q: Arr,
    gate: ?Arr,
    cache: Arr,
    p0: usize,
    n_kv_heads: u32,
    is_swa: bool,
    sliding_window: u32,
    ring_cap: u32,
    kv_mode: GlobalKvMode,
) !Arr {
    const qsh = api.getShape(q);
    if (qsh.len != 2 or qsh[0] <= 0) return error.TensorShape;
    var slot: OutSlot = .{ .total_rows = @intCast(qsh[0]) };
    defer slot.deinit();
    errdefer api.free(slot.buf);
    try attentionIntoGated(q, gate, cache, p0, n_kv_heads, is_swa, sliding_window, ring_cap, kv_mode, &slot, 0);
    return slot.take();
}

/// Computes speculative tree attention (`HAS_TREE_MASK = true`) with optional fused `* sigmoid(gate)`.
pub fn attentionGatedTree(
    q: Arr,
    gate: ?Arr,
    cache: Arr,
    p0: usize,
    n_kv_heads: u32,
    is_swa: bool,
    sliding_window: u32,
    ring_cap: u32,
    kv_mode: GlobalKvMode,
    tree: types.TreeMeta,
) !Arr {
    try tree.validate();
    const qsh = api.getShape(q);
    const csh = api.getShape(cache);
    if (qsh.len != 2 or csh.len != 2 or qsh[0] != @as(c_int, tree.len) or qsh[1] <= 0 or @mod(qsh[1], 128) != 0) return error.TensorShape;
    if (gate) |ga| {
        const gsh = api.getShape(ga);
        if (gsh.len != 2 or gsh[0] != qsh[0] or gsh[1] != qsh[1]) return error.TensorShape;
    }
    if (csh[0] <= 0 or n_kv_heads == 0) return error.TensorShape;
    const hq: u32 = @intCast(@divExact(qsh[1], 128));
    if (hq % n_kv_heads != 0) return error.TensorShape;
    const end_pos = std.math.add(usize, p0, tree.len) catch return error.GlimmerContextExceeded;
    if (is_swa) {
        if (ring_cap == 0 or ring_cap > @as(u32, @intCast(csh[0]))) return error.TensorShape;
        if (csh[1] != @as(c_int, @intCast(n_kv_heads * 512))) return error.TensorShape;
    } else {
        if (end_pos > @as(usize, @intCast(csh[0]))) return error.GlimmerContextExceeded;
        if (csh[1] != @as(c_int, @intCast(kv_mode.rowBytes(n_kv_heads, 128)))) return error.TensorShape;
    }
    var slot: OutSlot = .{ .total_rows = tree.len };
    defer slot.deinit();
    errdefer api.free(slot.buf);
    try attentionChunkInto(q, gate, cache, p0, n_kv_heads, is_swa, sliding_window, ring_cap, kv_mode, &slot, 0, tree);
    return slot.take();
}

/// Computes attention for `q [T, H_q*128]` and writes rows directly into `slot.buf[out_row_off..out_row_off+T]`.
/// Allocates `slot.buf` with shape `[slot.total_rows, H_q*128]` on first call (zero memset, zero concat).
pub fn attentionInto(
    q: Arr,
    cache: Arr,
    p0: usize,
    n_kv_heads: u32,
    is_swa: bool,
    sliding_window: u32,
    ring_cap: u32,
    kv_mode: GlobalKvMode,
    slot: *OutSlot,
    out_row_off: usize,
) !void {
    return attentionIntoGated(q, null, cache, p0, n_kv_heads, is_swa, sliding_window, ring_cap, kv_mode, slot, out_row_off);
}

/// Computes attention with optional fused `* sigmoid(gate)` epilogue directly into `slot.buf[out_row_off..]`.
pub fn attentionIntoGated(
    q: Arr,
    gate: ?Arr,
    cache: Arr,
    p0: usize,
    n_kv_heads: u32,
    is_swa: bool,
    sliding_window: u32,
    ring_cap: u32,
    kv_mode: GlobalKvMode,
    slot: *OutSlot,
    out_row_off: usize,
) !void {
    const qsh = api.getShape(q);
    const csh = api.getShape(cache);
    if (qsh.len != 2 or csh.len != 2 or qsh[0] <= 0 or qsh[1] <= 0 or @mod(qsh[1], 128) != 0) return error.TensorShape;
    if (gate) |ga| {
        const gsh = api.getShape(ga);
        if (gsh.len != 2 or gsh[0] != qsh[0] or gsh[1] != qsh[1]) return error.TensorShape;
    }
    if (csh[0] <= 0 or n_kv_heads == 0) return error.TensorShape;
    const total_t: usize = @intCast(qsh[0]);
    if (slot.total_rows == 0 or out_row_off > slot.total_rows or total_t > slot.total_rows - out_row_off) return error.TensorShape;
    const hq: u32 = @intCast(@divExact(qsh[1], 128));
    if (hq % n_kv_heads != 0) return error.TensorShape;
    const end_pos = std.math.add(usize, p0, total_t) catch return error.GlimmerContextExceeded;
    if (is_swa) {
        if (ring_cap == 0 or ring_cap > @as(u32, @intCast(csh[0]))) return error.TensorShape;
        if (csh[1] != @as(c_int, @intCast(n_kv_heads * 512))) return error.TensorShape;
    } else {
        if (end_pos > @as(usize, @intCast(csh[0]))) return error.GlimmerContextExceeded;
        if (csh[1] != @as(c_int, @intCast(kv_mode.rowBytes(n_kv_heads, 128)))) return error.TensorShape;
    }
    const max_k_span: i64 = if (is_swa and sliding_window > 0)
        @min(@as(i64, @intCast(end_pos)), @as(i64, sliding_window))
    else
        @as(i64, @intCast(end_pos));
    const gqa: u32 = hq / n_kv_heads;
    const use_nax = naxAttnAvailable() and gqa <= 16;
    const max_rows_per_dispatch = maxRowsPerDispatch(hq, max_k_span, use_nax);

    if (total_t <= max_rows_per_dispatch) {
        try attentionChunkInto(q, gate, cache, p0, n_kv_heads, is_swa, sliding_window, ring_cap, kv_mode, slot, out_row_off, null);
        return;
    }

    var off: usize = 0;
    while (off < total_t) {
        const take = @min(total_t - off, max_rows_per_dispatch);
        const q_sub = try types.rows(q, off, off + take);
        defer api.free(q_sub);
        const g_sub: ?Arr = if (gate) |ga| try types.rows(ga, off, off + take) else null;
        defer if (g_sub) |gs| api.free(gs);
        try attentionChunkInto(q_sub, g_sub, cache, p0 + off, n_kv_heads, is_swa, sliding_window, ring_cap, kv_mode, slot, out_row_off + off, null);
        off += take;
    }
}

/// Safely writes K/V into an SWA ring buffer and computes SWA attention in slices of
/// `<= ring_slack` (`ring_cap - sliding_window`), preventing long prefills/continuations from
/// overwriting history still needed by earlier queries or racing on wrapped ring slots.
pub fn swaWriteAndAttention(
    allocator: std.mem.Allocator,
    q: Arr,
    k: Arr,
    v: Arr,
    positions: Arr,
    cache: Arr,
    p0: usize,
    n_kv_heads: u32,
    sliding_window: u32,
    ring_cap: u32,
) !Arr {
    return swaWriteAndAttentionGated(allocator, q, null, k, v, positions, cache, p0, n_kv_heads, sliding_window, ring_cap);
}

/// Same as `swaWriteAndAttention`, with optional fused `* sigmoid(gate)` epilogue per slice.
pub fn swaWriteAndAttentionGated(
    allocator: std.mem.Allocator,
    q: Arr,
    gate: ?Arr,
    k: Arr,
    v: Arr,
    positions: Arr,
    cache: Arr,
    p0: usize,
    n_kv_heads: u32,
    sliding_window: u32,
    ring_cap: u32,
) !Arr {
    const qsh = api.getShape(q);
    if (qsh.len != 2 or qsh[0] <= 0) return error.TensorShape;
    const total_t: usize = @intCast(qsh[0]);
    const slack: usize = @max(@as(usize, ring_cap) -| @as(usize, sliding_window), 1);
    const step_cap: usize = @min(slack, @max(@as(usize, ring_cap), 1));
    if (total_t <= step_cap) {
        try swaWrite(k, v, positions, cache);
        return attentionGated(q, gate, cache, p0, n_kv_heads, true, sliding_window, ring_cap, .bf16);
    }

    var parts: std.ArrayList(Arr) = .empty;
    defer {
        for (parts.items) |a| api.free(a);
        parts.deinit(allocator);
    }
    var off: usize = 0;
    while (off < total_t) {
        const take = @min(total_t - off, step_cap);
        const q_sub = try types.rows(q, off, off + take);
        defer api.free(q_sub);
        const g_sub: ?Arr = if (gate) |ga| try types.rows(ga, off, off + take) else null;
        defer if (g_sub) |gs| api.free(gs);
        const k_sub = try types.rows(k, off, off + take);
        defer api.free(k_sub);
        const v_sub = try types.rows(v, off, off + take);
        defer api.free(v_sub);
        const p_sub = try api.slice(positions, &.{@intCast(off)}, &.{@intCast(off + take)}, &.{1});
        defer api.free(p_sub);
        try swaWrite(k_sub, v_sub, p_sub, cache);
        const o_sub = try attentionGated(q_sub, g_sub, cache, p0 + off, n_kv_heads, true, sliding_window, ring_cap, .bf16);
        errdefer api.free(o_sub);
        try parts.append(allocator, o_sub);
        off += take;
    }
    return api.concat(parts.items, 0);
}

fn attentionChunkInto(
    q: Arr,
    gate: ?Arr,
    cache: Arr,
    p0: usize,
    n_kv_heads: u32,
    is_swa: bool,
    sliding_window: u32,
    ring_cap: u32,
    kv_mode: GlobalKvMode,
    slot: *OutSlot,
    out_row_off: usize,
    tree: ?types.TreeMeta,
) !void {
    const qsh = api.getShape(q);
    const t_len: c_int = qsh[0];
    const hq: c_int = @divExact(qsh[1], 128);
    const hkv: c_int = @intCast(n_kv_heads);
    const gqa: c_int = @divExact(hq, hkv);
    const use_nax = naxAttnAvailable() and gqa <= 16;
    const max_k_len: i64 = if (is_swa and sliding_window > 0)
        @min(@as(i64, @intCast(p0)) + @as(i64, t_len), @as(i64, sliding_window))
    else
        @as(i64, @intCast(p0)) + @as(i64, t_len);
    const splits = chooseSplits(t_len, max_k_len, use_nax);
    const split_k = splits > 1;
    const has_gate = gate != null;
    const has_tree = tree != null;
    const gate_in = gate orelse q;
    const eff_kv_mode: i32 = if (is_swa) 0 else kv_mode.kernelMode();
    const out_shape = [2]c_int{ std.math.cast(c_int, slot.total_rows) orelse return error.TensorShape, qsh[1] };

    var meta_buf: [39]i32 = @splat(0);
    meta_buf[0] = @intCast(p0);
    meta_buf[1] = if (is_swa) @intCast(sliding_window) else 0;
    meta_buf[2] = if (is_swa) @intCast(ring_cap) else 0;
    meta_buf[3] = splits;
    meta_buf[4] = hkv;
    meta_buf[5] = std.math.cast(i32, out_row_off) orelse return error.TensorShape;
    const meta_len: c_int = if (tree) |tr| blk: {
        meta_buf[6] = @intCast(tr.len);
        for (0..tr.len) |i| {
            var mask: u16 = tr.anc_mask[i];
            if (is_swa and sliding_window > 0) {
                const p_cur_i: usize = p0 + tr.depth[i];
                const k_lo_i: usize = p_cur_i + 1 -| sliding_window;
                for (0..tr.len) |j| {
                    if (p0 + tr.depth[j] < k_lo_i) mask &= ~(@as(u16, 1) << @intCast(j));
                }
            }
            meta_buf[7 + i] = @intCast(mask);
            meta_buf[23 + i] = @intCast(tr.depth[i]);
        }
        break :blk 39;
    } else 6;
    const meta_arr = try api.newData(&meta_buf, &.{meta_len}, .int32);
    defer api.free(meta_arr);

    const gqa_tiles: c_int = if (use_nax) 1 else @divTrunc(gqa + 15, 16);
    var cfg: api.KernelConfig = .{
        .grid = .{ hkv * gqa_tiles * splits * 128, t_len, 1 },
        .group = .{ 128, 1, 1 },
    };
    if (split_k) {
        try cfg.addOutput(&.{1}, .bfloat16);
        try cfg.addOutput(&.{ t_len, hq, splits, 128 }, .float32);
        try cfg.addOutput(&.{ t_len, hq, splits, 2 }, .float32);
    } else {
        try cfg.addOutput(&out_shape, .bfloat16);
        try cfg.addOutput(&.{1}, .float32);
        try cfg.addOutput(&.{1}, .float32);
    }
    try cfg.addTemplate("KV_MODE", .{ .int = eff_kv_mode });
    try cfg.addTemplate("IS_SWA", .{ .boolean = is_swa });
    try cfg.addTemplate("SPLIT_K", .{ .boolean = split_k });
    try cfg.addTemplate("HAS_GATE", .{ .boolean = has_gate });
    try cfg.addTemplate("HAS_TREE_MASK", .{ .boolean = has_tree });

    const mk = if (use_nax)
        try getKernel(&k_attn_nax, "sushi_glimmer_attn_nax", &.{ "q", "cache", "meta", "gate" }, &.{ "out_buf", "part_out", "part_ml" }, "q_shape cache_shape")
    else
        try getKernel(&k_attn_simd, "sushi_glimmer_attn_simd", &.{ "q", "cache", "meta", "gate" }, &.{ "out_buf", "part_out", "part_ml" }, "q_shape cache_shape");

    if (!split_k) {
        if (slot.buf.ctx == null) {
            const outs = try api.launch3(mk, &.{ q, cache, meta_arr, gate_in }, &cfg);
            api.free(outs[1]);
            api.free(outs[2]);
            slot.buf = outs[0];
        } else {
            if (slot.dummy_p.ctx == null) slot.dummy_p = try api.zerosOnGpu(&.{1}, .float32);
            if (slot.dummy_ml.ctx == null) slot.dummy_ml = try api.zerosOnGpu(&.{1}, .float32);
            try api.launchInPlace(mk, &.{ q, cache, meta_arr, gate_in }, &cfg, &.{ slot.buf, slot.dummy_p, slot.dummy_ml });
        }
        return;
    }

    const outs = try api.launch3(mk, &.{ q, cache, meta_arr, gate_in }, &cfg);
    defer {
        api.free(outs[0]);
        api.free(outs[1]);
        api.free(outs[2]);
    }

    var rcfg: api.KernelConfig = .{
        .grid = .{ hq * 128, t_len, 1 },
        .group = .{ 128, 1, 1 },
    };
    try rcfg.addOutput(&out_shape, .bfloat16);
    try rcfg.addTemplate("HAS_GATE", .{ .boolean = has_gate });
    const rmk = try getKernel(&k_attn_reduce, "sushi_glimmer_attn_reduce", &.{ "part_out", "part_ml", "meta", "gate" }, &.{"out_buf"}, "part_out_shape");
    if (slot.buf.ctx == null) {
        slot.buf = try api.launch1(rmk, &.{ outs[1], outs[2], meta_arr, gate_in }, &rcfg);
    } else {
        try api.launchInPlace(rmk, &.{ outs[1], outs[2], meta_arr, gate_in }, &rcfg, &.{slot.buf});
    }
}

// ── GPU Parity Tests (NAX + simdOnly, SWA Ring Wrap, Global BF16 / sym_i8_gs16 / kv4) ──

fn makeBf16Buf(al: std.mem.Allocator, shape: []const c_int, seed: u64, scale: f32) !struct { arr: Arr, host: []f32 } {
    var count: usize = 1;
    for (shape) |d| count *= @intCast(d);
    const host = try al.alloc(f32, count);
    errdefer al.free(host);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (host) |*v| {
        const raw = (rnd.float(f32) * 2.0 - 1.0) * scale;
        const bits: u32 = @bitCast(raw);
        const bf: u16 = @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
        v.* = @bitCast(@as(u32, bf) << 16);
    }
    const f32_a = try api.newData(host.ptr, shape, .float32);
    defer api.free(f32_a);
    const bf_a = try api.astype(f32_a, .bfloat16);
    return .{ .arr = bf_a, .host = host };
}

fn cpuRefAttn(
    al: std.mem.Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    t_len: usize,
    k_len: usize,
    p0: usize,
    hq: usize,
    hkv: usize,
    window: ?usize,
) ![]f32 {
    const d: usize = 128;
    const gqa = hq / hkv;
    const scale: f64 = 1.0 / @sqrt(128.0);
    const out = try al.alloc(f32, t_len * hq * d);
    @memset(out, 0.0);
    const scores = try al.alloc(f64, k_len);
    defer al.free(scores);

    for (0..t_len) |ti| {
        const p_cur = p0 + ti;
        const k_start: usize = if (window) |w| (if (p_cur + 1 > w) p_cur + 1 - w else 0) else 0;
        const k_end = p_cur + 1;
        for (0..hq) |hi| {
            const hk = hi / gqa;
            const qr = q[(ti * hq + hi) * d ..][0..d];
            var peak: f64 = -std.math.inf(f64);
            for (k_start..k_end) |ki| {
                const kr = k[(ki * hkv + hk) * d ..][0..d];
                var dot: f64 = 0.0;
                for (0..d) |j| dot += @as(f64, qr[j]) * @as(f64, kr[j]);
                const s = dot * scale;
                scores[ki] = s;
                if (s > peak) peak = s;
            }
            var z: f64 = 0.0;
            for (k_start..k_end) |ki| {
                scores[ki] = @exp(scores[ki] - peak);
                z += scores[ki];
            }
            const out_r = out[(ti * hq + hi) * d ..][0..d];
            for (0..d) |j| {
                var acc: f64 = 0.0;
                for (k_start..k_end) |ki| {
                    const vr = v[(ki * hkv + hk) * d ..][0..d];
                    acc += scores[ki] * @as(f64, vr[j]);
                }
                out_r[j] = @floatCast(acc / z);
            }
        }
    }
    return out;
}

fn checkCosRmse(got_arr: Arr, ref: []const f32, max_rmse: f64, min_cos: f64) !void {
    const f32_a = try api.astype(got_arr, .float32);
    defer api.free(f32_a);
    const got = try api.data(f32, f32_a);
    try testing.expectEqual(ref.len, got.len);
    var sq: f64 = 0.0;
    var dot: f64 = 0.0;
    var ng: f64 = 0.0;
    var nr: f64 = 0.0;
    for (got, ref) |g, r| {
        const gf: f64 = g;
        const rf: f64 = r;
        const diff = gf - rf;
        sq += diff * diff;
        dot += gf * rf;
        ng += gf * gf;
        nr += rf * rf;
    }
    const rmse = @sqrt(sq / @as(f64, @floatFromInt(ref.len)));
    const cos = dot / (@sqrt(ng) * @sqrt(nr));
    try testing.expect(rmse <= max_rmse and cos >= min_cos);
}

test "glimmer_attn: NAX + simdOnly parity across SWA ring wrap, Global BF16, sym_i8_gs16, and kv4 (prefill + split-K decode)" {
    try api.requireGpu();
    const scope = api.enter(api.stream());
    defer scope.end();
    const al = testing.allocator;

    const hq: usize = 32;
    const hkv: usize = 2;
    const d: usize = 128;

    // 1. SWA-BF16 ring wrap-around & >ring_slack continuation regression test:
    // window=16, ring_cap=24 (slack=8), prime 16 tokens then continue with a 20-token chunk (>slack & >window).
    {
        const prime_k: usize = 16;
        const cont_t: usize = 20;
        const total_k: usize = prime_k + cont_t;
        const window: u32 = 16;
        const ring_cap: u32 = 24;
        const slack: usize = ring_cap - window;
        const k_buf = try makeBf16Buf(al, &.{ @intCast(total_k), @intCast(hkv * d) }, 0x1001, 0.5);
        defer {
            api.free(k_buf.arr);
            al.free(k_buf.host);
        }
        const v_buf = try makeBf16Buf(al, &.{ @intCast(total_k), @intCast(hkv * d) }, 0x1002, 0.5);
        defer {
            api.free(v_buf.arr);
            al.free(v_buf.host);
        }
        const q_buf = try makeBf16Buf(al, &.{ @intCast(cont_t), @intCast(hq * d) }, 0x1003, 1.5);
        defer {
            api.free(q_buf.arr);
            al.free(q_buf.host);
        }

        const ref = try cpuRefAttn(al, q_buf.host, k_buf.host, v_buf.host, cont_t, total_k, prime_k, hq, hkv, window);
        defer al.free(ref);

        var pos_all: [total_k]i32 = undefined;
        for (0..total_k) |i| pos_all[i] = @intCast(i);
        const pos_all_arr = try api.newData(&pos_all, &.{@intCast(total_k)}, .int32);
        defer api.free(pos_all_arr);

        // Native (NAX on M5) and forced simdOnly (M1-M4).
        for ([_]bool{ false, true }) |force_simd| {
            const dev_scope = if (force_simd) device.withProfile(device.simdOnly()) else null;
            defer if (dev_scope) |ds| ds.end();

            const swa_cache = try api.zerosOnGpu(&.{ @intCast(ring_cap), @intCast(hkv * 512) }, .uint8);
            defer api.free(swa_cache);

            // Prime first 16 tokens in <=slack chunks.
            var p: usize = 0;
            while (p < prime_k) : (p += slack) {
                const take = @min(prime_k - p, slack);
                const k_sub = try types.rows(k_buf.arr, p, p + take);
                defer api.free(k_sub);
                const v_sub = try types.rows(v_buf.arr, p, p + take);
                defer api.free(v_sub);
                const p_sub = try api.slice(pos_all_arr, &.{@intCast(p)}, &.{@intCast(p + take)}, &.{1});
                defer api.free(p_sub);
                try swaWrite(k_sub, v_sub, p_sub, swa_cache);
            }

            // Now run a 20-token (>slack=8) continuation across ring wrap via swaWriteAndAttention!
            const k_cont = try types.rows(k_buf.arr, prime_k, total_k);
            defer api.free(k_cont);
            const v_cont = try types.rows(v_buf.arr, prime_k, total_k);
            defer api.free(v_cont);
            const p_cont = try api.slice(pos_all_arr, &.{@intCast(prime_k)}, &.{@intCast(total_k)}, &.{1});
            defer api.free(p_cont);
            const got = try swaWriteAndAttention(al, q_buf.arr, k_cont, v_cont, p_cont, swa_cache, prime_k, hkv, window, ring_cap);
            defer api.free(got);
            try checkCosRmse(got, ref, 6e-3, 0.9999);
        }
    }

    // 2. Global NoPE test with Split-K triggered (k_len=600, q_len=1 decode + q_len=6 prefill) across BF16, sym_i8_gs16, kv4!
    {
        const k_len: usize = 600;
        const k_buf = try makeBf16Buf(al, &.{ @intCast(k_len), @intCast(hkv * d) }, 0x2001, 0.5);
        defer {
            api.free(k_buf.arr);
            al.free(k_buf.host);
        }
        const v_buf = try makeBf16Buf(al, &.{ @intCast(k_len), @intCast(hkv * d) }, 0x2002, 0.5);
        defer {
            api.free(v_buf.arr);
            al.free(v_buf.host);
        }
        const q1_buf = try makeBf16Buf(al, &.{ 1, @intCast(hq * d) }, 0x2003, 1.5);
        defer {
            api.free(q1_buf.arr);
            al.free(q1_buf.host);
        }
        const q6_buf = try makeBf16Buf(al, &.{ 6, @intCast(hq * d) }, 0x2004, 1.5);
        defer {
            api.free(q6_buf.arr);
            al.free(q6_buf.host);
        }
        var pos_host: [k_len]i32 = undefined;
        for (0..k_len) |i| pos_host[i] = @intCast(i);
        const pos_arr = try api.newData(&pos_host, &.{@intCast(k_len)}, .int32);
        defer api.free(pos_arr);

        const ref1 = try cpuRefAttn(al, q1_buf.host, k_buf.host, v_buf.host, 1, k_len, k_len - 1, hq, hkv, null);
        defer al.free(ref1);
        const ref6 = try cpuRefAttn(al, q6_buf.host, k_buf.host, v_buf.host, 6, k_len, k_len - 6, hq, hkv, null);
        defer al.free(ref6);

        const cases = [_]struct { mode: GlobalKvMode, max_rmse: f64, min_cos: f64 }{
            .{ .mode = .bf16, .max_rmse = 6e-3, .min_cos = 0.9999 },
            .{ .mode = .sym_i8_gs16, .max_rmse = 1.2e-2, .min_cos = 0.9995 },
            .{ .mode = .kv4_affine, .max_rmse = 5e-2, .min_cos = 0.99 },
        };
        for (cases) |tc| {
            const rb: c_int = @intCast(tc.mode.rowBytes(hkv, d));
            const g_cache = try api.zerosOnGpu(&.{ @intCast(k_len), rb }, .uint8);
            defer api.free(g_cache);
            try globalWrite(k_buf.arr, v_buf.arr, pos_arr, g_cache, tc.mode);

            for ([_]bool{ false, true }) |force_simd| {
                const dev_scope = if (force_simd) device.withProfile(device.simdOnly()) else null;
                defer if (dev_scope) |ds| ds.end();
                const got1 = try attention(q1_buf.arr, g_cache, k_len - 1, hkv, false, 0, 0, tc.mode);
                defer api.free(got1);
                try checkCosRmse(got1, ref1, tc.max_rmse, tc.min_cos);

                const got6 = try attention(q6_buf.arr, g_cache, k_len - 6, hkv, false, 0, 0, tc.mode);
                defer api.free(got6);
                try checkCosRmse(got6, ref6, tc.max_rmse, tc.min_cos);
            }
        }
    }
}

test "glimmer_attn: rejects invalid softcap cap<=0/NaN and out-of-bounds global cache access" {
    const expectError = @import("../test_expect.zig").expectError;
    try expectError(error.InvalidGlimmerInput, softcap(api.none, 0.2, 0.0));
    try expectError(error.InvalidGlimmerInput, softcap(api.none, 0.2, -1.0));
    try expectError(error.InvalidGlimmerInput, softcap(api.none, 0.2, std.math.nan(f32)));

    try api.requireGpu();
    const scope = api.enter(api.stream());
    defer scope.end();

    const q = try api.zerosOnGpu(&.{ 2, 128 }, .bfloat16);
    defer api.free(q);
    const bad_cache = try api.zerosOnGpu(&.{ 4, 288 }, .uint8);
    defer api.free(bad_cache);
    // p0=3, T=2 -> end_pos=5 > cache rows=4 must fail before GPU launch!
    try expectError(error.GlimmerContextExceeded, attention(q, bad_cache, 3, 1, false, 0, 0, .sym_i8_gs16));
    // Wrong row_bytes (bf16 expects 512, not 288) must fail with TensorShape!
    try expectError(error.TensorShape, attention(q, bad_cache, 0, 1, false, 0, 0, .bf16));
}

test "glimmer_attn: chooseSplits saturates M5 NAX across decode T=1, DFlash-2 verify T=2..16, and preserves M1 SIMD" {
    // M5 NAX (hkv=2): T=1 decode hits 32 splits (64 TGs, measured -11.5% SWA & -18.4% Global I8 vs 20 splits) at ctx>=1536.
    try testing.expectEqual(@as(c_int, 1), chooseSplits(1, 511, true));
    try testing.expectEqual(@as(c_int, 8), chooseSplits(1, 512, true));
    try testing.expectEqual(@as(c_int, 16), chooseSplits(1, 1024, true));
    try testing.expectEqual(@as(c_int, 32), chooseSplits(1, 2008, true));
    try testing.expectEqual(@as(c_int, 32), chooseSplits(1, 2048, true));
    try testing.expectEqual(@as(c_int, 32), chooseSplits(1, 4096, true));

    // Verify rounds T=2..16 keep 16/8/4 split curve.
    try testing.expectEqual(@as(c_int, 8), chooseSplits(4, 2048, true));
    try testing.expectEqual(@as(c_int, 16), chooseSplits(4, 4983, true));

    // Critical T=4 -> T=5 cliff regression check.
    try testing.expectEqual(@as(c_int, 4), chooseSplits(5, 600, true));
    try testing.expectEqual(@as(c_int, 8), chooseSplits(5, 2048, true));
    try testing.expectEqual(@as(c_int, 16), chooseSplits(5, 4983, true));
    try testing.expectEqual(@as(c_int, 8), chooseSplits(8, 2048, true));
    try testing.expectEqual(@as(c_int, 16), chooseSplits(8, 4983, true));
    try testing.expectEqual(@as(c_int, 8), chooseSplits(12, 2048, true));
    try testing.expectEqual(@as(c_int, 8), chooseSplits(16, 2048, true));
    try testing.expectEqual(@as(c_int, 8), chooseSplits(16, 4983, true));
    try testing.expectEqual(@as(c_int, 16), chooseSplits(16, 8192, true));
    try testing.expectEqual(@as(c_int, 1), chooseSplits(16, 256, true));

    // Prefill rows (>32) never allocate Split-K temporaries.
    try testing.expectEqual(@as(c_int, 1), chooseSplits(33, 4983, true));
    try testing.expectEqual(@as(c_int, 1), chooseSplits(4983, 4983, true));

    // M1–M4 SIMD (GQA-16 packed, hkv=2): Split-K active for q_len=1..32 (empirically tuned).
    try testing.expectEqual(@as(c_int, 1), chooseSplits(1, 511, false));
    try testing.expectEqual(@as(c_int, 8), chooseSplits(1, 512, false));
    try testing.expectEqual(@as(c_int, 16), chooseSplits(1, 1024, false));
    try testing.expectEqual(@as(c_int, 32), chooseSplits(1, 1536, false));
    try testing.expectEqual(@as(c_int, 32), chooseSplits(1, 2048, false));
    try testing.expectEqual(@as(c_int, 32), chooseSplits(1, 4983, false));
    try testing.expectEqual(@as(c_int, 4), chooseSplits(4, 512, false));
    try testing.expectEqual(@as(c_int, 8), chooseSplits(4, 2048, false));
    try testing.expectEqual(@as(c_int, 16), chooseSplits(5, 4983, false));
    try testing.expectEqual(@as(c_int, 8), chooseSplits(16, 2048, false));
    try testing.expectEqual(@as(c_int, 16), chooseSplits(16, 4983, false));
    try testing.expectEqual(@as(c_int, 2), chooseSplits(24, 1024, false));
    try testing.expectEqual(@as(c_int, 4), chooseSplits(24, 4096, false));
    try testing.expectEqual(@as(c_int, 1), chooseSplits(33, 4983, false));
}

test "glimmer_attn: postNormAddRmsnorm matches separate postNormAdd + rmsnorm(centered) for uint4 and bfloat4 tail" {
    try api.requireGpu();
    const scope = api.enter(api.stream());
    defer scope.end();
    const al = testing.allocator;

    for ([_]usize{ 6656, 12 }) |dim| {
        const rows: c_int = 3;
        const d_ci: c_int = @intCast(dim);
        const res = try makeBf16Buf(al, &.{ rows, d_ci }, 0x3001 + dim, 0.7);
        defer {
            api.free(res.arr);
            al.free(res.host);
        }
        const sub = try makeBf16Buf(al, &.{ rows, d_ci }, 0x3002 + dim, 0.7);
        defer {
            api.free(sub.arr);
            al.free(sub.host);
        }
        const w1 = try makeBf16Buf(al, &.{d_ci}, 0x3003 + dim, 0.3);
        defer {
            api.free(w1.arr);
            al.free(w1.host);
        }
        const w2 = try makeBf16Buf(al, &.{d_ci}, 0x3004 + dim, 0.3);
        defer {
            api.free(w2.arr);
            al.free(w2.host);
        }

        const ref_res = try postNormAdd(res.arr, sub.arr, w1.arr, 1e-8);
        defer api.free(ref_res);
        const ref_norm = try rmsnorm(ref_res, w2.arr, 1e-5, .centered);
        defer api.free(ref_norm);

        const fused = try postNormAddRmsnorm(res.arr, sub.arr, w1.arr, w2.arr, 1e-8, 1e-5);
        defer {
            api.free(fused[0]);
            api.free(fused[1]);
        }

        const ref_res_f32 = try api.astype(ref_res, .float32);
        defer api.free(ref_res_f32);
        const ref_norm_f32 = try api.astype(ref_norm, .float32);
        defer api.free(ref_norm_f32);
        try checkCosRmse(fused[0], try api.data(f32, ref_res_f32), 1e-6, 0.999999);
        try checkCosRmse(fused[1], try api.data(f32, ref_norm_f32), 1e-6, 0.999999);
    }
}

test "glimmer_attn: attentionInto writes disjoint multi-slot rows matching concat (split-K + non-split)" {
    try api.requireGpu();
    const scope = api.enter(api.stream());
    defer scope.end();
    const al = testing.allocator;

    const hq: usize = 32;
    const hkv: usize = 2;
    const d: usize = 128;
    const k_long: usize = 600;
    const k_short: usize = 64;
    const rb: c_int = @intCast(GlobalKvMode.bf16.rowBytes(hkv, d));

    const k_buf = try makeBf16Buf(al, &.{ @intCast(k_long), @intCast(hkv * d) }, 0x4001, 0.5);
    defer {
        api.free(k_buf.arr);
        al.free(k_buf.host);
    }
    const v_buf = try makeBf16Buf(al, &.{ @intCast(k_long), @intCast(hkv * d) }, 0x4002, 0.5);
    defer {
        api.free(v_buf.arr);
        al.free(v_buf.host);
    }
    const q_all = try makeBf16Buf(al, &.{ 2, @intCast(hq * d) }, 0x4003, 1.0);
    defer {
        api.free(q_all.arr);
        al.free(q_all.host);
    }
    var pos_host: [k_long]i32 = undefined;
    for (0..k_long) |i| pos_host[i] = @intCast(i);
    const pos_arr = try api.newData(&pos_host, &.{@intCast(k_long)}, .int32);
    defer api.free(pos_arr);

    const g_cache = try api.zerosOnGpu(&.{ @intCast(k_long), rb }, .uint8);
    defer api.free(g_cache);
    try globalWrite(k_buf.arr, v_buf.arr, pos_arr, g_cache, .bf16);

    const q0 = try types.rows(q_all.arr, 0, 1);
    defer api.free(q0);
    const q1 = try types.rows(q_all.arr, 1, 2);
    defer api.free(q1);

    // Slot 0 uses split-K (k=600), Slot 1 uses non-split (k=64) to exercise both paths + dummy_p/dummy_ml!
    const ref0 = try attention(q0, g_cache, k_long - 1, hkv, false, 0, 0, .bf16);
    defer api.free(ref0);
    const ref1 = try attention(q1, g_cache, k_short - 1, hkv, false, 0, 0, .bf16);
    defer api.free(ref1);
    const ref_cat = try api.concat(&.{ ref0, ref1 }, 0);
    defer api.free(ref_cat);
    const ref_f32 = try api.astype(ref_cat, .float32);
    defer api.free(ref_f32);

    var slot: OutSlot = .{ .total_rows = 2 };
    defer slot.deinit();
    errdefer api.free(slot.buf);
    try attentionInto(q0, g_cache, k_long - 1, hkv, false, 0, 0, .bf16, &slot, 0);
    try attentionInto(q1, g_cache, k_short - 1, hkv, false, 0, 0, .bf16, &slot, 1);
    const got = slot.take();
    defer api.free(got);
    try checkCosRmse(got, try api.data(f32, ref_f32), 0.0, 1.0);
}

test "glimmer_attn: prefill chunk budget uses batch*Hq*qL*kL units (1 dispatch at T=4983, watchdog-bounded at 128K)" {
    // T=4983 Global (hq=32, k=4983): 32*4983*4983 = 794.6M <= 1B -> 1 dispatch (no *128 bug).
    try testing.expectEqual(@as(usize, 6271), maxRowsPerDispatch(32, 4983, true));
    try testing.expectEqual(@as(usize, 1), prefillChunkCount(4983, 0, 32, false, 0, true));
    // T=4983 SWA (hq=32, win=2048): 1 dispatch per slack slice under budget.
    try testing.expectEqual(@as(usize, 1), prefillChunkCount(4983, 0, 32, true, 2048, true));

    // T=131072 Global (hq=32, k=131072): 1B / (32*131072) = 238 rows/dispatch -> 551 dispatches.
    try testing.expectEqual(@as(usize, 238), maxRowsPerDispatch(32, 131072, true));
    try testing.expectEqual(@as(usize, 551), prefillChunkCount(131072, 0, 32, false, 0, true));
    try testing.expect(maxRowsPerDispatch(32, 131072, true) * 32 * 131072 <= @as(usize, @intCast(attn_kernels.ATTN_PD_NAX_DISPATCH_BUDGET)));

    // Non-NAX SIMD uses FUSED256_DEFAULT_DISPATCH_BUDGET (250M).
    try testing.expectEqual(@as(usize, 1567), maxRowsPerDispatch(32, 4983, false));
    try testing.expectEqual(@as(usize, 4), prefillChunkCount(4983, 0, 32, false, 0, false));
    try testing.expectEqual(@as(usize, 59), maxRowsPerDispatch(32, 131072, false));
}

test "glimmer_attn: fused qknormRopeKvWrite matches separate qknormRope + swaWrite/globalWrite across all KV modes" {
    try api.requireGpu();
    const scope = api.enter(api.stream());
    defer scope.end();
    const al = testing.allocator;

    const t_len: usize = 5;
    const hq: usize = 32;
    const hkv: usize = 2;
    const d: usize = 128;
    const q = try makeBf16Buf(al, &.{ @intCast(t_len), @intCast(hq * d) }, 0x5001, 1.0);
    defer {
        api.free(q.arr);
        al.free(q.host);
    }
    const k = try makeBf16Buf(al, &.{ @intCast(t_len), @intCast(hkv * d) }, 0x5002, 0.8);
    defer {
        api.free(k.arr);
        al.free(k.host);
    }
    const v = try makeBf16Buf(al, &.{ @intCast(t_len), @intCast(hkv * d) }, 0x5003, 0.8);
    defer {
        api.free(v.arr);
        al.free(v.host);
    }

    const pos_host = [_]i32{ 14, 15, 16, 17, 18 };
    const pos = try api.newData(&pos_host, &.{@intCast(t_len)}, .int32);
    defer api.free(pos);

    const Case = struct { is_swa: bool, mode: GlobalKvMode, theta: f32, cap: u32 };
    const cases = [_]Case{
        .{ .is_swa = true, .mode = .bf16, .theta = 500000.0, .cap = 16 },
        .{ .is_swa = false, .mode = .bf16, .theta = 0.0, .cap = 24 },
        .{ .is_swa = false, .mode = .sym_i8_gs16, .theta = 0.0, .cap = 24 },
        .{ .is_swa = false, .mode = .kv4_affine, .theta = 0.0, .cap = 24 },
        .{ .is_swa = false, .mode = .sym_i8_gs16, .theta = 500000.0, .cap = 24 },
    };

    for (cases) |tc| {
        const rb: c_int = if (tc.is_swa) @intCast(hkv * 512) else @intCast(tc.mode.rowBytes(hkv, d));
        const ref_cache = try api.zerosOnGpu(&.{ @intCast(tc.cap), rb }, .uint8);
        defer api.free(ref_cache);
        const fused_cache = try api.zerosOnGpu(&.{ @intCast(tc.cap), rb }, .uint8);
        defer api.free(fused_cache);

        const qk_ref = try qknormRope(q.arr, k.arr, pos, 1e-5, 3.87, tc.theta);
        defer {
            api.free(qk_ref[0]);
            api.free(qk_ref[1]);
        }
        if (tc.is_swa) {
            try swaWrite(qk_ref[1], v.arr, pos, ref_cache);
        } else {
            try globalWrite(qk_ref[1], v.arr, pos, ref_cache, tc.mode);
        }

        const q_fused = try qknormRopeKvWrite(q.arr, k.arr, v.arr, pos, fused_cache, 1e-5, 3.87, tc.theta, tc.is_swa, tc.cap, tc.mode);
        defer api.free(q_fused);

        const qr_f32 = try api.astype(qk_ref[0], .float32);
        defer api.free(qr_f32);
        const qf_f32 = try api.astype(q_fused, .float32);
        defer api.free(qf_f32);
        try testing.expectEqualSlices(f32, try api.data(f32, qr_f32), try api.data(f32, qf_f32));

        const ref_bytes = try api.data(u8, ref_cache);
        const got_bytes = try api.data(u8, fused_cache);
        try testing.expectEqual(ref_bytes.len, got_bytes.len);
        try testing.expectEqualSlices(u8, ref_bytes, got_bytes);
    }

    // Multi-slot QSlot write parity
    const g_cache = try api.zerosOnGpu(&.{ 24, @intCast(GlobalKvMode.sym_i8_gs16.rowBytes(hkv, d)) }, .uint8);
    defer api.free(g_cache);
    const q_ref_all = try qknormRope(q.arr, k.arr, pos, 1e-5, 3.87, 0.0);
    defer {
        api.free(q_ref_all[0]);
        api.free(q_ref_all[1]);
    }
    const q_ref_f32 = try api.astype(q_ref_all[0], .float32);
    defer api.free(q_ref_f32);

    var q_slot: QSlot = .{ .total_rows = t_len };
    errdefer api.free(q_slot.buf);
    for ([_][2]usize{ .{ 0, 2 }, .{ 2, 5 } }) |rng| {
        const qs = try types.rows(q.arr, rng[0], rng[1]);
        defer api.free(qs);
        const ks = try types.rows(k.arr, rng[0], rng[1]);
        defer api.free(ks);
        const vs = try types.rows(v.arr, rng[0], rng[1]);
        defer api.free(vs);
        const ps = try api.slice(pos, &.{@intCast(rng[0])}, &.{@intCast(rng[1])}, &.{1});
        defer api.free(ps);
        try qknormRopeKvWriteInto(qs, ks, vs, ps, g_cache, 1e-5, 3.87, 0.0, false, 0, .sym_i8_gs16, &q_slot, rng[0]);
    }
    const q_multi = q_slot.take();
    defer api.free(q_multi);
    const q_multi_f32 = try api.astype(q_multi, .float32);
    defer api.free(q_multi_f32);
    try testing.expectEqualSlices(f32, try api.data(f32, q_ref_f32), try api.data(f32, q_multi_f32));
}

test "glimmer_attn: fused HAS_GATE matches separate attention * sigmoid(gate) (non-split + split-K, NAX + simdOnly)" {
    try api.requireGpu();
    const scope = api.enter(api.stream());
    defer scope.end();
    const al = testing.allocator;

    const hq: usize = 32;
    const hkv: usize = 2;
    const d: usize = 128;
    const k_len: usize = 600;
    const k_buf = try makeBf16Buf(al, &.{ @intCast(k_len), @intCast(hkv * d) }, 0x6001, 0.5);
    defer {
        api.free(k_buf.arr);
        al.free(k_buf.host);
    }
    const v_buf = try makeBf16Buf(al, &.{ @intCast(k_len), @intCast(hkv * d) }, 0x6002, 0.5);
    defer {
        api.free(v_buf.arr);
        al.free(v_buf.host);
    }
    const q_buf = try makeBf16Buf(al, &.{ 2, @intCast(hq * d) }, 0x6003, 1.0);
    defer {
        api.free(q_buf.arr);
        al.free(q_buf.host);
    }
    const g_buf = try makeBf16Buf(al, &.{ 2, @intCast(hq * d) }, 0x6004, 1.2);
    defer {
        api.free(g_buf.arr);
        al.free(g_buf.host);
    }
    var pos_host: [k_len]i32 = undefined;
    for (0..k_len) |i| pos_host[i] = @intCast(i);
    const pos_arr = try api.newData(&pos_host, &.{@intCast(k_len)}, .int32);
    defer api.free(pos_arr);

    const g_cache = try api.zerosOnGpu(&.{ @intCast(k_len), @intCast(GlobalKvMode.bf16.rowBytes(hkv, d)) }, .uint8);
    defer api.free(g_cache);
    try globalWrite(k_buf.arr, v_buf.arr, pos_arr, g_cache, .bf16);

    const ref_host = try al.alloc(f32, 2 * hq * d);
    defer al.free(ref_host);
    for ([_]bool{ false, true }) |force_simd| {
        const dev_scope = if (force_simd) device.withProfile(device.simdOnly()) else null;
        defer if (dev_scope) |ds| ds.end();
        for ([_]usize{ 32, k_len - 2 }) |p0| {
            const un = try attention(q_buf.arr, g_cache, p0, hkv, false, 0, 0, .bf16);
            defer api.free(un);
            const un_f32 = try api.astype(un, .float32);
            defer api.free(un_f32);
            const un_data = try api.data(f32, un_f32);
            for (un_data, g_buf.host, 0..) |av, gv, idx| {
                ref_host[idx] = av * (1.0 / (1.0 + @exp(-gv)));
            }

            const fused = try attentionGated(q_buf.arr, g_buf.arr, g_cache, p0, hkv, false, 0, 0, .bf16);
            defer api.free(fused);
            try checkCosRmse(fused, ref_host, 5e-3, 0.9999);
        }
    }
}

test "glimmer_attn: fused swigluQuantA8 & postNormAddRmsnormQuantA8 match separate ops bit-for-bit" {
    try api.requireGpu();
    const scope = api.enter(api.stream());
    defer scope.end();
    const al = testing.allocator;

    // 1. swigluQuantA8: covers cached KG<=80 (K=19968), fallback KG>80 (K=20736), and M>32 rpad=64 padding!
    for ([_][2]usize{ .{ 1, 19968 }, .{ 33, 19968 }, .{ 3, 20736 } }) |dims| {
        const m: c_int = @intCast(dims[0]);
        const k: c_int = @intCast(dims[1]);
        const gate = try makeBf16Buf(al, &.{ m, k }, 0x7001 + dims[0] + dims[1], 2.0);
        defer {
            api.free(gate.arr);
            al.free(gate.host);
        }
        const up = try makeBf16Buf(al, &.{ m, k }, 0x7002 + dims[0] + dims[1], 1.5);
        defer {
            api.free(up.arr);
            al.free(up.host);
        }

        const act_ref = try swiglu(gate.arr, up.arr);
        defer api.free(act_ref);
        var qa_ref = try qad_int4.quantizeAct(api.stream(), act_ref);
        defer qa_ref.deinit();

        var qa_fused = try swigluQuantA8(gate.arr, up.arr);
        defer qa_fused.deinit();

        try testing.expectEqual(qa_ref.rows, qa_fused.rows);
        try testing.expectEqual(qa_ref.rpad, qa_fused.rpad);
        try testing.expectEqual(qa_ref.k, qa_fused.k);
        try testing.expectEqualSlices(i8, try api.data(i8, qa_ref.xq), try api.data(i8, qa_fused.xq));
        try testing.expectEqualSlices(u16, try api.data(u16, qa_ref.xs), try api.data(u16, qa_fused.xs));
        try testing.expectEqualSlices(f32, try api.data(f32, qa_ref.xsum), try api.data(f32, qa_fused.xsum));
    }

    // 2. postNormAddRmsnormQuantA8: covers cached KG<=32 (D=6656), fallback KG>32 (D=8448), and M>32 rpad=64 padding!
    for ([_][2]usize{ .{ 3, 6656 }, .{ 33, 6656 }, .{ 2, 8448 } }) |dims| {
        const m: c_int = @intCast(dims[0]);
        const d: c_int = @intCast(dims[1]);
        const res = try makeBf16Buf(al, &.{ m, d }, 0x7101 + dims[0] + dims[1], 0.8);
        defer {
            api.free(res.arr);
            al.free(res.host);
        }
        const sub = try makeBf16Buf(al, &.{ m, d }, 0x7102 + dims[0] + dims[1], 0.8);
        defer {
            api.free(sub.arr);
            al.free(sub.host);
        }
        const w1 = try makeBf16Buf(al, &.{d}, 0x7103 + dims[0] + dims[1], 0.3);
        defer {
            api.free(w1.arr);
            al.free(w1.host);
        }
        const w2 = try makeBf16Buf(al, &.{d}, 0x7104 + dims[0] + dims[1], 0.3);
        defer {
            api.free(w2.arr);
            al.free(w2.host);
        }

        const ref_pair = try postNormAddRmsnorm(res.arr, sub.arr, w1.arr, w2.arr, 1e-8, 1e-5);
        defer {
            api.free(ref_pair[0]);
            api.free(ref_pair[1]);
        }
        var qa_ref = try qad_int4.quantizeAct(api.stream(), ref_pair[1]);
        defer qa_ref.deinit();

        var fused = try postNormAddRmsnormQuantA8(res.arr, sub.arr, w1.arr, w2.arr, 1e-8, 1e-5);
        defer fused.deinit();

        const rr_f32 = try api.astype(ref_pair[0], .float32);
        defer api.free(rr_f32);
        const rf_f32 = try api.astype(fused.res_out, .float32);
        defer api.free(rf_f32);
        try testing.expectEqualSlices(f32, try api.data(f32, rr_f32), try api.data(f32, rf_f32));

        try testing.expectEqual(qa_ref.rows, fused.qa.rows);
        try testing.expectEqual(qa_ref.rpad, fused.qa.rpad);
        try testing.expectEqual(qa_ref.k, fused.qa.k);
        try testing.expectEqualSlices(i8, try api.data(i8, qa_ref.xq), try api.data(i8, fused.qa.xq));
        try testing.expectEqualSlices(u16, try api.data(u16, qa_ref.xs), try api.data(u16, fused.qa.xs));
        try testing.expectEqualSlices(f32, try api.data(f32, qa_ref.xsum), try api.data(f32, fused.qa.xsum));
    }

    // 3. qknormRopeKvWriteInPlace matches qknormRopeKvWrite bit-for-bit (SWA & Global sym_i8_gs16)!
    {
        const t_len: usize = 5;
        const hq: usize = 32;
        const hkv: usize = 2;
        const d: usize = 128;
        const q_ref_in = try makeBf16Buf(al, &.{ @intCast(t_len), @intCast(hq * d) }, 0x7201, 1.0);
        defer {
            api.free(q_ref_in.arr);
            al.free(q_ref_in.host);
        }
        const q_ip_in = try makeBf16Buf(al, &.{ @intCast(t_len), @intCast(hq * d) }, 0x7201, 1.0);
        defer {
            api.free(q_ip_in.arr);
            al.free(q_ip_in.host);
        }
        const k = try makeBf16Buf(al, &.{ @intCast(t_len), @intCast(hkv * d) }, 0x7202, 0.8);
        defer {
            api.free(k.arr);
            al.free(k.host);
        }
        const v = try makeBf16Buf(al, &.{ @intCast(t_len), @intCast(hkv * d) }, 0x7203, 0.8);
        defer {
            api.free(v.arr);
            al.free(v.host);
        }
        const pos_host = [_]i32{ 14, 15, 16, 17, 18 };
        const pos = try api.newData(&pos_host, &.{@intCast(t_len)}, .int32);
        defer api.free(pos);

        const rb: c_int = @intCast(GlobalKvMode.sym_i8_gs16.rowBytes(hkv, d));
        const c_ref = try api.zerosOnGpu(&.{ 24, rb }, .uint8);
        defer api.free(c_ref);
        const c_ip = try api.zerosOnGpu(&.{ 24, rb }, .uint8);
        defer api.free(c_ip);

        const q_ref = try qknormRopeKvWrite(q_ref_in.arr, k.arr, v.arr, pos, c_ref, 1e-5, 3.87, 500000.0, false, 0, .sym_i8_gs16);
        defer api.free(q_ref);
        const core = @import("../tensor/core.zig");
        const st_before_ip = core.stats();
        try qknormRopeKvWriteInPlace(q_ip_in.arr, k.arr, v.arr, pos, c_ip, 1e-5, 3.87, 500000.0, false, 0, .sym_i8_gs16);
        const st_after_ip = core.stats();
        // True zero-copy in-place: both `q_ip_in` and `c_ip` must update in place with 0 COW copies!
        try testing.expectEqual(st_before_ip.updates_copied, st_after_ip.updates_copied);
        try testing.expectEqual(st_before_ip.updates_in_place + 2, st_after_ip.updates_in_place);

        const qr_f32 = try api.astype(q_ref, .float32);
        defer api.free(qr_f32);
        const qi_f32 = try api.astype(q_ip_in.arr, .float32);
        defer api.free(qi_f32);
        try testing.expectEqualSlices(f32, try api.data(f32, qr_f32), try api.data(f32, qi_f32));
        try testing.expectEqualSlices(u8, try api.data(u8, c_ref), try api.data(u8, c_ip));

        // 4. qknormRopeKvWriteInPlaceTree matches separate qknormRope(rope_pos) + swaWrite(slot_pos) bit-for-bit!
        const rope_pos = [_]i32{ 14, 15, 15, 16, 16 };
        const pos_2t = [_]i32{ 14, 15, 15, 16, 16, 14, 15, 16, 17, 18 };
        const rope_pos_arr = try api.newData(&rope_pos, &.{@intCast(t_len)}, .int32);
        defer api.free(rope_pos_arr);
        const pos_2t_arr = try api.newData(&pos_2t, &.{@intCast(t_len * 2)}, .int32);
        defer api.free(pos_2t_arr);
        const swa_rb: c_int = @intCast(hkv * 512);
        const swa_ref = try api.zerosOnGpu(&.{ 32, swa_rb }, .uint8);
        defer api.free(swa_ref);
        const swa_tr = try api.zerosOnGpu(&.{ 32, swa_rb }, .uint8);
        defer api.free(swa_tr);
        const q_tr_in = try makeBf16Buf(al, &.{ @intCast(t_len), @intCast(hq * d) }, 0x7201, 1.0);
        defer {
            api.free(q_tr_in.arr);
            al.free(q_tr_in.host);
        }
        const qk_tr_ref = try qknormRope(q_ref_in.arr, k.arr, rope_pos_arr, 1e-5, 3.87, 500000.0);
        defer {
            api.free(qk_tr_ref[0]);
            api.free(qk_tr_ref[1]);
        }
        try swaWrite(qk_tr_ref[1], v.arr, pos, swa_ref);
        const st_before_tr = core.stats();
        try qknormRopeKvWriteInPlaceTree(q_tr_in.arr, k.arr, v.arr, pos_2t_arr, swa_tr, 1e-5, 3.87, 500000.0, true, 32, .bf16);
        const st_after_tr = core.stats();
        try testing.expectEqual(st_before_tr.updates_copied, st_after_tr.updates_copied);
        try testing.expectEqual(st_before_tr.updates_in_place + 2, st_after_tr.updates_in_place);
        const qtr_r = try api.astype(qk_tr_ref[0], .float32);
        defer api.free(qtr_r);
        const qtr_g = try api.astype(q_tr_in.arr, .float32);
        defer api.free(qtr_g);
        try testing.expectEqualSlices(f32, try api.data(f32, qtr_r), try api.data(f32, qtr_g));
        try testing.expectEqualSlices(u8, try api.data(u8, swa_ref), try api.data(u8, swa_tr));

        // 5. Validation guards on swigluQuantA8 / postNormAddRmsnormQuantA8 / compactKv (non-zero path[0], non-16B row_bytes).
        const expectError = @import("../test_expect.zig").expectError;
        const bad_u = try makeBf16Buf(al, &.{ 2, 256 }, 0x7250, 1.0);
        defer {
            api.free(bad_u.arr);
            al.free(bad_u.host);
        }
        const ok_g = try makeBf16Buf(al, &.{ 3, 256 }, 0x7251, 1.0);
        defer {
            api.free(ok_g.arr);
            al.free(ok_g.host);
        }
        try expectError(error.TensorShape, swigluQuantA8(ok_g.arr, bad_u.arr));
        const ok_w = try makeBf16Buf(al, &.{256}, 0x7252, 0.2);
        defer {
            api.free(ok_w.arr);
            al.free(ok_w.host);
        }
        try expectError(error.TensorShape, postNormAddRmsnormQuantA8(bad_u.arr, ok_g.arr, ok_w.arr, ok_w.arr, 1e-8, 1e-5));
        try expectError(error.InvalidGlimmerTree, compactKv(swa_tr, 0, 32, &.{3}));

        // Non-16B-aligned row_bytes (20 B) must compact cleanly via byte fallback without alignment UB.
        const unaligned_rb: usize = 20;
        var ua_host: [8 * unaligned_rb]u8 = undefined;
        for (&ua_host, 0..) |*b, bi| b.* = @truncate(bi *% 37 +% 11);
        const ua_cache = try api.newData(&ua_host, &.{ 8, @intCast(unaligned_rb) }, .uint8);
        defer api.free(ua_cache);
        const ua_path = [_]u32{ 0, 2, 5 };
        try compactKv(ua_cache, 1, 0, &ua_path);
        const ua_after = try api.data(u8, ua_cache);
        for (ua_path, 0..) |src_rel, i| {
            try testing.expectEqualSlices(
                u8,
                ua_host[(1 + src_rel) * unaligned_rb ..][0..unaligned_rb],
                ua_after[(1 + i) * unaligned_rb ..][0..unaligned_rb],
            );
        }
    }
}

fn cpuRefTreeAttn(
    al: std.mem.Allocator,
    q: []const f32,
    gate: []const f32,
    k: []const f32,
    v: []const f32,
    p0: usize,
    hq: usize,
    hkv: usize,
    window: ?usize,
    tree: types.TreeMeta,
) ![]f32 {
    const d: usize = 128;
    const gqa = hq / hkv;
    const scale: f64 = 1.0 / @sqrt(128.0);
    const t_len: usize = tree.len;
    const k_len: usize = p0 + t_len;
    const out = try al.alloc(f32, t_len * hq * d);
    @memset(out, 0.0);
    const scores = try al.alloc(f64, k_len);
    defer al.free(scores);

    for (0..t_len) |ti| {
        const p_cur: usize = p0 + tree.depth[ti];
        const k_start: usize = if (window) |w| (if (p_cur + 1 > w) p_cur + 1 - w else 0) else 0;
        const k_end: usize = p0 + ti + 1;
        const mask = tree.anc_mask[ti];
        for (0..hq) |hi| {
            const hk = hi / gqa;
            const qr = q[(ti * hq + hi) * d ..][0..d];
            var peak: f64 = -std.math.inf(f64);
            for (k_start..k_end) |ki| {
                const ok = if (ki < p0)
                    true
                else blk: {
                    const j = ki - p0;
                    const in_win = if (window != null) (p0 + tree.depth[j] >= k_start) else true;
                    break :blk in_win and (((mask >> @intCast(j)) & 1) != 0);
                };
                if (!ok) {
                    scores[ki] = -std.math.inf(f64);
                    continue;
                }
                const kr = k[(ki * hkv + hk) * d ..][0..d];
                var dot: f64 = 0.0;
                for (0..d) |j| dot += @as(f64, qr[j]) * @as(f64, kr[j]);
                const s = dot * scale;
                scores[ki] = s;
                if (s > peak) peak = s;
            }
            var z: f64 = 0.0;
            for (k_start..k_end) |ki| {
                if (std.math.isFinite(scores[ki])) {
                    scores[ki] = @exp(scores[ki] - peak);
                    z += scores[ki];
                } else {
                    scores[ki] = 0.0;
                }
            }
            const out_r = out[(ti * hq + hi) * d ..][0..d];
            const gr = gate[(ti * hq + hi) * d ..][0..d];
            for (0..d) |j| {
                var acc: f64 = 0.0;
                for (k_start..k_end) |ki| {
                    if (scores[ki] == 0.0) continue;
                    const vr = v[(ki * hkv + hk) * d ..][0..d];
                    acc += scores[ki] * @as(f64, vr[j]);
                }
                const sig = 1.0 / (1.0 + @exp(-@as(f64, gr[j])));
                out_r[j] = @floatCast((acc / z) * sig);
            }
        }
    }
    return out;
}

test "glimmer_attn: attentionGatedTree (NAX + simdOnly) and compactKv parity across SWA wrapped ring and Global BF16/I8/KV4" {
    try api.requireGpu();
    const scope = api.enter(api.stream());
    defer scope.end();
    const al = testing.allocator;

    const hq: usize = 32;
    const hkv: usize = 2;
    const d: usize = 128;

    // 10-node branching tree: 0 -> {1, 3, 7}; 1 -> {2, 5}; 2 -> {6}; 6 -> {9}; 3 -> {4}; 4 -> {8}.
    var tree: types.TreeMeta = .{ .len = 10 };
    const parents = [_]u8{ 0, 0, 1, 0, 3, 1, 2, 0, 4, 6 };
    tree.parent[0] = 0;
    tree.depth[0] = 0;
    tree.anc_mask[0] = 1;
    for (1..tree.len) |i| {
        const p = parents[i];
        tree.parent[i] = p;
        tree.depth[i] = tree.depth[p] + 1;
        tree.anc_mask[i] = tree.anc_mask[p] | (@as(u16, 1) << @intCast(i));
    }
    try tree.validate();
    try testing.expect(!tree.isLinear());

    // 1. SWA wrapped ring (`window=16, ring_cap=32, slack=16 >= 10, p0=26` wraps 31->0 mid-tree!).
    {
        const p0: usize = 26;
        const total_k: usize = p0 + parents.len;
        const window: u32 = 16;
        const ring_cap: u32 = 32;
        const k_buf = try makeBf16Buf(al, &.{ @intCast(total_k), @intCast(hkv * d) }, 0x8001, 0.5);
        defer {
            api.free(k_buf.arr);
            al.free(k_buf.host);
        }
        const v_buf = try makeBf16Buf(al, &.{ @intCast(total_k), @intCast(hkv * d) }, 0x8002, 0.5);
        defer {
            api.free(v_buf.arr);
            al.free(v_buf.host);
        }
        const q_buf = try makeBf16Buf(al, &.{ tree.len, @intCast(hq * d) }, 0x8003, 1.4);
        defer {
            api.free(q_buf.arr);
            al.free(q_buf.host);
        }
        const g_buf = try makeBf16Buf(al, &.{ tree.len, @intCast(hq * d) }, 0x8004, 1.1);
        defer {
            api.free(g_buf.arr);
            al.free(g_buf.host);
        }

        const ref = try cpuRefTreeAttn(al, q_buf.host, g_buf.host, k_buf.host, v_buf.host, p0, hq, hkv, window, tree);
        defer al.free(ref);

        var pos_all: [total_k]i32 = undefined;
        for (0..total_k) |i| pos_all[i] = @intCast(i);
        const pos_arr = try api.newData(&pos_all, &.{@intCast(total_k)}, .int32);
        defer api.free(pos_arr);

        const swa_cache = try api.zerosOnGpu(&.{ @intCast(ring_cap), @intCast(hkv * 512) }, .uint8);
        defer api.free(swa_cache);
        // Write prefix + tree rows into ring.
        var off: usize = 0;
        while (off < total_k) {
            const take = @min(total_k - off, 8);
            const ks = try types.rows(k_buf.arr, off, off + take);
            defer api.free(ks);
            const vs = try types.rows(v_buf.arr, off, off + take);
            defer api.free(vs);
            const ps = try api.slice(pos_arr, &.{@intCast(off)}, &.{@intCast(off + take)}, &.{1});
            defer api.free(ps);
            try swaWrite(ks, vs, ps, swa_cache);
            off += take;
        }

        for ([_]bool{ false, true }) |force_simd| {
            const dev_scope = if (force_simd) device.withProfile(device.simdOnly()) else null;
            defer if (dev_scope) |ds| ds.end();
            const got = try attentionGatedTree(q_buf.arr, g_buf.arr, swa_cache, p0, hkv, true, window, ring_cap, .bf16, tree);
            defer api.free(got);
            try checkCosRmse(got, ref, 6e-3, 0.9999);
        }

        // Verify compactKv across SWA ring wrap (`path = [0, 3, 4, 8]`, slots 26,29,30,2 -> 26,27,28,29).
        const before = try al.dupe(u8, try api.data(u8, swa_cache));
        defer al.free(before);
        const path = [_]u32{ 0, 3, 4, 8 };
        try compactKv(swa_cache, p0, ring_cap, &path);
        const after = try api.data(u8, swa_cache);
        const rb: usize = hkv * 512;
        for (path, 0..) |src_rel, i| {
            const src_slot = (p0 + src_rel) % ring_cap;
            const dst_slot = (p0 + i) % ring_cap;
            try testing.expectEqualSlices(u8, before[src_slot * rb ..][0..rb], after[dst_slot * rb ..][0..rb]);
        }
        // Prefix slots [p0 - 15 .. p0) must remain completely intact!
        for (p0 - 15..p0) |abs_p| {
            const s_idx = abs_p % ring_cap;
            try testing.expectEqualSlices(u8, before[s_idx * rb ..][0..rb], after[s_idx * rb ..][0..rb]);
        }
    }

    // 2. Global NoPE tree attention (Split-K active: p0=590) across BF16, sym_i8_gs16, kv4_affine + chained compactKv!
    {
        const p0: usize = 590;
        const total_k: usize = p0 + parents.len;
        const k_buf = try makeBf16Buf(al, &.{ @intCast(total_k), @intCast(hkv * d) }, 0x8101, 0.5);
        defer {
            api.free(k_buf.arr);
            al.free(k_buf.host);
        }
        const v_buf = try makeBf16Buf(al, &.{ @intCast(total_k), @intCast(hkv * d) }, 0x8102, 0.5);
        defer {
            api.free(v_buf.arr);
            al.free(v_buf.host);
        }
        const q_buf = try makeBf16Buf(al, &.{ tree.len, @intCast(hq * d) }, 0x8103, 1.4);
        defer {
            api.free(q_buf.arr);
            al.free(q_buf.host);
        }
        const g_buf = try makeBf16Buf(al, &.{ tree.len, @intCast(hq * d) }, 0x8104, 1.1);
        defer {
            api.free(g_buf.arr);
            al.free(g_buf.host);
        }
        var pos_host: [total_k]i32 = undefined;
        for (0..total_k) |i| pos_host[i] = @intCast(i);
        const pos_arr = try api.newData(&pos_host, &.{@intCast(total_k)}, .int32);
        defer api.free(pos_arr);

        const ref = try cpuRefTreeAttn(al, q_buf.host, g_buf.host, k_buf.host, v_buf.host, p0, hq, hkv, null, tree);
        defer al.free(ref);

        const cases = [_]struct { mode: GlobalKvMode, max_rmse: f64, min_cos: f64 }{
            .{ .mode = .bf16, .max_rmse = 6e-3, .min_cos = 0.9999 },
            .{ .mode = .sym_i8_gs16, .max_rmse = 1.2e-2, .min_cos = 0.9995 },
            .{ .mode = .kv4_affine, .max_rmse = 5e-2, .min_cos = 0.99 },
        };
        for (cases) |tc| {
            const rb: usize = tc.mode.rowBytes(hkv, d);
            const g_cache = try api.zerosOnGpu(&.{ @intCast(total_k), @intCast(rb) }, .uint8);
            defer api.free(g_cache);
            try globalWrite(k_buf.arr, v_buf.arr, pos_arr, g_cache, tc.mode);

            for ([_]bool{ false, true }) |force_simd| {
                const dev_scope = if (force_simd) device.withProfile(device.simdOnly()) else null;
                defer if (dev_scope) |ds| ds.end();
                const got = try attentionGatedTree(q_buf.arr, g_buf.arr, g_cache, p0, hkv, false, 0, 0, tc.mode, tree);
                defer api.free(got);
                try checkCosRmse(got, ref, tc.max_rmse, tc.min_cos);
            }

            // Chained compaction: path = [0, 2, 3, 7] copies 2->1 then 3->2 then 7->3 (verifies zero hazard!).
            const before = try al.dupe(u8, try api.data(u8, g_cache));
            defer al.free(before);
            const path = [_]u32{ 0, 2, 3, 7 };
            try compactKv(g_cache, p0, 0, &path);
            const after = try api.data(u8, g_cache);
            for (path, 0..) |src_rel, i| {
                try testing.expectEqualSlices(u8, before[(p0 + src_rel) * rb ..][0..rb], after[(p0 + i) * rb ..][0..rb]);
            }
            try testing.expectEqualSlices(u8, before[0 .. p0 * rb], after[0 .. p0 * rb]);
        }
    }
}

test "glimmer_attn: simdOnly edge GQA (1, 4, 20 > 16) parity across non-split and split-K" {
    try api.requireGpu();
    const scope = api.enter(api.stream());
    defer scope.end();
    const dev_scope = device.withProfile(device.simdOnly());
    defer dev_scope.end();
    const al = testing.allocator;

    const d: usize = 128;
    const hkv: usize = 2;
    const k_len: usize = 540; // triggers split-K on q_len=1 (8 splits) and non-split on p0=40
    var pos_host: [k_len]i32 = undefined;
    for (0..k_len) |i| pos_host[i] = @intCast(i);
    const pos_arr = try api.newData(&pos_host, &.{@intCast(k_len)}, .int32);
    defer api.free(pos_arr);

    const k_buf = try makeBf16Buf(al, &.{ @intCast(k_len), @intCast(hkv * d) }, 0x9001, 0.5);
    defer {
        api.free(k_buf.arr);
        al.free(k_buf.host);
    }
    const v_buf = try makeBf16Buf(al, &.{ @intCast(k_len), @intCast(hkv * d) }, 0x9002, 0.5);
    defer {
        api.free(v_buf.arr);
        al.free(v_buf.host);
    }
    const g_cache = try api.zerosOnGpu(&.{ @intCast(k_len), @intCast(GlobalKvMode.bf16.rowBytes(hkv, d)) }, .uint8);
    defer api.free(g_cache);
    try globalWrite(k_buf.arr, v_buf.arr, pos_arr, g_cache, .bf16);

    for ([_]usize{ 1, 4, 20 }) |gqa| {
        const hq: usize = hkv * gqa;
        const q_buf = try makeBf16Buf(al, &.{ 1, @intCast(hq * d) }, 0x9100 + gqa, 1.2);
        defer {
            api.free(q_buf.arr);
            al.free(q_buf.host);
        }
        for ([_]usize{ 40, k_len - 1 }) |p0| {
            const ref = try cpuRefAttn(al, q_buf.host, k_buf.host, v_buf.host, 1, k_len, p0, hq, hkv, null);
            defer al.free(ref);
            const got = try attention(q_buf.arr, g_cache, p0, hkv, false, 0, 0, .bf16);
            defer api.free(got);
            try checkCosRmse(got, ref, 6e-3, 0.9999);
        }
    }

    // Also verify q_len = 24 Split-K (splits=2 on k>=1024), extreme BF16 clamping, and wide-range kv4_affine fma!
    {
        const k_wide: usize = 1056;
        const t_q24: usize = 24;
        const hq_w: usize = 32;
        var pos_w: [k_wide]i32 = undefined;
        for (0..k_wide) |i| pos_w[i] = @intCast(i);
        const pos_wa = try api.newData(&pos_w, &.{@intCast(k_wide)}, .int32);
        defer api.free(pos_wa);

        const kw = try makeBf16Buf(al, &.{ @intCast(k_wide), @intCast(hkv * d) }, 0x9201, 0.5);
        defer {
            api.free(kw.arr);
            al.free(kw.host);
        }
        const vw = try makeBf16Buf(al, &.{ @intCast(k_wide), @intCast(hkv * d) }, 0x9202, 0.5);
        defer {
            api.free(vw.arr);
            al.free(vw.host);
        }
        const qw = try makeBf16Buf(al, &.{ @intCast(t_q24), @intCast(hq_w * d) }, 0x9203, 1.0);
        defer {
            api.free(qw.arr);
            al.free(qw.host);
        }
        const cache_w = try api.zerosOnGpu(&.{ @intCast(k_wide), @intCast(GlobalKvMode.bf16.rowBytes(hkv, d)) }, .uint8);
        defer api.free(cache_w);
        try globalWrite(kw.arr, vw.arr, pos_wa, cache_w, .bf16);
        const p0_w: usize = k_wide - t_q24;
        const ref_w = try cpuRefAttn(al, qw.host, kw.host, vw.host, t_q24, k_wide, p0_w, hq_w, hkv, null);
        defer al.free(ref_w);
        const got_w = try attention(qw.arr, cache_w, p0_w, hkv, false, 0, 0, .bf16);
        defer api.free(got_w);
        try checkCosRmse(got_w, ref_w, 6e-3, 0.9999);

        // Wide-range [-65504, +65504] kv4_affine (exercises fma(q, sc, bias) without intermediate half overflow)
        // plus extreme BF16 Q/K/V (>65504) finiteness check.
        const k_ext_len: usize = 16;
        var pos_e: [k_ext_len]i32 = undefined;
        for (0..k_ext_len) |i| pos_e[i] = @intCast(i);
        const pos_ea = try api.newData(&pos_e, &.{@intCast(k_ext_len)}, .int32);
        defer api.free(pos_ea);
        const ke = try makeBf16Buf(al, &.{ @intCast(k_ext_len), @intCast(hkv * d) }, 0x9301, 1.0e5);
        defer {
            api.free(ke.arr);
            al.free(ke.host);
        }
        const ve = try makeBf16Buf(al, &.{ @intCast(k_ext_len), @intCast(hkv * d) }, 0x9302, 1.0e5);
        defer {
            api.free(ve.arr);
            al.free(ve.host);
        }
        const qe = try makeBf16Buf(al, &.{ 1, @intCast(hq_w * d) }, 0x9303, 1.0e5);
        defer {
            api.free(qe.arr);
            al.free(qe.host);
        }
        for ([_]GlobalKvMode{ .bf16, .sym_i8_gs16, .kv4_affine }) |km| {
            const ce = try api.zerosOnGpu(&.{ @intCast(k_ext_len), @intCast(km.rowBytes(hkv, d)) }, .uint8);
            defer api.free(ce);
            try globalWrite(ke.arr, ve.arr, pos_ea, ce, km);
            const oe = try attention(qe.arr, ce, k_ext_len - 1, hkv, false, 0, 0, km);
            defer api.free(oe);
            const oef = try api.astype(oe, .float32);
            defer api.free(oef);
            for (try api.data(f32, oef)) |v| try testing.expect(std.math.isFinite(v));
        }
    }
}
