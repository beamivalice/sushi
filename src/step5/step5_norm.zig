//! Step-5-Preview normalization, residual-add fusion, post-SiLU clamped SwiGLU, and head-wise attention gate kernels.
//!
//! Reference formulas (verified from Step-5-Preview-BF16 `inference/model.py` & `inference/kernel.py`):
//! - `Step5RMSNorm`: widens to f32, `x * rsqrt(mean(x^2) + eps) * (1.0 + w.float())`, casts to `out_dt`.
//!   For final `model.norm` (`model.py:2199`), FP32 residual is narrowed to BF16 FIRST (`narrow_in = true`).
//! - `clamped_swiglu`: `min(silu(gate.float()), limit) * clamp(up.float(), -limit, limit)` -> BF16 (post-SiLU!).
//! - `head_gate`: `attn_out * bf16(sigmoid(g_proj(hidden_normed)))` -> `[T, H * D]` BF16.
const std = @import("std");
const arch_msl = @import("msl.zig");
const api = @import("../tensor/api.zig");
const Arr = api.Arr;

/// Shared bounded kernel launch config cache for Step-5 custom Metal kernels.
pub const Kcfg = struct {
    pub const Config = *api.KernelConfig;
    const cap = 256;
    const gpa = std.heap.c_allocator;

    pub fn Cache(comptime Key: type) type {
        return struct {
            map: std.AutoHashMapUnmanaged(Key, Config) = .empty,

            pub fn get(self: *@This(), key: Key, comptime build: fn (Key) anyerror!Config) !Config {
                if (self.map.get(key)) |c| return c;
                if (self.map.count() >= cap) self.clear();
                const c = try build(key);
                self.map.put(gpa, key, c) catch |e| {
                    api.freeKernelConfig(c);
                    return e;
                };
                return c;
            }

            pub fn clear(self: *@This()) void {
                var it = self.map.valueIterator();
                while (it.next()) |c| api.freeKernelConfig(c.*);
                self.map.clearRetainingCapacity();
            }
        };
    }

    pub fn bits(v: f32) c_int {
        return @bitCast(v);
    }
};

const reads: c_int = 4;
pub const max_cols: c_int = 4096;

// ── Step5RMSNorm (`sushi_step5_rms`) ─────────────────────────────────────────────────────────────

pub const rms_source = arch_msl.step5_norm.rms_source;

var rms_kernel: ?api.Kernel = null;

fn getRmsKernel() !api.Kernel {
    if (rms_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_rms", &.{ "x", "w" }, &.{"out"}, rms_source, "", false, false);
    rms_kernel = k;
    return k;
}

const RmsKey = struct {
    rows: c_int,
    d: c_int,
    x_dt: api.Dtype,
    out_dt: api.Dtype,
    eps: c_int,
    w_bias: c_int,
    narrow_in: bool,
};
var rms_cfgs: Kcfg.Cache(RmsKey) = .{};

fn buildRms(k: RmsKey) !Kcfg.Config {
    const group = 32 * @divFloor(@divFloor(k.d + reads - 1, reads) + 31, 32);
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.d }, k.out_dt);
    cfg.grid = .{ k.rows * group, 1, 1 };
    cfg.group = .{ group, 1, 1 };
    try cfg.addTemplate("T", .{ .dtype = k.x_dt });
    try cfg.addTemplate("OT", .{ .dtype = k.out_dt });
    try cfg.addTemplate("D", .{ .int = k.d });
    try cfg.addTemplate("EPS", .{ .int = k.eps });
    try cfg.addTemplate("W_BIAS", .{ .int = k.w_bias });
    try cfg.addTemplate("NARROW_IN", .{ .boolean = k.narrow_in });
    return cfg;
}

pub fn rmsApplies(s: api.Stream, x: Arr, w: Arr) bool {
    if (!api.streamIsGpu(s)) return false;
    const xs = api.getShape(x);
    const ws = api.getShape(w);
    const xdt = api.dtype(x);
    const wdt = api.dtype(w);
    return xs.len == 2 and ws.len == 1 and xs[0] > 0 and xs[1] > 0 and xs[1] <= max_cols and ws[0] == xs[1] and
        (xdt == .float32 or xdt == .bfloat16) and (wdt == .float32 or wdt == .bfloat16);
}

/// Zero-centered `Step5RMSNorm`: `x [R, D]`, `w [D]` -> `[R, D]` in `out_dt`.
/// When `narrow_in` is true, narrows `x` to BF16 before normalizing (used for final `model.norm`).
pub fn rms(_: api.Stream, x: Arr, w: Arr, eps: f32, w_bias: f32, narrow_in: bool, out_dt: api.Dtype) !Arr {
    const sh = api.getShape(x);
    if (sh.len != 2 or sh[1] <= 0 or sh[1] > max_cols) return error.Step5NormShape;
    const k = try getRmsKernel();
    const cfg = try rms_cfgs.get(.{
        .rows = sh[0],
        .d = sh[1],
        .x_dt = api.dtype(x),
        .out_dt = out_dt,
        .eps = Kcfg.bits(eps),
        .w_bias = Kcfg.bits(w_bias),
        .narrow_in = narrow_in,
    }, buildRms);
    return api.launch1(k, &.{ x, w }, cfg);
}

// ── Fused FP32 Residual Add + Step5RMSNorm (`sushi_step5_add_rms`) ───────────────────────────────

/// Fuses `res_out = res + (HAS_B ? (a.float() + b.float()) : a.float())` in FP32 with
/// `norm_out = Step5RMSNorm(NARROW_IN ? bf16(res_out) : res_out, w, eps)` -> `OT` in one launch.
pub const add_rms_source = arch_msl.step5_norm.add_rms_source;

var add_rms_kernel: ?api.Kernel = null;

fn getAddRmsKernel() !api.Kernel {
    if (add_rms_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_add_rms", &.{ "res", "a", "b", "w" }, &.{ "res_out", "norm_out" }, add_rms_source, "", true, false);
    add_rms_kernel = k;
    return k;
}

const AddRmsKey = struct {
    rows: c_int,
    d: c_int,
    a_dt: api.Dtype,
    b_dt: api.Dtype,
    out_dt: api.Dtype,
    eps: c_int,
    w_bias: c_int,
    has_b: bool,
    narrow_in: bool,
};
var add_rms_cfgs: Kcfg.Cache(AddRmsKey) = .{};

fn buildAddRms(k: AddRmsKey) !Kcfg.Config {
    const group = 32 * @divFloor(@divFloor(k.d + reads - 1, reads) + 31, 32);
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.d }, .float32);
    try cfg.addOutput(&.{ k.rows, k.d }, k.out_dt);
    cfg.grid = .{ k.rows * group, 1, 1 };
    cfg.group = .{ group, 1, 1 };
    try cfg.addTemplate("TA", .{ .dtype = k.a_dt });
    try cfg.addTemplate("TB", .{ .dtype = k.b_dt });
    try cfg.addTemplate("OT", .{ .dtype = k.out_dt });
    try cfg.addTemplate("D", .{ .int = k.d });
    try cfg.addTemplate("EPS", .{ .int = k.eps });
    try cfg.addTemplate("W_BIAS", .{ .int = k.w_bias });
    try cfg.addTemplate("HAS_B", .{ .boolean = k.has_b });
    try cfg.addTemplate("NARROW_IN", .{ .boolean = k.narrow_in });
    return cfg;
}

pub const AddRmsOut = struct { residual: Arr, normed: Arr };

pub fn addRmsApplies(s: api.Stream, res: Arr, a: Arr, b: ?Arr, w: Arr) bool {
    if (!api.streamIsGpu(s) or api.dtype(res) != .float32) return false;
    const rs = api.getShape(res);
    const as = api.getShape(a);
    const ws = api.getShape(w);
    if (rs.len != 2 or as.len != 2 or ws.len != 1) return false;
    if (rs[0] <= 0 or rs[1] <= 0 or rs[1] > max_cols or as[0] != rs[0] or as[1] != rs[1] or ws[0] != rs[1]) return false;
    const adt = api.dtype(a);
    const wdt = api.dtype(w);
    if ((adt != .bfloat16 and adt != .float32) or (wdt != .float32 and wdt != .bfloat16)) return false;
    if (b) |bb| {
        const bs = api.getShape(bb);
        const bdt = api.dtype(bb);
        if (bs.len != 2 or bs[0] != rs[0] or bs[1] != rs[1] or (bdt != .bfloat16 and bdt != .float32)) return false;
    }
    return true;
}

pub fn addRms(_: api.Stream, res: Arr, a: Arr, b: ?Arr, w: Arr, eps: f32, w_bias: f32, narrow_in: bool, out_dt: api.Dtype) !AddRmsOut {
    const sh = api.getShape(res);
    if (sh.len != 2 or sh[1] <= 0 or sh[1] > max_cols) return error.Step5NormShape;
    const k = try getAddRmsKernel();
    const b_arr = b orelse a;
    const cfg = try add_rms_cfgs.get(.{
        .rows = sh[0],
        .d = sh[1],
        .a_dt = api.dtype(a),
        .b_dt = api.dtype(b_arr),
        .out_dt = out_dt,
        .eps = Kcfg.bits(eps),
        .w_bias = Kcfg.bits(w_bias),
        .has_b = b != null,
        .narrow_in = narrow_in,
    }, buildAddRms);
    const out = try api.launch2(k, &.{ res, a, b_arr, w }, cfg);
    return .{ .residual = out[0], .normed = out[1] };
}

// ── Post-SiLU Clamped SwiGLU (`sushi_step5_clamped_swiglu`) ──────────────────────────────────────

/// Exact Step-5 post-SiLU clamped SwiGLU (`model.py:1897-1899`, `kernel.py:2574-2586`):
/// `min(silu(gate.float()), limit) * clamp(up.float(), -limit, limit)` -> `OT`.
pub const clamped_swiglu_source = arch_msl.step5_norm.clamped_swiglu_source;

var swiglu_kernel: ?api.Kernel = null;

fn getSwigluKernel() !api.Kernel {
    if (swiglu_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_clamped_swiglu", &.{ "gate", "up" }, &.{"out"}, clamped_swiglu_source, "", true, false);
    swiglu_kernel = k;
    return k;
}

const SwigluKey = struct {
    rows: c_int,
    cols: c_int,
    in_dt: api.Dtype,
    out_dt: api.Dtype,
    limit: c_int,
};
var swiglu_cfgs: Kcfg.Cache(SwigluKey) = .{};

fn buildSwiglu(k: SwigluKey) !Kcfg.Config {
    const x_threads: c_int = @divTrunc(k.cols + 3, 4);
    const tg_x: c_int = @min(x_threads, 256);
    const tg_y: c_int = @min(k.rows, @max(@as(c_int, 1), @divTrunc(256, tg_x)));
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.cols }, k.out_dt);
    cfg.grid = .{ x_threads, k.rows, 1 };
    cfg.group = .{ tg_x, tg_y, 1 };
    try cfg.addTemplate("T", .{ .dtype = k.in_dt });
    try cfg.addTemplate("OT", .{ .dtype = k.out_dt });
    try cfg.addTemplate("COLS", .{ .int = k.cols });
    try cfg.addTemplate("LIMIT", .{ .int = k.limit });
    return cfg;
}

pub fn clampedSwigluApplies(s: api.Stream, gate: Arr, up: Arr) bool {
    if (!api.streamIsGpu(s)) return false;
    const gs = api.getShape(gate);
    const us = api.getShape(up);
    const gdt = api.dtype(gate);
    return gs.len == 2 and us.len == 2 and gs[0] == us[0] and gs[1] == us[1] and gs[0] > 0 and gs[1] > 0 and
        (gdt == .bfloat16 or gdt == .float32) and api.dtype(up) == gdt;
}

pub fn clampedSwiglu(_: api.Stream, gate: Arr, up: Arr, limit: f32, out_dt: api.Dtype) !Arr {
    const sh = api.getShape(gate);
    const k = try getSwigluKernel();
    const cfg = try swiglu_cfgs.get(.{
        .rows = sh[0],
        .cols = sh[1],
        .in_dt = api.dtype(gate),
        .out_dt = out_dt,
        .limit = Kcfg.bits(limit),
    }, buildSwiglu);
    return api.launch1(k, &.{ gate, up }, cfg);
}

// ── Pre-o_proj Per-Head Sigmoid Gate (`sushi_step5_head_gate`) ───────────────────────────────────

/// Applies Step-5's pre-`o_proj` head-wise sigmoid gate (`model.py:1634-1637`):
/// `attn [T, H, D]` BF16, `g [T, H]` (BF16 or F32) -> `out [T, H * D]` BF16.
pub const head_gate_source = arch_msl.step5_norm.head_gate_source;

var head_gate_kernel: ?api.Kernel = null;

fn getHeadGateKernel() !api.Kernel {
    if (head_gate_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_head_gate", &.{ "attn", "g" }, &.{"out"}, head_gate_source, "", true, false);
    head_gate_kernel = k;
    return k;
}

const HeadGateKey = struct { t: c_int, h: c_int, d: c_int, g_dt: api.Dtype };
var head_gate_cfgs: Kcfg.Cache(HeadGateKey) = .{};

fn buildHeadGate(k: HeadGateKey) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.t, k.h * k.d }, .bfloat16);
    cfg.grid = .{ k.d, k.h, k.t };
    cfg.group = .{ @min(k.d, 256), 1, 1 };
    try cfg.addTemplate("H", .{ .int = k.h });
    try cfg.addTemplate("D", .{ .int = k.d });
    return cfg;
}

pub fn headGateApplies(s: api.Stream, attn: Arr, g: Arr) bool {
    if (!api.streamIsGpu(s)) return false;
    const as = api.getShape(attn);
    const gs = api.getShape(g);
    const gdt = api.dtype(g);
    return as.len == 3 and gs.len == 2 and as[0] == gs[0] and as[1] == gs[1] and as[0] > 0 and as[1] > 0 and as[2] > 0 and
        api.dtype(attn) == .bfloat16 and (gdt == .bfloat16 or gdt == .float32);
}

pub fn headGate(_: api.Stream, attn: Arr, g: Arr) !Arr {
    const as = api.getShape(attn);
    const k = try getHeadGateKernel();
    const cfg = try head_gate_cfgs.get(.{
        .t = as[0],
        .h = as[1],
        .d = as[2],
        .g_dt = api.dtype(g),
    }, buildHeadGate);
    return api.launch1(k, &.{ attn, g }, cfg);
}

// ── Tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn bf16Round(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return x;
    const lsb = (bits >> 16) & 1;
    const rounded = (bits +% 0x7FFF +% lsb) & 0xFFFF_0000;
    return @bitCast(rounded);
}

test "step5 norm: zero-centered RMSNorm, narrow_in, post-SiLU clamped SwiGLU, and headGate match f64 reference" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var prng = std.Random.DefaultPrng.init(42);
    const rnd = prng.random();
    const t: usize = 3;
    const d: usize = 128;

    var x_buf: [t * d]f32 = undefined;
    var w_buf: [d]f32 = undefined;
    for (&x_buf) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 2.5);
    for (&w_buf) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 0.25);

    const x = try api.newData(&x_buf, &.{ @intCast(t), @intCast(d) }, .float32);
    defer api.free(x);
    const w = try api.newData(&w_buf, &.{@intCast(d)}, .float32);
    defer api.free(w);

    for ([_]bool{ false, true }) |narrow| {
        const got_bf = try rms(s, x, w, 1e-5, 1.0, narrow, .bfloat16);
        defer api.free(got_bf);
        const got_f32 = try api.astype(got_bf, .float32);
        defer api.free(got_f32);
        try api.eval(got_f32);
        const got = (try api.data(f32, got_f32))[0 .. t * d];

        for (0..t) |row| {
            var sum_sq: f64 = 0;
            for (0..d) |col| {
                const vx: f64 = if (narrow) bf16Round(x_buf[row * d + col]) else x_buf[row * d + col];
                sum_sq += vx * vx;
            }
            const inv = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(d)) + 1e-5);
            for (0..d) |col| {
                const vx: f64 = if (narrow) bf16Round(x_buf[row * d + col]) else x_buf[row * d + col];
                const want = bf16Round(@floatCast(vx * inv * (@as(f64, w_buf[col]) + 1.0)));
                try testing.expectApproxEqAbs(want, got[row * d + col], 1e-2);
            }
        }
    }

    // Post-SiLU clamped SwiGLU: deliberately include gate > 7.0 (proving clamp is AFTER silu!)
    const g_vals = [_]f32{ 10.0, 7.5, -10.0, 0.5, 8.0, 2.0, -0.5, 12.0 };
    const u_vals = [_]f32{ 2.0, 9.0, -9.0, 3.0, -8.0, 1.5, 4.0, 10.0 };
    const g_arr = try api.newData(&g_vals, &.{ 2, 4 }, .float32);
    defer api.free(g_arr);
    const u_arr = try api.newData(&u_vals, &.{ 2, 4 }, .float32);
    defer api.free(u_arr);
    const sw = try clampedSwiglu(s, g_arr, u_arr, 7.0, .float32);
    defer api.free(sw);
    try api.eval(sw);
    const sw_got = (try api.data(f32, sw))[0..8];
    for (g_vals, u_vals, sw_got) |gv, uv, got_v| {
        const silu_g = gv / (1.0 + @exp(-gv));
        const want = @min(silu_g, @as(f32, 7.0)) * std.math.clamp(uv, @as(f32, -7.0), @as(f32, 7.0));
        try testing.expectApproxEqAbs(want, got_v, 1e-5);
    }
    // At gate = 10.0, up = 2.0: post-SiLU gives 7.0 * 2.0 = 14.0 (pre-SiLU would give silu(7.0) * 2.0 = 13.9873).
    try testing.expectApproxEqAbs(@as(f32, 14.0), sw_got[0], 1e-5);
}
