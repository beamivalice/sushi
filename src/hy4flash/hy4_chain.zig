//! Hy4's small f32 elementwise chains, each one launch that repeats the ops' arithmetic in their order with no fma
//! contraction, so every element is the chain's bytes: the engine's `fusedChain` takes BF16 chains only.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Arr = api.Arr;
const kcfg = @import("hy4_row.zig");
const kernel_contracts = @import("kernel_contracts.zig");
const expectError = @import("../test_expect.zig").expectError;

/// MLX's `Sigmoid` functor (`unary_ops.h`, the engine's `sushi_sigmoid`) on a float, plus the `sym_i8_gs16` unpacker
/// (signed `char` codes * `float16` scale, zero bias — exact match to `src/kernels/dsv41/dsv41_unpack_sym_i8.metal`).
const msl = @import("msl.zig").chain;
pub const header = msl.header;
pub const swiglu_source = msl.swiglu_source;
pub const swiglu_finish_prepare_source = msl.swiglu_finish_prepare_source;
pub const swiglu_finish_prepare_i8_source = msl.swiglu_finish_prepare_i8_source;
pub const groups_source = msl.groups_source;
pub const rows_source = msl.rows_source;
pub const gate_source = msl.gate_source;
pub const gate_into_source = msl.gate_into_source;
pub const gate_prepared_into_source = msl.gate_prepared_into_source;
pub const sink_softmax_causal_source = msl.sink_softmax_causal_source;
pub const sink_softmax_mask_source = msl.sink_softmax_mask_source;
pub const block_mask_source = msl.block_mask_source;
pub const ring_keys_source = msl.ring_keys_source;
pub const steel_scores_source = msl.steel_scores_source;
pub const steel_values_source = msl.steel_values_source;
pub const steel_scores_groups_source = msl.steel_scores_groups_source;
pub const steel_values_groups_source = msl.steel_values_groups_source;
pub const steel_scores_direct_source = msl.steel_scores_direct_source;
pub const steel_scores_direct_kv8_source = msl.steel_scores_direct_kv8_source;
pub const steel_values_direct_source = msl.steel_values_direct_source;
pub const steel_values_direct_kv8_source = msl.steel_values_direct_kv8_source;

var swiglu_kernel: ?api.Kernel = null;

fn getKernel(slot: *?api.Kernel, name: []const u8, ins: []const []const u8, src: [:0]const u8) !api.Kernel {
    return getKernelOuts(slot, name, ins, &.{"out"}, src);
}

fn getKernelOuts(slot: *?api.Kernel, name: []const u8, ins: []const []const u8, outs: []const []const u8, src: [:0]const u8) !api.Kernel {
    if (slot.*) |k| return k;
    const k = try api.createKernel(name, ins, outs, src, header, true, false);
    slot.* = k;
    return k;
}

/// Which launch a config is for, and its shape.
const Kind = enum { swiglu, swiglu_finish_prepare, swiglu_finish_prepare_i8, groups, rows, gated, gated_into, gated_prepared_into, sink_sm_causal, sink_sm_mask, ring_keys };
const Key = struct { kind: Kind, a: c_int, b: c_int, c: c_int = 0, d: c_int = 0, e: c_int = 0 };
var cfgs: kcfg.Cache(Key) = .{};

fn sinkSoftmaxGroup(n: c_int) c_int {
    const axis = n + 1;
    // Callers enforce `1 <= n <= 4095` (single 4-wide element pass per thread, max 1024 threads/TG).
    return 32 * @divTrunc(@divTrunc(axis + 3, 4) + 31, 32);
}

fn build(k: Key) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    // (outputs, grid x and y, threads a group)
    switch (k.kind) {
        .swiglu => {
            const out_dt: api.Dtype = @fromBackingInt(@intCast(k.d));
            try cfg.addOutput(&.{ k.a, k.b }, out_dt);
            cfg.grid = .{ k.a * k.b, 1, 1 };
            cfg.group = .{ @min(k.a * k.b, 256), 1, 1 };
            try cfg.addTemplate("OT", .{ .dtype = out_dt });
        },
        .swiglu_finish_prepare => {
            try cfg.addOutput(&.{ k.a, k.b }, .float16);
            cfg.grid = .{ @divExact(k.b, 128) * 32, k.a, 1 };
            cfg.group = .{ 32, 1, 1 };
            try cfg.addTemplate("DIM", .{ .int = k.b });
        },
        .swiglu_finish_prepare_i8 => {
            const blocks = @divExact(k.b, 128);
            const grid_x = std.math.cast(c_int, @as(i64, blocks) * 32) orelse return error.InvalidShape;
            try cfg.addOutput(&.{ k.a, k.b }, .int8);
            try cfg.addOutput(&.{ k.a, blocks }, .float32);
            cfg.grid = .{ grid_x, k.a, 1 };
            cfg.group = .{ 32, 1, 1 };
            try cfg.addTemplate("DIM", .{ .int = k.b });
        },
        .groups => {
            try cfg.addOutput(&.{ k.a, k.b + 1 }, .float32);
            cfg.grid = .{ k.b + 1, k.a, 1 };
            cfg.group = .{ @min(k.b + 1, 256), 1, 1 };
        },
        .rows => {
            const width = k.b * k.c;
            try cfg.addOutput(&.{ k.a, width }, .uint32);
            try cfg.addOutput(&.{ k.a, width }, .bool_);
            cfg.grid = .{ width, k.a, 1 };
            cfg.group = .{ @min(width, 256), 1, 1 };
        },
        .gated => {
            try cfg.addOutput(&.{ k.a, k.b }, .float32);
            cfg.grid = .{ k.b, k.a, 1 };
            cfg.group = .{ @min(k.b, 256), 1, 1 };
            try cfg.addTemplate("V", .{ .int = k.c });
        },
        .gated_into => {
            const out_dt: api.Dtype = @fromBackingInt(@intCast(k.d));
            try cfg.addOutput(&.{ k.e, k.b }, out_dt);
            cfg.grid = .{ k.b, k.a, 1 };
            cfg.group = .{ @min(k.b, 256), 1, 1 };
            try cfg.addTemplate("V", .{ .int = k.c });
            try cfg.addTemplate("OT", .{ .dtype = out_dt });
        },
        .gated_prepared_into => {
            try cfg.addOutput(&.{ k.e, k.b }, .float16);
            cfg.grid = .{ @divExact(k.b, 128) * 32, k.a, 1 };
            cfg.group = .{ 32, 1, 1 };
            try cfg.addTemplate("V", .{ .int = k.c });
            try cfg.addTemplate("HV", .{ .int = k.b });
        },
        .sink_sm_causal, .sink_sm_mask => {
            const heads_first = (k.d & 1) != 0;
            const single = (k.d & 4) != 0;
            const out_shape = if (heads_first) [_]c_int{ k.a, k.b, k.c } else [_]c_int{ k.b, k.a, k.c };
            const group = sinkSoftmaxGroup(k.c);
            try cfg.addOutput(&out_shape, .float32);
            cfg.grid = .{ k.a * k.b * group, 1, 1 };
            cfg.group = .{ group, 1, 1 };
            try cfg.addTemplate("HEADS_FIRST", .{ .boolean = heads_first });
            try cfg.addTemplate("SINGLE", .{ .boolean = single });
            if (k.kind == .sink_sm_mask) {
                try cfg.addTemplate("MASK_BOOL", .{ .boolean = (k.d & 2) != 0 });
            }
        },
        .ring_keys => {
            const width = k.c + k.d;
            const pe_dt: api.Dtype = @fromBackingInt(@intCast(k.e));
            try cfg.addOutput(&.{ k.a, k.b, k.c }, .float32);
            try cfg.addOutput(&.{ k.a, k.b, k.d }, pe_dt);
            cfg.grid = .{ width, k.b, k.a };
            cfg.group = .{ @min(width, 256), 1, 1 };
            try cfg.addTemplate("PE_OUT", .{ .dtype = pe_dt });
        },
    }
    return cfg;
}

/// Whether `swiglu` takes `g` and `u`: f32 of one shape on a GPU stream.
pub fn swigluApplies(s: api.Stream, g: Arr, u: Arr) bool {
    const gd = api.dtype(g);
    const ud = api.dtype(u);
    return api.streamIsGpu(s) and (gd == .float32 or gd == .bfloat16) and (ud == .float32 or ud == .bfloat16) and
        std.mem.eql(c_int, api.getShape(g), api.getShape(u)) and api.size(g) > 0;
}

/// `silu(g) · u` in f32, `g` and `u` of one shape. The caller frees the result.
pub fn swiglu(s: api.Stream, g: Arr, u: Arr) !Arr {
    return swigluAs(s, g, u, .float32);
}

/// `swiglu`'s launch with its output in `out_dt` (BF16 or f32): the gate and up rows as stored, no casts around it.
pub fn swigluAs(s: api.Stream, g: Arr, u: Arr, out_dt: api.Dtype) !Arr {
    const k = try getKernel(&swiglu_kernel, "sushi_hy4_swiglu", &.{ "g", "u" }, swiglu_source);
    const sh = api.getShape(g);
    const rows: c_int = if (sh.len == 2) sh[0] else 1;
    const cfg = try cfgs.get(.{
        .kind = .swiglu,
        .a = rows,
        .b = @divExact(@as(c_int, @intCast(api.size(g))), rows),
        .c = @backingInt(api.dtype(g)),
        .d = @backingInt(out_dt),
        .e = @backingInt(api.dtype(u)),
    }, build);
    var out: [1]Arr = undefined;
    try applyOuts(s, k, &.{ g, u }, cfg, &out);
    if (sh.len == 2) return out[0];
    defer api.free(out[0]);
    return api.reshape(out[0], sh);
}

var swiglu_finish_prepare_kernel: ?api.Kernel = null;
var swiglu_finish_prepare_i8_kernel: ?api.Kernel = null;

/// `silu(gate) · up` from the two banks' unfinished GEMM rows (`hy4_stq.applyInner`), finished with their `svh`, then
/// prepared for the down bank (`suh`, Hadamard, f16): the finishes, the SwiGLU and the prepare in one launch, their
/// bytes.
pub fn swigluFinishPrepare(s: api.Stream, g_inner: Arr, g_svh: Arr, u_inner: Arr, u_svh: Arr, d_suh: Arr) !Arr {
    const k = try getKernel(&swiglu_finish_prepare_kernel, "sushi_hy4_swiglu_finish_prepare", &.{ "g_inner", "g_svh", "u_inner", "u_svh", "d_suh" }, swiglu_finish_prepare_source);
    const sh = api.getShape(g_inner);
    const cfg = try cfgs.get(.{ .kind = .swiglu_finish_prepare, .a = sh[0], .b = sh[1] }, build);
    var out: [1]Arr = undefined;
    try applyOuts(s, k, &.{ g_inner, g_svh, u_inner, u_svh, d_suh }, cfg, &out);
    return out[0];
}

pub fn swigluFinishPrepareI8(s: api.Stream, g_inner: Arr, g_svh: Arr, u_inner: Arr, u_svh: Arr, d_suh: Arr) ![2]Arr {
    const sh = api.getShape(g_inner);
    if (sh.len != 2 or sh[0] <= 0 or !kernel_contracts.Chain.swigluFinishPrepareI8DimFits(sh[1])) return error.InvalidShape;
    const k = try getKernelOuts(&swiglu_finish_prepare_i8_kernel, "sushi_hy4_swiglu_finish_prepare_i8", &.{ "g_inner", "g_svh", "u_inner", "u_svh", "d_suh" }, &.{ "out", "out_s" }, swiglu_finish_prepare_i8_source);
    const cfg = try cfgs.get(.{ .kind = .swiglu_finish_prepare_i8, .a = sh[0], .b = sh[1] }, build);
    var out: [2]Arr = undefined;
    try applyOuts(s, k, &.{ g_inner, g_svh, u_inner, u_svh, d_suh }, cfg, &out);
    return out;
}

/// `recallAt`'s groups [T, take + 1] f32: the picks `order` [T, take] (int32) widened, then each row's own group
/// `floor((p0 + t) / ratio)` (the arange, the Divide and the Floor).
var groups_kernel: ?api.Kernel = null;
var rows_kernel: ?api.Kernel = null;

fn intsArr(v: []const i32) !Arr {
    return api.newData(v.ptr, &.{@intCast(v.len)}, .int32);
}

/// `recallAt`'s groups on a GPU stream from the top-k picks `order` [T, take] int32 (take ≥ 1). The caller frees.
pub fn recallGroups(s: api.Stream, order: Arr, p0: c_int, ratio: c_int) !Arr {
    const k = try getKernel(&groups_kernel, "sushi_hy4_recall_groups", &.{ "order", "meta" }, groups_source);
    const sh = api.getShape(order);
    const mv = [_]i32{ p0, ratio };
    const meta = try intsArr(&mv);
    defer api.free(meta);
    const cfg = try cfgs.get(.{ .kind = .groups, .a = sh[0], .b = sh[1] }, build);
    var out: [1]Arr = undefined;
    try applyOuts(s, k, &.{ order, meta }, cfg, &out);
    return out[0];
}

/// `fwd.recalledRows` on a GPU stream over `groups` [T, k] f32: the key rows [T, k·ratio] uint32 and the keep mask
/// (bool). The caller frees both.
pub fn recalledRows(s: api.Stream, groups: Arr, p0: c_int, n: c_int, ratio: c_int) !struct { rows: Arr, keep: Arr } {
    const k = try getKernelOuts(&rows_kernel, "sushi_hy4_recalled_rows", &.{ "groups", "meta" }, &.{ "rows", "keep" }, rows_source);
    const sh = api.getShape(groups);
    const mv = [_]i32{ p0, ratio, n };
    const meta = try intsArr(&mv);
    defer api.free(meta);
    const cfg = try cfgs.get(.{ .kind = .rows, .a = sh[0], .b = sh[1], .c = ratio }, build);
    var out: [2]Arr = undefined;
    try applyOuts(s, k, &.{ groups, meta }, cfg, &out);
    return .{ .rows = out[0], .keep = out[1] };
}

fn applyOuts(_: api.Stream, k: api.Kernel, inputs: []const Arr, cfg: kcfg.Config, outs: []Arr) !void {
    try api.launch(k, inputs, cfg, outs);
}

/// The attention output gate: `u ⊙ σ(gate)` with `u` [H, T, v] (any strides) and the gate's rows [T, H·v] as stored,
/// widened, written [T, H·v] as `W_o` reads them (the Cast, the Sigmoid, the Multiply and the transpose's copy).
var gate_kernel: ?api.Kernel = null;

/// Whether `gated` takes `u` [H, T, v] f32 and `gate` [T, H·v] (BF16 or f32) on a GPU stream.
pub fn gatedApplies(s: api.Stream, u: Arr, gate: Arr) bool {
    const us = api.getShape(u);
    const gs = api.getShape(gate);
    const gd = api.dtype(gate);
    return api.streamIsGpu(s) and us.len == 3 and gs.len == 2 and api.dtype(u) == .float32 and
        (gd == .bfloat16 or gd == .float32) and gs[0] == us[1] and gs[1] == us[0] * us[2] and
        kernel_contracts.Chain.gatedVFits(us[2]);
}

/// `u ⊙ σ(gate)` as [T, H·v] f32. The caller frees the result.
pub fn gated(s: api.Stream, u: Arr, gate: Arr) !Arr {
    if (gate_kernel == null) {
        // `u` is read through its strides: the value product's [H, T, v] as it stands.
        gate_kernel = try api.createKernel("sushi_hy4_gated", &.{ "u", "gate" }, &.{"out"}, gate_source, header, false, false);
    }
    const gs = api.getShape(gate);
    const cfg = try cfgs.get(.{ .kind = .gated, .a = gs[0], .b = gs[1], .c = api.getShape(u)[2] }, build);
    var out: [1]Arr = undefined;
    try applyOuts(s, gate_kernel.?, &.{ u, gate }, cfg, &out);
    return out[0];
}

var gate_into_kernel: ?api.Kernel = null;

/// Whether `gatedInto` takes `u` and `gate` into `dst`: an engine stream, `gated`'s shapes, `dst` as wide as the gate
/// in BF16 or f32.
pub fn gatedIntoApplies(s: api.Stream, u: Arr, gate: Arr, dst: Arr) bool {
    if (!api.isStream(s) or !gatedApplies(s, u, gate)) return false;
    const ds = api.getShape(dst);
    const dd = api.dtype(dst);
    return ds.len == 2 and ds[1] == api.getShape(gate)[1] and (dd == .bfloat16 or dd == .float32);
}

/// `gated`'s rows written into `dst` from row `r0`, in `dst`'s dtype: a span's gated rows land in the chunk's block
/// that `W_o` reads, with no join after the spans.
pub fn gatedInto(_: api.Stream, u: Arr, gate: Arr, dst: Arr, r0: c_int) !void {
    if (gate_into_kernel == null) {
        gate_into_kernel = try api.createKernel("sushi_hy4_gated_into", &.{ "u", "gate", "row0" }, &.{"out"}, gate_into_source, header, false, false);
    }
    const gs = api.getShape(gate);
    const ds = api.getShape(dst);
    const cfg = try cfgs.get(.{ .kind = .gated_into, .a = gs[0], .b = gs[1], .c = api.getShape(u)[2], .d = @backingInt(api.dtype(dst)), .e = ds[0] }, build);
    const rv = [_]i32{r0};
    const row0 = try intsArr(&rv);
    defer api.free(row0);
    api.free(try api.launchInto(gate_into_kernel.?, &.{ u, gate, row0 }, cfg, dst));
}

var gate_prepared_into_kernel: ?api.Kernel = null;

/// Whether `gatedPreparedInto` serves: `gatedIntoApplies`' shapes, an f16 `dst` and `suh` as wide as the gate, in
/// whole 128-column blocks.
pub fn gatedPreparedIntoApplies(s: api.Stream, u: Arr, gate: Arr, suh: Arr, dst: Arr) bool {
    if (!api.isStream(s) or !gatedApplies(s, u, gate)) return false;
    const gs = api.getShape(gate);
    const ds = api.getShape(dst);
    return ds.len == 2 and ds[1] == gs[1] and kernel_contracts.Chain.gatedPreparedIntoFits(api.getShape(u)[2], gs[1]) and
        api.dtype(dst) == .float16 and api.dtype(suh) == .float16 and api.size(suh) == @as(usize, @intCast(gs[1]));
}

/// `gatedInto` with `W_o`'s input preparation in the launch: the span's gated rows written to `dst` from row `r0` as
/// `exl3.kernels.prepareIndexed` makes them from their BF16 rounding (scaled by `suh`, Hadamard-rotated, f16).
pub fn gatedPreparedInto(_: api.Stream, u: Arr, gate: Arr, suh: Arr, dst: Arr, r0: c_int) !void {
    if (gate_prepared_into_kernel == null) {
        gate_prepared_into_kernel = try api.createKernel("sushi_hy4_gated_prepared_into", &.{ "u", "gate", "suh", "row0" }, &.{"out"}, gate_prepared_into_source, header, false, false);
    }
    const gs = api.getShape(gate);
    const ds = api.getShape(dst);
    const cfg = try cfgs.get(.{ .kind = .gated_prepared_into, .a = gs[0], .b = gs[1], .c = api.getShape(u)[2], .e = ds[0] }, build);
    const rv = [_]i32{r0};
    const row0 = try intsArr(&rv);
    defer api.free(row0);
    api.free(try api.launchInto(gate_prepared_into_kernel.?, &.{ u, gate, suh, row0 }, cfg, dst));
}

var sink_sm_causal_kernel: ?api.Kernel = null;
var sink_sm_mask_kernel: ?api.Kernel = null;

pub fn sinkSoftmaxCausalApplies(s: api.Stream, a: Arr, b: Arr, sinks: Arr, heads_first: bool) bool {
    const sa = api.getShape(a);
    const sb = api.getShape(b);
    const ss = api.getShape(sinks);
    const sdt = api.dtype(sinks);
    if (!api.streamIsGpu(s) or sa.len != 3 or !std.mem.eql(c_int, sa, sb) or ss.len != 1) return false;
    if (api.dtype(a) != .float32 or api.dtype(b) != .float32) return false;
    if (sdt != .float32 and sdt != .bfloat16) return false;
    const h = if (heads_first) sa[0] else sa[1];
    const t = if (heads_first) sa[1] else sa[0];
    const n = sa[2];
    if (h <= 0 or t <= 0 or n <= 0 or n >= 4096 or ss[0] != h) return false;
    return @as(i64, h) * @as(i64, t) * @as(i64, sinkSoftmaxGroup(n)) <= std.math.maxInt(c_int);
}

pub fn sinkSoftmaxMaskApplies(s: api.Stream, a: Arr, b: Arr, mask: Arr, sinks: Arr, heads_first: bool) bool {
    if (!sinkSoftmaxCausalApplies(s, a, b, sinks, heads_first)) return false;
    const sa = api.getShape(a);
    return maskFits(mask, if (heads_first) sa[1] else sa[0], sa[2]);
}

pub fn maskFits(mask: Arr, t: c_int, n: c_int) bool {
    const sm = api.getShape(mask);
    const mdt = api.dtype(mask);
    return sm.len == 2 and sm[0] == t and sm[1] == n and (mdt == .bool_ or mdt == .float32);
}

pub fn sinkSoftmaxCausal(s: api.Stream, a: Arr, b: Arr, sinks: Arr, scale: f32, p0: c_int, window: c_int, heads_first: bool) !Arr {
    return sinkSoftmaxCausalImpl(s, a, b, sinks, scale, p0, window, heads_first, false);
}

pub fn sinkSoftmaxCausalSingle(s: api.Stream, a: Arr, sinks: Arr, scale: f32, p0: c_int, window: c_int, heads_first: bool) !Arr {
    return sinkSoftmaxCausalImpl(s, a, a, sinks, scale, p0, window, heads_first, true);
}

fn sinkSoftmaxCausalImpl(s: api.Stream, a: Arr, b: Arr, sinks: Arr, scale: f32, p0: c_int, window: c_int, heads_first: bool, single: bool) !Arr {
    const sa = api.getShape(a);
    const h = if (heads_first) sa[0] else sa[1];
    const t = if (heads_first) sa[1] else sa[0];
    const n = sa[2];
    if (h <= 0 or t <= 0 or n <= 0 or n >= 4096) return error.InvalidShape;
    const k = try getKernel(&sink_sm_causal_kernel, "sushi_hy4_sink_softmax_causal", &.{ "a", "b", "sinks", "meta" }, sink_softmax_causal_source);
    const mv = [_]i32{ h, t, n, p0, window, kcfg.bits(scale) };
    const meta = try intsArr(&mv);
    defer api.free(meta);
    const flags: c_int = @as(c_int, @intFromBool(heads_first)) | (@as(c_int, @intFromBool(single)) << 2);
    const cfg = try cfgs.get(.{ .kind = .sink_sm_causal, .a = h, .b = t, .c = n, .d = flags }, build);
    var out: [1]Arr = undefined;
    try applyOuts(s, k, &.{ a, b, sinks, meta }, cfg, &out);
    return out[0];
}

pub fn sinkSoftmaxMask(s: api.Stream, a: Arr, b: Arr, mask: Arr, sinks: Arr, scale: f32, heads_first: bool) !Arr {
    return sinkSoftmaxMaskImpl(s, a, b, mask, sinks, scale, heads_first, false);
}

pub fn sinkSoftmaxMaskSingle(s: api.Stream, a: Arr, mask: Arr, sinks: Arr, scale: f32, heads_first: bool) !Arr {
    return sinkSoftmaxMaskImpl(s, a, a, mask, sinks, scale, heads_first, true);
}

fn validateMask(mask: Arr, t: c_int, n: c_int) !bool {
    const mdt = api.dtype(mask);
    if (mdt != .bool_ and mdt != .float32) return error.UnsupportedDtype;
    if (!maskFits(mask, t, n)) return error.InvalidShape;
    return mdt == .bool_;
}

fn sinkSoftmaxMaskImpl(s: api.Stream, a: Arr, b: Arr, mask: Arr, sinks: Arr, scale: f32, heads_first: bool, single: bool) !Arr {
    const sa = api.getShape(a);
    const h = if (heads_first) sa[0] else sa[1];
    const t = if (heads_first) sa[1] else sa[0];
    const n = sa[2];
    if (h <= 0 or t <= 0 or n <= 0 or n >= 4096) return error.InvalidShape;
    const mask_bool = try validateMask(mask, t, n);
    const k = try getKernel(&sink_sm_mask_kernel, "sushi_hy4_sink_softmax_mask", &.{ "a", "b", "mask", "sinks", "meta" }, sink_softmax_mask_source);
    const mv = [_]i32{ h, t, n, kcfg.bits(scale) };
    const meta = try intsArr(&mv);
    defer api.free(meta);
    const flags: c_int = @as(c_int, @intFromBool(heads_first)) | (@as(c_int, @intFromBool(mask_bool)) << 1) | (@as(c_int, @intFromBool(single)) << 2);
    const cfg = try cfgs.get(.{ .kind = .sink_sm_mask, .a = h, .b = t, .c = n, .d = flags }, build);
    var out: [1]Arr = undefined;
    try applyOuts(s, k, &.{ a, b, mask, sinks, meta }, cfg, &out);
    return out[0];
}

var block_mask_kernel: ?api.Kernel = null;

/// Builds DFly2's block mask `[t, p0 + t]` f32 in a single launch: `keep` over columns `0..p0` (all visible when
/// null), causal within the `t` block columns `p0..p0 + t`. Caller frees the returned array.
pub fn blockMask(s: api.Stream, t: c_int, p0: c_int, keep: ?Arr) !Arr {
    if (t <= 0 or p0 < 0) return error.InvalidShape;
    if (keep) |kp| {
        if (api.dtype(kp) != .bool_ or api.size(kp) < @as(usize, @intCast(p0))) return error.InvalidShape;
    }
    const k = try getKernel(&block_mask_kernel, "sushi_hy4_dfly_block_mask", &.{ "keep_in", "meta" }, block_mask_source);
    const n = p0 + t;
    const dummy_v = [_]bool{true};
    const dummy: ?Arr = if (keep == null) try api.newData(&dummy_v, &.{1}, .bool_) else null;
    defer if (dummy) |d| {
        api.free(d);
    };
    const mv = [_]i32{ t, p0, @intFromBool(keep != null) };
    const meta = try intsArr(&mv);
    defer api.free(meta);
    var cfg: api.KernelConfig = .{};
    try cfg.addOutput(&.{ t, n }, .float32);
    cfg.grid = .{ n, t, 1 };
    cfg.group = .{ @min(n, 256), 1, 1 };
    var out: [1]Arr = undefined;
    try applyOuts(s, k, &.{ keep orelse dummy.?, meta }, &cfg, &out);
    return out[0];
}

var ring_keys_kernel: ?api.Kernel = null;

/// Whether `ringKeys` builds a sliding block's windows: a GPU stream, f32 or bf16 latent and rope, the ring full
/// from the block's first row on (the caller decides the block is a verify block).
pub fn ringKeysApplies(s: api.Stream, c: Arr, k_pe: Arr, t: c_int, p0: c_int, window: c_int, ring_p0: c_int) bool {
    const cs = api.getShape(c);
    const ps = api.getShape(k_pe);
    const cd = api.dtype(c);
    const pd = api.dtype(k_pe);
    return api.streamIsGpu(s) and cs.len == 2 and ps.len == 2 and cs[0] == ps[0] and cs[1] > 0 and ps[1] > 0 and
        (cd == .float32 or cd == .bfloat16) and (pd == .float32 or pd == .bfloat16) and
        t > 0 and window > 0 and ring_p0 + 1 > window and p0 + 1 >= window and p0 + t <= cs[0];
}

pub const RingKeys = struct { c: Arr, pe: Arr };

/// Each of a verify block's `t` rows' sliding window, widened to f32 in the order its one-row step reads the ring
/// (rotated at its own slot): [t, W, latent] and [t, W, rope], one launch for the block. The caller frees both.
pub fn ringKeys(s: api.Stream, c: Arr, k_pe: Arr, t: c_int, p0: c_int, window: c_int, ring_p0: c_int) !RingKeys {
    return ringKeysAs(s, c, k_pe, t, p0, window, ring_p0, .float32);
}

/// `ringKeys` writing `pe_out` at `pe_dt` (`.float32` or `.bfloat16`, for `steelScoresGroups`).
pub fn ringKeysAs(s: api.Stream, c: Arr, k_pe: Arr, t: c_int, p0: c_int, window: c_int, ring_p0: c_int, pe_dt: api.Dtype) !RingKeys {
    const k = try getKernelOuts(&ring_keys_kernel, "sushi_hy4_ring_keys", &.{ "c", "k_pe", "meta" }, &.{ "c_out", "pe_out" }, ring_keys_source);
    const lat = api.getShape(c)[1];
    const rope = api.getShape(k_pe)[1];
    const mv = [_]i32{ t, window, p0, ring_p0, lat, rope };
    const meta = try intsArr(&mv);
    defer api.free(meta);
    const cfg = try cfgs.get(.{ .kind = .ring_keys, .a = t, .b = window, .c = lat, .d = rope, .e = @backingInt(pe_dt) }, build);
    var out: [2]Arr = undefined;
    try applyOuts(s, k, &.{ c, k_pe, meta }, cfg, &out);
    return .{ .c = out[0], .pe = out[1] };
}

/// A decode row's two score products: over the latent keys (`s1`) and over the rope keys (`s2`), f32.
pub const Scores = struct { s1: Arr, s2: Arr };

const SteelPlan = kernel_contracts.Chain.SteelPlan;

/// MLX's choice for an f32 `[m, k] x [k, n]` product at these shapes (`steel_matmul` in the pinned mlx's
/// `matmul.cpp`): split-k into `parts` partitions of `pk` each, added in order, or one fused chain (`parts` 1); null where
/// MLX takes another kernel. The steel launches' bytes are MLX's only while this mirrors it: an mlx bump re-proves it.
fn steelPlan(m: c_int, n: c_int, k: c_int) ?SteelPlan {
    return kernel_contracts.Chain.steelPlan(m, n, k);
}

var steel_scores_kernel: ?api.Kernel = null;
var steel_values_kernel: ?api.Kernel = null;

const SteelKey = struct { h: c_int, n: c_int, w: c_int, r: c_int = 0, parts: c_int, pk: c_int, a0: c_int, a1: c_int, a2: c_int, a3: c_int = 0, scores: bool };
var steel_cfgs: kcfg.Cache(SteelKey) = .{};

/// The k-steps a simdgroup loads before its multiplies: 16 over the partitions, a divisor of the partition's steps.
fn batchOf(parts: c_int, pk: c_int) c_int {
    var u: c_int = @max(1, @divTrunc(16, parts));
    while (@rem(@divTrunc(pk, 8), u) != 0) u -= 1;
    return u;
}

fn steelBuild(k: SteelKey) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    if (k.scores) {
        const shape = if (k.a0 == 0) [3]c_int{ k.h, 1, k.n } else [3]c_int{ 1, k.h, k.n };
        try cfg.addOutput(&shape, .float32);
        try cfg.addOutput(&shape, .float32);
        cfg.grid = .{ @divExact(k.n, 8) * k.h * 4, 1, 1 };
        for ([_]struct { []const u8, c_int }{ .{ "N", k.n }, .{ "R", k.r }, .{ "QA", k.a0 }, .{ "PA", k.a1 }, .{ "CA", k.a2 }, .{ "EA", k.a3 } }) |kv|
            try cfg.addTemplate(kv[0], .{ .int = kv[1] });
    } else {
        const shape = if (k.a0 == 0) [3]c_int{ k.h, 1, k.w } else [3]c_int{ 1, k.h, k.w };
        try cfg.addOutput(&shape, .float32);
        cfg.grid = .{ @divExact(k.w, 8) * k.h * 4, 1, 1 };
        for ([_]struct { []const u8, c_int }{ .{ "W", k.w }, .{ "PA", k.a0 }, .{ "CA", k.a1 } }) |kv|
            try cfg.addTemplate(kv[0], .{ .int = kv[1] });
    }
    cfg.group = .{ k.h * 4, 1, 1 };
    try cfg.addTemplate("H", .{ .int = k.h });
    try cfg.addTemplate("U", .{ .int = batchOf(k.parts, k.pk) });
    try cfg.addTemplate("NPART", .{ .int = k.parts });
    try cfg.addTemplate("PK", .{ .int = k.pk });
    return cfg;
}

fn rowAxis(a: Arr) ?c_int {
    const sh = api.getShape(a);
    return switch (sh.len) {
        2 => 0,
        3 => if (sh[0] == 1 and sh[1] != 1) 1 else if (sh[1] == 1) 0 else null,
        else => null,
    };
}

fn rowsOf(a: Arr) c_int {
    const sh = api.getShape(a);
    return sh[@intCast(rowAxis(a).?)];
}

fn colsOf(a: Arr) c_int {
    const sh = api.getShape(a);
    return sh[sh.len - 1];
}

/// Whether `steelScores` takes these operands: an engine stream, one query row a head, and products `steelPlan` mirrors.
pub fn steelScoresApplies(s: api.Stream, q_lat: Arr, q_pe: Arr, c: Arr, k_pe: Arr) bool {
    if (!api.streamIsGpu(s) or !api.isStream(s)) return false;
    const qa = rowAxis(q_lat) orelse return false;
    const pa = rowAxis(q_pe) orelse return false;
    const ca = rowAxis(c) orelse return false;
    const ea = rowAxis(k_pe) orelse return false;
    _ = .{ qa, pa, ca, ea };
    if (api.dtype(q_lat) != .float32 or api.dtype(q_pe) != .float32 or api.dtype(c) != .float32 or api.dtype(k_pe) != .bfloat16) return false;
    const h = rowsOf(q_lat);
    const n = rowsOf(c);
    const lat = colsOf(c);
    const rope = colsOf(k_pe);
    if (rowsOf(q_pe) != h or rowsOf(k_pe) != n or colsOf(q_lat) != lat or colsOf(q_pe) != rope) return false;
    return kernel_contracts.Chain.steelScoresFits(h, n, lat, rope);
}

/// A decode row's score products over its keys in one launch, each element summed in MLX's order (`steelPlan`), so the
/// bytes are the op chain's `q_lat · cᵀ` and `q_pe · k_peᵀ`.
pub fn steelScores(s: api.Stream, q_lat: Arr, q_pe: Arr, c: Arr, k_pe: Arr) !Scores {
    if (steel_scores_kernel == null) {
        steel_scores_kernel = try api.createKernel("sushi_hy4_steel_scores", &.{ "ql", "qp", "c", "pe" }, &.{ "s1", "s2" }, steel_scores_source, "", false, false);
    }
    const h = rowsOf(q_lat);
    const n = rowsOf(c);
    const rope = colsOf(k_pe);
    if (rope < 0 or rope > 128) return error.Hy4SteelRope;
    const plan = steelPlan(h, n, colsOf(c)).?;
    const cfg = try steel_cfgs.get(.{ .h = h, .n = n, .w = colsOf(c), .r = rope, .parts = plan.parts, .pk = plan.pk, .a0 = rowAxis(q_lat).?, .a1 = rowAxis(q_pe).?, .a2 = rowAxis(c).?, .a3 = rowAxis(k_pe).?, .scores = true }, steelBuild);
    var out: [2]Arr = undefined;
    try applyOuts(s, steel_scores_kernel.?, &.{ q_lat, q_pe, c, k_pe }, cfg, &out);
    return .{ .s1 = out[0], .s2 = out[1] };
}

/// Whether `steelValues` takes `p` [H, 1, n] or [1, H, n] against `c`: an engine stream and a product `steelPlan` mirrors.
pub fn steelValuesApplies(s: api.Stream, p: Arr, c: Arr) bool {
    if (!api.streamIsGpu(s) or !api.isStream(s)) return false;
    _ = rowAxis(p) orelse return false;
    _ = rowAxis(c) orelse return false;
    if (api.dtype(p) != .float32 or api.dtype(c) != .float32) return false;
    const h = rowsOf(p);
    const n = rowsOf(c);
    const lat = colsOf(c);
    if (colsOf(p) != n) return false;
    return kernel_contracts.Chain.steelValuesFits(h, n, lat);
}

/// A decode row's value product `p · c` in one launch, summed in MLX's order, so the bytes are the op chain's.
pub fn steelValues(s: api.Stream, p: Arr, c: Arr) !Arr {
    if (steel_values_kernel == null) {
        steel_values_kernel = try api.createKernel("sushi_hy4_steel_values", &.{ "pp", "c" }, &.{"u"}, steel_values_source, "", false, false);
    }
    const h = rowsOf(p);
    const n = rowsOf(c);
    const lat = colsOf(c);
    const plan = steelPlan(h, lat, n).?;
    const cfg = try steel_cfgs.get(.{ .h = h, .n = n, .w = lat, .parts = plan.parts, .pk = plan.pk, .a0 = rowAxis(p).?, .a1 = rowAxis(c).?, .a2 = 0, .scores = false }, steelBuild);
    var out: [1]Arr = undefined;
    try applyOuts(s, steel_values_kernel.?, &.{ p, c }, cfg, &out);
    return out[0];
}

var steel_scores_groups_kernel: ?api.Kernel = null;
var steel_values_groups_kernel: ?api.Kernel = null;

const SteelGroupsKey = struct { h: c_int, n: c_int, w: c_int, r: c_int = 0, parts: c_int, pk: c_int, groups: c_int, scores: bool };
var steel_groups_cfgs: kcfg.Cache(SteelGroupsKey) = .{};

fn steelGroupsBuild(k: SteelGroupsKey) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    if (k.scores) {
        const shape = [_]c_int{ k.groups, k.h, k.n };
        try cfg.addOutput(&shape, .float32);
        try cfg.addOutput(&shape, .float32);
        cfg.grid = .{ @divExact(k.n, 8) * k.h * 4, k.groups, 1 };
        for ([_]struct { []const u8, c_int }{ .{ "N", k.n }, .{ "R", k.r } }) |kv|
            try cfg.addTemplate(kv[0], .{ .int = kv[1] });
    } else {
        const shape = [_]c_int{ k.groups, k.h, k.w };
        try cfg.addOutput(&shape, .float32);
        cfg.grid = .{ @divExact(k.w, 8) * k.h * 4, k.groups, 1 };
        for ([_]struct { []const u8, c_int }{ .{ "W", k.w }, .{ "N", k.n } }) |kv|
            try cfg.addTemplate(kv[0], .{ .int = kv[1] });
    }
    cfg.group = .{ k.h * 4, 1, 1 };
    try cfg.addTemplate("H", .{ .int = k.h });
    try cfg.addTemplate("U", .{ .int = batchOf(k.parts, k.pk) });
    try cfg.addTemplate("NPART", .{ .int = k.parts });
    try cfg.addTemplate("PK", .{ .int = k.pk });
    return cfg;
}

pub fn steelScoresGroupsFits(h: c_int, n: c_int, lat: c_int, rope: c_int) bool {
    return kernel_contracts.Chain.steelScoresFits(h, n, lat, rope);
}

pub fn steelValuesGroupsFits(h: c_int, n: c_int, lat: c_int) bool {
    return kernel_contracts.Chain.steelValuesFits(h, n, lat);
}

pub fn steelScoresGroupsApplies(s: api.Stream, groups: c_int, ql: Arr, qp: Arr, c: Arr, pe: Arr) bool {
    if (!api.streamIsGpu(s) or !api.isStream(s) or groups < 2) return false;
    const qs = api.getShape(ql);
    const ps = api.getShape(qp);
    const cs = api.getShape(c);
    const es = api.getShape(pe);
    if (qs.len != 4 or ps.len != 4 or cs.len != 3 or es.len != 3) return false;
    if (qs[0] != groups or ps[0] != groups or cs[0] != groups or es[0] != groups) return false;
    if (qs[1] != ps[1] or qs[2] != 1 or ps[2] != 1) return false;
    if (cs[1] != es[1] or cs[2] != qs[3] or ps[3] != es[2]) return false;
    if (api.dtype(ql) != .float32 or api.dtype(qp) != .float32 or api.dtype(c) != .float32 or api.dtype(pe) != .bfloat16) return false;
    return steelScoresGroupsFits(qs[1], cs[1], cs[2], es[2]);
}

pub fn steelScoresGroups(s: api.Stream, groups: c_int, ql: Arr, qp: Arr, c: Arr, pe: Arr) !Scores {
    const k = try getKernelOuts(&steel_scores_groups_kernel, "sushi_hy4_steel_scores_groups", &.{ "ql", "qp", "c", "pe" }, &.{ "s1", "s2" }, steel_scores_groups_source);
    const h = api.getShape(ql)[1];
    const n = api.getShape(c)[1];
    const lat = api.getShape(c)[2];
    const rope = api.getShape(pe)[2];
    if (rope < 0 or rope > 128) return error.Hy4SteelRope;
    const plan = steelPlan(h, n, lat).?;
    const cfg = try steel_groups_cfgs.get(.{ .h = h, .n = n, .w = lat, .r = rope, .parts = plan.parts, .pk = plan.pk, .groups = groups, .scores = true }, steelGroupsBuild);
    var out: [2]Arr = undefined;
    try applyOuts(s, k, &.{ ql, qp, c, pe }, cfg, &out);
    return .{ .s1 = out[0], .s2 = out[1] };
}

pub fn steelValuesGroupsApplies(s: api.Stream, groups: c_int, p: Arr, c: Arr) bool {
    if (!api.streamIsGpu(s) or !api.isStream(s) or groups < 2) return false;
    const ps = api.getShape(p);
    const cs = api.getShape(c);
    if (ps.len != 4 or cs.len != 3) return false;
    if (ps[0] != groups or cs[0] != groups or ps[2] != 1) return false;
    if (api.dtype(p) != .float32 or api.dtype(c) != .float32) return false;
    if (cs[1] != ps[3]) return false;
    return steelValuesGroupsFits(ps[1], ps[3], cs[2]);
}

pub fn steelValuesGroups(s: api.Stream, groups: c_int, p: Arr, c: Arr) !Arr {
    const k = try getKernelOuts(&steel_values_groups_kernel, "sushi_hy4_steel_values_groups", &.{ "pp", "c" }, &.{"u"}, steel_values_groups_source);
    const h = api.getShape(p)[1];
    const n = api.getShape(p)[3];
    const lat = api.getShape(c)[2];
    const plan = steelPlan(h, lat, n).?;
    const cfg = try steel_groups_cfgs.get(.{ .h = h, .n = n, .w = lat, .parts = plan.parts, .pk = plan.pk, .groups = groups, .scores = false }, steelGroupsBuild);
    var out: [1]Arr = undefined;
    try applyOuts(s, k, &.{ p, c }, cfg, &out);
    return out[0];
}

// ── Direct BF16 / inline-KV8 steel decode & verify attention (0 ct_int, bit-exact to steelPlan) ──

var steel_scores_direct_kernel: ?api.Kernel = null;
var steel_scores_direct_kv8_kernel: ?api.Kernel = null;
var steel_values_direct_kernel: ?api.Kernel = null;
var steel_values_direct_kv8_kernel: ?api.Kernel = null;

const types = @import("hy4_forward_types.zig");
pub const DirectMode = types.DirectMode;
pub const DirectKeys = types.DirectKeys;

const DirectKey = struct { h: c_int, n: c_int, w: c_int, r: c_int = 0, parts: c_int, pk: c_int, groups: c_int, mode: c_int, ksg: c_int = 1, scores: bool, out_hf: bool = false };
var steel_direct_cfgs: kcfg.Cache(DirectKey) = .{};

fn steelDirectBuild(k: DirectKey) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const tg: c_int = k.h * 4;
    if (k.scores) {
        const shape = [_]c_int{ k.groups, k.h, k.n };
        try cfg.addOutput(&shape, .float32);
        cfg.grid = .{ @divExact(k.n, 8) * tg, k.groups, 1 };
        cfg.group = .{ tg, 1, 1 };
        for ([_]struct { []const u8, c_int }{ .{ "N", k.n }, .{ "R", k.r }, .{ "MODE", k.mode } }) |kv|
            try cfg.addTemplate(kv[0], .{ .int = kv[1] });
    } else {
        const shape = if (k.out_hf) [_]c_int{ k.h, k.groups, k.w } else [_]c_int{ k.groups, k.h, k.w };
        try cfg.addOutput(&shape, .float32);
        const bn: c_int = if (k.ksg == 0) 8 else 16;
        cfg.grid = .{ @divExact(k.w, bn) * tg, k.groups, 1 };
        cfg.group = .{ tg, 1, 1 };
        for ([_]struct { []const u8, c_int }{ .{ "W", k.w }, .{ "MODE", k.mode }, .{ "KSG", k.ksg } }) |kv|
            try cfg.addTemplate(kv[0], .{ .int = kv[1] });
    }
    try cfg.addTemplate("H", .{ .int = k.h });
    try cfg.addTemplate("NPART", .{ .int = k.parts });
    try cfg.addTemplate("PK", .{ .int = k.pk });
    return cfg;
}

pub fn steelDirectFits(h: c_int, n: c_int, lat: c_int, rope: c_int) bool {
    return kernel_contracts.Chain.fits(.{ .h = h, .n = n, .lat = lat, .rope = rope });
}

/// Wide spans used a flattened H*T product. Only substitute direct steel if all three reduction orders agree.
pub fn sameDirectPlan(h: c_int, t: c_int, n: c_int, lat: c_int, rope: c_int) bool {
    for ([_][2]c_int{ .{ n, lat }, .{ n, rope }, .{ lat, n } }) |nk| {
        const solo = steelPlan(h, nk[0], nk[1]) orelse return false;
        const flat = steelPlan(h * t, nk[0], nk[1]) orelse return false;
        if (solo.parts != flat.parts) return false;
    }
    return true;
}

pub fn steelDirectKeysValid(s: api.Stream, keys: DirectKeys, lat: c_int, rope: c_int, groups: c_int) bool {
    if (!api.streamIsGpu(s) or !api.isStream(s) or groups < 1) return false;
    if (api.dtype(keys.pe) != .bfloat16) return false;
    const ps = api.getShape(keys.pe);
    if (ps.len != 2 or ps[1] != rope) return false;
    const cs = api.getShape(keys.c);
    if (cs.len != 2 or cs[0] != ps[0]) return false;
    if (keys.isKv8()) {
        if (keys.group_size != 16 or api.dtype(keys.c) != .uint8 or cs[1] != lat) return false;
        const sc = keys.scales.?;
        if (api.dtype(sc) != .float16) return false;
        if (api.getShape(sc).len != 2 or api.getShape(sc)[0] != cs[0] or api.getShape(sc)[1] != @divExact(lat, 16)) return false;
    } else {
        if (api.dtype(keys.c) != .bfloat16 or cs[1] != lat) return false;
    }
    switch (keys.mode) {
        .range => return keys.n <= cs[0],
        .ring => {
            if (keys.window <= 0 or keys.n != keys.window or keys.window > cs[0]) return false;
            const cf = keys.c_fresh orelse return false;
            const pef = keys.pe_fresh orelse return false;
            if (api.dtype(cf) != api.dtype(keys.c) or api.dtype(pef) != .bfloat16) return false;
            if (api.getShape(cf).len != 2 or api.getShape(cf)[0] < groups or api.getShape(cf)[1] != cs[1]) return false;
            if (api.getShape(pef).len != 2 or api.getShape(pef)[0] < groups or api.getShape(pef)[1] != rope) return false;
            if (keys.isKv8()) {
                const cfs = keys.scales_fresh orelse return false;
                if (api.dtype(cfs) != .float16) return false;
                if (api.getShape(cfs).len != 2 or api.getShape(cfs)[0] < groups or api.getShape(cfs)[1] != @divExact(lat, 16)) return false;
            }
            return true;
        },
        .picks => {
            const rs = keys.rows orelse return false;
            if (api.dtype(rs) != .uint32) return false;
            const rsh = api.getShape(rs);
            return rsh.len == 2 and rsh[0] == groups and rsh[1] == keys.n;
        },
    }
}

fn getDirectKernel(slot: *?api.Kernel, name: []const u8, ins: []const []const u8, out_name: []const u8, src: [:0]const u8) !api.Kernel {
    if (slot.*) |k| return k;
    const k = try api.createKernel(name, ins, &.{out_name}, src, header, false, false);
    slot.* = k;
    return k;
}

/// Computes `s = (ql · cᵀ) + (qp · k_peᵀ)` as `[G, H, N]` f32 directly from BF16 or KV8 keys (no gather, ring copy,
/// or f32 widening), matching `steelScores` + `s1 + s2` byte for byte.
pub fn steelDirectScores(s: api.Stream, ql: Arr, qp: Arr, keys: DirectKeys, heads_first_q: bool) !Arr {
    const qs = api.getShape(ql);
    const h = if (heads_first_q) qs[0] else qs[1];
    const g = if (heads_first_q) qs[1] else qs[0];
    const lat = qs[2];
    const rope = api.getShape(qp)[2];
    const plan = steelPlan(h, keys.n, lat).?;
    const mode_i: c_int = @backingInt(keys.mode);
    const cfg = try steel_direct_cfgs.get(.{ .h = h, .n = keys.n, .w = lat, .r = rope, .parts = plan.parts, .pk = plan.pk, .groups = g, .mode = mode_i, .scores = true }, steelDirectBuild);
    const mv = [_]i32{ @backingInt(keys.mode), keys.p0_mod, keys.window, if (heads_first_q) 0 else 1, if (heads_first_q) 1 else 0 };
    const meta = try intsArr(&mv);
    defer api.free(meta);
    const rv_dummy = [_]u32{0};
    const dummy_rows = if (keys.rows == null) try api.newData(&rv_dummy, &.{ 1, 1 }, .uint32) else null;
    defer if (dummy_rows) |dr| {
        api.free(dr);
    };
    const rows_arr = keys.rows orelse dummy_rows.?;
    const cf = keys.c_fresh orelse keys.c;
    const pef = keys.pe_fresh orelse keys.pe;
    var out: [1]Arr = undefined;
    if (keys.isKv8()) {
        const k = try getDirectKernel(&steel_scores_direct_kv8_kernel, "sushi_hy4_steel_scores_direct_kv8", &.{ "ql", "qp", "c", "cs", "pe", "cf", "cfs", "pef", "rows", "meta" }, "s", steel_scores_direct_kv8_source);
        const cfs = keys.scales_fresh orelse keys.scales.?;
        try applyOuts(s, k, &.{ ql, qp, keys.c, keys.scales.?, keys.pe, cf, cfs, pef, rows_arr, meta }, cfg, &out);
    } else {
        const k = try getDirectKernel(&steel_scores_direct_kernel, "sushi_hy4_steel_scores_direct", &.{ "ql", "qp", "c", "pe", "cf", "pef", "rows", "meta" }, "s", steel_scores_direct_source);
        try applyOuts(s, k, &.{ ql, qp, keys.c, keys.pe, cf, pef, rows_arr, meta }, cfg, &out);
    }
    return out[0];
}

/// Computes `u = pp · c` as `[H, G, lat]` f32 (`out_heads_first`) or `[G, H, lat]` f32 directly from BF16 or KV8 keys,
/// matching `steelValues` byte for byte. `pp` is `[G, H, N]` f32.
pub fn steelDirectValues(s: api.Stream, pp: Arr, keys: DirectKeys, lat: c_int, out_heads_first: bool) !Arr {
    const ps = api.getShape(pp);
    const g = ps[0];
    const h = ps[1];
    const n = ps[2];
    const plan = steelPlan(h, lat, n).?;
    const mode_i: c_int = @backingInt(keys.mode);
    const ksg: c_int = if (g == 1 or @rem(lat, 16) != 0) 0 else 1;
    const cfg = try steel_direct_cfgs.get(.{ .h = h, .n = n, .w = lat, .parts = plan.parts, .pk = plan.pk, .groups = g, .mode = mode_i, .ksg = ksg, .scores = false, .out_hf = out_heads_first }, steelDirectBuild);
    const mv = [_]i32{ @backingInt(keys.mode), keys.p0_mod, keys.window, @intFromBool(out_heads_first) };
    const meta = try intsArr(&mv);
    defer api.free(meta);
    const rv_dummy = [_]u32{0};
    const dummy_rows = if (keys.rows == null) try api.newData(&rv_dummy, &.{ 1, 1 }, .uint32) else null;
    defer if (dummy_rows) |dr| {
        api.free(dr);
    };
    const rows_arr = keys.rows orelse dummy_rows.?;
    const cf = keys.c_fresh orelse keys.c;
    var out: [1]Arr = undefined;
    if (keys.isKv8()) {
        const k = try getDirectKernel(&steel_values_direct_kv8_kernel, "sushi_hy4_steel_values_direct_kv8", &.{ "pp", "c", "cs", "cf", "cfs", "rows", "meta" }, "u", steel_values_direct_kv8_source);
        const cfs = keys.scales_fresh orelse keys.scales.?;
        try applyOuts(s, k, &.{ pp, keys.c, keys.scales.?, cf, cfs, rows_arr, meta }, cfg, &out);
    } else {
        const k = try getDirectKernel(&steel_values_direct_kernel, "sushi_hy4_steel_values_direct", &.{ "pp", "c", "cf", "rows", "meta" }, "u", steel_values_direct_source);
        try applyOuts(s, k, &.{ pp, keys.c, cf, rows_arr, meta }, cfg, &out);
    }
    return out[0];
}

// ── tests ────────────────────────────────────────────────────────────────────────────────────────
test "hy4 chain: N decode rows' score and value products in one launch each keep their solo launches' bytes (release geometry, 2 to 16 rows)" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    const h: c_int = 64;
    const n: c_int = 512;
    const lat: c_int = 512;
    const rope: c_int = 64;
    const max_g: usize = 16;
    var o: Ops = .{ .s = es };
    defer o.deinit();
    var ql: [max_g]Arr = undefined;
    var qp: [max_g]Arr = undefined;
    var ck: [max_g]Arr = undefined;
    var pe: [max_g]Arr = undefined;
    var pr: [max_g]Arr = undefined;
    var qw: [max_g]Arr = undefined;
    var pw: [max_g]Arr = undefined;
    var cw: [max_g]Arr = undefined;
    var ew: [max_g]Arr = undefined;
    var vw: [max_g]Arr = undefined;
    for (0..max_g) |i| {
        ql[i] = try randomF32(&o, &.{ h, 1, lat }, 3000 + i, 1.5);
        qp[i] = try randomF32(&o, &.{ h, 1, rope }, 3500 + i, 1.0);
        ck[i] = try randomF32(&o, &.{ n, lat }, 4000 + i, 2.0);
        pe[i] = try randomBf16(&o, &.{ n, rope }, 4500 + i, 1.0);
        pr[i] = try randomF32(&o, &.{ h, 1, n }, 5000 + i, 1.0);
        qw[i] = try o.reshape(ql[i], &.{ 1, h, 1, lat });
        pw[i] = try o.reshape(qp[i], &.{ 1, h, 1, rope });
        cw[i] = try o.reshape(ck[i], &.{ 1, n, lat });
        ew[i] = try o.reshape(pe[i], &.{ 1, n, rope });
        vw[i] = try o.reshape(pr[i], &.{ 1, h, 1, n });
    }
    var want_s1_arr: [max_g]Arr = undefined;
    var want_s2_arr: [max_g]Arr = undefined;
    var want_u_arr: [max_g]Arr = undefined;
    var eval_wants: [max_g * 3]Arr = undefined;
    var solo_l: [max_g]u64 = undefined;
    for (0..max_g) |i| {
        const d0 = api.engine.stats().dispatches;
        const sc = try steelScores(es, ql[i], qp[i], ck[i], pe[i]);
        want_s1_arr[i] = try o.own(sc.s1);
        want_s2_arr[i] = try o.own(sc.s2);
        const u = try steelValues(es, pr[i], ck[i]);
        want_u_arr[i] = try o.own(u);
        solo_l[i] = api.engine.stats().dispatches - d0;
        eval_wants[i * 3 + 0] = want_s1_arr[i];
        eval_wants[i * 3 + 1] = want_s2_arr[i];
        eval_wants[i * 3 + 2] = want_u_arr[i];
    }
    try api.evalAll(&eval_wants);
    const s1_row_bytes: usize = @intCast(h * n * @sizeOf(f32));
    const u_row_bytes: usize = @intCast(h * lat * @sizeOf(f32));
    for ([_]usize{ 2, 6, 16 }) |g| {
        var o2: Ops = .{ .s = es };
        defer o2.deinit();
        const s1l = try o2.concat(qw[0..g], 0);
        const s2l = try o2.concat(pw[0..g], 0);
        const c_l = try o2.concat(cw[0..g], 0);
        const e_l = try o2.concat(ew[0..g], 0);
        const v_l = try o2.concat(vw[0..g], 0);
        try api.evalAll(&.{ s1l, s2l, c_l, e_l, v_l });
        try testing.expect(steelScoresGroupsApplies(es, @intCast(g), s1l, s2l, c_l, e_l));
        try testing.expect(steelValuesGroupsApplies(es, @intCast(g), v_l, c_l));
        const d1 = api.engine.stats().dispatches;
        const sc = try steelScoresGroups(es, @intCast(g), s1l, s2l, c_l, e_l);
        const gs1 = try o2.own(sc.s1);
        const gs2 = try o2.own(sc.s2);
        const gu = try o2.own(try steelValuesGroups(es, @intCast(g), v_l, c_l));
        const joined_l = api.engine.stats().dispatches - d1;
        try api.evalAll(&.{ gs1, gs2, gu });
        const gs1_bytes = try f32Bytes(gs1);
        const gs2_bytes = try f32Bytes(gs2);
        const gu_bytes = try f32Bytes(gu);
        var solo_sum: u64 = 0;
        for (0..g) |i| {
            solo_sum += solo_l[i];
            try expectSameBytesSlice(try f32Bytes(want_s1_arr[i]), gs1_bytes[i * s1_row_bytes ..][0..s1_row_bytes]);
            try expectSameBytesSlice(try f32Bytes(want_s2_arr[i]), gs2_bytes[i * s1_row_bytes ..][0..s1_row_bytes]);
            try expectSameBytesSlice(try f32Bytes(want_u_arr[i]), gu_bytes[i * u_row_bytes ..][0..u_row_bytes]);
        }
        try testing.expect(joined_l <= 2);
        try testing.expect(joined_l < solo_sum);
    }
}

const testing = std.testing;
const Ops = @import("../tensor_ops.zig").Ops;

const gauss_period = 32749;
var gauss_base: [gauss_period]f32 = undefined;
var gauss_ready = false;

fn ensureGauss() []const f32 {
    if (!gauss_ready) {
        var r = std.Random.DefaultPrng.init(0xc4a1_5eeda11);
        const rnd = r.random();
        for (&gauss_base) |*d| d.* = @floatCast(rnd.floatNorm(f64));
        gauss_ready = true;
    }
    return &gauss_base;
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

extern "c" fn memcmp(s1: [*]const u8, s2: [*]const u8, n: usize) c_int;

fn expectSameBytesSlice(want: []const u8, got: []const u8) !void {
    if (want.len != got.len or (want.len != 0 and memcmp(want.ptr, got.ptr, want.len) != 0)) {
        try testing.expectEqualSlices(u8, want, got);
    }
}

fn f32Bytes(a: Arr) ![]const u8 {
    return std.mem.sliceAsBytes(try api.data(f32, a));
}

fn hostF32(o: *Ops, a: Arr) ![]const u8 {
    const c = try o.contiguous(a);
    try api.eval(c);
    return std.mem.sliceAsBytes(try api.data(f32, c));
}

fn randomF32(o: *Ops, shape: []const c_int, seed: u64, scale: f64) !Arr {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const v = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(v);
    const base = ensureGauss();
    const sc: f32 = @floatCast(scale);
    var idx = @as(usize, @intCast((seed *% 997) % base.len));
    for (v) |*d| {
        d.* = base[idx] * sc;
        idx += 1;
        if (idx == base.len) idx = 0;
    }
    // Exact zeros, both signs, and values past the sigmoid's saturation.
    if (n > 4) {
        v[0] = 0;
        v[1] = -0.0;
        v[2] = 120;
        v[3] = -120;
    }
    return o.own(try api.newData(v.ptr, shape, .float32));
}

fn randomBf16(o: *Ops, shape: []const c_int, seed: u64, scale: f64) !Arr {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const v = try testing.allocator.alloc(u16, n);
    defer testing.allocator.free(v);
    const base = ensureGauss();
    const sc: f32 = @floatCast(scale);
    var idx = @as(usize, @intCast((seed *% 997) % base.len));
    for (v) |*d| {
        d.* = f32ToBf16(base[idx] * sc);
        idx += 1;
        if (idx == base.len) idx = 0;
    }
    if (n > 4) {
        v[0] = f32ToBf16(0);
        v[1] = f32ToBf16(-0.0);
        v[2] = f32ToBf16(120);
        v[3] = f32ToBf16(-120);
    }
    return o.own(try api.newData(v.ptr, shape, .bfloat16));
}

test "hy4 chain: the SwiGLU in one launch gives the bytes of Ops.silu then the multiply, f32, at the shared expert's and the dense FFN's widths" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    for ([_][2]c_int{ .{ 1, 1536 }, .{ 1, 13824 }, .{ 7, 1536 }, .{ 1, 256 }, .{ 3, 128 } }, 0..) |sh, i| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const g = try randomF32(&o, &sh, 2 * i + 1, 4);
        const u = try randomF32(&o, &sh, 2 * i + 2, 3);
        const want = try hostF32(&o, try o.binary(.mul, try o.silu(g), u));
        try testing.expect(swigluApplies(es, g, u));
        const before = api.engine.stats().dispatches;
        const got = try o.own(try swiglu(es, g, u));
        try api.eval(got);
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
        try testing.expectEqualSlices(u8, want, try hostF32(&o, got));
    }
}

fn hostAny(o: *Ops, a: Arr) ![]const u8 {
    const c = try o.contiguous(a);
    try api.eval(c);
    return switch (api.dtype(c)) {
        .float32 => std.mem.sliceAsBytes(try api.data(f32, c)),
        .uint32 => std.mem.sliceAsBytes(try api.data(u32, c)),
        .bool_ => std.mem.sliceAsBytes(try api.data(bool, c)),
        else => error.UnexpectedDtype,
    };
}

fn dispatchesOf(comptime f: anytype, args: anytype) !struct { u64, @typeInfo(@typeInfo(@TypeOf(f)).@"fn".return_type.?).error_union.payload } {
    const before = api.engine.stats().dispatches;
    const r = try @call(.auto, f, args);
    return .{ api.engine.stats().dispatches - before, r };
}

test "hy4 chain: the indexer's groups and recalled rows in one launch each give the bytes of the ops, at the release's 511 picks of groups of 4 and the tiny's, decode and verify rows, near the context's start and far out" {
    try api.requireGpu();
    const fwd = @import("hy4_forward.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const Case = struct { t: c_int, take: c_int, ratio: c_int, p0: c_int };
    for ([_]Case{
        .{ .t = 1, .take = 511, .ratio = 4, .p0 = 4096 },
        .{ .t = 6, .take = 511, .ratio = 4, .p0 = 1_000_003 },
        .{ .t = 1, .take = 3, .ratio = 4, .p0 = 600 },
        .{ .t = 3, .take = 3, .ratio = 4, .p0 = 17 },
    }) |c| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const n = c.p0 + c.t;
        const groups_seen = @divTrunc(n, c.ratio);
        const v = try testing.allocator.alloc(i32, @intCast(c.t * c.take));
        defer testing.allocator.free(v);
        var r = std.Random.DefaultPrng.init(@intCast(c.p0));
        // Picks anywhere in the pooled groups, the row's own and later ones among them (a row with few earlier groups).
        for (v) |*d| d.* = r.random().intRangeLessThan(i32, 0, @max(1, groups_seen + 1));
        const order = try o.own(try api.newData(v.ptr, &.{ c.t, c.take }, .int32));
        const own_v = try testing.allocator.alloc(f32, @intCast(c.t));
        defer testing.allocator.free(own_v);
        for (own_v, 0..) |*d, i| d.* = @floatFromInt(c.p0 + @as(c_int, @intCast(i)));
        const pos = try o.own(try api.newData(own_v.ptr, &.{c.t}, .float32));
        const fd = try o.own(try api.binary(.floor_divide, pos, try o.scalar(@floatFromInt(c.ratio), .float32)));
        const want_groups = try o.concat(&.{ try o.cast(order, .float32), try o.reshape(fd, &.{ c.t, 1 }) }, 1);
        const want_g = try hostAny(&o, want_groups);
        try api.eval(order);
        const ng, const groups = try dispatchesOf(recallGroups, .{ es, order, c.p0, c.ratio });
        _ = try o.own(groups);
        try api.eval(groups);
        try testing.expectEqual(@as(u64, 1), ng);
        try testing.expectEqualSlices(u8, want_g, try hostAny(&o, groups));

        const want = try fwd.recalledRows(&o, c.t, n, c.p0, groups, c.ratio);
        const want_rows = try hostAny(&o, want.rows);
        const want_keep = try hostAny(&o, want.keep);
        const nr, const got = try dispatchesOf(recalledRows, .{ es, groups, c.p0, n, c.ratio });
        _ = try o.own(got.rows);
        _ = try o.own(got.keep);
        try api.eval(got.keep);
        try testing.expectEqual(@as(u64, 1), nr);
        try testing.expectEqualSlices(u8, want_rows, try hostAny(&o, got.rows));
        try testing.expectEqualSlices(u8, want_keep, try hostAny(&o, got.keep));
    }
}

test "hy4 chain: the attention output gate in one launch gives the bytes of the cast, the Sigmoid, the Multiply and the transpose, BF16 and f32 gate rows, the release's 64 and 32 heads of 256, a decode row and a block" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    for ([_][3]c_int{ .{ 64, 1, 256 }, .{ 32, 1, 256 }, .{ 64, 6, 256 }, .{ 8, 3, 32 } }, 0..) |sh, i| for ([_]api.Dtype{ .bfloat16, .float32 }) |gdt| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const h = sh[0];
        const t = sh[1];
        const v = sh[2];
        // `u` as the value product leaves it: [T, H, v] seen as [H, T, v].
        const u = try o.transpose(try randomF32(&o, &.{ t, h, v }, 3 * i + 1, 2), &.{ 1, 0, 2 });
        const gate = try o.cast(try randomF32(&o, &.{ t, h * v }, 3 * i + 2, 3), gdt);
        const g32 = try o.unary(.sigmoid, try o.transpose(try o.reshape(try o.cast(gate, .float32), &.{ t, h, v }), &.{ 1, 0, 2 }));
        const want = try hostF32(&o, try o.reshape(try o.transpose(try o.binary(.mul, u, g32), &.{ 1, 0, 2 }), &.{ t, h * v }));
        try testing.expect(gatedApplies(es, u, gate));
        try api.eval(u);
        try api.eval(gate);
        const before = api.engine.stats().dispatches;
        const got = try o.own(try gated(es, u, gate));
        try api.eval(got);
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
        try testing.expectEqualSlices(u8, want, try hostF32(&o, got));
    };
}

test "hy4 chain: attention score add, scale, mask, sink concat and softmax in one launch gives the op chain's bytes at the release's sliding and gathered shapes, decode and verify blocks, causal, bool keep and additive masks" {
    try api.requireGpu();
    const fwd = @import("hy4_forward.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();

    const Case = struct { h: c_int, t: c_int, s: c_int, heads_first: bool, scale: f32 };
    const cases = [_]Case{
        .{ .h = 64, .t = 1, .s = 128, .heads_first = true, .scale = 1.0 / @sqrt(@as(f32, 192.0)) },
        .{ .h = 64, .t = 1, .s = 512, .heads_first = true, .scale = 0.0625 },
        .{ .h = 64, .t = 6, .s = 512, .heads_first = true, .scale = 0.0625 },
        .{ .h = 32, .t = 1, .s = 128, .heads_first = false, .scale = 1.0 / @sqrt(@as(f32, 192.0)) },
        .{ .h = 32, .t = 1, .s = 512, .heads_first = false, .scale = 0.0625 },
        .{ .h = 32, .t = 1, .s = 2048, .heads_first = false, .scale = 0.0625 },
        .{ .h = 32, .t = 6, .s = 2048, .heads_first = false, .scale = 0.0625 },
    };

    for (cases, 0..) |c, ci| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const sh = if (c.heads_first) [3]c_int{ c.h, c.t, c.s } else [3]c_int{ c.t, c.h, c.s };
        const a = try randomF32(&o, &sh, 100 * ci + 1, 5.0);
        const b = try randomF32(&o, &sh, 100 * ci + 2, 5.0);
        const sinks = try randomF32(&o, &.{c.h}, 100 * ci + 3, 2.0);
        const sink_sh: [3]c_int = if (c.heads_first) .{ c.h, 1, 1 } else .{ 1, c.h, 1 };
        const sink_full: [3]c_int = if (c.heads_first) .{ c.h, c.t, 1 } else .{ c.t, c.h, 1 };
        const sink_col = try o.broadcast(try o.reshape(sinks, &sink_sh), &sink_full);

        const kn: usize = @intCast(c.t * c.s);
        const kv = try testing.allocator.alloc(bool, kn);
        defer testing.allocator.free(kv);
        var prng = std.Random.DefaultPrng.init(100 * ci + 4);
        for (0..@intCast(c.t)) |row| {
            for (0..@intCast(c.s)) |col| {
                kv[row * @as(usize, @intCast(c.s)) + col] = if (c.t > 1 and row == 0)
                    false
                else if (c.t > 1 and row == 1)
                    true
                else
                    prng.random().boolean();
            }
        }
        const keep = try o.own(try api.newData(kv.ptr, &.{ c.t, c.s }, .bool_));
        const add_m = try o.own(try api.where(keep, try o.scalar(0, .float32), try o.scalar(-std.math.inf(f32), .float32)));
        const m_bcast = if (c.heads_first) add_m else try o.reshape(add_m, &.{ c.t, 1, c.s });
        const want_m_arr = try o.slice(try o.softmax(try o.concat(&.{ try o.binary(.add, try o.binary(.mul, try o.binary(.add, a, b), try o.scalar(c.scale, .float32)), m_bcast), sink_col }, 2), 2), 2, 0, c.s);
        const want_m_c = try o.contiguous(want_m_arr);
        var want_c_c: ?Arr = null;
        var p0_c: c_int = 0;
        var win_c: c_int = 0;
        if (c.heads_first) {
            p0_c = if (c.t == 1) c.s - 1 else c.s - c.t;
            win_c = if (c.t == 1) 0 else @divTrunc(c.s, 2);
            const cm = try fwd.causalMask(&o, c.t, c.s, p0_c, win_c);
            const want_c_arr = try o.slice(try o.softmax(try o.concat(&.{ try o.binary(.add, try o.binary(.mul, try o.binary(.add, a, b), try o.scalar(c.scale, .float32)), cm), sink_col }, 2), 2), 2, 0, c.s);
            want_c_c = try o.contiguous(want_c_arr);
        }
        if (want_c_c) |wc|
            try api.evalAll(&.{ a, b, sinks, keep, add_m, want_m_c, wc })
        else
            try api.evalAll(&.{ a, b, sinks, keep, add_m, want_m_c });

        try testing.expect(sinkSoftmaxMaskApplies(es, a, b, keep, sinks, c.heads_first));
        const d_bool, const got_bool = try dispatchesOf(sinkSoftmaxMask, .{ es, a, b, keep, sinks, c.scale, c.heads_first });
        _ = try o.own(got_bool);
        try testing.expectEqual(@as(u64, 1), d_bool);

        try testing.expect(sinkSoftmaxMaskApplies(es, a, b, add_m, sinks, c.heads_first));
        const d_f32, const got_f32 = try dispatchesOf(sinkSoftmaxMask, .{ es, a, b, add_m, sinks, c.scale, c.heads_first });
        _ = try o.own(got_f32);
        try testing.expectEqual(@as(u64, 1), d_f32);

        var got_c: ?Arr = null;
        if (c.heads_first) {
            try testing.expect(sinkSoftmaxCausalApplies(es, a, b, sinks, true));
            const d_c, const gc = try dispatchesOf(sinkSoftmaxCausal, .{ es, a, b, sinks, c.scale, p0_c, win_c, true });
            _ = try o.own(gc);
            try testing.expectEqual(@as(u64, 1), d_c);
            got_c = gc;
        }
        if (got_c) |gc|
            try api.evalAll(&.{ got_bool, got_f32, gc })
        else
            try api.evalAll(&.{ got_bool, got_f32 });
        const want_m = try f32Bytes(want_m_c);
        try testing.expectEqualSlices(u8, want_m, try f32Bytes(got_bool));
        try testing.expectEqualSlices(u8, want_m, try f32Bytes(got_f32));
        if (got_c) |gc| try testing.expectEqualSlices(u8, try f32Bytes(want_c_c.?), try f32Bytes(gc));
    }
}

test "hy4 chain: gatedInto writes spans directly into a bf16 or f32 destination block in one launch per span, byte for byte" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    for ([_]api.Dtype{ .bfloat16, .float32 }) |out_dt| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const h: c_int = 32;
        const t: c_int = 12;
        const v: c_int = 256;
        const cut: c_int = 5;
        const u = try o.transpose(try randomF32(&o, &.{ t, h, v }, 41, 2), &.{ 1, 0, 2 });
        const gate = try o.cast(try randomF32(&o, &.{ t, h * v }, 42, 3), .bfloat16);
        const want = try o.cast(try o.own(try gated(es, u, gate)), out_dt);
        try api.eval(want);
        try api.eval(u);
        try api.eval(gate);
        var dst = api.empty();
        try api.check(api.engine.freshArray(&dst, &.{ t, h * v }, out_dt));
        _ = try o.own(dst);
        const ua = try o.slice(u, 1, 0, cut);
        const g0 = try o.slice(gate, 0, 0, cut);
        const ub = try o.slice(u, 1, cut, t);
        const g1 = try o.slice(gate, 0, cut, t);
        try testing.expect(gatedIntoApplies(es, ua, g0, dst));
        const before = api.engine.stats().dispatches;
        try gatedInto(es, ua, g0, dst, 0);
        try gatedInto(es, ub, g1, dst, cut);
        try api.eval(dst);
        try testing.expectEqual(@as(u64, 2), api.engine.stats().dispatches - before);
        const c_want = try o.contiguous(want);
        const c_got = try o.contiguous(dst);
        try api.eval(c_want);
        try api.eval(c_got);
        if (out_dt == .bfloat16) {
            const wb = try api.data(u16, c_want);
            const gb = try api.data(u16, c_got);
            try testing.expectEqualSlices(u16, wb, gb);
        } else {
            const wf = try api.data(f32, c_want);
            const gf = try api.data(f32, c_got);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(wf), std.mem.sliceAsBytes(gf));
        }
    }
}

test "hy4 chain: swigluAs accepts bf16 inputs and writes bf16 output in one launch, byte for byte" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const g_bf = try o.cast(try randomF32(&o, &.{ 16, 1536 }, 81, 4), .bfloat16);
    const u_bf = try o.cast(try randomF32(&o, &.{ 16, 1536 }, 82, 3), .bfloat16);
    const want = try o.cast(try o.own(try swiglu(es, try o.cast(g_bf, .float32), try o.cast(u_bf, .float32))), .bfloat16);
    try api.eval(want);
    try api.eval(g_bf);
    try api.eval(u_bf);
    try testing.expect(swigluApplies(es, g_bf, u_bf));
    const before = api.engine.stats().dispatches;
    const got = try o.own(try swigluAs(es, g_bf, u_bf, .bfloat16));
    try api.eval(got);
    try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
    const cw = try o.contiguous(want);
    const cg = try o.contiguous(got);
    try api.eval(cw);
    try api.eval(cg);
    const wb = try api.data(u16, cw);
    const gb = try api.data(u16, cg);
    try testing.expectEqualSlices(u16, wb, gb);
}

test "hy4 chain: a decode row's score and value products as one launch each give the bytes of MLX's split-k and fused GEMMs, at the release's sliding window and selected rows" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();

    const lat: c_int = 512;
    const rope: c_int = 64;
    const Case = struct { h: c_int, n: c_int, heads_lead: bool };
    const cases = [_]Case{
        .{ .h = 64, .n = 512, .heads_lead = true },
        .{ .h = 64, .n = 320, .heads_lead = true },
        .{ .h = 64, .n = 256, .heads_lead = true },
        .{ .h = 64, .n = 128, .heads_lead = true },
        .{ .h = 64, .n = 96, .heads_lead = true },
        .{ .h = 64, .n = 80, .heads_lead = true },
        .{ .h = 64, .n = 64, .heads_lead = true },
        .{ .h = 64, .n = 48, .heads_lead = true },
        .{ .h = 32, .n = 2048, .heads_lead = false },
        .{ .h = 32, .n = 1280, .heads_lead = false },
        .{ .h = 32, .n = 768, .heads_lead = false },
        .{ .h = 32, .n = 512, .heads_lead = false },
        .{ .h = 32, .n = 384, .heads_lead = false },
        .{ .h = 32, .n = 128, .heads_lead = false },
        .{ .h = 32, .n = 80, .heads_lead = false },
        .{ .h = 32, .n = 48, .heads_lead = false },
    };
    for (cases, 0..) |cs, ci| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const seed = 1000 * ci;
        const q_full = try randomF32(&o, &.{ cs.h, 1, 256 }, seed + 1, 1.5);
        const q_pe_h = try o.slice(q_full, 2, 192, 256);
        const q_lat_h = try randomF32(&o, &.{ cs.h, 1, lat }, seed + 2, 1.5);
        const keys = try randomF32(&o, &.{ cs.n + 7, lat }, seed + 3, 2.0);
        const c = try o.slice(keys, 0, 3, 3 + cs.n);
        const pe_f = try randomF32(&o, &.{ cs.n + 7, rope }, seed + 4, 1.0);
        const pe_all = try o.cast(pe_f, .bfloat16);
        const pe = try o.slice(pe_all, 0, 3, 3 + cs.n);
        const probs = try randomF32(&o, &.{ cs.h, 1, cs.n }, seed + 5, 0.01);

        const q_lat = if (cs.heads_lead) q_lat_h else try o.transpose(q_lat_h, &.{ 1, 0, 2 });
        const q_pe = if (cs.heads_lead) q_pe_h else try o.transpose(q_pe_h, &.{ 1, 0, 2 });
        const p = if (cs.heads_lead) probs else try o.transpose(probs, &.{ 1, 0, 2 });
        const c_in = if (cs.heads_lead) c else try o.reshape(c, &.{ 1, cs.n, lat });
        const pe_in = if (cs.heads_lead) pe else try o.reshape(pe, &.{ 1, cs.n, rope });
        const pe32 = try o.cast(pe, .float32);
        const want1 = if (cs.heads_lead) try o.binary(.mm, q_lat, try o.transpose(c, &.{ 1, 0 })) else try o.binary(.mm, q_lat, try o.transpose(c_in, &.{ 0, 2, 1 }));
        const want2 = if (cs.heads_lead) try o.binary(.mm, q_pe, try o.transpose(pe32, &.{ 1, 0 })) else try o.binary(.mm, q_pe, try o.transpose(try o.reshape(pe32, &.{ 1, cs.n, rope }), &.{ 0, 2, 1 }));
        const wantu = if (cs.heads_lead) try o.binary(.mm, p, c) else try o.binary(.mm, p, c_in);
        try api.evalAll(&.{ want1, want2, wantu, q_lat, q_pe, c_in, pe_in, p });

        try testing.expect(steelScoresApplies(es, q_lat, q_pe, c_in, pe_in));
        const d_s, const got = try dispatchesOf(steelScores, .{ es, q_lat, q_pe, c_in, pe_in });
        _ = try o.own(got.s1);
        _ = try o.own(got.s2);
        try testing.expectEqual(@as(u64, 1), d_s);

        try testing.expect(steelValuesApplies(es, p, c_in));
        const d_v, const gu = try dispatchesOf(steelValues, .{ es, p, c_in });
        _ = try o.own(gu);
        try testing.expectEqual(@as(u64, 1), d_v);
        try api.evalAll(&.{ got.s1, got.s2, gu });
        try expectSameBytesSlice(try f32Bytes(want1), try f32Bytes(got.s1));
        try expectSameBytesSlice(try f32Bytes(want2), try f32Bytes(got.s2));
        // On Class .d (M5 Ultra), `steel_gemm_fused` picks `bk = 32` for small `nn` f32 GEMMs and
        // sums the unaligned `k % 32` tail before `[0..k_last)`, whereas `steelValues` always sums
        // forward in 8-wide steps (matching `bk = 16` GPUs and `steelDirectValues` byte-for-byte).
        const val_plan = steelPlan(cs.h, lat, cs.n).?;
        if (val_plan.parts == 1 and @rem(cs.n, 32) != 0 and @import("sushi_trellis").device.current().class == .d) {
            const wf = try api.data(f32, wantu);
            const gf = try api.data(f32, gu);
            try testing.expectEqual(wf.len, gf.len);
            for (wf, gf) |w, g| {
                try testing.expectApproxEqAbs(w, g, 5e-4 + 1e-5 * @abs(w));
            }
        } else {
            try expectSameBytesSlice(try f32Bytes(wantu), try f32Bytes(gu));
        }
    }

    // Dynamic `c_shape[CA]` must reuse the same Metal PSO across distinct `n` values within one `NPART` bucket.
    {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const q_lat = try randomF32(&o, &.{ 64, 1, lat }, 7001, 1.5);
        const q_pe = try randomF32(&o, &.{ 64, 1, rope }, 7002, 1.5);
        const c_a = try randomF32(&o, &.{ 256, lat }, 7003, 1.0);
        const pe_a = try o.cast(try randomF32(&o, &.{ 256, rope }, 7004, 1.0), .bfloat16);
        const p_a = try randomF32(&o, &.{ 64, 1, 256 }, 7005, 0.01);
        const c_b = try randomF32(&o, &.{ 320, lat }, 7006, 1.0);
        const pe_b = try o.cast(try randomF32(&o, &.{ 320, rope }, 7007, 1.0), .bfloat16);
        const p_b = try randomF32(&o, &.{ 64, 1, 320 }, 7008, 0.01);
        try api.evalAll(&.{ q_lat, q_pe, c_a, pe_a, p_a, c_b, pe_b, p_b });

        // Warm bucket `(H=64, NPART=2)` for scores and `(H=64, NPART=1)` for values at n=256.
        const sa = try steelScores(es, q_lat, q_pe, c_a, pe_a);
        _ = try o.own(sa.s1);
        _ = try o.own(sa.s2);
        const ua = try o.own(try steelValues(es, p_a, c_a));
        try api.evalAll(&.{ sa.s1, sa.s2, ua });

        const made_before = api.engine.pipelinesMade().count;
        const sb = try steelScores(es, q_lat, q_pe, c_b, pe_b);
        _ = try o.own(sb.s1);
        _ = try o.own(sb.s2);
        const ub = try o.own(try steelValues(es, p_b, c_b));
        try api.evalAll(&.{ sb.s1, sb.s2, ub });
        try testing.expectEqual(made_before, api.engine.pipelinesMade().count);
    }
}

test "hy4 chain: sinkSoftmax rejects n >= 4096 instead of silently dropping the sink or tail columns" {
    try testing.expectEqual(@as(c_int, 1024), sinkSoftmaxGroup(4095));
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const a = try o.zeros(&.{ 2, 1, 4096 }, .float32);
    const sinks = try o.zeros(&.{2}, .float32);
    const mask = try o.zeros(&.{ 1, 4096 }, .bool_);
    try testing.expect(!sinkSoftmaxCausalApplies(es, a, a, sinks, true));
    try testing.expect(!sinkSoftmaxMaskApplies(es, a, a, mask, sinks, true));
    try expectError(error.InvalidShape, sinkSoftmaxCausal(es, a, a, sinks, 1.0, 4095, 0, true));
    try expectError(error.InvalidShape, sinkSoftmaxMask(es, a, a, mask, sinks, 1.0, true));
}

test "hy4 chain: gatedPreparedInto fuses gatedInto and prepare_h128 in one launch per span, byte for byte" {
    const exl3 = @import("sushi_trellis");
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const h: c_int = 32;
    const t: c_int = 12;
    const v: c_int = 256;
    const cut: c_int = 5;
    const u = try o.transpose(try randomF32(&o, &.{ t, h, v }, 61, 2), &.{ 1, 0, 2 });
    const gate = try o.cast(try randomF32(&o, &.{ t, h * v }, 62, 3), .bfloat16);
    const suh = try o.cast(try randomF32(&o, &.{ 1, h * v }, 63, 0.05), .float16);
    const plain = try o.cast(try o.own(try gated(es, u, gate)), .bfloat16);
    const inputs = try exl3.linear.gemmInputs(1, @intCast(t), exl3.kernels.gemmWindowRows());
    const want = try o.own(try exl3.kernels.prepareIndexed(es, plain, suh, inputs.slots));
    try api.eval(want);
    try api.eval(u);
    try api.eval(gate);
    try api.eval(suh);
    var dst = api.empty();
    try api.check(api.engine.freshArray(&dst, &.{ t, h * v }, .float16));
    _ = try o.own(dst);
    const ua = try o.slice(u, 1, 0, cut);
    const g0 = try o.slice(gate, 0, 0, cut);
    const ub = try o.slice(u, 1, cut, t);
    const g1 = try o.slice(gate, 0, cut, t);
    try testing.expect(gatedPreparedIntoApplies(es, ua, g0, suh, dst));
    const before = api.engine.stats().dispatches;
    try gatedPreparedInto(es, ua, g0, suh, dst, 0);
    try gatedPreparedInto(es, ub, g1, suh, dst, cut);
    try api.eval(dst);
    try testing.expectEqual(@as(u64, 2), api.engine.stats().dispatches - before);
    const cw = try o.contiguous(want);
    const cg = try o.contiguous(dst);
    try api.eval(cw);
    try api.eval(cg);
    const wb = try api.data(u16, cw);
    const gb = try api.data(u16, cg);
    try testing.expectEqualSlices(u16, wb, gb);
}

test "hy4 chain: direct BF16 and inline-KV8 steel scores + single sink softmax + values match f32 chain byte for byte across range, ring (with wrap), and sparse picks (G=1, 6, 12)" {
    const hy4_latent = @import("hy4_latent.zig");
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();

    const lat: c_int = 512;
    const rope: c_int = 64;
    const scale: f32 = 1.0 / 16.0;

    // 1. Sliding MODE 0 (G=1 unordered ring) & MODE 1 (G=6, 12 ring + fresh, including wrap at p0=1022), BF16 and KV8.
    {
        const h: c_int = 64;
        const w: c_int = 512;
        const max_g: c_int = 12;
        var o_s: Ops = .{ .s = es };
        defer o_s.deinit();
        const ring_c_bf = try randomBf16(&o_s, &.{ w, lat }, 9003, 1.5);
        const ring_pe_bf = try randomBf16(&o_s, &.{ w, rope }, 9004, 1.0);
        const fresh_c_max = try randomBf16(&o_s, &.{ max_g, lat }, 9005, 1.5);
        const fresh_pe_max = try randomBf16(&o_s, &.{ max_g, rope }, 9006, 1.0);
        const sinks = try randomF32(&o_s, &.{h}, 9007, 1.0);
        var q_ring_kv8 = try hy4_latent.packSymI8(es, ring_c_bf, 16);
        defer q_ring_kv8.deinit();
        var q_fresh_kv8 = try hy4_latent.packSymI8(es, fresh_c_max, 16);
        defer q_fresh_kv8.deinit();
        const ring_c_f32_bf = try o_s.cast(ring_c_bf, .float32);
        const fresh_c_f32_bf = try o_s.cast(fresh_c_max, .float32);
        const ring_c_f32_kv8 = try o_s.own(try hy4_latent.range(es, q_ring_kv8.codes, q_ring_kv8.scales, 16));
        const fresh_c_f32_kv8 = try o_s.own(try hy4_latent.range(es, q_fresh_kv8.codes, q_fresh_kv8.scales, 16));

        for ([_]bool{ false, true }) |kv8| {
            const ring_c_f32 = if (kv8) ring_c_f32_kv8 else ring_c_f32_bf;
            const fresh_c_f32_all = if (kv8) fresh_c_f32_kv8 else fresh_c_f32_bf;
            for ([_]struct { g: c_int, p0: c_int, mode: DirectMode }{
                .{ .g = 1, .p0 = 512, .mode = .range },
                .{ .g = 2, .p0 = 1023, .mode = .ring },
                .{ .g = 12, .p0 = 1020, .mode = .ring },
            }, 0..) |cs, ci| {
                var o: Ops = .{ .s = es };
                defer o.deinit();
                const seed: u64 = 9000 + @as(u64, @intFromBool(kv8)) * 100 + ci * 10;
                const ql_h = try randomF32(&o, &.{ h, cs.g, lat }, seed + 1, 1.0);
                const qp_h = try randomF32(&o, &.{ h, cs.g, rope }, seed + 2, 1.0);
                const fresh_c_bf = try o.slice(fresh_c_max, 0, 0, cs.g);
                const fresh_pe_bf = try o.slice(fresh_pe_max, 0, 0, cs.g);
                const fresh_c_f32 = try o.slice(fresh_c_f32_all, 0, 0, cs.g);

                const dk: DirectKeys = .{
                    .c = if (kv8) q_ring_kv8.codes else ring_c_bf,
                    .pe = ring_pe_bf,
                    .scales = if (kv8) q_ring_kv8.scales else null,
                    .c_fresh = if (cs.mode == .ring) (if (kv8) q_fresh_kv8.codes else fresh_c_bf) else null,
                    .pe_fresh = if (cs.mode == .ring) fresh_pe_bf else null,
                    .scales_fresh = if (cs.mode == .ring and kv8) q_fresh_kv8.scales else null,
                    .mode = cs.mode,
                    .n = w,
                    .p0_mod = @mod(cs.p0, w),
                    .window = w,
                };
                try testing.expect(steelDirectFits(h, w, lat, rope));
                try testing.expect(steelDirectKeysValid(es, dk, lat, rope, cs.g));

                const got_s = try o.own(try steelDirectScores(es, ql_h, qp_h, dk, true));
                const got_p = try o.own(try sinkSoftmaxCausalSingle(es, got_s, sinks, scale, w - 1, 0, false));
                const got_u = try o.own(try steelDirectValues(es, got_p, dk, lat, true));

                // Reference: build each row's exact ring-ordered [w, lat] f32 and [w, rope] bf16 and batch all evals in one sync.
                const combined_c = if (cs.mode == .ring) try o.concat(&.{ ring_c_f32, fresh_c_f32 }, 0) else ring_c_f32;
                const combined_pe = if (cs.mode == .ring) try o.concat(&.{ ring_pe_bf, fresh_pe_bf }, 0) else ring_pe_bf;
                const idx_host = try testing.allocator.alloc(u32, @intCast(w));
                defer testing.allocator.free(idx_host);
                var u_refs: [12]Arr = undefined;
                var eval_buf: [13]Arr = undefined;
                eval_buf[0] = got_u;
                const gu: usize = @intCast(cs.g);
                for (0..gu) |ri| {
                    const r_i: c_int = @intCast(ri);
                    var c_ref: Arr = ring_c_f32;
                    var pe_ref: Arr = ring_pe_bf;
                    if (cs.mode == .ring) {
                        const p0m = @mod(cs.p0, w);
                        for (0..@intCast(w)) |slot| {
                            const s_i: c_int = @intCast(slot);
                            const d = @mod(s_i - p0m, w);
                            idx_host[slot] = if (d <= r_i) @intCast(w + d) else @intCast(slot);
                        }
                        const idx_arr = try o.own(try api.newData(idx_host.ptr, &.{w}, .uint32));
                        c_ref = try o.take(combined_c, idx_arr, 0);
                        pe_ref = try o.take(combined_pe, idx_arr, 0);
                    }
                    const ql1 = try o.contiguous(try o.slice(ql_h, 1, r_i, r_i + 1));
                    const qp1 = try o.contiguous(try o.slice(qp_h, 1, r_i, r_i + 1));
                    const sc_ref = try steelScores(es, ql1, qp1, c_ref, pe_ref);
                    const s1 = try o.own(sc_ref.s1);
                    const s2 = try o.own(sc_ref.s2);
                    const p_ref = try o.own(try sinkSoftmaxCausal(es, s1, s2, sinks, scale, w - 1, 0, true));
                    u_refs[ri] = try o.own(try steelValues(es, p_ref, c_ref));
                    eval_buf[1 + ri] = u_refs[ri];
                }
                try api.evalAll(eval_buf[0 .. 1 + gu]);
                const got_data = try api.data(f32, got_u);
                const hu: usize = @intCast(h);
                const lu: usize = @intCast(lat);
                for (0..gu) |ri| {
                    const ref_data = try api.data(f32, u_refs[ri]);
                    for (0..hu) |hh| {
                        const g_slice = got_data[(hh * gu + ri) * lu ..][0..lu];
                        const r_slice = ref_data[hh * lu ..][0..lu];
                        try expectSameBytesSlice(std.mem.sliceAsBytes(r_slice), std.mem.sliceAsBytes(g_slice));
                    }
                }
            }
            // Share the 6 solo reference rows between G=5 and G=6 (both wrap at p0=1022).
            {
                var o: Ops = .{ .s = es };
                defer o.deinit();
                const seed: u64 = 9000 + @as(u64, @intFromBool(kv8)) * 100 + 30;
                const p0: c_int = 1022;
                const g_max_pair: c_int = 6;
                const ql_pair = try randomF32(&o, &.{ h, g_max_pair, lat }, seed + 1, 1.0);
                const qp_pair = try randomF32(&o, &.{ h, g_max_pair, rope }, seed + 2, 1.0);
                const fresh_c_6 = try o.slice(fresh_c_max, 0, 0, g_max_pair);
                const fresh_pe_6 = try o.slice(fresh_pe_max, 0, 0, g_max_pair);
                const fresh_c_f32_6 = try o.slice(fresh_c_f32_all, 0, 0, g_max_pair);
                const combined_c = try o.concat(&.{ ring_c_f32, fresh_c_f32_6 }, 0);
                const combined_pe = try o.concat(&.{ ring_pe_bf, fresh_pe_6 }, 0);
                const idx_host = try testing.allocator.alloc(u32, @intCast(w));
                defer testing.allocator.free(idx_host);
                var u_refs: [6]Arr = undefined;
                var eval_buf: [8]Arr = undefined;
                var ev_n: usize = 0;
                const p0m = @mod(p0, w);
                for (0..6) |ri| {
                    const r_i: c_int = @intCast(ri);
                    for (0..@intCast(w)) |slot| {
                        const s_i: c_int = @intCast(slot);
                        const d = @mod(s_i - p0m, w);
                        idx_host[slot] = if (d <= r_i) @intCast(w + d) else @intCast(slot);
                    }
                    const idx_arr = try o.own(try api.newData(idx_host.ptr, &.{w}, .uint32));
                    const c_ref = try o.take(combined_c, idx_arr, 0);
                    const pe_ref = try o.take(combined_pe, idx_arr, 0);
                    const ql1 = try o.contiguous(try o.slice(ql_pair, 1, r_i, r_i + 1));
                    const qp1 = try o.contiguous(try o.slice(qp_pair, 1, r_i, r_i + 1));
                    const sc_ref = try steelScores(es, ql1, qp1, c_ref, pe_ref);
                    const s1 = try o.own(sc_ref.s1);
                    const s2 = try o.own(sc_ref.s2);
                    const p_ref = try o.own(try sinkSoftmaxCausal(es, s1, s2, sinks, scale, w - 1, 0, true));
                    u_refs[ri] = try o.own(try steelValues(es, p_ref, c_ref));
                    eval_buf[ev_n] = u_refs[ri];
                    ev_n += 1;
                }
                var got_us: [2]Arr = undefined;
                const pair_gs = [_]c_int{ 5, 6 };
                for (pair_gs, 0..) |g_cur, pi| {
                    const ql_h = if (g_cur == g_max_pair) ql_pair else try o.contiguous(try o.slice(ql_pair, 1, 0, g_cur));
                    const qp_h = if (g_cur == g_max_pair) qp_pair else try o.contiguous(try o.slice(qp_pair, 1, 0, g_cur));
                    const fresh_c_bf = if (g_cur == g_max_pair) fresh_c_6 else try o.slice(fresh_c_max, 0, 0, g_cur);
                    const fresh_pe_bf = if (g_cur == g_max_pair) fresh_pe_6 else try o.slice(fresh_pe_max, 0, 0, g_cur);
                    const dk: DirectKeys = .{
                        .c = if (kv8) q_ring_kv8.codes else ring_c_bf,
                        .pe = ring_pe_bf,
                        .scales = if (kv8) q_ring_kv8.scales else null,
                        .c_fresh = if (kv8) q_fresh_kv8.codes else fresh_c_bf,
                        .pe_fresh = fresh_pe_bf,
                        .scales_fresh = if (kv8) q_fresh_kv8.scales else null,
                        .mode = .ring,
                        .n = w,
                        .p0_mod = p0m,
                        .window = w,
                    };
                    try testing.expect(steelDirectFits(h, w, lat, rope));
                    try testing.expect(steelDirectKeysValid(es, dk, lat, rope, g_cur));
                    const got_s = try o.own(try steelDirectScores(es, ql_h, qp_h, dk, true));
                    const got_p = try o.own(try sinkSoftmaxCausalSingle(es, got_s, sinks, scale, w - 1, 0, false));
                    got_us[pi] = try o.own(try steelDirectValues(es, got_p, dk, lat, true));
                    eval_buf[ev_n] = got_us[pi];
                    ev_n += 1;
                }
                try api.evalAll(eval_buf[0..ev_n]);
                const hu: usize = @intCast(h);
                const lu: usize = @intCast(lat);
                for (pair_gs, 0..) |g_cur, pi| {
                    const gu: usize = @intCast(g_cur);
                    const got_data = try api.data(f32, got_us[pi]);
                    for (0..gu) |ri| {
                        const ref_data = try api.data(f32, u_refs[ri]);
                        for (0..hu) |hh| {
                            const g_slice = got_data[(hh * gu + ri) * lu ..][0..lu];
                            const r_slice = ref_data[hh * lu ..][0..lu];
                            try expectSameBytesSlice(std.mem.sliceAsBytes(r_slice), std.mem.sliceAsBytes(g_slice));
                        }
                    }
                }
            }
        }
    }

    // 2. Sparse MODE 2 (indirect picks N=2048, H=32, G=1, 6, 12), BF16 and KV8.
    {
        const h: c_int = 32;
        const n_sel: c_int = 2048;
        const store_n: c_int = 3000;
        const max_g: c_int = 12;
        var o_p: Ops = .{ .s = es };
        defer o_p.deinit();
        const st_c_bf = try randomBf16(&o_p, &.{ store_n, lat }, 9503, 1.5);
        const st_pe_bf = try randomBf16(&o_p, &.{ store_n, rope }, 9504, 1.0);
        const sinks = try randomF32(&o_p, &.{h}, 9505, 1.0);
        var q_st_kv8 = try hy4_latent.packSymI8(es, st_c_bf, 16);
        defer q_st_kv8.deinit();
        var prng = std.Random.DefaultPrng.init(9506);
        const rnd = prng.random();
        const rows_host = try testing.allocator.alloc(u32, @intCast(max_g * n_sel));
        defer testing.allocator.free(rows_host);
        const keep_host = try testing.allocator.alloc(bool, @intCast(max_g * n_sel));
        defer testing.allocator.free(keep_host);
        for (rows_host, keep_host) |*r, *k| {
            r.* = rnd.uintLessThan(u32, @intCast(store_n));
            k.* = rnd.uintLessThan(u32, 10) != 0;
        }
        const rows_max = try o_p.own(try api.newData(rows_host.ptr, &.{ max_g, n_sel }, .uint32));
        const keep_max = try o_p.own(try api.newData(keep_host.ptr, &.{ max_g, n_sel }, .bool_));

        for ([_]bool{ false, true }) |kv8| {
            var o: Ops = .{ .s = es };
            defer o.deinit();
            const seed: u64 = 9500 + @as(u64, @intFromBool(kv8)) * 100;
            const ql_max = try randomF32(&o, &.{ h, max_g, lat }, seed + 1, 1.0);
            const qp_max = try randomF32(&o, &.{ h, max_g, rope }, seed + 2, 1.0);
            try testing.expect(steelDirectFits(h, n_sel, lat, rope));

            // Compute the 12 solo reference rows once and share them across G = 1, 2, 5, 6, 12.
            var u_refs: [12]Arr = undefined;
            const gs = [_]c_int{ 1, 2, 5, 6, 12 };
            var eval_buf: [12 + gs.len]Arr = undefined;
            for (0..@intCast(max_g)) |ri| {
                const r_i: c_int = @intCast(ri);
                const idx1 = try o.reshape(try o.slice(rows_max, 0, r_i, r_i + 1), &.{n_sel});
                const keep1 = try o.slice(keep_max, 0, r_i, r_i + 1);
                const c_ref = if (kv8) try o.own(try hy4_latent.gather(es, q_st_kv8.codes, q_st_kv8.scales, idx1, 16)) else try o.cast(try o.take(st_c_bf, idx1, 0), .float32);
                const pe_ref = try o.take(st_pe_bf, idx1, 0);
                const ql1 = try o.contiguous(try o.slice(ql_max, 1, r_i, r_i + 1));
                const qp1 = try o.contiguous(try o.slice(qp_max, 1, r_i, r_i + 1));
                const sc_ref = try steelScores(es, ql1, qp1, c_ref, pe_ref);
                const s1 = try o.own(sc_ref.s1);
                const s2 = try o.own(sc_ref.s2);
                const p_ref = try o.own(try sinkSoftmaxMask(es, s1, s2, keep1, sinks, scale, true));
                u_refs[ri] = try o.own(try steelValues(es, p_ref, c_ref));
                eval_buf[ri] = u_refs[ri];
            }
            var got_us: [gs.len]Arr = undefined;
            for (gs, 0..) |g, gi| {
                const ql_h = if (g == max_g) ql_max else try o.contiguous(try o.slice(ql_max, 1, 0, g));
                const qp_h = if (g == max_g) qp_max else try o.contiguous(try o.slice(qp_max, 1, 0, g));
                const rows_arr = if (g == max_g) rows_max else try o.slice(rows_max, 0, 0, g);
                const keep_arr = if (g == max_g) keep_max else try o.slice(keep_max, 0, 0, g);

                const dk: DirectKeys = .{
                    .c = if (kv8) q_st_kv8.codes else st_c_bf,
                    .pe = st_pe_bf,
                    .scales = if (kv8) q_st_kv8.scales else null,
                    .rows = rows_arr,
                    .mode = .picks,
                    .n = n_sel,
                };
                try testing.expect(steelDirectKeysValid(es, dk, lat, rope, g));

                const got_s = try o.own(try steelDirectScores(es, ql_h, qp_h, dk, true));
                const got_p = try o.own(try sinkSoftmaxMaskSingle(es, got_s, keep_arr, sinks, scale, false));
                got_us[gi] = try o.own(try steelDirectValues(es, got_p, dk, lat, true));
                eval_buf[12 + gi] = got_us[gi];
            }
            try api.evalAll(&eval_buf);
            const hu: usize = @intCast(h);
            const lu: usize = @intCast(lat);
            for (gs, 0..) |g, gi| {
                const got_data = try api.data(f32, got_us[gi]);
                const gu: usize = @intCast(g);
                for (0..gu) |ri| {
                    const ref_data = try api.data(f32, u_refs[ri]);
                    for (0..hu) |hh| {
                        const g_slice = got_data[(hh * gu + ri) * lu ..][0..lu];
                        const r_slice = ref_data[hh * lu ..][0..lu];
                        try expectSameBytesSlice(std.mem.sliceAsBytes(r_slice), std.mem.sliceAsBytes(g_slice));
                    }
                }
            }
        }
    }
}

test "hy4 chain blockMask: matches host truth byte for byte across null/bool keep, zero prefix, odd sizes and multi-TG widths in one launch" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();

    try expectError(error.InvalidShape, blockMask(es, 0, 4, null));
    try expectError(error.InvalidShape, blockMask(es, 4, -1, null));

    const Case = struct { t: c_int, p0: c_int, has_keep: bool };
    for ([_]Case{
        .{ .t = 1, .p0 = 0, .has_keep = false },
        .{ .t = 6, .p0 = 0, .has_keep = false },
        .{ .t = 6, .p0 = 13, .has_keep = false },
        .{ .t = 5, .p0 = 13, .has_keep = true },
        .{ .t = 7, .p0 = 300, .has_keep = true },
        .{ .t = 6, .p0 = 513, .has_keep = false },
    }, 0..) |tc, ci| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        var rng = std.Random.DefaultPrng.init(0xB10C_0000 + ci);
        const pu: usize = @intCast(tc.p0);
        const tu: usize = @intCast(tc.t);
        const nu: usize = pu + tu;

        const keep_host = try testing.allocator.alloc(bool, pu);
        defer testing.allocator.free(keep_host);
        for (keep_host) |*k| k.* = rng.random().boolean();
        const keep_arr: ?Arr = if (tc.has_keep) try o.own(try api.newData(keep_host.ptr, &.{ 1, tc.p0 }, .bool_)) else null;

        const d0 = api.engine.stats().dispatches;
        const got = try o.own(try blockMask(es, tc.t, tc.p0, keep_arr));
        try api.eval(got);
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - d0);

        const want = try testing.allocator.alloc(f32, tu * nu);
        defer testing.allocator.free(want);
        for (0..tu) |r| {
            for (0..nu) |c| {
                const ok = if (c < pu) (!tc.has_keep or keep_host[c]) else (c - pu <= r);
                want[r * nu + c] = if (ok) 0.0 else -std.math.inf(f32);
            }
        }
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), try hostF32(&o, got));
    }
}

test "hy4 chain: short prefix and array attention keep solo bytes and batch score products" {
    const fwd = @import("hy4_forward.zig");
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const g: types.AttnGeometry = .{ .heads = 32, .latent = 512, .rope = 64, .nope = 192, .v = 256, .theta = 10000, .eps = 1e-6 };
    var w: types.Attn = undefined;
    w.sinks = try randomF32(&o, &.{32}, 91, 0.2);
    const t = 6;
    const n = 96;
    const ql = try randomF32(&o, &.{ 32, t, 512 }, 92, 0.2);
    const qp = try randomF32(&o, &.{ 32, t, 64 }, 93, 0.2);
    const c = try o.cast(try randomF32(&o, &.{ n, 512 }, 94, 0.2), .bfloat16);
    const pe = try o.cast(try randomF32(&o, &.{ n, 64 }, 95, 0.2), .bfloat16);
    const c32 = try o.cast(c, .float32);
    const pe32 = try o.cast(pe, .float32);
    const mask = try blockMask(es, t, n - t, null);
    defer api.free(mask);
    for ([_]types.MaskSpec{ .{ .array = mask }, .{ .causal = .{ .p0 = n - t, .window = 512, .ring_p0 = n - t } } }) |spec| {
        const count, const got = try dispatchesOf(fwd.causalLatent, .{ &o, ql, qp, c, pe, w, g, spec });
        if (spec == .array) try testing.expectEqual(@as(u64, 3), count) else try testing.expect(count < 4 * t);
        const wide_count, const wide = try dispatchesOf(fwd.causalLatent, .{ &o, ql, qp, c32, pe, w, g, spec });
        try testing.expect(wide_count < 4 * t);
        for (0..t) |r| {
            const i: c_int = @intCast(r);
            const end = if (spec == .array) n else n - t + i + 1;
            const cr = try o.slice(c32, 0, 0, end);
            const er = try o.slice(pe32, 0, 0, end);
            const a = try o.binary(.mm, try o.slice(ql, 1, i, i + 1), try o.transpose(cr, &.{ 1, 0 }));
            const b = try o.binary(.mm, try o.slice(qp, 1, i, i + 1), try o.transpose(er, &.{ 1, 0 }));
            const p = try o.own(try sinkSoftmaxCausal(es, a, b, w.sinks, 1.0 / 16.0, n - t + i, 0, true));
            const want = try o.binary(.mm, p, cr);
            const expected = try hostF32(&o, want);
            for ([_]Arr{ got, wide }) |out|
                try testing.expectEqualSlices(u8, expected, try hostF32(&o, try o.slice(out, 1, i, i + 1)));
        }
    }
}

test "hy4 joined metadata preserves the first verify window and offsets sparse suffixes" {
    const Row = @import("hy4_joined_msl.zig").Row;
    const t = std.testing;
    const first = Row.window(3, 7, 511, 0, 512);
    const last = Row.window(3, 7, 511, 7, 512);
    try t.expectEqual(@as(i32, 0), first.base);
    try t.expectEqual(@as(i32, 7), last.base);
    try t.expectEqual(@as(i32, 512), last.count);
    try t.expectEqual(@as(i32, 511), last.p0);
    try t.expectEqual(@as(i32, 7), last.fresh);
    try t.expectEqual(@as(i32, 3), last.slot);
    try t.expectEqual(last.base, Row.committed(3, 518, 512).base);
    try t.expectEqual(@as(i32, 0), Row.committed(0, 1023, 512).base);
    try t.expectEqual(@as(i32, 1), Row.committed(0, 1024, 512).base);
    try t.expectEqual(@as(i32, 1), Row.window(0, 0, 0, 0, 512).count);
    try t.expectEqual(@as(i32, -1), Row.sparse(1, 2046, 1, 2, 2048, 4096).pick);
    try t.expectEqual(@as(i32, 4096), Row.sparse(1, 2046, 2, 2, 2048, 4096).pick);
    try t.expectEqual(@as(i32, 6144), Row.sparse(1, 2046, 3, 2, 2048, 4096).pick);
}

test "hy4 chain: sinkSoftmaxMask rejects non-bool/non-f32 mask dtypes and mismatched shapes" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const a = try o.zeros(&.{ 2, 3, 8 }, .float32);
    const sinks = try o.zeros(&.{2}, .float32);
    for ([_]api.Dtype{ .uint8, .bfloat16, .float16, .int32 }) |dt| {
        const bad_mask = try o.zeros(&.{ 3, 8 }, dt);
        try testing.expect(!sinkSoftmaxMaskApplies(es, a, a, bad_mask, sinks, true));
        try expectError(error.UnsupportedDtype, sinkSoftmaxMask(es, a, a, bad_mask, sinks, 1.0, true));
        try expectError(error.UnsupportedDtype, sinkSoftmaxMaskSingle(es, a, bad_mask, sinks, 1.0, true));
    }
    const bad_shape = try o.zeros(&.{ 2, 8 }, .bool_);
    try testing.expect(!sinkSoftmaxMaskApplies(es, a, a, bad_shape, sinks, true));
    try expectError(error.InvalidShape, sinkSoftmaxMask(es, a, a, bad_shape, sinks, 1.0, true));
    try expectError(error.InvalidShape, sinkSoftmaxMaskSingle(es, a, bad_shape, sinks, 1.0, true));
    try testing.expect(try validateMask(try o.zeros(&.{ 3, 8 }, .bool_), 3, 8));
    try testing.expect(!(try validateMask(try o.zeros(&.{ 3, 8 }, .float32), 3, 8)));
}

test "hy4 chain: kv8 MSL sources guard non-finite scales before mul/fma" {
    const joined = @import("hy4_joined_msl.zig");
    const latent = @import("msl.zig").latent;
    const dfly_msl = @import("hy4_dfly_msl.zig");
    const joined_ring = comptime joined.source(true, true);
    const joined_sparse = comptime joined.source(false, true);
    const guard = "metal::isfinite(_s) ? _s : 0.0f";
    try testing.expect(std.mem.indexOf(u8, joined_ring, "metal::isfinite(_s_raw) ? _s_raw : 0.0f") != null);
    try testing.expect(std.mem.indexOf(u8, joined_sparse, "metal::isfinite(_s_raw) ? _s_raw : 0.0f") != null);
    try testing.expect(std.mem.indexOf(u8, latent.source, guard) != null);
    try testing.expect(std.mem.indexOf(u8, latent.source_bf16, guard) != null);
    try testing.expect(std.mem.indexOf(u8, latent.ring_windows_source, guard) != null);
    try testing.expect(std.mem.indexOf(u8, dfly_msl.SHORT_KEYS, guard) != null);
}

test "hy4 stq: collectExpertGroups preserves sparse g0+g2 groups and rejects partial groups" {
    const hy4_stq = @import("hy4_stq.zig");
    const model_weights = @import("../model_weights.zig");
    const trellis = @import("sushi_trellis");
    const gpa = testing.allocator;
    var w = model_weights.Weights.init(gpa);
    defer {
        var it = w.map.keyIterator();
        while (it.next()) |k| gpa.free(k.*);
        w.map.deinit();
    }

    var empty_banks: [trellis.group_layout.max_groups]trellis.Bank = undefined;
    var empty_ids: [trellis.group_layout.max_groups]usize = undefined;
    try testing.expectEqual(@as(usize, 0), try hy4_stq.collectExpertGroups(&w, 3, &empty_banks, &empty_ids));

    var tag: usize = 1;
    for ([_]usize{ 0, 2 }) |g| {
        for ([_][]const u8{ "gate", "up", "down" }) |proj| {
            for ([_][]const u8{ "trellis_pm", "suh", "svh" }) |leaf| {
                const key = try std.fmt.allocPrint(gpa, "model.layers.3.mlp.switch_mlp.{s}_proj.g{d}.{s}", .{ proj, g, leaf });
                try w.map.put(key, .{ .ctx = @ptrFromInt(tag * 8) });
                tag += 1;
            }
        }
    }

    var banks: [trellis.group_layout.max_groups]trellis.Bank = undefined;
    var group_ids: [trellis.group_layout.max_groups]usize = undefined;
    const n = try hy4_stq.collectExpertGroups(&w, 3, &banks, &group_ids);
    try testing.expectEqual(@as(usize, 2), n);
    try testing.expectEqual(@as(usize, 0), group_ids[0]);
    try testing.expectEqual(@as(usize, 2), group_ids[1]);
    try testing.expectEqual(@as(usize, 8), @intFromPtr(banks[0].gate.trellis.ctx));
    try testing.expectEqual(@as(usize, 80), @intFromPtr(banks[1].gate.trellis.ctx));

    const partial_key = try gpa.dupe(u8, "model.layers.3.mlp.switch_mlp.gate_proj.g3.trellis_pm");
    try w.map.put(partial_key, .{ .ctx = @ptrFromInt(0x1000) });
    try expectError(error.Hy4ExpertLayout, hy4_stq.collectExpertGroups(&w, 3, &banks, &group_ids));
}

test "hy4 stq: validateExpertCount rejects mismatched expert totals" {
    const hy4_stq = @import("hy4_stq.zig");
    try hy4_stq.validateExpertCount(1, 256, 256);
    try hy4_stq.validateExpertCount(1, 64, 64);
    try expectError(error.Hy4ExpertLayout, hy4_stq.validateExpertCount(1, 128, 256));
    try expectError(error.Hy4ExpertLayout, hy4_stq.validateExpertCount(1, 0, 64));
}
