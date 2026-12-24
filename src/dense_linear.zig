//! Arch-free common dense Linear shim shared by BF16 (`tensor.matmul`) and Meta QAD INT4
//! (`fractional_q4_gs256`, `src/qad_int4.zig`), structured as a lean tagged union so future
//! dense codecs (e.g. PAIR1) plug in cleanly with zero caller churn across model forwards.

const std = @import("std");
const api = @import("tensor/api.zig");
const mm = @import("tensor/matmul.zig");
const qad_int4 = @import("qad_int4.zig");
const testing = std.testing;
const expectError = @import("test_expect.zig").expectError;

pub const Arr = api.Arr;
pub const Stream = api.Stream;
pub const Dtype = api.Dtype;

pub const Bf16Weight = struct {
    /// Dense `[N, K]` row-major weight (`out_features x in_features`), BF16 (or F16/F32).
    weight: Arr,
    n: usize,
    k: usize,

    pub fn init(weight: Arr) !Bf16Weight {
        if (weight.ctx == null) return error.InvalidDenseWeight;
        switch (api.dtype(weight)) {
            .bfloat16, .float16, .float32 => {},
            else => return error.InvalidDenseWeightDtype,
        }
        const sh = api.getShape(weight);
        if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0) return error.InvalidDenseShape;
        return .{
            .weight = weight,
            .n = @intCast(sh[0]),
            .k = @intCast(sh[1]),
        };
    }

    pub fn deinit(self: *Bf16Weight) void {
        api.free(self.weight);
        self.weight = api.none;
        self.n = 0;
        self.k = 0;
    }

    pub fn byteSize(self: Bf16Weight) usize {
        return self.n * self.k * api.itemsize(self.weight);
    }

    pub fn retain(self: Bf16Weight) !Bf16Weight {
        if (self.weight.ctx == null) return error.InvalidDenseWeight;
        return .{
            .weight = try api.retain(self.weight),
            .n = self.n,
            .k = self.k,
        };
    }
};

/// Optional pass-scoped projection configuration.
pub const Scratch = struct {
    act_mode: qad_int4.ActMode = .hybrid,
    out_dtype: ?Dtype = null,
};

pub const Linear = union(enum) {
    bf16: Bf16Weight,
    qad_int4: qad_int4.Weight,

    pub fn rows(self: Linear) usize {
        return switch (self) {
            .bf16 => |w| w.n,
            .qad_int4 => |w| w.n,
        };
    }

    pub fn cols(self: Linear) usize {
        return switch (self) {
            .bf16 => |w| w.k,
            .qad_int4 => |w| w.k,
        };
    }

    /// Exact static D97 billing bytes of the underlying weight tensors.
    pub fn byteSize(self: Linear) usize {
        return switch (self) {
            .bf16 => |w| w.byteSize(),
            .qad_int4 => |w| w.byteSize(),
        };
    }

    pub fn deinit(self: *Linear) void {
        switch (self.*) {
            .bf16 => |*w| w.deinit(),
            .qad_int4 => |*w| w.deinit(),
        }
    }

    pub fn retain(self: Linear) !Linear {
        return switch (self) {
            .bf16 => |w| .{ .bf16 = try w.retain() },
            .qad_int4 => |w| blk: {
                if (!w.isValid()) return error.InvalidQadWeight;
                const pk = try api.retain(w.weight_packed);
                errdefer api.free(pk);
                const sc = try api.retain(w.weight_scale);
                errdefer api.free(sc);
                const off = try api.retain(w.weight_offset);
                errdefer api.free(off);
                break :blk .{ .qad_int4 = .{
                    .weight_packed = pk,
                    .weight_scale = sc,
                    .weight_offset = off,
                    .n = w.n,
                    .k = w.k,
                } };
            },
        };
    }

    /// Projects `x` (`[..., M, K]`) -> `out.*` (`[..., M, N]`), handling BF16 and QAD INT4
    /// including `N % 64 == 0` shapes such as `vocab_size = 202,048`.
    pub fn project(self: Linear, pass: Stream, x: Arr, out: *Arr, scratch: ?*Scratch) !void {
        const mode: qad_int4.ActMode = if (scratch) |sc| sc.act_mode else .hybrid;
        const out_dtype: ?Dtype = if (scratch) |sc| sc.out_dtype else null;
        out.* = switch (self) {
            .bf16 => |w| try projectBf16(x, w, out_dtype),
            .qad_int4 => |w| try qad_int4.matmul(pass, x, w, mode, out_dtype),
        };
    }

    /// Raw un-normed BF16 embedding gather for `embed_tokens` (`[..., K]`).
    pub fn embedGather(self: Linear, pass: Stream, token_ids: Arr, out: *Arr) !void {
        out.* = switch (self) {
            .bf16 => |w| try embedGatherBf16(w, token_ids),
            .qad_int4 => |w| try qad_int4.embedGather(pass, w, token_ids),
        };
    }
};

fn isSupportedFloat(dt: Dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// Amortizes activation quantization ONCE across sibling projections sharing `x`
/// (e.g. 4-way QKVG or 2-way GateUp). Supports homogeneous or mixed `Linear` slices.
pub fn projectShared(
    pass: Stream,
    x: Arr,
    linears: []const Linear,
    outs: []Arr,
    scratch: ?*Scratch,
) !void {
    if (outs.len < linears.len) return error.InvalidSharedArgs;
    if (linears.len == 0) return;
    if (x.ctx == null) return error.InvalidInput;
    const x_dt = api.dtype(x);
    if (!isSupportedFloat(x_dt)) return error.UnsupportedDtype;

    const mode: qad_int4.ActMode = if (scratch) |sc| sc.act_mode else .hybrid;
    const out_dtype: ?Dtype = if (scratch) |sc| sc.out_dtype else null;
    const eff_out = out_dtype orelse x_dt;
    if (!isSupportedFloat(eff_out)) return error.UnsupportedDtype;

    const sh = api.getShape(x);
    if (sh.len < 2 or sh.len > 8) return error.InvalidDenseShape;
    var xsh_buf: [8]c_int = @splat(0);
    @memcpy(xsh_buf[0..sh.len], sh);
    const k_c = xsh_buf[sh.len - 1];
    if (k_c <= 0) return error.InvalidDenseShape;
    const k: usize = @intCast(k_c);
    var rows_usize: usize = 1;
    for (xsh_buf[0 .. sh.len - 1]) |d| {
        if (d <= 0) return error.InvalidDenseShape;
        rows_usize = std.math.mul(usize, rows_usize, @intCast(d)) catch return error.ShapeOverflow;
    }
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return error.ShapeOverflow;

    var qad_count: usize = 0;
    for (linears) |lin| {
        if (lin.cols() != k) return error.InvalidDenseShape;
        if (lin == .qad_int4) qad_count += 1;
    }

    // Fast path: all siblings are QAD INT4 (the common QKVG / GateUp case).
    if (qad_count == linears.len and linears.len <= 8) {
        var ws: [8]qad_int4.Weight = undefined;
        for (linears, 0..) |lin, i| ws[i] = lin.qad_int4;
        return qad_int4.matmulShared(pass, x, ws[0..linears.len], outs[0..linears.len], mode, out_dtype);
    }

    @memset(outs[0..linears.len], api.none);
    errdefer for (outs[0..linears.len]) |*a| {
        api.free(a.*);
        a.* = api.none;
    };

    // Mixed or >8 siblings: still amortize QAD INT4 activation quantization once whenever >= 2 QAD siblings use W4A8.
    var shared_qa: ?qad_int4.QuantizedAct = null;
    defer if (shared_qa) |*qa| qa.deinit();
    if (qad_count >= 2 and qad_int4.usesW4A8(mode, rows)) {
        shared_qa = try qad_int4.quantizeAct(pass, x);
    }

    for (linears, 0..) |lin, i| {
        switch (lin) {
            .bf16 => |w| outs[i] = try projectBf16(x, w, out_dtype),
            .qad_int4 => |w| {
                outs[i] = if (shared_qa) |qa|
                    try qad_int4.matmulPreQuant(pass, qa, xsh_buf[0..sh.len], w, eff_out)
                else
                    try qad_int4.matmul(pass, x, w, mode, out_dtype);
            },
        }
    }
}

/// Optional fused QAD INT4 Gate+Up+SwiGLU (`silu(x @ gate_lin^T) * (x @ up_lin^T)`).
/// Returns `null` when fused QAD SwiGLU does not apply (BF16 weights, W4A8/prefill `M >= 32` on NAX or `M > 32` on non-NAX,
/// or unsupported input dtype), so callers cleanly fall back to `projectShared` + `swiglu`.
pub fn tryProjectSwiglu(
    pass: Stream,
    x: Arr,
    gate_lin: Linear,
    up_lin: Linear,
    scratch: ?*Scratch,
) !?Arr {
    if (gate_lin != .qad_int4 or up_lin != .qad_int4) return null;
    if (x.ctx == null) return error.InvalidInput;
    const x_dt = api.dtype(x);
    if (x_dt != .bfloat16 and x_dt != .float16) return null;
    const mode: qad_int4.ActMode = if (scratch) |sc| sc.act_mode else .hybrid;
    const out_dtype: ?Dtype = if (scratch) |sc| sc.out_dtype else null;
    const sh = api.getShape(x);
    if (sh.len < 2 or sh.len > 8) return null;
    const k_c = sh[sh.len - 1];
    if (k_c <= 0) return null;
    var rows_usize: usize = 1;
    for (sh[0 .. sh.len - 1]) |d| {
        if (d <= 0) return null;
        rows_usize = std.math.mul(usize, rows_usize, @intCast(d)) catch return null;
    }
    const rows: c_int = std.math.cast(c_int, rows_usize) orelse return null;
    if (!qad_int4.canFuseSwiglu(mode, rows)) return null;
    const gw = gate_lin.qad_int4;
    const uw = up_lin.qad_int4;
    if (gw.n != uw.n or gw.k != uw.k or gw.k != @as(usize, @intCast(k_c))) return error.InvalidDenseShape;
    return try qad_int4.matmulSwiglu(pass, x, gw, uw, mode, out_dtype);
}

fn projectBf16(x: Arr, w: Bf16Weight, out_dtype_opt: ?Dtype) !Arr {
    if (w.weight.ctx == null or w.n == 0 or w.k == 0) return error.InvalidDenseWeight;
    if (x.ctx == null) return error.InvalidInput;
    const x_dt = api.dtype(x);
    if (!isSupportedFloat(x_dt)) return error.UnsupportedDtype;
    const want_dt = out_dtype_opt orelse x_dt;
    if (!isSupportedFloat(want_dt)) return error.UnsupportedDtype;
    const w_dt = api.dtype(w.weight);
    const x_cast: Arr = if (x_dt == w_dt) try api.retain(x) else try api.astype(x, w_dt);
    defer api.free(x_cast);

    const a = try api.core_mod.take(x_cast);
    defer api.core_mod.release(a);
    const b = try api.core_mod.take(w.weight);
    defer api.core_mod.release(b);
    if (a.ndim < 2 or a.size() == 0 or @as(usize, @intCast(a.shape[a.ndim - 1])) != w.k) return error.InvalidDenseShape;
    const wt = try api.ops_mod.transpose(b, &.{ 1, 0 });
    defer api.core_mod.release(wt);
    const y = api.core_mod.handle(try mm.matmul(a, wt));
    if (api.dtype(y) == want_dt) return y;
    defer api.free(y);
    return api.astype(y, want_dt);
}

fn embedGatherBf16(w: Bf16Weight, token_ids: Arr) !Arr {
    if (w.weight.ctx == null or w.n == 0 or w.k == 0) return error.InvalidDenseWeight;
    if (token_ids.ctx == null) return error.InvalidInput;
    const id_dt = api.dtype(token_ids);
    if (id_dt != .uint32 and id_dt != .int32) return error.UnsupportedIdsDtype;
    const ish = api.getShape(token_ids);
    if (ish.len == 0 or ish.len + 1 > 8 or api.size(token_ids) == 0) return error.InvalidDenseShape;
    var ib: [8]c_int = @splat(0);
    @memcpy(ib[0..ish.len], ish);

    // Bounds-check and mask negative / >= N IDs so `.bf16` matches `.qad_int4` zero-row semantics
    // without ever performing OOB GPU reads in `ops.take`.
    const valid = blk: {
        if (id_dt == .uint32) {
            const n_u32: u32 = std.math.cast(u32, w.n) orelse return error.ShapeOverflow;
            const n_arr = try api.newData(&n_u32, &.{}, .uint32);
            defer api.free(n_arr);
            break :blk try api.binary(.less, token_ids, n_arr);
        } else {
            const zero_i32: i32 = 0;
            const n_i32: i32 = std.math.cast(i32, w.n) orelse return error.ShapeOverflow;
            const zero_arr = try api.newData(&zero_i32, &.{}, .int32);
            defer api.free(zero_arr);
            const n_arr = try api.newData(&n_i32, &.{}, .int32);
            defer api.free(n_arr);
            const ge0 = try api.binary(.greater_equal, token_ids, zero_arr);
            defer api.free(ge0);
            const lt_n = try api.binary(.less, token_ids, n_arr);
            defer api.free(lt_n);
            break :blk try api.binary(.logical_and, ge0, lt_n);
        }
    };
    defer api.free(valid);

    const zero_id_bits: u32 = 0;
    const zero_id = try api.newData(&zero_id_bits, &.{}, id_dt);
    defer api.free(zero_id);
    const safe_ids = try api.where(valid, token_ids, zero_id);
    defer api.free(safe_ids);

    const wt = try api.core_mod.take(w.weight);
    defer api.core_mod.release(wt);
    const idt = try api.core_mod.take(safe_ids);
    defer api.core_mod.release(idt);
    const gathered = api.core_mod.handle(try api.ops_mod.take(wt, idt, 0));
    defer api.free(gathered);
    const gathered_bf = if (api.dtype(gathered) == .bfloat16) try api.retain(gathered) else try api.astype(gathered, .bfloat16);
    defer api.free(gathered_bf);

    ib[ish.len] = 1;
    const valid_exp = try api.reshape(valid, ib[0 .. ish.len + 1]);
    defer api.free(valid_exp);
    const zero_bf16_bits: u16 = 0;
    const zero_bf16 = try api.newData(&zero_bf16_bits, &.{}, .bfloat16);
    defer api.free(zero_bf16);
    return api.where(valid_exp, gathered_bf, zero_bf16);
}

// ── Unit & GPU Parity Tests ──

fn makeSyntheticBf16Weight(al: std.mem.Allocator, n: usize, k: usize, seed: u64) !struct { lin: Linear, host: []f32 } {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const host = try al.alloc(f32, n * k);
    errdefer al.free(host);
    for (host) |*v| {
        const raw = (rnd.float(f32) * 2.0 - 1.0) * 0.25;
        const bits: u32 = @bitCast(raw);
        const bf: u16 = @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
        v.* = @bitCast(@as(u32, bf) << 16);
    }
    const f32_arr = try api.newData(host.ptr, &.{ @intCast(n), @intCast(k) }, .float32);
    defer api.free(f32_arr);
    const bf_arr = try api.astype(f32_arr, .bfloat16);
    errdefer api.free(bf_arr);
    const bw = try Bf16Weight.init(bf_arr);
    return .{ .lin = .{ .bf16 = bw }, .host = host };
}

fn makeSyntheticQadLinear(al: std.mem.Allocator, n: usize, k: usize, seed: u64) !struct { lin: Linear, w_pk: []u8, w_sc: []f16, w_off: []f16 } {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const k_half = k / 2;
    const kg = k / qad_int4.GROUP_SIZE;

    const w_pk = try al.alloc(u8, n * k_half);
    errdefer al.free(w_pk);
    for (w_pk) |*b| b.* = rnd.int(u8);
    const w_sc = try al.alloc(f16, n * kg);
    errdefer al.free(w_sc);
    for (w_sc) |*v| v.* = @floatCast(0.004 + rnd.float(f32) * 0.02);
    const w_off = try al.alloc(f16, n * kg);
    errdefer al.free(w_off);
    for (w_off) |*v| v.* = @floatCast(-8.0 + (rnd.float(f32) * 2.0 - 1.0) * 1.5);

    const pk = try api.newData(w_pk.ptr, &.{ @intCast(n), @intCast(k_half) }, .uint8);
    errdefer api.free(pk);
    const sc = try api.newData(w_sc.ptr, &.{ @intCast(n), @intCast(kg) }, .float16);
    errdefer api.free(sc);
    const off = try api.newData(w_off.ptr, &.{ @intCast(n), @intCast(kg) }, .float16);
    errdefer api.free(off);
    return .{
        .lin = .{ .qad_int4 = try qad_int4.Weight.init(pk, sc, off) },
        .w_pk = w_pk,
        .w_sc = w_sc,
        .w_off = w_off,
    };
}

fn checkRmseCos(got: []const f32, ref: []const f64) !void {
    try testing.expectEqual(ref.len, got.len);
    var sq: f64 = 0.0;
    var dot: f64 = 0.0;
    var ng: f64 = 0.0;
    var nr: f64 = 0.0;
    for (got, ref) |g, r| {
        const gf: f64 = g;
        const d = gf - r;
        sq += d * d;
        dot += gf * r;
        ng += gf * gf;
        nr += r * r;
    }
    const rmse = @sqrt(sq / @as(f64, @floatFromInt(ref.len)));
    const cos = dot / (@sqrt(ng) * @sqrt(nr));
    try testing.expect(rmse < 5.0e-4 and cos >= 0.999999);
}

test "dense_linear: host metadata and error contracts" {
    try expectError(error.InvalidDenseWeight, Bf16Weight.init(api.none));
    const dummy_qad: Linear = .{ .qad_int4 = .{
        .weight_packed = api.none,
        .weight_scale = api.none,
        .weight_offset = api.none,
        .n = 202048,
        .k = 4096,
    } };
    try testing.expectEqual(@as(usize, 202048), dummy_qad.rows());
    try testing.expectEqual(@as(usize, 4096), dummy_qad.cols());
    try testing.expectEqual(qad_int4.byteSize(202048, 4096), dummy_qad.byteSize());
}

test "dense_linear: bf16 + qad_int4 project, projectShared, and embedGather GPU parity" {
    try api.requireGpu();
    const s = api.stream();
    const al = testing.allocator;

    const k: usize = 512;
    const n_edge: usize = 320; // N % 64 == 0 and N % 128 != 0 (models vocab_size = 202,048)

    var bf = try makeSyntheticBf16Weight(al, n_edge, k, 0x3101);
    defer {
        bf.lin.deinit();
        al.free(bf.host);
    }
    try testing.expectEqual(n_edge, bf.lin.rows());
    try testing.expectEqual(k, bf.lin.cols());
    try testing.expectEqual(n_edge * k * 2, bf.lin.byteSize());

    var q0 = try makeSyntheticQadLinear(al, 256, k, 0x3201);
    defer {
        q0.lin.deinit();
        al.free(q0.w_pk);
        al.free(q0.w_sc);
        al.free(q0.w_off);
    }
    var q1 = try makeSyntheticQadLinear(al, n_edge, k, 0x3202);
    defer {
        q1.lin.deinit();
        al.free(q1.w_pk);
        al.free(q1.w_sc);
        al.free(q1.w_off);
    }

    // Build BF16 activation [16, 512]
    const m: usize = 16;
    var prng = std.Random.DefaultPrng.init(0x3300);
    const rnd = prng.random();
    const x_host = try al.alloc(f32, m * k);
    defer al.free(x_host);
    for (x_host) |*v| {
        const raw = (rnd.float(f32) * 2.0 - 1.0) * 0.5;
        const bits: u32 = @bitCast(raw);
        const bf16: u16 = @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
        v.* = @bitCast(@as(u32, bf16) << 16);
    }
    const x_f32 = try api.newData(x_host.ptr, &.{ @intCast(m), @intCast(k) }, .float32);
    defer api.free(x_f32);
    const x_bf = try api.astype(x_f32, .bfloat16);
    defer api.free(x_bf);

    // 1. BF16 project vs exact BF16-rounded CPU FP64 reference.
    var sc_f32: Scratch = .{ .act_mode = .w4a16, .out_dtype = .float32 };
    var y_bf: Arr = api.none;
    defer api.free(y_bf);
    try bf.lin.project(s, x_bf, &y_bf, &sc_f32);
    try testing.expectEqual(Dtype.float32, api.dtype(y_bf));
    const bf_ref = try al.alloc(f64, m * n_edge);
    defer al.free(bf_ref);
    for (0..m) |r| {
        for (0..n_edge) |c| {
            var acc: f64 = 0.0;
            for (0..k) |j| acc += @as(f64, x_host[r * k + j]) * @as(f64, bf.host[c * k + j]);
            const acc_f32: f32 = @floatCast(acc);
            const bits: u32 = @bitCast(acc_f32);
            const bf16_u16: u16 = @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
            const rounded: f32 = @bitCast(@as(u32, bf16_u16) << 16);
            bf_ref[r * n_edge + c] = @as(f64, rounded);
        }
    }
    try checkRmseCos(try api.data(f32, y_bf), bf_ref);

    // 2. QAD INT4 projectShared (2-way homogeneous + 3-way mixed BF16 + QAD INT4) matches individual project!
    var shared2 = [_]Arr{ api.none, api.none };
    defer for (shared2) |a| api.free(a);
    try projectShared(s, x_bf, &.{ q0.lin, q1.lin }, &shared2, &sc_f32);
    for ([_]struct { lin: Linear, shared: Arr }{ .{ .lin = q0.lin, .shared = shared2[0] }, .{ .lin = q1.lin, .shared = shared2[1] } }) |pair| {
        var solo: Arr = api.none;
        defer api.free(solo);
        try pair.lin.project(s, x_bf, &solo, &sc_f32);
        const s_got = try api.data(f32, pair.shared);
        const solo_got = try api.data(f32, solo);
        try testing.expectEqualSlices(f32, solo_got, s_got);
    }

    var sc_a8: Scratch = .{ .act_mode = .w4a8, .out_dtype = .float32 };
    var shared3 = [_]Arr{ api.none, api.none, api.none };
    defer for (shared3) |a| api.free(a);
    try projectShared(s, x_bf, &.{ bf.lin, q0.lin, q1.lin }, &shared3, &sc_a8);
    try checkRmseCos(try api.data(f32, shared3[0]), bf_ref);
    var solo_q1: Arr = api.none;
    defer api.free(solo_q1);
    try q1.lin.project(s, x_bf, &solo_q1, &sc_a8);
    try testing.expectEqualSlices(f32, try api.data(f32, solo_q1), try api.data(f32, shared3[2]));

    // 3. embedGather for both .bf16 and .qad_int4 returning raw un-normed BF16.
    const ids_host = [_]u32{ 0, 5, 319 };
    const ids = try api.newData(&ids_host, &.{ids_host.len}, .uint32);
    defer api.free(ids);

    var emb_bf: Arr = api.none;
    defer api.free(emb_bf);
    try bf.lin.embedGather(s, ids, &emb_bf);
    try testing.expectEqual(Dtype.bfloat16, api.dtype(emb_bf));
    const emb_bf_f32 = try api.astype(emb_bf, .float32);
    defer api.free(emb_bf_f32);
    const got_bf = try api.data(f32, emb_bf_f32);
    for (ids_host, 0..) |vid, ti| {
        try testing.expectEqualSlices(f32, bf.host[@as(usize, vid) * k ..][0..k], got_bf[ti * k ..][0..k]);
    }

    var emb_q: Arr = api.none;
    defer api.free(emb_q);
    try q1.lin.embedGather(s, ids, &emb_q);
    try testing.expectEqual(Dtype.bfloat16, api.dtype(emb_q));
    try testing.expectEqualSlices(c_int, &.{ 3, @intCast(k) }, api.getShape(emb_q));
}

test "dense_linear: edge contracts (empty/mixed hybrid/>8 projectShared, 3D, negative/OOB embedGather on bf16 & qad_int4)" {
    try api.requireGpu();
    const s = api.stream();
    const al = testing.allocator;

    // Empty projectShared is a clean no-op; short outs returns InvalidSharedArgs.
    var no_outs = [_]Arr{};
    try projectShared(s, api.none, &.{}, &no_outs, null);

    const k: usize = 256;
    var bf = try makeSyntheticBf16Weight(al, 192, k, 0x4101);
    defer {
        bf.lin.deinit();
        al.free(bf.host);
    }
    var q0 = try makeSyntheticQadLinear(al, 64, k, 0x4201);
    defer {
        q0.lin.deinit();
        al.free(q0.w_pk);
        al.free(q0.w_sc);
        al.free(q0.w_off);
    }
    var q1 = try makeSyntheticQadLinear(al, 320, k, 0x4202);
    defer {
        q1.lin.deinit();
        al.free(q1.w_pk);
        al.free(q1.w_sc);
        al.free(q1.w_off);
    }

    try expectError(error.InvalidSharedArgs, projectShared(s, api.none, &.{bf.lin}, &no_outs, null));

    // Mixed [bf16, qad0, qad1] in .hybrid mode at M=33 (amortizes quantizeAct once on NAX) + 9-sibling (>8) slice!
    const m: usize = 33;
    var prng = std.Random.DefaultPrng.init(0x4300);
    const rnd = prng.random();
    const x_host = try al.alloc(f32, m * k);
    defer al.free(x_host);
    for (x_host) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * 0.5;
    const x_f32 = try api.newData(x_host.ptr, &.{ @intCast(m), @intCast(k) }, .float32);
    defer api.free(x_f32);
    const x_bf = try api.astype(x_f32, .bfloat16);
    defer api.free(x_bf);

    var sc_hyb: Scratch = .{ .act_mode = .hybrid, .out_dtype = .float32 };
    var mixed_outs = [_]Arr{ api.none, api.none, api.none };
    defer for (mixed_outs) |a| api.free(a);
    try projectShared(s, x_bf, &.{ bf.lin, q0.lin, q1.lin }, &mixed_outs, &sc_hyb);
    for ([_]struct { lin: Linear, out: Arr }{
        .{ .lin = bf.lin, .out = mixed_outs[0] },
        .{ .lin = q0.lin, .out = mixed_outs[1] },
        .{ .lin = q1.lin, .out = mixed_outs[2] },
    }) |pair| {
        var solo: Arr = api.none;
        defer api.free(solo);
        try pair.lin.project(s, x_bf, &solo, &sc_hyb);
        try testing.expectEqualSlices(f32, try api.data(f32, solo), try api.data(f32, pair.out));
    }

    // >8 siblings (9 QAD siblings) in .hybrid mode
    const nine = [_]Linear{ q0.lin, q1.lin, q0.lin, q1.lin, q0.lin, q1.lin, q0.lin, q1.lin, q0.lin };
    var nine_outs: [9]Arr = @splat(api.none);
    defer for (nine_outs) |a| api.free(a);
    try projectShared(s, x_bf, &nine, &nine_outs, &sc_hyb);
    try testing.expectEqualSlices(f32, try api.data(f32, mixed_outs[1]), try api.data(f32, nine_outs[8]));
    try testing.expectEqualSlices(f32, try api.data(f32, mixed_outs[2]), try api.data(f32, nine_outs[7]));

    // 3D [2, 5, 256] mixed projectShared
    const x3d_f32 = try api.newData(x_host.ptr, &.{ 2, 5, @intCast(k) }, .float32);
    defer api.free(x3d_f32);
    const x3d_bf = try api.astype(x3d_f32, .bfloat16);
    defer api.free(x3d_bf);
    var outs3d = [_]Arr{ api.none, api.none };
    defer for (outs3d) |a| api.free(a);
    try projectShared(s, x3d_bf, &.{ bf.lin, q0.lin }, &outs3d, &sc_hyb);
    try testing.expectEqualSlices(c_int, &.{ 2, 5, 192 }, api.getShape(outs3d[0]));
    try testing.expectEqualSlices(c_int, &.{ 2, 5, 64 }, api.getShape(outs3d[1]));

    // Negative / OOB int32 and OOB uint32 token IDs (2D [2, 3]) yield exact zero rows on BOTH .bf16 and .qad_int4!
    const bad_i32 = [_]i32{ std.math.minInt(i32), -1, 0, 191, 192, 9999 };
    const ids_i32 = try api.newData(&bad_i32, &.{ 2, 3 }, .int32);
    defer api.free(ids_i32);
    var emb_bf: Arr = api.none;
    defer api.free(emb_bf);
    try bf.lin.embedGather(s, ids_i32, &emb_bf);
    try testing.expectEqual(Dtype.bfloat16, api.dtype(emb_bf));
    try testing.expectEqualSlices(c_int, &.{ 2, 3, @intCast(k) }, api.getShape(emb_bf));
    const emb_bf_f32 = try api.astype(emb_bf, .float32);
    defer api.free(emb_bf_f32);
    const got_bf = try api.data(f32, emb_bf_f32);
    for (bad_i32, 0..) |vid, ti| {
        const row_slice = got_bf[ti * k ..][0..k];
        if (vid < 0 or vid >= 192) {
            for (row_slice) |v| try testing.expectEqual(@as(f32, 0.0), v);
        } else {
            try testing.expectEqualSlices(f32, bf.host[@as(usize, @intCast(vid)) * k ..][0..k], row_slice);
        }
    }

    const bad_u32 = [_]u32{ 0, 63, 64, std.math.maxInt(u32) };
    const ids_u32 = try api.newData(&bad_u32, &.{4}, .uint32);
    defer api.free(ids_u32);
    var emb_bf_u: Arr = api.none;
    defer api.free(emb_bf_u);
    try bf.lin.embedGather(s, ids_u32, &emb_bf_u);
    const emb_bf_u_f32 = try api.astype(emb_bf_u, .float32);
    defer api.free(emb_bf_u_f32);
    const got_bf_u = try api.data(f32, emb_bf_u_f32);
    try testing.expectEqualSlices(f32, bf.host[0..k], got_bf_u[0..k]);
    for (got_bf_u[3 * k .. 4 * k]) |v| try testing.expectEqual(@as(f32, 0.0), v);

    var emb_q_i: Arr = api.none;
    defer api.free(emb_q_i);
    try q0.lin.embedGather(s, ids_i32, &emb_q_i);
    try testing.expectEqual(Dtype.bfloat16, api.dtype(emb_q_i));
    try testing.expectEqualSlices(c_int, &.{ 2, 3, @intCast(k) }, api.getShape(emb_q_i));
    const emb_q_f32 = try api.astype(emb_q_i, .float32);
    defer api.free(emb_q_f32);
    const got_q = try api.data(f32, emb_q_f32);
    // For q0 (n=64), indices 0,1 (neg) and 3,4,5 (>=64) must all be exact zero rows!
    for ([_]usize{ 0, 1, 3, 4, 5 }) |ti| {
        for (got_q[ti * k ..][0..k]) |v| try testing.expectEqual(@as(f32, 0.0), v);
    }

    // Unsupported dtype error parity between .bf16 and .qad_int4.
    var y_err: Arr = api.none;
    try expectError(error.UnsupportedDtype, bf.lin.project(s, ids_i32, &y_err, null));
    try expectError(error.UnsupportedDtype, q0.lin.project(s, ids_i32, &y_err, null));

    // Linear.retain clones refcounts independently for both .bf16 and .qad_int4 (tied embeddings).
    var bf_dup = try bf.lin.retain();
    defer bf_dup.deinit();
    var q0_dup = try q0.lin.retain();
    defer q0_dup.deinit();
    try testing.expectEqual(bf.lin.rows(), bf_dup.rows());
    try testing.expectEqual(q0.lin.cols(), q0_dup.cols());
}

test "dense_linear: tryProjectSwiglu parity and clean null fallbacks" {
    try api.requireGpu();
    const s = api.stream();
    const al = testing.allocator;
    const device = @import("sushi_device");

    const k: usize = 256;
    const n: usize = 192;
    var bf = try makeSyntheticBf16Weight(al, n, k, 0x5101);
    defer {
        bf.lin.deinit();
        al.free(bf.host);
    }
    var qg = try makeSyntheticQadLinear(al, n, k, 0x5201);
    defer {
        qg.lin.deinit();
        al.free(qg.w_pk);
        al.free(qg.w_sc);
        al.free(qg.w_off);
    }
    var qu = try makeSyntheticQadLinear(al, n, k, 0x5202);
    defer {
        qu.lin.deinit();
        al.free(qu.w_pk);
        al.free(qu.w_sc);
        al.free(qu.w_off);
    }

    var prng = std.Random.DefaultPrng.init(0x5300);
    const rnd = prng.random();
    const x_host = try al.alloc(f32, 33 * k);
    defer al.free(x_host);
    for (x_host) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * 0.5;
    const x33_f32 = try api.newData(x_host.ptr, &.{ 33, @intCast(k) }, .float32);
    defer api.free(x33_f32);
    const x33_bf = try api.astype(x33_f32, .bfloat16);
    defer api.free(x33_bf);

    var sc_hyb: Scratch = .{ .act_mode = .hybrid, .out_dtype = .float32 };
    var sc_a8: Scratch = .{ .act_mode = .w4a8, .out_dtype = .float32 };

    // BF16 weights, W4A8 mode, and M > 32 return null cleanly.
    try testing.expectEqual(@as(?Arr, null), try tryProjectSwiglu(s, x33_bf, bf.lin, qu.lin, &sc_hyb));
    try testing.expectEqual(@as(?Arr, null), try tryProjectSwiglu(s, x33_bf, qg.lin, qu.lin, &sc_hyb));

    for ([_]usize{ 1, 4, 8, 16 }) |m| {
        const xm_f32 = try api.newData(x_host.ptr, &.{ @intCast(m), @intCast(k) }, .float32);
        defer api.free(xm_f32);
        const xm_bf = try api.astype(xm_f32, .bfloat16);
        defer api.free(xm_bf);

        try testing.expectEqual(@as(?Arr, null), try tryProjectSwiglu(s, xm_bf, qg.lin, qu.lin, &sc_a8));

        const fused_opt = try tryProjectSwiglu(s, xm_bf, qg.lin, qu.lin, &sc_hyb);
        try testing.expect(fused_opt != null);
        const fused = fused_opt.?;
        defer api.free(fused);

        var gu = [_]Arr{ api.none, api.none };
        defer for (gu) |a| api.free(a);
        try projectShared(s, xm_bf, &.{ qg.lin, qu.lin }, &gu, &sc_hyb);
        const gv = try api.data(f32, gu[0]);
        const uv = try api.data(f32, gu[1]);
        const fv = try api.data(f32, fused);
        for (fv, gv, uv) |got_v, g_v, u_v| {
            const ref_v: f32 = (g_v / (1.0 + @exp(-g_v))) * u_v;
            try testing.expect(@abs(got_v - ref_v) <= 1.0e-3);
        }

        if (m >= 2) {
            const sc_simd = device.withProfile(device.simdOnly());
            defer sc_simd.end();
            var gu_simd = [_]Arr{ api.none, api.none };
            defer for (gu_simd) |a| api.free(a);
            try projectShared(s, xm_bf, &.{ qg.lin, qu.lin }, &gu_simd, &sc_hyb);
            const gsv = try api.data(f32, gu_simd[0]);
            const usv = try api.data(f32, gu_simd[1]);
            const fused_simd_opt = try tryProjectSwiglu(s, xm_bf, qg.lin, qu.lin, &sc_hyb);
            try testing.expect(fused_simd_opt != null);
            const fused_simd = fused_simd_opt.?;
            defer api.free(fused_simd);
            const fsv = try api.data(f32, fused_simd);
            for (fsv, gsv, usv) |got_v, g_v, u_v| {
                const ref_v: f32 = (g_v / (1.0 + @exp(-g_v))) * u_v;
                try testing.expect(@abs(got_v - ref_v) <= 1.0e-3);
            }
        }
    }
}
