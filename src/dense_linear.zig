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
};

/// Optional pass-scoped projection configuration / reusable activation cache.
pub const Scratch = struct {
    act_mode: qad_int4.ActMode = .hybrid,
    out_dtype: ?Dtype = null,
    qad_act: ?qad_int4.QuantizedAct = null,

    pub fn deinit(self: *Scratch) void {
        if (self.qad_act) |*qa| qa.deinit();
        self.qad_act = null;
    }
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

    const mode: qad_int4.ActMode = if (scratch) |sc| sc.act_mode else .hybrid;
    const out_dtype: ?Dtype = if (scratch) |sc| sc.out_dtype else null;

    var qad_count: usize = 0;
    for (linears) |lin| {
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

    // Mixed or >8 siblings: still amortize QAD INT4 activation quantization once when >= 2 QAD siblings exist.
    var shared_qa: ?qad_int4.QuantizedAct = null;
    defer if (shared_qa) |*qa| qa.deinit();
    var xsh_buf: [8]c_int = @splat(0);
    var x_ndim: usize = 0;
    if (qad_count >= 2 and mode == .w4a8) {
        const sh = api.getShape(x);
        if (sh.len < 2 or sh.len > 8) return error.InvalidDenseShape;
        @memcpy(xsh_buf[0..sh.len], sh);
        x_ndim = sh.len;
        shared_qa = try qad_int4.quantizeAct(pass, x);
    }

    const eff_out = out_dtype orelse api.dtype(x);
    for (linears, 0..) |lin, i| {
        switch (lin) {
            .bf16 => |w| outs[i] = try projectBf16(x, w, out_dtype),
            .qad_int4 => |w| {
                outs[i] = if (shared_qa) |qa|
                    try qad_int4.matmulPreQuant(pass, qa, xsh_buf[0..x_ndim], w, eff_out)
                else
                    try qad_int4.matmul(pass, x, w, mode, out_dtype);
            },
        }
    }
}

fn projectBf16(x: Arr, w: Bf16Weight, out_dtype_opt: ?Dtype) !Arr {
    if (x.ctx == null) return error.InvalidInput;
    const x_dt = api.dtype(x);
    const w_dt = api.dtype(w.weight);
    const x_cast: Arr = if (x_dt == w_dt) try api.retain(x) else try api.astype(x, w_dt);
    defer api.free(x_cast);

    const a = try api.core_mod.take(x_cast);
    defer api.core_mod.release(a);
    const b = try api.core_mod.take(w.weight);
    defer api.core_mod.release(b);
    if (a.ndim < 2 or @as(usize, @intCast(a.shape[a.ndim - 1])) != w.k) return error.InvalidDenseShape;
    const wt = try api.ops_mod.transpose(b, &.{ 1, 0 });
    defer api.core_mod.release(wt);
    const y = api.core_mod.handle(try mm.matmul(a, wt));
    const want_dt = out_dtype_opt orelse x_dt;
    if (api.dtype(y) == want_dt) return y;
    defer api.free(y);
    return api.astype(y, want_dt);
}

fn embedGatherBf16(w: Bf16Weight, token_ids: Arr) !Arr {
    if (token_ids.ctx == null) return error.InvalidInput;
    const id_dt = api.dtype(token_ids);
    if (id_dt != .uint32 and id_dt != .int32) return error.UnsupportedIdsDtype;
    const wt = try api.core_mod.take(w.weight);
    defer api.core_mod.release(wt);
    const idt = try api.core_mod.take(token_ids);
    defer api.core_mod.release(idt);
    const gathered = api.core_mod.handle(try api.ops_mod.take(wt, idt, 0));
    if (api.dtype(gathered) == .bfloat16) return gathered;
    defer api.free(gathered);
    return api.astype(gathered, .bfloat16);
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
    defer sc_f32.deinit();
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
    defer sc_a8.deinit();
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
