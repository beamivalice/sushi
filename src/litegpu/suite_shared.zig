//! Shared EXL3 / STQ & elementwise ops pure-Metal GPU correctness suite for `litegpu-test`.
//!
//! Covers:
//! - Shared ops: `sushi_ops_bin_same_v_f32` (vec4 + scalar broadcast), `sushi_ops_copy_into_bf16` (aligned vec4 + strided)
//! - EXL3 MoE utilities & folded pair: `sushi_trellis_token_pair_prepare`, `sushi_gated_fold_pair` (lane-order half4 prepared loads)
//! - EXL3 MoE SNAX: pair and down (g2 pack & pair-major, g4 pair-major, m=1..4)
//! - EXL3 Dense NAX rows: `rows_nax_16_1_2`, `rows_nax_16_2_2`, `rows_nax_rope_16_2_2`, `rows_nax_8_4_2` (L=1,2,8,16 & KPH parity)
//! - EXL3 Dense INT8 fused: `sushi_trellis_dense_i8_decode` + `sushi_trellis_dense_i8_gemm_fused` (bf16, M=1,17,32,33,64,65, G=1,2)
const std = @import("std");
const spec = @import("../tensor/metallib_spec.zig");
const trellis_sources = @import("sushi_trellis_sources");
const trellis_fmt = trellis_sources.format;
const h = @import("harness.zig");
const math = @import("math.zig");

const Context = h.Context;

/// Repacks a single expert's `[in_tiles, out_tiles, rate_n]` trellis from pack order to pair_major (`[out_tiles/2, in_tiles, 2, rate_n]`).
fn packToPairMajor(src: []const u16, dst: []u16, in_tiles: usize, out_tiles: usize, rate_n: usize) void {
    std.debug.assert(out_tiles % 2 == 0);
    for (0..in_tiles) |tk| {
        for (0..out_tiles) |ot| {
            const s_off = (tk * out_tiles + ot) * rate_n;
            const d_idx = (((ot >> 1) * in_tiles + tk) << 1) + (ot & 1);
            const d_off = d_idx * rate_n;
            @memcpy(dst[d_off .. d_off + rate_n], src[s_off .. s_off + rate_n]);
        }
    }
}

/// Decodes an EXL3 trellis to inner f16 weights `[in_dim, out_dim]` and multiplies prepared f16 rows `[rows, in_dim]`.
fn cpuTrellisInnerMatmul(
    a: std.mem.Allocator,
    prep_linear_f16: []const u16,
    trellis_pack: []const u16,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    rate: trellis_fmt.Rate,
    dec: trellis_fmt.Decode,
    out_f32: []f32,
) !void {
    const w_inner = try a.alloc(u16, in_dim * out_dim);
    defer a.free(w_inner);
    trellis_fmt.reconstructInner(trellis_pack, in_dim, out_dim, rate, dec, w_inner);
    for (0..rows) |r| {
        const pr = prep_linear_f16[r * in_dim ..][0..in_dim];
        for (0..out_dim) |o| {
            var acc: f64 = 0.0;
            for (0..in_dim) |k| {
                acc += @as(f64, math.f16BitsToF32(pr[k])) * @as(f64, math.f16BitsToF32(w_inner[k * out_dim + o]));
            }
            out_f32[r * out_dim + o] = @floatCast(acc);
        }
    }
}

/// Prepares bf16 rows `[rows, in_dim]` with `suh` `[in_dim]` f16 + H128 into linear f16 `[rows, in_dim]`.
fn cpuPrepareBf16Rows(x_bf16: []const u16, suh_f16: []const u16, rows: usize, in_dim: usize, out_f16: []u16) void {
    var blk: [math.had_dim]f32 = undefined;
    for (0..rows) |r| {
        const xr = x_bf16[r * in_dim ..][0..in_dim];
        const yr = out_f16[r * in_dim ..][0..in_dim];
        var b: usize = 0;
        while (b < in_dim) : (b += math.had_dim) {
            for (0..math.had_dim) |i| {
                blk[i] = math.bf16BitsToF32(xr[b + i]) * math.f16BitsToF32(suh_f16[b + i]);
            }
            math.hadamard128(&blk);
            for (0..math.had_dim) |i| yr[b + i] = math.f32ToF16Bits(blk[i]);
        }
    }
}

/// Applies output H128 + `svh` f16 scaling on f32 rows `[rows, out_dim]`, optionally followed by tail RoPE.
fn cpuFinishH128(
    raw_f32: []const f32,
    svh_f16: []const u16,
    rows: usize,
    out_dim: usize,
    rope: ?struct { hd: usize, rd: usize, freqs: []const f32, pos: []const i32 },
    out_f32: []f32,
) void {
    var blk: [math.had_dim]f32 = undefined;
    for (0..rows) |r| {
        const src = raw_f32[r * out_dim ..][0..out_dim];
        const dst = out_f32[r * out_dim ..][0..out_dim];
        var b: usize = 0;
        while (b < out_dim) : (b += math.had_dim) {
            @memcpy(&blk, src[b..][0..math.had_dim]);
            math.hadamard128(&blk);
            for (0..math.had_dim) |i| {
                dst[b + i] = math.roundBf16(blk[i] * math.f16BitsToF32(svh_f16[b + i]));
            }
        }
        if (rope) |rp| {
            const head = rp.hd - rp.rd;
            const pf: f64 = @floatFromInt(rp.pos[r]);
            var h_off: usize = 0;
            while (h_off < out_dim) : (h_off += rp.hd) {
                var p: usize = 0;
                while (p < rp.rd / 2) : (p += 1) {
                    const theta = pf * @as(f64, rp.freqs[p]);
                    const cs: f64 = @cos(theta);
                    const sn: f64 = @sin(theta);
                    const x1: f64 = dst[h_off + head + 2 * p];
                    const x2: f64 = dst[h_off + head + 2 * p + 1];
                    dst[h_off + head + 2 * p] = math.roundBf16(@floatCast(x1 * cs - x2 * sn));
                    dst[h_off + head + 2 * p + 1] = math.roundBf16(@floatCast(x1 * sn + x2 * cs));
                }
            }
        }
    }
}

fn fillRandomTrellis(rng: *math.Rng, buf: []u16) void {
    for (buf) |*w| w.* = rng.nextU16();
}

// ── Test 1: Shared ops elementwise vec4 + scalar broadcast ──

fn testOpsBinSameVec4F32(ctx: *Context) !void {
    const a = ctx.alloc();
    var rng = math.Rng.init(0x54A0_0001);

    // 1. Add over unaligned tail N=17 and aligned vec4 N=64.
    const pipe_add = try ctx.pipelineOp(
        "sushi_ops_bin_same_v_f32",
        &.{
            .{ .index = spec.fc_bool_base + 0, .value = false },
            .{ .index = spec.fc_bool_base + 1, .value = false },
        },
        &.{.{ .index = spec.fc_op, .value = @backingInt(spec.BinSameOp.add) }},
    );
    defer pipe_add.release();

    for ([_]usize{ 17, 64 }) |n| {
        const x = try a.alloc(f32, n);
        const y = try a.alloc(f32, n);
        const ref = try a.alloc(f32, n);
        for (x, y, ref) |*xv, *yv, *rv| {
            xv.* = rng.nextF32(4.0);
            yv.* = rng.nextF32(4.0);
            rv.* = xv.* + yv.*;
        }
        const bx = try ctx.allocInputSlice(f32, x);
        defer bx.release();
        const by = try ctx.allocInputSlice(f32, y);
        defer by.release();
        const bout = try ctx.allocOutput(n * @sizeOf(f32));
        defer bout.release();

        const pass = ctx.dev.begin();
        pass.pipeline(pipe_add);
        Context.bindBuffer(pass, bx, 0);
        Context.bindBuffer(pass, by, 1);
        Context.bindBuffer(pass, bout, 2);
        pass.constant(@as(u32, @intCast(n)), 3);
        pass.dispatch(.{ .x = (n + 3) / 4, .y = 1, .z = 1 }, .{ .x = 32, .y = 1, .z = 1 });
        _ = try ctx.commitAndVerify(pass, &.{ bx, by, bout });
        try ctx.expectStats(math.compareF32(bout.payloadConstAs(f32), ref, 1e-6, 0.0), "ops_bin_same_v_f32 add");
    }

    // 2. Multiply with scalar broadcast on in1 (`FC_B1 = true`).
    const pipe_mul_s = try ctx.pipelineOp(
        "sushi_ops_bin_same_v_f32",
        &.{
            .{ .index = spec.fc_bool_base + 0, .value = false },
            .{ .index = spec.fc_bool_base + 1, .value = true },
        },
        &.{.{ .index = spec.fc_op, .value = @backingInt(spec.BinSameOp.multiply) }},
    );
    defer pipe_mul_s.release();

    const n: usize = 64;
    const x = try a.alloc(f32, n);
    const ref = try a.alloc(f32, n);
    const factor: f32 = -2.375;
    for (x, ref) |*xv, *rv| {
        xv.* = rng.nextF32(3.0);
        rv.* = xv.* * factor;
    }
    const bx = try ctx.allocInputSlice(f32, x);
    defer bx.release();
    const bout = try ctx.allocOutput(n * @sizeOf(f32));
    defer bout.release();

    const pass = ctx.dev.begin();
    pass.pipeline(pipe_mul_s);
    Context.bindBuffer(pass, bx, 0);
    pass.constant(factor, 1);
    Context.bindBuffer(pass, bout, 2);
    pass.constant(@as(u32, @intCast(n)), 3);
    pass.dispatch(.{ .x = n / 4, .y = 1, .z = 1 }, .{ .x = 16, .y = 1, .z = 1 });
    _ = try ctx.commitAndVerify(pass, &.{ bx, bout });
    try ctx.expectStats(math.compareF32(bout.payloadConstAs(f32), ref, 1e-6, 0.0), "ops_bin_same_v_f32 mul scalar");
}

// ── Test 2: Shared ops copy_into aligned vec4 fast path + strided copy ──

fn testOpsCopyIntoVec4Bf16(ctx: *Context) !void {
    const a = ctx.alloc();
    var rng = math.Rng.init(0x54A0_0002);

    const pipe = try ctx.pipelineOp(
        "sushi_ops_copy_into_bf16",
        &.{},
        &.{.{ .index = spec.fc_op, .value = @backingInt(spec.Dtype.bfloat16) }},
    );
    defer pipe.release();

    // Vec4 fast path (`grid.x * 4 == shape[ndim-1]`): copy [16, 32] into [16, 40] at col offset 4 (8-byte aligned!).
    const rows: usize = 16;
    const cols: usize = 32;
    const dst_stride: usize = 40;
    const src = try a.alloc(u16, rows * cols);
    for (src) |*v| v.* = rng.nextBf16(2.0);
    const bsrc = try ctx.allocInputSlice(u16, src);
    defer bsrc.release();
    const bdst = try ctx.allocOutput(rows * dst_stride * @sizeOf(u16));
    defer bdst.release();
    @memset(bdst.payloadAs(u16), 0x3C00); // sentinel payload outside copied slice

    const s0 = [_]i64{ @intCast(cols), 1 };
    const so = [_]i64{ @intCast(dst_stride), 1 };
    const shape = [_]i32{ @intCast(rows), @intCast(cols) };
    const ndim: i32 = 2;

    const pass = ctx.dev.begin();
    pass.pipeline(pipe);
    Context.bindBuffer(pass, bsrc, 0);
    pass.bytes(std.mem.sliceAsBytes(&s0), 1);
    pass.buffer(bdst.buf, bdst.offset() + 4 * @sizeOf(u16), 2);
    pass.bytes(std.mem.sliceAsBytes(&so), 3);
    pass.bytes(std.mem.sliceAsBytes(&shape), 4);
    pass.constant(ndim, 5);
    pass.dispatch(.{ .x = cols / 4, .y = rows, .z = 1 }, .{ .x = 8, .y = 4, .z = 1 });
    _ = try ctx.commitAndVerify(pass, &.{ bsrc, bdst });

    const got = bdst.payloadConstAs(u16);
    for (0..rows) |r| {
        for (0..dst_stride) |c| {
            const want: u16 = if (c >= 4 and c < 4 + cols) src[r * cols + (c - 4)] else 0x3C00;
            if (got[r * dst_stride + c] != want) {
                ctx.setFail("copy_into_bf16 vec4 mismatch at ({d},{d}) got=0x{X:0>4} want=0x{X:0>4}", .{ r, c, got[r * dst_stride + c], want });
                return error.NumericMismatch;
            }
        }
    }
}

// ── Test 3: EXL3 token_pair_prepare (sorted order + expert cache transitions + sentinel skip) ──

fn testExl3TokenPairPrepare(ctx: *Context) !void {
    const a = ctx.alloc();
    const L: usize = 3;
    const TOPK: usize = 2;
    const nslots: usize = L * TOPK;
    const E: usize = 4;
    const IDIM: usize = 256;

    var rng = math.Rng.init(0x54A0_0003);
    const x_bf = try a.alloc(u16, L * IDIM);
    const suhg = try a.alloc(u16, E * IDIM);
    const suhu = try a.alloc(u16, E * IDIM);
    for (x_bf) |*v| v.* = rng.nextBf16(1.0);
    for (suhg) |*v| v.* = rng.nextF16(1.0);
    for (suhu) |*v| v.* = rng.nextF16(1.0);

    // Repeated eid (0, 0) tests prev_eid cache reuse; eid=99 (>= E) tests sentinel skip without OOB.
    const slots = [_]u32{ 0, 0, 2, 1, 3, 99 };
    const order = [_]u32{ 0, 4, 2, 1, 5, 3 };

    const res = try ctx.resolveCatalog(
        "sushi_trellis_token_pair_prepare",
        &.{
            .{ .name = "x", .dtype = .bfloat16 },
            .{ .name = "suhg", .dtype = .float16 },
            .{ .name = "suhu", .dtype = .float16 },
            .{ .name = "slots", .dtype = .uint32 },
            .{ .name = "order", .dtype = .uint32 },
        },
        &.{ .float16, .float16 },
        &.{
            .{ .name = "IDIM", .value = .{ .int = @intCast(IDIM) } },
            .{ .name = "TOPK", .value = .{ .int = @intCast(TOPK) } },
        },
    );
    const pipe = try ctx.pipelineFromResolved(&res);
    defer pipe.release();

    const bx = try ctx.allocInputSlice(u16, x_bf);
    defer bx.release();
    const bsg = try ctx.allocInputSlice(u16, suhg);
    defer bsg.release();
    const bsu = try ctx.allocInputSlice(u16, suhu);
    defer bsu.release();
    const bslots = try ctx.allocInputSlice(u32, &slots);
    defer bslots.release();
    const border = try ctx.allocInputSlice(u32, &order);
    defer border.release();
    const byg = try ctx.allocOutput(nslots * IDIM * @sizeOf(u16));
    defer byg.release();
    const byu = try ctx.allocOutput(nslots * IDIM * @sizeOf(u16));
    defer byu.release();

    const suhg_shape = [_]i32{ @intCast(E), @intCast(IDIM) };
    const slots_shape = [_]i32{@intCast(nslots)};

    const pass = ctx.dev.begin();
    pass.pipeline(pipe);
    Context.bindBuffer(pass, bx, 0);
    Context.bindBuffer(pass, bsg, 1);
    pass.bytes(std.mem.sliceAsBytes(&suhg_shape), 2);
    Context.bindBuffer(pass, bsu, 3);
    Context.bindBuffer(pass, bslots, 4);
    pass.bytes(std.mem.sliceAsBytes(&slots_shape), 5);
    Context.bindBuffer(pass, border, 6);
    Context.bindBuffer(pass, byg, 7);
    Context.bindBuffer(pass, byu, 8);
    pass.dispatchGroups(.{ .x = IDIM / 128, .y = (nslots + 31) / 32, .z = 1 }, .{ .x = 128, .y = 1, .z = 1 });
    _ = try ctx.commitAndVerify(pass, &.{ bx, bsg, bsu, bslots, border, byg, byu });

    const got_g = byg.payloadConstAs(u16);
    const got_u = byu.payloadConstAs(u16);
    const ref_g = try a.alloc(f32, IDIM);
    const ref_u = try a.alloc(f32, IDIM);
    const tmp_f16 = try a.alloc(u16, IDIM);
    for (0..nslots) |sl| {
        const eid = slots[sl];
        if (eid >= E) continue;
        const row = order[sl] / TOPK;
        cpuPrepareBf16Rows(x_bf[row * IDIM ..][0..IDIM], suhg[eid * IDIM ..][0..IDIM], 1, IDIM, tmp_f16);
        for (tmp_f16, ref_g) |v, *d| d.* = math.f16BitsToF32(v);
        try ctx.expectStats(math.compareF16Bits(got_g[sl * IDIM ..][0..IDIM], ref_g, 2e-3, 2e-3), "token_pair_prepare yg");

        cpuPrepareBf16Rows(x_bf[row * IDIM ..][0..IDIM], suhu[eid * IDIM ..][0..IDIM], 1, IDIM, tmp_f16);
        for (tmp_f16, ref_u) |v, *d| d.* = math.f16BitsToF32(v);
        try ctx.expectStats(math.compareF16Bits(got_u[sl * IDIM ..][0..IDIM], ref_u, 2e-3, 2e-3), "token_pair_prepare yu");
    }
}

// ── Test 4: EXL3 gated_fold_pair (lane-order half4 prepared loads + affine8 shared rider) ──

fn testExl3GatedFoldPair(ctx: *Context) !void {
    const a = ctx.alloc();
    const IDIM: usize = 128;
    const ODIM: usize = 128;
    const E: usize = 3;
    const rows: usize = 2;
    const TOPK: usize = 2;
    const nslots: usize = rows * TOPK;
    const NHW: usize = 64;
    const rate: trellis_fmt.Rate = .{ .n = NHW };
    const dec: trellis_fmt.Decode = .{ .codebook = .mcg, .window = .w16 };
    const IT = IDIM / 16;
    const OT = ODIM / 16;

    // Shared affine8 rider dimensions
    const S_K: usize = 128;
    const S_N: usize = 16;
    const S_GS: usize = 64;
    const S_GROUPS = S_K / S_GS;

    var rng = math.Rng.init(0x54A0_0004);
    const x_bf = try a.alloc(u16, rows * IDIM);
    const suhg = try a.alloc(u16, E * IDIM);
    const suhu = try a.alloc(u16, E * IDIM);
    const tg = try a.alloc(u16, E * IT * OT * NHW);
    const tu = try a.alloc(u16, E * IT * OT * NHW);
    for (x_bf) |*v| v.* = rng.nextBf16(0.5);
    for (suhg) |*v| v.* = rng.nextF16(0.8);
    for (suhu) |*v| v.* = rng.nextF16(0.8);
    fillRandomTrellis(&rng, tg);
    fillRandomTrellis(&rng, tu);
    const slots = [_]u32{ 0, 2, 1, 0 };

    const s_x = try a.alloc(u16, rows * S_K);
    const s_wg_u8 = try a.alloc(u8, S_N * S_K);
    const s_wu_u8 = try a.alloc(u8, S_N * S_K);
    const s_sg = try a.alloc(u16, S_N * S_GROUPS);
    const s_bg = try a.alloc(u16, S_N * S_GROUPS);
    const s_su = try a.alloc(u16, S_N * S_GROUPS);
    const s_bu = try a.alloc(u16, S_N * S_GROUPS);
    const s_sig = try a.alloc(u16, 65536);
    for (s_x) |*v| v.* = rng.nextBf16(0.5);
    for (s_wg_u8) |*v| v.* = @truncate(rng.nextU32());
    for (s_wu_u8) |*v| v.* = @truncate(rng.nextU32());
    for (s_sg) |*v| v.* = rng.nextBf16(0.01);
    for (s_bg) |*v| v.* = rng.nextBf16(0.2);
    for (s_su) |*v| v.* = rng.nextBf16(0.01);
    for (s_bu) |*v| v.* = rng.nextBf16(0.2);
    for (0..65536) |bits| {
        const fx = math.bf16BitsToF32(@intCast(bits));
        s_sig[bits] = math.f32ToBf16Bits(math.sigmoidF32(fx));
    }

    const fz_ax: i32 = @intCast((ODIM / 16) / 2); // OTPT=2 -> 4
    const fz_ay: i32 = @intCast(nslots); // 4
    const fz_na: i32 = fz_ax * fz_ay; // 16
    const fz_bx: i32 = @intCast(S_N / 8); // 2
    const fz_by: i32 = @intCast(rows); // 2
    const fz_nb: i32 = fz_bx * fz_by; // 4

    const res = try ctx.resolveCatalog(
        "sushi_gated_fold_pair_mcg_w16",
        &.{
            .{ .name = "x", .dtype = .bfloat16 },
            .{ .name = "suhg", .dtype = .float16 },
            .{ .name = "suhu", .dtype = .float16 },
            .{ .name = "tg", .dtype = .uint16 },
            .{ .name = "tu", .dtype = .uint16 },
            .{ .name = "slots", .dtype = .uint32 },
            .{ .name = "s_x", .dtype = .bfloat16 },
            .{ .name = "s_wg", .dtype = .uint32 },
            .{ .name = "s_sg", .dtype = .bfloat16 },
            .{ .name = "s_bg", .dtype = .bfloat16 },
            .{ .name = "s_wu", .dtype = .uint32 },
            .{ .name = "s_su", .dtype = .bfloat16 },
            .{ .name = "s_bu", .dtype = .bfloat16 },
            .{ .name = "s_sigmoid", .dtype = .bfloat16 },
        },
        &.{ .float32, .float32, .bfloat16 },
        &.{
            .{ .name = "OTPT", .value = .{ .int = 2 } },
            .{ .name = "IDIM", .value = .{ .int = @intCast(IDIM) } },
            .{ .name = "ODIM", .value = .{ .int = @intCast(ODIM) } },
            .{ .name = "NSPLIT", .value = .{ .int = 1 } },
            .{ .name = "NHW", .value = .{ .int = @intCast(NHW) } },
            .{ .name = "TOPK", .value = .{ .int = @intCast(TOPK) } },
            .{ .name = "FUNNEL", .value = .{ .int = 1 } },
            .{ .name = "S_K", .value = .{ .int = @intCast(S_K) } },
            .{ .name = "S_N", .value = .{ .int = @intCast(S_N) } },
            .{ .name = "S_GS", .value = .{ .int = @intCast(S_GS) } },
            .{ .name = "S_FAST", .value = .{ .int = 0 } },
            .{ .name = "S_LGS", .value = .{ .int = @intCast(S_GS) } },
            .{ .name = "FZ_AX", .value = .{ .int = fz_ax } },
            .{ .name = "FZ_AY", .value = .{ .int = fz_ay } },
            .{ .name = "FZ_BX", .value = .{ .int = fz_bx } },
            .{ .name = "FZ_BY", .value = .{ .int = fz_by } },
            .{ .name = "FZ_NA", .value = .{ .int = fz_na } },
            .{ .name = "FZ_NB", .value = .{ .int = fz_nb } },
            .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
        },
    );
    const pipe = try ctx.pipelineFromResolved(&res);
    defer pipe.release();

    const bx = try ctx.allocInputSlice(u16, x_bf);
    defer bx.release();
    const bsg = try ctx.allocInputSlice(u16, suhg);
    defer bsg.release();
    const bsu = try ctx.allocInputSlice(u16, suhu);
    defer bsu.release();
    const btg = try ctx.allocInputSlice(u16, tg);
    defer btg.release();
    const btu = try ctx.allocInputSlice(u16, tu);
    defer btu.release();
    const bslots = try ctx.allocInputSlice(u32, &slots);
    defer bslots.release();
    const bsx = try ctx.allocInputSlice(u16, s_x);
    defer bsx.release();
    const bswg = try ctx.allocInputSlice(u8, s_wg_u8);
    defer bswg.release();
    const bssg = try ctx.allocInputSlice(u16, s_sg);
    defer bssg.release();
    const bsbg = try ctx.allocInputSlice(u16, s_bg);
    defer bsbg.release();
    const bswu = try ctx.allocInputSlice(u8, s_wu_u8);
    defer bswu.release();
    const bssu = try ctx.allocInputSlice(u16, s_su);
    defer bssu.release();
    const bsbu = try ctx.allocInputSlice(u16, s_bu);
    defer bsbu.release();
    const bsig = try ctx.allocInputSlice(u16, s_sig);
    defer bsig.release();

    const byg = try ctx.allocOutput(nslots * ODIM * @sizeOf(f32));
    defer byg.release();
    const byu = try ctx.allocOutput(nslots * ODIM * @sizeOf(f32));
    defer byu.release();
    const bsy = try ctx.allocOutput(rows * S_N * @sizeOf(u16));
    defer bsy.release();

    const pass = ctx.dev.begin();
    pass.pipeline(pipe);
    Context.bindBuffer(pass, bx, 0);
    Context.bindBuffer(pass, bsg, 1);
    Context.bindBuffer(pass, bsu, 2);
    Context.bindBuffer(pass, btg, 3);
    Context.bindBuffer(pass, btu, 4);
    Context.bindBuffer(pass, bslots, 5);
    Context.bindBuffer(pass, bsx, 6);
    Context.bindBuffer(pass, bswg, 7);
    Context.bindBuffer(pass, bssg, 8);
    Context.bindBuffer(pass, bsbg, 9);
    Context.bindBuffer(pass, bswu, 10);
    Context.bindBuffer(pass, bssu, 11);
    Context.bindBuffer(pass, bsbu, 12);
    Context.bindBuffer(pass, bsig, 13);
    Context.bindBuffer(pass, byg, 14);
    Context.bindBuffer(pass, byu, 15);
    Context.bindBuffer(pass, bsy, 16);
    pass.dispatchGroups(.{ .x = @intCast(fz_na + fz_nb), .y = 1, .z = 1 }, .{ .x = 128, .y = 1, .z = 1 });
    _ = try ctx.commitAndVerify(pass, &.{ bx, bsg, bsu, btg, btu, bslots, bsx, bswg, bssg, bsbg, bswu, bssu, bsbu, bsig, byg, byu, bsy });

    // Verify Part A (routed EXL3 gate & up)
    const ref_g = try a.alloc(f32, nslots * ODIM);
    const ref_u = try a.alloc(f32, nslots * ODIM);
    const prep_one = try a.alloc(u16, IDIM);
    for (0..nslots) |sl| {
        const eid = slots[sl];
        const row = sl / TOPK;
        const e_stride = IT * OT * NHW;
        cpuPrepareBf16Rows(x_bf[row * IDIM ..][0..IDIM], suhg[eid * IDIM ..][0..IDIM], 1, IDIM, prep_one);
        try cpuTrellisInnerMatmul(a, prep_one, tg[eid * e_stride ..][0..e_stride], 1, IDIM, ODIM, rate, dec, ref_g[sl * ODIM ..][0..ODIM]);
        cpuPrepareBf16Rows(x_bf[row * IDIM ..][0..IDIM], suhu[eid * IDIM ..][0..IDIM], 1, IDIM, prep_one);
        try cpuTrellisInnerMatmul(a, prep_one, tu[eid * e_stride ..][0..e_stride], 1, IDIM, ODIM, rate, dec, ref_u[sl * ODIM ..][0..ODIM]);
    }
    try ctx.expectStats(math.compareF32(byg.payloadConstAs(f32), ref_g, 5e-3, 5e-3), "gated_fold_pair Part A yg");
    try ctx.expectStats(math.compareF32(byu.payloadConstAs(f32), ref_u, 5e-3, 5e-3), "gated_fold_pair Part A yu");

    // Verify Part B (affine8 shared gate/up + LUT SwiGLU)
    const ref_sy = try a.alloc(f32, rows * S_N);
    for (0..rows) |r| {
        const xr = s_x[r * S_K ..][0..S_K];
        for (0..S_N) |o| {
            var acc_g: f64 = 0.0;
            var acc_u: f64 = 0.0;
            for (0..S_GROUPS) |g_i| {
                const sc_g = math.bf16BitsToF32(s_sg[o * S_GROUPS + g_i]);
                const bi_g = math.bf16BitsToF32(s_bg[o * S_GROUPS + g_i]);
                const sc_u = math.bf16BitsToF32(s_su[o * S_GROUPS + g_i]);
                const bi_u = math.bf16BitsToF32(s_bu[o * S_GROUPS + g_i]);
                var sum_x: f64 = 0.0;
                var dot_g: f64 = 0.0;
                var dot_u: f64 = 0.0;
                for (0..S_GS) |j| {
                    const k = g_i * S_GS + j;
                    const xv: f64 = math.bf16BitsToF32(xr[k]);
                    sum_x += xv;
                    dot_g += xv * @as(f64, @floatFromInt(s_wg_u8[o * S_K + k]));
                    dot_u += xv * @as(f64, @floatFromInt(s_wu_u8[o * S_K + k]));
                }
                acc_g += @as(f64, sc_g) * dot_g + sum_x * @as(f64, bi_g);
                acc_u += @as(f64, sc_u) * dot_u + sum_x * @as(f64, bi_u);
            }
            const g_b = math.f32ToBf16Bits(@floatCast(acc_g));
            const g_f = math.bf16BitsToF32(g_b);
            const u_f = math.roundBf16(@floatCast(acc_u));
            const act = math.roundBf16(g_f * math.bf16BitsToF32(s_sig[g_b]));
            ref_sy[r * S_N + o] = math.roundBf16(act * u_f);
        }
    }
    try ctx.expectStats(math.compareBf16Bits(bsy.payloadConstAs(u16), ref_sy, 2e-2, 2e-2), "gated_fold_pair Part B s_y");
}

// Six hits split into four and two. The other experts cover a triple, a pair and a singleton.
const snax_slots = [_]u32{ 0, 1, 0, 2, 0, 1, 0, 2, 0, 1, 0, 3 };

fn testExl3FzPairG2Snax(ctx: *Context) !void {
    const a = ctx.alloc();
    const IDIM: usize = 256;
    const ODIM: usize = 128;
    const E: usize = 4;
    const TOPK: usize = 2;
    const slots = snax_slots;
    const nslots = slots.len;
    const S_ROWS: usize = slots.len / 2;
    const rate_a: trellis_fmt.Rate = .{ .n = 32 };
    const rate_b: trellis_fmt.Rate = .{ .n = 64 };
    const dec: trellis_fmt.Decode = .{ .codebook = .pair1, .window = .w16 };
    const IT = IDIM / 16;
    const OT = ODIM / 16;

    var rng = math.Rng.init(0x54A0_0005);

    // Build linear prepared inputs for Part A `[nslots, 2, IDIM]` and pack into lane order for GPU `prep`.
    const prep_lin = try a.alloc(u16, nslots * 2 * IDIM);
    const prep_lane = try a.alloc(u16, nslots * 2 * IDIM);
    for (prep_lin) |*v| v.* = rng.nextF16(0.5);
    for (0..nslots * 2) |row| {
        var b: usize = 0;
        while (b < IDIM) : (b += math.had_dim) {
            math.packBlockLaneOrder(prep_lin[row * IDIM + b ..][0..math.had_dim], prep_lane[row * IDIM + b ..][0..math.had_dim]);
        }
    }

    const e_hw = IT * OT * rate_a.n;
    const tg_pack = try a.alloc(u16, E * e_hw);
    const tu_pack = try a.alloc(u16, E * e_hw);
    fillRandomTrellis(&rng, tg_pack);
    fillRandomTrellis(&rng, tu_pack);

    const s_xg = try a.alloc(u16, S_ROWS * IDIM);
    const s_xu = try a.alloc(u16, S_ROWS * IDIM);
    for (s_xg) |*v| v.* = rng.nextF16(0.5);
    for (s_xu) |*v| v.* = rng.nextF16(0.5);
    const s_hw = IT * OT * rate_b.n;
    const s_tg = try a.alloc(u16, s_hw);
    const s_tu = try a.alloc(u16, s_hw);
    fillRandomTrellis(&rng, s_tg);
    fillRandomTrellis(&rng, s_tu);

    var meta: [E * 8]u32 = undefined;
    for (0..E) |e| {
        const w_off: u32 = @intCast(e * IT * OT * (rate_a.n / 2));
        meta[e * 8 + 0] = rate_a.n;
        meta[e * 8 + 1] = rate_a.n;
        meta[e * 8 + 2] = rate_a.n;
        meta[e * 8 + 3] = 0;
        meta[e * 8 + 4] = w_off;
        meta[e * 8 + 5] = w_off;
        meta[e * 8 + 6] = w_off;
        meta[e * 8 + 7] = @intCast(e);
    }

    // CPU reference (same for both pack and pair_major tile orders).
    const ref_yg = try a.alloc(f32, nslots * ODIM);
    const ref_yu = try a.alloc(f32, nslots * ODIM);
    for (0..nslots) |sl| {
        const eid = slots[sl];
        try cpuTrellisInnerMatmul(a, prep_lin[(sl * 2 + 0) * IDIM ..][0..IDIM], tg_pack[eid * e_hw ..][0..e_hw], 1, IDIM, ODIM, rate_a, dec, ref_yg[sl * ODIM ..][0..ODIM]);
        try cpuTrellisInnerMatmul(a, prep_lin[(sl * 2 + 1) * IDIM ..][0..IDIM], tu_pack[eid * e_hw ..][0..e_hw], 1, IDIM, ODIM, rate_a, dec, ref_yu[sl * ODIM ..][0..ODIM]);
    }
    const ref_syg = try a.alloc(f32, S_ROWS * ODIM);
    const ref_syu = try a.alloc(f32, S_ROWS * ODIM);
    try cpuTrellisInnerMatmul(a, s_xg, s_tg, S_ROWS, IDIM, ODIM, rate_b, dec, ref_syg);
    try cpuTrellisInnerMatmul(a, s_xu, s_tu, S_ROWS, IDIM, ODIM, rate_b, dec, ref_syu);

    const bprep = try ctx.allocInputSlice(u16, prep_lane);
    defer bprep.release();
    const bslots = try ctx.allocInputSlice(u32, &slots);
    defer bslots.release();
    const bmeta = try ctx.allocInputSlice(u32, &meta);
    defer bmeta.release();
    const bsxg = try ctx.allocInputSlice(u16, s_xg);
    defer bsxg.release();
    const bsxu = try ctx.allocInputSlice(u16, s_xu);
    defer bsxu.release();
    const bstg = try ctx.allocInputSlice(u16, s_tg);
    defer bstg.release();
    const bstu = try ctx.allocInputSlice(u16, s_tu);
    defer bstu.release();

    const fz_ax: i32 = @intCast((ODIM / 16) / 2); // OTPT=2 -> 4
    const fz_ay: i32 = @intCast(nslots);
    const fz_na: i32 = fz_ax * fz_ay * 2;
    const fz_bx: i32 = @intCast(ODIM / 128); // 1
    const fz_by: i32 = 1;
    const fz_nb: i32 = fz_bx * fz_by * 2; // 2*S_NSPLIT = 2 -> 2

    const tg_pm = try a.alloc(u16, E * e_hw);
    const tu_pm = try a.alloc(u16, E * e_hw);
    for (0..E) |e| {
        packToPairMajor(tg_pack[e * e_hw ..][0..e_hw], tg_pm[e * e_hw ..][0..e_hw], IT, OT, rate_a.n);
        packToPairMajor(tu_pack[e * e_hw ..][0..e_hw], tu_pm[e * e_hw ..][0..e_hw], IT, OT, rate_a.n);
    }

    for ([_]i32{ 2, 2, 4 }, [_]bool{ false, true, true }) |group, tile_major| {
        const kname = if (group == 4)
            "sushi_trellis_fz_pair_pair1_w16_spair1_w16_n64_32x32_g4_snax_tm"
        else if (tile_major)
            "sushi_trellis_fz_pair_pair1_w16_spair1_w16_n64_32x32_g2_snax_tm"
        else
            "sushi_trellis_fz_pair_pair1_w16_spair1_w16_n64_32x32_g2_snax";
        const res = try ctx.resolveCatalog(
            kname,
            &.{
                .{ .name = "prep", .dtype = .float16 },
                .{ .name = "tg", .dtype = .uint16 },
                .{ .name = "tu", .dtype = .uint16 },
                .{ .name = "slots", .dtype = .uint32 },
                .{ .name = "meta", .dtype = .uint32 },
                .{ .name = "s_xg", .dtype = .float16 },
                .{ .name = "s_xu", .dtype = .float16 },
                .{ .name = "s_tg", .dtype = .uint16 },
                .{ .name = "s_tu", .dtype = .uint16 },
            },
            &.{ .float32, .float32, .float32, .float32 },
            &.{
                .{ .name = "GROUP", .value = .{ .int = group } },
                .{ .name = "OTPT", .value = .{ .int = 2 } },
                .{ .name = "NSPLIT", .value = .{ .int = 1 } },
                .{ .name = "TOPK", .value = .{ .int = @intCast(TOPK) } },
                .{ .name = "IDIM", .value = .{ .int = @intCast(IDIM) } },
                .{ .name = "ODIM", .value = .{ .int = @intCast(ODIM) } },
                .{ .name = "FUNNEL", .value = .{ .int = 1 } },
                .{ .name = "NSLOTS", .value = .{ .int = @intCast(nslots) } },
                .{ .name = "S_IDIM", .value = .{ .int = @intCast(IDIM) } },
                .{ .name = "S_ODIM", .value = .{ .int = @intCast(ODIM) } },
                .{ .name = "S_ROWS", .value = .{ .int = @intCast(S_ROWS) } },
                .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
                .{ .name = "S_TGRP", .value = .{ .int = 4 } },
                .{ .name = "S_KPH", .value = .{ .int = 1 } },
                .{ .name = "S_NSPLIT", .value = .{ .int = 1 } },
                .{ .name = "S_CHUNK", .value = .{ .int = @intCast(IDIM) } },
                .{ .name = "S_FOLD", .value = .{ .int = 0 } },
                .{ .name = "S_NHW", .value = .{ .int = @intCast(rate_b.n) } },
                .{ .name = "S_SB1", .value = .{ .int = @intCast(ODIM) } },
                .{ .name = "S_SB2", .value = .{ .int = @intCast(ODIM) } },
                .{ .name = "S_SB3", .value = .{ .int = @intCast(ODIM) } },
                .{ .name = "S_UNR", .value = .{ .int = 2 } },
                .{ .name = "S_R32", .value = .{ .int = 1 } },
                .{ .name = "S_SW", .value = .{ .int = 1 } },
                .{ .name = "FZ_AX", .value = .{ .int = fz_ax } },
                .{ .name = "FZ_AY", .value = .{ .int = fz_ay } },
                .{ .name = "FZ_BX", .value = .{ .int = fz_bx } },
                .{ .name = "FZ_BY", .value = .{ .int = fz_by } },
                .{ .name = "FZ_NA", .value = .{ .int = fz_na } },
                .{ .name = "FZ_NB", .value = .{ .int = fz_nb } },
                .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
            },
        );
        const pipe = try ctx.pipelineFromResolved(&res);
        defer pipe.release();

        const btg = try ctx.allocInputSlice(u16, if (tile_major) tg_pm else tg_pack);
        defer btg.release();
        const btu = try ctx.allocInputSlice(u16, if (tile_major) tu_pm else tu_pack);
        defer btu.release();
        const byg = try ctx.allocOutput(nslots * ODIM * @sizeOf(f32));
        defer byg.release();
        const byu = try ctx.allocOutput(nslots * ODIM * @sizeOf(f32));
        defer byu.release();
        const bsyg = try ctx.allocOutput(S_ROWS * ODIM * @sizeOf(f32));
        defer bsyg.release();
        const bsyu = try ctx.allocOutput(S_ROWS * ODIM * @sizeOf(f32));
        defer bsyu.release();

        const pass = ctx.dev.begin();
        pass.pipeline(pipe);
        Context.bindBuffer(pass, bprep, 0);
        Context.bindBuffer(pass, btg, 1);
        Context.bindBuffer(pass, btu, 2);
        Context.bindBuffer(pass, bslots, 3);
        Context.bindBuffer(pass, bmeta, 4);
        Context.bindBuffer(pass, bsxg, 5);
        Context.bindBuffer(pass, bsxu, 6);
        Context.bindBuffer(pass, bstg, 7);
        Context.bindBuffer(pass, bstu, 8);
        Context.bindBuffer(pass, byg, 9);
        Context.bindBuffer(pass, byu, 10);
        Context.bindBuffer(pass, bsyg, 11);
        Context.bindBuffer(pass, bsyu, 12);
        pass.dispatchGroups(.{ .x = @intCast(fz_na + fz_nb), .y = 1, .z = 1 }, .{ .x = 128, .y = 1, .z = 1 });
        _ = try ctx.commitAndVerify(pass, &.{ bprep, btg, btu, bslots, bmeta, bsxg, bsxu, bstg, bstu, byg, byu, bsyg, bsyu });

        try ctx.expectStats(math.compareF32(byg.payloadConstAs(f32), ref_yg, 2e-3, 1e-3), "fz_pair_snax Part A yg");
        try ctx.expectStats(math.compareF32(byu.payloadConstAs(f32), ref_yu, 2e-3, 1e-3), "fz_pair_snax Part A yu");
        try ctx.expectStats(math.compareF32(bsyg.payloadConstAs(f32), ref_syg, 2e-3, 1e-3), "fz_pair_snax Part B s_yg");
        try ctx.expectStats(math.compareF32(bsyu.payloadConstAs(f32), ref_syu, 2e-3, 1e-3), "fz_pair_snax Part B s_yu");
    }
}

fn testExl3FzDownG2Snax(ctx: *Context) !void {
    const a = ctx.alloc();
    const IDIM: usize = 256;
    const ODIM: usize = 128;
    const E: usize = 4;
    const slots = snax_slots;
    const nslots = slots.len;
    const S_ROWS: usize = slots.len / 2;
    // Rate n=46 (PAIR1 w16, W=23, full=true) exercises the packed_uint2 + simd_shuffle_rotate_up branch in `trellis_p2_finish_fc`.
    const rate_a: trellis_fmt.Rate = .{ .n = 46 };
    const rate_b: trellis_fmt.Rate = .{ .n = 64 };
    const dec: trellis_fmt.Decode = .{ .codebook = .pair1, .window = .w16 };
    const IT = IDIM / 16;
    const OT = ODIM / 16;

    var rng = math.Rng.init(0x54A0_0006);

    const mid_lin = try a.alloc(u16, nslots * IDIM);
    const mid_lane = try a.alloc(u16, nslots * IDIM);
    for (mid_lin) |*v| v.* = rng.nextF16(0.5);
    for (0..nslots) |row| {
        var b: usize = 0;
        while (b < IDIM) : (b += math.had_dim) {
            math.packBlockLaneOrder(mid_lin[row * IDIM + b ..][0..math.had_dim], mid_lane[row * IDIM + b ..][0..math.had_dim]);
        }
    }

    const e_hw = IT * OT * rate_a.n;
    const td_pack = try a.alloc(u16, E * e_hw);
    fillRandomTrellis(&rng, td_pack);
    const td_pm = try a.alloc(u16, E * e_hw);
    for (0..E) |e| packToPairMajor(td_pack[e * e_hw ..][0..e_hw], td_pm[e * e_hw ..][0..e_hw], IT, OT, rate_a.n);

    const s_x = try a.alloc(u16, S_ROWS * IDIM);
    const s_svh = try a.alloc(u16, ODIM);
    for (s_x) |*v| v.* = rng.nextF16(0.5);
    for (s_svh) |*v| v.* = math.f32ToF16Bits(1.0);
    const s_hw = IT * OT * rate_b.n;
    const s_td = try a.alloc(u16, s_hw);
    fillRandomTrellis(&rng, s_td);

    var meta: [E * 8]u32 = undefined;
    for (0..E) |e| {
        const w_off: u32 = @intCast(e * IT * OT * (rate_a.n / 2));
        meta[e * 8 + 0] = rate_a.n;
        meta[e * 8 + 1] = rate_a.n;
        meta[e * 8 + 2] = rate_a.n;
        meta[e * 8 + 3] = 0;
        meta[e * 8 + 4] = w_off;
        meta[e * 8 + 5] = w_off;
        meta[e * 8 + 6] = w_off;
        meta[e * 8 + 7] = @intCast(e);
    }

    const ref_y = try a.alloc(f32, nslots * ODIM);
    for (0..nslots) |sl| {
        const eid = slots[sl];
        try cpuTrellisInnerMatmul(a, mid_lin[sl * IDIM ..][0..IDIM], td_pack[eid * e_hw ..][0..e_hw], 1, IDIM, ODIM, rate_a, dec, ref_y[sl * ODIM ..][0..ODIM]);
    }
    const ref_sy = try a.alloc(f32, S_ROWS * ODIM);
    try cpuTrellisInnerMatmul(a, s_x, s_td, S_ROWS, IDIM, ODIM, rate_b, dec, ref_sy);

    const bmid = try ctx.allocInputSlice(u16, mid_lane);
    defer bmid.release();
    const bslots = try ctx.allocInputSlice(u32, &slots);
    defer bslots.release();
    const bmeta = try ctx.allocInputSlice(u32, &meta);
    defer bmeta.release();
    const bsx = try ctx.allocInputSlice(u16, s_x);
    defer bsx.release();
    const bstd = try ctx.allocInputSlice(u16, s_td);
    defer bstd.release();
    const bssvh = try ctx.allocInputSlice(u16, s_svh);
    defer bssvh.release();

    const fz_ax: i32 = @intCast((ODIM / 16) / 2); // OTPT=2 -> 4
    const fz_ay: i32 = @intCast(nslots);
    const fz_na: i32 = fz_ax * fz_ay;
    const fz_bx: i32 = @intCast(ODIM / 128); // 1
    const fz_by: i32 = 1;
    const fz_nb: i32 = fz_bx * fz_by; // 1

    for ([_]i32{ 2, 2, 4 }, [_]bool{ false, true, true }) |group, tile_major| {
        const kname = if (group == 4)
            "sushi_trellis_fz_down_pair1_w16_spair1_w16_n64_46x0_g4_snax_tm"
        else if (tile_major)
            "sushi_trellis_fz_down_pair1_w16_spair1_w16_n64_46x0_g2_snax_tm"
        else
            "sushi_trellis_fz_down_pair1_w16_spair1_w16_n64_46x0_g2_snax";
        const res = try ctx.resolveCatalog(
            kname,
            &.{
                .{ .name = "middle", .dtype = .float16 },
                .{ .name = "trellis", .dtype = .uint16 },
                .{ .name = "slots", .dtype = .uint32 },
                .{ .name = "meta", .dtype = .uint32 },
                .{ .name = "s_x", .dtype = .float16 },
                .{ .name = "s_trellis", .dtype = .uint16 },
                .{ .name = "s_svh", .dtype = .float16 },
            },
            &.{ .float16, .float32 },
            &.{
                .{ .name = "GROUP", .value = .{ .int = group } },
                .{ .name = "OTPT", .value = .{ .int = 2 } },
                .{ .name = "NSPLIT", .value = .{ .int = 1 } },
                .{ .name = "IDIM", .value = .{ .int = @intCast(IDIM) } },
                .{ .name = "ODIM", .value = .{ .int = @intCast(ODIM) } },
                .{ .name = "FUNNEL", .value = .{ .int = 1 } },
                .{ .name = "NSLOTS", .value = .{ .int = @intCast(nslots) } },
                .{ .name = "S_IDIM", .value = .{ .int = @intCast(IDIM) } },
                .{ .name = "S_ODIM", .value = .{ .int = @intCast(ODIM) } },
                .{ .name = "S_ROWS", .value = .{ .int = @intCast(S_ROWS) } },
                .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
                .{ .name = "S_TGRP", .value = .{ .int = 4 } },
                .{ .name = "S_KPH", .value = .{ .int = 1 } },
                .{ .name = "S_NSPLIT", .value = .{ .int = 1 } },
                .{ .name = "S_CHUNK", .value = .{ .int = @intCast(IDIM) } },
                .{ .name = "S_FOLD", .value = .{ .int = 0 } },
                .{ .name = "S_NHW", .value = .{ .int = @intCast(rate_b.n) } },
                .{ .name = "S_SB1", .value = .{ .int = @intCast(ODIM) } },
                .{ .name = "S_SB2", .value = .{ .int = @intCast(ODIM) } },
                .{ .name = "S_SB3", .value = .{ .int = @intCast(ODIM) } },
                .{ .name = "S_UNR", .value = .{ .int = 2 } },
                .{ .name = "S_R32", .value = .{ .int = 1 } },
                .{ .name = "S_SW", .value = .{ .int = 1 } },
                .{ .name = "FZ_AX", .value = .{ .int = fz_ax } },
                .{ .name = "FZ_AY", .value = .{ .int = fz_ay } },
                .{ .name = "FZ_BX", .value = .{ .int = fz_bx } },
                .{ .name = "FZ_BY", .value = .{ .int = fz_by } },
                .{ .name = "FZ_NA", .value = .{ .int = fz_na } },
                .{ .name = "FZ_NB", .value = .{ .int = fz_nb } },
                .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
            },
        );
        const pipe = try ctx.pipelineFromResolved(&res);
        defer pipe.release();

        const btd = try ctx.allocInputSlice(u16, if (tile_major) td_pm else td_pack);
        defer btd.release();
        const by = try ctx.allocOutput(nslots * ODIM * @sizeOf(u16));
        defer by.release();
        const bsy = try ctx.allocOutput(S_ROWS * ODIM * @sizeOf(f32));
        defer bsy.release();

        const pass = ctx.dev.begin();
        pass.pipeline(pipe);
        Context.bindBuffer(pass, bmid, 0);
        Context.bindBuffer(pass, btd, 1);
        Context.bindBuffer(pass, bslots, 2);
        Context.bindBuffer(pass, bmeta, 3);
        Context.bindBuffer(pass, bsx, 4);
        Context.bindBuffer(pass, bstd, 5);
        Context.bindBuffer(pass, bssvh, 6);
        Context.bindBuffer(pass, by, 7);
        Context.bindBuffer(pass, bsy, 8);
        pass.dispatchGroups(.{ .x = @intCast(fz_na + fz_nb), .y = 1, .z = 1 }, .{ .x = 128, .y = 1, .z = 1 });
        _ = try ctx.commitAndVerify(pass, &.{ bmid, btd, bslots, bmeta, bsx, bstd, bssvh, by, bsy });

        try ctx.expectStats(math.compareF16Bits(by.payloadConstAs(u16), ref_y, 8e-3, 4e-3), "fz_down_snax Part A y");
        try ctx.expectStats(math.compareF32(bsy.payloadConstAs(f32), ref_sy, 2e-3, 1e-3), "fz_down_snax Part B s_y");
    }
}

// ── Tests 7, 8, 9, 10: EXL3 Dense NAX rows (`16_1_2`, `16_2_2`, `rope_16_2_2`, `8_4_2`) ──

fn runRowsNaxCheck(ctx: *Context, kph: usize, row_list: []const usize, seed: u64, with_rope: bool) !void {
    const a = ctx.alloc();
    const IDIM: usize = 256; // 16 k-tiles -> divisible by UNR*KPH for KPH=1,2,4 (2,4,8)
    const ODIM: usize = 128; // 1 TG in X
    const NHW: usize = 48;
    const rate: trellis_fmt.Rate = .{ .n = NHW };
    const dec: trellis_fmt.Decode = .{ .codebook = .pair1, .window = .w16 };
    const max_L: usize = 16;
    const hd: usize = 128;
    const rd: usize = 64;

    var rng = math.Rng.init(seed);
    const x_bf = try a.alloc(u16, max_L * IDIM);
    const trellis = try a.alloc(u16, (IDIM / 16) * (ODIM / 16) * NHW);
    const suh = try a.alloc(u16, IDIM);
    const svh = try a.alloc(u16, ODIM);
    const freqs = try a.alloc(f32, rd / 2);
    const pos = try a.alloc(i32, max_L);

    for (x_bf) |*v| v.* = rng.nextBf16(0.5);
    fillRandomTrellis(&rng, trellis);
    for (suh) |*v| v.* = rng.nextF16(0.7);
    for (svh) |*v| v.* = rng.nextF16(0.7);
    for (freqs, 0..) |*f, i| {
        const exp_v = -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(rd));
        f.* = @floatCast(std.math.pow(f64, 10000.0, exp_v));
    }
    for (pos, 0..) |*p, i| p.* = @intCast(5 + i * 3);

    // Precompute CPU reference for all 16 rows (both raw partials and folded bf16 / folded+RoPE bf16).
    const prep_all = try a.alloc(u16, max_L * IDIM);
    cpuPrepareBf16Rows(x_bf, suh, max_L, IDIM, prep_all);
    const raw_all = try a.alloc(f32, max_L * ODIM);
    try cpuTrellisInnerMatmul(a, prep_all, trellis, max_L, IDIM, ODIM, rate, dec, raw_all);
    const folded_all = try a.alloc(f32, max_L * ODIM);
    cpuFinishH128(
        raw_all,
        svh,
        max_L,
        ODIM,
        if (with_rope) .{ .hd = hd, .rd = rd, .freqs = freqs, .pos = pos } else null,
        folded_all,
    );

    const bt = try ctx.allocInputSlice(u16, trellis);
    defer bt.release();
    const bsuh = try ctx.allocInputSlice(u16, suh);
    defer bsuh.release();
    const bsvh = try ctx.allocInputSlice(u16, svh);
    defer bsvh.release();
    const bfreqs = try ctx.allocInputSlice(f32, freqs);
    defer bfreqs.release();

    for (row_list) |L| {
        const bx = try ctx.allocInputSlice(u16, x_bf[0 .. L * IDIM]);
        defer bx.release();
        const bpos = try ctx.allocInputSlice(i32, pos[0..L]);
        defer bpos.release();

        // Test FOLD=1 (bf16 output) — and when !with_rope also test FOLD=0 (f32 partials) to check both epilogue branches!
        const folds: []const i32 = if (with_rope) &.{1} else &.{ 1, 0 };
        for (folds) |fold| {
            const out_dt: h.Dtype = if (fold != 0) .bfloat16 else .float32;
            const elem_bytes: usize = if (fold != 0) @sizeOf(u16) else @sizeOf(f32);
            const out_bytes: usize = L * ODIM * elem_bytes;
            const by = try ctx.allocOutput(out_bytes);
            defer by.release();

            const kname = if (with_rope) "sushi_trellis_rows_nax_rope_pair1" else "sushi_trellis_rows_nax_pair1";
            var res: h.Resolved = undefined;
            if (with_rope) {
                res = try ctx.resolveCatalog(
                    kname,
                    &.{
                        .{ .name = "x", .dtype = .bfloat16 },
                        .{ .name = "trellis", .dtype = .uint16 },
                        .{ .name = "suh", .dtype = .float16 },
                        .{ .name = "svh", .dtype = .float16 },
                        .{ .name = "freqs", .dtype = .float32 },
                        .{ .name = "pos", .dtype = .int32 },
                    },
                    &.{.bfloat16},
                    &.{
                        .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
                        .{ .name = "TGRP", .value = .{ .int = 4 } },
                        .{ .name = "KPH", .value = .{ .int = @intCast(kph) } },
                        .{ .name = "UNR", .value = .{ .int = 2 } },
                        .{ .name = "NHW", .value = .{ .int = @intCast(NHW) } },
                        .{ .name = "IDIM", .value = .{ .int = @intCast(IDIM) } },
                        .{ .name = "ODIM", .value = .{ .int = @intCast(ODIM) } },
                        .{ .name = "ROWS", .value = .{ .int = @intCast(L) } },
                        .{ .name = "GROUPS", .value = .{ .int = 1 } },
                        .{ .name = "NSPLIT", .value = .{ .int = 1 } },
                        .{ .name = "CHUNK", .value = .{ .int = @intCast(IDIM) } },
                        .{ .name = "FOLD", .value = .{ .int = 1 } },
                        .{ .name = "R32", .value = .{ .int = 1 } },
                        .{ .name = "SW", .value = .{ .int = 1 } },
                        .{ .name = "SB1", .value = .{ .int = @intCast(ODIM) } },
                        .{ .name = "SB2", .value = .{ .int = @intCast(ODIM) } },
                        .{ .name = "SB3", .value = .{ .int = @intCast(ODIM) } },
                        .{ .name = "HD", .value = .{ .int = @intCast(hd) } },
                        .{ .name = "RD", .value = .{ .int = @intCast(rd) } },
                    },
                );
            } else {
                res = try ctx.resolveCatalog(
                    kname,
                    &.{
                        .{ .name = "x", .dtype = .bfloat16 },
                        .{ .name = "trellis", .dtype = .uint16 },
                        .{ .name = "suh", .dtype = .float16 },
                        .{ .name = "svh", .dtype = .float16 },
                    },
                    &.{out_dt},
                    &.{
                        .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
                        .{ .name = "TGRP", .value = .{ .int = 4 } },
                        .{ .name = "KPH", .value = .{ .int = @intCast(kph) } },
                        .{ .name = "UNR", .value = .{ .int = 2 } },
                        .{ .name = "NHW", .value = .{ .int = @intCast(NHW) } },
                        .{ .name = "IDIM", .value = .{ .int = @intCast(IDIM) } },
                        .{ .name = "ODIM", .value = .{ .int = @intCast(ODIM) } },
                        .{ .name = "ROWS", .value = .{ .int = @intCast(L) } },
                        .{ .name = "GROUPS", .value = .{ .int = 1 } },
                        .{ .name = "NSPLIT", .value = .{ .int = 1 } },
                        .{ .name = "CHUNK", .value = .{ .int = @intCast(IDIM) } },
                        .{ .name = "FOLD", .value = .{ .int = fold } },
                        .{ .name = "R32", .value = .{ .int = 1 } },
                        .{ .name = "SW", .value = .{ .int = 1 } },
                        .{ .name = "SB1", .value = .{ .int = @intCast(ODIM) } },
                        .{ .name = "SB2", .value = .{ .int = @intCast(ODIM) } },
                        .{ .name = "SB3", .value = .{ .int = @intCast(ODIM) } },
                    },
                );
            }
            const pipe = try ctx.pipelineFromResolved(&res);
            defer pipe.release();

            const pass = ctx.dev.begin();
            pass.pipeline(pipe);
            Context.bindBuffer(pass, bx, 0);
            Context.bindBuffer(pass, bt, 1);
            Context.bindBuffer(pass, bsuh, 2);
            Context.bindBuffer(pass, bsvh, 3);
            if (with_rope) {
                Context.bindBuffer(pass, bfreqs, 4);
                Context.bindBuffer(pass, bpos, 5);
                Context.bindBuffer(pass, by, 6);
            } else {
                Context.bindBuffer(pass, by, 4);
            }
            pass.dispatchGroups(.{ .x = ODIM / 128, .y = 1, .z = 1 }, .{ .x = 128 * kph, .y = 1, .z = 1 });
            if (with_rope) {
                _ = try ctx.commitAndVerify(pass, &.{ bx, bt, bsuh, bsvh, bfreqs, bpos, by });
            } else {
                _ = try ctx.commitAndVerify(pass, &.{ bx, bt, bsuh, bsvh, by });
            }

            if (fold != 0) {
                try ctx.expectStats(
                    math.compareBf16Bits(by.payloadConstAs(u16), folded_all[0 .. L * ODIM], 3e-2, 2e-2),
                    if (with_rope) "rows_nax_rope folded bf16 vs ref" else "rows_nax folded bf16 vs ref",
                );
            } else {
                try ctx.expectStats(
                    math.compareF32(by.payloadConstAs(f32), raw_all[0 .. L * ODIM], 3e-3, 2e-3),
                    "rows_nax partials f32 vs ref",
                );
            }
        }
    }
}

fn testExl3RowsNax16_1_2(ctx: *Context) !void {
    try runRowsNaxCheck(ctx, 1, &.{ 1, 2, 8, 16 }, 0x54A0_0007, false);
}

fn testExl3RowsNax16_2_2(ctx: *Context) !void {
    try runRowsNaxCheck(ctx, 2, &.{ 1, 2, 8, 16 }, 0x54A0_0008, false);
}

fn testExl3RowsNaxRope16_2_2(ctx: *Context) !void {
    try runRowsNaxCheck(ctx, 2, &.{ 1, 2, 8, 16 }, 0x54A0_0009, true);
}

fn testExl3RowsNax8_4_2(ctx: *Context) !void {
    try runRowsNaxCheck(ctx, 4, &.{ 1, 2, 8 }, 0x54A0_000A, false);
}

// ── Test 11: EXL3 dense_i8_decode + dense_i8_gemm_fused_bf16 ──

fn testExl3DenseI8GemmFusedBf16(ctx: *Context) !void {
    const a = ctx.alloc();
    const tile = trellis_sources.kernels_source_i8.dense_i8_fused_tile;
    const IDIM: usize = 256; // 2 K-blocks to verify kb pointer increments on both fast & tail paths
    const ODIM: usize = 128;
    const NHW: usize = 64;
    const KB: usize = IDIM / 128;
    const rate: trellis_fmt.Rate = .{ .n = NHW };
    const dec: trellis_fmt.Decode = .{ .codebook = .mcg, .window = .w16 };
    const wscale = trellis_fmt.int8WeightScale(dec, rate) orelse return error.InvalidScale;
    const inv_sw_h: f16 = @bitCast(wscale.inv_sw_h_bits);

    var rng = math.Rng.init(0x54A0_000B);
    const max_G: usize = 2;
    const max_M: usize = 65; // crosses both 32-row stripe & BM=64 tile boundaries!
    const e_hw = (IDIM / 16) * (ODIM / 16) * NHW;

    const trellis = try a.alloc(u16, max_G * e_hw);
    fillRandomTrellis(&rng, trellis);
    const svh = try a.alloc(u16, max_G * ODIM);
    for (svh) |*v| v.* = rng.nextF16(0.7);

    // Precompute exact CPU int8 weights matching `nax_wfrag_i8_fc` for MCG (`fold=false`: `fma(w_f16, inv_sw_h, 1536.0h)`).
    const w_i8_cpu = try a.alloc(i8, max_G * IDIM * ODIM);
    const w_inner = try a.alloc(u16, IDIM * ODIM);
    for (0..max_G) |g| {
        trellis_fmt.reconstructInner(trellis[g * e_hw ..][0..e_hw], IDIM, ODIM, rate, dec, w_inner);
        for (0..IDIM * ODIM) |idx| {
            const wf: f16 = @bitCast(w_inner[idx]);
            const qh: f16 = @mulAdd(f16, wf, inv_sw_h, @as(f16, 1536.0));
            const qb: u16 = @bitCast(qh);
            w_i8_cpu[g * IDIM * ODIM + idx] = @bitCast(@as(u8, @truncate(qb)));
        }
    }

    const x_i8 = try a.alloc(i8, max_G * max_M * IDIM);
    const xs = try a.alloc(f32, max_G * max_M * (IDIM / 128));
    for (x_i8) |*v| v.* = rng.nextI8(60);
    for (xs) |*v| v.* = 0.005 + @abs(rng.nextF32(0.01));

    // Resolve and run `sushi_trellis_dense_i8_decode_mcg` once for G=2 -> swizzled NAX int8 weights.
    const dec_res = try ctx.resolveCatalog(
        "sushi_trellis_dense_i8_decode_mcg",
        &.{.{ .name = "trellis", .dtype = .uint16 }},
        &.{.int8},
        &.{
            .{ .name = "NHW", .value = .{ .int = @intCast(NHW) } },
            .{ .name = "IDIM", .value = .{ .int = @intCast(IDIM) } },
            .{ .name = "ODIM", .value = .{ .int = @intCast(ODIM) } },
            .{ .name = "INV_SW_H", .value = .{ .int = @intCast(wscale.inv_sw_h_bits) } },
        },
    );
    const dec_pipe = try ctx.pipelineFromResolved(&dec_res);
    defer dec_pipe.release();

    const bt = try ctx.allocInputSlice(u16, trellis);
    defer bt.release();
    const bw_i8 = try ctx.allocOutput(max_G * (ODIM / 32) * (IDIM / 32) * 1024);
    defer bw_i8.release();

    {
        const pass = ctx.dev.begin();
        pass.pipeline(dec_pipe);
        Context.bindBuffer(pass, bt, 0);
        Context.bindBuffer(pass, bw_i8, 1);
        pass.dispatchGroups(.{ .x = ODIM / 128, .y = IDIM / 32, .z = max_G }, .{ .x = 128, .y = 1, .z = 1 });
        _ = try ctx.commitAndVerify(pass, &.{ bt, bw_i8 });
    }

    // Run `sushi_trellis_dense_i8_gemm_fused` (bf16) across tiny, fast-path & BM=64 tile-crossing shapes.
    const Cases = [_]struct { M: usize, G: usize, row_major: i32 }{
        .{ .M = 1, .G = 1, .row_major = 0 },
        .{ .M = 17, .G = 1, .row_major = 0 },
        .{ .M = 32, .G = 1, .row_major = 0 },
        .{ .M = 33, .G = 2, .row_major = 0 },
        .{ .M = 64, .G = 1, .row_major = 0 },
        .{ .M = 65, .G = 2, .row_major = 0 },
        .{ .M = 17, .G = 2, .row_major = 1 },
        .{ .M = 65, .G = 2, .row_major = 1 },
    };

    for (Cases) |c| {
        const total_rows = c.G * c.M;
        const res = try ctx.resolveCatalog(
            "sushi_trellis_dense_i8_gemm_fused",
            &.{
                .{ .name = "x", .dtype = .int8 },
                .{ .name = "xs", .dtype = .float32 },
                .{ .name = "w", .dtype = .int8 },
                .{ .name = "svh", .dtype = .float16 },
            },
            &.{.bfloat16},
            &.{
                .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "IDIM", .value = .{ .int = @intCast(IDIM) } },
                .{ .name = "ODIM", .value = .{ .int = @intCast(ODIM) } },
                .{ .name = "INV_SW_H", .value = .{ .int = @intCast(wscale.inv_sw_h_bits) } },
                .{ .name = "ROW_MAJOR_OUT", .value = .{ .int = c.row_major } },
            },
        );
        const pipe = try ctx.pipelineFromResolved(&res);
        defer pipe.release();

        const bx = try ctx.allocInputSlice(i8, x_i8[0 .. total_rows * IDIM]);
        defer bx.release();
        const bxs = try ctx.allocInputSlice(f32, xs[0 .. total_rows * (IDIM / 128)]);
        defer bxs.release();
        const bsvh = try ctx.allocInputSlice(u16, svh[0 .. c.G * ODIM]);
        defer bsvh.release();
        const by = try ctx.allocOutput(total_rows * ODIM * @sizeOf(u16));
        defer by.release();

        const x_shape = [_]i32{ @intCast(total_rows), @intCast(IDIM) };
        const pass = ctx.dev.begin();
        pass.pipeline(pipe);
        Context.bindBuffer(pass, bx, 0);
        pass.bytes(std.mem.sliceAsBytes(&x_shape), 1);
        Context.bindBuffer(pass, bxs, 2);
        Context.bindBuffer(pass, bw_i8, 3);
        Context.bindBuffer(pass, bsvh, 4);
        Context.bindBuffer(pass, by, 5);
        pass.dispatchGroups(.{ .x = ODIM / 128, .y = (c.M + tile.bm() - 1) / tile.bm(), .z = c.G }, .{ .x = tile.threads(), .y = 1, .z = 1 });
        _ = try ctx.commitAndVerify(pass, &.{ bx, bxs, bw_i8, bsvh, by });

        // Exact CPU reference: i8*i8 -> i32 per 128-K block, * xs * sw_f32 -> f16, H128 * HAD_SCALE * svh -> bf16.
        const ref = try a.alloc(f32, total_rows * ODIM);
        var blk: [math.had_dim]f32 = undefined;
        for (0..c.G) |g| {
            const wg = w_i8_cpu[g * IDIM * ODIM ..][0 .. IDIM * ODIM];
            const svh_g = svh[g * ODIM ..][0..ODIM];
            for (0..c.M) |r| {
                const row_idx = g * c.M + r;
                const xr = x_i8[row_idx * IDIM ..][0..IDIM];
                for (0..ODIM) |o| {
                    var sum: f32 = 0.0;
                    for (0..KB) |kb| {
                        var acc: i32 = 0;
                        for (0..128) |kk| {
                            const k = kb * 128 + kk;
                            acc += @as(i32, xr[k]) * @as(i32, wg[k * ODIM + o]);
                        }
                        sum += @as(f32, @floatFromInt(acc)) * xs[row_idx * KB + kb];
                    }
                    blk[o] = math.roundF16(sum * wscale.sw_f32);
                }
                math.hadamard128(&blk);
                for (0..ODIM) |o| {
                    const v = math.roundBf16(blk[o] * math.f16BitsToF32(svh_g[o]));
                    const dst_idx = if (c.row_major != 0)
                        r * (c.G * ODIM) + g * ODIM + o
                    else
                        row_idx * ODIM + o;
                    ref[dst_idx] = v;
                }
            }
        }
        try ctx.expectStats(math.compareBf16Bits(by.payloadConstAs(u16), ref, 1.5e-2, 1.5e-2), "dense_i8_gemm_fused_bf16 vs ref");
    }
}

pub const cases = [_]h.TestCase{
    .{ .suite = "shared", .name = "shared/ops_bin_same_vec4_f32", .run = testOpsBinSameVec4F32 },
    .{ .suite = "shared", .name = "shared/ops_copy_into_vec4_bf16", .run = testOpsCopyIntoVec4Bf16 },
    .{ .suite = "shared", .name = "shared/exl3_token_pair_prepare", .run = testExl3TokenPairPrepare },
    .{ .suite = "shared", .name = "shared/exl3_gated_fold_pair", .run = testExl3GatedFoldPair },
    .{ .suite = "shared", .name = "shared/exl3_fz_pair_g2_snax_2", .run = testExl3FzPairG2Snax },
    .{ .suite = "shared", .name = "shared/exl3_fz_down_g2_snax_2", .run = testExl3FzDownG2Snax },
    .{ .suite = "shared", .name = "shared/exl3_rows_nax_16_1_2", .run = testExl3RowsNax16_1_2 },
    .{ .suite = "shared", .name = "shared/exl3_rows_nax_16_2_2", .run = testExl3RowsNax16_2_2 },
    .{ .suite = "shared", .name = "shared/exl3_rows_nax_rope_16_2_2", .run = testExl3RowsNaxRope16_2_2 },
    .{ .suite = "shared", .name = "shared/exl3_rows_nax_8_4_2", .run = testExl3RowsNax8_4_2 },
    .{ .suite = "shared", .name = "shared/exl3_dense_i8_gemm_fused_bf16", .run = testExl3DenseI8GemmFusedBf16 },
    .{ .suite = "shared", .name = "shared/sampler_draw_f32", .run = testSamplerDrawF32 },
    .{ .suite = "shared", .name = "shared/sampler_reject_f32", .run = testSamplerRejectF32 },
    .{ .suite = "shared", .name = "shared/exl3_k4_gemm_bn64", .run = testExl3K4GemmBn64 },
    .{ .suite = "shared", .name = "shared/exl3_pair1_nax_tiers", .run = testExl3Pair1NaxTiers },
};

pub const suite: h.SuiteSpec = .{
    .name = "shared",
    .description = "Shared ops and EXL3/STQ kernels (SNAX MoE, NAX rows/RoPE, dense i8 fused, gated_fold_pair, token_pair_prepare)",
    .cases = &cases,
};

// ── Test 12: sushi_sampler_draw_f32 (greedy + seeded temp + top-k/top-p/min-p, tg_sram ≤ 16384) ──
// Reference rule copied bit-exactly from src/sampler_draw.zig (hostDraw + gumbel + floatKey).

fn sdFloatKey(f: f32) u32 {
    const canon: f32 = if (f == 0.0) 0.0 else f;
    const u: u32 = @bitCast(canon);
    return if (u & 0x8000_0000 != 0) ~u else u | 0x8000_0000;
}
fn sdMix(h_in: u32) u32 {
    var hh = h_in;
    hh ^= hh >> 16;
    hh *%= 0x7FEB_352D;
    hh ^= hh >> 15;
    hh *%= 0x846C_A68B;
    hh ^= hh >> 16;
    return hh;
}
fn sdGumbel(id: u32, key: [2]u32) f32 {
    const hh = sdMix(sdMix(id *% 0x9E37_79B1 +% key[0]) +% key[1]);
    const u: f32 = (@as(f32, @floatFromInt(hh >> 9)) + 0.5) * 1.1920928955078125e-7;
    return -@log(-@log(u));
}
fn sdVal(raw: f32, inv_t: f32) f32 {
    const v = raw * inv_t;
    return if (v == v) @min(v, std.math.floatMax(f32)) else -std.math.inf(f32);
}
/// Host reference draw: returns id + nucleus margin + top-2 gap (for tie exclusion).
fn sdHostDraw(row: []const f32, temperature: f32, top_p: f32, top_k: u32, min_p: f32, key: [2]u32, order: []u32) struct { id: u32, margin: f64, gap: f32 } {
    const inv_t: f32 = 1.0 / temperature;
    for (order, 0..) |*o, i| o.* = @intCast(i);
    const Ctx = struct {
        row: []const f32,
        inv_t: f32,
        fn before(self: @This(), a: u32, b: u32) bool {
            const ka = sdFloatKey(sdVal(self.row[a], self.inv_t));
            const kb = sdFloatKey(sdVal(self.row[b], self.inv_t));
            return ka > kb or (ka == kb and a < b);
        }
    };
    const ctx = Ctx{ .row = row, .inv_t = inv_t };
    std.mem.sortUnstable(u32, order, ctx, Ctx.before);
    var kept: usize = if (top_k > 0 and top_k < row.len) top_k else row.len;
    var margin: f64 = std.math.inf(f64);
    const m = sdVal(row[order[0]], inv_t);
    if (top_p < 1.0 and m > -std.math.inf(f32)) {
        var z: f64 = 0;
        for (order[0..kept]) |i| z += @exp(@as(f64, sdVal(row[i], inv_t)) - m);
        const pz = @as(f64, @max(top_p, std.math.floatMin(f32))) * z;
        var above: f64 = 0;
        var n: usize = 0;
        for (order[0..kept]) |i| {
            if (n > 0 or above > 0) margin = @min(margin, @abs(above - pz) / z);
            if (above < pz) n += 1;
            above += @exp(@as(f64, sdVal(row[i], inv_t)) - m);
        }
        kept = n;
    }
    if (min_p > 0 and m > -std.math.inf(f32)) {
        const lmp: f32 = @log(min_p);
        var n: usize = 0;
        while (n < kept and sdVal(row[order[n]], inv_t) - m >= lmp) n += 1;
        kept = n;
    }
    var best: f32 = -std.math.inf(f32);
    var second: f32 = -std.math.inf(f32);
    var id: ?u32 = null;
    for (order[0..kept]) |i| {
        const v = sdVal(row[i], inv_t);
        if (!(v > -std.math.inf(f32))) continue;
        const sc = v + sdGumbel(i, key);
        if (id == null or sc > best or (sc == best and i < id.?)) {
            second = best;
            best = sc;
            id = i;
        } else if (sc > second) {
            second = sc;
        }
    }
    return .{ .id = id orelse 0, .margin = margin, .gap = best - second };
}

fn testSamplerDrawF32(ctx: *Context) !void {
    const a = ctx.alloc();
    var rng = math.Rng.init(0x5A17_5D12);
    const vocab: usize = 4096;
    const n_rows: usize = 5;

    // Deterministic rows: a few high ids over a floor (odd seed adds a head 20 nats over the floor).
    const flat = try a.alloc(f32, n_rows * vocab);
    for (0..n_rows) |r| {
        const row = flat[r * vocab ..][0..vocab];
        for (row) |*x| x.* = rng.nextF32(2.5) + (if (rng.nextU32() % 200 == 0) @as(f32, 9.0) else 0.0);
        if (r % 2 == 1) {
            for (0..60) |rank| {
                row[(rank * 67 + r) % vocab] = 30.0 - @as(f32, @floatFromInt(rank)) / 3.0;
            }
        }
    }

    const blogits = try ctx.allocInputSlice(f32, flat);
    defer blogits.release();
    const btok = try ctx.allocOutput(n_rows * @sizeOf(u32));
    defer btok.release();
    const broute = try ctx.allocOutput(n_rows * @sizeOf(u32));
    defer broute.release();

    const order = try a.alloc(u32, vocab);

    const Case = struct { temp: f32, top_p: f32, top_k: u32, min_p: f32, label: []const u8 };
    const sd_cases = [_]Case{
        .{ .temp = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 0, .label = "seeded temp plain" },
        .{ .temp = 0.7, .top_p = 1.0, .top_k = 0, .min_p = 0, .label = "seeded temp 0.7" },
        .{ .temp = 1.0, .top_p = 1.0, .top_k = 1, .min_p = 0, .label = "greedy top_k=1" },
        .{ .temp = 1.0, .top_p = 1.0, .top_k = 40, .min_p = 0, .label = "seeded top-k 40" },
        .{ .temp = 1.0, .top_p = 1.0, .top_k = 128, .min_p = 0, .label = "seeded top-k 128 do_k !do_p" },
        .{ .temp = 1.0, .top_p = 0.95, .top_k = 0, .min_p = 0, .label = "seeded top-p 0.95" },
        .{ .temp = 1.0, .top_p = 0.5, .top_k = 0, .min_p = 0, .label = "seeded top-p 0.5" },
        .{ .temp = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 0.05, .label = "seeded min-p 0.05" },
        .{ .temp = 1.4, .top_p = 0.9, .top_k = 64, .min_p = 0.1, .label = "seeded temp+topk+topp+minp" },
        .{ .temp = 0.01, .top_p = 1.0, .top_k = 0, .min_p = 0, .label = "near-greedy temp 0.01" },
    };

    for (sd_cases) |c| {
        // Catalog resolve binds V/TG FC slots + f32 template exactly as production.
        const res = try ctx.resolveCatalog(
            "sushi_sampler_draw",
            &.{
                .{ .name = "logits", .dtype = .float32 },
                .{ .name = "fparams", .dtype = .float32 },
                .{ .name = "uparams", .dtype = .uint32 },
                .{ .name = "keys", .dtype = .uint32 },
            },
            &.{ .uint32, .uint32 },
            &.{
                .{ .name = "V", .value = .{ .int = @intCast(vocab) } },
                .{ .name = "TG", .value = .{ .int = 1024 } },
                .{ .name = "T", .value = .{ .dtype = .float32 } },
            },
        );
        const pipe = try ctx.pipelineFromResolved(&res);
        defer pipe.release();
        if (pipe.static_tg_mem > 16_384) {
            ctx.setFail("sushi_sampler_draw_f32 tg_sram={d} > 16384 (1 TG/core cliff)", .{pipe.static_tg_mem});
            return error.TgSramTooLarge;
        }

        const fp = [_]f32{ 1.0 / c.temp, c.top_p, if (c.min_p > 0) @log(c.min_p) else 0 };
        const up = [_]u32{ c.top_k, @intFromBool(c.min_p > 0) };
        var keys: [n_rows][2]u32 = undefined;
        for (&keys, 0..) |*k, r| k.* = .{ @intCast(0x9000 + r * 7 + c.top_k), @intCast(0x1234 + r) };
        const bfp = try ctx.allocInputSlice(f32, &fp);
        defer bfp.release();
        const bup = try ctx.allocInputSlice(u32, &up);
        defer bup.release();
        var flat_keys: [n_rows * 2]u32 = undefined;
        for (&flat_keys, 0..) |*v, i| v.* = keys[i / 2][i % 2];
        const bkeys = try ctx.allocInputSlice(u32, &flat_keys);
        defer bkeys.release();

        const pass = ctx.dev.begin();
        pass.pipeline(pipe);
        Context.bindBuffer(pass, blogits, 0);
        Context.bindBuffer(pass, bfp, 1);
        Context.bindBuffer(pass, bup, 2);
        Context.bindBuffer(pass, bkeys, 3);
        Context.bindBuffer(pass, btok, 4);
        Context.bindBuffer(pass, broute, 5);
        pass.dispatch(.{ .x = n_rows * 1024, .y = 1, .z = 1 }, .{ .x = 1024, .y = 1, .z = 1 });
        _ = try ctx.commitAndVerify(pass, &.{ blogits, bfp, bup, bkeys, btok, broute });

        const got = btok.payloadConstAs(u32);
        var checked: usize = 0;
        for (0..n_rows) |r| {
            const want = sdHostDraw(flat[r * vocab ..][0..vocab], c.temp, c.top_p, c.top_k, c.min_p, keys[r], order);
            // Skip knife-edge rows only (same guard as sampler_test): nucleus margin or top-2 gap too close.
            if (want.margin < 1e-5 or want.gap < 1e-4) continue;
            checked += 1;
            if (got[r] != want.id) {
                ctx.setFail("sampler_draw_f32 {s} row {d}: got {d} want {d} route={d} top1={d} (margin={e} gap={d})", .{ c.label, r, got[r], want.id, broute.payloadConstAs(u32)[r], order[0], want.margin, want.gap });
                return error.NumericMismatch;
            }
        }
        if (checked < 3) {
            ctx.setFail("sampler_draw_f32 {s}: too few checked rows ({d}/5)", .{ c.label, checked });
            return error.TooFewChecked;
        }
    }
}

// ── Test 14: sushi_trellis_k4_gemm_nax_i8_tm_bn64 (cT0 lower 16 cols + cT1 upper 16 cols) ──
// BM=64/BN=64 pair-major INT8 NAX window GEMM: one 64-wide threadgroup over ODIM=64,
// validating BOTH 32-col halves against a tiny host reference (any accumulator/store
// mismatch between cT0/cT1 shows up here in <10 ms instead of only in MLX GPU tests).
fn testExl3K4GemmBn64(ctx: *Context) !void {
    const a = ctx.alloc();
    const IDIM: usize = 128;
    const ODIM: usize = 64;
    const NHW: usize = 64;
    const ROWS: usize = 4;
    const E: usize = 1;
    const rate: trellis_fmt.Rate = .{ .n = NHW };
    const dec: trellis_fmt.Decode = .{ .codebook = .mcg, .window = .w16 };
    const wscale = trellis_fmt.int8WeightScale(dec, rate) orelse return error.InvalidScale;
    const IT = IDIM / 16;
    const OT = ODIM / 16;
    const e_hw = IT * OT * NHW;

    var rng = math.Rng.init(0x54A0_0014);
    const trellis_pm = try a.alloc(u16, E * e_hw);
    fillRandomTrellis(&rng, trellis_pm);
    // Kernel reads pair-major; host reconstructInner reads pack order. Un-permute.
    const trellis_pack = try a.alloc(u16, E * e_hw);
    for (0..E) |e| {
        for (0..IT) |tk| {
            for (0..OT) |ot| {
                const pm_idx = ((((ot >> 1) * IT) + tk) << 1) + (ot & 1);
                const pk_idx = tk * OT + ot;
                @memcpy(trellis_pack[(e * IT * OT + pk_idx) * NHW ..][0..NHW], trellis_pm[(e * IT * OT + pm_idx) * NHW ..][0..NHW]);
            }
        }
    }
    const w_inner = try a.alloc(u16, IDIM * ODIM);
    trellis_fmt.reconstructInner(trellis_pack, IDIM, ODIM, rate, dec, w_inner);
    const inv_sw_h: f16 = @bitCast(wscale.inv_sw_h_bits);
    const w_i8 = try a.alloc(i8, IDIM * ODIM);
    for (w_inner, 0..) |wb, idx| {
        const wf: f16 = @bitCast(wb);
        const qh: f16 = @mulAdd(f16, wf, inv_sw_h, @as(f16, 1536.0));
        w_i8[idx] = @bitCast(@as(u8, @truncate(@as(u16, @bitCast(qh)))));
    }

    const x_i8 = try a.alloc(i8, ROWS * IDIM);
    const xs = try a.alloc(f32, ROWS * (IDIM / 128));
    for (x_i8) |*v| v.* = rng.nextI8(60);
    for (xs) |*v| v.* = 0.005 + @abs(rng.nextF32(0.01));
    const eids = [4]u32{ 0, 0, 0, 0 };
    const wstarts = [_]u32{0};
    const wnlive = [_]u32{ROWS};

    const res = try ctx.resolveCatalog(
        "sushi_trellis_k4_gemm_nax_i8_tm_bn64_mcg",
        &.{
            .{ .name = "x", .dtype = .int8 },
            .{ .name = "xs", .dtype = .float32 },
            .{ .name = "trellis", .dtype = .uint16 },
            .{ .name = "eids", .dtype = .uint32 },
            .{ .name = "wstarts", .dtype = .uint32 },
            .{ .name = "wnlive", .dtype = .uint32 },
        },
        &.{.float16},
        &.{
            .{ .name = "NHW", .value = .{ .int = @intCast(NHW) } },
            .{ .name = "IDIM", .value = .{ .int = @intCast(IDIM) } },
            .{ .name = "ODIM", .value = .{ .int = @intCast(ODIM) } },
            .{ .name = "WIN", .value = .{ .int = 64 } },
            .{ .name = "INV_SW_H", .value = .{ .int = @intCast(wscale.inv_sw_h_bits) } },
            .{ .name = "IT_STRIDE", .value = .{ .int = 0 } },
            .{ .name = "OT_STRIDE", .value = .{ .int = 0 } },
            .{ .name = "IT_LO", .value = .{ .int = 0 } },
            .{ .name = "OT_LO", .value = .{ .int = 0 } },
        },
    );
    const pipe = try ctx.pipelineFromResolved(&res);
    defer pipe.release();

    const bx = try ctx.allocInputSlice(i8, x_i8);
    defer bx.release();
    const bxs = try ctx.allocInputSlice(f32, xs);
    defer bxs.release();
    const bt = try ctx.allocInputSlice(u16, trellis_pm);
    defer bt.release();
    const beids = try ctx.allocInputSlice(u32, &eids);
    defer beids.release();
    const bws = try ctx.allocInputSlice(u32, &wstarts);
    defer bws.release();
    const bwl = try ctx.allocInputSlice(u32, &wnlive);
    defer bwl.release();
    const by = try ctx.allocOutput(ROWS * ODIM * @sizeOf(u16));
    defer by.release();

    const x_shape = [_]i32{ @intCast(ROWS), @intCast(IDIM) };
    const pass = ctx.dev.begin();
    pass.pipeline(pipe);
    Context.bindBuffer(pass, bx, 0);
    pass.bytes(std.mem.sliceAsBytes(&x_shape), 1);
    Context.bindBuffer(pass, bxs, 2);
    Context.bindBuffer(pass, bt, 3);
    Context.bindBuffer(pass, beids, 4);
    Context.bindBuffer(pass, bws, 5);
    Context.bindBuffer(pass, bwl, 6);
    Context.bindBuffer(pass, by, 7);
    // One BN=64 8-SG column TG (256 threads, grid.x selects the 64-col block), one window (grid.y).
    pass.dispatchGroups(.{ .x = ODIM / 64, .y = 1, .z = 1 }, .{ .x = 256, .y = 1, .z = 1 });
    _ = try ctx.commitAndVerify(pass, &.{ bx, bxs, bt, beids, bws, bwl, by });

    // Host reference: i8*i8 -> i32, * xs * sw_f32 -> f16. Compares ALL 64 cols, so a
    // cT0(acc0..15)/cT1(acc16..31) store swap or drop fails here.
    const ref = try a.alloc(f32, ROWS * ODIM);
    for (0..ROWS) |r| {
        for (0..ODIM) |o| {
            var acc: i32 = 0;
            for (0..IDIM) |k| acc += @as(i32, x_i8[r * IDIM + k]) * @as(i32, w_i8[k * ODIM + o]);
            ref[r * ODIM + o] = math.roundF16(@as(f32, @floatFromInt(acc)) * xs[r] * wscale.sw_f32);
        }
    }
    try ctx.expectStats(math.compareF16Bits(by.payloadConstAs(u16), ref, 5e-2, 2e-2), "k4_gemm_nax_i8_tm_bn64 vs ref (cT0+cT1)");
}

// ── Test 15: PAIR1 M5 Max NAX upgrades (BM=32 BN=64 & 8-SG 64x64, pack & pair-major, ragged M) ──
fn testExl3Pair1NaxTiers(ctx: *Context) !void {
    const a = ctx.alloc();
    const Case = struct {
        label: []const u8,
        kernel: []const u8,
        tile_major: bool,
        tg_threads: u32,
        bn: usize,
        nhw: usize,
        idim: usize,
        odim: usize,
        rows: usize,
        seed: u64,
    };
    const cases_list = [_]Case{
        .{ .label = "bm32_pack_n28_m17", .kernel = "sushi_trellis_moe_i8_bm32_pair1", .tile_major = false, .tg_threads = 128, .bn = 64, .nhw = 28, .idim = 256, .odim = 128, .rows = 17, .seed = 0x54A0_1501 },
        .{ .label = "bm32_tm_n40_m33", .kernel = "sushi_trellis_moe_i8_bm32_tm_pair1", .tile_major = true, .tg_threads = 128, .bn = 64, .nhw = 40, .idim = 384, .odim = 128, .rows = 33, .seed = 0x54A0_1502 },
        .{ .label = "bn64_8sg_pack_n56_m65", .kernel = "sushi_trellis_k4_gemm_nax_i8_bn64_pair1", .tile_major = false, .tg_threads = 256, .bn = 64, .nhw = 56, .idim = 384, .odim = 128, .rows = 65, .seed = 0x54A0_1503 },
        .{ .label = "bn64_8sg_tm_n40_m64", .kernel = "sushi_trellis_k4_gemm_nax_i8_tm_bn64_pair1", .tile_major = true, .tg_threads = 256, .bn = 64, .nhw = 40, .idim = 256, .odim = 128, .rows = 64, .seed = 0x54A0_1504 },
    };
    const dec: trellis_fmt.Decode = .{ .codebook = .pair1, .window = .w16 };
    for (cases_list) |c| {
        const rate: trellis_fmt.Rate = .{ .n = @intCast(c.nhw) };
        const wscale = trellis_fmt.int8WeightScale(dec, rate) orelse return error.InvalidScale;
        const it = c.idim / 16;
        const ot = c.odim / 16;
        const kb = c.idim / 128;
        const e_hw = it * ot * c.nhw;

        var rng = math.Rng.init(c.seed);
        const trellis_pack = try a.alloc(u16, e_hw);
        fillRandomTrellis(&rng, trellis_pack);
        const trellis_gpu = if (c.tile_major) blk: {
            const pm = try a.alloc(u16, e_hw);
            packToPairMajor(trellis_pack, pm, it, ot, c.nhw);
            break :blk pm;
        } else trellis_pack;

        const w_inner = try a.alloc(u16, c.idim * c.odim);
        trellis_fmt.reconstructInner(trellis_pack, c.idim, c.odim, rate, dec, w_inner);
        const inv_sw_h: f16 = @bitCast(wscale.inv_sw_h_bits);
        const w_i8 = try a.alloc(i8, c.idim * c.odim);
        for (w_inner, 0..) |wb, idx| {
            // PAIR1 folds 1/4096 into inv_sw_h and adds 0.375h bias (= 1536 / 4096) before byte extract.
            const wf: f16 = @as(f16, @bitCast(wb)) * @as(f16, 1.0 / 4096.0);
            const qh: f16 = @mulAdd(f16, wf, inv_sw_h, @as(f16, 0.375));
            w_i8[idx] = @bitCast(@as(u8, @truncate(@as(u16, @bitCast(qh)))));
        }

        const x_i8 = try a.alloc(i8, c.rows * c.idim);
        const xs = try a.alloc(f32, c.rows * kb);
        for (x_i8) |*v| v.* = rng.nextI8(60);
        for (xs) |*v| v.* = 0.004 + @abs(rng.nextF32(0.01));
        const eids = try a.alloc(u32, c.rows);
        @memset(eids, 0);
        // Split into 1 or 2 windows of <=64 rows so ragged 65-row runs exercise both windows.
        const nwin: usize = (c.rows + 63) / 64;
        var wstarts_buf: [2]u32 = .{ 0, 64 };
        var wnlive_buf: [2]u32 = .{ @intCast(@min(c.rows, 64)), @intCast(if (c.rows > 64) c.rows - 64 else 0) };

        const res = try ctx.resolveCatalog(
            c.kernel,
            &.{
                .{ .name = "x", .dtype = .int8 },
                .{ .name = "xs", .dtype = .float32 },
                .{ .name = "trellis", .dtype = .uint16 },
                .{ .name = "eids", .dtype = .uint32 },
                .{ .name = "wstarts", .dtype = .uint32 },
                .{ .name = "wnlive", .dtype = .uint32 },
            },
            &.{.float16},
            &.{
                .{ .name = "NHW", .value = .{ .int = @intCast(c.nhw) } },
                .{ .name = "IDIM", .value = .{ .int = @intCast(c.idim) } },
                .{ .name = "ODIM", .value = .{ .int = @intCast(c.odim) } },
                .{ .name = "WIN", .value = .{ .int = 64 } },
                .{ .name = "INV_SW_H", .value = .{ .int = @intCast(wscale.inv_sw_h_bits) } },
                .{ .name = "IT_STRIDE", .value = .{ .int = 0 } },
                .{ .name = "OT_STRIDE", .value = .{ .int = 0 } },
                .{ .name = "IT_LO", .value = .{ .int = 0 } },
                .{ .name = "OT_LO", .value = .{ .int = 0 } },
            },
        );
        const pipe = try ctx.pipelineFromResolved(&res);
        defer pipe.release();

        const bx = try ctx.allocInputSlice(i8, x_i8);
        defer bx.release();
        const bxs = try ctx.allocInputSlice(f32, xs);
        defer bxs.release();
        const bt = try ctx.allocInputSlice(u16, trellis_gpu);
        defer bt.release();
        const beids = try ctx.allocInputSlice(u32, eids);
        defer beids.release();
        const bws = try ctx.allocInputSlice(u32, wstarts_buf[0..nwin]);
        defer bws.release();
        const bwl = try ctx.allocInputSlice(u32, wnlive_buf[0..nwin]);
        defer bwl.release();
        const by = try ctx.allocOutput(c.rows * c.odim * @sizeOf(u16));
        defer by.release();

        const x_shape = [_]i32{ @intCast(c.rows), @intCast(c.idim) };
        const pass = ctx.dev.begin();
        pass.pipeline(pipe);
        Context.bindBuffer(pass, bx, 0);
        pass.bytes(std.mem.sliceAsBytes(&x_shape), 1);
        Context.bindBuffer(pass, bxs, 2);
        Context.bindBuffer(pass, bt, 3);
        Context.bindBuffer(pass, beids, 4);
        Context.bindBuffer(pass, bws, 5);
        Context.bindBuffer(pass, bwl, 6);
        Context.bindBuffer(pass, by, 7);
        pass.dispatchGroups(.{ .x = c.odim / c.bn, .y = nwin, .z = 1 }, .{ .x = c.tg_threads, .y = 1, .z = 1 });
        _ = try ctx.commitAndVerify(pass, &.{ bx, bxs, bt, beids, bws, bwl, by });

        const ref = try a.alloc(f32, c.rows * c.odim);
        for (0..c.rows) |r| {
            for (0..c.odim) |o| {
                var fsum: f32 = 0.0;
                for (0..kb) |bi| {
                    var acc: i32 = 0;
                    for (0..128) |kk| {
                        const k_idx = bi * 128 + kk;
                        acc += @as(i32, x_i8[r * c.idim + k_idx]) * @as(i32, w_i8[k_idx * c.odim + o]);
                    }
                    fsum = @mulAdd(f32, @floatFromInt(acc), xs[r * kb + bi], fsum);
                }
                ref[r * c.odim + o] = math.roundF16(fsum * wscale.sw_f32);
            }
        }
        try ctx.expectStats(math.compareF16Bits(by.payloadConstAs(u16), ref, 5e-2, 2e-2), c.label);
    }
}

// ── Test 13: sushi_sampler_reject_f32 (V=4096 > 32, route=1 & route=2, exact adjudication) ──
// Host truth mirrors REJECT_SOURCE's arithmetic: filter (top-k/top-p/min-p with bit-exact
// floatKey ordering), then u*q(d) <= p(d) accept test, then Gumbel-max residual via
// log(w)+gumbel (fallback log(p)+gumbel). Keys are constructed so the residual winner is
// id 1 by a wide margin under every case (verified below against this reference).

fn sdUnif(k0: u32, k1: u32) f32 {
    const hv = sdMix(sdMix(k0) +% k1);
    return (@as(f32, @floatFromInt(hv >> 9)) + 0.5) * 1.1920928955078125e-7;
}
fn sdLog(x: f32) f32 {
    return @log(x);
}
fn sdFilteredProbs(row: []const f32, temp: f32, top_p: f32, top_k: u32, min_p: f32, order: []u32, probs: []f32) struct { m: f32, kept: usize } {
    const inv_t: f32 = 1.0 / temp;
    for (order, 0..) |*o, i| o.* = @intCast(i);
    const Ctx = struct {
        row: []const f32,
        inv_t: f32,
        fn before(self: @This(), a: u32, b: u32) bool {
            const ka = sdFloatKey(sdVal(self.row[a], self.inv_t));
            const kb = sdFloatKey(sdVal(self.row[b], self.inv_t));
            return ka > kb or (ka == kb and a < b);
        }
    };
    const ctx = Ctx{ .row = row, .inv_t = inv_t };
    std.mem.sortUnstable(u32, order, ctx, Ctx.before);
    var kept: usize = if (top_k > 0 and top_k < row.len) top_k else row.len;
    const m = sdVal(row[order[0]], inv_t);
    if (top_p < 1.0 and m > -std.math.inf(f32)) {
        var z: f64 = 0;
        for (order[0..kept]) |i| z += @exp(@as(f64, sdVal(row[i], inv_t)) - m);
        const pz = @as(f64, @max(top_p, std.math.floatMin(f32))) * z;
        var above: f64 = 0;
        var n: usize = 0;
        for (order[0..kept]) |_| {
            if (above < pz) n += 1;
            above += 0; // recomputed below via prefix; placeholder replaced by explicit loop
            _ = &above;
            break;
        }
        var a2: f64 = 0;
        n = 0;
        for (order[0..kept]) |i| {
            if (a2 < pz) n += 1;
            a2 += @exp(@as(f64, sdVal(row[i], inv_t)) - m);
        }
        kept = n;
    }
    if (min_p > 0 and m > -std.math.inf(f32)) {
        const lmp: f32 = @log(min_p);
        var n: usize = 0;
        while (n < kept and sdVal(row[order[n]], inv_t) - m >= lmp) n += 1;
        kept = n;
    }
    @memset(probs, 0.0);
    var zf: f32 = 0.0;
    if (m > -std.math.inf(f32)) {
        for (order[0..kept]) |i| zf += @exp(sdVal(row[i], inv_t) - m);
        if (zf > 0) {
            for (order[0..kept]) |i| probs[i] = @exp(sdVal(row[i], inv_t) - m) / zf;
        }
    }
    return .{ .m = m, .kept = kept };
}

fn testSamplerRejectF32(ctx: *Context) !void {
    const a = ctx.alloc();
    const vocab: usize = 4096;
    const total_rows: usize = 3;

    const vp = try a.alloc(f32, total_rows * vocab);
    const dp = try a.alloc(f32, 2 * vocab);
    @memset(vp, -10.0);
    @memset(dp, -10.0);
    vp[0 * vocab + 0] = 1.0;
    vp[0 * vocab + 1] = 0.0;
    vp[0 * vocab + 2] = -1000.0;
    vp[1 * vocab + 0] = 1.0;
    vp[1 * vocab + 1] = 0.0;
    vp[1 * vocab + 2] = -1000.0;
    vp[2 * vocab + 0] = 1.0;
    vp[2 * vocab + 1] = 0.0;
    vp[2 * vocab + 3] = -5.0;
    dp[0 * vocab + 0] = 0.0;
    dp[0 * vocab + 2] = 1.0;
    dp[1 * vocab + 3] = 1.0;
    dp[1 * vocab + 0] = 0.0;

    const draft_ids = [_]u32{ 2, 2, 0 };

    const probs_p = try a.alloc(f32, vocab);
    const probs_q = try a.alloc(f32, vocab);
    const order = try a.alloc(u32, vocab);

    const Case = struct { top_p: f32, top_k: u32, min_p: f32, label: []const u8, rk0: u32, rk1: u32, want_route: u32 };
    const rej_cases = [_]Case{
        .{ .top_p = 1.0, .top_k = 0, .min_p = 0, .label = "route1 top_p=1.0", .rk0 = 19934, .rk1 = 8192, .want_route = 1 },
        .{ .top_p = 0.9, .top_k = 0, .min_p = 0, .label = "route1 top_p=0.9", .rk0 = 8465, .rk1 = 16930, .want_route = 1 },
        .{ .top_p = 1.0, .top_k = 2000, .min_p = 0, .label = "route2 top_k=2000", .rk0 = 60348, .rk1 = 25668, .want_route = 2 },
        .{ .top_p = 1.0, .top_k = 128, .min_p = 0, .label = "route1 top_k=128 do_k !do_p", .rk0 = 40960, .rk1 = 34406, .want_route = 1 },
    };

    const bvp = try ctx.allocInputSlice(f32, vp);
    defer bvp.release();
    const bdp = try ctx.allocInputSlice(f32, dp);
    defer bdp.release();
    const bdids = try ctx.allocInputSlice(u32, &draft_ids);
    defer bdids.release();
    const bout = try ctx.allocOutput(total_rows * 2 * @sizeOf(u32));
    defer bout.release();

    for (rej_cases) |c| {
        _ = sdFilteredProbs(vp[0..vocab], 1.0, c.top_p, c.top_k, c.min_p, order, probs_p);
        _ = sdFilteredProbs(dp[0..vocab], 1.0, c.top_p, c.top_k, c.min_p, order, probs_q);

        const p_d = probs_p[2];
        const q_d = probs_q[2];
        const rk = [2]u32{ c.rk0, c.rk1 };
        var best_r: f32 = -std.math.inf(f32);
        var bi_r: u32 = 0xFFFF_FFFF;
        var best_p: f32 = -std.math.inf(f32);
        var bi_p: u32 = 0xFFFF_FFFF;
        for (0..vocab) |i_us| {
            const i: u32 = @intCast(i_us);
            const pi = probs_p[i];
            if (pi > 0) {
                const qi = probs_q[i];
                const w = pi - qi;
                if (w > 0) {
                    const sr = sdLog(w) + sdGumbel(i, rk);
                    if (sr > best_r or (sr == best_r and i < bi_r)) {
                        best_r = sr;
                        bi_r = i;
                    }
                }
                const sp = sdLog(pi) + sdGumbel(i, [2]u32{ 11, 22 });
                if (sp > best_p or (sp == best_p and i < bi_p)) {
                    best_p = sp;
                    bi_p = i;
                }
            }
        }
        const want_tok: u32 = if (bi_r != 0xFFFF_FFFF) bi_r else if (bi_p != 0xFFFF_FFFF) bi_p else 0;
        if (want_tok != 1) {
            ctx.setFail("sampler_reject_f32 {s}: reference residual winner={d} (want 1) p_d={e} q_d={e}", .{ c.label, want_tok, p_d, q_d });
            return error.InvalidCase;
        }
        if (!(p_d == 0.0 and q_d > 0.0)) {
            ctx.setFail("sampler_reject_f32 {s}: expected forced reject p_d={e} q_d={e}", .{ c.label, p_d, q_d });
            return error.InvalidCase;
        }

        const res = try ctx.resolveCatalog(
            "sushi_sampler_reject",
            &.{
                .{ .name = "v_logits", .dtype = .float32 },
                .{ .name = "d_logits", .dtype = .float32 },
                .{ .name = "draft_ids", .dtype = .uint32 },
                .{ .name = "fparams", .dtype = .float32 },
                .{ .name = "uparams", .dtype = .uint32 },
                .{ .name = "keys", .dtype = .uint32 },
            },
            &.{.uint32},
            &.{
                .{ .name = "V", .value = .{ .int = @intCast(vocab) } },
                .{ .name = "TG", .value = .{ .int = 1024 } },
                .{ .name = "T", .value = .{ .dtype = .float32 } },
            },
        );
        const pipe = try ctx.pipelineFromResolved(&res);
        defer pipe.release();
        if (pipe.static_tg_mem > 16_384) {
            ctx.setFail("sushi_sampler_reject_f32 tg_sram={d} > 16384 (1 TG/core cliff)", .{pipe.static_tg_mem});
            return error.TgSramTooLarge;
        }

        const fp = [_]f32{ 1.0, c.top_p, if (c.min_p > 0) @log(c.min_p) else 0 };
        const up = [_]u32{ c.top_k, @intFromBool(c.min_p > 0), 2, @intCast(total_rows) };
        var keys: [total_rows * 6]u32 = undefined;
        for (0..total_rows) |r| {
            keys[r * 6 + 0] = 101 + @as(u32, @intCast(r));
            keys[r * 6 + 1] = 202;
            keys[r * 6 + 2] = c.rk0;
            keys[r * 6 + 3] = c.rk1;
            keys[r * 6 + 4] = 11;
            keys[r * 6 + 5] = 22;
        }
        const bfp = try ctx.allocInputSlice(f32, &fp);
        defer bfp.release();
        const bup = try ctx.allocInputSlice(u32, &up);
        defer bup.release();
        const bkeys = try ctx.allocInputSlice(u32, &keys);
        defer bkeys.release();

        const pass = ctx.dev.begin();
        pass.pipeline(pipe);
        Context.bindBuffer(pass, bvp, 0);
        Context.bindBuffer(pass, bdp, 1);
        Context.bindBuffer(pass, bdids, 2);
        Context.bindBuffer(pass, bfp, 3);
        Context.bindBuffer(pass, bup, 4);
        Context.bindBuffer(pass, bkeys, 5);
        Context.bindBuffer(pass, bout, 6);
        pass.dispatch(.{ .x = total_rows * 1024, .y = 1, .z = 1 }, .{ .x = 1024, .y = 1, .z = 1 });
        _ = try ctx.commitAndVerify(pass, &.{ bvp, bdp, bdids, bfp, bup, bkeys, bout });

        const got = bout.payloadConstAs(u32);
        if (got[0 * 2 + 0] != 0 or got[0 * 2 + 1] != 1) {
            ctx.setFail("sampler_reject_f32 {s} row0: got accept={d} tok={d} want reject tok=1", .{ c.label, got[0], got[1] });
            return error.NumericMismatch;
        }
        if (got[1 * 2 + 0] != 0 or got[1 * 2 + 1] != 1) {
            ctx.setFail("sampler_reject_f32 {s} row1(point-mass d=2, P@2~0): got accept={d} tok={d} want reject tok=1", .{ c.label, got[2], got[3] });
            return error.NumericMismatch;
        }
        if (got[2 * 2 + 0] != 0 or got[2 * 2 + 1] != 0) {
            ctx.setFail("sampler_reject_f32 {s} bonus row: got accept={d} tok={d} want accept=0 tok=0", .{ c.label, got[4], got[5] });
            return error.NumericMismatch;
        }
    }
}
