//! Qwen4 (`qwen4_moe` & `qwen4_exp`) pure-Metal GPU correctness suite for `litegpu-test`.
//!
//! Covers:
//! - `sushi_gdn_decode_recur` (fused conv1d + SiLU + L2-norm + gate/beta + GDN recurrence, B=1 and B=3 row independence)
//! - `gated_delta_pipelined_tb12` (TB=12 pipelined GDN prefill across T=3 tail, T=17 block+tail, T=24 2-block prefetch)
//! - `sushi_qsa_nax_precise` (sparse NAX QSA gather: PAIR=false GQA=12 & PAIR=true GQA=8 union merge with odd qL tail)
//! - `sushi_hc_prefill_norm` + `sushi_hc_prefill_mix` (WR=0/1 fused injection + RMSNorm + bf16 LUT sigmoid mix)
const std = @import("std");
const h = @import("harness.zig");
const math = @import("math.zig");

const Context = h.Context;

fn bf16SigmoidExact(bits: u16) u16 {
    const x = math.bf16BitsToF32(bits);
    const ex = math.roundBf16(@exp(@abs(x)));
    const denom = math.roundBf16(1.0 + ex);
    const y = math.roundBf16(1.0 / denom);
    const sig = if (x < 0.0) y else math.roundBf16(1.0 - y);
    return math.f32ToBf16Bits(sig);
}

fn cpuGdnDecodeRecur(
    qkv: []const u16,
    a_in: []const u16,
    b_in: []const u16,
    conv_state: []const u16,
    state_in: []const f32,
    conv_w: []const u16,
    a_log: []const f32,
    dt_bias: []const u16,
    q_scale_b: u16,
    k_scale_b: u16,
    B: usize,
    HK: usize,
    HV: usize,
    DK: usize,
    DV: usize,
    y_out: []f32,
    conv_out: []u16,
    state_out: []f32,
) void {
    const C = 2 * HK * DK + HV * DV;
    const grp = HV / HK;
    const q_sc = math.bf16BitsToF32(q_scale_b);
    const k_sc = math.bf16BitsToF32(k_scale_b);

    var qs: [128]f32 = undefined;
    var ks: [128]f32 = undefined;
    var vs: [128]f32 = undefined;

    for (0..B) |b| {
        const qkv_b = qkv[b * C ..][0..C];
        const cs_b = conv_state[b * 3 * C ..][0 .. 3 * C];
        const co_b = conv_out[b * 3 * C ..][0 .. 3 * C];

        for (0..C) |ch| {
            co_b[ch] = cs_b[C + ch];
            co_b[C + ch] = cs_b[2 * C + ch];
            co_b[2 * C + ch] = qkv_b[ch];
        }

        for (0..HV) |hv| {
            const hk = hv / grp;
            // Q conv + SiLU + L2 norm
            var sumsq_q: f32 = 0.0;
            for (0..DK) |i| {
                const ch = hk * DK + i;
                var acc: f32 = 0.0;
                for (0..3) |tap| acc += math.bf16BitsToF32(cs_b[tap * C + ch]) * math.bf16BitsToF32(conv_w[ch * 4 + tap]);
                acc += math.bf16BitsToF32(qkv_b[ch]) * math.bf16BitsToF32(conv_w[ch * 4 + 3]);
                const c_b = math.f32ToBf16Bits(acc);
                const sig = math.bf16BitsToF32(bf16SigmoidExact(c_b));
                const act = math.roundBf16(math.bf16BitsToF32(c_b) * sig);
                qs[i] = act;
                sumsq_q += act * act;
            }
            const inv_q = 1.0 / @sqrt(sumsq_q / @as(f32, @floatFromInt(DK)) + 1e-6);
            for (0..DK) |i| qs[i] = math.roundBf16(q_sc * math.roundBf16(qs[i] * inv_q));

            // K conv + SiLU + L2 norm
            var sumsq_k: f32 = 0.0;
            for (0..DK) |i| {
                const ch = HK * DK + hk * DK + i;
                var acc: f32 = 0.0;
                for (0..3) |tap| acc += math.bf16BitsToF32(cs_b[tap * C + ch]) * math.bf16BitsToF32(conv_w[ch * 4 + tap]);
                acc += math.bf16BitsToF32(qkv_b[ch]) * math.bf16BitsToF32(conv_w[ch * 4 + 3]);
                const c_b = math.f32ToBf16Bits(acc);
                const sig = math.bf16BitsToF32(bf16SigmoidExact(c_b));
                const act = math.roundBf16(math.bf16BitsToF32(c_b) * sig);
                ks[i] = act;
                sumsq_k += act * act;
            }
            const inv_k = 1.0 / @sqrt(sumsq_k / @as(f32, @floatFromInt(DK)) + 1e-6);
            for (0..DK) |i| ks[i] = math.roundBf16(k_sc * math.roundBf16(ks[i] * inv_k));

            // V conv + SiLU
            for (0..DV) |i| {
                const ch = 2 * HK * DK + hv * DV + i;
                var acc: f32 = 0.0;
                for (0..3) |tap| acc += math.bf16BitsToF32(cs_b[tap * C + ch]) * math.bf16BitsToF32(conv_w[ch * 4 + tap]);
                acc += math.bf16BitsToF32(qkv_b[ch]) * math.bf16BitsToF32(conv_w[ch * 4 + 3]);
                const c_b = math.f32ToBf16Bits(acc);
                const sig = math.bf16BitsToF32(bf16SigmoidExact(c_b));
                vs[i] = math.roundBf16(math.bf16BitsToF32(c_b) * sig);
            }

            const beta = math.bf16BitsToF32(bf16SigmoidExact(b_in[b * HV + hv]));
            const apd = math.bf16BitsToF32(a_in[b * HV + hv]) + math.bf16BitsToF32(dt_bias[hv]);
            const sp = std.math.log1p(@exp(apd));
            const g_val = @exp(-(@exp(a_log[hv]) * sp));

            for (0..DV) |dv| {
                const s_base = ((b * HV + hv) * DV + dv) * DK;
                var kv_mem: f64 = 0.0;
                for (0..DK) |dk| {
                    const decayed = state_in[s_base + dk] * g_val;
                    state_out[s_base + dk] = decayed;
                    kv_mem += @as(f64, decayed) * @as(f64, ks[dk]);
                }
                const delta: f32 = @floatCast((@as(f64, vs[dv]) - kv_mem) * @as(f64, beta));
                var out_acc: f64 = 0.0;
                for (0..DK) |dk| {
                    const updated = state_out[s_base + dk] + ks[dk] * delta;
                    state_out[s_base + dk] = updated;
                    out_acc += @as(f64, updated) * @as(f64, qs[dk]);
                }
                y_out[(b * HV + hv) * DV + dv] = @floatCast(out_acc);
            }
        }
    }
}

fn testGdnDecodeRecur(ctx: *Context) !void {
    const a = ctx.alloc();
    const HK: usize = 2;
    const HV: usize = 4;
    const DK: usize = 128;
    const DV: usize = 128;
    const C: usize = 2 * HK * DK + HV * DV;
    const max_B: usize = 3;

    var rng = math.Rng.init(0x04E4_0001);
    const qkv = try a.alloc(u16, max_B * C);
    const a_in = try a.alloc(u16, max_B * HV);
    const b_in = try a.alloc(u16, max_B * HV);
    const conv_state = try a.alloc(u16, max_B * 3 * C);
    const state_in = try a.alloc(f32, max_B * HV * DV * DK);
    const conv_w = try a.alloc(u16, C * 4);
    const a_log = try a.alloc(f32, HV);
    const dt_bias = try a.alloc(u16, HV);

    for (qkv) |*v| v.* = rng.nextBf16(0.5);
    for (a_in) |*v| v.* = rng.nextBf16(0.5);
    for (b_in) |*v| v.* = rng.nextBf16(0.5);
    for (conv_state) |*v| v.* = rng.nextBf16(0.5);
    for (state_in) |*v| v.* = rng.nextF32(0.25);
    for (conv_w) |*v| v.* = rng.nextBf16(0.3);
    for (a_log) |*v| v.* = rng.nextF32(0.5) - 0.5;
    for (dt_bias) |*v| v.* = rng.nextBf16(0.3);
    const q_scale_b = math.f32ToBf16Bits(1.0 / @sqrt(@as(f32, @floatFromInt(DK))));
    const k_scale_b = math.f32ToBf16Bits(1.0);

    const res = try ctx.resolveCatalog(
        "sushi_gdn_decode_recur",
        &.{
            .{ .name = "qkv", .dtype = .bfloat16 },
            .{ .name = "a_in", .dtype = .bfloat16 },
            .{ .name = "b_in", .dtype = .bfloat16 },
            .{ .name = "conv_state", .dtype = .bfloat16 },
            .{ .name = "state_in", .dtype = .float32 },
            .{ .name = "conv_w", .dtype = .bfloat16 },
            .{ .name = "A_log", .dtype = .float32 },
            .{ .name = "dt_bias", .dtype = .bfloat16 },
            .{ .name = "q_scale", .dtype = .bfloat16, .scalar = true },
            .{ .name = "k_scale", .dtype = .bfloat16, .scalar = true },
        },
        &.{ .bfloat16, .bfloat16, .float32 },
        &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "StT", .value = .{ .dtype = .float32 } },
            .{ .name = "GATE_F32", .value = .{ .int = 1 } },
            .{ .name = "HK", .value = .{ .int = @intCast(HK) } },
            .{ .name = "HV", .value = .{ .int = @intCast(HV) } },
            .{ .name = "DK", .value = .{ .int = @intCast(DK) } },
            .{ .name = "DV", .value = .{ .int = @intCast(DV) } },
            .{ .name = "C", .value = .{ .int = @intCast(C) } },
            .{ .name = "NT", .value = .{ .int = 256 } },
            .{ .name = "SPLIT", .value = .{ .int = 4 } },
        },
    );
    const pipe = try ctx.pipelineFromResolved(&res);
    defer pipe.release();

    const b_conv_w = try ctx.allocInputSlice(u16, conv_w);
    defer b_conv_w.release();
    const b_a_log = try ctx.allocInputSlice(f32, a_log);
    defer b_a_log.release();
    const b_dt_bias = try ctx.allocInputSlice(u16, dt_bias);
    defer b_dt_bias.release();

    const y_b1 = try a.alloc(u16, HV * DV);
    const st_b1 = try a.alloc(f32, HV * DV * DK);

    for ([_]usize{ 1, 3 }) |B| {
        const b_qkv = try ctx.allocInputSlice(u16, qkv[0 .. B * C]);
        defer b_qkv.release();
        const b_a_in = try ctx.allocInputSlice(u16, a_in[0 .. B * HV]);
        defer b_a_in.release();
        const b_b_in = try ctx.allocInputSlice(u16, b_in[0 .. B * HV]);
        defer b_b_in.release();
        const b_cs = try ctx.allocInputSlice(u16, conv_state[0 .. B * 3 * C]);
        defer b_cs.release();
        const b_si = try ctx.allocInputSlice(f32, state_in[0 .. B * HV * DV * DK]);
        defer b_si.release();

        const b_y = try ctx.allocOutput(B * HV * DV * @sizeOf(u16));
        defer b_y.release();
        const b_co = try ctx.allocOutput(B * 3 * C * @sizeOf(u16));
        defer b_co.release();
        const b_so = try ctx.allocOutput(B * HV * DV * DK * @sizeOf(f32));
        defer b_so.release();

        const a_in_shape = [_]i32{ @intCast(B), 1, @intCast(HV) };

        const pass = ctx.dev.begin();
        pass.pipeline(pipe);
        Context.bindBuffer(pass, b_qkv, 0);
        Context.bindBuffer(pass, b_a_in, 1);
        pass.bytes(std.mem.sliceAsBytes(&a_in_shape), 2);
        Context.bindBuffer(pass, b_b_in, 3);
        Context.bindBuffer(pass, b_cs, 4);
        Context.bindBuffer(pass, b_si, 5);
        Context.bindBuffer(pass, b_conv_w, 6);
        Context.bindBuffer(pass, b_a_log, 7);
        Context.bindBuffer(pass, b_dt_bias, 8);
        pass.constant(q_scale_b, 9);
        pass.constant(k_scale_b, 10);
        Context.bindBuffer(pass, b_y, 11);
        Context.bindBuffer(pass, b_co, 12);
        Context.bindBuffer(pass, b_so, 13);
        pass.dispatchGroups(.{ .x = HV * 4, .y = B, .z = 1 }, .{ .x = 256, .y = 1, .z = 1 });
        _ = try ctx.commitAndVerify(pass, &.{ b_qkv, b_a_in, b_b_in, b_cs, b_si, b_conv_w, b_a_log, b_dt_bias, b_y, b_co, b_so });

        const ref_y = try a.alloc(f32, B * HV * DV);
        const ref_co = try a.alloc(u16, B * 3 * C);
        const ref_so = try a.alloc(f32, B * HV * DV * DK);
        cpuGdnDecodeRecur(
            qkv[0 .. B * C],
            a_in[0 .. B * HV],
            b_in[0 .. B * HV],
            conv_state[0 .. B * 3 * C],
            state_in[0 .. B * HV * DV * DK],
            conv_w,
            a_log,
            dt_bias,
            q_scale_b,
            k_scale_b,
            B,
            HK,
            HV,
            DK,
            DV,
            ref_y,
            ref_co,
            ref_so,
        );

        try ctx.expectEqualBytes(std.mem.sliceAsBytes(b_co.payloadConstAs(u16)), std.mem.sliceAsBytes(ref_co), "gdn_decode_recur conv_out exact");
        try ctx.expectStats(math.compareBf16Bits(b_y.payloadConstAs(u16), ref_y, 1.5e-2, 2e-2), "gdn_decode_recur y vs ref");
        try ctx.expectStats(math.compareF32(b_so.payloadConstAs(f32), ref_so, 2e-3, 2e-3), "gdn_decode_recur state_out vs ref");

        if (B == 1) {
            @memcpy(y_b1, b_y.payloadConstAs(u16));
            @memcpy(st_b1, b_so.payloadConstAs(f32));
        } else {
            // Row 0 of B=3 must equal B=1 bit-for-bit.
            try ctx.expectEqualBytes(std.mem.sliceAsBytes(b_y.payloadConstAs(u16)[0 .. HV * DV]), std.mem.sliceAsBytes(y_b1), "gdn_decode_recur B=3 row0 y == B=1");
            try ctx.expectEqualBytes(std.mem.sliceAsBytes(b_so.payloadConstAs(f32)[0 .. HV * DV * DK]), std.mem.sliceAsBytes(st_b1), "gdn_decode_recur B=3 row0 state == B=1");
        }
    }
}

fn cpuGdnPipelined(
    q: []const u16,
    k: []const u16,
    v: []const u16,
    g: []const f32,
    beta: []const u16,
    state_in: []const f32,
    B: usize,
    T: usize,
    Hk: usize,
    Hv: usize,
    Dk: usize,
    Dv: usize,
    y_out: []f32,
    state_out: []f32,
) void {
    @memcpy(state_out, state_in);
    const grp = Hv / Hk;
    for (0..B) |b| {
        for (0..Hv) |hv| {
            const hk = hv / grp;
            for (0..T) |t| {
                const gc = g[(b * T + t) * Hv + hv];
                const bc = math.bf16BitsToF32(beta[(b * T + t) * Hv + hv]);
                const q_row = q[((b * T + t) * Hk + hk) * Dk ..][0..Dk];
                const k_row = k[((b * T + t) * Hk + hk) * Dk ..][0..Dk];
                const v_row = v[((b * T + t) * Hv + hv) * Dv ..][0..Dv];
                for (0..Dv) |dv| {
                    const s_off = ((b * Hv + hv) * Dv + dv) * Dk;
                    const s_row = state_out[s_off..][0..Dk];
                    var pred: f64 = 0.0;
                    for (0..Dk) |dk| {
                        s_row[dk] *= gc;
                        pred += @as(f64, s_row[dk]) * @as(f64, math.bf16BitsToF32(k_row[dk]));
                    }
                    const delta: f32 = @floatCast((@as(f64, math.bf16BitsToF32(v_row[dv])) - pred) * @as(f64, bc));
                    var y_acc: f64 = 0.0;
                    for (0..Dk) |dk| {
                        s_row[dk] += math.bf16BitsToF32(k_row[dk]) * delta;
                        y_acc += @as(f64, s_row[dk]) * @as(f64, math.bf16BitsToF32(q_row[dk]));
                    }
                    y_out[((b * T + t) * Hv + hv) * Dv + dv] = @floatCast(y_acc);
                }
            }
        }
    }
}

fn testGdnPipelinedTb12(ctx: *Context) !void {
    const a = ctx.alloc();
    const B: usize = 1;
    const Hk: usize = 2;
    const Hv: usize = 4;
    const Dk: usize = 128;
    const Dv: usize = 32; // 2 DB=16 blocks -> 8 TGs total

    const res = try ctx.resolveCatalog(
        "gated_delta_pipelined_tb12",
        &.{
            .{ .name = "q", .dtype = .bfloat16 },
            .{ .name = "k", .dtype = .bfloat16 },
            .{ .name = "v", .dtype = .bfloat16 },
            .{ .name = "g", .dtype = .float32 },
            .{ .name = "beta", .dtype = .bfloat16 },
            .{ .name = "state_in", .dtype = .float32 },
            .{ .name = "T", .dtype = .int32, .scalar = true },
        },
        &.{ .bfloat16, .float32 },
        &.{
            .{ .name = "InT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "StT", .value = .{ .dtype = .float32 } },
            .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "Dk", .value = .{ .int = @intCast(Dk) } },
            .{ .name = "Dv", .value = .{ .int = @intCast(Dv) } },
            .{ .name = "Hk", .value = .{ .int = @intCast(Hk) } },
            .{ .name = "Hv", .value = .{ .int = @intCast(Hv) } },
        },
    );
    const pipe = try ctx.pipelineFromResolved(&res);
    defer pipe.release();

    var rng = math.Rng.init(0x04E4_0002);
    // Test T=3 (tail-only), T=17 (1 full TB=12 block + 5 tail), T=24 (2 full TB=12 prefetch blocks).
    for ([_]usize{ 3, 17, 24 }) |T| {
        const q = try a.alloc(u16, B * T * Hk * Dk);
        const k = try a.alloc(u16, B * T * Hk * Dk);
        const v = try a.alloc(u16, B * T * Hv * Dv);
        const g = try a.alloc(f32, B * T * Hv);
        const beta = try a.alloc(u16, B * T * Hv);
        const state_in = try a.alloc(f32, B * Hv * Dv * Dk);

        // Keep k normalized-scale (~0.08) and g in (0.7, 0.99) so the recurrence stays well-conditioned.
        for (q) |*x| x.* = rng.nextBf16(0.2);
        for (k) |*x| x.* = rng.nextBf16(0.12);
        for (v) |*x| x.* = rng.nextBf16(0.3);
        for (g) |*x| x.* = 0.85 + rng.nextF32(0.12);
        for (beta) |*x| x.* = math.f32ToBf16Bits(0.25 + @abs(rng.nextF32(0.2)));
        for (state_in) |*x| x.* = rng.nextF32(0.15);

        const bq = try ctx.allocInputSlice(u16, q);
        defer bq.release();
        const bk = try ctx.allocInputSlice(u16, k);
        defer bk.release();
        const bv = try ctx.allocInputSlice(u16, v);
        defer bv.release();
        const bg = try ctx.allocInputSlice(f32, g);
        defer bg.release();
        const bbeta = try ctx.allocInputSlice(u16, beta);
        defer bbeta.release();
        const bsi = try ctx.allocInputSlice(f32, state_in);
        defer bsi.release();
        const by = try ctx.allocOutput(B * T * Hv * Dv * @sizeOf(u16));
        defer by.release();
        const bso = try ctx.allocOutput(B * Hv * Dv * Dk * @sizeOf(f32));
        defer bso.release();

        const pass = ctx.dev.begin();
        pass.pipeline(pipe);
        Context.bindBuffer(pass, bq, 0);
        Context.bindBuffer(pass, bk, 1);
        Context.bindBuffer(pass, bv, 2);
        Context.bindBuffer(pass, bg, 3);
        Context.bindBuffer(pass, bbeta, 4);
        Context.bindBuffer(pass, bsi, 5);
        pass.constant(@as(i32, @intCast(T)), 6);
        Context.bindBuffer(pass, by, 7);
        Context.bindBuffer(pass, bso, 8);
        pass.dispatchGroups(.{ .x = Dv / 16, .y = Hv, .z = B }, .{ .x = 128, .y = 1, .z = 1 });
        _ = try ctx.commitAndVerify(pass, &.{ bq, bk, bv, bg, bbeta, bsi, by, bso });

        const ref_y = try a.alloc(f32, B * T * Hv * Dv);
        const ref_so = try a.alloc(f32, B * Hv * Dv * Dk);
        cpuGdnPipelined(q, k, v, g, beta, state_in, B, T, Hk, Hv, Dk, Dv, ref_y, ref_so);

        try ctx.expectStats(math.compareBf16Bits(by.payloadConstAs(u16), ref_y, 1.5e-2, 2e-2), "gdn_pipelined_tb12 y vs ref");
        try ctx.expectStats(math.compareF32(bso.payloadConstAs(f32), ref_so, 5e-4, 1e-3), "gdn_pipelined_tb12 state_out vs ref");
    }
}

fn cpuQsaRef(
    a: std.mem.Allocator,
    q: []const u16,
    k: []const u16,
    v: []const u16,
    blocks: []const i32,
    B: usize,
    Hq: usize,
    Hk: usize,
    qL: usize,
    kL: usize,
    KB: usize,
    scale: f32,
    out_f32: []f32,
) !void {
    const D: usize = 256;
    const gqa = Hq / Hk;
    const scores = try a.alloc(f64, KB * 4 + 4);
    const pos_list = try a.alloc(usize, KB * 4 + 4);
    defer a.free(scores);
    defer a.free(pos_list);

    for (0..B) |b| {
        for (0..qL) |s| {
            const p = kL - qL + s;
            const complete = (p + 1) / 4;
            const nsel = @min(KB, complete);
            const ntail = (p + 1) - complete * 4;
            var n_vis: usize = 0;
            const blk_row = blocks[(b * qL + s) * KB ..][0..KB];
            for (0..nsel) |bi| {
                const blk_id: usize = @intCast(blk_row[bi]);
                for (0..4) |off| {
                    pos_list[n_vis] = blk_id * 4 + off;
                    n_vis += 1;
                }
            }
            for (0..ntail) |off| {
                pos_list[n_vis] = complete * 4 + off;
                n_vis += 1;
            }

            for (0..Hq) |hq| {
                const hk = hq / gqa;
                const qr = q[((b * Hq + hq) * qL + s) * D ..][0..D];
                var max_s: f64 = -std.math.inf(f64);
                for (0..n_vis) |vi| {
                    const kp = k[((b * Hk + hk) * kL + pos_list[vi]) * D ..][0..D];
                    var dot: f64 = 0.0;
                    for (0..D) |d| dot += @as(f64, math.bf16BitsToF32(qr[d])) * @as(f64, math.bf16BitsToF32(kp[d]));
                    const sv = dot * @as(f64, scale);
                    scores[vi] = sv;
                    if (sv > max_s) max_s = sv;
                }
                var sum_w: f64 = 0.0;
                for (0..n_vis) |vi| {
                    scores[vi] = @exp(scores[vi] - max_s);
                    sum_w += scores[vi];
                }
                const inv = 1.0 / sum_w;
                const dst = out_f32[((b * Hq + hq) * qL + s) * D ..][0..D];
                for (0..D) |d| {
                    var acc: f64 = 0.0;
                    for (0..n_vis) |vi| {
                        const vp = v[((b * Hk + hk) * kL + pos_list[vi]) * D ..][0..D];
                        acc += scores[vi] * @as(f64, math.bf16BitsToF32(vp[d]));
                    }
                    dst[d] = @floatCast(acc * inv);
                }
            }
        }
    }
}

fn testQsaNaxPrecise(ctx: *Context) !void {
    const a = ctx.alloc();
    const B: usize = 1;
    const Hk: usize = 1;
    const D: usize = 256;
    const qL: usize = 5; // odd qL exercises both paired tiles (0,1),(2,3) and singleton tail (4) in PAIR=true!
    const kL: usize = 75; // complete = 17..18 blocks of 4
    const KB: usize = 10; // > SB=8 -> 2 steps (full + tail)
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    var rng = math.Rng.init(0x04E4_0003);
    const k_bf = try a.alloc(u16, B * Hk * kL * D);
    const v_bf = try a.alloc(u16, B * Hk * kL * D);
    for (k_bf) |*x| x.* = rng.nextBf16(0.35);
    for (v_bf) |*x| x.* = rng.nextBf16(0.35);

    const blocks = try a.alloc(i32, B * qL * KB);
    for (0..qL) |s| {
        // Ascending distinct block IDs in [0, 17), varying per query so paired union merges both shared & unique blocks.
        const start: usize = s % 5;
        for (0..KB) |bi| {
            const bid: usize = if (bi < 5) start + bi else 7 + (bi - 5) * 2;
            blocks[s * KB + bi] = @intCast(@min(bid, 16));
        }
        // Guarantee strictly ascending order.
        for (1..KB) |bi| {
            if (blocks[s * KB + bi] <= blocks[s * KB + bi - 1]) {
                blocks[s * KB + bi] = blocks[s * KB + bi - 1] + 1;
            }
        }
    }

    const bk = try ctx.allocInputSlice(u16, k_bf);
    defer bk.release();
    const bv = try ctx.allocInputSlice(u16, v_bf);
    defer bv.release();
    const bscl = try ctx.allocInputSlice(f32, &.{scale});
    defer bscl.release();
    const bblk = try ctx.allocInputSlice(i32, blocks);
    defer bblk.release();

    const k_shape = [_]i32{ @intCast(B), @intCast(Hk), @intCast(kL), @intCast(D) };
    const k_strides = [_]i64{ @intCast(Hk * kL * D), @intCast(kL * D), @intCast(D), 1 };
    const blk_shape = [_]i32{ @intCast(B), @intCast(qL), @intCast(KB) };
    const blk_strides = [_]i64{ @intCast(qL * KB), @intCast(KB), 1 };

    // Test both PAIR=false (GQA=12) and PAIR=true (GQA=8 paired query union).
    const Arms = [_]struct { paired: bool, hq: usize, label: []const u8 }{
        .{ .paired = false, .hq = 12, .label = "qsa_nax_precise PAIR=false GQA=12" },
        .{ .paired = true, .hq = 8, .label = "qsa_nax_precise PAIR=true GQA=8" },
    };

    for (Arms) |arm| {
        const q_bf = try a.alloc(u16, B * arm.hq * qL * D);
        for (q_bf) |*x| x.* = rng.nextBf16(0.35);
        const bq = try ctx.allocInputSlice(u16, q_bf);
        defer bq.release();
        const bout = try ctx.allocOutput(B * arm.hq * qL * D * @sizeOf(u16));
        defer bout.release();

        const res = try ctx.resolveCatalog(
            "sushi_qsa_nax_precise",
            &.{
                .{ .name = "q", .dtype = .bfloat16 },
                .{ .name = "k", .dtype = .bfloat16 },
                .{ .name = "v", .dtype = .bfloat16 },
                .{ .name = "scl", .dtype = .float32 },
                .{ .name = "blocks", .dtype = .int32 },
            },
            &.{.bfloat16},
            &.{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "NSG", .value = .{ .int = 2 } },
                .{ .name = "BK", .value = .{ .int = 32 } },
                .{ .name = "RATIO", .value = .{ .int = 4 } },
                .{ .name = "PAIR", .value = .{ .boolean = arm.paired } },
            },
        );
        const pipe = try ctx.pipelineFromResolved(&res);
        defer pipe.release();

        const q_shape = [_]i32{ @intCast(B), @intCast(arm.hq), @intCast(qL), @intCast(D) };
        const q_strides = [_]i64{ @intCast(arm.hq * qL * D), @intCast(qL * D), @intCast(D), 1 };
        const gx: usize = if (arm.paired) (qL + 1) / 2 else qL;

        const pass = ctx.dev.begin();
        pass.pipeline(pipe);
        Context.bindBuffer(pass, bq, 0);
        pass.bytes(std.mem.sliceAsBytes(&q_shape), 1);
        pass.bytes(std.mem.sliceAsBytes(&q_strides), 2);
        Context.bindBuffer(pass, bk, 3);
        pass.bytes(std.mem.sliceAsBytes(&k_shape), 4);
        pass.bytes(std.mem.sliceAsBytes(&k_strides), 5);
        Context.bindBuffer(pass, bv, 6);
        pass.bytes(std.mem.sliceAsBytes(&k_strides), 7);
        Context.bindBuffer(pass, bscl, 8);
        Context.bindBuffer(pass, bblk, 9);
        pass.bytes(std.mem.sliceAsBytes(&blk_shape), 10);
        pass.bytes(std.mem.sliceAsBytes(&blk_strides), 11);
        Context.bindBuffer(pass, bout, 12);
        pass.dispatchGroups(.{ .x = gx, .y = Hk, .z = B }, .{ .x = 32, .y = 2, .z = 1 });
        _ = try ctx.commitAndVerify(pass, &.{ bq, bk, bv, bscl, bblk, bout });

        const ref = try a.alloc(f32, B * arm.hq * qL * D);
        try cpuQsaRef(a, q_bf, k_bf, v_bf, blocks, B, arm.hq, Hk, qL, kL, KB, scale, ref);
        try ctx.expectStats(math.compareBf16Bits(bout.payloadConstAs(u16), ref, 1.5e-2, 2e-2), arm.label);
    }
}

fn testHcPrefillNormMix(ctx: *Context) !void {
    const a = ctx.alloc();
    const B: usize = 1;
    const S: usize = 4;
    const HC: usize = 4;
    const H: usize = 256;
    const rows = B * S;
    const eps: f32 = 1e-6;

    var rng = math.Rng.init(0x04E4_0004);
    const x_bf = try a.alloc(u16, rows * HC * H);
    const w_bf = try a.alloc(u16, HC * H);
    const wo_bf = try a.alloc(u16, rows * H);
    const wi_bf = try a.alloc(u16, rows * HC);
    for (x_bf) |*v| v.* = rng.nextBf16(0.8);
    for (w_bf) |*v| v.* = rng.nextBf16(0.5);
    for (wo_bf) |*v| v.* = rng.nextBf16(0.5);
    for (wi_bf) |*v| v.* = rng.nextBf16(0.5);

    const bx = try ctx.allocInputSlice(u16, x_bf);
    defer bx.release();
    const bw = try ctx.allocInputSlice(u16, w_bf);
    defer bw.release();
    const bwo = try ctx.allocInputSlice(u16, wo_bf);
    defer bwo.release();
    const bwi = try ctx.allocInputSlice(u16, wi_bf);
    defer bwi.release();

    // 1. sushi_hc_prefill_norm (WR=0 and WR=1)
    const last_normed = try a.alloc(u16, rows * HC * H);
    for ([_]i32{ 0, 1 }) |wr| {
        const res = try ctx.resolveCatalog(
            "sushi_hc_prefill_norm",
            &.{
                .{ .name = "x", .dtype = .bfloat16 },
                .{ .name = "w", .dtype = .bfloat16 },
                .{ .name = "eps", .dtype = .float32, .scalar = true },
                .{ .name = "wo", .dtype = .bfloat16 },
                .{ .name = "wi", .dtype = .bfloat16 },
            },
            &.{ .bfloat16, .bfloat16 },
            &.{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "H", .value = .{ .int = @intCast(H) } },
                .{ .name = "HC", .value = .{ .int = @intCast(HC) } },
                .{ .name = "WR", .value = .{ .int = wr } },
            },
        );
        const pipe = try ctx.pipelineFromResolved(&res);
        defer pipe.release();

        const b_normed = try ctx.allocOutput(rows * HC * H * @sizeOf(u16));
        defer b_normed.release();
        const b_stream = try ctx.allocOutput((if (wr != 0) rows * HC * H else 1) * @sizeOf(u16));
        defer b_stream.release();

        const pass = ctx.dev.begin();
        pass.pipeline(pipe);
        Context.bindBuffer(pass, bx, 0);
        Context.bindBuffer(pass, bw, 1);
        pass.constant(eps, 2);
        Context.bindBuffer(pass, bwo, 3);
        Context.bindBuffer(pass, bwi, 4);
        Context.bindBuffer(pass, b_normed, 5);
        Context.bindBuffer(pass, b_stream, 6);
        pass.dispatchGroups(.{ .x = rows * HC, .y = 1, .z = 1 }, .{ .x = H / 4, .y = 1, .z = 1 });
        _ = try ctx.commitAndVerify(pass, &.{ bx, bw, bwo, bwi, b_normed, b_stream });

        // CPU reference matching hc_prefill_norm.metal statement for statement.
        const ref_normed = try a.alloc(f32, rows * HC * H);
        const ref_stream = try a.alloc(u16, rows * HC * H);
        for (0..rows * HC) |row| {
            const tok = row / HC;
            const hc_i = row % HC;
            var acc: f32 = 0.0;
            const inj = math.bf16BitsToF32(wi_bf[tok * HC + hc_i]);
            for (0..H) |c| {
                var xv = math.bf16BitsToF32(x_bf[row * H + c]);
                if (wr != 0) {
                    const delta = math.roundBf16(math.bf16BitsToF32(wo_bf[tok * H + c]) * inj);
                    const sv = math.roundBf16(xv + delta);
                    ref_stream[row * H + c] = math.f32ToBf16Bits(sv);
                    xv = sv;
                }
                acc += xv * xv;
            }
            const inv = 1.0 / @sqrt(acc / @as(f32, @floatFromInt(H)) + eps);
            for (0..H) |c| {
                const xv = if (wr != 0) math.bf16BitsToF32(ref_stream[row * H + c]) else math.bf16BitsToF32(x_bf[row * H + c]);
                ref_normed[row * H + c] = math.roundBf16(math.roundBf16(xv * inv) * math.bf16BitsToF32(w_bf[hc_i * H + c]));
            }
        }
        try ctx.expectStats(math.compareBf16Bits(b_normed.payloadConstAs(u16), ref_normed, 1e-2, 1.5e-2), "hc_prefill_norm normed");
        if (wr != 0) {
            try ctx.expectEqualBytes(std.mem.sliceAsBytes(b_stream.payloadConstAs(u16)), std.mem.sliceAsBytes(ref_stream), "hc_prefill_norm stream WR=1 exact");
            @memcpy(last_normed, b_normed.payloadConstAs(u16));
        }
    }

    // 2. sushi_hc_prefill_mix with exact 65536-entry bf16 sigmoid LUT.
    const up_bf = try a.alloc(u16, rows * HC * H);
    for (up_bf) |*v| v.* = rng.nextBf16(1.5);
    const sigtab = try a.alloc(u16, 65536);
    for (0..65536) |bits| sigtab[bits] = bf16SigmoidExact(@intCast(bits));

    const b_up = try ctx.allocInputSlice(u16, up_bf);
    defer b_up.release();
    const b_norm_in = try ctx.allocInputSlice(u16, last_normed);
    defer b_norm_in.release();
    const b_sig = try ctx.allocInputSlice(u16, sigtab);
    defer b_sig.release();
    const b_mix_out = try ctx.allocOutput(rows * H * @sizeOf(u16));
    defer b_mix_out.release();

    const mix_res = try ctx.resolveCatalog(
        "sushi_hc_prefill_mix",
        &.{
            .{ .name = "up", .dtype = .bfloat16 },
            .{ .name = "normed", .dtype = .bfloat16 },
            .{ .name = "sigtab", .dtype = .bfloat16 },
            .{ .name = "rows", .dtype = .int32, .scalar = true },
        },
        &.{.bfloat16},
        &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "HC", .value = .{ .int = @intCast(HC) } },
            .{ .name = "H", .value = .{ .int = @intCast(H) } },
        },
    );
    const mix_pipe = try ctx.pipelineFromResolved(&mix_res);
    defer mix_pipe.release();

    const pass = ctx.dev.begin();
    pass.pipeline(mix_pipe);
    Context.bindBuffer(pass, b_up, 0);
    Context.bindBuffer(pass, b_norm_in, 1);
    Context.bindBuffer(pass, b_sig, 2);
    pass.constant(@as(i32, @intCast(rows)), 3);
    Context.bindBuffer(pass, b_mix_out, 4);
    pass.dispatch(.{ .x = rows * H, .y = 1, .z = 1 }, .{ .x = 256, .y = 1, .z = 1 });
    _ = try ctx.commitAndVerify(pass, &.{ b_up, b_norm_in, b_sig, b_mix_out });

    const ref_mix = try a.alloc(u16, rows * H);
    const inv_hc = math.roundBf16(1.0 / @as(f32, @floatFromInt(HC)));
    for (0..rows) |r| {
        for (0..H) |c| {
            var val: f32 = 0.0;
            for (0..HC) |hc_i| {
                const off = (r * HC + hc_i) * H + c;
                const sig = math.bf16BitsToF32(sigtab[up_bf[off]]);
                const prod = math.roundBf16(sig * math.bf16BitsToF32(last_normed[off]));
                val = if (hc_i == 0) prod else math.roundBf16(prod + val);
            }
            ref_mix[r * H + c] = math.f32ToBf16Bits(val * inv_hc);
        }
    }
    try ctx.expectEqualBytes(std.mem.sliceAsBytes(b_mix_out.payloadConstAs(u16)), std.mem.sliceAsBytes(ref_mix), "hc_prefill_mix bit-exact");
}

pub const cases = [_]h.TestCase{
    .{ .suite = "qwen4", .name = "qwen4/gdn_decode_recur", .run = testGdnDecodeRecur },
    .{ .suite = "qwen4", .name = "qwen4/gdn_pipelined_tb12", .run = testGdnPipelinedTb12 },
    .{ .suite = "qwen4", .name = "qwen4/qsa_nax_precise", .run = testQsaNaxPrecise },
    .{ .suite = "qwen4", .name = "qwen4/hc_prefill_norm_mix", .run = testHcPrefillNormMix },
};

pub const suite: h.SuiteSpec = .{
    .name = "qwen4",
    .description = "Qwen4 GDN decode recur, TB=12 pipelined prefill, NAX QSA gather, and HC prefill norm/mix",
    .cases = &cases,
};
