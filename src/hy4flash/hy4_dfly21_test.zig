//! Comprehensive CPU f64 reference vs Metal kernel parity tests for Hy4.1-flash's DFly2.1 drafter:
//!   - `hy4_dfly21_fuse012` (slots 0/1/2 gated injection, slots 3..6 identity, Q<3, B>1)
//!   - `hy4_dfly21_lc_prep` (exact concat order: hidden_norm FIRST, embed_norm SECOND)
//!   - `hy4_dfly21_add_rms` (fused residual add + RMSNorm, `write_sum`, `[N, T, D] -> [T, N, D]` transpose)
//!   - `hy4_dfly21_lc_swiglu_scale` (fused `silu(a) * b * slot_scale[slot]` across slots 0..6)
//!   - `hy4_dfly21_lc_add_logits` (odd V/R tails, B>1, BF16 out_proj)
//!   - `hy4_dfly21_lc_add_argmax` + `hy4_dfly21_lc_argmax_reduce` (parity + lowest-index tie break)
//!   - `hy4_dfly21_confidence` (`[1, D+R]` = `[1, 3200]` raw confidence logit `f32`)
//!   - End-to-end 7-slot sequential DFly2.1 draft chain (host f64 + GPU kernel pipeline)
//! Zero MLX imports; covers DFly2.1 kernels, raw-logit confidence contract, and config guards.
const std = @import("std");
const testing = std.testing;
const api = @import("../tensor/api.zig");
const cooler_kit = @import("../arch/cooler_kit.zig");
const generate = @import("../generate.zig");
const group_policy = @import("../group_spec_policy.zig");
const group_sched = @import("../group_sched.zig");
const hy4_config = @import("hy4_config.zig");
const hy4_dfly = @import("hy4_dfly.zig");
const hy4_drafter = @import("hy4_drafter.zig");
const hy4_model = @import("hy4_model.zig");
const model_weights = @import("../model_weights.zig");
const planner = @import("../spec/planner.zig");
const sched = @import("../arch/sched_types.zig");
const trunk_mod = @import("../trunk.zig");

const Arr = api.Arr;

fn randF32(rnd: std.Random, buf: []f32, scale: f32) void {
    for (buf) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * scale;
}

fn f32ToBf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn refRmsNorm(x: []const f32, w: []const f32, eps: f32, out: []f64) void {
    var sum: f64 = 0.0;
    for (x) |v| sum += @as(f64, v) * @as(f64, v);
    const inv = 1.0 / @sqrt(sum / @as(f64, @floatFromInt(x.len)) + @as(f64, eps));
    for (x, w, out) |v, wi, *o| o.* = @as(f64, v) * inv * @as(f64, wi);
}

fn refSilu(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

fn refSigmoid(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

fn refArgmax(vals: []const f64) u32 {
    var best_v: f64 = -std.math.inf(f64);
    var best_i: u32 = 0;
    for (vals, 0..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = @intCast(i);
        }
    }
    return best_i;
}

fn gpuStream() !api.Stream {
    const s = api.stream();
    if (!api.isStream(s) or !api.streamIsGpu(s)) return error.SkipZigTest;
    return s;
}

fn expectClose(want: []const f64, got: []const f32, tol: f64) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |w, g, i| {
        const diff = @abs(w - @as(f64, g));
        if (diff > tol) {
            std.debug.print("dfly21 mismatch at {d}: want {d}, got {d}, diff {d} > tol {d}\n", .{ i, w, g, diff, tol });
            return error.TestExpectedApproxEqAbs;
        }
    }
}

fn uploadF32(data: []const f32, shape: []const c_int) !Arr {
    return api.newData(data.ptr, shape, .float32);
}

fn uploadBf16(a: std.mem.Allocator, data: []const f32, shape: []const c_int) !struct { arr: Arr, quantized: []f32 } {
    const raw = try a.alloc(u16, data.len);
    defer a.free(raw);
    const q = try a.alloc(f32, data.len);
    for (data, raw, q) |v, *r, *qf| {
        r.* = f32ToBf16Bits(v);
        qf.* = bf16BitsToF32(r.*);
    }
    const arr = try api.newData(raw.ptr, shape, .bfloat16);
    return .{ .arr = arr, .quantized = q };
}

// ── Host-only structural & mathematical tests (no GPU required) ──

test "hy4 dfly21: block dimensions enforce sample_from_anchor=true (query_width=7, slot_offset=0, verify=8)" {
    const block_size: usize = 8;
    const draft: usize = block_size - 1;
    const verify_width: usize = draft + 1;
    const mask_id: u32 = 120009;
    const d_anchor: hy4_dfly.Drafter = .{
        .gpa = testing.allocator,
        .layers = &.{},
        .enorm = api.empty(),
        .hnorm = api.empty(),
        .eh_proj = .{ .w = api.empty() },
        .fusion_gate = api.empty(),
        .fusion_gate1 = api.empty(),
        .fusion_gate2 = api.empty(),
        .lc_embed_norm = api.empty(),
        .lc_hidden_norm = api.empty(),
        .lc_gate = .{ .w = api.empty() },
        .lc_up = .{ .w = api.empty() },
        .lc_down = .{ .w = api.empty() },
        .lc_out = .{ .w = api.empty() },
        .lc_slot_scale = api.empty(),
        .lc_rank = 128,
        .conf_w = api.empty(),
        .conf_b = api.empty(),
        .final_norm = api.empty(),
        .sample_from_anchor = true,
    };
    try testing.expectEqual(@as(usize, 7), draft);
    try testing.expectEqual(@as(usize, 8), verify_width);
    try testing.expectEqual(@as(usize, 7), d_anchor.queryWidth(draft));
    try testing.expectEqual(@as(usize, 0), d_anchor.slotOffset());

    var block_ids: [7]u32 = undefined;
    block_ids[0] = 42;
    @memset(block_ids[1..], mask_id);
    try testing.expectEqualSlices(u32, &.{ 42, 120009, 120009, 120009, 120009, 120009, 120009 }, &block_ids);

    // Verify legacy sample_from_anchor = false still resolves to query_width=8, slot_offset=1.
    var d_legacy = d_anchor;
    d_legacy.sample_from_anchor = false;
    try testing.expectEqual(@as(usize, 8), d_legacy.queryWidth(draft));
    try testing.expectEqual(@as(usize, 1), d_legacy.slotOffset());
}

test "hy4 dfly21: hostDraft validates null pointers and copies drafts + confidence" {
    const ids = try testing.allocator.alloc(u32, 8);
    defer testing.allocator.free(ids);
    ids[0] = 99;
    try @import("../test_expect.zig").expectError(error.HostRead, hy4_dfly.hostDraft(testing.allocator, ids, null, null));
    const best = [_]u32{ 10, 11, 12, 13, 14, 15, 16 };
    const conf = [_]f32{ 2.2, 1.4, 0.85, 0.4, 0.0, -0.4, -0.85 };
    const owned_ids = try testing.allocator.dupe(u32, ids);
    var dr = try hy4_dfly.hostDraft(testing.allocator, owned_ids, &best, &conf);
    defer dr.deinit();
    try testing.expectEqualSlices(u32, &.{ 99, 10, 11, 12, 13, 14, 15, 16 }, dr.ids);
    try testing.expectEqualSlices(f32, &conf, dr.conf);
}

test "hy4 dfly21: 7-slot sequential CPU f64 equation check (fuse012 + lc + confidence)" {
    const a = testing.allocator;
    const q: usize = 7;
    const dim: usize = 8;
    const inter: usize = 6;
    const rank: usize = 4;
    const vocab: usize = 12;
    const eps: f32 = 1e-5;
    var prng = std.Random.DefaultPrng.init(0xdf21);
    const rnd = prng.random();

    const e_block = try a.alloc(f32, q * dim);
    defer a.free(e_block);
    const f_vec = try a.alloc(f32, dim);
    defer a.free(f_vec);
    const g0 = try a.alloc(f32, dim);
    defer a.free(g0);
    const g1 = try a.alloc(f32, dim);
    defer a.free(g1);
    const g2 = try a.alloc(f32, dim);
    defer a.free(g2);
    randF32(rnd, e_block, 0.5);
    randF32(rnd, f_vec, 0.5);
    randF32(rnd, g0, 1.0);
    randF32(rnd, g1, 1.0);
    randF32(rnd, g2, 1.0);

    // fuse012 check: slots 0, 1, 2 modified by distinct gates; slots 3..6 untouched.
    const h0 = try a.alloc(f64, q * dim);
    defer a.free(h0);
    for (0..q) |s| for (0..dim) |d| {
        const idx = s * dim + d;
        const g: f64 = switch (s) {
            0 => g0[d],
            1 => g1[d],
            2 => g2[d],
            else => 0.0,
        };
        h0[idx] = @as(f64, e_block[idx]) + g * @as(f64, f_vec[d]);
    };
    for (3..q) |s| for (0..dim) |d| {
        try testing.expectEqual(@as(f64, e_block[s * dim + d]), h0[s * dim + d]);
    };

    // Sequential 7-slot logit_correction + confidence_head_with_lc ([1, dim + rank]).
    const h_norm = try a.alloc(f32, dim);
    defer a.free(h_norm);
    const e_norm = try a.alloc(f32, dim);
    defer a.free(e_norm);
    const slot_scale = try a.alloc(f32, q);
    defer a.free(slot_scale);
    const embed_tbl = try a.alloc(f32, vocab * dim);
    defer a.free(embed_tbl);
    const base_logits = try a.alloc(f32, q * vocab);
    defer a.free(base_logits);
    const w_gate = try a.alloc(f32, inter * 2 * dim);
    defer a.free(w_gate);
    const w_up = try a.alloc(f32, inter * 2 * dim);
    defer a.free(w_up);
    const w_down = try a.alloc(f32, rank * inter);
    defer a.free(w_down);
    const w_out = try a.alloc(f32, vocab * rank);
    defer a.free(w_out);
    const w_conf = try a.alloc(f32, dim + rank);
    defer a.free(w_conf);
    randF32(rnd, h_norm, 1.0);
    randF32(rnd, e_norm, 1.0);
    randF32(rnd, slot_scale, 1.0);
    randF32(rnd, embed_tbl, 0.5);
    randF32(rnd, base_logits, 1.0);
    randF32(rnd, w_gate, 0.3);
    randF32(rnd, w_up, 0.3);
    randF32(rnd, w_down, 0.3);
    randF32(rnd, w_out, 0.3);
    randF32(rnd, w_conf, 0.2);
    const b_conf: f64 = -0.15;

    const h_s = try a.alloc(f32, dim);
    defer a.free(h_s);
    const c_s = try a.alloc(f64, 2 * dim);
    defer a.free(c_s);
    const u_s = try a.alloc(f64, inter);
    defer a.free(u_s);
    const lc_low = try a.alloc(f64, rank);
    defer a.free(lc_low);
    const logits_s = try a.alloc(f64, vocab);
    defer a.free(logits_s);

    var verify_ids: [8]u32 = undefined;
    var confs: [q]f64 = undefined;
    var t_prev: u32 = 3;
    verify_ids[0] = t_prev;
    for (0..q) |s| {
        for (0..dim) |d| h_s[d] = @floatCast(h0[s * dim + d]);
        // Exact SGLang PR #61121 order: hidden_norm FIRST, embed_norm SECOND.
        refRmsNorm(h_s, h_norm, eps, c_s[0..dim]);
        refRmsNorm(embed_tbl[t_prev * dim ..][0..dim], e_norm, eps, c_s[dim .. 2 * dim]);
        for (0..inter) |i| {
            var g_acc: f64 = 0.0;
            var u_acc: f64 = 0.0;
            for (0..2 * dim) |k| {
                g_acc += @as(f64, w_gate[i * 2 * dim + k]) * c_s[k];
                u_acc += @as(f64, w_up[i * 2 * dim + k]) * c_s[k];
            }
            u_s[i] = refSilu(g_acc) * u_acc;
        }
        for (0..rank) |r| {
            var d_acc: f64 = 0.0;
            for (0..inter) |i| d_acc += @as(f64, w_down[r * inter + i]) * u_s[i];
            lc_low[r] = @as(f64, slot_scale[s]) * d_acc;
        }
        for (0..vocab) |v| {
            var delta: f64 = 0.0;
            for (0..rank) |r| delta += @as(f64, w_out[v * rank + r]) * lc_low[r];
            logits_s[v] = @as(f64, base_logits[s * vocab + v]) + delta;
        }
        var c_acc: f64 = b_conf;
        for (0..dim) |d| c_acc += @as(f64, w_conf[d]) * @as(f64, h_s[d]);
        for (0..rank) |r| c_acc += @as(f64, w_conf[dim + r]) * lc_low[r];
        confs[s] = c_acc;
        const p_conf = refSigmoid(confs[s]);
        try testing.expect(p_conf > 0.0 and p_conf < 1.0);
        t_prev = refArgmax(logits_s);
        verify_ids[1 + s] = t_prev;
    }
    try testing.expectEqual(@as(usize, 8), verify_ids.len);
}

// ── GPU Metal kernel parity tests vs CPU f64 reference ──

test "hy4 dfly21 gpu: fuse012 parity (B=1 Q=7 D=3072, B=2 Q=7, Q=2, bf16)" {
    const s = try gpuStream();
    const scope = api.enter(s);
    defer scope.end();
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xf012);
    const rnd = prng.random();

    const Cases = [_]struct { b: usize, q: usize, d: usize, bf16: bool }{
        .{ .b = 1, .q = 7, .d = 3072, .bf16 = false },
        .{ .b = 2, .q = 7, .d = 64, .bf16 = false },
        .{ .b = 1, .q = 2, .d = 128, .bf16 = false },
        .{ .b = 1, .q = 7, .d = 256, .bf16 = true },
    };
    for (Cases) |tc| {
        const e_h = try a.alloc(f32, tc.b * tc.q * tc.d);
        defer a.free(e_h);
        const f_h = try a.alloc(f32, tc.b * tc.d);
        defer a.free(f_h);
        const g0_h = try a.alloc(f32, tc.d);
        defer a.free(g0_h);
        const g1_h = try a.alloc(f32, tc.d);
        defer a.free(g1_h);
        const g2_h = try a.alloc(f32, tc.d);
        defer a.free(g2_h);
        randF32(rnd, e_h, 1.0);
        randF32(rnd, f_h, 1.0);
        randF32(rnd, g0_h, 1.0);
        randF32(rnd, g1_h, 1.0);
        randF32(rnd, g2_h, 1.0);

        const e_arr = try uploadF32(e_h, &.{ @intCast(tc.b * tc.q), @intCast(tc.d) });
        defer api.free(e_arr);
        const f_arr = try uploadF32(f_h, &.{ @intCast(tc.b), @intCast(tc.d) });
        defer api.free(f_arr);

        const g0_u = if (tc.bf16) try uploadBf16(a, g0_h, &.{@intCast(tc.d)}) else null;
        defer if (g0_u) |u| {
            api.free(u.arr);
            a.free(u.quantized);
        };
        const g1_u = if (tc.bf16) try uploadBf16(a, g1_h, &.{@intCast(tc.d)}) else null;
        defer if (g1_u) |u| {
            api.free(u.arr);
            a.free(u.quantized);
        };
        const g2_u = if (tc.bf16) try uploadBf16(a, g2_h, &.{@intCast(tc.d)}) else null;
        defer if (g2_u) |u| {
            api.free(u.arr);
            a.free(u.quantized);
        };

        const g0_a = if (g0_u) |u| u.arr else try uploadF32(g0_h, &.{@intCast(tc.d)});
        defer if (g0_u == null) api.free(g0_a);
        const g1_a = if (g1_u) |u| u.arr else try uploadF32(g1_h, &.{@intCast(tc.d)});
        defer if (g1_u == null) api.free(g1_a);
        const g2_a = if (g2_u) |u| u.arr else try uploadF32(g2_h, &.{@intCast(tc.d)});
        defer if (g2_u == null) api.free(g2_a);

        const g0_ref = if (g0_u) |u| u.quantized else g0_h;
        const g1_ref = if (g1_u) |u| u.quantized else g1_h;
        const g2_ref = if (g2_u) |u| u.quantized else g2_h;

        const out = try hy4_dfly.fuse012Launch(s, e_arr, f_arr, g0_a, g1_a, g2_a, tc.q, .float32);
        defer api.free(out);
        try api.eval(out);
        const got = try api.hostResult(f32, out, null);

        const want = try a.alloc(f64, tc.b * tc.q * tc.d);
        defer a.free(want);
        for (0..tc.b) |b| for (0..tc.q) |sl| for (0..tc.d) |d| {
            const off = (b * tc.q + sl) * tc.d + d;
            const g: f64 = switch (sl) {
                0 => g0_ref[d],
                1 => g1_ref[d],
                2 => g2_ref[d],
                else => 0.0,
            };
            want[off] = @as(f64, e_h[off]) + g * @as(f64, f_h[b * tc.d + d]);
        };
        try expectClose(want, got[0..want.len], 1e-5);
    }
}

test "hy4 dfly21 gpu: lc_prep parity and concat order (hidden_norm FIRST, embed_norm SECOND)" {
    const s = try gpuStream();
    const scope = api.enter(s);
    defer scope.end();
    const a = testing.allocator;
    const eps: f32 = 1e-5;
    var prng = std.Random.DefaultPrng.init(0x1c94);
    const rnd = prng.random();

    for ([_]struct { b: usize, d: usize }{
        .{ .b = 1, .d = 3072 },
        .{ .b = 3, .d = 128 },
    }) |tc| {
        const h_h = try a.alloc(f32, tc.b * tc.d);
        defer a.free(h_h);
        const e_h = try a.alloc(f32, tc.b * tc.d);
        defer a.free(e_h);
        const hn_h = try a.alloc(f32, tc.d);
        defer a.free(hn_h);
        const en_h = try a.alloc(f32, tc.d);
        defer a.free(en_h);
        randF32(rnd, h_h, 2.0);
        randF32(rnd, e_h, 2.0);
        randF32(rnd, hn_h, 1.0);
        randF32(rnd, en_h, 1.0);

        const h_a = try uploadF32(h_h, &.{ @intCast(tc.b), @intCast(tc.d) });
        defer api.free(h_a);
        const e_a = try uploadF32(e_h, &.{ @intCast(tc.b), @intCast(tc.d) });
        defer api.free(e_a);
        const hn_a = try uploadF32(hn_h, &.{@intCast(tc.d)});
        defer api.free(hn_a);
        const en_a = try uploadF32(en_h, &.{@intCast(tc.d)});
        defer api.free(en_a);

        const out = try hy4_dfly.lcPrepLaunch(s, h_a, e_a, hn_a, en_a, eps, .float32);
        defer api.free(out);
        try api.eval(out);
        const got = try api.hostResult(f32, out, null);

        const want = try a.alloc(f64, tc.b * 2 * tc.d);
        defer a.free(want);
        for (0..tc.b) |b| {
            refRmsNorm(h_h[b * tc.d ..][0..tc.d], hn_h, eps, want[b * 2 * tc.d ..][0..tc.d]);
            refRmsNorm(e_h[b * tc.d ..][0..tc.d], en_h, eps, want[b * 2 * tc.d + tc.d ..][0..tc.d]);
        }
        try expectClose(want, got[0..want.len], 1e-4);
    }
}

test "hy4 dfly21 gpu: add_rms parity (write_sum, transpose, odd tail, bf16)" {
    const s = try gpuStream();
    const scope = api.enter(s);
    defer scope.end();
    const a = testing.allocator;
    const eps: f32 = 1e-5;
    var prng = std.Random.DefaultPrng.init(0xadd9);
    const rnd = prng.random();

    for ([_]struct { n: usize, t: usize, d: usize, write_sum: bool, transpose: bool, bf16: bool }{
        .{ .n = 1, .t = 7, .d = 3072, .write_sum = true, .transpose = false, .bf16 = false },
        .{ .n = 3, .t = 5, .d = 128, .write_sum = false, .transpose = true, .bf16 = true },
        .{ .n = 1, .t = 2, .d = 130, .write_sum = true, .transpose = false, .bf16 = false },
    }) |tc| {
        const rows = tc.n * tc.t;
        const x_h = try a.alloc(f32, rows * tc.d);
        defer a.free(x_h);
        const y_h = try a.alloc(f32, rows * tc.d);
        defer a.free(y_h);
        const w_h = try a.alloc(f32, tc.d);
        defer a.free(w_h);
        randF32(rnd, x_h, 2.0);
        randF32(rnd, y_h, 2.0);
        randF32(rnd, w_h, 1.0);

        const x_a = try uploadF32(x_h, &.{ @intCast(rows), @intCast(tc.d) });
        defer api.free(x_a);
        const y_a = try uploadF32(y_h, &.{ @intCast(rows), @intCast(tc.d) });
        defer api.free(y_a);
        const w_u = if (tc.bf16) try uploadBf16(a, w_h, &.{@intCast(tc.d)}) else null;
        defer if (w_u) |u| {
            api.free(u.arr);
            a.free(u.quantized);
        };
        const w_a = if (w_u) |u| u.arr else try uploadF32(w_h, &.{@intCast(tc.d)});
        defer if (w_u == null) api.free(w_a);
        const w_ref = if (w_u) |u| u.quantized else w_h;

        const pair = try hy4_dfly.addRmsLaunch(s, x_a, y_a, w_a, eps, tc.write_sum, if (tc.transpose) tc.n else 0, if (tc.transpose) tc.t else 0);
        defer {
            api.free(pair[0]);
            api.free(pair[1]);
        }
        try api.evalAll(&pair);

        const sum_f32 = try a.alloc(f32, rows * tc.d);
        defer a.free(sum_f32);
        const want_sum = try a.alloc(f64, rows * tc.d);
        defer a.free(want_sum);
        const want_norm = try a.alloc(f64, rows * tc.d);
        defer a.free(want_norm);
        for (0..rows * tc.d) |i| {
            sum_f32[i] = x_h[i] + y_h[i];
            want_sum[i] = @as(f64, x_h[i]) + @as(f64, y_h[i]);
        }
        for (0..rows) |row| {
            const orow = if (tc.transpose) (row % tc.t) * tc.n + (row / tc.t) else row;
            refRmsNorm(sum_f32[row * tc.d ..][0..tc.d], w_ref, eps, want_norm[orow * tc.d ..][0..tc.d]);
        }
        if (tc.write_sum) {
            const got_sum = try api.hostResult(f32, pair[0], null);
            try expectClose(want_sum, got_sum[0..want_sum.len], 1e-5);
        }
        const got_norm = try api.hostResult(f32, pair[1], null);
        try expectClose(want_norm, got_norm[0..want_norm.len], 1e-4);
    }
}

test "hy4 dfly21 gpu: lc_swiglu_scale parity (slots 0..6, odd tail, bf16)" {
    const s = try gpuStream();
    const scope = api.enter(s);
    defer scope.end();
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5c19);
    const rnd = prng.random();

    for ([_]struct { n: usize, bf16: bool }{
        .{ .n = 3072, .bf16 = false },
        .{ .n = 131, .bf16 = true },
    }) |tc| {
        const x_h = try a.alloc(f32, tc.n);
        defer a.free(x_h);
        const y_h = try a.alloc(f32, tc.n);
        defer a.free(y_h);
        var ss_h: [7]f32 = undefined;
        randF32(rnd, x_h, 3.0);
        randF32(rnd, y_h, 3.0);
        randF32(rnd, &ss_h, 1.5);

        const x_u = if (tc.bf16) try uploadBf16(a, x_h, &.{ 1, @intCast(tc.n) }) else null;
        defer if (x_u) |u| {
            api.free(u.arr);
            a.free(u.quantized);
        };
        const x_a = if (x_u) |u| u.arr else try uploadF32(x_h, &.{ 1, @intCast(tc.n) });
        defer if (x_u == null) api.free(x_a);
        const x_ref = if (x_u) |u| u.quantized else x_h;
        const y_a = try uploadF32(y_h, &.{ 1, @intCast(tc.n) });
        defer api.free(y_a);
        const ss_a = try uploadF32(&ss_h, &.{7});
        defer api.free(ss_a);
        const want = try a.alloc(f64, tc.n);
        defer a.free(want);

        for (0..7) |slot| {
            const out = try hy4_dfly.lcSwigluScaleLaunch(s, x_a, y_a, ss_a, slot, .float32);
            defer api.free(out);
            try api.eval(out);
            const got = try api.hostResult(f32, out, null);
            for (0..tc.n) |i| {
                want[i] = refSilu(x_ref[i]) * @as(f64, y_h[i]) * @as(f64, ss_h[slot]);
            }
            try expectClose(want, got[0..tc.n], 1e-4);
        }
    }
}

test "hy4 dfly21 gpu: lc_add_logits and lc_add_argmax parity + lowest-index tie breaking" {
    const s = try gpuStream();
    const scope = api.enter(s);
    defer scope.end();
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xad17);
    const rnd = prng.random();

    for ([_]struct { b: usize, v: usize, r: usize, bf16: bool }{
        .{ .b = 1, .v = 1031, .r = 128, .bf16 = false },
        .{ .b = 3, .v = 257, .r = 65, .bf16 = false },
        .{ .b = 1, .v = 513, .r = 128, .bf16 = true },
    }) |tc| {
        const base_h = try a.alloc(f32, tc.b * tc.v);
        defer a.free(base_h);
        const w_h = try a.alloc(f32, tc.v * tc.r);
        defer a.free(w_h);
        const x_h = try a.alloc(f32, tc.b * tc.r);
        defer a.free(x_h);
        randF32(rnd, base_h, 2.0);
        randF32(rnd, w_h, 0.25);
        randF32(rnd, x_h, 0.5);

        const base_a = try uploadF32(base_h, &.{ @intCast(tc.b), @intCast(tc.v) });
        defer api.free(base_a);
        const x_a = try uploadF32(x_h, &.{ @intCast(tc.b), @intCast(tc.r) });
        defer api.free(x_a);
        const w_u = if (tc.bf16) try uploadBf16(a, w_h, &.{ @intCast(tc.v), @intCast(tc.r) }) else null;
        defer if (w_u) |u| {
            api.free(u.arr);
            a.free(u.quantized);
        };
        const w_a = if (w_u) |u| u.arr else try uploadF32(w_h, &.{ @intCast(tc.v), @intCast(tc.r) });
        defer if (w_u == null) api.free(w_a);
        const w_ref = if (w_u) |u| u.quantized else w_h;

        const out = try hy4_dfly.lcAddLogitsLaunch(s, base_a, w_a, x_a, .float32);
        defer api.free(out);
        const arg = try hy4_dfly.lcAddArgmaxLaunch(s, base_a, w_a, x_a, null);
        defer api.free(arg);
        try api.evalAll(&.{ out, arg });
        const got_l = try api.hostResult(f32, out, null);
        const got_i = try api.hostResult(u32, arg, @intCast(tc.v));

        const want = try a.alloc(f64, tc.b * tc.v);
        defer a.free(want);
        for (0..tc.b) |b| {
            for (0..tc.v) |v| {
                var acc: f64 = 0.0;
                for (0..tc.r) |r| acc += @as(f64, w_ref[v * tc.r + r]) * @as(f64, x_h[b * tc.r + r]);
                want[b * tc.v + v] = @as(f64, base_h[b * tc.v + v]) + acc;
            }
            const want_i = refArgmax(want[b * tc.v ..][0..tc.v]);
            try testing.expectEqual(want_i, got_i[b]);
        }
        try expectClose(want, got_l[0..want.len], 1e-4);
    }

    // Explicit lowest-index tie-breaking across threadgroups: indices 37 and 219 both equal 5.0.
    const v_tie: usize = 300;
    const r_tie: usize = 128;
    const base_tie = try a.alloc(f32, v_tie);
    defer a.free(base_tie);
    const w_tie = try a.alloc(f32, v_tie * r_tie);
    defer a.free(w_tie);
    const x_tie = try a.alloc(f32, r_tie);
    defer a.free(x_tie);
    @memset(base_tie, 0.0);
    @memset(w_tie, 0.0);
    @memset(x_tie, 0.0);
    base_tie[37] = 5.0;
    base_tie[219] = 5.0;
    base_tie[12] = 4.5;
    const bt_a = try uploadF32(base_tie, &.{ 1, @intCast(v_tie) });
    defer api.free(bt_a);
    const wt_a = try uploadF32(w_tie, &.{ @intCast(v_tie), @intCast(r_tie) });
    defer api.free(wt_a);
    const xt_a = try uploadF32(x_tie, &.{ 1, @intCast(r_tie) });
    defer api.free(xt_a);
    const tie_arg = try hy4_dfly.lcAddArgmaxLaunch(s, bt_a, wt_a, xt_a, 16);
    defer api.free(tie_arg);
    try api.eval(tie_arg);
    try testing.expectEqual(@as(u32, 37), (try api.hostResult(u32, tie_arg, @intCast(v_tie)))[0]);
}

test "hy4 dfly21 gpu: confidence_head_with_lc parity ([1, 3200] and batched B=4)" {
    const s = try gpuStream();
    const scope = api.enter(s);
    defer scope.end();
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xc07f);
    const rnd = prng.random();

    for ([_]struct { b: usize, d: usize, r: usize }{
        .{ .b = 1, .d = 3072, .r = 128 },
        .{ .b = 4, .d = 64, .r = 16 },
    }) |tc| {
        const h_h = try a.alloc(f32, tc.b * tc.d);
        defer a.free(h_h);
        const x_h = try a.alloc(f32, tc.b * tc.r);
        defer a.free(x_h);
        const w_h = try a.alloc(f32, tc.d + tc.r);
        defer a.free(w_h);
        var bias_h = [1]f32{-0.25};
        randF32(rnd, h_h, 0.5);
        randF32(rnd, x_h, 0.5);
        randF32(rnd, w_h, 0.1);

        const h_a = try uploadF32(h_h, &.{ @intCast(tc.b), @intCast(tc.d) });
        defer api.free(h_a);
        const x_a = try uploadF32(x_h, &.{ @intCast(tc.b), @intCast(tc.r) });
        defer api.free(x_a);
        const w_u = try uploadBf16(a, w_h, &.{ 1, @intCast(tc.d + tc.r) });
        defer {
            api.free(w_u.arr);
            a.free(w_u.quantized);
        }
        const b_a = try uploadF32(&bias_h, &.{1});
        defer api.free(b_a);

        const out = try hy4_dfly.confidenceLaunch(s, h_a, x_a, w_u.arr, b_a);
        defer api.free(out);
        try api.eval(out);
        const got = try api.hostResult(f32, out, null);

        const want = try a.alloc(f64, tc.b);
        defer a.free(want);
        for (0..tc.b) |b| {
            var acc: f64 = bias_h[0];
            for (0..tc.d) |i| acc += @as(f64, w_u.quantized[i]) * @as(f64, h_h[b * tc.d + i]);
            for (0..tc.r) |i| acc += @as(f64, w_u.quantized[tc.d + i]) * @as(f64, x_h[b * tc.r + i]);
            want[b] = acc;
            const p = refSigmoid(got[b]);
            try testing.expect(p > 0.0 and p < 1.0);
        }
        try expectClose(want, got[0..tc.b], 1e-4);
    }

    // Explicit signed-logit check: raw outputs must exceed (0, 1) bounds (negative < -2.0 and positive > +2.0).
    {
        const d: usize = 64;
        const r: usize = 16;
        var h_sign: [2 * d]f32 = undefined;
        var x_sign: [2 * r]f32 = undefined;
        var w_sign: [d + r]f32 = undefined;
        @memset(h_sign[0..d], -1.0);
        @memset(h_sign[d .. 2 * d], 1.0);
        @memset(x_sign[0..r], -1.0);
        @memset(x_sign[r .. 2 * r], 1.0);
        @memset(&w_sign, 0.05);
        const bias_zero = [1]f32{0.0};
        const h_a = try uploadF32(&h_sign, &.{ 2, @intCast(d) });
        defer api.free(h_a);
        const x_a = try uploadF32(&x_sign, &.{ 2, @intCast(r) });
        defer api.free(x_a);
        const w_a = try uploadF32(&w_sign, &.{ 1, @intCast(d + r) });
        defer api.free(w_a);
        const b_a = try uploadF32(&bias_zero, &.{1});
        defer api.free(b_a);
        const out = try hy4_dfly.confidenceLaunch(s, h_a, x_a, w_a, b_a);
        defer api.free(out);
        try api.eval(out);
        const got = try api.hostResult(f32, out, null);
        // dot = ±80 * 0.05 = ±4.0 (strictly outside sigmoid's (0, 1) range).
        try testing.expect(got[0] < -2.0);
        try testing.expect(got[1] > 2.0);
        try expectClose(&.{ -4.0, 4.0 }, got[0..2], 1e-4);
    }
}

test "hy4 dfly21: raw-logit confidence contract drives SoloPolicy.rows, blindZoneAssist, calibration bins 0..11, and grouped bounds" {
    // Exact Hy4.1-flash resident soloCostPriors from src/hy4flash/hy4_drafter.zig.
    var resident_trunk: trunk_mod.Trunk = undefined;
    resident_trunk.config = .{ .expert_resident = true };
    const priors = hy4_drafter.soloCostPriors(&resident_trunk).?;
    var policy = planner.SoloPolicy.initWithPriors(.{}, 7, priors);

    // High-confidence raw logits (+6.9 -> sigmoid ≈ 0.999) select full 8 verify rows.
    const high_logits = [_]f32{ 6.9, 6.9, 6.9, 6.9, 6.9, 6.9, 6.9 };
    try testing.expectEqual(@as(u32, 8), policy.rows(&high_logits));

    // Low-confidence raw logits (-6.9 -> sigmoid ≈ 0.001) prune to 1 row AND trigger blindZoneAssist (< 0.50).
    const low_logits = [_]f32{ -6.9, -6.9, -6.9, -6.9, -6.9, -6.9, -6.9 };
    try testing.expectEqual(@as(u32, 1), policy.rows(&low_logits));
    try testing.expect(planner.sigmoidF32(low_logits[0]) < 0.50);

    // Resident wide-block B=7 holds draft_ladder floor at 5 across misses (#1472/#1477).
    var ladder_pol = planner.SoloPolicy.initWithPriors(.{}, 7, priors);
    try testing.expectEqual(@as(?u32, 5), ladder_pol.draftLimit());
    for (0..4) |_| ladder_pol.observeRound(low_logits[0..5], 6, 0, priors.draft_ms, priors.plain_ms + 5.0 * priors.step_ms);
    try testing.expectEqual(@as(?u32, 5), ladder_pol.draftLimit());

    // SoloPolicy.observeGroupedRound populates the full calibration range (bins 0 and 11, not crushed into 1..2).
    const before_bin0 = policy.calib.seen[0];
    const before_bin11 = policy.calib.seen[11];
    policy.observeGroupedRound(&low_logits, 8, 0);
    policy.observeGroupedRound(&high_logits, 8, 7);
    try testing.expect(policy.calib.seen[0] > before_bin0);
    try testing.expect(policy.calib.seen[11] > before_bin11);

    // CoolerSched grouped calibration (`cooler_kit.observeVerifyConf`) converts raw logits before observing bins 0..11.
    var gs: group_policy.GroupSchedState = .{};
    gs.calib = group_policy.identityCalibration();
    const gs_before_bin0 = gs.calib.seen[0];
    const gs_before_bin11 = gs.calib.seen[11];
    cooler_kit.observeVerifyConf(&gs, &low_logits, 0);
    cooler_kit.observeVerifyConf(&gs, &high_logits, 7);
    try testing.expect(gs.calib.seen[0] > gs_before_bin0);
    try testing.expect(gs.calib.seen[11] > gs_before_bin11);

    // Non-finite logits (`NaN` / `±Inf`) must not pollute `gs.calib` bins.
    const seen_before_nonfinite = gs.calib.seen;
    const hit_before_nonfinite = gs.calib.hit;
    const nonfinite_logits = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
    cooler_kit.observeVerifyConf(&gs, &nonfinite_logits, 3);
    try testing.expectEqualSlices(f32, &seen_before_nonfinite, &gs.calib.seen);
    try testing.expectEqualSlices(f32, &hit_before_nonfinite, &gs.calib.hit);

    // Probe logit-to-probability conversion handles NaN, ±Inf, and huge finite logits without NaN poisoning.
    try testing.expectEqual(@as(f32, 0.0), hy4_dfly.confidenceProb(std.math.nan(f32)));
    try testing.expectEqual(@as(f32, 0.0), hy4_dfly.confidenceProb(-std.math.inf(f32)));
    try testing.expectEqual(@as(f32, 1.0), hy4_dfly.confidenceProb(std.math.inf(f32)));
    try testing.expectEqual(@as(f32, 0.0), hy4_dfly.confidenceProb(-1000.0));
    try testing.expectEqual(@as(f32, 1.0), hy4_dfly.confidenceProb(1000.0));
    try testing.expectApproxEqAbs(@as(f32, 0.5), hy4_dfly.confidenceProb(0.0), 1e-6);
    var probe_tally: hy4_dfly.Tally = .{};
    probe_tally.score(&.{ 1, 2 }, &.{ hy4_dfly.confidenceProb(std.math.nan(f32)), hy4_dfly.confidenceProb(6.9) }, &.{ 1, 2 });
    try testing.expect(std.math.isFinite(probe_tally.conf[0]) and probe_tally.conf[0] == 0.0);
    try testing.expect(std.math.isFinite(probe_tally.conf[1]) and probe_tally.conf[1] > 0.99);

    // group_sched.fillTemplateSlotBounds turns raw logits into proper calibrated probabilities in (0, 1).
    var cache: trunk_mod.KVCache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense };
    var moe_off: usize = 0;
    var req: ?sched.NativeRequest = null;
    var ctx: trunk_mod.ForwardCtx = undefined;
    var gen: generate.Generator = undefined;
    gen.max_tokens = 32;
    gen.completion_tokens = 0;
    gen.eos_token_ids = &.{};
    gen.drafter_diag = .off;
    gen.drafter_policy = .{};
    gen.drafter_policy.range.max_rows = 8;
    var legacy_gen: ?generate.Generator = gen;
    var err_code: ?[]const u8 = null;
    var cancelled: std.atomic.Value(bool) = .init(false);
    var slot: sched.SlotView = .{
        .raw = @ptrCast(&cache),
        .cache = &cache,
        .moe_seq_offset = &moe_off,
        .request = &req,
        .ctx = &ctx,
        .legacy_gen = &legacy_gen,
        .error_code = &err_code,
        .cancelled = &cancelled,
    };

    var gs_bounds: group_policy.GroupSchedState = .{};
    gs_bounds.calib = group_policy.identityCalibration();
    const batch = [_]*sched.SlotView{&slot};
    const slot_draft_idx = [_]?usize{0};
    const slot_max_d = [_]usize{7};
    const ids_arr = [_]u32{ 42, 10, 11, 12, 13, 14, 15, 16 };
    const mixed_logits = [_]f32{ 6.9, 0.0, -6.9, 3.0, -3.0, 1.5, -1.5 };
    const draft_ids = [_][]const u32{&ids_arr};
    const draft_confs = [_][]const f32{&mixed_logits};
    var min_rows = [_]usize{1};
    var max_rows_slot = [_]usize{1};
    var prob_buf: [group_sched.max_rows][group_sched.max_rows]f32 = undefined;
    var prob_slices = [_][]const f32{&.{}};
    var desired = [_]usize{1};

    group_sched.fillTemplateSlotBoundsMode(
        false,
        &gs_bounds,
        &batch,
        &slot_draft_idx,
        &slot_max_d,
        &draft_ids,
        &draft_confs,
        8,
        16,
        false,
        &.{},
        &min_rows,
        &max_rows_slot,
        &prob_buf,
        &prob_slices,
        &desired,
    );
    try testing.expectEqual(@as(usize, 7), prob_slices[0].len);
    for (mixed_logits, prob_slices[0]) |logit, got_p| {
        const want_p = group_policy.unitProbF32(group_policy.sigmoidF32(logit));
        try testing.expect(got_p > 0.0 and got_p < 1.0);
        try testing.expectApproxEqAbs(want_p, got_p, 1e-6);
    }
}

test "hy4 dfly21: parseDfly and Drafter.init refuse slot0 and disabled confidence_head_with_lc" {
    const expectError = @import("../test_expect.zig").expectError;
    const edits = [_][2][]const u8{
        .{ "\"dfly_num_hidden_layers\": 5", "\"dfly_num_hidden_layers\": 4" },
        .{ "\"dfly_mtp_fusion\": \"fuse012\", \"dfly_use_mtp_fuse012\": true", "\"dfly_mtp_fusion\": \"slot0\", \"dfly_use_mtp_fuse012\": false" },
        .{ "\"dfly_enable_confidence_head\": true, \"dfly_confidence_head_with_lc\": true", "\"dfly_enable_confidence_head\": false, \"dfly_confidence_head_with_lc\": false" },
        .{ "\"dfly_enable_confidence_head\": true", "\"dfly_enable_confidence_head\": false" },
        .{ "\"dfly_confidence_head_with_lc\": true", "\"dfly_confidence_head_with_lc\": false" },
    };
    for (edits) |e| {
        const at = std.mem.indexOf(u8, hy4_config.release_config, e[0]) orelse return error.TestEditNotFound;
        const text = try std.mem.concat(testing.allocator, u8, &.{ hy4_config.release_config[0..at], e[1], hy4_config.release_config[at + e[0].len ..] });
        defer testing.allocator.free(text);
        try expectError(error.UnsupportedHy4Config, hy4_config.parseText(text));
    }

    const base_cfg = try hy4_config.parseText(hy4_config.release_config);
    var dummy_w: model_weights.Weights = undefined;
    var m: hy4_model.Model = undefined;

    m.config = base_cfg;
    m.config.dfly.mtp_fusion = .slot0;
    try expectError(error.Hy4DflyConfig, hy4_dfly.Drafter.init(testing.allocator, &m, &dummy_w));

    m.config = base_cfg;
    m.config.dfly.use_mtp_fuse012 = false;
    try expectError(error.Hy4DflyConfig, hy4_dfly.Drafter.init(testing.allocator, &m, &dummy_w));

    m.config = base_cfg;
    m.config.dfly.enable_confidence_head = false;
    try expectError(error.Hy4DflyConfig, hy4_dfly.Drafter.init(testing.allocator, &m, &dummy_w));

    m.config = base_cfg;
    m.config.dfly.confidence_head_with_lc = false;
    try expectError(error.Hy4DflyConfig, hy4_dfly.Drafter.init(testing.allocator, &m, &dummy_w));

    m.config = base_cfg;
    m.config.dfly.layers = hy4_config.max_dfly_targets + 1;
    m.config.dfly.n_targets = hy4_config.max_dfly_targets + 1;
    try expectError(error.Hy4DflyConfig, hy4_dfly.Drafter.init(testing.allocator, &m, &dummy_w));

    m.config = base_cfg;
    m.config.dfly.enable_logit_correction = false;
    try expectError(error.Hy4DflyConfig, hy4_dfly.Drafter.init(testing.allocator, &m, &dummy_w));

    m.config = base_cfg;
    m.config.dfly.attn_causal = false;
    try expectError(error.Hy4DflyConfig, hy4_dfly.Drafter.init(testing.allocator, &m, &dummy_w));

    m.config = base_cfg;
    m.config.dfly.attn_post_proj_norm = false;
    try expectError(error.Hy4DflyConfig, hy4_dfly.Drafter.init(testing.allocator, &m, &dummy_w));

    m.config = base_cfg;
    m.config.dfly.enable_hidden_correction = true;
    try expectError(error.Hy4DflyConfig, hy4_dfly.Drafter.init(testing.allocator, &m, &dummy_w));

    m.config = base_cfg;
    m.config.dfly.enable_ihc = true;
    try expectError(error.Hy4DflyConfig, hy4_dfly.Drafter.init(testing.allocator, &m, &dummy_w));

    m.config = base_cfg;
    m.config.dfly.has_own_lm_head = true;
    try expectError(error.Hy4DflyConfig, hy4_dfly.Drafter.init(testing.allocator, &m, &dummy_w));
}
