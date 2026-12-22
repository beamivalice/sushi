//! GPU parity tests comparing `tune_nax.zig` NAX Metal kernels against `tune_ops.zig` host references.
//! Separated from `tune_nax.zig` to keep `tune_nax -> tune_ops` acyclic.
const std = @import("std");
const testing = std.testing;
const metal_ctx = @import("../core/metal_ctx.zig");
const tune_nax = @import("tune_nax.zig");
const tune_ops = @import("tune_ops.zig");
const exl3 = @import("sushi_trellis");
const fmt = exl3.format;

fn fillRandF32(dst: []f32, seed: u64, scale: f32) void {
    var s = seed +% 0x9E3779B97F4A7C15;
    for (dst) |*v| {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const r = s *% 0x2545F4914F6CDD1D;
        const u: f32 = @as(f32, @floatFromInt(@as(u32, @truncate(r >> 40)))) / @as(f32, 1 << 24);
        v.* = (u * 2.0 - 1.0) * scale;
    }
}

fn fillRandF16(dst: []f16, seed: u64, scale: f32) void {
    var s = seed +% 0x9E3779B97F4A7C15;
    for (dst) |*v| {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const r = s *% 0x2545F4914F6CDD1D;
        const u: f32 = @as(f32, @floatFromInt(@as(u32, @truncate(r >> 40)))) / @as(f32, 1 << 24);
        v.* = @floatCast((u * 2.0 - 1.0) * scale);
    }
}

fn fillCodes(words: []u16, seed: usize) void {
    for (words, 0..) |*v, i| v.* = @truncate(i * 7919 + seed * 313 + 157);
}

fn expectClose(ref: []const f32, got: []const f32, atol: f32, rtol: f32) !void {
    try testing.expectEqual(ref.len, got.len);
    var max_err: f32 = 0;
    var worst_ref: f32 = 0;
    var worst_got: f32 = 0;
    var worst_i: usize = 0;
    for (ref, got, 0..) |r, g, i| {
        try testing.expect(std.math.isFinite(g));
        const err = @abs(r - g);
        const tol = atol + rtol * @abs(r);
        if (err > tol) {
            if (err > max_err) {
                max_err = err;
                worst_ref = r;
                worst_got = g;
                worst_i = i;
            }
        }
    }
    if (max_err > 0) {
        std.debug.print("\n[expectClose FAIL] idx={d} ref={d:.6} got={d:.6} abs_err={d:.6} (atol={d} rtol={d})\n", .{
            worst_i, worst_ref, worst_got, max_err, atol, rtol,
        });
        return error.TestExpectedApproxEqAbs;
    }
}

fn requireNax(ctx: *metal_ctx.Ctx) !void {
    if (!tune_nax.available(ctx)) return error.SkipZigTest;
}

test "tune_nax_gpu: stq_linear parity (pair1/spec1, pack/pair_major, nt=false/true, G=1/3)" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    try requireNax(ctx);
    try tune_nax.ensureCompiled(ctx);

    var cpu = try tune_ops.Ops.init(testing.allocator, null);
    defer cpu.deinit();

    const alloc = testing.allocator;
    const cases = [_]struct {
        cb: tune_ops.Codebook,
        order: fmt.TileOrder,
        n_hw: usize,
        m: usize,
        g: usize,
        it: usize,
        ot: usize,
    }{
        .{ .cb = .pair1, .order = .pack, .n_hw = 44, .m = 13, .g = 1, .it = 4, .ot = 6 },
        .{ .cb = .pair1, .order = .pair_major, .n_hw = 44, .m = 71, .g = 2, .it = 8, .ot = 6 },
        .{ .cb = .pair1, .order = .pack, .n_hw = 64, .m = 64, .g = 1, .it = 8, .ot = 8 },
        .{ .cb = .spec1, .order = .pack, .n_hw = 48, .m = 19, .g = 1, .it = 4, .ot = 6 },
        .{ .cb = .spec1, .order = .pair_major, .n_hw = 32, .m = 67, .g = 3, .it = 6, .ot = 4 },
    };

    for (cases, 0..) |tc, ci| {
        const bank = tune_ops.Bank{
            .experts = tc.g,
            .it = tc.it,
            .ot = tc.ot,
            .n = tc.n_hw,
            .order = tc.order,
        };
        const in_dim = tc.it * 16;
        const out_dim = tc.ot * 16;
        const words = try alloc.alloc(u16, tc.g * tc.it * tc.ot * tc.n_hw);
        defer alloc.free(words);
        fillCodes(words, ci + 1);
        const codes = tune_ops.Codes{ .words = words, .bank = bank, .codebook = tc.cb };
        const spec = try tune_nax.stqDecodeSpec(codes);

        const a_f16 = try alloc.alloc(f16, tc.g * in_dim * out_dim);
        defer alloc.free(a_f16);
        if (tc.cb == .pair1) try cpu.decodePair1Inner(words, a_f16, bank) else try cpu.decodeSpec1Inner(words, a_f16, bank);

        for ([_]bool{ false, true }) |nt| {
            const k = if (nt) out_dim else in_dim;
            const n = if (nt) in_dim else out_dim;
            const x = try alloc.alloc(f16, tc.m * tc.g * k);
            defer alloc.free(x);
            fillRandF16(x, ci * 13 + @intFromBool(nt) + 1, 0.5);

            const ref = try alloc.alloc(f32, tc.m * tc.g * n);
            defer alloc.free(ref);
            for (0..tc.m) |r| {
                for (0..tc.g) |g| {
                    const xr = x[(r * tc.g + g) * k ..][0..k];
                    const ab = a_f16[g * in_dim * out_dim ..];
                    for (0..n) |c| {
                        var acc: f32 = 0;
                        for (0..k) |j| {
                            const w = if (nt) ab[c * out_dim + j] else ab[j * out_dim + c];
                            acc += @as(f32, xr[j]) * @as(f32, w);
                        }
                        ref[(r * tc.g + g) * n + c] = acc;
                    }
                }
            }

            const e_x = try ctx.acquirePooled(x.len * @sizeOf(f16));
            defer ctx.releasePooled(e_x);
            const e_c = try ctx.acquirePooled(words.len * @sizeOf(u16));
            defer ctx.releasePooled(e_c);
            const e_y = try ctx.acquirePooled(ref.len * @sizeOf(f32));
            defer ctx.releasePooled(e_y);
            @memcpy(e_x.buf.bytes()[0 .. x.len * @sizeOf(f16)], std.mem.sliceAsBytes(x));
            @memcpy(e_c.buf.bytes()[0 .. words.len * @sizeOf(u16)], std.mem.sliceAsBytes(words));

            const pass = ctx.begin();
            try tune_nax.encodeStqLinear(ctx, pass, .{ .buffer = e_x.buf, .offset = 0 }, .{ .buffer = e_c.buf, .offset = 0 }, .{ .buffer = e_y.buf, .offset = 0 }, spec, tc.m, tc.g, nt);
            try pass.commit().wait();

            const got = try alloc.alloc(f32, ref.len);
            defer alloc.free(got);
            @memcpy(std.mem.sliceAsBytes(got), e_y.buf.bytes()[0 .. ref.len * @sizeOf(f32)]);
            try expectClose(ref, got, 1e-3, 1e-3);
        }
    }
}

test "tune_nax_gpu: stq_ragged parity (empty experts, variable rows, expert_ids remap, bm=32/64)" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    try requireNax(ctx);
    try tune_nax.ensureCompiled(ctx);

    var cpu = try tune_ops.Ops.init(testing.allocator, null);
    defer cpu.deinit();

    const alloc = testing.allocator;
    const total_e: usize = 10;
    const it: usize = 8;
    const ot: usize = 6;
    const in_dim = it * 16;
    const out_dim = ot * 16;

    const expert_ids = [_]u32{ 1, 3, 5, 6, 8 };
    const counts_cases = [_][5]u32{
        .{ 3, 17, 1, 32, 19 },
        .{ 0, 65, 13, 128, 7 },
    };

    for ([_]tune_ops.Codebook{ .pair1, .spec1 }) |cb| {
        for ([_]fmt.TileOrder{ .pack, .pair_major }) |order| {
            const n_hw: usize = if (cb == .pair1) 44 else 48;
            const bank = tune_ops.Bank{
                .experts = total_e,
                .it = it,
                .ot = ot,
                .n = n_hw,
                .order = order,
            };
            const words = try alloc.alloc(u16, total_e * it * ot * n_hw);
            defer alloc.free(words);
            fillCodes(words, @as(usize, @backingInt(cb)) * 7 + @as(usize, @backingInt(order)) + 3);
            const codes = tune_ops.Codes{ .words = words, .bank = bank, .codebook = cb };
            const spec = try tune_nax.stqDecodeSpec(codes);

            const a_all = try alloc.alloc(f16, total_e * in_dim * out_dim);
            defer alloc.free(a_all);
            if (cb == .pair1) try cpu.decodePair1Inner(words, a_all, bank) else try cpu.decodeSpec1Inner(words, a_all, bank);

            for (counts_cases, 0..) |cnts, ci| {
                var seg_starts: [expert_ids.len + 1]u32 = undefined;
                seg_starts[0] = 0;
                for (cnts, 0..) |c, i| seg_starts[i + 1] = seg_starts[i] + c;
                const total_rows: usize = seg_starts[expert_ids.len];

                const a_active = try alloc.alloc(f16, expert_ids.len * in_dim * out_dim);
                defer alloc.free(a_active);
                for (expert_ids, 0..) |eid, slot| {
                    @memcpy(
                        a_active[slot * in_dim * out_dim ..][0 .. in_dim * out_dim],
                        a_all[eid * in_dim * out_dim ..][0 .. in_dim * out_dim],
                    );
                }

                for ([_]bool{ false, true }) |nt| {
                    const k = if (nt) out_dim else in_dim;
                    const n = if (nt) in_dim else out_dim;
                    const x = try alloc.alloc(f16, total_rows * k);
                    defer alloc.free(x);
                    fillRandF16(x, ci * 31 + @intFromBool(nt) + 5, 0.5);

                    const ref = try alloc.alloc(f32, total_rows * n);
                    defer alloc.free(ref);
                    try cpu.groupedGemmF16(x, a_active, &seg_starts, ref, k, n, nt);

                    for ([_]u32{ 32, 64 }) |bm| {
                        const tmap = try tune_nax.buildRaggedTileMap(alloc, &seg_starts, bm);
                        defer alloc.free(tmap);

                        const e_x = try ctx.acquirePooled(x.len * @sizeOf(f16));
                        defer ctx.releasePooled(e_x);
                        const e_c = try ctx.acquirePooled(words.len * @sizeOf(u16));
                        defer ctx.releasePooled(e_c);
                        const e_eid = try ctx.acquirePooled(expert_ids.len * @sizeOf(u32));
                        defer ctx.releasePooled(e_eid);
                        const e_ss = try ctx.acquirePooled(seg_starts.len * @sizeOf(u32));
                        defer ctx.releasePooled(e_ss);
                        const e_tm = try ctx.acquirePooled(@max(tmap.len * @sizeOf(tune_nax.TileMapEntry), 16));
                        defer ctx.releasePooled(e_tm);
                        const e_y = try ctx.acquirePooled(ref.len * @sizeOf(f32));
                        defer ctx.releasePooled(e_y);

                        @memcpy(e_x.buf.bytes()[0 .. x.len * @sizeOf(f16)], std.mem.sliceAsBytes(x));
                        @memcpy(e_c.buf.bytes()[0 .. words.len * @sizeOf(u16)], std.mem.sliceAsBytes(words));
                        @memcpy(e_eid.buf.bytes()[0 .. expert_ids.len * @sizeOf(u32)], std.mem.sliceAsBytes(&expert_ids));
                        @memcpy(e_ss.buf.bytes()[0 .. seg_starts.len * @sizeOf(u32)], std.mem.sliceAsBytes(&seg_starts));
                        @memcpy(e_tm.buf.bytes()[0 .. tmap.len * @sizeOf(tune_nax.TileMapEntry)], std.mem.sliceAsBytes(tmap));

                        const pass = ctx.begin();
                        try tune_nax.encodeStqRagged(
                            ctx,
                            pass,
                            .{ .buffer = e_x.buf, .offset = 0 },
                            .{ .buffer = e_c.buf, .offset = 0 },
                            .{ .buffer = e_eid.buf, .offset = 0 },
                            .{ .buffer = e_ss.buf, .offset = 0 },
                            .{ .buffer = e_tm.buf, .offset = 0 },
                            .{ .buffer = e_y.buf, .offset = 0 },
                            spec,
                            tmap.len,
                            bm,
                            nt,
                        );
                        try pass.commit().wait();

                        const got = try alloc.alloc(f32, ref.len);
                        defer alloc.free(got);
                        @memcpy(std.mem.sliceAsBytes(got), e_y.buf.bytes()[0 .. ref.len * @sizeOf(f32)]);
                        try expectClose(ref, got, 1e-3, 1e-3);
                    }
                }
            }
        }
    }
}

test "tune_nax_gpu: dense_bf16_nt and linear_f16 parity (edge & interior shapes)" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    try requireNax(ctx);
    try tune_nax.ensureCompiled(ctx);

    var cpu = try tune_ops.Ops.init(testing.allocator, null);
    defer cpu.deinit();
    const alloc = testing.allocator;

    const bf_cases = [_][3]usize{
        .{ 1, 17, 3 },
        .{ 19, 65, 37 },
        .{ 64, 128, 128 },
        .{ 73, 193, 96 },
    };
    for (bf_cases, 0..) |sh, ci| {
        const m = sh[0];
        const n = sh[1];
        const k = sh[2];
        const x = try alloc.alloc(f32, m * k);
        defer alloc.free(x);
        const w_f32 = try alloc.alloc(f32, n * k);
        defer alloc.free(w_f32);
        const w_bf16 = try alloc.alloc(u16, n * k);
        defer alloc.free(w_bf16);
        fillRandF32(x, ci * 19 + 1, 0.5);
        fillRandF32(w_f32, ci * 19 + 2, 0.5);
        const x_bf_ref = try alloc.alloc(f32, m * k);
        defer alloc.free(x_bf_ref);
        for (x, x_bf_ref) |v, *dst| {
            const bits: u32 = @bitCast(v);
            const rounded: u32 = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000;
            dst.* = @bitCast(rounded);
        }
        for (w_f32, w_bf16) |v, *dst| dst.* = @truncate(@as(u32, @bitCast(v)) >> 16);

        const ref = try alloc.alloc(f32, m * n);
        defer alloc.free(ref);
        const got = try alloc.alloc(f32, m * n);
        defer alloc.free(got);

        for ([_]bool{ false, true }) |add| {
            @memset(ref, 0.25);
            @memset(got, 0.25);
            try cpu.gemmBf16ToF32(x_bf_ref, w_bf16, ref, m, n, k, true);
            if (add) {
                for (ref) |*v| v.* += 0.25;
            }
            const e_x = try ctx.acquirePooled(x.len * @sizeOf(f32));
            defer ctx.releasePooled(e_x);
            const e_w = try ctx.acquirePooled(w_bf16.len * @sizeOf(u16));
            defer ctx.releasePooled(e_w);
            const e_y = try ctx.acquirePooled(got.len * @sizeOf(f32));
            defer ctx.releasePooled(e_y);
            @memcpy(e_x.buf.bytes()[0 .. x.len * @sizeOf(f32)], std.mem.sliceAsBytes(x));
            @memcpy(e_w.buf.bytes()[0 .. w_bf16.len * @sizeOf(u16)], std.mem.sliceAsBytes(w_bf16));
            @memcpy(e_y.buf.bytes()[0 .. got.len * @sizeOf(f32)], std.mem.sliceAsBytes(got));

            const pass = ctx.begin();
            try tune_nax.encodeDenseBf16Nt(ctx, pass, .{ .buffer = e_x.buf, .offset = 0 }, .{ .buffer = e_w.buf, .offset = 0 }, .{ .buffer = e_y.buf, .offset = 0 }, m, n, k, add);
            try pass.commit().wait();

            @memcpy(std.mem.sliceAsBytes(got), e_y.buf.bytes()[0 .. got.len * @sizeOf(f32)]);
            try expectClose(ref, got, 1e-3, 1e-3);
        }
    }

    const f16_cases = [_][4]usize{
        .{ 13, 1, 64, 65 },
        .{ 64, 1, 128, 128 },
        .{ 71, 1, 96, 131 },
        .{ 19, 3, 64, 64 },
    };
    for (f16_cases, 0..) |sh, ci| {
        const m = sh[0];
        const g = sh[1];
        const k = sh[2];
        const n = sh[3];
        for ([_]bool{ false, true }) |nt| {
            const x = try alloc.alloc(f16, m * g * k);
            defer alloc.free(x);
            const a = try alloc.alloc(f16, g * k * n);
            defer alloc.free(a);
            fillRandF16(x, ci * 23 + @intFromBool(nt) + 1, 0.5);
            fillRandF16(a, ci * 23 + @intFromBool(nt) + 2, 0.5);

            const ref = try alloc.alloc(f32, m * g * n);
            defer alloc.free(ref);
            for (0..m) |r| {
                for (0..g) |grp| {
                    const xr = x[(r * g + grp) * k ..][0..k];
                    const ab = a[grp * k * n ..];
                    for (0..n) |c| {
                        var acc: f32 = 0;
                        for (0..k) |j| {
                            const w = if (nt) ab[c * k + j] else ab[j * n + c];
                            acc += @as(f32, xr[j]) * @as(f32, w);
                        }
                        ref[(r * g + grp) * n + c] = acc;
                    }
                }
            }

            const e_x = try ctx.acquirePooled(x.len * @sizeOf(f16));
            defer ctx.releasePooled(e_x);
            const e_a = try ctx.acquirePooled(a.len * @sizeOf(f16));
            defer ctx.releasePooled(e_a);
            const e_y = try ctx.acquirePooled(ref.len * @sizeOf(f32));
            defer ctx.releasePooled(e_y);
            @memcpy(e_x.buf.bytes()[0 .. x.len * @sizeOf(f16)], std.mem.sliceAsBytes(x));
            @memcpy(e_a.buf.bytes()[0 .. a.len * @sizeOf(f16)], std.mem.sliceAsBytes(a));

            const pass = ctx.begin();
            try tune_nax.encodeLinearF16(ctx, pass, .{ .buffer = e_x.buf, .offset = 0 }, .{ .buffer = e_a.buf, .offset = 0 }, .{ .buffer = e_y.buf, .offset = 0 }, m, g, k, n, nt);
            try pass.commit().wait();

            const got = try alloc.alloc(f32, ref.len);
            defer alloc.free(got);
            @memcpy(std.mem.sliceAsBytes(got), e_y.buf.bytes()[0 .. ref.len * @sizeOf(f32)]);
            try expectClose(ref, got, 1e-3, 1e-3);
        }
    }
}

test "tune_nax_gpu: mqa_attn fwd+bwd parity (multi-batch, row_offset, duplicates, small dy, D=512)" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    try requireNax(ctx);
    try tune_nax.ensureCompiled(ctx);

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const MqaCase = struct {
        batches: usize,
        seq_len: usize,
        rows: usize,
        row_offset: usize,
        heads: usize,
        dim: usize,
        window: usize,
        n_ckv: usize,
        topk: usize,
        dy_scale: f32,
        inject_dups: bool,
    };
    const mqa_cases = [_]MqaCase{
        .{ .batches = 2, .seq_len = 6, .rows = 5, .row_offset = 3, .heads = 5, .dim = 17, .window = 4, .n_ckv = 4, .topk = 4, .dy_scale = 0.5, .inject_dups = true },
        .{ .batches = 1, .seq_len = 48, .rows = 48, .row_offset = 0, .heads = 32, .dim = 512, .window = 16, .n_ckv = 40, .topk = 20, .dy_scale = 1e-4, .inject_dups = false },
        .{ .batches = 2, .seq_len = 24, .rows = 30, .row_offset = 10, .heads = 36, .dim = 256, .window = 12, .n_ckv = 36, .topk = 16, .dy_scale = 0.3, .inject_dups = false },
    };

    const CaseData = struct {
        tc: MqaCase,
        mqa: tune_ops.Mqa,
        dy: []f32,
        y_ref: []f32,
        lse_ref: []f32,
        dq_ref: []f32,
        dkv_ref: []f32,
        dckv_ref: []f32,
        dsink_ref: []f32,
        err: ?anyerror = null,

        fn runCpu(self: *@This()) void {
            var loc_arena = std.heap.ArenaAllocator.init(testing.allocator);
            defer loc_arena.deinit();
            var cpu = tune_ops.Ops.init(loc_arena.allocator(), null) catch |e| {
                self.err = e;
                return;
            };
            defer cpu.deinit();
            cpu.sparseMqaAttnFwd(self.mqa, self.y_ref, self.lse_ref) catch |e| {
                self.err = e;
                return;
            };
            cpu.sparseMqaAttnBwd(self.mqa, self.y_ref, self.dy, self.lse_ref, .{
                .dq = self.dq_ref,
                .dkv = self.dkv_ref,
                .dckv = self.dckv_ref,
                .dsink = self.dsink_ref,
            }) catch |e| {
                self.err = e;
                return;
            };
        }
    };

    var data: [mqa_cases.len]CaseData = undefined;
    var threads: [mqa_cases.len]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |th| th.join();
    for (mqa_cases, 0..) |tc, ci| {
        const total = tc.batches * tc.seq_len;
        const q = try alloc.alloc(f32, tc.rows * tc.heads * tc.dim);
        const kv = try alloc.alloc(f32, total * tc.dim);
        const ckv = try alloc.alloc(f32, tc.batches * tc.n_ckv * tc.dim);
        const sel = try alloc.alloc(i32, tc.rows * tc.topk);
        const sink = try alloc.alloc(f32, tc.heads);
        const dy = try alloc.alloc(f32, q.len);
        fillRandF32(q, ci * 41 + 1, 0.8);
        fillRandF32(kv, ci * 41 + 2, 0.8);
        fillRandF32(ckv, ci * 41 + 3, 0.8);
        fillRandF32(sink, ci * 41 + 4, 0.5);
        fillRandF32(dy, ci * 41 + 5, tc.dy_scale);
        for (0..tc.rows) |r| {
            for (0..tc.topk) |j| {
                if (tc.inject_dups and j < 2) {
                    sel[r * tc.topk + j] = 0;
                } else if ((r + j) % 5 == 0) {
                    sel[r * tc.topk + j] = -1;
                } else {
                    sel[r * tc.topk + j] = @intCast((r * 7 + j * 3) % tc.n_ckv);
                }
            }
        }
        const dq_ref = try alloc.alloc(f32, q.len);
        const dkv_ref = try alloc.alloc(f32, kv.len);
        const dckv_ref = try alloc.alloc(f32, ckv.len);
        const dsink_ref = try alloc.alloc(f32, sink.len);
        @memset(dq_ref, 0.05 * tc.dy_scale);
        @memset(dkv_ref, -0.02 * tc.dy_scale);
        @memset(dckv_ref, 0.03 * tc.dy_scale);
        @memset(dsink_ref, 0.01 * tc.dy_scale);
        data[ci] = .{
            .tc = tc,
            .mqa = .{
                .q = q,
                .kv = kv,
                .ckv = ckv,
                .sel = sel,
                .sink = sink,
                .dim = tc.dim,
                .seq_len = tc.seq_len,
                .window = tc.window,
                .row_offset = tc.row_offset,
            },
            .dy = dy,
            .y_ref = try alloc.alloc(f32, q.len),
            .lse_ref = try alloc.alloc(f32, tc.rows * tc.heads),
            .dq_ref = dq_ref,
            .dkv_ref = dkv_ref,
            .dckv_ref = dckv_ref,
            .dsink_ref = dsink_ref,
        };
        threads[spawned] = std.Thread.spawn(.{}, CaseData.runCpu, .{&data[ci]}) catch {
            data[ci].runCpu();
            continue;
        };
        spawned += 1;
    }

    var y_gots: [mqa_cases.len][]f32 = undefined;
    var lse_gots: [mqa_cases.len][]f32 = undefined;
    for (data, 0..) |d_case, ci| {
        y_gots[ci] = try alloc.alloc(f32, d_case.mqa.q.len);
        lse_gots[ci] = try alloc.alloc(f32, d_case.tc.rows * d_case.tc.heads);
        try tune_nax.runMqaAttnFwd(ctx, d_case.mqa, y_gots[ci], lse_gots[ci]);
    }
    for (threads[0..spawned]) |th| th.join();
    spawned = 0;

    for (data, 0..) |d_case, ci| {
        if (d_case.err) |e| return e;
        try expectClose(d_case.y_ref, y_gots[ci], 2e-3, 2e-3);
        try expectClose(d_case.lse_ref, lse_gots[ci], 2e-3, 2e-3);

        const dq_got = try alloc.alloc(f32, d_case.mqa.q.len);
        const dkv_got = try alloc.alloc(f32, d_case.mqa.kv.len);
        const dckv_got = try alloc.alloc(f32, d_case.mqa.ckv.len);
        const dsink_got = try alloc.alloc(f32, d_case.mqa.sink.len);
        @memset(dq_got, 0.05 * d_case.tc.dy_scale);
        @memset(dkv_got, -0.02 * d_case.tc.dy_scale);
        @memset(dckv_got, 0.03 * d_case.tc.dy_scale);
        @memset(dsink_got, 0.01 * d_case.tc.dy_scale);

        try tune_nax.runMqaAttnBwd(ctx, d_case.mqa, d_case.y_ref, d_case.dy, d_case.lse_ref, .{
            .dq = dq_got,
            .dkv = dkv_got,
            .dckv = dckv_got,
            .dsink = dsink_got,
        });

        const atol = 2e-3 * @max(d_case.tc.dy_scale, 1e-4) * 2.0;
        try expectClose(d_case.dq_ref, dq_got, atol, 2e-3);
        try expectClose(d_case.dkv_ref, dkv_got, atol, 2e-3);
        try expectClose(d_case.dckv_ref, dckv_got, atol, 2e-3);
        try expectClose(d_case.dsink_ref, dsink_got, atol, 2e-3);
    }
}
