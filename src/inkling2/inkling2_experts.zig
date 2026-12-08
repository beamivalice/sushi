//! Inkling-2 STQ routed experts loader and softcapped MoE forward.
const std = @import("std");
const mlx = @import("../mlx.zig");
const mlx_ops = @import("../mlx_ops.zig");
const log = @import("../log.zig");
const safetensors = @import("../safetensors.zig");
const exl3 = @import("sushi_exl3");
const owned_weights = @import("../owned_weights.zig");

const Ops = mlx_ops.Ops;
const Arr = mlx.mlx_array;

pub const Error = error{
    Inkling2ExpertCodebook,
    Inkling2ExpertWindow,
    Inkling2ExpertRate,
    Inkling2ExpertTileOrder,
    Inkling2ExpertMissing,
};

fn preadAll(fd: std.c.fd_t, dst: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const off: std.c.off_t = std.math.cast(std.c.off_t, offset + done) orelse return error.SafetensorsCorrupt;
        const n = std.c.pread(fd, dst[done..].ptr, dst.len - done, off);
        if (n <= 0) return error.SafetensorsCorrupt;
        done += @intCast(n);
    }
}

fn checkMeta(hdr: *const safetensors.ParsedHeader, key: []const u8, want: []const u8, err: Error) Error!void {
    const got = hdr.metaValue(key) orelse {
        log.err("inkling2_experts: missing metadata '{s}' (want '{s}')\n", .{ key, want });
        return err;
    };
    if (!std.mem.eql(u8, got, want)) {
        log.err("inkling2_experts: metadata '{s}' = '{s}', want '{s}'\n", .{ key, got, want });
        return err;
    }
}

/// Loads one layer's `pair_major` STQ expert pack from `pack_dir/layer-{L}.experts.stq.safetensors`.
pub fn loadLayerExperts(gpa: std.mem.Allocator, s: mlx.mlx_stream, pack_dir: []const u8, layer: u32) !exl3.Ragged {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();
    const path_z = try std.fmt.allocPrintSentinel(aa, "{s}/layer-{d}.experts.stq.safetensors", .{ pack_dir, layer }, 0);
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    const hdr = try safetensors.readHeaderFd(aa, fd);
    try checkMeta(&hdr, "codebook", "pair1", error.Inkling2ExpertCodebook);
    try checkMeta(&hdr, "window", "16", error.Inkling2ExpertWindow);
    try checkMeta(&hdr, "k", "2", error.Inkling2ExpertRate);
    try checkMeta(&hdr, "tile_order", "pair_major", error.Inkling2ExpertTileOrder);

    const Ctx = struct {
        fd: std.c.fd_t,
        pos: u64,
        fn fill(ctx: @This(), dst: []u8) anyerror!void {
            try preadAll(ctx.fd, dst, ctx.pos);
        }
    };
    var loaded: [9]Arr = @splat(.{});
    defer for (loaded) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, pi| {
        for ([_][]const u8{ "trellis_pm", "suh", "svh" }, 0..) |leaf, li| {
            const name = try std.fmt.allocPrint(aa, "model.llm.layers.{d}.mlp.experts.{s}_proj.weight.{s}", .{ layer, proj, leaf });
            const entry = hdr.find(name) orelse {
                log.err("inkling2_experts: missing tensor '{s}'\n", .{name});
                return error.Inkling2ExpertMissing;
            };
            loaded[pi * 3 + li] = try safetensors.makeArrayFilled(gpa, entry.dtype, entry.shape, entry.nbytes, s, Ctx{
                .fd = fd,
                .pos = hdr.data_start + entry.offset,
            }, Ctx.fill);
        }
    }
    const bank: exl3.Bank = .{
        .gate = .{ .trellis = loaded[0], .suh = loaded[1], .svh = loaded[2] },
        .up = .{ .trellis = loaded[3], .suh = loaded[4], .svh = loaded[5] },
        .down = .{ .trellis = loaded[6], .suh = loaded[7], .svh = loaded[8] },
    };
    return owned_weights.raggedOwned(s, &.{bank}, .pair_major, null);
}

/// Como `loadLayerExperts` pero lee SOLO las filas de los expertos pedidos (eje 0 de cada uno de los
/// 9 tensores) con `pread` por experto. El `Ragged` devuelto tiene `experts.len` expertos, en el
/// orden dado. `experts` debe ser único; el llamador lo garantiza.
pub fn loadLayerExpertsSubset(
    gpa: std.mem.Allocator,
    s: mlx.mlx_stream,
    pack_dir: []const u8,
    layer: u32,
    experts: []const u32,
) !exl3.Ragged {
    if (experts.len == 0) return error.Inkling2ExpertMissing;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();
    const path_z = try std.fmt.allocPrintSentinel(aa, "{s}/layer-{d}.experts.stq.safetensors", .{ pack_dir, layer }, 0);
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    const hdr = try safetensors.readHeaderFd(aa, fd);
    try checkMeta(&hdr, "codebook", "pair1", error.Inkling2ExpertCodebook);
    try checkMeta(&hdr, "window", "16", error.Inkling2ExpertWindow);
    try checkMeta(&hdr, "k", "2", error.Inkling2ExpertRate);
    try checkMeta(&hdr, "tile_order", "pair_major", error.Inkling2ExpertTileOrder);

    const Gather = struct {
        fd: std.c.fd_t,
        base: u64,
        stride: u64,
        list: []const u32,
        fn fill(ctx: @This(), dst: []u8) anyerror!void {
            for (ctx.list, 0..) |e, i| {
                const n: usize = @intCast(ctx.stride);
                const row = dst[i * n ..][0..n];
                const src = ctx.base + @as(u64, e) * ctx.stride;
                var done: usize = 0;
                while (done < n) {
                    const off: std.c.off_t = @intCast(src + done);
                    const r = std.c.pread(ctx.fd, row[done..].ptr, n - done, off);
                    if (r <= 0) return error.SafetensorsCorrupt;
                    done += @intCast(r);
                }
            }
        }
    };
    var loaded: [9]Arr = @splat(.{});
    defer for (loaded) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, pi| {
        for ([_][]const u8{ "trellis_pm", "suh", "svh" }, 0..) |leaf, li| {
            const name = try std.fmt.allocPrint(aa, "model.llm.layers.{d}.mlp.experts.{s}_proj.weight.{s}", .{ layer, proj, leaf });
            const entry = hdr.find(name) orelse {
                log.err("inkling2_experts: missing tensor '{s}'\n", .{name});
                return error.Inkling2ExpertMissing;
            };
            const n_all: usize = @intCast(entry.shape[0]);
            if (n_all == 0) return error.Inkling2ExpertMissing;
            const stride = entry.nbytes / n_all;
            const S = c_int;
            const nshape = try aa.alloc(S, entry.shape.len);
            @memcpy(nshape, entry.shape);
            nshape[0] = @intCast(@as(usize, experts.len));
            loaded[pi * 3 + li] = try safetensors.makeArrayFilled(gpa, entry.dtype, nshape, stride * experts.len, s, Gather{
                .fd = fd,
                .base = hdr.data_start + entry.offset,
                .stride = stride,
                .list = experts,
            }, Gather.fill);
        }
    }
    const bank: exl3.Bank = .{
        .gate = .{ .trellis = loaded[0], .suh = loaded[1], .svh = loaded[2] },
        .up = .{ .trellis = loaded[3], .suh = loaded[4], .svh = loaded[5] },
        .down = .{ .trellis = loaded[6], .suh = loaded[7], .svh = loaded[8] },
    };
    return owned_weights.raggedOwned(s, &.{bank}, .pair_major, null);
}

/// Runs Inkling-2's softcapped SwiGLU MoE (`gate_cap = 4`, `up_cap = 25`) over `x` `[T, hidden]`, returning `[T, hidden]` FP32.
pub fn routed(s: mlx.mlx_stream, rb: *const exl3.Ragged, x: Arr, picks: Arr, weights: Arr) !Arr {
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const sh = mlx.getShape(picks);
    const t = sh[0];
    const k = sh[1];
    const flat = try o.reshape(try o.cast(picks, .uint32), &.{t * k});
    const scores = try o.reshape(try o.cast(weights, .float32), &.{t * k});
    const xb = try o.cast(x, .bfloat16);
    const dec: exl3.format.Decode = .{ .codebook = .pair1, .window = .w16 };
    try dec.requireTable();
    exl3.kernels.setDecodeParams(dec);
    defer exl3.kernels.setDecodeParams(.mul1);
    const y = if (@as(usize, @intCast(t)) <= exl3.kernels.DECODE_ROWS_MAX)
        try o.own(try exl3.rate_groups.moeDecodeSoftcapped(s, xb, rb, flat, scores, k, .float32, 4.0, 25.0))
    else
        try o.own(try exl3.rate_groups.moePrefillSoftcapped(s, xb, rb, flat, scores, k, 4.0, 25.0));
    return o.result(try o.reshape(try o.cast(y, .float32), &.{ t, mlx.getShape(x)[1] }));
}

fn projBatchPairMajor(
    srcs: []const f32,
    tr: []const u16,
    suh: []const u16,
    svh: []const u16,
    m: usize,
    in_f: usize,
    out_f: usize,
    n: u32,
    d: exl3.format.Decode,
    sc: []f32,
    dst: []f32,
) void {
    const Vec = @Vector(16, f32);
    for (0..m) |k| {
        const srow = srcs[k * in_f ..][0..in_f];
        const crow = sc[k * in_f ..][0..in_f];
        for (srow, suh, crow) |v, sb, *o| o.* = v * exl3.format.f16BitsToF32(sb);
        var b: usize = 0;
        while (b < in_f) : (b += exl3.format.HAD_DIM) exl3.format.hadamard128(crow[b..][0..exl3.format.HAD_DIM]);
    }
    @memset(dst[0 .. m * out_f], 0);
    var tile_u16: [exl3.format.TILE_VALUES]u16 = undefined;
    var tile_f: [16]Vec = undefined;
    const it = in_f / 16;
    const ot = out_f / 16;
    for (0..it) |tk| for (0..ot) |tn| {
        const tile_idx = ((tn / 2) * it + tk) * 2 + (tn % 2);
        exl3.format.decodeTile(tr[tile_idx * n ..][0..n], .{ .n = n }, d, &tile_u16);
        for (0..16) |r| {
            var row_v: [16]f32 = undefined;
            for (0..16) |c| row_v[c] = exl3.format.f16BitsToF32(tile_u16[r * 16 + c]);
            tile_f[r] = row_v;
        }
        for (0..m) |k| {
            const crow = sc[k * in_f + tk * 16 ..][0..16];
            const dptr = dst[k * out_f + tn * 16 ..][0..16];
            var acc: Vec = dptr.*;
            for (0..16) |r| {
                const sv: Vec = @splat(crow[r]);
                acc += sv * tile_f[r];
            }
            dptr.* = acc;
        }
    };
    for (0..m) |k| {
        const drow = dst[k * out_f ..][0..out_f];
        var o: usize = 0;
        while (o < out_f) : (o += exl3.format.HAD_DIM) exl3.format.hadamard128(drow[o..][0..exl3.format.HAD_DIM]);
        for (drow, svh) |*v, sb| v.* *= exl3.format.f16BitsToF32(sb);
    }
}

fn relRms(got: []const f32, want: []const f32) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (got, want) |g, w| {
        const d = @as(f64, g) - @as(f64, w);
        num += d * d;
        den += @as(f64, w) * @as(f64, w);
    }
    return if (den == 0) 0 else @sqrt(num / den);
}

fn hostTruthPairMajor(
    alloc: std.mem.Allocator,
    rb: *const exl3.Ragged,
    xf: []const f32,
    picks: []const u32,
    weights: []const f32,
    rows: usize,
    topk: usize,
) ![]f32 {
    const hf: usize = @intCast(rb.hidden);
    const idf: usize = @intCast(rb.inter);
    const n_exp: usize = rb.experts;
    const out = try alloc.alloc(f32, rows * hf);
    errdefer alloc.free(out);
    @memset(out, 0);

    const counts = try alloc.alloc(usize, n_exp);
    defer alloc.free(counts);
    @memset(counts, 0);
    for (picks) |e| counts[e] += 1;
    const offsets = try alloc.alloc(usize, n_exp + 1);
    defer alloc.free(offsets);
    var cur: usize = 0;
    var active_n: usize = 0;
    for (counts, 0..) |c, e| {
        offsets[e] = cur;
        cur += c;
        if (c > 0) active_n += 1;
    }
    offsets[n_exp] = cur;
    const active = try alloc.alloc(u32, active_n);
    defer alloc.free(active);
    const fill = try alloc.alloc(usize, n_exp);
    defer alloc.free(fill);
    @memcpy(fill, offsets[0..n_exp]);
    var ai: usize = 0;
    for (counts, 0..) |c, e| if (c > 0) {
        active[ai] = @intCast(e);
        ai += 1;
    };
    const grouped = try alloc.alloc(usize, picks.len);
    defer alloc.free(grouped);
    for (picks, 0..) |e, si| {
        grouped[fill[e]] = si;
        fill[e] += 1;
    }
    const slot_dy = try alloc.alloc(f32, picks.len * hf);
    defer alloc.free(slot_dy);

    const Ctx = struct {
        tr: [3][]const u16,
        suh: [3][]const u16,
        svh: [3][]const u16,
        xf: []const f32,
        offsets: []const usize,
        grouped: []const usize,
        active: []const u32,
        slot_dy: []f32,
        hf: usize,
        idf: usize,
        topk: usize,
        n: u32,
        next: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        err: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

        fn work(self: *@This()) void {
            const pa = std.heap.page_allocator;
            const tiles = (self.hf / 16) * (self.idf / 16);
            var max_m: usize = 0;
            for (self.active) |e| max_m = @max(max_m, self.offsets[e + 1] - self.offsets[e]);
            const x_buf = pa.alloc(f32, max_m * self.hf) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(x_buf);
            const sc_buf = pa.alloc(f32, max_m * @max(self.hf, self.idf)) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(sc_buf);
            const gy_buf = pa.alloc(f32, max_m * self.idf) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(gy_buf);
            const uy_buf = pa.alloc(f32, max_m * self.idf) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(uy_buf);
            const dy_buf = pa.alloc(f32, max_m * self.hf) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(dy_buf);
            const dec: exl3.format.Decode = .{ .codebook = .pair1, .window = .w16 };
            while (true) {
                const idx = self.next.fetchAdd(1, .monotonic);
                if (idx >= self.active.len) break;
                const e = self.active[idx];
                const slots = self.grouped[self.offsets[e]..self.offsets[e + 1]];
                const m = slots.len;
                for (slots, 0..) |si, k| @memcpy(x_buf[k * self.hf ..][0..self.hf], self.xf[(si / self.topk) * self.hf ..][0..self.hf]);
                projBatchPairMajor(x_buf, self.tr[0][e * tiles * self.n ..][0 .. tiles * self.n], self.suh[0][e * self.hf ..][0..self.hf], self.svh[0][e * self.idf ..][0..self.idf], m, self.hf, self.idf, self.n, dec, sc_buf, gy_buf);
                projBatchPairMajor(x_buf, self.tr[1][e * tiles * self.n ..][0 .. tiles * self.n], self.suh[1][e * self.hf ..][0..self.hf], self.svh[1][e * self.idf ..][0..self.idf], m, self.hf, self.idf, self.n, dec, sc_buf, uy_buf);
                for (gy_buf[0 .. m * self.idf], uy_buf[0 .. m * self.idf]) |*gv, uv| {
                    const g = gv.*;
                    gv.* = (4.0 * std.math.tanh(g / 4.0)) * (1.0 / (1.0 + @exp(-g))) * (25.0 * std.math.tanh(uv / 25.0));
                }
                projBatchPairMajor(gy_buf, self.tr[2][e * tiles * self.n ..][0 .. tiles * self.n], self.suh[2][e * self.idf ..][0..self.idf], self.svh[2][e * self.hf ..][0..self.hf], m, self.idf, self.hf, self.n, dec, sc_buf, dy_buf);
                for (slots, 0..) |si, k| @memcpy(self.slot_dy[si * self.hf ..][0..self.hf], dy_buf[k * self.hf ..][0..self.hf]);
            }
        }
    };
    var ctx: Ctx = .{
        .tr = .{ u16Slice(rb.trellis[0]), u16Slice(rb.trellis[1]), u16Slice(rb.trellis[2]) },
        .suh = .{ u16Slice(rb.suh[0]), u16Slice(rb.suh[1]), u16Slice(rb.suh[2]) },
        .svh = .{ u16Slice(rb.svh[0]), u16Slice(rb.svh[1]), u16Slice(rb.svh[2]) },
        .xf = xf,
        .offsets = offsets,
        .grouped = grouped,
        .active = active,
        .slot_dy = slot_dy,
        .hf = hf,
        .idf = idf,
        .topk = topk,
        .n = rb.rates[0][0],
    };
    const n_threads = @min(@as(usize, 16), @max(@as(usize, 1), std.Thread.getCpuCount() catch 4));
    var threads: [16]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..n_threads - 1) |i| {
        threads[i] = try std.Thread.spawn(.{}, Ctx.work, .{&ctx});
        spawned += 1;
    }
    ctx.work();
    for (threads[0..spawned]) |th| th.join();
    if (ctx.err.load(.acquire)) return error.OutOfMemory;
    for (0..rows) |r| {
        const dst = out[r * hf ..][0..hf];
        for (0..topk) |j| {
            const w = weights[r * topk + j];
            const src = slot_dy[(r * topk + j) * hf ..][0..hf];
            for (dst, src) |*d, v| d.* += w * v;
        }
    }
    return out;
}

fn u16Slice(a: Arr) []const u16 {
    return @as([*]const u16, @ptrCast(@alignCast(safetensors.bytesOf(a).?.ptr)))[0..mlx.mlx_array_size(a)];
}

const test_pack_dir = "/Volumes/Modelos/Inkling-2-Small-Sushi-STQ-2.0bpw-expertos";

fn checkPackExists() !void {
    const fd = std.c.open(test_pack_dir ++ "/layer-0.experts.stq.safetensors", .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.SkipZigTest;
    _ = std.c.close(fd);
}

fn runPackParity(rows: usize, tol: f64, label: []const u8) !void {
    try checkPackExists();
    const gpa = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var rb = try loadLayerExperts(gpa, s, test_pack_dir, 0);
    defer rb.deinit();
    for (rb.storage()) |a| try mlx.check(mlx.mlx_array_eval(a));

    const hf: usize = @intCast(rb.hidden);
    const topk: usize = 8;
    var prng = std.Random.DefaultPrng.init(0x5eed1234 + rows);
    const rng = prng.random();

    const xf = try gpa.alloc(f32, rows * hf);
    defer gpa.free(xf);
    for (xf) |*v| v.* = rng.floatNorm(f32);

    const picks = try gpa.alloc(u32, rows * topk);
    defer gpa.free(picks);
    const weights = try gpa.alloc(f32, rows * topk);
    defer gpa.free(weights);
    for (0..rows) |r| {
        var sum: f32 = 0;
        for (0..topk) |j| {
            var e = rng.uintLessThan(u32, rb.experts);
            while (std.mem.indexOfScalar(u32, picks[r * topk ..][0..j], e) != null) {
                e = (e + 1) % rb.experts;
            }
            picks[r * topk + j] = e;
            const w = 0.05 + rng.float(f32);
            weights[r * topk + j] = w;
            sum += w;
        }
        for (weights[r * topk ..][0..topk]) |*w| w.* /= sum;
    }

    const x_arr = mlx.mlx_array_new_data(xf.ptr, &.{ @intCast(rows), @intCast(hf) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_arr);
    const p_arr = mlx.mlx_array_new_data(picks.ptr, &.{ @intCast(rows), @intCast(topk) }, 2, .uint32);
    defer _ = mlx.mlx_array_free(p_arr);
    const w_arr = mlx.mlx_array_new_data(weights.ptr, &.{ @intCast(rows), @intCast(topk) }, 2, .float32);
    defer _ = mlx.mlx_array_free(w_arr);

    const y_arr = try routed(s, &rb, x_arr, p_arr, w_arr);
    defer _ = mlx.mlx_array_free(y_arr);
    try mlx.check(mlx.mlx_array_eval(y_arr));
    const y_gpu = (mlx.mlx_array_data_float32(y_arr) orelse return error.Unreadable)[0 .. rows * hf];

    const truth = try hostTruthPairMajor(gpa, &rb, xf, picks, weights, rows, topk);
    defer gpa.free(truth);
    const rel = relRms(y_gpu, truth);
    if (rel >= tol) std.debug.print("inkling2_experts {s} (T={d}, k={d}): relRms={d:.6}\n", .{ label, rows, topk, rel });
    try std.testing.expect(rel < tol);
}

test "inkling2_experts: layer 0 decode (T=2) vs host truth" {
    try runPackParity(2, 0.01, "decode");
}

test "inkling2_experts: layer 0 prefill (T=40) vs host truth" {
    try runPackParity(40, 0.05, "prefill");
}

/// El pack de referencia para los tests de subconjunto: el v2 (filas interleaved) si existe su
/// `layer-0`, si no el viejo.
fn packDirHasLayer0(comptime dir: []const u8) bool {
    var buf: [512:0]u8 = undefined;
    const p = dir ++ "/layer-0.experts.stq.safetensors";
    if (p.len >= buf.len) return false;
    @memcpy(buf[0..p.len], p);
    buf[p.len] = 0;
    return std.c.access(&buf, std.c.F_OK) == 0;
}

fn subsetPackDir() ?[]const u8 {
    if (packDirHasLayer0(fixed_pack_dir)) return fixed_pack_dir;
    if (packDirHasLayer0(test_pack_dir)) return test_pack_dir;
    return null;
}

/// `routed` con el subconjunto (picks remapeados a índices locales) == `routed` con la capa entera
/// (mismos picks): son los mismos bytes, la diferencia máxima debe ser < 1e-5.
fn runSubsetParity(rows: usize, label: []const u8) !void {
    const dir = subsetPackDir() orelse return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var rb = try loadLayerExperts(gpa, s, dir, 0);
    defer rb.deinit();
    for (rb.storage()) |a| try mlx.check(mlx.mlx_array_eval(a));

    const hf: usize = @intCast(rb.hidden);
    const topk: usize = 8;
    var prng = std.Random.DefaultPrng.init(0xa11ce + rows);
    const rng = prng.random();

    const xf = try gpa.alloc(f32, rows * hf);
    defer gpa.free(xf);
    for (xf) |*v| v.* = rng.floatNorm(f32);

    const picks = try gpa.alloc(u32, rows * topk);
    defer gpa.free(picks);
    const weights = try gpa.alloc(f32, rows * topk);
    defer gpa.free(weights);
    for (0..rows) |r| {
        var sum: f32 = 0;
        for (0..topk) |j| {
            var e = rng.uintLessThan(u32, rb.experts);
            while (std.mem.indexOfScalar(u32, picks[r * topk ..][0..j], e) != null) {
                e = (e + 1) % rb.experts;
            }
            picks[r * topk + j] = e;
            const w = 0.05 + rng.float(f32);
            weights[r * topk + j] = w;
            sum += w;
        }
        for (weights[r * topk ..][0..topk]) |*w| w.* /= sum;
    }

    // Expertos únicos en orden de primera aparición (el mismo orden que `moeStq`).
    const local = try gpa.alloc(u32, rb.experts);
    defer gpa.free(local);
    @memset(local, std.math.maxInt(u32));
    const uniq = try gpa.alloc(u32, @min(picks.len, rb.experts));
    defer gpa.free(uniq);
    var n_uniq: usize = 0;
    for (picks) |p| {
        if (local[p] == std.math.maxInt(u32)) {
            local[p] = @intCast(n_uniq);
            uniq[n_uniq] = p;
            n_uniq += 1;
        }
    }
    const picks_loc = try gpa.alloc(u32, picks.len);
    defer gpa.free(picks_loc);
    for (picks, picks_loc) |p, *dst| dst.* = local[p];

    var sub = try loadLayerExpertsSubset(gpa, s, dir, 0, uniq[0..n_uniq]);
    defer sub.deinit();
    try std.testing.expectEqual(n_uniq, sub.experts);
    for (sub.storage()) |a| try mlx.check(mlx.mlx_array_eval(a));

    const x_arr = mlx.mlx_array_new_data(xf.ptr, &.{ @intCast(rows), @intCast(hf) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_arr);
    const p_arr = mlx.mlx_array_new_data(picks.ptr, &.{ @intCast(rows), @intCast(topk) }, 2, .uint32);
    defer _ = mlx.mlx_array_free(p_arr);
    const pl_arr = mlx.mlx_array_new_data(picks_loc.ptr, &.{ @intCast(rows), @intCast(topk) }, 2, .uint32);
    defer _ = mlx.mlx_array_free(pl_arr);
    const w_arr = mlx.mlx_array_new_data(weights.ptr, &.{ @intCast(rows), @intCast(topk) }, 2, .float32);
    defer _ = mlx.mlx_array_free(w_arr);

    const y_full = try routed(s, &rb, x_arr, p_arr, w_arr);
    defer _ = mlx.mlx_array_free(y_full);
    try mlx.check(mlx.mlx_array_eval(y_full));
    const y_sub = try routed(s, &sub, x_arr, pl_arr, w_arr);
    defer _ = mlx.mlx_array_free(y_sub);
    try mlx.check(mlx.mlx_array_eval(y_sub));

    const full = (mlx.mlx_array_data_float32(y_full) orelse return error.Unreadable)[0 .. rows * hf];
    const subd = (mlx.mlx_array_data_float32(y_sub) orelse return error.Unreadable)[0 .. rows * hf];
    var max_diff: f32 = 0;
    for (full, subd) |f, d| max_diff = @max(max_diff, @abs(f - d));
    if (max_diff >= 1e-5) std.debug.print("inkling2_experts subset {s} (T={d}): max_diff={d:.9}\n", .{ label, rows, max_diff });
    try std.testing.expect(max_diff < 1e-5);
}

test "inkling2_experts: layer 0 subset (T=2) == full layer" {
    try runSubsetParity(2, "decode");
}

test "inkling2_experts: layer 0 subset (T=40) == full layer" {
    try runSubsetParity(40, "prefill");
}

fn decodeWeightPairMajor(
    tr: []const u16,
    suh: []const u16,
    svh: []const u16,
    in_f: usize,
    out_f: usize,
    n: u32,
    out: []f32,
) void {
    const dec: exl3.format.Decode = .{ .codebook = .pair1, .window = .w16 };
    const it = in_f / 16;
    const ot = out_f / 16;
    var tile_u16: [exl3.format.TILE_VALUES]u16 = undefined;
    for (0..it) |tk| for (0..ot) |tn| {
        const tile_idx = ((tn / 2) * it + tk) * 2 + (tn % 2);
        exl3.format.decodeTile(tr[tile_idx * n ..][0..n], .{ .n = n }, dec, &tile_u16);
        for (0..16) |r| for (0..16) |c| {
            out[(tk * 16 + r) * out_f + tn * 16 + c] = exl3.format.f16BitsToF32(tile_u16[r * 16 + c]);
        };
    };
    for (0..in_f) |r| {
        const row = out[r * out_f ..][0..out_f];
        var o: usize = 0;
        while (o < out_f) : (o += exl3.format.HAD_DIM) exl3.format.hadamard128(row[o..][0..exl3.format.HAD_DIM]);
        for (row, svh) |*v, sb| v.* *= exl3.format.f16BitsToF32(sb);
    }
    var col_buf: [exl3.format.HAD_DIM]f32 = undefined;
    var b: usize = 0;
    while (b < in_f) : (b += exl3.format.HAD_DIM) {
        for (0..out_f) |c| {
            for (0..exl3.format.HAD_DIM) |r| col_buf[r] = out[(b + r) * out_f + c];
            exl3.format.hadamard128(&col_buf);
            for (0..exl3.format.HAD_DIM) |r| out[(b + r) * out_f + c] = col_buf[r] * exl3.format.f16BitsToF32(suh[b + r]);
        }
    }
}

/// The pack built from the interleaved split (gate = even rows of `w13`, up = odd rows), Inkling's own layout.
/// The first pack (`test_pack_dir`) split `w13` in halves and pairs the wrong rows: its gate/up are not Inkling's.
const fixed_pack_dir = "/Volumes/Modelos/Inkling-2-Small-Sushi-STQ-2.0bpw-expertos-v2";

test "inkling2_experts: layer 0 expert 0 gate/up NMSE vs BF16, rows interleaved" {
    {
        const fd = std.c.open(fixed_pack_dir ++ "/layer-0.experts.stq.safetensors", .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.SkipZigTest;
        _ = std.c.close(fd);
    }
    const ref_path = "/Volumes/Modelos/inkling2-piloto/L0-w13.bf16.safetensors";
    const ref_fd = std.c.open(ref_path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (ref_fd < 0) return error.SkipZigTest;
    defer _ = std.c.close(ref_fd);

    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const hdr = try safetensors.readHeaderFd(arena.allocator(), ref_fd);
    const entry = hdr.find("model.llm.layers.0.mlp.experts.w13.weight") orelse return error.Inkling2ExpertMissing;

    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var rb = try loadLayerExperts(gpa, s, fixed_pack_dir, 0);
    defer rb.deinit();
    for (rb.storage()) |a| try mlx.check(mlx.mlx_array_eval(a));

    const hf: usize = @intCast(rb.hidden);
    const idf: usize = @intCast(rb.inter);
    const ref_bf16 = try gpa.alloc(u16, 2 * idf * hf);
    defer gpa.free(ref_bf16);
    try preadAll(ref_fd, std.mem.sliceAsBytes(ref_bf16), hdr.data_start + entry.offset);

    const w_dec = try gpa.alloc(f32, hf * idf);
    defer gpa.free(w_dec);
    const tiles = (hf / 16) * (idf / 16);
    const n = rb.rates[0][0];
    for ([_][]const u8{ "gate", "up" }, 0..) |name, pi| {
        decodeWeightPairMajor(u16Slice(rb.trellis[pi])[0 .. tiles * n], u16Slice(rb.suh[pi])[0..hf], u16Slice(rb.svh[pi])[0..idf], hf, idf, n, w_dec);
        var num: f64 = 0;
        var den: f64 = 0;
        for (0..idf) |o| for (0..hf) |i| {
            const wd: f64 = w_dec[i * idf + o];
            const wr: f32 = @bitCast(@as(u32, ref_bf16[(2 * o + pi) * hf + i]) << 16);
            num += (wd - wr) * (wd - wr);
            den += @as(f64, wr) * @as(f64, wr);
        };
        const nmse = num / den;
        if (nmse >= 0.1) std.debug.print("inkling2_experts L0 E0 {s} NMSE={d:.6}\n", .{ name, nmse });
        try std.testing.expect(nmse < 0.1);
    }
}
