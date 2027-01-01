//! Unit and GPU parity tests for `src/exl3/rate_groups.zig` and `src/exl3/rate_groups_kernels.zig`.
const std = @import("std");
const mlx = @import("tensor_host").tensor;
const host_side = @import("host_side.zig");
const side_cache = @import("side_cache.zig");
const sources = @import("sushi_trellis_sources");
const exl3 = sources.format;
const codebook_tables = sources.codebook_tables;
const kernels = @import("expert_trellis_kernels.zig");
const rg_kernels = sources.rate_groups_kernels;
const bn128 = @import("moe_i8_bn128.zig");
const bm32 = @import("moe_i8_bm32.zig");
const rg = @import("rate_groups.zig");
const root = @import("root.zig");
const riders = @import("riders_gated.zig");
const shared_trellis = @import("shared_trellis.zig");
const project_rows = @import("project_rows.zig");
const policy = sources.policy;
const expectError = sources.test_expect.expectError;

fn routedPrefillI8(rb: *const rg.Ragged, dec: exl3.Decode, rows: usize, topk: c_int) bool {
    if (!rg.rateGroupsInt8Serves(rb, dec)) return false;
    const device = @import("sushi_device");
    const rows_c: c_int = @intCast(rows);
    if (kernels.gemmNaxOn() and policy.preferM16F16Kpar(device.current().class, dec.codebook == .pair1, rb.tile_major, rows_c, rb.policyExperts(), topk, kernels.m16F16KparForce())) return false;
    return policy.routedInt8PrefillOn(device.current().class, rb.tile_major, rows_c, rb.policyExperts(), topk, kernels.int8MoeOverride());
}

const Spec = struct {
    hidden: usize = 256,
    inter: usize = 256,
    /// n of gate, up and down per group.
    rates: []const [3]u32,
    /// Experts per group.
    experts: []const u32,
    rows: usize = 2,
    topk: usize = 4,
    seed: u64 = 0x5eed,
    /// suh(hidden), svh(inter), suh(inter), svh(hidden) magnitudes.
    banks: [4]f32 = .{ 0.9, 0.9, 0.9, 0.9 },
    x_scale: f32 = 0.05,
    /// Explicit slots [rows*topk]; random distinct experts per row otherwise.
    slots: ?[]const u32 = null,
};

/// A grouped layer with random trellises: the group banks as served today, the ragged bank over them,
/// and the host copies an oracle decodes.
const Fixture = struct {
    spec: Spec,
    banks: [rg.max_groups]root.Bank = undefined,
    words: [rg.max_groups][3][]u16 = undefined,
    suh: [rg.max_groups][3][]u16 = undefined,
    svh: [rg.max_groups][3][]u16 = undefined,
    rb: rg.Ragged = .{},
    x: mlx.mlx_array,
    slots: mlx.mlx_array,
    scores: mlx.mlx_array,
    xf: []f32,
    slot_ids: []u32,
    score_vals: []f32,
    experts: u32,

    fn init(alloc: std.mem.Allocator, s: mlx.mlx_stream, spec: Spec) !Fixture {
        var prng = std.Random.DefaultPrng.init(spec.seed);
        const rnd = prng.random();
        var f: Fixture = .{ .spec = spec, .x = undefined, .slots = undefined, .scores = undefined, .xf = undefined, .slot_ids = undefined, .score_vals = undefined, .experts = 0 };
        const tiles = (spec.hidden / 16) * (spec.inter / 16);
        for (spec.rates, spec.experts, 0..) |r, e, g| {
            for (0..3) |p| {
                const in_d = if (p == 2) spec.inter else spec.hidden;
                const out_d = if (p == 2) spec.hidden else spec.inter;
                const w = try alloc.alloc(u16, e * tiles * r[p]);
                rnd.bytes(std.mem.sliceAsBytes(w));
                const su = try alloc.alloc(u16, e * in_d);
                const sv = try alloc.alloc(u16, e * out_d);
                const mags = if (p == 2) [2]f32{ spec.banks[2], spec.banks[3] } else [2]f32{ spec.banks[0], spec.banks[1] };
                for (su) |*v| v.* = exl3.f32ToF16Bits(if (rnd.boolean()) mags[0] else -mags[0]);
                for (sv) |*v| v.* = exl3.f32ToF16Bits(if (rnd.boolean()) mags[1] else -mags[1]);
                f.words[g][p] = w;
                f.suh[g][p] = su;
                f.svh[g][p] = sv;
                const ci: c_int = @intCast(e);
                rg.projPtr(&f.banks[g], p).* = .{
                    .trellis = try host_side.made(mlx.mlx_array_new_data(w.ptr, &[_]c_int{ ci, @intCast(in_d / 16), @intCast(out_d / 16), @intCast(r[p]) }, 4, .uint16)),
                    .suh = try host_side.made(mlx.mlx_array_new_data(su.ptr, &[_]c_int{ ci, @intCast(in_d) }, 2, .float16)),
                    .svh = try host_side.made(mlx.mlx_array_new_data(sv.ptr, &[_]c_int{ ci, @intCast(out_d) }, 2, .float16)),
                };
            }
            f.experts += e;
        }
        f.rb = try rg.Ragged.init(s, f.banks[0..spec.rates.len]);
        f.x = mlx.mlx_array_new();
        f.slots = mlx.mlx_array_new();
        f.scores = mlx.mlx_array_new();
        try f.drawRows(alloc, rnd);
        return f;
    }

    /// The same banks under new rows: `rows` activations at `x_scale`, picks (`slots`, else random distinct experts)
    /// and scores drawn from `seed`. A sweep over row counts builds its banks once and redraws per row count.
    fn redraw(self: *Fixture, alloc: std.mem.Allocator, rows: usize, x_scale: f32, slots: ?[]const u32, seed: u64) !void {
        self.spec.rows = rows;
        self.spec.x_scale = x_scale;
        self.spec.slots = slots;
        var prng = std.Random.DefaultPrng.init(seed);
        try self.drawRows(alloc, prng.random());
    }

    fn drawRows(f: *Fixture, alloc: std.mem.Allocator, rnd: std.Random) !void {
        const spec = f.spec;
        for ([_]*mlx.mlx_array{ &f.x, &f.slots, &f.scores }) |a| {
            _ = mlx.mlx_array_free(a.*);
            a.* = mlx.mlx_array_new();
        }
        const xh = try alloc.alloc(u16, spec.rows * spec.hidden);
        f.xf = try alloc.alloc(f32, xh.len);
        for (xh, f.xf) |*b, *v| {
            b.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * spec.x_scale);
            v.* = exl3.f16BitsToF32(b.*);
        }
        f.slot_ids = try alloc.alloc(u32, spec.rows * spec.topk);
        // A row draws `topk` distinct experts: more than the fixture holds would never end.
        if (spec.slots == null and spec.topk > f.experts) return error.FixtureTopkOverExperts;
        if (spec.slots) |given| @memcpy(f.slot_ids, given) else for (0..spec.rows) |r| {
            const row = f.slot_ids[r * spec.topk ..][0..spec.topk];
            var k: usize = 0;
            while (k < spec.topk) {
                const pick = rnd.uintLessThan(u32, f.experts);
                if (std.mem.indexOfScalar(u32, row[0..k], pick) != null) continue;
                row[k] = pick;
                k += 1;
            }
        }
        f.score_vals = try alloc.alloc(f32, f.slot_ids.len);
        for (f.score_vals) |*v| v.* = 0.05 + rnd.float(f32) * 0.3;
        f.x = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(spec.rows), @intCast(spec.hidden) }, 2, .float16));
        f.slots = try host_side.made(mlx.mlx_array_new_data(f.slot_ids.ptr, &[_]c_int{@intCast(f.slot_ids.len)}, 1, .uint32));
        f.scores = try host_side.made(mlx.mlx_array_new_data(f.score_vals.ptr, &[_]c_int{@intCast(f.score_vals.len)}, 1, .float32));
    }

    fn deinit(self: *Fixture) void {
        self.rb.deinit();
        for (self.banks[0..self.spec.rates.len]) |*b| {
            for ([_]*root.Proj{ &b.gate, &b.up, &b.down }) |p| {
                _ = mlx.mlx_array_free(p.trellis);
                _ = mlx.mlx_array_free(p.suh);
                _ = mlx.mlx_array_free(p.svh);
            }
        }
        for ([_]mlx.mlx_array{ self.x, self.slots, self.scores }) |a| _ = mlx.mlx_array_free(a);
    }

    fn topk(self: *const Fixture) c_int {
        return @intCast(self.spec.topk);
    }
};

fn bytesOf(s: mlx.mlx_stream, a: mlx.mlx_array, out: *mlx.mlx_array) ![]const u8 {
    try mlx.check(mlx.mlx_contiguous(out, a, false, s));
    try mlx.check(mlx.mlx_array_eval(out.*));
    const p: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(out.*) orelse return error.Unreadable);
    return p[0 .. mlx.mlx_array_size(out.*) * mlx.mlx_array_itemsize(out.*)];
}

fn bytesPair(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array, ca: *mlx.mlx_array, cb: *mlx.mlx_array) ![2][]const u8 {
    try mlx.check(mlx.mlx_contiguous(ca, a, false, s));
    try mlx.check(mlx.mlx_contiguous(cb, b, false, s));
    const ev = mlx.mlx_vector_array_new_data(&.{ ca.*, cb.* }, 2);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    const pa: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(ca.*) orelse return error.Unreadable);
    const pb: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(cb.*) orelse return error.Unreadable);
    return .{
        pa[0 .. mlx.mlx_array_size(ca.*) * mlx.mlx_array_itemsize(ca.*)],
        pb[0 .. mlx.mlx_array_size(cb.*) * mlx.mlx_array_itemsize(cb.*)],
    };
}

/// Each slot's down inner plane from the served pair GEMV and fused down on its own group's bank, one
/// slot per call, assembled in slot order, then the served finish reduce over the concatenated svh.
fn servedComposition(s: mlx.mlx_stream, f: *const Fixture, out_dtype: mlx.mlx_dtype) !struct { inner: mlx.mlx_array, y: mlx.mlx_array } {
    const hidden: c_int = @intCast(f.spec.hidden);
    const inter: c_int = @intCast(f.spec.inter);
    var parts: [256]mlx.mlx_array = undefined;
    var made: usize = 0;
    defer for (parts[0..made]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (f.slot_ids, 0..) |e, i| {
        const g = f.rb.groupOf(e);
        const b = f.banks[g];
        const local: u32 = e - f.rb.base[g];
        const one = try host_side.made(mlx.mlx_array_new_data(&local, &[_]c_int{1}, 1, .uint32));
        defer _ = mlx.mlx_array_free(one);
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        const r: c_int = @intCast(i / f.spec.topk);
        try mlx.check(mlx.mlx_slice(&row, f.x, &[_]c_int{ r, 0 }, 2, &[_]c_int{ r + 1, hidden }, 2, &[_]c_int{ 1, 1 }, 2, s));
        const pair = if (mlx.getShape(b.gate.trellis)[3] == mlx.getShape(b.up.trellis)[3])
            try kernels.pairGemv(s, row, b.gate.suh, b.up.suh, b.gate.trellis, b.up.trellis, one, hidden, inter, 1, 1, 0)
        else blk: {
            const gp = try kernels.pairGemv(s, row, b.gate.suh, b.gate.suh, b.gate.trellis, b.gate.trellis, one, hidden, inter, 1, 1, 0);
            defer _ = mlx.mlx_array_free(gp[1]);
            const up = try kernels.pairGemv(s, row, b.up.suh, b.up.suh, b.up.trellis, b.up.trellis, one, hidden, inter, 1, 1, 0);
            defer _ = mlx.mlx_array_free(up[1]);
            break :blk .{ gp[0], up[0] };
        };
        defer _ = mlx.mlx_array_free(pair[0]);
        defer _ = mlx.mlx_array_free(pair[1]);
        parts[made] = try kernels.downGemvFusedMid(s, pair[0], pair[1], b.down.trellis, b.gate.svh, b.up.svh, b.down.suh, one, inter, hidden, 1);
        made += 1;
    }
    const inner = try rg.concat(s, parts[0..made]);
    errdefer _ = mlx.mlx_array_free(inner);
    const y = try kernels.downFinishReduce(s, inner, f.rb.svh[2], f.slots, f.scores, hidden, @intCast(f.spec.rows), f.topk(), out_dtype);
    return .{ .inner = inner, .y = y };
}

/// The routed SwiGLU in f32 from the host tile decode, each expert at its own rates.
fn hostTruth(alloc: std.mem.Allocator, f: *const Fixture, dec: exl3.Decode) ![]f32 {
    return hostTruthClamped(alloc, f, dec, 0);
}

fn hostTruthClamped(alloc: std.mem.Allocator, f: *const Fixture, dec: exl3.Decode, limit: f32) ![]f32 {
    const h = f.spec.hidden;
    const out = try alloc.alloc(f32, f.spec.rows * h);
    errdefer alloc.free(out);
    @memset(out, 0);
    const n_slots = f.slot_ids.len;
    if (n_slots == 0) return out;
    const n_experts: usize = f.experts;

    // Group picking slots by expert so each active expert decodes its tiles once across all rows that pick it.
    const counts = try alloc.alloc(usize, n_experts);
    defer alloc.free(counts);
    @memset(counts, 0);
    for (f.slot_ids) |e| counts[e] += 1;
    const offsets = try alloc.alloc(usize, n_experts + 1);
    defer alloc.free(offsets);
    var active_count: usize = 0;
    var cur: usize = 0;
    for (counts, 0..) |c, e| {
        offsets[e] = cur;
        cur += c;
        if (c > 0) active_count += 1;
    }
    offsets[n_experts] = cur;
    const active = try alloc.alloc(u32, active_count);
    defer alloc.free(active);
    const fill = try alloc.alloc(usize, n_experts);
    defer alloc.free(fill);
    @memcpy(fill, offsets[0..n_experts]);
    var ai: usize = 0;
    for (counts, 0..) |c, e| if (c > 0) {
        active[ai] = @intCast(e);
        ai += 1;
    };
    const grouped = try alloc.alloc(usize, n_slots);
    defer alloc.free(grouped);
    for (f.slot_ids, 0..) |e, si| {
        grouped[fill[e]] = si;
        fill[e] += 1;
    }
    const slot_dy = try alloc.alloc(f32, n_slots * h);
    defer alloc.free(slot_dy);

    const Vec = @Vector(16, f32);
    const Ctx = struct {
        f: *const Fixture,
        dec: exl3.Decode,
        limit: f32,
        offsets: []const usize,
        grouped: []const usize,
        active: []const u32,
        slot_dy: []f32,
        next: std.atomic.Value(usize),
        err: std.atomic.Value(bool),

        fn projBatch(
            srcs: []const f32,
            tr: []const u16,
            suh: []const u16,
            svh: []const u16,
            m: usize,
            in_f: usize,
            out_f: usize,
            n: u32,
            d: exl3.Decode,
            sc: []f32,
            dst: []f32,
        ) void {
            for (0..m) |k| {
                const srow = srcs[k * in_f ..][0..in_f];
                const crow = sc[k * in_f ..][0..in_f];
                for (srow, suh, crow) |v, sb, *o| o.* = v * exl3.f16BitsToF32(sb);
                var b: usize = 0;
                while (b < in_f) : (b += exl3.HAD_DIM) exl3.hadamard128(crow[b..][0..exl3.HAD_DIM]);
            }
            @memset(dst[0 .. m * out_f], 0);
            var tile_u16: [exl3.TILE_VALUES]u16 = undefined;
            var tile_f: [16]Vec = undefined;
            const ot = out_f / 16;
            for (0..in_f / 16) |tk| for (0..ot) |tn| {
                exl3.decodeTile(tr[(tk * ot + tn) * n ..][0..n], .{ .n = n }, d, &tile_u16);
                for (0..16) |r| {
                    var row_v: [16]f32 = undefined;
                    for (0..16) |c| row_v[c] = exl3.f16BitsToF32(tile_u16[r * 16 + c]);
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
                while (o < out_f) : (o += exl3.HAD_DIM) exl3.hadamard128(drow[o..][0..exl3.HAD_DIM]);
                for (drow, svh) |*v, sb| v.* *= exl3.f16BitsToF32(sb);
            }
        }

        fn work(self: *@This()) void {
            const hf = self.f.spec.hidden;
            const idf = self.f.spec.inter;
            const tiles = (hf / 16) * (idf / 16);
            const pa = std.heap.page_allocator;
            var max_m: usize = 0;
            for (self.active) |e| max_m = @max(max_m, self.offsets[e + 1] - self.offsets[e]);
            const x_buf = pa.alloc(f32, max_m * hf) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(x_buf);
            const sc_buf = pa.alloc(f32, max_m * @max(hf, idf)) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(sc_buf);
            const gy_buf = pa.alloc(f32, max_m * idf) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(gy_buf);
            const uy_buf = pa.alloc(f32, max_m * idf) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(uy_buf);
            const dy_buf = pa.alloc(f32, max_m * hf) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(dy_buf);

            while (true) {
                const idx = self.next.fetchAdd(1, .monotonic);
                if (idx >= self.active.len) break;
                const e = self.active[idx];
                const lo = self.offsets[e];
                const hi = self.offsets[e + 1];
                const slots = self.grouped[lo..hi];
                const m = slots.len;
                const g = self.f.rb.groupOf(e);
                const l = e - self.f.rb.base[g];
                const r = self.f.spec.rates[g];
                for (slots, 0..) |si, k| {
                    @memcpy(x_buf[k * hf ..][0..hf], self.f.xf[(si / self.f.spec.topk) * hf ..][0..hf]);
                }
                projBatch(x_buf, self.f.words[g][0][l * tiles * r[0] ..][0 .. tiles * r[0]], self.f.suh[g][0][l * hf ..][0..hf], self.f.svh[g][0][l * idf ..][0..idf], m, hf, idf, r[0], self.dec, sc_buf, gy_buf);
                projBatch(x_buf, self.f.words[g][1][l * tiles * r[1] ..][0 .. tiles * r[1]], self.f.suh[g][1][l * hf ..][0..hf], self.f.svh[g][1][l * idf ..][0..idf], m, hf, idf, r[1], self.dec, sc_buf, uy_buf);
                for (gy_buf[0 .. m * idf], uy_buf[0 .. m * idf]) |*gv, u_raw| {
                    if (self.limit > 0) {
                        const gc = @min(gv.*, self.limit);
                        const u = std.math.clamp(u_raw, -self.limit, self.limit);
                        gv.* = (gc / (1.0 + @exp(-gc))) * u;
                    } else if (self.limit < 0) {
                        const mag = -self.limit;
                        const silu = @min(gv.* / (1.0 + @exp(-gv.*)), mag);
                        const u = std.math.clamp(u_raw, -mag, mag);
                        gv.* = silu * u;
                    } else {
                        gv.* = (gv.* / (1.0 + @exp(-gv.*))) * u_raw;
                    }
                }
                projBatch(gy_buf, self.f.words[g][2][l * tiles * r[2] ..][0 .. tiles * r[2]], self.f.suh[g][2][l * idf ..][0..idf], self.f.svh[g][2][l * hf ..][0..hf], m, idf, hf, r[2], self.dec, sc_buf, dy_buf);
                for (slots, 0..) |si, k| {
                    @memcpy(self.slot_dy[si * hf ..][0..hf], dy_buf[k * hf ..][0..hf]);
                }
            }
        }
    };
    var ctx: Ctx = .{
        .f = f,
        .dec = dec,
        .limit = limit,
        .offsets = offsets,
        .grouped = grouped,
        .active = active,
        .slot_dy = slot_dy,
        .next = std.atomic.Value(usize).init(0),
        .err = std.atomic.Value(bool).init(false),
    };
    const cpus = std.Thread.getCpuCount() catch 4;
    const n_threads = @min(@min(active.len, cpus), 12);
    if (n_threads <= 1) {
        ctx.work();
    } else {
        var threads: [11]std.Thread = undefined;
        var spawned: usize = 0;
        for (0..n_threads - 1) |ti| {
            threads[ti] = std.Thread.spawn(.{}, Ctx.work, .{&ctx}) catch break;
            spawned += 1;
        }
        ctx.work();
        for (threads[0..spawned]) |th| th.join();
    }
    if (ctx.err.load(.acquire)) return error.OutOfMemory;
    for (f.score_vals, 0..) |w, si| {
        const dy = slot_dy[si * h ..][0..h];
        for (out[(si / f.spec.topk) * h ..][0..h], dy) |*o, v| o.* += w * v;
    }
    return out;
}

fn relRms(got: []const f32, want: []const f32) f64 {
    var ss: f64 = 0;
    var ref: f64 = 0;
    for (got, want) |a, b| {
        ss += (@as(f64, a) - b) * (@as(f64, a) - b);
        ref += @as(f64, b) * b;
    }
    return @sqrt(ss / @max(ref, 1e-30));
}

fn toF32(s: mlx.mlx_stream, a: mlx.mlx_array, out: *mlx.mlx_array) ![]const f32 {
    try mlx.check(mlx.mlx_astype(out, a, .float32, s));
    try mlx.check(mlx.mlx_array_eval(out.*));
    const p = mlx.mlx_array_data_float32(out.*) orelse return error.Unreadable;
    return p[0..mlx.mlx_array_size(out.*)];
}

/// The served codebooks at their pack windows; PAIR1's rates are its rows.
const CODEBOOKS = [_]exl3.Decode{
    .{ .codebook = .mcg, .window = .w16 },
    .{ .codebook = .alpha, .window = .w15 },
    exl3.Decode.tabled(.spec1, .w15),
    exl3.Decode.tabled(.std1, .w15),
    .{ .codebook = .pair1, .window = .w16 },
    // Shipping per-rate `spec1-w16` table at a window other than its own: each rate group decodes its own row across 24..64.
    .{ .codebook = .spec1, .window = .w9, .table = codebook_tables.indexOf("spec1-w16") },
};

test "a bank's parts on the engine's stream are joined there: none is lent to MLX" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    var parts: [2]mlx.mlx_array = undefined;
    {
        const scope = mlx.engine.enter(s);
        defer scope.end();
        for (&parts, [_][2]u16{ .{ 1, 2 }, .{ 3, 4 } }) |*p, v| p.* = mlx.mlx_array_new_data(&v, &[_]c_int{2}, 1, .uint16);
    }
    defer for (parts) |p| {
        _ = mlx.mlx_array_free(p);
    };
    const joined = try rg.concat(s, &parts);
    defer _ = mlx.mlx_array_free(joined);
    try mlx.check(mlx.mlx_array_eval(joined));
    try std.testing.expectEqualSlices(u16, &.{ 1, 2, 3, 4 }, mlx.mlx_array_data_uint16(joined).?[0..4]);
}

test "exl3 rate groups: a slot's planes keep their bytes at the rates outside K1.5 to K4 and with gate and up apart" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    kernels.setDecodeParams(.{ .codebook = .alpha, .window = .w15 });
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const rates = [_][3]u32{ .{ 16, 16, 128 }, .{ 128, 128, 16 }, .{ 24, 48, 36 }, .{ 64, 40, 64 }, .{ 18, 112, 72 } };
    const experts = [_]u32{ 2, 1, 3, 2, 1 };
    var f = try Fixture.init(arena.allocator(), s, .{ .rates = &rates, .experts = &experts, .rows = 3, .topk = 5 });
    defer f.deinit();
    const want = try servedComposition(s, &f, .float32);
    defer _ = mlx.mlx_array_free(want.inner);
    defer _ = mlx.mlx_array_free(want.y);
    var cw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cw);
    const want_bytes = try bytesOf(s, want.y, &cw);
    const y = try rg.moeDecode(s, f.x, &f.rb, f.slots, f.scores, f.topk(), .float32, null, null);
    defer _ = mlx.mlx_array_free(y);
    var cy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cy);
    try t.expectEqualSlices(u8, want_bytes, try bytesOf(s, y, &cy));
}

test "exl3 rate groups: decode rows hold the f32-truth bar for every codebook, in pack and tile-major order, self-preparing and prepared" {
    const t = std.testing;
    const ms = mlx.gpuStream();
    if (!mlx.streamIsGpu(ms)) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    defer rg.preparedForcePtr().* = null;
    const Arm = struct { tm: bool, prepared: bool };
    const per_cb = [_][]const Arm{
        &.{.{ .tm = false, .prepared = false }},
        &.{.{ .tm = true, .prepared = true }},
        &.{ .{ .tm = false, .prepared = true }, .{ .tm = true, .prepared = false } },
        &.{.{ .tm = true, .prepared = true }},
        &.{ .{ .tm = false, .prepared = false }, .{ .tm = true, .prepared = true } },
        &.{ .{ .tm = false, .prepared = true }, .{ .tm = true, .prepared = false } },
    };
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 24, 24, 48 }, .{ 48, 48, 48 } };
    const experts = [_]u32{ 6, 3, 7 };
    const spec: Spec = .{ .hidden = 512, .inter = 256, .rates = &rates, .experts = &experts, .rows = 4, .topk = 8, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 40 };
    for (CODEBOOKS, per_cb, 0..) |dec, arms, which| {
        kernels.setDecodeParams(dec);
        defer kernels.setDecodeParams(.mul1);
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        var want: []f32 = &.{};
        // 1. Cooler (precompiled sushi.metallib): full 6 codebooks x pack/tile-major x self-preparing/prepared sweep.
        {
            mlx.engine.enabled = true;
            const es = mlx.engine.stream();
            const scope = mlx.engine.enter(es);
            defer scope.end();
            defer side_cache.dropAll(1);

            var f = try Fixture.init(alloc, es, spec);
            defer f.deinit();
            var tm: ?rg.Ragged = null;
            defer if (tm) |*m| m.deinit();
            want = try hostTruth(alloc, &f, dec);
            var cys: [2]mlx.mlx_array = @splat(.{});
            var made: usize = 0;
            defer for (cys[0..made]) |cy| {
                _ = mlx.mlx_array_free(cy);
            };
            const ev = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ev);
            for (arms) |arm| {
                const rb: *const rg.Ragged = if (arm.tm) blk: {
                    if (tm == null) tm = try rg.tileMajorCopy(es, &f.rb);
                    break :blk &tm.?;
                } else &f.rb;
                rg.preparedForcePtr().* = arm.prepared;
                const y = try rg.moeDecode(es, f.x, rb, f.slots, f.scores, f.topk(), .float32, null, null);
                defer _ = mlx.mlx_array_free(y);
                cys[made] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&cys[made], y, .float32, es));
                try mlx.check(mlx.mlx_vector_array_append_value(ev, cys[made]));
                made += 1;
            }
            try mlx.check(mlx.mlx_eval(ev));
            for (cys[0..made]) |cy| {
                const p = mlx.mlx_array_data_float32(cy) orelse return error.Unreadable;
                const got = p[0..mlx.mlx_array_size(cy)];
                for (got) |v| try t.expect(std.math.isFinite(v));
                try t.expect(relRms(got, want) < 0.01);
            }
        }
        _ = which;
    }
}

test "PAIR1 W18 v3 mixed rates match host truth in decode and prefill" {
    const t = std.testing;
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w18, .table = codebook_tables.indexOf("pair1-w18-v3") };
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    const rates = [_][3]u32{ .{ 32, 38, 46 }, .{ 66, 68, 70 }, .{ 74, 76, 78 }, .{ 80, 80, 48 } };
    const experts = [_]u32{ 3, 3, 3, 3 };
    for ([_]usize{ 1, 40 }) |rows| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        var f = try Fixture.init(alloc, s, .{ .hidden = 256, .inter = 128, .rates = &rates, .experts = &experts, .rows = rows, .topk = 10, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 40 });
        defer f.deinit();
        const limit: c_int = 10;
        const want = try hostTruthClamped(alloc, &f, dec, @floatFromInt(limit));
        const y = if (rows <= kernels.DECODE_ROWS_MAX)
            try rg.moeDecodeClamped(s, f.x, &f.rb, f.slots, f.scores, f.topk(), .float32, null, null, limit)
        else
            try rg.moePrefillClamped(s, f.x, &f.rb, f.slots, f.scores, f.topk(), limit);
        defer _ = mlx.mlx_array_free(y);
        var cy = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cy);
        const got = try toF32(s, y, &cy);
        for (got) |v| try t.expect(std.math.isFinite(v));
        const bar: f64 = if (rows > kernels.DECODE_ROWS_MAX and routedPrefillI8(&f.rb, dec, rows, f.topk())) 0.05 else 0.01;
        try t.expect(relRms(got, want) < bar);
    }
}

test "exl3 rate groups: a clamped SwiGLU holds the f32-truth bar at decode and prefill where the clamp is live" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    const limit: c_int = 10;
    // The codebook never reaches the clamp: one is enough here.
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 }, .{ 48, 48, 64 } };
    const experts = [_]u32{ 5, 3, 4 };
    for ([_]usize{ 4, 40 }) |rows| {
        var f = try Fixture.init(alloc, s, .{ .hidden = 512, .inter = 256, .rates = &rates, .experts = &experts, .rows = rows, .topk = 6, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 400 });
        defer f.deinit();
        const want = try hostTruthClamped(alloc, &f, dec, @floatFromInt(limit));
        // The clamp moves the answer at these magnitudes.
        try t.expect(relRms(try hostTruth(alloc, &f, dec), want) > 0.1);
        const y = if (rows <= kernels.DECODE_ROWS_MAX)
            try rg.moeDecodeClamped(s, f.x, &f.rb, f.slots, f.scores, f.topk(), .float32, null, null, limit)
        else
            try rg.moePrefillClamped(s, f.x, &f.rb, f.slots, f.scores, f.topk(), limit);
        defer _ = mlx.mlx_array_free(y);
        var cy = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cy);
        const got = try toF32(s, y, &cy);
        for (got) |v| try t.expect(std.math.isFinite(v));
        const bar: f64 = if (rows > kernels.DECODE_ROWS_MAX and routedPrefillI8(&f.rb, dec, rows, f.topk())) 0.05 else 0.01;
        const err = relRms(got, want);
        if (err >= bar) std.debug.print("clamped rows {d}: relRms {d} (bar {d})\n", .{ rows, err, bar });
        try t.expect(err < bar);
    }
}

test "exl3 rate groups: post-SiLU clamped SwiGLU limit=7 distinguishes gate>7 from pre-SiLU and holds f64 truth across decode, prefill, pair_major, shared-fused, and root" {
    const t = std.testing;
    const ms = mlx.gpuStream();
    if (!mlx.streamIsGpu(ms)) return error.SkipZigTest;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    defer rg.preparedForcePtr().* = null;

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 }, .{ 48, 48, 64 } };
    const experts = [_]u32{ 5, 3, 4 };

    // Parts A-D run on Cooler (precompiled sushi.metallib); Part E below cross-checks MLX JIT vs Cooler byte-for-byte.
    {
        const prev_eng = mlx.engine.enabled;
        defer mlx.engine.enabled = prev_eng;
        mlx.engine.enabled = true;
        const s = mlx.engine.stream();
        const scope = mlx.engine.enter(s);
        defer scope.end();
        defer side_cache.dropAll(1);

        // Part A: Direct kernel proof on g = 10.0 > 7.0.
        {
            const dim: usize = 128;
            const nslots: usize = 2;
            const sqrt128: f32 = @sqrt(128.0);
            var ig_h: [nslots * dim]u16 = @splat(0);
            var iu_h: [nslots * dim]u16 = @splat(0);
            ig_h[0] = exl3.f32ToF16Bits(10.0 * sqrt128);
            iu_h[0] = exl3.f32ToF16Bits(1.0);
            ig_h[dim] = exl3.f32ToF16Bits(10.0 * sqrt128);
            iu_h[dim] = exl3.f32ToF16Bits(10.0 * sqrt128);
            var ones: [nslots * dim]u16 = @splat(exl3.f32ToF16Bits(1.0));
            var suhd_h: [nslots * dim]u16 = @splat(exl3.f32ToF16Bits(1.0));
            for (suhd_h[dim .. 2 * dim]) |*v| v.* = exl3.f32ToF16Bits(1.0 / 64.0);
            const slot_ids = [_]u32{ 0, 1 };

            const ig_a = try host_side.made(mlx.mlx_array_new_data(&ig_h, &[_]c_int{ nslots, dim }, 2, .float16));
            defer _ = mlx.mlx_array_free(ig_a);
            const iu_a = try host_side.made(mlx.mlx_array_new_data(&iu_h, &[_]c_int{ nslots, dim }, 2, .float16));
            defer _ = mlx.mlx_array_free(iu_a);
            const sv_a = try host_side.made(mlx.mlx_array_new_data(&ones, &[_]c_int{ nslots, dim }, 2, .float16));
            defer _ = mlx.mlx_array_free(sv_a);
            const suhd_a = try host_side.made(mlx.mlx_array_new_data(&suhd_h, &[_]c_int{ nslots, dim }, 2, .float16));
            defer _ = mlx.mlx_array_free(suhd_a);
            const sl_a = try host_side.made(mlx.mlx_array_new_data(&slot_ids, &[_]c_int{nslots}, 1, .uint32));
            defer _ = mlx.mlx_array_free(sl_a);

            // 1. midSwigluPrepWithLimit (`MID_MULTI_SOURCE`) and downLanePrepare (`DOWN_LANE_MID_SOURCE`).
            inline for (.{ kernels.midSwigluPrepWithLimit, kernels.downLanePrepare }) |fn_mid| {
                const post = try fn_mid(s, ig_a, iu_a, sv_a, sv_a, suhd_a, sl_a, dim, nslots, -7);
                defer _ = mlx.mlx_array_free(post);
                const pre = try fn_mid(s, ig_a, iu_a, sv_a, sv_a, suhd_a, sl_a, dim, nslots, 7);
                defer _ = mlx.mlx_array_free(pre);
                var cp = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cp);
                var cr = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cr);
                try mlx.check(mlx.mlx_astype(&cp, post, .float32, s));
                try mlx.check(mlx.mlx_astype(&cr, pre, .float32, s));
                const ev = mlx.mlx_vector_array_new_data(&.{ cp, cr }, 2);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
                const pv = (mlx.mlx_array_data_float32(cp) orelse return error.Unreadable)[0..mlx.mlx_array_size(cp)];
                const rv = (mlx.mlx_array_data_float32(cr) orelse return error.Unreadable)[0..mlx.mlx_array_size(cr)];
                try t.expectApproxEqAbs(@as(f32, 7.0), pv[0], 1e-4);
                try t.expectApproxEqAbs(@as(f32, 6.9921875), rv[0], 1e-4);
                try t.expect(pv[0] > rv[0] + 0.005);
                try t.expectApproxEqAbs(@as(f32, 8.6640625), pv[dim], 1e-3);
                try t.expectApproxEqAbs(@as(f32, 8.65625), rv[dim], 1e-3);
                try t.expect(pv[dim] > rv[dim] + 0.005);
            }

            // 2. midMixed (`sushi_trellis_rg_mid_pclamp7` vs `sushi_trellis_rg_mid_clamp7`).
            const nsplit = kernels.pairSplitCountFor(512);
            const ig_f = try alloc.alloc(f32, nslots * nsplit * dim);
            const iu_f = try alloc.alloc(f32, nslots * nsplit * dim);
            @memset(ig_f, 0);
            @memset(iu_f, 0);
            ig_f[0] = 10.0 * sqrt128;
            iu_f[0] = 1.0;
            ig_f[nsplit * dim] = 10.0 * sqrt128;
            iu_f[nsplit * dim] = 10.0 * sqrt128;
            const ig_fa = try host_side.made(mlx.mlx_array_new_data(ig_f.ptr, &[_]c_int{ @intCast(nslots * nsplit), dim }, 2, .float32));
            defer _ = mlx.mlx_array_free(ig_fa);
            const iu_fa = try host_side.made(mlx.mlx_array_new_data(iu_f.ptr, &[_]c_int{ @intCast(nslots * nsplit), dim }, 2, .float32));
            defer _ = mlx.mlx_array_free(iu_fa);
            var dummy_rb: rg.Ragged = .{};
            dummy_rb.hidden = 512;
            dummy_rb.inter = dim;
            dummy_rb.svh = .{ sv_a, sv_a, sv_a };
            dummy_rb.suh = .{ sv_a, sv_a, suhd_a };
            const rg_post = try rg.midMixed(s, .{ ig_fa, iu_fa }, &dummy_rb, sl_a, -7);
            defer _ = mlx.mlx_array_free(rg_post);
            const rg_pre = try rg.midMixed(s, .{ ig_fa, iu_fa }, &dummy_rb, sl_a, 7);
            defer _ = mlx.mlx_array_free(rg_pre);
            var cp2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cp2);
            var cr2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cr2);
            try mlx.check(mlx.mlx_astype(&cp2, rg_post, .float32, s));
            try mlx.check(mlx.mlx_astype(&cr2, rg_pre, .float32, s));
            const ev2 = mlx.mlx_vector_array_new_data(&.{ cp2, cr2 }, 2);
            defer _ = mlx.mlx_vector_array_free(ev2);
            try mlx.check(mlx.mlx_eval(ev2));
            const pv2 = (mlx.mlx_array_data_float32(cp2) orelse return error.Unreadable)[0..mlx.mlx_array_size(cp2)];
            const rv2 = (mlx.mlx_array_data_float32(cr2) orelse return error.Unreadable)[0..mlx.mlx_array_size(cr2)];
            try t.expectApproxEqAbs(@as(f32, 7.0), pv2[0], 1e-4);
            try t.expectApproxEqAbs(@as(f32, 6.9921875), rv2[0], 1e-4);
            try t.expect(pv2[0] > rv2[0] + 0.005);
            try t.expectApproxEqAbs(@as(f32, 8.6640625), pv2[dim], 1e-3);
        }

        // Part B: End-to-end pair_major + pack rate-group decode (rg_mid & rg_down) and prefill (mid_swiglu / i8) at limit=7.
        for ([_]usize{ 4, 40 }) |rows| {
            var f = try Fixture.init(alloc, s, .{ .hidden = 512, .inter = 256, .rates = &rates, .experts = &experts, .rows = rows, .topk = 6, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 400 });
            defer f.deinit();
            const want_post = try hostTruthClamped(alloc, &f, dec, -7.0);
            const want_unclamped = try hostTruth(alloc, &f, dec);
            try t.expect(relRms(want_unclamped, want_post) > 0.1);
            if (rows <= kernels.DECODE_ROWS_MAX) {
                var tm = try rg.tileMajorCopy(s, &f.rb);
                defer tm.deinit();
                var cys: [2]mlx.mlx_array = @splat(.{});
                defer for (cys) |cy| {
                    if (cy.ctx != null) _ = mlx.mlx_array_free(cy);
                };
                for ([_]bool{ false, true }, 0..) |prep_arm, pi| {
                    rg.preparedForcePtr().* = prep_arm;
                    const y = try rg.moeDecodePostSiluClamped(s, f.x, &tm, f.slots, f.scores, f.topk(), .float32, null, null, 7);
                    defer _ = mlx.mlx_array_free(y);
                    cys[pi] = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_astype(&cys[pi], y, .float32, s));
                }
                rg.preparedForcePtr().* = null;
                const ev = mlx.mlx_vector_array_new_data(&cys, 2);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
                for (cys) |cy| {
                    const got = (mlx.mlx_array_data_float32(cy) orelse return error.Unreadable)[0..mlx.mlx_array_size(cy)];
                    for (got) |v| try t.expect(std.math.isFinite(v));
                    try t.expect(relRms(got, want_post) < 0.01);
                }
            } else {
                const y = try rg.moePrefillPostSiluClamped(s, f.x, &f.rb, f.slots, f.scores, f.topk(), 7);
                defer _ = mlx.mlx_array_free(y);
                var cy = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cy);
                const got = try toF32(s, y, &cy);
                for (got) |v| try t.expect(std.math.isFinite(v));
                const bar: f64 = if (routedPrefillI8(&f.rb, dec, rows, f.topk())) 0.05 else 0.01;
                try t.expect(relRms(got, want_post) < bar);
            }
        }

        // Part C: Shared-fused decode (`fz_mid` at rows=1 & `fz_mid_snax` at rows=4) and prefill (`fz_prefill_mid`) with post-SiLU -7.
        {
            rg.preparedForcePtr().* = true;
            defer rg.preparedForcePtr().* = null;
            var f = try sharedLayer(alloc, s, 512, 512, &rates, &experts, 6, 0x51a);
            defer f.deinit();
            var se = try sharedOf(&f);
            defer freeBank(&se.bank);
            for ([_]usize{ 1, 4 }) |rows| {
                try f.redraw(alloc, rows, 400, null, 0x51a + rows);
                const xb = try rg.cast(s, f.x, .bfloat16);
                defer _ = mlx.mlx_array_free(xb);
                var x3 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x3);
                try mlx.check(mlx.mlx_reshape(&x3, xb, &[_]c_int{ 1, @intCast(rows), f.rb.hidden }, 3, s));
                const zeros = try rg.zeroSlots(rows);
                var z3 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(z3);
                try mlx.check(mlx.mlx_reshape(&z3, zeros, &[_]c_int{ 1, @intCast(rows), 1 }, 3, s));
                var o3 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(o3);
                try mlx.check(mlx.mlx_ones(&o3, &[_]c_int{ 1, @intCast(rows), 1 }, 3, .float32, s));
                const sy3 = try root.moePostSiluClamped(s, x3, se.bank, z3, o3, se.dec, 7);
                defer _ = mlx.mlx_array_free(sy3);
                var sy = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sy);
                try mlx.check(mlx.mlx_reshape(&sy, sy3, &[_]c_int{ @intCast(rows), f.rb.hidden }, 2, s));
                kernels.setDecodeParams(dec);
                const want = try rg.moeDecodePostSiluClamped(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, sy, null, 7);
                defer _ = mlx.mlx_array_free(want);
                const got = (try rg.moeDecodeClampedSharedFused(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, -7)) orelse return error.TestUnexpectedResult;
                defer _ = mlx.mlx_array_free(got);
                var cw = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cw);
                var cg = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cg);
                if (!rg.sharedNaxActive(@intCast(rows), &f.rb, se)) {
                    const pair = try bytesPair(s, want, got, &cw, &cg);
                    try t.expectEqualSlices(u8, pair[0], pair[1]);
                } else {
                    try mlx.check(mlx.mlx_astype(&cw, want, .float32, s));
                    try mlx.check(mlx.mlx_astype(&cg, got, .float32, s));
                    const ev = mlx.mlx_vector_array_new_data(&.{ cw, cg }, 2);
                    defer _ = mlx.mlx_vector_array_free(ev);
                    try mlx.check(mlx.mlx_eval(ev));
                    const wv = (mlx.mlx_array_data_float32(cw) orelse return error.Unreadable)[0..mlx.mlx_array_size(cw)];
                    const gv = (mlx.mlx_array_data_float32(cg) orelse return error.Unreadable)[0..mlx.mlx_array_size(cg)];
                    var max_diff: f32 = 0;
                    var max_ref: f32 = 0;
                    for (wv, gv) |a, b| {
                        try t.expect(std.math.isFinite(b));
                        max_diff = @max(max_diff, @abs(a - b));
                        max_ref = @max(max_ref, @abs(a));
                    }
                    try t.expect(max_diff <= @max(@as(f32, 2e-2), max_ref * 1e-2));
                }
            }
            try f.redraw(alloc, 32, 400, null, 0x51a + 32);
            const xb = try rg.cast(s, f.x, .bfloat16);
            defer _ = mlx.mlx_array_free(xb);
            const prev_df = kernels.denseI8FastForcePtr().*;
            defer kernels.denseI8FastForcePtr().* = prev_df;
            kernels.denseI8FastForcePtr().* = false;
            kernels.setDecodeParams(dec);
            const want_pf = try rg.moePrefillClampedSharedSeparate(s, xb, &f.rb, f.slots, f.scores, f.topk(), -7, se);
            defer _ = mlx.mlx_array_free(want_pf);
            kernels.setDecodeParams(dec);
            const got_pf = (try rg.moePrefillClampedSharedFused(s, xb, &f.rb, f.slots, f.scores, f.topk(), -7, se)) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(got_pf);
            var cw2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cw2);
            var cg2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cg2);
            const pair_pf = try bytesPair(s, want_pf, got_pf, &cw2, &cg2);
            try t.expectEqualSlices(u8, pair_pf[0], pair_pf[1]);
        }

        // Part D: `root.moePostSiluClamped` (uniform bank decode lane + prefill sorted GEMM) vs f64 truth + error checks.
        {
            const single_rates = [_][3]u32{.{ 32, 32, 32 }};
            const single_experts = [_]u32{4};
            for ([_]usize{ 1, 24 }) |rows| {
                var f = try Fixture.init(alloc, s, .{ .hidden = 256, .inter = 256, .rates = &single_rates, .experts = &single_experts, .rows = rows, .topk = 2, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 400 });
                defer f.deinit();
                const xb = try rg.cast(s, f.x, .bfloat16);
                defer _ = mlx.mlx_array_free(xb);
                var x3 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x3);
                try mlx.check(mlx.mlx_reshape(&x3, xb, &[_]c_int{ 1, @intCast(rows), 256 }, 3, s));
                var ids3 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ids3);
                try mlx.check(mlx.mlx_reshape(&ids3, f.slots, &[_]c_int{ 1, @intCast(rows), 2 }, 3, s));
                var sc3 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sc3);
                try mlx.check(mlx.mlx_reshape(&sc3, f.scores, &[_]c_int{ 1, @intCast(rows), 2 }, 3, s));

                if (rows == 1) {
                    try expectError(error.InvalidTrellisClamp, root.moePostSiluClamped(s, x3, f.banks[0], ids3, sc3, dec, 0));
                    try expectError(error.InvalidTrellisClamp, root.moePostSiluClamped(s, x3, f.banks[0], ids3, sc3, dec, -7));
                    try expectError(error.InvalidTrellisClamp, root.moePostSiluClamped(s, x3, f.banks[0], ids3, sc3, dec, 129));
                }
                const want = try hostTruthClamped(alloc, &f, dec, -7.0);
                const y = try root.moePostSiluClamped(s, x3, f.banks[0], ids3, sc3, dec, 7);
                defer _ = mlx.mlx_array_free(y);
                var cy = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cy);
                const got = try toF32(s, y, &cy);
                for (got) |v| try t.expect(std.math.isFinite(v));
                try t.expect(relRms(got, want) < 0.02);
            }
        }
    }

    // Part E: Cooler engine stream (precompiled `sushi.metallib` FC_I41 / CLAMP_LIMIT=263) matches MLX stream byte-for-byte
    // across `rg_mid_pclamp7`, `rg_down_..._pclamp7_tm`, and `mid_swiglu` prefill.
    {
        const was = mlx.engine.enabled;
        mlx.engine.enabled = true;
        defer mlx.engine.enabled = was;
        const e = mlx.engine.stream();
        kernels.setDecodeParams(dec);
        for ([_]usize{ 4, 40 }) |rows| {
            var f = try Fixture.init(alloc, ms, .{ .hidden = 512, .inter = 256, .rates = &rates, .experts = &experts, .rows = rows, .topk = 6, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 400 });
            defer f.deinit();
            if (rows <= kernels.DECODE_ROWS_MAX) {
                var tm = try rg.tileMajorCopy(ms, &f.rb);
                defer tm.deinit();
                for ([_]bool{ false, true }) |prep_arm| {
                    rg.preparedForcePtr().* = prep_arm;
                    const y_mlx = try rg.moeDecodePostSiluClamped(ms, f.x, &tm, f.slots, f.scores, f.topk(), .float32, null, null, 7);
                    defer _ = mlx.mlx_array_free(y_mlx);
                    const y_eng = try rg.moeDecodePostSiluClamped(e, f.x, &tm, f.slots, f.scores, f.topk(), .float32, null, null, 7);
                    defer _ = mlx.mlx_array_free(y_eng);
                    var cm = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(cm);
                    var ce = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(ce);
                    try t.expectEqualSlices(u8, try bytesOf(ms, y_mlx, &cm), try bytesOf(e, y_eng, &ce));
                }
                rg.preparedForcePtr().* = null;
            } else {
                const y_mlx = try rg.moePrefillPostSiluClamped(ms, f.x, &f.rb, f.slots, f.scores, f.topk(), 7);
                defer _ = mlx.mlx_array_free(y_mlx);
                const y_eng = try rg.moePrefillPostSiluClamped(e, f.x, &f.rb, f.slots, f.scores, f.topk(), 7);
                defer _ = mlx.mlx_array_free(y_eng);
                var cm = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cm);
                var ce = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ce);
                try t.expectEqualSlices(u8, try bytesOf(ms, y_mlx, &cm), try bytesOf(e, y_eng, &ce));
            }
        }
    }
}

/// Verify routes over 56 experts in four groups: random, every row on one set, no two rows sharing, and a common
/// core plus a private pick per row.
fn plantedPicks(alloc: std.mem.Allocator, kind: usize, rows: usize, topk: usize) !?[]u32 {
    if (kind == 0) return null;
    const core = [_]u32{ 1, 22, 35, 50, 19, 47 };
    const out = try alloc.alloc(u32, rows * topk);
    for (0..rows) |r| for (0..topk) |i| {
        out[r * topk + i] = switch (kind) {
            1 => core[i],
            2 => @intCast((r * topk + i) % 56),
            else => if (i < topk - 1) core[i] else @intCast(2 + (r * 3) % 17 + (r % 2) * 20),
        };
    };
    return out;
}

test "exl3 rate groups: verify rows grouped by expert write the per-slot chain's bytes on every planted route, 2 to 16 rows" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    const limit: c_int = 10;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 }, .{ 48, 48, 64 }, .{ 32, 26, 24 } };
    const experts = [_]u32{ 20, 12, 16, 8 };
    // One bank for every row count and route: only the rows are redrawn.
    var f = try Fixture.init(alloc, s, .{ .hidden = 512, .inter = 256, .rates = &rates, .experts = &experts, .rows = 1, .topk = 6, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 400 });
    defer f.deinit();
    kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
    defer kernels.setDecodeParams(.mul1);
    defer rg.preparedForcePtr().* = null;
    defer rg.group_force = null;
    rg.preparedForcePtr().* = true;
    for ([_]usize{ 2, 9, 16 }) |rows| {
        for (0..4) |kind| {
            try f.redraw(alloc, rows, 400, try plantedPicks(alloc, kind, rows, 6), 0x5eed);
            rg.group_force = 0;
            const one = try rg.moeDecodeClamped(s, f.x, &f.rb, f.slots, f.scores, f.topk(), .float32, null, null, limit);
            defer _ = mlx.mlx_array_free(one);
            rg.group_force = null;
            kernels.grouped_widest = 0;
            const y = try rg.moeDecodeClamped(s, f.x, &f.rb, f.slots, f.scores, f.topk(), .float32, null, null, limit);
            defer _ = mlx.mlx_array_free(y);
            try t.expectEqual(kernels.GROUP_BUCKETS[0], kernels.grouped_widest);
            var c0 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c0);
            var c1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c1);
            const pair = try bytesPair(s, one, y, &c0, &c1);
            try t.expectEqualSlices(u8, pair[0], pair[1]);
        }
    }
}

test "exl3 rate groups: on the engine a prefill's groups hold the f32-truth bar in one plane, with no combine" {
    const t = std.testing;
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const limit: c_int = 10;
    const dec = exl3.Decode.tabled(.spec1, .w15);
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 }, .{ 48, 48, 64 }, .{ 32, 26, 24 } };
    const experts = [_]u32{ 20, 12, 16, 8 };
    var f = try Fixture.init(alloc, s, .{ .hidden = 512, .inter = 256, .rates = &rates, .experts = &experts, .rows = 64, .topk = 6, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 400 });
    defer f.deinit();
    const want = try hostTruthClamped(alloc, &f, dec, @floatFromInt(limit));
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const e = mlx.engine.stream();
    const combines = rg.combineCount();
    const got = try rg.moePrefillClamped(e, f.x, &f.rb, f.slots, f.scores, f.topk(), limit);
    defer _ = mlx.mlx_array_free(got);
    var c1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c1);
    // Read on the host: a cast would run on the engine's stream too.
    const bytes = try bytesOf(e, got, &c1);
    const vals = try alloc.alloc(f32, want.len);
    switch (mlx.mlx_array_dtype(got)) {
        .float32 => for (vals, std.mem.bytesAsSlice(f32, bytes)) |*v, b| {
            v.* = b;
        },
        .float16 => for (vals, std.mem.bytesAsSlice(u16, bytes)) |*v, b| {
            v.* = exl3.f16BitsToF32(b);
        },
        else => return error.TestUnexpectedResult,
    }
    for (vals) |v| try t.expect(std.math.isFinite(v));
    const bar: f64 = if (routedPrefillI8(&f.rb, dec, 64, f.topk())) 0.05 else 0.01;
    const err = relRms(vals, want);
    if (err >= bar) std.debug.print("engine prefill: relRms {d} (bar {d})\n", .{ err, bar });
    try t.expect(err < bar);
    try t.expectEqual(combines, rg.combineCount());
}

/// One expert's bank at SPEC1's n64, scaled so a bf16 chain stays finite at the fixture's activations.
fn sharedBankAt(rnd: std.Random, hidden: usize, inter: usize, n: u32, mags: [4]f32) !root.Bank {
    var bank: root.Bank = undefined;
    const alloc = std.heap.page_allocator;
    for (0..3) |p| {
        const in_d: c_int = @intCast(if (p == 2) inter else hidden);
        const out_d: c_int = @intCast(if (p == 2) hidden else inter);
        const shape = [_]c_int{ 1, @divExact(in_d, 16), @divExact(out_d, 16), @intCast(n) };
        const words = try alloc.alloc(u16, @as(usize, @intCast(shape[1] * shape[2])) * n);
        defer alloc.free(words);
        randomWords(rnd, words);
        const su = try alloc.alloc(u16, @intCast(in_d));
        defer alloc.free(su);
        const sv = try alloc.alloc(u16, @intCast(out_d));
        defer alloc.free(sv);
        const m = if (p == 2) [2]f32{ mags[2], mags[3] } else [2]f32{ mags[0], mags[1] };
        for (su) |*v| v.* = exl3.f32ToF16Bits(if (rnd.boolean()) m[0] else -m[0]);
        for (sv) |*v| v.* = exl3.f32ToF16Bits(if (rnd.boolean()) m[1] else -m[1]);
        rg.projPtr(&bank, p).* = .{
            .trellis = try host_side.made(mlx.mlx_array_new_data(words.ptr, &shape, 4, .uint16)),
            .suh = try host_side.made(mlx.mlx_array_new_data(su.ptr, &[_]c_int{ 1, in_d }, 2, .float16)),
            .svh = try host_side.made(mlx.mlx_array_new_data(sv.ptr, &[_]c_int{ 1, out_d }, 2, .float16)),
        };
    }
    return bank;
}

/// The shared chain as `sharedFused` runs it (one expert of the lane chain, bf16), then the routed chain folding it
/// into its f32 reduce: the two-step path the fused launches replace.
fn separateShared(s: mlx.mlx_stream, xb: mlx.mlx_array, rb: *const rg.Ragged, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, se: rg.SharedExpert, limit: c_int, dec: exl3.Decode) !mlx.mlx_array {
    const sh = mlx.getShape(xb);
    const rows = sh[0];
    var x3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x3);
    try mlx.check(mlx.mlx_reshape(&x3, xb, &[_]c_int{ 1, rows, sh[1] }, 3, s));
    var zi: [16]i32 = @splat(0);
    var one: [16]f32 = @splat(1);
    const zeros = try host_side.made(mlx.mlx_array_new_data(&zi, &[_]c_int{ 1, rows, 1 }, 3, .int32));
    defer _ = mlx.mlx_array_free(zeros);
    const ones = try host_side.made(mlx.mlx_array_new_data(&one, &[_]c_int{ 1, rows, 1 }, 3, .float32));
    defer _ = mlx.mlx_array_free(ones);
    const sy3 = try root.moeClamped(s, x3, se.bank, zeros, ones, se.dec, limit);
    defer _ = mlx.mlx_array_free(sy3);
    var sy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sy);
    try mlx.check(mlx.mlx_reshape(&sy, sy3, &[_]c_int{ rows, sh[1] }, 2, s));
    kernels.setDecodeParams(dec);
    return rg.moeDecodeClamped(s, xb, rb, slots, scores, topk, .float32, sy, null, limit);
}

/// A grouped layer at the shared-expert tests' magnitudes, with one row drawn: `Fixture.redraw` sets each row count.
fn sharedLayer(alloc: std.mem.Allocator, s: mlx.mlx_stream, hidden: usize, inter: usize, rates: []const [3]u32, experts: []const u32, topk: usize, seed: u64) !Fixture {
    return Fixture.init(alloc, s, .{ .hidden = hidden, .inter = inter, .rates = rates, .experts = experts, .rows = 1, .topk = topk, .seed = seed, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 400 });
}

/// The shared expert beside `f`'s layer, at SPEC1 w15.
fn sharedOf(f: *const Fixture) !rg.SharedExpert {
    var prng = std.Random.DefaultPrng.init(f.spec.seed ^ 0x5a5a);
    return .{ .bank = try sharedBankAt(prng.random(), f.spec.hidden, f.spec.inter, 64, .{ 0.0126, 1.03, 0.0083, 1.009 }), .dec = exl3.Decode.tabled(.spec1, .w15) };
}

const SharedFusedOpts = struct {
    all_variants: bool = true,
    with_expand: bool = true,
    first: bool = false,
    use_bound: bool = false,
};

fn sharedFusedCase(t: std.mem.Allocator, s: mlx.mlx_stream, f: *const Fixture, se: rg.SharedExpert, seed: u64, opts: SharedFusedOpts) !void {
    const limit: c_int = 10;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    const hidden = f.spec.hidden;
    const rows = f.spec.rows;
    const sb = se.bank;
    const xb = try rg.cast(s, f.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);
    kernels.setDecodeParams(se.dec);
    const want = try separateShared(s, xb, &f.rb, f.slots, f.scores, f.topk(), se, limit, dec);
    defer _ = mlx.mlx_array_free(want);
    var cw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cw);
    try mlx.check(mlx.mlx_contiguous(&cw, want, false, s));
    const lane = rg.SharedLane.read(sb, &f.rb) orelse return error.TestUnexpectedResult;
    var bound = se;
    bound.lane = &lane;
    for (1..kernels.DECODE_ROWS_MAX + 1) |r| try std.testing.expectEqual(rg.sharedRate(se, &f.rb, r), rg.sharedRate(bound, &f.rb, r));
    const nax_active = rg.sharedNaxActive(@intCast(rows), &f.rb, se);
    const smat_active = rg.sharedSmatActive(@intCast(rows), &f.rb, se);
    const exact_ref = !nax_active and !smat_active;
    const Variant = struct { first: bool, expert: rg.SharedExpert };
    const all_vars = [_]Variant{
        .{ .first = false, .expert = se },
        .{ .first = true, .expert = se },
        .{ .first = false, .expert = bound },
        .{ .first = true, .expert = bound },
    };
    const one_var = [_]Variant{.{ .first = opts.first, .expert = if (opts.use_bound) bound else se }};
    const variants: []const Variant = if (opts.all_variants) &all_vars else &one_var;
    var cgs: [4]mlx.mlx_array = @splat(.{});
    var cgbs: [4]mlx.mlx_array = @splat(.{});
    var cwbs: [4]mlx.mlx_array = @splat(.{});
    defer for (0..4) |vi| {
        if (cgs[vi].ctx != null) _ = mlx.mlx_array_free(cgs[vi]);
        if (cgbs[vi].ctx != null) _ = mlx.mlx_array_free(cgbs[vi]);
        if (cwbs[vi].ctx != null) _ = mlx.mlx_array_free(cwbs[vi]);
    };
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_vector_array_append_value(ev, cw));
    for (variants, 0..) |v, vi| {
        rg.fused_shared_first = v.first;
        kernels.setDecodeParams(dec);
        const before = kernels.fusedDispatchCount();
        const got = (try rg.moeDecodeClampedSharedFused(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, v.expert, limit)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got);
        // The shared expert adds no dispatch: prepare, pair, mid, down and reduce are the routed chain's five.
        try std.testing.expectEqual(before + 5, kernels.fusedDispatchCount());
        const got_bf = (try rg.moeDecodeClampedSharedFused(s, xb, &f.rb, f.slots, f.scores, f.topk(), .bfloat16, v.expert, limit)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got_bf);
        const want_bf = try rg.cast(s, got, .bfloat16);
        defer _ = mlx.mlx_array_free(want_bf);
        cgs[vi] = mlx.mlx_array_new();
        cgbs[vi] = mlx.mlx_array_new();
        cwbs[vi] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&cgs[vi], got, false, s));
        try mlx.check(mlx.mlx_contiguous(&cgbs[vi], got_bf, false, s));
        try mlx.check(mlx.mlx_contiguous(&cwbs[vi], want_bf, false, s));
        try mlx.check(mlx.mlx_vector_array_append_value(ev, cgs[vi]));
        try mlx.check(mlx.mlx_vector_array_append_value(ev, cgbs[vi]));
        try mlx.check(mlx.mlx_vector_array_append_value(ev, cwbs[vi]));
    }
    try mlx.check(mlx.mlx_eval(ev));
    const sliceOf = struct {
        fn get(a: mlx.mlx_array) ![]const u8 {
            const p: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(a) orelse return error.Unreadable);
            return p[0 .. mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a)];
        }
    }.get;
    const want_bytes = try sliceOf(cw);
    // A chain of zeros or NaNs would equal itself.
    var live: usize = 0;
    for (std.mem.bytesAsSlice(f32, want_bytes)) |v| {
        try std.testing.expect(std.math.isFinite(v));
        if (v != 0) live += 1;
    }
    try std.testing.expect(live > want_bytes.len / 8);
    var ref_fused: []const u8 = &.{};
    for (0..variants.len) |vi| {
        const got_bytes = try sliceOf(cgs[vi]);
        if (exact_ref) {
            try std.testing.expectEqualSlices(u8, want_bytes, got_bytes);
        } else if (ref_fused.len == 0) {
            ref_fused = got_bytes;
            const wf = std.mem.bytesAsSlice(f32, want_bytes);
            const gf = std.mem.bytesAsSlice(f32, got_bytes);
            var max_diff: f32 = 0;
            var max_ref: f32 = 0;
            for (wf, gf) |a, b| {
                try std.testing.expect(std.math.isFinite(b));
                max_diff = @max(max_diff, @abs(a - b));
                max_ref = @max(max_ref, @abs(a));
            }
            try std.testing.expect(max_diff <= @max(@as(f32, 2e-2), max_ref * 1e-2));
        } else {
            try std.testing.expectEqualSlices(u8, ref_fused, got_bytes);
        }
        // OutT=.bfloat16 must match f32 fused reduce followed by bf16 cast bit for bit.
        try std.testing.expectEqualSlices(u8, try sliceOf(cwbs[vi]), try sliceOf(cgbs[vi]));
    }
    if (opts.with_expand) try expandedReduceCase(t, s, f, se, limit, dec, if (!exact_ref) ref_fused else want_bytes, hidden, rows, seed);
}

fn truncMantissa(v: f32) f32 {
    return @bitCast(@as(u32, @bitCast(v)) & 0xFFFFE000);
}

fn roundBf16(v: f32) u16 {
    const b: u32 = @bitCast(v);
    return @intCast((b +% 0x7fff +% ((b >> 16) & 1)) >> 16);
}

/// The reduce written through a stream expand gives the bf16 stream the sum's host expand gives: the sum rounded to bf16,
/// operands truncated to 10 mantissa bits, `post * y + ((p0 + p1) + (p2 + p3))` uncontracted.
fn expandedReduceCase(t: std.mem.Allocator, s: mlx.mlx_stream, f: *const Fixture, se: rg.SharedExpert, limit: c_int, dec: exl3.Decode, sum_bytes: []const u8, hidden: usize, rows: usize, seed: u64) !void {
    var prng = std.Random.DefaultPrng.init(seed ^ 0xe7a);
    const rnd = prng.random();
    const xs = try t.alloc(u16, rows * 4 * hidden);
    defer t.free(xs);
    for (xs) |*v| v.* = roundBf16((rnd.float(f32) * 2 - 1) * 30);
    const post = try t.alloc(f32, rows * 4);
    defer t.free(post);
    for (post) |*v| v.* = rnd.float(f32) * 1.5;
    const comb = try t.alloc(f32, rows * 16);
    defer t.free(comb);
    for (comb) |*v| v.* = rnd.float(f32);
    const r: c_int = @intCast(rows);
    const h: c_int = @intCast(hidden);
    const xa = try host_side.made(mlx.mlx_array_new_data(xs.ptr, &[_]c_int{ r, 4, h }, 3, .bfloat16));
    defer _ = mlx.mlx_array_free(xa);
    const pa = try host_side.made(mlx.mlx_array_new_data(post.ptr, &[_]c_int{ r, 4 }, 2, .float32));
    defer _ = mlx.mlx_array_free(pa);
    const ca = try host_side.made(mlx.mlx_array_new_data(comb.ptr, &[_]c_int{ r, 4, 4 }, 3, .float32));
    defer _ = mlx.mlx_array_free(ca);
    const xb = try rg.cast(s, f.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);
    kernels.setDecodeParams(dec);
    const got = (try rg.moeDecodeClampedSharedFusedExpand(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, limit, .{ .x = xa, .post = pa, .comb = ca })) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(got);
    var holder = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(holder);
    const got_bytes = std.mem.bytesAsSlice(u16, try bytesOf(s, got, &holder));
    const sums = std.mem.bytesAsSlice(f32, sum_bytes);
    try std.testing.expectEqual(rows * 4 * hidden, got_bytes.len);
    for (0..rows) |l| for (0..hidden) |d| {
        const yv: f32 = @bitCast(@as(u32, roundBf16(sums[l * hidden + d])) << 16);
        for (0..4) |k| {
            var p: [4]f32 = undefined;
            for (0..4) |j| p[j] = truncMantissa(comb[l * 16 + j * 4 + k]) * truncMantissa(@bitCast(@as(u32, xs[(l * 4 + j) * hidden + d]) << 16));
            const want = roundBf16(post[l * 4 + k] * yv + ((p[0] + p[1]) + (p[2] + p[3])));
            try std.testing.expectEqual(want, got_bytes[(l * 4 + k) * hidden + d]);
        }
    };
}

test "exl3 rate groups: the shared expert riding the decode launches writes the shared chain folded into the reduce, 1 to 16 rows" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    defer {
        rg.preparedForcePtr().* = null;
        rg.fused_shared_first = null;
    }
    rg.preparedForcePtr().* = true;
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 }, .{ 40, 40, 40 }, .{ 32, 26, 24 } };
    const experts = [_]u32{ 5, 3, 4, 2 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 512, 256, &rates, &experts, 6, 0x51);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    // One row, a grouped verify block, and the wide verify past eight rows.
    for ([_]usize{ 1, 2, 16 }) |rows| {
        try f.redraw(arena.allocator(), rows, 400, null, 0x51 + rows);
        try sharedFusedCase(t.allocator, s, &f, se, 0x51 + rows, .{
            .all_variants = rows == 2,
            .with_expand = rows != 1,
            .first = rows == 16,
            .use_bound = rows == 16,
        });
    }
}

test "exl3 rate groups: the shared expert riding a DSpark stage's one-group bank, top-3, 1 to 6 rows" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    defer {
        rg.preparedForcePtr().* = null;
        rg.fused_shared_first = null;
    }
    rg.preparedForcePtr().* = true;
    const rates = [_][3]u32{.{ 32, 32, 32 }};
    const experts = [_]u32{16};
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 512, 256, &rates, &experts, 3, 0x77);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    for ([_]usize{ 1, 5 }) |rows| {
        try f.redraw(arena.allocator(), rows, 400, null, 0x77 + rows);
        try sharedFusedCase(t.allocator, s, &f, se, 0x77 + rows, .{
            .all_variants = rows == 1,
            .with_expand = rows == 5,
            .first = rows == 5,
            .use_bound = rows == 5,
        });
    }
}

test "exl3 rate groups: the shared expert riding the decode launches at DeepSeek's geometry, 1 to 6 rows" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    defer {
        rg.preparedForcePtr().* = null;
        rg.fused_shared_first = null;
        rg.shared_nax_off = false;
    }
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 40, 40, 40 }, .{ 32, 32, 26 } };
    const experts = [_]u32{ 3, 2, 2 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 5120, 2304, &rates, &experts, 6, 0xd5);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    for ([_]usize{ 1, 4 }) |rows| {
        try f.redraw(arena.allocator(), rows, 400, null, 0xd5 + rows);
        const opts: SharedFusedOpts = .{
            .all_variants = false,
            .with_expand = rows == 4,
            .first = rows == 4,
            .use_bound = rows == 4,
        };
        if (rows == 4) {
            rg.shared_nax_off = true;
            try sharedFusedCase(t.allocator, s, &f, se, 0xd5 + rows, .{ .all_variants = false, .with_expand = false, .first = true, .use_bound = true });
            rg.shared_nax_off = false;
        }
        try sharedFusedCase(t.allocator, s, &f, se, 0xd5 + rows, opts);
    }
}

test "exl3 rate groups: NAX shared expert matches lane reference and redo across TP4/TP2/TP1 widths and 1..16 rows" {
    const t = std.testing;
    const ms = mlx.gpuStream();
    if (!mlx.streamIsGpu(ms) or !kernels.gemmNaxOn()) return error.SkipZigTest;
    const was_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = was_eng;
    defer kernels.setDecodeParams(.mul1);
    defer {
        rg.preparedForcePtr().* = null;
        rg.fused_shared_first = null;
        rg.shared_nax_off = false;
    }
    rg.preparedForcePtr().* = true;
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 40, 40, 40 } };
    const experts = [_]u32{ 4, 4 };
    const Case = struct { inter: usize, rows: []const usize };

    // 1. Cooler (precompiled sushi.metallib) covers all 3 TP4/TP2/TP1 widths (512, 1152, 2304),
    //    row counts across {1, 6, 8, 9, 16}, row-0 bit-identity across widths, all variants, expand, and redo.
    {
        const prev_eng = mlx.engine.enabled;
        defer mlx.engine.enabled = prev_eng;
        mlx.engine.enabled = true;
        const es = mlx.engine.stream();
        const scope = mlx.engine.enter(es);
        defer scope.end();

        for ([_]Case{
            .{ .inter = 512, .rows = &.{ 1, 6 } },
            .{ .inter = 1152, .rows = &.{ 8, 9 } },
            .{ .inter = 2304, .rows = &.{16} },
        }) |c| {
            var arena = std.heap.ArenaAllocator.init(t.allocator);
            defer arena.deinit();
            var f = try sharedLayer(arena.allocator(), es, 1024, c.inter, &rates, &experts, 6, 0xe1 + c.inter);
            defer f.deinit();
            var se = try sharedOf(&f);
            defer freeBank(&se.bank);
            for (c.rows) |rows| {
                try f.redraw(arena.allocator(), rows, 400, null, 0xe1 + c.inter + rows);
                try sharedFusedCase(t.allocator, es, &f, se, 0xe1 + c.inter + rows, .{
                    .all_variants = rows == 6,
                    .with_expand = rows == 6 or rows == 16,
                    .first = rows >= 8,
                    .use_bound = rows >= 8,
                });
                if (rows == 6) {
                    // Verify row 0 of a 6-row shared_nax pass matches a 1-row shared_nax pass bit-for-bit.
                    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
                    const xb6 = try rg.cast(es, f.x, .bfloat16);
                    defer _ = mlx.mlx_array_free(xb6);
                    var xb1 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(xb1);
                    try mlx.check(mlx.mlx_slice(&xb1, xb6, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, 1024 }, 2, &[_]c_int{ 1, 1 }, 2, es));
                    var sl1 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sl1);
                    try mlx.check(mlx.mlx_slice(&sl1, f.slots, &[_]c_int{0}, 1, &[_]c_int{f.topk()}, 1, &[_]c_int{1}, 1, es));
                    var sc1 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sc1);
                    try mlx.check(mlx.mlx_slice(&sc1, f.scores, &[_]c_int{0}, 1, &[_]c_int{f.topk()}, 1, &[_]c_int{1}, 1, es));
                    try t.expect(rg.sharedNaxActive(1, &f.rb, se));
                    try t.expect(rg.sharedNaxActive(6, &f.rb, se));
                    kernels.setDecodeParams(dec);
                    const y1 = (try rg.moeDecodeClampedSharedFusedWith(es, xb1, &f.rb, sl1, sc1, f.topk(), .float32, se, 10, .{})) orelse return error.TestUnexpectedResult;
                    defer _ = mlx.mlx_array_free(y1);
                    const y6 = (try rg.moeDecodeClampedSharedFusedWith(es, xb6, &f.rb, f.slots, f.scores, f.topk(), .float32, se, 10, .{})) orelse return error.TestUnexpectedResult;
                    defer _ = mlx.mlx_array_free(y6);
                    var c1 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(c1);
                    var c6 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(c6);
                    const pair = try bytesPair(es, y1, y6, &c1, &c6);
                    try t.expectEqualSlices(u8, pair[0], pair[1][0..pair[0].len]);

                    try redoCaseSteps(t.allocator, es, &f, se, &.{
                        .{ .kind = .two, .folded = false },
                        .{ .kind = .all, .folded = true },
                    });
                }
                if (rows == 16) try redoCaseSteps(t.allocator, es, &f, se, &.{
                    .{ .kind = .three, .folded = true },
                    .{ .kind = .all, .folded = false },
                });
            }
        }
    }
}

const RedoKind = enum { one, two, three, all };

const RedoStep = struct { kind: RedoKind, folded: bool };

const redo_all_steps = [_]RedoStep{
    .{ .kind = .one, .folded = false },
    .{ .kind = .one, .folded = true },
    .{ .kind = .two, .folded = false },
    .{ .kind = .two, .folded = true },
    .{ .kind = .three, .folded = false },
    .{ .kind = .three, .folded = true },
    .{ .kind = .all, .folded = false },
    .{ .kind = .all, .folded = true },
};

/// The queued chain ran over `queued` slots; the settle resolves `bad` of them to other experts. Recomputing only those
/// picks over the kept down planes must give the bytes of the whole chain over the resolved slots.
fn redoCase(t: std.mem.Allocator, s: mlx.mlx_stream, f: *const Fixture, se: rg.SharedExpert) !void {
    return redoCaseSteps(t, s, f, se, &redo_all_steps);
}

fn redoCaseSteps(t: std.mem.Allocator, s: mlx.mlx_stream, f: *const Fixture, se: rg.SharedExpert, steps: []const RedoStep) !void {
    const limit: c_int = 10;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    const hidden = f.spec.hidden;
    const rows = f.spec.rows;
    const topk = f.spec.topk;
    const xb = try rg.cast(s, f.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);
    const n: u32 = @intCast(rows * topk);
    const one = [_]u32{n / 2};
    const two = [_]u32{ n - 1, 0 };
    const three = [_]u32{ 1, n / 2, n - 2 };
    var all: [128]u32 = undefined;
    for (all[0..n], 0..) |*v, i| v.* = @intCast(i);
    var host16: [128]u16 = undefined;
    for (host16[0..n], f.slot_ids) |*h, v| h.* = @intCast(v);
    var want_bytes: []const u8 = &.{};
    var cw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cw);
    kernels.setDecodeParams(dec);
    // Keep/Redo operate on the prepared decode chain, so compute the reference on that same arm.
    const want = (try rg.moeDecodeClampedSharedFusedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, limit, .{ .routed_nax_off = true })) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(want);
    want_bytes = try bytesOf(s, want, &cw);
    // A chain of zeros or NaNs would equal itself.
    var live: usize = 0;
    for (std.mem.bytesAsSlice(f32, want_bytes)) |v| {
        try std.testing.expect(std.math.isFinite(v));
        if (v != 0) live += 1;
    }
    try std.testing.expect(live > want_bytes.len / 8);
    // The queued chain may write the new stream from its reduce; the kept planes are the same.
    const zeros = try t.alloc(u16, rows * 4 * hidden);
    defer t.free(zeros);
    @memset(zeros, 0);
    const r: c_int = @intCast(rows);
    const xa = try host_side.made(mlx.mlx_array_new_data(zeros.ptr, &[_]c_int{ r, 4, @intCast(hidden) }, 3, .bfloat16));
    defer _ = mlx.mlx_array_free(xa);
    const post: [4 * kernels.DECODE_ROWS_MAX]f32 = @splat(1);
    const pa = try host_side.made(mlx.mlx_array_new_data(&post, &[_]c_int{ r, 4 }, 2, .float32));
    defer _ = mlx.mlx_array_free(pa);
    const ca = try host_side.made(mlx.mlx_array_new_data(zeros.ptr, &[_]c_int{ r, 4, 4 }, 3, .float32));
    defer _ = mlx.mlx_array_free(ca);
    const stream_out: rg.StreamExpand = .{ .x = xa, .post = pa, .comb = ca };
    for (steps) |step| {
        const bad: []const u32 = switch (step.kind) {
            .one => &one,
            .two => &two,
            .three => &three,
            .all => all[0..n],
        };
        const folded = step.folded;
        var stale: [128]u32 = undefined;
        @memcpy(stale[0..n], f.slot_ids);
        for (bad) |p| stale[p] = (f.slot_ids[p] + 1) % f.experts;
        const queued = try host_side.made(mlx.mlx_array_new_data(&stale, &[_]c_int{@intCast(n)}, 1, .uint32));
        defer _ = mlx.mlx_array_free(queued);
        var kept: rg.Kept = .{};
        defer kept.deinit();
        kernels.setDecodeParams(dec);
        const first = (try rg.moeDecodeClampedSharedFusedKeep(s, xb, &f.rb, queued, f.scores, f.topk(), .float32, se, limit, if (folded) stream_out else null, &kept)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(first);
        try mlx.check(mlx.mlx_array_eval(first));
        kernels.setDecodeParams(dec);
        kernels.resetFusedDispatchCount();
        const got = (try rg.moeDecodeClampedSharedRedo(s, xb, &f.rb, f.slots, host16[0..n], f.scores, f.topk(), .float32, se, limit, kept, bad, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got);
        var cg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cg);
        const got_bytes = try bytesOf(s, got, &cg);
        // The picks' prepare, pair, mid and down, then the reduce over the kept planes.
        try std.testing.expectEqual(@as(u32, 5), kernels.fusedDispatchCount());
        try std.testing.expectEqualSlices(u8, want_bytes, got_bytes);
        if (folded and step.kind == .two) {
            const expand: rg.StreamExpand = .{ .x = xa, .post = pa, .comb = ca, .fp32 = rows == 1 };
            const ref = (try rg.moeDecodeClampedSharedFusedExpand(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, limit, expand)) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(ref);
            kernels.resetFusedDispatchCount();
            const replay = (try rg.moeDecodeClampedSharedRedo(s, xb, &f.rb, f.slots, host16[0..n], f.scores, f.topk(), .float32, se, limit, kept, bad, expand)) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(replay);
            var cr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cr);
            const pair = try bytesPair(s, ref, replay, &cr, &cg);
            try std.testing.expectEqual(@as(u32, 5), kernels.fusedDispatchCount());
            try std.testing.expectEqualSlices(u8, pair[0], pair[1]);
        }
    }
}

test "exl3 rate groups: a settle recomputing only the picks that missed writes the whole chain's bytes, over mixed rate groups, 1 to 16 rows" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    defer rg.preparedForcePtr().* = null;
    rg.preparedForcePtr().* = true;
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 }, .{ 40, 40, 40 }, .{ 32, 26, 24 } };
    const experts = [_]u32{ 5, 3, 4, 2 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 512, 256, &rates, &experts, 6, 0x61);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    for ([_]usize{ 1, 16 }) |rows| {
        try f.redraw(arena.allocator(), rows, 400, null, 0x61 + rows);
        try redoCase(t.allocator, s, &f, se);
    }
}

fn preSharedRedoCase(t: std.mem.Allocator, s: mlx.mlx_stream, f: *const Fixture, se: rg.SharedExpert) !void {
    const limit: c_int = 10;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    const hidden = f.spec.hidden;
    const rows = f.spec.rows;
    const topk = f.spec.topk;
    const xb = try rg.cast(s, f.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);
    const n: u32 = @intCast(rows * topk);
    const one = [_]u32{n / 2};
    const two = [_]u32{ 0, n - 1 };
    const three = [_]u32{ 1, n / 2, n - 2 };
    var all: [128]u32 = undefined;
    for (all[0..n], 0..) |*v, i| v.* = @intCast(i);
    var host16: [128]u16 = undefined;
    for (host16[0..n], f.slot_ids) |*h, v| h.* = @intCast(v);

    // Non-zero precomputed shared output (bf16 -> f32), mirroring adapted sharedExpert.
    const sh_host = try t.alloc(f32, rows * hidden);
    defer t.free(sh_host);
    var prng = std.Random.DefaultPrng.init(0x5a12 + rows);
    const rnd = prng.random();
    for (sh_host) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * 1.5;
    const sh_raw = try host_side.made(mlx.mlx_array_new_data(sh_host.ptr, &[_]c_int{ @intCast(rows), @intCast(hidden) }, 2, .float32));
    defer _ = mlx.mlx_array_free(sh_raw);
    const sh_bf16 = try rg.cast(s, sh_raw, .bfloat16);
    defer _ = mlx.mlx_array_free(sh_bf16);
    const sh_f32 = try rg.cast(s, sh_bf16, .float32);
    defer _ = mlx.mlx_array_free(sh_f32);

    var cw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cw);
    kernels.setDecodeParams(dec);
    const want = try rg.moeDecodeClampedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, sh_bf16, null, limit, .{ .routed_nax_off = true });
    defer _ = mlx.mlx_array_free(want);
    const want_bytes = try bytesOf(s, want, &cw);
    var live: usize = 0;
    for (std.mem.bytesAsSlice(f32, want_bytes)) |v| {
        try std.testing.expect(std.math.isFinite(v));
        if (v != 0) live += 1;
    }
    try std.testing.expect(live > want_bytes.len / 8);

    const zeros = try t.alloc(u16, rows * 4 * hidden);
    defer t.free(zeros);
    @memset(zeros, 0);
    const r: c_int = @intCast(rows);
    const xa = try host_side.made(mlx.mlx_array_new_data(zeros.ptr, &[_]c_int{ r, 4, @intCast(hidden) }, 3, .bfloat16));
    defer _ = mlx.mlx_array_free(xa);
    const pa = try host_side.made(mlx.mlx_array_new_data(zeros.ptr, &[_]c_int{ r, 4 }, 2, .float32));
    defer _ = mlx.mlx_array_free(pa);
    const ca = try host_side.made(mlx.mlx_array_new_data(zeros.ptr, &[_]c_int{ r, 4, 4 }, 3, .float32));
    defer _ = mlx.mlx_array_free(ca);

    const Case = struct { kind: RedoKind, expand: ?rg.StreamExpand };
    const cases = [_]Case{
        .{ .kind = .one, .expand = null },
        .{ .kind = .one, .expand = .{ .x = xa, .post = pa, .comb = ca, .fp32 = false } },
        .{ .kind = .two, .expand = .{ .x = xa, .post = pa, .comb = ca, .fp32 = true } },
        .{ .kind = .three, .expand = null },
        .{ .kind = .all, .expand = .{ .x = xa, .post = pa, .comb = ca, .fp32 = false } },
    };
    for (cases) |c| {
        const bad: []const u32 = switch (c.kind) {
            .one => &one,
            .two => &two,
            .three => &three,
            .all => all[0..n],
        };
        var stale: [128]u32 = undefined;
        @memcpy(stale[0..n], f.slot_ids);
        for (bad) |p| stale[p] = (f.slot_ids[p] + 1) % f.experts;
        const queued = try host_side.made(mlx.mlx_array_new_data(&stale, &[_]c_int{@intCast(n)}, 1, .uint32));
        defer _ = mlx.mlx_array_free(queued);

        var kept: rg.Kept = .{};
        defer kept.deinit();
        kernels.setDecodeParams(dec);
        const first = try rg.moeDecodeClampedWith(s, xb, &f.rb, queued, f.scores, f.topk(), .float32, sh_bf16, null, limit, .{
            .expand = c.expand,
            .keep = &kept,
            .keep_shared_f32 = sh_f32,
        });
        defer _ = mlx.mlx_array_free(first);
        try mlx.check(mlx.mlx_array_eval(first));
        try std.testing.expect(kept.pre_shared);
        try std.testing.expect(kept.down.ctx != null and kept.shared.ctx != null);

        // Guardrails: incompatible redo mode, empty/OOB bad, invalid limit, or mismatched shared size decline cleanly.
        try std.testing.expectEqual(@as(?mlx.mlx_array, null), try rg.moeDecodeClampedSharedRedo(s, xb, &f.rb, f.slots, host16[0..n], f.scores, f.topk(), .float32, se, limit, kept, bad, null));
        try std.testing.expectEqual(@as(?mlx.mlx_array, null), try rg.moeDecodeClampedPreSharedRedo(s, xb, &f.rb, f.slots, host16[0..n], f.scores, f.topk(), .float32, limit, kept, &.{}));
        const oob = [_]u32{n};
        try std.testing.expectEqual(@as(?mlx.mlx_array, null), try rg.moeDecodeClampedPreSharedRedo(s, xb, &f.rb, f.slots, host16[0..n], f.scores, f.topk(), .float32, limit, kept, &oob));
        try std.testing.expectEqual(@as(?mlx.mlx_array, null), try rg.moeDecodeClampedPreSharedRedo(s, xb, &f.rb, f.slots, host16[0..n], f.scores, f.topk(), .float32, 200, kept, bad));
        var bad_sh = kept;
        bad_sh.shared = pa;
        try std.testing.expectEqual(@as(?mlx.mlx_array, null), try rg.moeDecodeClampedPreSharedRedo(s, xb, &f.rb, f.slots, host16[0..n], f.scores, f.topk(), .float32, limit, bad_sh, bad));

        kernels.setDecodeParams(dec);
        kernels.resetFusedDispatchCount();
        const got = (try rg.moeDecodeClampedPreSharedRedo(s, xb, &f.rb, f.slots, host16[0..n], f.scores, f.topk(), .float32, limit, kept, bad)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got);
        var cg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cg);
        const got_bytes = try bytesOf(s, got, &cg);
        try std.testing.expectEqual(@as(u32, 5), kernels.fusedDispatchCount());
        try std.testing.expectEqualSlices(u8, want_bytes, got_bytes);

        // Overwrite via holdPreShared and deinit must reset flags and free handles cleanly.
        kept.holdPreShared(kept.down, sh_f32);
        try std.testing.expect(kept.pre_shared);
        kept.deinit();
        try std.testing.expect(!kept.pre_shared);
        try std.testing.expect(kept.down.ctx == null and kept.shared.ctx == null);
    }
}

test "exl3 rate groups: pre-shared settle redo writes the whole chain's bytes across miss patterns, expand modes, and Kept lifecycle" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    defer rg.preparedForcePtr().* = null;
    rg.preparedForcePtr().* = true;
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 }, .{ 40, 40, 40 }, .{ 32, 26, 24 } };
    const experts = [_]u32{ 5, 3, 4, 2 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 512, 256, &rates, &experts, 6, 0x71);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    for ([_]usize{ 1, 3, 16 }) |rows| {
        try f.redraw(arena.allocator(), rows, 400, null, 0x71 + rows);
        try preSharedRedoCase(t.allocator, s, &f, se);
    }
}

test "exl3 rate groups: a settle recomputing only the picks that missed writes the whole chain's bytes at the real 5120x2304 geometry, 1 to 16 rows" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 40, 40, 40 }, .{ 32, 32, 26 } };
    const experts = [_]u32{ 9, 8, 7 };
    // One bank of 24 experts, drawn once; each row count redraws only the activations, picks and scores.
    // The 512x256 test above sweeps the full 4-bad x 2-folded matrix; here we cover both row endpoints,
    // both folded states, and partial + full misses on the real 5120x2304 geometry.
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 5120, 2304, &rates, &experts, 6, 0xe5);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    try f.redraw(arena.allocator(), 1, 400, null, 0xe5 + 1);
    try redoCaseSteps(t.allocator, s, &f, se, &.{
        .{ .kind = .two, .folded = false },
        .{ .kind = .all, .folded = true },
    });
    try f.redraw(arena.allocator(), 16, 400, null, 0xe5 + 16);
    try redoCaseSteps(t.allocator, s, &f, se, &.{
        .{ .kind = .three, .folded = true },
        .{ .kind = .all, .folded = false },
    });
}

fn sharedPrefillCase(s: mlx.mlx_stream, f: *const Fixture, se: rg.SharedExpert) !void {
    const limit: c_int = 10;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    const xb = try rg.cast(s, f.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);
    const prev_df = kernels.denseI8FastForcePtr().*;
    defer kernels.denseI8FastForcePtr().* = prev_df;
    // Verify bit-exact parity with dense_i8_fast disabled (on-the-fly INT8), then with the default decode-once path.
    kernels.denseI8FastForcePtr().* = false;
    kernels.setDecodeParams(dec);
    const want = try rg.moePrefillClampedSharedSeparate(s, xb, &f.rb, f.slots, f.scores, f.topk(), limit, se);
    defer _ = mlx.mlx_array_free(want);
    kernels.setDecodeParams(dec);
    kernels.resetFusedDispatchCount();
    const combines_before = rg.combineCount();
    const got = (try rg.moePrefillClampedSharedFused(s, xb, &f.rb, f.slots, f.scores, f.topk(), limit, se)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(got);
    try std.testing.expectEqual(combines_before, rg.combineCount());
    try std.testing.expectEqual(dec, kernels.activeDecode());
    var cw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cw);
    var cg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cg);
    const pair = try bytesPair(s, want, got, &cw, &cg);
    // A chain of zeros or NaNs would equal itself.
    var live: usize = 0;
    for (std.mem.bytesAsSlice(f32, pair[0])) |v| {
        try std.testing.expect(std.math.isFinite(v));
        if (v != 0) live += 1;
    }
    try std.testing.expect(live > pair[0].len / 8);
    try std.testing.expectEqualSlices(u8, pair[0], pair[1]);

    kernels.denseI8FastForcePtr().* = prev_df;
    if (kernels.denseI8FastServes(s)) {
        kernels.setDecodeParams(dec);
        const got_fast = (try rg.moePrefillClampedSharedFused(s, xb, &f.rb, f.slots, f.scores, f.topk(), limit, se)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got_fast);
        var cf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cf);
        const fast_f = try toF32(s, got_fast, &cf);
        const want_f = (mlx.mlx_array_data_float32(cw) orelse return error.Unreadable)[0..mlx.mlx_array_size(cw)];
        for (fast_f) |v| try std.testing.expect(std.math.isFinite(v));
        try std.testing.expect(relRms(fast_f, want_f) < 1e-3);
    }
}

test "exl3 rate groups: the shared expert riding the prefill launches writes the forward's two-step sum, 17 to 600 rows" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 }, .{ 40, 40, 40 }, .{ 32, 26, 24 } };
    const experts = [_]u32{ 20, 12, 16, 8 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 512, 256, &rates, &experts, 6, 0x91);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    // 4000 pushes the gate and up past the clamp, 400 stays inside it.
    // 17 rows leave most experts one slot or none; at 600 experts pass one 32-row window.
    for ([_]f32{ 400, 4000 }) |x_scale| for ([_]usize{ 17, 600 }) |rows| {
        try f.redraw(arena.allocator(), rows, x_scale, null, 0x91 + rows);
        try sharedPrefillCase(s, &f, se);
    };
}

test "exl3 rate groups: the shared expert riding the prefill launches at 5120x2304 with 384 experts in five groups, 17 to 2048 rows" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    // Five rate groups (one mixed class) across 13 experts at the 5120x2304 release shape.
    const rates = [_][3]u32{ .{ 40, 40, 40 }, .{ 32, 32, 32 }, .{ 32, 32, 26 }, .{ 26, 26, 26 }, .{ 24, 24, 24 } };
    const experts = [_]u32{ 3, 3, 1, 3, 3 };
    // The 384-expert bank is about 3 GB: drawn once, each row count redraws only the activations, picks and scores.
    // 17 rows is the first prefill chunk (most experts take one slot or none); 2048 is the widest, with experts past
    // one window.
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 5120, 2304, &rates, &experts, 6, 0xd7);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    for ([_]usize{ 17, 2048 }) |rows| {
        try f.redraw(arena.allocator(), rows, 400, null, 0xd7 + rows);
        try sharedPrefillCase(s, &f, se);
    }
}

test "exl3 rate groups: prefill shared-fused reduce ignores sentinel slots without reading OOB or propagating NaN" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 } };
    const experts = [_]u32{ 4, 4 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try sharedLayer(alloc, s, 256, 128, &rates, &experts, 4, 0x73);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    const rows: usize = 17;
    const topk: usize = 4;
    const n: usize = rows * topk;
    const hidden: usize = @intCast(f.rb.hidden);
    const sentinel: u32 = @intCast(f.rb.experts);
    try f.redraw(alloc, rows, 400, null, 0x74);

    // Build slots/scores where half of each row's picks are masked to the sentinel expert with score 0.
    const sl_valid = try alloc.alloc(u32, n);
    const sl_sent = try alloc.alloc(u32, n);
    const sc = try alloc.alloc(f32, n);
    const inv = try alloc.alloc(u32, n);
    for (0..rows) |r| {
        for (0..topk) |k| {
            const idx = r * topk + k;
            inv[idx] = @intCast(idx);
            if (k < 2) {
                const e: u32 = @intCast((r * 2 + k) % f.rb.experts);
                sl_valid[idx] = e;
                sl_sent[idx] = e;
                sc[idx] = 0.5;
            } else {
                sl_valid[idx] = 0;
                sl_sent[idx] = sentinel;
                sc[idx] = 0.0;
            }
        }
    }
    const slots_valid = try host_side.made(mlx.mlx_array_new_data(sl_valid.ptr, &[_]c_int{@intCast(n)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(slots_valid);
    const slots_sent = try host_side.made(mlx.mlx_array_new_data(sl_sent.ptr, &[_]c_int{@intCast(n)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(slots_sent);
    const scores = try host_side.made(mlx.mlx_array_new_data(sc.ptr, &[_]c_int{@intCast(n)}, 1, .float32));
    defer _ = mlx.mlx_array_free(scores);
    const inverse = try host_side.made(mlx.mlx_array_new_data(inv.ptr, &[_]c_int{@intCast(n)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(inverse);

    // 1. Direct prefillReduce: poison sentinel rows of down planes with f16 NaN (uninitialized GEMM output).
    // Valid rows hold finite values; masked sentinel slots have score 0 and must contribute 0 (never NaN * 0).
    const plane_vals = try alloc.alloc(u16, n * hidden);
    for (0..rows) |r| {
        for (0..topk) |k| {
            const row_off = (r * topk + k) * hidden;
            const bits: u16 = if (k < 2) 0x3C00 else 0x7E00; // 1.0h vs qNaN
            @memset(plane_vals[row_off .. row_off + hidden], bits);
        }
    }
    const down_plane = try host_side.made(mlx.mlx_array_new_data(plane_vals.ptr, &[_]c_int{ @intCast(n), @intCast(hidden) }, 2, .float16));
    defer _ = mlx.mlx_array_free(down_plane);
    const down_planes: [rg.DIRECT_PLANES]mlx.mlx_array = @splat(down_plane);
    const sdown_vals = try alloc.alloc(u16, rows * hidden);
    @memset(sdown_vals, 0x3800); // 0.5h
    const sdown = try host_side.made(mlx.mlx_array_new_data(sdown_vals.ptr, &[_]c_int{ @intCast(rows), @intCast(hidden) }, 2, .float16));
    defer _ = mlx.mlx_array_free(sdown);

    const clean_vals = try alloc.alloc(u16, n * hidden);
    @memset(clean_vals, 0x3C00);
    const clean_plane = try host_side.made(mlx.mlx_array_new_data(clean_vals.ptr, &[_]c_int{ @intCast(n), @intCast(hidden) }, 2, .float16));
    defer _ = mlx.mlx_array_free(clean_plane);
    const clean_planes: [rg.DIRECT_PLANES]mlx.mlx_array = @splat(clean_plane);

    const ref_red = try rg.prefillReduce(s, clean_planes, inverse, &f.rb, slots_valid, scores, sdown, se, @intCast(rows), @intCast(topk));
    defer _ = mlx.mlx_array_free(ref_red);
    const got_red = try rg.prefillReduce(s, down_planes, inverse, &f.rb, slots_sent, scores, sdown, se, @intCast(rows), @intCast(topk));
    defer _ = mlx.mlx_array_free(got_red);
    var c_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_ref);
    var c_got = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_got);
    const ref_bytes = try bytesOf(s, ref_red, &c_ref);
    const got_bytes = try bytesOf(s, got_red, &c_got);
    for (std.mem.bytesAsSlice(f32, got_bytes)) |v| try t.expect(std.math.isFinite(v));
    try t.expectEqualSlices(u8, ref_bytes, got_bytes);

    // 2. Full moePrefillClampedSharedFused with sentinel slots matches moePrefillClampedSharedSeparate byte-for-byte.
    const xb = try rg.cast(s, f.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);
    const prev_df = kernels.denseI8FastForcePtr().*;
    defer kernels.denseI8FastForcePtr().* = prev_df;
    kernels.denseI8FastForcePtr().* = false;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    kernels.setDecodeParams(dec);
    const want = try rg.moePrefillClampedSharedSeparate(s, xb, &f.rb, slots_sent, scores, @intCast(topk), 10, se);
    defer _ = mlx.mlx_array_free(want);
    kernels.setDecodeParams(dec);
    const got = (try rg.moePrefillClampedSharedFused(s, xb, &f.rb, slots_sent, scores, @intCast(topk), 10, se)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(got);
    var cw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cw);
    var cg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cg);
    const want_b = try bytesOf(s, want, &cw);
    const got_b = try bytesOf(s, got, &cg);
    for (std.mem.bytesAsSlice(f32, got_b)) |v| try t.expect(std.math.isFinite(v));
    try t.expectEqualSlices(u8, want_b, got_b);
}

test "exl3 rate groups: a shared expert folded into the clamped f32 reduce is the separate f32 add, to the byte" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const rates = [_][3]u32{ @splat(24), @splat(32), .{ 32, 32, 26 } };
    const experts = [_]u32{ 5, 3, 4 };
    for ([_]c_int{ 1, 5 }) |rows| {
        var f = try Fixture.init(arena.allocator(), s, .{ .hidden = 512, .inter = 256, .rates = &rates, .experts = &experts, .rows = @intCast(rows), .topk = 6 });
        defer f.deinit();
        const xb = try rg.cast(s, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(xb);
        // A bf16 shared output at the magnitudes of the routed sum.
        const shared = try rg.cast(s, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(shared);
        const routed = try rg.moeDecodeClamped(s, xb, &f.rb, f.slots, f.scores, 6, .float32, null, null, 10);
        defer _ = mlx.mlx_array_free(routed);
        var sf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sf);
        try mlx.check(mlx.mlx_astype(&sf, shared, .float32, s));
        var sum = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sum);
        try mlx.check(mlx.mlx_add(&sum, routed, sf, s));
        var cw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cw);
        const want = try bytesOf(s, sum, &cw);
        const folded = try rg.moeDecodeClamped(s, xb, &f.rb, f.slots, f.scores, 6, .float32, shared, null, 10);
        defer _ = mlx.mlx_array_free(folded);
        var cg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cg);
        try t.expectEqualSlices(u8, want, try bytesOf(s, folded, &cg));
    }
}

fn randomWords(rnd: std.Random, out: []u16) void {
    const w64: []align(1) u64 = std.mem.bytesAsSlice(u64, std.mem.sliceAsBytes(out[0 .. out.len / 4 * 4]));
    for (w64) |*v| v.* = rnd.int(u64);
    for (out[out.len / 4 * 4 ..]) |*v| v.* = @truncate(rnd.int(u32));
}

fn freeBank(b: *root.Bank) void {
    for ([_]*root.Proj{ &b.gate, &b.up, &b.down }) |p| {
        _ = mlx.mlx_array_free(p.trellis);
        _ = mlx.mlx_array_free(p.suh);
        _ = mlx.mlx_array_free(p.svh);
    }
}

test "exl3 rate groups: prefill rows hold the f32-truth bar for every codebook, past 24 groups" {
    const t = std.testing;
    const ms = mlx.gpuStream();
    if (!mlx.streamIsGpu(ms)) return error.SkipZigTest;
    const was_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = was_eng;
    defer kernels.setDecodeParams(.mul1);

    const few = [_][3]u32{ .{ 24, 24, 24 }, .{ 24, 24, 48 }, .{ 48, 48, 48 } };
    const four_rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 }, .{ 48, 48, 48 }, .{ 64, 40, 64 } };
    var many: [26][3]u32 = undefined;
    for (&many, 0..) |*r, i| r.* = four_rates[i % four_rates.len];
    // Mirror the decode codebook sweep: every codebook runs against f32 truth on Cooler (precompiled sushi.metallib),
    // both pack and tile-major run on the production tabled/pair codebooks (spec1, pair1) and the 26-group per-rate
    // spec1 bank (>24 groups), plus MLX JIT cross-checks both scalar/pack (spec1 w15) and pair/tile-major (pair1 w16).
    const per_cb_tm = [_][]const bool{
        &.{false},
        &.{true},
        &.{ false, true },
        &.{true},
        &.{ false, true },
        &.{ false, true },
    };
    for (CODEBOOKS, per_cb_tm, 0..) |dec, orders, which| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        const rates: []const [3]u32 = if (which == CODEBOOKS.len - 1) &many else &few;
        // A row picks 8 distinct experts, so the three groups of the shared layouts hold 2 + 3 + 4 of them.
        var experts: [rg.max_groups]u32 = undefined;
        for (experts[0..rates.len], 0..) |*e, i| e.* = 2 + @as(u32, @intCast(i % 3));
        const spec: Spec = .{ .hidden = 512, .inter = 256, .rates = rates, .experts = experts[0..rates.len], .rows = 20, .topk = 8, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 40 };

        var want: []f32 = &.{};
        var bar: f64 = 0.01;

        // 1. Cooler (precompiled sushi.metallib, non-nested scope): full codebook x tile-order sweep incl. 26-group bank.
        {
            const prev_eng = mlx.engine.enabled;
            defer mlx.engine.enabled = prev_eng;
            mlx.engine.enabled = true;
            const es = mlx.engine.stream();
            const es_scope = mlx.engine.enter(es);
            defer es_scope.end();

            var f = try Fixture.init(alloc, es, spec);
            defer f.deinit();
            var tm: ?rg.Ragged = null;
            defer if (tm) |*m| m.deinit();
            want = try hostTruth(alloc, &f, dec);
            const x3 = try rg.reshaped(es, f.x, &.{ 20, 1, 512 });
            defer _ = mlx.mlx_array_free(x3);
            const ids = try rg.reshaped(es, f.slots, &.{ 20, 1, 8 });
            defer _ = mlx.mlx_array_free(ids);
            const sc = try rg.reshaped(es, f.scores, &.{ 20, 1, 8 });
            defer _ = mlx.mlx_array_free(sc);
            for (orders) |use_tm| {
                const rb: *const rg.Ragged = if (use_tm) blk: {
                    if (tm == null) tm = try rg.tileMajorCopy(es, &f.rb);
                    break :blk &tm.?;
                } else &f.rb;
                bar = if (routedPrefillI8(rb, dec, 20, 8)) 0.03 else 0.01;
                const y = try root.moeRagged(es, x3, rb, ids, sc, dec, false, null, null);
                defer _ = mlx.mlx_array_free(y);
                var cy = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cy);
                const got = try toF32(es, y, &cy);
                for (got) |v| try t.expect(std.math.isFinite(v));
                try t.expect(relRms(got, want) < bar);
            }
        }
    }
}

test "exl3 rate groups: decode launch configs built past the cache's 16, each evicting the oldest, keep none of what their build allocated" {
    defer rg.decode_cfgs = .{};
    for (0..40) |i| {
        const key: rg.DecodeKey = .{ .in_dim = 512, .out_dim = 256, .nslots = @intCast(i + 1), .topk = 2, .down = i % 2 == 0, .layout = kernels.gemvLayout(16), .group = 0 };
        _ = try rg.decodeConfigIn(std.testing.allocator, key);
    }
    for (&rg.decode_cfgs.cfgs) |*c| if (c.*) |cfg| {
        _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        c.* = null;
    };
}

test "exl3 rate groups: a fused stage's build keeps none of what it allocated: the kernel and its config are MLX's copies" {
    const key: rg.FuseKey = .{
        .stage = .prep,
        .nslots = 4,
        .rows = 2,
        .topk = 2,
        .hidden = 256,
        .inter = 128,
        .group = 0,
        .tiles = 0,
        .funnel = false,
        .tile_major = false,
        .limit = 0,
        .classes = std.mem.zeroes([rg.max_groups]rg_kernels.RateClass),
        .class_count = 0,
        .dec = kernels.activeDecode(),
        .sdec = kernels.activeDecode(),
        .sn = 2,
        .coop = false,
        .b_first = false,
    };
    const built = try rg.buildStage(std.testing.allocator, key);
    _ = mlx.mlx_fast_metal_kernel_free(built.kernel);
    _ = mlx.mlx_fast_metal_kernel_config_free(built.cfg);
}

test "exl3 rate groups: adjacent shared rows use one weight walk and match independent expert projections" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    defer {
        rg.preparedForcePtr().* = null;
        rg.fused_shared_first = null;
    }
    rg.preparedForcePtr().* = true;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f = try sharedLayer(a, s, 512, 256, &.{.{ 40, 40, 40 }}, &.{12}, 3, 0x941);
    defer f.deinit();
    var prng = std.Random.DefaultPrng.init(0x578);
    var banks: [2]rg.SharedExpert = undefined;
    for ([_]u32{ 64, 80 }, 0..) |n, bi| {
        banks[bi] = .{ .bank = try sharedBankAt(prng.random(), 512, 256, n, .{ 0.0126, 1.03, 0.0083, 1.009 }), .dec = exl3.Decode.tabled(.spec1, .w15) };
    }
    defer for (&banks) |*se| freeBank(&se.bank);
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    for ([_]usize{ 2, 3, 5, 9 }, 0..) |rows, ri| {
        try f.redraw(a, rows, 400, null, 0x941 + rows);
        const se = banks[ri % 2];
        try sharedFusedCase(t.allocator, s, &f, se, 0x941 + rows, .{
            .all_variants = false,
            .with_expand = false,
            .first = ri % 2 == 1,
            .use_bound = true,
        });
        for ([_]u32{ 64, 80 }, banks) |n, se_n| {
            const sr = rg.sharedRate(se_n, &f.rb, rows).?;
            for ([_]rg.FuseStage{ .pair, .down }) |stage| {
                const k: rg.FuseKey = .{
                    .stage = stage,
                    .nslots = @intCast(rows * 3),
                    .rows = @intCast(rows),
                    .topk = 3,
                    .hidden = 512,
                    .inter = 256,
                    .group = 0,
                    .tiles = 0,
                    .funnel = false,
                    .tile_major = false,
                    .limit = 10,
                    .classes = std.mem.zeroes([rg.max_groups]rg_kernels.RateClass),
                    .class_count = 0,
                    .dec = dec,
                    .sdec = se_n.dec,
                    .sn = n,
                    .coop = if (stage == .pair) sr.coop_pair else sr.coop_down,
                    .b_first = false,
                };
                const shape = (try rg.sharedPart(a, k, "")).launch.tgs;
                const span: usize = @intCast(policy.sharedRowsSpan(@intCast(rows)));
                try t.expectEqual(@as(c_int, @intCast((rows + span - 1) / span)), shape[1]);
            }
        }
    }
}

test "exl3 rate groups: rg_windows fans inverse and local scatter across threadgroups with exact outputs" {
    try mlx.requireGpu();
    const t = std.testing;
    try t.expectEqual(@as(c_int, 65536), rg.groupWindowGrid(65536, 512));
    try t.expectEqual(@as(c_int, 1024), rg.groupWindowGrid(600, 512));
    try t.expectEqual(@as(c_int, 512), rg.groupWindowGrid(1, 512));

    const s = mlx.gpuStream();
    const experts: usize = 512;
    const n: usize = 4096 * 16;
    const win: usize = 64;
    var prng = std.Random.DefaultPrng.init(0x9a11);
    const rnd = prng.random();
    const slots_h = try t.allocator.alloc(u32, n);
    defer t.allocator.free(slots_h);
    const order_h = try t.allocator.alloc(i32, n);
    defer t.allocator.free(order_h);
    const sorted_h = try t.allocator.alloc(u32, n);
    defer t.allocator.free(sorted_h);
    var counts: [experts]u32 = @splat(0);
    for (slots_h) |*v| {
        const e = rnd.intRangeLessThan(u32, 0, experts);
        v.* = e;
        counts[e] += 1;
    }
    var offs: [experts]u32 = undefined;
    var cur: u32 = 0;
    for (counts, 0..) |c, e| {
        offs[e] = cur;
        cur += c;
    }
    var fill = offs;
    for (slots_h, 0..) |e, i| {
        const dst = fill[e];
        fill[e] += 1;
        sorted_h[dst] = e;
        order_h[dst] = @intCast(i);
    }
    var meta_h: [experts * 8]u32 = @splat(0);
    for (0..experts) |e| {
        meta_h[e * 8 + 3] = 0;
        meta_h[e * 8 + 7] = @intCast(e);
    }
    var rb: rg.Ragged = .{ .count = 1, .experts = experts };
    rb.meta = mlx.mlx_array_new_data(&meta_h, &[_]c_int{@intCast(meta_h.len)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(rb.meta);
    const sorted = mlx.mlx_array_new_data(sorted_h.ptr, &[_]c_int{@intCast(n)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(sorted);
    const order = mlx.mlx_array_new_data(order_h.ptr, &[_]c_int{@intCast(n)}, 1, .int32);
    defer _ = mlx.mlx_array_free(order);

    const w = try rg.groupWindows(s, &rb, sorted, order, @intCast(n), @intCast(win));
    defer for ([_]mlx.mlx_array{ w.starts, w.nlives, w.inverse, w.local }) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for ([_]mlx.mlx_array{ w.starts, w.nlives, w.inverse, w.local }) |a| try mlx.check(mlx.mlx_array_eval(a));
    const inv = (mlx.mlx_array_data_uint32(w.inverse) orelse return error.Unreadable)[0..n];
    const loc = (mlx.mlx_array_data_uint32(w.local) orelse return error.Unreadable)[0..n];
    for (0..n) |i| {
        try t.expectEqual(@as(u32, @intCast(i)), inv[@intCast(order_h[i])]);
        try t.expectEqual(sorted_h[i], loc[i]);
    }
    const st = (mlx.mlx_array_data_uint32(w.starts) orelse return error.Unreadable)[0..mlx.mlx_array_size(w.starts)];
    const nl = (mlx.mlx_array_data_uint32(w.nlives) orelse return error.Unreadable)[0..mlx.mlx_array_size(w.nlives)];
    var wi: usize = 0;
    for (0..experts) |e| {
        var off: u32 = 0;
        while (off < counts[e]) : (off += win) {
            try t.expectEqual(offs[e] + off, st[wi]);
            try t.expectEqual(@min(@as(u32, win), counts[e] - off), nl[wi]);
            wi += 1;
        }
    }
}

test "exl3 rate groups: 1536x1536 multi-row MoE engages prepared + group=2 and matches self-preparing" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer rg.preparedForcePtr().* = null;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    const rates = [_][3]u32{.{ 64, 64, 64 }};
    const experts = [_]u32{24};
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try Fixture.init(alloc, s, .{ .hidden = 1536, .inter = 1536, .rates = &rates, .experts = &experts, .rows = 1, .topk = 16, .banks = .{ 0.0126, 1.03, 0.0083, 1.009 }, .x_scale = 20 });
    defer f.deinit();
    var tm = try rg.tileMajorCopy(s, &f.rb);
    defer tm.deinit();
    for ([_]usize{ 1, 2, 4, 8 }) |rows| {
        try f.redraw(alloc, rows, 20, null, 0x5eed + rows);
        try t.expectEqual(true, rg.preparedOnRows(&tm, @intCast(rows)));

        rg.preparedForcePtr().* = false;
        const want = try rg.moeDecodeClamped(s, f.x, &tm, f.slots, f.scores, f.topk(), .float32, null, null, 10);
        defer _ = mlx.mlx_array_free(want);
        var cw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cw);
        const want_f = try toF32(s, want, &cw);

        rg.preparedForcePtr().* = null;
        const got = try rg.moeDecodeClamped(s, f.x, &tm, f.slots, f.scores, f.topk(), .float32, null, null, 10);
        defer _ = mlx.mlx_array_free(got);
        var cg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cg);
        const got_f = try toF32(s, got, &cg);
        // Prepared 1536x1536 uses NSG=8/NSPLIT=1 (different FP32 reduction tree into f16 down vs NSG=4/NSPLIT=2 self-preparing; rows=1 relRms ~5.8e-5).
        try t.expect(relRms(got_f, want_f) < 1e-4);
    }
}

fn verifySortAndWindowsCase(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    experts: u32,
    groups: usize,
    slots_h: []const u32,
    win: c_int,
    check_ref: bool,
    check_no_lend: bool,
) !void {
    const t = std.testing;
    const n = slots_h.len;
    var rb: rg.Ragged = .{ .count = groups, .experts = experts };
    const meta_h = try alloc.alloc(u32, @as(usize, experts) * rg.META_WORDS);
    defer alloc.free(meta_h);
    @memset(meta_h, 0);
    var base: u32 = 0;
    for (0..groups) |g| {
        const rem = experts - base;
        const g_left: u32 = @intCast(groups - g);
        const cnt: u32 = if (g + 1 == groups) rem else @max(1, rem / g_left);
        rb.base[g] = base;
        rb.experts_of[g] = cnt;
        for (0..cnt) |loc| {
            const e = base + @as(u32, @intCast(loc));
            meta_h[@as(usize, e) * rg.META_WORDS + 3] = @intCast(g);
            meta_h[@as(usize, e) * rg.META_WORDS + 7] = @intCast(loc);
        }
        base += cnt;
    }
    try t.expectEqual(experts, base);
    rb.meta = try rg.metaTable(s, meta_h);
    defer _ = mlx.mlx_array_free(rb.meta);

    const slots_arr = blk: {
        const scope = host_side.enter(s);
        defer scope.end();
        break :blk try host_side.made(mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{@intCast(n)}, 1, .uint32));
    };
    defer _ = mlx.mlx_array_free(slots_arr);

    var sw = try rg.sortAndWindows(s, &rb, slots_arr, @intCast(n), win);
    defer sw.deinit();
    for ([_]mlx.mlx_array{ sw.sorted, sw.order_i, sw.w.starts, sw.w.nlives, sw.w.inverse, sw.w.local }) |a|
        try mlx.check(mlx.mlx_array_eval(a));
    _ = check_no_lend;

    const sorted = (mlx.mlx_array_data_uint32(sw.sorted) orelse return error.Unreadable)[0..n];
    const order = (mlx.mlx_array_data_int32(sw.order_i) orelse return error.Unreadable)[0..n];
    const inv = (mlx.mlx_array_data_uint32(sw.w.inverse) orelse return error.Unreadable)[0..n];
    const loc = (mlx.mlx_array_data_uint32(sw.w.local) orelse return error.Unreadable)[0..n];
    const cap = mlx.mlx_array_size(sw.w.starts);
    const st = (mlx.mlx_array_data_uint32(sw.w.starts) orelse return error.Unreadable)[0..cap];
    const nl = (mlx.mlx_array_data_uint32(sw.w.nlives) orelse return error.Unreadable)[0..cap];

    var valid_count: usize = 0;
    for (slots_h) |e| if (e < experts) {
        valid_count += 1;
    };
    for (0..n) |pos| {
        const orig: usize = @intCast(order[pos]);
        try t.expect(orig < n);
        try t.expectEqual(@as(u32, @intCast(pos)), inv[orig]);
        try t.expectEqual(slots_h[orig], sorted[pos]);
        if (pos < valid_count) {
            try t.expect(sorted[pos] < experts);
            if (pos > 0) try t.expect(sorted[pos - 1] <= sorted[pos]);
            try t.expectEqual(meta_h[@as(usize, sorted[pos]) * rg.META_WORDS + 7], loc[pos]);
        } else {
            try t.expect(sorted[pos] >= experts);
            try t.expectEqual(@as(u32, 0), loc[pos]);
        }
    }

    if (check_ref) {
        var r_ord = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(r_ord);
        try mlx.check(mlx.mlx_argsort_axis(&r_ord, slots_arr, 0, s));
        var r_ord_i = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(r_ord_i);
        try mlx.check(mlx.mlx_astype(&r_ord_i, r_ord, .int32, s));
        var r_sorted = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(r_sorted);
        try mlx.check(mlx.mlx_take_axis(&r_sorted, slots_arr, r_ord, 0, s));
        const rw = try rg.groupWindows(s, &rb, r_sorted, r_ord_i, @intCast(n), win);
        defer for ([_]mlx.mlx_array{ rw.starts, rw.nlives, rw.inverse, rw.local }) |a| {
            _ = mlx.mlx_array_free(a);
        };
        try mlx.check(mlx.mlx_array_eval(rw.starts));
        try mlx.check(mlx.mlx_array_eval(rw.nlives));
        const rst = (mlx.mlx_array_data_uint32(rw.starts) orelse return error.Unreadable)[0..cap];
        const rnl = (mlx.mlx_array_data_uint32(rw.nlives) orelse return error.Unreadable)[0..cap];
        try t.expectEqualSlices(u32, rst, st);
        try t.expectEqualSlices(u32, rnl, nl);
    } else {
        const counts = try alloc.alloc(u32, experts);
        defer alloc.free(counts);
        @memset(counts, 0);
        for (slots_h) |e| if (e < experts) {
            counts[e] += 1;
        };
        const per_all: usize = (n + @as(usize, @intCast(win)) - 1) / @as(usize, @intCast(win));
        var first: u32 = 0;
        for (0..groups) |g| {
            var wi: usize = g * per_all + rb.base[g];
            const end_w: usize = wi + per_all + rb.experts_of[g];
            const dispatched: usize = @intCast(sw.w.dispatchLen(rb.experts_of[g]));
            try t.expectEqual(@min(n, per_all + rb.experts_of[g]), dispatched);
            const dispatch_end = wi + dispatched;
            for (rb.base[g]..rb.base[g] + rb.experts_of[g]) |e| {
                const cnt = counts[e];
                var off: u32 = 0;
                while (off < cnt) : (off += @intCast(win)) {
                    try t.expect(wi < dispatch_end);
                    try t.expectEqual(first + off, st[wi]);
                    try t.expectEqual(@min(@as(u32, @intCast(win)), cnt - off), nl[wi]);
                    wi += 1;
                }
                first += cnt;
            }
            while (wi < end_w) : (wi += 1) {
                try t.expectEqual(@as(u32, 0), st[wi]);
                try t.expectEqual(@as(u32, 0), nl[wi]);
            }
        }
    }
}

test "exl3 rate groups: sortAndWindows matches groupWindows across expert counts, huge slot counts, sentinels, multi-group masks, and engine stream" {
    try mlx.requireGpu();
    const t = std.testing;
    const alloc = t.allocator;
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;

    var prng = std.Random.DefaultPrng.init(0x5047_b00b);
    const rnd = prng.random();

    for ([_]bool{ true, false }) |check_ref| {
        mlx.engine.enabled = true;
        const s = mlx.engine.stream();
        const scope = mlx.engine.enter(s);
        defer scope.end();

        // Boundary expert counts (1, 8, 16, 256 Qwen4, 288, 384 DS41, 512) and group splits.
        const e_cases = [_]struct { e: u32, g: usize, n: usize, win: c_int }{
            .{ .e = 1, .g = 1, .n = 1, .win = 32 },
            .{ .e = 1, .g = 1, .n = 33, .win = 32 },
            .{ .e = 8, .g = 2, .n = 31, .win = 32 },
            .{ .e = 16, .g = 4, .n = 1025, .win = 64 },
            .{ .e = 256, .g = 4, .n = 2049, .win = 32 },
            .{ .e = 288, .g = 3, .n = 1500, .win = 64 },
            .{ .e = 384, .g = 5, .n = 4096, .win = 64 },
            .{ .e = 512, .g = 8, .n = 4096, .win = 64 },
        };
        for (e_cases) |c| {
            const buf = try alloc.alloc(u32, c.n);
            defer alloc.free(buf);
            // Sparse active set with duplicates + sentinels (both `experts` and `0xffffffff`).
            for (buf, 0..) |*v, i| {
                if (i % 19 == 0) {
                    v.* = if (i % 38 == 0) c.e else 0xffffffff;
                } else {
                    // Leave some experts empty on purpose.
                    const raw = rnd.intRangeLessThan(u32, 0, c.e);
                    v.* = if (c.e > 4 and (raw & 3) == 1) raw - 1 else raw;
                }
            }
            try verifySortAndWindowsCase(alloc, s, c.e, c.g, buf, c.win, check_ref, true);
        }

        // Fill the last group from its first window to the compact bound, including a repeated expert.
        var distinct: [257]u32 = undefined;
        for (&distinct, 0..) |*id, i| id.* = @intCast(@min(256 + i, 511));
        for ([_]usize{ 240, 256, 257 }) |n|
            try verifySortAndWindowsCase(alloc, s, 512, 2, distinct[0..n], 64, check_ref, true);

        // Single-slot sentinel, all-sentinel, and all-same-expert patterns.
        try verifySortAndWindowsCase(alloc, s, 16, 2, &.{0xffffffff}, 32, check_ref, true);
        const all_sent = try alloc.alloc(u32, 137);
        defer alloc.free(all_sent);
        for (all_sent, 0..) |*v, i| v.* = if ((i & 1) == 0) 64 else 0xffffffff;
        try verifySortAndWindowsCase(alloc, s, 64, 4, all_sent, 32, check_ref, true);

        const all_same = try alloc.alloc(u32, 2051);
        defer alloc.free(all_same);
        @memset(all_same, 37);
        try verifySortAndWindowsCase(alloc, s, 256, 4, all_same, 64, check_ref, true);

        // Huge slot counts exercising 64-block multi-stride loop: 8192*10=81,920 and 16384*8=131,072.
        if (!check_ref) {
            for ([_]usize{ 8192 * 10, 16384 * 8 }) |big_n| {
                const big = try alloc.alloc(u32, big_n);
                defer alloc.free(big);
                for (big, 0..) |*v, i| {
                    if (i % 997 == 0) {
                        v.* = 0xffffffff;
                    } else if (big_n == 8192 * 10 and i < 10000) {
                        v.* = 511; // heavy hot expert crossing many blocks
                    } else {
                        v.* = rnd.intRangeLessThan(u32, 0, 512);
                    }
                }
                try verifySortAndWindowsCase(alloc, s, 512, 4, big, 64, false, true);
            }
        }
    }

    // Fallback tests: `experts > 512` returns TrellisRaggedPrefillExperts; `int32` slots uses argsort+groupWindows.
    mlx.engine.enabled = true;
    const ms = mlx.engine.stream();
    const fb_scope = mlx.engine.enter(ms);
    defer fb_scope.end();
    {
        var rb513: rg.Ragged = .{ .count = 1, .experts = rg.PREFILL_MAX_EXPERTS + 1 };
        const one_slot = [_]u32{0};
        const sa = try host_side.made(mlx.mlx_array_new_data(&one_slot, &.{1}, 1, .uint32));
        defer _ = mlx.mlx_array_free(sa);
        try expectError(error.TrellisRaggedPrefillExperts, rg.sortAndWindows(ms, &rb513, sa, 1, 32));
    }
    {
        var meta16: [16 * rg.META_WORDS]u32 = @splat(0);
        for (0..16) |e| meta16[e * rg.META_WORDS + 7] = @intCast(e);
        var rb16: rg.Ragged = .{ .count = 1, .experts = 16 };
        rb16.meta = try rg.metaTable(ms, &meta16);
        defer _ = mlx.mlx_array_free(rb16.meta);
        const i32_slots = [_]i32{ 5, 2, 5, 0, 2 };
        const sa = try host_side.made(mlx.mlx_array_new_data(&i32_slots, &.{i32_slots.len}, 1, .int32));
        defer _ = mlx.mlx_array_free(sa);
        var sw = try rg.sortAndWindows(ms, &rb16, sa, i32_slots.len, 32);
        defer sw.deinit();
        try mlx.check(mlx.mlx_array_eval(sw.sorted));
        const got = (mlx.mlx_array_data_int32(sw.sorted) orelse return error.Unreadable)[0..i32_slots.len];
        try t.expectEqualSlices(i32, &.{ 0, 2, 2, 5, 5 }, got);
    }
}

test "exl3 rate groups: shared_trellis 4-SG reduce matches gated separate reduce across topk 1..10 and odd 128-block dim" {
    try mlx.requireGpu();
    const t = std.testing;
    const alloc = t.allocator;
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;

    var prng = std.Random.DefaultPrng.init(0x574e_1115);
    const rnd = prng.random();
    const experts: usize = 16;
    const dim: c_int = 384; // odd multiple of 128 (3 blocks)
    const nsplit: c_int = 4;

    {
        mlx.engine.enabled = true;
        const s = mlx.engine.stream();
        const scope = host_side.enter(s);
        defer scope.end();

        const svh_h = try alloc.alloc(u16, experts * @as(usize, @intCast(dim)));
        defer alloc.free(svh_h);
        for (svh_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 0.5);
        const ssvh_h = try alloc.alloc(u16, @intCast(dim));
        defer alloc.free(ssvh_h);
        for (ssvh_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 0.5);

        const svh = try host_side.made(mlx.mlx_array_new_data(svh_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(svh);
        const ssvh = try host_side.made(mlx.mlx_array_new_data(ssvh_h.ptr, &.{ 1, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(ssvh);

        for ([_]c_int{ 1, 2, 3, 4, 6, 8, 10 }) |topk| {
            for ([_]c_int{ 1, 3 }) |rows| {
                const nslots: usize = @intCast(rows * topk);
                const inner_h = try alloc.alloc(u16, nslots * @as(usize, @intCast(dim)));
                defer alloc.free(inner_h);
                for (inner_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 2.0);
                const slots_h = try alloc.alloc(u32, nslots);
                defer alloc.free(slots_h);
                for (slots_h) |*v| v.* = rnd.intRangeLessThan(u32, 0, experts);
                const sc_h = try alloc.alloc(f32, nslots);
                defer alloc.free(sc_h);
                for (sc_h) |*v| v.* = 0.05 + rnd.float(f32) * 0.4;
                const spart_h = try alloc.alloc(f32, @intCast(rows * nsplit * dim));
                defer alloc.free(spart_h);
                for (spart_h) |*v| v.* = (rnd.float(f32) * 2 - 1) * 1.5;
                const gate_f = try alloc.alloc(f32, @intCast(rows));
                defer alloc.free(gate_f);
                for (gate_f, 0..) |*v, i| v.* = if ((i & 1) == 0) -0.7 else 1.25;

                const inner = try host_side.made(mlx.mlx_array_new_data(inner_h.ptr, &.{ @intCast(nslots), dim }, 2, .float16));
                defer _ = mlx.mlx_array_free(inner);
                const slots = try host_side.made(mlx.mlx_array_new_data(slots_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
                defer _ = mlx.mlx_array_free(slots);
                const sc = try host_side.made(mlx.mlx_array_new_data(sc_h.ptr, &.{@intCast(nslots)}, 1, .float32));
                defer _ = mlx.mlx_array_free(sc);
                const spart = try host_side.made(mlx.mlx_array_new_data(spart_h.ptr, &.{ rows * nsplit, dim }, 2, .float32));
                defer _ = mlx.mlx_array_free(spart);
                const gate_f32 = try host_side.made(mlx.mlx_array_new_data(gate_f.ptr, &.{rows}, 1, .float32));
                defer _ = mlx.mlx_array_free(gate_f32);
                const gate = try rg.cast(s, gate_f32, .bfloat16);
                defer _ = mlx.mlx_array_free(gate);

                // Reference: finish shared partials with ROWS_FINISH_SOURCE, then gated-shared reduce.
                const fin_cfg = mlx.mlx_fast_metal_kernel_config_new();
                defer _ = mlx.mlx_fast_metal_kernel_config_free(fin_cfg);
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(fin_cfg, &.{ rows, dim }, 2, .bfloat16));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(fin_cfg, "OutT", .bfloat16));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(fin_cfg, @divExact(dim, 128) * 32, rows, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(fin_cfg, 32, 1, 1));
                inline for (.{ "ODIM", "ROWS", "NSPLIT", "SB1", "SB2", "SB3" }, .{ dim, rows, nsplit, dim, dim, dim }) |nm, val|
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(fin_cfg, nm, val));
                var fin_k_slot: ?mlx.mlx_fast_metal_kernel = null;
                const fin_k = try kernels.getNamedKernel(&fin_k_slot, "sushi_trellis_rows_finish", &.{ "part", "svh" }, &.{"y"}, project_rows.ROWS_FINISH_SOURCE, project_rows.ROWS_HELPERS);
                defer _ = mlx.mlx_fast_metal_kernel_free(fin_k);
                const fin_ov = try kernels.applyOuts(s, fin_k, &.{ spart, ssvh }, fin_cfg, 1);
                defer _ = mlx.mlx_vector_array_free(fin_ov);
                const shared_fin = try rg.getOut(fin_ov, 0);
                defer _ = mlx.mlx_array_free(shared_fin);

                const want = try kernels.downFinishReduceGatedShared(s, inner, svh, slots, sc, dim, rows, topk, shared_fin, gate);
                defer _ = mlx.mlx_array_free(want);
                const got = try shared_trellis.reduce(s, inner, svh, slots, sc, dim, rows, topk, spart, ssvh, nsplit, gate);
                defer _ = mlx.mlx_array_free(got);

                var cw = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cw);
                var cg = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cg);
                try t.expectEqualSlices(u8, try bytesOf(s, want, &cw), try bytesOf(s, got, &cg));
            }
        }
    }
}

test "exl3 rate groups: reduceFused separates bf16 and f32 outputs, rejects zero topk, and guards zero-weight inf" {
    try mlx.requireGpu();
    const t = std.testing;
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;

    const dim: c_int = 256;
    const rows: c_int = 1;
    const topk: c_int = 2;
    const n_el: usize = @intCast(dim);

    var svh_h: [2 * n_el]u16 = @splat(exl3.f32ToF16Bits(1.0));
    var ssvh_h: [n_el]u16 = @splat(exl3.f32ToF16Bits(1.0));
    var inner_fin: [2 * n_el]u16 = @splat(exl3.f32ToF16Bits(0.5));
    var inner_inf = inner_fin;
    for (0..n_el) |i| inner_inf[n_el + i] = if ((i & 1) == 0) 0x7c00 else 0xfc00;
    var sdown_h: [n_el]u16 = @splat(exl3.f32ToF16Bits(0.25));
    const slots_h = [_]u32{ 0, 1 };
    const sc_h = [_]f32{ 0.75, 0.0 };

    {
        mlx.engine.enabled = true;
        const s = mlx.engine.stream();
        const scope = host_side.enter(s);
        defer scope.end();

        const svh = try host_side.made(mlx.mlx_array_new_data(&svh_h, &.{ 2, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(svh);
        const ssvh = try host_side.made(mlx.mlx_array_new_data(&ssvh_h, &.{ 1, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(ssvh);
        const ifin = try host_side.made(mlx.mlx_array_new_data(&inner_fin, &.{ 2, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(ifin);
        const iinf = try host_side.made(mlx.mlx_array_new_data(&inner_inf, &.{ 2, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(iinf);
        const sdown = try host_side.made(mlx.mlx_array_new_data(&sdown_h, &.{ 1, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(sdown);
        const slots = try host_side.made(mlx.mlx_array_new_data(&slots_h, &.{2}, 1, .uint32));
        defer _ = mlx.mlx_array_free(slots);
        const sc = try host_side.made(mlx.mlx_array_new_data(&sc_h, &.{2}, 1, .float32));
        defer _ = mlx.mlx_array_free(sc);

        var rb: rg.Ragged = .{ .hidden = @intCast(dim), .inter = 128, .experts = 2 };
        rb.svh[2] = svh;
        const se: rg.SharedExpert = .{
            .bank = .{
                .gate = .{ .trellis = .{}, .suh = .{}, .svh = .{} },
                .up = .{ .trellis = .{}, .suh = .{}, .svh = .{} },
                .down = .{ .trellis = .{}, .suh = .{}, .svh = ssvh },
            },
            .dec = .mul1,
        };

        // topk < 1 must be refused cleanly.
        try expectError(error.BadTrellisShape, rg.reduceFused(s, ifin, &rb, slots, sc, sdown, se, rows, 0, .bfloat16, null, null, 1));

        // Same (hidden, rows, topk) requested first as bf16 then as f32 must return distinct dtypes (no ReduceKey collision).
        const y_bf = try rg.reduceFused(s, ifin, &rb, slots, sc, sdown, se, rows, topk, .bfloat16, null, null, 1);
        defer _ = mlx.mlx_array_free(y_bf);
        const y_f32 = try rg.reduceFused(s, ifin, &rb, slots, sc, sdown, se, rows, topk, .float32, null, null, 1);
        defer _ = mlx.mlx_array_free(y_f32);
        try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(y_bf));
        try t.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(y_f32));

        // Zero-weight Inf slot must remain finite and match finite-only reference.
        const y_inf = try rg.reduceFused(s, iinf, &rb, slots, sc, sdown, se, rows, topk, .float32, null, null, 1);
        defer _ = mlx.mlx_array_free(y_inf);
        try mlx.check(mlx.mlx_array_eval(y_f32));
        try mlx.check(mlx.mlx_array_eval(y_inf));
        const wp = (mlx.mlx_array_data_float32(y_f32) orelse return error.Unreadable)[0..n_el];
        const gp = (mlx.mlx_array_data_float32(y_inf) orelse return error.Unreadable)[0..n_el];
        for (gp) |v| try t.expect(std.math.isFinite(v));
        try t.expectEqualSlices(f32, wp, gp);
    }
}

test "exl3 rate groups: initPoolsAligned rejects odd alignment and tileMajorCopy aligns multi-group pools" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();

    const pools = [_]rg.Pool{
        .{ .slots = 2, .rates = .{ 32, 32, 32 } },
        .{ .slots = 2, .rates = .{ 64, 64, 64 } },
    };
    const dummy = [_]mlx.mlx_array{ .{}, .{}, .{} };
    try expectError(error.TrellisGroupMissing, rg.Ragged.initPoolsAligned(s, 256, 128, &pools, 3, dummy, dummy, dummy));

    // Build a 2-group aligned Ragged (align_words=256) and verify tileMajorCopy aligns every group offset and matches decode.
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const align_w: u64 = 256;
    const hidden: u32 = 256;
    const inter: u32 = 128;
    const rates = [_][3]u32{ .{ 32, 32, 32 }, .{ 64, 64, 64 } };
    const experts = [_]u32{ 2, 2 };
    var f = try Fixture.init(alloc, s, .{ .hidden = hidden, .inter = inter, .rates = &rates, .experts = &experts, .rows = 2, .topk = 3 });
    defer f.deinit();

    // Repack f's trellis into aligned pools so group 1 starts at a 256-word boundary.
    var tr_arrs: [3]mlx.mlx_array = undefined;
    for (0..3) |p| {
        const tiles: u64 = @as(u64, if (p == 2) inter else hidden) / 16 * (@as(u64, if (p == 2) hidden else inter) / 16);
        var total: u64 = 0;
        for (pools) |pl| total = std.mem.alignForward(u64, total, align_w) + @as(u64, pl.slots) * tiles * pl.rates[p];
        const buf = try alloc.alloc(u16, @intCast(total));
        @memset(buf, 0);
        var at: u64 = 0;
        for (pools, 0..) |pl, g| {
            at = std.mem.alignForward(u64, at, align_w);
            const src_tr = switch (p) {
                0 => f.banks[g].gate.trellis,
                1 => f.banks[g].up.trellis,
                else => f.banks[g].down.trellis,
            };
            try mlx.check(mlx.mlx_array_eval(src_tr));
            const src_p = (mlx.mlx_array_data_uint16(src_tr) orelse return error.Unreadable)[0 .. pl.slots * tiles * pl.rates[p]];
            @memcpy(buf[@intCast(at)..][0..src_p.len], src_p);
            at += src_p.len;
        }
        tr_arrs[p] = try host_side.made(mlx.mlx_array_new_data(buf.ptr, &.{@intCast(buf.len)}, 1, .uint16));
    }
    var suh_c: [3]mlx.mlx_array = undefined;
    var svh_c: [3]mlx.mlx_array = undefined;
    for (0..3) |p| {
        suh_c[p] = mlx.mlx_array_new();
        svh_c[p] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&suh_c[p], f.rb.suh[p]));
        try mlx.check(mlx.mlx_array_set(&svh_c[p], f.rb.svh[p]));
    }
    var aligned = try rg.Ragged.initPoolsAligned(s, hidden, inter, &pools, align_w, tr_arrs, suh_c, svh_c);
    defer aligned.deinit();

    var tm = try rg.tileMajorCopy(s, &aligned);
    defer tm.deinit();
    try t.expectEqual(align_w, tm.align_words);
    try mlx.check(mlx.mlx_array_eval(tm.meta));
    const meta = (mlx.mlx_array_data_uint32(tm.meta) orelse return error.Unreadable)[0 .. tm.experts * rg.META_WORDS];
    // Group 1 starts at expert 2; its gate/up/down base u32-word offsets (meta slots 4, 5, 6) must be aligned to align_w/2.
    for ([_]usize{ 4, 5, 6 }) |slot_idx| {
        try t.expectEqual(@as(u32, 0), meta[2 * rg.META_WORDS + slot_idx] % @as(u32, @intCast(align_w / 2)));
    }

    const want = try rg.moeDecode(s, f.x, &aligned, f.slots, f.scores, f.topk(), .float32, null, null);
    defer _ = mlx.mlx_array_free(want);
    const got = try rg.moeDecode(s, f.x, &tm, f.slots, f.scores, f.topk(), .float32, null, null);
    defer _ = mlx.mlx_array_free(got);
    var cw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cw);
    var cg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cg);
    try t.expectEqualSlices(u8, try bytesOf(s, want, &cw), try bytesOf(s, got, &cg));
}

test "exl3 fold_gated and rate_groups gatedFold run with shared logit on engine" {
    try mlx.requireGpu();
    const fold_gated = @import("fold_gated.zig");
    const t = std.testing;
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const hidden: c_int = 256;
    const inter: c_int = 128;
    const width: c_int = 128;
    const gs: c_int = 64;
    const rows: c_int = 2;
    const topk: c_int = 2;
    const dec: exl3.Decode = .{ .codebook = .mcg, .window = .w16 };
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);

    // Prepare deterministic host payloads for affine8 shared expert + logit bank + sigmoid LUT.
    var prng = std.Random.DefaultPrng.init(0xf01d_1091);
    const rnd = prng.random();
    const gw_h = try alloc.alloc(u32, @intCast(width * @divExact(hidden, 4)));
    for (gw_h) |*v| v.* = rnd.int(u32);
    const gsc_h = try alloc.alloc(u16, @intCast(width * @divExact(hidden, gs)));
    for (gsc_h) |*v| v.* = exl3.f32ToF16Bits(0.01);
    const gbi_h = try alloc.alloc(u16, @intCast(width * @divExact(hidden, gs)));
    @memset(gbi_h, 0);
    const dw_h = try alloc.alloc(u32, @intCast(hidden * @divExact(width, 4)));
    for (dw_h) |*v| v.* = rnd.int(u32);
    const dsc_h = try alloc.alloc(u16, @intCast(hidden * @divExact(width, gs)));
    for (dsc_h) |*v| v.* = exl3.f32ToF16Bits(0.01);
    const dbi_h = try alloc.alloc(u16, @intCast(hidden * @divExact(width, gs)));
    @memset(dbi_h, 0);
    const lw_h = try alloc.alloc(u32, @intCast(@divExact(hidden, 4)));
    for (lw_h) |*v| v.* = rnd.int(u32);
    const lsc_h = try alloc.alloc(u16, @intCast(@divExact(hidden, gs)));
    for (lsc_h) |*v| v.* = exl3.f32ToF16Bits(0.01);
    const lbi_h = try alloc.alloc(u16, @intCast(@divExact(hidden, gs)));
    @memset(lbi_h, 0);
    const sig_h = try alloc.alloc(u16, 65536);
    for (sig_h, 0..) |*v, i| {
        const x_f: f32 = @bitCast(@as(u32, @intCast(i)) << 16);
        const s_f: f32 = if (std.math.isFinite(x_f)) 1.0 / (1.0 + @exp(-std.math.clamp(x_f, -20.0, 20.0))) else 0.5;
        v.* = @truncate(@as(u32, @bitCast(s_f)) >> 16);
    }

    {
        mlx.engine.enabled = true;
        const s = mlx.engine.stream();
        const scope = host_side.enter(s);
        defer scope.end();

        const rates = [_][3]u32{ .{ 64, 64, 64 }, .{ 32, 32, 32 } };
        const experts = [_]u32{ 2, 2 };
        var f = try Fixture.init(alloc, s, .{ .hidden = @intCast(hidden), .inter = @intCast(inter), .rates = &rates, .experts = &experts, .rows = @intCast(rows), .topk = @intCast(topk), .seed = 0x7711 });
        defer f.deinit();

        const x_bf = try rg.cast(s, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(x_bf);
        var x3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x3);
        try mlx.check(mlx.mlx_reshape(&x3, x_bf, &[_]c_int{ 1, rows, hidden }, 3, s));
        var inds3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inds3);
        try mlx.check(mlx.mlx_reshape(&inds3, f.slots, &[_]c_int{ 1, rows, topk }, 3, s));
        var scores3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores3);
        try mlx.check(mlx.mlx_reshape(&scores3, f.scores, &[_]c_int{ 1, rows, topk }, 3, s));

        // Single-bank expert ids must stay within f.banks[0] (2 experts).
        const s_ids = [_]u32{ 0, 1, 1, 0 };
        const s_inds = try host_side.made(mlx.mlx_array_new_data(&s_ids, &.{ 1, rows, topk }, 3, .uint32));
        defer _ = mlx.mlx_array_free(s_inds);

        const mkBf = struct {
            fn f16ToBf(st: mlx.mlx_stream, src: []const u16, shape: []const c_int) !mlx.mlx_array {
                const h = try host_side.made(mlx.mlx_array_new_data(src.ptr, shape.ptr, @intCast(shape.len), .float16));
                defer _ = mlx.mlx_array_free(h);
                return rg.cast(st, h, .bfloat16);
            }
        }.f16ToBf;

        const gw = try host_side.made(mlx.mlx_array_new_data(gw_h.ptr, &.{ width, @divExact(hidden, 4) }, 2, .uint32));
        defer _ = mlx.mlx_array_free(gw);
        const gsc = try mkBf(s, gsc_h, &.{ width, @divExact(hidden, gs) });
        defer _ = mlx.mlx_array_free(gsc);
        const gbi = try mkBf(s, gbi_h, &.{ width, @divExact(hidden, gs) });
        defer _ = mlx.mlx_array_free(gbi);
        const dw = try host_side.made(mlx.mlx_array_new_data(dw_h.ptr, &.{ hidden, @divExact(width, 4) }, 2, .uint32));
        defer _ = mlx.mlx_array_free(dw);
        const dsc = try mkBf(s, dsc_h, &.{ hidden, @divExact(width, gs) });
        defer _ = mlx.mlx_array_free(dsc);
        const dbi = try mkBf(s, dbi_h, &.{ hidden, @divExact(width, gs) });
        defer _ = mlx.mlx_array_free(dbi);
        const lw = try host_side.made(mlx.mlx_array_new_data(lw_h.ptr, &.{ 1, @divExact(hidden, 4) }, 2, .uint32));
        defer _ = mlx.mlx_array_free(lw);
        const lsc = try mkBf(s, lsc_h, &.{ 1, @divExact(hidden, gs) });
        defer _ = mlx.mlx_array_free(lsc);
        const lbi = try mkBf(s, lbi_h, &.{ 1, @divExact(hidden, gs) });
        defer _ = mlx.mlx_array_free(lbi);
        const sig = try host_side.made(mlx.mlx_array_new_data(sig_h.ptr, &.{65536}, 1, .bfloat16));
        defer _ = mlx.mlx_array_free(sig);

        const sh: riders.Shared = .{
            .gate = .{ .weight = gw, .scales = gsc, .biases = gbi },
            .up = .{ .weight = gw, .scales = gsc, .biases = gbi },
            .down = .{ .weight = dw, .scales = dsc, .biases = dbi },
            .sigmoid = sig,
            .logit = .{ .weight = lw, .scales = lsc, .biases = lbi },
        };

        // Both fold_gated (single bank) and rate_groups (mixed ragged) with sh.logit != null and gate == null
        // must succeed on the Cooler engine (down stage must not emit a bogus `_logit` kernel suffix).
        const y_single = (try fold_gated.moeGatedSharedFolded(s, x3, f.banks[0], s_inds, scores3, dec, sh, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_single);
        const y_ragged = (try rg.moeGatedSharedFolded(s, x3, &f.rb, inds3, scores3, dec, sh, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_ragged);
        var c1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c1);
        var c2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c2);
        const ys_f32 = try toF32(s, y_single, &c1);
        const yr_f32 = try toF32(s, y_ragged, &c2);
        try t.expectEqual(@as(usize, @intCast(rows * hidden)), ys_f32.len);
        try t.expectEqual(@as(usize, @intCast(rows * hidden)), yr_f32.len);
        var nz_s: usize = 0;
        for (ys_f32) |v| {
            try t.expect(std.math.isFinite(v));
            if (v != 0) nz_s += 1;
        }
        var nz_r: usize = 0;
        for (yr_f32) |v| {
            try t.expect(std.math.isFinite(v));
            if (v != 0) nz_r += 1;
        }
        try t.expect(nz_s > 0 and nz_r > 0);
    }
}

test "exl3 fold_gated and rate_groups trellis shared expert fz_tg_slab Cooler metallib matches MLX bit-for-bit across down_prepared and down" {
    try mlx.requireGpu();
    const fold_gated = @import("fold_gated.zig");
    const t = std.testing;
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const hidden: c_int = 256;
    const inter: c_int = 128;
    const width: c_int = 256;
    const gs: c_int = 64;
    const rows: c_int = 2;
    const topk: c_int = 2;
    const dec: exl3.Decode = .{ .codebook = .mcg, .window = .w16 };
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);

    var prng = std.Random.DefaultPrng.init(0xf01d_7731);
    const rnd = prng.random();
    const gu_tiles: usize = @intCast(@divExact(hidden, 16) * @divExact(2 * width, 16) * 64);
    const gu_codes_h = try alloc.alloc(u16, gu_tiles);
    for (gu_codes_h) |*v| v.* = rnd.int(u16);
    const gu_su_h = try alloc.alloc(u16, @intCast(2 * hidden));
    for (gu_su_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 0.25);
    const gu_sv_h = try alloc.alloc(u16, @intCast(2 * width));
    for (gu_sv_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 0.125);

    const dn_tiles: usize = @intCast(@divExact(width, 16) * @divExact(hidden, 16) * 64);
    const dn_codes_h = try alloc.alloc(u16, dn_tiles);
    for (dn_codes_h) |*v| v.* = rnd.int(u16);
    const dn_su_h = try alloc.alloc(u16, @intCast(width));
    for (dn_su_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 0.25);
    const dn_sv_h = try alloc.alloc(u16, @intCast(hidden));
    for (dn_sv_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 0.125);

    const lw_h = try alloc.alloc(u32, @intCast(@divExact(hidden, 4)));
    for (lw_h) |*v| v.* = rnd.int(u32);
    const lsc_h = try alloc.alloc(u16, @intCast(@divExact(hidden, gs)));
    for (lsc_h) |*v| v.* = exl3.f32ToF16Bits(0.01);
    const lbi_h = try alloc.alloc(u16, @intCast(@divExact(hidden, gs)));
    @memset(lbi_h, 0);
    const sig_h = try alloc.alloc(u16, 65536);
    for (sig_h, 0..) |*v, i| {
        const x_f: f32 = @bitCast(@as(u32, @intCast(i)) << 16);
        const s_f: f32 = if (std.math.isFinite(x_f)) 1.0 / (1.0 + @exp(-std.math.clamp(x_f, -20.0, 20.0))) else 0.5;
        v.* = @truncate(@as(u32, @bitCast(s_f)) >> 16);
    }

    {
        mlx.engine.enabled = true;
        const s = mlx.engine.stream();
        const scope = host_side.enter(s);
        defer scope.end();

        const rates = [_][3]u32{ .{ 64, 64, 64 }, .{ 32, 32, 32 } };
        const experts = [_]u32{ 2, 2 };
        var f = try Fixture.init(alloc, s, .{ .hidden = @intCast(hidden), .inter = @intCast(inter), .rates = &rates, .experts = &experts, .rows = @intCast(rows), .topk = @intCast(topk), .seed = 0x7732 });
        defer f.deinit();

        const x_bf = try rg.cast(s, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(x_bf);
        var x3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x3);
        try mlx.check(mlx.mlx_reshape(&x3, x_bf, &[_]c_int{ 1, rows, hidden }, 3, s));
        var inds3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inds3);
        try mlx.check(mlx.mlx_reshape(&inds3, f.slots, &[_]c_int{ 1, rows, topk }, 3, s));
        var scores3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores3);
        try mlx.check(mlx.mlx_reshape(&scores3, f.scores, &[_]c_int{ 1, rows, topk }, 3, s));

        const s_ids = [_]u32{ 0, 1, 1, 0 };
        const s_inds = try host_side.made(mlx.mlx_array_new_data(&s_ids, &.{ 1, rows, topk }, 3, .uint32));
        defer _ = mlx.mlx_array_free(s_inds);

        const mkBf = struct {
            fn f16ToBf(st: mlx.mlx_stream, src: []const u16, shape: []const c_int) !mlx.mlx_array {
                const h = try host_side.made(mlx.mlx_array_new_data(src.ptr, shape.ptr, @intCast(shape.len), .float16));
                defer _ = mlx.mlx_array_free(h);
                return rg.cast(st, h, .bfloat16);
            }
        }.f16ToBf;

        const gu_w = try host_side.made(mlx.mlx_array_new_data(gu_codes_h.ptr, &.{ 1, @divExact(hidden, 16), @divExact(2 * width, 16), 64 }, 4, .uint16));
        defer _ = mlx.mlx_array_free(gu_w);
        const gu_su = try host_side.made(mlx.mlx_array_new_data(gu_su_h.ptr, &.{ 2, hidden }, 2, .float16));
        defer _ = mlx.mlx_array_free(gu_su);
        const gu_sv = try host_side.made(mlx.mlx_array_new_data(gu_sv_h.ptr, &.{ 1, 2 * width }, 2, .float16));
        defer _ = mlx.mlx_array_free(gu_sv);

        const dn_w = try host_side.made(mlx.mlx_array_new_data(dn_codes_h.ptr, &.{ 1, @divExact(width, 16), @divExact(hidden, 16), 64 }, 4, .uint16));
        defer _ = mlx.mlx_array_free(dn_w);
        const dn_su = try host_side.made(mlx.mlx_array_new_data(dn_su_h.ptr, &.{ 1, width }, 2, .float16));
        defer _ = mlx.mlx_array_free(dn_su);
        const dn_sv = try host_side.made(mlx.mlx_array_new_data(dn_sv_h.ptr, &.{ 1, hidden }, 2, .float16));
        defer _ = mlx.mlx_array_free(dn_sv);

        const lw = try host_side.made(mlx.mlx_array_new_data(lw_h.ptr, &.{ 1, @divExact(hidden, 4) }, 2, .uint32));
        defer _ = mlx.mlx_array_free(lw);
        const lsc = try mkBf(s, lsc_h, &.{ 1, @divExact(hidden, gs) });
        defer _ = mlx.mlx_array_free(lsc);
        const lbi = try mkBf(s, lbi_h, &.{ 1, @divExact(hidden, gs) });
        defer _ = mlx.mlx_array_free(lbi);
        const sig = try host_side.made(mlx.mlx_array_new_data(sig_h.ptr, &.{65536}, 1, .bfloat16));
        defer _ = mlx.mlx_array_free(sig);

        const sh: riders.Shared = .{
            .sigmoid = sig,
            .logit = .{ .weight = lw, .scales = lsc, .biases = lbi },
            .trellis = .{
                .gate_up = .{ .trellis = gu_w, .suh = gu_su, .svh = gu_sv },
                .down = .{ .trellis = dn_w, .suh = dn_su, .svh = dn_sv },
                .dec = dec,
            },
        };

        fold_gated.downPrepOverridePtr().* = null;
        defer fold_gated.downPrepOverridePtr().* = null;
        const y_prep = (try fold_gated.moeGatedSharedFolded(s, x3, f.banks[0], s_inds, scores3, dec, sh, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_prep);

        fold_gated.downPrepOverridePtr().* = false;
        const y_fused = (try fold_gated.moeGatedSharedFolded(s, x3, f.banks[0], s_inds, scores3, dec, sh, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_fused);
        fold_gated.downPrepOverridePtr().* = null;

        const y_rg = (try rg.moeGatedSharedFolded(s, x3, &f.rb, inds3, scores3, dec, sh, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_rg);

        var c1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c1);
        var c2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c2);
        var c3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c3);
        const single_prep_bytes = try bytesOf(s, y_prep, &c1);
        const single_fused_bytes = try bytesOf(s, y_fused, &c2);
        try t.expectEqualSlices(u8, single_prep_bytes, single_fused_bytes);
        const rg_f32 = try toF32(s, y_rg, &c3);
        try t.expectEqual(@as(usize, @intCast(rows * hidden)), rg_f32.len);
        var nz: usize = 0;
        for (rg_f32) |v| {
            try t.expect(std.math.isFinite(v));
            if (v != 0) nz += 1;
        }
        try t.expect(nz > 0);
    }
}

test "exl3 rate groups: gated fold prepared modes are bit-identical to fused on MLX and Cooler" {
    const t = std.testing;
    try mlx.requireGpu();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const hidden: c_int = 256;
    const inter: c_int = 128;
    const width: c_int = 128;
    const topk: c_int = 2;
    const gs: c_int = 64;
    const rates = [_][3]u32{ .{ 32, 32, 32 }, .{ 48, 48, 48 } };
    const experts = [_]u32{ 2, 2 };
    const dec = exl3.Decode.tabled(.spec1, .w15);

    var prng = std.Random.DefaultPrng.init(0x51a7_2026);
    const rnd = prng.random();
    const gw_h = try alloc.alloc(u32, @intCast(@divExact(width * hidden, 4)));
    for (gw_h) |*v| v.* = rnd.int(u32);
    const gsc_h = try alloc.alloc(u16, @intCast(@divExact(width * hidden, gs)));
    const gbi_h = try alloc.alloc(u16, gsc_h.len);
    for (gsc_h, gbi_h) |*sc, *bi| {
        sc.* = exl3.f32ToF16Bits((rnd.float(f32) + 0.125) / 128.0);
        bi.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 0.5);
    }
    const dw_h = try alloc.alloc(u32, @intCast(@divExact(hidden * width, 4)));
    for (dw_h) |*v| v.* = rnd.int(u32);
    const dsc_h = try alloc.alloc(u16, @intCast(@divExact(hidden * width, gs)));
    const dbi_h = try alloc.alloc(u16, dsc_h.len);
    for (dsc_h, dbi_h) |*sc, *bi| {
        sc.* = exl3.f32ToF16Bits((rnd.float(f32) + 0.125) / 128.0);
        bi.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 0.5);
    }
    const lw_h = try alloc.alloc(u32, @intCast(@divExact(hidden, 4)));
    for (lw_h) |*v| v.* = rnd.int(u32);
    const lsc_h = try alloc.alloc(u16, @intCast(@divExact(hidden, gs)));
    const lbi_h = try alloc.alloc(u16, lsc_h.len);
    for (lsc_h, lbi_h) |*sc, *bi| {
        sc.* = exl3.f32ToF16Bits((rnd.float(f32) + 0.125) / 128.0);
        bi.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 0.5);
    }
    const sig_h = try alloc.alloc(u16, 65536);
    for (sig_h, 0..) |*v, i| {
        const x_f: f32 = @bitCast(@as(u32, @intCast(i)) << 16);
        const y_f: f32 = if (std.math.isFinite(x_f)) 1.0 / (1.0 + @exp(-x_f)) else 0.0;
        v.* = @truncate(@as(u32, @bitCast(y_f)) >> 16);
    }

    const mkBf = struct {
        fn f16ToBf(st: mlx.mlx_stream, src: []const u16, shape: []const c_int) !mlx.mlx_array {
            const h = try host_side.made(mlx.mlx_array_new_data(src.ptr, shape.ptr, @intCast(shape.len), .float16));
            defer _ = mlx.mlx_array_free(h);
            return rg.cast(st, h, .bfloat16);
        }
    }.f16ToBf;

    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;
    defer rg.gated_fold_mode_override = null;

    for ([_]c_int{ 1, 2 }) |rows| {
        var ref_bytes: ?[]u8 = null;
        {
            const on_engine = true;
            mlx.engine.enabled = true;
            const s = mlx.engine.stream();
            const scope = mlx.engine.enter(s);
            defer scope.end();
            kernels.setDecodeParams(dec);
            defer kernels.setDecodeParams(.mul1);

            var f = try Fixture.init(alloc, s, .{
                .hidden = @intCast(hidden),
                .inter = @intCast(inter),
                .rates = &rates,
                .experts = &experts,
                .rows = @intCast(rows),
                .topk = @intCast(topk),
                .banks = .{ 0.0126, 1.03, 0.0083, 1.009 },
                .x_scale = 8,
            });
            defer f.deinit();

            const x_bf = try rg.cast(s, f.x, .bfloat16);
            defer _ = mlx.mlx_array_free(x_bf);
            var x3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x3);
            try mlx.check(mlx.mlx_reshape(&x3, x_bf, &[_]c_int{ 1, rows, hidden }, 3, s));
            var inds3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(inds3);
            try mlx.check(mlx.mlx_reshape(&inds3, f.slots, &[_]c_int{ 1, rows, topk }, 3, s));
            var scores3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(scores3);
            try mlx.check(mlx.mlx_reshape(&scores3, f.scores, &[_]c_int{ 1, rows, topk }, 3, s));

            const gw = try host_side.made(mlx.mlx_array_new_data(gw_h.ptr, &.{ width, @divExact(hidden, 4) }, 2, .uint32));
            defer _ = mlx.mlx_array_free(gw);
            const gsc = try mkBf(s, gsc_h, &.{ width, @divExact(hidden, gs) });
            defer _ = mlx.mlx_array_free(gsc);
            const gbi = try mkBf(s, gbi_h, &.{ width, @divExact(hidden, gs) });
            defer _ = mlx.mlx_array_free(gbi);
            const dw = try host_side.made(mlx.mlx_array_new_data(dw_h.ptr, &.{ hidden, @divExact(width, 4) }, 2, .uint32));
            defer _ = mlx.mlx_array_free(dw);
            const dsc = try mkBf(s, dsc_h, &.{ hidden, @divExact(width, gs) });
            defer _ = mlx.mlx_array_free(dsc);
            const dbi = try mkBf(s, dbi_h, &.{ hidden, @divExact(width, gs) });
            defer _ = mlx.mlx_array_free(dbi);
            const lw = try host_side.made(mlx.mlx_array_new_data(lw_h.ptr, &.{ 1, @divExact(hidden, 4) }, 2, .uint32));
            defer _ = mlx.mlx_array_free(lw);
            const lsc = try mkBf(s, lsc_h, &.{ 1, @divExact(hidden, gs) });
            defer _ = mlx.mlx_array_free(lsc);
            const lbi = try mkBf(s, lbi_h, &.{ 1, @divExact(hidden, gs) });
            defer _ = mlx.mlx_array_free(lbi);
            const sig = try host_side.made(mlx.mlx_array_new_data(sig_h.ptr, &.{65536}, 1, .bfloat16));
            defer _ = mlx.mlx_array_free(sig);

            const sh: riders.Shared = .{
                .gate = .{ .weight = gw, .scales = gsc, .biases = gbi },
                .up = .{ .weight = gw, .scales = gsc, .biases = gbi },
                .down = .{ .weight = dw, .scales = dsc, .biases = dbi },
                .sigmoid = sig,
                .logit = .{ .weight = lw, .scales = lsc, .biases = lbi },
            };

            const modes = [_]rg.GatedFoldMode{ .fused, .down_prep, .both_prep, .split_down_prep };
            for (modes) |mode| {
                rg.gated_fold_mode_override = mode;
                const y = (try rg.moeGatedSharedFolded(s, x3, &f.rb, inds3, scores3, dec, sh, null)) orelse return error.TestUnexpectedResult;
                defer _ = mlx.mlx_array_free(y);
                var c = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(c);
                const got = try bytesOf(s, y, &c);
                if (ref_bytes) |want| {
                    try t.expectEqualSlices(u8, want, got);
                } else {
                    ref_bytes = try alloc.dupe(u8, got);
                }
            }
            if (on_engine) {
                mlx.engine.seal(true);
                defer mlx.engine.seal(false);
                const late_before = mlx.engine.latePipelines();
                for (modes) |mode| {
                    rg.gated_fold_mode_override = mode;
                    const y = (try rg.moeGatedSharedFolded(s, x3, &f.rb, inds3, scores3, dec, sh, null)) orelse return error.TestUnexpectedResult;
                    defer _ = mlx.mlx_array_free(y);
                    var c = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(c);
                    try t.expectEqualSlices(u8, ref_bytes.?, try bytesOf(s, y, &c));
                }
                try t.expectEqual(late_before, mlx.engine.latePipelines());
            }
        }
    }
}

test "exl3 rate groups: Flash-Next standalone prepared policy keeps gatedFold active and skips group=2" {
    const t = std.testing;
    const flash = std.mem.zeroInit(rg.Ragged, .{ .hidden = 2560, .inter = 640 });
    const deepseek = std.mem.zeroInit(rg.Ragged, .{ .hidden = 5120, .inter = 2304 });
    const deepseek_tp2 = std.mem.zeroInit(rg.Ragged, .{ .hidden = 5120, .inter = 1152 });
    const sq1536 = std.mem.zeroInit(rg.Ragged, .{ .hidden = 1536, .inter = 1536 });
    try t.expect(!rg.preparedOn(&flash));
    try t.expect(rg.preparedOnRows(&flash, 1));
    try t.expect(rg.preparedOnRows(&flash, 4));
    try t.expect(!rg.groupedOn(&flash));
    try t.expectEqual(rg.GatedFoldMode.split_down_prep, rg.gatedFoldModeFor(&flash, 1));
    try t.expectEqual(rg.GatedFoldMode.both_prep, rg.gatedFoldModeFor(&flash, 2));
    try t.expectEqual(rg.GatedFoldMode.both_prep, rg.gatedFoldModeFor(&flash, 4));
    try t.expect(rg.preparedOn(&deepseek));
    try t.expect(rg.preparedOnRows(&deepseek, 1));
    try t.expect(rg.groupedOn(&deepseek));
    try t.expect(rg.preparedOn(&deepseek_tp2));
    try t.expect(rg.preparedOnRows(&deepseek_tp2, 1));
    try t.expect(rg.groupedOn(&deepseek_tp2));
    try t.expect(!rg.preparedOn(&sq1536));
    try t.expect(rg.preparedOnRows(&sq1536, 1));
    try t.expect(rg.preparedOnRows(&sq1536, 2));
    try t.expect(rg.groupedOn(&sq1536));
}

test "exl3 rate groups: setPairSplitsForTest overrides dp.pair_nsplit on the ragged decode policy path" {
    const t = std.testing;
    const device = @import("sushi_device");
    defer kernels.setPairSplitsForTest(null);
    const prof_m5_ultra = device.Profile.from("applegpu_g17d", .{ .major = 26, .minor = 4 }, false);
    const tp4 = std.mem.zeroInit(rg.Ragged, .{ .hidden = 5120, .inter = 640, .experts = 384, .tile_major = true });

    kernels.setPairSplitsForTest(null);
    for ([_]policy.SharedMode{ .none, .ungated_fused, .gated_rider }) |mode| {
        try t.expectEqual(@as(u32, 4), rg.decodePolicyFor(mode, &tp4, 2, 6, prof_m5_ultra, true).pair_nsplit);
    }

    kernels.setPairSplitsForTest(2);
    for ([_]policy.SharedMode{ .none, .ungated_fused, .gated_rider }) |mode| {
        try t.expectEqual(@as(u32, 2), rg.decodePolicyFor(mode, &tp4, 2, 6, prof_m5_ultra, true).pair_nsplit);
    }

    kernels.setPairSplitsForTest(8);
    for ([_]policy.SharedMode{ .none, .ungated_fused, .gated_rider }) |mode| {
        try t.expectEqual(@as(u32, 8), rg.decodePolicyFor(mode, &tp4, 2, 6, prof_m5_ultra, true).pair_nsplit);
    }

    kernels.setPairSplitsForTest(1);
    for ([_]policy.SharedMode{ .none, .ungated_fused, .gated_rider }) |mode| {
        try t.expectEqual(@as(u32, 2), rg.decodePolicyFor(mode, &tp4, 2, 6, prof_m5_ultra, true).pair_nsplit);
    }
}

test "exl3 rate groups: 2560x640 ungated fused decode skips group=2 just like standalone decode" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    defer {
        rg.preparedForcePtr().* = null;
        rg.group_force = null;
        rg.fused_shared_first = null;
        rg.shared_nax_off = false;
        kernels.grouped_widest = 0;
    }
    rg.preparedForcePtr().* = true;
    rg.shared_nax_off = true;
    const rates = [_][3]u32{.{ 32, 32, 32 }};
    const experts = [_]u32{4};
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 2560, 640, &rates, &experts, 2, 0x2560);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    try f.redraw(arena.allocator(), 4, 400, null, 0x2561);
    const xb = try rg.cast(s, f.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);

    // Standalone decode skips default group=2 on 2560x640 even when prepared.
    kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
    kernels.grouped_widest = 0;
    const y_none = try rg.moeDecodeClamped(s, xb, &f.rb, f.slots, f.scores, f.topk(), .bfloat16, null, null, 10);
    defer _ = mlx.mlx_array_free(y_none);
    try mlx.check(mlx.mlx_array_eval(y_none));
    try t.expectEqual(@as(c_int, 0), kernels.grouped_widest);

    // Ungated fused decode must agree: default group=0 on 2560x640 unless group_force overrides it.
    kernels.grouped_widest = 0;
    const y_fused = (try rg.moeDecodeClampedSharedFused(s, xb, &f.rb, f.slots, f.scores, f.topk(), .bfloat16, se, 10)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(y_fused);
    try mlx.check(mlx.mlx_array_eval(y_fused));
    try t.expectEqual(@as(c_int, 0), kernels.grouped_widest);
}

test "exl3 rate groups: per-call shared_nax_off preserves one-row sum order without mutating global state" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    defer {
        rg.preparedForcePtr().* = null;
        rg.fused_shared_first = null;
        rg.shared_nax_off = false;
    }
    rg.preparedForcePtr().* = true;
    rg.shared_nax_off = false;
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 40, 40, 40 } };
    const experts = [_]u32{ 3, 3 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), s, 1024, 512, &rates, &experts, 6, 0x51a0);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    try f.redraw(arena.allocator(), 4, 400, null, 0x51a4);

    const xb = try rg.cast(s, f.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);
    const limit: c_int = 10;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    kernels.setDecodeParams(se.dec);
    const want = try separateShared(s, xb, &f.rb, f.slots, f.scores, f.topk(), se, limit, dec);
    defer _ = mlx.mlx_array_free(want);
    var cw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cw);
    const want_bytes = try bytesOf(s, want, &cw);

    var kept_exact: rg.Kept = .{};
    defer kept_exact.deinit();
    kernels.setDecodeParams(dec);
    const got = (try rg.moeDecodeClampedSharedFusedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, limit, .{
        .keep = &kept_exact,
        .shared_nax_off = true,
    })) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(got);
    var cg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cg);
    const got_bytes = try bytesOf(s, got, &cg);

    try t.expect(!rg.shared_nax_off);
    try t.expectEqual(@as(c_int, 1), kept_exact.shared_nsplit);
    try t.expectEqualSlices(u8, want_bytes, got_bytes);

    if (kernels.gemmNaxOn()) {
        var kept_nax: rg.Kept = .{};
        defer kept_nax.deinit();
        kernels.setDecodeParams(dec);
        const got_nax = (try rg.moeDecodeClampedSharedFusedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, limit, .{
            .keep = &kept_nax,
            .shared_nax_off = false,
        })) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got_nax);
        try mlx.check(mlx.mlx_array_eval(got_nax));
        try t.expect(!rg.shared_nax_off);
        try t.expectEqual(@as(c_int, 4), kept_nax.shared_nsplit);
    }
}

test "exl3 rate groups: Cooler 9..16-row standalone routed NAX holds strict parity across tile_major codebooks and compiles 0 late pipelines" {
    const t = std.testing;
    try mlx.requireGpu();
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const e = mlx.engine.stream();
    const scope = mlx.engine.enter(e);
    defer scope.end();

    defer kernels.setDecodeParams(.mul1);
    defer {
        rg.preparedForcePtr().* = null;
        rg.group_force = null;
        rg.routed_nax_off = false;
    }

    const limit: c_int = 10;
    const Case = struct { dec: exl3.Decode, rates: [3][3]u32, seed: u64 };
    const cases = [_]Case{
        .{ .dec = .{ .codebook = .pair1, .window = .w16 }, .rates = .{ .{ 28, 36, 40 }, .{ 48, 52, 56 }, .{ 44, 60, 64 } }, .seed = 0x9101 },
        .{ .dec = exl3.Decode.tabled(.spec1, .w15), .rates = .{ .{ 32, 32, 40 }, .{ 48, 48, 56 }, .{ 64, 64, 64 } }, .seed = 0x9102 },
        .{ .dec = .mul1, .rates = .{ .{ 32, 32, 32 }, .{ 48, 48, 48 }, .{ 64, 64, 64 } }, .seed = 0x9103 },
    };
    const experts = [_]u32{ 8, 8, 8 };

    for (cases) |c| {
        kernels.setDecodeParams(c.dec);
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        var f = try Fixture.init(alloc, e, .{
            .hidden = 256,
            .inter = 256,
            .rates = &c.rates,
            .experts = &experts,
            .rows = 1,
            .topk = 16,
            .banks = .{ 0.0126, 1.03, 0.0083, 1.009 },
            .x_scale = 20,
            .seed = c.seed,
        });
        defer f.deinit();
        var tm = try rg.tileMajorCopy(e, &f.rb);
        defer tm.deinit();

        // Rows = 1, 5 stay on SIMD FP GEMV decode (`rows < 5` or `M_expert < 5`: 5*16=80 < 5*24=120).
        for ([_]usize{ 1, 5 }) |rows_low| {
            try f.redraw(alloc, rows_low, 20, null, c.seed + rows_low);
            const xb = try rg.cast(e, f.x, .bfloat16);
            defer _ = mlx.mlx_array_free(xb);
            const calls0 = rg.routed_nax_calls;
            const yl = try rg.moeDecodeClamped(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, null, null, limit);
            defer _ = mlx.mlx_array_free(yl);
            try mlx.check(mlx.mlx_array_eval(yl));
            try t.expectEqual(calls0, rg.routed_nax_calls);
        }

        // Default INT8 regime: rows = 8 (`M_expert = 128/24 = 5.33 >= 5`) engages BM=16 INT8 NAX and matches SIMD within INT8 tolerance.
        {
            const prev_i8 = kernels.int8MoeForcePtr().*;
            defer kernels.int8MoeForcePtr().* = prev_i8;
            kernels.int8MoeForcePtr().* = true;
            const rows_i8: usize = 8;
            try f.redraw(alloc, rows_i8, 20, null, c.seed + 100 + rows_i8);
            const xb = try rg.cast(e, f.x, .bfloat16);
            defer _ = mlx.mlx_array_free(xb);
            const ref_i8 = try rg.moeDecodeClampedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, null, null, limit, .{ .routed_nax_off = true });
            defer _ = mlx.mlx_array_free(ref_i8);
            try mlx.check(mlx.mlx_array_eval(ref_i8));
            const ref_f32 = (mlx.mlx_array_data_float32(ref_i8) orelse return error.Unreadable)[0..mlx.mlx_array_size(ref_i8)];

            const calls0 = rg.routed_nax_calls;
            const got_i8 = try rg.moeDecodeClamped(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, null, null, limit);
            defer _ = mlx.mlx_array_free(got_i8);
            try mlx.check(mlx.mlx_array_eval(got_i8));
            const got_f32 = (mlx.mlx_array_data_float32(got_i8) orelse return error.Unreadable)[0..mlx.mlx_array_size(got_i8)];
            try t.expectEqual(calls0 + 1, rg.routed_nax_calls);
            for (got_f32) |v| try t.expect(std.math.isFinite(v));
            const err = relRms(got_f32, ref_f32);
            errdefer std.debug.print("standalone routed-nax i8 codec={s} rows={d}: relRms={d}\n", .{ @tagName(c.dec.codebook), rows_i8, err });
            try t.expect(err < 0.05);
        }

        // BF16 regime (`int8_moe_force = false`): rows = 8 stays on SIMD (`rows < 9`), while rows = 9, 12, 16
        // engage sorted BF16 NAX, hold < 0.005 relRms, and compile zero new pipelines across row counts.
        const prev_i8_bf = kernels.int8MoeForcePtr().*;
        defer kernels.int8MoeForcePtr().* = prev_i8_bf;
        kernels.int8MoeForcePtr().* = false;
        {
            try f.redraw(alloc, 8, 20, null, c.seed + 8);
            const xb = try rg.cast(e, f.x, .bfloat16);
            defer _ = mlx.mlx_array_free(xb);
            const calls0 = rg.routed_nax_calls;
            const y8 = try rg.moeDecodeClamped(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, null, null, limit);
            defer _ = mlx.mlx_array_free(y8);
            try mlx.check(mlx.mlx_array_eval(y8));
            try t.expectEqual(calls0, rg.routed_nax_calls);
        }

        var pipes_after_9: u64 = 0;
        for ([_]usize{ 9, 16 }) |rows| {
            try f.redraw(alloc, rows, 20, null, c.seed + rows);
            const xb = try rg.cast(e, f.x, .bfloat16);
            defer _ = mlx.mlx_array_free(xb);

            // Reference: exact SIMD decode (`routed_nax_off = true`).
            const calls_ref0 = rg.routed_nax_calls;
            const ref = try rg.moeDecodeClampedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, null, null, limit, .{ .routed_nax_off = true });
            defer _ = mlx.mlx_array_free(ref);
            try mlx.check(mlx.mlx_array_eval(ref));
            const ref_p = mlx.mlx_array_data_float32(ref) orelse return error.Unreadable;
            const ref_f32 = ref_p[0..mlx.mlx_array_size(ref)];
            try t.expectEqual(calls_ref0, rg.routed_nax_calls);

            // Default call engages routed NAX prefill on Cooler.
            const pipes0 = mlx.engine.pipelinesMade().count;
            const calls0 = rg.routed_nax_calls;
            const got = try rg.moeDecodeClamped(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, null, null, limit);
            defer _ = mlx.mlx_array_free(got);
            try mlx.check(mlx.mlx_array_eval(got));
            const got_p = mlx.mlx_array_data_float32(got) orelse return error.Unreadable;
            const got_f32 = got_p[0..mlx.mlx_array_size(got)];
            try t.expectEqual(calls0 + 1, rg.routed_nax_calls);
            if (rows == 9) {
                pipes_after_9 = mlx.engine.pipelinesMade().count;
            } else {
                try t.expectEqual(pipes0, mlx.engine.pipelinesMade().count);
            }
            for (got_f32) |v| try t.expect(std.math.isFinite(v));
            const err = relRms(got_f32, ref_f32);
            errdefer std.debug.print("standalone routed-nax codec={s} rows={d}: relRms={d}\n", .{ @tagName(c.dec.codebook), rows, err });
            try t.expect(err < 0.005);

            // Per-call nax_out_dtype=.bfloat16 produces BF16 directly without extra cast and matches within < 0.005.
            if (rows == 16) {
                const calls_bf0 = rg.routed_nax_calls;
                const got_bf = try rg.moeDecodeClampedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, null, null, limit, .{ .nax_out_dtype = .bfloat16 });
                defer _ = mlx.mlx_array_free(got_bf);
                try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(got_bf));
                try t.expectEqual(calls_bf0 + 1, rg.routed_nax_calls);
                var cbf = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cbf);
                const got_bf_f32 = try toF32(e, got_bf, &cbf);
                try t.expect(relRms(got_bf_f32, ref_f32) < 0.005);
            }
        }
        try t.expect(pipes_after_9 > 0);
    }
}

test "exl3 rate groups: Cooler 9..16-row fused shared routed NAX holds strict parity, 0 late pipelines, and respects exactness/keep/expand guards" {
    const t = std.testing;
    try mlx.requireGpu();
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const e = mlx.engine.stream();
    const scope = mlx.engine.enter(e);
    defer scope.end();

    defer kernels.setDecodeParams(.mul1);
    defer {
        rg.preparedForcePtr().* = null;
        rg.group_force = null;
        rg.fused_shared_first = null;
        rg.shared_nax_off = false;
        rg.routed_nax_off = false;
    }

    const limit: c_int = 10;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    const rates = [_][3]u32{ .{ 32, 40, 40 }, .{ 48, 48, 56 } };
    const experts = [_]u32{ 6, 6 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try sharedLayer(alloc, e, 5120, 512, &rates, &experts, 8, 0x9200);
    defer f.deinit();
    var tm = try rg.tileMajorCopy(e, &f.rb);
    defer tm.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);

    // Rows = 1, 5 stay on SIMD FP GEMV decode (`rows < 5` or `M_expert < 5`: 5*8=40 < 5*12=60).
    for ([_]usize{ 1, 5 }) |rows_low| {
        try f.redraw(alloc, rows_low, 400, null, 0x9200 + rows_low);
        const xb = try rg.cast(e, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(xb);
        kernels.setDecodeParams(dec);
        const calls0 = rg.routed_nax_calls;
        const yl = (try rg.moeDecodeClampedSharedFused(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, se, limit)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(yl);
        try mlx.check(mlx.mlx_array_eval(yl));
        try t.expectEqual(calls0, rg.routed_nax_calls);
    }

    // Default INT8 regime: rows = 8 (`M_expert = 64/12 = 5.33 >= 5`) engages BM=16 INT8 NAX routed+shared and matches INT8 prefill bit-exact.
    {
        const prev_i8 = kernels.int8MoeForcePtr().*;
        defer kernels.int8MoeForcePtr().* = prev_i8;
        kernels.int8MoeForcePtr().* = true;
        const rows_i8: usize = 8;
        try f.redraw(alloc, rows_i8, 400, null, 0x9250 + rows_i8);
        const xb = try rg.cast(e, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(xb);
        kernels.setDecodeParams(dec);
        const ref_i8 = (try rg.moeDecodeClampedSharedFusedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, se, limit, .{ .shared_nax_off = true })) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(ref_i8);
        try mlx.check(mlx.mlx_array_eval(ref_i8));
        const ref_f32 = (mlx.mlx_array_data_float32(ref_i8) orelse return error.Unreadable)[0..mlx.mlx_array_size(ref_i8)];

        const calls0 = rg.routed_nax_calls;
        kernels.setDecodeParams(dec);
        const got_i8 = (try rg.moeDecodeClampedSharedFused(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, se, limit)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got_i8);
        try mlx.check(mlx.mlx_array_eval(got_i8));
        const got_f32 = (mlx.mlx_array_data_float32(got_i8) orelse return error.Unreadable)[0..mlx.mlx_array_size(got_i8)];
        try t.expectEqual(calls0 + 1, rg.routed_nax_calls);
        for (got_f32) |v| try t.expect(std.math.isFinite(v));
        const err = relRms(got_f32, ref_f32);
        errdefer std.debug.print("fused routed-nax i8 rows={d}: relRms={d}\n", .{ rows_i8, err });
        try t.expect(err < 0.08);
        // Bit-exact against INT8 prefill (`BN=32` forced) so zero kernel/dispatch discrepancy can hide inside INT8 quantization noise.
        const prev_bn64 = rg.int8_bn64_force;
        defer rg.int8_bn64_force = prev_bn64;
        rg.int8_bn64_force = false;
        kernels.setDecodeParams(dec);
        const ref_prefill_i8 = (try rg.moePrefillSharedFusedEarlyTo(e, xb, &tm, f.slots, f.scores, f.topk(), limit, se, null, .float32)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(ref_prefill_i8);
        var cg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cg);
        var cp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cp);
        try t.expectEqualSlices(u8, try bytesOf(e, ref_prefill_i8, &cp), try bytesOf(e, got_i8, &cg));
    }

    // BF16 regime (`int8_moe_force = false`): rows = 8 stays on SIMD (`rows < 9`), while rows = 12, 16
    // engage BF16 routed+shared NAX, hold < 0.005 relRms, 0 late pipelines.
    const prev_i8_bf = kernels.int8MoeForcePtr().*;
    defer kernels.int8MoeForcePtr().* = prev_i8_bf;
    kernels.int8MoeForcePtr().* = false;
    {
        try f.redraw(alloc, 8, 400, null, 0x9208);
        const xb = try rg.cast(e, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(xb);
        kernels.setDecodeParams(dec);
        const calls0 = rg.routed_nax_calls;
        const y8 = (try rg.moeDecodeClampedSharedFused(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, se, limit)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y8);
        try mlx.check(mlx.mlx_array_eval(y8));
        try t.expectEqual(calls0, rg.routed_nax_calls);
    }

    for ([_]usize{ 12, 16 }) |rows| {
        try f.redraw(alloc, rows, 400, null, 0x9200 + rows);
        const xb = try rg.cast(e, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(xb);

        // Reference: SIMD decode with exact shared order (`shared_nax_off = true`).
        kernels.setDecodeParams(dec);
        const calls_exact0 = rg.routed_nax_calls;
        const ref = (try rg.moeDecodeClampedSharedFusedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, se, limit, .{ .shared_nax_off = true })) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_array_eval(ref));
        const ref_p = mlx.mlx_array_data_float32(ref) orelse return error.Unreadable;
        const ref_f32 = ref_p[0..mlx.mlx_array_size(ref)];
        try t.expectEqual(calls_exact0, rg.routed_nax_calls);

        // Default call engages routed NAX prefill (BF16 routed + BF16 shared).
        const pipes0 = mlx.engine.pipelinesMade().count;
        const calls0 = rg.routed_nax_calls;
        kernels.setDecodeParams(dec);
        const got = (try rg.moeDecodeClampedSharedFused(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, se, limit)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_array_eval(got));
        const got_p = mlx.mlx_array_data_float32(got) orelse return error.Unreadable;
        const got_f32 = got_p[0..mlx.mlx_array_size(got)];
        try t.expectEqual(calls0 + 1, rg.routed_nax_calls);
        if (rows == 16) try t.expectEqual(pipes0, mlx.engine.pipelinesMade().count);
        for (got_f32) |v| try t.expect(std.math.isFinite(v));
        const err = relRms(got_f32, ref_f32);
        errdefer std.debug.print("fused routed-nax rows={d}: relRms={d}\n", .{ rows, err });
        try t.expect(err < 0.005);

        // BF16 output dtype works and stays within < 0.005 relRms.
        kernels.setDecodeParams(dec);
        const calls_bf0 = rg.routed_nax_calls;
        const got_bf = (try rg.moeDecodeClampedSharedFused(e, xb, &tm, f.slots, f.scores, f.topk(), .bfloat16, se, limit)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got_bf);
        try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(got_bf));
        try t.expectEqual(calls_bf0 + 1, rg.routed_nax_calls);
        var cbf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cbf);
        try t.expect(relRms(try toF32(e, got_bf, &cbf), ref_f32) < 0.005);

        // Guard checks at rows = 12: routed_nax_off, keep != null, and expand != null keep SIMD decode.
        if (rows == 12) {
            const c_off0 = rg.routed_nax_calls;
            kernels.setDecodeParams(dec);
            const y_off = (try rg.moeDecodeClampedSharedFusedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, se, limit, .{ .routed_nax_off = true })) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(y_off);
            try mlx.check(mlx.mlx_array_eval(y_off));
            try t.expectEqual(c_off0, rg.routed_nax_calls);

            var kept: rg.Kept = .{};
            defer kept.deinit();
            kernels.setDecodeParams(dec);
            const y_keep = (try rg.moeDecodeClampedSharedFusedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, se, limit, .{ .keep = &kept })) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(y_keep);
            try mlx.check(mlx.mlx_array_eval(y_keep));
            try t.expectEqual(c_off0, rg.routed_nax_calls);
            try t.expect(kept.down.ctx != null);

            const zeros_x = try alloc.alloc(u16, rows * 4 * 5120);
            @memset(zeros_x, 0);
            const zeros_p = try alloc.alloc(f32, rows * 4);
            @memset(zeros_p, 1.0);
            const zeros_c = try alloc.alloc(f32, rows * 16);
            @memset(zeros_c, 0.0);
            const xa = try host_side.made(mlx.mlx_array_new_data(zeros_x.ptr, &[_]c_int{ @intCast(rows), 4, 5120 }, 3, .bfloat16));
            defer _ = mlx.mlx_array_free(xa);
            const pa = try host_side.made(mlx.mlx_array_new_data(zeros_p.ptr, &[_]c_int{ @intCast(rows), 4 }, 2, .float32));
            defer _ = mlx.mlx_array_free(pa);
            const ca = try host_side.made(mlx.mlx_array_new_data(zeros_c.ptr, &[_]c_int{ @intCast(rows), 4, 4 }, 3, .float32));
            defer _ = mlx.mlx_array_free(ca);
            kernels.setDecodeParams(dec);
            const y_exp = (try rg.moeDecodeClampedSharedFusedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, se, limit, .{
                .expand = .{ .x = xa, .post = pa, .comb = ca },
            })) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(y_exp);
            try mlx.check(mlx.mlx_array_eval(y_exp));
            try t.expectEqual(c_off0, rg.routed_nax_calls);
        }
    }
}

test "exl3 rate groups: root.moeRagged keeps verify_rows and shared-tail decode off sorted NAX at rows 10..16, K=10" {
    const t = std.testing;
    try mlx.requireGpu();
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer kernels.setDecodeParams(.mul1);
    defer {
        rg.preparedForcePtr().* = null;
        rg.group_force = null;
        rg.routed_nax_off = false;
    }

    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    const rates = [_][3]u32{ .{ 32, 32, 32 }, .{ 48, 48, 48 } };
    const experts = [_]u32{ 8, 8 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try Fixture.init(alloc, s, .{
        .hidden = 256,
        .inter = 256,
        .rates = &rates,
        .experts = &experts,
        .rows = 1,
        .topk = 10,
        .banks = .{ 0.0126, 1.03, 0.0083, 1.009 },
        .x_scale = 20,
        .seed = 0x9300,
    });
    defer f.deinit();

    for ([_]usize{ 10, 16 }) |rows| {
        try f.redraw(alloc, rows, 20, null, 0x9300 + rows);
        const xb = try rg.cast(s, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(xb);
        const x3 = try rg.reshaped(s, xb, &.{ 1, @intCast(rows), 256 });
        defer _ = mlx.mlx_array_free(x3);
        const inds3 = try rg.reshaped(s, f.slots, &.{ 1, @intCast(rows), 10 });
        defer _ = mlx.mlx_array_free(inds3);
        const sc3 = try rg.reshaped(s, f.scores, &.{ 1, @intCast(rows), 10 });
        defer _ = mlx.mlx_array_free(sc3);
        var sh = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh);
        try mlx.check(mlx.mlx_zeros(&sh, &[_]c_int{ 1, @intCast(rows), 256 }, 3, .bfloat16, s));

        // verify_rows = true must never redirect to sorted NAX even when rows * K >= 96.
        const calls0 = rg.routed_nax_calls;
        const y_ver = try root.moeRagged(s, x3, &f.rb, inds3, sc3, dec, true, null, null);
        defer _ = mlx.mlx_array_free(y_ver);
        try mlx.check(mlx.mlx_array_eval(y_ver));
        try t.expectEqual(calls0, rg.routed_nax_calls);

        // shared != null (streamed/separate shared tail) must also stay on SIMD decode.
        const y_sh = try root.moeRagged(s, x3, &f.rb, inds3, sc3, dec, false, sh, null);
        defer _ = mlx.mlx_array_free(y_sh);
        try mlx.check(mlx.mlx_array_eval(y_sh));
        try t.expectEqual(calls0, rg.routed_nax_calls);

        // Output matches explicit SIMD decode byte-for-byte.
        kernels.setDecodeParams(dec);
        const want = try rg.moeDecodeClampedWith(s, xb, &f.rb, f.slots, f.scores, 10, .bfloat16, null, null, 0, .{ .routed_nax_off = true });
        defer _ = mlx.mlx_array_free(want);
        var cw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cw);
        var cg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cg);
        try t.expectEqualSlices(u8, try bytesOf(s, want, &cw), try bytesOf(s, y_ver, &cg));
    }
}

test "exl3 rate groups: sealed Cooler SPEC1_W15 fused routed NAX at rows=16 compiles 0 late pipelines after wide+fallback warm" {
    const t = std.testing;
    try mlx.requireGpu();
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const e = mlx.engine.stream();
    const scope = mlx.engine.enter(e);
    defer scope.end();

    defer kernels.setDecodeParams(.mul1);
    defer {
        rg.preparedForcePtr().* = null;
        rg.group_force = null;
        rg.fused_shared_first = null;
        rg.shared_nax_off = false;
        rg.routed_nax_off = false;
    }

    const limit: c_int = 10;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    const rates = [_][3]u32{ .{ 32, 40, 40 }, .{ 48, 48, 56 } };
    const experts = [_]u32{ 6, 6 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try sharedLayer(alloc, e, 5120, 512, &rates, &experts, 8, 0x9400);
    defer f.deinit();
    var tm = try rg.tileMajorCopy(e, &f.rb);
    defer tm.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);

    // 1. Warm wide prefill at rows=32 (uses shared_i8 under default int8PrefillEnabled() == true).
    try f.redraw(alloc, 32, 400, null, 0x9432);
    {
        const xb32 = try rg.cast(e, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(xb32);
        kernels.setDecodeParams(dec);
        const w32 = (try rg.moePrefillClampedSharedFused(e, xb32, &tm, f.slots, f.scores, f.topk(), limit, se)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(w32);
        try mlx.check(mlx.mlx_array_eval(w32));
    }

    // 2. Warm the decode fallback at rows=16 (populates BF16 .prep/.mid/sharedGemm before seal).
    try f.redraw(alloc, 16, 400, null, 0x9416);
    {
        const xb16 = try rg.cast(e, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(xb16);
        kernels.setDecodeParams(dec);
        const w16 = (try rg.moeDecodeClampedSharedFused(e, xb16, &tm, f.slots, f.scores, f.topk(), .float32, se, limit)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(w16);
        try mlx.check(mlx.mlx_array_eval(w16));
    }

    // 3. Seal Cooler and verify a fresh rows=16 call compiles 0 late pipelines and holds < 0.005 relRms.
    try f.redraw(alloc, 16, 400, null, 0x9417);
    const xb = try rg.cast(e, f.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);
    kernels.setDecodeParams(dec);
    const ref = (try rg.moeDecodeClampedSharedFusedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, se, limit, .{ .shared_nax_off = true })) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(ref);
    try mlx.check(mlx.mlx_array_eval(ref));
    const ref_p = mlx.mlx_array_data_float32(ref) orelse return error.Unreadable;
    const ref_f32 = ref_p[0..mlx.mlx_array_size(ref)];

    mlx.engine.seal(true);
    defer mlx.engine.seal(false);
    const late0 = mlx.engine.latePipelines();
    const pipes0 = mlx.engine.pipelinesMade().count;
    const calls0 = rg.routed_nax_calls;
    kernels.setDecodeParams(dec);
    const got = (try rg.moeDecodeClampedSharedFused(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, se, limit)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(got);
    try mlx.check(mlx.mlx_array_eval(got));
    const got_p = mlx.mlx_array_data_float32(got) orelse return error.Unreadable;
    const got_f32 = got_p[0..mlx.mlx_array_size(got)];
    try t.expectEqual(calls0 + 1, rg.routed_nax_calls);
    try t.expectEqual(late0, mlx.engine.latePipelines());
    try t.expectEqual(pipes0, mlx.engine.pipelinesMade().count);
    try t.expect(relRms(got_f32, ref_f32) < 0.005);
}

test "exl3 rate groups: moeDecodePostSiluClamped stays on SIMD decode at rows=12, K=8 (96 slots)" {
    const t = std.testing;
    try mlx.requireGpu();
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer kernels.setDecodeParams(.mul1);
    defer {
        rg.preparedForcePtr().* = null;
        rg.group_force = null;
        rg.routed_nax_off = false;
    }

    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    const rates = [_][3]u32{ .{ 32, 32, 32 }, .{ 48, 48, 48 } };
    const experts = [_]u32{ 8, 8 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try Fixture.init(alloc, s, .{
        .hidden = 256,
        .inter = 256,
        .rates = &rates,
        .experts = &experts,
        .rows = 12,
        .topk = 8,
        .banks = .{ 0.0126, 1.03, 0.0083, 1.009 },
        .x_scale = 20,
        .seed = 0x9500,
    });
    defer f.deinit();
    var tm = try rg.tileMajorCopy(s, &f.rb);
    defer tm.deinit();
    const xb = try rg.cast(s, f.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);

    kernels.setDecodeParams(dec);
    const calls0 = rg.routed_nax_calls;
    const got = try rg.moeDecodePostSiluClamped(s, xb, &tm, f.slots, f.scores, 8, .float32, null, null, 7);
    defer _ = mlx.mlx_array_free(got);
    try mlx.check(mlx.mlx_array_eval(got));
    try t.expectEqual(calls0, rg.routed_nax_calls);

    kernels.setDecodeParams(dec);
    const want = try rg.moeDecodeClampedWith(s, xb, &tm, f.slots, f.scores, 8, .float32, null, null, -7, .{ .routed_nax_off = true });
    defer _ = mlx.mlx_array_free(want);
    var cw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cw);
    var cg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cg);
    try t.expectEqualSlices(u8, try bytesOf(s, want, &cw), try bytesOf(s, got, &cg));
}

test "exl3 root: multi-row shared and gated-shared fold across 1..16 rows and reject scalar-broadcast gate on rows>1" {
    const t = std.testing;
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer kernels.setDecodeParams(.mul1);

    const dec: exl3.Decode = .{ .codebook = .mcg, .window = .w15 };
    const rates = [_][3]u32{ .{ 32, 32, 32 }, .{ 48, 48, 48 } };
    const experts = [_]u32{ 8, 8 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try Fixture.init(alloc, s, .{
        .hidden = 256,
        .inter = 256,
        .rates = &rates,
        .experts = &experts,
        .rows = 1,
        .topk = 4,
        .banks = .{ 0.0126, 1.03, 0.0083, 1.009 },
        .x_scale = 8,
        .seed = 0x9600,
    });
    defer f.deinit();
    var prng = std.Random.DefaultPrng.init(0x9601);
    const rnd = prng.random();

    for ([_]usize{ 1, 4, 8, 16 }) |rows| {
        try f.redraw(alloc, rows, 8, null, 0x9610 + rows);
        const xb = try rg.cast(s, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(xb);
        const x3 = try rg.reshaped(s, xb, &.{ 1, @intCast(rows), 256 });
        defer _ = mlx.mlx_array_free(x3);
        const inds3 = try rg.reshaped(s, f.slots, &.{ 1, @intCast(rows), 4 });
        defer _ = mlx.mlx_array_free(inds3);
        const sc3 = try rg.reshaped(s, f.scores, &.{ 1, @intCast(rows), 4 });
        defer _ = mlx.mlx_array_free(sc3);

        const sh_h = try alloc.alloc(u16, rows * 256);
        for (sh_h) |*v| v.* = @truncate(@as(u32, @bitCast((rnd.float(f32) - 0.5) * 4.0)) >> 16);
        const sh3 = try host_side.made(mlx.mlx_array_new_data(sh_h.ptr, &.{ 1, @intCast(rows), 256 }, 3, .bfloat16));
        defer _ = mlx.mlx_array_free(sh3);

        const g_h = try alloc.alloc(u16, rows);
        for (g_h) |*v| v.* = @truncate(@as(u32, @bitCast((rnd.float(f32) - 0.5) * 6.0)) >> 16);
        const g3 = try host_side.made(mlx.mlx_array_new_data(g_h.ptr, &.{ 1, @intCast(rows), 1 }, 3, .bfloat16));
        defer _ = mlx.mlx_array_free(g3);

        // 1. Ragged multi-row ungated + gated shared fold matches separate ops bit-for-bit.
        const routed_rg = try root.moeRagged(s, x3, &f.rb, inds3, sc3, dec, false, null, null);
        defer _ = mlx.mlx_array_free(routed_rg);
        var ref_un = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_un);
        try mlx.check(mlx.mlx_add(&ref_un, routed_rg, sh3, s));
        var sig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sig);
        try mlx.check(mlx.mlx_sigmoid(&sig, g3, s));
        var gated_sh = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gated_sh);
        try mlx.check(mlx.mlx_multiply(&gated_sh, sig, sh3, s));
        var ref_ga = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_ga);
        try mlx.check(mlx.mlx_add(&ref_ga, routed_rg, gated_sh, s));

        const got_rg_un = try root.moeRagged(s, x3, &f.rb, inds3, sc3, dec, false, sh3, null);
        defer _ = mlx.mlx_array_free(got_rg_un);
        const got_rg_ga = try root.moeRagged(s, x3, &f.rb, inds3, sc3, dec, false, sh3, g3);
        defer _ = mlx.mlx_array_free(got_rg_ga);

        var cw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cw);
        var cg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cg);
        try t.expectEqualSlices(u8, try bytesOf(s, ref_un, &cw), try bytesOf(s, got_rg_un, &cg));
        try t.expectEqualSlices(u8, try bytesOf(s, ref_ga, &cw), try bytesOf(s, got_rg_ga, &cg));

        // 2. Uniform-bank `moeWithShared` / `moeWithGatedShared` multi-row fold (bank 0, experts 0..7).
        const bank0 = f.banks[0];
        var mask_slots = try alloc.alloc(u32, rows * 4);
        for (0..rows) |r| for (0..4) |k| {
            mask_slots[r * 4 + k] = @intCast((r + k) % 8);
        };
        const u_inds = try host_side.made(mlx.mlx_array_new_data(mask_slots.ptr, &.{ 1, @intCast(rows), 4 }, 3, .uint32));
        defer _ = mlx.mlx_array_free(u_inds);
        const routed_u = try root.moe(s, x3, bank0, u_inds, sc3, dec, false);
        defer _ = mlx.mlx_array_free(routed_u);
        var ref_u_un = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_u_un);
        try mlx.check(mlx.mlx_add(&ref_u_un, routed_u, sh3, s));
        var ref_u_ga = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_u_ga);
        try mlx.check(mlx.mlx_add(&ref_u_ga, routed_u, gated_sh, s));

        const got_u_un = try root.moeWithShared(s, x3, bank0, u_inds, sc3, dec, false, sh3);
        defer _ = mlx.mlx_array_free(got_u_un);
        const got_u_ga = try root.moeWithGatedShared(s, x3, bank0, u_inds, sc3, dec, false, sh3, g3);
        defer _ = mlx.mlx_array_free(got_u_ga);
        try t.expectEqualSlices(u8, try bytesOf(s, ref_u_un, &cw), try bytesOf(s, got_u_un, &cg));
        try t.expectEqualSlices(u8, try bytesOf(s, ref_u_ga, &cw), try bytesOf(s, got_u_ga, &cg));

        // 3. Negative control: scalar `[1]` broadcast gate on `rows > 1` must decline folding and match broadcast reference.
        if (rows == 4) {
            const g_scalar = try host_side.made(mlx.mlx_array_new_data(g_h[0..1].ptr, &.{1}, 1, .bfloat16));
            defer _ = mlx.mlx_array_free(g_scalar);
            var sig_s = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sig_s);
            try mlx.check(mlx.mlx_sigmoid(&sig_s, g_scalar, s));
            var gsh_s = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gsh_s);
            try mlx.check(mlx.mlx_multiply(&gsh_s, sig_s, sh3, s));
            var ref_rg_s = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_rg_s);
            try mlx.check(mlx.mlx_add(&ref_rg_s, routed_rg, gsh_s, s));
            var ref_u_s = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_u_s);
            try mlx.check(mlx.mlx_add(&ref_u_s, routed_u, gsh_s, s));

            const got_rg_s = try root.moeRagged(s, x3, &f.rb, inds3, sc3, dec, false, sh3, g_scalar);
            defer _ = mlx.mlx_array_free(got_rg_s);
            const got_u_s = try root.moeWithGatedShared(s, x3, bank0, u_inds, sc3, dec, false, sh3, g_scalar);
            defer _ = mlx.mlx_array_free(got_u_s);
            try t.expectEqualSlices(u8, try bytesOf(s, ref_rg_s, &cw), try bytesOf(s, got_rg_s, &cg));
            try t.expectEqualSlices(u8, try bytesOf(s, ref_u_s, &cw), try bytesOf(s, got_u_s, &cg));
        }
    }
}

test "exl3 rate groups: moeDecodeClampedWith shared expand is 0-ULP bit-exact and 0 late PSOs across L=1..16, hidden=512/5120, topk=2/6/8" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    defer kernels.setDecodeParams(.mul1);

    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    const limit: c_int = 10;
    const cases = [_]struct { hidden: usize, inter: usize, topk: usize, rows: []const usize }{
        .{ .hidden = 512, .inter = 256, .topk = 2, .rows = &.{ 1, 4 } },
        .{ .hidden = 512, .inter = 256, .topk = 6, .rows = &.{ 1, 2, 4, 8, 16 } },
        .{ .hidden = 512, .inter = 256, .topk = 8, .rows = &.{ 1, 2, 4, 8, 16 } },
        .{ .hidden = 5120, .inter = 512, .topk = 6, .rows = &.{ 1, 2, 4, 8, 16 } },
        .{ .hidden = 5120, .inter = 512, .topk = 8, .rows = &.{ 1, 2, 4, 8, 16 } },
    };
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 40, 40 } };
    const experts = [_]u32{ 5, 5 };

    for (cases, 0..) |cs, ci| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        var f = try sharedLayer(alloc, s, cs.hidden, cs.inter, &rates, &experts, cs.topk, 0xa300 + ci * 17);
        defer f.deinit();
        var prng = std.Random.DefaultPrng.init(0xa400 + ci * 31);
        const rnd = prng.random();

        // Guard: expand without shared (or with gate) must error loudly.
        {
            const xb = try rg.cast(s, f.x, .bfloat16);
            defer _ = mlx.mlx_array_free(xb);
            const z_x = try alloc.alloc(u16, 4 * cs.hidden);
            @memset(z_x, 0);
            const z_p = try alloc.alloc(f32, 4);
            @memset(z_p, 0);
            const z_c = try alloc.alloc(f32, 16);
            @memset(z_c, 0);
            const xa = try host_side.made(mlx.mlx_array_new_data(z_x.ptr, &[_]c_int{ 1, 4, @intCast(cs.hidden) }, 3, .bfloat16));
            defer _ = mlx.mlx_array_free(xa);
            const pa = try host_side.made(mlx.mlx_array_new_data(z_p.ptr, &[_]c_int{ 1, 4 }, 2, .float32));
            defer _ = mlx.mlx_array_free(pa);
            const ca = try host_side.made(mlx.mlx_array_new_data(z_c.ptr, &[_]c_int{ 1, 4, 4 }, 3, .float32));
            defer _ = mlx.mlx_array_free(ca);
            kernels.setDecodeParams(dec);
            try expectError(error.BadTrellisShape, rg.moeDecodeClampedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, null, null, limit, .{ .expand = .{ .x = xa, .post = pa, .comb = ca } }));
        }

        for (cs.rows, 0..) |rows, ri| {
            try f.redraw(alloc, rows, 400, null, 0xa500 + ci * 100 + rows);
            const xb = try rg.cast(s, f.x, .bfloat16);
            defer _ = mlx.mlx_array_free(xb);
            const r: c_int = @intCast(rows);
            const h: c_int = @intCast(cs.hidden);

            const sh_h = try alloc.alloc(u16, rows * cs.hidden);
            for (sh_h) |*v| v.* = roundBf16((rnd.float(f32) * 2 - 1) * 12);
            const sha = try host_side.made(mlx.mlx_array_new_data(sh_h.ptr, &[_]c_int{ r, h }, 2, .bfloat16));
            defer _ = mlx.mlx_array_free(sha);

            const xs = try alloc.alloc(u16, rows * 4 * cs.hidden);
            for (xs) |*v| v.* = roundBf16((rnd.float(f32) * 2 - 1) * 30);
            const post = try alloc.alloc(f32, rows * 4);
            for (post) |*v| v.* = rnd.float(f32) * 1.5;
            const comb = try alloc.alloc(f32, rows * 16);
            for (comb) |*v| v.* = rnd.float(f32);
            const xa = try host_side.made(mlx.mlx_array_new_data(xs.ptr, &[_]c_int{ r, 4, h }, 3, .bfloat16));
            defer _ = mlx.mlx_array_free(xa);
            const pa = try host_side.made(mlx.mlx_array_new_data(post.ptr, &[_]c_int{ r, 4 }, 2, .float32));
            defer _ = mlx.mlx_array_free(pa);
            const ca = try host_side.made(mlx.mlx_array_new_data(comb.ptr, &[_]c_int{ r, 4, 4 }, 3, .float32));
            defer _ = mlx.mlx_array_free(ca);

            // Reference: unfused moeDecodeClamped(..., .float32, shared) -> roundBf16 -> hcExpand formula.
            kernels.setDecodeParams(dec);
            const ref_sum = try rg.moeDecodeClamped(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, sha, null, limit);
            defer _ = mlx.mlx_array_free(ref_sum);
            var h_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(h_ref);
            const sums = std.mem.bytesAsSlice(f32, try bytesOf(s, ref_sum, &h_ref));

            // Fused shared-expand decode path.
            kernels.setDecodeParams(dec);
            const got = try rg.moeDecodeClampedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, sha, null, limit, .{
                .expand = .{ .x = xa, .post = pa, .comb = ca },
            });
            defer _ = mlx.mlx_array_free(got);
            var h_got = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(h_got);
            const got_u16 = std.mem.bytesAsSlice(u16, try bytesOf(s, got, &h_got));
            try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(got));
            try t.expectEqual(rows * 4 * cs.hidden, got_u16.len);

            if (ri > 0) {
                // Re-running the reduce kernel at a larger width after warm compiles 0 late PSOs.
                if (rows == 2 or rows == 4 or rows == 8) {
                    const p_before = mlx.engine.pipelinesMade().count;
                    const got2 = try rg.moeDecodeClampedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, sha, null, limit, .{
                        .expand = .{ .x = xa, .post = pa, .comb = ca },
                    });
                    defer _ = mlx.mlx_array_free(got2);
                    try mlx.check(mlx.mlx_array_eval(got2));
                    try t.expectEqual(p_before, mlx.engine.pipelinesMade().count);
                }
            }

            for (0..rows) |l| for (0..cs.hidden) |d| {
                const yv: f32 = @bitCast(@as(u32, roundBf16(sums[l * cs.hidden + d])) << 16);
                for (0..4) |k| {
                    var p: [4]f32 = undefined;
                    for (0..4) |j| p[j] = truncMantissa(comb[l * 16 + j * 4 + k]) * truncMantissa(@bitCast(@as(u32, xs[(l * 4 + j) * cs.hidden + d]) << 16));
                    const want = roundBf16(post[l * 4 + k] * yv + ((p[0] + p[1]) + (p[2] + p[3])));
                    try t.expectEqual(want, got_u16[(l * 4 + k) * cs.hidden + d]);
                }
            };
        }
    }
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn loraDownTestMatmul(s: mlx.mlx_stream, x: mlx.mlx_array, a_t: mlx.mlx_array) anyerror!mlx.mlx_array {
    const scope = host_side.enter(s);
    defer scope.end();
    var xf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xf);
    try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
    var af = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(af);
    try mlx.check(mlx.mlx_astype(&af, a_t, .float32, s));
    var a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_transpose_axes(&a, af, &[_]c_int{ 1, 0 }, 2, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_matmul(&out, xf, a, s));
    return out;
}

fn loraDownTestMatmulCb(s: mlx.mlx_stream, x: mlx.mlx_array, a_t: mlx.mlx_array, out: *mlx.mlx_array) callconv(.c) rg.CabiResult {
    out.* = loraDownTestMatmul(s, x, a_t) catch |err| return .fail(err);
    return .success();
}

fn hostLoraAddRoundBf16(base: f32, dv: f32, active: bool, is_sushi: bool) f32 {
    if (!active) return bf16ToF32(roundBf16(base));
    if (is_sushi) {
        if (dv == 0.0) return bf16ToF32(roundBf16(base));
        return bf16ToF32(roundBf16(bf16ToF32(roundBf16(base)) + bf16ToF32(roundBf16(dv))));
    }
    return bf16ToF32(roundBf16(base + dv));
}

fn hostSigmoidF32(x: f32) f32 {
    const y = 1.0 / (1.0 + @exp(@abs(x)));
    return if (x < 0.0) y else (1.0 - y);
}

test "exl3 rate groups: moeDecodeClampedSharedFusedWith shared_lora matches unfused reference 0-ULP across sites, rounds, weights, expand, clamps, and rows" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    const prev_prep = rg.preparedForcePtr().*;
    defer rg.preparedForcePtr().* = prev_prep;
    rg.preparedForcePtr().* = true;

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const device = @import("sushi_device");
    const hidden: usize = 512;
    const inter: usize = 512;
    const topk: usize = 6;
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 40, 40 } };
    const experts = [_]u32{ 5, 5 };
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    var f = try sharedLayer(alloc, s, hidden, inter, &rates, &experts, topk, 0xC310);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    // Guarantee `inter >= 512` activates `fz_mid_lora_snax` + `SI=f32 / S_DOWN_NSPLIT=4` on NAX hardware.
    if (device.current().has(.matrix_g17)) {
        try t.expect(rg.sharedNaxActive(4, &f.rb, se));
    }

    var prng = std.Random.DefaultPrng.init(0xC320);
    const rnd = prng.random();
    const r0: usize = 6;
    const r1: usize = 4;
    const rd: usize = 5;

    // Build LoRA weights in both f32 and bf16.
    const a_g_f = try alloc.alloc(f32, r0 * hidden);
    const a_u_f = try alloc.alloc(f32, r1 * hidden);
    const a_gu_f = try alloc.alloc(f32, (r0 + r1) * hidden);
    const a_d_f = try alloc.alloc(f32, rd * inter);
    const b_g_f = try alloc.alloc(f32, r0 * inter);
    const b_u_f = try alloc.alloc(f32, r1 * inter);
    const b_d_f = try alloc.alloc(f32, rd * hidden);
    for (a_g_f) |*v| v.* = (rnd.float(f32) * 2 - 1) * 0.04;
    for (a_u_f) |*v| v.* = (rnd.float(f32) * 2 - 1) * 0.04;
    @memcpy(a_gu_f[0 .. r0 * hidden], a_g_f);
    @memcpy(a_gu_f[r0 * hidden ..], a_u_f);
    for (a_d_f) |*v| v.* = (rnd.float(f32) * 2 - 1) * 0.05;
    for (b_g_f) |*v| v.* = (rnd.float(f32) * 2 - 1) * 0.06;
    for (b_u_f) |*v| v.* = (rnd.float(f32) * 2 - 1) * 0.06;
    for (b_d_f) |*v| v.* = (rnd.float(f32) * 2 - 1) * 0.06;

    const a_g_arr = try host_side.made(mlx.mlx_array_new_data(a_g_f.ptr, &[_]c_int{ r0, hidden }, 2, .float32));
    defer _ = mlx.mlx_array_free(a_g_arr);
    const a_u_arr = try host_side.made(mlx.mlx_array_new_data(a_u_f.ptr, &[_]c_int{ r1, hidden }, 2, .float32));
    defer _ = mlx.mlx_array_free(a_u_arr);
    const a_gu_arr = try host_side.made(mlx.mlx_array_new_data(a_gu_f.ptr, &[_]c_int{ r0 + r1, hidden }, 2, .float32));
    defer _ = mlx.mlx_array_free(a_gu_arr);
    const a_d_arr = try host_side.made(mlx.mlx_array_new_data(a_d_f.ptr, &[_]c_int{ rd, inter }, 2, .float32));
    defer _ = mlx.mlx_array_free(a_d_arr);

    const b_g_f32 = try host_side.made(mlx.mlx_array_new_data(b_g_f.ptr, &[_]c_int{ r0, inter }, 2, .float32));
    defer _ = mlx.mlx_array_free(b_g_f32);
    const b_u_f32 = try host_side.made(mlx.mlx_array_new_data(b_u_f.ptr, &[_]c_int{ r1, inter }, 2, .float32));
    defer _ = mlx.mlx_array_free(b_u_f32);
    const b_d_f32 = try host_side.made(mlx.mlx_array_new_data(b_d_f.ptr, &[_]c_int{ rd, hidden }, 2, .float32));
    defer _ = mlx.mlx_array_free(b_d_f32);

    const b_g_bf_u16 = try alloc.alloc(u16, b_g_f.len);
    const b_u_bf_u16 = try alloc.alloc(u16, b_u_f.len);
    const b_d_bf_u16 = try alloc.alloc(u16, b_d_f.len);
    for (b_g_bf_u16, b_g_f) |*dst, v| dst.* = roundBf16(v);
    for (b_u_bf_u16, b_u_f) |*dst, v| dst.* = roundBf16(v);
    for (b_d_bf_u16, b_d_f) |*dst, v| dst.* = roundBf16(v);
    const b_g_bf16 = try host_side.made(mlx.mlx_array_new_data(b_g_bf_u16.ptr, &[_]c_int{ r0, inter }, 2, .bfloat16));
    defer _ = mlx.mlx_array_free(b_g_bf16);
    const b_u_bf16 = try host_side.made(mlx.mlx_array_new_data(b_u_bf_u16.ptr, &[_]c_int{ r1, inter }, 2, .bfloat16));
    defer _ = mlx.mlx_array_free(b_u_bf16);
    const b_d_bf16 = try host_side.made(mlx.mlx_array_new_data(b_d_bf_u16.ptr, &[_]c_int{ rd, hidden }, 2, .bfloat16));
    defer _ = mlx.mlx_array_free(b_d_bf16);

    const Case = struct {
        rows: usize,
        has_g: bool,
        has_u: bool,
        has_d: bool,
        stacked: bool,
        sushi: bool,
        bf16_w: bool,
        expand: bool,
        limit: c_int,
        out_dt: mlx.mlx_dtype = .float32,
    };
    const cases = [_]Case{
        // All site combinations at L=1 (.trainer, f32 weights, no expand)
        .{ .rows = 1, .has_g = true, .has_u = false, .has_d = false, .stacked = false, .sushi = false, .bf16_w = false, .expand = false, .limit = 7 },
        .{ .rows = 1, .has_g = false, .has_u = true, .has_d = false, .stacked = false, .sushi = false, .bf16_w = false, .expand = false, .limit = 7 },
        .{ .rows = 1, .has_g = false, .has_u = false, .has_d = true, .stacked = false, .sushi = false, .bf16_w = false, .expand = false, .limit = 7 },
        .{ .rows = 1, .has_g = true, .has_u = true, .has_d = true, .stacked = true, .sushi = false, .bf16_w = false, .expand = false, .limit = 7 },
        .{ .rows = 1, .has_g = true, .has_u = true, .has_d = true, .stacked = false, .sushi = false, .bf16_w = false, .expand = false, .limit = 7 },
        // .sushi rounding, bf16 weights, bf16 out_dt, post-SiLU & unclamped, expand
        .{ .rows = 1, .has_g = true, .has_u = true, .has_d = true, .stacked = true, .sushi = true, .bf16_w = true, .expand = false, .limit = 7, .out_dt = .bfloat16 },
        .{ .rows = 1, .has_g = true, .has_u = true, .has_d = true, .stacked = true, .sushi = false, .bf16_w = false, .expand = true, .limit = 7 },
        .{ .rows = 1, .has_g = true, .has_u = true, .has_d = true, .stacked = true, .sushi = true, .bf16_w = true, .expand = true, .limit = -7 },
        .{ .rows = 1, .has_g = true, .has_u = true, .has_d = true, .stacked = true, .sushi = false, .bf16_w = false, .expand = true, .limit = 0 },
        // Multi-row decode L = 2, 4, 8, 16 (both expand and non-expand; L>=4 also exercises shared_nax!)
        .{ .rows = 2, .has_g = true, .has_u = true, .has_d = true, .stacked = true, .sushi = false, .bf16_w = false, .expand = true, .limit = 7 },
        .{ .rows = 4, .has_g = true, .has_u = true, .has_d = true, .stacked = true, .sushi = false, .bf16_w = false, .expand = true, .limit = 7 },
        .{ .rows = 4, .has_g = true, .has_u = true, .has_d = true, .stacked = true, .sushi = true, .bf16_w = true, .expand = false, .limit = 7 },
        .{ .rows = 8, .has_g = true, .has_u = true, .has_d = true, .stacked = true, .sushi = false, .bf16_w = true, .expand = true, .limit = 7 },
        .{ .rows = 16, .has_g = true, .has_u = true, .has_d = true, .stacked = true, .sushi = true, .bf16_w = false, .expand = true, .limit = 7 },
    };

    for (cases, 0..) |cs, ci| {
        try f.redraw(alloc, cs.rows, 400, null, 0xC400 + ci * 13);
        const xb = try rg.cast(s, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(xb);
        const r: c_int = @intCast(cs.rows);
        const zeros = try rg.zeroSlots(cs.rows);

        const mid_gu = try loraDownTestMatmul(s, xb, a_gu_arr);
        defer _ = mlx.mlx_array_free(mid_gu);
        const mid_g = try loraDownTestMatmul(s, xb, a_g_arr);
        defer _ = mlx.mlx_array_free(mid_g);
        const mid_u = try loraDownTestMatmul(s, xb, a_u_arr);
        defer _ = mlx.mlx_array_free(mid_u);

        const bg_w = if (cs.bf16_w) b_g_bf16 else b_g_f32;
        const bu_w = if (cs.bf16_w) b_u_bf16 else b_u_f32;
        const bd_w = if (cs.bf16_w) b_d_bf16 else b_d_f32;
        const sl: rg.SharedLora = .{
            .mid_g = if (cs.has_g) (if (cs.stacked) mid_gu else mid_g) else null,
            .mid_u = if (cs.has_u) (if (cs.stacked) mid_gu else mid_u) else null,
            .b_g = if (cs.has_g) bg_w else null,
            .b_u = if (cs.has_u) bu_w else null,
            .scale_g = if (cs.has_g) 0.5 else 0.0,
            .scale_u = if (cs.has_u) 0.75 else 0.0,
            .sushi_g = cs.sushi,
            .sushi_u = cs.sushi,
            .mg_off = if (cs.has_g) 0 else -1,
            .mu_off = if (cs.has_u) (if (cs.stacked) @as(c_int, r0) else 0) else 999999,
            .a_t_down = if (cs.has_d) a_d_arr else null,
            .b_down = if (cs.has_d) bd_w else null,
            .scale_down = if (cs.has_d) 0.6 else 0.0,
            .sushi_down = cs.sushi,
            .down_fn = loraDownTestMatmulCb,
        };

        var xa: mlx.mlx_array = .{ .ctx = null };
        defer if (xa.ctx != null) {
            _ = mlx.mlx_array_free(xa);
        };
        var pa: mlx.mlx_array = .{ .ctx = null };
        defer if (pa.ctx != null) {
            _ = mlx.mlx_array_free(pa);
        };
        var ca: mlx.mlx_array = .{ .ctx = null };
        defer if (ca.ctx != null) {
            _ = mlx.mlx_array_free(ca);
        };
        var epi: ?rg.StreamExpand = null;
        if (cs.expand) {
            const xs = try alloc.alloc(u16, cs.rows * 4 * hidden);
            for (xs) |*v| v.* = roundBf16((rnd.float(f32) * 2 - 1) * 20);
            const post = try alloc.alloc(f32, cs.rows * 4);
            for (post) |*v| v.* = rnd.float(f32) * 1.3;
            const comb = try alloc.alloc(f32, cs.rows * 16);
            for (comb) |*v| v.* = rnd.float(f32);
            xa = try host_side.made(mlx.mlx_array_new_data(xs.ptr, &[_]c_int{ r, 4, hidden }, 3, .bfloat16));
            pa = try host_side.made(mlx.mlx_array_new_data(post.ptr, &[_]c_int{ r, 4 }, 2, .float32));
            ca = try host_side.made(mlx.mlx_array_new_data(comb.ptr, &[_]c_int{ r, 4, 4 }, 3, .float32));
            epi = .{ .x = xa, .post = pa, .comb = ca };
        }

        // 1. Exact unfused reference (shared_nax_off = true sum order):
        //    shared gate/up via prepareIndexed + indexedPairCoopF16 + finishIndexedAs(f32)
        //    -> exact host LoRA + clamped SwiGLU -> bf16 sact -> shared down -> exact host down LoRA -> bf16 sy
        //    -> moeDecodeClampedWith(..., sy, ..., expand).
        kernels.setDecodeParams(se.dec);
        const pg = try kernels.prepareIndexed(s, xb, se.bank.gate.suh, zeros);
        defer _ = mlx.mlx_array_free(pg);
        const pu = try kernels.prepareIndexed(s, xb, se.bank.up.suh, zeros);
        defer _ = mlx.mlx_array_free(pu);
        const spair = (try kernels.indexedPairCoopF16(s, pg, pu, se.bank.gate.trellis, se.bank.up.trellis, zeros)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(spair[0]);
        defer _ = mlx.mlx_array_free(spair[1]);
        const bg_arr = try kernels.finishIndexedAs(s, spair[0], se.bank.gate.svh, zeros, .float32);
        defer _ = mlx.mlx_array_free(bg_arr);
        const bu_arr = try kernels.finishIndexedAs(s, spair[1], se.bank.up.svh, zeros, .float32);
        defer _ = mlx.mlx_array_free(bu_arr);

        var c_bg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c_bg);
        var c_bu = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c_bu);
        var c_mg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c_mg);
        var c_mu = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c_mu);
        const bg_s = std.mem.bytesAsSlice(f32, try bytesOf(s, bg_arr, &c_bg));
        const bu_s = std.mem.bytesAsSlice(f32, try bytesOf(s, bu_arr, &c_bu));
        const mg_s = std.mem.bytesAsSlice(f32, try bytesOf(s, if (cs.stacked) mid_gu else mid_g, &c_mg));
        const mu_s = std.mem.bytesAsSlice(f32, try bytesOf(s, if (cs.stacked) mid_gu else mid_u, &c_mu));

        const sact_u16 = try alloc.alloc(u16, cs.rows * inter);
        const mg_stride: usize = if (cs.stacked) r0 + r1 else r0;
        const mu_stride: usize = if (cs.stacked) r0 + r1 else r1;
        const mu_off: usize = if (cs.stacked) r0 else 0;
        for (0..cs.rows) |row| {
            for (0..inter) |col| {
                var ag: f32 = 0;
                if (cs.has_g) {
                    for (0..r0) |k| {
                        const bw = if (cs.bf16_w) bf16ToF32(b_g_bf_u16[k * inter + col]) else b_g_f[k * inter + col];
                        ag += mg_s[row * mg_stride + k] * bw;
                    }
                }
                var au: f32 = 0;
                if (cs.has_u) {
                    for (0..r1) |k| {
                        const bw = if (cs.bf16_w) bf16ToF32(b_u_bf_u16[k * inter + col]) else b_u_f[k * inter + col];
                        au += mu_s[row * mu_stride + mu_off + k] * bw;
                    }
                }
                var g = hostLoraAddRoundBf16(bg_s[row * inter + col], sl.scale_g * ag, cs.has_g, cs.sushi);
                var u = hostLoraAddRoundBf16(bu_s[row * inter + col], sl.scale_u * au, cs.has_u, cs.sushi);
                if (cs.limit > 0) {
                    const lim: f32 = @floatFromInt(cs.limit);
                    g = @min(g, lim);
                    u = std.math.clamp(u, -lim, lim);
                }
                var silu = g * hostSigmoidF32(g);
                if (cs.limit < 0) {
                    const plim: f32 = @floatFromInt(@abs(cs.limit));
                    silu = @min(silu, plim);
                    u = std.math.clamp(u, -plim, plim);
                }
                sact_u16[row * inter + col] = roundBf16(silu * u);
            }
        }
        const sact_arr = try host_side.made(mlx.mlx_array_new_data(sact_u16.ptr, &[_]c_int{ r, inter }, 2, .bfloat16));
        defer _ = mlx.mlx_array_free(sact_arr);
        const pd = try kernels.prepareIndexed(s, sact_arr, se.bank.down.suh, zeros);
        defer _ = mlx.mlx_array_free(pd);
        const sdn = try kernels.indexedGemvCoopF16(s, pd, se.bank.down.trellis, zeros);
        defer _ = mlx.mlx_array_free(sdn);
        const bd_arr = try kernels.finishIndexedAs(s, sdn, se.bank.down.svh, zeros, .float32);
        defer _ = mlx.mlx_array_free(bd_arr);
        var c_bd = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c_bd);
        const bd_s = std.mem.bytesAsSlice(f32, try bytesOf(s, bd_arr, &c_bd));

        const md_arr = try loraDownTestMatmul(s, sact_arr, a_d_arr);
        defer _ = mlx.mlx_array_free(md_arr);
        var c_md = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c_md);
        const md_s = std.mem.bytesAsSlice(f32, try bytesOf(s, md_arr, &c_md));

        const sy_u16 = try alloc.alloc(u16, cs.rows * hidden);
        for (0..cs.rows) |row| {
            for (0..hidden) |col| {
                var ad: f32 = 0;
                if (cs.has_d) {
                    for (0..rd) |k| {
                        const bw = if (cs.bf16_w) bf16ToF32(b_d_bf_u16[k * hidden + col]) else b_d_f[k * hidden + col];
                        ad += md_s[row * rd + k] * bw;
                    }
                }
                sy_u16[row * hidden + col] = roundBf16(hostLoraAddRoundBf16(bd_s[row * hidden + col], sl.scale_down * ad, cs.has_d, cs.sushi));
            }
        }
        const sy_arr = try host_side.made(mlx.mlx_array_new_data(sy_u16.ptr, &[_]c_int{ r, hidden }, 2, .bfloat16));
        defer _ = mlx.mlx_array_free(sy_arr);

        kernels.setDecodeParams(dec);
        const want_f32 = try rg.moeDecodeClampedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, sy_arr, null, cs.limit, .{
            .expand = epi,
            .routed_nax_off = true,
        });
        defer _ = mlx.mlx_array_free(want_f32);
        const want_raw = if (!cs.expand and cs.out_dt == .bfloat16) try rg.cast(s, want_f32, .bfloat16) else want_f32;
        defer if (!cs.expand and cs.out_dt == .bfloat16) {
            _ = mlx.mlx_array_free(want_raw);
        };

        // 2. Shared-folded LoRA with shared_nax_off = true -> MUST be 0-ULP bit-exact to unfused ref!
        //    Also verify `opts.keep != null` is rejected when `shared_lora` is active.
        if (ci == 3) {
            var kept: rg.Kept = .{};
            defer kept.deinit();
            kernels.setDecodeParams(dec);
            try t.expectEqual(@as(?mlx.mlx_array, null), try rg.moeDecodeClampedSharedFusedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), cs.out_dt, se, cs.limit, .{
                .expand = epi,
                .keep = &kept,
                .shared_nax_off = true,
                .shared_lora = sl,
            }));
        }
        kernels.setDecodeParams(dec);
        const got_exact = (try rg.moeDecodeClampedSharedFusedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), cs.out_dt, se, cs.limit, .{
            .expand = epi,
            .shared_nax_off = true,
            .shared_lora = sl,
        })) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got_exact);

        var cw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cw);
        var cg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cg);
        const pair_b = try bytesPair(s, want_raw, got_exact, &cw, &cg);
        try t.expectEqualSlices(u8, pair_b[0], pair_b[1]);

        // 3. Re-running with same config compiles 0 late PSOs.
        const p_before = mlx.engine.pipelinesMade().count;
        const got_repeat = (try rg.moeDecodeClampedSharedFusedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), cs.out_dt, se, cs.limit, .{
            .expand = epi,
            .shared_nax_off = true,
            .shared_lora = sl,
        })) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got_repeat);
        try mlx.check(mlx.mlx_array_eval(got_repeat));
        try t.expectEqual(p_before, mlx.engine.pipelinesMade().count);

        // 4. Shared-folded LoRA with shared_nax enabled (default): exact at L<=2, tight tolerance at L>=3 (f32 NAX sum order).
        kernels.setDecodeParams(dec);
        const got_nax = (try rg.moeDecodeClampedSharedFusedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), cs.out_dt, se, cs.limit, .{
            .expand = epi,
            .shared_nax_off = false,
            .shared_lora = sl,
        })) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got_nax);
        if (!rg.sharedNaxActive(r, &f.rb, se) and !rg.sharedSmatActive(r, &f.rb, se)) {
            var c_nax = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_nax);
            try t.expectEqualSlices(u8, pair_b[0], try bytesOf(s, got_nax, &c_nax));
        } else {
            var ref_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_f);
            var nax_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nax_f);
            try mlx.check(mlx.mlx_astype(&ref_f, want_raw, .float32, s));
            try mlx.check(mlx.mlx_astype(&nax_f, got_nax, .float32, s));
            const ev = mlx.mlx_vector_array_new_data(&.{ ref_f, nax_f }, 2);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            const wv = (mlx.mlx_array_data_float32(ref_f) orelse return error.Unreadable)[0..mlx.mlx_array_size(ref_f)];
            const gv = (mlx.mlx_array_data_float32(nax_f) orelse return error.Unreadable)[0..mlx.mlx_array_size(nax_f)];
            var max_diff: f32 = 0;
            var max_ref: f32 = 0;
            for (wv, gv) |a, b| {
                try t.expect(std.math.isFinite(b));
                max_diff = @max(max_diff, @abs(a - b));
                max_ref = @max(max_ref, @abs(a));
            }
            try t.expect(max_diff <= @max(@as(f32, 2e-2), max_ref * 1e-2));
        }
    }
}

test "exl3 rate groups: moeDecodeClampedSharedFusedWith shared_lora covers R > 128 multi-tile loops and REDUCE_LORA_STRIPED (5120, topk=6)" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    const prev_prep = rg.preparedForcePtr().*;
    defer rg.preparedForcePtr().* = prev_prep;
    rg.preparedForcePtr().* = true;

    const device = @import("sushi_device");
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 40, 40 } };
    const experts = [_]u32{ 5, 5 };

    // Part A: Large ranks (r0=40, r1=36, rd=136 > 128) across L=1 (non-NAX) and L=4 (NAX + S_DOWN_NSPLIT=4),
    // exercising multi-chunk `k0 += 32u` tiling in `fz_mid_lora`, `fz_mid_lora_snax`, and `reduce_fused_{shared,expand}_lora`.
    {
        const hidden: usize = 512;
        const inter: usize = 512;
        const topk: usize = 6;
        const r0: usize = 40;
        const r1: usize = 36;
        const rd: usize = 136;
        var f = try sharedLayer(alloc, s, hidden, inter, &rates, &experts, topk, 0xD110);
        defer f.deinit();
        var se = try sharedOf(&f);
        defer freeBank(&se.bank);
        if (device.current().has(.matrix_g17)) {
            try t.expect(rg.sharedNaxActive(4, &f.rb, se));
        }

        var prng = std.Random.DefaultPrng.init(0xD120);
        const rnd = prng.random();
        const a_gu_f = try alloc.alloc(f32, (r0 + r1) * hidden);
        const a_d_f = try alloc.alloc(f32, rd * inter);
        const b_g_f = try alloc.alloc(f32, r0 * inter);
        const b_u_f = try alloc.alloc(f32, r1 * inter);
        const b_d_f = try alloc.alloc(f32, rd * hidden);
        for (a_gu_f) |*v| v.* = (rnd.float(f32) * 2 - 1) * 0.02;
        for (a_d_f) |*v| v.* = (rnd.float(f32) * 2 - 1) * 0.02;
        for (b_g_f) |*v| v.* = (rnd.float(f32) * 2 - 1) * 0.02;
        for (b_u_f) |*v| v.* = (rnd.float(f32) * 2 - 1) * 0.02;
        for (b_d_f) |*v| v.* = (rnd.float(f32) * 2 - 1) * 0.02;

        const a_gu_arr = try host_side.made(mlx.mlx_array_new_data(a_gu_f.ptr, &[_]c_int{ r0 + r1, hidden }, 2, .float32));
        defer _ = mlx.mlx_array_free(a_gu_arr);
        const a_d_arr = try host_side.made(mlx.mlx_array_new_data(a_d_f.ptr, &[_]c_int{ rd, inter }, 2, .float32));
        defer _ = mlx.mlx_array_free(a_d_arr);
        const b_g_arr = try host_side.made(mlx.mlx_array_new_data(b_g_f.ptr, &[_]c_int{ r0, inter }, 2, .float32));
        defer _ = mlx.mlx_array_free(b_g_arr);
        const b_u_arr = try host_side.made(mlx.mlx_array_new_data(b_u_f.ptr, &[_]c_int{ r1, inter }, 2, .float32));
        defer _ = mlx.mlx_array_free(b_u_arr);
        const b_d_arr = try host_side.made(mlx.mlx_array_new_data(b_d_f.ptr, &[_]c_int{ rd, hidden }, 2, .float32));
        defer _ = mlx.mlx_array_free(b_d_arr);

        for ([_]struct { rows: usize, expand: bool }{
            .{ .rows = 1, .expand = false },
            .{ .rows = 4, .expand = false },
            .{ .rows = 4, .expand = true },
        }) |sub| {
            try f.redraw(alloc, sub.rows, 400, null, 0xD200 + sub.rows + @intFromBool(sub.expand));
            const xb = try rg.cast(s, f.x, .bfloat16);
            defer _ = mlx.mlx_array_free(xb);
            const r: c_int = @intCast(sub.rows);
            const zeros = try rg.zeroSlots(sub.rows);
            const mid_gu = try loraDownTestMatmul(s, xb, a_gu_arr);
            defer _ = mlx.mlx_array_free(mid_gu);

            var xa: mlx.mlx_array = .{ .ctx = null };
            defer if (xa.ctx != null) {
                _ = mlx.mlx_array_free(xa);
            };
            var pa: mlx.mlx_array = .{ .ctx = null };
            defer if (pa.ctx != null) {
                _ = mlx.mlx_array_free(pa);
            };
            var ca: mlx.mlx_array = .{ .ctx = null };
            defer if (ca.ctx != null) {
                _ = mlx.mlx_array_free(ca);
            };
            var epi: ?rg.StreamExpand = null;
            if (sub.expand) {
                const xs = try alloc.alloc(u16, sub.rows * 4 * hidden);
                for (xs) |*v| v.* = roundBf16((rnd.float(f32) * 2 - 1) * 10);
                const post = try alloc.alloc(f32, sub.rows * 4);
                for (post) |*v| v.* = rnd.float(f32) * 1.1;
                const comb = try alloc.alloc(f32, sub.rows * 16);
                for (comb) |*v| v.* = rnd.float(f32);
                xa = try host_side.made(mlx.mlx_array_new_data(xs.ptr, &[_]c_int{ r, 4, hidden }, 3, .bfloat16));
                pa = try host_side.made(mlx.mlx_array_new_data(post.ptr, &[_]c_int{ r, 4 }, 2, .float32));
                ca = try host_side.made(mlx.mlx_array_new_data(comb.ptr, &[_]c_int{ r, 4, 4 }, 3, .float32));
                epi = .{ .x = xa, .post = pa, .comb = ca };
            }

            const sl: rg.SharedLora = .{
                .mid_g = mid_gu,
                .mid_u = mid_gu,
                .b_g = b_g_arr,
                .b_u = b_u_arr,
                .scale_g = 0.5,
                .scale_u = 0.75,
                .mg_off = 0,
                .mu_off = r0,
                .a_t_down = a_d_arr,
                .b_down = b_d_arr,
                .scale_down = 0.6,
                .down_fn = loraDownTestMatmulCb,
            };

            // Exact host unfused reference (non-NAX).
            kernels.setDecodeParams(se.dec);
            const pg = try kernels.prepareIndexed(s, xb, se.bank.gate.suh, zeros);
            defer _ = mlx.mlx_array_free(pg);
            const pu = try kernels.prepareIndexed(s, xb, se.bank.up.suh, zeros);
            defer _ = mlx.mlx_array_free(pu);
            const spair = (try kernels.indexedPairCoopF16(s, pg, pu, se.bank.gate.trellis, se.bank.up.trellis, zeros)) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(spair[0]);
            defer _ = mlx.mlx_array_free(spair[1]);
            const bg_arr = try kernels.finishIndexedAs(s, spair[0], se.bank.gate.svh, zeros, .float32);
            defer _ = mlx.mlx_array_free(bg_arr);
            const bu_arr = try kernels.finishIndexedAs(s, spair[1], se.bank.up.svh, zeros, .float32);
            defer _ = mlx.mlx_array_free(bu_arr);
            var c_bg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_bg);
            var c_bu = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_bu);
            var c_mg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_mg);
            const bg_s = std.mem.bytesAsSlice(f32, try bytesOf(s, bg_arr, &c_bg));
            const bu_s = std.mem.bytesAsSlice(f32, try bytesOf(s, bu_arr, &c_bu));
            const mg_s = std.mem.bytesAsSlice(f32, try bytesOf(s, mid_gu, &c_mg));
            const sact_u16 = try alloc.alloc(u16, sub.rows * inter);
            for (0..sub.rows) |row| {
                for (0..inter) |col| {
                    var ag: f32 = 0;
                    for (0..r0) |k| ag += mg_s[row * (r0 + r1) + k] * b_g_f[k * inter + col];
                    var au: f32 = 0;
                    for (0..r1) |k| au += mg_s[row * (r0 + r1) + r0 + k] * b_u_f[k * inter + col];
                    const g = @min(hostLoraAddRoundBf16(bg_s[row * inter + col], 0.5 * ag, true, false), @as(f32, 7.0));
                    const u = std.math.clamp(hostLoraAddRoundBf16(bu_s[row * inter + col], 0.75 * au, true, false), @as(f32, -7.0), @as(f32, 7.0));
                    sact_u16[row * inter + col] = roundBf16((g * hostSigmoidF32(g)) * u);
                }
            }
            const sact_arr = try host_side.made(mlx.mlx_array_new_data(sact_u16.ptr, &[_]c_int{ r, inter }, 2, .bfloat16));
            defer _ = mlx.mlx_array_free(sact_arr);
            const pd = try kernels.prepareIndexed(s, sact_arr, se.bank.down.suh, zeros);
            defer _ = mlx.mlx_array_free(pd);
            const sdn = try kernels.indexedGemvCoopF16(s, pd, se.bank.down.trellis, zeros);
            defer _ = mlx.mlx_array_free(sdn);
            const bd_arr = try kernels.finishIndexedAs(s, sdn, se.bank.down.svh, zeros, .float32);
            defer _ = mlx.mlx_array_free(bd_arr);
            var c_bd = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_bd);
            const bd_s = std.mem.bytesAsSlice(f32, try bytesOf(s, bd_arr, &c_bd));
            const md_arr = try loraDownTestMatmul(s, sact_arr, a_d_arr);
            defer _ = mlx.mlx_array_free(md_arr);
            var c_md = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_md);
            const md_s = std.mem.bytesAsSlice(f32, try bytesOf(s, md_arr, &c_md));
            const sy_u16 = try alloc.alloc(u16, sub.rows * hidden);
            for (0..sub.rows) |row| {
                for (0..hidden) |col| {
                    var ad: f32 = 0;
                    for (0..rd) |k| ad += md_s[row * rd + k] * b_d_f[k * hidden + col];
                    sy_u16[row * hidden + col] = roundBf16(hostLoraAddRoundBf16(bd_s[row * hidden + col], 0.6 * ad, true, false));
                }
            }
            const sy_arr = try host_side.made(mlx.mlx_array_new_data(sy_u16.ptr, &[_]c_int{ r, hidden }, 2, .bfloat16));
            defer _ = mlx.mlx_array_free(sy_arr);

            kernels.setDecodeParams(dec);
            const want = try rg.moeDecodeClampedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, sy_arr, null, 7, .{
                .expand = epi,
                .routed_nax_off = true,
            });
            defer _ = mlx.mlx_array_free(want);

            // 0-ULP bit-exact with shared_nax_off = true across R=40/36/136 multi-tile loops.
            kernels.setDecodeParams(dec);
            const got_exact = (try rg.moeDecodeClampedSharedFusedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, 7, .{
                .expand = epi,
                .shared_nax_off = true,
                .shared_lora = sl,
            })) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(got_exact);
            var cw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cw);
            var cg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cg);
            const pair_b = try bytesPair(s, want, got_exact, &cw, &cg);
            try t.expectEqualSlices(u8, pair_b[0], pair_b[1]);

            // NAX path (`fz_mid_lora_snax` + `SI=f32 / S_DOWN_NSPLIT=4`) at rows=4.
            if (sub.rows >= 4) {
                kernels.setDecodeParams(dec);
                const got_nax = (try rg.moeDecodeClampedSharedFusedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, 7, .{
                    .expand = epi,
                    .shared_nax_off = false,
                    .shared_lora = sl,
                })) orelse return error.TestUnexpectedResult;
                defer _ = mlx.mlx_array_free(got_nax);
                var ref_f = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ref_f);
                var nax_f = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(nax_f);
                try mlx.check(mlx.mlx_astype(&ref_f, want, .float32, s));
                try mlx.check(mlx.mlx_astype(&nax_f, got_nax, .float32, s));
                const ev = mlx.mlx_vector_array_new_data(&.{ ref_f, nax_f }, 2);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
                const wv = (mlx.mlx_array_data_float32(ref_f) orelse return error.Unreadable)[0..mlx.mlx_array_size(ref_f)];
                const gv = (mlx.mlx_array_data_float32(nax_f) orelse return error.Unreadable)[0..mlx.mlx_array_size(nax_f)];
                var max_diff: f32 = 0;
                var max_ref: f32 = 0;
                for (wv, gv) |a, b| {
                    try t.expect(std.math.isFinite(b));
                    max_diff = @max(max_diff, @abs(a - b));
                    max_ref = @max(max_ref, @abs(a));
                }
                try t.expect(max_diff <= @max(@as(f32, 2e-2), max_ref * 1e-2));
            }
        }
    }

    // Part B: `REDUCE_LORA_STRIPED` (`ODIM=5120, TOPK=6, expand=false`) with multi-tile `rd=40` across
    // `rows=1` (`S_DOWN_NSPLIT=1`) and `rows=4` (`S_DOWN_NSPLIT=4` on NAX).
    {
        const hidden: usize = 5120;
        const inter: usize = 512;
        const topk: usize = 6;
        const r0: usize = 8;
        const r1: usize = 8;
        const rd: usize = 40;
        const s_rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 40, 40 } };
        const s_experts = [_]u32{ 4, 4 };
        var f = try sharedLayer(alloc, s, hidden, inter, &s_rates, &s_experts, topk, 0xD310);
        defer f.deinit();
        var se = try sharedOf(&f);
        defer freeBank(&se.bank);
        if (device.current().has(.matrix_g17)) {
            try t.expect(rg.sharedNaxActive(4, &f.rb, se));
        }

        var prng = std.Random.DefaultPrng.init(0xD320);
        const rnd = prng.random();
        const a_gu_f = try alloc.alloc(f32, (r0 + r1) * hidden);
        const a_d_f = try alloc.alloc(f32, rd * inter);
        const b_g_f = try alloc.alloc(f32, r0 * inter);
        const b_u_f = try alloc.alloc(f32, r1 * inter);
        const b_d_f = try alloc.alloc(f32, rd * hidden);
        for (a_gu_f) |*v| v.* = (rnd.float(f32) * 2 - 1) * 0.01;
        for (a_d_f) |*v| v.* = (rnd.float(f32) * 2 - 1) * 0.02;
        for (b_g_f) |*v| v.* = (rnd.float(f32) * 2 - 1) * 0.02;
        for (b_u_f) |*v| v.* = (rnd.float(f32) * 2 - 1) * 0.02;
        for (b_d_f) |*v| v.* = (rnd.float(f32) * 2 - 1) * 0.02;

        const a_gu_arr = try host_side.made(mlx.mlx_array_new_data(a_gu_f.ptr, &[_]c_int{ r0 + r1, hidden }, 2, .float32));
        defer _ = mlx.mlx_array_free(a_gu_arr);
        const a_d_arr = try host_side.made(mlx.mlx_array_new_data(a_d_f.ptr, &[_]c_int{ rd, inter }, 2, .float32));
        defer _ = mlx.mlx_array_free(a_d_arr);
        const b_g_arr = try host_side.made(mlx.mlx_array_new_data(b_g_f.ptr, &[_]c_int{ r0, inter }, 2, .float32));
        defer _ = mlx.mlx_array_free(b_g_arr);
        const b_u_arr = try host_side.made(mlx.mlx_array_new_data(b_u_f.ptr, &[_]c_int{ r1, inter }, 2, .float32));
        defer _ = mlx.mlx_array_free(b_u_arr);
        const b_d_arr = try host_side.made(mlx.mlx_array_new_data(b_d_f.ptr, &[_]c_int{ rd, hidden }, 2, .float32));
        defer _ = mlx.mlx_array_free(b_d_arr);

        for ([_]usize{ 1, 4 }) |rows| {
            const r: c_int = @intCast(rows);
            try f.redraw(alloc, rows, 400, null, 0xD311 + rows);
            const xb = try rg.cast(s, f.x, .bfloat16);
            defer _ = mlx.mlx_array_free(xb);
            const zeros = try rg.zeroSlots(rows);

            const mid_gu = try loraDownTestMatmul(s, xb, a_gu_arr);
            defer _ = mlx.mlx_array_free(mid_gu);
            const sl: rg.SharedLora = .{
                .mid_g = mid_gu,
                .mid_u = mid_gu,
                .b_g = b_g_arr,
                .b_u = b_u_arr,
                .scale_g = 0.5,
                .scale_u = 0.75,
                .mg_off = 0,
                .mu_off = r0,
                .a_t_down = a_d_arr,
                .b_down = b_d_arr,
                .scale_down = 0.6,
                .down_fn = loraDownTestMatmulCb,
            };

            kernels.setDecodeParams(se.dec);
            const pg = try kernels.prepareIndexed(s, xb, se.bank.gate.suh, zeros);
            defer _ = mlx.mlx_array_free(pg);
            const pu = try kernels.prepareIndexed(s, xb, se.bank.up.suh, zeros);
            defer _ = mlx.mlx_array_free(pu);
            const spair = (try kernels.indexedPairCoopF16(s, pg, pu, se.bank.gate.trellis, se.bank.up.trellis, zeros)) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(spair[0]);
            defer _ = mlx.mlx_array_free(spair[1]);
            const bg_arr = try kernels.finishIndexedAs(s, spair[0], se.bank.gate.svh, zeros, .float32);
            defer _ = mlx.mlx_array_free(bg_arr);
            const bu_arr = try kernels.finishIndexedAs(s, spair[1], se.bank.up.svh, zeros, .float32);
            defer _ = mlx.mlx_array_free(bu_arr);
            var c_bg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_bg);
            var c_bu = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_bu);
            var c_mg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_mg);
            const bg_s = std.mem.bytesAsSlice(f32, try bytesOf(s, bg_arr, &c_bg));
            const bu_s = std.mem.bytesAsSlice(f32, try bytesOf(s, bu_arr, &c_bu));
            const mg_s = std.mem.bytesAsSlice(f32, try bytesOf(s, mid_gu, &c_mg));
            const sact_u16 = try alloc.alloc(u16, rows * inter);
            for (0..rows) |row| {
                for (0..inter) |col| {
                    var ag: f32 = 0;
                    for (0..r0) |k| ag += mg_s[row * (r0 + r1) + k] * b_g_f[k * inter + col];
                    var au: f32 = 0;
                    for (0..r1) |k| au += mg_s[row * (r0 + r1) + r0 + k] * b_u_f[k * inter + col];
                    const g = @min(hostLoraAddRoundBf16(bg_s[row * inter + col], 0.5 * ag, true, false), @as(f32, 7.0));
                    const u = std.math.clamp(hostLoraAddRoundBf16(bu_s[row * inter + col], 0.75 * au, true, false), @as(f32, -7.0), @as(f32, 7.0));
                    sact_u16[row * inter + col] = roundBf16((g * hostSigmoidF32(g)) * u);
                }
            }
            const sact_arr = try host_side.made(mlx.mlx_array_new_data(sact_u16.ptr, &[_]c_int{ r, inter }, 2, .bfloat16));
            defer _ = mlx.mlx_array_free(sact_arr);
            const pd = try kernels.prepareIndexed(s, sact_arr, se.bank.down.suh, zeros);
            defer _ = mlx.mlx_array_free(pd);
            const sdn = try kernels.indexedGemvCoopF16(s, pd, se.bank.down.trellis, zeros);
            defer _ = mlx.mlx_array_free(sdn);
            const bd_arr = try kernels.finishIndexedAs(s, sdn, se.bank.down.svh, zeros, .float32);
            defer _ = mlx.mlx_array_free(bd_arr);
            var c_bd = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_bd);
            const bd_s = std.mem.bytesAsSlice(f32, try bytesOf(s, bd_arr, &c_bd));
            const md_arr = try loraDownTestMatmul(s, sact_arr, a_d_arr);
            defer _ = mlx.mlx_array_free(md_arr);
            var c_md = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_md);
            const md_s = std.mem.bytesAsSlice(f32, try bytesOf(s, md_arr, &c_md));
            const sy_u16 = try alloc.alloc(u16, rows * hidden);
            for (0..rows) |row| {
                for (0..hidden) |col| {
                    var ad: f32 = 0;
                    for (0..rd) |k| ad += md_s[row * rd + k] * b_d_f[k * hidden + col];
                    sy_u16[row * hidden + col] = roundBf16(hostLoraAddRoundBf16(bd_s[row * hidden + col], 0.6 * ad, true, false));
                }
            }
            const sy_arr = try host_side.made(mlx.mlx_array_new_data(sy_u16.ptr, &[_]c_int{ r, hidden }, 2, .bfloat16));
            defer _ = mlx.mlx_array_free(sy_arr);

            kernels.setDecodeParams(dec);
            const want = try rg.moeDecodeClampedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, sy_arr, null, 7, .{ .routed_nax_off = true });
            defer _ = mlx.mlx_array_free(want);

            kernels.setDecodeParams(dec);
            const got = (try rg.moeDecodeClampedSharedFusedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, 7, .{
                .shared_nax_off = true,
                .shared_lora = sl,
            })) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(got);
            var cw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cw);
            var cg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cg);
            const pair_b = try bytesPair(s, want, got, &cw, &cg);
            try t.expectEqualSlices(u8, pair_b[0], pair_b[1]);

            // Repeat with identical config compiles 0 late PSOs.
            const p_before = mlx.engine.pipelinesMade().count;
            const got2 = (try rg.moeDecodeClampedSharedFusedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, 7, .{
                .shared_nax_off = true,
                .shared_lora = sl,
            })) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(got2);
            try mlx.check(mlx.mlx_array_eval(got2));
            try t.expectEqual(p_before, mlx.engine.pipelinesMade().count);

            // NAX path (`fz_mid_lora_snax` + `REDUCE_LORA_STRIPED` with `SI=f32 / S_DOWN_NSPLIT=4`) at rows=4.
            if (rows >= 4) {
                kernels.setDecodeParams(dec);
                const got_nax = (try rg.moeDecodeClampedSharedFusedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, 7, .{
                    .shared_nax_off = false,
                    .shared_lora = sl,
                })) orelse return error.TestUnexpectedResult;
                defer _ = mlx.mlx_array_free(got_nax);
                var ref_f = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ref_f);
                var nax_f = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(nax_f);
                try mlx.check(mlx.mlx_astype(&ref_f, want, .float32, s));
                try mlx.check(mlx.mlx_astype(&nax_f, got_nax, .float32, s));
                const ev = mlx.mlx_vector_array_new_data(&.{ ref_f, nax_f }, 2);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
                const wv = (mlx.mlx_array_data_float32(ref_f) orelse return error.Unreadable)[0..mlx.mlx_array_size(ref_f)];
                const gv = (mlx.mlx_array_data_float32(nax_f) orelse return error.Unreadable)[0..mlx.mlx_array_size(nax_f)];
                var max_diff: f32 = 0;
                var max_ref: f32 = 0;
                for (wv, gv) |a, b| {
                    try t.expect(std.math.isFinite(b));
                    max_diff = @max(max_diff, @abs(a - b));
                    max_ref = @max(max_ref, @abs(a));
                }
                try t.expect(max_diff <= @max(@as(f32, 2e-2), max_ref * 1e-2));

                // Repeat on NAX path compiles 0 late PSOs.
                const p_nax_before = mlx.engine.pipelinesMade().count;
                const got_nax2 = (try rg.moeDecodeClampedSharedFusedWith(s, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, 7, .{
                    .shared_nax_off = false,
                    .shared_lora = sl,
                })) orelse return error.TestUnexpectedResult;
                defer _ = mlx.mlx_array_free(got_nax2);
                try mlx.check(mlx.mlx_array_eval(got_nax2));
                try t.expectEqual(p_nax_before, mlx.engine.pipelinesMade().count);
            }
        }
    }
}

test "exl3 rate groups: 17..32 rows with shared and expand unlock sorted NAX (BF16/INT8) and group=4 SIMD parity with 0 late PSOs" {
    const t = std.testing;
    try mlx.requireGpu();
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const e = mlx.engine.stream();
    const scope = mlx.engine.enter(e);
    defer scope.end();

    defer kernels.setDecodeParams(.mul1);
    defer {
        rg.preparedForcePtr().* = null;
        rg.group_force = null;
        rg.routed_nax_off = false;
        kernels.int8MoeForcePtr().* = null;
    }

    const limit: c_int = 7;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    const rates = [_][3]u32{ .{ 40, 40, 40 }, .{ 48, 48, 48 }, .{ 56, 56, 56 } };
    const experts = [_]u32{ 4, 4, 4 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try Fixture.init(alloc, e, .{
        .hidden = 5120,
        .inter = 512,
        .rates = &rates,
        .experts = &experts,
        .rows = 1,
        .topk = 6,
        .banks = .{ 0.0126, 1.03, 0.0083, 1.009 },
        .x_scale = 20,
        .seed = 0x9400,
    });
    defer f.deinit();
    var tm = try rg.tileMajorCopy(e, &f.rb);
    defer tm.deinit();

    for ([_]usize{ 17, 24, 32 }) |rows| {
        try f.redraw(alloc, rows, 400, null, 0x9400 + rows);
        const xb = try rg.cast(e, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(xb);

        var prng = std.Random.DefaultPrng.init(0x9500 + rows);
        const rnd = prng.random();
        const sh_u16 = try alloc.alloc(u16, rows * 5120);
        for (sh_u16) |*v| v.* = @truncate(@as(u32, @bitCast((rnd.float(f32) - 0.5) * 0.2)) >> 16);
        const sh = try host_side.made(mlx.mlx_array_new_data(sh_u16.ptr, &[_]c_int{ @intCast(rows), 5120 }, 2, .bfloat16));
        defer _ = mlx.mlx_array_free(sh);

        const x1_u16 = try alloc.alloc(u16, rows * 4 * 5120);
        for (x1_u16) |*v| v.* = @truncate(@as(u32, @bitCast((rnd.float(f32) - 0.5) * 0.5)) >> 16);
        const post_f = try alloc.alloc(f32, rows * 4);
        for (post_f) |*v| v.* = 0.5 + rnd.float(f32) * 0.5;
        const comb_f = try alloc.alloc(f32, rows * 16);
        for (comb_f) |*v| v.* = (rnd.float(f32) - 0.5) * 0.5;
        const xa = try host_side.made(mlx.mlx_array_new_data(x1_u16.ptr, &[_]c_int{ @intCast(rows), 4, 5120 }, 3, .bfloat16));
        defer _ = mlx.mlx_array_free(xa);
        const pa = try host_side.made(mlx.mlx_array_new_data(post_f.ptr, &[_]c_int{ @intCast(rows), 4 }, 2, .float32));
        defer _ = mlx.mlx_array_free(pa);
        const ca = try host_side.made(mlx.mlx_array_new_data(comb_f.ptr, &[_]c_int{ @intCast(rows), 4, 4 }, 3, .float32));
        defer _ = mlx.mlx_array_free(ca);
        const epi: rg.StreamExpand = .{ .x = xa, .post = pa, .comb = ca };
        const epi_fp32: rg.StreamExpand = .{ .x = xa, .post = pa, .comb = ca, .fp32 = true };

        // 1. SIMD group=4 reference (routed_nax_off = true) for both shared-only and shared+expand (tf32 + fp32).
        kernels.setDecodeParams(dec);
        const calls_ref0 = rg.routed_nax_calls;
        const ref_sh = try rg.moeDecodeClampedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, sh, null, limit, .{ .routed_nax_off = true });
        defer _ = mlx.mlx_array_free(ref_sh);
        const ref_exp = try rg.moeDecodeClampedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, sh, null, limit, .{ .routed_nax_off = true, .expand = epi });
        defer _ = mlx.mlx_array_free(ref_exp);
        const ref_exp_fp32 = try rg.moeDecodeClampedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, sh, null, limit, .{ .routed_nax_off = true, .expand = epi_fp32 });
        defer _ = mlx.mlx_array_free(ref_exp_fp32);
        try mlx.check(mlx.mlx_array_eval(ref_sh));
        try mlx.check(mlx.mlx_array_eval(ref_exp));
        try mlx.check(mlx.mlx_array_eval(ref_exp_fp32));
        try t.expectEqual(calls_ref0, rg.routed_nax_calls);
        var cr_sh = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cr_sh);
        var cr_exp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cr_exp);
        var cr_exp_fp32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cr_exp_fp32);
        const ref_sh_f = try toF32(e, ref_sh, &cr_sh);
        const ref_exp_f = try toF32(e, ref_exp, &cr_exp);
        const ref_exp_fp32_f = try toF32(e, ref_exp_fp32, &cr_exp_fp32);

        // 2. Default Sorted BF16 NAX path (shared-only and shared+expand); rows 24 and 32 reuse
        //    the exact pipelines compiled at rows=17 with 0 late PSOs under seal.
        kernels.int8MoeForcePtr().* = false;
        kernels.setDecodeParams(dec);
        const seal_nax = rows > 17;
        if (seal_nax) mlx.engine.seal(true);
        defer if (seal_nax) mlx.engine.seal(false);
        const pipes_before_nax = mlx.engine.pipelinesMade().count;
        const calls0 = rg.routed_nax_calls;
        const got_sh = try rg.moeDecodeClampedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, sh, null, limit, .{});
        defer _ = mlx.mlx_array_free(got_sh);
        const got_exp = try rg.moeDecodeClampedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, sh, null, limit, .{ .expand = epi });
        defer _ = mlx.mlx_array_free(got_exp);
        const got_exp_fp32 = try rg.moeDecodeClampedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, sh, null, limit, .{ .expand = epi_fp32 });
        defer _ = mlx.mlx_array_free(got_exp_fp32);
        try mlx.check(mlx.mlx_array_eval(got_sh));
        try mlx.check(mlx.mlx_array_eval(got_exp));
        try mlx.check(mlx.mlx_array_eval(got_exp_fp32));
        try t.expectEqual(calls0 + 3, rg.routed_nax_calls);
        if (seal_nax) try t.expectEqual(pipes_before_nax, mlx.engine.pipelinesMade().count);
        var cg_sh = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cg_sh);
        var cg_exp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cg_exp);
        var cg_exp_fp32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cg_exp_fp32);
        try t.expect(relRms(try toF32(e, got_sh, &cg_sh), ref_sh_f) < 0.005);
        try t.expect(relRms(try toF32(e, got_exp, &cg_exp), ref_exp_f) < 0.005);
        try t.expect(relRms(try toF32(e, got_exp_fp32, &cg_exp_fp32), ref_exp_fp32_f) < 0.005);

        // 3. Sorted INT8 NAX path when int8MoE serves this codec/rates (shared-only & shared+expand, 0 late PSOs).
        kernels.int8MoeForcePtr().* = true;
        if (rg.rateGroupsInt8Serves(&tm, dec)) {
            const pipes_before_i8 = mlx.engine.pipelinesMade().count;
            const calls_i8 = rg.routed_nax_calls;
            const i8_sh = try rg.moeDecodeClampedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, sh, null, limit, .{});
            defer _ = mlx.mlx_array_free(i8_sh);
            const i8_exp = try rg.moeDecodeClampedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, sh, null, limit, .{ .expand = epi });
            defer _ = mlx.mlx_array_free(i8_exp);
            const i8_exp_fp32 = try rg.moeDecodeClampedWith(e, xb, &tm, f.slots, f.scores, f.topk(), .float32, sh, null, limit, .{ .expand = epi_fp32 });
            defer _ = mlx.mlx_array_free(i8_exp_fp32);
            try mlx.check(mlx.mlx_array_eval(i8_sh));
            try mlx.check(mlx.mlx_array_eval(i8_exp));
            try mlx.check(mlx.mlx_array_eval(i8_exp_fp32));
            try t.expectEqual(calls_i8 + 3, rg.routed_nax_calls);
            if (seal_nax) try t.expectEqual(pipes_before_i8, mlx.engine.pipelinesMade().count);
            var ci_sh = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ci_sh);
            var ci_exp = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ci_exp);
            var ci_exp_fp32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ci_exp_fp32);
            const err_i8_sh = relRms(try toF32(e, i8_sh, &ci_sh), ref_sh_f);
            const err_i8_exp = relRms(try toF32(e, i8_exp, &ci_exp), ref_exp_f);
            const err_i8_exp_fp32 = relRms(try toF32(e, i8_exp_fp32, &ci_exp_fp32), ref_exp_fp32_f);
            errdefer std.debug.print("int8 rows={d}: relRms sh={d} exp={d} fp32={d}\n", .{ rows, err_i8_sh, err_i8_exp, err_i8_exp_fp32 });
            // 2-stage int8 quantization (gate/up + SwiGLU + down) has ~6-7% synthetic relRms vs f16/bf16 SIMD,
            // while matching `moePrefillClamped + sh` tightly on the routed plane.
            try t.expect(err_i8_sh < 0.10);
            try t.expect(err_i8_exp < 0.10);
            try t.expect(err_i8_exp_fp32 < 0.10);
            if (!seal_nax) {
                const i8_pref = try rg.moePrefillEarlyTo(e, xb, &tm, f.slots, f.scores, f.topk(), limit, null, .float32);
                defer _ = mlx.mlx_array_free(i8_pref);
                var sh_f32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sh_f32);
                try mlx.check(mlx.mlx_astype(&sh_f32, sh, .float32, e));
                var want_i8_sh = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(want_i8_sh);
                try mlx.check(mlx.mlx_add(&want_i8_sh, i8_pref, sh_f32, e));
                var cw_i8 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cw_i8);
                try t.expect(relRms(try toF32(e, i8_sh, &ci_sh), try toF32(e, want_i8_sh, &cw_i8)) < 1e-5);
            }
        }
    }
}

fn bf16Bits(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

/// bf16 rows whose 128-blocks alternate between normal, pre-scaled (`max < 2^-99`), subnormal and all-zero.
fn mixedMagnitudeRows(s: mlx.mlx_stream, alloc: std.mem.Allocator, rows: usize, hidden: usize, seed: u64) !mlx.mlx_array {
    _ = s;
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const bits = try alloc.alloc(u16, rows * hidden);
    const scales = [_]f32{ 3.0, 400.0, 0x1.0p-104, 0x1.0p-125, 0.0, 0x1.0p-30 };
    for (0..rows) |r| for (0..hidden / 128) |b| {
        const scale = scales[(r * 7 + b * 3) % scales.len];
        for (0..128) |i| bits[r * hidden + b * 128 + i] = bf16Bits((rnd.float(f32) * 2 - 1) * scale);
    };
    return host_side.made(mlx.mlx_array_new_data(bits.ptr, &[_]c_int{ @intCast(rows), @intCast(hidden) }, 2, .bfloat16));
}

fn int8PrefillChain(s: mlx.mlx_stream, f: *const Fixture, rb: *const rg.Ragged, shared: ?rg.SharedExpert, xb: mlx.mlx_array) !mlx.mlx_array {
    if (shared) |se| return (try rg.moePrefillClampedSharedFused(s, xb, rb, f.slots, f.scores, f.topk(), 10, se)) orelse error.TestUnexpectedResult;
    return rg.moePrefillClamped(s, xb, rb, f.slots, f.scores, f.topk(), 10);
}

/// The INT8 prefill chain over `rb` three ways, which must agree to the byte: the strided prep/mid with the BN=32
/// GEMM, the vectorized prep/mid with it, and the vectorized prep/mid with the BN=64 GEMM; the FP16 chain differs.
fn int8PrefillArmsCase(s: mlx.mlx_stream, f: *const Fixture, rb: *const rg.Ragged, shared: ?rg.SharedExpert, xb: mlx.mlx_array) !void {
    const t = std.testing;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    // `xy`: the narrowing gate and up GEMMs run column tiles fastest, the threshold lowered to reach that arm here.
    const Arm = struct { int8: bool, fast: bool, bn64: bool, xy: bool };
    const arms = [_]Arm{
        .{ .int8 = true, .fast = false, .bn64 = false, .xy = false },
        .{ .int8 = true, .fast = true, .bn64 = false, .xy = false },
        .{ .int8 = true, .fast = true, .bn64 = true, .xy = false },
        .{ .int8 = true, .fast = true, .bn64 = true, .xy = true },
        .{ .int8 = false, .fast = true, .bn64 = false, .xy = false },
        .{ .int8 = false, .fast = true, .bn64 = false, .xy = true },
    };
    var outs: [arms.len]mlx.mlx_array = undefined;
    var made: usize = 0;
    defer for (outs[0..made]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const min_rows = kernels.gemm_xy_min_padded_rows;
    defer {
        kernels.gemm_xy_min_padded_rows = min_rows;
        kernels.shape_grid_override = null;
    }
    for (arms) |arm| {
        kernels.int8MoeForcePtr().* = arm.int8;
        kernels.prefill_fast_override = arm.fast;
        rg.int8_bn64_force = arm.bn64;
        kernels.shape_grid_override = arm.xy;
        kernels.gemm_xy_min_padded_rows = if (arm.xy) 0 else min_rows;
        kernels.setDecodeParams(dec);
        outs[made] = try int8PrefillChain(s, f, rb, shared, xb);
        made += 1;
    }
    kernels.prefill_fast_override = null;
    var sliced: mlx.mlx_array = .{};
    defer if (sliced.ctx != null) {
        _ = mlx.mlx_array_free(sliced);
    };
    const check_sliced = mlx.getShape(xb)[0] == 33 and rb.inter_lo != null;
    if (check_sliced) {
        const prev = bn128.moe_i8_bn128_force;
        defer bn128.moe_i8_bn128_force = prev;
        bn128.moe_i8_bn128_force = true;
        kernels.int8MoeForcePtr().* = true;
        const before = bn128.calls;
        sliced = try int8PrefillChain(s, f, rb, shared, xb);
        try t.expectEqual(before + 3 * @as(u64, rb.count), bn128.calls);
    }
    // Verify register-direct BM=32 BN=64 matches BN=32, 8-SG 64x64, and BM=16 BN=128 byte-for-byte.
    var out_bm32: mlx.mlx_array = .{};
    defer if (out_bm32.ctx != null) {
        _ = mlx.mlx_array_free(out_bm32);
    };
    {
        const prev_bm32 = bm32.force;
        const prev_bn64 = rg.int8_bn64_force;
        const prev_bn128 = bn128.moe_i8_bn128_force;
        defer {
            bm32.force = prev_bm32;
            rg.int8_bn64_force = prev_bn64;
            bn128.moe_i8_bn128_force = prev_bn128;
        }
        bm32.force = true;
        rg.int8_bn64_force = null;
        bn128.moe_i8_bn128_force = false;
        kernels.int8MoeForcePtr().* = true;
        const before_bm32 = bm32.calls;
        out_bm32 = try int8PrefillChain(s, f, rb, shared, xb);
        try t.expectEqual(before_bm32 + 3 * @as(u64, rb.count), bm32.calls);
    }
    // Evaluate all arms in ONE GPU sync before comparing bytes.
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    for (outs[0..made]) |o| try mlx.check(mlx.mlx_vector_array_append_value(ev, o));
    if (check_sliced) try mlx.check(mlx.mlx_vector_array_append_value(ev, sliced));
    try mlx.check(mlx.mlx_vector_array_append_value(ev, out_bm32));
    try mlx.check(mlx.mlx_eval(ev));

    var c: [arms.len]mlx.mlx_array = @splat(mlx.mlx_array_new());
    defer for (c) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const base = try bytesOf(s, outs[0], &c[0]);
    for (1..4) |i| try t.expectEqualSlices(u8, base, try bytesOf(s, outs[i], &c[i]));
    if (check_sliced) {
        var cs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cs);
        try t.expectEqualSlices(u8, base, try bytesOf(s, sliced, &cs));
    }
    {
        var c32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c32);
        try t.expectEqualSlices(u8, base, try bytesOf(s, out_bm32, &c32));
    }
    const f16_base = try bytesOf(s, outs[4], &c[4]);
    try t.expectEqualSlices(u8, f16_base, try bytesOf(s, outs[5], &c[5]));
    try t.expect(!std.mem.eql(u8, base, f16_base));
}

test "exl3 rate groups: INT8 routed prefill's vectorized prep/mid and BN=64 GEMM are byte-identical to the strided prep/mid and BN=32 GEMM, and f16 and INT8 gate/up GEMMs to themselves in either grid order, whole and as a tile slice, over normal, pre-scaled, subnormal and zero blocks" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    defer kernels.setDecodeParams(.mul1);
    defer {
        kernels.int8MoeForcePtr().* = null;
        kernels.prefill_fast_override = null;
        rg.int8_bn64_force = null;
    }
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 }, .{ 40, 40, 40 }, .{ 32, 26, 24 } };
    const experts = [_]u32{ 20, 12, 16, 8 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try sharedLayer(alloc, s, 512, 384, &rates, &experts, 6, 0xa8);
    defer f.deinit();
    var tm = try rg.tileMajorCopy(s, &f.rb);
    defer tm.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    var slice = tm;
    slice.inter_stride = tm.inter;
    slice.inter_lo = 128;
    slice.inter = 256;
    slice.meta = try tm.shardMeta(s, 128);
    defer _ = mlx.mlx_array_free(slice.meta);
    kernels.setDecodeParams(dec);
    kernels.int8MoeForcePtr().* = true;
    try t.expect(rg.rateGroupsInt8Serves(&tm, dec));
    try t.expect(rg.rateGroupsInt8Serves(&slice, dec));
    for ([_]usize{ 33, 600 }) |rows| {
        try f.redraw(alloc, rows, 400, null, 0xa8 + rows);
        const xb = try mixedMagnitudeRows(s, alloc, rows, 512, 0xb8 + rows);
        try int8PrefillArmsCase(s, &f, &tm, se, xb);
        try int8PrefillArmsCase(s, &f, &slice, null, xb);
    }
}

test "exl3 rate groups: prefill fast path parity across odd topk, odd rows, sentinels, multi-plane early, and resident inter_lo with poison" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.gemmNaxOn()) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    const prev_poison = mlx.engine.poison.bytePtr().*;
    defer {
        mlx.engine.poison.bytePtr().* = prev_poison;
        mlx.engine.enabled = prev_eng;
        side_cache.dropAll(1);
        kernels.setDecodeParams(.mul1);
        kernels.int8MoeForcePtr().* = null;
        kernels.prefill_fast_override = null;
        rg.int8_bn64_force = null;
    }
    mlx.engine.enabled = true;
    mlx.engine.poison.bytePtr().* = 0xFF;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const dec = exl3.Decode.tabled(.spec1, .w15);
    kernels.setDecodeParams(dec);
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 } };
    const experts = [_]u32{ 6, 6 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    // Test odd TOPK (3, 5) and boundary rows (31 < 32 slow arm, 32, 33, 35 fast arm) with sentinel slots & single-plane vs multi-plane (`early != null`).
    for ([_]usize{ 3, 5 }) |topk| {
        var f = try sharedLayer(alloc, s, 256, 256, &rates, &experts, topk, 0xc300 + topk);
        defer f.deinit();
        var tm = try rg.tileMajorCopy(s, &f.rb);
        defer tm.deinit();
        var se = try sharedOf(&f);
        defer freeBank(&se.bank);

        for ([_]usize{ 31, 32, 33, 35 }) |rows| {
            // Craft slots with sentinel picks (12 >= nexp) and zero-weight picks!
            const n = rows * topk;
            const sl = try alloc.alloc(u32, n);
            for (0..rows) |r| {
                for (0..topk) |k| {
                    sl[r * topk + k] = if ((r + k) % 7 == 0) 12 else @intCast((r * 3 + k * 5) % 12);
                }
            }
            try f.redraw(alloc, rows, 400, sl, 0xc400 + rows + topk);
            const xb = try mixedMagnitudeRows(s, alloc, rows, 256, 0xc500 + rows);

            for ([_]bool{ false, true }) |i8_moe| {
                kernels.int8MoeForcePtr().* = i8_moe;
                kernels.prefill_fast_override = false;
                const ref = (try rg.moePrefillSharedFusedEarlyTo(s, xb, &tm, f.slots, f.scores, @intCast(topk), 7, se, null, .bfloat16)).?;
                defer _ = mlx.mlx_array_free(ref);
                try mlx.check(mlx.mlx_array_eval(ref));

                // Single-plane fast path (`early == null`)
                kernels.prefill_fast_override = true;
                const got_single = (try rg.moePrefillSharedFusedEarlyTo(s, xb, &tm, f.slots, f.scores, @intCast(topk), 7, se, null, .bfloat16)).?;
                defer _ = mlx.mlx_array_free(got_single);
                try mlx.check(mlx.mlx_array_eval(got_single));

                // Multi-plane fast path (`early != null`, forces `gemmPlanes` to keep separate planes while still running fast prep/mid/reduce!)
                var early: rg.EarlyPlanes = .{};
                defer early.deinit();
                const got_multi = (try rg.moePrefillSharedFusedEarlyTo(s, xb, &tm, f.slots, f.scores, @intCast(topk), 7, se, &early, .bfloat16)).?;
                defer _ = mlx.mlx_array_free(got_multi);
                try mlx.check(mlx.mlx_array_eval(got_multi));

                const nel = rows * 256;
                const ref_u16 = (mlx.mlx_array_data_uint16(ref) orelse return error.Unreadable)[0..nel];
                const s_u16 = (mlx.mlx_array_data_uint16(got_single) orelse return error.Unreadable)[0..nel];
                const m_u16 = (mlx.mlx_array_data_uint16(got_multi) orelse return error.Unreadable)[0..nel];
                try t.expectEqualSlices(u16, ref_u16, s_u16);
                try t.expectEqualSlices(u16, ref_u16, m_u16);
            }
        }
    }
}

test "exl3 rate groups: 2048x512 c=4 uniform prepared+g2 holds 0-ULP parity and 0 late PSOs across rows 4..33" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer {
        mlx.engine.enabled = prev_eng;
        side_cache.dropAll(1);
        kernels.setDecodeParams(.mul1);
        kernels.prepared_mid_force = null;
        kernels.group_force = null;
        kernels.grouped_widest = 0;
    }
    mlx.engine.enabled = true;
    const e = mlx.engine.stream();
    const scope = mlx.engine.enter(e);
    defer scope.end();

    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    kernels.setDecodeParams(dec);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    // 24 experts exercises high multi-member collision density across 72..128 slots while matching
    // Qwen4-35B's exact 2048x512 topk=8 uniform decode policy (experts <= 256).
    const rates = [_][3]u32{.{ 48, 48, 48 }};
    const experts = [_]u32{24};
    var f = try sharedLayer(alloc, e, 2048, 512, &rates, &experts, 8, 0x9435);
    defer f.deinit();
    const g = f.rb.views[0].gate;
    const u = f.rb.views[0].up;
    const d = f.rb.views[0].down;

    var pipes_after_r9: u64 = 0;
    for ([_]usize{ 4, 9, 12, 16, 17, 20, 24, 32, 33 }) |rows| {
        try f.redraw(alloc, rows, 400, null, 0x9440 + rows);
        const xb = try rg.cast(e, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(xb);

        // Reference: legacy unprepared, ungrouped pair_gemv + down_fused path.
        kernels.prepared_mid_force = false;
        kernels.group_force = 0;
        const ref = try kernels.moeSwigluFused(e, xb, g.trellis, g.suh, g.svh, u.trellis, u.suh, u.svh, d.trellis, d.suh, d.svh, f.slots, f.scores, .bfloat16);
        defer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_array_eval(ref));

        // Default policy: rows=4 -> prepared_mid+g0; rows=9..32 -> prepared_mid+g2; rows=33 -> unprepared+g0.
        kernels.prepared_mid_force = null;
        kernels.group_force = null;
        kernels.grouped_widest = 0;
        const got = try kernels.moeSwigluFused(e, xb, g.trellis, g.suh, g.svh, u.trellis, u.suh, u.svh, d.trellis, d.suh, d.svh, f.slots, f.scores, .bfloat16);
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_array_eval(got));

        const want_g: c_int = if (rows >= 9 and rows <= 32) 2 else 0;
        try t.expectEqual(want_g, kernels.grouped_widest);

        if (rows == 9) {
            pipes_after_r9 = mlx.engine.pipelinesMade().count;
        } else if (rows > 9 and rows <= 32) {
            // Once rows=9 warms the grouped PSOs (threadgroups_per_grid.y, no NSLOTS FC), rows=12..32 compile 0 new PSOs.
            try t.expectEqual(pipes_after_r9, mlx.engine.pipelinesMade().count);
        }

        const nel = rows * 2048;
        const ref_u16 = (mlx.mlx_array_data_uint16(ref) orelse return error.Unreadable)[0..nel];
        const got_u16 = (mlx.mlx_array_data_uint16(got) orelse return error.Unreadable)[0..nel];
        try t.expectEqualSlices(u16, ref_u16, got_u16);
    }
}

test "exl3 rate groups: 2560x640 c=4 ragged prepared+g2 holds 0-ULP parity and 0 late PSOs across rows 4..33" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    defer {
        mlx.engine.enabled = prev_eng;
        side_cache.dropAll(1);
        kernels.setDecodeParams(.mul1);
        rg.preparedForcePtr().* = null;
        rg.group_force = null;
        kernels.grouped_widest = 0;
    }
    mlx.engine.enabled = true;
    const e = mlx.engine.stream();
    const scope = mlx.engine.enter(e);
    defer scope.end();

    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    kernels.setDecodeParams(dec);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    // 3 mixed-rate groups (40/48/56) matching Flash-Next 2560x640 topk=10 tile_major.
    const rates = [_][3]u32{ .{ 40, 40, 40 }, .{ 48, 48, 48 }, .{ 56, 56, 56 } };
    const experts = [_]u32{ 10, 10, 10 };
    var f = try sharedLayer(alloc, e, 2560, 640, &rates, &experts, 10, 0x38f0);
    defer f.deinit();
    var tm = try rg.tileMajorCopy(e, &f.rb);
    defer tm.deinit();

    var pipes_after_r9: u64 = 0;
    for ([_]usize{ 4, 9, 12, 16, 17, 20, 24, 32, 33 }) |rows| {
        try f.redraw(alloc, rows, 400, null, 0x38f1 + rows);
        const xb = try rg.cast(e, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(xb);

        // Reference: ungrouped prepared ragged decode (previous default for 2560x640).
        rg.group_force = 0;
        const ref = try rg.moeDecodeClampedWith(e, xb, &tm, f.slots, f.scores, 10, .bfloat16, null, null, 0, .{ .routed_nax_off = true });
        defer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_array_eval(ref));

        // Default policy: rows=4 -> g0; rows=9..32 -> g2; rows=33 -> g4.
        rg.group_force = null;
        kernels.grouped_widest = 0;
        const got = try rg.moeDecodeClampedWith(e, xb, &tm, f.slots, f.scores, 10, .bfloat16, null, null, 0, .{ .routed_nax_off = true });
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_array_eval(got));

        const want_g: c_int = if (rows >= 9 and rows <= 32) 2 else if (rows > 32) 4 else 0;
        try t.expectEqual(want_g, kernels.grouped_widest);

        if (rows == 9) {
            pipes_after_r9 = mlx.engine.pipelinesMade().count;
        } else if (rows > 9 and rows <= 32) {
            // Once rows=9 warms the grouped PSOs (threadgroups_per_grid.y, no NSLOTS FC), rows=12..32 compile 0 new PSOs.
            try t.expectEqual(pipes_after_r9, mlx.engine.pipelinesMade().count);
        }

        const nel = rows * 2560;
        const ref_u16 = (mlx.mlx_array_data_uint16(ref) orelse return error.Unreadable)[0..nel];
        const got_u16 = (mlx.mlx_array_data_uint16(got) orelse return error.Unreadable)[0..nel];
        try t.expectEqualSlices(u16, ref_u16, got_u16);
    }
}

test "exl3 ragged verify: serial bytes through 16, Cooler INT8 and FP16 NAX at 17..64 and SIMD fallback" {
    try checkWideVerify(true);
}

fn verifySlice(s: mlx.mlx_stream, a: mlx.mlx_array, row: c_int, count: c_int) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, a, &[_]c_int{ 0, row, 0 }, 3, &[_]c_int{ 1, row + count, mlx.getShape(a)[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    return out;
}

fn verifyMoe(comptime ragged: bool, s: mlx.mlx_stream, f: *const Fixture, x: mlx.mlx_array, ids: mlx.mlx_array, sc: mlx.mlx_array) !mlx.mlx_array {
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    if (ragged) return root.moeRagged(s, x, &f.rb, ids, sc, dec, true, null, null);
    return root.moe(s, x, f.banks[0], ids, sc, dec, true);
}

/// Use the same synthetic banks and checks for both public entry points.
pub fn checkWideVerify(comptime ragged: bool) !void {
    const t = std.testing;
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;
    const saved = kernels.activeDecode();
    defer kernels.setDecodeParams(saved);
    const calls = if (ragged) &rg.routed_nax_calls else kernels.prefillCallsPtr();
    const k = if (ragged) 10 else 8;
    const hidden = if (ragged) 2560 else 2048;
    const row_bytes = hidden * @sizeOf(u16);
    defer side_cache.dropAll(1);
    {
        const cooler = true;
        mlx.engine.enabled = true;
        const s = mlx.engine.stream();
        const scope = host_side.enter(s);
        defer scope.end();
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        // Production projection dimensions and K with smaller expert pools to bound fixture memory.
        var f = if (ragged)
            try sharedLayer(alloc, s, hidden, 640, &.{ .{ 40, 40, 40 }, .{ 56, 56, 56 } }, &.{ 8, 8 }, k, 0x9301)
        else
            try sharedLayer(alloc, s, hidden, 512, &.{.{ 64, 64, 64 }}, &.{16}, k, 0x9302);
        defer f.deinit();
        var pack: ?rg.Ragged = null;
        defer if (pack) |*rb| rb.deinit();
        if (ragged and cooler) {
            const tm = try rg.tileMajorCopy(s, &f.rb);
            pack = f.rb;
            f.rb = tm;
        }
        // The plan probes joined decode at 32 (uniform argsort <=256 slots), then verify at 40 and 64.
        const prev_moe = kernels.int8MoeForcePtr().*;
        defer kernels.int8MoeForcePtr().* = prev_moe;
        const cases = [_]struct { rows: c_int, fallback: bool = false }{
            .{ .rows = 16 }, .{ .rows = 32 }, .{ .rows = 40 },                   .{ .rows = 64 },
            .{ .rows = 17 }, .{ .rows = 24 }, .{ .rows = 24, .fallback = true },
        };
        for (cases) |case| {
            const rows = case.rows;
            const fallback = case.fallback;
            kernels.int8MoeForcePtr().* = !fallback;
            if (!cooler and (rows != 24 or fallback)) continue;
            if (ragged and rows == 32) continue;
            try f.redraw(alloc, @intCast(rows), 20, null, @intCast(9000 + rows));
            const xb = try rg.cast(s, f.x, .bfloat16);
            defer _ = mlx.mlx_array_free(xb);
            const x = try rg.reshaped(s, xb, &.{ 1, rows, hidden });
            defer _ = mlx.mlx_array_free(x);
            const ids = try rg.reshaped(s, f.slots, &.{ 1, rows, k });
            defer _ = mlx.mlx_array_free(ids);
            const sc = try rg.reshaped(s, f.scores, &.{ 1, rows, k });
            defer _ = mlx.mlx_array_free(sc);
            const before = calls.*;
            const launches = kernels.sorted_f16_nax_calls;
            const launches_i8 = kernels.sorted_i8_nax_calls;
            const ref = blk: {
                const simd = root.device.forceMatrix(false);
                defer simd.end();
                const y = try verifyMoe(ragged, s, &f, x, ids, sc);
                errdefer _ = mlx.mlx_array_free(y);
                try mlx.check(mlx.mlx_array_eval(y));
                break :blk y;
            };
            defer _ = mlx.mlx_array_free(ref);
            try t.expectEqual(before, calls.*);
            const sorted = cooler and rows > 16 and kernels.gemmNaxOn() and !rg.routed_nax_off and !kernels.routedNaxOff() and
                (ragged or kernels.gemmWindowAligned());
            const use_i8 = sorted and kernels.int8MoeActive();
            const got = blk: {
                const seal = sorted and !fallback and (rows == 17 or rows == 24);
                if (seal) mlx.engine.seal(true);
                defer if (seal) mlx.engine.seal(false);
                const late = mlx.engine.latePipelines();
                const y = try verifyMoe(ragged, s, &f, x, ids, sc);
                errdefer _ = mlx.mlx_array_free(y);
                try mlx.check(mlx.mlx_array_eval(y));
                if (seal) try t.expectEqual(late, mlx.engine.latePipelines());
                break :blk y;
            };
            defer _ = mlx.mlx_array_free(got);
            try t.expectEqual(before + @intFromBool(sorted), calls.*);
            const expected: u64 = if (sorted) (if (ragged) 6 else 3) else 0;
            try t.expectEqual(launches + (if (use_i8) 0 else expected), kernels.sorted_f16_nax_calls);
            try t.expectEqual(launches_i8 + (if (use_i8) expected else 0), kernels.sorted_i8_nax_calls);
            try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(got));
            try t.expectEqualSlices(c_int, mlx.getShape(x), mlx.getShape(got));
            var cg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cg);
            var cr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cr);
            if (sorted) {
                const values = try toF32(s, got, &cg);
                const reference = try toF32(s, ref, &cr);
                for (values, reference) |a, b| try t.expect(std.math.isFinite(a) and std.math.isFinite(b));
                const bar: f64 = if (use_i8) 0.05 else 0.005;
                try t.expect(relRms(values, reference) < bar);
                // These small pools need the sparse override. Warm at 40, then repeat under seal at 24.
                if (use_i8 and (rows == 40 or rows == 24)) {
                    const prev = bn128.moe_i8_bn128_force;
                    defer bn128.moe_i8_bn128_force = prev;
                    bn128.moe_i8_bn128_force = true;
                    const late = mlx.engine.latePipelines();
                    if (rows == 24) mlx.engine.seal(true);
                    defer if (rows == 24) mlx.engine.seal(false);
                    const start = bn128.calls;
                    const wide = try verifyMoe(ragged, s, &f, x, ids, sc);
                    defer _ = mlx.mlx_array_free(wide);
                    var cw = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(cw);
                    var cb = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(cb);
                    const base = try bytesOf(s, got, &cb);
                    try t.expectEqualSlices(u8, base, try bytesOf(s, wide, &cw));
                    try t.expectEqual(start + expected, bn128.calls);
                    if (ragged) {
                        const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
                        const windows = kernels.pack_i8_into_windows;
                        const packed_out = try root.moeRagged(s, x, &pack.?, ids, sc, dec, true, null, null);
                        defer _ = mlx.mlx_array_free(packed_out);
                        var cp = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(cp);
                        try t.expectEqualSlices(u8, base, try bytesOf(s, packed_out, &cp));
                        try t.expectEqual(start + 2 * expected, bn128.calls);
                        try t.expect(kernels.pack_i8_into_windows > windows);
                    }
                    if (rows == 24) try t.expectEqual(late, mlx.engine.latePipelines());
                }
                // Reuse the same inputs and SIMD reference while INT8 MoE is forced on.
                if (rows == 24 and !fallback and (!ragged or use_i8)) {
                    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
                    const fp16_before = kernels.sorted_f16_nax_calls;
                    const i8_before = kernels.sorted_i8_nax_calls;
                    const windows_before = kernels.pack_i8_into_windows;
                    const extra = if (ragged) blk: {
                        try t.expect(!pack.?.tile_major);
                        break :blk try root.moeRagged(s, x, &pack.?, ids, sc, dec, true, null, null);
                    } else try root.moe(s, x, f.banks[0], ids, sc, dec, false);
                    defer _ = mlx.mlx_array_free(extra);
                    var converted = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(converted);
                    const actual = try toF32(s, extra, &converted);
                    try t.expectEqual(fp16_before + (if (ragged) 0 else 3), kernels.sorted_f16_nax_calls);
                    try t.expectEqual(i8_before + (if (ragged) 6 else 0), kernels.sorted_i8_nax_calls);
                    // Two groups, three projections, ceil(240 / 64) + 8 windows per launch.
                    if (ragged) {
                        try t.expectEqual(windows_before + 6 * 12, kernels.pack_i8_into_windows);
                        // The unforced pack arm is BN32. Both forced layouts matched got above.
                        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(values), std.mem.sliceAsBytes(actual));
                    }
                    try t.expect(relRms(actual, reference) < (if (ragged) 0.05 else 0.005));
                }
                // Verify both runtime opt-outs (`rg.routed_nax_off` and `SUSHI_EXL3_ROUTED_NAX_OFF`) stay byte-exact on SIMD.
                if (rows == 24 and !fallback) {
                    const c_ref = try bytesOf(s, ref, &cr);
                    inline for (.{ "rg", "env" }) |opt| {
                        const prev_rg = rg.routed_nax_off;
                        const prev_env = kernels.routedNaxOffOverridePtr().*;
                        if (comptime std.mem.eql(u8, opt, "rg")) rg.routed_nax_off = true else kernels.routedNaxOffOverridePtr().* = true;
                        defer {
                            rg.routed_nax_off = prev_rg;
                            kernels.routedNaxOffOverridePtr().* = prev_env;
                        }
                        const opt_before = calls.*;
                        const opt_launches = kernels.sorted_f16_nax_calls;
                        const opt_i8 = kernels.sorted_i8_nax_calls;
                        const y_opt = try verifyMoe(ragged, s, &f, x, ids, sc);
                        defer _ = mlx.mlx_array_free(y_opt);
                        try mlx.check(mlx.mlx_array_eval(y_opt));
                        try t.expectEqual(opt_before, calls.*);
                        try t.expectEqual(opt_launches, kernels.sorted_f16_nax_calls);
                        try t.expectEqual(opt_i8, kernels.sorted_i8_nax_calls);
                        var co = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(co);
                        try t.expectEqualSlices(u8, c_ref, try bytesOf(s, y_opt, &co));
                    }
                }
            } else {
                const bytes = try bytesOf(s, got, &cg);
                try t.expectEqualSlices(u8, try bytesOf(s, ref, &cr), bytes);
                if (rows == 16) {
                    // Compare every serial tick and every shorter joined width to the same 16-row result.
                    for (1..16) |count| {
                        const starts: usize = if (count == 1) 16 else 1;
                        for (0..starts) |i| {
                            const xi = try verifySlice(s, x, @intCast(i), @intCast(count));
                            defer _ = mlx.mlx_array_free(xi);
                            const ii = try verifySlice(s, ids, @intCast(i), @intCast(count));
                            defer _ = mlx.mlx_array_free(ii);
                            const si = try verifySlice(s, sc, @intCast(i), @intCast(count));
                            defer _ = mlx.mlx_array_free(si);
                            const part = try verifyMoe(ragged, s, &f, xi, ii, si);
                            defer _ = mlx.mlx_array_free(part);
                            var cs = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(cs);
                            try t.expectEqualSlices(u8, bytes[i * row_bytes ..][0 .. count * row_bytes], try bytesOf(s, part, &cs));
                        }
                    }
                    try t.expectEqual(before, calls.*);
                    try t.expectEqual(launches_i8, kernels.sorted_i8_nax_calls);
                }
            }
        }
    }
}

test "exl3 rate groups: non-NAX shared expert keeps 1..8 bit-exact and runs single-pass SMAT at 9..16 rows" {
    const t = std.testing;
    const ms = mlx.gpuStream();
    if (!mlx.streamIsGpu(ms)) return error.SkipZigTest;
    const simd_scope = root.device.forceMatrix(false);
    defer simd_scope.end();
    const was_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = was_eng;
    defer kernels.setDecodeParams(.mul1);
    defer {
        rg.preparedForcePtr().* = null;
        rg.fused_shared_first = null;
        rg.shared_nax_off = false;
    }
    rg.preparedForcePtr().* = true;
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 40, 40, 40 } };
    const experts = [_]u32{ 4, 4 };
    const limit: c_int = 10;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };

    // 1. Cooler (precompiled sushi.metallib) across rows = 1, 2, 4, 5, 8, 9, 12, 16.
    {
        const prev_eng = mlx.engine.enabled;
        defer mlx.engine.enabled = prev_eng;
        mlx.engine.enabled = true;
        const es = mlx.engine.stream();
        const scope = mlx.engine.enter(es);
        defer scope.end();

        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        var f = try sharedLayer(arena.allocator(), es, 1024, 512, &rates, &experts, 6, 0x5aa7);
        defer f.deinit();
        var se = try sharedOf(&f);
        defer freeBank(&se.bank);

        for ([_]usize{ 1, 2, 4, 5, 8, 9, 12, 16 }) |rows| {
            try t.expect(!rg.sharedNaxActive(@intCast(rows), &f.rb, se));
            try t.expectEqual(rows >= 9, rg.sharedSmatActive(@intCast(rows), &f.rb, se));
            try f.redraw(arena.allocator(), rows, 400, null, 0x5aa7 + rows);
            try sharedFusedCase(t.allocator, es, &f, se, 0x5aa7 + rows, .{
                .all_variants = rows == 4 or rows == 12,
                .with_expand = rows == 4 or rows == 9 or rows == 16,
                .first = rows == 8 or rows == 16,
                .use_bound = true,
            });
            if (rows >= 9) {
                const xb = try rg.cast(es, f.x, .bfloat16);
                defer _ = mlx.mlx_array_free(xb);
                kernels.setDecodeParams(se.dec);
                const want = try separateShared(es, xb, &f.rb, f.slots, f.scores, f.topk(), se, limit, dec);
                defer _ = mlx.mlx_array_free(want);
                var cw = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cw);
                const want_bytes = try bytesOf(es, want, &cw);

                // `shared_nax_off = true` keeps one-row sum order even at 9..16 rows.
                var kept_exact: rg.Kept = .{};
                defer kept_exact.deinit();
                kernels.setDecodeParams(dec);
                const got_exact = (try rg.moeDecodeClampedSharedFusedWith(es, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, limit, .{
                    .keep = &kept_exact,
                    .shared_nax_off = true,
                })) orelse return error.TestUnexpectedResult;
                defer _ = mlx.mlx_array_free(got_exact);
                var cg = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cg);
                try t.expectEqualSlices(u8, want_bytes, try bytesOf(es, got_exact, &cg));
                try t.expectEqual(@as(c_int, 1), kept_exact.shared_nsplit);

                // Default `shared_nax_off = false` uses single-pass split-K SMAT on non-NAX.
                var kept_fast: rg.Kept = .{};
                defer kept_fast.deinit();
                kernels.setDecodeParams(dec);
                const got_fast = (try rg.moeDecodeClampedSharedFusedWith(es, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, limit, .{
                    .keep = &kept_fast,
                })) orelse return error.TestUnexpectedResult;
                defer _ = mlx.mlx_array_free(got_fast);
                try mlx.check(mlx.mlx_array_eval(got_fast));
                try t.expectEqual(@as(c_int, 4), kept_fast.shared_nsplit);
            }
        }

        // Odd tail row (`rows = 11`) with a lane-first (`pair1`) shared bank covers `TRELLIS_LANE_FIRST == 1u`
        // across both `fz_pair_g2_smat` and `fz_down_g2_smat`.
        var se_pair1 = se;
        se_pair1.dec = dec;
        try t.expect(rg.sharedSmatActive(11, &f.rb, se_pair1));
        try f.redraw(arena.allocator(), 11, 400, null, 0x5aa7 + 11);
        try sharedFusedCase(t.allocator, es, &f, se_pair1, 0x5aa7 + 11, .{
            .all_variants = false,
            .with_expand = true,
            .first = true,
            .use_bound = true,
        });
    }
}

test "exl3 rate groups: fz_{pair,down}[_g2]_smat NSG=8 matches NSG=4 on GPU and wide 5120x2304 switches at rows=4" {
    const t = std.testing;
    const ms = mlx.gpuStream();
    if (!mlx.streamIsGpu(ms)) return error.SkipZigTest;
    const simd_scope = root.device.forceMatrix(false);
    defer simd_scope.end();
    const was_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = was_eng;
    defer kernels.setDecodeParams(.mul1);
    defer {
        rg.preparedForcePtr().* = null;
        rg.group_force = null;
        rg.fused_shared_first = null;
        rg.shared_nax_off = false;
        rg.pair_sgs_force = null;
        rg.down_sgs_force = null;
    }
    rg.preparedForcePtr().* = true;
    mlx.engine.enabled = true;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 40, 40, 40 } };
    const experts = [_]u32{ 4, 4 };
    const limit: c_int = 10;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var f = try sharedLayer(arena.allocator(), es, 1024, 512, &rates, &experts, 6, 0x5aa8);
    defer f.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    se.dec = dec;

    // Both g=0 (fz_{pair,down}_smat) and g=2 (fz_{pair,down}_g2_smat) at even (9) and odd tail (11) rows:
    // NSG=8 pair/down dispatches (Part-B sg >= 4u guard) must match NSG=4 tightly and separateShared numerically.
    for ([_]usize{ 9, 11 }) |rows| {
        try t.expect(rg.sharedSmatActive(@intCast(rows), &f.rb, se));
        try f.redraw(arena.allocator(), rows, 400, null, 0x5aa8 + rows);
        const xb = try rg.cast(es, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(xb);

        kernels.setDecodeParams(se.dec);
        const want = try separateShared(es, xb, &f.rb, f.slots, f.scores, f.topk(), se, limit, dec);
        defer _ = mlx.mlx_array_free(want);
        var cw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cw);
        const want_f32 = std.mem.bytesAsSlice(f32, try bytesOf(es, want, &cw));

        for ([_]c_int{ 0, 2 }) |grp| {
            rg.group_force = grp;
            rg.pair_sgs_force = 4;
            rg.down_sgs_force = 4;
            var kept_ref: rg.Kept = .{};
            defer kept_ref.deinit();
            kernels.setDecodeParams(dec);
            const ref_arr = (try rg.moeDecodeClampedSharedFusedWith(es, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, limit, .{
                .keep = &kept_ref,
            })) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(ref_arr);
            var cr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cr);
            const ref_bytes = try bytesOf(es, ref_arr, &cr);
            try t.expectEqual(@as(c_int, 4), kept_ref.shared_nsplit);

            for ([_][2]u32{ .{ 8, 4 }, .{ 4, 8 }, .{ 8, 8 } }) |nsgs| {
                rg.pair_sgs_force = nsgs[0];
                rg.down_sgs_force = nsgs[1];
                var kept: rg.Kept = .{};
                defer kept.deinit();
                kernels.setDecodeParams(dec);
                const got_arr = (try rg.moeDecodeClampedSharedFusedWith(es, xb, &f.rb, f.slots, f.scores, f.topk(), .float32, se, limit, .{
                    .keep = &kept,
                })) orelse return error.TestUnexpectedResult;
                defer _ = mlx.mlx_array_free(got_arr);
                var cg = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cg);
                const got_bytes = try bytesOf(es, got_arr, &cg);
                try t.expectEqual(@as(c_int, 4), kept.shared_nsplit);

                const ref_f32 = std.mem.bytesAsSlice(f32, ref_bytes);
                const got_f32 = std.mem.bytesAsSlice(f32, got_bytes);
                var max_diff_ref: f32 = 0;
                var max_diff_sep: f32 = 0;
                var max_mag: f32 = 0;
                var live: usize = 0;
                for (want_f32, ref_f32, got_f32) |w, r, g| {
                    try t.expect(std.math.isFinite(g));
                    if (g != 0) live += 1;
                    max_diff_ref = @max(max_diff_ref, @abs(r - g));
                    max_diff_sep = @max(max_diff_sep, @abs(w - g));
                    max_mag = @max(max_mag, @abs(w));
                }
                try t.expect(live > got_f32.len / 8);
                try t.expect(max_diff_ref <= @max(@as(f32, 2e-3), max_mag * 1e-3));
                try t.expect(max_diff_sep <= @max(@as(f32, 2e-2), max_mag * 1e-2));
            }
        }
    }

    // Wide non-NAX Class.s/.c/.d tile-major DSv4.1 (5120x2304):
    // - exact routed (routed_nax_off=true): rows=4 stays bit-exact with separateShared (!shared_smat, NSPLIT=2).
    // - non-exact (routed_nax_off=false): rows=3 non-SMAT (NSPLIT=1), rows=4 shared_smat (NSG=8/4).
    rg.group_force = null;
    rg.pair_sgs_force = null;
    rg.down_sgs_force = null;
    const prof = root.device.current();
    if (prof.class == .s or prof.class == .c or prof.class == .d) {
        var f_wide = try sharedLayer(arena.allocator(), es, 5120, 2304, &rates, &experts, 6, 0x5aa9);
        defer f_wide.deinit();
        var tm_wide = try rg.tileMajorCopy(es, &f_wide.rb);
        defer tm_wide.deinit();
        var se_wide = try sharedOf(&f_wide);
        defer freeBank(&se_wide.bank);
        try t.expect(tm_wide.tile_major);
        try t.expect(!rg.sharedSmatActive(1, &tm_wide, se_wide));
        try t.expect(!rg.sharedSmatActive(2, &tm_wide, se_wide));
        try t.expect(!rg.sharedSmatActive(3, &tm_wide, se_wide));
        try t.expect(rg.sharedSmatActive(4, &tm_wide, se_wide));

        // Exact routed mode keeps rows=4 bit-identical to separateShared.
        {
            try f_wide.redraw(arena.allocator(), 4, 400, null, 0x5aa9 + 40);
            const xb = try rg.cast(es, f_wide.x, .bfloat16);
            defer _ = mlx.mlx_array_free(xb);
            kernels.setDecodeParams(se_wide.dec);
            const want = try separateShared(es, xb, &tm_wide, f_wide.slots, f_wide.scores, f_wide.topk(), se_wide, limit, dec);
            defer _ = mlx.mlx_array_free(want);
            var cw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cw);
            const want_bytes = try bytesOf(es, want, &cw);

            var kept_ex: rg.Kept = .{};
            defer kept_ex.deinit();
            kernels.setDecodeParams(dec);
            const got_ex = (try rg.moeDecodeClampedSharedFusedWith(es, xb, &tm_wide, f_wide.slots, f_wide.scores, f_wide.topk(), .float32, se_wide, limit, .{
                .keep = &kept_ex,
                .routed_nax_off = true,
            })) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(got_ex);
            var cg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cg);
            try t.expectEqual(@as(c_int, 1), kept_ex.shared_nsplit);
            try t.expect(kept_ex.routed_nax_off);
            try t.expectEqualSlices(u8, want_bytes, try bytesOf(es, got_ex, &cg));

            var cs = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cs);
            const slots_u32 = std.mem.bytesAsSlice(u32, try bytesOf(es, f_wide.slots, &cs));
            const host16 = try arena.allocator().alloc(u16, slots_u32.len);
            for (slots_u32, host16) |sv, *dv| dv.* = @intCast(sv);
            const bad = [_]u32{ 0, 5 };
            kernels.setDecodeParams(dec);
            const redo_ex = (try rg.moeDecodeClampedSharedRedo(es, xb, &tm_wide, f_wide.slots, host16, f_wide.scores, f_wide.topk(), .float32, se_wide, limit, kept_ex, &bad, null)) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(redo_ex);
            var cr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cr);
            try t.expectEqualSlices(u8, want_bytes, try bytesOf(es, redo_ex, &cr));
        }

        for ([_]usize{ 3, 4 }) |rows| {
            try f_wide.redraw(arena.allocator(), rows, 400, null, 0x5aa9 + rows);
            const xb = try rg.cast(es, f_wide.x, .bfloat16);
            defer _ = mlx.mlx_array_free(xb);
            kernels.setDecodeParams(se_wide.dec);
            const want = try separateShared(es, xb, &tm_wide, f_wide.slots, f_wide.scores, f_wide.topk(), se_wide, limit, dec);
            defer _ = mlx.mlx_array_free(want);
            var cw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cw);
            const want_bytes = try bytesOf(es, want, &cw);

            var kept: rg.Kept = .{};
            defer kept.deinit();
            kernels.setDecodeParams(dec);
            const got = (try rg.moeDecodeClampedSharedFusedWith(es, xb, &tm_wide, f_wide.slots, f_wide.scores, f_wide.topk(), .float32, se_wide, limit, .{
                .keep = &kept,
            })) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(got);
            var cg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cg);
            const got_bytes = try bytesOf(es, got, &cg);
            try t.expectEqual(@as(c_int, if (rows == 3) 1 else 4), kept.shared_nsplit);
            const wf = std.mem.bytesAsSlice(f32, want_bytes);
            const gf = std.mem.bytesAsSlice(f32, got_bytes);
            var max_diff: f32 = 0;
            var max_ref: f32 = 0;
            var live: usize = 0;
            for (wf, gf) |a, b| {
                try t.expect(std.math.isFinite(b));
                if (b != 0) live += 1;
                max_diff = @max(max_diff, @abs(a - b));
                max_ref = @max(max_ref, @abs(a));
            }
            try t.expect(live > gf.len / 8);
            const tol = if (rows == 3) @max(@as(f32, 5e-3), max_ref * 1e-3) else @max(@as(f32, 2e-2), max_ref * 1e-2);
            try t.expect(max_diff <= tol);
        }
    }
}

test "exl3 EnvU32 parses and caches atomically with release/acquire" {
    const t = std.testing;
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    try t.expectEqual(std.math.maxInt(u64), rg.EnvU32.parse(null));
    try t.expectEqual(std.math.maxInt(u64), rg.EnvU32.parse(""));
    try t.expectEqual(std.math.maxInt(u64), rg.EnvU32.parse("abc"));
    try t.expectEqual(@as(u64, 0), rg.EnvU32.parse("0"));
    try t.expectEqual(@as(u64, 16), rg.EnvU32.parse("16"));
    try t.expectEqual(@as(u64, std.math.maxInt(u32)), rg.EnvU32.parse("4294967295"));

    const canon = "SUSHI_TEST_TRELLIS_ENV_U32";
    const legacy = "SUSHI_TEST_EXL3_ENV_U32";
    defer _ = env.unsetenv(canon);
    defer _ = env.unsetenv(legacy);

    _ = env.unsetenv(canon);
    _ = env.unsetenv(legacy);
    var c_unset: rg.EnvU32 = .{};
    try t.expectEqual(@as(?u32, null), c_unset.getDual(canon, legacy));

    // Legacy-only fallback.
    try t.expectEqual(@as(c_int, 0), env.setenv(legacy, "8", 1));
    var c_legacy: rg.EnvU32 = .{};
    try t.expectEqual(@as(?u32, 8), c_legacy.getDual(canon, legacy));

    // Canonical beats legacy.
    try t.expectEqual(@as(c_int, 0), env.setenv(canon, "16", 1));
    var c_set: rg.EnvU32 = .{};
    try t.expectEqual(@as(?u32, 16), c_set.getDual(canon, legacy));
    // Cached after first load even if env mutates.
    try t.expectEqual(@as(c_int, 0), env.setenv(canon, "4", 1));
    try t.expectEqual(@as(?u32, 16), c_set.getDual(canon, legacy));

    // Canonical-only.
    _ = env.unsetenv(legacy);
    var c_canon: rg.EnvU32 = .{};
    try t.expectEqual(@as(?u32, 4), c_canon.get(canon));
}

test "exl3 rate groups: rb.count=8 single-plane fused prefill and slow decode arms match unfused reference and honor guards" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const prev_eng = mlx.engine.enabled;
    const prev_fast = kernels.prefill_fast_override;
    const prev_i8_pf = kernels.int8PrefillForcePtr().*;
    const prev_i8_moe = kernels.int8MoeForcePtr().*;
    const prev_df = kernels.denseI8FastForcePtr().*;
    defer {
        mlx.engine.enabled = prev_eng;
        kernels.prefill_fast_override = prev_fast;
        kernels.int8PrefillForcePtr().* = prev_i8_pf;
        kernels.int8MoeForcePtr().* = prev_i8_moe;
        kernels.denseI8FastForcePtr().* = prev_df;
        side_cache.dropAll(1);
        kernels.setDecodeParams(.mul1);
    }
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    // 8 distinct rate groups (> DIRECT_PLANES = 6) exercising single-plane fused prefill & decode paths.
    const rates = [_][3]u32{
        .{ 24, 24, 24 }, .{ 26, 26, 26 }, .{ 32, 26, 24 }, .{ 32, 32, 32 },
        .{ 32, 32, 40 }, .{ 40, 32, 32 }, .{ 40, 40, 32 }, .{ 40, 40, 40 },
    };
    const experts = [_]u32{ 2, 2, 2, 2, 2, 2, 2, 2 };
    const limit: c_int = 10;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try sharedLayer(alloc, s, 256, 256, &rates, &experts, 6, 0x81416);
    defer f.deinit();
    try t.expectEqual(@as(usize, 8), f.rb.count);
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);

    // 1. Prefill (`rows >= 32`): INT8 and BF16 single-plane paths match `moePrefillClampedSharedSeparate` bit-exact.
    try f.redraw(alloc, 36, 400, null, 0x81417);
    const xb36 = try rg.cast(s, f.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb36);
    kernels.denseI8FastForcePtr().* = false;
    for ([_]bool{ true, false }) |use_i8| {
        kernels.prefill_fast_override = true;
        kernels.int8PrefillForcePtr().* = use_i8;
        kernels.int8MoeForcePtr().* = use_i8;
        kernels.setDecodeParams(dec);
        const want = try rg.moePrefillClampedSharedSeparate(s, xb36, &f.rb, f.slots, f.scores, f.topk(), limit, se);
        defer _ = mlx.mlx_array_free(want);
        kernels.setDecodeParams(dec);
        const got = (try rg.moePrefillClampedSharedFused(s, xb36, &f.rb, f.slots, f.scores, f.topk(), limit, se)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got);
        var cw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cw);
        var cg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cg);
        const pair = try bytesPair(s, want, got, &cw, &cg);
        try t.expectEqualSlices(u8, pair[0], pair[1]);
    }

    // 2. Guards when `rb.count = 8 > DIRECT_PLANES`:
    // (a) `prefill_fast_override = false` -> returns `null`
    kernels.prefill_fast_override = false;
    kernels.setDecodeParams(dec);
    try t.expectEqual(@as(?mlx.mlx_array, null), try rg.moePrefillClampedSharedFused(s, xb36, &f.rb, f.slots, f.scores, f.topk(), limit, se));

    // (b) `early != null` -> returns `null`
    kernels.prefill_fast_override = true;
    var early: rg.EarlyPlanes = .{};
    defer early.deinit();
    kernels.setDecodeParams(dec);
    try t.expectEqual(@as(?mlx.mlx_array, null), try rg.moePrefillSharedFusedEarlyTo(s, xb36, &f.rb, f.slots, f.scores, f.topk(), limit, se, &early, .float32));

    // (c) Non-engine stream (`mlx.gpuStream()`) with engine tensor `xb36` -> returns `null` (must check `isStream(s)`, not `isOurs(x)`).
    if (!mlx.engine.isStream(mlx.gpuStream())) {
        kernels.setDecodeParams(dec);
        try t.expectEqual(@as(?mlx.mlx_array, null), try rg.moePrefillClampedSharedFused(mlx.gpuStream(), xb36, &f.rb, f.slots, f.scores, f.topk(), limit, se));
    }

    // 3. `moeDecodeClampedSharedFusedWith` slow mid/reduce arms (`rows = 8` and `rows = 16`) with `rb.count = 8`.
    // Use `isWidePreparedGeometry` (`5120x512`) + `tileMajorCopy` with 8 experts (1 per group) so `dp.eligible` and
    // `routed_nax_i8`/`routed_nax_prefill` engage without `prepared_force`, genuinely taking the single-plane redirect.
    const experts_dec = [_]u32{ 1, 1, 1, 1, 1, 1, 1, 1 };
    var f_dec = try sharedLayer(alloc, s, 5120, 512, &rates, &experts_dec, 6, 0x81420);
    defer f_dec.deinit();
    var tm_dec = try rg.tileMajorCopy(s, &f_dec.rb);
    defer tm_dec.deinit();
    try t.expectEqual(@as(usize, 8), tm_dec.count);
    var se_dec = try sharedOf(&f_dec);
    defer freeBank(&se_dec.bank);
    const prev_prep = rg.preparedForcePtr().*;
    defer rg.preparedForcePtr().* = prev_prep;
    rg.preparedForcePtr().* = null;

    const dec_cases = [_]struct { rows: usize, use_i8: bool }{
        .{ .rows = 8, .use_i8 = true },
        .{ .rows = 16, .use_i8 = true },
        .{ .rows = 16, .use_i8 = false },
    };
    for (dec_cases) |dc| {
        try f_dec.redraw(alloc, dc.rows, 400, null, 0x81430 + dc.rows + @intFromBool(dc.use_i8));
        const xb = try rg.cast(s, f_dec.x, .bfloat16);
        defer _ = mlx.mlx_array_free(xb);
        kernels.prefill_fast_override = true;
        kernels.int8PrefillForcePtr().* = dc.use_i8;
        kernels.int8MoeForcePtr().* = dc.use_i8;
        kernels.setDecodeParams(dec);
        const want = try rg.moePrefillClampedSharedSeparate(s, xb, &tm_dec, f_dec.slots, f_dec.scores, f_dec.topk(), limit, se_dec);
        defer _ = mlx.mlx_array_free(want);
        const calls0 = rg.routed_nax_calls;
        kernels.setDecodeParams(dec);
        const got = (try rg.moeDecodeClampedSharedFusedWith(s, xb, &tm_dec, f_dec.slots, f_dec.scores, f_dec.topk(), .float32, se_dec, limit, .{})) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got);
        if (kernels.gemmNaxOn()) try t.expectEqual(calls0 + 1, rg.routed_nax_calls);
        var cw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cw);
        var cg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cg);
        const want_f = try toF32(s, want, &cw);
        const got_f = try toF32(s, got, &cg);
        for (got_f) |v| try t.expect(std.math.isFinite(v));
        const tol: f32 = if (dc.use_i8) 0.08 else if (kernels.gemmNaxOn()) 1e-3 else 0.01;
        try t.expect(relRms(got_f, want_f) < tol);
    }
}

test "exl3 rate groups: Class.s routed INT8 prefill gate holds 32*E floor on pack order and forces on pair-major" {
    const t = std.testing;
    try mlx.requireGpu();
    const device = @import("sushi_device");
    if (device.current().class != .s) return error.SkipZigTest;
    if (!kernels.gemmNaxOn()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer kernels.setDecodeParams(.mul1);
    const prev_moe = kernels.int8MoeForcePtr().*;
    const prev_pf = kernels.int8PrefillForcePtr().*;
    defer {
        kernels.int8MoeForcePtr().* = prev_moe;
        kernels.int8PrefillForcePtr().* = prev_pf;
    }
    const limit: c_int = 10;
    const dec: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
    const rates = [_][3]u32{ .{ 32, 32, 32 }, .{ 40, 40, 40 } };
    const experts = [_]u32{ 4, 4 };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try sharedLayer(alloc, s, 512, 512, &rates, &experts, 6, 0xa11);
    defer f.deinit();
    var tm = try rg.tileMajorCopy(s, &f.rb);
    defer tm.deinit();
    var se = try sharedOf(&f);
    defer freeBank(&se.bank);
    const routed_gemms: u64 = 3 * @as(u64, @intCast(tm.count));
    // E=8, k=6 -> 32*E = 256 slots: rows 42 (252) is below the floor, rows 43 (258) at/above it.
    // Pair-major (`tile_major`) Class.s banks keep F16/bf16 unless INT8 is explicitly forced.
    const Case = struct { tile_major: bool, rows: usize, want_i8: bool };
    const cases = [_]Case{
        .{ .tile_major = false, .rows = 42, .want_i8 = false },
        .{ .tile_major = false, .rows = 43, .want_i8 = true },
        .{ .tile_major = true, .rows = 43, .want_i8 = false },
    };
    for (cases) |c| {
        const rb = if (c.tile_major) &tm else &f.rb;
        try f.redraw(alloc, c.rows, 400, null, 0xa11 + c.rows);
        const xb = try rg.cast(s, f.x, .bfloat16);
        defer _ = mlx.mlx_array_free(xb);
        kernels.int8PrefillForcePtr().* = null;

        // 1. Routed prefill (`moePrefillFromWith`): default follows the gate; force/disable overrides.
        kernels.int8MoeForcePtr().* = null;
        kernels.setDecodeParams(dec);
        const f16_0 = kernels.sorted_f16_nax_calls;
        const i8_0 = kernels.sorted_i8_nax_calls;
        const got_pf = try rg.moePrefillClamped(s, xb, rb, f.slots, f.scores, f.topk(), limit);
        defer _ = mlx.mlx_array_free(got_pf);
        try mlx.check(mlx.mlx_array_eval(got_pf));
        try t.expectEqual(f16_0 + (if (c.want_i8) 0 else routed_gemms), kernels.sorted_f16_nax_calls);
        try t.expectEqual(i8_0 + (if (c.want_i8) routed_gemms else 0), kernels.sorted_i8_nax_calls);
        kernels.int8MoeForcePtr().* = false;
        kernels.setDecodeParams(dec);
        const ref_pf_f16 = try rg.moePrefillClamped(s, xb, rb, f.slots, f.scores, f.topk(), limit);
        defer _ = mlx.mlx_array_free(ref_pf_f16);
        kernels.int8MoeForcePtr().* = true;
        kernels.setDecodeParams(dec);
        const ref_pf_i8 = try rg.moePrefillClamped(s, xb, rb, f.slots, f.scores, f.topk(), limit);
        defer _ = mlx.mlx_array_free(ref_pf_i8);
        {
            var ca = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ca);
            var cb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cb);
            const pair = try bytesPair(s, got_pf, if (c.want_i8) ref_pf_i8 else ref_pf_f16, &ca, &cb);
            try t.expectEqualSlices(u8, pair[0], pair[1]);
            var cc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cc);
            const other = try bytesPair(s, got_pf, if (c.want_i8) ref_pf_f16 else ref_pf_i8, &ca, &cc);
            try t.expect(!std.mem.eql(u8, other[0], other[1]));
        }

        // 2. Shared-fused prefill (`moePrefillSharedFusedFromWith`): gate applies to routed INT8 only;
        //    shared_i8 stays capability-based, so a routed F16 fallback keeps shared INT8.
        kernels.int8MoeForcePtr().* = null;
        kernels.setDecodeParams(dec);
        const sf16_0 = kernels.sorted_f16_nax_calls;
        const si8_0 = kernels.sorted_i8_nax_calls;
        const got_sf = (try rg.moePrefillClampedSharedFused(s, xb, rb, f.slots, f.scores, f.topk(), limit, se)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got_sf);
        try mlx.check(mlx.mlx_array_eval(got_sf));
        try t.expectEqual(sf16_0 + (if (c.want_i8) 0 else routed_gemms), kernels.sorted_f16_nax_calls);
        try t.expectEqual(si8_0 + (if (c.want_i8) routed_gemms else 0), kernels.sorted_i8_nax_calls);
        kernels.int8MoeForcePtr().* = false;
        kernels.setDecodeParams(dec);
        const ref_sf_moe_off = (try rg.moePrefillClampedSharedFused(s, xb, rb, f.slots, f.scores, f.topk(), limit, se)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(ref_sf_moe_off);
        kernels.int8MoeForcePtr().* = true;
        kernels.setDecodeParams(dec);
        const ref_sf_i8 = (try rg.moePrefillClampedSharedFused(s, xb, rb, f.slots, f.scores, f.topk(), limit, se)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(ref_sf_i8);
        kernels.int8MoeForcePtr().* = null;
        kernels.int8PrefillForcePtr().* = false;
        kernels.setDecodeParams(dec);
        const ref_sf_f16 = (try rg.moePrefillClampedSharedFused(s, xb, rb, f.slots, f.scores, f.topk(), limit, se)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(ref_sf_f16);
        kernels.int8PrefillForcePtr().* = null;
        {
            var ca = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ca);
            var cb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cb);
            const pair = try bytesPair(s, got_sf, if (c.want_i8) ref_sf_i8 else ref_sf_moe_off, &ca, &cb);
            try t.expectEqualSlices(u8, pair[0], pair[1]);
            if (!c.want_i8) {
                var cc = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cc);
                const all_f16 = try bytesPair(s, got_sf, ref_sf_f16, &ca, &cc);
                try t.expect(!std.mem.eql(u8, all_f16[0], all_f16[1]));
            }
        }

        // 3. Standalone decode redirect (`moeDecodeClampedWith`): rows > 16 use the prefill gate; force_bf16 wins.
        kernels.int8MoeForcePtr().* = null;
        kernels.setDecodeParams(dec);
        const df16_0 = kernels.sorted_f16_nax_calls;
        const di8_0 = kernels.sorted_i8_nax_calls;
        const calls0 = rg.routed_nax_calls;
        const got_dec = try rg.moeDecodeClampedWith(s, xb, rb, f.slots, f.scores, f.topk(), .float32, null, null, limit, .{});
        defer _ = mlx.mlx_array_free(got_dec);
        try mlx.check(mlx.mlx_array_eval(got_dec));
        try t.expectEqual(calls0 + 1, rg.routed_nax_calls);
        try t.expectEqual(df16_0 + (if (c.want_i8) 0 else routed_gemms), kernels.sorted_f16_nax_calls);
        try t.expectEqual(di8_0 + (if (c.want_i8) routed_gemms else 0), kernels.sorted_i8_nax_calls);
        kernels.int8MoeForcePtr().* = false;
        kernels.setDecodeParams(dec);
        const ref_dec_f16 = try rg.moeDecodeClampedWith(s, xb, rb, f.slots, f.scores, f.topk(), .float32, null, null, limit, .{});
        defer _ = mlx.mlx_array_free(ref_dec_f16);
        {
            var ca = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ca);
            var cb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cb);
            const pair = try bytesPair(s, got_dec, ref_dec_f16, &ca, &cb);
            if (c.want_i8) {
                try t.expect(!std.mem.eql(u8, pair[0], pair[1]));
            } else {
                try t.expectEqualSlices(u8, pair[0], pair[1]);
            }
        }
        if (c.want_i8) {
            kernels.int8MoeForcePtr().* = true;
            kernels.setDecodeParams(dec);
            const forced = kernels.sorted_f16_nax_calls;
            const forced_i8 = kernels.sorted_i8_nax_calls;
            const ref_dec_i8 = try rg.moeDecodeClampedWith(s, xb, rb, f.slots, f.scores, f.topk(), .float32, null, null, limit, .{});
            defer _ = mlx.mlx_array_free(ref_dec_i8);
            try t.expectEqual(forced, kernels.sorted_f16_nax_calls);
            try t.expectEqual(forced_i8 + routed_gemms, kernels.sorted_i8_nax_calls);
            var ca = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ca);
            var cb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cb);
            const pair = try bytesPair(s, got_dec, ref_dec_i8, &ca, &cb);
            try t.expectEqualSlices(u8, pair[0], pair[1]);
            // `force_bf16` wins even while INT8 is forced on.
            const ff16 = kernels.sorted_f16_nax_calls;
            const fi8 = kernels.sorted_i8_nax_calls;
            const forced_bf16 = try rg.moeDecodeClampedWith(s, xb, rb, f.slots, f.scores, f.topk(), .float32, null, null, limit, .{ .force_bf16 = true });
            defer _ = mlx.mlx_array_free(forced_bf16);
            try t.expectEqual(ff16 + routed_gemms, kernels.sorted_f16_nax_calls);
            try t.expectEqual(fi8, kernels.sorted_i8_nax_calls);
            var cc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cc);
            const pair2 = try bytesPair(s, forced_bf16, ref_dec_f16, &ca, &cc);
            try t.expectEqualSlices(u8, pair2[0], pair2[1]);
        }
    }

    // 4. Shared-fused decode redirect (`moeDecodeClampedSharedFusedWith`): rows 9..16 default to F16 routed+shared,
    //    explicit INT8 force bypasses both the occupancy floor and the pair-major F16 default.
    var f_dec = try sharedLayer(alloc, s, 5120, 512, &rates, &experts, 6, 0xa12);
    defer f_dec.deinit();
    var tm_dec = try rg.tileMajorCopy(s, &f_dec.rb);
    defer tm_dec.deinit();
    var se_dec = try sharedOf(&f_dec);
    defer freeBank(&se_dec.bank);
    const dec_rows: usize = 16;
    try f_dec.redraw(alloc, dec_rows, 400, null, 0xa13);
    const xb_dec = try rg.cast(s, f_dec.x, .bfloat16);
    defer _ = mlx.mlx_array_free(xb_dec);
    kernels.int8MoeForcePtr().* = null;
    kernels.setDecodeParams(dec);
    const df16 = kernels.sorted_f16_nax_calls;
    const di8 = kernels.sorted_i8_nax_calls;
    const dcalls0 = rg.routed_nax_calls;
    const got_dsf = (try rg.moeDecodeClampedSharedFusedWith(s, xb_dec, &tm_dec, f_dec.slots, f_dec.scores, f_dec.topk(), .float32, se_dec, limit, .{})) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(got_dsf);
    try mlx.check(mlx.mlx_array_eval(got_dsf));
    try t.expectEqual(dcalls0 + 1, rg.routed_nax_calls);
    try t.expectEqual(di8, kernels.sorted_i8_nax_calls);
    try t.expect(kernels.sorted_f16_nax_calls > df16);
    kernels.int8MoeForcePtr().* = false;
    kernels.setDecodeParams(dec);
    const ref_dsf_f16 = (try rg.moeDecodeClampedSharedFusedWith(s, xb_dec, &tm_dec, f_dec.slots, f_dec.scores, f_dec.topk(), .float32, se_dec, limit, .{})) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(ref_dsf_f16);
    kernels.int8MoeForcePtr().* = true;
    kernels.setDecodeParams(dec);
    const forced_i8_0 = kernels.sorted_i8_nax_calls;
    const ref_dsf_i8 = (try rg.moeDecodeClampedSharedFusedWith(s, xb_dec, &tm_dec, f_dec.slots, f_dec.scores, f_dec.topk(), .float32, se_dec, limit, .{})) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(ref_dsf_i8);
    const dec_gemms: u64 = 3 * @as(u64, @intCast(tm_dec.count));
    try t.expectEqual(forced_i8_0 + dec_gemms, kernels.sorted_i8_nax_calls);
    {
        var ca = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ca);
        var cb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cb);
        const pair = try bytesPair(s, got_dsf, ref_dsf_f16, &ca, &cb);
        try t.expectEqualSlices(u8, pair[0], pair[1]);
    }
    {
        var ca = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ca);
        var cb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cb);
        const pair = try bytesPair(s, got_dsf, ref_dsf_i8, &ca, &cb);
        try t.expect(!std.mem.eql(u8, pair[0], pair[1]));
    }
}

test "exl3 rate groups: weighted mixed grids size pools proportionally and retain skew overflow" {
    const t = std.testing;
    // Weighted grid sizes skewed 2.25bpw MCKP pools proportionally while preserving sum/cap invariants.
    var w_total: c_int = 0;
    var w_prev: c_int = 0;
    for ([_]u32{ 64, 128, 320 }) |e| {
        const width = rg.windowGridWeighted(65536, e, 512, 32);
        try t.expect(width > w_prev);
        w_prev = width;
        w_total += width;
        var visits: [2048 + 320]u8 = @splat(0);
        const limit = 2048 + e - 1;
        for (0..@intCast(width)) |first| {
            var i = first;
            while (i < limit) : (i += @intCast(width)) visits[i] += 1;
        }
        for (visits[0..limit]) |v| try t.expectEqual(@as(u8, 1), v);
    }
    try t.expectEqual(@as(c_int, 2544), w_total);
    // 70%/25%/5% skewed 3-rate pool at win=16 (non-NAX) and small n=272.
    try t.expectEqual(@as(c_int, 380), rg.windowGridWeighted(1024, 358, 512, 16));
    try t.expectEqual(@as(c_int, 136), rg.windowGridWeighted(1024, 128, 512, 16));
    try t.expectEqual(@as(c_int, 27), rg.windowGridWeighted(1024, 26, 512, 16));
    try t.expectEqual(@as(c_int, 191), rg.windowGridWeighted(272, 358, 512, 32));
    try t.expectEqual(@as(c_int, 68), rg.windowGridWeighted(272, 128, 512, 32));
    try t.expectEqual(@as(c_int, 14), rg.windowGridWeighted(272, 26, 512, 32));
    try t.expectEqual(@as(c_int, 1), rg.windowGridWeighted(1024, 0, 512, 16));
    try t.expectEqual(@as(c_int, 1), rg.windowGridWeighted(0, 128, 512, 16));
}
