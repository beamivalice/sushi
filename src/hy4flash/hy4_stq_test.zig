//! Hy4-Flash STQ packs (part 1w) on the tiny STQ pack: `HY4_STQ_TINY` (the identity-Hessian pack `sushi convert exl3`
//! writes, beamster test-fixtures/hy4-stq-tiny) beside `HY4_BF16_TINY_STQ` (its BF16 source, test-fixtures/
//! hy4-bf16-tiny-stq, the dumper's `--geometry stq`: every trunk linear and expert side on the 128 grid).
const std = @import("std");
const testing = std.testing;
const mlx = @import("../mlx.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const hy4_config = @import("hy4_config.zig");
const hy4_stq = @import("hy4_stq.zig");
const hy4_held = @import("hy4_held.zig");
const fwd = @import("hy4_forward.zig");
const Arr = mlx.mlx_array;

/// A measurement line, printed only under `HY4_STQ_DIAG` (a passing test prints nothing).
fn diag(comptime fmt: []const u8, args: anytype) void {
    if (std.c.getenv("HY4_STQ_DIAG") != null) std.debug.print(fmt, args);
}

const Packs = struct {
    stq_dir: []const u8 = "",
    stq: model_weights.Weights,
    src: model_weights.Weights,
    config: hy4_config.Config,
    quant: hy4_stq.Quant,

    const contract = @import("../cooler_contract_test.zig");
    const test_rest = @import("../test_rest.zig");
    const smp = std.heap.smp_allocator;

    var held: ?Packs = null;
    var held_sheet: contract.Sheet = undefined;

    fn cloneWeights(alloc: std.mem.Allocator, src: *const model_weights.Weights) !model_weights.Weights {
        var dst = model_weights.Weights.init(alloc);
        errdefer dst.deinit();
        try dst.map.ensureTotalCapacity(src.map.count());
        var it = src.map.iterator();
        while (it.next()) |e| {
            const key = try alloc.dupe(u8, e.key_ptr.*);
            errdefer alloc.free(key);
            var copy = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(copy);
            try mlx.check(mlx.mlx_array_set(&copy, e.value_ptr.*));
            dst.map.putAssumeCapacity(key, copy);
        }
        return dst;
    }

    fn ensureShared(s: mlx.mlx_stream) !*const Packs {
        if (held) |*p| return p;
        hy4_held.releaseHeld();
        const stq_dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
        const src_dir = std.mem.span(std.c.getenv("HY4_BF16_TINY_STQ") orelse return error.SkipZigTest);
        var p: Packs = .{ .stq = model_weights.Weights.init(smp), .src = model_weights.Weights.init(smp), .config = undefined, .quant = undefined };
        errdefer {
            p.stq.deinit();
            p.src.deinit();
        }
        // The pack's own shards plus model-dfly (the Engram clone is read by the index alone).
        for ([_][]const u8{ "model-globals", "model-trunk-00", "model-trunk-01", "model-trunk-02", "model-trunk-03", "model-trunk-04", "model-trunk-05", "model-layer-01", "model-layer-02", "model-layer-03", "model-layer-04", "model-layer-05", "model-dfly" }) |shard|
            try loadIntoWith(smp, &p.stq, stq_dir, shard, s);
        try loadIntoWith(smp, &p.src, src_dir, "model", s);
        // Materialize all lazy safetensors arrays once so ownedRegionCount is stable across subsequent tests.
        var sit = p.stq.map.valueIterator();
        while (sit.next()) |arr| try mlx.check(mlx.mlx_array_eval(arr.*));
        var rit = p.src.map.valueIterator();
        while (rit.next()) |arr| try mlx.check(mlx.mlx_array_eval(arr.*));
        const io = std.Io.Threaded.global_single_threaded.io();
        var d = try std.Io.Dir.openDirAbsolute(io, stq_dir, .{});
        defer d.close(io);
        const text = try d.readFileAlloc(io, "config.json", smp, .limited(1 << 20));
        defer smp.free(text);
        p.config = try hy4_config.parseText(text);
        p.quant = try hy4_stq.parseQuantText(smp, text);
        p.stq_dir = stq_dir;
        held = p;
        test_rest.held = .{
            .holds = 0,
            .rest = restHeld,
            .close = closeHeld,
        };
        held_sheet = contract.Sheet.now();
        return &held.?;
    }

    fn open(s: mlx.mlx_stream) !Packs {
        const sh = try ensureShared(s);
        const a = testing.allocator;
        var stq = try cloneWeights(a, &sh.stq);
        errdefer stq.deinit();
        const src = try cloneWeights(a, &sh.src);
        return .{ .stq_dir = sh.stq_dir, .stq = stq, .src = src, .config = sh.config, .quant = sh.quant };
    }

    fn close(p: *Packs) void {
        p.stq.deinit();
        p.src.deinit();
    }

    fn releaseShared() void {
        if (held) |*p| {
            const was = mlx.engine.enabled;
            mlx.engine.enabled = true;
            defer @import("../test_support.zig").restoreEngine(was);
            p.stq.deinit();
            p.src.deinit();
            held = null;
            test_rest.held = .{};
        }
    }

    fn restHeld(w: *std.Io.Writer) bool {
        if (held == null) return false;
        const open_d = mlx.engine.openDispatches();
        if (open_d != 0) {
            w.print(" {d} dispatches open beside shared STQ packs;", .{open_d}) catch {};
            return true;
        }
        const now = contract.Sheet.now();
        if (now.mapped != held_sheet.mapped or now.regions != held_sheet.regions) {
            w.print(" beside shared STQ packs: {d} B mapped ({d} held), {d} owned regions ({d});", .{ now.mapped, held_sheet.mapped, now.regions, held_sheet.regions }) catch {};
            return true;
        }
        return false;
    }

    fn closeHeld(w: *std.Io.Writer) bool {
        releaseShared();
        const now = contract.Sheet.now();
        if (now.in_use == 0 and now.regions == 0 and now.open == 0) return false;
        w.print(" {d} B in use, {d} owned regions, {d} dispatches open after shared STQ packs unload;", .{ now.in_use, now.regions, now.open }) catch {};
        return true;
    }
};

fn loadInto(w: *model_weights.Weights, dir: []const u8, shard: []const u8, s: mlx.mlx_stream) !void {
    return loadIntoWith(testing.allocator, w, dir, shard, s);
}

fn loadIntoWith(alloc: std.mem.Allocator, w: *model_weights.Weights, dir: []const u8, shard: []const u8, s: mlx.mlx_stream) !void {
    const path = try std.fmt.allocPrintSentinel(alloc, "{s}/{s}.safetensors", .{ dir, shard }, 0);
    defer alloc.free(path);
    const own_was = mlx.engine.own_weights;
    if (mlx.engine.isStream(s)) mlx.engine.own_weights = true;
    defer mlx.engine.own_weights = own_was;
    try model_weights.loadSafetensorsFile(alloc, w, path.ptr, s, true);
}

fn fastTestBank(alloc: std.mem.Allocator, rnd: std.Random, in: usize, out: usize, n: u32) !@import("sushi_exl3").trunk.TestBank {
    const exl3 = @import("sushi_exl3");
    const words = try alloc.alloc(u16, (in / 16) * (out / 16) * n);
    rnd.bytes(std.mem.sliceAsBytes(words));
    var local = std.Random.DefaultPrng.init(rnd.int(u64));
    const suh = try alloc.alloc(u16, in);
    for (suh) |*v| {
        const b = local.next();
        const sign: f32 = if ((b & 1) != 0) 1 else -1;
        const f: f32 = @as(f32, @floatFromInt((b >> 1) & 0x7fffff)) * (1.0 / 8388608.0);
        v.* = exl3.format.f32ToF16Bits(sign * (0.002 + f * 0.02));
    }
    const svh = try alloc.alloc(u16, out);
    for (svh) |*v| {
        const b = local.next();
        const sign: f32 = if ((b & 1) != 0) 1 else -1;
        const f: f32 = @as(f32, @floatFromInt((b >> 1) & 0x7fffff)) * (1.0 / 8388608.0);
        v.* = exl3.format.f32ToF16Bits(sign * (0.5 + f));
    }
    return .{ .words = words, .suh = suh, .svh = svh, .in = in, .out = out, .n = n };
}

fn expectSameRaw(o: *Ops, want: Arr, got: Arr) !void {
    const dt = mlx.mlx_array_dtype(want);
    try testing.expectEqual(dt, mlx.mlx_array_dtype(got));
    const wc = try o.contiguous(want);
    const gc = try o.contiguous(got);
    try mlx.check(mlx.mlx_array_eval(wc));
    try mlx.check(mlx.mlx_array_eval(gc));
    const n = mlx.mlx_array_size(wc);
    try testing.expectEqual(n, mlx.mlx_array_size(gc));
    switch (dt) {
        .float32 => try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(mlx.mlx_array_data_float32(wc).?[0..n]), std.mem.sliceAsBytes(mlx.mlx_array_data_float32(gc).?[0..n])),
        .bfloat16 => try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(mlx.mlx_array_data_bfloat16(wc).?[0..n]), std.mem.sliceAsBytes(mlx.mlx_array_data_bfloat16(gc).?[0..n])),
        else => try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try hostRows(o, wc)), std.mem.sliceAsBytes(try hostRows(o, gc))),
    }
}

/// Deterministic rows in [-1, 1).
fn rows(o: *Ops, t: usize, in: usize, seed: u64) !Arr {
    const v = try testing.allocator.alloc(f32, t * in);
    defer testing.allocator.free(v);
    var r = std.Random.DefaultPrng.init(seed);
    for (v) |*d| d.* = r.random().float(f32) * 2 - 1;
    return o.own(mlx.mlx_array_new_data(v.ptr, &[_]c_int{ @intCast(t), @intCast(in) }, 2, .float32));
}

/// ‖got − want‖ / ‖want‖ over every value.
fn relRms(o: *Ops, got: Arr, want: Arr) !f64 {
    const g = try o.contiguous(try o.cast(got, .float32));
    const r = try o.contiguous(try o.cast(want, .float32));
    try mlx.check(mlx.mlx_array_eval(g));
    try mlx.check(mlx.mlx_array_eval(r));
    const gv = mlx.mlx_array_data_float32(g).?[0..mlx.mlx_array_size(g)];
    const rv = mlx.mlx_array_data_float32(r).?[0..mlx.mlx_array_size(r)];
    var num: f64 = 0;
    var den: f64 = 0;
    for (gv, rv) |x, y| {
        num += (@as(f64, x) - y) * (@as(f64, x) - y);
        den += @as(f64, y) * y;
    }
    return @sqrt(num / den);
}

/// The trunk bases an STQ pack stores as trellis banks, for layer `l`.
fn trunkBases(c: hy4_config.Config, l: usize, buf: *[8][96]u8, names: *[8][]const u8) ![]const []const u8 {
    var n: usize = 0;
    const attn = [_][]const u8{ "q_a_proj", "q_b_proj", "linear_gate", "o_proj" };
    for (attn) |b| {
        names[n] = try std.fmt.bufPrint(&buf[n], "model.layers.{d}.self_attn.{s}", .{ l, b });
        n += 1;
    }
    const ffn: []const []const u8 = if (l < c.dense_layers) &.{ "gate_proj", "up_proj", "down_proj" } else &.{ "shared_experts.gate_proj", "shared_experts.up_proj", "shared_experts.down_proj", "routed_expert_down_proj" };
    for (ffn) |b| {
        names[n] = try std.fmt.bufPrint(&buf[n], "model.layers.{d}.mlp.{s}", .{ l, b });
        n += 1;
    }
    return names[0..n];
}

/// The bar a K6 SPEC1 bank's product is held to against its BF16 source on uniform rows: relative RMS error (an
/// identity-Hessian round of random weights; the tiny's measured worst is printed beside it).
const k6_bar: f64 = 2.5e-2;

test "hy4 stq: every trunk linear the tiny STQ pack stores as a trellis bank (attention, dense and shared FFN, latent projections, head) multiplies within the K6 bar of its BF16 source, and kv_b decodes to its source (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    const dec = p.quant.trunk orelse return error.TrunkQuantMissing;
    try testing.expect(p.quant.expert != null and !p.quant.synthetic);
    var owned: std.ArrayList(Arr) = .empty;
    defer {
        for (owned.items) |x| _ = mlx.mlx_array_free(x);
        owned.deinit(testing.allocator);
    }
    var o: Ops = .{ .s = es };
    defer o.deinit();
    var worst: f64 = 0;
    var worst_name: [96]u8 = undefined;
    var worst_len: usize = 0;
    var count: usize = 0;
    for (0..p.config.layers + 1) |l| {
        var buf: [8][96]u8 = undefined;
        var names: [8][]const u8 = undefined;
        const bases: []const []const u8 = if (l == p.config.layers) &.{"lm_head"} else try trunkBases(p.config, l, &buf, &names);
        for (bases) |base| {
            const bank = (try hy4_stq.load(&p.stq, base, dec, &owned, testing.allocator, es)) orelse {
                std.debug.print("{s} is not a trellis bank in the STQ tiny\n", .{base});
                return error.NotTrellis;
            };
            var wn: [112]u8 = undefined;
            const src = p.src.get(try std.fmt.bufPrint(&wn, "{s}.weight", .{base})).?;
            const x = try rows(&o, 7, @intCast(bank.inDim()), count + 1);
            const got = try hy4_stq.apply(&o, x, bank);
            const want = try o.binary(.mm, try o.cast(try o.cast(x, .bfloat16), .float32), try o.transpose(try o.cast(src, .float32), &.{ 1, 0 }));
            const e = try relRms(&o, got, want);
            if (e > worst) {
                worst = e;
                worst_len = base.len;
                @memcpy(worst_name[0..base.len], base);
            }
            count += 1;
        }
        if (l < p.config.layers) {
            var kb: [96]u8 = undefined;
            const base = try std.fmt.bufPrint(&kb, "model.layers.{d}.self_attn.kv_b_proj", .{l});
            const bank = (try hy4_stq.load(&p.stq, base, dec, &owned, testing.allocator, es)).?;
            const dense = try o.own(try hy4_stq.decodeDense(testing.allocator, es, bank));
            var wn: [112]u8 = undefined;
            const src = p.src.get(try std.fmt.bufPrint(&wn, "{s}.weight", .{base})).?;
            try testing.expectEqualSlices(c_int, mlx.getShape(src), mlx.getShape(dense));
            const e = try relRms(&o, dense, src);
            if (e > worst) {
                worst = e;
                worst_len = base.len;
                @memcpy(worst_name[0..base.len], base);
            }
            count += 1;
        }
    }
    diag("[hy4-stq] {d} trunk banks: worst relative RMS {e:.3} ({s}), bar {e:.1}\n", .{ count, worst, worst_name[0..worst_len], k6_bar });
    try testing.expect(worst <= k6_bar);
}

/// Host rows of `a` as f32.
fn hostRows(o: *Ops, a: Arr) ![]const f32 {
    const c = if (mlx.mlx_array_dtype(a) == .float32) try o.contiguous(a) else try o.contiguous(try o.cast(a, .float32));
    try mlx.check(mlx.mlx_array_eval(c));
    return mlx.mlx_array_data_float32(c).?[0..mlx.mlx_array_size(c)];
}

/// The bar the tiny STQ pack's logits are held to against its BF16 source's: mean KL(BF16 || STQ) per row (K6 trunk,
/// K4 PAIR1 experts, identity Hessian, random weights; the measured mean and top-1 agreement are printed beside it).
/// A pack whose narrowest expert group runs below K4 scales it as the KLD scales, by the square of its error
/// (`expertBar`): the two-group tiny (K3 and K4 experts) measures 5.2e-2.
const model_kld_bar: f64 = 5e-2;

test "hy4 stq: the tiny STQ pack (K6 trunk, PAIR1 experts resident in their rate groups, K6 head and embedding) prefills a prompt and decodes a row within the KLD bar of its rates against its BF16 source (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    const vocab: usize = p.config.vocab;
    var ids: [41]u32 = undefined;
    var r = std.Random.DefaultPrng.init(0x4f7);
    for (&ids) |*d| d.* = r.random().uintLessThan(u32, @intCast(vocab - 1)) + 1;
    var o: Ops = .{ .s = es };
    defer o.deinit();
    // The teacher: the BF16 source on the engine, its products as a served BF16 load runs them.
    const want = blk: {
        const m = try hy4_model.Model.init(a, p.config, &p.src, es);
        defer m.deinit();
        const pre = try o.own(try m.forward(ids[0..40]));
        const dec = try o.own(try m.forward(ids[40..41]));
        break :blk try o.own(try o.result(try o.contiguous(try o.concat(&.{ pre, dec }, 0))));
    };
    var narrowest: u32 = std.math.maxInt(u32);
    const got = blk: {
        const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
        defer m.deinit();
        for (m.stq_experts) |maybe| if (maybe) |rb| for (rb.rates[0..rb.count]) |rates| for (rates) |n| {
            narrowest = @min(narrowest, n);
        };
        const pre = try o.own(try m.forward(ids[0..40]));
        const dec = try o.own(try m.forward(ids[40..41]));
        break :blk try o.own(try o.result(try o.contiguous(try o.concat(&.{ pre, dec }, 0))));
    };
    const exl3 = @import("sushi_exl3");
    const scale = expertBar(narrowest) / expert_bar;
    const base_bar: f64 = if (exl3.kernels.int8PrefillActive()) 7.5e-2 else model_kld_bar;
    const kld_bar = base_bar * scale * scale;
    const w = try hostRows(&o, want);
    const g = try hostRows(&o, got);
    var kld_sum: f64 = 0;
    var kld_max: f64 = 0;
    var agree: usize = 0;
    for (0..ids.len) |row| {
        const pw = w[row * vocab ..][0..vocab];
        const pg = g[row * vocab ..][0..vocab];
        const lw = logSumExp(pw);
        const lg = logSumExp(pg);
        var kl: f64 = 0;
        var aw: usize = 0;
        var ag: usize = 0;
        for (pw, pg, 0..) |x, y, i| {
            const lpw = @as(f64, x) - lw;
            kl += @exp(lpw) * (lpw - (@as(f64, y) - lg));
            if (x > pw[aw]) aw = i;
            if (y > pg[ag]) ag = i;
        }
        kld_sum += kl;
        kld_max = @max(kld_max, kl);
        agree += @intFromBool(aw == ag);
    }
    const mean = kld_sum / @as(f64, @floatFromInt(ids.len));
    diag("[hy4-stq] tiny STQ vs BF16 over {d} rows: KLD mean {e:.3}, max {e:.3}; top-1 {d}/{d}; bar {e:.1} (narrowest expert n {d})\n", .{ ids.len, mean, kld_max, agree, ids.len, kld_bar, narrowest });
    try testing.expect(mean <= kld_bar);
}

fn logSumExp(v: []const f32) f64 {
    var mx: f64 = -std.math.inf(f64);
    for (v) |x| mx = @max(mx, x);
    var sum: f64 = 0;
    for (v) |x| sum += @exp(@as(f64, x) - mx);
    return mx + @log(sum);
}

/// The bar the trellis expert chain's routed sum is held to against the BF16 experts' on the same rows and picks:
/// relative RMS. K6 measures 1.9% a linear here (above); K4 has two bits fewer, about 4x that, 7.7% a projection, and
/// an expert chains three (gate, up, down): about 13%. Measured on the tiny: 10.0-13.3% at both widths. An expert read
/// from the wrong bank lands near 1.4, which the test's control shows. A group at a lower rate doubles it a bit fewer
/// (`expertBar`).
const expert_bar: f64 = 1.5e-1;

/// The bar for a layer whose narrowest group runs at `n` halfwords a tile (PAIR1: K = n / 16): K4's, doubled for each
/// bit below 4.
fn expertBar(n: u32) f64 {
    const k: f64 = @as(f64, @floatFromInt(n)) / 16.0;
    return expert_bar * std.math.pow(f64, 2, @max(0, 4 - k));
}

/// The source expert behind each of the pack's experts: the pack writes the router's rows in its group order, each a
/// source row as stored.
fn sourceOrder(o: *Ops, pack_router: Arr, src_router: Arr, out: []u32) !void {
    const pr = try o.contiguous(pack_router);
    const sr = try o.contiguous(src_router);
    try mlx.check(mlx.mlx_array_eval(pr));
    try mlx.check(mlx.mlx_array_eval(sr));
    const d: usize = @intCast(mlx.getShape(pr)[1]);
    const pv = mlx.mlx_array_data_bfloat16(pr).?[0 .. out.len * d];
    const sv = mlx.mlx_array_data_bfloat16(sr).?[0 .. out.len * d];
    for (out, 0..) |*dst, i| {
        dst.* = for (0..out.len) |j| {
            if (std.mem.eql(u16, pv[i * d ..][0..d], sv[j * d ..][0..d])) break @intCast(j);
        } else return error.RouterRowNotInSource;
    }
}

test "hy4 stq: each MoE layer's routed experts through the clamped trellis chain (PAIR1, its rate groups in the router's order) sum the same picks within the bar of their rates against the BF16 experts, at a decode width and a prefill width (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    const c = p.config;
    const g: fwd.MoeGeometry = .{ .top_k = @intCast(c.top_k), .inter = @intCast(c.moe_inter), .scale = c.route_scale, .swiglu_limit = c.swiglu_limit, .eps = c.eps };
    var o: Ops = .{ .s = es };
    defer o.deinit();
    var worst: f64 = 0;
    var r = std.Random.DefaultPrng.init(0xe4);
    for (c.dense_layers..c.layers) |l| {
        var rb = (try hy4_stq.loadExperts(&p.stq, l, es, a)).?;
        defer rb.deinit();
        var nb: [96]u8 = undefined;
        const gate_up = p.src.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.gate_up_proj", .{l})).?;
        const down = p.src.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.down_proj", .{l})).?;
        // The pack's expert i is the source's `order[i]` (the router rows in group order).
        var order: [64]u32 = undefined;
        const pack_router = p.stq.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.gate.weight", .{l})).?;
        try sourceOrder(&o, pack_router, p.src.get(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.gate.weight", .{l})).?, order[0..c.experts]);
        var narrowest: u32 = std.math.maxInt(u32);
        for (rb.rates[0..rb.count]) |rates| for (rates) |n| {
            narrowest = @min(narrowest, n);
        };
        const bar = expertBar(narrowest);
        const src_picks = try a.alloc(u32, c.top_k * 40);
        defer a.free(src_picks);
        // 3 rows take the decode chain, 40 the prefill GEMMs.
        for ([_]usize{ 3, 40 }) |t| {
            const k: usize = c.top_k;
            const picks = try a.alloc(u32, t * k);
            defer a.free(picks);
            const wts = try a.alloc(f32, t * k);
            defer a.free(wts);
            for (0..t) |row| {
                // k distinct experts a row.
                var chosen: usize = 0;
                while (chosen < k) {
                    const e = r.random().uintLessThan(u32, c.experts);
                    if (std.mem.indexOfScalar(u32, picks[row * k ..][0..chosen], e) != null) continue;
                    picks[row * k + chosen] = e;
                    wts[row * k + chosen] = 0.25 + r.random().float(f32);
                    chosen += 1;
                }
            }
            const lat = try o.binary(.mul, try rows(&o, t, c.moe_inter, l * 100 + t), try o.scalar(4, .float32));
            const pk = try o.own(mlx.mlx_array_new_data(picks.ptr, &[_]c_int{ @intCast(t), @intCast(k) }, 2, .uint32));
            const wa = try o.own(mlx.mlx_array_new_data(wts.ptr, &[_]c_int{ @intCast(t), @intCast(k) }, 2, .float32));
            const got = try o.own(try hy4_stq.routed(es, p.quant.expert.?, c.swiglu_limit, &rb, lat, pk, wa));
            for (picks, src_picks[0..picks.len]) |v, *d| d.* = order[v];
            const want = try o.own(try fwd.routedExperts(a, es, lat, wa, null, src_picks[0..picks.len], g, gate_up, down, null));
            const e = try relRms(&o, got, want);
            worst = @max(worst, e / bar * expert_bar);
            // The route split into two expert groups (experts below half, the rest), each at weight 0 outside its
            // group, sums to the whole route's: the chain sums in f32, so the groups add as one.
            {
                const half = c.experts / 2;
                const lo = try a.alloc(f32, t * k);
                defer a.free(lo);
                const hi = try a.alloc(f32, t * k);
                defer a.free(hi);
                for (picks, wts, lo, hi) |pv, wv, *l_, *h_| {
                    l_.* = if (pv < half) wv else 0;
                    h_.* = if (pv < half) 0 else wv;
                }
                const wl = try o.own(mlx.mlx_array_new_data(lo.ptr, &[_]c_int{ @intCast(t), @intCast(k) }, 2, .float32));
                const wh = try o.own(mlx.mlx_array_new_data(hi.ptr, &[_]c_int{ @intCast(t), @intCast(k) }, 2, .float32));
                const parts = try o.binary(.add, try o.own(try hy4_stq.routed(es, p.quant.expert.?, c.swiglu_limit, &rb, lat, pk, wl)), try o.own(try hy4_stq.routed(es, p.quant.expert.?, c.swiglu_limit, &rb, lat, pk, wh)));
                try testing.expect(try relRms(&o, parts, got) <= 1e-6);
            }
            // The control: the BF16 experts one bank over.
            for (picks, src_picks[0..picks.len]) |v, *d| d.* = order[(v + 1) % c.experts];
            const off = try o.own(try fwd.routedExperts(a, es, lat, wa, null, src_picks[0..picks.len], g, gate_up, down, null));
            const e_off = try relRms(&o, got, off);
            diag("[hy4-stq] layer {d} rows {d} ({d} groups, narrowest n {d}): routed relative RMS {e:.3} against the bar {e:.2} (one bank over: {e:.3})\n", .{ l, t, rb.count, narrowest, e, bar, e_off });
            try testing.expect(e_off > 3 * bar);
        }
    }
    try testing.expect(worst <= expert_bar);
}

test "hy4 stq served: the tiny STQ pack loaded through the shared loader, its experts resident, answers the logits the model gives on the pack's tensors, prefill and decode (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    try servedStqSaid(null, exact_bar);
}

test "hy4 stq served: its experts streamed from SSD through a cache of 8 slots a layer (every route one group) answer the same logits (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    try servedStqSaid(8, exact_bar);
}

test "hy4 stq served: through a cache of 4 slots a layer (the prefill's route in groups, each refilling the cache) answer the same logits (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    try servedStqSaid(4, exact_bar);
}

test "hy4 stq served: a decode row over resident experts (the pack's tensors, or a stream holding every expert) waits for the GPU only at its readout (HY4_STQ_TINY)" {
    try residentWaits(null);
    try residentWaits(8);
}

/// HY4_STQ_TINY loaded with its experts streamed through `slots` cache slots a layer (the tiny has 8 experts a layer).
const StreamedTiny = struct {
    config: model_mod.ModelConfig,
    xfm: @import("../trunk.zig").Trunk,

    fn load(s: *StreamedTiny, dir: []const u8, slots: u64) !void {
        const a = testing.allocator;
        const io = std.Io.Threaded.global_single_threaded.io();
        s.config = try model_parse.parseConfig(io, a, dir);
        errdefer s.config.deinit(a);
        s.config.expert_streaming = true;
        s.config.expert_source_dir = try a.dupe(u8, dir);
        s.config.expert_cache_bytes = slots * s.config.num_hidden_layers * (try expertBytes(io, dir));
        var weights = try model_weights.loadWeightsForConfig(io, a, dir, &s.config, false);
        defer weights.deinit();
        model_weights.resolveWeightPrefix(&s.config, &weights);
        s.xfm = try @import("../trunk.zig").Trunk.init(io, a, s.config, &weights);
    }

    fn deinit(s: *StreamedTiny) void {
        s.xfm.deinit();
        s.config.deinit(testing.allocator);
    }
};

/// Ids 1..1000 spread over a prompt.
fn spreadIds(comptime n: usize) [n]u32 {
    var ids: [n]u32 = undefined;
    for (&ids, 0..) |*d, i| d.* = @intCast(1 + (i * 7919) % 1000);
    return ids;
}

test "hy4 stq served: a one-group streamed decode row waits for the GPU at each streamed layer's picks and its slots' release, never at a layer's end, and at its readout (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    // 4 slots of the tiny's 8 experts a layer: no MoE layer is resident, a decode row's picks are one group.
    var t: StreamedTiny = undefined;
    try t.load(dir, 4);
    defer t.deinit();
    const e = t.xfm.expert_stream.?;
    const m = t.xfm.arch_state.hy4flash.model.?;
    var streamed: u64 = 0;
    for (m.config.dense_layers..t.config.num_hidden_layers) |l| if (e.residentRoute(@intCast(l)) == null) {
        streamed += 1;
    };
    try testing.expect(streamed > 0);
    var o: Ops = .{ .s = t.xfm.s };
    defer o.deinit();
    var ids = spreadIds(41);
    _ = try hostRows(&o, try o.own(try t.xfm.forward(try o.own(mlx.mlx_array_new_data(&ids, &[_]c_int{ 1, 40 }, 2, .uint32)))));
    const before = mlx.engine.stats().waits;
    _ = try hostRows(&o, try o.own(try t.xfm.forward(try o.own(mlx.mlx_array_new_data(&ids[40], &[_]c_int{ 1, 1 }, 2, .uint32)))));
    const waits = mlx.engine.stats().waits - before;
    errdefer std.debug.print("a streamed decode row waited {d} times over {d} streamed layers\n", .{ waits, streamed });
    // Single-group deferred release waits once per streamed layer for router picks plus once at readout.
    try testing.expectEqual(streamed + 1, waits);
}

test "hy4 stq served: a streamed prefill chunk read out as nothing, whose last layer nothing waits for, leaves the next chunk's logits a chunk read out whole leaves (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    var t: StreamedTiny = undefined;
    try t.load(dir, 4);
    defer t.deinit();
    const m = t.xfm.arch_state.hy4flash.model.?;
    var o: Ops = .{ .s = t.xfm.s };
    defer o.deinit();
    const ids = spreadIds(40);
    var got: [2][]f32 = undefined;
    var made: usize = 0;
    defer for (got[0..made]) |g| a.free(g);
    for (0..2) |arm| {
        m.reset();
        const first = try o.own(try m.forwardReadout(ids[0..20], if (arm == 0) .none else .all));
        if (arm == 1) _ = try hostRows(&o, first);
        got[arm] = try a.dupe(f32, try hostRows(&o, try o.own(try m.forwardReadout(ids[20..40], .all))));
        made += 1;
    }
    try testing.expectEqualSlices(f32, got[1], got[0]);
}

test "hy4 stq served: with the engine's pool poisoned a streamed decode row gives the clean row's logits (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    var t: StreamedTiny = undefined;
    try t.load(dir, 4);
    defer t.deinit();
    const m = t.xfm.arch_state.hy4flash.model.?;
    var o: Ops = .{ .s = t.xfm.s };
    defer o.deinit();
    const ids = spreadIds(41);
    var got: [2][]f32 = undefined;
    var made: usize = 0;
    defer for (got[0..made]) |g| a.free(g);
    defer mlx.engine.poison.byte = null;
    for (0..2) |arm| {
        mlx.engine.poison.byte = if (arm == 0) null else 0x7f;
        m.reset();
        _ = try hostRows(&o, try o.own(try m.forwardReadout(ids[0..40], .all)));
        got[arm] = try a.dupe(f32, try hostRows(&o, try o.own(try m.forwardReadout(ids[40..41], .all))));
        made += 1;
    }
    try testing.expectEqualSlices(f32, got[0], got[1]);
}

/// The engine's waits over one decode row after a prompt: the row's forward and its logits read to the host.
fn residentWaits(slots: ?u64) !void {
    const Trunk = @import("../trunk.zig").Trunk;
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    var config = try model_parse.parseConfig(io, a, dir);
    defer config.deinit(a);
    config.expert_streaming = slots != null;
    config.expert_source_dir = try a.dupe(u8, dir);
    if (slots) |n| config.expert_cache_bytes = n * config.num_hidden_layers * (try expertBytes(io, dir));
    var weights = try model_weights.loadWeightsForConfig(io, a, dir, &config, false);
    defer weights.deinit();
    model_weights.resolveWeightPrefix(&config, &weights);
    var xfm = try Trunk.init(io, a, config, &weights);
    defer xfm.deinit();
    if (xfm.expert_stream) |e| for (0..config.num_hidden_layers) |l| if (l > 0) try testing.expect(e.residentRoute(@intCast(l)) != null);
    var o: Ops = .{ .s = xfm.s };
    defer o.deinit();
    var ids: [41]u32 = undefined;
    for (&ids, 0..) |*d, i| d.* = @intCast(1 + (i * 7919) % 1000);
    _ = try hostRows(&o, try o.own(try xfm.forward(try o.own(mlx.mlx_array_new_data(&ids, &[_]c_int{ 1, 40 }, 2, .uint32)))));
    const before = mlx.engine.stats().waits;
    _ = try hostRows(&o, try o.own(try xfm.forward(try o.own(mlx.mlx_array_new_data(&ids[40], &[_]c_int{ 1, 1 }, 2, .uint32)))));
    const waits = mlx.engine.stats().waits - before;
    if (waits != 1) std.debug.print("a resident decode row waited {d} times (slots {?d})\n", .{ waits, slots });
    try testing.expectEqual(@as(u64, 1), waits);
}

test "hy4 stq served: --expert-cache-bias on a streamed load raises the decode's cache hit rate, and at its most no decode route misses (HY4_STQ_TINY)" {
    const settings = @import("../model_settings.zig");
    const exact = try streamedDecode(4, .off);
    const preset_max = try streamedDecode(4, .{ .preset = .max });
    const raw_max = try streamedDecode(4, .{ .raw = settings.expert_cache_bias_max });
    // The exact picks miss the cache: the case has something to raise.
    try testing.expect(exact.hits < exact.routes);
    try testing.expect(preset_max.hits * exact.routes > exact.hits * preset_max.routes);
    try testing.expect(raw_max.hits * exact.routes > exact.hits * raw_max.routes);
    try testing.expectEqual(raw_max.routes, raw_max.hits);
}

test "hy4 stq served: a resident stream's log carries no [expert-stream] breakdown, a streamed one's and a resident one's at debug do (HY4_STQ_TINY)" {
    try testing.expectEqual(@as(usize, 0), try breakdownLines(8, .info));
    try testing.expect(try breakdownLines(4, .info) > 0);
    try testing.expect(try breakdownLines(8, .debug) > 0);
}

/// The `[expert-stream]` breakdown lines the server log gets over a 40-row prompt and two decode rows (the forwards the
/// breakdown's schedule names), the tiny STQ pack's experts streamed through `slots` cache slots a layer (8 holds every
/// expert resident), at log level `level`.
fn breakdownLines(slots: u64, level: @import("../log.zig").Level) !usize {
    const log = @import("../log.zig");
    const Trunk = @import("../trunk.zig").Trunk;
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [512]u8 = undefined;
    var path_buf: [600]u8 = undefined;
    const log_path = try std.fmt.bufPrint(&path_buf, "{s}/server.log", .{dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)]});
    const level_was = if (log.isDebug()) log.Level.debug else log.Level.info;
    defer log.setLevel(level_was);
    log.setLevel(level);
    {
        try log.openFile(log_path, 0);
        defer log.closeFile();
        var config = try model_parse.parseConfig(io, a, dir);
        defer config.deinit(a);
        config.expert_streaming = true;
        config.expert_source_dir = try a.dupe(u8, dir);
        config.expert_cache_bytes = slots * config.num_hidden_layers * (try expertBytes(io, dir));
        var weights = try model_weights.loadWeightsForConfig(io, a, dir, &config, false);
        defer weights.deinit();
        model_weights.resolveWeightPrefix(&config, &weights);
        var xfm = try Trunk.init(io, a, config, &weights);
        defer xfm.deinit();
        for (1..config.num_hidden_layers) |l| try testing.expectEqual(slots >= 8, xfm.expert_stream.?.residentRoute(@intCast(l)) != null);
        var o: Ops = .{ .s = xfm.s };
        defer o.deinit();
        var ids: [42]u32 = undefined;
        for (&ids, 0..) |*d, i| d.* = @intCast(1 + (i * 7919) % 1000);
        _ = try hostRows(&o, try o.own(try xfm.forward(try o.own(mlx.mlx_array_new_data(&ids, &[_]c_int{ 1, 40 }, 2, .uint32)))));
        for (ids[40..]) |*id| _ = try hostRows(&o, try o.own(try xfm.forward(try o.own(mlx.mlx_array_new_data(id, &[_]c_int{ 1, 1 }, 2, .uint32)))));
    }
    const text = try tmp.dir.readFileAlloc(testing.io, "server.log", a, .limited(1 << 22));
    defer a.free(text);
    return std.mem.count(u8, text, "[expert-stream] forward=") + std.mem.count(u8, text, "[expert-stream] route forward=");
}

const DecodeRoutes = struct { routes: u64, hits: u64 };

/// The expert stream's routes and cache hits over 24 decode rows after a 40-row prompt, the tiny STQ pack's experts
/// streamed through `slots` cache slots a layer under `--expert-cache-bias` `bias` (as the model setting).
fn streamedDecode(slots: u64, bias: @import("../model_settings.zig").ExpertCacheBias) !DecodeRoutes {
    const Trunk = @import("../trunk.zig").Trunk;
    const settings = @import("../model_settings.zig");
    const expert_stats = @import("../expert_stats.zig");
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const flag_was = settings.expert_cache_bias_flag;
    defer settings.expert_cache_bias_flag = flag_was;
    settings.expert_cache_bias_flag = null;
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    var config = try model_parse.parseConfig(io, a, dir);
    defer config.deinit(a);
    config.expert_streaming = true;
    config.expert_source_dir = try a.dupe(u8, dir);
    config.expert_cache_bytes = slots * config.num_hidden_layers * (try expertBytes(io, dir));
    config.overrides.expert_cache_bias = bias;
    var weights = try model_weights.loadWeightsForConfig(io, a, dir, &config, false);
    defer weights.deinit();
    model_weights.resolveWeightPrefix(&config, &weights);
    var xfm = try Trunk.init(io, a, config, &weights);
    defer xfm.deinit();
    for (1..config.num_hidden_layers) |l| try testing.expect(xfm.expert_stream.?.residentRoute(@intCast(l)) == null);
    var o: Ops = .{ .s = xfm.s };
    defer o.deinit();
    var ids: [64]u32 = undefined;
    for (&ids, 0..) |*d, i| d.* = @intCast(1 + (i * 7919) % 1000);
    _ = try hostRows(&o, try o.own(try xfm.forward(try o.own(mlx.mlx_array_new_data(&ids, &[_]c_int{ 1, 40 }, 2, .uint32)))));
    const before = expert_stats.process.snapshot();
    for (ids[40..]) |*id| _ = try hostRows(&o, try o.own(try xfm.forward(try o.own(mlx.mlx_array_new_data(id, &[_]c_int{ 1, 1 }, 2, .uint32)))));
    const after = expert_stats.process.snapshot();
    const got: DecodeRoutes = .{ .routes = after.routes - before.routes, .hits = after.hits - before.hits };
    var bias_buf: [32]u8 = undefined;
    diag("streamed decode, {d} slots, bias {s}: {d}/{d} hits\n", .{ slots, bias.formatLabel(&bias_buf), got.hits, got.routes });
    return got;
}

/// One routed expert's stored bytes in the pack at `dir`: layer 1's group 0, its banks and scales, over its experts.
fn expertBytes(io: std.Io, dir: []const u8) !u64 {
    _ = io;
    var w = model_weights.Weights.init(testing.allocator);
    defer w.deinit();
    const es = mlx.engine.stream();
    try loadInto(&w, dir, "model-layer-01", es);
    var total: u64 = 0;
    for ([_][]const u8{ "gate", "up", "down" }) |proj| for ([_][]const u8{ "trellis_pm", "suh", "svh" }) |leaf| {
        var nb: [96]u8 = undefined;
        const t = w.get(try std.fmt.bufPrint(&nb, "model.layers.1.mlp.switch_mlp.{s}_proj.g0.{s}", .{ proj, leaf })).?;
        total += mlx.mlx_array_size(t) * mlx.mlx_array_itemsize(t) / @as(u64, @intCast(mlx.getShape(t)[0]));
    };
    return total;
}

test "hy4 stq: an STQ load holds every layer's kv_b BF16, the weight the decode row's absorbed attention reads as stored (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try hy4_model.Model.initWith(testing.allocator, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    for (0..p.config.layers) |l| try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(m.layers[l].attn.kv_b));
}

test "hy4 stq: a decode row's trunk linear through a trellis bank is its one through-bf16 launch, the bytes of the casts around the bf16 launch (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    var owned: std.ArrayList(Arr) = .empty;
    defer {
        for (owned.items) |x| _ = mlx.mlx_array_free(x);
        owned.deinit(testing.allocator);
    }
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const bank = (try hy4_stq.load(&p.stq, "model.layers.1.self_attn.q_b_proj", p.quant.trunk.?, &owned, testing.allocator, es)).?;
    const x = try rows(&o, 1, @intCast(bank.inDim()), 3);
    try mlx.check(mlx.mlx_array_eval(x));
    const want = try o.cast(try hy4_stq.applyStored(&o, x, bank), .float32);
    try mlx.check(mlx.mlx_array_eval(want));
    const before = mlx.engine.stats().dispatches;
    const got = try fwd.linear(&o, x, .{ .w = undefined, .stq = bank });
    try mlx.check(mlx.mlx_array_eval(got));
    try testing.expectEqual(@as(u64, 1), mlx.engine.stats().dispatches - before);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try hostRows(&o, want)), std.mem.sliceAsBytes(try hostRows(&o, got)));
}

/// The served path runs the model's own kernels, a route split into groups summing in f32: within rounding of the
/// reference's.
const exact_bar: f32 = 1e-3;

fn servedStqSaid(slots: ?u64, bar: f32) !void {
    servedStq(slots, bar) catch |e| {
        if (e == error.SkipZigTest) return e;
        var said: [512]u8 = undefined;
        std.debug.print("\nserved stq: {t}: {s}\n", .{ e, mlx.takeError(&said) orelse "(no message)" });
        if (@errorReturnTrace()) |tr| std.debug.dumpErrorReturnTrace(tr);
        return e;
    };
}

const served_steps = [_]usize{ 40, 1, 1, 1, 1, 1, 1, 1, 1 };

fn servedStq(slots: ?u64, bar: f32) !void {
    const streamed = slots != null;
    const hy4_model = @import("hy4_model.zig");
    const Trunk = @import("../trunk.zig").Trunk;
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    var ids: [48]u32 = undefined;
    var vocab: usize = 0;
    var dir_buf: [512]u8 = undefined;
    var dir: []const u8 = undefined;
    var expert_bytes: u64 = 0;
    // The reference: the model over the pack's tensors (the part-1 tests hold it to the BF16 source), each step's last
    // row read to the host before the served load.
    const want = blk: {
        const es = mlx.engine.stream();
        const scope = mlx.engine.enter(es);
        defer scope.end();
        var p = try Packs.open(es);
        defer p.close();
        dir = dir_buf[0..p.stq_dir.len];
        @memcpy(dir_buf[0..p.stq_dir.len], p.stq_dir);
        vocab = p.config.vocab;
        // One routed expert's stored bytes: layer 1's group 0, its banks and scales, over its experts.
        for ([_][]const u8{ "gate", "up", "down" }) |proj| for ([_][]const u8{ "trellis_pm", "suh", "svh" }) |leaf| {
            var nb: [96]u8 = undefined;
            const t = p.stq.get(try std.fmt.bufPrint(&nb, "model.layers.1.mlp.switch_mlp.{s}_proj.g0.{s}", .{ proj, leaf })).?;
            expert_bytes += mlx.mlx_array_size(t) * mlx.mlx_array_itemsize(t) / @as(u64, @intCast(mlx.getShape(t)[0]));
        };
        var r = std.Random.DefaultPrng.init(0x5e7);
        for (&ids) |*d| d.* = r.random().uintLessThan(u32, @intCast(vocab - 1)) + 1;
        const out = try a.alloc(f32, served_steps.len * vocab);
        errdefer a.free(out);
        const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
        defer m.deinit();
        m.req().kv = .dense;
        var o: Ops = .{ .s = es };
        defer o.deinit();
        var at: usize = 0;
        for (served_steps, 0..) |rows_n, i| {
            // The last row's readout alone, as the served forward reads a step: the head's row arm, not its GEMM.
            const last = try hostRows(&o, try o.own(try m.forwardReadout(ids[at .. at + rows_n], .last)));
            @memcpy(out[i * vocab ..][0..vocab], last);
            at += rows_n;
        }
        break :blk out;
    };
    defer a.free(want);
    var config = try model_parse.parseConfig(io, a, dir);
    defer config.deinit(a);
    config.expert_streaming = streamed;
    config.expert_source_dir = try a.dupe(u8, dir);
    if (slots) |n| config.expert_cache_bytes = n * config.num_hidden_layers * expert_bytes;
    var weights = try model_weights.loadWeightsForConfig(io, a, dir, &config, false);
    defer weights.deinit();
    model_weights.resolveWeightPrefix(&config, &weights);
    try testing.expectEqual(!streamed, weights.get("model.layers.1.mlp.switch_mlp.gate_proj.g0.trellis_pm") != null);
    const billed = (try @import("hy4_load.zig").residentLoadBytes(io, a, dir, &config, false, false)).?;
    var xfm = try Trunk.init(io, a, config, &weights);
    defer xfm.deinit();
    try testing.expectEqual(streamed, xfm.expert_stream != null);
    // The bill's resident bytes are the bytes the load holds: the pack's tensors (the experts' as views of their
    // ragged storage, once) and the banks decoded at load in place of their stored bytes.
    {
        const st = &xfm.arch_state.hy4flash;
        var held: u64 = st.model.?.stq_decoded_bytes;
        var it = st.weights.?.map.iterator();
        while (it.next()) |e| held += mlx.mlx_array_size(e.value_ptr.*) * mlx.mlx_array_itemsize(e.value_ptr.*);
        try testing.expectEqual(billed, held);
    }
    var o: Ops = .{ .s = xfm.s };
    defer o.deinit();
    // The served request reads its latent width from the cache's config: a test load's is BF16, as the reference's.
    try testing.expectEqual(@as(@TypeOf(xfm.cache.config.scheme), .off), xfm.cache.config.scheme);
    var at: usize = 0;
    for (served_steps, 0..) |rows_n, i| {
        const arr = try o.own(mlx.mlx_array_new_data(&ids[at], &[_]c_int{ 1, @intCast(rows_n) }, 2, .uint32));
        const got = try hostRows(&o, try o.own(try xfm.forward(arr)));
        at += rows_n;
        const ref = want[i * vocab ..][0..vocab];
        var peak: f32 = 0;
        var worst: f32 = 0;
        for (got[got.len - vocab ..], ref) |x, y| {
            peak = @max(peak, @abs(y));
            worst = @max(worst, @abs(x - y));
        }
        if (worst > bar * peak) {
            std.debug.print("served stq at {d}: worst |Δ| {e:.3} of the peak {e:.3}\n", .{ at - 1, worst, peak });
            return error.OutsideBar;
        }
    }
}

test "hy4 stq: the K6 embedding gathered on the GPU gives EmbedGather.rows' bytes, at block edges, across blocks, in any order and over more blocks than one launch takes (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    var owned: std.ArrayList(Arr) = .empty;
    defer {
        for (owned.items) |x| _ = mlx.mlx_array_free(x);
        owned.deinit(a);
    }
    const bank = (try hy4_stq.load(&p.stq, "model.embed_tokens", p.quant.trunk, &owned, a, es)).?;
    var host = try hy4_stq.EmbedGather.of(a, bank);
    defer host.deinit(a);
    const gpu: @import("hy4_embed.zig").Gather = .{ .bank = bank };
    const v: u32 = p.config.vocab;
    const d: usize = p.config.dim;
    const edges = [_]u32{ 128, 0, 127, v - 1, 5000, 129, 0, v - 128, 77777 };
    // One id from each of 70 blocks, more than one launch's group of blocks, in a scrambled order.
    var spread: [70]u32 = undefined;
    for (&spread, 0..) |*id, i| id.* = @intCast(((i * 37) % 70) * (v / 70) + i % 128);
    // No ids: no rows, as the host gather gives.
    const empty = try gpu.rows(a, es, &.{});
    defer _ = mlx.mlx_array_free(empty);
    try testing.expectEqualSlices(c_int, &.{ 0, @intCast(d) }, mlx.getShape(empty));
    for ([_][]const u32{ &edges, &spread }) |ids| {
        const want = try a.alloc(f32, ids.len * d);
        defer a.free(want);
        try host.rows(a, ids, want);
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const got = try hostRows(&o, try o.own(try gpu.rows(a, es, ids)));
        try testing.expectEqualSlices(u32, @ptrCast(want), @ptrCast(got));
    }
}

test "hy4 stq: after warmKernels a GPU embedding gather of any block count, in any order, makes no pipeline (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try @import("hy4_model.zig").Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    const g = m.embed_gpu orelse return error.TestUnexpectedResult;
    try @import("hy4_warm.zig").warmKernels(m);
    // One id a block, so a gather of n ids decodes n blocks: one launch group and past it.
    var ids: [72]u32 = undefined;
    for (&ids, 0..) |*id, b| id.* = @intCast(b * 128 + b % 128);
    const before = mlx.engine.pipelinesMade().count;
    for ([_]usize{ 1, 2, 3, 5, 9, 17, 31, 32, 33, 40 }) |n| {
        const e = try g.rows(a, es, ids[0..n]);
        defer _ = mlx.mlx_array_free(e);
        try mlx.check(mlx.mlx_array_eval(e));
    }
    // A prompt's ids are in no block order: past one launch's group the parts are joined and taken back into the ids'.
    for ([_]usize{ 33, 40, 65, 72 }) |n| {
        var shuffled: [72]u32 = undefined;
        for (shuffled[0..n], 0..) |*id, i| id.* = ids[(i * 7) % n];
        const e = try g.rows(a, es, shuffled[0..n]);
        defer _ = mlx.mlx_array_free(e);
        try mlx.check(mlx.mlx_array_eval(e));
    }
    // Single-token fused Hadamard gather (`rowFromId`) must also compile zero pipelines after `warmKernels`.
    for ([_]u32{ 0, 1, 63, 127, 128, 255 }) |tid| {
        const id_arr = try mlx.newData(&[_]u32{tid}, &.{1}, .uint32);
        defer _ = mlx.mlx_array_free(id_arr);
        const r = try g.rowFromId(es, id_arr);
        defer _ = mlx.mlx_array_free(r);
        try mlx.check(mlx.mlx_array_eval(r));
    }
    const made = mlx.engine.pipelinesMade().count - before;
    errdefer std.debug.print("gathers after the warm made {d} pipelines\n", .{made});
    try testing.expectEqual(@as(u64, 0), made);
}

test "hy4 stq: embed Gather.rowFromId matches Gather.rows across block boundaries (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try @import("hy4_model.zig").Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    const g = m.embed_gpu orelse return error.TestUnexpectedResult;
    const vocab: u32 = @intCast(p.config.vocab);
    const test_ids = [_]u32{ 0, 1, 63, 127, 128, 129, 255, @min(385, vocab - 1), vocab - 1 };
    for (test_ids) |tid| {
        if (tid >= vocab) continue;
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const want = try hostRows(&o, try o.own(try g.rows(a, es, &.{tid})));
        const id_arr = try o.own(try mlx.newData(&[_]u32{tid}, &.{1}, .uint32));
        const got = try hostRows(&o, try o.own(try g.rowFromId(es, id_arr)));
        try testing.expectEqual(want.len, got.len);
        var max_diff: f32 = 0;
        for (want, got) |w, x| {
            const d = @abs(w - x);
            if (d > max_diff) max_diff = d;
        }
        try testing.expect(max_diff < 1e-4);
    }
}

test "hy4 stq: after warmKernels the head of a joined tick of any width the load serves makes no pipeline (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try @import("hy4_model.zig").Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    // The widest tick the load joins, as the plan's record declares it.
    m.logits_rows = fwd.joinedRowsMax();
    try @import("hy4_warm.zig").warmKernels(m);
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const hc: c_int = @intCast(p.config.hc_mult);
    const dim: c_int = @intCast(p.config.dim);
    // The widths a verify block reads out first: what is not the head's own (the norms, the streams' mix) is made by them.
    var before: u64 = 0;
    var width: c_int = 1;
    while (width <= m.logits_rows) : (width += 1) {
        if (width == fwd.verify_rows_max + 1) before = mlx.engine.pipelinesMade().count;
        const hs = try o.slot();
        try mlx.check(mlx.mlx_zeros(hs, &[_]c_int{ width, hc, dim }, 3, .float32, es));
        const logits = try m.readoutStreams(hs.*, .all);
        defer _ = mlx.mlx_array_free(logits);
        try mlx.check(mlx.mlx_array_eval(logits));
    }
    const made = mlx.engine.pipelinesMade().count - before;
    errdefer std.debug.print("a joined head of {d} to {d} rows after the warm made {d} pipelines\n", .{ fwd.verify_rows_max + 1, m.logits_rows, made });
    try testing.expectEqual(@as(u64, 0), made);
}

test "hy4 stq: the K6 embedding gathered by 128-id block gives each token the row of the whole bank's decode, at block edges and across blocks, in any order (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    var owned: std.ArrayList(Arr) = .empty;
    defer {
        for (owned.items) |x| _ = mlx.mlx_array_free(x);
        owned.deinit(a);
    }
    const bank = (try hy4_stq.load(&p.stq, "model.embed_tokens", p.quant.trunk, &owned, a, es)).?;
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const whole = try o.own(try hy4_stq.decodeDense(a, es, bank)); // [vocab, dim] BF16
    const v: u32 = p.config.vocab;
    const ids = [_]u32{ 128, 0, 127, v - 1, 5000, 129, 0, v - 128, 77777 };
    const d: usize = p.config.dim;
    const got = try a.alloc(f32, ids.len * d);
    defer a.free(got);
    var g = try hy4_stq.EmbedGather.of(a, bank);
    defer g.deinit(a);
    try g.rows(a, &ids, got);
    const idx = try o.own(mlx.mlx_array_new_data(&ids, &[_]c_int{ids.len}, 1, .uint32));
    const want = try hostRows(&o, try o.take(whole, idx, 0));
    // The whole decode is the kernel's product (its f16 Hadamard planes) rounded to BF16; the gather is the exact f32
    // decode. Held per row, to the row's peak: a few f16 and one BF16 rounding apart.
    var worst: f32 = 0;
    var num: f64 = 0;
    var den: f64 = 0;
    for (0..ids.len) |r| {
        var peak: f32 = 0;
        var dmax: f32 = 0;
        for (got[r * d ..][0..d], want[r * d ..][0..d]) |x, y| {
            peak = @max(peak, @abs(y));
            dmax = @max(dmax, @abs(x - y));
            num += (@as(f64, x) - y) * (@as(f64, x) - y);
            den += @as(f64, y) * y;
        }
        worst = @max(worst, dmax / peak);
    }
    const rel = @sqrt(num / den);
    diag("[hy4-stq] embedding gather against the whole decode: worst |Δ| {e:.3} of its row's peak, relative RMS {e:.3}\n", .{ worst, rel });
    try testing.expect(worst <= 1.0 / 64.0 and rel <= 1.0 / 256.0);
}

test "hy4 stq: the host embedding gather keeps the blocks it decoded to its byte cap: a block asked again is read back, not decoded, past the cap the least recently used goes, and every row keeps its bytes (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    var owned: std.ArrayList(Arr) = .empty;
    defer {
        for (owned.items) |x| _ = mlx.mlx_array_free(x);
        owned.deinit(a);
    }
    const bank = (try hy4_stq.load(&p.stq, "model.embed_tokens", p.quant.trunk, &owned, a, es)).?;
    const d: usize = p.config.dim;
    const block_bytes: u64 = d * 128 * @sizeOf(f32);
    var plain = try hy4_stq.EmbedGather.ofWith(a, bank, 0);
    defer plain.deinit(a);
    var g = try hy4_stq.EmbedGather.ofWith(a, bank, 2 * block_bytes);
    defer g.deinit(a);
    // Held at its cap: two blocks' rows, with their ids and last uses.
    const kept = hy4_stq.EmbedGather.cacheBytes(d, 2 * block_bytes);
    try testing.expect(kept >= 2 * block_bytes and kept < 2 * block_bytes + 1024);
    try testing.expectEqual(plain.bytes() + kept, g.bytes());
    // Blocks 0, 1 and 2; two fit.
    const steps = [_]struct { ids: []const u32, decodes: usize }{
        .{ .ids = &.{ 0, 1 }, .decodes = 1 },
        .{ .ids = &.{ 1, 128, 0 }, .decodes = 1 },
        .{ .ids = &.{5}, .decodes = 0 },
        .{ .ids = &.{300}, .decodes = 1 }, // block 1 was used least recently: it goes
        .{ .ids = &.{ 2, 301 }, .decodes = 0 },
        .{ .ids = &.{129}, .decodes = 1 },
    };
    for (steps) |st| {
        const got = try a.alloc(f32, st.ids.len * d);
        defer a.free(got);
        const want = try a.alloc(f32, st.ids.len * d);
        defer a.free(want);
        try plain.rows(a, st.ids, want);
        const before = hy4_stq.EmbedGather.blocks_decoded;
        try g.rows(a, st.ids, got);
        try testing.expectEqual(st.decodes, hy4_stq.EmbedGather.blocks_decoded - before);
        try testing.expectEqualSlices(u32, @ptrCast(want), @ptrCast(got));
    }
    // Dropped, a block the gather held decodes again.
    g.dropBlocks();
    const one = try a.alloc(f32, d);
    defer a.free(one);
    const before = hy4_stq.EmbedGather.blocks_decoded;
    try g.rows(a, &.{129}, one);
    try testing.expectEqual(@as(usize, 1), hy4_stq.EmbedGather.blocks_decoded - before);
}

test "hy4 stq served: a server's streamed load reads the STQ pack's rate-group banks as the stream's layout, not a refusal (HY4_STQ_TINY)" {
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    const io = std.Io.Threaded.global_single_threaded.io();
    const layout = try @import("../expert_store.zig").streamingLayoutOfDir(testing.allocator, io, "hy_v4_flash", dir, 6, 1);
    try testing.expectEqual(@import("../expert_store.zig").Layout.exl3_k4, layout);
}

test "hy4 stq served: the pack's expert banks are checked at the experts' own width, the latent, not the model's (HY4_STQ_TINY)" {
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var config = try model_parse.parseConfig(io, a, dir);
    defer config.deinit(a);
    // The release's experts run at 1536 under a 3072-wide model; the tiny's latent is its width, so the model is
    // widened here to tell the two apart.
    try testing.expectEqual(@as(u32, 128), config.expertGeometry().hidden);
    config.hidden_size = 256;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const pack_index = @import("../pack_index.zig");
    const source = try pack_index.loadSourceIndex(io, arena.allocator(), dir);
    _ = try pack_index.validateExl3Layer(&source, arena.allocator(), &config, "model.layers.1");
}

test "hy4 stq served: a streamed load's budget and fill peak price no union workspace at the release's geometry, as the engine allocates none (Hy4 routes within its cache)" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const streaming_budget = @import("../billing/budget.zig");
    const ep = @import("../expert_plan.zig");
    var config = try model_parse.parseConfigText(io, a, "", @import("hy4_config.zig").release_config);
    defer config.deinit(a);
    // A K2.25 PAIR1 pack's store as it reports itself: one union set, its experts 2.0 MB; the K6 trunk 6.28 GB.
    config.expert_shape = .{ .union_sets = 1 };
    const per: u64 = 2_009_000;
    const r = try streaming_budget.resolveExpertCache(18 << 30, &config, .{ .trunk = 6_280_000_000, .mtp = 0 }, false, per);
    try testing.expectEqual(@as(u64, 0), r.ledger.?.workspace_bytes);
    const cache = try ep.cachePlanBytesForGeometry(r.cache_bytes, config.expertGeometry(), per);
    try testing.expectEqual(@as(u64, 0), cache.workspace_bytes);
    const slots = cache.slots_per_layer;
    try testing.expectEqual(ep.fillPeakBytes(per, slots, slots, cache.bounce_bytes), cache.prefill_peak_bytes);
}

test "hy4 stq served: a request that omits max_tokens gets the release's served output cap, 65,536" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var config = try model_parse.parseConfigText(io, a, "", hy4_config.release_config);
    defer config.deinit(a);
    try testing.expectEqual(@as(u32, 65_536), config.defaultMaxTokens());
    config.overrides.max_tokens = 8_000;
    try testing.expectEqual(@as(u32, 8_000), config.defaultMaxTokens());
}

test "hy4 stq served: with no flag and no setting the release takes the RAM-tier default of its Mac" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const streaming_budget = @import("../billing/budget.zig");
    var config = try model_parse.parseConfigText(io, a, "", hy4_config.release_config);
    defer config.deinit(a);
    try testing.expect(config.serve_defaults.ram_budget);
    try testing.expectEqual(streaming_budget.ramTier(@import("../status.zig").getTotalMemBytes()), streaming_budget.ramDefaultTierFor(&config));
}

test "hy4 stq served: the RAM-tier default holds every routed expert resident, its vision tower beside them, on a 192 or 256 GB Mac and on a 128 GB one, and 392 of 512 slots on a 96 GB one" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const model_load_settings = @import("../model_load/settings.zig");
    const streaming_budget = @import("../billing/budget.zig");
    const bills_machine = @import("../billing/machine.zig");
    var config = try model_parse.parseConfigText(io, a, "", hy4_config.release_config);
    defer config.deinit(a);
    // The 4bpw pack: a 6.28 GB trunk and 512 slots a layer of 3.557 MB experts (74.68 GB), none of Engram's tables
    // (read by row from SSD), and the tower at affine 8 (0.63 GB), which a no-flag load keeps.
    const per: u64 = 3_557_000;
    const vision = model_load_settings.coldLoadVision(&config, true);
    try testing.expect(vision);
    const all = @as(u64, config.expertLayerCount()) * config.keptExperts() * per;
    config.expert_shape = .{ .union_sets = 1, .all_bytes = all };
    const split: model_weights.ResidentSplit = .{ .trunk = 6_280_000_000, .mtp = 0, .vision = 630_000_000 };
    const r = try streaming_budget.resolveExpertCache(1 << 50, &config, split, vision, per);
    const need = r.ledger.?.trunk_bytes + r.ledger.?.vision_bytes + r.ledger.?.cache_bytes;
    try testing.expect(r.ledger.?.resident);
    try testing.expectEqual(@as(u16, 512), r.ledger.?.slots_per_layer);
    const GiB: u64 = 1 << 30;
    const flat = streaming_budget.NeedPlanner.fromStateless(struct {
        fn needAt(budget: u64) ?u64 {
            return budget;
        }
    }.needAt);
    // Each tier's working set is 75% of its RAM, less an 8 GiB margin and the 4 GiB request bill beside the budget.
    for ([_]struct { tier: streaming_budget.RamTier, ram: u64, slots: u16 }{
        .{ .tier = .gb256, .ram = 256, .slots = 512 },
        .{ .tier = .gb192, .ram = 192, .slots = 512 },
        .{ .tier = .gb128, .ram = 128, .slots = 512 },
        .{ .tier = .gb96, .ram = 96, .slots = 392 },
    }) |c| {
        const limits = bills_machine.BudgetLimits{ .ceiling = c.ram * GiB * 3 / 4, .ceiling_name = "the GPU working-set limit", .margin = 8 * GiB, .user_wire = 0, .user_wire_name = "", .user_wire_margin = GiB };
        const d = streaming_budget.ramDefaultBudget(c.tier, need, 4 * GiB, limits, flat);
        const planned = try streaming_budget.resolveExpertCache(d.bytes, &config, split, vision, per);
        errdefer std.debug.print("{s}: budget {d} GiB, slots {d}, cache {d} B\n", .{ @tagName(c.tier), d.bytes >> 30, planned.ledger.?.slots_per_layer, planned.cache_bytes });
        try testing.expectEqual(c.slots, planned.ledger.?.slots_per_layer);
    }
}

test "hy4 stq: a served model's deinit leaves the host arrays the EXL3 kernels cached to its handle, which drops them with the last model of the side (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    const exl3 = @import("sushi_exl3");
    // Another model's cache: arrays the EXL3 module made for its kernels, which a Hy4 model's unload must not free. A
    // later ask for them answers with the same arrays while the cache holds them.
    const other = try exl3.linear.gemmInputs(3, 70, 32);
    const served = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant, .served = true });
    served.deinit();
    const kept = try exl3.linear.gemmInputs(3, 70, 32);
    try testing.expectEqual(other.slots.ctx, kept.slots.ctx);
}

test "hy4 stq: a verify block under the mark of a DFly2 draft at and under the selection threshold holds no more than its new rows and the mark's small state (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    const hy4_model = @import("hy4_model.zig");
    const hy4_ledger = @import("hy4_ledger.zig");
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    var d = try @import("hy4_dfly.zig").Drafter.init(a, m, &p.stq);
    defer d.deinit();
    var rng = std.Random.DefaultPrng.init(0x5e9);
    const inUse = struct {
        fn now() u64 {
            mlx.engine.close();
            mlx.engine.trim();
            return mlx.engine.poolTotal() - mlx.engine.poolFree();
        }
    }.now;
    // At and under the selection threshold (16 keys on the tiny) a draft layer reads every row of its target.
    for ([_]usize{ 8, 16 }) |len| {
        m.reset();
        const ids = try a.alloc(u32, len + 6);
        defer a.free(ids);
        for (ids) |*x| x.* = rng.random().uintLessThan(u32, @intCast(p.config.vocab - 1)) + 1;
        var at: usize = 0;
        while (at < len) : (at += 512) _ = mlx.mlx_array_free(try m.forwardReadout(ids[at..@min(len, at + 512)], .none));
        const in0 = inUse();
        var block = try d.draft(m, 7);
        block.deinit();
        // The verify block's forward under the round's mark: the mark keeps the small state the block replaces (the rings it
        // copies, the open groups, the hidden state), the rows grow in place.
        var mk = try m.mark();
        defer m.dropMark(&mk);
        _ = mlx.mlx_array_free(try m.forwardReadout(ids[len .. len + 6], .none));
        const grown = hy4_ledger.stateBytes(&p.config, 8, len + 6) - hy4_ledger.stateBytes(&p.config, 8, len);
        try testing.expect(inUse() - in0 <= grown + hy4_ledger.pointBytes(&p.config, 8) + hy4_ledger.hiddenBytes(&p.config) + hy4_ledger.pickBytes(&p.config));
    }
}

fn keepRowsFailed(e: anyerror, step: []const u8, at: [3]usize) anyerror {
    std.debug.print("[keep rows] p0 {d} keep {d} in place {d}: {s} failed with {s}\n", .{ at[0], at[1], at[2], step, @errorName(e) });
    return e;
}

const Seg = struct { start: usize, layer: usize, field: usize };

var segs: [4096]Seg = undefined;
var n_segs: usize = 0;

fn markSeg(list: *const std.ArrayList(u8), layer: usize, field: usize) void {
    if (n_segs < segs.len) segs[n_segs] = .{ .start = list.items.len, .layer = layer, .field = field };
    n_segs += 1;
}

fn appendRaw(a: std.mem.Allocator, o: *Ops, list: *std.ArrayList(u8), arr: Arr) !void {
    const c = try o.contiguous(arr);
    try mlx.check(mlx.mlx_array_eval(c));
    const n = mlx.mlx_array_size(c) * mlx.mlx_array_itemsize(c);
    try list.appendSlice(a, (mlx.mlx_array_data_uint8(c) orelse return error.HostRead)[0..n]);
}

/// Every byte of the request's state and handover a round leaves: the point's arrays, the history, the hidden row and
/// each layer's picks.
fn appendRoundState(a: std.mem.Allocator, o: *Ops, m: *@import("hy4_model.zig").Model, list: *std.ArrayList(u8)) !void {
    const hy4_kv = @import("hy4_kv.zig");
    var arrays: [hy4_config.max_layers][hy4_kv.point_arrays]?Arr = undefined;
    const n = m.config.layers;
    try m.capturePoint(arrays[0..n]);
    defer hy4_kv.freeArrays(arrays[0..n]);
    n_segs = 0;
    for (arrays[0..n], 0..) |row, l| for (row, 0..) |maybe, f| if (maybe) |arr| {
        markSeg(list, l, f);
        try appendRaw(a, o, list, arr);
    };
    markSeg(list, 0, 100);
    try list.appendSlice(a, std.mem.sliceAsBytes(m.req().history.items));
    try list.appendSlice(a, std.mem.asBytes(&m.req().pos));
    markSeg(list, 0, 101);
    if (m.req().last_hidden) |h| try appendRaw(a, o, list, h);
    for (m.req().last_picks[0..n], 0..) |maybe, l| if (maybe) |pk| {
        markSeg(list, l, 102);
        try appendRaw(a, o, list, pk.rows);
        markSeg(list, l, 103);
        try appendRaw(a, o, list, pk.keep);
    } else try list.append(a, 0xff);
    markSeg(list, 0, 104);
}

test "hy4 verify: a 6-row verify block's first rows kept in place leave the state, the handover and the next draft as the replay leaves them, for every kept count across the groups, the window and the selection threshold (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    var d = try @import("hy4_dfly.zig").Drafter.init(a, m, &p.stq);
    defer d.deinit();
    var ids: [48]u32 = undefined;
    var rng = std.Random.DefaultPrng.init(0x4b7);
    for (&ids) |*x| x.* = rng.random().uintLessThan(u32, @intCast(p.config.vocab - 1)) + 1;
    const thr: usize = p.config.indexer.group_topk * p.config.indexer.group;
    const starts = [_]usize{ 5, 11, thr - 3, thr - 1, thr, thr + 2, 27 };
    var o: Ops = .{ .s = es };
    defer o.deinit();
    var dispatches: [2]u64 = .{ 0, 0 };
    for (starts) |p0| for (1..6) |keep| {
        var want: std.ArrayList(u8) = .empty;
        defer want.deinit(a);
        var got: std.ArrayList(u8) = .empty;
        defer got.deinit(a);
        for ([_]bool{ false, true }) |in_place| {
            const at: [3]usize = .{ p0, keep, @intFromBool(in_place) };
            m.reset();
            _ = mlx.mlx_array_free(m.forwardReadout(ids[0..p0], .none) catch |e| return keepRowsFailed(e, "prefill", at));
            var mk = try m.mark();
            defer m.dropMark(&mk);
            _ = mlx.mlx_array_free(m.forwardReadout(ids[p0 .. p0 + 6], .all) catch |e| return keepRowsFailed(e, "verify", at));
            const out = if (in_place) &got else &want;
            const s0 = mlx.engine.stats();
            if (in_place) {
                if (!m.keepRowsApplies(&mk, keep)) return keepRowsFailed(error.Hy4PointMismatch, "applies", at);
                m.keepRows(&mk, keep) catch |e| return keepRowsFailed(e, "keepRows", at);
            } else m.rollbackTo(&mk, ids[p0 .. p0 + keep]) catch |e| return keepRowsFailed(e, "rollbackTo", at);
            mlx.engine.close();
            const s1 = mlx.engine.stats();
            dispatches[@intFromBool(in_place)] += s1.dispatches - s0.dispatches;
            {
                var so: Ops = .{ .s = es };
                defer so.deinit();
                appendRoundState(a, &so, m, out) catch |e| return keepRowsFailed(e, "state", at);
            }
            var block = d.draft(m, 9) catch |e| return keepRowsFailed(e, "draft", at);
            defer block.deinit();
            try out.appendSlice(a, std.mem.sliceAsBytes(block.ids));
            const lg = m.forwardReadout(ids[p0 + keep ..][0..1], .last) catch |e| return keepRowsFailed(e, "next row", at);
            defer _ = mlx.mlx_array_free(lg);
            var lo: Ops = .{ .s = es };
            defer lo.deinit();
            try appendRaw(a, &lo, out, lg);
        }
        if (!std.mem.eql(u8, want.items, got.items)) {
            const at = std.mem.indexOfDiff(u8, want.items, got.items) orelse 0;
            var which: Seg = .{ .start = 0, .layer = 0, .field = 999 };
            for (segs[0..@min(n_segs, segs.len)]) |sg| if (sg.start <= at) {
                which = sg;
            };
            std.debug.print("[keep rows] p0 {d} keep {d}: first difference at byte {d}, layer {d} field {d} (0-5 point arrays, 100 history, 101 hidden, 102 picks rows, 103 picks keep)\n", .{ p0, keep, at, which.layer, which.field });
            return error.TestExpectedEqual;
        }
    };
    errdefer std.debug.print("[keep rows] dispatches: replay {d}, in place {d}\n", .{ dispatches[0], dispatches[1] });
    try testing.expect(dispatches[1] < dispatches[0]);
}

test "hy4 verify: markSpan across ring wrap-around matches full mark on keepRows, rollbackTo, double rollback and refuses overflowed spans (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    m.keep_hidden = true;
    var ids: [40]u32 = undefined;
    var rng = std.Random.DefaultPrng.init(0x59a1);
    for (&ids) |*x| x.* = rng.random().uintLessThan(u32, @intCast(p.config.vocab - 1)) + 1;

    // On tiny fixtures `window == 8`: start positions `6` and `13` (`pos % 8` = 6, 5) wrap across slot 7 -> 0 for span 6.
    const w: usize = p.config.window;
    const span: usize = @min(6, w - 1);
    for ([_]usize{ w - 2, w + w - 3 }) |p0| {
        for ([_]usize{ 0, 1, 3 }) |keep| {
            var want: std.ArrayList(u8) = .empty;
            defer want.deinit(a);
            var got: std.ArrayList(u8) = .empty;
            defer got.deinit(a);
            for ([_]bool{ false, true }) |bounded| {
                m.reset();
                _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..p0], .none));
                var mk = if (bounded) try m.markSpan(span) else try m.mark();
                defer m.dropMark(&mk);
                _ = mlx.mlx_array_free(try m.forwardReadout(ids[p0 .. p0 + span], .all));
                const out = if (bounded) &got else &want;
                if (keep == 0) {
                    // Full reject + double rollback (mark stays valid for a second rollback).
                    try m.rollbackTo(&mk, ids[p0 .. p0 + 2]);
                    try m.rollbackTo(&mk, &.{});
                } else if (keep == 1) {
                    try testing.expect(m.keepRowsApplies(&mk, keep));
                    try m.keepRows(&mk, keep);
                } else {
                    try m.rollbackTo(&mk, ids[p0 .. p0 + keep]);
                }
                {
                    var so: Ops = .{ .s = es };
                    defer so.deinit();
                    try appendRoundState(a, &so, m, out);
                }
                const lg = try m.forwardReadout(ids[p0 + keep ..][0..1], .last);
                defer _ = mlx.mlx_array_free(lg);
                var lo: Ops = .{ .s = es };
                defer lo.deinit();
                try appendRaw(a, &lo, out, lg);
            }
            try testing.expectEqualSlices(u8, want.items, got.items);
        }
    }

    // Overflowed span (`req.pos - mk.pos > mk.span`) must be refused by BOTH `keepRowsApplies` and `rollbackTo`.
    m.reset();
    _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..6], .none));
    var mk_small = try m.markSpan(3);
    defer m.dropMark(&mk_small);
    _ = mlx.mlx_array_free(try m.forwardReadout(ids[6..11], .all));
    try testing.expect(!m.keepRowsApplies(&mk_small, 2));
    try testing.expectError(error.Hy4PointMismatch, m.keepRows(&mk_small, 2));
    try testing.expectError(error.Hy4PointMismatch, m.rollbackTo(&mk_small, ids[6..8]));

    // `reserveFor(0)` on a fresh store must still initialize the initial row slab (never leaving `cap == 0` / null bufs).
    m.reset();
    try m.reserveFor(0);
    for (m.reqConst().state[0..m.config.layers], 0..) |*st, l| if (m.layers[l].indexer != null) {
        try testing.expect(st.rows != null and st.rows.?.cap > 0 and st.rows.?.buf(0).ctx != null);
    };
}

/// One site's W_o and the iHC mix after it, on random inputs: `rows` gated rows of `in` through a K6 bank to `d`, four
/// streams of `d`, the mix's weights and both norms.
const OSite = struct {
    bank: hy4_stq.Bank,
    gated: Arr,
    h: Arr,
    post: Arr,
    mix: fwd.Mix,
    norm_w: Arr,
    attn: fwd.Attn,

    fn fillFast(a: std.mem.Allocator, r: std.Random, n: usize, lo: f32, span: f32) ![]f32 {
        const v = try a.alloc(f32, n);
        var local = std.Random.DefaultPrng.init(r.int(u64));
        const scale = span * (1.0 / 8388608.0);
        for (v) |*e| e.* = lo + @as(f32, @floatFromInt(local.next() & 0x7fffff)) * scale;
        return v;
    }

    fn initWeights(o: *Ops, alloc: std.mem.Allocator, rnd: std.Random, in: usize, d: usize) !OSite {
        const exl3 = @import("sushi_exl3");
        const tb = try fastTestBank(alloc, rnd, in, d, 96);
        const tr = try tb.triple(o.s);
        const bank: hy4_stq.Bank = .{ .w = try o.own(tr.w), .suh = try o.own(tr.s), .svh = try o.own(tr.b), .dec = exl3.format.Decode.tabled(.spec1, .w15) };
        const fv = try fillFast(alloc, rnd, 8 * 4 * d, -0.05, 0.1);
        const pnv = try fillFast(alloc, rnd, d, 0.5, 1);
        const nwv = try fillFast(alloc, rnd, d, 0.5, 1);
        const sv = [_]f32{ 0.9, 1.1, 0.7 };
        const basev = [_]f32{ 0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8 };
        var c: OSite = undefined;
        c.bank = bank;
        c.mix = .{ .fn_ = try o.own(mlx.mlx_array_new_data(fv.ptr, &[_]c_int{ 8, @intCast(4 * d) }, 2, .float32)), .scale = try o.own(mlx.mlx_array_new_data(&sv, &[_]c_int{3}, 1, .float32)), .base = try o.own(mlx.mlx_array_new_data(&basev, &[_]c_int{8}, 1, .float32)) };
        c.norm_w = try o.cast(try o.own(mlx.mlx_array_new_data(nwv.ptr, &[_]c_int{@intCast(d)}, 1, .float32)), .bfloat16);
        c.attn.o = .{ .w = undefined, .stq = bank };
        c.attn.post_norm = try o.cast(try o.own(mlx.mlx_array_new_data(pnv.ptr, &[_]c_int{@intCast(d)}, 1, .float32)), .bfloat16);
        for ([_]Arr{ c.norm_w, c.attn.post_norm }) |a| try mlx.check(mlx.mlx_array_eval(a));
        return c;
    }

    fn withRows(base: OSite, o: *Ops, alloc: std.mem.Allocator, rnd: std.Random, in: usize, d: usize, t: c_int) !OSite {
        const tu: usize = @intCast(t);
        const gv = try fillFast(alloc, rnd, tu * in, -2, 4);
        const hv = try fillFast(alloc, rnd, tu * 4 * d, -1, 2);
        const pv = try fillFast(alloc, rnd, tu * 4, -1, 3);
        var c = base;
        c.gated = try o.own(mlx.mlx_array_new_data(gv.ptr, &[_]c_int{ t, @intCast(in) }, 2, .float32));
        c.h = try o.own(mlx.mlx_array_new_data(hv.ptr, &[_]c_int{ t, 4, @intCast(d) }, 3, .float32));
        c.post = try o.own(mlx.mlx_array_new_data(pv.ptr, &[_]c_int{ t, 4 }, 2, .float32));
        for ([_]Arr{ c.gated, c.h, c.post }) |a| try mlx.check(mlx.mlx_array_eval(a));
        return c;
    }

    fn init(o: *Ops, alloc: std.mem.Allocator, rnd: std.Random, in: usize, d: usize, t: c_int) !OSite {
        const w = try initWeights(o, alloc, rnd, in, d);
        return w.withRows(o, alloc, rnd, in, d, t);
    }

    /// W_o's partials and the mix that finishes them: today's pair of launches.
    fn parts(c: OSite, o: *Ops) !fwd.Expanded {
        const p = (try hy4_stq.applyParts(o, c.gated, c.bank)).?;
        return fwd.expandMixNormParts(o, c.h, c.post, p.part, p.nsplit, c.attn, 1e-5, c.mix, 2.0, 1e-6, 1e-6, c.norm_w);
    }
};

fn expectSameExpanded(o: *Ops, want: fwd.Expanded, got: fwd.Expanded) !void {
    for ([_][2]Arr{ .{ want.m, got.m }, .{ want.mixed.post, got.mixed.post }, .{ want.mixed.x, got.mixed.x } }) |pair|
        try expectSameRaw(o, pair[0], pair[1]);
}

fn evalExpanded(e: fwd.Expanded) !void {
    for ([_]Arr{ e.m, e.mixed.post, e.mixed.x }) |a| try mlx.check(mlx.mlx_array_eval(a));
}

/// The release's sparse and sliding W_o, then a small block.
const o_shapes = [_]struct { in: usize, d: usize }{ .{ .in = 8192, .d = 3072 }, .{ .in = 16384, .d = 3072 }, .{ .in = 512, .d = 384 } };

test "hy4 stq: a decode block's iHC mix finishes and norms W_o's partials in its launch, one launch fewer with the bytes of W_o's finish and post norm and the mix after it, at the release's 8,192 and 16,384 to 3,072 and a small block, one row and three, 1,024 lanes and 512, on the machine's arm and SIMD" {
    const exl3 = @import("sushi_exl3");
    const hck = @import("../hc_kernels.zig");
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const tg_was = hck.hc_tg;
    defer hck.hc_tg = tg_was;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x0f17);
    var served: usize = 0;
    for (o_shapes, 0..) |sh, si| {
        var wo: Ops = .{ .s = es };
        defer wo.deinit();
        const base_c = try OSite.initWeights(&wo, arena.allocator(), prng.random(), sh.in, sh.d);
        for ([_]c_int{ 1, 3 }) |t| {
            var co: Ops = .{ .s = es };
            defer co.deinit();
            const c = try base_c.withRows(&co, arena.allocator(), prng.random(), sh.in, sh.d, t);
            for ([_]bool{ false, true }) |simd| {
                const prof: ?exl3.device.Scope = if (simd) exl3.device.withProfile(exl3.device.simdOnly()) else null;
                defer if (prof) |p| p.end();
                for ([_]usize{ 1024, 512 }) |tg| {
                    hck.hc_tg = tg;
                    var o: Ops = .{ .s = es };
                    defer o.deinit();
                    try testing.expect(fwd.oPartsReady(&o, c.h, c.mix, c.attn));
                    // W_o's launch and its finish_rms, as the trunk runs a launch that does not finish its own partials.
                    const c0 = mlx.engine.stats().dispatches;
                    const bank = c.attn.o.stq.?;
                    const one: exl3.trunk.Shared = .{ .p = .{ .trellis = bank.w, .suh = bank.suh, .svh = bank.svh }, .cols = .{ 0, @intCast(bank.outDim()), 0, 0, 0 }, .count = 1 };
                    const eps = try o.own(try mlx.newData(&[_]f32{1e-5}, &.{1}, .float32));
                    var ys: [1]Arr = undefined;
                    try testing.expect(try exl3.linear.linearSharedNormed(es, c.gated, one, bank.dec, &ys, .{ .rows = .{ .exact = true, .thru_bf16 = true }, .decoded_billed = true }, .{ .w = c.attn.post_norm, .eps = eps, .cols = @intCast(bank.outDim()) }));
                    const y = try o.own(ys[0]);
                    const want = try fwd.expandMixNorm(&o, c.h, c.post, y, c.mix, 4, 2.0, 1e-6, 1e-6, c.norm_w);
                    try evalExpanded(want);
                    const chain = mlx.engine.stats().dispatches - c0;
                    const g0 = mlx.engine.stats().dispatches;
                    const got = try c.parts(&o);
                    try evalExpanded(got);
                    const launches = mlx.engine.stats().dispatches - g0;
                    // A byte pin on the GPU class it was proven on: an M1 or M2's last bits differ.
                    if (exl3.kernels.gemmNaxOn()) try expectSameExpanded(&o, want, got);
                    // W_o's launch, then the mix's: its finish_rms launch is none.
                    try testing.expectEqual(chain - 1, launches);
                    if (si < 2) try testing.expectEqual(@as(u64, 2), launches);
                    served += 1;
                }
            }
        }
    }
    try testing.expectEqual(@as(usize, 24), served);
}

test "hy4 stq: on Sushi Cooler W_o's launch finishes its own partials (each output block's last threadgroup to count in) and the iHC mix norms its rows, the bytes and the two launches of W_o's partials and the mix that finishes them, at the release's 8,192 and 16,384 to 3,072 and a small block, one, three and eight rows, 1,024 lanes and 512, on the machine's arm and SIMD" {
    const exl3 = @import("sushi_exl3");
    const hck = @import("../hc_kernels.zig");
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const tg_was = hck.hc_tg;
    defer hck.hc_tg = tg_was;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x0f18);
    var served: usize = 0;
    for (o_shapes) |sh| {
        var wo: Ops = .{ .s = es };
        defer wo.deinit();
        const base_c = try OSite.initWeights(&wo, arena.allocator(), prng.random(), sh.in, sh.d);
        for ([_]c_int{ 1, 3, 8 }) |t| {
            var co: Ops = .{ .s = es };
            defer co.deinit();
            const c = try base_c.withRows(&co, arena.allocator(), prng.random(), sh.in, sh.d, t);
            for ([_]bool{ false, true }) |simd| {
                const prof: ?exl3.device.Scope = if (simd) exl3.device.withProfile(exl3.device.simdOnly()) else null;
                defer if (prof) |p| p.end();
                for ([_]usize{ 1024, 512 }) |tg| {
                    hck.hc_tg = tg;
                    var o: Ops = .{ .s = es };
                    defer o.deinit();
                    const c0 = mlx.engine.stats().dispatches;
                    const want = try c.parts(&o);
                    try evalExpanded(want);
                    const pair = mlx.engine.stats().dispatches - c0;
                    const g0 = mlx.engine.stats().dispatches;
                    const y = (try hy4_stq.applyFinished(&o, c.gated, c.bank)).?;
                    const got = try fwd.expandMixNormRows(&o, c.h, c.post, y, c.attn, 1e-5, c.mix, 2.0, 1e-6, 1e-6, c.norm_w);
                    try evalExpanded(got);
                    try testing.expectEqual(pair, mlx.engine.stats().dispatches - g0);
                    try testing.expectEqual(@as(u64, 2), pair);
                    try expectSameExpanded(&o, want, got);
                    // W_o's rows are its through launch's (`apply`): the finish it took in is the finish's bytes.
                    try expectSameRaw(&o, try hy4_stq.apply(&o, c.gated, c.bank), y);
                    served += 1;
                }
            }
        }
    }
    try testing.expectEqual(@as(usize, 36), served);
    // MLX's stream has no counter page: there W_o's launch leaves its partials for the mix, as before.
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const c = try OSite.init(&o, arena.allocator(), prng.random(), 512, 384, 1);
    var mo: Ops = .{ .s = mlx.gpuStream() };
    defer mo.deinit();
    try testing.expect(try hy4_stq.applyFinished(&mo, c.gated, c.bank) == null);
}

/// A trunk site at the release's geometry: `in` to `out`, finished as `kind` (`project_rows.Counted`'s tags).
const TrunkSite = struct { in: u32, out: u32, kind: enum { thru, stored, normed } };

/// Every trunk site a decode row reaches that leaves partials at the release's geometry: q_a and its norm, q_b, the gate
/// (stored bf16), W_o through its post norm, the shared expert's and the latents' linears, the dense layer's FFN and its
/// post norm. The head's 944 output blocks are past the counter page's counters and keep their finish.
fn releaseTrunkSites() ![5]TrunkSite {
    const c = try hy4_config.parseText(hy4_config.release_config);
    const qk = c.qkDim();
    return .{
        .{ .in = c.dim, .out = c.q_lora, .kind = .normed },
        .{ .in = c.q_lora, .out = c.sparse_heads * qk, .kind = .thru },
        .{ .in = c.dim, .out = c.sliding_heads * c.v_dim, .kind = .stored },
        .{ .in = c.sliding_heads * c.v_dim, .out = c.dim, .kind = .normed },
        .{ .in = c.dim, .out = c.dense_inter, .kind = .thru },
    };
}

/// `n` values in `[lo, lo + span)`, as `dt`.
fn randomArr(o: *Ops, alloc: std.mem.Allocator, rnd: std.Random, shape: []const c_int, lo: f32, span: f32, dt: mlx.mlx_dtype) !Arr {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const v = try alloc.alloc(f32, n);
    var local = std.Random.DefaultPrng.init(rnd.int(u64));
    const scale = span * (1.0 / 8388608.0);
    for (v) |*e| e.* = lo + @as(f32, @floatFromInt(local.next() & 0x7fffff)) * scale;
    const raw = try o.own(mlx.mlx_array_new_data(v.ptr, shape.ptr, @intCast(shape.len), .float32));
    const a = if (dt == .float32) raw else try o.cast(raw, dt);
    try mlx.check(mlx.mlx_array_eval(a));
    return a;
}

/// A trunk site's linear through the trunk's own entry (`hy4_stq`'s): the rows, and the dispatches it made.
fn siteRows(o: *Ops, x: Arr, b: hy4_stq.Bank, kind: @FieldType(TrunkSite, "kind"), norm_w: Arr, eps: f32) !struct { y: Arr, launches: u64 } {
    const c0 = mlx.engine.stats().dispatches;
    const y = switch (kind) {
        .thru => try hy4_stq.apply(o, x, b),
        .stored => try hy4_stq.applyStored(o, x, b),
        .normed => (try hy4_stq.applyNormed(o, x, b, norm_w, eps)).?,
    };
    try mlx.check(mlx.mlx_array_eval(y));
    return .{ .y = y, .launches = mlx.engine.stats().dispatches - c0 };
}

test "hy4 stq: on Sushi Cooler every trunk site a decode row reaches finishes its own partials in its launch at one to three rows (q_a and W_o through their norm at one, the gate stored bf16 from its f32 rows), the bytes of the launch, finish and cast it keeps past them, at the release's shapes, one, three and eight rows, on the machine's arm and SIMD" {
    const exl3 = @import("sushi_exl3");
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x5e1f);
    const rnd = prng.random();
    const dec = exl3.format.Decode.tabled(.spec1, .w15);
    const eps = (try hy4_config.parseText(hy4_config.release_config)).eps;
    var served: usize = 0;
    for (try releaseTrunkSites()) |site| {
        var bo: Ops = .{ .s = es };
        defer bo.deinit();
        const tb = try fastTestBank(alloc, rnd, site.in, site.out, 96);
        const tr = try tb.triple(es);
        const bank: hy4_stq.Bank = .{ .w = try bo.own(tr.w), .suh = try bo.own(tr.s), .svh = try bo.own(tr.b), .dec = dec };
        const norm_w = try randomArr(&bo, alloc, rnd, &.{@intCast(site.out)}, 0.5, 1, .bfloat16);
        for ([_]c_int{ 1, 3, 8 }) |t| {
            const x = try randomArr(&bo, alloc, rnd, &.{ t, @intCast(site.in) }, -2, 4, .float32);
            for ([_]bool{ false, true }) |simd| {
                const prof: ?exl3.device.Scope = if (simd) exl3.device.withProfile(exl3.device.simdOnly()) else null;
                defer if (prof) |p| p.end();
                var o: Ops = .{ .s = es };
                defer o.deinit();
                const got = try siteRows(&o, x, bank, site.kind, norm_w, eps);
                const kind: exl3.project_rows.Counted = switch (site.kind) {
                    .thru => .thru,
                    .stored => .stored,
                    .normed => .{ .normed = .{ .w = norm_w, .eps = try o.own(try mlx.newData(&[_]f32{eps}, &.{1}, .float32)), .cols = @intCast(site.out) } },
                };
                // Up to three rows (a normed launch one): one launch. Past them: the launch and its finish, the stored
                // gate's cast before them.
                try testing.expectEqual(if (t <= exl3.project_rows.countedRowsMax(kind)) @as(u64, 1) else @as(u64, if (site.kind == .stored) 3 else 2), got.launches);
                // The counted launch itself at every row count, the served launch's bytes, where the trunk keeps the
                // finish too.
                const c0 = mlx.engine.stats().dispatches;
                const direct = (try exl3.linear.linearCounted(es, x, .{ .trellis = bank.w, .suh = bank.suh, .svh = bank.svh }, dec, .{ .rows = .{ .exact = true, .thru_bf16 = true }, .decoded_billed = true }, kind)).?;
                _ = try o.own(direct);
                try mlx.check(mlx.mlx_array_eval(direct));
                try testing.expectEqual(@as(u64, 1), mlx.engine.stats().dispatches - c0);
                try testing.expectEqual(mlx.mlx_array_dtype(got.y), mlx.mlx_array_dtype(direct));
                try expectSameRaw(&o, got.y, direct);
                served += 1;
            }
        }
    }
    try testing.expectEqual(@as(usize, 30), served);
    // MLX's stream has no counter page: there every site keeps its launch and finish.
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const tb = try fastTestBank(alloc, rnd, 1024, 1024, 96);
    const tr = try tb.triple(es);
    const p: exl3.Proj = .{ .trellis = try o.own(tr.w), .suh = try o.own(tr.s), .svh = try o.own(tr.b) };
    const x = try randomArr(&o, alloc, rnd, &.{ 1, 1024 }, -2, 4, .float32);
    try testing.expect(try exl3.linear.linearCounted(mlx.gpuStream(), x, p, dec, .{ .rows = .{ .exact = true, .thru_bf16 = true } }, .thru) == null);
}

test "hy4 stq: on Sushi Cooler a SwiGLU's gate and up of up to three rows are one launch over their one input that finishes both banks and leaves the SwiGLU, the bytes of the two launches, two finishes and hy4_chain.swiglu it keeps past them, at the release's shared expert and dense layer, one, three and eight rows, on the machine's arm and SIMD" {
    const exl3 = @import("sushi_exl3");
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x5e20);
    const rnd = prng.random();
    const dec = exl3.format.Decode.tabled(.spec1, .w15);
    const c = try hy4_config.parseText(hy4_config.release_config);
    var served: usize = 0;
    for ([_]u32{ c.moe_inter, c.dense_inter }) |inter| {
        var bo: Ops = .{ .s = es };
        defer bo.deinit();
        var banks: [2]hy4_stq.Bank = undefined;
        for (&banks) |*b| {
            const tb = try fastTestBank(alloc, rnd, c.dim, inter, 96);
            const tr = try tb.triple(es);
            b.* = .{ .w = try bo.own(tr.w), .suh = try bo.own(tr.s), .svh = try bo.own(tr.b), .dec = dec };
        }
        const w: fwd.Swiglu = .{ .gate = .{ .w = undefined, .stq = banks[0] }, .up = .{ .w = undefined, .stq = banks[1] }, .down = undefined };
        for ([_]c_int{ 1, 3, 8 }) |t| {
            const x = try randomArr(&bo, alloc, rnd, &.{ t, @intCast(c.dim) }, -2, 4, .float32);
            for ([_]bool{ false, true }) |simd| {
                const prof: ?exl3.device.Scope = if (simd) exl3.device.withProfile(exl3.device.simdOnly()) else null;
                defer if (prof) |p| p.end();
                var o: Ops = .{ .s = es };
                defer o.deinit();
                var c0 = mlx.engine.stats().dispatches;
                const got = try fwd.swigluAct(&o, x, w, null);
                try mlx.check(mlx.mlx_array_eval(got));
                const launches = mlx.engine.stats().dispatches - c0;
                // Up to three rows: the pair alone. Past them: gate and up, their finishes, the SwiGLU.
                try testing.expectEqual(@as(u64, if (t <= exl3.project_rows.COUNTED_ROWS_MAX) 1 else 5), launches);
                // The pair's launch itself at every row count, the served launch's bytes, where the trunk keeps the five
                // too.
                c0 = mlx.engine.stats().dispatches;
                const direct = (try exl3.linear.linearPairCounted(es, x, .{ .trellis = banks[0].w, .suh = banks[0].suh, .svh = banks[0].svh }, .{ .trellis = banks[1].w, .suh = banks[1].suh, .svh = banks[1].svh }, dec, .{ .rows = .{ .exact = true, .thru_bf16 = true }, .decoded_billed = true })).?;
                _ = try o.own(direct);
                try mlx.check(mlx.mlx_array_eval(direct));
                try testing.expectEqual(@as(u64, 1), mlx.engine.stats().dispatches - c0);
                try expectSameRaw(&o, got, direct);
                served += 1;
            }
        }
    }
    try testing.expectEqual(@as(usize, 12), served);
}

test "hy4 stq: on Sushi Cooler an STQ MoE's latent leaves W_lat_down as stored bf16, one launch up to three rows, the bytes of the f32 latent and the routed experts' cast of it, at the release's shape, one, three and eight rows, on the machine's arm and SIMD" {
    const exl3 = @import("sushi_exl3");
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x5e21);
    const rnd = prng.random();
    const c = try hy4_config.parseText(hy4_config.release_config);
    var served: usize = 0;
    var bo: Ops = .{ .s = es };
    defer bo.deinit();
    const tb = try fastTestBank(alloc, rnd, c.dim, c.moe_inter, 96);
    const tr = try tb.triple(es);
    const lin: fwd.Lin = .{ .w = undefined, .stq = .{ .w = try bo.own(tr.w), .suh = try bo.own(tr.s), .svh = try bo.own(tr.b), .dec = exl3.format.Decode.tabled(.spec1, .w15) } };
    for ([_]c_int{ 1, 3, 8 }) |t| {
        const x = try randomArr(&bo, alloc, rnd, &.{ t, @intCast(c.dim) }, -2, 4, .float32);
        for ([_]bool{ false, true }) |simd| {
            const prof: ?exl3.device.Scope = if (simd) exl3.device.withProfile(exl3.device.simdOnly()) else null;
            defer if (prof) |p| p.end();
            var o: Ops = .{ .s = es };
            defer o.deinit();
            // The f32 latent's launch (its finish past three rows), then the routed experts' cast of it.
            var c0 = mlx.engine.stats().dispatches;
            const want = try o.cast(try fwd.linear(&o, x, lin), .bfloat16);
            try mlx.check(mlx.mlx_array_eval(want));
            try testing.expectEqual(@as(u64, if (t <= exl3.project_rows.COUNTED_ROWS_MAX) 2 else 3), mlx.engine.stats().dispatches - c0);
            c0 = mlx.engine.stats().dispatches;
            const got = try o.cast(try fwd.expertLatent(&o, x, lin, null), .bfloat16);
            try mlx.check(mlx.mlx_array_eval(got));
            try testing.expectEqual(@as(u64, if (t <= exl3.project_rows.COUNTED_ROWS_MAX) 1 else 3), mlx.engine.stats().dispatches - c0);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try hostRows(&o, want)), std.mem.sliceAsBytes(try hostRows(&o, got)));
            served += 1;
        }
    }
    try testing.expectEqual(@as(usize, 6), served);
}

test "hy4 stq: attendGatedCausal and attendRowsGated drop the attention core's glue launches and answer the op chain's bytes" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    defer fwd.chain_kernels_on = true;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x51a7);
    const rnd = prng.random();
    const fill = struct {
        fn f(a: std.mem.Allocator, r: std.Random, n: usize, lo: f32, span: f32) ![]f32 {
            const v = try a.alloc(f32, n);
            for (v) |*e| e.* = lo + r.float(f32) * span;
            return v;
        }
    };

    const g_slide: fwd.AttnGeometry = .{ .heads = 64, .nope = 192, .rope = 64, .v = 256, .latent = 512, .theta = 1e4, .eps = 1e-5 };
    const g_sparse: fwd.AttnGeometry = .{ .heads = 32, .nope = 192, .rope = 64, .v = 256, .latent = 512, .theta = 1e7, .eps = 1e-5 };

    for ([_]struct { g: fwd.AttnGeometry, t: c_int, n: c_int, gathered: bool }{
        .{ .g = g_slide, .t = 1, .n = 512, .gathered = false },
        .{ .g = g_slide, .t = 6, .n = 512, .gathered = false },
        .{ .g = g_sparse, .t = 1, .n = 2048, .gathered = true },
        .{ .g = g_sparse, .t = 6, .n = 2048, .gathered = true },
    }) |case| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const h = case.g.heads;
        const t = case.t;
        const n = case.n;
        const qk = case.g.nope + case.g.rope;
        const qv = try fill.f(alloc, rnd, @intCast(h * t * qk), -1.0, 2.0);
        const cv = try fill.f(alloc, rnd, @intCast((if (case.gathered) t * n else n) * case.g.latent), -0.5, 1.0);
        const pv = try fill.f(alloc, rnd, @intCast((if (case.gathered) t * n else n) * case.g.rope), -0.5, 1.0);
        const kvbv = try fill.f(alloc, rnd, @intCast(h * (case.g.nope + case.g.v) * case.g.latent), -0.1, 0.2);
        const gatev = try fill.f(alloc, rnd, @intCast(t * h * case.g.v), -1.0, 2.0);
        const sinkv = try fill.f(alloc, rnd, @intCast(h), -1.0, 2.0);

        const q = try o.own(mlx.mlx_array_new_data(qv.ptr, &[_]c_int{ h, t, qk }, 3, .float32));
        const c_arr = try o.own(mlx.mlx_array_new_data(cv.ptr, &[_]c_int{ if (case.gathered) t * n else n, case.g.latent }, 2, .float32));
        const pe_arr = try o.cast(try o.own(mlx.mlx_array_new_data(pv.ptr, &[_]c_int{ if (case.gathered) t * n else n, case.g.rope }, 2, .float32)), .bfloat16);
        const kv_b = try o.cast(try o.own(mlx.mlx_array_new_data(kvbv.ptr, &[_]c_int{ h * (case.g.nope + case.g.v), case.g.latent }, 2, .float32)), .bfloat16);
        const gate = try o.cast(try o.own(mlx.mlx_array_new_data(gatev.ptr, &[_]c_int{ t, h * case.g.v }, 2, .float32)), .bfloat16);
        const sinks = try o.own(mlx.mlx_array_new_data(sinkv.ptr, &[_]c_int{h}, 1, .float32));
        var attn: fwd.Attn = undefined;
        attn.kv_b = kv_b;
        attn.sinks = sinks;
        attn.o = .{ .w = try o.zeros(&.{ 1, 1 }, .bfloat16) };
        const kv_b32 = if (t > 1) try o.cast(kv_b, .float32) else null;
        const in: fwd.SpanIn = .{ .gate = gate, .kv_b32 = kv_b32, .whole = false };

        var keep_arr: Arr = undefined;
        if (case.gathered) {
            const kv = try alloc.alloc(bool, @intCast(t * n));
            for (kv, 0..) |*d, i| d.* = (i % 3) != 0;
            keep_arr = try o.own(mlx.mlx_array_new_data(kv.ptr, &[_]c_int{ t, n }, 2, .bool_));
            try mlx.check(mlx.mlx_array_eval(keep_arr));
        }
        for ([_]Arr{ q, c_arr, pe_arr, kv_b, gate, sinks }) |arr| try mlx.check(mlx.mlx_array_eval(arr));
        if (kv_b32) |k32| try mlx.check(mlx.mlx_array_eval(k32));

        fwd.chain_kernels_on = false;
        const d0 = mlx.engine.stats().dispatches;
        const want = if (case.gathered)
            try fwd.attendRowsGated(&o, in, q, c_arr, pe_arr, keep_arr, attn, case.g, null)
        else
            try fwd.attendGatedCausal(&o, in, q, c_arr, pe_arr, attn, case.g, if (t == 1) n - 1 else n - t, if (t == 1) 0 else n, null);
        try mlx.check(mlx.mlx_array_eval(want));
        const off_launches = mlx.engine.stats().dispatches - d0;

        fwd.chain_kernels_on = true;
        const d1 = mlx.engine.stats().dispatches;
        const got = if (case.gathered)
            try fwd.attendRowsGated(&o, in, q, c_arr, pe_arr, keep_arr, attn, case.g, null)
        else
            try fwd.attendGatedCausal(&o, in, q, c_arr, pe_arr, attn, case.g, if (t == 1) n - 1 else n - t, if (t == 1) 0 else n, null);
        try mlx.check(mlx.mlx_array_eval(got));
        const on_launches = mlx.engine.stats().dispatches - d1;

        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try hostRows(&o, want)), std.mem.sliceAsBytes(try hostRows(&o, got)));
        const min_drop: u64 = if (case.gathered) 6 else 8;
        try testing.expect(off_launches >= on_launches + min_drop);
    }
}

const RowTap = struct {
    const Rec = struct { layer: usize, kind: fwd.TapKind, rows: usize, data: []f32 };
    a: std.mem.Allocator,
    recs: std.ArrayList(Rec) = .empty,
    tap: fwd.Tap = undefined,

    fn init(self: *RowTap) void {
        self.tap = .{ .ctx = self, .input = input, .routes = routes, .expert_act = expertAct };
    }

    fn deinit(self: *RowTap) void {
        for (self.recs.items) |r| self.a.free(r.data);
        self.recs.deinit(self.a);
    }

    fn input(ctx: *anyopaque, layer: usize, kind: fwd.TapKind, x: Arr) anyerror!void {
        const self: *RowTap = @ptrCast(@alignCast(ctx));
        if (kind == .expert_in) return;
        var o: Ops = .{ .s = mlx.engine.stream() };
        defer o.deinit();
        const v = try hostRows(&o, x);
        try self.recs.append(self.a, .{ .layer = layer, .kind = kind, .rows = @intCast(mlx.getShape(x)[0]), .data = try self.a.dupe(f32, v) });
    }

    fn routes(_: *anyopaque, _: usize, _: []const u32, _: Arr) anyerror!void {}
    fn expertAct(_: *anyopaque, _: usize, _: Arr, _: []const u32) anyerror!void {}

    fn row(self: *const RowTap, layer: usize, kind: fwd.TapKind, r: usize) ?[]const f32 {
        var at: usize = 0;
        for (self.recs.items) |rec| {
            if (rec.layer != layer or rec.kind != kind) continue;
            const w = rec.data.len / rec.rows;
            if (r < at + rec.rows) return rec.data[(r - at) * w ..][0..w];
            at += rec.rows;
        }
        return null;
    }
};

fn copyF32Bytes(a: std.mem.Allocator, arr: Arr) ![]u8 {
    var o: Ops = .{ .s = mlx.engine.stream() };
    defer o.deinit();
    const c = try o.contiguous(try o.cast(arr, .float32));
    try mlx.check(mlx.mlx_array_eval(c));
    const raw = (mlx.mlx_array_data_float32(c) orelse return error.HostRead)[0..mlx.mlx_array_size(c)];
    return a.dupe(u8, std.mem.sliceAsBytes(raw));
}

test "hy4 hc: a decode step and a 3-row verify block make as many dispatches with the wide mix as with one threadgroup a row, and give its logits (HY4_STQ_TINY)" {
    const hy4_contract = @import("hy4_contract.zig");
    const hy4_hc = @import("hy4_hc.zig");
    const a = testing.allocator;
    Packs.releaseShared();
    const held = try hy4_held.acquire(.stq_openLight);
    const m = held.ld.xfm.arch_state.hy4flash.model orelse return error.Hy4ModelMissing;
    const turn = hy4_contract.openTurn(held.ld.h, &held.ld.config);
    defer turn.end();
    defer hy4_hc.wide_on = true;
    var ids: [44]u32 = undefined;
    var rng = std.Random.DefaultPrng.init(0x4c3);
    for (&ids) |*t| t.* = rng.random().uintLessThan(u32, @intCast(m.config.vocab - 1)) + 1;
    var got: [2][2][]u8 = undefined;
    var made: usize = 0;
    defer for (0..made) |i| a.free(got[i / 2][i % 2]);
    var counts: [2][2]u64 = undefined;
    for ([_]bool{ false, true }, 0..) |on, arm| {
        hy4_hc.wide_on = on;
        m.reset();
        _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..40], .none));
        for ([_][2]usize{ .{ 40, 41 }, .{ 41, 44 } }, 0..) |span, i| {
            const wide_before = hy4_hc.wide_launches;
            const before = mlx.engine.stats().dispatches;
            const lg = try m.forwardReadout(ids[span[0]..span[1]], .all);
            defer _ = mlx.mlx_array_free(lg);
            counts[arm][i] = mlx.engine.stats().dispatches - before;
            try testing.expectEqual(on, hy4_hc.wide_launches > wide_before);
            got[arm][i] = try copyF32Bytes(a, lg);
            made += 1;
        }
    }
    for (0..2) |i| {
        try testing.expectEqual(counts[0][i], counts[1][i]);
        try testing.expectEqualSlices(u8, got[0][i], got[1][i]);
    }
}

test "hy4 hc: a decode step and 3- and 4-row verify blocks make as many dispatches with W_o finishing its own partials (up to o_rows_max rows) as with the iHC mix finishing them, and give its logits (HY4_STQ_TINY)" {
    const hy4_contract = @import("hy4_contract.zig");
    const a = testing.allocator;
    Packs.releaseShared();
    const held = try hy4_held.acquire(.stq_openLight);
    const m = held.ld.xfm.arch_state.hy4flash.model orelse return error.Hy4ModelMissing;
    const turn = hy4_contract.openTurn(held.ld.h, &held.ld.config);
    defer turn.end();
    defer fwd.o_rows_on = true;
    var ids: [48]u32 = undefined;
    var rng = std.Random.DefaultPrng.init(0x4c4);
    for (&ids) |*t| t.* = rng.random().uintLessThan(u32, @intCast(m.config.vocab - 1)) + 1;
    var got: [2][3][]u8 = undefined;
    var made: usize = 0;
    defer for (0..made) |i| a.free(got[i / 3][i % 3]);
    var counts: [2][3]u64 = undefined;
    for ([_]bool{ false, true }, 0..) |on, arm| {
        fwd.o_rows_on = on;
        m.reset();
        _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..40], .none));
        for ([_][2]usize{ .{ 40, 41 }, .{ 41, 44 }, .{ 44, 48 } }, 0..) |span, i| {
            const finished_before = hy4_stq.finished_launches;
            const before = mlx.engine.stats().dispatches;
            const lg = try m.forwardReadout(ids[span[0]..span[1]], .all);
            defer _ = mlx.mlx_array_free(lg);
            counts[arm][i] = mlx.engine.stats().dispatches - before;
            // Every layer's W_o, when on and within its rows.
            const finishes = on and span[1] - span[0] <= fwd.o_rows_max;
            try testing.expectEqual(@as(u64, if (finishes) m.config.layers else 0), hy4_stq.finished_launches - finished_before);
            got[arm][i] = try copyF32Bytes(a, lg);
            made += 1;
        }
    }
    for (0..3) |i| {
        try testing.expectEqual(counts[0][i], counts[1][i]);
        try testing.expectEqualSlices(u8, got[0][i], got[1][i]);
    }
}

test "hy4 verify: 2..8-row blocks match one-row steps (HY4_BF16_TINY)" {
    const hy4_contract = @import("hy4_contract.zig");
    const a = testing.allocator;
    Packs.releaseShared();
    const held = try hy4_held.acquire(.bf16_openLight);
    const m = held.ld.xfm.arch_state.hy4flash.model orelse return error.Hy4ModelMissing;
    const turn = hy4_contract.openTurn(held.ld.h, &held.ld.config);
    defer turn.end();

    const vocab = m.config.vocab;
    const row_bytes = vocab * 4;
    var ids: [64]u32 = undefined;
    var rng = std.Random.DefaultPrng.init(0x9a11);
    for (&ids) |*t| t.* = rng.random().uintLessThan(u32, @intCast(vocab - 1)) + 1;

    for ([_]usize{ 5, 20 }) |pre| {
        for ([_]usize{ 6, 8 }) |block| {
            m.reset();
            const pre_lg = try m.forwardReadout(ids[0..pre], .none);
            _ = mlx.mlx_array_free(pre_lg);
            var step_bytes: [8][]u8 = undefined;
            var made: usize = 0;
            defer for (step_bytes[0..made]) |s| a.free(s);
            for (0..block) |r| {
                const lg = try m.forwardReadout(ids[pre + r .. pre + r + 1], .last);
                defer _ = mlx.mlx_array_free(lg);
                step_bytes[r] = try copyF32Bytes(a, lg);
                made += 1;
            }
            m.reset();
            const pre_lg2 = try m.forwardReadout(ids[0..pre], .none);
            _ = mlx.mlx_array_free(pre_lg2);
            const blg = try m.forwardReadout(ids[pre .. pre + block], .all);
            defer _ = mlx.mlx_array_free(blg);
            const wide = try copyF32Bytes(a, blg);
            defer a.free(wide);
            for (0..block) |r| {
                errdefer std.debug.print("verify width diff on HY4_BF16_TINY pre={d} block={d} row={d}\n", .{ pre, block, r });
                try testing.expectEqualSlices(u8, step_bytes[r], wide[r * row_bytes ..][0..row_bytes]);
            }
        }
    }
}

test "hy4 rows: batchedForward joins two slots as rows of one forward, each its solo bytes (HY4_STQ_TINY)" {
    const hy4_model = @import("hy4_model.zig");
    const hy4_sched = @import("hy4_sched.zig");
    const kv_cache = @import("../kv_cache.zig");
    try mlx.requireGpu();
    hy4_held.releaseHeld();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const exact = mlx.engine.exactF32();
    defer exact.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    m.serves_requests = false;
    const vocab: usize = @intCast(p.config.vocab);
    const vb = vocab * 4;
    var rng = std.Random.DefaultPrng.init(0x62617463);
    var ids: [32]u32 = undefined;
    for (&ids) |*d| d.* = rng.random().uintLessThan(u32, @intCast(p.config.vocab - 1)) + 1;
    const positions = [_]usize{ 9, 20 };
    const n: usize = 2;
    var solo: [2]hy4_model.Request = undefined;
    var joined: [2]hy4_model.Request = undefined;
    var made: usize = 0;
    defer {
        for (solo[0..made]) |*r| r.deinit();
        for (joined[0..made]) |*r| r.deinit();
    }
    for (0..n) |i| {
        solo[i] = try hy4_model.Request.init(a, 0);
        joined[i] = try hy4_model.Request.init(a, 0);
        made += 1;
    }
    for (0..n) |i| {
        {
            const lent = m.lend(&solo[i]);
            defer lent.end();
            _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..positions[i]], .none));
        }
        {
            const lent = m.lend(&joined[i]);
            defer lent.end();
            _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..positions[i]], .none));
        }
    }
    var want: [2][]u8 = undefined;
    var wc: usize = 0;
    defer {
        for (want[0..wc]) |s| a.free(s);
    }
    for (0..n) |i| {
        const lent = m.lend(&solo[i]);
        defer lent.end();
        const lg = try m.forwardReadout(&.{ids[positions[i]]}, .last);
        want[i] = try copyF32Bytes(a, lg);
        wc += 1;
        _ = mlx.mlx_array_free(lg);
    }
    var xfm: @import("../trunk.zig").Trunk = undefined;
    xfm.arch_state = .{};
    xfm.arch_state.hy4flash.model = m;
    xfm.s = es;
    xfm.expert_stream = null;
    var caches: [2]kv_cache.KVCache = undefined;
    var cc: usize = 0;
    defer {
        for (caches[0..cc]) |*c| a.free(c.entries);
    }
    var ctxs: [2]@import("../model_handle.zig").ForwardCtx = undefined;
    var ptrs: [2]*@import("../model_handle.zig").ForwardCtx = undefined;
    var tokens: [2]u32 = undefined;
    var offsets: [2]usize = @splat(0);
    for (0..n) |i| {
        caches[i] = try kv_cache.KVCache.init(a, @intCast(p.config.layers));
        cc += 1;
        caches[i].step = positions[i];
        ctxs[i] = .{
            .cache = &caches[i],
            .moe_seq_offset = &offsets[i],
            .ssm_entries = null,
            .capture_hidden = null,
            .vision_embeddings = null,
            .arch_ctx = .{},
        };
        ctxs[i].arch_ctx.hy4flash.request = &joined[i];
        ptrs[i] = &ctxs[i];
        tokens[i] = ids[positions[i]];
    }
    var dummy: [2]@import("../scheduler.zig").Slot = undefined;
    @memset(std.mem.asBytes(&dummy), 0);
    var slot_ptrs: [2]*@import("../scheduler.zig").Slot = undefined;
    for (0..n) |i| {
        dummy[i].legacy_gen = null;
        slot_ptrs[i] = &dummy[i];
    }
    var batch: []*@import("../scheduler.zig").Slot = slot_ptrs[0..n];
    const out = try hy4_sched.batchedForward(undefined, a, &xfm, &batch, &tokens, &ptrs, &.{}, .{}, null);
    defer {
        for (out) |o| _ = mlx.mlx_array_free(o);
        a.free(out);
    }
    for (0..n) |i| {
        const got = try copyF32Bytes(a, out[i]);
        defer a.free(got);
        try testing.expectEqualSlices(u8, want[i], got[0..vb]);
        try testing.expectEqual(positions[i] + 1, caches[i].step);
    }
}

test "hy4 rows: a joined forward reads the MoE, head and attention-side banks once, not once per row (HY4_STQ_TINY)" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    hy4_held.releaseHeld();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const exact = mlx.engine.exactF32();
    defer exact.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    const n: usize = 8;
    const d: usize = @intCast(p.config.dim);
    const hc: c_int = @intCast(p.config.hc_mult);
    var o: Ops = .{ .s = es };
    defer o.deinit();
    var prng = std.Random.DefaultPrng.init(0x64697370);
    const fxv = try a.alloc(f32, n * d);
    defer a.free(fxv);
    for (fxv) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    const fx = try o.own(mlx.mlx_array_new_data(fxv.ptr, &[_]c_int{ @intCast(n), @intCast(d) }, 2, .float32));
    const hsv = try a.alloc(f32, n * @as(usize, @intCast(hc)) * d);
    defer a.free(hsv);
    for (hsv) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    const hs = try o.own(mlx.mlx_array_new_data(hsv.ptr, &[_]c_int{ @intCast(n), hc, @intCast(d) }, 3, .float32));
    for ([_]Arr{ fx, hs }) |arr| try mlx.check(mlx.mlx_array_eval(arr));
    {
        const d0 = mlx.engine.stats().dispatches;
        for (0..n) |i| {
            const y = try m.ffnOne(1, try o.slice(fx, 0, @intCast(i), @intCast(i + 1)));
            try mlx.check(mlx.mlx_array_eval(y));
            _ = mlx.mlx_array_free(y);
        }
        const solo = mlx.engine.stats().dispatches - d0;
        const d1 = mlx.engine.stats().dispatches;
        const y = try m.ffnOne(1, fx);
        try mlx.check(mlx.mlx_array_eval(y));
        _ = mlx.mlx_array_free(y);
        const joined = mlx.engine.stats().dispatches - d1;
        try testing.expect(joined < solo);
    }
    {
        const d0 = mlx.engine.stats().dispatches;
        for (0..n) |i| {
            const y = try m.readoutStreams(try o.slice(hs, 0, @intCast(i), @intCast(i + 1)), .last);
            try mlx.check(mlx.mlx_array_eval(y));
            _ = mlx.mlx_array_free(y);
        }
        const solo = mlx.engine.stats().dispatches - d0;
        const d1 = mlx.engine.stats().dispatches;
        const y = try m.readoutStreams(hs, .all);
        try mlx.check(mlx.mlx_array_eval(y));
        _ = mlx.mlx_array_free(y);
        const joined = mlx.engine.stats().dispatches - d1;
        try testing.expect(joined < solo);
    }
    const l: usize = 2;
    const attn = m.layers[l].attn;
    const g = m.layers[l].geometry;
    const xv = try a.alloc(f32, n * d);
    defer a.free(xv);
    for (xv) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    const x = try o.own(mlx.mlx_array_new_data(xv.ptr, &[_]c_int{ @intCast(n), @intCast(d) }, 2, .float32));
    try mlx.check(mlx.mlx_array_eval(x));
    var positions: [16]c_int = undefined;
    for (&positions, 0..) |*q, i| q.* = @intCast(3 + i * 7);
    {
        const d0 = mlx.engine.stats().dispatches;
        for (0..n) |i| {
            const one = try fwd.projectAsQ(&o, try o.contiguous(try o.slice(x, 0, @intCast(i), @intCast(i + 1))), attn, g, positions[i], .bfloat16, .float32);
            for ([_]Arr{ one.q, one.c, one.k_pe, one.q_resid, one.q_raw.? }) |arr| try mlx.check(mlx.mlx_array_eval(arr));
        }
        const solo = mlx.engine.stats().dispatches - d0;
        const d1 = mlx.engine.stats().dispatches;
        const joined_pp = try fwd.projectRows(a, &o, x, attn, g, positions[0..n], .bfloat16, .float32);
        defer a.free(joined_pp);
        for (joined_pp) |q| for ([_]Arr{ q.q, q.c, q.k_pe, q.q_resid, q.q_raw.? }) |arr| try mlx.check(mlx.mlx_array_eval(arr));
        const joined = mlx.engine.stats().dispatches - d1;
        try testing.expect(joined < solo);
    }
    {
        const span = m.span_rows;
        const d0 = mlx.engine.stats().dispatches;
        for (0..n) |i| {
            const y = try fwd.linearSpans(&o, try o.slice(x, 0, @intCast(i), @intCast(i + 1)), attn.gate, span);
            try mlx.check(mlx.mlx_array_eval(y));
        }
        const solo = mlx.engine.stats().dispatches - d0;
        const d1 = mlx.engine.stats().dispatches;
        const y = try fwd.linearSpans(&o, x, attn.gate, span);
        try mlx.check(mlx.mlx_array_eval(y));
        const joined = mlx.engine.stats().dispatches - d1;
        try testing.expect(joined < solo);
    }
    {
        const wide = g.heads * g.v;
        const gated = try rows(&o, n, @intCast(wide), 0x6f6f);
        try mlx.check(mlx.mlx_array_eval(gated));
        const d0 = mlx.engine.stats().dispatches;
        for (0..n) |i| {
            const ri: c_int = @intCast(i);
            var ol: fwd.OLeft = .normed;
            const one = try fwd.outputWhole(&o, try o.slice(gated, 0, ri, ri + 1), attn, g, &ol);
            try mlx.check(mlx.mlx_array_eval(one));
        }
        const solo = mlx.engine.stats().dispatches - d0;
        const d1 = mlx.engine.stats().dispatches;
        var ol: fwd.OLeft = .normed;
        const one = try fwd.outputWhole(&o, gated, attn, g, &ol);
        try mlx.check(mlx.mlx_array_eval(one));
        const joined = mlx.engine.stats().dispatches - d1;
        try testing.expectEqual(@as(u64, 1), joined);
        try testing.expectEqual(@as(u64, n), solo);
    }
    {
        const y = try rows(&o, n, d, 0x7070);
        const h = try o.reshape(try rows(&o, n * @as(usize, @intCast(hc)), d, 0x7171), &.{ @intCast(n), hc, @intCast(d) });
        const post = try rows(&o, n, @intCast(hc), 0x7272);
        for ([_]Arr{ y, h, post }) |arr| try mlx.check(mlx.mlx_array_eval(arr));
        const mix = m.layers[l].mix_ffn;
        const d0 = mlx.engine.stats().dispatches;
        for (0..n) |i| {
            const ri: c_int = @intCast(i);
            const em = try fwd.expandWhole(&o, try o.slice(h, 0, ri, ri + 1), try o.slice(post, 0, ri, ri + 1), try o.slice(y, 0, ri, ri + 1), .normed, attn, m.layers[l].geometry.eps, mix, hc, p.config.hc_magnitude, p.config.hc_eps, p.config.eps, attn.post_norm);
            try mlx.check(mlx.mlx_array_eval(em.m));
        }
        const solo = mlx.engine.stats().dispatches - d0;
        const d1 = mlx.engine.stats().dispatches;
        const em = try fwd.expandWhole(&o, h, post, y, .normed, attn, m.layers[l].geometry.eps, mix, hc, p.config.hc_magnitude, p.config.hc_eps, p.config.eps, attn.post_norm);
        try mlx.check(mlx.mlx_array_eval(em.m));
        const joined = mlx.engine.stats().dispatches - d1;
        try testing.expectEqual(@as(u64, 1), joined);
        try testing.expectEqual(@as(u64, n), solo);
    }
}

test "hy4 rows: projectRows over N rows at distinct positions gives each row its solo projected bytes (HY4_STQ_TINY)" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    hy4_held.releaseHeld();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const exact = mlx.engine.exactF32();
    defer exact.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    const l: usize = 2;
    const attn = m.layers[l].attn;
    const g = m.layers[l].geometry;
    const d: usize = @intCast(p.config.dim);
    const n: c_int = fwd.joinedRowsMax();
    const max_joined: usize = @intCast(@import("sushi_exl3").project_rows.NAX_ROWS_MAX);
    var rng = std.Random.DefaultPrng.init(0x70726f6a);
    const xv = try a.alloc(f32, @as(usize, @intCast(n)) * d);
    defer a.free(xv);
    for (xv) |*v| v.* = rng.random().floatNorm(f32) * 0.1;
    const x = mlx.mlx_array_new_data(xv.ptr, &[_]c_int{ n, @intCast(d) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_array_eval(x));
    var positions: [max_joined]c_int = undefined;
    for (&positions, 0..) |*q, i| q.* = @intCast(3 + i * 7);
    var o: Ops = .{ .s = es };
    defer o.deinit();
    var want: [max_joined][5][]u8 = undefined;
    var made: usize = 0;
    defer {
        for (want[0..made]) |row| for (row) |s| a.free(s);
    }
    for (0..@as(usize, @intCast(n))) |i| {
        const ri: c_int = @intCast(i);
        var solo: Ops = .{ .s = es };
        defer solo.deinit();
        const one = try fwd.projectAsQ(&solo, try solo.contiguous(try solo.slice(x, 0, ri, ri + 1)), attn, g, positions[i], .bfloat16, .float32);
        want[i] = .{
            try copyF32Bytes(a, one.q),
            try copyF32Bytes(a, one.c),
            try copyF32Bytes(a, one.k_pe),
            try copyF32Bytes(a, one.q_resid),
            try copyF32Bytes(a, one.q_raw.?),
        };
        made += 1;
    }
    // Past ROWS_NAX_BF16_MAX (16), default STQ projections route through INT8 `projectRowsI8` and BF16 `kv_a`
    // falls through from 16-row `hy4_gemv` to BF16 NAX `mm` (1 ULP difference). Verify 1..16 bit-for-bit against
    // solo, and full-width `projectRows` within 1e-3 relRms under `exact_row32`.
    const exact_n: c_int = @min(n, @import("sushi_exl3").project_rows.exactRowsMax());
    {
        const x_ex = try o.contiguous(try o.slice(x, 0, 0, exact_n));
        const joined_ex = try fwd.projectRows(a, &o, x_ex, attn, g, positions[0..@intCast(exact_n)], .bfloat16, .float32);
        defer a.free(joined_ex);
        for (0..@as(usize, @intCast(exact_n))) |i| {
            const j = joined_ex[i];
            const got = [5][]u8{
                try copyF32Bytes(a, j.q),
                try copyF32Bytes(a, j.c),
                try copyF32Bytes(a, j.k_pe),
                try copyF32Bytes(a, j.q_resid),
                try copyF32Bytes(a, j.q_raw.?),
            };
            defer for (got) |s| a.free(s);
            for (want[i], got) |w, gg| try testing.expectEqualSlices(u8, w, gg);
        }
    }
    if (n > exact_n) {
        const was_exact = hy4_stq.exact_row32;
        hy4_stq.exact_row32 = true;
        defer hy4_stq.exact_row32 = was_exact;
        const gs = try @import("sushi_exl3").linear.GemmScope.begin();
        defer gs.end();
        const joined = try fwd.projectRows(a, &o, x, attn, g, positions[0..@intCast(n)], .bfloat16, .float32);
        defer a.free(joined);
        for (0..@as(usize, @intCast(n))) |i| {
            const j = joined[i];
            const got = [5][]u8{
                try copyF32Bytes(a, j.q),
                try copyF32Bytes(a, j.c),
                try copyF32Bytes(a, j.k_pe),
                try copyF32Bytes(a, j.q_resid),
                try copyF32Bytes(a, j.q_raw.?),
            };
            defer for (got) |s| a.free(s);
            for (want[i], got) |w, gg| {
                const wf = std.mem.bytesAsSlice(f32, w);
                const gf = std.mem.bytesAsSlice(f32, gg);
                try testing.expectEqual(wf.len, gf.len);
                var num: f64 = 0;
                var den: f64 = 0;
                for (wf, gf) |wv, gv| {
                    try testing.expect(std.math.isFinite(gv));
                    num += (@as(f64, gv) - wv) * (@as(f64, gv) - wv);
                    den += @as(f64, wv) * wv;
                }
                try testing.expect(@sqrt(num / @max(den, 1e-12)) < 1e-3);
            }
        }
    }
}

test "hy4 rows: a joined W_o and post_proj_norm over 2 to 8 gated rows gives each row its one-row bytes, W_o's rows up to three and its partials past them (HY4_STQ_TINY)" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    hy4_held.releaseHeld();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const exact = mlx.engine.exactF32();
    defer exact.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    const l: usize = 2;
    const c = p.config;
    const attn = m.layers[l].attn;
    const g = m.layers[l].geometry;
    const mix = m.layers[l].mix_ffn;
    const hc: c_int = @intCast(c.hc_mult);
    const d: usize = @intCast(c.dim);
    const wide: usize = @intCast(g.heads * g.v);
    const y_bytes = d * 4;
    const m_bytes = @as(usize, @intCast(hc)) * d * 4;
    const post_bytes = @as(usize, @intCast(hc)) * 4;
    const widest: usize = @intCast(fwd.joinedRowsMax());
    const max_joined: usize = @intCast(@import("sushi_exl3").project_rows.NAX_ROWS_MAX);
    const bf16_max: usize = @intCast(@import("sushi_exl3").project_rows.ROWS_NAX_BF16_MAX);
    const exact_max: usize = @intCast(@import("sushi_exl3").project_rows.exactRowsMax());
    for (2..widest + 1) |n| {
        const was_exact = hy4_stq.exact_row32;
        if (n > bf16_max) hy4_stq.exact_row32 = true;
        defer hy4_stq.exact_row32 = was_exact;
        const exact_join = n <= exact_max or n > bf16_max;
        const gs = try @import("sushi_exl3").linear.GemmScope.begin();
        defer gs.end();
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const gated = try rows(&o, n, wide, 0x7700 + n);
        const h = try o.reshape(try rows(&o, n * @as(usize, @intCast(hc)), d, 0x7800 + n), &.{ @intCast(n), hc, @intCast(d) });
        const post = try rows(&o, n, @intCast(hc), 0x7900 + n);
        for ([_]Arr{ gated, h, post }) |arr| try mlx.check(mlx.mlx_array_eval(arr));
        var want_y: [max_joined][]u8 = undefined;
        var want_m: [max_joined][]u8 = undefined;
        var want_post: [max_joined][]u8 = undefined;
        var want_x: [max_joined][]u8 = undefined;
        var made: usize = 0;
        defer for (want_y[0..made]) |s| a.free(s);
        defer for (want_m[0..made]) |s| a.free(s);
        defer for (want_post[0..made]) |s| a.free(s);
        defer for (want_x[0..made]) |s| a.free(s);
        for (0..n) |i| {
            const ri: c_int = @intCast(i);
            var solo: Ops = .{ .s = es };
            defer solo.deinit();
            const y = try fwd.outputWhole(&solo, try solo.slice(gated, 0, ri, ri + 1), attn, g, null);
            try mlx.check(mlx.mlx_array_eval(y));
            var left: fwd.OLeft = .normed;
            const one = try fwd.outputWhole(&solo, try solo.slice(gated, 0, ri, ri + 1), attn, g, &left);
            try testing.expect(left == .rows);
            want_y[i] = try copyF32Bytes(a, y);
            const em = try fwd.expandWhole(&solo, try solo.slice(h, 0, ri, ri + 1), try solo.slice(post, 0, ri, ri + 1), one, left, attn, g.eps, mix, hc, c.hc_magnitude, c.hc_eps, c.eps, m.layers[l].post_norm);
            want_m[i] = try copyF32Bytes(a, em.m);
            want_post[i] = try copyF32Bytes(a, em.mixed.post);
            want_x[i] = try copyF32Bytes(a, em.mixed.x);
            made += 1;
        }
        const joined_y = try fwd.outputWhole(&o, gated, attn, g, null);
        try mlx.check(mlx.mlx_array_eval(joined_y));
        const got_y = try copyF32Bytes(a, joined_y);
        defer a.free(got_y);
        const checkBytes = struct {
            fn f(exact_b: bool, want_b: []const u8, got_b: []const u8) !void {
                if (exact_b) {
                    try testing.expectEqualSlices(u8, want_b, got_b);
                    return;
                }
                const wf = std.mem.bytesAsSlice(f32, want_b);
                const gf = std.mem.bytesAsSlice(f32, got_b);
                try testing.expectEqual(wf.len, gf.len);
                var num: f64 = 0;
                var den: f64 = 0;
                for (wf, gf) |wv, gv| {
                    try testing.expect(std.math.isFinite(gv));
                    const diff = @as(f64, gv) - wv;
                    num += diff * diff;
                    den += @as(f64, wv) * wv;
                }
                const rms = if (den > 0) @sqrt(num / den) else @sqrt(num);
                try testing.expect(std.math.isFinite(rms) and rms < 5e-2);
            }
        }.f;
        for (0..n) |i| try checkBytes(exact_join, want_y[i], got_y[i * y_bytes ..][0..y_bytes]);
        var left: fwd.OLeft = .normed;
        const joined = try fwd.outputWhole(&o, gated, attn, g, &left);
        switch (left) {
            .rows => try testing.expect(n <= fwd.o_rows_max),
            .parts => try testing.expect(n > fwd.o_rows_max and n <= fwd.verify_rows_max),
            .normed => try testing.expect(n > fwd.verify_rows_max),
        }
        const em = try fwd.expandWhole(&o, h, post, joined, left, attn, g.eps, mix, hc, c.hc_magnitude, c.hc_eps, c.eps, m.layers[l].post_norm);
        const got_m = try copyF32Bytes(a, em.m);
        defer a.free(got_m);
        const got_post = try copyF32Bytes(a, em.mixed.post);
        defer a.free(got_post);
        const got_x = try copyF32Bytes(a, em.mixed.x);
        defer a.free(got_x);
        for (0..n) |i| {
            try checkBytes(exact_join, want_m[i], got_m[i * m_bytes ..][0..m_bytes]);
            try checkBytes(exact_join, want_post[i], got_post[i * post_bytes ..][0..post_bytes]);
            try checkBytes(exact_join, want_x[i], got_x[i * y_bytes ..][0..y_bytes]);
        }
    }
}

const IhcArm = enum { normed, rows, parts };

/// The write-back's input `y` for one row `ri` of `gated` and `y` (every row when null): `y` as W_o's normed or finished
/// rows, or W_o's partials of `gated` with their split.
fn ihcInput(o: *Ops, arm: IhcArm, y: Arr, gated: Arr, attn: fwd.Attn, ri: ?c_int) !struct { y: Arr, left: fwd.OLeft } {
    const lo: c_int = ri orelse 0;
    const hi: c_int = if (ri) |r| r + 1 else mlx.getShape(y)[0];
    switch (arm) {
        .normed => return .{ .y = try o.slice(y, 0, lo, hi), .left = .normed },
        .rows => return .{ .y = try o.slice(y, 0, lo, hi), .left = .rows },
        .parts => {
            const pr = (try hy4_stq.applyParts(o, try o.slice(gated, 0, lo, hi), attn.o.stq.?)).?;
            return .{ .y = pr.part, .left = .{ .parts = pr.nsplit } };
        },
    }
}

test "hy4 rows: a joined iHC write-back and mix over 2 to 8 rows gives each row its one-row bytes, on W_o's normed rows, finished rows and partials (HY4_STQ_TINY)" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    hy4_held.releaseHeld();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const exact = mlx.engine.exactF32();
    defer exact.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    const l: usize = 2;
    const c = p.config;
    const d: usize = @intCast(c.dim);
    const hc: c_int = @intCast(c.hc_mult);
    const mix = m.layers[l].mix_ffn;
    const attn = m.layers[l].attn;
    const wide: usize = @intCast(m.layers[l].geometry.heads * m.layers[l].geometry.v);
    const x_bytes = d * 4;
    const m_bytes = @as(usize, @intCast(hc)) * d * 4;
    const post_bytes = @as(usize, @intCast(hc)) * 4;
    const widest: usize = @intCast(fwd.joinedRowsMax());
    const max_joined: usize = @intCast(@import("sushi_exl3").project_rows.NAX_ROWS_MAX);
    for (2..widest + 1) |n| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const h = try o.reshape(try rows(&o, n * @as(usize, @intCast(hc)), d, 0x6800 + n), &.{ @intCast(n), hc, @intCast(d) });
        const post = try rows(&o, n, @intCast(hc), 0x6900 + n);
        const y = try rows(&o, n, d, 0x6a00 + n);
        const gated = try rows(&o, n, wide, 0x6b00 + n);
        for ([_]IhcArm{ .normed, .rows, .parts }) |arm| {
            if (arm == .parts and n > fwd.verify_rows_max) continue;
            var want_m: [max_joined][]u8 = undefined;
            var want_post: [max_joined][]u8 = undefined;
            var want_x: [max_joined][]u8 = undefined;
            var made: usize = 0;
            defer for (want_m[0..made]) |s| a.free(s);
            defer for (want_post[0..made]) |s| a.free(s);
            defer for (want_x[0..made]) |s| a.free(s);
            for (0..n) |i| {
                const ri: c_int = @intCast(i);
                var solo: Ops = .{ .s = es };
                defer solo.deinit();
                const one = try ihcInput(&solo, arm, y, gated, attn, ri);
                const em = try fwd.expandWhole(&solo, try solo.slice(h, 0, ri, ri + 1), try solo.slice(post, 0, ri, ri + 1), one.y, one.left, attn, m.layers[l].geometry.eps, mix, hc, c.hc_magnitude, c.hc_eps, c.eps, attn.post_norm);
                want_m[i] = try copyF32Bytes(a, em.m);
                want_post[i] = try copyF32Bytes(a, em.mixed.post);
                want_x[i] = try copyF32Bytes(a, em.mixed.x);
                made += 1;
            }
            const all = try ihcInput(&o, arm, y, gated, attn, null);
            const joined = try fwd.expandWhole(&o, h, post, all.y, all.left, attn, m.layers[l].geometry.eps, mix, hc, c.hc_magnitude, c.hc_eps, c.eps, attn.post_norm);
            const got_m = try copyF32Bytes(a, joined.m);
            defer a.free(got_m);
            const got_post = try copyF32Bytes(a, joined.mixed.post);
            defer a.free(got_post);
            const got_x = try copyF32Bytes(a, joined.mixed.x);
            defer a.free(got_x);
            for (0..n) |i| {
                try testing.expectEqualSlices(u8, want_m[i], got_m[i * m_bytes ..][0..m_bytes]);
                try testing.expectEqualSlices(u8, want_post[i], got_post[i * post_bytes ..][0..post_bytes]);
                try testing.expectEqualSlices(u8, want_x[i], got_x[i * x_bytes ..][0..x_bytes]);
            }
        }
    }
}

fn markReleased(payload: ?*anyopaque) callconv(.c) void {
    const flag: *bool = @ptrCast(@alignCast(payload.?));
    flag.* = true;
}

test "hy4 rows: a row's front split from the joined layer frees the handles it made when a later slice fails" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const cols: usize = 1 << 12;
    const v = try a.alloc(f32, 3 * cols);
    defer a.free(v);
    for (v, 0..) |*x, i| x.* = @floatFromInt(i);
    const shape = [_]c_int{ 3, @intCast(cols) };
    {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const m = try o.own(mlx.mlx_array_new_data(v.ptr, &shape, 2, .float32));
        const f = try hy4_model.Model.rowFront(&o, m, m, m, 1);
        defer f.deinit();
        for ([_]Arr{ f.mid, f.post, f.x }) |got| {
            const bytes = try copyF32Bytes(a, got);
            defer a.free(bytes);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(v[cols .. 2 * cols]), bytes);
        }
    }
    var released = false;
    const m = mlx.mlx_array_new_data_managed_payload(@constCast(v.ptr), &shape, 2, .float32, &released, markReleased);
    {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        while (o.count < o.values.len - 1) _ = try o.slot();
        try testing.expectError(error.GraphTooLarge, hy4_model.Model.rowFront(&o, m, m, m, 0));
    }
    _ = mlx.mlx_array_free(m);
    try testing.expect(released);
}

test "hy4 rows: a load at BF16 KV warms its joined ticks, both attention arms, at every width (HY4_STQ_TINY)" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    m.serves_requests = false;
    // The joined arm is the rows' choice: their KV, never the model's own request's (8-bit by default).
    try @import("hy4_warm.zig").warmJoined(m, 4, .dense);
}

test "hy4 rows: a joined two-row decode finishes W_o once a layer, not once a row (HY4_STQ_TINY)" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    hy4_held.releaseHeld();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const exact = mlx.engine.exactF32();
    defer exact.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    m.serves_requests = false;
    var rng = std.Random.DefaultPrng.init(0x66696e69);
    var ids: [32]u32 = undefined;
    for (&ids) |*d| d.* = rng.random().uintLessThan(u32, @intCast(p.config.vocab - 1)) + 1;
    const positions = [_]usize{ 9, 20 };
    const n: usize = 2;
    var solo: [2]hy4_model.Request = undefined;
    var joined: [2]hy4_model.Request = undefined;
    var made: usize = 0;
    defer {
        for (solo[0..made]) |*r| r.deinit();
        for (joined[0..made]) |*r| r.deinit();
    }
    for (0..n) |i| {
        solo[i] = try hy4_model.Request.init(a, 0);
        joined[i] = try hy4_model.Request.init(a, 0);
        made += 1;
    }
    for (0..n) |i| {
        {
            const lent = m.lend(&solo[i]);
            defer lent.end();
            _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..positions[i]], .none));
        }
        {
            const lent = m.lend(&joined[i]);
            defer lent.end();
            _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..positions[i]], .none));
        }
    }
    const s0 = hy4_stq.finished_launches;
    for (0..n) |i| {
        const lent = m.lend(&solo[i]);
        defer lent.end();
        _ = mlx.mlx_array_free(try m.forwardReadout(&.{ids[positions[i]]}, .last));
    }
    const row_wise = hy4_stq.finished_launches - s0;
    const hy4_joined = @import("hy4_joined.zig");
    var row_segs: [2]hy4_joined.Seg = undefined;
    for (0..n) |i| row_segs[i] = .{ .request = &joined[i], .id = ids[positions[i]] };
    const j0 = hy4_stq.finished_launches;
    _ = mlx.mlx_array_free(try hy4_joined.extendRows(m, row_segs[0..n]));
    const layer_wise = hy4_stq.finished_launches - j0;
    try testing.expect(row_wise > 0);
    try testing.expectEqual(row_wise / 2, layer_wise);
    try testing.expectEqual(@as(u64, 0), row_wise % 2);
}

test "hy4 rows: N requests at different positions, each row's logits and end state its solo one-row step's bytes (HY4_STQ_TINY)" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    hy4_held.releaseHeld();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const exact = mlx.engine.exactF32();
    defer exact.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    m.serves_requests = false;
    const vocab: usize = @intCast(p.config.vocab);
    const vb = vocab * 4;
    var rng = std.Random.DefaultPrng.init(0x726f77);
    var ids: [160]u32 = undefined;
    for (&ids) |*d| d.* = rng.random().uintLessThan(u32, @intCast(p.config.vocab - 1)) + 1;
    const positions = [_]usize{ 3, 7, 11, 16, 21, 27, 34, 42, 55, 63, 71, 80, 92, 101, 113, 127 };
    const widest: usize = @min(@as(usize, @intCast(fwd.joinedRowsMax())), @import("hy4_config.zig").max_concurrent_slots);
    // Solo reference logits at each position depend only on `positions[i]`, not on the joined batch width `n`.
    var s1: [16][]u8 = undefined;
    var s2: [16][]u8 = undefined;
    var c1: usize = 0;
    var c2: usize = 0;
    defer {
        for (s1[0..c1]) |s| a.free(s);
        for (s2[0..c2]) |s| a.free(s);
    }
    for (0..widest) |i| {
        var solo_req = try hy4_model.Request.init(a, 0);
        defer solo_req.deinit();
        const lent = m.lend(&solo_req);
        defer lent.end();
        _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..positions[i]], .none));
        const lg1 = try m.forwardReadout(&.{ids[positions[i]]}, .last);
        s1[i] = try copyF32Bytes(a, lg1);
        c1 += 1;
        _ = mlx.mlx_array_free(lg1);
        const lg2 = try m.forwardReadout(&.{ids[positions[i] + 1]}, .last);
        s2[i] = try copyF32Bytes(a, lg2);
        c2 += 1;
        _ = mlx.mlx_array_free(lg2);
    }
    for (2..widest + 1) |n| {
        const joined = try a.alloc(hy4_model.Request, n);
        defer a.free(joined);
        var made: usize = 0;
        defer for (joined[0..made]) |*r| r.deinit();
        for (0..n) |i| {
            joined[i] = try hy4_model.Request.init(a, 0);
            made += 1;
            const lent = m.lend(&joined[i]);
            defer lent.end();
            _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..positions[i]], .none));
        }
        const hy4_joined = @import("hy4_joined.zig");
        var row_segs: [16]hy4_joined.Seg = undefined;
        for (0..n) |i| row_segs[i] = .{ .request = &joined[i], .id = ids[positions[i]] };
        const exact_join = n <= @as(usize, @intCast(@import("sushi_exl3").project_rows.exactRowsMax()));
        const checkF32Close = struct {
            fn f(exact_b: bool, want_b: []const u8, got_b: []const u8) !void {
                if (exact_b) {
                    try testing.expectEqualSlices(u8, want_b, got_b);
                    return;
                }
                const wf = std.mem.bytesAsSlice(f32, want_b);
                const gf = std.mem.bytesAsSlice(f32, got_b);
                var dot: f64 = 0;
                var wn: f64 = 0;
                var gn: f64 = 0;
                var num: f64 = 0;
                for (wf, gf) |wv, gv| {
                    try testing.expect(std.math.isFinite(gv));
                    const diff = @as(f64, gv) - wv;
                    num += diff * diff;
                    dot += @as(f64, gv) * wv;
                    wn += @as(f64, wv) * wv;
                    gn += @as(f64, gv) * gv;
                }
                const cos = dot / @sqrt(wn * gn);
                const rms = @sqrt(num / wn);
                try testing.expect(std.math.isFinite(cos) and cos > 0.995 and rms < 0.1);
            }
        }.f;
        const j1 = try hy4_joined.extendRows(m, row_segs[0..n]);
        const b1 = try copyF32Bytes(a, j1);
        defer a.free(b1);
        _ = mlx.mlx_array_free(j1);
        for (0..n) |i| try checkF32Close(exact_join, s1[i], b1[i * vb ..][0..vb]);
        for (0..n) |i| row_segs[i] = .{ .request = &joined[i], .id = ids[positions[i] + 1] };
        const j2 = try hy4_joined.extendRows(m, row_segs[0..n]);
        const b2 = try copyF32Bytes(a, j2);
        defer a.free(b2);
        _ = mlx.mlx_array_free(j2);
        for (0..n) |i| try checkF32Close(exact_join, s2[i], b2[i * vb ..][0..vb]);
    }
}

/// A joined tick of `positions.len` requests, each prefilled to its position: the tick's logits bytes and its dispatches.
fn joinedTick(a: std.mem.Allocator, m: *@import("hy4_model.zig").Model, ids: []const u32, positions: []const usize, bytes: *[]u8) !u64 {
    const hy4_model = @import("hy4_model.zig");
    const n = positions.len;
    const reqs = try a.alloc(hy4_model.Request, n);
    defer a.free(reqs);
    var made: usize = 0;
    defer for (reqs[0..made]) |*r| r.deinit();
    for (positions, 0..) |p, i| {
        reqs[i] = try hy4_model.Request.init(a, 0);
        made = i + 1;
        const lent = m.lend(&reqs[i]);
        defer lent.end();
        _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..p], .none));
    }
    const hy4_joined = @import("hy4_joined.zig");
    var tick: [16]hy4_joined.Seg = undefined;
    for (positions, 0..) |p, i| tick[i] = .{ .request = &reqs[i], .id = ids[p] };
    const d0 = mlx.engine.stats().dispatches;
    const j = try hy4_joined.extendRows(m, tick[0..n]);
    defer _ = mlx.mlx_array_free(j);
    try mlx.check(mlx.mlx_array_eval(j));
    const d = mlx.engine.stats().dispatches - d0;
    bytes.* = try copyF32Bytes(a, j);
    return d;
}

test "hy4 rows: a joined tick of rows all past the window runs its sliding layers' attention once for every row, with each row's bytes (HY4_STQ_TINY)" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    hy4_held.releaseHeld();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const exact = mlx.engine.exactF32();
    defer exact.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    m.serves_requests = false;
    defer fwd.joined_attention_on = true;
    var rng = std.Random.DefaultPrng.init(0x6a6f6e61);
    var ids: [64]u32 = undefined;
    for (&ids) |*d| d.* = rng.random().uintLessThan(u32, @intCast(p.config.vocab - 1)) + 1;
    // The tiny's window is 8: every row has more than a window behind it.
    const positions = [_]usize{ 9, 10, 13, 17, 20, 25, 31, 40 };
    // Dispatches of the whole tick on the tiny's 3 sliding layers, grouped and one row at a time:
    // on SIMD `rows == 1` (`tgrp = 1 <= 4`), `tryCountedBf16` eliminates 13 `rows_finish` dispatches (`251 -> 238`);
    // at `rows == 4, 8` SIMD lacks NAX shared-MoE fold (+40 dispatches on both grouped and per-row, same savings).
    // Rejoining adjacent slices of each grouped latent is a view, saving one launch per sliding layer.
    const counts: [3][3]u64 = if (@import("sushi_exl3").kernels.gemmNaxOn())
        .{ .{ 1, 251, 251 }, .{ 4, 404, 449 }, .{ 8, 631, 748 } }
    else
        .{ .{ 1, 238, 238 }, .{ 4, 444, 489 }, .{ 8, 671, 788 } };
    for (counts) |want| {
        const n: usize = @intCast(want[0]);
        fwd.joined_attention_on = false;
        var rows_bytes: []u8 = undefined;
        const per_row = try joinedTick(a, m, &ids, positions[0..n], &rows_bytes);
        defer a.free(rows_bytes);
        fwd.joined_attention_on = true;
        var grouped_bytes: []u8 = undefined;
        const grouped = try joinedTick(a, m, &ids, positions[0..n], &grouped_bytes);
        defer a.free(grouped_bytes);
        errdefer std.debug.print("{d} rows: {d} dispatches grouped, {d} a row at a time\n", .{ n, grouped, per_row });
        try testing.expectEqualSlices(u8, rows_bytes, grouped_bytes);
        try testing.expectEqual(want[1], grouped);
        try testing.expectEqual(want[2], per_row);
    }
}

test "hy4 rows: groups of 1 to 8 rows at different positions, to a 16-row join, give each group its solo verify's logits, byte for byte (HY4_STQ_TINY)" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    hy4_held.releaseHeld();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const exact = mlx.engine.exactF32();
    defer exact.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    m.serves_requests = false;
    m.keep_hidden = true;
    const vocab: usize = @intCast(p.config.vocab);
    var rng = std.Random.DefaultPrng.init(0x67727073);
    var ids: [96]u32 = undefined;
    for (&ids) |*d| d.* = rng.random().uintLessThan(u32, @intCast(p.config.vocab - 1)) + 1;
    const Case = struct { starts: [3]usize, widths: [3]usize, n: usize };
    const cases = [_]Case{
        .{ .starts = .{ 3, 9, 21 }, .widths = .{ 1, 3, 4 }, .n = 3 },
        .{ .starts = .{ 4, 12, 22 }, .widths = .{ 5, 6, 5 }, .n = 3 },
        .{ .starts = .{ 2, 10, 0 }, .widths = .{ 8, 8, 0 }, .n = 2 },
    };
    for (cases) |c| {
        const starts = c.starts;
        const widths = c.widths;
        const n = c.n;
        var total: usize = 0;
        for (widths[0..n]) |w| total += w;
        try testing.expect(total <= @as(usize, @intCast(fwd.joinedRowsMax())));
        var solo: [3]hy4_model.Request = undefined;
        var joined: [3]hy4_model.Request = undefined;
        var made: usize = 0;
        defer {
            for (solo[0..made]) |*r| r.deinit();
            for (joined[0..made]) |*r| r.deinit();
        }
        for (0..n) |i| {
            solo[i] = try hy4_model.Request.init(a, 0);
            joined[i] = try hy4_model.Request.init(a, 0);
            made = i + 1;
            for ([_]*hy4_model.Request{ &solo[i], &joined[i] }) |r| {
                const lent = m.lend(r);
                defer lent.end();
                try m.reserveFor(starts[i] + widths[i]);
                _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..starts[i]], .none));
            }
        }
        var want: [3][]u8 = undefined;
        var wc: usize = 0;
        defer for (want[0..wc]) |b| a.free(b);
        for (0..n) |i| {
            const lent = m.lend(&solo[i]);
            defer lent.end();
            const lg = try m.forwardServed(ids[starts[i]..][0..widths[i]], null, .all);
            defer _ = mlx.mlx_array_free(lg);
            want[i] = try copyF32Bytes(a, lg);
            wc = i + 1;
        }
        const hy4_joined = @import("hy4_joined.zig");
        var groups: [3]hy4_joined.Group = undefined;
        for (0..n) |i| groups[i] = .{ .request = &joined[i], .ids = ids[starts[i]..][0..widths[i]] };
        const all = try hy4_joined.extendGroups(m, groups[0..n]);
        defer _ = mlx.mlx_array_free(all);
        const joined_bytes = try copyF32Bytes(a, all);
        defer a.free(joined_bytes);
        const exact_join = total <= @as(usize, @intCast(@import("sushi_exl3").project_rows.exactRowsMax()));
        var row: usize = 0;
        for (0..n) |i| {
            const nb = widths[i] * vocab;
            const got_b = joined_bytes[row * vocab * 4 ..][0 .. nb * 4];
            if (exact_join) {
                errdefer std.debug.print("group {d} ({d} rows at {d}): not its solo verify's bytes\n", .{ i, widths[i], starts[i] });
                try testing.expectEqualSlices(u8, want[i], got_b);
            } else {
                const wf = std.mem.bytesAsSlice(f32, want[i]);
                const gf = std.mem.bytesAsSlice(f32, got_b);
                var dot: f64 = 0;
                var wn: f64 = 0;
                var gn: f64 = 0;
                var num: f64 = 0;
                for (wf, gf) |wv, gv| {
                    try testing.expect(std.math.isFinite(gv));
                    const diff = @as(f64, gv) - wv;
                    num += diff * diff;
                    dot += @as(f64, gv) * wv;
                    wn += @as(f64, wv) * wv;
                    gn += @as(f64, gv) * gv;
                }
                const cos = dot / @sqrt(wn * gn);
                const rms = @sqrt(num / wn);
                errdefer std.debug.print("group {d} ({d} rows at {d}): cos={d:.5} rms={d:.5}\n", .{ i, widths[i], starts[i], cos, rms });
                try testing.expect(std.math.isFinite(cos) and cos > 0.995 and rms < 0.1);
            }
            row += widths[i];
        }
        try testing.expectEqual(total, row);
    }
}

test "hy4 rows: a shared router at every width 2..8 gives each row its one-row picks and weights, rows from different positions" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const exact = mlx.engine.exactF32();
    defer exact.end();

    const a = testing.allocator;
    const e: c_int = 512;
    const d: c_int = 3072;
    const k: c_int = 16;
    var o: Ops = .{ .s = es };
    defer o.deinit();
    var prng = std.Random.DefaultPrng.init(0x726f);
    const rnd = prng.random();
    const wv = try a.alloc(f32, @intCast(e * d));
    defer a.free(wv);
    for (wv) |*v| v.* = rnd.floatNorm(f32) * 0.05;
    const bv = try a.alloc(f32, @intCast(e));
    defer a.free(bv);
    for (bv) |*v| v.* = rnd.floatNorm(f32) * 0.1;
    const max_w: c_int = fwd.joinedRowsMax();
    const xvv = try a.alloc(f32, @intCast(max_w * d));
    defer a.free(xvv);
    for (0..@as(usize, @intCast(max_w))) |r| {
        const scale: f32 = @floatFromInt(r + 1);
        for (xvv[@as(usize, @intCast(r)) * @as(usize, @intCast(d)) ..][0..@as(usize, @intCast(d))]) |*v| v.* = rnd.floatNorm(f32) * scale + scale;
    }
    const w = try o.cast(try o.own(mlx.mlx_array_new_data(wv.ptr, &[_]c_int{ e, d }, 2, .float32)), .bfloat16);
    const bias = try o.own(mlx.mlx_array_new_data(bv.ptr, &[_]c_int{e}, 1, .float32));
    const x_all = try o.own(mlx.mlx_array_new_data(xvv.ptr, &[_]c_int{ max_w, d }, 2, .float32));
    for ([_]Arr{ w, bias, x_all }) |arr| try mlx.check(mlx.mlx_array_eval(arr));
    const router: fwd.Router = .{ .weight = w, .bias = bias };
    const row_bytes: usize = @as(usize, @intCast(k)) * 4;
    var t: c_int = 2;
    while (t <= max_w) : (t += 1) {
        var ro: Ops = .{ .s = es };
        defer ro.deinit();
        const x = try ro.contiguous(try ro.slice(x_all, 0, 0, t));
        try mlx.check(mlx.mlx_array_eval(x));
        const wide = try fwd.routeMapped(&ro, x, router, k, 3.998, null);
        const wbytes = try copyF32Bytes(a, wide.routed.weights);
        defer a.free(wbytes);
        const pbytes = try copyF32Bytes(a, wide.routed.picks);
        defer a.free(pbytes);
        for (0..@as(usize, @intCast(t))) |r| {
            const ri: c_int = @intCast(r);
            const one = try fwd.routeMapped(&ro, try ro.contiguous(try ro.slice(x_all, 0, ri, ri + 1)), router, k, 3.998, null);
            const w1 = try copyF32Bytes(a, one.routed.weights);
            defer a.free(w1);
            const p1 = try copyF32Bytes(a, one.routed.picks);
            defer a.free(p1);
            try testing.expectEqualSlices(u8, w1, wbytes[r * row_bytes ..][0..row_bytes]);
            try testing.expectEqualSlices(u8, p1, pbytes[r * row_bytes ..][0..row_bytes]);
        }
    }
}

test "hy4 verify launches: a 6-row verify router makes one launch past logits as one row does" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const exact = mlx.engine.exactF32();
    defer exact.end();

    const a = testing.allocator;
    const e: c_int = 512;
    const d: c_int = 3072;
    const k: c_int = 16;
    var o: Ops = .{ .s = es };
    defer o.deinit();
    var prng = std.Random.DefaultPrng.init(0x7007);
    const rnd = prng.random();
    const wv = try a.alloc(f32, @intCast(e * d));
    defer a.free(wv);
    for (wv) |*v| v.* = rnd.floatNorm(f32) * 0.05;
    const bv = try a.alloc(f32, @intCast(e));
    defer a.free(bv);
    for (bv) |*v| v.* = rnd.floatNorm(f32) * 0.1;
    const mv = try a.alloc(i32, @intCast(e));
    defer a.free(mv);
    for (mv, 0..) |*v, i| v.* = @intCast((i * 19 + 3) % @as(usize, @intCast(e)));
    const xv = try a.alloc(f32, @intCast(6 * d));
    defer a.free(xv);
    for (xv) |*v| v.* = rnd.floatNorm(f32);

    const w = try o.cast(try o.own(mlx.mlx_array_new_data(wv.ptr, &[_]c_int{ e, d }, 2, .float32)), .bfloat16);
    const bias = try o.own(mlx.mlx_array_new_data(bv.ptr, &[_]c_int{e}, 1, .float32));
    const map = try o.own(mlx.mlx_array_new_data(mv.ptr, &[_]c_int{e}, 1, .int32));
    const x6 = try o.own(mlx.mlx_array_new_data(xv.ptr, &[_]c_int{ 6, d }, 2, .float32));
    const x1 = try o.contiguous(try o.slice(x6, 0, 0, 1));
    for ([_]Arr{ w, bias, map, x6, x1 }) |arr| try mlx.check(mlx.mlx_array_eval(arr));

    const router: fwd.Router = .{ .weight = w, .bias = bias };
    for ([_]?Arr{ map, null }) |m| {
        const d0 = mlx.engine.stats().dispatches;
        const r1 = try fwd.routeMapped(&o, x1, router, k, 3.998, m);
        try mlx.check(mlx.mlx_array_eval(r1.routed.weights));
        if (r1.slots) |sl| try mlx.check(mlx.mlx_array_eval(sl));
        const one = mlx.engine.stats().dispatches - d0;

        const d1 = mlx.engine.stats().dispatches;
        const r6 = try fwd.routeMapped(&o, x6, router, k, 3.998, m);
        try mlx.check(mlx.mlx_array_eval(r6.routed.weights));
        if (r6.slots) |sl| try mlx.check(mlx.mlx_array_eval(sl));
        const six = mlx.engine.stats().dispatches - d1;

        try testing.expectEqual(@as(u64, 2), one);
        try testing.expectEqual(one, six);
    }
}

test "hy4 verify launches: a 6-row verify attention builds its ring keys and row joins once per block, not per row" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const exact = mlx.engine.exactF32();
    defer exact.end();

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x51a8);
    const rnd = prng.random();
    const fill = struct {
        fn f(a: std.mem.Allocator, r: std.Random, n: usize, lo: f32, span: f32) ![]f32 {
            const v = try a.alloc(f32, n);
            for (v) |*e| e.* = lo + r.float(f32) * span;
            return v;
        }
    };

    const g_slide: fwd.AttnGeometry = .{ .heads = 64, .nope = 192, .rope = 64, .v = 256, .latent = 512, .theta = 1e4, .eps = 1e-5 };
    const g_sparse: fwd.AttnGeometry = .{ .heads = 32, .nope = 192, .rope = 64, .v = 256, .latent = 512, .theta = 1e7, .eps = 1e-5 };

    {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const t: c_int = 6;
        const w: c_int = 512;
        const n: c_int = w - 1 + t;
        const h = g_slide.heads;
        const qk = g_slide.nope + g_slide.rope;
        const q = try o.own(mlx.mlx_array_new_data((try fill.f(alloc, rnd, @intCast(h * t * qk), -1, 2)).ptr, &[_]c_int{ h, t, qk }, 3, .float32));
        const c_arr = try o.own(mlx.mlx_array_new_data((try fill.f(alloc, rnd, @intCast(n * g_slide.latent), -0.5, 1)).ptr, &[_]c_int{ n, g_slide.latent }, 2, .float32));
        const pe_arr = try o.cast(try o.own(mlx.mlx_array_new_data((try fill.f(alloc, rnd, @intCast(n * g_slide.rope), -0.5, 1)).ptr, &[_]c_int{ n, g_slide.rope }, 2, .float32)), .bfloat16);
        const kv_b = try o.cast(try o.own(mlx.mlx_array_new_data((try fill.f(alloc, rnd, @intCast(h * (g_slide.nope + g_slide.v) * g_slide.latent), -0.1, 0.2)).ptr, &[_]c_int{ h * (g_slide.nope + g_slide.v), g_slide.latent }, 2, .float32)), .bfloat16);
        const gate = try o.cast(try o.own(mlx.mlx_array_new_data((try fill.f(alloc, rnd, @intCast(t * h * g_slide.v), -1, 2)).ptr, &[_]c_int{ t, h * g_slide.v }, 2, .float32)), .bfloat16);
        const sinks = try o.own(mlx.mlx_array_new_data((try fill.f(alloc, rnd, @intCast(h), -1, 2)).ptr, &[_]c_int{h}, 1, .float32));
        var attn: fwd.Attn = undefined;
        attn.kv_b = kv_b;
        attn.sinks = sinks;
        attn.o = .{ .w = try o.zeros(&.{ 1, 1 }, .bfloat16) };
        for ([_]Arr{ q, c_arr, pe_arr, kv_b, gate, sinks, attn.o.w }) |arr| try mlx.check(mlx.mlx_array_eval(arr));

        const d0 = mlx.engine.stats().dispatches;
        const out = try fwd.attendGatedRing(&o, .{ .gate = gate, .kv_b32 = null, .whole = false }, q, c_arr, pe_arr, attn, g_slide, w - 1, w, 4096, null);
        try mlx.check(mlx.mlx_array_eval(out));
        const launches = mlx.engine.stats().dispatches - d0;
        errdefer std.debug.print("sliding 6-row verify attention launches: {d}\n", .{launches});
        try testing.expect(launches <= 41);
    }

    {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const t: c_int = 6;
        const n: c_int = 2048;
        const h = g_sparse.heads;
        const qk = g_sparse.nope + g_sparse.rope;
        const q = try o.own(mlx.mlx_array_new_data((try fill.f(alloc, rnd, @intCast(h * t * qk), -1, 2)).ptr, &[_]c_int{ h, t, qk }, 3, .float32));
        const c_arr = try o.own(mlx.mlx_array_new_data((try fill.f(alloc, rnd, @intCast(t * n * g_sparse.latent), -0.5, 1)).ptr, &[_]c_int{ t * n, g_sparse.latent }, 2, .float32));
        const pe_arr = try o.cast(try o.own(mlx.mlx_array_new_data((try fill.f(alloc, rnd, @intCast(t * n * g_sparse.rope), -0.5, 1)).ptr, &[_]c_int{ t * n, g_sparse.rope }, 2, .float32)), .bfloat16);
        const kv_b = try o.cast(try o.own(mlx.mlx_array_new_data((try fill.f(alloc, rnd, @intCast(h * (g_sparse.nope + g_sparse.v) * g_sparse.latent), -0.1, 0.2)).ptr, &[_]c_int{ h * (g_sparse.nope + g_sparse.v), g_sparse.latent }, 2, .float32)), .bfloat16);
        const gate = try o.cast(try o.own(mlx.mlx_array_new_data((try fill.f(alloc, rnd, @intCast(t * h * g_sparse.v), -1, 2)).ptr, &[_]c_int{ t, h * g_sparse.v }, 2, .float32)), .bfloat16);
        const sinks = try o.own(mlx.mlx_array_new_data((try fill.f(alloc, rnd, @intCast(h), -1, 2)).ptr, &[_]c_int{h}, 1, .float32));
        const kv = try alloc.alloc(bool, @intCast(t * n));
        for (kv, 0..) |*d, i| d.* = (i % 3) != 0;
        const keep = try o.own(mlx.mlx_array_new_data(kv.ptr, &[_]c_int{ t, n }, 2, .bool_));
        var attn: fwd.Attn = undefined;
        attn.kv_b = kv_b;
        attn.sinks = sinks;
        attn.o = .{ .w = try o.zeros(&.{ 1, 1 }, .bfloat16) };
        for ([_]Arr{ q, c_arr, pe_arr, kv_b, gate, sinks, keep, attn.o.w }) |arr| try mlx.check(mlx.mlx_array_eval(arr));

        const d0 = mlx.engine.stats().dispatches;
        const out = try fwd.attendRowsGated(&o, .{ .gate = gate, .kv_b32 = null, .whole = false }, q, c_arr, pe_arr, keep, attn, g_sparse, null);
        try mlx.check(mlx.mlx_array_eval(out));
        const launches = mlx.engine.stats().dispatches - d0;
        errdefer std.debug.print("sparse 6-row verify attention launches: {d}\n", .{launches});
        try testing.expect(launches <= 30);
    }
}

test "hy4 verify: a 6..8-row BF16 linear at W_kva's 576x3072 shape gives each row its one-row step's bytes" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const exact = mlx.engine.exactF32();
    defer exact.end();

    const a = testing.allocator;
    const n: c_int = 576;
    const k: c_int = 3072;
    const t: c_int = 8;
    var o: Ops = .{ .s = es };
    defer o.deinit();
    var prng = std.Random.DefaultPrng.init(0x5760);
    const wv = try a.alloc(f32, @intCast(n * k));
    defer a.free(wv);
    for (wv) |*v| v.* = prng.random().floatNorm(f32) * 0.05;
    const xv = try a.alloc(f32, @intCast(t * k));
    defer a.free(xv);
    for (xv) |*v| v.* = prng.random().floatNorm(f32);
    const w = try o.cast(try o.own(mlx.mlx_array_new_data(wv.ptr, &[_]c_int{ n, k }, 2, .float32)), .bfloat16);
    const x = try o.own(mlx.mlx_array_new_data(xv.ptr, &[_]c_int{ t, k }, 2, .float32));
    try mlx.check(mlx.mlx_array_eval(w));
    try mlx.check(mlx.mlx_array_eval(x));

    const lin: fwd.Lin = .{ .w = w };
    const y_blk = try copyF32Bytes(a, try fwd.linear(&o, x, lin));
    defer a.free(y_blk);
    const row_b = @as(usize, @intCast(n)) * 4;
    for (0..@as(usize, @intCast(t))) |r| {
        const ri: c_int = @intCast(r);
        const y1 = try copyF32Bytes(a, try fwd.linear(&o, try o.slice(x, 0, ri, ri + 1), lin));
        defer a.free(y1);
        try testing.expectEqualSlices(u8, y1, y_blk[r * row_b ..][0..row_b]);
    }
}

test "hy4 verify launches: a 2..8-row BF16 linear at W_kva's shape is one launch whatever the rows, each row its one-row step's bytes" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const exact = mlx.engine.exactF32();
    defer exact.end();

    const a = testing.allocator;
    const k_max: c_int = 8;
    var o: Ops = .{ .s = es };
    defer o.deinit();
    var prng = std.Random.DefaultPrng.init(0x5761);
    for ([_][2]c_int{ .{ 576, 3072 }, .{ 144, 128 } }) |sh| {
        const n = sh[0];
        const k = sh[1];
        const wv = try a.alloc(f32, @intCast(n * k));
        defer a.free(wv);
        for (wv) |*v| v.* = prng.random().floatNorm(f32) * 0.05;
        const xv = try a.alloc(f32, @intCast(k_max * k));
        defer a.free(xv);
        for (xv) |*v| v.* = prng.random().floatNorm(f32);
        const w = try o.cast(try o.own(mlx.mlx_array_new_data(wv.ptr, &[_]c_int{ n, k }, 2, .float32)), .bfloat16);
        const x_all = try o.own(mlx.mlx_array_new_data(xv.ptr, &[_]c_int{ k_max, k }, 2, .float32));
        try mlx.check(mlx.mlx_array_eval(w));
        try mlx.check(mlx.mlx_array_eval(x_all));
        const lin: fwd.Lin = .{ .w = w };
        const row_b = @as(usize, @intCast(n)) * 4;
        var t: c_int = 2;
        while (t <= k_max) : (t += 1) {
            const x = try o.contiguous(try o.slice(x_all, 0, 0, t));
            try mlx.check(mlx.mlx_array_eval(x));
            const d0 = mlx.engine.stats().dispatches;
            const y = try o.contiguous(try fwd.linear(&o, x, lin));
            try mlx.check(mlx.mlx_array_eval(y));
            const launches = mlx.engine.stats().dispatches - d0;
            errdefer std.debug.print("{d}-row linear at {d}x{d}: {d} launches\n", .{ t, n, k, launches });
            try testing.expectEqual(@as(u64, 1), launches);
            const y_blk = try copyF32Bytes(a, y);
            defer a.free(y_blk);
            for (0..@as(usize, @intCast(t))) |r| {
                const ri: c_int = @intCast(r);
                const y1 = try copyF32Bytes(a, try fwd.linear(&o, try o.contiguous(try o.slice(x_all, 0, ri, ri + 1)), lin));
                defer a.free(y1);
                try testing.expectEqualSlices(u8, y1, y_blk[r * row_b ..][0..row_b]);
            }
        }
    }
}

test "hy4 stq: every verify width 2..8 is its one-row steps' bytes at every linear's input and in the logits, below and past the selection threshold and across the sliding window's wrap (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    var ids: [48]u32 = undefined;
    var rng = std.Random.DefaultPrng.init(0x5e7);
    for (&ids) |*d| d.* = rng.random().uintLessThan(u32, @intCast(p.config.vocab - 1)) + 1;
    const max_w = 8;
    const vocab = p.config.vocab;
    const thr: usize = p.config.indexer.group_topk * p.config.indexer.group;
    const starts = [_]usize{ 5, thr - 8, thr - 2, thr, 21 };
    for (starts) |p0| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        var steps: [max_w]RowTap = undefined;
        var made: usize = 0;
        defer for (steps[0..made]) |*t| t.deinit();
        var step_logits: [max_w][]const f32 = undefined;
        m.reset();
        _ = try o.own(try m.forwardReadout(ids[0..p0], .none));
        for (0..max_w) |r| {
            steps[r] = .{ .a = a };
            steps[r].init();
            made += 1;
            m.tap = &steps[r].tap;
            step_logits[r] = try hostRows(&o, try o.own(try m.forwardReadout(ids[p0 + r .. p0 + r + 1], .last)));
            m.tap = null;
        }
        for ([_]usize{ 2, 3, 6, 8 }) |width| {
            var wo: Ops = .{ .s = es };
            defer wo.deinit();
            var wide: RowTap = .{ .a = a };
            wide.init();
            defer wide.deinit();
            m.reset();
            _ = try wo.own(try m.forwardReadout(ids[0..p0], .none));
            m.tap = &wide.tap;
            const lg = try hostRows(&wo, try wo.own(try m.forwardReadout(ids[p0 .. p0 + width], .all)));
            m.tap = null;
            var parted: usize = 0;
            for (wide.recs.items) |rec| for (0..rec.rows) |r| {
                const want = steps[r].row(rec.layer, rec.kind, 0) orelse continue;
                const got = wide.row(rec.layer, rec.kind, r).?;
                if (std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got))) continue;
                if (parted == 0) {
                    var worst: f32 = 0;
                    for (want, got) |x, y| worst = @max(worst, @abs(x - y));
                    std.debug.print("width probe: p0={d} width={d} layer {d} {t} row {d} parts first, worst |d| {e:.3}\n", .{ p0, width, rec.layer, rec.kind, r, worst });
                }
                parted += 1;
            };
            var rows_parted: usize = 0;
            for (0..width) |r| {
                if (!std.mem.eql(u8, std.mem.sliceAsBytes(step_logits[r]), std.mem.sliceAsBytes(lg[r * vocab ..][0..vocab]))) rows_parted += 1;
            }
            diag("width probe: p0={d} width={d} taps={d} parted={d} logits_parted={d}\n", .{ p0, width, wide.recs.items.len, parted, rows_parted });
            errdefer std.debug.print("width probe: p0={d} width={d}: {d} tap rows parted, {d} of {d} logit rows\n", .{ p0, width, parted, rows_parted, width });
            try testing.expectEqual(@as(usize, 0), parted);
            try testing.expectEqual(@as(usize, 0), rows_parted);
        }
    }
}

test "hy4 stq: wide trunk banks (sliding gate, W_o, dense FFN) take the decoded NAX GEMM on Sushi Cooler with the sorted GEMM's exact bytes" {
    const exl3 = @import("sushi_exl3");
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const was_en = exl3.trunk_gemm.enabled;
    defer exl3.trunk_gemm.enabled = was_en;
    const was_i8 = exl3.kernels.int8_prefill_force;
    exl3.kernels.int8_prefill_force = false;
    defer exl3.kernels.int8_prefill_force = was_i8;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    var prng = std.Random.DefaultPrng.init(0x9a1e);
    const rnd = prng.random();
    const dec = exl3.format.Decode.tabled(.spec1, .w15);
    const rows_n: c_int = exl3.trunk_gemm.DECODED_MIN_ROWS;
    const cases = [_]struct { in: usize, out: usize, stored: bool }{
        .{ .in = 3072, .out = 16384, .stored = true },
        .{ .in = 16384, .out = 3072, .stored = true },
        .{ .in = 3072, .out = 13824, .stored = false },
    };
    for (cases) |cs| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const tb = try fastTestBank(alloc, rnd, cs.in, cs.out, 64);
        const tr = try tb.triple(es);
        const bank: hy4_stq.Bank = .{ .w = try o.own(tr.w), .suh = try o.own(tr.s), .svh = try o.own(tr.b), .dec = dec };
        const x = try randomArr(&o, alloc, rnd, &.{ rows_n, @intCast(cs.in) }, -1, 2, .bfloat16);

        exl3.trunk_gemm.enabled = false;
        const want = if (cs.stored) try hy4_stq.applyStored(&o, x, bank) else try hy4_stq.apply(&o, x, bank);
        try mlx.check(mlx.mlx_array_eval(want));

        exl3.trunk_gemm.enabled = true;
        const before = exl3.trunk_gemm.decoded_calls;
        const got = if (cs.stored) try hy4_stq.applyStored(&o, x, bank) else try hy4_stq.apply(&o, x, bank);
        try mlx.check(mlx.mlx_array_eval(got));
        try testing.expectEqual(before + 1, exl3.trunk_gemm.decoded_calls);
        try testing.expectEqual(mlx.mlx_array_dtype(want), mlx.mlx_array_dtype(got));
        try expectSameRaw(&o, want, got);
    }
}

test "hy4 stq: wide-K fused NAX on Ultra picks bm128 bn64 swizzle 2 for L2 reuse" {
    const mm = @import("../tensor/matmul.zig");
    const wo = mm.fusedNaxTileFor(.d, 4096, 5462, 3072, 16384);
    try testing.expectEqual(@as(usize, 128), wo.t.bm);
    try testing.expectEqual(@as(usize, 64), wo.t.bn);
    try testing.expectEqual(@as(u5, 2), wo.swizzle);
    const small = mm.fusedNaxTileFor(.d, 4096, 4096, 3072, 8192);
    try testing.expectEqual(@as(usize, 64), small.t.bm);
    try testing.expectEqual(@as(usize, 128), small.t.bn);
    try testing.expectEqual(@as(u5, 0), small.swizzle);
}

test "hy4 stq: wide SwiGLU fuses gate/up finish, swiglu and down prepare into one launch with exact bytes" {
    const exl3 = @import("sushi_exl3");
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const was_chain = fwd.chain_kernels_on;
    defer fwd.chain_kernels_on = was_chain;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    var prng = std.Random.DefaultPrng.init(0x5a19);
    const rnd = prng.random();
    const dec = exl3.format.Decode.tabled(.spec1, .w15);
    const cases = [_]struct { rows: c_int, dim: usize, inter: usize }{
        .{ .rows = exl3.project_rows.NAX_ROWS_MAX + 16, .dim = 512, .inter = 256 },
        .{ .rows = exl3.trunk_gemm.DECODED_MIN_ROWS, .dim = 3072, .inter = 1536 },
    };
    for (cases) |cs| {
        if (cs.rows >= exl3.trunk_gemm.DECODED_MIN_ROWS and !exl3.kernels.gemmNaxOn()) continue;
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const bg = try fastTestBank(alloc, rnd, cs.dim, cs.inter, 64);
        const bu = try fastTestBank(alloc, rnd, cs.dim, cs.inter, 64);
        const bd = try fastTestBank(alloc, rnd, cs.inter, cs.dim, 64);
        const tg = try bg.triple(es);
        const tu = try bu.triple(es);
        const td = try bd.triple(es);
        const sw: fwd.Swiglu = .{
            .gate = .{ .w = mlx.mlx_array_new(), .stq = .{ .w = try o.own(tg.w), .suh = try o.own(tg.s), .svh = try o.own(tg.b), .dec = dec } },
            .up = .{ .w = mlx.mlx_array_new(), .stq = .{ .w = try o.own(tu.w), .suh = try o.own(tu.s), .svh = try o.own(tu.b), .dec = dec } },
            .down = .{ .w = mlx.mlx_array_new(), .stq = .{ .w = try o.own(td.w), .suh = try o.own(td.s), .svh = try o.own(td.b), .dec = dec } },
        };
        const x = try randomArr(&o, alloc, rnd, &.{ cs.rows, @intCast(cs.dim) }, -1, 2, .bfloat16);
        try mlx.check(mlx.mlx_array_eval(x));

        fwd.chain_kernels_on = false;
        const d0 = mlx.engine.stats().dispatches;
        const want = try fwd.swiglu(&o, x, sw, null);
        try mlx.check(mlx.mlx_array_eval(want));
        const unfused_d = mlx.engine.stats().dispatches - d0;

        fwd.chain_kernels_on = true;
        const d1 = mlx.engine.stats().dispatches;
        const got = try fwd.swiglu(&o, x, sw, null);
        try mlx.check(mlx.mlx_array_eval(got));
        const fused_d = mlx.engine.stats().dispatches - d1;

        try expectSameRaw(&o, want, got);
        const decoded = if (hy4_stq.bankInt8Serves(sw.down.stq.?))
            exl3.kernels.denseI8FastServes(es)
        else
            cs.rows >= exl3.trunk_gemm.DECODED_MIN_ROWS and exl3.trunk_gemm.decodedCanServe();
        const want_d: u64 = if (decoded) 11 else 8;
        try testing.expect(unfused_d > fused_d);
        try testing.expectEqual(want_d, fused_d);
    }
}

test "hy4 stq: wide moeFinishBack fuses shared down and lat_up finish into backMixNorm and rowsExpand with exact bytes" {
    const exl3 = @import("sushi_exl3");
    const hck = @import("../hc_kernels.zig");
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const was_chain = fwd.chain_kernels_on;
    defer fwd.chain_kernels_on = was_chain;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    var prng = std.Random.DefaultPrng.init(0x7c21);
    const rnd = prng.random();
    const dec = exl3.format.Decode.tabled(.spec1, .w15);
    const cases = [_]struct { rows: c_int, dim: usize, inter: usize }{
        .{ .rows = exl3.project_rows.NAX_ROWS_MAX + 16, .dim = 512, .inter = 256 },
        .{ .rows = exl3.trunk_gemm.DECODED_MIN_ROWS, .dim = 3072, .inter = 1536 },
    };
    for (cases) |cs| {
        if (cs.rows >= exl3.trunk_gemm.DECODED_MIN_ROWS and !exl3.kernels.gemmNaxOn()) continue;
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const bg = try fastTestBank(alloc, rnd, cs.dim, cs.inter, 64);
        const bu = try fastTestBank(alloc, rnd, cs.dim, cs.inter, 64);
        const bd = try fastTestBank(alloc, rnd, cs.inter, cs.dim, 64);
        const bl = try fastTestBank(alloc, rnd, cs.inter, cs.dim, 64);
        const tg = try bg.triple(es);
        const tu = try bu.triple(es);
        const td = try bd.triple(es);
        const tl = try bl.triple(es);
        const m: fwd.Moe = .{
            .router = .{ .weight = mlx.mlx_array_new(), .bias = mlx.mlx_array_new() },
            .gate_up = mlx.mlx_array_new(),
            .down = mlx.mlx_array_new(),
            .lat_down = .{ .w = mlx.mlx_array_new() },
            .lat_up = .{ .w = mlx.mlx_array_new(), .stq = .{ .w = try o.own(tl.w), .suh = try o.own(tl.s), .svh = try o.own(tl.b), .dec = dec } },
            .shared = .{
                .gate = .{ .w = mlx.mlx_array_new(), .stq = .{ .w = try o.own(tg.w), .suh = try o.own(tg.s), .svh = try o.own(tg.b), .dec = dec } },
                .up = .{ .w = mlx.mlx_array_new(), .stq = .{ .w = try o.own(tu.w), .suh = try o.own(tu.s), .svh = try o.own(tu.b), .dec = dec } },
                .down = .{ .w = mlx.mlx_array_new(), .stq = .{ .w = try o.own(td.w), .suh = try o.own(td.s), .svh = try o.own(td.b), .dec = dec } },
            },
            .combine = try randomArr(&o, alloc, rnd, &.{@intCast(cs.dim)}, 0.5, 1.5, .bfloat16),
        };
        const x = try randomArr(&o, alloc, rnd, &.{ cs.rows, @intCast(cs.dim) }, -1, 2, .bfloat16);
        const routed = try randomArr(&o, alloc, rnd, &.{ cs.rows, @intCast(cs.inter) }, -1, 2, .bfloat16);
        const h = try randomArr(&o, alloc, rnd, &.{ cs.rows, 4, @intCast(cs.dim) }, -1, 2, .float32);
        const post = try randomArr(&o, alloc, rnd, &.{ cs.rows, 4 }, 0.1, 1.0, .float32);
        const fn_w = try randomArr(&o, alloc, rnd, &.{ 8, @intCast(4 * cs.dim) }, -0.05, 0.1, .float32);
        const scale = try randomArr(&o, alloc, rnd, &.{3}, 0.5, 1.0, .float32);
        const base = try randomArr(&o, alloc, rnd, &.{8}, -0.5, 1.0, .float32);
        const norm_w = try randomArr(&o, alloc, rnd, &.{@intCast(cs.dim)}, 0.5, 1.5, .bfloat16);
        _ = hck;
        for ([_]Arr{ x, routed, h, post, fn_w, scale, base, norm_w, m.combine }) |a| try mlx.check(mlx.mlx_array_eval(a));
        const g: fwd.MoeGeometry = .{ .top_k = 16, .inter = @intCast(cs.inter), .scale = 3.998, .swiglu_limit = 10, .eps = 1e-5 };
        const decoded = if (hy4_stq.bankInt8Serves(m.lat_up.stq.?))
            exl3.kernels.denseI8FastServes(es)
        else
            cs.rows >= exl3.trunk_gemm.DECODED_MIN_ROWS and exl3.trunk_gemm.decodedCanServe();
        const want_d: u64 = if (decoded) 13 else 9;

        for ([_]bool{ true, false }) |with_next| {
            const back: fwd.Back = .{
                .h = h,
                .post = post,
                .next = if (with_next) .{
                    .mix = .{ .fn_ = fn_w, .scale = scale, .base = base },
                    .n = 4,
                    .magnitude = 2.0,
                    .eps = 1e-6,
                    .norm_eps = 1e-5,
                    .norm_w = norm_w,
                } else null,
            };
            fwd.chain_kernels_on = false;
            const want = try fwd.moeFinishBack(&o, x, m, g, routed, null, back);
            try mlx.check(mlx.mlx_array_eval(want.y));
            if (want.next) |nx| {
                try mlx.check(mlx.mlx_array_eval(nx.x));
                try mlx.check(mlx.mlx_array_eval(nx.post));
            }

            fwd.chain_kernels_on = true;
            const d0 = mlx.engine.stats().dispatches;
            const got = try fwd.moeFinishBack(&o, x, m, g, routed, null, back);
            try mlx.check(mlx.mlx_array_eval(got.y));
            if (got.next) |nx| {
                try mlx.check(mlx.mlx_array_eval(nx.x));
                try mlx.check(mlx.mlx_array_eval(nx.post));
            }
            const fused_d = mlx.engine.stats().dispatches - d0;

            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try hostRows(&o, want.y)), std.mem.sliceAsBytes(try hostRows(&o, got.y)));
            if (with_next) {
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try hostRows(&o, want.next.?.x)), std.mem.sliceAsBytes(try hostRows(&o, got.next.?.x)));
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try hostRows(&o, want.next.?.post)), std.mem.sliceAsBytes(try hostRows(&o, got.next.?.post)));
            }
            try testing.expectEqual(want_d, fused_d);
        }
    }
}

test "hy4 rows: a joined tick leaves each drafting request the hidden its solo one-row step does (HY4_STQ_TINY)" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    hy4_held.releaseHeld();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const exact = mlx.engine.exactF32();
    defer exact.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    m.serves_requests = false;
    m.keep_hidden = true;
    var rng = std.Random.DefaultPrng.init(0x68696465);
    var ids: [48]u32 = undefined;
    for (&ids) |*d| d.* = rng.random().uintLessThan(u32, @intCast(p.config.vocab - 1)) + 1;
    const positions = [_]usize{ 6, 15 };
    const n: usize = 2;
    var solo: [2]hy4_model.Request = undefined;
    var joined: [2]hy4_model.Request = undefined;
    var made: usize = 0;
    defer {
        for (solo[0..made]) |*r| r.deinit();
        for (joined[0..made]) |*r| r.deinit();
    }
    for (0..n) |i| {
        solo[i] = try hy4_model.Request.init(a, 0);
        joined[i] = try hy4_model.Request.init(a, 0);
        made += 1;
    }
    for (0..n) |i| {
        {
            const lent = m.lend(&solo[i]);
            defer lent.end();
            _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..positions[i]], .none));
        }
        {
            const lent = m.lend(&joined[i]);
            defer lent.end();
            _ = mlx.mlx_array_free(try m.forwardReadout(ids[0..positions[i]], .none));
        }
    }
    var want: [2][]u8 = undefined;
    var wc: usize = 0;
    defer for (want[0..wc]) |s| a.free(s);
    for (0..n) |i| {
        const lent = m.lend(&solo[i]);
        defer lent.end();
        _ = mlx.mlx_array_free(try m.forwardReadout(&.{ids[positions[i]]}, .last));
        want[i] = try copyF32Bytes(a, solo[i].last_hidden orelse return error.Hy4DflyNoHandover);
        wc += 1;
    }
    const hy4_joined = @import("hy4_joined.zig");
    var row_segs: [2]hy4_joined.Seg = undefined;
    for (0..n) |i| row_segs[i] = .{ .request = &joined[i], .id = ids[positions[i]] };
    _ = mlx.mlx_array_free(try hy4_joined.extendRows(m, row_segs[0..n]));
    for (0..n) |i| {
        const got = try copyF32Bytes(a, joined[i].last_hidden orelse return error.Hy4DflyNoHandover);
        defer a.free(got);
        try testing.expectEqualSlices(u8, want[i], got);
    }
}

test "hy4 stq: the drafter's dense decodes free the identity they share, so a DFly2 load holds no unbilled eye (HY4_STQ_TINY, HY4_BF16_TINY_STQ)" {
    const hy4_model = @import("hy4_model.zig");
    try mlx.requireGpu();
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    var p = try Packs.open(es);
    defer p.close();
    const m = try hy4_model.Model.initWith(a, p.config, &p.stq, es, .{ .dir = p.stq_dir, .quant = p.quant });
    defer m.deinit();
    try testing.expect(m.decode_eye == null);
    var d = try @import("hy4_dfly.zig").Drafter.init(a, m, &p.stq);
    defer d.deinit();
    try testing.expectEqual(@as(usize, 0), m.decode_eye_dim);
    try testing.expect(m.decode_eye == null);
}

test "hy4 stq: makeIdentityBf16 on Cooler stream enters host scope and respects mlx_at_rest" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const was_eng = mlx.engine.enabled;
    const was_rest = mlx.engine.mlx_at_rest.on.load(.acquire);
    defer {
        mlx.engine.mlx_at_rest.on.store(was_rest, .release);
        @import("../test_support.zig").restoreEngine(was_eng);
    }
    mlx.engine.enabled = true;
    const off_scope = mlx.engine.makers(false);
    defer off_scope.end();
    mlx.engine.mlx_at_rest.on.store(true, .release);
    const es = mlx.engine.stream();
    const breaks_before = mlx.rest_breaks.load(.acquire);

    const eye = try hy4_stq.makeIdentityBf16(a, es, 16);
    defer _ = mlx.mlx_array_free(eye);
    try testing.expect(mlx.engine.isOurs(eye));
    try testing.expectEqual(breaks_before, mlx.rest_breaks.load(.acquire));
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(eye));
    try testing.expectEqualSlices(c_int, &.{ 16, 16 }, mlx.getShape(eye));
    const vals = try copyF32Bytes(a, eye);
    defer a.free(vals);
    const floats = std.mem.bytesAsSlice(f32, vals);
    for (0..16) |r| for (0..16) |c| {
        const want: f32 = if (r == c) 1.0 else 0.0;
        try testing.expectEqual(want, floats[r * 16 + c]);
    };
}

test "hy4 stq: 17..32-row dense projections route through projectRowsI8 within tolerance and match solo bit-for-bit under exact_row32 (HY4_STQ_TINY)" {
    try mlx.requireGpu();
    const max_w = fwd.joinedRowsMax();
    if (max_w <= @import("sushi_exl3").project_rows.ROWS_NAX_BF16_MAX) return error.SkipZigTest;
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const exact = mlx.engine.exactF32();
    defer exact.end();

    var p = try Packs.open(es);
    defer p.close();
    var owned: std.ArrayList(Arr) = .empty;
    defer {
        for (owned.items) |arr| _ = mlx.mlx_array_free(arr);
        owned.deinit(a);
    }
    const trunk_bank = (try hy4_stq.load(&p.stq, "model.layers.0.self_attn.q_a_proj", p.quant.trunk, &owned, a, es)) orelse return error.SkipZigTest;
    const head_bank = (try hy4_stq.load(&p.stq, "lm_head", p.quant.trunk, &owned, a, es)) orelse return error.SkipZigTest;

    const Case = struct { name: []const u8, bank: hy4_stq.Bank, lm_head_nax: bool, stored: bool, seed: u64 };
    const cases = [_]Case{
        .{ .name = "trunk_applyWith", .bank = trunk_bank, .lm_head_nax = false, .stored = false, .seed = 0x32a1 },
        .{ .name = "trunk_applyStored", .bank = trunk_bank, .lm_head_nax = false, .stored = true, .seed = 0x32a2 },
        .{ .name = "lm_head_applyWith", .bank = head_bank, .lm_head_nax = true, .stored = false, .seed = 0x32a3 },
    };
    const GemmScope = @import("sushi_exl3").linear.GemmScope;

    for (cases) |tc| {
        const in_dim: usize = @intCast(tc.bank.inDim());
        const out_dim: usize = @intCast(tc.bank.outDim());
        var ref_ops: Ops = .{ .s = es };
        defer ref_ops.deinit();
        const x_all = try rows(&ref_ops, @intCast(max_w), in_dim, tc.seed);
        try mlx.check(mlx.mlx_array_eval(x_all));

        // 1-row solo reference stacked across all 32 rows.
        const solo_buf = try a.alloc(f32, @as(usize, @intCast(max_w)) * out_dim);
        defer a.free(solo_buf);
        for (0..@as(usize, @intCast(max_w))) |r| {
            var ro: Ops = .{ .s = es };
            defer ro.deinit();
            const xr = try ro.contiguous(try ro.slice(x_all, 0, @intCast(r), @intCast(r + 1)));
            const yr = if (tc.stored)
                try hy4_stq.applyStored(&ro, xr, tc.bank)
            else
                try hy4_stq.applyWith(&ro, xr, tc.bank, tc.lm_head_nax);
            const bytes = try copyF32Bytes(a, yr);
            defer a.free(bytes);
            @memcpy(solo_buf[r * out_dim ..][0..out_dim], std.mem.bytesAsSlice(f32, bytes));
        }

        for ([_]c_int{ 17, 24, max_w }) |w| {
            const wu: usize = @intCast(w);
            var ref_w: Ops = .{ .s = es };
            defer ref_w.deinit();
            const want = try ref_w.own(mlx.mlx_array_new_data(solo_buf.ptr, &[_]c_int{ w, @intCast(out_dim) }, 2, .float32));

            // Default path (`exact_row32 == false`): precompiled `projectRowsI8` (INT8 NAX).
            {
                const gs = try GemmScope.begin();
                defer gs.end();
                var o: Ops = .{ .s = es };
                defer o.deinit();
                const xw = try o.contiguous(try o.slice(x_all, 0, 0, w));
                const got = if (tc.stored)
                    try hy4_stq.applyStored(&o, xw, tc.bank)
                else
                    try hy4_stq.applyWith(&o, xw, tc.bank, tc.lm_head_nax);
                const sh = mlx.getShape(got);
                try testing.expectEqualSlices(c_int, &.{ w, @intCast(out_dim) }, sh);
                const err_rms = try relRms(&o, got, want);
                errdefer std.debug.print("hy4 stq row32 {s} w={d}: relRms={d:.5}\n", .{ tc.name, w, err_rms });
                try testing.expect(std.math.isFinite(err_rms) and err_rms < 1.5e-2);
            }

            // Exact seam (`exact_row32 == true`): 2x16 BF16 NAX chunking matches 1-row solo bit-for-bit.
            {
                const was_exact = hy4_stq.exact_row32;
                hy4_stq.exact_row32 = true;
                defer hy4_stq.exact_row32 = was_exact;
                const gs = try GemmScope.begin();
                defer gs.end();
                var o: Ops = .{ .s = es };
                defer o.deinit();
                const xw = try o.contiguous(try o.slice(x_all, 0, 0, w));
                const got = if (tc.stored)
                    try hy4_stq.applyStored(&o, xw, tc.bank)
                else
                    try hy4_stq.applyWith(&o, xw, tc.bank, tc.lm_head_nax);
                const got_bytes = try copyF32Bytes(a, got);
                defer a.free(got_bytes);
                errdefer std.debug.print("hy4 stq exact_row32 {s} w={d}: mismatch vs solo\n", .{ tc.name, w });
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(solo_buf[0 .. wu * out_dim]), got_bytes);
            }
        }
    }
}

test "hy4 rows: linearF32 chunks 17..32 rows across 2x16 hy4_row dispatches bit-exact against one-row solo" {
    defer Packs.releaseShared();
    try mlx.requireGpu();
    const max_w = fwd.joinedRowsMax();
    if (max_w <= @import("hy4_row.zig").max_rows) return error.SkipZigTest;
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const exact = mlx.engine.exactF32();
    defer exact.end();

    const out_dim: c_int = 512;
    const in_dim: c_int = 1024;
    var o: Ops = .{ .s = es };
    defer o.deinit();
    var prng = std.Random.DefaultPrng.init(0x723332);
    const rnd = prng.random();
    const wv = try a.alloc(f32, @intCast(out_dim * in_dim));
    defer a.free(wv);
    for (wv) |*v| v.* = rnd.floatNorm(f32) * 0.05;
    const xv = try a.alloc(f32, @intCast(max_w * in_dim));
    defer a.free(xv);
    for (xv) |*v| v.* = rnd.floatNorm(f32) * 0.5;
    const w = try o.cast(try o.own(mlx.mlx_array_new_data(wv.ptr, &[_]c_int{ out_dim, in_dim }, 2, .float32)), .bfloat16);
    const x_all = try o.own(mlx.mlx_array_new_data(xv.ptr, &[_]c_int{ max_w, in_dim }, 2, .float32));
    try mlx.check(mlx.mlx_array_eval(w));
    try mlx.check(mlx.mlx_array_eval(x_all));

    const solo_buf = try a.alloc(f32, @intCast(max_w * out_dim));
    defer a.free(solo_buf);
    for (0..@as(usize, @intCast(max_w))) |r| {
        var ro: Ops = .{ .s = es };
        defer ro.deinit();
        const xr = try ro.contiguous(try ro.slice(x_all, 0, @intCast(r), @intCast(r + 1)));
        const yr = try fwd.linearF32(&ro, xr, w);
        const bytes = try copyF32Bytes(a, yr);
        defer a.free(bytes);
        @memcpy(solo_buf[r * @as(usize, @intCast(out_dim)) ..][0..@as(usize, @intCast(out_dim))], std.mem.bytesAsSlice(f32, bytes));
    }

    for ([_]c_int{ 17, 24, max_w }) |t| {
        var ro: Ops = .{ .s = es };
        defer ro.deinit();
        const xt = try ro.contiguous(try ro.slice(x_all, 0, 0, t));
        try mlx.check(mlx.mlx_array_eval(xt));
        const d0 = mlx.engine.stats().dispatches;
        const yt = try fwd.linearF32(&ro, xt, w);
        try mlx.check(mlx.mlx_array_eval(yt));
        const d_used = mlx.engine.stats().dispatches - d0;
        // ceil(t/16) hy4_row dispatches + 1 concatenate (never per-row R dispatches).
        try testing.expect(d_used <= @as(u64, @intCast(@divTrunc(t + 15, 16) + 2)));
        const got_bytes = try copyF32Bytes(a, yt);
        defer a.free(got_bytes);
        const want_len = @as(usize, @intCast(t)) * @as(usize, @intCast(out_dim));
        errdefer std.debug.print("hy4 linearF32 row32 t={d}: mismatch vs solo\n", .{t});
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(solo_buf[0..want_len]), got_bytes);
    }
}

test "hy4 stq: EmbedGather validates malformed shapes, accounts for Blocks in cacheBytes, and eliminates duplicate embed PSOs" {
    const hy4_embed = @import("hy4_embed.zig");
    const hy4_metallib = @import("metallib.zig");
    const exl3 = @import("sushi_exl3");

    // Live Drift #1: Hy4 shares `exl3.stq_embed.Gather` and has zero duplicate `hy4_embed_*` PSOs.
    try testing.expect(hy4_embed.Gather == exl3.stq_embed.Gather);
    for (hy4_metallib.specs) |sp| {
        try testing.expect(!std.mem.startsWith(u8, sp.name, "hy4_embed_"));
    }

    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const dec = exl3.format.Decode.tabled(.spec1, .w15);

    // Live Drift #4: Hy4 now enforces full shape validation (128-alignment, packed rate, scale sizes).
    var bad_vocab_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bad_vocab_w);
    try mlx.check(mlx.mlx_zeros(&bad_vocab_w, &[_]c_int{ 1, 8, 4, 64 }, 4, .uint16, s));
    var ok_suh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ok_suh);
    try mlx.check(mlx.mlx_zeros(&ok_suh, &[_]c_int{ 1, 128 }, 2, .float16, s));
    var short_svh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(short_svh);
    try mlx.check(mlx.mlx_zeros(&short_svh, &[_]c_int{ 1, 64 }, 2, .float16, s));
    try testing.expectError(error.BadExl3Shape, hy4_stq.EmbedGather.ofWith(testing.allocator, .{
        .w = bad_vocab_w,
        .suh = ok_suh,
        .svh = short_svh,
        .dec = dec,
    }, 0));

    var bad_dim_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bad_dim_w);
    try mlx.check(mlx.mlx_zeros(&bad_dim_w, &[_]c_int{ 1, 2, 8, 64 }, 4, .uint16, s));
    var short_suh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(short_suh);
    try mlx.check(mlx.mlx_zeros(&short_suh, &[_]c_int{ 1, 32 }, 2, .float16, s));
    var ok_svh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ok_svh);
    try mlx.check(mlx.mlx_zeros(&ok_svh, &[_]c_int{ 1, 128 }, 2, .float16, s));
    try testing.expectError(error.BadExl3Shape, hy4_stq.EmbedGather.ofWith(testing.allocator, .{
        .w = bad_dim_w,
        .suh = short_suh,
        .svh = ok_svh,
        .dec = dec,
    }, 0));

    var bad_n_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bad_n_w);
    try mlx.check(mlx.mlx_zeros(&bad_n_w, &[_]c_int{ 1, 8, 8, 7 }, 4, .uint16, s));
    try testing.expectError(error.BadExl3Shape, hy4_stq.EmbedGather.ofWith(testing.allocator, .{
        .w = bad_n_w,
        .suh = ok_suh,
        .svh = ok_svh,
        .dec = dec,
    }, 0));

    var ok_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ok_w);
    try mlx.check(mlx.mlx_zeros(&ok_w, &[_]c_int{ 1, 8, 8, 64 }, 4, .uint16, s));
    try testing.expectError(error.BadExl3Shape, hy4_stq.EmbedGather.ofWith(testing.allocator, .{
        .w = ok_w,
        .suh = short_suh,
        .svh = ok_svh,
        .dec = dec,
    }, 0));

    var plain = try hy4_stq.EmbedGather.ofWith(testing.allocator, .{
        .w = ok_w,
        .suh = ok_suh,
        .svh = ok_svh,
        .dec = dec,
    }, 0);
    defer plain.deinit(testing.allocator);
    var out: [2 * 128]f32 = @splat(0);
    try testing.expectError(error.TokenOutOfRange, plain.rows(testing.allocator, &.{ 0, 128 }, &out));

    // Cache bytes include `@sizeOf(Blocks)` and match `bytes()` delta.
    const block_bytes: u64 = 128 * 128 * @sizeOf(f32);
    var cached = try hy4_stq.EmbedGather.ofWith(testing.allocator, .{
        .w = ok_w,
        .suh = ok_suh,
        .svh = ok_svh,
        .dec = dec,
    }, 2 * block_bytes);
    defer cached.deinit(testing.allocator);
    const expected_cache = 2 * (block_bytes + @sizeOf(u32) + @sizeOf(u64)) + @sizeOf(hy4_stq.EmbedGather.Blocks);
    try testing.expectEqual(expected_cache, hy4_stq.EmbedGather.cacheBytes(128, 2 * block_bytes));
    try testing.expectEqual(plain.bytes() + expected_cache, cached.bytes());
}
