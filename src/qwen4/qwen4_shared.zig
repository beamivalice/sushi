//! The shared-expert fold (`moe_shared_fold.zig`) at Flash-Next's geometry: its test layers, and the bit-exactness of
//! the fold against the separate chain.
const std = @import("std");
const mlx = @import("../tensor.zig");
const api = @import("sushi_trellis");
const trunk_mod = @import("../trunk.zig");
const trunk_stq = @import("../trunk_stq.zig");
const Arr = mlx.mlx_array;

const folded = @import("../moe_shared_fold.zig").folded;

pub const Ops = @import("../tensor_ops.zig").Ops;
pub const test_dec: api.format.Decode = .{ .codebook = .mcg, .window = .w15 };
pub const hidden: usize = 2560;
pub const inter: usize = 640;
pub const topk: usize = 10;

fn bf16(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

/// An affine8 bank at group `group`: random codes, positive scales and centred biases at `gain`.
fn affineBank(ops: *Ops, a: std.mem.Allocator, rnd: std.Random, rows: usize, k: usize, group: usize, gain: f32) !api.riders_gated.Affine {
    const codes = try a.alloc(u32, rows * k / 4);
    defer a.free(codes);
    const scales = try a.alloc(u16, rows * k / group);
    defer a.free(scales);
    const biases = try a.alloc(u16, scales.len);
    defer a.free(biases);
    rnd.bytes(std.mem.sliceAsBytes(codes));
    for (scales, biases) |*sc, *b| {
        sc.* = bf16(gain * (rnd.float(f32) + 0.125) / 128);
        b.* = bf16(gain * (rnd.float(f32) - 0.5));
    }
    const shape = [_]c_int{ @intCast(rows), @intCast(k / 4) };
    const grid = [_]c_int{ @intCast(rows), @intCast(k / group) };
    return .{
        .weight = try ops.own(try mlx.newData(codes.ptr, &shape, .uint32)),
        .scales = try ops.own(try mlx.newData(scales.ptr, &grid, .bfloat16)),
        .biases = try ops.own(try mlx.newData(biases.ptr, &grid, .bfloat16)),
    };
}

pub fn randomBf16(ops: *Ops, a: std.mem.Allocator, rnd: std.Random, shape: []const c_int, spread: f32) !Arr {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const values = try a.alloc(u16, n);
    defer a.free(values);
    for (values) |*v| v.* = bf16((rnd.float(f32) - 0.5) * spread);
    return ops.own(try mlx.newData(values.ptr, shape, .bfloat16));
}

/// A routed bank of `experts` at gate/up rate `n` and down rate `down_n`, random codewords at Qwen's width.
pub fn routedBank(ops: *Ops, experts: c_int, n: c_int, down_n: c_int, seed: u64) !api.Bank {
    var projections: [3]api.Proj = undefined;
    for (&projections, 0..) |*projection, i| {
        const input: c_int = if (i == 2) inter else hidden;
        const output: c_int = if (i == 2) hidden else inter;
        const key = try ops.slot();
        try mlx.check(mlx.mlx_random_key(key, seed + i));
        const codes = try ops.slot();
        try mlx.check(mlx.mlx_random_bits(codes, &[_]c_int{ experts, @divExact(input, 16), @divExact(output, 16), if (i == 2) down_n else n }, 4, 2, key.*, ops.s));
        const su = try ops.slot();
        try mlx.check(mlx.mlx_random_uniform(su, try ops.scalar(-0.2, .float16), try ops.scalar(0.2, .float16), &[_]c_int{ experts, input }, 2, .float16, key.*, ops.s));
        const sv = try ops.slot();
        try mlx.check(mlx.mlx_random_uniform(sv, try ops.scalar(-0.05, .float16), try ops.scalar(0.05, .float16), &[_]c_int{ experts, output }, 2, .float16, key.*, ops.s));
        projection.* = .{ .trellis = codes.*, .suh = su.*, .svh = sv.* };
    }
    return .{ .gate = projections[0], .up = projections[1], .down = projections[2] };
}

pub fn routing(ops: *Ops, rnd: std.Random, rows: usize, experts: usize) !struct { ids: Arr, scores: Arr } {
    var ids: [16 * topk]u32 = undefined;
    var probs: [16 * topk]f32 = undefined;
    for (0..rows) |r| {
        var pool: [64]u32 = undefined;
        for (pool[0..experts], 0..) |*p, i| p.* = @intCast(i);
        rnd.shuffle(u32, pool[0..experts]);
        for (0..topk) |k| {
            ids[r * topk + k] = pool[k];
            probs[r * topk + k] = (rnd.float(f32) + 0.1) / 6;
        }
    }
    const shape = [_]c_int{ 1, @intCast(rows), topk };
    const f32_scores = try ops.own(try mlx.newData(&probs, &shape, .float32));
    return .{ .ids = try ops.own(try mlx.newData(&ids, &shape, .uint32)), .scores = try ops.cast(f32_scores, .bfloat16) };
}

pub const Weights = struct {
    shared: api.riders_gated.Shared,
    logit: api.riders_gated.Affine,
    group: usize,
    trellis: ?TrellisShared = null,
    shared_trellis: ?*const TrellisShared = null,

    pub fn deinit(self: *Weights, a: std.mem.Allocator) void {
        if (self.trellis) |*t| t.deinit(a);
    }
};

var cached_trellis_96: ?TrellisShared = null;

fn sharedTrellis96(s: mlx.mlx_stream) !*const TrellisShared {
    if (cached_trellis_96) |*t| return t;
    const c_alloc = std.heap.c_allocator;
    var arena = std.heap.ArenaAllocator.init(c_alloc);
    defer arena.deinit();
    var random = std.Random.DefaultPrng.init(913);
    var local_ops = Ops{ .s = s };
    errdefer local_ops.deinit();
    var t = try TrellisShared.init(&local_ops, c_alloc, arena.allocator(), random.random(), s, 96, api.format.Decode.tabled(.spec1, .w15));
    errdefer t.deinit(c_alloc);
    try t.held.appendSlice(c_alloc, local_ops.values[0..local_ops.count]);
    local_ops.count = 0;
    cached_trellis_96 = t;
    return &cached_trellis_96.?;
}

/// A layer's shared expert at hidden width `hidden_k`: affine8 at `group`, or with `trellis_bits` other than 0 the
/// trunk's trellis banks at that packed rate (96 is 6 bits).
pub fn weights(ops: *Ops, a: std.mem.Allocator, rnd: std.Random, s: mlx.mlx_stream, hidden_k: usize, width: usize, group: usize, gain: f32, trellis_bits: u32) !Weights {
    if (trellis_bits == 96 and hidden_k == hidden and width == inter) {
        const t = try sharedTrellis96(s);
        return .{ .shared = try t.shared(ops), .logit = t.logit, .group = group, .shared_trellis = t };
    }
    if (trellis_bits != 0) {
        var t = try TrellisShared.init(ops, a, a, rnd, s, trellis_bits, api.format.Decode.tabled(.spec1, .w15));
        errdefer t.deinit(a);
        return .{ .shared = try t.shared(ops), .logit = t.logit, .group = group, .trellis = t };
    }
    return .{
        .shared = .{
            .gate = try affineBank(ops, a, rnd, width, hidden_k, group, gain),
            .up = try affineBank(ops, a, rnd, width, hidden_k, group, gain),
            .down = try affineBank(ops, a, rnd, hidden_k, width, group, gain),
            .sigmoid = try trunk_mod.swigluSigTable(s, .bfloat16, std.heap.c_allocator),
        },
        .logit = try affineBank(ops, a, rnd, 1, hidden_k, 64, gain),
        .group = group,
    };
}

pub const Chain = union(enum) { bank: api.Bank, ragged: *const api.Ragged };

/// Today's chain for the layer: the shared projections as `moeSharedDown` and `moeSharedGateLogit` run them, then the
/// routed experts with the gated shared add as `moeTrellis` runs them.
pub fn separate(ops: *Ops, x: Arr, w: Weights, chain: Chain, ids: Arr, scores: Arr, dec: api.format.Decode) !Arr {
    if (w.trellis) |t| return t.separate(ops, x, chain, ids, scores, dec);
    if (w.shared_trellis) |t| return t.separate(ops, x, chain, ids, scores, dec);
    const s = ops.s;
    const g = try ops.own(try trunk_mod.qmatmulBits(x, w.shared.gate.weight, w.shared.gate.scales, w.shared.gate.biases, 8, @intCast(w.group), .affine, s));
    const u = try ops.own(try trunk_mod.qmatmulBits(x, w.shared.up.weight, w.shared.up.scales, w.shared.up.biases, 8, @intCast(w.group), .affine, s));
    const act = try ops.own((try trunk_mod.fusedSwiGLU(s, g, u)) orelse return error.TestExpectedSwiglu);
    const down = try ops.own(try trunk_mod.qmatmulBits(act, w.shared.down.weight, w.shared.down.scales, w.shared.down.biases, 8, @intCast(w.group), .affine, s));
    const logit = try ops.own(try trunk_mod.qmatmulBits(x, w.logit.weight, w.logit.scales, w.logit.biases, 8, 64, .affine, s));
    return ops.own(switch (chain) {
        .bank => |bank| try api.moeWithGatedShared(s, x, bank, ids, scores, dec, false, down, logit),
        .ragged => |rb| try api.moeRagged(s, x, rb, ids, scores, dec, false, down, logit),
    });
}

const SameBitsPair = struct { eq: Arr, live: Arr, n: usize };

fn queueSameBits(s: mlx.mlx_stream, want: Arr, got: Arr) !SameBitsPair {
    try std.testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
    try std.testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(want));
    try std.testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(got));
    var wc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wc);
    var gc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gc);
    try mlx.check(mlx.mlx_contiguous(&wc, want, false, s));
    try mlx.check(mlx.mlx_contiguous(&gc, got, false, s));
    var wv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wv);
    var gv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gv);
    try mlx.check(mlx.mlx_view(&wv, wc, .uint16, s));
    try mlx.check(mlx.mlx_view(&gv, gc, .uint16, s));
    var eq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, wv, gv, false, s));
    const zero = mlx.mlx_array_new_int(0);
    defer _ = mlx.mlx_array_free(zero);
    var is_zero = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(is_zero);
    try mlx.check(mlx.mlx_equal(&is_zero, wv, zero, s));
    var is_zero_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(is_zero_i32);
    try mlx.check(mlx.mlx_astype(&is_zero_i32, is_zero, .int32, s));
    var zeros = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(zeros);
    try mlx.check(mlx.mlx_sum(&zeros, is_zero_i32, false, s));
    return .{ .eq = eq, .live = zeros, .n = mlx.mlx_array_size(got) };
}

fn evalSameBitsPairs(pairs: []const SameBitsPair) !void {
    if (pairs.len == 0) return;
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (pairs) |p| {
        _ = mlx.mlx_vector_array_append_value(vec, p.eq);
        _ = mlx.mlx_vector_array_append_value(vec, p.live);
    }
    try mlx.check(mlx.mlx_eval(vec));
    for (pairs) |p| {
        var ok = false;
        try mlx.check(mlx.mlx_array_item_bool(&ok, p.eq));
        var zeros: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&zeros, p.live));
        const live = p.n - @as(usize, @intCast(zeros));
        // A chain of zeros would equal itself.
        try std.testing.expect(live > p.n / 2);
        try std.testing.expect(ok);
    }
}

fn freeSameBitsPairs(pairs: []const SameBitsPair) void {
    for (pairs) |p| {
        _ = mlx.mlx_array_free(p.eq);
        _ = mlx.mlx_array_free(p.live);
    }
}

const TestSharedCache = struct {
    bank: ?api.Bank = null,
    ragged: ?api.Ragged = null,
    affine_128: ?Weights = null,
    trellis_64: ?TrellisShared = null,
    handed_gate: ?api.riders_gated.Affine = null,
    held: std.ArrayList(Arr) = .empty,

    fn ownOps(self: *TestSharedCache, local_ops: *Ops) !void {
        try self.held.appendSlice(std.heap.c_allocator, local_ops.values[0..local_ops.count]);
        local_ops.count = 0;
    }

    fn getBank(self: *TestSharedCache, s: mlx.mlx_stream) !api.Bank {
        if (self.bank) |b| return b;
        var local_ops = Ops{ .s = s };
        errdefer local_ops.deinit();
        const b = try routedBank(&local_ops, 24, 44, 64, 53);
        try self.ownOps(&local_ops);
        self.bank = b;
        return b;
    }

    fn getRagged(self: *TestSharedCache, s: mlx.mlx_stream) !*const api.Ragged {
        if (self.ragged) |*rb| return rb;
        var local_ops = Ops{ .s = s };
        errdefer local_ops.deinit();
        var rb = try raggedLayer(&local_ops, s);
        errdefer rb.deinit();
        try self.ownOps(&local_ops);
        self.ragged = rb;
        return &self.ragged.?;
    }

    fn getAffine128(self: *TestSharedCache, s: mlx.mlx_stream) !Weights {
        if (self.affine_128) |w| return w;
        var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        defer arena.deinit();
        var prng = std.Random.DefaultPrng.init(905);
        var local_ops = Ops{ .s = s };
        errdefer local_ops.deinit();
        const w = try weights(&local_ops, arena.allocator(), prng.random(), s, hidden, inter, 128, 1, 0);
        try self.ownOps(&local_ops);
        self.affine_128 = w;
        return w;
    }

    fn getTrellis64(self: *TestSharedCache, s: mlx.mlx_stream) !*const TrellisShared {
        if (self.trellis_64) |*t| return t;
        const c_alloc = std.heap.c_allocator;
        var arena = std.heap.ArenaAllocator.init(c_alloc);
        defer arena.deinit();
        var prng = std.Random.DefaultPrng.init(914);
        var local_ops = Ops{ .s = s };
        errdefer local_ops.deinit();
        var t = try TrellisShared.init(&local_ops, c_alloc, arena.allocator(), prng.random(), s, 64, api.format.Decode.tabled(.spec1, .w15));
        errdefer t.deinit(c_alloc);
        try t.held.appendSlice(c_alloc, local_ops.values[0..local_ops.count]);
        local_ops.count = 0;
        self.trellis_64 = t;
        return &self.trellis_64.?;
    }

    fn getHandedGate(self: *TestSharedCache, s: mlx.mlx_stream) !api.riders_gated.Affine {
        if (self.handed_gate) |g| return g;
        var prng = std.Random.DefaultPrng.init(5);
        var local_ops = Ops{ .s = s };
        errdefer local_ops.deinit();
        const g = try affineBank(&local_ops, std.heap.c_allocator, prng.random(), 1, hidden, 64, 1);
        try self.ownOps(&local_ops);
        self.handed_gate = g;
        return g;
    }
};

var test_shared_cache: TestSharedCache = .{};

const Rates = struct { dec: api.format.Decode, rates: [3]c_int };
// Gate/up and down at their own rates: the down launch is keyed on its own.
const one_bank_cases = [_]Rates{
    .{ .dec = test_dec, .rates = .{ 44, 44, 64 } },
};
/// One row and the widest verify block: a row count only sets the fold's grid height.
const fold_rows = [_]usize{ 1, 8 };

test "Qwen shared expert folded into the one-bank routed launches is bit exact to the separate chain" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var random = std.Random.DefaultPrng.init(901);
    const rnd = random.random();
    const experts: c_int = 24;
    for (one_bank_cases) |kind| {
        const bank = try test_shared_cache.getBank(s);
        for ([_]usize{ 128, 64 }) |group| {
            var wops = Ops{ .s = s };
            defer wops.deinit();
            const w = if (group == 128)
                try test_shared_cache.getAffine128(s)
            else
                try weights(&wops, std.testing.allocator, rnd, s, hidden, inter, group, 1, 0);
            var scope = Ops{ .s = s };
            defer scope.deinit();
            var pairs: [fold_rows.len * 4]SameBitsPair = undefined;
            var n_pairs: usize = 0;
            defer freeSameBitsPairs(pairs[0..n_pairs]);
            for (fold_rows) |rows| {
                const route = try routing(&scope, rnd, rows, @intCast(experts));
                const x = try randomBf16(&scope, std.testing.allocator, rnd, &.{ 1, @intCast(rows), hidden }, 4);
                const want = try separate(&scope, x, w, .{ .bank = bank }, route.ids, route.scores, kind.dec);
                // The router kernel's own logit rides in at one row, the rider's at every width.
                for ([_]bool{ false, true }) |router_logit| {
                    var sh = w.shared;
                    var gate: ?Arr = null;
                    if (router_logit) {
                        gate = try scope.own(try trunk_mod.qmatmulBits(x, w.logit.weight, w.logit.scales, w.logit.biases, 8, 64, .affine, s));
                    } else sh.logit = w.logit;
                    for ([_]?bool{ null, false }) |prep_ov| {
                        api.fold_gated.downPrepOverridePtr().* = prep_ov;
                        defer api.fold_gated.downPrepOverridePtr().* = null;
                        const expected_launches: usize = if (prep_ov == null) 4 else 3;
                        const folded_before = api.fold_gated.foldedCount();
                        const launches_before = api.fold_gated.launchCount();
                        const dispatches_before = api.kernels.fusedDispatchCount();
                        const got = try scope.own((try api.fold_gated.moeGatedSharedFolded(s, x, bank, route.ids, route.scores, kind.dec, sh, gate)) orelse return error.TestExpectedFold);
                        try std.testing.expectEqual(folded_before + 1, api.fold_gated.foldedCount());
                        try std.testing.expectEqual(launches_before + expected_launches, api.fold_gated.launchCount());
                        try std.testing.expectEqual(dispatches_before + @as(u32, @intCast(expected_launches)), api.kernels.fusedDispatchCount());
                        pairs[n_pairs] = try queueSameBits(s, want, got);
                        n_pairs += 1;
                    }
                }
            }
            try evalSameBitsPairs(pairs[0..n_pairs]);
        }
    }
}

const group_sizes = [_]c_int{ 5, 9, 10 };
pub const group_rates = [_][3]c_int{ .{ 32, 32, 32 }, .{ 44, 44, 44 }, .{ 64, 64, 48 } };

fn raggedLayer(ops: *Ops, s: mlx.mlx_stream) !api.Ragged {
    var banks: [3]api.Bank = undefined;
    for (&banks, group_sizes, group_rates, 0..) |*bank, count, r, g| bank.* = try routedBank(ops, count, r[0], r[2], 70 + 10 * @as(u64, @intCast(g)));
    return api.Ragged.init(s, &banks);
}

test "Qwen shared expert folded into the rate-grouped routed launches is bit exact to the separate chain" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var random = std.Random.DefaultPrng.init(907);
    const rnd = random.random();
    const rb = try test_shared_cache.getRagged(s);
    const w = try test_shared_cache.getAffine128(s);
    for ([_]api.format.Decode{ test_dec, api.format.Decode.tabled(.spec1, .w15) }) |dec| {
        var ops = Ops{ .s = s };
        defer ops.deinit();
        var pairs: [fold_rows.len * 2]SameBitsPair = undefined;
        var n_pairs: usize = 0;
        defer freeSameBitsPairs(pairs[0..n_pairs]);
        for (fold_rows) |rows| {
            const route = try routing(&ops, rnd, rows, 24);
            const x = try randomBf16(&ops, std.testing.allocator, rnd, &.{ 1, @intCast(rows), hidden }, 4);
            const want = try separate(&ops, x, w, .{ .ragged = rb }, route.ids, route.scores, dec);
            for ([_]bool{ false, true }) |router_logit| {
                var sh = w.shared;
                var gate: ?Arr = null;
                if (router_logit) {
                    gate = try ops.own(try trunk_mod.qmatmulBits(x, w.logit.weight, w.logit.scales, w.logit.biases, 8, 64, .affine, s));
                } else sh.logit = w.logit;
                const folded_before = api.rate_groups.foldedCount();
                const launches_before = api.rate_groups.foldLaunchCount();
                const dispatches_before = api.kernels.fusedDispatchCount();
                const expected_launches: usize = if (rows == 1) 4 else 5;
                const got = try ops.own((try api.rate_groups.moeGatedSharedFolded(s, x, rb, route.ids, route.scores, dec, sh, gate)) orelse return error.TestExpectedFold);
                try std.testing.expectEqual(folded_before + 1, api.rate_groups.foldedCount());
                try std.testing.expectEqual(launches_before + expected_launches, api.rate_groups.foldLaunchCount());
                try std.testing.expectEqual(dispatches_before + expected_launches, api.kernels.fusedDispatchCount());
                pairs[n_pairs] = try queueSameBits(s, want, got);
                n_pairs += 1;
            }
        }
        try evalSameBitsPairs(pairs[0..n_pairs]);
    }
}

test "Qwen shared expert fold declines what the separate chain must run" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var random = std.Random.DefaultPrng.init(911);
    const rnd = random.random();
    var ops = Ops{ .s = s };
    defer ops.deinit();
    const rb = try test_shared_cache.getRagged(s);
    const bank = try test_shared_cache.getBank(s);
    const w = try test_shared_cache.getAffine128(s);
    var with_logit = w.shared;
    with_logit.logit = w.logit;
    const four = try routing(&ops, rnd, 4, 24);
    const x4 = try randomBf16(&ops, std.testing.allocator, rnd, &.{ 1, 4, hidden }, 4);
    const before = api.fold_gated.foldedCount() + api.rate_groups.foldedCount();
    const dispatches = api.kernels.fusedDispatchCount();
    const fold = api.fold_gated.moeGatedSharedFolded;
    const rag = api.rate_groups.moeGatedSharedFolded;
    // Nine rows are past the verify width.
    const nine = try routing(&ops, rnd, 8, 24);
    const x9 = try randomBf16(&ops, std.testing.allocator, rnd, &.{ 1, 9, hidden }, 4);
    try std.testing.expect((try fold(s, x9, bank, nine.ids, nine.scores, test_dec, with_logit, null)) == null);
    try std.testing.expect((try rag(s, x9, rb, nine.ids, nine.scores, test_dec, with_logit, null)) == null);
    // Ids of another row count, f16 activations, a missing gate logit, a gate of the wrong width.
    try std.testing.expect((try fold(s, x4, bank, nine.ids, nine.scores, test_dec, with_logit, null)) == null);
    try std.testing.expect((try fold(s, try ops.cast(x4, .float16), bank, four.ids, four.scores, test_dec, with_logit, null)) == null);
    try std.testing.expect((try fold(s, x4, bank, four.ids, four.scores, test_dec, w.shared, null)) == null);
    try std.testing.expect((try rag(s, x4, rb, four.ids, four.scores, test_dec, w.shared, null)) == null);
    const short = try randomBf16(&ops, std.testing.allocator, rnd, &.{3}, 1);
    try std.testing.expect((try fold(s, x4, bank, four.ids, four.scores, test_dec, w.shared, short)) == null);
    // Shared banks the riders do not read: four-bit codes, group 32, a hidden width off the 128 grid, f32 scales.
    var narrow = with_logit;
    narrow.gate.weight = try ops.slice(w.shared.gate.weight, 1, 0, @intCast(hidden / 8));
    try std.testing.expect((try fold(s, x4, bank, four.ids, four.scores, test_dec, narrow, null)) == null);
    var wide_scales = with_logit;
    wide_scales.down.scales = try ops.cast(w.shared.down.scales, .float32);
    try std.testing.expect((try fold(s, x4, bank, four.ids, four.scores, test_dec, wide_scales, null)) == null);
    // A codebook whose table the decode does not carry.
    try std.testing.expect((try fold(s, x4, bank, four.ids, four.scores, .{ .codebook = .spec1, .window = .w15 }, with_logit, null)) == null);
    try std.testing.expectEqual(before, api.fold_gated.foldedCount() + api.rate_groups.foldedCount());
    try std.testing.expectEqual(dispatches, api.kernels.fusedDispatchCount());
}

/// A trellis shared expert at the trunk's bits `n`: the stacked gate/up and the down, with the loader's stack.
pub const TrellisShared = struct {
    held: std.ArrayList(Arr) = .empty,
    stack: trunk_stq.Shared,
    down: trunk_stq.Triple,
    logit: api.riders_gated.Affine,
    dec: api.format.Decode,

    /// `bytes` backs the host banks and must outlive the weights' build only; `a` holds the arrays' list.
    pub fn init(ops: *Ops, a: std.mem.Allocator, bytes: std.mem.Allocator, rnd: std.Random, s: mlx.mlx_stream, n: u32, dec: api.format.Decode) !TrellisShared {
        var self: TrellisShared = undefined;
        self.held = .empty;
        self.dec = dec;
        var parts: [2]trunk_stq.Triple = undefined;
        for (&parts) |*part| {
            const bank = try trunk_stq.TestBank.init(bytes, rnd, hidden, inter, n);
            part.* = try bank.triple(s);
            try self.held.appendSlice(a, &.{ part.w, part.s, part.b });
        }
        self.stack = (try trunk_stq.fuse(&.{ &parts[0], &parts[1] }, &self.held, a, s)) orelse return error.TestExpectedStack;
        const down = try trunk_stq.TestBank.init(bytes, rnd, inter, hidden, n);
        self.down = try down.triple(s);
        try self.held.appendSlice(a, &.{ self.down.w, self.down.s, self.down.b });
        self.logit = try affineBank(ops, bytes, rnd, 1, hidden, 64, 1);
        return self;
    }

    pub fn deinit(self: *TrellisShared, a: std.mem.Allocator) void {
        for (self.held.items) |v| _ = mlx.mlx_array_free(v);
        self.held.deinit(a);
    }

    pub fn shared(self: *const TrellisShared, ops: *Ops) !api.riders_gated.Shared {
        return .{
            .sigmoid = try trunk_mod.swigluSigTable(ops.s, .bfloat16, std.heap.c_allocator),
            .trellis = .{ .gate_up = self.stack.p, .down = .{ .trellis = self.down.w, .suh = self.down.s, .svh = self.down.b }, .dec = self.dec },
        };
    }

    /// Today's chain for the layer: the stacked gate/up, SwiGLU and down as `moeSharedDown` runs them.
    pub fn separate(self: *const TrellisShared, ops: *Ops, x: Arr, chain: Chain, ids: Arr, scores: Arr, dec: api.format.Decode) !Arr {
        const s = ops.s;
        const wide = mlx.getShape(x)[1] > api.project_rows.PROJECT_ROWS_MAX;
        var gu: [2]Arr = undefined;
        if (!try trunk_stq.sharedProject(s, x, self.stack, self.dec, &gu, wide)) return error.TestExpectedStack;
        const g = try ops.own(gu[0]);
        const u = try ops.own(gu[1]);
        const act = try ops.own((try trunk_mod.fusedSwiGLU(s, g, u)) orelse return error.TestExpectedSwiglu);
        const down = try ops.own(try trunk_stq.matmul(s, act, self.down.w, self.down.s, self.down.b, self.dec, wide));
        const logit = try ops.own(try trunk_mod.qmatmulBits(x, self.logit.weight, self.logit.scales, self.logit.biases, 8, 64, .affine, s));
        return ops.own(switch (chain) {
            .bank => |bank| try api.moeWithGatedShared(s, x, bank, ids, scores, dec, false, down, logit),
            .ragged => |rb| try api.moeRagged(s, x, rb, ids, scores, dec, false, down, logit),
        });
    }
};

test "Qwen trellis shared expert folded into the routed launches is bit exact to the separate chain" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var random = std.Random.DefaultPrng.init(913);
    const rnd = random.random();
    const rb = try test_shared_cache.getRagged(s);
    const bank = try test_shared_cache.getBank(s);
    // Each trunk rate once, the one-bank chain at K4 and the rate-grouped one at K6.
    for ([_]u32{ 96, 64 }, [_]usize{ 1, 0 }) |bits, chain_kind| {
        const w: *const TrellisShared = if (bits == 96) try sharedTrellis96(s) else try test_shared_cache.getTrellis64(s);
        var ops = Ops{ .s = s };
        defer ops.deinit();
        var pairs: [fold_rows.len * 4]SameBitsPair = undefined;
        var n_pairs: usize = 0;
        defer freeSameBitsPairs(pairs[0..n_pairs]);
        for (fold_rows) |rows| {
            const dec = if (chain_kind == 0) test_dec else api.format.Decode.tabled(.spec1, .w15);
            const route = try routing(&ops, rnd, rows, 24);
            const x = try randomBf16(&ops, std.testing.allocator, rnd, &.{ 1, @intCast(rows), hidden }, 4);
            const chain: Chain = if (chain_kind == 0) .{ .bank = bank } else .{ .ragged = rb };
            const want = try w.separate(&ops, x, chain, route.ids, route.scores, dec);
            for ([_]bool{ false, true }) |router_logit| {
                var sh = try w.shared(&ops);
                var gate: ?Arr = null;
                if (router_logit) {
                    gate = try ops.own(try trunk_mod.qmatmulBits(x, w.logit.weight, w.logit.scales, w.logit.biases, 8, 64, .affine, s));
                } else sh.logit = w.logit;
                const prep_modes: []const ?bool = if (chain_kind == 0) &.{ null, false } else &.{null};
                for (prep_modes) |prep_ov| {
                    api.fold_gated.downPrepOverridePtr().* = prep_ov;
                    defer api.fold_gated.downPrepOverridePtr().* = null;
                    const dispatches_before = api.kernels.fusedDispatchCount();
                    const expected_dispatches: u32 = if (chain_kind == 0)
                        (if (prep_ov == null) 4 else 3)
                    else if (rows == 1)
                        4
                    else
                        5;
                    const got = try ops.own((if (chain_kind == 0)
                        try api.fold_gated.moeGatedSharedFolded(s, x, bank, route.ids, route.scores, dec, sh, gate)
                    else
                        try api.rate_groups.moeGatedSharedFolded(s, x, rb, route.ids, route.scores, dec, sh, gate)) orelse return error.TestExpectedFold);
                    try std.testing.expectEqual(dispatches_before + expected_dispatches, api.kernels.fusedDispatchCount());
                    pairs[n_pairs] = try queueSameBits(s, want, got);
                    n_pairs += 1;
                }
            }
        }
        try evalSameBitsPairs(pairs[0..n_pairs]);
    }
}

test "Qwen trellis shared expert pure-SIMD Part-B matches separate chain across S=1..16 on qwen4_exp (2560/640) and qwen4_moe (2048/512)" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const simd_scope = api.device.forceMatrix(false);
    defer simd_scope.end();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var random = std.Random.DefaultPrng.init(947);
    const rnd = random.random();

    // 1. qwen4_exp (2560/640, topk=10): both rate-grouped (K6) and one-bank (K4) across MB=1 (1..8) and MB=2 (9..16).
    {
        const rb = try test_shared_cache.getRagged(s);
        const bank = try test_shared_cache.getBank(s);
        const w96 = try sharedTrellis96(s);
        const w64 = try test_shared_cache.getTrellis64(s);
        var ops = Ops{ .s = s };
        defer ops.deinit();
        var pairs: [12]SameBitsPair = undefined;
        var n_pairs: usize = 0;
        defer freeSameBitsPairs(pairs[0..n_pairs]);
        for ([_]usize{ 1, 2, 8, 9, 16 }) |rows| {
            const route = try routing(&ops, rnd, rows, 24);
            const x = try randomBf16(&ops, std.testing.allocator, rnd, &.{ 1, @intCast(rows), hidden }, 4);
            // Rate-grouped K6 (with router-provided logit and fold-computed logit)
            const dec_rg = api.format.Decode.tabled(.spec1, .w15);
            const want_rg = try w96.separate(&ops, x, .{ .ragged = rb }, route.ids, route.scores, dec_rg);
            for ([_]bool{ false, true }) |router_logit| {
                if (router_logit and rows != 1 and rows != 9) continue;
                var sh = try w96.shared(&ops);
                var gate: ?Arr = null;
                if (router_logit) {
                    gate = try ops.own(try trunk_mod.qmatmulBits(x, w96.logit.weight, w96.logit.scales, w96.logit.biases, 8, 64, .affine, s));
                } else sh.logit = w96.logit;
                const g_geo = api.riders_gated.geometry(sh, hidden, @intCast(rows)) orelse return error.TestExpectedShared;
                try std.testing.expect(!g_geo.tr.?.gu.nax and g_geo.tr.?.gu.smat);
                const got = try ops.own((try api.rate_groups.moeGatedSharedFolded(s, x, rb, route.ids, route.scores, dec_rg, sh, gate)) orelse return error.TestExpectedFold);
                pairs[n_pairs] = try queueSameBits(s, want_rg, got);
                n_pairs += 1;
            }
            // One-bank K4
            const want_b = try w64.separate(&ops, x, .{ .bank = bank }, route.ids, route.scores, test_dec);
            var sh64 = try w64.shared(&ops);
            sh64.logit = w64.logit;
            const got_b = try ops.own((try api.fold_gated.moeGatedSharedFolded(s, x, bank, route.ids, route.scores, test_dec, sh64, null)) orelse return error.TestExpectedFold);
            pairs[n_pairs] = try queueSameBits(s, want_b, got_b);
            n_pairs += 1;
        }
        try evalSameBitsPairs(pairs[0..n_pairs]);
    }

    // 2. qwen4_moe (hidden=2048, shared_inter=512, topk=8): pure-SIMD shared_trellis at S=1, 4, 8.
    {
        const h_moe: usize = 2048;
        const im_moe: usize = 512;
        const k_moe: usize = 8;
        const n_tr: u32 = 80;
        const dec_tr = api.format.Decode.tabled(.spec1, .w15);
        var ops = Ops{ .s = s };
        defer ops.deinit();
        var held: std.ArrayList(Arr) = .empty;
        defer {
            for (held.items) |v| _ = mlx.mlx_array_free(v);
            held.deinit(a);
        }
        var parts: [2]trunk_stq.Triple = undefined;
        for (&parts) |*part| {
            const tb = try trunk_stq.TestBank.init(a, rnd, h_moe, im_moe, n_tr);
            part.* = try tb.triple(s);
            try held.appendSlice(a, &.{ part.w, part.s, part.b });
        }
        const stack = (try trunk_stq.fuse(&.{ &parts[0], &parts[1] }, &held, a, s)) orelse return error.TestExpectedStack;
        const down_tb = try trunk_stq.TestBank.init(a, rnd, im_moe, h_moe, n_tr);
        const down = try down_tb.triple(s);
        try held.appendSlice(a, &.{ down.w, down.s, down.b });
        const logit = try affineBank(&ops, a, rnd, 1, h_moe, 64, 1);

        // Routed one-bank MoE at 2048/512
        var r_projs: [3]api.Proj = undefined;
        for (&r_projs, 0..) |*proj, i| {
            const inp: c_int = if (i == 2) im_moe else h_moe;
            const outp: c_int = if (i == 2) h_moe else im_moe;
            const key = try ops.slot();
            try mlx.check(mlx.mlx_random_key(key, 800 + i));
            const codes = try ops.slot();
            try mlx.check(mlx.mlx_random_bits(codes, &[_]c_int{ 16, @divExact(inp, 16), @divExact(outp, 16), if (i == 2) 64 else 44 }, 4, 2, key.*, s));
            const su = try ops.slot();
            try mlx.check(mlx.mlx_random_uniform(su, try ops.scalar(-0.2, .float16), try ops.scalar(0.2, .float16), &[_]c_int{ 16, inp }, 2, .float16, key.*, s));
            const sv = try ops.slot();
            try mlx.check(mlx.mlx_random_uniform(sv, try ops.scalar(-0.05, .float16), try ops.scalar(0.05, .float16), &[_]c_int{ 16, outp }, 2, .float16, key.*, s));
            proj.* = .{ .trellis = codes.*, .suh = su.*, .svh = sv.* };
        }
        const bank_moe: api.Bank = .{ .gate = r_projs[0], .up = r_projs[1], .down = r_projs[2] };

        var pairs: [4]SameBitsPair = undefined;
        var n_pairs: usize = 0;
        defer freeSameBitsPairs(pairs[0..n_pairs]);
        for ([_]usize{ 1, 8, 9, 16 }) |rows| {
            var ids_h: [16 * k_moe]u32 = undefined;
            var sc_h: [16 * k_moe]f32 = undefined;
            for (0..rows) |r| for (0..k_moe) |k| {
                ids_h[r * k_moe + k] = @intCast((r * 3 + k) % 16);
                sc_h[r * k_moe + k] = (rnd.float(f32) + 0.1) / 6.0;
            };
            const r_ids = try ops.own(try mlx.newData(&ids_h, &.{ 1, @intCast(rows), k_moe }, .uint32));
            const r_sc_f = try ops.own(try mlx.newData(&sc_h, &.{ 1, @intCast(rows), k_moe }, .float32));
            const r_sc = try ops.cast(r_sc_f, .bfloat16);
            const x = try randomBf16(&ops, std.testing.allocator, rnd, &.{ 1, @intCast(rows), h_moe }, 4);

            const wide = rows > @as(usize, @intCast(api.project_rows.PROJECT_ROWS_MAX));
            var gu: [2]Arr = undefined;
            try std.testing.expect(try trunk_stq.sharedProject(s, x, stack, dec_tr, &gu, wide));
            const g_out = try ops.own(gu[0]);
            const u_out = try ops.own(gu[1]);
            const act = try ops.own((try trunk_mod.fusedSwiGLU(s, g_out, u_out)) orelse return error.TestExpectedSwiglu);
            const d_out = try ops.own(try trunk_stq.matmul(s, act, down.w, down.s, down.b, dec_tr, wide));
            const g_log = try ops.own(try trunk_mod.qmatmulBits(x, logit.weight, logit.scales, logit.biases, 8, 64, .affine, s));
            const want = try ops.own(try api.moeWithGatedShared(s, x, bank_moe, r_ids, r_sc, test_dec, false, d_out, g_log));

            const sh: api.riders_gated.Shared = .{
                .sigmoid = try trunk_mod.swigluSigTable(s, .bfloat16, std.heap.c_allocator),
                .logit = logit,
                .trellis = .{ .gate_up = stack.p, .down = .{ .trellis = down.w, .suh = down.s, .svh = down.b }, .dec = dec_tr },
            };
            const g_geo = api.riders_gated.geometry(sh, h_moe, @intCast(rows)) orelse return error.TestExpectedShared;
            try std.testing.expect(!g_geo.tr.?.gu.nax and g_geo.tr.?.gu.smat);
            const got = try ops.own((try api.fold_gated.moeGatedSharedFolded(s, x, bank_moe, r_ids, r_sc, test_dec, sh, null)) orelse return error.TestExpectedFold);
            pairs[n_pairs] = try queueSameBits(s, want, got);
            n_pairs += 1;
        }
        try evalSameBitsPairs(pairs[0..n_pairs]);
    }
}

test "Qwen trellis shared expert fold declines what the separate chain must run" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var random = std.Random.DefaultPrng.init(917);
    const rnd = random.random();
    var ops = Ops{ .s = s };
    defer ops.deinit();
    const bank = try test_shared_cache.getBank(s);
    const w = try sharedTrellis96(s);
    var sh = try w.shared(&ops);
    sh.logit = w.logit;
    const four = try routing(&ops, rnd, 4, 24);
    const x4 = try randomBf16(&ops, std.testing.allocator, rnd, &.{ 1, 4, hidden }, 4);
    const before = api.fold_gated.foldedCount();
    const dispatches = api.kernels.fusedDispatchCount();
    // A trunk codebook whose table the decode does not carry.
    var no_table = sh;
    no_table.trellis.?.dec = .{ .codebook = .spec1, .window = .w15 };
    try std.testing.expect((try api.fold_gated.moeGatedSharedFolded(s, x4, bank, four.ids, four.scores, test_dec, no_table, null)) == null);
    // A down bank off the gate/up width, a gate/up bank off the hidden width.
    var wrong_down = sh;
    wrong_down.trellis.?.down = sh.trellis.?.gate_up;
    try std.testing.expect((try api.fold_gated.moeGatedSharedFolded(s, x4, bank, four.ids, four.scores, test_dec, wrong_down, null)) == null);
    const narrow = try randomBf16(&ops, std.testing.allocator, rnd, &.{ 1, 4, hidden / 2 }, 4);
    try std.testing.expect((try api.fold_gated.moeGatedSharedFolded(s, narrow, bank, four.ids, four.scores, test_dec, sh, null)) == null);
    try std.testing.expectEqual(before, api.fold_gated.foldedCount());
    try std.testing.expectEqual(dispatches, api.kernels.fusedDispatchCount());
}

const MoeMlpWeights = trunk_mod.MoeMlpWeights;
const layer_weights = @import("../layer_weights.zig");
const ModelConfig = @import("../model.zig").ModelConfig;

/// A layer's weights as the loader holds them for the test's shared expert and routed chain; a dense gate keeps no
/// scales, and its logit is handed to the fold.
fn layerOf(w: Weights, chain: Chain, dense_gate: bool) MoeMlpWeights {
    var mw = std.mem.zeroInit(MoeMlpWeights, .{
        .shared_expert_gate = if (dense_gate)
            layer_weights.Linear{ .dense = w.logit.weight }
        else
            layer_weights.Linear{ .affine = .{ .w = w.logit.weight, .s = w.logit.scales, .b = w.logit.biases, .solved = undefined } },
    });
    if (w.trellis orelse if (w.shared_trellis) |p| p.* else null) |t| {
        mw.shared_gate_up_stack = t.stack;
        mw.shared_down_w = t.down.w;
        mw.shared_down_s = t.down.s;
        mw.shared_down_b = t.down.b;
    } else {
        mw.shared_gate_w = w.shared.gate.weight;
        mw.shared_gate_s = w.shared.gate.scales;
        mw.shared_gate_b = w.shared.gate.biases;
        mw.shared_up_w = w.shared.up.weight;
        mw.shared_up_s = w.shared.up.scales;
        mw.shared_up_b = w.shared.up.biases;
        mw.shared_down_w = w.shared.down.weight;
        mw.shared_down_s = w.shared.down.scales;
        mw.shared_down_b = w.shared.down.biases;
    }
    switch (chain) {
        .ragged => |rb| mw.trellis_ragged = rb.*,
        .bank => |b| {
            mw.switch_gate_w = b.gate.trellis;
            mw.switch_gate_s = b.gate.suh;
            mw.switch_gate_b = b.gate.svh;
            mw.switch_up_w = b.up.trellis;
            mw.switch_up_s = b.up.suh;
            mw.switch_up_b = b.up.svh;
            mw.switch_down_w = b.down.trellis;
            mw.switch_down_s = b.down.suh;
            mw.switch_down_b = b.down.svh;
        },
    }
    return mw;
}

const StoredCase = struct { trellis_bits: u32, ragged: bool, dense_gate: bool };
const stored_cases = [_]StoredCase{
    .{ .trellis_bits = 0, .ragged = true, .dense_gate = false },
    .{ .trellis_bits = 0, .ragged = false, .dense_gate = false },
    .{ .trellis_bits = 0, .ragged = true, .dense_gate = true },
    .{ .trellis_bits = 96, .ragged = true, .dense_gate = false },
    .{ .trellis_bits = 64, .ragged = false, .dense_gate = false },
    .{ .trellis_bits = 96, .ragged = false, .dense_gate = true },
};

/// A layer of the case, its geometry and routed shape bound as the loader does, the layer with only its geometry bound,
/// and the layer with neither.
const StoredLayer = struct {
    mw: MoeMlpWeights,
    geo_only: MoeMlpWeights,
    bare: MoeMlpWeights,
    shared: api.riders_gated.Shared,
    dec: api.format.Decode,
    trunk_dec: ?api.format.Decode,
};

fn storedLayer(ops: *Ops, a: std.mem.Allocator, rnd: std.Random, s: mlx.mlx_stream, c: StoredCase, rb: *const api.Ragged, bank: api.Bank) !StoredLayer {
    _ = a;
    _ = rnd;
    const w: Weights = switch (c.trellis_bits) {
        0 => try test_shared_cache.getAffine128(s),
        64 => blk: {
            const t = try test_shared_cache.getTrellis64(s);
            break :blk .{ .shared = try t.shared(ops), .logit = t.logit, .group = 128, .shared_trellis = t };
        },
        96 => blk: {
            const t = try sharedTrellis96(s);
            break :blk .{ .shared = try t.shared(ops), .logit = t.logit, .group = 128, .shared_trellis = t };
        },
        else => unreachable,
    };
    const trunk_dec: ?api.format.Decode = if (c.trellis_bits != 0) api.format.Decode.tabled(.spec1, .w15) else null;
    var cfg: ModelConfig = .{ .hidden_size = hidden, .trunk_quant = trunk_dec, .expert_layout = .trellis_k4 };
    var mw = layerOf(w, if (c.ragged) .{ .ragged = rb } else .{ .bank = bank }, c.dense_gate);
    try layer_weights.bindSharedGeometry(&mw, &cfg, s);
    var geo_only = mw;
    geo_only.routed_shape = null;
    var bare = geo_only;
    bare.shared_geo = @splat(null);
    const sigmoid = try trunk_mod.swigluSigTable(s, .bfloat16, std.heap.c_allocator);
    return .{
        .mw = mw,
        .geo_only = geo_only,
        .bare = bare,
        .shared = mw.foldShared(sigmoid, trunk_dec, !c.dense_gate, false) orelse return error.TestExpectedShared,
        .dec = if (c.ragged) api.format.Decode.tabled(.spec1, .w15) else test_dec,
        .trunk_dec = trunk_dec,
    };
}

/// The gate logit a dense gate's router hands the fold; none for an affine gate, which the fold computes.
fn handedLogit(ops: *Ops, c: StoredCase, x: Arr) !Arr {
    if (!c.dense_gate) return .{ .ctx = null };
    const gate_bank = try test_shared_cache.getHandedGate(ops.s);
    return ops.own(try trunk_mod.qmatmulBits(x, gate_bank.weight, gate_bank.scales, gate_bank.biases, 8, 64, .affine, ops.s));
}

test "Qwen shared expert fold: the geometry bound at load is the one the shapes give, and the fold keeps its bytes at every row count" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var random = std.Random.DefaultPrng.init(919);
    const rnd = random.random();
    const rb = try test_shared_cache.getRagged(s);
    const bank = try test_shared_cache.getBank(s);
    for (stored_cases) |c| {
        var case_ops = Ops{ .s = s };
        defer case_ops.deinit();
        const layer = try storedLayer(&case_ops, arena.allocator(), rnd, s, c, rb, bank);
        try std.testing.expectEqual(if (c.ragged) null else api.fold_gated.bankShape(bank, hidden), layer.mw.routed_shape);
        for (layer.mw.shared_geo, 1..) |stored, rows| {
            try std.testing.expectEqual(api.riders_gated.geometry(layer.shared, hidden, @intCast(rows)), stored);
            try std.testing.expect(stored != null);
        }
        var served: usize = 0;
        var pairs: [8]SameBitsPair = undefined;
        var n_pairs: usize = 0;
        defer freeSameBitsPairs(pairs[0..n_pairs]);
        var scope = Ops{ .s = s };
        defer scope.deinit();
        for ([_]usize{ 1, 8, 9, 16 }) |rows| {
            const route = try routing(&scope, rnd, rows, 24);
            const x = try randomBf16(&scope, std.testing.allocator, rnd, &.{ 1, @intCast(rows), hidden }, 4);
            const given = try handedLogit(&scope, c, x);
            const want = try folded(s, x, &layer.bare, route.ids, route.scores, layer.dec, layer.trunk_dec, given);
            const want_owned: ?Arr = if (want) |wv| try scope.own(wv) else null;
            for ([_]*const MoeMlpWeights{ &layer.geo_only, &layer.mw }) |mw| {
                const got = try folded(s, x, mw, route.ids, route.scores, layer.dec, layer.trunk_dec, given);
                try std.testing.expectEqual(want == null, got == null);
                if (want_owned) |wv| {
                    pairs[n_pairs] = try queueSameBits(s, wv, try scope.own(got.?));
                    n_pairs += 1;
                }
            }
            if (want != null) served += 1;
        }
        try evalSameBitsPairs(pairs[0..n_pairs]);
        try std.testing.expect(served > 0);
        if (c.trellis_bits == 0 or !api.kernels.gemmNaxOn()) continue;
        // Once the NAX latch is set, a bare layer falls back to pure-SIMD shared_trellis while a stale NAX-bound geo declines.
        const previous = api.kernels.gemmNaxFailedPtr().*;
        defer api.kernels.gemmNaxFailedPtr().* = previous;
        api.kernels.gemmNaxFailedPtr().* = true;
        var nax_scope = Ops{ .s = s };
        defer nax_scope.deinit();
        const route = try routing(&nax_scope, rnd, 2, 24);
        const x = try randomBf16(&nax_scope, std.testing.allocator, rnd, &.{ 1, 2, hidden }, 4);
        const given = try handedLogit(&nax_scope, c, x);
        const simd_got = try folded(s, x, &layer.bare, route.ids, route.scores, layer.dec, layer.trunk_dec, given);
        try std.testing.expect(simd_got != null);
        _ = try nax_scope.own(simd_got.?);
        try std.testing.expect((try folded(s, x, &layer.mw, route.ids, route.scores, layer.dec, layer.trunk_dec, given)) == null);
    }
}

test "Qwen shared expert fold: a stored geometry and routed shape save the shape reads of the banks on every call" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var random = std.Random.DefaultPrng.init(923);
    const rnd = random.random();
    const rb = try test_shared_cache.getRagged(s);
    const bank = try test_shared_cache.getBank(s);
    var got: [stored_cases.len][2]u64 = @splat(.{ 0, 0 });
    for (stored_cases, &got) |c, *counts| {
        var scope = Ops{ .s = s };
        defer scope.deinit();
        const layer = try storedLayer(&scope, arena.allocator(), rnd, s, c, rb, bank);
        const route = try routing(&scope, rnd, 1, 24);
        const x = try randomBf16(&scope, std.testing.allocator, rnd, &.{ 1, 1, hidden }, 4);
        const given = try handedLogit(&scope, c, x);
        for ([_]*const MoeMlpWeights{ &layer.bare, &layer.mw }, counts) |mw, *n| {
            for (0..2) |_| {
                const before = mlx.queryCount();
                _ = try scope.own((try folded(s, x, mw, route.ids, route.scores, layer.dec, layer.trunk_dec, given)) orelse return error.TestExpectedFold);
                n.* = mlx.queryCount() - before;
            }
        }
    }
    // Per case, the queries of one call with the shapes read and with the geometry and the one-bank routed shape stored
    // (trellis cases run on both NAX and pure-SIMD).
    const want = [stored_cases.len][2]u64{ .{ 56, 16 }, .{ 91, 16 }, .{ 49, 18 }, .{ 42, 16 }, .{ 77, 16 }, .{ 70, 18 } };
    try std.testing.expectEqual(want, got);
}
