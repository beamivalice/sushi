//! Step-5-Preview MoE router kernel: sigmoid + selection-only FP32 `router_bias` top-k selection.
//!
//! Reference math (verified from `Step-5-Preview-BF16/inference/model.py:2020-2031`):
//! - `logits = linear(hidden.float(), moe.gate.float())` (`[T, E]` FP32, NEVER BF16!)
//! - `gate_prob = sigmoid(logits)`
//! - `scores = gate_prob + router_bias`
//! - `top_scores, expert_ids = topk(scores, top_k)` (ties broken by ascending expert id)
//! - `weights = top_scores - router_bias[expert_ids]`
//! - if `renormalize`: `weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)`
//! - `weights = weights * scaling_factor` (`3.0`)
const std = @import("std");
const arch_msl = @import("msl.zig");
const api = @import("../tensor/api.zig");
const Arr = api.Arr;
const Kcfg = @import("step5_norm.zig").Kcfg;

pub const max_experts: c_int = 1024;
pub const max_k: c_int = 32;


pub const header = arch_msl.step5_route.header;




pub const source = arch_msl.step5_route.source;

var kernel: ?api.Kernel = null;

fn getKernel() !api.Kernel {
    if (kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_route", &.{ "logits", "bias", "map" }, &.{ "picks", "weights", "slots" }, source, header, true, false);
    kernel = k;
    return k;
}

pub fn fastPath(e: c_int, k: c_int) bool {
    return e > 256 and e <= 512 and k <= 16;
}

pub fn applies(s: api.Stream, logits: Arr, bias: Arr, k: c_int) bool {
    const sh = api.getShape(logits);
    const bd = api.dtype(bias);
    return api.streamIsGpu(s) and sh.len == 2 and sh[0] >= 1 and api.dtype(logits) == .float32 and
        k >= 1 and k <= max_k and k <= sh[1] and sh[1] <= max_experts and
        api.size(bias) == @as(usize, @intCast(sh[1])) and (bd == .float32 or bd == .bfloat16);
}

const Key = struct { t: c_int, e: c_int, k: c_int, map: bool, fast: bool, norm: bool, scale: c_int };
var cfgs: Kcfg.Cache(Key) = .{};

fn build(key: Key) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    for ([_]api.Dtype{ .uint32, .float32, .uint32 }) |dt| {
        try cfg.addOutput(&.{ key.t, key.k }, dt);
    }
    const tg: c_int = @intCast(@max(32, std.math.ceilPowerOfTwoAssert(u32, @intCast(key.e))));
    cfg.grid = .{ tg, key.t, 1 };
    cfg.group = .{ tg, 1, 1 };
    try cfg.addTemplate("E", .{ .int = key.e });
    try cfg.addTemplate("N", .{ .int = tg });
    try cfg.addTemplate("K", .{ .int = key.k });
    try cfg.addTemplate("MAP", .{ .boolean = key.map });
    try cfg.addTemplate("FAST", .{ .boolean = key.fast });
    try cfg.addTemplate("NORM", .{ .boolean = key.norm });
    try cfg.addTemplate("SCALE", .{ .int = key.scale });
    return cfg;
}

pub const Picked = struct {
    picks: Arr,
    weights: Arr,
    slots: ?Arr,

    pub fn deinit(self: Picked) void {
        api.free(self.picks);
        api.free(self.weights);
        if (self.slots) |sl| api.free(sl);
    }
};

/// Selects top-`k` experts per row of `logits [T, E]` F32 with selection-only `bias [E]`.
pub fn pick(_: api.Stream, logits: Arr, bias: Arr, k: c_int, renormalize: bool, scale: f32, map: ?Arr) !Picked {
    const sh = api.getShape(logits);
    const t = sh[0];
    const e = sh[1];
    if (t < 1 or e < 1 or e > max_experts or k < 1 or k > max_k or k > e) return error.Step5RouteBounds;
    const fast = fastPath(e, k);
    const kern = try getKernel();
    const cfg = try cfgs.get(.{
        .t = t,
        .e = e,
        .k = k,
        .map = map != null,
        .fast = fast,
        .norm = renormalize,
        .scale = Kcfg.bits(scale),
    }, build);
    const out = try api.launch3(kern, &.{ logits, bias, map orelse bias }, cfg);
    if (map == null) api.free(out[2]);
    return .{ .picks = out[0], .weights = out[1], .slots = if (map != null) out[2] else null };
}

// ── Tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

test "step5 route: release 352 experts top-8 (fast path) and tiny 8 experts top-2 match reference exactly" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const cases = [_]struct { e: c_int, k: c_int, t: c_int }{
        .{ .e = 352, .k = 8, .t = 4 },
        .{ .e = 8, .k = 2, .t = 5 },
    };
    for (cases, 0..) |c, ci| {
        const eu: usize = @intCast(c.e);
        const ku: usize = @intCast(c.k);
        const tu: usize = @intCast(c.t);
        const lg = try testing.allocator.alloc(f32, tu * eu);
        defer testing.allocator.free(lg);
        const bs = try testing.allocator.alloc(f32, eu);
        defer testing.allocator.free(bs);
        var prng = std.Random.DefaultPrng.init(ci + 100);
        for (lg) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 2.0);
        for (bs) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.25);

        const logits = try api.newData(lg.ptr, &.{ c.t, c.e }, .float32);
        defer api.free(logits);
        const bias = try api.newData(bs.ptr, &.{c.e}, .float32);
        defer api.free(bias);

        const got = try pick(s, logits, bias, c.k, true, 3.0, null);
        defer got.deinit();
        try api.eval(got.picks);
        try api.eval(got.weights);
        const got_ids = (try api.data(u32, got.picks))[0 .. tu * ku];
        const got_w = (try api.data(f32, got.weights))[0 .. tu * ku];

        const Pair = struct { score: f32, weight: f32, idx: u32 };
        const pairs = try testing.allocator.alloc(Pair, eu);
        defer testing.allocator.free(pairs);
        for (0..tu) |r| {
            for (0..eu) |i| {
                const x = lg[r * eu + i];
                const sig: f32 = 1.0 / (1.0 + @exp(-x));
                const b = bs[i];
                const biased = sig + b;
                pairs[i] = .{ .score = biased, .weight = biased - b, .idx = @intCast(i) };
            }
            std.mem.sortUnstable(Pair, pairs, {}, struct {
                fn lt(_: void, a: Pair, b: Pair) bool {
                    return a.score > b.score or (a.score == b.score and a.idx < b.idx);
                }
            }.lt);
            var sum: f32 = 0;
            for (0..ku) |j| sum += pairs[j].weight;
            for (0..ku) |j| {
                try testing.expectEqual(pairs[j].idx, got_ids[r * ku + j]);
                const want_w = (pairs[j].weight / (sum + 1e-20)) * 3.0;
                try testing.expectApproxEqAbs(want_w, got_w[r * ku + j], 1e-5);
            }
        }
    }
}
