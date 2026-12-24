//! Shortcut router and two-matrix expert bank. Projection weights use [out,in],
//! packed weights [expert,out,in/2], scales [expert,out,in/32].
const std = @import("std");
const api = @import("../tensor/api.zig");
const A = api.Arr;
const log = @import("../log.zig");
const mlp = @import("mistral5_mlp.zig");
const mxfp4_nax = @import("mistral5_mxfp4_nax.zig");
const rep_stage = @import("../rep_stage.zig");
const router_pf_nax = @import("../router_pf_nax.zig");

pub const max_experts: c_int = 512;
pub const max_top_k: u32 = 16;
pub const max_latent_dim: c_int = 2048;
pub const safehighk_min_rows: usize = 2;
pub const safehighk_max_rows: usize = 16;
pub const safehighk_flash_dim_threshold: u32 = 4096;

pub const RouteOpts = struct {
    /// true for Nano (`keys = sigmoid(logits) + bias`), false for Flash (`keys = logits + bias`).
    bias_on_score: bool = true,
    routed_scale: f32 = 3.16,
    top_k: u32 = 10,
    clamp_scale: f32 = 16.0,
    /// Optional model hidden dimension (`<= 4096` selects Nano SafeHighK preset, `> 4096` selects Flash).
    /// When `0`, `inferIsFlash` falls back to gate `K` (if known) or `!bias_on_score`.
    model_dim: u32 = 0,
};

/// Opt-in SafeHighK asymmetric draft MoE routing (`SUSHI_M5_SAFEHIGHK`).
/// Default is completely off (`mode == .off`, 100% lossless native top-k).
/// Accepted values:
/// - unset / `0` / `false` / `off`: disabled
/// - `1` / `true` / `on` / `auto`: auto-selects Nano (`dim <= 4096`: `10,4,3,2,2,...`) vs Flash (`dim > 4096`: `10,3,2,1,1,...`)
/// - `nano`: forces Nano budget schedule (`10,4,3,2,2,...`)
/// - `flash`: forces Flash budget schedule (`10,3,2,1,1,...`)
/// - comma-separated list of >= 2 integers (e.g. `10,4,3,2` or `10,3,2,1`): row 0 stays native top-k,
///   subsequent entries cap NEW experts added per draft row `m >= 1` (last entry repeats for further rows).
pub const SafeHighKConfig = struct {
    pub const Mode = enum { off, auto, nano, flash, custom };
    pub const nano_budgets: [safehighk_max_rows]u8 = .{ 10, 4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2 };
    pub const flash_budgets: [safehighk_max_rows]u8 = .{ 10, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 };

    mode: Mode = .off,
    custom_budgets: [safehighk_max_rows]u8 = nano_budgets,

    pub fn isEnabled(self: SafeHighKConfig) bool {
        return self.mode != .off;
    }

    pub fn parse(raw: ?[]const u8) SafeHighKConfig {
        const s = std.mem.trim(u8, raw orelse return .{}, " \t\r\n");
        if (s.len == 0 or std.mem.eql(u8, s, "0") or
            std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off"))
            return .{};
        if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or
            std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "auto"))
            return .{ .mode = .auto };
        if (std.ascii.eqlIgnoreCase(s, "nano")) return .{ .mode = .nano };
        if (std.ascii.eqlIgnoreCase(s, "flash")) return .{ .mode = .flash };

        var budgets: [safehighk_max_rows]u8 = @splat(0);
        var count: usize = 0;
        var last: u8 = 0;
        var it = std.mem.splitScalar(u8, s, ',');
        while (it.next()) |tok| {
            const item = std.mem.trim(u8, tok, " \t\r\n");
            if (item.len == 0) return .{};
            const v = std.fmt.parseInt(u32, item, 10) catch return .{};
            const clamped: u8 = @intCast(@min(v, max_top_k));
            if (count < safehighk_max_rows) budgets[count] = clamped;
            last = clamped;
            count += 1;
        }
        if (count < 2) return .{};
        for (count..safehighk_max_rows) |i| budgets[i] = last;
        return .{ .mode = .custom, .custom_budgets = budgets };
    }

    pub fn effectiveBudgets(self: SafeHighKConfig, is_flash: bool) [safehighk_max_rows]u8 {
        return switch (self.mode) {
            .off => @splat(@as(u8, @intCast(max_top_k))),
            .auto => if (is_flash) flash_budgets else nano_budgets,
            .nano => nano_budgets,
            .flash => flash_budgets,
            .custom => self.custom_budgets,
        };
    }

    pub fn shouldApply(self: SafeHighKConfig, rows: usize, top_k: u32, n_exp: usize) bool {
        if (!self.isEnabled()) return false;
        return rows >= safehighk_min_rows and rows <= safehighk_max_rows and
            top_k > 0 and top_k <= max_top_k and
            n_exp >= top_k and n_exp <= @as(usize, @intCast(max_experts));
    }

    /// Packs draft row budgets `m = 1..15` (8 bits per row) into four 32-bit function constants.
    pub fn packBudgets(self: SafeHighKConfig, is_flash: bool) [4]i32 {
        const b = self.effectiveBudgets(is_flash);
        var packed_u: [4]u32 = .{ 0, 0, 0, 0 };
        for (1..safehighk_max_rows) |m| {
            const idx = m - 1;
            const shift: u5 = @intCast((idx & 3) * 8);
            packed_u[idx >> 2] |= @as(u32, b[m]) << shift;
        }
        return .{ @bitCast(packed_u[0]), @bitCast(packed_u[1]), @bitCast(packed_u[2]), @bitCast(packed_u[3]) };
    }
};

pub fn inferIsFlash(opts: RouteOpts, gate_dim: u32) bool {
    const dim = if (opts.model_dim > 0) opts.model_dim else gate_dim;
    if (dim > 0) return dim > safehighk_flash_dim_threshold;
    return !opts.bias_on_score;
}

pub fn safeHighKConfig() SafeHighKConfig {
    const Cache = struct {
        // 0 = uninit, 1 = initializing, 2 = ready.
        var state: std.atomic.Value(u8) = .init(0);
        var cfg: SafeHighKConfig = .{};
    };
    if (Cache.state.load(.acquire) == 2) return Cache.cfg;
    if (Cache.state.cmpxchgStrong(0, 1, .acquire, .acquire) == null) {
        const raw = std.c.getenv("SUSHI_M5_SAFEHIGHK");
        const parsed = SafeHighKConfig.parse(if (raw) |v| std.mem.span(v) else null);
        Cache.cfg = parsed;
        Cache.state.store(2, .release);
        if (parsed.isEnabled() and !api.core_mod.dryOn()) {
            switch (parsed.mode) {
                .auto => log.info("[mistral5-moe] safehighk active: mode=auto (nano 10,4,3,2 / flash 10,3,2,1)\n", .{}),
                .nano => log.info("[mistral5-moe] safehighk active: mode=nano (10,4,3,2,...)\n", .{}),
                .flash => log.info("[mistral5-moe] safehighk active: mode=flash (10,3,2,1,...)\n", .{}),
                .custom => log.info("[mistral5-moe] safehighk active: mode=custom ({d},{d},{d},{d},...)\n", .{
                    parsed.custom_budgets[0],
                    parsed.custom_budgets[1],
                    parsed.custom_budgets[2],
                    parsed.custom_budgets[3],
                }),
                .off => {},
            }
        }
        return parsed;
    }
    while (Cache.state.load(.acquire) != 2) std.atomic.spinLoopHint();
    return Cache.cfg;
}

/// Pure-CPU reference implementation of SafeHighK asymmetric draft MoE routing,
/// matching `sushi_m5_safehighk` (`metallib.zig`) step-for-step.
pub fn safeHighKCpu(
    cfg: SafeHighKConfig,
    is_flash: bool,
    rows: usize,
    top_k: usize,
    n_exp: usize,
    ids_in: []const u32,
    wts_in: []const f32,
    ids_out: []u32,
    wts_out: []f32,
) void {
    const count = rows * top_k;
    std.debug.assert(ids_in.len == count and wts_in.len == count);
    std.debug.assert(ids_out.len == count and wts_out.len == count);
    if (!cfg.shouldApply(rows, @intCast(top_k), n_exp)) {
        @memcpy(ids_out, ids_in);
        @memcpy(wts_out, wts_in);
        return;
    }

    var tmp_ids: [safehighk_max_rows * max_top_k]u32 = undefined;
    var tmp_wts: [safehighk_max_rows * max_top_k]f32 = undefined;
    @memcpy(tmp_ids[0..count], ids_in);
    @memcpy(tmp_wts[0..count], wts_in);

    const budgets = cfg.effectiveBudgets(is_flash);
    var in_union: [16]u32 = @splat(0);
    var row0_ids: [max_top_k]u32 = @splat(0);
    var row0_use: [max_top_k]u32 = @splat(0);
    for (0..top_k) |k| {
        const e = tmp_ids[k];
        row0_ids[k] = e;
        row0_use[k] = 1;
        if (e < n_exp) in_union[e >> 5] |= @as(u32, 1) << @intCast(e & 31);
    }

    for (1..rows) |m| {
        const base = m * top_k;
        const budget: u32 = budgets[m];
        var row_used: [16]u32 = @splat(0);
        var keep: [max_top_k]bool = @splat(false);
        var w_orig: f32 = 0.0;
        var w_kept: f32 = 0.0;
        var new_added: u32 = 0;
        var any_pruned = false;

        for (0..top_k) |k| {
            const e = tmp_ids[base + k];
            const w = tmp_wts[base + k];
            w_orig += w;
            const valid = e < n_exp;
            const dup = valid and ((row_used[e >> 5] & (@as(u32, 1) << @intCast(e & 31))) != 0);
            const in_u = valid and !dup and ((in_union[e >> 5] & (@as(u32, 1) << @intCast(e & 31))) != 0);
            if (in_u) {
                keep[k] = true;
                w_kept += w;
                row_used[e >> 5] |= @as(u32, 1) << @intCast(e & 31);
            } else if (valid and !dup and new_added < budget) {
                keep[k] = true;
                new_added += 1;
                w_kept += w;
                row_used[e >> 5] |= @as(u32, 1) << @intCast(e & 31);
            } else {
                keep[k] = false;
                any_pruned = true;
            }
        }

        for (0..top_k) |k| {
            if (!keep[k]) continue;
            const e = tmp_ids[base + k];
            if (e < n_exp) in_union[e >> 5] |= @as(u32, 1) << @intCast(e & 31);
            for (0..top_k) |r| {
                if (row0_ids[r] == e) {
                    row0_use[r] += 1;
                    break;
                }
            }
        }

        if (any_pruned) {
            const renorm: f32 = if (w_kept > 0.0) w_orig / w_kept else 0.0;
            for (0..top_k) |k| {
                if (keep[k]) {
                    tmp_wts[base + k] *= renorm;
                } else {
                    var best_r: usize = top_k;
                    var best_use: u32 = std.math.maxInt(u32);
                    for (0..top_k) |r| {
                        const cand = row0_ids[r];
                        if (cand < n_exp and ((row_used[cand >> 5] & (@as(u32, 1) << @intCast(cand & 31))) == 0)) {
                            if (row0_use[r] < best_use) {
                                best_use = row0_use[r];
                                best_r = r;
                            }
                        }
                    }
                    if (best_r < top_k) {
                        const cand = row0_ids[best_r];
                        tmp_ids[base + k] = cand;
                        row_used[cand >> 5] |= @as(u32, 1) << @intCast(cand & 31);
                        row0_use[best_r] += 1;
                    }
                    tmp_wts[base + k] = 0.0;
                }
            }
        }
    }

    @memcpy(ids_out, tmp_ids[0..count]);
    @memcpy(wts_out, tmp_wts[0..count]);
}

/// Applies `sushi_m5_safehighk` on GPU (1 simdgroup, zero host syncs) to `[T, top_k]` routes.
pub fn applySafeHighK(routes: [2]A, n_exp: c_int, sh_cfg: SafeHighKConfig, is_flash: bool) ![2]A {
    const id_dims = api.getShape(routes[0]);
    const wt_dims = api.getShape(routes[1]);
    if (id_dims.len != 2 or !std.mem.eql(c_int, id_dims, wt_dims) or
        api.dtype(routes[0]) != .uint32 or api.dtype(routes[1]) != .float32)
        return error.TensorShape;
    const t = id_dims[0];
    const topk = id_dims[1];
    if (t <= 0 or topk <= 0 or n_exp <= 0 or n_exp > max_experts or topk > @as(c_int, @intCast(max_top_k)) or topk > n_exp)
        return error.TensorShape;
    const packed_b = sh_cfg.packBudgets(is_flash);
    var cfg: api.KernelConfig = .{ .grid = .{ 32, 1, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(&.{ t, topk }, .uint32);
    try cfg.addOutput(&.{ t, topk }, .float32);
    try cfg.addTemplate("NUM_EXPERTS", .{ .int = n_exp });
    try cfg.addTemplate("TOPK", .{ .int = topk });
    try cfg.addTemplate("B_PACK0", .{ .int = packed_b[0] });
    try cfg.addTemplate("B_PACK1", .{ .int = packed_b[1] });
    try cfg.addTemplate("B_PACK2", .{ .int = packed_b[2] });
    try cfg.addTemplate("B_PACK3", .{ .int = packed_b[3] });
    return api.launch2(try mlp.kernel(@import("metallib.zig").safehighk), &.{ routes[0], routes[1] }, &cfg);
}

const lossless = @import("mistral5_lossless_kernels.zig");

const msl = @import("msl.zig").moe;
pub const gate_source = msl.gate_source;
pub const gate_mma_source = msl.gate_mma_source;
pub const router_source = msl.router_source;
pub const gate_router_source = msl.gate_router_source;
pub const expert_source = msl.expert_source;
const up_rows: c_int = msl.up_rows;
const up_groups: c_int = msl.up_groups;
const qmv_rows: c_int = msl.qmv_rows;
const qmv_groups: c_int = msl.qmv_groups;
const qmv_header = msl.qmv_header;
pub const expert_mv_source = msl.expert_mv_source;
pub const expert_mm_source = msl.expert_mm_source;
pub const mma_min_rows: c_int = msl.mma_min_rows;
pub const expert_mma_source = msl.expert_mma_source;
pub const mix_source = msl.mix_source;
pub const specs = msl.specs;

pub const Bank = @import("mistral5_weights.zig").Bank;
pub const Weights = struct {
    gate: A,
    router_biases: A,
    down: A,
    bank: Bank,
    norm: A,
    up: A,
    shared: mlp.Weights,
};
pub const Result = struct { routed: A, shared: A };

pub fn router(logits: A, bias: A, opts: RouteOpts) ![2]A {
    const dims = api.getShape(logits);
    if (dims.len != 2 or dims[0] <= 0 or dims[1] <= 0 or dims[1] > max_experts or api.dtype(logits) != .float32) return error.TensorShape;
    const n_exp = dims[1];
    if (opts.top_k == 0 or opts.top_k > max_top_k or opts.top_k > @as(u32, @intCast(n_exp)) or !(opts.routed_scale > 0) or !std.math.isFinite(opts.routed_scale))
        return error.TensorShape;
    try mlp.check(bias, .float32, &.{n_exp});
    const sh_cfg = safeHighKConfig();
    const use_sh = sh_cfg.shouldApply(@intCast(dims[0]), opts.top_k, @intCast(n_exp));
    const topk: c_int = @intCast(opts.top_k);
    var cfg: api.KernelConfig = .{ .grid = .{ 32, dims[0], 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(&.{ dims[0], topk }, .uint32);
    try cfg.addOutput(&.{ dims[0], topk }, .float32);
    try cfg.addTemplate("NUM_EXPERTS", .{ .int = n_exp });
    try cfg.addTemplate("TOPK", .{ .int = topk });
    try cfg.addTemplate("ROUTED_SCALE", .{ .int = @bitCast(opts.routed_scale) });
    try cfg.addTemplate("BIAS_ON_LOGITS", .{ .boolean = !opts.bias_on_score });
    const rep = rep_stage.enter(.router);
    defer rep.end();
    const raw = try api.launch2(try mlp.kernel(specs[0]), &.{ logits, bias }, &cfg);
    if (!use_sh) return raw;
    defer api.free(raw[0]);
    defer api.free(raw[1]);
    return applySafeHighK(raw, n_exp, sh_cfg, inferIsFlash(opts, 0));
}

fn expertConfig(grid_x: c_int, tiles: c_int, group_x: c_int, pairs: c_int, n: c_int, topk: c_int, clamp_scale: f32, up: bool) !api.KernelConfig {
    var cfg: api.KernelConfig = .{ .grid = .{ grid_x, tiles, 1 }, .group = .{ group_x, 1, 1 } };
    try cfg.addTemplate("TOPK", .{ .int = topk });
    try cfg.addTemplate("CLAMP", .{ .int = @bitCast(clamp_scale) });
    try cfg.addTemplate("UP", .{ .boolean = up });
    try cfg.addOutput(&.{ pairs, n }, .float32);
    return cfg;
}

pub fn project(x: A, w: A, scales: A, ids: A, n_exp: c_int, topk: c_int, clamp_scale: f32, up: bool) !A {
    const t = api.getShape(ids)[0];
    const x_dims = api.getShape(x);
    const w_dims = api.getShape(w);
    if (x_dims.len != 2 or w_dims.len != 3 or w_dims[0] != n_exp) return error.TensorShape;
    const k = x_dims[1];
    const n = w_dims[1];
    if (k <= 0 or n <= 0 or @rem(k, 32) != 0) return error.TensorShape;
    try mlp.check(w, .uint8, &.{ n_exp, n, @divExact(k, 2) });
    try mlp.check(scales, .uint8, &.{ n_exp, n, @divExact(k, 32) });
    const tiles = t * topk;
    var cfg = try expertConfig(@divTrunc(n + 1, 2) * 32, tiles, 32, tiles, n, topk, clamp_scale, up);
    return api.launch1(try mlp.kernel(specs[1]), &.{ x, w, scales, ids }, &cfg);
}

/// Whether `expertPairs` takes the eight-row SIMD kernels for this bank.
pub fn qmvFits(latent_dim: c_int, hidden_dim: c_int, n_exp: c_int) bool {
    return !@import("sushi_device").current().has(.matrix_g17) and n_exp <= max_experts and
        @rem(latent_dim, 256) == 0 and @rem(hidden_dim, 256) == 0;
}

/// `w2(act(w1 x))` per routed pair, FP32 `[T*top_k, latent]` in route order, as two `project` calls give it.
/// `ids` is `[T, top_k]` into the bank's `n_exp` experts; `x` is `[T, latent]` FP32.
pub fn expertPairs(x: A, w1: A, s1: A, w2: A, s2: A, ids: A, n_exp: c_int, topk: c_int, clamp_scale: f32) !A {
    const t = api.getShape(ids)[0];
    const allow_mma = if (topk == 1) t >= mma_min_rows * 10 else t >= mma_min_rows;
    return expertPairsEx(x, w1, s1, w2, s2, ids, n_exp, topk, clamp_scale, allow_mma);
}

pub fn usesMma(allow_mma: bool, t: c_int, latent_dim: c_int, hidden_dim: c_int) bool {
    return allow_mma and t > 0 and @rem(latent_dim, 64) == 0 and @rem(hidden_dim, 64) == 0;
}

/// Like `expertPairs`, with explicit `allow_mma` so streamed single-pair waves (`topk == 1`) gate `expert_mma`
/// on the caller's token count rather than wave pair count.
pub fn expertPairsEx(x: A, w1: A, s1: A, w2: A, s2: A, ids: A, n_exp: c_int, topk: c_int, clamp_scale: f32, allow_mma: bool) !A {
    const latent_dim = api.getShape(x)[1];
    const hidden_dim = api.getShape(w1)[1];
    if (!qmvFits(latent_dim, hidden_dim, n_exp)) {
        const hidden = try project(x, w1, s1, ids, n_exp, topk, clamp_scale, true);
        defer api.free(hidden);
        return project(hidden, w2, s2, ids, n_exp, topk, clamp_scale, false);
    }
    const t = api.getShape(ids)[0];
    try mlp.check(w1, .uint8, &.{ n_exp, hidden_dim, @divExact(latent_dim, 2) });
    try mlp.check(s1, .uint8, &.{ n_exp, hidden_dim, @divExact(latent_dim, 32) });
    try mlp.check(w2, .uint8, &.{ n_exp, latent_dim, @divExact(hidden_dim, 2) });
    try mlp.check(s2, .uint8, &.{ n_exp, latent_dim, @divExact(hidden_dim, 32) });
    const pairs = t * topk;
    if (t == 1) {
        const hidden = try qmv(.mv, x, w1, s1, &.{ids}, pairs, topk, clamp_scale, true);
        defer api.free(hidden);
        return qmv(.mv, hidden, w2, s2, &.{ids}, pairs, topk, clamp_scale, false);
    }
    // One sort serves both projections; each window holds up to 64 pairs of one expert.
    const routes = try mxfp4_nax.sortRoutes(mxfp4_nax.specs[1], ids, n_exp);
    defer for (routes) |a| api.free(a);
    // Below the tiles the up projection's short rows run fastest one pair a threadgroup, unsorted.
    const tiled = usesMma(allow_mma, t, latent_dim, hidden_dim);
    const hidden = try qmv(if (tiled) .mma else .mv, x, w1, s1, if (tiled) &routes else &.{ids}, pairs, topk, clamp_scale, true);
    defer api.free(hidden);
    return qmv(if (tiled) .mma else .mm, hidden, w2, s2, &routes, pairs, topk, clamp_scale, false);
}

const ExpertKind = enum { mv, mm, mma };

/// `route` is the `[T, top_k]` ids for `mv`, else the sorted `slots` and `windows`.
fn qmv(kind: ExpertKind, x: A, w: A, scales: A, route: []const A, pairs: c_int, topk: c_int, clamp_scale: f32, up: bool) !A {
    const n = api.getShape(w)[1];
    const tiles = if (kind == .mv) pairs else api.getShape(route[1])[0];
    // A tile's 64 outputs share its eight SIMD groups.
    const rows: c_int, const groups: c_int = if (kind == .mma) .{ 8, 8 } else if (kind == .mv and up) .{ up_rows, up_groups } else .{ qmv_rows, qmv_groups };
    var cfg = try expertConfig(@divExact(n, rows * groups) * 32 * groups, tiles, 32 * groups, pairs, n, topk, clamp_scale, up);
    return switch (kind) {
        .mv => api.launch1(try mlp.kernel(specs[5]), &.{ x, w, scales, route[0] }, &cfg),
        .mm => api.launch1(try mlp.kernel(specs[6]), &.{ x, w, scales, route[0], route[1] }, &cfg),
        .mma => api.launch1(try mlp.kernel(specs[7]), &.{ x, w, scales, route[0], route[1] }, &cfg),
    };
}

pub fn mixNorm(values: A, weights: A, norm: A, eps: f32, latent_dim: c_int, topk: c_int) !A {
    return mixNormRotated(values, weights, norm, eps, latent_dim, topk, false);
}

pub fn mixNormRotated(values: A, weights: A, norm: A, eps: f32, latent_dim: c_int, topk: c_int, rotate: bool) !A {
    if (rotate and (latent_dim <= 0 or latent_dim > max_latent_dim or @rem(latent_dim, 128) != 0)) return error.TensorShape;
    if (api.getShape(values)[1] != latent_dim) return error.TensorShape;
    const t = api.getShape(weights)[0];
    const epsilon = try api.newData(&eps, &.{1}, .float32);
    defer api.free(epsilon);
    var cfg: api.KernelConfig = .{ .grid = .{ 256, t, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{ t, latent_dim }, .bfloat16);
    try cfg.addTemplate("ROTATE", .{ .boolean = rotate });
    try cfg.addTemplate("D", .{ .int = latent_dim });
    try cfg.addTemplate("TOPK", .{ .int = topk });
    return api.launch1(try mlp.kernel(specs[2]), &.{ values, weights, norm, epsilon }, &cfg);
}

pub fn routedLatent(latent: A, logits: A, bias: A, bank: Bank, norm: A, eps: f32, opts: RouteOpts) !A {
    return routedLatentRotated(latent, logits, bias, bank, norm, eps, opts, false);
}

pub fn routedLatentFromRoutes(latent: A, routes: [2]A, n_exp: c_int, bank: Bank, norm: A, eps: f32, opts: RouteOpts, rotate: bool) !A {
    const l_dims = api.getShape(latent);
    if (l_dims.len != 2 or l_dims[0] <= 0 or l_dims[1] <= 0 or l_dims[1] > max_latent_dim or @rem(l_dims[1], 32) != 0 or api.dtype(latent) != .bfloat16)
        return error.TensorShape;
    if (!(eps > 0) or !(opts.clamp_scale > 0) or !std.math.isFinite(opts.clamp_scale)) return error.TensorShape;
    const t = l_dims[0];
    const latent_dim = l_dims[1];
    try mlp.check(norm, .bfloat16, &.{latent_dim});
    const ids = routes[0];
    const topk: c_int = @intCast(opts.top_k);
    if (bank == .ragged and api.size(bank.ragged.expert_h) != n_exp) return error.TensorShape;
    if (bank == .pair1 and bank.pair1.experts != n_exp) return error.TensorShape;
    const w1_dims = if (bank == .dense) api.getShape(bank.dense.w1) else &[_]c_int{};

    const use_nax = bank == .dense and mxfp4_nax.isAvailable(@intCast(t)) and
        @rem(latent_dim, 64) == 0 and
        w1_dims.len == 3 and w1_dims[1] > 0 and @rem(w1_dims[1], 64) == 0;
    const values = if (bank == .pair1)
        try @import("mistral5_pair1_moe.zig").forwardPair1Moe(latent, ids, routes[1], bank.pair1, topk)
    else if (bank == .ragged)
        try lossless.forwardRaggedPairs(latent, ids, routes[1], bank.ragged, opts.clamp_scale)
    else if (use_nax)
        try mxfp4_nax.forwardRoutedNax(latent, ids, routes[1], bank.dense.w1, bank.dense.w1_scale, bank.dense.w2, bank.dense.w2_scale, opts.clamp_scale)
    else blk: {
        const x = try api.astype(latent, .float32);
        defer api.free(x);
        break :blk try expertPairs(x, bank.dense.w1, bank.dense.w1_scale, bank.dense.w2, bank.dense.w2_scale, ids, n_exp, topk, opts.clamp_scale);
    };
    defer api.free(values);
    return mixNormRotated(values, routes[1], norm, eps, latent_dim, if (use_nax or bank == .pair1) 0 else topk, rotate);
}

pub fn routedLatentRotated(latent: A, logits: A, bias: A, bank: Bank, norm: A, eps: f32, opts: RouteOpts, rotate: bool) !A {
    const l_dims = api.getShape(latent);
    if (l_dims.len != 2 or l_dims[0] <= 0 or l_dims[1] <= 0 or l_dims[1] > max_latent_dim or @rem(l_dims[1], 32) != 0 or api.dtype(latent) != .bfloat16)
        return error.TensorShape;
    if (!(eps > 0) or !(opts.clamp_scale > 0) or !std.math.isFinite(opts.clamp_scale)) return error.TensorShape;
    const t = l_dims[0];
    const log_dims = api.getShape(logits);
    if (log_dims.len != 2 or log_dims[0] != t or log_dims[1] <= 0 or log_dims[1] > max_experts or api.dtype(logits) != .float32) return error.TensorShape;
    const n_exp = log_dims[1];
    try mlp.check(norm, .bfloat16, &.{l_dims[1]});
    const routes = try router(logits, bias, opts);
    defer api.free(routes[0]);
    defer api.free(routes[1]);
    return routedLatentFromRoutes(latent, routes, n_exp, bank, norm, eps, opts, rotate);
}

const gate_mma_min_rows: c_int = 64;
const gate_router_scratch_words: usize = @intCast(api.engine.counter_page_words - api.engine.counter_words);

pub fn gateRouterFits(t: c_int, n_exp: c_int) bool {
    if (t <= 0 or n_exp <= 0 or n_exp > max_experts) return false;
    const ty_count = @divTrunc(t - 1, 8) + 1;
    if (ty_count > api.engine.counter_words) return false;
    return @as(usize, @intCast(t)) * @as(usize, @intCast(n_exp)) <= gate_router_scratch_words;
}

/// Fused bit-exact `gateLogits` + `router` for `t * n_exp <= counter_page_words - counter_words`
/// (Flash E=512: T<=15; Nano E=128: T<=62), eliminating the intermediate `[T, E]` DRAM roundtrip
/// and the separate `sushi_m5_router` dispatch. Cleanly falls back for larger `T`.
pub fn gateLogitsRouter(shortcut: A, gate: A, bias: A, opts: RouteOpts) ![2]A {
    const dims = api.getShape(gate);
    if (dims.len != 2 or dims[0] <= 0 or dims[0] > max_experts or dims[1] <= 0 or @rem(dims[1], 4) != 0 or api.dtype(gate) != .bfloat16)
        return error.TensorShape;
    const n_exp = dims[0];
    if (opts.top_k == 0 or opts.top_k > max_top_k or opts.top_k > @as(u32, @intCast(n_exp)) or !(opts.routed_scale > 0) or !std.math.isFinite(opts.routed_scale))
        return error.TensorShape;
    try mlp.check(bias, .float32, &.{n_exp});
    const t = try mlp.rows(shortcut, dims[1]);
    if (!gateRouterFits(t, n_exp)) {
        const logits = try gateLogits(shortcut, gate);
        defer api.free(logits);
        var r_opts = opts;
        if (r_opts.model_dim == 0) r_opts.model_dim = @intCast(dims[1]);
        return router(logits, bias, r_opts);
    }
    const sh_cfg = safeHighKConfig();
    const use_sh = sh_cfg.shouldApply(@intCast(t), opts.top_k, @intCast(n_exp));
    const topk: c_int = @intCast(opts.top_k);
    const e_per_tg: c_int = if (n_exp >= 256) 2 else 1;
    const group: c_int = @as(c_int, @min(t, 4)) * 32;
    const grid_x = (@divTrunc(n_exp - 1, e_per_tg) + 1) * group;
    const grid_y = @divTrunc(t - 1, 8) + 1;
    var cfg: api.KernelConfig = .{ .grid = .{ grid_x, grid_y, 1 }, .group = .{ group, 1, 1 } };
    try cfg.addOutput(&.{ t, topk }, .uint32);
    try cfg.addOutput(&.{ t, topk }, .float32);
    try cfg.addOutput(&.{api.engine.counter_page_words}, .uint32);
    try cfg.addTemplate("NUM_EXPERTS", .{ .int = n_exp });
    try cfg.addTemplate("TOPK", .{ .int = topk });
    try cfg.addTemplate("ROUTED_SCALE", .{ .int = @bitCast(opts.routed_scale) });
    try cfg.addTemplate("BIAS_ON_LOGITS", .{ .boolean = !opts.bias_on_score });
    try cfg.addTemplate("CTR", .{ .int = api.engine.counter_words });
    try cfg.addTemplate("EXPERTS_PER_TG", .{ .int = e_per_tg });
    var outs: [3]A = undefined;
    try api.launchCounted(try mlp.kernel(specs[8]), &.{ shortcut, gate, bias }, &cfg, &outs);
    api.free(outs[2]);
    if (!use_sh) return .{ outs[0], outs[1] };
    defer api.free(outs[0]);
    defer api.free(outs[1]);
    return applySafeHighK(.{ outs[0], outs[1] }, n_exp, sh_cfg, inferIsFlash(opts, @intCast(dims[1])));
}

fn gateConfig(e: c_int, t: c_int) api.KernelConfig {
    const cols: c_int = if (t >= gate_mma_min_rows) 64 else 1;
    const rows: c_int = if (t >= gate_mma_min_rows) 64 else 8;
    const group: c_int = if (t >= gate_mma_min_rows) 256 else @as(c_int, @min(t, 4)) * 32;
    return .{ .grid = .{ (@divTrunc(e - 1, cols) + 1) * group, @divTrunc(t - 1, rows) + 1, 1 }, .group = .{ group, 1, 1 } };
}

pub fn gateNaxOn() bool {
    if (!router_pf_nax.enabled()) return false;
    const v = std.c.getenv("SUSHI_M5_GATE_NAX") orelse return true;
    const s = std.mem.span(v);
    return !std.mem.eql(u8, s, "0") and !std.ascii.eqlIgnoreCase(s, "false") and !std.ascii.eqlIgnoreCase(s, "off");
}

pub fn gateLogitsNaxFits(shortcut: A, gate: A) bool {
    const g_dims = api.getShape(gate);
    if (g_dims.len != 2 or g_dims[0] <= 0 or g_dims[0] > max_experts) return false;
    return api.dtype(shortcut) == .bfloat16 and router_pf_nax.fitsRowMajor(shortcut, gate, 1);
}

pub fn gateLogitsNax(shortcut: A, gate: A) !A {
    const dims = api.getShape(gate);
    if (dims.len != 2 or dims[0] <= 0 or dims[0] > max_experts) return error.TensorShape;
    return router_pf_nax.matmulRowMajorDirect(api.stream(), shortcut, gate);
}

pub fn gateLogits(shortcut: A, gate: A) !A {
    const dims = api.getShape(gate);
    if (dims.len != 2 or dims[0] <= 0 or dims[0] > max_experts or dims[1] <= 0 or @rem(dims[1], 4) != 0 or api.dtype(gate) != .bfloat16) return error.TensorShape;
    const t = try mlp.rows(shortcut, dims[1]);
    const rep = rep_stage.enter(.router);
    defer rep.end();
    if (t >= gate_mma_min_rows and gateNaxOn() and gateLogitsNaxFits(shortcut, gate)) {
        return gateLogitsNax(shortcut, gate);
    }
    var cfg = gateConfig(dims[0], t);
    try cfg.addOutput(&.{ t, dims[0] }, .float32);
    const kernel = if (t < gate_mma_min_rows) try mlp.kernel(specs[3]) else try mlp.kernel(specs[4]);
    return api.launch1(kernel, &.{ shortcut, gate }, &cfg);
}

pub fn forward(shortcut: A, ffn: A, w: Weights, eps: f32, opts: RouteOpts) !Result {
    const s_dims = api.getShape(shortcut);
    if (s_dims.len != 2 or s_dims[0] <= 0 or s_dims[1] <= 0 or api.dtype(shortcut) != .bfloat16) return error.TensorShape;
    try mlp.check(ffn, .bfloat16, s_dims);
    const routes = try gateLogitsRouter(shortcut, w.gate, w.router_biases, opts);
    defer api.free(routes[0]);
    defer api.free(routes[1]);
    const latent = try mlp.linear(shortcut, w.down);
    defer api.free(latent);
    const y = try routedLatentFromRoutes(latent, routes, api.getShape(w.gate)[0], w.bank, w.norm, eps, opts, false);
    defer api.free(y);
    const routed = try mlp.linear(y, w.up);
    errdefer api.free(routed);
    return .{ .routed = routed, .shared = try mlp.forward(ffn, w.shared) };
}

pub const Routes = struct { ids: [10]u32, weights: [10]f32 };
pub fn routeRef(logits: *const [512]f32, bias: *const [512]f32) Routes {
    return routeRefOpts(logits, bias, .{});
}

pub fn routeRefOpts(logits: *const [512]f32, bias: *const [512]f32, opts: RouteOpts) Routes {
    var scores: [512]f32 = undefined;
    var keys: [512]f32 = undefined;
    for (logits, bias, 0..) |x, b, i| {
        scores[i] = 1 / (1 + @exp(-x));
        const key = (if (opts.bias_on_score) scores[i] else x) + b;
        keys[i] = if (std.math.isNan(key)) std.math.inf(f32) else key;
    }
    var used: [512]bool = @splat(false);
    var r: Routes = undefined;
    var sum: f32 = 0;
    for (&r.ids, &r.weights) |*id, *w| {
        var best: usize = 512;
        for (0..512) |i| if (!used[i] and (best == 512 or keys[i] > keys[best])) {
            best = i;
        };
        id.* = @intCast(best);
        used[best] = true;
        w.* = scores[best];
        sum += w.*;
    }
    for (&r.weights) |*v| v.* = if (sum > 0) v.* / sum * opts.routed_scale else 0;
    return r;
}

pub fn dotRef(x: []const f32, w: []const u8, scales: []const u8) f32 {
    const lut = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    std.debug.assert(x.len == w.len * 2 and x.len == scales.len * 32);
    var acc: f32 = 0;
    for (x, 0..) |v, i| {
        const nibble = w[i / 2] >> @as(u3, @intCast((i % 2) * 4));
        const code = scales[i / 32];
        const scale: f32 = if (code == 0) 0x1p-127 else @bitCast(@as(u32, code) << 23);
        acc += mlp.bf(v) * lut[nibble & 7] * (if (nibble & 8 != 0) -scale else scale);
    }
    return acc;
}

pub const RefBank = struct { w1: []const u8, s1: []const u8, w2: []const u8, s2: []const u8 };
fn rowRef(x: []const f32, w: []const u8, s: []const u8, row: usize) f32 {
    const bytes = x.len / 2;
    const blocks = x.len / 32;
    return dotRef(x, w[row * bytes ..][0..bytes], s[row * blocks ..][0..blocks]);
}

/// One token, with caller-provided scratch so small synthetic banks can be tested.
pub fn routedRef(x: []const f32, bank: RefBank, r: Routes, norm: []const f32, eps: f32, hidden: []f32, out: []f32) void {
    @memset(out, 0);
    for (r.ids, r.weights) |id, weight| {
        for (hidden, 0..) |*h, j| h.* = mlp.activationRef(rowRef(x, bank.w1, bank.s1, id * hidden.len + j), true);
        for (out, 0..) |*y, j| y.* += weight * rowRef(hidden, bank.w2, bank.s2, id * out.len + j);
    }
    var ss: f32 = 0;
    for (out) |*y| {
        y.* = mlp.bf(y.*);
        ss += y.* * y.*;
    }
    const inv = 1 / @sqrt(ss / @as(f32, @floatFromInt(out.len)) + eps);
    for (out, norm) |*y, g| y.* = mlp.bf(mlp.bf(y.* * inv) * mlp.bf(g));
}

pub const RefWeights = struct {
    expert_width: usize = 4096,
    route_opts: RouteOpts = .{},
    gate: []const f32,
    bias: *const [512]f32,
    down: []const f32,
    up: []const f32,
    norm: []const f32,
    bank: RefBank,
    shared_w1: []const f32,
    shared_w2: []const f32,
};

/// Single-token reference for the shortcut, with independent shared input.
pub fn forwardRef(shortcut: []const f32, ffn: []const f32, w: RefWeights, eps: f32, routed: []f32, shared: []f32) void {
    var logits: [512]f32 = @splat(0);
    for (&logits, 0..) |*logit, e| {
        const row = w.gate[e * shortcut.len ..][0..shortcut.len];
        for (shortcut, row) |x, g| logit.* += mlp.bf(x) * g;
    }
    var latent: [max_latent_dim]f32 = undefined;
    var mixed: [max_latent_dim]f32 = undefined;
    var hidden: [8192]f32 = undefined;
    const d = w.norm.len;
    const n = w.expert_width;
    mlp.linearRef(shortcut, w.down, latent[0..d]);
    routedRef(latent[0..d], w.bank, routeRefOpts(&logits, w.bias, w.route_opts), w.norm, eps, hidden[0..n], mixed[0..d]);
    mlp.linearRef(mixed[0..d], w.up, routed);
    mlp.denseRef(ffn, w.shared_w1, w.shared_w2, hidden[0..@divExact(w.shared_w1.len, ffn.len)], shared);
}

test "mistral5 score bias and logit bias select cleanly while weighting by raw sigmoid" {
    var logits: [512]f32 = @splat(0);
    var bias: [512]f32 = @splat(0);
    logits[511] = -@log(@as(f32, 3));
    bias[511] = 0.3;
    const r = routeRef(&logits, &bias);
    try std.testing.expectEqual(511, r.ids[0]);
    try std.testing.expectEqual(8, r.ids[9]);
    try std.testing.expectApproxEqAbs(@as(f32, 3.16 / 19.0), r.weights[0], 1e-6);

    // Flash logit-space routing: logits[511] = -ln(3) ≈ -1.0986, so +0.3 bias does NOT beat 0.0,
    // while +1.5 bias DOES beat 0.0; weight still uses raw sigmoid(logits[511]) = 0.25!
    const r_logit_miss = routeRefOpts(&logits, &bias, .{ .bias_on_score = false });
    try std.testing.expectEqual(0, r_logit_miss.ids[0]);
    try std.testing.expectEqual(9, r_logit_miss.ids[9]);
    bias[511] = 1.5;
    const r_logit_hit = routeRefOpts(&logits, &bias, .{ .bias_on_score = false });
    try std.testing.expectEqual(511, r_logit_hit.ids[0]);
    try std.testing.expectEqual(8, r_logit_hit.ids[9]);
    try std.testing.expectApproxEqAbs(@as(f32, 3.16 / 19.0), r_logit_hit.weights[0], 1e-6);
}
test "mistral5 routed BF16 barrier and MXFP4 pair order across blocks" {
    try std.testing.expectEqual(@as(f32, 1), mlp.activationRef(1, true));
    var w: [32]u8 = @splat(0);
    w[0] = 0xf1;
    w[16] = 0x42;
    var x: [64]f32 = @splat(1);
    x[0] = 2;
    try std.testing.expectEqual(@as(f32, 1), dotRef(&x, &w, &.{ 127, 128 }));
}
test "mistral5 two matrix routing normalizes after weighted sum" {
    const x: [32]f32 = @splat(1);
    const w1: [32 * 16]u8 = @splat(0x11);
    var w2: [32 * 16]u8 = @splat(0);
    w2[0] = 0x02;
    const scales: [32]u8 = @splat(127);
    const bank = RefBank{ .w1 = &w1, .s1 = &scales, .w2 = &w2, .s2 = &scales };
    var tmp: [32]f32 = undefined;
    var out: [32]f32 = undefined;
    const routes = Routes{ .ids = @splat(0), .weights = @splat(0.316) };
    routedRef(&x, bank, routes, &x, 1e-5, &tmp, &out);
    try std.testing.expectEqual(@as(f32, 5.65625), out[0]);
    try std.testing.expectEqual(@as(f32, 0), out[1]);
}

test "mistral5 router excludes already picked lanes even with negative infinite keys" {
    const logits: [512]f32 = @splat(0);
    const biases: [512]f32 = @splat(-std.math.inf(f32));
    const r = routeRef(&logits, &biases);
    try std.testing.expectEqual(9, r.ids[9]);
}

test "mistral5 shortcut and shared paths consume distinct inputs" {
    const down: [32]f32 = @splat(1);
    const up: [32]f32 = @splat(1);
    const gate: [512]f32 = @splat(0);
    const w1: [10 * 32 * 16]u8 = @splat(0x11);
    var w2: [10 * 32 * 16]u8 = @splat(0);
    for (0..10) |i| w2[i * 32 * 16] = 0x02;
    const scales: [10 * 32]u8 = @splat(127);
    var routed: [1]f32 = undefined;
    var shared: [1]f32 = undefined;
    forwardRef(&.{1}, &.{-1}, .{
        .expert_width = 32,
        .down = &down,
        .up = &up,
        .gate = &gate,
        .bias = &gate,
        .norm = &down,
        .bank = .{ .w1 = &w1, .s1 = &scales, .w2 = &w2, .s2 = &scales },
        .shared_w1 = &.{-1},
        .shared_w2 = &.{2},
    }, 1e-5, &routed, &shared);
    try std.testing.expectEqual(@as(f32, 5.65625), routed[0]);
    try std.testing.expectEqual(@as(f32, 1.9921875), shared[0]);
}

test "mistral5 router emits finite zero weights when all 512 logits underflow sigmoid" {
    const logits: [512]f32 = @splat(-100.0);
    const bias: [512]f32 = @splat(0);
    const want = routeRefOpts(&logits, &bias, .{});
    for (want.ids, want.weights, 0..) |id, weight, rank| {
        try std.testing.expectEqual(@as(u32, @intCast(rank)), id);
        try std.testing.expectEqual(@as(f32, 0), weight);
    }

    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const x = try api.newData(&logits, &.{ 1, 512 }, .float32);
    defer api.free(x);
    const b = try api.newData(&bias, &.{512}, .float32);
    defer api.free(b);
    const direct = try router(x, b, .{});
    defer for (direct) |a| api.free(a);

    // Eight BF16 products of 1 and -12.5 give exactly -100 per expert.
    const shortcut: [8]u16 = @splat(0x3f80);
    const gate: [512 * 8]u16 = @splat(0xc148);
    const s = try api.newData(&shortcut, &.{ 1, 8 }, .bfloat16);
    defer api.free(s);
    const g = try api.newData(&gate, &.{ 512, 8 }, .bfloat16);
    defer api.free(g);
    try std.testing.expect(gateRouterFits(1, 512));
    const fused = try gateLogitsRouter(s, g, b, .{});
    defer for (fused) |a| api.free(a);
    for ([_][2]A{ direct, fused }) |got| {
        try std.testing.expectEqualSlices(u32, &want.ids, try api.data(u32, got[0]));
        try std.testing.expectEqualSlices(f32, &want.weights, try api.data(f32, got[1]));
    }
}

test "mistral5 SIMD router ties across lanes and repeated winners in one lane" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const logits: [512]f32 = @splat(0);
    var bias: [512]f32 = @splat(-std.math.inf(f32));
    for ([_]usize{ 511, 479, 63, 31, 32, 128 }) |i| bias[i] = 1;
    const x = try api.newData(&logits, &.{ 1, 512 }, .float32);
    defer api.free(x);
    const b = try api.newData(&bias, &.{512}, .float32);
    defer api.free(b);
    const got = try router(x, b, .{});
    defer for (got) |a| api.free(a);
    const want = routeRef(&logits, &bias);
    try std.testing.expectEqualSlices(u32, &want.ids, try api.data(u32, got[0]));
    for (want.weights, try api.data(f32, got[1])) |v, actual| try std.testing.expectApproxEqAbs(v, actual, 1e-7);
}

test "mistral5 SIMD MXFP4 verify preserves nibble order block scales and tail" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const k = 288;
    var x: [3 * k]f32 = undefined;
    var w: [2 * 3 * k / 2]u8 = undefined;
    var s: [2 * 3 * k / 32]u8 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) - 6;
    for (&w, 0..) |*v, i| v.* = @truncate(i * 73 + 19);
    for (&s, 0..) |*v, i| v.* = @intCast(124 + i % 7);
    const ids = [_]u32{ 1, 0, 1 };
    const a = try api.newData(&x, &.{ 3, k }, .float32);
    defer api.free(a);
    const b = try api.newData(&w, &.{ 2, 3, k / 2 }, .uint8);
    defer api.free(b);
    const scales = try api.newData(&s, &.{ 2, 3, k / 32 }, .uint8);
    defer api.free(scales);
    const routes = try api.newData(&ids, &.{ 3, 1 }, .uint32);
    defer api.free(routes);
    const y = try project(a, b, scales, routes, 2, 1, 16, false);
    defer api.free(y);
    for (try api.data(f32, y), 0..) |v, i| {
        const t = i / 3;
        try std.testing.expectEqual(rowRef(x[t * k ..][0..k], &w, &s, ids[t] * 3 + i % 3), v);
    }
}

fn expectExpertPairsMatchRef(seed: u64, x: []const f32, ids: []const u32, t_n: usize, k: usize, check_singleton: bool) !void {
    const l = 256;
    const h = 512;
    const e_n = 6;
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    var w1: [e_n * h * l / 2]u8 = undefined;
    var w2: [e_n * l * h / 2]u8 = undefined;
    var s1: [e_n * h * l / 32]u8 = undefined;
    var s2: [e_n * l * h / 32]u8 = undefined;
    r.bytes(&w1);
    r.bytes(&w2);
    for (&s1) |*v| v.* = 120 + r.uintLessThan(u8, 4);
    for (&s2) |*v| v.* = 120 + r.uintLessThan(u8, 4);
    const b1 = try api.newData(&w1, &.{ e_n, h, l / 2 }, .uint8);
    defer api.free(b1);
    const c1 = try api.newData(&s1, &.{ e_n, h, l / 32 }, .uint8);
    defer api.free(c1);
    const b2 = try api.newData(&w2, &.{ e_n, l, h / 2 }, .uint8);
    defer api.free(b2);
    const c2 = try api.newData(&s2, &.{ e_n, l, h / 32 }, .uint8);
    defer api.free(c2);
    const xa = try api.newData(x.ptr, &.{ @intCast(t_n), l }, .float32);
    defer api.free(xa);
    const route = try api.newData(ids.ptr, &.{ @intCast(t_n), @intCast(k) }, .uint32);
    defer api.free(route);
    const all = try expertPairs(xa, b1, c1, b2, c2, route, e_n, @intCast(k), 16);
    defer api.free(all);
    const got = try api.data(f32, all);
    const refs = try std.testing.allocator.alloc(f32, t_n * k * l);
    defer std.testing.allocator.free(refs);
    var hidden: [h]f32 = undefined;
    var peak: f32 = 0;
    for (0..t_n * k) |p| {
        const row = x[p / k * l ..][0..l];
        for (&hidden, 0..) |*v, j| v.* = mlp.activationRef(rowRef(row, &w1, &s1, ids[p] * h + j), true);
        for (refs[p * l ..][0..l], 0..) |*v, j| {
            v.* = rowRef(&hidden, &w2, &s2, ids[p] * l + j);
            peak = @max(peak, @abs(v.*));
        }
    }
    for (refs, got) |want, actual| try std.testing.expect(@abs(want - actual) <= 2e-3 * peak);
    if (!check_singleton) return;
    for (0..t_n) |t| {
        const xt = try api.newData(x[t * l ..].ptr, &.{ 1, l }, .float32);
        defer api.free(xt);
        const it = try api.newData(ids[t * k ..].ptr, &.{ 1, @intCast(k) }, .uint32);
        defer api.free(it);
        const one = try expertPairs(xt, b1, c1, b2, c2, it, e_n, @intCast(k), 16);
        defer api.free(one);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(got[t * k * l ..][0 .. k * l]), std.mem.sliceAsBytes(try api.data(f32, one)));
    }
}

test "mistral5 expert pairs give each pair the same bits alone and in a sorted batch" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    var rng = std.Random.DefaultPrng.init(91);
    var x: [5 * 256]f32 = undefined;
    for (&x) |*v| v.* = @as(f32, @floatFromInt(rng.random().int(i8))) / 64;
    // Expert 2 in every token runs a sorted window of five pairs (one run of 4, one of 1).
    const ids = [5 * 3]u32{ 0, 2, 5, 2, 1, 0, 2, 3, 4, 5, 2, 1, 2, 0, 3 };
    try expectExpertPairsMatchRef(92, &x, &ids, 5, 3, true);
}

test "mistral5 prefill expert tiles match the reference pairs across split windows" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    if (!qmvFits(256, 512, 6)) return;
    const t_n: usize = @intCast(mma_min_rows);
    const a = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(17);
    const r = rng.random();
    const x = try a.alloc(f32, t_n * 256);
    defer a.free(x);
    for (x) |*v| v.* = @as(f32, @floatFromInt(r.int(i8))) / 64;
    // About 170 pairs an expert: every expert spans several 64-pair windows, the last one partial.
    const ids = try a.alloc(u32, t_n * 2);
    defer a.free(ids);
    for (0..t_n) |t| {
        ids[t * 2] = r.uintLessThan(u32, 6);
        ids[t * 2 + 1] = (ids[t * 2] + 1 + r.uintLessThan(u32, 5)) % 6;
    }
    try expectExpertPairsMatchRef(18, x, ids, t_n, 2, false);
}

test "mistral5 gate tiles cover partial expert and token groups" {
    for (1..9) |t| try std.testing.expectEqual(1, gateConfig(512, @intCast(t)).grid[1]);
    const decode = gateConfig(511, 63);
    try std.testing.expectEqual(128, decode.group[0]);
    try std.testing.expectEqual(511 * 128, decode.grid[0]);
    try std.testing.expectEqual(8, decode.grid[1]);
    try std.testing.expectEqual(256, gateConfig(33, 64).grid[0]);
    const prefill = gateConfig(33, 65);
    try std.testing.expectEqual(256, prefill.group[0]);
    try std.testing.expectEqual(256, prefill.grid[0]);
    try std.testing.expectEqual(2, prefill.grid[1]);
}

test "mistral5 gate logits preserve lane accumulation across full and singleton tiles" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    // Lane zero sees 2^26, 1, -2^26, 1. Sequential accumulation gives 1,
    // alternating accumulators give 2, and four pairwise-reduced groups give 0.
    for ([_]usize{ 256, 128 }) |stride| {
        const k = 3 * stride + stride / 32;
        var weights: [776]u16 = @splat(0);
        for ([_]u16{ 0x4c80, 0x3f80, 0xcc80, 0x3f80 }, 0..) |v, i|
            weights[i * stride] = v;
        const rows: [9 * 776]u16 = @splat(0x3f80);
        const w = try api.newData(&weights, &.{ 1, @intCast(k) }, .bfloat16);
        defer api.free(w);
        for ([_]usize{ 5, 9 }) |t_n| {
            const x = try api.newData(rows[0 .. t_n * k].ptr, &.{ @intCast(t_n), @intCast(k) }, .bfloat16);
            defer api.free(x);
            const y = try gateLogits(x, w);
            defer api.free(y);
            var want: [9]f32 = @splat(1);
            if (stride == 256 and t_n == 9) want[8] = 2;
            try std.testing.expectEqualSlices(f32, want[0..t_n], (try api.data(f32, y))[0..t_n]);
        }
    }
}

test "mistral5 gate logits handle unaligned views and partial second rows" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    for ([_]usize{ 256, 128 }) |stride| {
        const k = 3 * stride + stride / 32;
        var w_buf: [776 + 4]u16 = @splat(0);
        var x_buf: [9 * 776 + 4]u16 = @splat(0);
        for (0..k) |j| {
            const v: f32 = if (j % stride == 0) 1.0 else 0.0;
            w_buf[j + 1] = @truncate(@as(u32, @bitCast(v)) >> 16);
        }
        for (0..9) |r| {
            const rv: f32 = @floatFromInt(r + 1);
            const bits: u16 = @truncate(@as(u32, @bitCast(rv)) >> 16);
            for (0..k) |j| x_buf[1 + r * k + j] = bits;
        }
        const w_flat = try api.newData(&w_buf, &.{@intCast(w_buf.len)}, .bfloat16);
        defer api.free(w_flat);
        const x_flat = try api.newData(&x_buf, &.{@intCast(x_buf.len)}, .bfloat16);
        defer api.free(x_flat);
        for ([_]c_int{ 0, 1 }) |off| {
            const w_view = try api.slice(w_flat, &.{off}, &.{off + @as(c_int, @intCast(k))}, &.{1});
            defer api.free(w_view);
            const w = try api.reshape(w_view, &.{ 1, @intCast(k) });
            defer api.free(w);
            for ([_]usize{ 1, 5, 9 }) |t_n| {
                const len: c_int = @intCast(t_n * k);
                const x_view = try api.slice(x_flat, &.{off}, &.{off + len}, &.{1});
                defer api.free(x_view);
                const x = try api.reshape(x_view, &.{ @intCast(t_n), @intCast(k) });
                defer api.free(x);
                const y = try gateLogits(x, w);
                defer api.free(y);
                const got = (try api.data(f32, y))[0..t_n];
                for (0..t_n) |r| {
                    var ref: f32 = 0;
                    for (0..k) |j| {
                        const xv = @as(f32, @bitCast(@as(u32, x_buf[@intCast(off + @as(c_int, @intCast(r * k + j)))]) << 16));
                        const wv = @as(f32, @bitCast(@as(u32, w_buf[@intCast(off + @as(c_int, @intCast(j)))]) << 16));
                        ref += xv * wv;
                    }
                    try std.testing.expectEqual(ref, got[r]);
                }
            }
        }
    }
}

test "mistral5 gate logits match FP32 and ordered Flash top ten" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const k = 5632;
    const data = try std.testing.allocator.alloc(u16, (512 + 128) * k);
    defer std.testing.allocator.free(data);
    var rng = std.Random.DefaultPrng.init(54);
    for (data) |*v| {
        const x: f32 = @as(f32, @floatFromInt(rng.random().int(i8))) / 1024;
        v.* = @truncate(@as(u32, @bitCast(x)) >> 16);
    }
    const w = try api.newData(data.ptr, &.{ 512, k }, .bfloat16);
    defer api.free(w);
    const bias: [512]f32 = @splat(0);
    for ([_]usize{ 1, 3, 16, 128 }) |t| {
        const rows = data[512 * k ..][0 .. t * k];
        const x = try api.newData(rows.ptr, &.{ @intCast(t), k }, .bfloat16);
        defer api.free(x);
        const y = try gateLogits(x, w);
        defer api.free(y);
        const got = try api.data(f32, y);
        for (0..t) |r| {
            var ref: [512]f32 = undefined;
            for (&ref, 0..) |*v, e| {
                var sum: f32 = 0;
                for (rows[r * k ..][0..k], data[e * k ..][0..k]) |a, b|
                    sum += @as(f32, @bitCast(@as(u32, a) << 16)) * @as(f32, @bitCast(@as(u32, b) << 16));
                v.* = sum;
                try std.testing.expect(@abs(sum - got[r * 512 + e]) < 1e-4);
            }
            const want = routeRefOpts(&ref, &bias, .{ .bias_on_score = false });
            const actual = routeRefOpts(got[r * 512 ..][0..512], &bias, .{ .bias_on_score = false });
            try std.testing.expectEqualSlices(u32, &want.ids, &actual.ids);
        }
    }
}

test "mistral5 Flash mix norm includes the partial second vector pass in RMS" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const d = 1536;
    var rows: [2 * d]f32 = @splat(1);
    @memset(rows[d + 1024 ..], 5);
    const values = try api.newData(&rows, &.{ 2, d }, .float32);
    defer api.free(values);
    const weights = try api.newData(&[_]f32{ 0.75, 0.25 }, &.{ 1, 2 }, .float32);
    defer api.free(weights);
    const norm = try api.newData(&@as([d]u16, @splat(0x3f80)), &.{d}, .bfloat16);
    defer api.free(norm);
    // Mixed values are 1 and 2. Mean square 2 plus epsilon 2 gives inverse RMS 0.5.
    const out = try mixNorm(values, weights, norm, 2, d, 2);
    defer api.free(out);
    for (try api.data(u16, out), 0..) |bits, i|
        try std.testing.expectEqual(@as(u16, if (i < 1024) 0x3f00 else 0x3f80), bits);
}

test "mistral5 mix H128 matches standalone Fast8 on Nano and Flash" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    inline for (.{ 3, 7 }) |t| {
        inline for (.{ 768, 1536 }) |d| {
            var data: [t * 10 * d]f32 = undefined;
            for (&data, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i * 37 % 521)) - 260) / 31;
            const f = try api.newData(&data, &.{ t * 10, d }, .float32);
            defer api.free(f);
            const weights = try api.newData(&@as([t * 10]f32, @splat(0.1)), &.{ t, 10 }, .float32);
            defer api.free(weights);
            const norm = try api.newData(&@as([d]u16, @splat(0x3fa0)), &.{d}, .bfloat16);
            defer api.free(norm);
            for ([_]c_int{ 0, 10 }) |k| {
                const mix_values = if (k == 0) try api.newData(data[0 .. t * d], &.{ t, d }, .float32) else f;
                defer if (k == 0) api.free(mix_values);
                const plain = try mixNorm(mix_values, weights, norm, 1e-5, d, k);
                defer api.free(plain);
                const fused = try mixNormRotated(mix_values, weights, norm, 1e-5, d, k, true);
                defer api.free(fused);
                try mlp.expectRotation(plain, fused);
            }
        }
    }
}

pub fn testFlashNonNaxMoeShapes() !void {
    const dev = @import("sushi_device");
    {
        const no_nax = dev.forceMatrix(false);
        defer no_nax.end();
        try std.testing.expect(qmvFits(1536, 7168, 512));
        try std.testing.expect(qmvFits(768, 4096, 512));
        try std.testing.expect(!qmvFits(1536, 7168, 513));
    }
    {
        const nax = dev.forceMatrix(true);
        defer nax.end();
        try std.testing.expect(!qmvFits(1536, 7168, 512));
    }
    try std.testing.expectEqual(@as(c_int, 512 * 32), gateConfig(512, 1).grid[0]);
    try std.testing.expectEqual(@as(c_int, 1), gateConfig(512, 8).grid[1]);
    try std.testing.expectEqual(@as(c_int, 8 * 256), gateConfig(512, 64).grid[0]);
    try std.testing.expectEqual(@as(c_int, 1), gateConfig(512, 64).grid[1]);
}

test "mistral5 Flash non-NAX qmvFits and gateConfig accept 5632/1536/7168/512" {
    try testFlashNonNaxMoeShapes();
}

test "mistral5 MoE usesMma honors allow_mma for small streamed waves and m5q_scale guards E8M0 NaN" {
    try std.testing.expect(usesMma(true, 2, 1536, 7168));
    try std.testing.expect(usesMma(true, mma_min_rows, 768, 4096));
    try std.testing.expect(!usesMma(false, 2, 1536, 7168));
    try std.testing.expect(!usesMma(true, 0, 1536, 7168));
    try std.testing.expect(!usesMma(true, 2, 1500, 7168));
    try std.testing.expect(!usesMma(true, 2, 1536, 7100));
    try std.testing.expect(std.mem.indexOf(u8, qmv_header, "(e==255u)?NAN:") != null);
}

test "mistral5 gateRouterFits matches counter scratch capacity for Nano and Flash" {
    try std.testing.expect(gateRouterFits(1, 512));
    try std.testing.expect(gateRouterFits(8, 512));
    try std.testing.expect(gateRouterFits(15, 512));
    try std.testing.expect(!gateRouterFits(16, 512));
    try std.testing.expect(gateRouterFits(1, 128));
    try std.testing.expect(gateRouterFits(8, 128));
    try std.testing.expect(gateRouterFits(62, 128));
    try std.testing.expect(!gateRouterFits(63, 128));
    try std.testing.expect(!gateRouterFits(0, 128));
    try std.testing.expect(!gateRouterFits(1, 513));
}

test "mistral5 fused gate_logits_router matches unfused bit-for-bit across M=1,4,8,9 and E=128,512" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const a = std.testing.allocator;
    const cases = [_]struct { e: c_int, k: c_int, top_k: u32, bias_on_score: bool, scale: f32 }{
        .{ .e = 128, .k = 512, .top_k = 6, .bias_on_score = true, .scale = 2.5 },
        .{ .e = 512, .k = 512, .top_k = 10, .bias_on_score = false, .scale = 3.16 },
        .{ .e = 512, .k = 516, .top_k = 10, .bias_on_score = false, .scale = 3.16 },
    };
    var rng = std.Random.DefaultPrng.init(0x5eed_2026);
    const r = rng.random();

    for (cases) |c| {
        const eu: usize = @intCast(c.e);
        const ku: usize = @intCast(c.k);
        const max_m: usize = 9;
        const w_buf = try a.alloc(u16, eu * ku);
        defer a.free(w_buf);
        const x_buf = try a.alloc(u16, max_m * ku);
        defer a.free(x_buf);
        const b_buf = try a.alloc(f32, eu);
        defer a.free(b_buf);
        for (w_buf) |*v| {
            const f: f32 = @as(f32, @floatFromInt(r.int(i8))) / 128.0;
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        for (x_buf) |*v| {
            const f: f32 = @as(f32, @floatFromInt(r.int(i8))) / 128.0;
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        for (b_buf) |*v| v.* = @as(f32, @floatFromInt(r.int(i8))) / 256.0;
        const w = try api.newData(w_buf.ptr, &.{ c.e, c.k }, .bfloat16);
        defer api.free(w);
        const b = try api.newData(b_buf.ptr, &.{c.e}, .float32);
        defer api.free(b);
        const opts: RouteOpts = .{
            .bias_on_score = c.bias_on_score,
            .routed_scale = c.scale,
            .top_k = c.top_k,
        };
        for ([_]c_int{ 1, 4, 8, 9 }) |m| {
            const mu: usize = @intCast(m);
            const x = try api.newData(x_buf[0 .. mu * ku].ptr, &.{ m, c.k }, .bfloat16);
            defer api.free(x);
            const logits = try gateLogits(x, w);
            defer api.free(logits);
            const ref = try router(logits, b, opts);
            defer for (ref) |t| api.free(t);
            const got = try gateLogitsRouter(x, w, b, opts);
            defer for (got) |t| api.free(t);
            try std.testing.expectEqualSlices(u32, try api.data(u32, ref[0]), try api.data(u32, got[0]));
            try std.testing.expectEqualSlices(
                u8,
                std.mem.sliceAsBytes(try api.data(f32, ref[1])),
                std.mem.sliceAsBytes(try api.data(f32, got[1])),
            );
        }
    }
}

test "mistral5 gateLogitsNaxFits enforces NAX hardware, shape, and fallback rules" {
    const dev = @import("sushi_device");
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const x_ok = try api.zeros(&.{ 64, 128 }, .bfloat16);
    defer api.free(x_ok);
    const w_ok = try api.zeros(&.{ 128, 128 }, .bfloat16);
    defer api.free(w_ok);
    const x_k4 = try api.zeros(&.{ 64, 124 }, .bfloat16);
    defer api.free(x_k4);
    const w_k4 = try api.zeros(&.{ 128, 124 }, .bfloat16);
    defer api.free(w_k4);
    const x_f32 = try api.zeros(&.{ 64, 128 }, .float32);
    defer api.free(x_f32);
    const w_over = try api.zeros(&.{ 513, 128 }, .bfloat16);
    defer api.free(w_over);

    {
        const no_nax = dev.forceMatrix(false);
        defer no_nax.end();
        try std.testing.expect(!gateLogitsNaxFits(x_ok, w_ok));
        try @import("../test_expect.zig").expectError(error.TensorUnsupported, gateLogitsNax(x_ok, w_ok));
    }
    {
        const nax = dev.forceMatrix(true);
        defer nax.end();
        try std.testing.expect(gateLogitsNaxFits(x_ok, w_ok));
        try std.testing.expect(!gateLogitsNaxFits(x_k4, w_k4));
        try std.testing.expect(!gateLogitsNaxFits(x_f32, w_ok));
        try std.testing.expect(!gateLogitsNaxFits(x_ok, w_over));
    }
}

test "mistral5 gateLogitsNax matches FP32 reference across E=128/512, T=1..2048, K-tails, unaligned views, and >FP16 values" {
    try api.requireGpu();
    if (!@import("sushi_device").current().has(.matrix_g17)) return error.SkipZigTest;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const a = std.testing.allocator;
    const t_cases = [_]usize{ 256, 128, 1, 16, 63, 64, 65, 2048 };
    const shapes = [_]struct { e: usize, k: usize, check_large: bool }{
        .{ .e = 128, .k = 256, .check_large = true },
        .{ .e = 512, .k = 256, .check_large = true },
        .{ .e = 130, .k = 136, .check_large = false },
    };

    var rng = std.Random.DefaultPrng.init(0x4a_c404c);
    const r = rng.random();
    const bf16ToF32 = struct {
        fn f(bits: u16) f32 {
            return @bitCast(@as(u32, bits) << 16);
        }
    }.f;

    for (shapes) |sh| {
        const max_t: usize = if (sh.check_large) 2048 else 128;
        const w_buf = try a.alloc(u16, sh.e * sh.k);
        defer a.free(w_buf);
        const x_buf = try a.alloc(u16, max_t * sh.k);
        defer a.free(x_buf);
        for (w_buf) |*v| {
            const f: f32 = @as(f32, @floatFromInt(r.int(i8))) / 1024.0;
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        for (x_buf) |*v| {
            const f: f32 = @as(f32, @floatFromInt(r.int(i8))) / 1024.0;
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        const w = try api.newData(w_buf.ptr, &.{ @intCast(sh.e), @intCast(sh.k) }, .bfloat16);
        defer api.free(w);

        const ref_rows = @min(max_t, 256);
        const prefix = try a.alloc(f32, ref_rows * sh.e);
        defer a.free(prefix);

        for (t_cases) |t| {
            if (t > max_t) continue;
            const x = try api.newData(x_buf[0 .. t * sh.k].ptr, &.{ @intCast(t), @intCast(sh.k) }, .bfloat16);
            defer api.free(x);
            const y = try gateLogitsNax(x, w);
            defer api.free(y);
            const got = try api.data(f32, y);
            try std.testing.expectEqual(t * sh.e, got.len);

            if (t == ref_rows) {
                @memcpy(prefix, got);
            } else {
                const n = @min(prefix.len, got.len);
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(prefix[0..n]), std.mem.sliceAsBytes(got[0..n]));
            }
            const boundaries = [_]usize{ 1023, 2047 };
            const checks = if (t == ref_rows) ref_rows else if (t == 2048) boundaries.len else 0;
            for (0..checks) |i| {
                const row = if (t == ref_rows) i else boundaries[i];
                for (0..sh.e) |e| {
                    var sum: f32 = 0;
                    for (x_buf[row * sh.k ..][0..sh.k], w_buf[e * sh.k ..][0..sh.k]) |xb, wb| {
                        sum += bf16ToF32(xb) * bf16ToF32(wb);
                    }
                    try std.testing.expect(std.math.isFinite(got[row * sh.e + e]));
                    try std.testing.expect(@abs(sum - got[row * sh.e + e]) < 1e-4);
                }
            }
            if (gateNaxOn() and t >= @as(usize, @intCast(gate_mma_min_rows))) {
                const dispatched = try gateLogits(x, w);
                defer api.free(dispatched);
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(try api.data(f32, dispatched)));
            }
        }
    }

    // Values above FP16 max (65504) must NOT clamp or overflow under BF16xBF16->FP32 NAX.
    {
        const k = 64;
        const e = 64;
        const t = 64;
        var x_hi: [t * k]u16 = @splat(0);
        var w_hi: [e * k]u16 = @splat(0);
        const big_bits: u16 = @truncate(@as(u32, @bitCast(@as(f32, 131072.0))) >> 16);
        for (0..t) |row| x_hi[row * k] = big_bits;
        for (0..e) |exp| w_hi[exp * k] = 0x3f80;
        const x = try api.newData(&x_hi, &.{ t, k }, .bfloat16);
        defer api.free(x);
        const w = try api.newData(&w_hi, &.{ e, k }, .bfloat16);
        defer api.free(w);
        const y = try gateLogitsNax(x, w);
        defer api.free(y);
        for (try api.data(f32, y)) |v| try std.testing.expectEqual(@as(f32, 131072.0), v);
    }

    // Unaligned slice views (off = 1 bf16) must take scalar TG-staged fallback cleanly with zero UB.
    {
        const k = 64;
        const e = 64;
        const t = 65;
        const w_flat_buf = try a.alloc(u16, e * k + 2);
        defer a.free(w_flat_buf);
        const x_flat_buf = try a.alloc(u16, t * k + 2);
        defer a.free(x_flat_buf);
        @memset(w_flat_buf, 0);
        @memset(x_flat_buf, 0);
        for (0..e) |row| w_flat_buf[1 + row * k] = 0x3f80;
        for (0..t) |row| {
            const rv: f32 = @floatFromInt(row + 1);
            x_flat_buf[1 + row * k] = @truncate(@as(u32, @bitCast(rv)) >> 16);
        }
        const wf = try api.newData(w_flat_buf.ptr, &.{@intCast(w_flat_buf.len)}, .bfloat16);
        defer api.free(wf);
        const xf = try api.newData(x_flat_buf.ptr, &.{@intCast(x_flat_buf.len)}, .bfloat16);
        defer api.free(xf);
        const wv = try api.slice(wf, &.{1}, &.{1 + e * k}, &.{1});
        defer api.free(wv);
        const xv = try api.slice(xf, &.{1}, &.{1 + t * k}, &.{1});
        defer api.free(xv);
        const w = try api.reshape(wv, &.{ e, k });
        defer api.free(w);
        const x = try api.reshape(xv, &.{ t, k });
        defer api.free(x);
        const y = try gateLogitsNax(x, w);
        defer api.free(y);
        const got = try api.data(f32, y);
        for (0..t) |row| {
            const want: f32 = @floatFromInt(row + 1);
            for (0..e) |exp| try std.testing.expectEqual(want, got[row * e + exp]);
        }
    }
}

test "mistral5 wide gate handles independent BF16 offsets and strided rows on fallback and native hardware" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    var data: [65 * 64 + 1]u16 = @splat(0x3f80);
    data[0] = 0x4000;
    const flat = try api.newData(&data, &.{data.len}, .bfloat16);
    defer api.free(flat);
    for ([_]c_int{ 60, 64 }) |k| {
        for ([_]c_int{ 0, 1 }) |off| {
            const xv = try api.slice(flat, &.{off}, &.{off + 65 * k}, &.{1});
            defer api.free(xv);
            const x = try api.reshape(xv, &.{ 65, k });
            defer api.free(x);
            const wv = try api.slice(flat, &.{1 - off}, &.{1 - off + 65 * k}, &.{1});
            defer api.free(wv);
            const w = try api.reshape(wv, &.{ 65, k });
            defer api.free(w);
            const no_nax = @import("sushi_device").forceMatrix(false);
            defer no_nax.end();
            const y = try gateLogits(x, w);
            defer api.free(y);
            for (try api.data(f32, y), 0..) |v, i| {
                const extra = if (off == 0) i < 65 else i % 65 == 0;
                try std.testing.expectEqual(@as(f32, @floatFromInt(k + @as(c_int, @intFromBool(extra)))), v);
            }
        }
    }
    var padded: [65 * 66]u16 = @splat(0x3f80);
    for (0..65) |i| padded[i * 66 + 65] = 0x7fc0;
    const base = try api.newData(&padded, &.{ 65, 66 }, .bfloat16);
    defer api.free(base);
    const view = try api.slice(base, &.{ 0, 1 }, &.{ 65, 65 }, &.{ 1, 1 });
    defer api.free(view);
    const y = try gateLogits(view, view);
    defer api.free(y);
    for (try api.data(f32, y)) |v| try std.testing.expectEqual(@as(f32, 64), v);
}

test "mistral5 SafeHighK env parsing, preset selection, and budget packing" {
    // Off / default / invalid values.
    for ([_]?[]const u8{ null, "", "   ", "0", "false", "FALSE", "off", "OFF", "abc", "7", "10,", ",4,3", "10,-1,2", "10,x" }) |raw| {
        const cfg = SafeHighKConfig.parse(raw);
        try std.testing.expectEqual(SafeHighKConfig.Mode.off, cfg.mode);
        try std.testing.expect(!cfg.isEnabled());
        try std.testing.expect(!cfg.shouldApply(4, 10, 512));
    }

    // Auto / 1 / true / on.
    for ([_][]const u8{ "1", "true", "TRUE", "on", "ON", "auto", " AUTO " }) |raw| {
        const cfg = SafeHighKConfig.parse(raw);
        try std.testing.expectEqual(SafeHighKConfig.Mode.auto, cfg.mode);
        try std.testing.expect(cfg.isEnabled());
        try std.testing.expectEqualSlices(u8, &SafeHighKConfig.nano_budgets, &cfg.effectiveBudgets(false));
        try std.testing.expectEqualSlices(u8, &SafeHighKConfig.flash_budgets, &cfg.effectiveBudgets(true));
        try std.testing.expect(!cfg.shouldApply(1, 10, 512));
        try std.testing.expect(cfg.shouldApply(2, 10, 512));
        try std.testing.expect(cfg.shouldApply(16, 10, 512));
        try std.testing.expect(!cfg.shouldApply(17, 10, 512));
    }

    // Explicit Nano and Flash presets.
    const nano = SafeHighKConfig.parse("nano");
    try std.testing.expectEqual(SafeHighKConfig.Mode.nano, nano.mode);
    try std.testing.expectEqualSlices(u8, &.{ 10, 4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2 }, &nano.effectiveBudgets(true));
    const flash = SafeHighKConfig.parse("FLASH");
    try std.testing.expectEqual(SafeHighKConfig.Mode.flash, flash.mode);
    try std.testing.expectEqualSlices(u8, &.{ 10, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 }, &flash.effectiveBudgets(false));

    // Custom schedules repeat the trailing entry and clamp to max_top_k.
    const custom = SafeHighKConfig.parse(" 10, 4, 3, 2 ");
    try std.testing.expectEqual(SafeHighKConfig.Mode.custom, custom.mode);
    try std.testing.expectEqualSlices(u8, &SafeHighKConfig.nano_budgets, &custom.effectiveBudgets(true));
    const custom_zero = SafeHighKConfig.parse("10, 20, 0");
    try std.testing.expectEqualSlices(u8, &.{ 10, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, &custom_zero.effectiveBudgets(false));

    // Dimension-based preset detection (dim <= 4096 => Nano, dim > 4096 => Flash).
    try std.testing.expect(!inferIsFlash(.{ .model_dim = 3072, .bias_on_score = false }, 0));
    try std.testing.expect(!inferIsFlash(.{ .model_dim = 4096, .bias_on_score = false }, 0));
    try std.testing.expect(inferIsFlash(.{ .model_dim = 4097, .bias_on_score = true }, 0));
    try std.testing.expect(inferIsFlash(.{ .model_dim = 5632, .bias_on_score = true }, 0));
    try std.testing.expect(!inferIsFlash(.{ .model_dim = 0, .bias_on_score = false }, 3072));
    try std.testing.expect(inferIsFlash(.{ .model_dim = 0, .bias_on_score = true }, 5632));
    try std.testing.expect(!inferIsFlash(.{ .model_dim = 0, .bias_on_score = true }, 0));
    try std.testing.expect(inferIsFlash(.{ .model_dim = 0, .bias_on_score = false }, 0));

    // Packed budget words unpack identically to effectiveBudgets[1..16].
    for ([_]struct { cfg: SafeHighKConfig, is_flash: bool }{
        .{ .cfg = nano, .is_flash = false },
        .{ .cfg = flash, .is_flash = true },
        .{ .cfg = custom_zero, .is_flash = false },
    }) |tc| {
        const want = tc.cfg.effectiveBudgets(tc.is_flash);
        const pk = tc.cfg.packBudgets(tc.is_flash);
        const pku = [4]u32{ @bitCast(pk[0]), @bitCast(pk[1]), @bitCast(pk[2]), @bitCast(pk[3]) };
        for (1..safehighk_max_rows) |m| {
            const idx = m - 1;
            const shift: u5 = @intCast((idx & 3) * 8);
            const got: u8 = @intCast((pku[idx >> 2] >> shift) & 0xff);
            try std.testing.expectEqual(want[m], got);
        }
    }
}

test "mistral5 SafeHighK CPU reference preserves row 0, grants free union reuse, bounds new experts, and renormalizes" {
    const top_k: usize = 10;
    const n_exp: usize = 512;

    // Crafted 4-row test (Nano preset: 10, 4, 3, 2):
    // Row 0 (anchor): experts 0..9.
    // Row 1: 6 reused from row 0 (0..5) + 4 new (10..13) => all 10 kept (0 pruned, bit-exact weights!).
    // Row 2: 2 reused from row 0 (0,1) + 2 reused from row 1's new experts (10,11) + 6 new (20..25)
    //        => keeps 4 reused + 3 new (20,21,22) = 7 kept, prunes 3 (23,24,25), fills from unused row 0 with w=0.
    // Row 3: 1 reused from row 2's new (20) + 9 new (30..38)
    //        => keeps 1 reused + 2 new (30,31) = 3 kept, prunes 7 (32..38), fills from unused row 0 with w=0.
    const ids_in = [4 * top_k]u32{
        0,  1,  2,  3,  4,  5,  6,  7,  8,  9,
        10, 0,  11, 1,  12, 2,  13, 3,  4,  5,
        20, 0,  21, 10, 22, 1,  23, 11, 24, 25,
        30, 31, 32, 20, 33, 34, 35, 36, 37, 38,
    };
    var wts_in: [4 * top_k]f32 = undefined;
    for (0..4) |m| {
        var sum: f32 = 0;
        for (0..top_k) |k| {
            wts_in[m * top_k + k] = @as(f32, @floatFromInt(10 - k)) + @as(f32, @floatFromInt(m)) * 0.25;
            sum += wts_in[m * top_k + k];
        }
        for (0..top_k) |k| wts_in[m * top_k + k] = wts_in[m * top_k + k] / sum * 3.16;
    }

    const nano = SafeHighKConfig.parse("nano");
    var ids_out: [4 * top_k]u32 = undefined;
    var wts_out: [4 * top_k]f32 = undefined;
    safeHighKCpu(nano, false, 4, top_k, n_exp, &ids_in, &wts_in, &ids_out, &wts_out);

    // Row 0 is bit-for-bit untouched.
    try std.testing.expectEqualSlices(u32, ids_in[0..top_k], ids_out[0..top_k]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(wts_in[0..top_k]), std.mem.sliceAsBytes(wts_out[0..top_k]));

    // Row 1 kept all 10 (6 reused + 4 new <= budget 4): bit-for-bit untouched.
    try std.testing.expectEqualSlices(u32, ids_in[top_k .. 2 * top_k], ids_out[top_k .. 2 * top_k]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(wts_in[top_k .. 2 * top_k]), std.mem.sliceAsBytes(wts_out[top_k .. 2 * top_k]));

    // Row 2 kept slots {0,1,2,3,4,5,7} = {20,0,21,10,22,1,11} and pruned slots {6,8,9} = {23,24,25}.
    for ([_]usize{ 0, 1, 2, 3, 4, 5, 7 }) |k| {
        try std.testing.expectEqual(ids_in[2 * top_k + k], ids_out[2 * top_k + k]);
        try std.testing.expect(wts_out[2 * top_k + k] > 0.0);
    }
    for ([_]usize{ 6, 8, 9 }) |k| {
        try std.testing.expect(ids_out[2 * top_k + k] < 10); // filled from row 0
        try std.testing.expectEqual(@as(f32, 0.0), wts_out[2 * top_k + k]);
    }

    // Row 3 kept slots {0,1,3} = {30,31,20} and pruned the remaining 7 slots.
    for ([_]usize{ 0, 1, 3 }) |k| {
        try std.testing.expectEqual(ids_in[3 * top_k + k], ids_out[3 * top_k + k]);
        try std.testing.expect(wts_out[3 * top_k + k] > 0.0);
    }
    for ([_]usize{ 2, 4, 5, 6, 7, 8, 9 }) |k| {
        try std.testing.expect(ids_out[3 * top_k + k] < 10); // filled from row 0
        try std.testing.expectEqual(@as(f32, 0.0), wts_out[3 * top_k + k]);
    }

    // Every row has 10 strictly distinct valid IDs and preserves its original weight sum (3.16).
    for (0..4) |m| {
        var seen: [n_exp]bool = @splat(false);
        var w_sum: f32 = 0.0;
        for (0..top_k) |k| {
            const e = ids_out[m * top_k + k];
            try std.testing.expect(e < n_exp);
            try std.testing.expect(!seen[e]);
            seen[e] = true;
            w_sum += wts_out[m * top_k + k];
        }
        try std.testing.expectApproxEqAbs(@as(f32, 3.16), w_sum, 1e-5);
    }

    // Total unique experts across all 4 rows = 10 (row0) + 4 (row1) + 3 (row2) + 2 (row3) = 19.
    var all_seen: [n_exp]bool = @splat(false);
    var total_unique: usize = 0;
    for (ids_out) |e| {
        if (!all_seen[e]) {
            all_seen[e] = true;
            total_unique += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 19), total_unique);
}

test "mistral5 SafeHighK CPU randomized stress across Nano, Flash, zero-budget, and boundary T" {
    const top_k: usize = 10;
    const n_exp: usize = 512;
    var prng = std.Random.DefaultPrng.init(0x5afe_4194);
    const rng = prng.random();

    const configs = [_]struct { cfg: SafeHighKConfig, is_flash: bool }{
        .{ .cfg = SafeHighKConfig.parse("nano"), .is_flash = false },
        .{ .cfg = SafeHighKConfig.parse("flash"), .is_flash = true },
        .{ .cfg = SafeHighKConfig.parse("1"), .is_flash = false },
        .{ .cfg = SafeHighKConfig.parse("1"), .is_flash = true },
        .{ .cfg = SafeHighKConfig.parse("10,2,0,1"), .is_flash = false },
    };

    for (configs) |tc| {
        const budgets = tc.cfg.effectiveBudgets(tc.is_flash);
        for ([_]usize{ 1, 2, 4, 8, 12, 16, 17 }) |t| {
            var ids_in: [17 * top_k]u32 = undefined;
            var wts_in: [17 * top_k]f32 = undefined;
            for (0..t) |m| {
                var picked: [n_exp]bool = @splat(false);
                var w_sum: f32 = 0.0;
                for (0..top_k) |k| {
                    var e = rng.uintLessThan(u32, @intCast(n_exp));
                    while (picked[e]) e = (e + 1) % @as(u32, @intCast(n_exp));
                    picked[e] = true;
                    ids_in[m * top_k + k] = e;
                    const w = 0.05 + rng.float(f32);
                    wts_in[m * top_k + k] = w;
                    w_sum += w;
                }
                for (0..top_k) |k| wts_in[m * top_k + k] = wts_in[m * top_k + k] / w_sum * 3.16;
            }

            const n = t * top_k;
            var ids_out: [17 * top_k]u32 = undefined;
            var wts_out: [17 * top_k]f32 = undefined;
            safeHighKCpu(tc.cfg, tc.is_flash, t, top_k, n_exp, ids_in[0..n], wts_in[0..n], ids_out[0..n], wts_out[0..n]);

            // T == 1 and T == 17 are completely untouched.
            if (t == 1 or t == 17) {
                try std.testing.expectEqualSlices(u32, ids_in[0..n], ids_out[0..n]);
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(wts_in[0..n]), std.mem.sliceAsBytes(wts_out[0..n]));
                continue;
            }

            // Row 0 untouched.
            try std.testing.expectEqualSlices(u32, ids_in[0..top_k], ids_out[0..top_k]);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(wts_in[0..top_k]), std.mem.sliceAsBytes(wts_out[0..top_k]));

            var cum_union: [n_exp]bool = @splat(false);
            for (ids_out[0..top_k]) |e| cum_union[e] = true;

            for (1..t) |m| {
                var row_seen: [n_exp]bool = @splat(false);
                var new_in_row: usize = 0;
                var w_sum: f32 = 0.0;
                var kept_nonzero: usize = 0;
                for (0..top_k) |k| {
                    const e = ids_out[m * top_k + k];
                    const w = wts_out[m * top_k + k];
                    try std.testing.expect(e < n_exp);
                    try std.testing.expect(!row_seen[e]);
                    try std.testing.expect(std.math.isFinite(w) and w >= 0.0);
                    row_seen[e] = true;
                    w_sum += w;
                    if (!cum_union[e]) {
                        try std.testing.expect(w > 0.0); // pruned slots must never introduce new experts
                        new_in_row += 1;
                    }
                    if (w > 0.0) kept_nonzero += 1;
                }
                try std.testing.expect(new_in_row <= budgets[m]);
                if (kept_nonzero > 0) try std.testing.expectApproxEqAbs(@as(f32, 3.16), w_sum, 1e-5);
                for (ids_out[m * top_k ..][0..top_k]) |e| cum_union[e] = true;
            }
        }
    }

    // All-zero weight rows and zero-budget disjoint rows must produce finite 0.0 weights and distinct valid IDs.
    var zero_ids_in: [2 * top_k]u32 = undefined;
    for (0..top_k) |k| {
        zero_ids_in[k] = @intCast(k);
        zero_ids_in[top_k + k] = @intCast(100 + k);
    }
    const zero_wts_in: [2 * top_k]f32 = @splat(0.0);
    var zero_ids_out: [2 * top_k]u32 = undefined;
    var zero_wts_out: [2 * top_k]f32 = undefined;
    safeHighKCpu(SafeHighKConfig.parse("10,0"), false, 2, top_k, n_exp, &zero_ids_in, &zero_wts_in, &zero_ids_out, &zero_wts_out);
    for (zero_wts_out) |w| try std.testing.expectEqual(@as(f32, 0.0), w);
    var seen_z: [n_exp]bool = @splat(false);
    for (zero_ids_out[top_k..]) |e| {
        try std.testing.expect(e < top_k);
        try std.testing.expect(!seen_z[e]);
        seen_z[e] = true;
    }
}

test "mistral5 SafeHighK GPU kernel matches CPU reference for Nano, Flash, and custom schedules" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const top_k: usize = 10;
    const n_exp: usize = 512;
    var prng = std.Random.DefaultPrng.init(0x5afe_600d);
    const rng = prng.random();

    for ([_]usize{ 2, 5, 8, 12, 16 }) |t| {
        var ids_in: [16 * top_k]u32 = undefined;
        var wts_in: [16 * top_k]f32 = undefined;
        for (0..t) |m| {
            var picked: [n_exp]bool = @splat(false);
            var w_sum: f32 = 0.0;
            for (0..top_k) |k| {
                var e = rng.uintLessThan(u32, @intCast(n_exp));
                while (picked[e]) e = (e + 1) % @as(u32, @intCast(n_exp));
                picked[e] = true;
                ids_in[m * top_k + k] = e;
                const w = 0.05 + rng.float(f32);
                wts_in[m * top_k + k] = w;
                w_sum += w;
            }
            for (0..top_k) |k| wts_in[m * top_k + k] = wts_in[m * top_k + k] / w_sum * 3.16;
        }
        const n = t * top_k;
        const ids_a = try api.newData(&ids_in, &.{ @intCast(t), @intCast(top_k) }, .uint32);
        defer api.free(ids_a);
        const wts_a = try api.newData(&wts_in, &.{ @intCast(t), @intCast(top_k) }, .float32);
        defer api.free(wts_a);

        const cases = [_]struct { cfg: SafeHighKConfig, is_flash: bool }{
            .{ .cfg = SafeHighKConfig.parse("nano"), .is_flash = false },
            .{ .cfg = SafeHighKConfig.parse("flash"), .is_flash = true },
            .{ .cfg = SafeHighKConfig.parse("10,2,0,1"), .is_flash = false },
        };
        for (cases) |tc| {
            var want_ids: [16 * top_k]u32 = undefined;
            var want_wts: [16 * top_k]f32 = undefined;
            safeHighKCpu(tc.cfg, tc.is_flash, t, top_k, n_exp, ids_in[0..n], wts_in[0..n], want_ids[0..n], want_wts[0..n]);

            const got = try applySafeHighK(.{ ids_a, wts_a }, @intCast(n_exp), tc.cfg, tc.is_flash);
            defer api.free(got[0]);
            defer api.free(got[1]);
            try std.testing.expectEqualSlices(u32, want_ids[0..n], try api.data(u32, got[0]));
            const got_wts = try api.data(f32, got[1]);
            for (want_wts[0..n], got_wts) |w_ref, w_act| {
                if (w_ref == 0.0) {
                    try std.testing.expectEqual(@as(f32, 0.0), w_act);
                } else {
                    try std.testing.expectApproxEqAbs(w_ref, w_act, 1e-6);
                }
            }
        }
    }
}
