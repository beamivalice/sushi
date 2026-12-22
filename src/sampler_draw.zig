//! A sampled draw on the GPU: temperature, top-k by rank, the nucleus, min-p and the draw — one kernel per batch (a
//! threadgroup a row), or a fixed 5-kernel 64-threadgroup parallel pipeline (`SD1`) for single-row draws with
//! `vocab >= 4096`.
//!
//! The rule (`hostDraw` is its reference):
//! - a value is `logit * (1 / temperature)`, NaN read as -inf and +inf as the largest float, so the row's top value and
//!   every `exp(value - top)` are finite; values order high to low, equal values by lower id first;
//! - top-k keeps the first `top_k` in that order (0 or >= vocab: all);
//! - the nucleus keeps, of those, each one whose mass strictly above it in that order is under `top_p` of their mass
//!   (the top one always);
//! - min-p keeps, of those, each one whose value less the row's top value is at least `ln(min_p)` (0: all), which is
//!   llama.cpp's order (top-k, top-p, min-p) on probabilities after temperature;
//! - the draw is the kept id with the largest `value + gumbel(key, id)`, the lower id on a tie.
//! A row's draw is a function of that row, the parameters and its key alone: the same alone and beside other rows.
//! A row whose every scaled value is -inf or NaN draws the highest raw finite id (lower id on a tie),
//! else the lowest non-`-inf` id, else id 0 (so an explicitly suppressed id 0 is never chosen while an
//! unsuppressed id exists).

const std = @import("std");
const mlx = @import("tensor.zig");
const metal_keys = @import("metal_keys.zig");
const log = @import("log.zig");
const device = @import("sushi_device");
const expectError = @import("test_expect.zig").expectError;
const shared_cell = @import("shared_cell.zig");
const sampler_msl = @import("kernels/msl/sampler.zig");
const sampler_par_msl = @import("kernels/msl/sampler_par.zig");

const Arr = mlx.mlx_array;

/// Rows of one launch: a verify block's.
pub const max_rows = 16;
/// A row's threadgroup sizes, the widest first. A GPU may grant a register-heavy kernel fewer threads than it asks (an
/// M1 grants this one 768): a launch it refuses for size takes the next rung for the process, and the draw is the
/// rule's at every rung.
const LadderState = struct {
    ladder: device.ThreadLadder = .{ .rungs = &.{ 1024, 512, 256 } },
    reject_ladder: device.ThreadLadder = .{ .rungs = &.{ 1024, 512, 256 } },
    grant_for_test: usize = std.math.maxInt(usize),
};
pub const ladder_cell = shared_cell.Shared(LadderState, "sampler_draw_ladder", .{});

/// A test seam: the ladder back on its widest rung, as a fresh process holds it, under `grant` (maxInt: the GPU's own).
pub fn ladderForTest(grant: usize) void {
    const st = ladder_cell.get();
    st.ladder.at = 0;
    st.reject_ladder.at = 0;
    st.grant_for_test = grant;
}

/// One real draw of a row of `vocab` zeros as `dtype` on `s`, so the ladder takes the rung the GPU grants before a dry
/// recording reads it: a recording keeps the rung it met, and a refused one makes the served draw miss its plan.
pub fn settle(vocab: usize, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !void {
    if (!fits(1, dtype)) return;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    var zeros = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zeros);
    try mlx.check(mlx.mlx_zeros(&zeros, &[_]c_int{ 1, @intCast(vocab) }, 2, dtype, s));
    const keys = [_][2]u32{.{ 0, 1 }};
    const r = try routed(zeros, 1.0, 1.0, 0, 0, &keys, s);
    defer _ = mlx.mlx_array_free(r.tok);
    defer _ = mlx.mlx_array_free(r.route);
    try mlx.check(mlx.mlx_array_eval(r.tok));
    // Also warm the multi-row kernel when rows == 1 dispatches to SD1, so `ladder` records any GPU refusal before planning.
    if (vocab >= @as(usize, @intCast(sd1_min_vocab)) and vocab <= @as(usize, @intCast(sd1_max_vocab)) and fits(2, dtype)) {
        var zeros2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(zeros2);
        try mlx.check(mlx.mlx_zeros(&zeros2, &[_]c_int{ 2, @intCast(vocab) }, 2, dtype, s));
        const keys2 = [_][2]u32{ .{ 0, 1 }, .{ 0, 1 } };
        const r2 = try routed(zeros2, 1.0, 1.0, 0, 0, &keys2, s);
        defer _ = mlx.mlx_array_free(r2.tok);
        defer _ = mlx.mlx_array_free(r2.route);
        try mlx.check(mlx.mlx_array_eval(r2.tok));
    }
    const rkeys = [_][6]u32{.{ 0, 1, 2, 3, 4, 5 }};
    const rej = try rejectionVerdict(zeros, zeros, &.{0}, 0, 1.0, 1.0, 0, 0, &rkeys, s);
    defer _ = mlx.mlx_array_free(rej);
    try mlx.check(mlx.mlx_array_eval(rej));
}

// `sushi_draw_mix` is lowbias32, ported from hash-prospector (public domain): NOTICE.
pub const HEADER = sampler_msl.HEADER;
pub const SOURCE = sampler_msl.SOURCE;

var kernel: ?mlx.mlx_fast_metal_kernel = null;
var reject_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// One-kernel GPU Leviathan et al. (2023) speculative rejection sampling: one threadgroup per verify row `r = 0..rows-1`.
/// For stochastic draft rows (`r < draft_q_rows`), computes exact filtered `(m, 1/Z, last_key, last_id)` for `P_r` and
/// `Q_r`, evaluates `u * q(d) <= p(d)` on GPU, and on rejection draws the exact residual `norm(max(0, P_r - Q_r))` via
/// Gumbel-max (skipping residual completely on accepted rows). For point-mass suffix / bonus rows (`r >= draft_q_rows`),
/// draws directly from `P_r`. Outputs `[rows, 2]` uint32 (`accept_flag, tok_id`).
pub const REJECT_SOURCE = sampler_msl.REJECT_SOURCE;

const Key = struct { rows: c_int, vocab: c_int, dtype: mlx.mlx_dtype, own: bool, tg: u32 };
const Entry = struct { key: Key, value: mlx.mlx_fast_metal_kernel_config };
/// One config a (rows, vocab, dtype): a load draws at one vocab and dtype, at up to `max_rows` widths.
var configs: [12 * max_rows]?Entry = @splat(null);
var reject_configs: [12 * max_rows]?Entry = @splat(null);

/// Effective `min_p` clamped to `[0, 1]`: `NaN` or `<= 0` disables min-p (`0.0`); `> 1` clamps to `1.0`
/// so direct callers cannot empty support via `log(min_p) > 0` (`proof/sampler-stop/SamplerFilters.lean:minP_head,bad_min_singleton`).
pub fn effectiveMinP(min_p: f32) f32 {
    if (!(min_p > 0.0)) return 0.0;
    return @min(min_p, 1.0);
}

/// Whether the kernel serves `rows` rows of `dtype` logits.
pub fn fits(n_rows: usize, dtype: mlx.mlx_dtype) bool {
    return n_rows >= 1 and n_rows <= max_rows and (dtype == .float32 or dtype == .bfloat16 or dtype == .float16);
}

/// The draws of `logits` (`[rows, vocab]`, already masked and penalized: an id at -inf is never drawn), one per row
/// under `keys[row]`, as a uint32 `[rows]` not yet evaluated.
pub fn rows(logits: Arr, temperature: f32, top_p: f32, top_k: u32, min_p: f32, keys: []const [2]u32, s: mlx.mlx_stream) !Arr {
    const both = try routed(logits, temperature, top_p, top_k, min_p, keys, s);
    _ = mlx.mlx_array_free(both.route);
    return both.tok;
}

/// A launch's two outputs: the draws, and the route each row took (0 no filter, 1 the shortlist, 2 the descents).
pub const Routed = struct { tok: Arr, route: Arr };

/// `rows` with the route of each row beside its draw.
pub fn routed(logits: Arr, temperature: f32, top_p: f32, top_k: u32, min_p: f32, keys: []const [2]u32, s: mlx.mlx_stream) !Routed {
    defer mlx.setExpectedRefusal(null);
    while (true) {
        const l = &ladder_cell.get().ladder;
        // Only a rung left to take expects the refusal: the last one's is the caller's error.
        mlx.setExpectedRefusal(if (l.hasNext()) "Thread group size" else null);
        const tg = l.threads();
        return launch(logits, temperature, top_p, top_k, min_p, keys, s, tg) catch |e| {
            // The last rung's refusal keeps its text for the caller: only a rung left to take reads (and clears) it.
            const refused = l.hasNext() and (e == error.SamplerDrawGroupRefused or (e == error.TensorError and mlx.takeErrorIf("Thread group size")));
            if (refused and l.stepDown()) {
                log.warn("[engine] sampler draw: this GPU does not grant {d} threads a group; drawing with {d}\n", .{ tg, l.threads() });
                continue;
            }
            return e;
        };
    }
}

fn validTemperature(temperature: f32) bool {
    return temperature > 0.0 and std.math.isFinite(temperature) and std.math.isFinite(1.0 / temperature);
}

fn launch(logits: Arr, temperature: f32, top_p: f32, top_k: u32, min_p: f32, keys: []const [2]u32, s: mlx.mlx_stream, tg: u32) !Routed {
    const shape = mlx.getShape(logits);
    const dtype = mlx.mlx_array_dtype(logits);
    if (shape.len != 2 or shape[0] != @as(c_int, @intCast(keys.len)) or shape[1] < 1 or !fits(keys.len, dtype) or !validTemperature(temperature)) return error.SamplerDrawUnsupported;
    if (tg != 256 and tg != 512 and tg != 1024) return error.SamplerDrawUnsupported;
    if (tg > ladder_cell.get().grant_for_test) return error.SamplerDrawGroupRefused;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    // `proof/sampler-stop/SamplerFilters.lean:k_one_draw`: a top-1 shortlist is already singleton,
    // so nucleus and valid min-p (`effectiveMinP`) are support-equivalent no-ops.
    const q = effectiveMinP(min_p);
    const k1 = top_k == 1;
    const fp = [3]f32{ 1.0 / temperature, if (k1) 1.0 else top_p, if (!k1 and q > 0) @log(q) else 0 };
    const up = [2]u32{ top_k, @intFromBool(!k1 and q > 0) };
    const fparams = try mlx.newData(&fp, &[_]c_int{3}, .float32);
    defer _ = mlx.mlx_array_free(fparams);
    const uparams = try mlx.newData(&up, &[_]c_int{2}, .uint32);
    defer _ = mlx.mlx_array_free(uparams);
    const key_arr = try mlx.newData(keys.ptr, &[_]c_int{ shape[0], 2 }, .uint32);
    defer _ = mlx.mlx_array_free(key_arr);
    // Keep the fixed 5-kernel graph for all rows == 1 draws at sd1_min_vocab <= V <= sd1_max_vocab: dry-plan
    // envelopes (sample_arena.envelopeMixes and dsv41_plan) only probe top_k=40, top_p=0.9/0.95.
    if (shape[0] == 1 and shape[1] >= sd1_min_vocab and shape[1] <= sd1_max_vocab) {
        return launchRows1(logits, shape[1], dtype, fparams, uparams, key_arr, s, tg, scope.own);
    }
    if (kernel == null) {
        const ins = mlx.mlx_vector_string_new_data(&.{ "logits", "fparams", "uparams", "keys" }, 4);
        defer _ = mlx.mlx_vector_string_free(ins);
        const outs = mlx.mlx_vector_string_new_data(&.{ "tok", "route_of" }, 2);
        defer _ = mlx.mlx_vector_string_free(outs);
        const k = mlx.mlx_fast_metal_kernel_new("sushi_sampler_draw", ins, outs, SOURCE, HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        kernel = k;
    }
    const key = Key{ .rows = shape[0], .vocab = shape[1], .dtype = dtype, .own = scope.own, .tg = tg };
    var cached: ?mlx.mlx_fast_metal_kernel_config = null;
    for (configs) |item| if (item) |entry| if (std.meta.eql(key, entry.key)) {
        cached = entry.value;
        break;
    };
    const cfg = cached orelse mlx.mlx_fast_metal_kernel_config_new();
    var retained = cached != null;
    defer if (!retained) {
        _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    };
    if (cached == null) {
        for (0..2) |_| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{key.rows}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, key.rows * @as(c_int, @intCast(tg)), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @intCast(tg), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "V", key.vocab));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", @intCast(tg)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dtype));
        for (&configs) |*item| if (item.* == null) {
            item.* = .{ .key = key, .value = cfg };
            retained = true;
            break;
        };
    }
    const ins = mlx.mlx_vector_array_new_data(&.{ logits, fparams, uparams, key_arr }, 4);
    defer _ = mlx.mlx_vector_array_free(ins);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kernel.?, ins, cfg, s));
    var tok = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(tok);
    try mlx.check(mlx.mlx_vector_array_get(&tok, outs, 0));
    var route = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(route);
    try mlx.check(mlx.mlx_vector_array_get(&route, outs, 1));
    return .{ .tok = tok, .route = route };
}

const sd1_g: c_int = 64;
const sd1_tg: c_int = 256;
const sd1_nb: c_int = 64;
const sd1_sub: c_int = 256;
const sd1_min_vocab: c_int = 4096;
/// Upper vocab guard keeping each threadgroup's `tm` atomic mass sum (`<= (V / 64) * 16384`) below `2^31`.
const sd1_max_vocab: c_int = 8_388_608;

pub const SD1_HEADER = sampler_par_msl.SD1_HEADER;
pub const SD1_P1_SOURCE = sampler_par_msl.SD1_P1_SOURCE;
pub const SD1_P2_SOURCE = sampler_par_msl.SD1_P2_SOURCE;
pub const SD1_P3_SOURCE = sampler_par_msl.SD1_P3_SOURCE;
pub const SD1_P4_SOURCE = sampler_par_msl.SD1_P4_SOURCE;
pub const SD1_P5_SOURCE = sampler_par_msl.SD1_P5_SOURCE;

var sd1_kernels: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var sd1_cfgs: [5][12]?Entry = @splat(@splat(null));

fn getKernelCached(slot: *?mlx.mlx_fast_metal_kernel, name: [:0]const u8, header: [:0]const u8, in_names: []const [*:0]const u8, out_names: []const [*:0]const u8, src: [:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const ins = mlx.mlx_vector_string_new_data(in_names.ptr, in_names.len);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = mlx.mlx_vector_string_new_data(out_names.ptr, out_names.len);
    defer _ = mlx.mlx_vector_string_free(outs);
    const k = mlx.mlx_fast_metal_kernel_new(name, ins, outs, src, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

fn getSd1Kernel(idx: usize, name: [:0]const u8, in_names: []const [*:0]const u8, out_names: []const [*:0]const u8, src: [:0]const u8) !mlx.mlx_fast_metal_kernel {
    return getKernelCached(&sd1_kernels[idx], name, SD1_HEADER, in_names, out_names, src);
}

const OutSpec = struct { shape: []const c_int, dt: mlx.mlx_dtype };
const CfgHandle = struct {
    cfg: mlx.mlx_fast_metal_kernel_config,
    owned: bool,

    fn deinit(self: CfgHandle) void {
        if (self.owned) _ = mlx.mlx_fast_metal_kernel_config_free(self.cfg);
    }
};

fn getCfgCached(cache: []?Entry, key: Key, grid_x: c_int, grid_y: c_int, tg_x: c_int, outs: []const OutSpec) !CfgHandle {
    for (cache) |item| if (item) |entry| if (std.meta.eql(key, entry.key)) return .{ .cfg = entry.value, .owned = false };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    var owned = true;
    errdefer if (owned) {
        _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    };
    for (outs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o.shape.ptr, o.shape.len, o.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "V", key.vocab));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", tg_x));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", key.dtype));
    for (cache) |*item| if (item.* == null) {
        item.* = .{ .key = key, .value = cfg };
        owned = false;
        break;
    };
    return .{ .cfg = cfg, .owned = owned };
}

fn getSd1Cfg(idx: usize, key: Key, grid_x: c_int, tg_x: c_int, outs: []const OutSpec) !CfgHandle {
    return getCfgCached(&sd1_cfgs[idx], key, grid_x, 1, tg_x, outs);
}

fn sd1Apply(k: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, inputs: []const Arr, comptime n_out: usize, s: mlx.mlx_stream) ![n_out]Arr {
    const ins = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(ins);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, ins, cfg, s));
    var res: [n_out]Arr = undefined;
    var filled: usize = 0;
    errdefer for (res[0..filled]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    inline for (0..n_out) |i| {
        res[i] = mlx.mlx_array_new();
        filled += 1;
        try mlx.check(mlx.mlx_vector_array_get(&res[i], outs, i));
    }
    return res;
}

fn launchRows1(logits: Arr, vocab: c_int, dtype: mlx.mlx_dtype, fparams: Arr, uparams: Arr, key_arr: Arr, s: mlx.mlx_stream, tg: u32, own: bool) !Routed {
    const key = Key{ .rows = 1, .vocab = vocab, .dtype = dtype, .own = own, .tg = tg };
    const tg_i: c_int = @intCast(tg);
    const k1 = try getSd1Kernel(0, "sushi_sd1_p1", &.{ "logits", "fparams", "uparams", "keys" }, &.{ "pm", "pi" }, SD1_P1_SOURCE);
    const k2 = try getSd1Kernel(1, "sushi_sd1_p2", &.{ "logits", "fparams", "uparams", "pm" }, &.{ "gh", "gm", "gz" }, SD1_P2_SOURCE);
    const k3 = try getSd1Kernel(2, "sushi_sd1_p3", &.{ "logits", "fparams", "uparams", "keys", "pm", "pi", "gh", "gm", "gz" }, &.{ "tok", "route_of", "meta" }, SD1_P3_SOURCE);
    const k4 = try getSd1Kernel(3, "sushi_sd1_p4", &.{ "logits", "fparams", "uparams", "keys", "meta" }, &.{ "sub_c", "sub_f", "s_above", "pm_a", "pi_a" }, SD1_P4_SOURCE);
    const k5 = try getSd1Kernel(4, "sushi_sd1_p5", &.{ "logits", "fparams", "uparams", "keys", "meta", "tok_in", "sub_c", "sub_f", "s_above", "pm_a", "pi_a" }, &.{"tok_out"}, SD1_P5_SOURCE);

    const c1 = try getSd1Cfg(0, key, sd1_g * sd1_tg, sd1_tg, &.{ .{ .shape = &.{sd1_g}, .dt = .float32 }, .{ .shape = &.{sd1_g}, .dt = .uint32 } });
    defer c1.deinit();
    const c2 = try getSd1Cfg(1, key, sd1_g * sd1_tg, sd1_tg, &.{ .{ .shape = &.{sd1_g * sd1_nb}, .dt = .uint32 }, .{ .shape = &.{sd1_g * sd1_nb}, .dt = .uint32 }, .{ .shape = &.{sd1_g * 16}, .dt = .float32 } });
    defer c2.deinit();
    const c3 = try getSd1Cfg(2, key, tg_i, tg_i, &.{ .{ .shape = &.{1}, .dt = .uint32 }, .{ .shape = &.{1}, .dt = .uint32 }, .{ .shape = &.{4}, .dt = .uint32 } });
    defer c3.deinit();
    const c4 = try getSd1Cfg(3, key, sd1_g * sd1_tg, sd1_tg, &.{ .{ .shape = &.{sd1_g * sd1_sub}, .dt = .uint32 }, .{ .shape = &.{sd1_g * sd1_sub}, .dt = .uint32 }, .{ .shape = &.{sd1_g * 2}, .dt = .float32 }, .{ .shape = &.{sd1_g}, .dt = .float32 }, .{ .shape = &.{sd1_g}, .dt = .uint32 } });
    defer c4.deinit();
    const c5 = try getSd1Cfg(4, key, tg_i, tg_i, &.{.{ .shape = &.{1}, .dt = .uint32 }});
    defer c5.deinit();

    const o1 = try sd1Apply(k1, c1.cfg, &.{ logits, fparams, uparams, key_arr }, 2, s);
    defer for (o1) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const o2 = try sd1Apply(k2, c2.cfg, &.{ logits, fparams, uparams, o1[0] }, 3, s);
    defer for (o2) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const o3 = try sd1Apply(k3, c3.cfg, &.{ logits, fparams, uparams, key_arr, o1[0], o1[1], o2[0], o2[1], o2[2] }, 3, s);
    defer {
        _ = mlx.mlx_array_free(o3[0]);
        _ = mlx.mlx_array_free(o3[2]);
    }
    errdefer _ = mlx.mlx_array_free(o3[1]);
    const o4 = try sd1Apply(k4, c4.cfg, &.{ logits, fparams, uparams, key_arr, o3[2] }, 5, s);
    defer for (o4) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const o5 = try sd1Apply(k5, c5.cfg, &.{ logits, fparams, uparams, key_arr, o3[2], o3[0], o4[0], o4[1], o4[2], o4[3], o4[4] }, 1, s);
    return .{ .tok = o5[0], .route = o3[1] };
}

/// GPU Leviathan speculative rejection sampling across `rows` verify rows:
/// dispatches the 5-kernel parallel `REJ_P1..P5` pipeline for `4096 <= vocab <= 2_097_152`,
/// falling back to the single-kernel `sushi_sampler_reject` otherwise.
/// Returns `[rows, 2]` uint32 (`accept_flag, tok_id`), not yet evaluated.
pub fn rejectionVerdict(
    v_logits: Arr,
    d_logits: Arr,
    draft_ids: []const u32,
    draft_q_rows: u32,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    min_p: f32,
    keys: []const [6]u32,
    s: mlx.mlx_stream,
) !Arr {
    defer mlx.setExpectedRefusal(null);
    while (true) {
        const l = &ladder_cell.get().reject_ladder;
        mlx.setExpectedRefusal(if (l.hasNext()) "Thread group size" else null);
        const tg = l.threads();
        return launchReject(v_logits, d_logits, draft_ids, draft_q_rows, temperature, top_p, top_k, min_p, keys, s, tg) catch |e| {
            const refused = l.hasNext() and (e == error.SamplerDrawGroupRefused or (e == error.TensorError and mlx.takeErrorIf("Thread group size")));
            if (refused and l.stepDown()) {
                log.warn("[engine] sampler reject: this GPU does not grant {d} threads a group; drawing with {d}\n", .{ tg, l.threads() });
                continue;
            }
            return e;
        };
    }
}

const rej_par_g: c_int = 16;
const rej_par_tg: c_int = 256;
const rej_par_nb: c_int = 64;
const rej_par_sub: c_int = 256;
const rej_par_min_vocab: c_int = 4096;
/// Keep per-TG `tm` atomic mass sums (`<= (V / 16) * 16384`) below `2^31`.
const rej_par_max_vocab: c_int = 2_097_152;

pub const REJ_PAR_HEADER = sampler_par_msl.REJ_PAR_HEADER;
pub const REJ_P1_SOURCE = sampler_par_msl.REJ_P1_SOURCE;
pub const REJ_P2_SOURCE = sampler_par_msl.REJ_P2_SOURCE;
pub const REJ_P3_SOURCE = sampler_par_msl.REJ_P3_SOURCE;
pub const REJ_P4_SOURCE = sampler_par_msl.REJ_P4_SOURCE;
pub const REJ_P5_SOURCE = sampler_par_msl.REJ_P5_SOURCE;

var rej_par_kernels: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var rej_par_cfgs: [5][12 * max_rows]?Entry = @splat(@splat(null));

fn launchRejectPar(
    v_logits: Arr,
    d_logits: Arr,
    ids_arr: Arr,
    fparams: Arr,
    uparams: Arr,
    key_arr: Arr,
    total_rows: c_int,
    draft_q_rows: u32,
    vocab: c_int,
    dtype: mlx.mlx_dtype,
    own: bool,
    s: mlx.mlx_stream,
    tg: u32,
) !Arr {
    const n_sides: c_int = total_rows + @as(c_int, @intCast(draft_q_rows));
    const tg_i: c_int = @intCast(tg);
    const key_p = Key{ .rows = n_sides, .vocab = vocab, .dtype = dtype, .own = own, .tg = @intCast(rej_par_tg) };
    const key_s = Key{ .rows = n_sides, .vocab = vocab, .dtype = dtype, .own = own, .tg = tg };
    const key_r = Key{ .rows = total_rows, .vocab = vocab, .dtype = dtype, .own = own, .tg = tg };
    const k1 = try getKernelCached(&rej_par_kernels[0], "sushi_rej_p1", REJ_PAR_HEADER, &.{ "v_logits", "d_logits", "fparams", "uparams" }, &.{"pm"}, REJ_P1_SOURCE);
    const k2 = try getKernelCached(&rej_par_kernels[1], "sushi_rej_p2", REJ_PAR_HEADER, &.{ "v_logits", "d_logits", "fparams", "uparams", "pm" }, &.{ "gh", "gm", "gz" }, REJ_P2_SOURCE);
    const k3 = try getKernelCached(&rej_par_kernels[2], "sushi_rej_p3", REJ_PAR_HEADER, &.{ "v_logits", "d_logits", "fparams", "uparams", "pm", "gh", "gm", "gz" }, &.{ "stats", "sub_meta" }, REJ_P3_SOURCE);
    const k4 = try getKernelCached(&rej_par_kernels[3], "sushi_rej_p4", REJ_PAR_HEADER, &.{ "v_logits", "d_logits", "fparams", "uparams", "sub_meta" }, &.{ "sub_c", "sub_f", "s_above" }, REJ_P4_SOURCE);
    const k5 = try getKernelCached(&rej_par_kernels[4], "sushi_rej_p5", REJ_PAR_HEADER, &.{ "v_logits", "d_logits", "draft_ids", "fparams", "uparams", "keys", "stats", "sub_meta", "sub_c", "sub_f", "s_above" }, &.{"out"}, REJ_P5_SOURCE);

    const c1 = try getCfgCached(&rej_par_cfgs[0], key_p, rej_par_g * rej_par_tg, n_sides, rej_par_tg, &.{.{ .shape = &.{n_sides * rej_par_g}, .dt = .float32 }});
    defer c1.deinit();
    const c2 = try getCfgCached(&rej_par_cfgs[1], key_p, rej_par_g * rej_par_tg, n_sides, rej_par_tg, &.{
        .{ .shape = &.{n_sides * rej_par_g * rej_par_nb}, .dt = .uint32 },
        .{ .shape = &.{n_sides * rej_par_g * rej_par_nb}, .dt = .uint32 },
        .{ .shape = &.{n_sides * rej_par_g * 16}, .dt = .float32 },
    });
    defer c2.deinit();
    const c3 = try getCfgCached(&rej_par_cfgs[2], key_s, tg_i, n_sides, tg_i, &.{
        .{ .shape = &.{n_sides * 4}, .dt = .uint32 },
        .{ .shape = &.{n_sides * 4}, .dt = .uint32 },
    });
    defer c3.deinit();
    const c4 = try getCfgCached(&rej_par_cfgs[3], key_p, rej_par_g * rej_par_tg, n_sides, rej_par_tg, &.{
        .{ .shape = &.{n_sides * rej_par_g * rej_par_sub}, .dt = .uint32 },
        .{ .shape = &.{n_sides * rej_par_g * rej_par_sub}, .dt = .uint32 },
        .{ .shape = &.{n_sides * rej_par_g * 2}, .dt = .float32 },
    });
    defer c4.deinit();
    const c5 = try getCfgCached(&rej_par_cfgs[4], key_r, total_rows * tg_i, 1, tg_i, &.{.{ .shape = &.{ total_rows, 2 }, .dt = .uint32 }});
    defer c5.deinit();

    const o1 = try sd1Apply(k1, c1.cfg, &.{ v_logits, d_logits, fparams, uparams }, 1, s);
    defer _ = mlx.mlx_array_free(o1[0]);
    const o2 = try sd1Apply(k2, c2.cfg, &.{ v_logits, d_logits, fparams, uparams, o1[0] }, 3, s);
    defer for (o2) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const o3 = try sd1Apply(k3, c3.cfg, &.{ v_logits, d_logits, fparams, uparams, o1[0], o2[0], o2[1], o2[2] }, 2, s);
    defer for (o3) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const o4 = try sd1Apply(k4, c4.cfg, &.{ v_logits, d_logits, fparams, uparams, o3[1] }, 3, s);
    defer for (o4) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const o5 = try sd1Apply(k5, c5.cfg, &.{ v_logits, d_logits, ids_arr, fparams, uparams, key_arr, o3[0], o3[1], o4[0], o4[1], o4[2] }, 1, s);
    return o5[0];
}

fn launchReject(
    v_logits: Arr,
    d_logits: Arr,
    draft_ids: []const u32,
    draft_q_rows: u32,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    min_p: f32,
    keys: []const [6]u32,
    s: mlx.mlx_stream,
    tg: u32,
) !Arr {
    const v_sh = mlx.getShape(v_logits);
    const d_sh = mlx.getShape(d_logits);
    const dtype = mlx.mlx_array_dtype(v_logits);
    if (v_sh.len != 2 or d_sh.len != 2 or v_sh[1] != d_sh[1] or v_sh[1] < 1 or d_sh[0] < 0) return error.SamplerDrawUnsupported;
    if (v_sh[0] != @as(c_int, @intCast(keys.len)) or draft_ids.len != keys.len) return error.SamplerDrawUnsupported;
    if (draft_q_rows > @as(u32, @intCast(d_sh[0])) or draft_q_rows >= keys.len) return error.SamplerDrawUnsupported;
    if (dtype != mlx.mlx_array_dtype(d_logits) or !fits(keys.len, dtype) or !validTemperature(temperature)) return error.SamplerDrawUnsupported;
    if (tg != 256 and tg != 512 and tg != 1024) return error.SamplerDrawUnsupported;
    if (tg > ladder_cell.get().grant_for_test) return error.SamplerDrawGroupRefused;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const q = effectiveMinP(min_p);
    const k1 = top_k == 1;
    const fp = [3]f32{ 1.0 / temperature, if (k1) 1.0 else top_p, if (!k1 and q > 0) @log(q) else 0 };
    const up = [4]u32{ top_k, @intFromBool(!k1 and q > 0), draft_q_rows, @intCast(keys.len) };
    const ids_arr = try mlx.newData(draft_ids.ptr, &[_]c_int{v_sh[0]}, .uint32);
    defer _ = mlx.mlx_array_free(ids_arr);
    const fparams = try mlx.newData(&fp, &[_]c_int{3}, .float32);
    defer _ = mlx.mlx_array_free(fparams);
    const uparams = try mlx.newData(&up, &[_]c_int{4}, .uint32);
    defer _ = mlx.mlx_array_free(uparams);
    const key_arr = try mlx.newData(keys.ptr, &[_]c_int{ v_sh[0], 6 }, .uint32);
    defer _ = mlx.mlx_array_free(key_arr);
    if (v_sh[1] >= rej_par_min_vocab and v_sh[1] <= rej_par_max_vocab) {
        return launchRejectPar(v_logits, d_logits, ids_arr, fparams, uparams, key_arr, v_sh[0], draft_q_rows, v_sh[1], dtype, scope.own, s, tg);
    }
    const rk = try getKernelCached(&reject_kernel, "sushi_sampler_reject", HEADER, &.{ "v_logits", "d_logits", "draft_ids", "fparams", "uparams", "keys" }, &.{"out"}, REJECT_SOURCE);
    const key = Key{ .rows = v_sh[0], .vocab = v_sh[1], .dtype = dtype, .own = scope.own, .tg = tg };
    const cfg = try getCfgCached(&reject_configs, key, key.rows * @as(c_int, @intCast(tg)), 1, @intCast(tg), &.{.{ .shape = &.{ key.rows, 2 }, .dt = .uint32 }});
    defer cfg.deinit();
    const out = try sd1Apply(rk, cfg.cfg, &.{ v_logits, d_logits, ids_arr, fparams, uparams, key_arr }, 1, s);
    return out[0];
}

fn keyOf(x: f32) u32 {
    return metal_keys.floatKey(x, .preserve);
}

fn mix(h0: u32) u32 {
    var h = h0;
    h ^= h >> 16;
    h *%= 0x7FEB_352D;
    h ^= h >> 15;
    h *%= 0x846C_A68B;
    h ^= h >> 16;
    return h;
}

/// The kernel's Gumbel of id `id` under `key`, on the host.
pub fn gumbel(id: u32, key: [2]u32) f32 {
    const h = mix(mix(id *% 0x9E37_79B1 +% key[0]) +% key[1]);
    const u: f32 = (@as(f32, @floatFromInt(h >> 9)) + 0.5) * 1.1920928955078125e-7;
    return -@log(-@log(u));
}

/// What the rule says of one row, with how far its two closest calls were from going the other way.
pub const HostDraw = struct {
    id: u32,
    /// The runner-up of the draw, and the gap between the two scores.
    second: ?u32,
    gap: f32,
    /// How close, as a share of the kept mass, the nucleus came to keeping one id more or one fewer.
    nucleus_margin: f64,
    kept: usize,
};

/// Sort `order` in-place for `row` at `temperature` for reuse across `top_k × top_p` filters.
fn hostSortOrder(row: []const f32, order: []u32, temperature: f32) void {
    const inv_t: f32 = if (validTemperature(temperature)) 1.0 / temperature else 1.0;
    const Ctx = struct {
        row: []const f32,
        inv_t: f32,
        fn val(self: @This(), i: u32) f32 {
            const v = self.row[i] * self.inv_t;
            return if (v == v) @min(v, std.math.floatMax(f32)) else -std.math.inf(f32);
        }
        fn before(self: @This(), a: u32, b: u32) bool {
            const ka = keyOf(self.val(a));
            const kb = keyOf(self.val(b));
            return ka > kb or (ka == kb and a < b);
        }
    };
    const ctx = Ctx{ .row = row, .inv_t = inv_t };
    for (order, 0..) |*o, i| o.* = @intCast(i);
    if (order.len < 512) {
        std.mem.sortUnstable(u32, order, ctx, Ctx.before);
        return;
    }
    // Exact 4-pass 8-bit LSD radix sort on ~keyOf(val(i)) (ascending on the
    // inverted key == descending on keyOf(val(i))). LSD radix sort is stable,
    // so equal inverted keys keep ascending index order — bit-identical to
    // `ka > kb or (ka == kb and a < b)`.
    const n = order.len;
    const keys = std.heap.page_allocator.alloc(u32, n) catch {
        std.mem.sortUnstable(u32, order, ctx, Ctx.before);
        return;
    };
    defer std.heap.page_allocator.free(keys);
    const order_tmp = std.heap.page_allocator.alloc(u32, n) catch {
        std.mem.sortUnstable(u32, order, ctx, Ctx.before);
        return;
    };
    defer std.heap.page_allocator.free(order_tmp);
    const keys_tmp = std.heap.page_allocator.alloc(u32, n) catch {
        std.mem.sortUnstable(u32, order, ctx, Ctx.before);
        return;
    };
    defer std.heap.page_allocator.free(keys_tmp);
    for (order, 0..) |o, i| keys[i] = ~keyOf(ctx.val(o));
    var src_order: []u32 = order;
    var src_keys: []u32 = keys;
    var dst_order: []u32 = order_tmp;
    var dst_keys: []u32 = keys_tmp;
    var pass: u32 = 0;
    while (pass < 4) : (pass += 1) {
        const shift: u5 = @intCast(pass * 8);
        var counts: [256]u32 = @splat(0);
        for (src_keys) |k| counts[@as(u8, @truncate(k >> shift))] += 1;
        var offsets: [256]u32 = undefined;
        var acc: u32 = 0;
        for (counts, 0..) |c, b| {
            offsets[b] = acc;
            acc += c;
        }
        for (src_keys, src_order) |k, o| {
            const b = @as(u8, @truncate(k >> shift));
            const pos = offsets[b];
            dst_keys[pos] = k;
            dst_order[pos] = o;
            offsets[b] = pos + 1;
        }
        const tmp_o = src_order;
        src_order = dst_order;
        dst_order = tmp_o;
        const tmp_k = src_keys;
        src_keys = dst_keys;
        dst_keys = tmp_k;
    }
    if (src_order.ptr != order.ptr) @memcpy(order, src_order);
}

fn hostPrepareExpPrefix(row: []const f32, order: []const u32, temperature: f32, exp_prefix: []f64) void {
    const inv_t: f32 = if (validTemperature(temperature)) 1.0 / temperature else 1.0;
    const val = struct {
        fn get(r: []const f32, it: f32, i: u32) f32 {
            const v = r[i] * it;
            return if (v == v) @min(v, std.math.floatMax(f32)) else -std.math.inf(f32);
        }
    }.get;
    exp_prefix[0] = 0;
    const m = val(row, inv_t, order[0]);
    if (m > -std.math.inf(f32)) {
        for (order, 0..) |i, k| exp_prefix[k + 1] = exp_prefix[k] + @exp(@as(f64, val(row, inv_t, i)) - m);
    } else {
        for (order, 0..) |_, k| exp_prefix[k + 1] = 0;
    }
}

/// Fallback when every scaled value in `row` is `-inf` or `NaN` (`SD_FALLBACK` on the host):
/// highest raw finite logit (low-id tie), else lowest non-`-inf` id so an explicitly suppressed
/// (`-inf`) id 0 is never chosen while an unsuppressed token exists; returns 0 only if all `-inf`.
fn hostFallbackId(row: []const f32) u32 {
    var best_raw: f32 = -std.math.inf(f32);
    var best_fin: ?u32 = null;
    var first_nan: ?u32 = null;
    for (row, 0..) |raw, idx| {
        const i: u32 = @intCast(idx);
        if (raw == raw) {
            if (raw > -std.math.inf(f32) and (best_fin == null or raw > best_raw)) {
                best_raw = raw;
                best_fin = i;
            }
        } else if (first_nan == null) {
            first_nan = i;
        }
    }
    return best_fin orelse first_nan orelse 0;
}

fn hostGreedyDraw(row: []const f32, order: []const u32) HostDraw {
    if (order.len == 0) return .{ .id = 0, .second = null, .gap = std.math.inf(f32), .nucleus_margin = std.math.inf(f64), .kept = 0 };
    const top = order[0];
    const top_v = row[top];
    const m = if (top_v == top_v) @min(top_v, std.math.floatMax(f32)) else -std.math.inf(f32);
    if (!(m > -std.math.inf(f32))) {
        return .{ .id = hostFallbackId(row), .second = null, .gap = std.math.inf(f32), .nucleus_margin = std.math.inf(f64), .kept = 1 };
    }
    var runner: ?u32 = null;
    var gap: f32 = std.math.inf(f32);
    if (order.len > 1) {
        const sec = order[1];
        const sec_v = row[sec];
        const sv = if (sec_v == sec_v) @min(sec_v, std.math.floatMax(f32)) else -std.math.inf(f32);
        if (sv > -std.math.inf(f32)) {
            runner = sec;
            gap = m - sv;
        }
    }
    return .{ .id = top, .second = runner, .gap = gap, .nucleus_margin = std.math.inf(f64), .kept = 1 };
}

fn hostDrawSortedCached(row: []const f32, order: []const u32, exp_prefix: []const f64, temperature: f32, top_p: f32, top_k: u32, min_p: f32, key: [2]u32) HostDraw {
    if (!validTemperature(temperature)) return hostGreedyDraw(row, order);
    const inv_t: f32 = 1.0 / temperature;
    const val = struct {
        fn get(r: []const f32, it: f32, i: u32) f32 {
            const v = r[i] * it;
            return if (v == v) @min(v, std.math.floatMax(f32)) else -std.math.inf(f32);
        }
    }.get;
    var kept: usize = if (top_k > 0 and top_k < row.len) top_k else row.len;
    var margin: f64 = std.math.inf(f64);
    const m = val(row, inv_t, order[0]);
    if (kept > 1 and top_p < 1.0 and m > -std.math.inf(f32)) {
        const z: f64 = exp_prefix[kept];
        const pz = @as(f64, @max(top_p, std.math.floatMin(f32))) * z;
        var above: f64 = 0;
        var n: usize = 0;
        for (order[0..kept], 0..) |_, k| {
            // The top one is kept whatever the threshold: it has no call to be close on.
            if (n > 0 or above > 0) margin = @min(margin, @abs(above - pz) / z);
            if (above < pz) n += 1;
            above = exp_prefix[k + 1];
        }
        kept = n;
    }
    const q = effectiveMinP(min_p);
    if (kept > 1 and q > 0 and m > -std.math.inf(f32)) {
        const lmp: f32 = @log(q);
        var n: usize = 0;
        while (n < kept and val(row, inv_t, order[n]) - m >= lmp) n += 1;
        kept = n;
    }
    var best: f32 = -std.math.inf(f32);
    var second: f32 = -std.math.inf(f32);
    var id: ?u32 = null;
    var runner: ?u32 = null;
    for (order[0..kept]) |i| {
        const v = val(row, inv_t, i);
        if (!(v > -std.math.inf(f32))) continue;
        const sc = v + gumbel(i, key);
        if (id == null or sc > best or (sc == best and i < id.?)) {
            second = best;
            runner = id;
            best = sc;
            id = i;
        } else if (runner == null or sc > second) {
            second = sc;
            runner = i;
        }
    }
    return .{ .id = id orelse hostFallbackId(row), .second = runner, .gap = best - second, .nucleus_margin = margin, .kept = kept };
}

fn hostDrawSorted(row: []const f32, order: []const u32, temperature: f32, top_p: f32, top_k: u32, min_p: f32, key: [2]u32) HostDraw {
    if (!validTemperature(temperature)) return hostGreedyDraw(row, order);
    const inv_t: f32 = 1.0 / temperature;
    const val = struct {
        fn get(r: []const f32, it: f32, i: u32) f32 {
            const v = r[i] * it;
            return if (v == v) @min(v, std.math.floatMax(f32)) else -std.math.inf(f32);
        }
    }.get;
    var kept: usize = if (top_k > 0 and top_k < row.len) top_k else row.len;
    var margin: f64 = std.math.inf(f64);
    const m = val(row, inv_t, order[0]);
    if (kept > 1 and top_p < 1.0 and m > -std.math.inf(f32)) {
        var z: f64 = 0;
        for (order[0..kept]) |i| z += @exp(@as(f64, val(row, inv_t, i)) - m);
        const pz = @as(f64, @max(top_p, std.math.floatMin(f32))) * z;
        var above: f64 = 0;
        var n: usize = 0;
        for (order[0..kept]) |i| {
            // The top one is kept whatever the threshold: it has no call to be close on.
            if (n > 0 or above > 0) margin = @min(margin, @abs(above - pz) / z);
            if (above < pz) n += 1;
            above += @exp(@as(f64, val(row, inv_t, i)) - m);
        }
        kept = n;
    }
    const q = effectiveMinP(min_p);
    if (kept > 1 and q > 0 and m > -std.math.inf(f32)) {
        const lmp: f32 = @log(q);
        var n: usize = 0;
        while (n < kept and val(row, inv_t, order[n]) - m >= lmp) n += 1;
        kept = n;
    }
    var best: f32 = -std.math.inf(f32);
    var second: f32 = -std.math.inf(f32);
    var id: ?u32 = null;
    var runner: ?u32 = null;
    for (order[0..kept]) |i| {
        const v = val(row, inv_t, i);
        if (!(v > -std.math.inf(f32))) continue;
        const sc = v + gumbel(i, key);
        if (id == null or sc > best or (sc == best and i < id.?)) {
            second = best;
            runner = id;
            best = sc;
            id = i;
        } else if (runner == null or sc > second) {
            second = sc;
            runner = i;
        }
    }
    return .{ .id = id orelse hostFallbackId(row), .second = runner, .gap = best - second, .nucleus_margin = margin, .kept = kept };
}

/// The rule on the host: `row` is the logits as f32, `order` is scratch of the row's length.
pub fn hostDraw(row: []const f32, order: []u32, temperature: f32, top_p: f32, top_k: u32, min_p: f32, key: [2]u32) HostDraw {
    hostSortOrder(row, order, temperature);
    return hostDrawSorted(row, order, temperature, top_p, top_k, min_p, key);
}

const testing = std.testing;

/// Deterministic test logits: a few high ids over a wide floor, rounded to bf16 when `ties` (equal values at the top).
/// An odd seed adds a head 20 nats over the floor that falls a third of a nat a rank, as a model's row does.
fn testRow(out: []f32, seed: u64, ties: bool) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (out) |*x| x.* = r.floatNorm(f32) * 2.5 + (if (r.uintLessThan(u32, 200) == 0) @as(f32, 9.0) else 0.0);
    if (seed % 2 == 1) for (0..60) |rank| {
        out[(rank * 67 + seed) % out.len] = 30.0 - @as(f32, @floatFromInt(rank)) / 3.0;
    };
    if (ties) for (out) |*x| {
        x.* = @bitCast(@as(u32, @bitCast(x.*)) & 0xFFFF_0000);
    };
}

/// Rows a test's draws sent down each route, by filter: none, top-k, the nucleus, both.
var test_routes: [4][3]usize = @splat(@splat(0));

fn drawHost(a: std.mem.Allocator, s: mlx.mlx_stream, flat: []const f32, n_rows: usize, vocab: usize, dtype: mlx.mlx_dtype, temperature: f32, top_p: f32, top_k: u32, min_p: f32, keys: []const [2]u32) ![]u32 {
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const f32_arr = try mlx.newData(flat.ptr, &[_]c_int{ @intCast(n_rows), @intCast(vocab) }, .float32);
    defer _ = mlx.mlx_array_free(f32_arr);
    var typed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(typed);
    try mlx.check(mlx.mlx_astype(&typed, f32_arr, dtype, s));
    const both = try routed(typed, temperature, top_p, top_k, min_p, keys, s);
    const drawn = both.tok;
    defer _ = mlx.mlx_array_free(drawn);
    defer _ = mlx.mlx_array_free(both.route);
    try mlx.check(mlx.mlx_array_eval(drawn));
    try mlx.check(mlx.mlx_array_eval(both.route));
    const filter = @as(usize, @intFromBool(top_k > 0 and top_k < vocab)) | @as(usize, @intFromBool(top_p < 1.0)) << 1;
    for ((mlx.mlx_array_data_uint32(both.route) orelse return error.TestUnexpectedResult)[0..n_rows]) |r| test_routes[filter][r] += 1;
    const out = try a.alloc(u32, n_rows);
    const data = mlx.mlx_array_data_uint32(drawn) orelse return error.TestUnexpectedResult;
    @memcpy(out, data[0..n_rows]);
    return out;
}

test "sampler draw: the kernel draws what the rule draws, at every filter, with and without ties" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const a = testing.allocator;
    const vocab = 4099;
    const n_rows = 5;
    const flat = try a.alloc(f32, n_rows * vocab);
    defer a.free(flat);
    const orders = try a.alloc(u32, n_rows * vocab);
    defer a.free(orders);
    var checked: usize = 0;
    var close: usize = 0;
    test_routes = @splat(@splat(0));
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    for ([_]bool{ true, false }) |own| for ([_]bool{ false, true }) |ties| {
        const s = if (own) mlx.engine.stream() else mlx.gpuStream();
        for (0..n_rows) |r| testRow(flat[r * vocab ..][0..vocab], 0x5a17 + r + @as(u64, @intFromBool(ties)) * 100, ties);
        for ([_]f32{ 0.7, 1.0, 1.4 }) |temperature| {
            for (0..n_rows) |r| hostSortOrder(flat[r * vocab ..][0..vocab], orders[r * vocab ..][0..vocab], temperature);
            for ([_]u32{ 0, 1, 5, 40, 4098, 4099, 9000 }) |top_k| for ([_]f32{ 1.0, 0.95, 0.5, 0.0 }) |top_p| {
                var keys: [n_rows][2]u32 = undefined;
                for (&keys, 0..) |*k, r| k.* = .{ @intCast(0x9000 + r * 7 + top_k), @intCast(0x1234 + r) };
                const got = try drawHost(a, s, flat, n_rows, vocab, if (ties) .bfloat16 else .float32, temperature, top_p, top_k, 0, &keys);
                defer a.free(got);
                for (got, 0..) |g, r| {
                    const want = hostDrawSorted(flat[r * vocab ..][0..vocab], orders[r * vocab ..][0..vocab], temperature, top_p, top_k, 0, keys[r]);
                    // A call the two float orders can make differently is not a verdict: the nucleus within 1e-5 of the
                    // kept mass of its threshold, or two scores within 1e-4.
                    if (want.nucleus_margin < 1e-5) {
                        close += 1;
                        continue;
                    }
                    if (want.gap < 1e-4) {
                        close += 1;
                        try testing.expect(g == want.id or g == want.second.?);
                        continue;
                    }
                    try testing.expectEqual(want.id, g);
                    checked += 1;
                }
            };
        }
    };
    try testing.expect(checked > 20 * close);
    // Every route answered for some of them: an unfiltered row its own, each filter the shortlist and the descents.
    try testing.expect(test_routes[0][0] > 0);
    for (test_routes[1..]) |by_route| for (by_route[1..]) |seen| try testing.expect(seen > 0);
}

test "sampler draw: a row's draw is the same alone, beside other rows and at any place among them" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const vocab = 4099;
    const flat = try a.alloc(f32, max_rows * vocab);
    defer a.free(flat);
    for (0..max_rows) |r| testRow(flat[r * vocab ..][0..vocab], 0x77 + r, r % 2 == 0);
    var keys: [max_rows][2]u32 = undefined;
    for (&keys, 0..) |*k, r| k.* = .{ @intCast(31 * r + 5), @intCast(r ^ 0xabc) };
    const all = try drawHost(a, s, flat, max_rows, vocab, .float32, 0.8, 0.9, 40, 0, &keys);
    defer a.free(all);
    for (0..max_rows) |r| {
        const alone = try drawHost(a, s, flat[r * vocab ..][0..vocab], 1, vocab, .float32, 0.8, 0.9, 40, 0, keys[r .. r + 1]);
        defer a.free(alone);
        try testing.expectEqual(all[r], alone[0]);
    }
    // The same rows in reverse order, each with its own key.
    const rev = try a.alloc(f32, max_rows * vocab);
    defer a.free(rev);
    var rkeys: [max_rows][2]u32 = undefined;
    for (0..max_rows) |r| {
        @memcpy(rev[r * vocab ..][0..vocab], flat[(max_rows - 1 - r) * vocab ..][0..vocab]);
        rkeys[r] = keys[max_rows - 1 - r];
    }
    const back = try drawHost(a, s, rev, max_rows, vocab, .float32, 0.8, 0.9, 40, 0, &rkeys);
    defer a.free(back);
    for (0..max_rows) |r| try testing.expectEqual(all[max_rows - 1 - r], back[r]);
}

test "sampler draw: an id at -inf is never drawn, one at +inf always is, top-k 1 and a zero nucleus are the lowest top id, and no finite value draws id 0" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const vocab = 2500;
    const row = try a.alloc(f32, vocab);
    defer a.free(row);
    @memset(row, 1.5);
    // Every id ties: the lowest wins under top-k 1 and under a zero nucleus, whatever the key.
    for ([_][2]u32{ .{ 1, 2 }, .{ 77, 0 }, .{ 0xffff_ffff, 9 } }) |key| {
        for ([_]struct { k: u32, p: f32 }{ .{ .k = 1, .p = 1.0 }, .{ .k = 0, .p = 0.0 }, .{ .k = 7, .p = 0.0 } }) |f| {
            const got = try drawHost(a, s, row, 1, vocab, .bfloat16, 1.0, f.p, f.k, 0, &.{key});
            defer a.free(got);
            try testing.expectEqual(@as(u32, 0), got[0]);
        }
    }
    // Only ids 1700 and 2400 are finite: every draw is one of them, and both are drawn over a few keys.
    @memset(row, -std.math.inf(f32));
    row[1700] = 0.25;
    row[2400] = 0.5;
    var seen = [2]usize{ 0, 0 };
    for (0..64) |i| {
        const got = try drawHost(a, s, row, 1, vocab, .float32, 1.0, 1.0, 0, 0, &.{.{ @intCast(i), 3 }});
        defer a.free(got);
        try testing.expect(got[0] == 1700 or got[0] == 2400);
        seen[@intFromBool(got[0] == 2400)] += 1;
    }
    try testing.expect(seen[0] > 8 and seen[1] > 8);
    @memset(row, -std.math.inf(f32));
    const none = try drawHost(a, s, row, 1, vocab, .float32, 1.0, 0.9, 5, 0, &.{.{ 4, 4 }});
    defer a.free(none);
    try testing.expectEqual(@as(u32, 0), none[0]);
    // One id at +inf, over a floor or alone among -inf: the kernel and the rule draw it under every filter.
    const order = try a.alloc(u32, vocab);
    defer a.free(order);
    for ([_]bool{ false, true }) |alone| {
        testRow(row, 0x1f1f, false);
        if (alone) @memset(row, -std.math.inf(f32));
        row[1234] = std.math.inf(f32);
        for ([_]u32{ 0, 1, 7, vocab }) |top_k| for ([_]f32{ 1.0, 0.9, 1e-6, 0.0, 1e-45 }) |top_p| for ([_]f32{ 0.01, 1.0 }) |temperature| {
            const key: [2]u32 = .{ top_k + 5, @bitCast(top_p) };
            const got = try drawHost(a, s, row, 1, vocab, .float32, temperature, top_p, top_k, 0, &.{key});
            defer a.free(got);
            try testing.expectEqual(@as(u32, 1234), got[0]);
            try testing.expectEqual(@as(u32, 1234), hostDraw(row, order, temperature, top_p, top_k, 0, key).id);
        };
    }
}

test "sampler draw: a repeat penalty that pushes a seen id to +inf draws that id at every filter" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const seen_penalty = @import("seen_penalty.zig");
    const vocab = 3000;
    const row = try a.alloc(f32, vocab);
    defer a.free(row);
    testRow(row, 0x2e2e, false);
    row[777] = 5.0;
    // The API takes any repeat penalty in (0, 10]: a seen positive logit divided by 1e-38 is past the largest float.
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const logits = mlx.mlx_array_new_data(row.ptr, &[_]c_int{ 1, vocab }, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);
    const counts = try seen_penalty.buildCounts(a, &.{777}, vocab);
    defer _ = mlx.mlx_array_free(counts);
    var penalized = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(penalized);
    try seen_penalty.apply(&penalized, logits, counts, .{ .repeat = 1e-38 }, s);
    try mlx.check(mlx.mlx_array_eval(penalized));
    try testing.expect(std.math.isPositiveInf((mlx.mlx_array_data_float32(penalized) orelse return error.TestUnexpectedResult)[777]));
    for ([_]u32{ 0, 1, 40 }) |top_k| for ([_]f32{ 1.0, 0.9, 0.0, 1e-45 }) |top_p| {
        const drawn = try rows(penalized, 0.8, top_p, top_k, 0, &.{.{ top_k, 3 }}, s);
        defer _ = mlx.mlx_array_free(drawn);
        try mlx.check(mlx.mlx_array_eval(drawn));
        try testing.expectEqual(@as(u32, 777), (mlx.mlx_array_data_uint32(drawn) orelse return error.TestUnexpectedResult)[0]);
    };
}

test "sampler draw: at the edges of width, row count, special values and filters the kernel draws what the rule draws" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const inf = std.math.inf(f32);
    var checked: usize = 0;
    var close: usize = 0;
    for ([_]usize{ 1, 33, 1025, 5000 }) |vocab| {
        for ([_]usize{ 1, 16 }) |n_rows| {
            const orders = try a.alloc(u32, n_rows * vocab);
            defer a.free(orders);
            const flat = try a.alloc(f32, n_rows * vocab);
            defer a.free(flat);
            // A floor, ties, flat, one finite id, two, NaN holes, one +inf, values near the float range's end.
            for (0..8) |pat| {
                for (0..n_rows) |r| {
                    const row = flat[r * vocab ..][0..vocab];
                    testRow(row, 0x1000 + r * 13 + vocab + pat, pat == 1);
                    switch (pat) {
                        2 => @memset(row, 0.5),
                        3, 4 => {
                            @memset(row, -inf);
                            row[(r * 7) % vocab] = 1.0;
                            if (pat == 4) row[(r * 7 + 1) % vocab] = 1.0;
                        },
                        5 => for (row, 0..) |*x, i| {
                            if (i % 3 == 0) x.* = std.math.nan(f32);
                        },
                        6 => row[(r * 11) % vocab] = inf,
                        7 => for (row) |*x| {
                            x.* *= 1e30;
                        },
                        else => {},
                    }
                }
                for ([_]f32{ 0.7, 100.0 }) |temperature| {
                    for (0..n_rows) |r| hostSortOrder(flat[r * vocab ..][0..vocab], orders[r * vocab ..][0..vocab], temperature);
                    for ([_]u32{ 0, 1, @intCast(vocab) }) |top_k| for ([_]f32{ 1.0, 0.9, 0.0, 1e-45 }) |top_p| {
                        var keys: [16][2]u32 = undefined;
                        for (keys[0..n_rows], 0..) |*k, r| k.* = .{ @intCast(0x77 + r * 3 + top_k), @intCast(0x99 + r + vocab) };
                        const got = try drawHost(a, s, flat, n_rows, vocab, .float32, temperature, top_p, top_k, 0, keys[0..n_rows]);
                        defer a.free(got);
                        for (got, 0..) |g, r| {
                            const want = hostDrawSorted(flat[r * vocab ..][0..vocab], orders[r * vocab ..][0..vocab], temperature, top_p, top_k, 0, keys[r]);
                            if (pat == 6) {
                                try testing.expectEqual(@as(u32, @intCast((r * 11) % vocab)), g);
                                try testing.expectEqual(g, want.id);
                                continue;
                            }
                            // As in the sweep above: a call the two float orders can make differently is not a verdict,
                            // but a single finite id is drawn whatever the margins.
                            if (want.nucleus_margin < 1e-5 or want.gap < 1e-4) {
                                close += 1;
                                if (pat == 3) try testing.expectEqual(@as(u32, @intCast((r * 7) % vocab)), g);
                                if (want.nucleus_margin >= 1e-5) try testing.expect(g == want.id or g == want.second.?);
                                continue;
                            }
                            try testing.expectEqual(want.id, g);
                            checked += 1;
                        }
                    };
                }
            }
        }
    }
    try testing.expect(checked > 4 * close);
}

test "sampler draw: at served vocabularies, over a plateau and a slope, the kernel draws what the rule draws" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    var checked: usize = 0;
    var close: usize = 0;
    test_routes = @splat(@splat(0));
    for ([_]usize{ 65537, 129280 }) |vocab| {
        const n_rows = 4;
        const orders = try a.alloc(u32, n_rows * vocab);
        defer a.free(orders);
        const flat = try a.alloc(f32, n_rows * vocab);
        defer a.free(flat);
        const views = try a.alloc(f32, n_rows * vocab);
        defer a.free(views);
        const exp_prefixes = try a.alloc(f64, n_rows * (vocab + 1));
        defer a.free(exp_prefixes);
        for (0..5) |pat| {
            for (0..n_rows) |r| {
                const row = flat[r * vocab ..][0..vocab];
                testRow(row, 0x500 + r * 17 + pat * 3 + 1, pat == 1);
                switch (pat) {
                    2 => @memset(row, 2.25),
                    // A plateau of equal ids over a floor, and a slope of many ids within a few nats.
                    3 => for (row, 0..) |*x, i| {
                        x.* = if (i % 43 == 0) 5.0 else -3.0;
                    },
                    4 => for (row, 0..) |*x, i| {
                        x.* = -@as(f32, @floatFromInt(i % 977)) * 0.004 + @as(f32, @floatFromInt(r));
                    },
                    else => {},
                }
            }
            for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dtype| {
                const PrepCtx = struct {
                    dtype: mlx.mlx_dtype,
                    vocab: usize,
                    flat: []const f32,
                    views: []f32,
                    orders: []u32,
                    exp_prefixes: []f64,
                    fn run(ctx: *const @This(), r: usize) void {
                        const view = ctx.views[r * ctx.vocab ..][0..ctx.vocab];
                        // The rule reads what the kernel reads: the row rounded to the dtype, to nearest even.
                        for (view, ctx.flat[r * ctx.vocab ..][0..ctx.vocab]) |*o, x| {
                            const u: u32 = @bitCast(x);
                            o.* = if (ctx.dtype == .bfloat16) @bitCast((u +% 0x7FFF +% ((u >> 16) & 1)) & 0xFFFF_0000) else x;
                        }
                        hostSortOrder(view, ctx.orders[r * ctx.vocab ..][0..ctx.vocab], 1.0);
                        hostPrepareExpPrefix(view, ctx.orders[r * ctx.vocab ..][0..ctx.vocab], 1.0, ctx.exp_prefixes[r * (ctx.vocab + 1) ..][0 .. ctx.vocab + 1]);
                    }
                };
                const prep_ctx = PrepCtx{
                    .dtype = dtype,
                    .vocab = vocab,
                    .flat = flat,
                    .views = views,
                    .orders = orders,
                    .exp_prefixes = exp_prefixes,
                };
                var prep_threads: [n_rows]std.Thread = undefined;
                var prep_spawned: usize = 0;
                for (0..n_rows) |r| {
                    prep_threads[prep_spawned] = std.Thread.spawn(.{}, PrepCtx.run, .{ &prep_ctx, r }) catch {
                        PrepCtx.run(&prep_ctx, r);
                        continue;
                    };
                    prep_spawned += 1;
                }
                for (prep_threads[0..prep_spawned]) |th| th.join();
                {
                    const scope = mlx.engine.enter(s);
                    defer scope.end();
                    const f32_arr = try mlx.newData(flat.ptr, &[_]c_int{ @intCast(n_rows), @intCast(vocab) }, .float32);
                    defer _ = mlx.mlx_array_free(f32_arr);
                    var typed = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(typed);
                    try mlx.check(mlx.mlx_astype(&typed, f32_arr, dtype, s));
                    const eval_vec = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(eval_vec);
                    var toks: [12]mlx.mlx_array = undefined;
                    var routes: [12]mlx.mlx_array = undefined;
                    var combo_keys: [12][n_rows][2]u32 = undefined;
                    var ci: usize = 0;
                    defer for (0..ci) |k_idx| {
                        _ = mlx.mlx_array_free(toks[k_idx]);
                        _ = mlx.mlx_array_free(routes[k_idx]);
                    };
                    for ([_]u32{ 0, 1, 1025, 60000 }) |top_k| for ([_]f32{ 1.0, 0.99, 0.3 }) |top_p| {
                        for (&combo_keys[ci], 0..) |*k, r| k.* = .{ @intCast(0x11 + r * 5 + top_k), @intCast(0x23 + r + vocab) };
                        const both = try routed(typed, 1.0, top_p, top_k, 0, &combo_keys[ci], s);
                        toks[ci] = both.tok;
                        routes[ci] = both.route;
                        ci += 1;
                        try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, both.tok));
                        try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, both.route));
                    };
                    try mlx.check(mlx.mlx_eval(eval_vec));
                    var check_i: usize = 0;
                    for ([_]u32{ 0, 1, 1025, 60000 }) |top_k| for ([_]f32{ 1.0, 0.99, 0.3 }) |top_p| {
                        const filter = @as(usize, @intFromBool(top_k > 0 and top_k < vocab)) | @as(usize, @intFromBool(top_p < 1.0)) << 1;
                        for ((mlx.mlx_array_data_uint32(routes[check_i]) orelse return error.TestUnexpectedResult)[0..n_rows]) |r| test_routes[filter][r] += 1;
                        const data = mlx.mlx_array_data_uint32(toks[check_i]) orelse return error.TestUnexpectedResult;
                        for (0..n_rows) |r| {
                            const g = data[r];
                            const want = hostDrawSortedCached(views[r * vocab ..][0..vocab], orders[r * vocab ..][0..vocab], exp_prefixes[r * (vocab + 1) ..][0 .. vocab + 1], 1.0, top_p, top_k, 0, combo_keys[check_i][r]);
                            if (want.nucleus_margin < 1e-4 or want.gap < 1e-3) {
                                close += 1;
                                continue;
                            }
                            try testing.expectEqual(want.id, g);
                            checked += 1;
                        }
                        check_i += 1;
                    };
                }
            }
        }
    }
    // A slope and a plateau make many close calls: about one row in four.
    try testing.expect(checked > 2 * close);
    // Both routes answered for a filtered row.
    for (test_routes[1..]) |by_route| for (by_route[1..]) |seen| try testing.expect(seen > 0);
}

test "sampler draw: over many keys the kept ids come out at their share of the kept mass" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const vocab = 3000;
    const draws = 16 * 250;
    const flat = try a.alloc(f32, max_rows * vocab);
    defer a.free(flat);
    for (0..max_rows) |r| {
        const row = flat[r * vocab ..][0..vocab];
        @memset(row, -4.0);
        row[11] = 2.0;
        row[1200] = 1.0;
        row[2999] = 0.0;
        row[5] = -1.0;
    }
    // top-k 3 at temperature 1: the shares are e^2 : e^1 : e^0.
    const ids = [3]u32{ 11, 1200, 2999 };
    var counts = [3]f64{ 0, 0, 0 };
    var keys: [max_rows][2]u32 = undefined;
    var call: u32 = 0;
    while (call < draws / max_rows) : (call += 1) {
        for (&keys, 0..) |*k, r| k.* = .{ call * 16 + @as(u32, @intCast(r)), 0xfeed };
        const got = try drawHost(a, s, flat, max_rows, vocab, .float32, 1.0, 1.0, 3, 0, &keys);
        defer a.free(got);
        for (got) |g| {
            const which = std.mem.indexOfScalar(u32, &ids, g) orelse return error.TestUnexpectedResult;
            counts[which] += 1;
        }
    }
    const z = @exp(2.0) + @exp(1.0) + 1.0;
    for ([_]f64{ @exp(2.0) / z, @exp(1.0) / z, 1.0 / z }, counts) |p, c| {
        const sigma = @sqrt(p * (1 - p) / @as(f64, draws));
        try testing.expect(@abs(c / @as(f64, draws) - p) < 4 * sigma);
    }
}

test "sampler draw: min_p keeps each id whose probability after temperature is at least min_p of the top one's, after top-k and the nucleus" {
    const a = testing.allocator;
    const inf = std.math.inf(f32);
    const row = [_]f32{ 3.0, 2.5, 1.0, 0.0, -1.0, 2.9, -inf, 2.0 };
    var order: [row.len]u32 = undefined;
    const Case = struct { temperature: f32, top_p: f32 = 1.0, top_k: u32 = 0, min_p: f32, kept: []const u32 };
    const cases = [_]Case{
        .{ .temperature = 1.0, .min_p = 0.5, .kept = &.{ 0, 5, 1 } },
        // Temperature first: at 2 the ratios flatten and id 7 clears the same min_p.
        .{ .temperature = 2.0, .min_p = 0.5, .kept = &.{ 0, 5, 1, 7 } },
        .{ .temperature = 1.0, .min_p = 0.0, .kept = &.{ 0, 5, 1, 7, 2, 3, 4, 6 } },
        .{ .temperature = 1.0, .min_p = 1.0, .kept = &.{0} },
        .{ .temperature = 1.0, .top_k = 2, .min_p = 0.5, .kept = &.{ 0, 5 } },
        .{ .temperature = 1.0, .top_p = 0.3, .min_p = 0.05, .kept = &.{0} },
        .{ .temperature = 1.0, .top_k = 6, .min_p = 0.05, .kept = &.{ 0, 5, 1, 7, 2 } },
    };
    for (cases) |c| {
        // The definition, in f64: p_i >= min_p * p_max over softmax(logit / temperature).
        var defined: usize = 0;
        for (row) |x| {
            const ratio = @exp((@as(f64, x) - 3.0) / c.temperature);
            if (ratio >= c.min_p and x > -inf) defined += 1;
        }
        const want = hostDraw(&row, &order, c.temperature, c.top_p, c.top_k, c.min_p, .{ 1, 2 });
        try testing.expectEqualSlices(u32, c.kept, order[0..want.kept]);
        if (c.top_k == 0 and c.top_p == 1.0 and c.min_p > 0) try testing.expectEqual(defined, want.kept);
    }

    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    for (cases) |c| {
        var seen: [row.len]bool = @splat(false);
        var key: u32 = 0;
        while (key < 256) : (key += 1) {
            const k: [2]u32 = .{ key, 0x51 };
            const got = try drawHost(a, s, &row, 1, row.len, .float32, c.temperature, c.top_p, c.top_k, c.min_p, &.{k});
            defer a.free(got);
            try testing.expect(std.mem.indexOfScalar(u32, c.kept, got[0]) != null);
            try testing.expectEqual(hostDraw(&row, &order, c.temperature, c.top_p, c.top_k, c.min_p, k).id, got[0]);
            seen[got[0]] = true;
        }
        // Under min_p every kept id holds at least 4% of the kept mass, so each comes out over the keys.
        if (c.min_p > 0) for (c.kept) |id| try testing.expect(seen[id]);
    }
}

test "sampler draw: under min_p the kernel draws what the rule draws on both routes, with and without ties" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const vocab = 4099;
    const n_rows = 5;
    const flat = try a.alloc(f32, n_rows * vocab);
    defer a.free(flat);
    const order = try a.alloc(u32, vocab);
    defer a.free(order);
    var checked: usize = 0;
    var close: usize = 0;
    test_routes = @splat(@splat(0));
    for ([_]bool{ false, true }) |ties| {
        for (0..n_rows) |r| testRow(flat[r * vocab ..][0..vocab], 0x6b1d + r + @as(u64, @intFromBool(ties)) * 100, ties);
        for ([_]f32{ 0.7, 1.4 }) |temperature| for ([_]u32{ 0, 5, 40 }) |top_k| for ([_]f32{ 1.0, 0.9 }) |top_p| for ([_]f32{ 0.02, 0.3, 1.0 }) |min_p| {
            var keys: [n_rows][2]u32 = undefined;
            for (&keys, 0..) |*k, r| k.* = .{ @intCast(0x3000 + r * 7 + top_k), @intCast(0x77 + r) };
            const got = try drawHost(a, s, flat, n_rows, vocab, if (ties) .bfloat16 else .float32, temperature, top_p, top_k, min_p, &keys);
            defer a.free(got);
            for (got, 0..) |g, r| {
                const want = hostDraw(flat[r * vocab ..][0..vocab], order, temperature, top_p, top_k, min_p, keys[r]);
                if (want.nucleus_margin < 1e-5 or want.gap < 1e-4) {
                    close += 1;
                    if (want.nucleus_margin >= 1e-5) try testing.expect(g == want.id or g == want.second.?);
                    continue;
                }
                try testing.expectEqual(want.id, g);
                checked += 1;
            }
        };
    }
    try testing.expect(checked > 20 * close);
    var by_route = [3]usize{ 0, 0, 0 };
    for (test_routes[1..]) |row_routes| for (row_routes, 0..) |seen, r| {
        by_route[r] += seen;
    };
    try testing.expect(by_route[1] > 0 and by_route[2] > 0);
}

/// The inverse of `mix`: each of its steps is a bijection of u32.
fn unmix(h0: u32) u32 {
    const inv = struct {
        fn of(comptime a: u32) u32 {
            var x: u32 = a;
            for (0..5) |_| x *%= 2 -% a *% x;
            return x;
        }
    };
    var h = h0;
    h ^= h >> 16;
    h *%= comptime inv.of(0x846C_A68B);
    h ^= (h >> 15) ^ (h >> 30);
    h *%= comptime inv.of(0x7FEB_352D);
    h ^= h >> 16;
    return h;
}

/// A key under which id `id`'s hash is `hash`.
fn keyHashing(id: u32, hash: u32) [2]u32 {
    const k1: u32 = 0x1234_5678;
    return .{ unmix(unmix(hash) -% k1) -% id *% 0x9E37_79B1, k1 };
}

test "sampler draw: an id's noise is finite at both ends of its hash" {
    try testing.expectEqual(@as(u32, 0xDEAD_BEEF), mix(unmix(0xDEAD_BEEF)));
    for ([_]u32{ 0, 1, 0x00FF_FFFF, 0x7FFF_FFFF, 0xFFFF_FE00, 0xFFFF_FF00, 0xFFFF_FFFF }) |hash| {
        const g = gumbel(2000, keyHashing(2000, hash));
        try testing.expect(std.math.isFinite(g));
        // The largest noise is far under the gap between a likely id and a negligible one.
        try testing.expect(g < 17.0 and g > -3.0);
    }
}

test "sampler draw: a key that maxes a negligible id's hash still draws the likely id, on the host and in the kernel" {
    const a = testing.allocator;
    const vocab = 4099;
    const row = try a.alloc(f32, vocab);
    defer a.free(row);
    const order = try a.alloc(u32, vocab);
    defer a.free(order);
    // Id 7 holds all but 4098 * e^-30 of the mass.
    @memset(row, -20.0);
    row[7] = 10.0;
    const key = keyHashing(2000, 0xFFFF_FFFF);
    try testing.expectEqual(@as(u32, 7), hostDraw(row, order, 1.0, 1.0, 0, 0, key).id);

    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dtype| {
        const got = try drawHost(a, mlx.engine.stream(), row, 1, vocab, dtype, 1.0, 1.0, 0, 0, &.{key});
        defer a.free(got);
        try testing.expectEqual(@as(u32, 7), got[0]);
    }
}

test "sampler draw: at a served vocabulary an unfiltered row never draws an id of negligible mass" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const vocab = 129_280;
    const flat = try a.alloc(f32, max_rows * vocab);
    defer a.free(flat);
    // Each row's one likely id holds all but 129,279 * e^-40 of its mass.
    @memset(flat, -30.0);
    for (0..max_rows) |r| flat[r * vocab + 1000 * r + 3] = 10.0;
    var keys: [max_rows][2]u32 = undefined;
    var call: u32 = 0;
    while (call < 96) : (call += 1) {
        for (&keys, 0..) |*k, r| k.* = .{ call * 16 + @as(u32, @intCast(r)), 0xc0de };
        const got = try drawHost(a, s, flat, max_rows, vocab, .float32, 1.0, 1.0, 0, 0, &keys);
        defer a.free(got);
        for (got, 0..) |g, r| try testing.expectEqual(@as(u32, @intCast(1000 * r + 3)), g);
    }
}

test "sampler draw: at every thread rung the kernel draws what the rule draws, and a refused rung is left for the process" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const a = testing.allocator;
    const was = mlx.engine.isEnabled();
    _ = mlx.engine.setEnabled(true);
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const st = ladder_cell.get();
    const saved = st.ladder;
    defer st.ladder = saved;
    defer st.grant_for_test = std.math.maxInt(usize);
    const vocab = 9000;
    const n_rows = 4;
    const flat = try a.alloc(f32, n_rows * vocab);
    defer a.free(flat);
    const order = try a.alloc(u32, vocab);
    defer a.free(order);
    // The chip's own grant bounds the simulated one: an M1 refuses this kernel 1024 threads.
    for (0..n_rows) |r| testRow(flat[r * vocab ..][0..vocab], 0xc0de + r, false);
    st.ladder.at = 0;
    {
        var probe_keys: [n_rows][2]u32 = undefined;
        for (&probe_keys, 0..) |*k, r| k.* = .{ @intCast(r), 1 };
        a.free(try drawHost(a, s, flat, n_rows, vocab, .float32, 0.9, 1.0, 0, 0, &probe_keys));
    }
    const chip = st.ladder.threads();
    var checked: usize = 0;
    for ([_]usize{ 1024, 512, 256 }) |grant| {
        st.ladder.at = 0;
        st.grant_for_test = grant;
        const want_rung: u32 = @intCast(@min(grant, chip));
        for ([_]bool{ false, true }) |ties| {
            for (0..n_rows) |r| testRow(flat[r * vocab ..][0..vocab], 0xc0de + r, ties);
            for ([_][2]f32{ .{ 1.0, 0 }, .{ 0.9, 0 }, .{ 1.0, 5 }, .{ 0.95, 40 }, .{ 0.5, 3000 }, .{ 1.0, 8999 } }) |f| {
                const top_p = f[0];
                const top_k: u32 = @intFromFloat(f[1]);
                var keys: [n_rows][2]u32 = undefined;
                for (&keys, 0..) |*k, r| k.* = .{ @intCast(0x4000 + r * 3 + top_k), @intCast(0x77 + r) };
                const got = try drawHost(a, s, flat, n_rows, vocab, .float32, 0.9, top_p, top_k, 0, &keys);
                defer a.free(got);
                try testing.expectEqual(want_rung, st.ladder.threads());
                for (got, 0..) |g, r| {
                    const want = hostDraw(flat[r * vocab ..][0..vocab], order, 0.9, top_p, top_k, 0, keys[r]);
                    if (want.nucleus_margin < 1e-5) continue;
                    if (want.gap < 1e-4) {
                        try testing.expect(g == want.id or g == want.second.?);
                        continue;
                    }
                    try testing.expectEqual(want.id, g);
                    checked += 1;
                }
            }
        }
    }
    try testing.expect(checked > 100);
}

test "sampler draw: a GPU that refuses every rung gets the refusal by name, and the ladder stays on its last rung" {
    try mlx.requireGpu();
    const st = ladder_cell.get();
    const saved = st.ladder;
    defer st.ladder = saved;
    defer st.grant_for_test = std.math.maxInt(usize);
    st.ladder.at = 0;
    st.grant_for_test = 0;
    const flat = [_]f32{ 1, 2, 3, 4 };
    const logits = mlx.mlx_array_new_data(&flat, &[_]c_int{ 1, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);
    const keys = [_][2]u32{.{ 1, 2 }};
    try expectError(error.SamplerDrawGroupRefused, routed(logits, 1.0, 1.0, 0, 0, &keys, mlx.gpuStream()));
    try testing.expectEqual(@as(u32, 256), st.ladder.threads());
}

test "metal_keys: floatKey canonicalizes signed zero and respects NanPolicy" {
    try testing.expectEqual(metal_keys.floatKey(@as(f32, 0.0), .nan_high), metal_keys.floatKey(@as(f32, -0.0), .nan_high));
    try testing.expectEqual(metal_keys.floatKey(@as(f32, 0.0), .preserve), metal_keys.floatKey(@as(f32, -0.0), .preserve));
    const pos_nan: f32 = @bitCast(@as(u32, 0x7fc0_0000));
    const neg_nan: f32 = @bitCast(@as(u32, 0xffc0_0000));
    try testing.expectEqual(@as(u32, 0xffff_ffff), metal_keys.floatKey(pos_nan, .nan_high));
    try testing.expectEqual(@as(u32, 0xffff_ffff), metal_keys.floatKey(neg_nan, .nan_high));
    try testing.expect(metal_keys.floatKey(std.math.inf(f32), .nan_high) < metal_keys.floatKey(pos_nan, .nan_high));
    try testing.expect(metal_keys.floatKey(-std.math.inf(f32), .nan_high) < metal_keys.floatKey(@as(f32, -1.0), .nan_high));
    try testing.expect(metal_keys.floatKey(@as(f32, -1.0), .nan_high) < metal_keys.floatKey(@as(f32, -0.0), .nan_high));
    try testing.expect(metal_keys.floatKey(@as(f32, 0.0), .nan_high) < metal_keys.floatKey(@as(f32, 1.0), .nan_high));
}

test "sampler draw rejectionVerdict: Q == P accepts 100%, p==0/q==0/point-mass/bonus match exact rules, and mismatched Q recovers P on GPU" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const spec_commit = @import("spec_commit.zig");
    const random = @import("tensor/random.zig");
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    // 1. Q == P on flat 8-token vocab across 4 rows (3 drafts + 1 bonus): 100% acceptance, bonus == 7.
    {
        const V: usize = 8;
        const flat = [_]f32{ 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5 };
        const bonus = [_]f32{ -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, 10.0 };
        const v_data = flat ++ flat ++ flat ++ bonus;
        const d_data = flat ++ flat ++ flat;
        const v_arr = try mlx.newData(&v_data, &[_]c_int{ 4, V }, .float32);
        defer _ = mlx.mlx_array_free(v_arr);
        const d_arr = try mlx.newData(&d_data, &[_]c_int{ 3, V }, .float32);
        defer _ = mlx.mlx_array_free(d_arr);

        // Non-finite temperature (+inf) is rejected defensively before launch.
        const inf_keys = [_][6]u32{ .{ 1, 2, 3, 4, 5, 6 }, .{ 1, 2, 3, 4, 5, 6 }, .{ 1, 2, 3, 4, 5, 6 }, .{ 1, 2, 3, 4, 5, 6 } };
        try expectError(error.SamplerDrawUnsupported, rejectionVerdict(v_arr, d_arr, &.{ 0, 0, 0, 0 }, 3, std.math.inf(f32), 1.0, 0, 0, &inf_keys, s));

        for (0..32) |t| {
            const root: u64 = 0x7777_0000 + t;
            var d_ids = [_]u32{ 0, 0, 0, 0 };
            for (0..3) |k| d_ids[k] = try spec_commit.sampleFromLogits(a, &flat, null, .{ .temperature = 1.0, .top_p = 0.95 }, root, k);
            var keys: [4][6]u32 = undefined;
            for (0..4) |r| {
                const ak = random.drawKey(root ^ spec_commit.ACCEPT_DRAW_SALT, r);
                const rk = random.drawKey(root ^ spec_commit.RESIDUAL_DRAW_SALT, r);
                const bk = random.drawKey(root ^ spec_commit.BONUS_DRAW_SALT, r);
                keys[r] = .{ ak[0], ak[1], rk[0], rk[1], bk[0], bk[1] };
            }
            const out_arr = try rejectionVerdict(v_arr, d_arr, &d_ids, 3, 1.0, 0.95, 0, 0, &keys, s);
            defer _ = mlx.mlx_array_free(out_arr);
            try mlx.check(mlx.mlx_array_eval(out_arr));
            const res = try mlx.hostResult(u32, out_arr, null);
            for (0..3) |k| {
                try testing.expectEqual(@as(u32, 1), res[k * 2]);
                try testing.expectEqual(d_ids[k], res[k * 2 + 1]);
            }
            try testing.expectEqual(@as(u32, 0), res[6]);
            try testing.expectEqual(@as(u32, 7), res[7]);
        }
    }

    // 2. Edge cases: p==0 rejects into target support, q==0 with p>0 accepts, point-mass suffix + bonus work.
    {
        const V: usize = 6;
        const p_row0 = [_]f32{ 5.0, 4.0, 0.0, 0.0, -5.0, -5.0 };
        const q_row0 = [_]f32{ 0.0, 0.0, 5.0, 4.0, -5.0, -5.0 };
        const p_row1 = [_]f32{ -10.0, -10.0, 10.0, -10.0, -10.0, -10.0 };
        const bonus_row = [_]f32{ -10.0, -10.0, -10.0, -10.0, 10.0, -10.0 };
        const v3 = p_row0 ++ p_row1 ++ bonus_row;
        const v_arr = try mlx.newData(&v3, &[_]c_int{ 3, V }, .float32);
        defer _ = mlx.mlx_array_free(v_arr);
        const d_arr = try mlx.newData(&q_row0, &[_]c_int{ 1, V }, .float32);
        defer _ = mlx.mlx_array_free(d_arr);

        var keys: [3][6]u32 = undefined;
        for (0..3) |r| {
            const ak = random.drawKey(0xBEEF ^ spec_commit.ACCEPT_DRAW_SALT, r);
            const rk = random.drawKey(0xBEEF ^ spec_commit.RESIDUAL_DRAW_SALT, r);
            const bk = random.drawKey(0xBEEF ^ spec_commit.BONUS_DRAW_SALT, r);
            keys[r] = .{ ak[0], ak[1], rk[0], rk[1], bk[0], bk[1] };
        }
        // Row 0: draft=2 (p==0, q>0) -> reject into {0, 1}; row 1: point-mass draft=2 -> accept; row 2: bonus=4.
        {
            const out_arr = try rejectionVerdict(v_arr, d_arr, &.{ 2, 2, 0 }, 1, 1.0, 1.0, 2, 0, &keys, s);
            defer _ = mlx.mlx_array_free(out_arr);
            try mlx.check(mlx.mlx_array_eval(out_arr));
            const res = try mlx.hostResult(u32, out_arr, null);
            try testing.expectEqual(@as(u32, 0), res[0]);
            try testing.expect(res[1] == 0 or res[1] == 1);
            try testing.expectEqual(@as(u32, 1), res[2]);
            try testing.expectEqual(@as(u32, 2), res[3]);
            try testing.expectEqual(@as(u32, 0), res[4]);
            try testing.expectEqual(@as(u32, 4), res[5]);
        }
        // Row 0: draft=0 (q==0, p>0) -> accept; row 1: point-mass draft=1 (mismatch) -> reject with 2.
        {
            const out_arr = try rejectionVerdict(v_arr, d_arr, &.{ 0, 1, 0 }, 1, 1.0, 1.0, 2, 0, &keys, s);
            defer _ = mlx.mlx_array_free(out_arr);
            try mlx.check(mlx.mlx_array_eval(out_arr));
            const res = try mlx.hostResult(u32, out_arr, null);
            try testing.expectEqual(@as(u32, 1), res[0]);
            try testing.expectEqual(@as(u32, 0), res[1]);
            try testing.expectEqual(@as(u32, 0), res[2]);
            try testing.expectEqual(@as(u32, 2), res[3]);
        }
    }

    // 3. Statistical exactness on GPU: mismatched Q + GPU rejection + Gumbel-max residual recovers exact P
    //    across unfiltered, top_k+top_p, and min_p+masked cases (matching CPU FilteredRow reference).
    {
        const V: usize = 8;
        const p_logits = [_]f32{ 2.1, 1.4, 0.9, 0.2, -std.math.inf(f32), -1.0, 1.8, -0.7 };
        const q_logits = [_]f32{ 0.5, 2.3, 1.6, -0.1, -std.math.inf(f32), -0.5, 0.3, 1.1 };
        const batch_n: usize = 15; // 15 independent trials per GPU launch (15 draft rows + 1 bonus row = 16).
        const rounds: usize = 800; // 12,000 samples per filter case.
        const v_batch = try a.alloc(f32, (batch_n + 1) * V);
        defer a.free(v_batch);
        const d_batch = try a.alloc(f32, batch_n * V);
        defer a.free(d_batch);
        for (0..batch_n + 1) |r| @memcpy(v_batch[r * V .. (r + 1) * V], &p_logits);
        for (0..batch_n) |r| @memcpy(d_batch[r * V .. (r + 1) * V], &q_logits);
        const v_arr = try mlx.newData(v_batch.ptr, &[_]c_int{ batch_n + 1, V }, .float32);
        defer _ = mlx.mlx_array_free(v_arr);
        const d_arr = try mlx.newData(d_batch.ptr, &[_]c_int{ batch_n, V }, .float32);
        defer _ = mlx.mlx_array_free(d_arr);

        const cases = [_]struct { temp: f32, top_p: f32, top_k: u32, min_p: f32 }{
            .{ .temp = 0.9, .top_p = 1.0, .top_k = 0, .min_p = 0.0 },
            .{ .temp = 0.8, .top_p = 0.9, .top_k = 5, .min_p = 0.0 },
            .{ .temp = 0.7, .top_p = 0.95, .top_k = 0, .min_p = 0.1 },
        };
        for (cases, 0..) |tc, ci| {
            const sp = @import("sampler.zig").SamplingParams{ .temperature = tc.temp, .top_p = tc.top_p, .top_k = tc.top_k, .min_p = tc.min_p };
            var p_ref = try spec_commit.FilteredRow.init(a, &p_logits, null, sp);
            defer p_ref.deinit(a);
            var q_ref = try spec_commit.FilteredRow.init(a, &q_logits, null, sp);
            defer q_ref.deinit(a);

            var counts: [V]usize = @splat(0);
            var accepted_n: usize = 0;
            var d_ids: [batch_n + 1]u32 = @splat(0);
            var keys: [batch_n + 1][6]u32 = undefined;
            for (0..rounds) |ri| {
                for (0..batch_n) |r| {
                    const trial_root: u64 = 0x3000_0001 + @as(u64, ci) * 0x100_000 + @as(u64, ri) * batch_n + r;
                    d_ids[r] = try spec_commit.sampleFromLogits(a, &q_logits, null, sp, trial_root, 0);
                    const ak = random.drawKey(trial_root ^ spec_commit.ACCEPT_DRAW_SALT, 0);
                    const rk = random.drawKey(trial_root ^ spec_commit.RESIDUAL_DRAW_SALT, 0);
                    const bk = random.drawKey(trial_root ^ spec_commit.BONUS_DRAW_SALT, 0);
                    keys[r] = .{ ak[0], ak[1], rk[0], rk[1], bk[0], bk[1] };
                }
                keys[batch_n] = .{ 1, 2, 3, 4, 5, 6 };
                const out_arr = try rejectionVerdict(v_arr, d_arr, &d_ids, batch_n, tc.temp, tc.top_p, tc.top_k, tc.min_p, &keys, s);
                defer _ = mlx.mlx_array_free(out_arr);
                try mlx.check(mlx.mlx_array_eval(out_arr));
                const res = try mlx.hostResult(u32, out_arr, null);
                for (0..batch_n) |r| {
                    if (res[r * 2] != 0) accepted_n += 1;
                    counts[res[r * 2 + 1]] += 1;
                }
            }
            const total_trials: f64 = @floatFromInt(rounds * batch_n);
            var expected_acc: f64 = 0.0;
            var l1: f64 = 0.0;
            for (0..V) |id| {
                const p_i = p_ref.probOf(&p_logits, null, @intCast(id));
                const q_i = q_ref.probOf(&q_logits, null, @intCast(id));
                expected_acc += @min(p_i, q_i);
                const emp = @as(f64, @floatFromInt(counts[id])) / total_trials;
                if (p_i == 0.0) try testing.expectEqual(@as(usize, 0), counts[id]);
                l1 += @abs(emp - p_i);
            }
            const emp_acc = @as(f64, @floatFromInt(accepted_n)) / total_trials;
            try testing.expectApproxEqAbs(expected_acc, emp_acc, 0.02);
            try testing.expect(l1 < 0.035);
        }
    }
}

test "sampler draw: top_k=128 top_p=1.0 at V=4096 draws what the rule draws (do_k && !do_p shortlist)" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const vocab = 4096;
    const n_rows = 4;
    const flat = try a.alloc(f32, n_rows * vocab);
    defer a.free(flat);
    const order = try a.alloc(u32, vocab);
    defer a.free(order);
    for (0..n_rows) |r| testRow(flat[r * vocab ..][0..vocab], 0x128 + r, false);
    var keys: [n_rows][2]u32 = undefined;
    for (&keys, 0..) |*k, r| k.* = .{ @intCast(0x128 + r * 7), @intCast(0x33 + r) };
    const got = try drawHost(a, s, flat, n_rows, vocab, .float32, 1.0, 1.0, 128, 0, &keys);
    defer a.free(got);
    for (got, 0..) |g, r| {
        const want = hostDraw(flat[r * vocab ..][0..vocab], order, 1.0, 1.0, 128, 0, keys[r]);
        if (want.gap < 1e-4) {
            try testing.expect(g == want.id or g == want.second.?);
            continue;
        }
        try testing.expectEqual(want.id, g);
    }
}

test "sampler draw rejectionVerdict: V=4096 forced reject recovers residual id 1 across route 1 (top_p 1.0/0.9, top_k 128) and route 2 (top_k 2000)" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const V: usize = 4096;
    const n_rows: usize = 3;
    const vp = try a.alloc(f32, n_rows * V);
    defer a.free(vp);
    @memset(vp, -10.0);
    for (0..n_rows) |r| {
        vp[r * V + 0] = 1.0;
        vp[r * V + 1] = 0.0;
        if (r < 2) vp[r * V + 2] = -1000.0;
    }
    vp[2 * V + 3] = -5.0;
    const dp = try a.alloc(f32, 2 * V);
    defer a.free(dp);
    @memset(dp, -10.0);
    dp[0 * V + 0] = 0.0;
    dp[0 * V + 2] = 1.0;
    dp[1 * V + 0] = 0.0;
    dp[1 * V + 3] = 1.0;
    const v_arr = try mlx.newData(vp.ptr, &[_]c_int{ @intCast(n_rows), @intCast(V) }, .float32);
    defer _ = mlx.mlx_array_free(v_arr);
    const d_arr = try mlx.newData(dp.ptr, &[_]c_int{ 2, @intCast(V) }, .float32);
    defer _ = mlx.mlx_array_free(d_arr);

    const cases = [_]struct { top_p: f32, top_k: u32, rk0: u32, rk1: u32 }{
        .{ .top_p = 1.0, .top_k = 0, .rk0 = 19934, .rk1 = 8192 },
        .{ .top_p = 0.9, .top_k = 0, .rk0 = 8465, .rk1 = 16930 },
        .{ .top_p = 1.0, .top_k = 2000, .rk0 = 60348, .rk1 = 25668 },
        .{ .top_p = 1.0, .top_k = 128, .rk0 = 40960, .rk1 = 34406 },
    };
    for (cases) |c| {
        var keys: [n_rows][6]u32 = undefined;
        for (0..n_rows) |r| keys[r] = .{ 101 + @as(u32, @intCast(r)), 202, c.rk0, c.rk1, 11, 22 };
        const out_arr = try rejectionVerdict(v_arr, d_arr, &.{ 2, 2, 0 }, 2, 1.0, c.top_p, c.top_k, 0, &keys, s);
        defer _ = mlx.mlx_array_free(out_arr);
        try mlx.check(mlx.mlx_array_eval(out_arr));
        const res = try mlx.hostResult(u32, out_arr, null);
        try testing.expectEqual(@as(u32, 0), res[0]);
        try testing.expectEqual(@as(u32, 1), res[1]);
        try testing.expectEqual(@as(u32, 0), res[2]);
        try testing.expectEqual(@as(u32, 1), res[3]);
        try testing.expectEqual(@as(u32, 0), res[4]);
        try testing.expectEqual(@as(u32, 0), res[5]);
    }
    // Deferred P_r fallback: Q == P (empty residual) with suppressed d_id must fall back to Gumbel-max over P_r.
    {
        const inf_val = std.math.inf(f32);
        const f_v = try a.alloc(f32, 2 * V);
        defer a.free(f_v);
        @memset(f_v, -inf_val);
        for (0..2) |r| {
            f_v[r * V + 0] = 2.0;
            f_v[r * V + 1] = 2.0;
            f_v[r * V + 2] = 2.0;
            f_v[r * V + 3] = 2.0;
        }
        const v_fb = try mlx.newData(f_v.ptr, &[_]c_int{ 2, @intCast(V) }, .float32);
        defer _ = mlx.mlx_array_free(v_fb);
        const d_fb = try mlx.newData(f_v.ptr, &[_]c_int{ 1, @intCast(V) }, .float32);
        defer _ = mlx.mlx_array_free(d_fb);
        const order = try a.alloc(u32, V);
        defer a.free(order);
        const bk = [2]u32{ 0x12345678, 0x9abcdef0 };
        const want = hostDraw(f_v[0..V], order, 1.0, 1.0, 0, 0, bk).id;
        const keys_fb = [_][6]u32{
            .{ 1, 2, 3, 4, bk[0], bk[1] },
            .{ 1, 2, 3, 4, bk[0], bk[1] },
        };
        const out_fb = try rejectionVerdict(v_fb, d_fb, &.{ 4, 0 }, 1, 1.0, 1.0, 0, 0, &keys_fb, s);
        defer _ = mlx.mlx_array_free(out_fb);
        try mlx.check(mlx.mlx_array_eval(out_fb));
        const res_fb = try mlx.hostResult(u32, out_fb, null);
        try testing.expectEqual(@as(u32, 0), res_fb[0]);
        try testing.expectEqual(want, res_fb[1]);
    }
    // Regression for REJ_P3 cut_lo != cut_hi nucleus truncation:
    // cut_lo=0 (2 ids), cut_hi=3 (3 ids); host keeps id 2000 (prob 0.100), so drafting 2000 with P==Q must accept.
    {
        const Vcut: usize = 4096;
        const inf_c = std.math.inf(f32);
        const vp_c = try a.alloc(f32, 2 * Vcut);
        defer a.free(vp_c);
        @memset(vp_c, -inf_c);
        for (0..2) |r| {
            vp_c[r * Vcut + 7] = 0.0;
            vp_c[r * Vcut + 100] = @log(@as(f32, 0.79995));
            vp_c[r * Vcut + 2000] = @log(@as(f32, 0.20005));
        }
        const v_c = try mlx.newData(vp_c.ptr, &[_]c_int{ 2, @intCast(Vcut) }, .float32);
        defer _ = mlx.mlx_array_free(v_c);
        const d_c = try mlx.newData(vp_c.ptr, &[_]c_int{ 1, @intCast(Vcut) }, .float32);
        defer _ = mlx.mlx_array_free(d_c);
        const keys_c = [_][6]u32{
            .{ 1, 2, 3, 4, 5, 6 },
            .{ 1, 2, 3, 4, 5, 6 },
        };
        const r_c = try rejectionVerdict(v_c, d_c, &.{ 2000, 0 }, 1, 1.0, 0.9, 0, 0.0, &keys_c, s);
        defer _ = mlx.mlx_array_free(r_c);
        try mlx.check(mlx.mlx_array_eval(r_c));
        const res_c = try mlx.hostResult(u32, r_c, null);
        try testing.expectEqual(@as(u32, 1), res_c[0]);
        try testing.expectEqual(@as(u32, 2000), res_c[1]);
    }
    // Regression for REJ_P5 sub_lo != sub_hi nucleus truncation:
    // ids 0..1099=0.0, id 2000=-0.1, id 3000=-0.3, rest -inf at top_p=0.999373 (sub_lo=51, sub_hi=153).
    // Descent keeps id 3000 (cum 1100.9048 < pz 1100.9549), so drafting 3000 with P==Q must accept.
    {
        const Vsb: usize = 4096;
        const inf_sb = std.math.inf(f32);
        const vp_sb = try a.alloc(f32, 2 * Vsb);
        defer a.free(vp_sb);
        @memset(vp_sb, -inf_sb);
        for (0..2) |r| {
            for (0..1100) |i| vp_sb[r * Vsb + i] = 0.0;
            vp_sb[r * Vsb + 2000] = -0.1;
            vp_sb[r * Vsb + 3000] = -0.3;
        }
        const v_sb = try mlx.newData(vp_sb.ptr, &[_]c_int{ 2, @intCast(Vsb) }, .float32);
        defer _ = mlx.mlx_array_free(v_sb);
        const d_sb = try mlx.newData(vp_sb.ptr, &[_]c_int{ 1, @intCast(Vsb) }, .float32);
        defer _ = mlx.mlx_array_free(d_sb);
        const keys_sb = [_][6]u32{
            .{ 1, 2, 3, 4, 5, 6 },
            .{ 1, 2, 3, 4, 5, 6 },
        };
        const saved_ladder_sb = ladder_cell.get().*;
        defer ladder_cell.get().* = saved_ladder_sb;
        for ([_]u32{ 1024, 256 }) |g| {
            ladderForTest(g);
            const r_sb = try rejectionVerdict(v_sb, d_sb, &.{ 3000, 0 }, 1, 1.0, 0.999373, 0, 0.0, &keys_sb, s);
            defer _ = mlx.mlx_array_free(r_sb);
            try mlx.check(mlx.mlx_array_eval(r_sb));
            const res_sb = try mlx.hostResult(u32, r_sb, null);
            try testing.expectEqual(@as(u32, 1), res_sb[0]);
            try testing.expectEqual(@as(u32, 3000), res_sb[1]);
        }
    }
    // Regression for REJ_P3/P5 threadgroup ce2[REJ_CE2] capacity & cut_lo==cut_hi soundness:
    // >1024 logits in the top 0.5-nat bin forces go_sub (ce2[REJ_SUB+tid]) and descent fallback
    // (pfc_[sg][d]) at both grant 1024 and grant 256.
    {
        const Vsub: usize = 4096;
        const rows_s: usize = 2;
        const vp_s = try a.alloc(f32, rows_s * Vsub);
        defer a.free(vp_s);
        const dp_s = try a.alloc(f32, Vsub);
        defer a.free(dp_s);
        const ord_s = try a.alloc(u32, Vsub);
        defer a.free(ord_s);
        var prng_s = std.Random.DefaultPrng.init(0xcafe_babe);
        const rng_s = prng_s.random();
        for (0..Vsub) |i| {
            // 1500 logits tightly packed in [10.0, 10.4] (single 0.5-nat bin, > SD_CAP=1024).
            vp_s[i] = if (i < 1500) (10.0 + rng_s.float(f32) * 0.4) else (-8.0 + rng_s.float(f32) * 0.5);
            vp_s[Vsub + i] = vp_s[i];
            dp_s[i] = vp_s[i];
        }
        const v_s = try mlx.newData(vp_s.ptr, &[_]c_int{ @intCast(rows_s), @intCast(Vsub) }, .float32);
        defer _ = mlx.mlx_array_free(v_s);
        const d_s = try mlx.newData(dp_s.ptr, &[_]c_int{ 1, @intCast(Vsub) }, .float32);
        defer _ = mlx.mlx_array_free(d_s);
        const bk_s = [2]u32{ 0x517cc1b7, 0x27220a95 };
        const top_p_s: f32 = 0.55;
        const want_s = hostDraw(vp_s[Vsub .. 2 * Vsub], ord_s, 1.0, top_p_s, 0, 0.0, bk_s).id;
        // Row 0 uses Q == P (accepts), row 1 is bonus (draws directly from P_1 with bk_s).
        const keys_s = [_][6]u32{
            .{ 10, 20, 30, 40, bk_s[0], bk_s[1] },
            .{ 10, 20, 30, 40, bk_s[0], bk_s[1] },
        };
        const saved_ladder = ladder_cell.get().*;
        defer ladder_cell.get().* = saved_ladder;
        for ([_]u32{ 1024, 256 }) |g| {
            ladderForTest(g);
            const r_go = try rejectionVerdict(v_s, d_s, &.{ want_s, 0 }, 1, 1.0, top_p_s, 0, 0.0, &keys_s, s);
            defer _ = mlx.mlx_array_free(r_go);
            try mlx.check(mlx.mlx_array_eval(r_go));
            const res_go = try mlx.hostResult(u32, r_go, null);
            try testing.expectEqual(@as(u32, 1), res_go[0]);
            try testing.expectEqual(want_s, res_go[1]);
            try testing.expectEqual(want_s, res_go[3]);

            // Force descent path directly via min_p > 0 (disables go_sub).
            const want_m = hostDraw(vp_s[Vsub .. 2 * Vsub], ord_s, 1.0, top_p_s, 0, 0.01, bk_s).id;
            const r_dm = try rejectionVerdict(v_s, d_s, &.{ want_m, 0 }, 1, 1.0, top_p_s, 0, 0.01, &keys_s, s);
            defer _ = mlx.mlx_array_free(r_dm);
            try mlx.check(mlx.mlx_array_eval(r_dm));
            const res_dm = try mlx.hostResult(u32, r_dm, null);
            try testing.expectEqual(@as(u32, 1), res_dm[0]);
            try testing.expectEqual(want_m, res_dm[1]);
            try testing.expectEqual(want_m, res_dm[3]);
        }
    }
}

test "proof-anchored SamplerFilters: out-of-range min_p, zero-temp probs, invalid-row fallback, and k_one_draw" {
    // Anchored to `proof/sampler-stop/SamplerFilters.lean`: `bad_min_singleton`, `minP_head`,
    // `zero_draw`, `all_invalid`, `k_one_draw`, `tie_one`.
    const sampler = @import("sampler.zig");
    const a = testing.allocator;
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);

    // 1. Host pure checks (<1 ms): min_p > 1 / +inf / NaN, invalid-row fallback, k_one_draw.
    {
        const row01 = [_]f32{ 0.0, 1.0 };
        var order2: [2]u32 = undefined;
        // `bad_min_singleton` / `minP_head`: q > 1 clamps to 1.0 so max token (id 1) survives.
        for ([_]f32{ 2.0, inf }) |q| {
            const d = hostDraw(&row01, &order2, 1.0, 1.0, 0, q, .{ 3, 5 });
            try testing.expectEqual(@as(u32, 1), d.id);
            try testing.expectEqual(@as(usize, 1), d.kept);
        }
        // NaN min_p disables min_p (keeps all finite entries).
        const d_nan = hostDraw(&row01, &order2, 1.0, 1.0, 0, nan, .{ 3, 5 });
        try testing.expectEqual(@as(usize, 2), d_nan.kept);

        // `all_invalid` / fallback: suppressed `-inf` id 0 must not win while an unsuppressed token exists.
        const sup0_nan1 = [_]f32{ -inf, nan };
        try testing.expectEqual(@as(u32, 1), hostDraw(&sup0_nan1, &order2, 1.0, 1.0, 0, 0, .{ 1, 2 }).id);
        const nan0_sup1 = [_]f32{ nan, -inf };
        try testing.expectEqual(@as(u32, 0), hostDraw(&nan0_sup1, &order2, 1.0, 1.0, 0, 0, .{ 1, 2 }).id);
        const sup0_underflow1 = [_]f32{ -inf, -1e38 };
        try testing.expectEqual(@as(u32, 1), hostDraw(&sup0_underflow1, &order2, 0.05, 1.0, 0, 0, .{ 1, 2 }).id);
        const all_sup = [_]f32{ -inf, -inf };
        try testing.expectEqual(@as(u32, 0), hostDraw(&all_sup, &order2, 1.0, 1.0, 0, 0, .{ 1, 2 }).id);

        // `k_one_draw` + `tie_one`: top_k = 1 keeps only rank-0 (lowest id on tie) regardless of top_p/min_p.
        const tied = [_]f32{ 5.0, 5.0 };
        const d_k1 = hostDraw(&tied, &order2, 1.0, 0.5, 1, 2.0, .{ 7, 9 });
        try testing.expectEqual(@as(u32, 0), d_k1.id);
        try testing.expectEqual(@as(usize, 1), d_k1.kept);
    }

    // 2. GPU / MLX checks on tiny 2-4 element tensors (<1 ms).
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const s = mlx.gpuStream();

    // `bad_min_singleton` / `minP_head` on MLX probsAtLastPos, probsAllPositions, and GPU sampler_draw.
    {
        const row01 = [_]f32{ 0.0, 1.0 };
        const l3 = try mlx.newData(&row01, &[_]c_int{ 1, 1, 2 }, .float32);
        defer _ = mlx.mlx_array_free(l3);
        for ([_]f32{ 2.0, inf, nan }) |q| {
            const sp = sampler.SamplingParams{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = q };
            const p_last = try sampler.probsAtLastPos(l3, sp, s);
            defer _ = mlx.mlx_array_free(p_last);
            const host_p = try sampler.proposalTestRead(a, p_last, 2, s);
            defer a.free(host_p);
            try testing.expect(std.math.isFinite(host_p[0]) and std.math.isFinite(host_p[1]));
            try testing.expectApproxEqAbs(@as(f32, 1.0), host_p[0] + host_p[1], 1e-5);
            if (q > 1.0) {
                try testing.expectEqual(@as(f32, 0.0), host_p[0]);
                try testing.expectApproxEqAbs(@as(f32, 1.0), host_p[1], 1e-5);
            }
        }
        // Engine GPU draw with min_p = 2.0 keeps id 1 (never falls back to id 0).
        const was = mlx.engine.enabled;
        mlx.engine.enabled = true;
        defer @import("test_support.zig").restoreEngine(was);
        const es = mlx.engine.stream();
        const got_minp = try drawHost(a, es, &row01, 1, 2, .float32, 1.0, 1.0, 0, 2.0, &.{.{ 3, 5 }});
        defer a.free(got_minp);
        try testing.expectEqual(@as(u32, 1), got_minp[0]);

        // `all_invalid` fallback on GPU `routed`: suppressed `-inf` id 0 loses to unsuppressed NaN / underflowed id 1.
        const sup0_nan1 = [_]f32{ -inf, nan };
        const got_nan = try drawHost(a, es, &sup0_nan1, 1, 2, .float32, 1.0, 1.0, 0, 0, &.{.{ 1, 2 }});
        defer a.free(got_nan);
        try testing.expectEqual(@as(u32, 1), got_nan[0]);

        const sup0_uf1 = [_]f32{ -inf, -1e38 };
        const got_uf = try drawHost(a, es, &sup0_uf1, 1, 2, .float32, 0.05, 1.0, 0, 0, &.{.{ 1, 2 }});
        defer a.free(got_uf);
        try testing.expectEqual(@as(u32, 1), got_uf[0]);

        // GPU `routed` rejects +inf temperature cleanly.
        const l2 = try mlx.newData(&row01, &[_]c_int{ 1, 2 }, .float32);
        defer _ = mlx.mlx_array_free(l2);
        try expectError(error.SamplerDrawUnsupported, routed(l2, inf, 1.0, 0, 0, &.{.{ 1, 2 }}, es));

        // `k_one_draw` on GPU `routed`: top_k = 1 with top_p = 0.5 and min_p = 2.0 picks id 1 on [0, 1] and id 0 on [5, 5].
        const got_k1 = try drawHost(a, es, &row01, 1, 2, .float32, 1.0, 0.5, 1, 2.0, &.{.{ 7, 9 }});
        defer a.free(got_k1);
        try testing.expectEqual(@as(u32, 1), got_k1[0]);
        const tied = [_]f32{ 5.0, 5.0 };
        const got_tie = try drawHost(a, es, &tied, 1, 2, .float32, 1.0, 0.5, 1, 2.0, &.{.{ 7, 9 }});
        defer a.free(got_tie);
        try testing.expectEqual(@as(u32, 0), got_tie[0]);

        // GPU `rejectionVerdict`: suppressed `-inf` id 0 vs unsuppressed NaN id 1 rejects draft 0 and picks 1,
        // and bonus row with min_p = 2.0 keeps max id 1 (using V=8 to reuse cached PSO).
        {
            const scope = mlx.engine.enter(es);
            defer scope.end();
            const v_rows = [_]f32{
                -inf, nan, -inf, -inf, -inf, -inf, -inf, -inf,
                0.0,  1.0, -inf, -inf, -inf, -inf, -inf, -inf,
            };
            const d_rows = [_]f32{ -inf, nan, -inf, -inf, -inf, -inf, -inf, -inf };
            const v_arr = try mlx.newData(&v_rows, &[_]c_int{ 2, 8 }, .float32);
            defer _ = mlx.mlx_array_free(v_arr);
            const d_arr = try mlx.newData(&d_rows, &[_]c_int{ 1, 8 }, .float32);
            defer _ = mlx.mlx_array_free(d_arr);
            const rkeys = [_][6]u32{ .{ 1, 2, 3, 4, 5, 6 }, .{ 7, 8, 9, 10, 11, 12 } };
            const out_arr = try rejectionVerdict(v_arr, d_arr, &.{ 0, 0 }, 1, 1.0, 1.0, 0, 2.0, &rkeys, es);
            defer _ = mlx.mlx_array_free(out_arr);
            try mlx.check(mlx.mlx_array_eval(out_arr));
            const res = try mlx.hostResult(u32, out_arr, null);
            try testing.expectEqual(@as(u32, 0), res[0]); // draft 0 (suppressed) rejected
            try testing.expectEqual(@as(u32, 1), res[1]); // fallback selects unsuppressed id 1
            try testing.expectEqual(@as(u32, 0), res[2]); // bonus row
            try testing.expectEqual(@as(u32, 1), res[3]); // min_p=2.0 clamped to 1.0 keeps max id 1
        }
    }

    // `zero_draw` / `zero_greedy`: direct stochastic prob helpers guard temperature <= 0 / NaN (no 0/0 or 1/0).
    {
        const row01 = [_]f32{ 0.0, 1.0 };
        const l3 = try mlx.newData(&row01, &[_]c_int{ 1, 1, 2 }, .float32);
        defer _ = mlx.mlx_array_free(l3);
        for ([_]f32{ 0.0, -1.0, 0.005, nan }) |temp| {
            const sp = sampler.SamplingParams{ .temperature = temp, .top_p = 0.9, .top_k = 2, .min_p = 0.1 };
            const p_all = try sampler.probsAllPositions(l3, sp, s);
            defer _ = mlx.mlx_array_free(p_all);
            const h_all = try sampler.proposalTestRead(a, p_all, 2, s);
            defer a.free(h_all);
            try testing.expectEqual(@as(f32, 0.0), h_all[0]);
            try testing.expectApproxEqAbs(@as(f32, 1.0), h_all[1], 1e-5);

            const p_last = try sampler.probsAtLastPos(l3, sp, s);
            defer _ = mlx.mlx_array_free(p_last);
            const h_last = try sampler.proposalTestRead(a, p_last, 2, s);
            defer a.free(h_last);
            try testing.expectEqual(@as(f32, 0.0), h_last[0]);
            try testing.expectApproxEqAbs(@as(f32, 1.0), h_last[1], 1e-5);
        }

        // `k_one_draw` on MLX `probsAtLastPos` matches `applyTopK(1)` with top_p < 1 and min_p > 0.
        const tied = [_]f32{ 5.0, 5.0 };
        const lt3 = try mlx.newData(&tied, &[_]c_int{ 1, 1, 2 }, .float32);
        defer _ = mlx.mlx_array_free(lt3);
        const p_k1 = try sampler.probsAtLastPos(lt3, .{ .temperature = 1.0, .top_k = 1, .top_p = 0.5, .min_p = 2.0 }, s);
        defer _ = mlx.mlx_array_free(p_k1);
        const h_k1 = try sampler.proposalTestRead(a, p_k1, 2, s);
        defer a.free(h_k1);
        try testing.expectApproxEqAbs(@as(f32, 1.0), h_k1[0], 1e-5);
        try testing.expectEqual(@as(f32, 0.0), h_k1[1]);
    }
}

test "splithunt repro: sampler filteredProbsRows produces NaN on +inf temperature with suppressed logits" {
    // Anchored to `proof/sampler-stop/SamplerFilters.lean:zero_draw,prepared_support` and parity with
    // `sampler_draw.zig:953` (`!std.math.isFinite(temperature)`).
    const sampler = @import("sampler.zig");
    const a = testing.allocator;
    const inf = std.math.inf(f32);

    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const s = mlx.gpuStream();

    const row = [_]f32{ -inf, 1.0 };
    const l3 = try mlx.newData(&row, &[_]c_int{ 1, 1, 2 }, .float32);
    defer _ = mlx.mlx_array_free(l3);

    // `probsAtLastPos` / `filteredProbsRows` with `temperature = +inf`: `-inf / +inf = NaN` poisons entire softmax row.
    const p_inf = try sampler.probsAtLastPos(l3, .{ .temperature = inf, .top_p = 1.0, .top_k = 0, .min_p = 0.0 }, s);
    defer _ = mlx.mlx_array_free(p_inf);
    const h_inf = try sampler.proposalTestRead(a, p_inf, 2, s);
    defer a.free(h_inf);
    try testing.expect(std.math.isFinite(h_inf[0]) and std.math.isFinite(h_inf[1]));
    try testing.expectEqual(@as(f32, 0.0), h_inf[0]);
    try testing.expectApproxEqAbs(@as(f32, 1.0), h_inf[1], 1e-5);
}

test "splithunt repro: sampler sampleTokenLazy bypasses greedy guard on NaN/+inf temperature" {
    // Anchored to `proof/sampler-stop/SamplerFilters.lean:zero_draw,prepared_support`.
    // `sampleTokenLazy` checks `isGreedyTemperature(t)` (`t < 0.01`), which is false for NaN and +inf,
    // dividing logits by NaN / +inf (`-inf / +inf = NaN`) and letting categorical pick suppressed token 0.
    const sampler = @import("sampler.zig");
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);

    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const s = mlx.gpuStream();

    const row_hi1 = [_]f32{ -inf, 1.0 };
    const l3_hi1 = try mlx.newData(&row_hi1, &[_]c_int{ 1, 1, 2 }, .float32);
    defer _ = mlx.mlx_array_free(l3_hi1);
    const row_hi0 = [_]f32{ 1.0, -inf };
    const l3_hi0 = try mlx.newData(&row_hi0, &[_]c_int{ 1, 1, 2 }, .float32);
    defer _ = mlx.mlx_array_free(l3_hi0);

    for ([_]f32{ nan, inf }) |bad_t| {
        const tok1_arr = try sampler.sampleTokenLazy(l3_hi1, .{ .temperature = bad_t, .seed = 7 }, s);
        defer _ = mlx.mlx_array_free(tok1_arr);
        try mlx.check(mlx.mlx_array_eval(tok1_arr));
        var tok1: i32 = -1;
        try mlx.check(mlx.mlx_array_item_int32(&tok1, tok1_arr));
        try testing.expectEqual(@as(i32, 1), tok1);

        const tok0_arr = try sampler.sampleTokenLazy(l3_hi0, .{ .temperature = bad_t, .seed = 7 }, s);
        defer _ = mlx.mlx_array_free(tok0_arr);
        try mlx.check(mlx.mlx_array_eval(tok0_arr));
        var tok0: i32 = -1;
        try mlx.check(mlx.mlx_array_item_int32(&tok0, tok0_arr));
        try testing.expectEqual(@as(i32, 0), tok0);
    }
}

test "sampler draw: isGreedyTemperature and sampleRows handle non-finite temperatures as greedy" {
    const sampler = @import("sampler.zig");
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);

    try testing.expect(sampler.isGreedyTemperature(nan));
    try testing.expect(sampler.isGreedyTemperature(inf));
    try testing.expect(sampler.isGreedyTemperature(-inf));
    try testing.expect(sampler.isGreedyTemperature(-1.0));
    try testing.expect(sampler.isGreedyTemperature(0.0));
    try testing.expect(sampler.isGreedyTemperature(0.009));
    try testing.expect(!sampler.isGreedyTemperature(0.01));
    try testing.expect(!sampler.isGreedyTemperature(1.0));

    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const s = mlx.gpuStream();

    const row0 = [_]f32{ -inf, 1.0 };
    const row1 = [_]f32{ 1.0, -inf };
    const l0 = try mlx.newData(&row0, &[_]c_int{ 1, 1, 2 }, .float32);
    defer _ = mlx.mlx_array_free(l0);
    const l1 = try mlx.newData(&row1, &[_]c_int{ 1, 1, 2 }, .float32);
    defer _ = mlx.mlx_array_free(l1);
    const rows_in = [_]mlx.mlx_array{ l0, l1 };
    for ([_]f32{ nan, inf }) |bad_t| {
        var params = [_]sampler.SamplingParams{ .{ .temperature = bad_t }, .{ .temperature = bad_t } };
        var out = [_]i32{ -1, -1 };
        try sampler.sampleRows(&out, &rows_in, &params, s);
        try testing.expectEqual(@as(i32, 1), out[0]);
        try testing.expectEqual(@as(i32, 0), out[1]);
    }
}

test "splithunt2: sampler_draw launch/launchReject/hostDraw reject subnormal temperature where 1/T overflows to +inf" {
    const row = [_]f32{ 0.0, 1.0, 10.0 };
    // Direct hostDraw with subnormal temperature 1e-40 overflows inv_t to +inf and ties 1.0 with 10.0 -> picks id 1 instead of 2.
    var order: [3]u32 = undefined;
    const h = hostDraw(&row, &order, 1e-40, 1.0, 1, 0.0, .{ 1, 2 });
    try testing.expectEqual(@as(u32, 2), h.id);
    const h_unfiltered = hostDraw(&row, &order, 1e-40, 1.0, 0, 0.0, .{ 1, 2 });
    try testing.expectEqual(@as(u32, 2), h_unfiltered.id);

    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const arr = try mlx.newData(&row, &[_]c_int{ 1, 3 }, .float32);
    defer _ = mlx.mlx_array_free(arr);
    // launch and launchReject must reject temperature whose reciprocal 1/T is non-finite (+inf).
    try expectError(error.SamplerDrawUnsupported, rows(arr, 1e-40, 1.0, 1, 0.0, &.{.{ 1, 2 }}, s));
    try expectError(
        error.SamplerDrawUnsupported,
        rejectionVerdict(arr, arr, &.{0}, 0, 1e-40, 1.0, 1, 0.0, &.{.{ 1, 2, 3, 4, 5, 6 }}, s),
    );
}

test "sampler draw: getSd1Cfg keeps uncached configs alive past 12 slots" {
    const saved = sd1_cfgs;
    sd1_cfgs = @splat(@splat(null));
    defer {
        for (sd1_cfgs) |row| for (row) |item| if (item) |e| {
            _ = mlx.mlx_fast_metal_kernel_config_free(e.value);
        };
        sd1_cfgs = saved;
    }
    var seen: [12]?*anyopaque = @splat(null);
    for (0..15) |i| {
        const key = Key{ .rows = 1, .vocab = @intCast(4096 + i), .dtype = .float32, .own = false, .tg = 256 };
        const h1 = try getSd1Cfg(0, key, sd1_g * sd1_tg, sd1_tg, &.{ .{ .shape = &.{sd1_g}, .dt = .float32 }, .{ .shape = &.{sd1_g}, .dt = .uint32 } });
        defer h1.deinit();
        const h5 = try getSd1Cfg(4, key, 256, 256, &.{.{ .shape = &.{1}, .dt = .uint32 }});
        defer h5.deinit();
        try testing.expect(h1.cfg.ctx != h5.cfg.ctx);
        if (i < 12) {
            try testing.expect(!h1.owned);
            try testing.expect(!h5.owned);
            for (seen[0..i]) |prev| try testing.expect(prev != h1.cfg.ctx);
            seen[i] = h1.cfg.ctx;
        } else {
            try testing.expect(h1.owned);
            try testing.expect(h5.owned);
        }
    }
}

test "sampler draw: sub-ULP tail mass agrees across single-row, batched, and rejectionVerdict" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const a = testing.allocator;
    const V: usize = 4096;
    const two = try a.alloc(f32, 2 * V);
    defer a.free(two);
    for (0..2) |layout| {
        @memset(two, -std.math.inf(f32));
        for (0..2) |r| {
            const base = r * V;
            if (layout == 0) {
                two[base + 0] = 0.0;
                two[base + 1] = -17.5;
                two[base + 2] = -17.5;
                two[base + 3] = -17.5;
                two[base + 4] = 0.0;
                two[base + 5] = -17.5;
                two[base + 6] = -17.5;
                two[base + 7] = -17.5;
            } else {
                two[base + 0] = 0.0;
                two[base + 4] = 0.0;
                for ([_]usize{ 128, 256, 384, 512, 640, 768 }) |idx| two[base + idx] = -17.5;
            }
        }
        const one_arr = try mlx.newData(two.ptr, &[_]c_int{ 1, V }, .float32);
        defer _ = mlx.mlx_array_free(one_arr);
        const two_arr = try mlx.newData(two.ptr, &[_]c_int{ 2, V }, .float32);
        defer _ = mlx.mlx_array_free(two_arr);
        const key = [2]u32{ 0, 0 };

        const r1 = try routed(one_arr, 1.0, 0.5, 0, 0.0, &.{key}, s);
        defer {
            _ = mlx.mlx_array_free(r1.tok);
            _ = mlx.mlx_array_free(r1.route);
        }
        const r2 = try routed(two_arr, 1.0, 0.5, 0, 0.0, &.{ key, key }, s);
        defer {
            _ = mlx.mlx_array_free(r2.tok);
            _ = mlx.mlx_array_free(r2.route);
        }
        try mlx.check(mlx.mlx_array_eval(r1.tok));
        try mlx.check(mlx.mlx_array_eval(r2.tok));
        const t1 = (try mlx.hostResult(u32, r1.tok, null))[0];
        const t2 = try mlx.hostResult(u32, r2.tok, null);
        try testing.expectEqual(t2[0], t1);
        try testing.expectEqual(t2[0], t2[1]);
        try testing.expectEqual(@as(u32, 4), t1);

        // Identical draft/target rows must accept the single-row draw on rejectionVerdict too.
        const rj = try rejectionVerdict(two_arr, one_arr, &.{ t1, 0 }, 1, 1.0, 0.5, 0, 0.0, &.{ .{ 0, 0, 1, 2, 3, 4 }, .{ 0, 0, 1, 2, 3, 4 } }, s);
        defer _ = mlx.mlx_array_free(rj);
        try mlx.check(mlx.mlx_array_eval(rj));
        const rv = try mlx.hostResult(u32, rj, null);
        try testing.expectEqual(@as(u32, 1), rv[0]);
        try testing.expectEqual(t1, rv[1]);
    }

    // Multi-SIMD-group shortlist with do_k && do_p: separate correction scratch prevents ce2[0] aliasing.
    {
        @memset(two, -std.math.inf(f32));
        for (0..64) |i| {
            two[i] = 0.0;
            two[V + i] = 0.0;
        }
        const one_arr = try mlx.newData(two.ptr, &[_]c_int{ 1, V }, .float32);
        defer _ = mlx.mlx_array_free(one_arr);
        const two_arr = try mlx.newData(two.ptr, &[_]c_int{ 2, V }, .float32);
        defer _ = mlx.mlx_array_free(two_arr);
        const key = [2]u32{ 9, 0 };
        const r1 = try routed(one_arr, 1.0, 0.9625, 40, 0.0, &.{key}, s);
        defer {
            _ = mlx.mlx_array_free(r1.tok);
            _ = mlx.mlx_array_free(r1.route);
        }
        const r2 = try routed(two_arr, 1.0, 0.9625, 40, 0.0, &.{ key, key }, s);
        defer {
            _ = mlx.mlx_array_free(r2.tok);
            _ = mlx.mlx_array_free(r2.route);
        }
        try mlx.check(mlx.mlx_array_eval(r1.tok));
        try mlx.check(mlx.mlx_array_eval(r2.tok));
        const t1 = (try mlx.hostResult(u32, r1.tok, null))[0];
        const t2 = try mlx.hostResult(u32, r2.tok, null);
        try testing.expectEqual(@as(u32, 3), t1);
        try testing.expectEqual(t1, t2[0]);
        try testing.expectEqual(t1, t2[1]);
    }

    // Route-2 Neumaier parity: V=8192, top_p=0.2, 4b=20.0, 4b+1..3=2.5, rest -inf.
    {
        const V2: usize = 8192;
        const buf = try a.alloc(f32, 2 * V2);
        defer a.free(buf);
        const order = try a.alloc(u32, V2);
        defer a.free(order);
        @memset(buf, -std.math.inf(f32));
        for (0..1025) |b| {
            buf[4 * b] = 20.0;
            buf[V2 + 4 * b] = 20.0;
            if (b < 1024) for (1..4) |o| {
                buf[4 * b + o] = 2.5;
                buf[V2 + 4 * b + o] = 2.5;
            };
        }
        const one_arr = try mlx.newData(buf.ptr, &[_]c_int{ 1, V2 }, .float32);
        defer _ = mlx.mlx_array_free(one_arr);
        const two_arr = try mlx.newData(buf.ptr, &[_]c_int{ 2, V2 }, .float32);
        defer _ = mlx.mlx_array_free(two_arr);
        const key = [2]u32{ 0x288, 0x5eed };
        const r1 = try routed(one_arr, 1.0, 0.2, 0, 0.0, &.{key}, s);
        defer {
            _ = mlx.mlx_array_free(r1.tok);
            _ = mlx.mlx_array_free(r1.route);
        }
        const r2 = try routed(two_arr, 1.0, 0.2, 0, 0.0, &.{ key, key }, s);
        defer {
            _ = mlx.mlx_array_free(r2.tok);
            _ = mlx.mlx_array_free(r2.route);
        }
        try mlx.check(mlx.mlx_array_eval(r1.tok));
        try mlx.check(mlx.mlx_array_eval(r2.tok));
        const t1 = (try mlx.hostResult(u32, r1.tok, null))[0];
        const t2 = try mlx.hostResult(u32, r2.tok, null);
        const want = hostDraw(buf[0..V2], order, 1.0, 0.2, 0, 0.0, key).id;
        try testing.expectEqual(want, t1);
        try testing.expectEqual(want, t2[0]);
        try testing.expectEqual(want, t2[1]);
        const rj = try rejectionVerdict(two_arr, one_arr, &.{ t1, 0 }, 1, 1.0, 0.2, 0, 0.0, &.{ .{ 0, 0, 1, 2, 3, 4 }, .{ 0, 0, 1, 2, 3, 4 } }, s);
        defer _ = mlx.mlx_array_free(rj);
        try mlx.check(mlx.mlx_array_eval(rj));
        const rv = try mlx.hostResult(u32, rj, null);
        try testing.expectEqual(@as(u32, 1), rv[0]);
        try testing.expectEqual(t1, rv[1]);
    }

    // Loop many keys over V=4096 top_k=40 top_p=0.5 (ids 0..31=0, 32=5, 33..39=0).
    {
        @memset(two, -std.math.inf(f32));
        for (0..40) |i| two[i] = if (i == 32) 5.0 else 0.0;
        const one_arr = try mlx.newData(two.ptr, &[_]c_int{ 1, V }, .float32);
        defer _ = mlx.mlx_array_free(one_arr);
        for (0..1024) |ki| {
            const k = [2]u32{ @intCast(ki), 0x9e37_79b9 };
            const r1 = try rows(one_arr, 1.0, 0.5, 40, 0.0, &.{k}, s);
            defer _ = mlx.mlx_array_free(r1);
            try mlx.check(mlx.mlx_array_eval(r1));
            try testing.expectEqual(@as(u32, 32), (try mlx.hostResult(u32, r1, null))[0]);
        }
    }

    // SD1 branches: top_k+top_p descent (total > TG), fewer than top_k finite logits, and min_p alone.
    // Each key is chosen so removing the filter or shifting the tie boundary changes the winner.
    {
        const order = try a.alloc(u32, V);
        defer a.free(order);
        // (a) 2000 ties at 0.0 with top_k=1500, top_p=0.5 -> forces top_k+top_p descent (winner 749).
        @memset(two, -std.math.inf(f32));
        for (0..2000) |i| two[i] = 0.0;
        const tie_arr = try mlx.newData(two.ptr, &[_]c_int{ 1, V }, .float32);
        defer _ = mlx.mlx_array_free(tie_arr);
        const ka = [2]u32{ 0x34be8, 0x1234_5678 };
        const ra = try rows(tie_arr, 1.0, 0.5, 1500, 0.0, &.{ka}, s);
        defer _ = mlx.mlx_array_free(ra);
        try mlx.check(mlx.mlx_array_eval(ra));
        try testing.expectEqual(hostDraw(two[0..V], order, 1.0, 0.5, 1500, 0.0, ka).id, (try mlx.hostResult(u32, ra, null))[0]);
        // (b) 10 finite logits with top_k=40 (grammar-masked draw: total=0 in histogram, winner 49).
        @memset(two, -std.math.inf(f32));
        for (0..10) |i| two[i * 7] = @as(f32, @floatFromInt(i)) * 0.3;
        const gm_arr = try mlx.newData(two.ptr, &[_]c_int{ 1, V }, .float32);
        defer _ = mlx.mlx_array_free(gm_arr);
        const kb = [2]u32{ 0xe, 0x1234_5678 };
        const rb = try rows(gm_arr, 1.0, 0.95, 40, 0.0, &.{kb}, s);
        defer _ = mlx.mlx_array_free(rb);
        try mlx.check(mlx.mlx_array_eval(rb));
        try testing.expectEqual(hostDraw(two[0..V], order, 1.0, 0.95, 40, 0.0, kb).id, (try mlx.hostResult(u32, rb, null))[0]);
        // (c) min_p alone (top_p=1.0, top_k=0, min_p=0.1, winner 36).
        for (0..V) |i| two[i] = -@as(f32, @floatFromInt(i)) * 0.01;
        const mp_arr = try mlx.newData(two.ptr, &[_]c_int{ 1, V }, .float32);
        defer _ = mlx.mlx_array_free(mp_arr);
        const kc = [2]u32{ 0x15, 0x1234_5678 };
        const rc = try rows(mp_arr, 1.0, 1.0, 0, 0.1, &.{kc}, s);
        defer _ = mlx.mlx_array_free(rc);
        try mlx.check(mlx.mlx_array_eval(rc));
        try testing.expectEqual(hostDraw(two[0..V], order, 1.0, 1.0, 0, 0.1, kc).id, (try mlx.hostResult(u32, rc, null))[0]);
    }
}

test "sampler draw: single-row SD1 covers min_p, bf16/f16, TG=512/256, and V>=65536" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const a = testing.allocator;
    const key = [2]u32{ 0x1357_9bdf, 0x2468_ace0 };
    defer ladderForTest(std.math.maxInt(usize));

    // (a) min_p > 0 on route=1 (peaked) and route=2 (flat plateau) at V=4096.
    {
        const V: usize = 4096;
        const buf = try a.alloc(f32, 2 * V);
        defer a.free(buf);
        const order = try a.alloc(u32, V);
        defer a.free(order);
        for (0..V) |i| buf[i] = if (i < 4) 6.0 - @as(f32, @floatFromInt(i)) * 0.2 else -@as(f32, @floatFromInt(i)) * 0.01;
        @memcpy(buf[V .. 2 * V], buf[0..V]);
        const one_arr = try mlx.newData(buf.ptr, &[_]c_int{ 1, V }, .float32);
        defer _ = mlx.mlx_array_free(one_arr);
        const two_arr = try mlx.newData(buf.ptr, &[_]c_int{ 2, V }, .float32);
        defer _ = mlx.mlx_array_free(two_arr);
        const r1 = try rows(one_arr, 1.0, 0.95, 0, 0.15, &.{key}, s);
        defer _ = mlx.mlx_array_free(r1);
        const r2 = try rows(two_arr, 1.0, 0.95, 0, 0.15, &.{ key, key }, s);
        defer _ = mlx.mlx_array_free(r2);
        try mlx.check(mlx.mlx_array_eval(r1));
        try mlx.check(mlx.mlx_array_eval(r2));
        const want = hostDraw(buf[0..V], order, 1.0, 0.95, 0, 0.15, key).id;
        try testing.expectEqual(want, (try mlx.hostResult(u32, r1, null))[0]);
        try testing.expectEqual(want, (try mlx.hostResult(u32, r2, null))[0]);

        // Flat plateau -> route=2 -> p4/p5 with min_p > 0.
        for (0..V) |i| buf[i] = -@as(f32, @floatFromInt(i % 2000)) * 0.0001;
        const f1_arr = try mlx.newData(buf.ptr, &[_]c_int{ 1, V }, .float32);
        defer _ = mlx.mlx_array_free(f1_arr);
        const rf = try routed(f1_arr, 1.0, 0.95, 0, 0.1, &.{key}, s);
        defer {
            _ = mlx.mlx_array_free(rf.tok);
            _ = mlx.mlx_array_free(rf.route);
        }
        try mlx.check(mlx.mlx_array_eval(rf.tok));
        try mlx.check(mlx.mlx_array_eval(rf.route));
        const want_f = hostDraw(buf[0..V], order, 1.0, 0.95, 0, 0.1, key).id;
        try testing.expectEqual(want_f, (try mlx.hostResult(u32, rf.tok, null))[0]);
        try testing.expectEqual(@as(u32, 2), (try mlx.hostResult(u32, rf.route, null))[0]);

        // (b) bf16 and f16 filtered draws on SD1.
        for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
            var cast = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cast);
            try mlx.check(mlx.mlx_astype(&cast, f1_arr, dt, s));
            var rt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rt);
            try mlx.check(mlx.mlx_astype(&rt, cast, .float32, s));
            try mlx.check(mlx.mlx_array_eval(rt));
            const host_rt = try mlx.hostResult(f32, rt, null);
            const rdt = try rows(cast, 1.0, 0.9, 0, 0.05, &.{key}, s);
            defer _ = mlx.mlx_array_free(rdt);
            try mlx.check(mlx.mlx_array_eval(rdt));
            const want_dt = hostDraw(host_rt, order, 1.0, 0.9, 0, 0.05, key).id;
            try testing.expectEqual(want_dt, (try mlx.hostResult(u32, rdt, null))[0]);
        }

        // (c) TG=512 and TG=256 rungs on SD1 p3/p5.
        for ([_]usize{ 512, 256 }) |tg| {
            ladderForTest(tg);
            const rtg = try routed(f1_arr, 1.0, 0.95, 0, 0.1, &.{key}, s);
            defer {
                _ = mlx.mlx_array_free(rtg.tok);
                _ = mlx.mlx_array_free(rtg.route);
            }
            try mlx.check(mlx.mlx_array_eval(rtg.tok));
            try testing.expectEqual(want_f, (try mlx.hostResult(u32, rtg.tok, null))[0]);
        }
    }

    // (d) V=70000 (>= 65536) exercises multi-iteration strided loops in SD1 p1..p5.
    {
        ladderForTest(std.math.maxInt(usize));
        const V: usize = 70000;
        const buf = try a.alloc(f32, 2 * V);
        defer a.free(buf);
        const order = try a.alloc(u32, V);
        defer a.free(order);
        for (0..V) |i| buf[i] = -@as(f32, @floatFromInt(i % 4096)) * 0.002;
        buf[69999] = 4.0;
        buf[65540] = 3.9;
        @memcpy(buf[V .. 2 * V], buf[0..V]);
        const one_arr = try mlx.newData(buf.ptr, &[_]c_int{ 1, V }, .float32);
        defer _ = mlx.mlx_array_free(one_arr);
        const two_arr = try mlx.newData(buf.ptr, &[_]c_int{ 2, V }, .float32);
        defer _ = mlx.mlx_array_free(two_arr);
        for ([_]struct { p: f32, mp: f32 }{ .{ .p = 1.0, .mp = 0.0 }, .{ .p = 0.95, .mp = 0.01 } }) |tc| {
            const r1 = try rows(one_arr, 1.0, tc.p, 0, tc.mp, &.{key}, s);
            defer _ = mlx.mlx_array_free(r1);
            const r2 = try rows(two_arr, 1.0, tc.p, 0, tc.mp, &.{ key, key }, s);
            defer _ = mlx.mlx_array_free(r2);
            try mlx.check(mlx.mlx_array_eval(r1));
            try mlx.check(mlx.mlx_array_eval(r2));
            const want = hostDraw(buf[0..V], order, 1.0, tc.p, 0, tc.mp, key).id;
            try testing.expectEqual(want, (try mlx.hostResult(u32, r1, null))[0]);
            try testing.expectEqual(want, (try mlx.hostResult(u32, r2, null))[0]);
        }
    }
}

test "sampler draw: SD1 P3/P5 tie-prefix nucleus parity matches batched and rejection across all TG rungs" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const s = mlx.gpuStream();
    const a = testing.allocator;
    defer ladderForTest(std.math.maxInt(usize));

    const V: usize = 4096;
    const buf = try a.alloc(f32, 2 * V);
    defer a.free(buf);
    const order = try a.alloc(u32, V);
    defer a.free(order);

    // (a) SD1_P3 shortlist vs batched/rejection radix descent on a 255-way tied nucleus boundary.
    // Plain sequential f32 addition drifts below `lim` at id 240, whereas `s_gt + float(tie_before) * e_tau`
    // matches batched/rejection and hostDraw (id 45).
    {
        buf[0] = 0.0;
        for (1..256) |i| buf[i] = -0.25;
        for (256..V) |i| buf[i] = -0.75;
        @memcpy(buf[V .. 2 * V], buf[0..V]);
        const one_arr = try mlx.newData(buf.ptr, &[_]c_int{ 1, V }, .float32);
        defer _ = mlx.mlx_array_free(one_arr);
        const two_arr = try mlx.newData(buf.ptr, &[_]c_int{ 2, V }, .float32);
        defer _ = mlx.mlx_array_free(two_arr);

        const top_p: f32 = 0.9375678896903992;
        const key = [2]u32{ 127, 0 };
        const want = hostDraw(buf[0..V], order, 1.0, top_p, 256, 0.0, key).id;
        try testing.expectEqual(@as(u32, 45), want);

        for ([_]usize{ 1024, 512, 256 }) |tg| {
            ladderForTest(tg);
            const r1 = try routed(one_arr, 1.0, top_p, 256, 0.0, &.{key}, s);
            defer {
                _ = mlx.mlx_array_free(r1.tok);
                _ = mlx.mlx_array_free(r1.route);
            }
            const r2 = try routed(two_arr, 1.0, top_p, 256, 0.0, &.{ key, key }, s);
            defer {
                _ = mlx.mlx_array_free(r2.tok);
                _ = mlx.mlx_array_free(r2.route);
            }
            try mlx.check(mlx.mlx_array_eval(r1.tok));
            try mlx.check(mlx.mlx_array_eval(r1.route));
            try mlx.check(mlx.mlx_array_eval(r2.tok));
            const t1 = (try mlx.hostResult(u32, r1.tok, null))[0];
            const rt1 = (try mlx.hostResult(u32, r1.route, null))[0];
            const t2 = try mlx.hostResult(u32, r2.tok, null);
            try testing.expectEqual(@as(u32, 1), rt1);
            try testing.expectEqual(want, t1);
            try testing.expectEqual(want, t2[0]);
            try testing.expectEqual(want, t2[1]);

            const rj = try rejectionVerdict(two_arr, one_arr, &.{ t1, 0 }, 1, 1.0, top_p, 256, 0.0, &.{ .{ 0, 0, 1, 2, key[0], key[1] }, .{ 0, 0, 1, 2, key[0], key[1] } }, s);
            defer _ = mlx.mlx_array_free(rj);
            try mlx.check(mlx.mlx_array_eval(rj));
            const rv = try mlx.hostResult(u32, rj, null);
            try testing.expectEqual(@as(u32, 1), rv[0]);
            try testing.expectEqual(t1, rv[1]);
            try testing.expectEqual(want, rv[3]);

            // Excluded boundary token 240 must be rejected (0 support).
            const rj_ex = try rejectionVerdict(two_arr, one_arr, &.{ 240, 0 }, 1, 1.0, top_p, 256, 0.0, &.{ .{ 0, 0, 1, 2, key[0], key[1] }, .{ 0, 0, 1, 2, key[0], key[1] } }, s);
            defer _ = mlx.mlx_array_free(rj_ex);
            try mlx.check(mlx.mlx_array_eval(rj_ex));
            const rv_ex = try mlx.hostResult(u32, rj_ex, null);
            try testing.expectEqual(@as(u32, 0), rv_ex[0]);
            try testing.expectEqual(want, rv_ex[3]);
        }
    }

    // (b) SD1_P5 shortlist (route 2) with 1100 items in bin 0 and a 255-way tied nucleus boundary in bin 1
    // (`span_cnt = 255 <= TG` across all 3 TG rungs), using boundary-sensitive keys:
    // - `{3597, 0}` draws 1260 (detects excluding last retained tie)
    // - `{15035, 0}` draws 837 (detects erroneously including 1261, which would win)
    {
        @memset(buf, -std.math.inf(f32));
        buf[0] = 0.0;
        for (1..1100) |i| buf[i] = -0.1;
        for (1100..1355) |i| buf[i] = -0.75;
        @memcpy(buf[V .. 2 * V], buf[0..V]);
        const one_arr = try mlx.newData(buf.ptr, &[_]c_int{ 1, V }, .float32);
        defer _ = mlx.mlx_array_free(one_arr);
        const two_arr = try mlx.newData(buf.ptr, &[_]c_int{ 2, V }, .float32);
        defer _ = mlx.mlx_array_free(two_arr);

        const top_p: f32 = 0.96;
        for ([_]struct { key: [2]u32, want: u32 }{
            .{ .key = .{ 3597, 0 }, .want = 1260 },
            .{ .key = .{ 15035, 0 }, .want = 837 },
        }) |tc| {
            try testing.expectEqual(tc.want, hostDraw(buf[0..V], order, 1.0, top_p, 0, 0.0, tc.key).id);
            for ([_]usize{ 1024, 512, 256 }) |tg| {
                ladderForTest(tg);
                const r1 = try routed(one_arr, 1.0, top_p, 0, 0.0, &.{tc.key}, s);
                defer {
                    _ = mlx.mlx_array_free(r1.tok);
                    _ = mlx.mlx_array_free(r1.route);
                }
                const r2 = try routed(two_arr, 1.0, top_p, 0, 0.0, &.{ tc.key, tc.key }, s);
                defer {
                    _ = mlx.mlx_array_free(r2.tok);
                    _ = mlx.mlx_array_free(r2.route);
                }
                try mlx.check(mlx.mlx_array_eval(r1.tok));
                try mlx.check(mlx.mlx_array_eval(r1.route));
                try mlx.check(mlx.mlx_array_eval(r2.tok));
                const t1 = (try mlx.hostResult(u32, r1.tok, null))[0];
                const rt1 = (try mlx.hostResult(u32, r1.route, null))[0];
                const t2 = try mlx.hostResult(u32, r2.tok, null);
                try testing.expectEqual(@as(u32, 2), rt1);
                try testing.expectEqual(tc.want, t1);
                try testing.expectEqual(tc.want, t2[0]);
                try testing.expectEqual(tc.want, t2[1]);

                const rj = try rejectionVerdict(two_arr, one_arr, &.{ t1, 0 }, 1, 1.0, top_p, 0, 0.0, &.{ .{ 0, 0, 1, 2, tc.key[0], tc.key[1] }, .{ 0, 0, 1, 2, tc.key[0], tc.key[1] } }, s);
                defer _ = mlx.mlx_array_free(rj);
                try mlx.check(mlx.mlx_array_eval(rj));
                const rv = try mlx.hostResult(u32, rj, null);
                try testing.expectEqual(@as(u32, 1), rv[0]);
                try testing.expectEqual(t1, rv[1]);
                try testing.expectEqual(tc.want, rv[3]);
            }
        }
    }

    // (c) Large-vocab radix-vs-shortlist compensated prefix parity (V=262144):
    // IDs 0..255 sit in one thread's stripe at TG=1024; uncompensated radix bucket sums drift below `lim` at
    // ID 254 (drawing 254), whereas Neumaier-compensated radix matches SD1 shortlist and hostDraw (233).
    {
        const V3: usize = 262144;
        const buf3 = try a.alloc(f32, 2 * V3);
        defer a.free(buf3);
        const order3 = try a.alloc(u32, V3);
        defer a.free(order3);
        buf3[0] = 0.0;
        for (1..254) |i| buf3[i] = -0.25;
        buf3[254] = -0.45;
        buf3[255] = -0.45;
        for (256..V3) |i| buf3[i] = -0.75;
        @memcpy(buf3[V3 .. 2 * V3], buf3[0..V3]);
        const one_arr = try mlx.newData(buf3.ptr, &[_]c_int{ 1, V3 }, .float32);
        defer _ = mlx.mlx_array_free(one_arr);
        const two_arr = try mlx.newData(buf3.ptr, &[_]c_int{ 2, V3 }, .float32);
        defer _ = mlx.mlx_array_free(two_arr);

        const top_p: f32 = 0.9936;
        const key = [2]u32{ 448, 0 };
        const want = hostDraw(buf3[0..V3], order3, 1.0, top_p, 256, 0.0, key).id;
        try testing.expectEqual(@as(u32, 233), want);

        for ([_]usize{ 1024, 512, 256 }) |tg| {
            ladderForTest(tg);
            const r1 = try routed(one_arr, 1.0, top_p, 256, 0.0, &.{key}, s);
            defer {
                _ = mlx.mlx_array_free(r1.tok);
                _ = mlx.mlx_array_free(r1.route);
            }
            const r2 = try routed(two_arr, 1.0, top_p, 256, 0.0, &.{ key, key }, s);
            defer {
                _ = mlx.mlx_array_free(r2.tok);
                _ = mlx.mlx_array_free(r2.route);
            }
            try mlx.check(mlx.mlx_array_eval(r1.tok));
            try mlx.check(mlx.mlx_array_eval(r1.route));
            try mlx.check(mlx.mlx_array_eval(r2.tok));
            try mlx.check(mlx.mlx_array_eval(r2.route));
            const t1 = (try mlx.hostResult(u32, r1.tok, null))[0];
            const rt1 = (try mlx.hostResult(u32, r1.route, null))[0];
            const t2 = try mlx.hostResult(u32, r2.tok, null);
            const rt2 = try mlx.hostResult(u32, r2.route, null);
            try testing.expectEqual(@as(u32, 1), rt1);
            try testing.expectEqual(@as(u32, 2), rt2[0]);
            try testing.expectEqual(want, t1);
            try testing.expectEqual(want, t2[0]);
            try testing.expectEqual(want, t2[1]);

            const rj = try rejectionVerdict(two_arr, one_arr, &.{ 254, 0 }, 1, 1.0, top_p, 256, 0.0, &.{ .{ 0, 0, 1, 2, key[0], key[1] }, .{ 0, 0, 1, 2, key[0], key[1] } }, s);
            defer _ = mlx.mlx_array_free(rj);
            try mlx.check(mlx.mlx_array_eval(rj));
            const rv = try mlx.hostResult(u32, rj, null);
            try testing.expectEqual(@as(u32, 0), rv[0]);
            try testing.expectEqual(want, rv[3]);
        }
    }

    // (d) SD1_P4 -> SD1_P5 compensated `(tot_s, tot_c)` handoff parity (V=4096):
    // Rounding `s_above[gid]` to a single float before P5 drops compensation and lets excluded ID 3 slip
    // below `pz` (drawing 3), whereas passing `2 * sd1_g` `(tot_s, tot_c)` pairs matches host/batched/rejection (0).
    {
        @memset(buf, -std.math.inf(f32));
        buf[0] = 0.0;
        buf[1] = -8.02;
        buf[2] = -8.69;
        buf[3] = -8.8;
        for (4..1104) |i| buf[i] = -8.95;
        @memcpy(buf[V .. 2 * V], buf[0..V]);
        const one_arr = try mlx.newData(buf.ptr, &[_]c_int{ 1, V }, .float32);
        defer _ = mlx.mlx_array_free(one_arr);
        const two_arr = try mlx.newData(buf.ptr, &[_]c_int{ 2, V }, .float32);
        defer _ = mlx.mlx_array_free(two_arr);

        const top_p: f32 = 0.8750509023666382;
        const key = [2]u32{ 3081, 0 };
        const want = hostDraw(buf[0..V], order, 1.0, top_p, 0, 0.0, key).id;
        try testing.expectEqual(@as(u32, 0), want);

        for ([_]usize{ 1024, 512, 256 }) |tg| {
            ladderForTest(tg);
            const r1 = try routed(one_arr, 1.0, top_p, 0, 0.0, &.{key}, s);
            defer {
                _ = mlx.mlx_array_free(r1.tok);
                _ = mlx.mlx_array_free(r1.route);
            }
            const r2 = try routed(two_arr, 1.0, top_p, 0, 0.0, &.{ key, key }, s);
            defer {
                _ = mlx.mlx_array_free(r2.tok);
                _ = mlx.mlx_array_free(r2.route);
            }
            try mlx.check(mlx.mlx_array_eval(r1.tok));
            try mlx.check(mlx.mlx_array_eval(r1.route));
            try mlx.check(mlx.mlx_array_eval(r2.tok));
            const t1 = (try mlx.hostResult(u32, r1.tok, null))[0];
            const rt1 = (try mlx.hostResult(u32, r1.route, null))[0];
            const t2 = try mlx.hostResult(u32, r2.tok, null);
            try testing.expectEqual(@as(u32, 2), rt1);
            try testing.expectEqual(want, t1);
            try testing.expectEqual(want, t2[0]);
            try testing.expectEqual(want, t2[1]);

            const rj = try rejectionVerdict(two_arr, one_arr, &.{ 3, 0 }, 1, 1.0, top_p, 0, 0.0, &.{ .{ 0, 0, 1, 2, key[0], key[1] }, .{ 0, 0, 1, 2, key[0], key[1] } }, s);
            defer _ = mlx.mlx_array_free(rj);
            try mlx.check(mlx.mlx_array_eval(rj));
            const rv = try mlx.hostResult(u32, rj, null);
            try testing.expectEqual(@as(u32, 0), rv[0]);
            try testing.expectEqual(want, rv[3]);
        }
    }
}

test "sampler draw rejectionVerdict: REJ_P1..P5 edge cases (V=4099 bf16/f16, all-suppressed/NaN, min_p-only, do_k&&do_p descent, top_k=1, top_p=0, +inf, draft_q_rows=0)" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const saved_ladder = ladder_cell.get().*;
    defer ladder_cell.get().* = saved_ladder;

    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);
    const bk = [2]u32{ 0x243f6a88, 0x85a308d3 };
    const keys2 = [_][6]u32{
        .{ 11, 22, 33, 44, bk[0], bk[1] },
        .{ 55, 66, 77, 88, bk[0], bk[1] },
    };

    // 1. Non-div-4 vocab (V = 4099) across .float32, .bfloat16, and .float16 with tail winners at 4097/4098.
    {
        const V: usize = 4099;
        const vp = try a.alloc(f32, 2 * V);
        defer a.free(vp);
        const order = try a.alloc(u32, V);
        defer a.free(order);
        var prng = std.Random.DefaultPrng.init(0x4099_1328);
        const rnd = prng.random();
        for (0..V) |i| {
            vp[i] = -6.0 + rnd.float(f32) * 3.0;
            vp[V + i] = vp[i];
        }
        for (0..2) |r| {
            vp[r * V + 4097] = 5.5;
            vp[r * V + 4098] = 5.25;
            vp[r * V + 13] = 4.75;
        }
        const v_f32 = try mlx.newData(vp.ptr, &[_]c_int{ 2, @intCast(V) }, .float32);
        defer _ = mlx.mlx_array_free(v_f32);
        const d_f32 = try mlx.newData(vp.ptr, &[_]c_int{ 1, @intCast(V) }, .float32);
        defer _ = mlx.mlx_array_free(d_f32);

        for ([_]mlx.mlx_dtype{ .float32, .bfloat16, .float16 }) |dt| {
            var v_dt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_dt);
            var d_dt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(d_dt);
            var rt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rt);
            try mlx.check(mlx.mlx_astype(&v_dt, v_f32, dt, s));
            try mlx.check(mlx.mlx_astype(&d_dt, d_f32, dt, s));
            try mlx.check(mlx.mlx_astype(&rt, d_dt, .float32, s));
            try mlx.check(mlx.mlx_array_eval(rt));
            const host_rt = try mlx.hostResult(f32, rt, null);
            const want = hostDraw(host_rt, order, 1.0, 0.9, 16, 0.05, bk).id;

            const out = try rejectionVerdict(v_dt, d_dt, &.{ 4098, 0 }, 1, 1.0, 0.9, 16, 0.05, &keys2, s);
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
            const res = try mlx.hostResult(u32, out, null);
            try testing.expectEqual(@as(u32, 1), res[0]);
            try testing.expectEqual(@as(u32, 4098), res[1]);
            try testing.expectEqual(@as(u32, 0), res[2]);
            try testing.expectEqual(want, res[3]);
        }
    }

    // 2. All-suppressed (-inf) and all-NaN m == -INFINITY fallback at V = 4096.
    {
        const V: usize = 4096;
        const vp = try a.alloc(f32, 2 * V);
        defer a.free(vp);
        @memset(vp[0..V], -inf);
        @memset(vp[V .. 2 * V], nan);
        const v_arr = try mlx.newData(vp.ptr, &[_]c_int{ 2, @intCast(V) }, .float32);
        defer _ = mlx.mlx_array_free(v_arr);
        const d_arr = try mlx.newData(vp.ptr, &[_]c_int{ 1, @intCast(V) }, .float32);
        defer _ = mlx.mlx_array_free(d_arr);

        const out = try rejectionVerdict(v_arr, d_arr, &.{ 0, 0 }, 1, 1.0, 0.95, 40, 0.05, &keys2, s);
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        const res = try mlx.hostResult(u32, out, null);
        // Both sides fall back to token 0 with prob 1.0 at id 0, so drafting 0 accepts and bonus draws 0.
        try testing.expectEqual(@as(u32, 1), res[0]);
        try testing.expectEqual(@as(u32, 0), res[1]);
        try testing.expectEqual(@as(u32, 0), res[2]);
        try testing.expectEqual(@as(u32, 0), res[3]);

        // Drafting non-fallback token 7 when P_0 only has fallback support at 0 must reject and recover 0.
        const out_rej = try rejectionVerdict(v_arr, d_arr, &.{ 7, 0 }, 1, 1.0, 0.95, 40, 0.05, &keys2, s);
        defer _ = mlx.mlx_array_free(out_rej);
        try mlx.check(mlx.mlx_array_eval(out_rej));
        const res_rej = try mlx.hostResult(u32, out_rej, null);
        try testing.expectEqual(@as(u32, 0), res_rej[0]);
        try testing.expectEqual(@as(u32, 0), res_rej[1]);
        try testing.expectEqual(@as(u32, 0), res_rej[3]);
    }

    // 3. min_p-only early return (`!do_k && !do_p && do_m`), `top_k = 1`, `top_p = 0.0`, `+inf`, and `draft_q_rows = 0` at V = 4096.
    {
        const V: usize = 4096;
        const vp = try a.alloc(f32, 2 * V);
        defer a.free(vp);
        const order = try a.alloc(u32, V);
        defer a.free(order);
        for (0..V) |i| {
            const x = -8.0 - @as(f32, @floatFromInt(i % 64)) * 0.05;
            vp[i] = x;
            vp[V + i] = x;
        }
        for (0..2) |r| {
            vp[r * V + 10] = 4.0;
            vp[r * V + 20] = 3.5; // exp(-0.5) ~= 0.606 > min_p=0.5
            vp[r * V + 30] = 2.5; // exp(-1.5) ~= 0.223 < min_p=0.5 (excluded by min_p)
        }
        const v_arr = try mlx.newData(vp.ptr, &[_]c_int{ 2, @intCast(V) }, .float32);
        defer _ = mlx.mlx_array_free(v_arr);
        const d_arr = try mlx.newData(vp.ptr, &[_]c_int{ 1, @intCast(V) }, .float32);
        defer _ = mlx.mlx_array_free(d_arr);

        // (3a) min_p-only: id 20 survives and accepts; id 30 is filtered out so drafting 30 rejects; bonus matches hostDraw.
        const want_mp = hostDraw(vp[0..V], order, 1.0, 1.0, 0, 0.5, bk).id;
        const r_mp_acc = try rejectionVerdict(v_arr, d_arr, &.{ 20, 0 }, 1, 1.0, 1.0, 0, 0.5, &keys2, s);
        defer _ = mlx.mlx_array_free(r_mp_acc);
        try mlx.check(mlx.mlx_array_eval(r_mp_acc));
        const res_mp_acc = try mlx.hostResult(u32, r_mp_acc, null);
        try testing.expectEqual(@as(u32, 1), res_mp_acc[0]);
        try testing.expectEqual(@as(u32, 20), res_mp_acc[1]);
        try testing.expectEqual(want_mp, res_mp_acc[3]);

        const r_mp_rej = try rejectionVerdict(v_arr, d_arr, &.{ 30, 0 }, 1, 1.0, 1.0, 0, 0.5, &keys2, s);
        defer _ = mlx.mlx_array_free(r_mp_rej);
        try mlx.check(mlx.mlx_array_eval(r_mp_rej));
        const res_mp_rej = try mlx.hostResult(u32, r_mp_rej, null);
        try testing.expectEqual(@as(u32, 0), res_mp_rej[0]);
        try testing.expectEqual(want_mp, res_mp_rej[1]);

        // (3b) top_k = 1: only argmax (10) survives.
        const r_k1 = try rejectionVerdict(v_arr, d_arr, &.{ 20, 0 }, 1, 1.0, 0.95, 1, 0.0, &keys2, s);
        defer _ = mlx.mlx_array_free(r_k1);
        try mlx.check(mlx.mlx_array_eval(r_k1));
        const res_k1 = try mlx.hostResult(u32, r_k1, null);
        try testing.expectEqual(@as(u32, 0), res_k1[0]);
        try testing.expectEqual(@as(u32, 10), res_k1[1]);
        try testing.expectEqual(@as(u32, 10), res_k1[3]);

        // (3c) top_p = 0.0: nucleus collapses to argmax (10).
        const r_p0 = try rejectionVerdict(v_arr, d_arr, &.{ 10, 0 }, 1, 1.0, 0.0, 0, 0.0, &keys2, s);
        defer _ = mlx.mlx_array_free(r_p0);
        try mlx.check(mlx.mlx_array_eval(r_p0));
        const res_p0 = try mlx.hostResult(u32, r_p0, null);
        try testing.expectEqual(@as(u32, 1), res_p0[0]);
        try testing.expectEqual(@as(u32, 10), res_p0[1]);
        try testing.expectEqual(@as(u32, 10), res_p0[3]);

        // (3d) draft_q_rows == 0: every row takes the non-stochastic P_r draw branch.
        const want_q0 = hostDraw(vp[0..V], order, 1.0, 0.9, 16, 0.05, bk).id;
        const r_q0 = try rejectionVerdict(v_arr, d_arr, &.{ want_q0, 0 }, 0, 1.0, 0.9, 16, 0.05, &keys2, s);
        defer _ = mlx.mlx_array_free(r_q0);
        try mlx.check(mlx.mlx_array_eval(r_q0));
        const res_q0 = try mlx.hostResult(u32, r_q0, null);
        try testing.expectEqual(@as(u32, 1), res_q0[0]);
        try testing.expectEqual(want_q0, res_q0[1]);
        try testing.expectEqual(@as(u32, 0), res_q0[2]);
        try testing.expectEqual(want_q0, res_q0[3]);

        // (3e) +inf logits clamp to FLT_MAX and dominate all finite logits.
        vp[200] = inf;
        vp[V + 200] = inf;
        const v_inf = try mlx.newData(vp.ptr, &[_]c_int{ 2, @intCast(V) }, .float32);
        defer _ = mlx.mlx_array_free(v_inf);
        const d_inf = try mlx.newData(vp.ptr, &[_]c_int{ 1, @intCast(V) }, .float32);
        defer _ = mlx.mlx_array_free(d_inf);
        const r_inf = try rejectionVerdict(v_inf, d_inf, &.{ 200, 0 }, 1, 1.0, 0.9, 32, 0.05, &keys2, s);
        defer _ = mlx.mlx_array_free(r_inf);
        try mlx.check(mlx.mlx_array_eval(r_inf));
        const res_inf = try mlx.hostResult(u32, r_inf, null);
        try testing.expectEqual(@as(u32, 1), res_inf[0]);
        try testing.expectEqual(@as(u32, 200), res_inf[1]);
        try testing.expectEqual(@as(u32, 200), res_inf[3]);
    }

    // 4. `do_k && do_p` radix descent at V = 4096 (> TG items in cut bin forces REJ_P3 descent across TG=1024 and TG=256).
    {
        const V: usize = 4096;
        const vp = try a.alloc(f32, 2 * V);
        defer a.free(vp);
        const order = try a.alloc(u32, V);
        defer a.free(order);
        var prng = std.Random.DefaultPrng.init(0x709c_d07b);
        const rnd = prng.random();
        for (0..V) |i| {
            // 1500 items packed in [10.0, 10.4] (single bin > TG=1024) with top_k=1200 and top_p=0.6.
            vp[i] = if (i < 1500) (10.0 + rnd.float(f32) * 0.4) else (-8.0 + rnd.float(f32) * 0.5);
            vp[V + i] = vp[i];
        }
        const v_arr = try mlx.newData(vp.ptr, &[_]c_int{ 2, @intCast(V) }, .float32);
        defer _ = mlx.mlx_array_free(v_arr);
        const d_arr = try mlx.newData(vp.ptr, &[_]c_int{ 1, @intCast(V) }, .float32);
        defer _ = mlx.mlx_array_free(d_arr);
        const want = hostDraw(vp[0..V], order, 1.0, 0.6, 1200, 0.0, bk).id;
        for ([_]u32{ 1024, 256 }) |g| {
            ladderForTest(g);
            const out = try rejectionVerdict(v_arr, d_arr, &.{ want, 0 }, 1, 1.0, 0.6, 1200, 0.0, &keys2, s);
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
            const res = try mlx.hostResult(u32, out, null);
            try testing.expectEqual(@as(u32, 1), res[0]);
            try testing.expectEqual(want, res[1]);
            try testing.expectEqual(want, res[3]);
        }
    }
}
