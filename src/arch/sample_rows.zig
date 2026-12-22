//! Shared Cooler joined-row sampling helpers (`sampleRowsBatchable`, `sampleJoinedRows`),
//! split out of `src/arch/handle.zig` so `arch/handle.zig` never imports `generate.zig` or `sampler.zig`.
const std = @import("std");
const arch_handle = @import("handle.zig");
const decode_constraints = @import("../text_chat.zig").decode_constraints;
const generate = @import("../generate.zig");
const mlx = @import("../tensor.zig");
const sample_arena = @import("../tensor/plan/sample_arena.zig");
const sampler = @import("../sampler.zig");
const sampler_draw = @import("../sampler_draw.zig");
const trunk_mod = @import("../trunk.zig");

const Trunk = trunk_mod.Trunk;
const Generator = generate.Generator;

/// True when all joined rows are homogeneous, finite, unseeded, unconstrained, and have no active history penalties.
pub fn sampleRowsBatchable(gens: []const *const Generator, params: []const sampler.SamplingParams) bool {
    if (gens.len == 0 or gens.len != params.len) return false;
    const p0 = params[0];
    if (!std.math.isFinite(p0.temperature) or !std.math.isFinite(p0.top_p) or !std.math.isFinite(p0.min_p)) return false;
    if (sampler.sampleRowsAnySeed(params) or !sampler.sampleRowsHomogeneous(params)) return false;
    for (gens, params) |gen, sp| {
        if (gen.sampling.constraint != null or sp.constraint != null) return false;
        if (sampler.penaltyActive(sp) and gen.generated_ids.items.len > 0) return false;
    }
    return true;
}

/// Shared Cooler joined-row sampler across planned Cooler architectures.
pub fn sampleJoinedRows(
    xfm: *Trunk,
    sample: *const sample_arena.State,
    batch_cap: usize,
    gens: []const *Generator,
    rows: []const mlx.mlx_array,
    params: []sampler.SamplingParams,
    out: []i32,
) !bool {
    if (!sample.planned) return false;
    std.debug.assert(gens.len == rows.len and rows.len == params.len and out.len == rows.len);
    if (rows.len == 0) return true;

    const s = xfm.outStream();
    if (batch_cap >= 2 and rows.len <= sampler_draw.max_rows and rows.len <= batch_cap and sampleRowsBatchable(gens, params)) {
        const use_verdict_root = sample.rows_max >= rows.len;
        const run = try arch_handle.beginSample(xfm, .{
            .entry = if (use_verdict_root) .verdict else .step,
            .rows = if (use_verdict_root) @intCast(rows.len) else 1,
            .suppress = params[0].suppress_mask != null,
            .greedy = sampler.isGreedyTemperature(params[0].temperature),
        });
        var run_done = !run.on;
        errdefer if (!run_done) run.fail();
        {
            const lazy = try sampler.sampleRowsLazy(rows, params, s);
            defer _ = mlx.mlx_array_free(lazy);
            try mlx.check(mlx.mlx_array_eval(lazy));
            if (rows.len == 1) {
                try mlx.check(mlx.mlx_array_item_int32(&out[0], lazy));
            } else {
                const data = mlx.mlx_array_data_uint32(lazy) orelse return error.TensorError;
                for (out, data[0..rows.len]) |*dst, v| dst.* = @intCast(v);
            }
        }
        if (!run_done) {
            run_done = true;
            try run.end();
        }
        for (params) |*sp| sp.draw +%= 1;
        return true;
    }

    const chunk_max = sample_arena.token_slots / 2;
    var base: usize = 0;
    while (base < rows.len) {
        const count = @min(chunk_max, rows.len - base);
        var kept: [chunk_max]mlx.mlx_array = undefined;
        var made: usize = 0;
        defer for (kept[0..made]) |k| {
            _ = mlx.mlx_array_free(k);
        };
        for (0..count) |j| {
            const i = base + j;
            const step = gens[i].stepFor(rows[i]);
            const run = try arch_handle.beginSample(xfm, step.mix());
            const lazy = sampler.sampleStep(std.heap.page_allocator, step, s) catch |e| {
                run.fail();
                return e;
            };
            kept[j] = try run.token(lazy);
            made = j + 1;
        }
        const vec = mlx.mlx_vector_array_new_data(&kept, made);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
        for (0..count) |j| {
            const i = base + j;
            var token: i32 = 0;
            try mlx.check(mlx.mlx_array_item_int32(&token, kept[j]));
            out[i] = token;
            params[i].draw +%= 1;
        }
        base += count;
    }
    return true;
}

test "cooler: sampleRowsBatchable checks emptiness, seeds, homogeneity, constraints, and penalty history" {
    const t = std.testing;
    try t.expect(!sampleRowsBatchable(&.{}, &.{}));

    var g0: Generator = undefined;
    g0.sampling = .{ .temperature = 0.7 };
    g0.generated_ids = .empty;
    var g1: Generator = undefined;
    g1.sampling = .{ .temperature = 0.7 };
    g1.generated_ids = .empty;
    const gens = [_]*const Generator{ &g0, &g1 };

    const homo = [_]sampler.SamplingParams{ .{ .temperature = 0.7 }, .{ .temperature = 0.7 } };
    try t.expect(sampleRowsBatchable(&gens, &homo));

    const seeded = [_]sampler.SamplingParams{ .{ .temperature = 0.7, .seed = 42 }, .{ .temperature = 0.7 } };
    try t.expect(!sampleRowsBatchable(&gens, &seeded));

    const hetero = [_]sampler.SamplingParams{ .{ .temperature = 0.7 }, .{ .temperature = 0.0 } };
    try t.expect(!sampleRowsBatchable(&gens, &hetero));

    const pen = [_]sampler.SamplingParams{
        .{ .temperature = 0.7, .repeat_penalty = 1.1 },
        .{ .temperature = 0.7, .repeat_penalty = 1.1 },
    };
    try t.expect(sampleRowsBatchable(&gens, &pen));
    defer g1.generated_ids.deinit(t.allocator);
    try g1.generated_ids.append(t.allocator, 42);
    try t.expect(!sampleRowsBatchable(&gens, &pen));
    g1.generated_ids.clearRetainingCapacity();

    var dummy_constraint: decode_constraints.Constraint = undefined;
    g0.sampling.constraint = &dummy_constraint;
    try t.expect(!sampleRowsBatchable(&gens, &homo));
    g0.sampling.constraint = null;
    try t.expect(sampleRowsBatchable(&gens, &homo));
    const direct_constrained = [_]sampler.SamplingParams{
        .{ .temperature = 0.7 },
        .{ .temperature = 0.7, .constraint = &dummy_constraint },
    };
    try t.expect(!sampleRowsBatchable(&gens, &direct_constrained));
}

test "cooler: sampleRowsBatchable rejects non-finite temperature, top_p, and min_p at len == 1 and len >= 2" {
    const t = std.testing;
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);

    var g0: Generator = undefined;
    g0.sampling = .{ .temperature = 0.7 };
    g0.generated_ids = .empty;
    var g1: Generator = undefined;
    g1.sampling = .{ .temperature = 0.7 };
    g1.generated_ids = .empty;
    const gens1 = [_]*const Generator{&g0};
    const gens2 = [_]*const Generator{ &g0, &g1 };

    const finite1 = [_]sampler.SamplingParams{.{ .temperature = 0.7 }};
    try t.expect(sampleRowsBatchable(&gens1, &finite1));

    const bad_params = [_]sampler.SamplingParams{
        .{ .temperature = nan },
        .{ .temperature = inf },
        .{ .temperature = -inf },
        .{ .temperature = 0.7, .top_p = nan },
        .{ .temperature = 0.7, .top_p = inf },
        .{ .temperature = 0.7, .min_p = nan },
        .{ .temperature = 0.7, .min_p = -inf },
    };
    for (bad_params) |bad| {
        const p1 = [_]sampler.SamplingParams{bad};
        const p2 = [_]sampler.SamplingParams{ bad, bad };
        try t.expect(!sampleRowsBatchable(&gens1, &p1));
        try t.expect(!sampleRowsBatchable(&gens2, &p2));
    }
}

test "cooler: sampleJoinedRows returns false when unplanned and true on empty rows" {
    const t = std.testing;
    var xfm: Trunk = undefined;
    var sample: sample_arena.State = .{};
    try t.expect(!try sampleJoinedRows(&xfm, &sample, 4, &.{}, &.{}, &.{}, &.{}));

    sample.planned = true;
    try t.expect(try sampleJoinedRows(&xfm, &sample, 4, &.{}, &.{}, &.{}, &.{}));
}
