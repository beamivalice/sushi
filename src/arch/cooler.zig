//! What every load on the engine of our own owes, whatever its arch, in one place:
//! - every Cooler arch serves on the static bill's ledger (`bills.ledgerArch`) with planned narrow forwards and bounded
//!   wide arena regions;
//! - a request's end closes its pass and leaves the pool at most its resting cap of free buffers (0 for ledger loads);
//! - an unload leaves the pool empty;
//! - a load whose warm fails does not serve (`model_load`'s warm), and a load whose warm ends is sealed: a pipeline made
//!   after it is late.
const std = @import("std");
const mlx = @import("../mlx.zig");
const registry = @import("registry.zig");
const model_mod = @import("../model.zig");
const cooler_side = @import("../cooler_side.zig");
const generate = @import("../generate.zig");
const decode_constraints = @import("../text/decode_constraints.zig");
const sampler = @import("../sampler.zig");
const sampler_draw = @import("../sampler_draw.zig");
const sample_arena = @import("../tensor/plan/sample_arena.zig");
const ModelConfig = model_mod.ModelConfig;
const Trunk = @import("../trunk.zig").Trunk;
const Generator = generate.Generator;

const onEngine = cooler_side.onEngine;

/// PURE: the free buffers a request's end leaves the pool at most. Every Cooler arch is on the ledger,
/// so its pool keeps no free buffer past a request.
pub fn restCap(_: *const ModelConfig) u64 {
    return 0;
}

fn trimTo(bytes: u64) void {
    mlx.engine.budget(bytes) catch {};
    mlx.engine.budget(std.math.maxInt(u64)) catch {};
}

/// A request on the model of `config` ended: its pass closes, and the free buffers past its resting cap go back. Every
/// Cooler arch's: the rest is what its ledger parks. An arch with its own caps keeps the rest as its cap in force
/// (DeepSeek lifts it around a restore); for the rest no cap stays.
pub fn endRequest(config: *const ModelConfig) void {
    closeRequest(config);
    rest(config);
}

/// The request's pass closes; a slot that frees buffers frees them after this and before `rest`.
pub fn closeRequest(config: *const ModelConfig) void {
    if (!onEngine(config)) return;
    @import("cooler_pipelines.zig").requestEnded();
    mlx.engine.close();
}

/// The free buffers past the resting cap go back, after everything the request held is freed.
pub fn rest(config: *const ModelConfig) void {
    if (!onEngine(config)) return;
    trimTo(restCap(config));
}

/// The model of `config` is unloaded: the pool's free buffers go, then any cap, since a cap is a forward's and the
/// next load makes tensors before any.
pub fn unloadModel(config: *const ModelConfig) void {
    abortFailedLoad(config, true);
}

/// A Cooler load failed before publishing a model: close its pass and release free pool buffers, and clear the
/// process-wide pipeline manifest state only when this load had already entered manifest settlement (so an early
/// weight-load failure on a second model load does not clobber an already-resident Cooler model's manifest).
pub fn abortFailedLoad(config: *const ModelConfig, manifest_settled: bool) void {
    if (!onEngine(config)) return;
    if (manifest_settled) @import("cooler_pipelines.zig").modelUnloaded();
    mlx.engine.close();
    trimTo(0);
}

/// A model went before its warm ended (`Trunk.warm_seal` still held): the seal its build lifted stands again.
pub fn warmAbandoned(seal: ?mlx.engine.Seal) void {
    if (seal) |s| s.end();
}

/// A load that plans makes its arena: on the ledger once its chunk is fixed, before its warm, so the warm runs what a
/// request runs (D107); else at its warm's end. An arch that declares `planBuild` sizes its arena regions (`planRecord`);
/// any other serves on the pool.
pub fn planLoad(xfm: *Trunk) !void {
    // The warm's free buffers leave the pool before the arena is made, so the two never stand together.
    mlx.engine.close();
    mlx.engine.trim();
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime @hasDecl(registry.Mod(t), "planBuild")) try registry.Mod(t).planBuild(m),
    }
}

/// A load on the ledger records its plans before its warm (D98), so its chunk is chosen on the arena they and the
/// region ask (`planArena`); an arch that declares no `planRecord` records none. `tower` is passed directly so encode
/// probes run without ad-hoc state back-channels.
pub fn planRecord(xfm: *Trunk, tower: ?*@import("media.zig").Tower) !void {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime @hasDecl(registry.Mod(t), "planRecord")) try registry.Mod(t).planRecord(m, tower),
    }
}

/// The arena the plans of `xfm` hold with prefill chunks of `chunk` rows, as Metal allocates it (whole pages); null for a
/// load that planned none.
pub fn planArena(xfm: *Trunk, chunk: u32) !?u64 {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime @hasDecl(registry.Mod(t), "planArena")) {
            const bytes = (try registry.Mod(t).planArena(m, chunk)) orelse return null;
            return std.mem.alignForward(u64, bytes, @import("../tensor/pool_class.zig").page_bytes);
        },
    }
    return null;
}

/// A sample on a load whose arch plans its samples (docs/bill_redesign.md, D24): from `beginSample` to `end` (or `token`,
/// or `fail`) the sampler's work from the logits to the token is one narrow execution on the shared arena region. An arch that
/// declares `sampleBegin` answers whether one began; every other load samples as before.
pub const Sample = struct {
    xfm: *Trunk,
    on: bool,

    /// The execution ends.
    pub fn end(run: Sample) !void {
        if (!run.on) return;
        switch (registry.handleOf(run.xfm)) {
            inline else => |m, t| if (comptime @hasDecl(registry.Mod(t), "sampleBegin")) return registry.Mod(t).sampleEnd(m),
        }
    }

    /// `lazy` (a draw's token, owned) as a token that outlives the execution, which ends: the arch's own block holds it.
    pub fn token(run: Sample, lazy: mlx.mlx_array) !mlx.mlx_array {
        if (!run.on) return lazy;
        switch (registry.handleOf(run.xfm)) {
            inline else => |m, t| if (comptime @hasDecl(registry.Mod(t), "sampleBegin")) return registry.Mod(t).sampleToken(m, lazy),
        }
        return lazy;
    }

    /// The sampler failed inside the execution, which aborts cleanly.
    pub fn fail(run: Sample) void {
        if (!run.on) return;
        switch (registry.handleOf(run.xfm)) {
            inline else => |m, t| if (comptime @hasDecl(registry.Mod(t), "sampleBegin")) registry.Mod(t).sampleFail(m),
        }
    }
};

/// A forward's input ids [1, n] where the arch of `xfm` holds them in a block of its own (`forwardIds`, a load on the
/// static bill); null for every other load, whose input the caller makes.
pub fn forwardIds(xfm: *Trunk, ids: []const i32) !?mlx.mlx_array {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime @hasDecl(registry.Mod(t), "forwardIds")) return registry.Mod(t).forwardIds(m, ids),
    }
    return null;
}

/// A forced call's token `id` in the form the load's draws read a token in flight (`Sample.token`'s), or null where the
/// arch plans no samples and the token stays the host array of its id.
pub fn forcedToken(xfm: *Trunk, id: u32) !?mlx.mlx_array {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime @hasDecl(registry.Mod(t), "sampleForced")) return registry.Mod(t).sampleForced(m, id),
    }
    return null;
}

pub fn beginSample(xfm: *Trunk, mix: @import("../sampler.zig").Mix) !Sample {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime @hasDecl(registry.Mod(t), "sampleBegin")) return .{ .xfm = xfm, .on = try registry.Mod(t).sampleBegin(m, mix) },
    }
    return .{ .xfm = xfm, .on = false };
}

/// Narrow arena scope for speculative round glue ops on planned Cooler loads.
pub const Glue = struct {
    xfm: *Trunk,
    on: bool,

    pub fn keep(g: Glue, arr: *mlx.mlx_array) !void {
        if (!g.on or arr.ctx == null) return;
        switch (registry.handleOf(g.xfm)) {
            inline else => |m, t| if (comptime @hasDecl(registry.Mod(t), "glueKeep")) return registry.Mod(t).glueKeep(m, arr),
        }
    }

    pub fn end(g: Glue) !void {
        if (!g.on) return;
        switch (registry.handleOf(g.xfm)) {
            inline else => |m, t| if (comptime @hasDecl(registry.Mod(t), "glueEnd")) return registry.Mod(t).glueEnd(m),
        }
    }

    pub fn abort(g: Glue) void {
        if (!g.on) return;
        switch (registry.handleOf(g.xfm)) {
            inline else => |m, t| if (comptime @hasDecl(registry.Mod(t), "glueAbort")) registry.Mod(t).glueAbort(m),
        }
    }
};

pub fn beginGlue(xfm: *Trunk) !Glue {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime @hasDecl(registry.Mod(t), "glueBegin")) {
            return .{ .xfm = xfm, .on = try registry.Mod(t).glueBegin(m) };
        },
    }
    return .{ .xfm = xfm, .on = false };
}

/// Wide arena scope for chunk-sized DFlash2 prefill context appends on planned Cooler loads.
pub const WideGlue = struct {
    xfm: *Trunk,
    on: bool,

    pub fn end(g: WideGlue) !void {
        if (!g.on) return;
        switch (registry.handleOf(g.xfm)) {
            inline else => |m, t| if (comptime @hasDecl(registry.Mod(t), "glueEndWide")) return registry.Mod(t).glueEndWide(m),
        }
    }

    pub fn abort(g: WideGlue) void {
        if (!g.on) return;
        switch (registry.handleOf(g.xfm)) {
            inline else => |m, t| if (comptime @hasDecl(registry.Mod(t), "glueAbortWide")) registry.Mod(t).glueAbortWide(m),
        }
    }
};

pub fn beginWideGlue(xfm: *Trunk) !WideGlue {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime @hasDecl(registry.Mod(t), "glueBeginWide")) {
            return .{ .xfm = xfm, .on = try registry.Mod(t).glueBeginWide(m) };
        },
    }
    return .{ .xfm = xfm, .on = false };
}

/// Default warm logit dtypes for architectures that do not pin a single output logit dtype.
pub const default_warm_logits_dtypes: []const mlx.mlx_dtype = &.{ .float32, .bfloat16 };

/// Output logit dtypes emitted by `tag`'s forward path, preserving sample-arena sizing contracts during warm.
pub fn warmLogitsDtypes(tag: registry.Tag) []const mlx.mlx_dtype {
    return switch (tag) {
        inline else => |t| if (comptime @hasDecl(registry.Mod(t), "warm_logits_dtypes"))
            registry.Mod(t).warm_logits_dtypes
        else
            default_warm_logits_dtypes,
    };
}

/// A warm of the Cooler load of `xfm` begins: it asks the pool by design until its seal (`warmEnded`), so the load's
/// gate opens, in force for the turn it runs in; a load's warm after its seal too.
pub fn warmBegins(xfm: *Trunk) void {
    xfm.cooler_budget.gate = .open;
    mlx.engine.gatePool(.open);
}

/// The Cooler load of `xfm` ended its warm: a pipeline made from here is late (`engine.seal`), and the warm's transients
/// leave the pool, so the load's memory reading is the model's.
pub fn warmEnded(xfm: *Trunk) void {
    xfm.warm_seal = null;
    mlx.engine.seal(true);
    mlx.engine.close();
    mlx.engine.trim();
    // Past the seal a load on the engine closes the pool for its turns: an ask outside a wide phase is
    // refused by name (D64).
    xfm.cooler_budget.gate = if (@import("../bills_ledger.zig").ledgerArch(&xfm.config)) .refuse else .open;
}

/// What a load on the engine of our own owes the engine while it reads its weights and builds its model, in one place
/// for every arch: the engine on before the first weight is wrapped, every region the load makes wrapped as the
/// engine's, no cap of an earlier model's forward in force from its first weight, and while the model builds the
/// engine's scope held (to the unload, `arch_handle.destroy`) and the seal of an earlier load lifted, standing again if
/// this one fails.
pub const LoadScope = struct {
    on: bool,
    held: bool = false,
    seal: ?mlx.engine.Seal = null,

    /// The weights of `config` are read from here to `end`, under no cap of an earlier model's forward.
    pub fn weights(config: *const ModelConfig) error{EngineBudget}!LoadScope {
        const on = cooler_side.onEngine(config);
        if (on) {
            mlx.engine.enable();
            mlx.engine.budget(std.math.maxInt(u64)) catch return error.EngineBudget;
        }
        mlx.engine.own_weights = on;
        return .{ .on = on };
    }

    /// The model of `config` is built from here to `end` (or `fail`): the hold it takes is the model's to its unload.
    pub fn build(config: *const ModelConfig) error{EngineBudget}!LoadScope {
        const on = cooler_side.onEngine(config);
        if (!on) return .{ .on = false };
        mlx.engine.hold();
        errdefer @import("handle.zig").engineHoldEnd();
        mlx.engine.budget(std.math.maxInt(u64)) catch return error.EngineBudget;
        mlx.engine.own_weights = true;
        return .{ .on = true, .held = true, .seal = mlx.engine.unsealed() };
    }

    /// The weights are read or the model is built: the model keeps its hold, and its seal (`Trunk.warm_seal`) stays
    /// lifted until its warm ends (`warmEnded`) or the model goes.
    pub fn end(_: LoadScope) void {
        mlx.engine.own_weights = false;
    }

    /// The build failed: the hold goes and the earlier seal stands again.
    pub fn fail(self: LoadScope) void {
        mlx.engine.own_weights = false;
        if (self.seal) |s| s.end();
        if (self.held) @import("handle.zig").engineHoldEnd();
    }
};

/// True when all joined rows are homogeneous, finite, unseeded, unconstrained, and have no active history penalties,
/// so they can execute inside one batched `sampler.sampleRowsLazy` graph.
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

/// Shared Cooler joined-row sampler (`qwen4`, `dsv41`, `hy4flash`).
///
/// Returns `false` when `sample` is unplanned so the caller falls back to the un-planned sampler.
/// When `batch_cap >= 2` and the batch qualifies under `sampleRowsBatchable`, runs one batched
/// `sampler.sampleRowsLazy` execution inside a single `beginSample` scope and one GPU eval.
/// Otherwise chunks up to `sample_arena.token_slots / 2` slots per `mlx_eval`, keeping each sampled
/// token inside the fixed sample token ring (`run.token(lazy)`).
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
        const run = try beginSample(xfm, .{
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
                const data = mlx.mlx_array_data_uint32(lazy) orelse return error.MlxError;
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
            const run = try beginSample(xfm, step.mix());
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

/// A step of a load that makes its own pipelines outside the model's build (an image tower's load or warm): the seal is
/// lifted for it and stands again at `end`. Null on MLX.
pub fn making(on: bool) ?mlx.engine.Seal {
    return if (on) mlx.engine.unsealed() else null;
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

    // Active penalty with empty history stays batchable; once generated_ids is non-empty it is not.
    const pen = [_]sampler.SamplingParams{
        .{ .temperature = 0.7, .repeat_penalty = 1.1 },
        .{ .temperature = 0.7, .repeat_penalty = 1.1 },
    };
    try t.expect(sampleRowsBatchable(&gens, &pen));
    defer g1.generated_ids.deinit(t.allocator);
    try g1.generated_ids.append(t.allocator, 42);
    try t.expect(!sampleRowsBatchable(&gens, &pen));
    g1.generated_ids.clearRetainingCapacity();

    // Any constrained slot (on Generator.sampling or direct SamplingParams) disqualifies batched sampling.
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

test "cooler: warmLogitsDtypes dispatches each enabled arch's declaration or default" {
    const t = std.testing;
    inline for (comptime std.enums.values(registry.Tag)) |tag| {
        const expected = if (comptime @hasDecl(registry.Mod(tag), "warm_logits_dtypes"))
            registry.Mod(tag).warm_logits_dtypes
        else
            default_warm_logits_dtypes;
        const got = warmLogitsDtypes(tag);
        try t.expect(got.len > 0);
        try t.expectEqualSlices(mlx.mlx_dtype, expected, got);
    }
}

test "serve: followLoop is a no-op for null handle and non-follower arch handles" {
    const arch_serve = @import("serve.zig");
    try arch_serve.followLoop(null);
    inline for (comptime std.enums.values(registry.Tag)) |tag| {
        if (comptime !@hasDecl(registry.Mod(tag), "followLoop")) {
            var xfm: Trunk = undefined;
            xfm.arch = tag;
            try arch_serve.followLoop(registry.handleOf(&xfm));
        }
    }
}
