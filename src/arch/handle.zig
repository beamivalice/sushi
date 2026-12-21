//! Unified runtime, lifecycle, handle, Cooler, load, serve, state, MoE, and adaptive dispatch
//! across enabled architectures (`RuntimeTraits`).
//!
//! Every optional runtime hook resolves at compile time via `registry.Mod(t).runtime_traits`
//! (zero stringly-typed lookups, zero `@hasDecl` hook probes).
const std = @import("std");
const ablation_mod = @import("../ablation.zig");
const cache_transfer = @import("../cache_transfer.zig");
const cooler_side = @import("../cooler_side.zig");
const core = @import("../tensor/core.zig");
const decode_constraints = @import("../text/decode_constraints.zig");
const dflash_mod = @import("../dflash.zig");
const generate = @import("../generate.zig");
const kv_quant_config = @import("../kv_quant_config.zig");
const mlx = @import("../mlx.zig");
const model = @import("../model.zig");
const model_handle = @import("../model_handle.zig");
const model_registry = @import("../model_registry.zig");
const model_weights = @import("../model_weights.zig");
const mrope = @import("../mrope.zig");
const mtp = @import("../mtp.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const sample_arena = @import("../tensor/plan/sample_arena.zig");
const sampler = @import("../sampler.zig");
const sampler_draw = @import("../sampler_draw.zig");
const sushi_exl3 = @import("sushi_exl3");
const tokenizer_mod = @import("../text/tokenizer.zig");
const transient_peak = @import("../transient_peak.zig");
const trunk_mod = @import("../trunk.zig");
const arch_config = @import("config.zig");
const registry = @import("registry.zig");
const traits = @import("traits.zig");
const expectError = @import("../test_expect.zig").expectError;

const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;
const ModelConfig = model.ModelConfig;
const Weights = model_weights.Weights;
const Generator = generate.Generator;
const tags = std.enums.values(registry.Tag);

pub const Handle = registry.Arch;
pub const ablation = ablation_mod;
pub const LoadLog = traits.LoadLog;
pub const Prepared = traits.PreparedDrafter;
pub const RefusalKind = traits.RefusalKind;
pub const ownStream = cooler_side.stream;
const onEngineConfig = cooler_side.onEngine;

fn rt(comptime t: registry.Tag) traits.RuntimeTraits {
    return registry.Mod(t).runtime_traits;
}

// ============================================================================
// Handle & Engine Side Ownership
// ============================================================================

/// The handle of a model built as `t.arch`.
pub fn handleOf(t: *Trunk) Handle {
    return registry.handleOf(t);
}

/// The handle of a trunk a test built by hand, which carries no arch stamp: it dispatches as the first built arch
/// wherever the tag decides, whatever its config names; every read through `trunk` is the same on each prong.
pub fn fixtureHandle(t: *Trunk) Handle {
    t.arch = std.enums.values(registry.Tag)[0];
    return handleOf(t);
}

/// The engine state the generic paths run on: an arch's `host(m)` when its `Model` is not that state, else the
/// `Model` itself.
pub fn trunk(h: Handle) *Trunk {
    return switch (h) {
        inline else => |m, t| if (comptime @TypeOf(m) == *Trunk) m else rt(t).host.?(m),
    };
}

/// Resizes an arch's live conversation seats in place when idle (`true` when applied or arch uses no seat array).
pub fn reconfigSeats(h: Handle, n: u32) bool {
    return switch (h) {
        inline else => |m, t| if (comptime rt(t).reconfig_seats) |f|
            f(if (comptime @TypeOf(m) == *Trunk) m else rt(t).host.?(m), n)
        else
            true,
    };
}

/// Reconfigures an already-loaded loop adapter's scalar/pass parameters in place when idle (`true` when applied).
pub fn reconfigLoopParams(
    h: Handle,
    allocator: std.mem.Allocator,
    cfg: *ModelConfig,
    depth: ?u32,
    cd_omega: ?f64,
    cd_ref: ?@import("../loop_spec.zig").CdRef,
    exit_cos: ?f64,
) bool {
    return switch (h) {
        inline else => |m, t| if (comptime rt(t).reconfig_loop_params) |f|
            f(allocator, if (comptime @TypeOf(m) == *Trunk) m else rt(t).host.?(m), cfg, depth, cd_omega, cd_ref, exit_cos)
        else
            false,
    };
}

/// Expert prefetch lead-row count for this arch (0 when arch does not use rate-grouped SSD prefetch).
pub fn prefetchLeadRows(h: Handle) u8 {
    return switch (h) {
        inline else => |_, t| rt(t).prefetch_lead_rows,
    };
}

/// The process-wide arrays of side `side` (1 the engine's, 0 MLX's): the EXL3 module's and the trunk's.
fn dropHostArrays(side: u1) void {
    sushi_exl3.dropHostArrays(side);
    @import("../mtp_qmv.zig").dropSide(side);
    inline for (comptime tags) |t| {
        if (comptime rt(t).drop_host_arrays) |f| f(side);
    }
}

/// Ends one hold of the engine (`mlx.engine.hold`). The last hold's end is the last Cooler model's, whether its load
/// finished or failed: the EXL3 module's arrays on the engine's side go with it. Every hold ends here (lint
/// `engine-hold-end`): a second exit is how a failed load kept them.
pub fn engineHoldEnd() void {
    mlx.engine.unhold();
    if (mlx.engine.holding()) return;
    dropHostArrays(1);
    // The side's arrays went back to the pool after the unload emptied it: the last Cooler model leaves it empty.
    mlx.engine.close();
    mlx.engine.trim();
    // A cap is a forward's: with no Cooler model left, none stays, whichever path ended the last hold.
    _ = mlx.engine.uncapped();
}

/// Models on MLX's side the registry holds (inference thread). The EXL3 module caches arrays per side for the process;
/// the last such model's unload gives MLX's back, as the last Cooler unload gives back the engine's.
const MlxModels = struct {
    n: usize = 0,

    fn held(self: *MlxModels) void {
        self.n += 1;
    }

    fn gone(self: *MlxModels) void {
        self.n -= 1;
        if (self.n == 0) dropHostArrays(0);
    }
};
var on_mlx: MlxModels = .{};

/// The handle the registry holds for the model built as `t`; `destroy` gives it back.
pub fn adopt(t: *Trunk) Handle {
    if (!mlx.engine.isStream(t.s)) on_mlx.held();
    return handleOf(t);
}

/// Frees the model of a handle `adopt` made, the arch's own state first, and the handle's allocation.
pub fn destroy(h: Handle, allocator: std.mem.Allocator) void {
    const on_engine = mlx.engine.isStream(stream(h));
    deinit(h);
    switch (h) {
        inline else => |m| allocator.destroy(m),
    }
    if (!on_engine) on_mlx.gone();
}

pub fn stream(h: Handle) mlx.mlx_stream {
    return trunk(h).s;
}

/// The inference thread's turn for one unit of work on a model: the model of `h`, or before it has one the model
/// `cfg` will load. Beside a model whose load holds the engine's scope, the work of any other steps out of that
/// scope for its span (`engine.turnTo`); in a process no load holds, a turn is nothing.
pub fn turnFor(h: ?Handle, cfg: ?*const ModelConfig) mlx.engine.Turn {
    if (!mlx.engine.holding()) return .{};
    return mlx.engine.turnToModel(onEngine(h, cfg), if (h) |m| &trunk(m).cooler_budget else null);
}

/// Whether the model of `h`, or before it has one the model `cfg` will load, runs on the engine's own stream.
pub fn onEngine(h: ?Handle, cfg: ?*const ModelConfig) bool {
    return if (h) |handle| mlx.engine.isStream(stream(handle)) else if (cfg) |c| ownStream(c) != null else false;
}

pub fn config(h: Handle) *const ModelConfig {
    return &trunk(h).config;
}

/// Whether the model keeps decode state of its own, so admission lets one request in at a time.
pub fn ownsModuleDecodeState(h: Handle) bool {
    return switch (h) {
        inline else => |m, t| rt(t).owns_module_decode_state(m),
    };
}

/// Module archs run only their own MTP head; PLD and drafters stay off (`model_handle.moduleSpecWiring`).
pub fn moduleSpecWiring(h: Handle) bool {
    return trunk(h).moduleSpecWiring();
}

/// Whether the arch's own decode state rewinds across a speculative verify (`model_handle.moduleStateSpecRollback`).
pub fn moduleStateSpecRollback(h: Handle) bool {
    return trunk(h).moduleStateSpecRollback();
}

pub fn flushImatrix(h: Handle) void {
    trunk(h).flushImatrix();
}

/// Runs `run` on `items` in the turn of the side that owns them. Beside a load that holds the engine's scope the
/// items of each side are a run of their own, a side's items in the order they came: those on MLX (`own` false), then
/// those `onEngineOf` names. No model's work then runs in a turn of the other side. In a process no load holds, one
/// run of them all, `own` false.
pub fn perSide(comptime T: type, items: []T, comptime onEngineOf: fn (T) bool, ctx: anytype, comptime run: fn (@TypeOf(ctx), []T, bool) anyerror!void) !void {
    if (!mlx.engine.holding()) return run(ctx, items, false);
    std.sort.insertion(T, items, {}, struct {
        fn mlxFirst(_: void, a: T, b: T) bool {
            return !onEngineOf(a) and onEngineOf(b);
        }
    }.mlxFirst);
    var split: usize = 0;
    while (split < items.len and !onEngineOf(items[split])) split += 1;
    for ([_][]T{ items[0..split], items[split..] }, [_]bool{ false, true }) |side, own| {
        if (side.len == 0) continue;
        const turn = mlx.engine.turnTo(own);
        defer turn.end();
        try run(ctx, side, own);
    }
}

// ============================================================================
// Model Lifecycle & Forward Dispatch (folded from life.zig, forward.zig, request.zig)
// ============================================================================

/// The arch that builds `model_type`. A type the model layer serves but this build left out is refused; a type no arch
/// names takes the default arch's trunk, as an unnamed config always has (the arch gate refuses it at load).
fn route(model_type: []const u8) error{ArchitectureUnsupported}!registry.Tag {
    if (registry.ofModelType(model_type)) |tag| return tag;
    if (model.isServedArch(model_type)) return error.ArchitectureUnsupported;
    return registry.default orelse error.ArchitectureUnsupported;
}

/// Builds the model of `cfg.model_type` and stamps the arch it was built as, which every later dispatch reads.
pub fn init(io: std.Io, allocator: std.mem.Allocator, cfg: ModelConfig, w: *trunk_mod.Weights, s: mlx.mlx_stream) !Trunk {
    const tag = try route(cfg.model_type);
    const scope = try LoadScope.build(&cfg);
    errdefer scope.fail();
    defer scope.end();
    return switch (tag) {
        inline else => |t| blk: {
            var m = try rt(t).init(io, allocator, cfg, w, s);
            m.arch = t;
            m.warm_seal = scope.seal;
            m.engine_held = scope.held;
            break :blk m;
        },
    };
}

/// Frees the arch's own state, then the trunk's.
pub fn deinit(a: Handle) void {
    switch (a) {
        inline else => |m, t| {
            const held = m.engine_held;
            m.engine_held = false;
            const seal = m.warm_seal;
            const light = m.warm_skipped;
            m.warm_skipped = false;
            rt(t).deinit(m);
            warmAbandoned(seal);
            if (light) mlx.engine.warmSkippedEnd();
            // The hold `init`'s load scope took is the model's to here (`LoadScope.build`).
            if (held) engineHoldEnd();
        },
    }
}

/// Empties every cache for a new request.
pub fn resetCache(a: Handle) !void {
    return switch (a) {
        inline else => |m, t| rt(t).reset_cache(m),
    };
}

/// Pre-faults the weights and compiles the first-touch kernels with throwaway forwards, then resets.
pub fn warmup(a: Handle) !void {
    return switch (a) {
        inline else => |m, t| rt(t).warmup(m),
    };
}

/// The late-compile line's words for the forward in flight (`engine.lateWhere`).
var where_buf: [48]u8 = undefined;

/// One prefill chunk, decode step or verify block, as `ctx` says.
pub fn forward(a: Handle, ctx: *model_handle.ForwardCtx, ids: mlx.mlx_array) !mlx.mlx_array {
    const peak_on = transient_peak.enabled();
    const rows: u64 = if (peak_on) blk: {
        const shape = mlx.getShape(ids);
        break :blk if (shape.len == 0) 1 else @intCast(shape[shape.len - 1]);
    } else 0;
    const seq: u64 = if (peak_on) @as(u64, ctx.cache.kvLenForBatching()) + rows else 0;
    const where = if (peak_on) std.fmt.bufPrint(&where_buf, "a forward of {d} rows to {d}", .{ rows, seq }) catch "a forward" else "a forward";
    const was = mlx.engine.lateWhere(where);
    defer _ = mlx.engine.lateWhere(was);
    transient_peak.begin();
    defer if (peak_on) transient_peak.end(.ofRows(rows), rows, null);
    const one = if (recordings) |r| try r.begin(ids) else null;
    defer if (one) |o| recordings.?.end(o);
    return switch (a) {
        inline else => |m, t| rt(t).forward(m, ctx, ids),
    };
}

/// While set, every forward is recorded as an execution of its own on the pool (docs/bill_redesign.md, stage 1).
pub var recordings: ?*Recordings = null;

pub const Recordings = struct {
    gpa: std.mem.Allocator,
    list: std.ArrayList(*Recorded) = .empty,
    /// A recording whose levels are short of some dispatches (a level map could not grow).
    short: bool = false,

    /// One forward's recording, not yet ended: the recorder holds what it asked, and the pool's count of asks then.
    pub const Recorded = struct {
        recorder: plan.Recorder,
        pool_asks: u64 = 0,
        pool_ask_bytes: u64 = 0,
        stats: core.Stats = .{},
    };

    fn begin(r: *Recordings, ids: mlx.mlx_array) !*Recorded {
        _ = ids;
        const one = try r.gpa.create(Recorded);
        errdefer r.gpa.destroy(one);
        one.* = .{ .recorder = plan.Recorder.begin(r.gpa) };
        errdefer one.recorder.deinit();
        try r.list.append(r.gpa, one);
        errdefer _ = r.list.pop();
        try core.beginRecording(.real, &one.recorder);
        one.stats = core.stats();
        return one;
    }

    fn end(r: *Recordings, one: *Recorded) void {
        const now = core.stats();
        one.pool_asks = now.asks - one.stats.asks;
        one.pool_ask_bytes = now.ask_bytes - one.stats.ask_bytes;
        core.endRecording() catch {
            r.short = true;
        };
    }

    pub fn deinit(r: *Recordings) void {
        for (r.list.items) |one| {
            one.recorder.deinit();
            r.gpa.destroy(one);
        }
        r.list.deinit(r.gpa);
    }
};

/// Draft logits: the hidden state through the trunk's bare head.
pub fn lmHeadForDraft(a: Handle, x: mlx.mlx_array) !mlx.mlx_array {
    return switch (a) {
        inline else => |m, t| rt(t).lm_head_for_draft(m, x),
    };
}

// ============================================================================
// Sushi Cooler Lifecycle, Plans, Sampling & Glue (folded from cooler.zig)
// ============================================================================

/// PURE: the free buffers a request's end leaves the pool at most. Every Cooler arch is on the ledger,
/// so its pool keeps no free buffer past a request.
pub fn restCap(_: *const ModelConfig) u64 {
    return 0;
}

fn trimTo(bytes: u64) void {
    mlx.engine.budget(bytes) catch {};
    mlx.engine.budget(std.math.maxInt(u64)) catch {};
}

/// A request on the model of `cfg` ended: its pass closes, and the free buffers past its resting cap go back.
pub fn endRequest(cfg: *const ModelConfig) void {
    closeRequest(cfg);
    rest(cfg);
}

/// The request's pass closes; a slot that frees buffers frees them after this and before `rest`.
pub fn closeRequest(cfg: *const ModelConfig) void {
    if (!onEngineConfig(cfg)) return;
    @import("cooler_pipelines.zig").requestEnded();
    mlx.engine.close();
}

/// The free buffers past the resting cap go back, after everything the request held is freed.
pub fn rest(cfg: *const ModelConfig) void {
    if (!onEngineConfig(cfg)) return;
    trimTo(restCap(cfg));
}

/// A Cooler load failed before publishing a model: close its pass and release free pool buffers, and clear the
/// process-wide pipeline manifest state only when this load had already entered manifest settlement.
pub fn abortFailedLoad(cfg: *const ModelConfig, manifest_settled: bool) void {
    if (!onEngineConfig(cfg)) return;
    if (manifest_settled) @import("cooler_pipelines.zig").modelUnloaded();
    mlx.engine.close();
    trimTo(0);
}

/// A model went before its warm ended (`Trunk.warm_seal` still held): the seal its build lifted stands again.
pub fn warmAbandoned(seal: ?mlx.engine.Seal) void {
    if (seal) |s| s.end();
}

/// A load that plans makes its arena.
pub fn planLoad(xfm: *Trunk) !void {
    mlx.engine.close();
    mlx.engine.trim();
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime rt(t).plan_build) |f| try f(m),
    }
}

/// A load on the ledger records its plans before its warm (D98).
pub fn planRecord(xfm: *Trunk, tower: ?*@import("media.zig").Tower) !void {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime rt(t).plan_record) |f| try f(m, tower),
    }
}

/// The arena the plans of `xfm` hold with prefill chunks of `chunk` rows, as Metal allocates it (whole pages).
pub fn planArena(xfm: *Trunk, chunk: u32) !?u64 {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime rt(t).plan_arena) |f| {
            const bytes = (try f(m, chunk)) orelse return null;
            return std.mem.alignForward(u64, bytes, @import("../tensor/pool_class.zig").page_bytes);
        },
    }
    return null;
}

/// A sample on a load whose arch plans its samples (docs/bill_redesign.md, D24).
pub const Sample = struct {
    xfm: *Trunk,
    on: bool,

    pub fn end(run: Sample) !void {
        if (!run.on) return;
        switch (registry.handleOf(run.xfm)) {
            inline else => |m, t| if (comptime rt(t).sample_end) |f| return f(m),
        }
    }

    pub fn token(run: Sample, lazy: mlx.mlx_array) !mlx.mlx_array {
        if (!run.on) return lazy;
        switch (registry.handleOf(run.xfm)) {
            inline else => |m, t| if (comptime rt(t).sample_token) |f| return f(m, lazy),
        }
        return lazy;
    }

    pub fn fail(run: Sample) void {
        if (!run.on) return;
        switch (registry.handleOf(run.xfm)) {
            inline else => |m, t| if (comptime rt(t).sample_fail) |f| f(m),
        }
    }
};

pub fn forwardIds(xfm: *Trunk, ids: []const i32) !?mlx.mlx_array {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime rt(t).forward_ids) |f| return f(m, ids),
    }
    return null;
}

/// Macro-prefill chunk ceiling for architectures that stream encoder layers across multiple sub-batches.
/// Returns `base_step` when the architecture does not use macro prefill.
pub fn macroPrefillChunkMax(xfm: *Trunk, ctx: *const model_handle.ForwardCtx, base_step: usize) usize {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime rt(t).macro_prefill_chunk_max) |f| return f(m, ctx, base_step),
    }
    return base_step;
}

/// Forwards a host token-ID slice for macro-prefill architectures that split the span into sub-batches internally.
pub fn forwardMacroPrefillIds(xfm: *Trunk, ctx: *model_handle.ForwardCtx, ids: []const i32) !?mlx.mlx_array {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime rt(t).forward_macro_prefill_ids) |f| return try f(m, ctx, ids),
    }
    return null;
}

pub fn forcedToken(xfm: *Trunk, id: u32) !?mlx.mlx_array {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime rt(t).sample_forced) |f| return f(m, id),
    }
    return null;
}

pub fn beginSample(xfm: *Trunk, mix: sampler.Mix) !Sample {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime rt(t).sample_begin) |f| return .{ .xfm = xfm, .on = try f(m, mix) },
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
            inline else => |m, t| if (comptime rt(t).glue_keep) |f| return f(m, arr),
        }
    }

    pub fn end(g: Glue) !void {
        if (!g.on) return;
        switch (registry.handleOf(g.xfm)) {
            inline else => |m, t| if (comptime rt(t).glue_end) |f| return f(m),
        }
    }

    pub fn abort(g: Glue) void {
        if (!g.on) return;
        switch (registry.handleOf(g.xfm)) {
            inline else => |m, t| if (comptime rt(t).glue_abort) |f| f(m),
        }
    }
};

pub fn beginGlue(xfm: *Trunk) !Glue {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime rt(t).glue_begin) |f| {
            return .{ .xfm = xfm, .on = try f(m) };
        },
    }
    return .{ .xfm = xfm, .on = false };
}

/// Default warm logit dtypes for architectures that do not pin a single output logit dtype.
pub const default_warm_logits_dtypes: []const mlx.mlx_dtype = &.{ .float32, .bfloat16 };

/// Output logit dtypes emitted by `tag`'s forward path, preserving sample-arena sizing contracts during warm.
pub fn warmLogitsDtypes(tag: registry.Tag) []const mlx.mlx_dtype {
    return switch (tag) {
        inline else => |t| rt(t).warm_logits_dtypes orelse default_warm_logits_dtypes,
    };
}

pub fn warmBegins(xfm: *Trunk) void {
    xfm.cooler_budget.gate = .open;
    mlx.engine.gatePool(.open);
}

pub fn warmEnded(xfm: *Trunk) void {
    // The warm's verify/spec stages run before any cache clamp: no synthetic forward may seed the live EMA.
    if (xfm.expert_stream) |eng| eng.resetBiasAdaptive();
    xfm.warm_seal = null;
    mlx.engine.seal(true);
    mlx.engine.close();
    mlx.engine.trim();
    xfm.cooler_budget.gate = if (@import("../billing/ledger_plan.zig").ledgerArch(&xfm.config)) .refuse else .open;
}

/// What a load on the engine of our own owes the engine while it reads its weights and builds its model.
pub const LoadScope = struct {
    on: bool,
    held: bool = false,
    seal: ?mlx.engine.Seal = null,

    pub fn weights(cfg: *const ModelConfig) error{EngineBudget}!LoadScope {
        const on = cooler_side.onEngine(cfg);
        if (on) {
            mlx.engine.enable();
            mlx.engine.budget(std.math.maxInt(u64)) catch return error.EngineBudget;
        }
        mlx.engine.own_weights = on;
        return .{ .on = on };
    }

    pub fn build(cfg: *const ModelConfig) error{EngineBudget}!LoadScope {
        const on = cooler_side.onEngine(cfg);
        if (!on) return .{ .on = false };
        mlx.engine.hold();
        errdefer engineHoldEnd();
        mlx.engine.budget(std.math.maxInt(u64)) catch return error.EngineBudget;
        mlx.engine.own_weights = true;
        return .{ .on = true, .held = true, .seal = mlx.engine.unsealed() };
    }

    pub fn end(_: LoadScope) void {
        mlx.engine.own_weights = false;
    }

    pub fn fail(self: LoadScope) void {
        mlx.engine.own_weights = false;
        if (self.seal) |s| s.end();
        if (self.held) engineHoldEnd();
    }
};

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

pub fn making(on: bool) ?mlx.engine.Seal {
    return if (on) mlx.engine.unsealed() else null;
}

// ============================================================================
// Server Lifecycle Hooks (folded from serve.zig)
// ============================================================================

var installed_flag: std.atomic.Value(bool) = .init(false);

pub fn install(pool_ram_cap: u64) void {
    inline for (comptime tags) |t| {
        if (comptime rt(t).serve_install) |f| f(pool_ram_cap);
    }
    installed_flag.store(true, .release);
}

pub fn uninstall() void {
    installed_flag.store(false, .release);
    inline for (comptime tags) |t| {
        if (comptime rt(t).serve_uninstall) |f| f();
    }
}

pub fn isInstalled() bool {
    return installed_flag.load(.acquire);
}

pub fn warmBytes(comptime order: std.builtin.AtomicOrder) u64 {
    var sum: u64 = 0;
    inline for (comptime tags) |t| {
        if (comptime rt(t).warm_bytes) |f| sum += f(order);
    }
    return sum;
}

pub fn warmTotal(comptime order: std.builtin.AtomicOrder) u64 {
    var sum: u64 = 0;
    inline for (comptime tags) |t| {
        if (comptime rt(t).warm_total) |f| sum += f(order);
    }
    return sum;
}

pub fn poolCapped(prev: u64) void {
    inline for (comptime tags) |t| {
        if (comptime rt(t).serve_pool_capped) |f| f(prev);
    }
}

pub fn unloadModel(cfg: *const ModelConfig) void {
    if (arch_config.tagOf(cfg)) |tag| {
        switch (tag) {
            inline else => |t| if (comptime rt(t).serve_unload_model) |f| f(cfg),
        }
    }
    abortFailedLoad(cfg, true);
}

pub fn enterVision(bill: u64, cfg: *const ModelConfig) void {
    const tag = arch_config.tagOf(cfg) orelse return;
    switch (tag) {
        inline else => |t| if (comptime rt(t).serve_enter_vision) |f| f(bill, cfg),
    }
}

pub fn leaveVision(cfg: *const ModelConfig) void {
    const tag = arch_config.tagOf(cfg) orelse return;
    switch (tag) {
        inline else => |t| if (comptime rt(t).serve_leave_vision) |f| f(cfg),
    }
}

pub fn plannedBorrowBytes(cfg: *const ModelConfig, exl3: bool, cache_bytes: u64) u64 {
    const tag = arch_config.tagOf(cfg) orelse return 0;
    return switch (tag) {
        inline else => |t| if (comptime registry.Mod(t).billing_traits.serve_planned_borrow_bytes) |f| f(cfg, exl3, cache_bytes) else 0,
    };
}

pub fn loadLines(cfg: *const ModelConfig, ctx: LoadLog) void {
    const tag = arch_config.tagOf(cfg) orelse return;
    switch (tag) {
        inline else => |t| if (comptime rt(t).serve_load_lines) |f| f(cfg, ctx),
    }
}

pub fn followLoop(handle: ?Handle) anyerror!void {
    const h = handle orelse return;
    switch (h) {
        inline else => |m, t| if (comptime rt(t).follow_loop) |f| return f(m),
    }
}

// ============================================================================
// Model Load & Ubench Hooks (folded from load.zig)
// ============================================================================

pub fn weights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, cfg: *const ModelConfig, load_vision: bool) !?Weights {
    const tag = arch_config.tagOf(cfg) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime rt(t).load_weights) |f| try f(io, allocator, model_dir, cfg, load_vision) else null,
    };
}

pub fn individualExpertWeights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, vision: bool) !?Weights {
    inline for (comptime tags) |t| {
        if (comptime rt(t).load_individual_expert_weights) |f| return try f(io, allocator, model_dir, vision);
    }
    return null;
}

pub fn residentLoadBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, cfg: *const ModelConfig, load_vision: bool, mtp_on: bool) !?u64 {
    const tag = arch_config.tagOf(cfg) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime rt(t).load_resident_bytes) |f| try f(io, allocator, model_dir, cfg, load_vision, mtp_on) else null,
    };
}

pub fn fusedStreamKey(buf: []u8, key: []const u8) ?[]const u8 {
    inline for (comptime tags) |t| {
        if (comptime registry.Mod(t).billing_traits.load_fused_stream_key) |f| return f(buf, key);
    }
    return key;
}

pub fn fusedStreamFoldsNorm(key: []const u8) bool {
    inline for (comptime tags) |t| {
        if (comptime registry.Mod(t).billing_traits.load_fused_stream_folds_norm) |f| return f(key);
    }
    return false;
}

pub fn warmVerify(cfg: *const ModelConfig, xfm: *Trunk, max_width: u32, kv_config: trunk_mod.KVQuantConfig) !void {
    const tag = arch_config.tagOf(cfg) orelse return;
    switch (tag) {
        inline else => |t| if (comptime rt(t).load_warm_verify) |f| try f(cfg, xfm, max_width, kv_config),
    }
}

pub fn checkPlePlacement(cfg: *const ModelConfig, has_ple: []const bool) !void {
    const tag = arch_config.tagOf(cfg) orelse return;
    switch (tag) {
        inline else => |t| if (comptime rt(t).load_check_ple_placement) |f| try f(cfg, has_ple),
    }
}

pub fn shipsHead(io: std.Io, allocator: std.mem.Allocator, cfg: *const ModelConfig, model_dir: []const u8) ?bool {
    const tag = arch_config.tagOf(cfg) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime registry.Mod(t).billing_traits.load_ships_head) |f| f(io, allocator, model_dir) else null,
    };
}

pub fn loadHead(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, cfg: *const ModelConfig, xfm: *Trunk, mtp_enabled: bool) ?*anyopaque {
    const tag = arch_config.tagOf(cfg) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime rt(t).load_head) |f| f(io, allocator, model_dir, cfg, xfm, mtp_enabled) else null,
    };
}

pub fn freeHead(cfg: *const ModelConfig, allocator: std.mem.Allocator, head: *anyopaque) void {
    const tag = arch_config.tagOf(cfg) orelse return;
    switch (tag) {
        inline else => |t| if (comptime rt(t).load_free_head) |f| f(allocator, head),
    }
}

pub fn headDepthCap(cfg: *const ModelConfig, head: *anyopaque) ?u32 {
    const tag = arch_config.tagOf(cfg) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime rt(t).load_head_depth_cap) |f| f(cfg, head) else null,
    };
}

pub fn prepare(cfg: *const ModelConfig, xfm: *Trunk) void {
    const tag = arch_config.tagOf(cfg) orelse return;
    switch (tag) {
        inline else => |t| if (comptime rt(t).load_prepare) |f| f(cfg, xfm),
    }
}

pub fn warmSpec(io: std.Io, cfg: *const ModelConfig, xfm: *Trunk, head: ?*anyopaque, kv_config: trunk_mod.KVQuantConfig) void {
    const tag = arch_config.tagOf(cfg) orelse return;
    switch (tag) {
        inline else => |t| if (comptime rt(t).load_warm_spec) |f| f(io, cfg, xfm, head, kv_config),
    }
}

pub fn followUntilWarmDone(xfm: *Trunk) !void {
    switch (xfm.arch) {
        inline else => |t| if (comptime rt(t).load_follow_until_warm_done) |f| try f(xfm),
    }
}

pub fn drafterOff(cfg: *const ModelConfig, drafter_dir: []const u8) !bool {
    const tag = arch_config.tagOf(cfg) orelse return false;
    switch (tag) {
        inline else => |t| return if (comptime rt(t).load_drafter_off) |f| try f(cfg, drafter_dir) else false,
    }
}

pub fn stageDrafter(io: std.Io, allocator: std.mem.Allocator, cfg: *ModelConfig, model_dir: []const u8, drafter_dir: []const u8, no_drafter: bool) !?u64 {
    const tag = arch_config.tagOf(cfg) orelse return null;
    switch (tag) {
        inline else => |t| return if (comptime rt(t).load_stage_drafter) |f| try f(io, allocator, cfg, model_dir, drafter_dir, no_drafter) else null,
    }
}

pub fn prepareDrafter(io: std.Io, allocator: std.mem.Allocator, cfg: *const ModelConfig, model_dir: []const u8, drafter_dir: []const u8, resident_bytes: ?u64) !?Prepared {
    const tag = arch_config.tagOf(cfg) orelse return null;
    switch (tag) {
        inline else => |t| return if (comptime rt(t).load_prepare_drafter) |f| try f(io, allocator, cfg, model_dir, drafter_dir, resident_bytes) else null,
    }
}

/// The HTTP text a built arch gives a typed `RefusalKind`; null when none does.
pub fn refusalText(comptime kind: RefusalKind) ?[]const u8 {
    inline for (comptime tags) |t| {
        const refs = rt(t).load_refusals;
        const text = switch (kind) {
            .expert_streaming_unsupported_layout => refs.expert_streaming_unsupported_layout,
            .exl3_rate_groups_unsupported => refs.exl3_rate_groups_unsupported,
            .ssd_budget_below_vision => refs.ssd_budget_below_vision,
        };
        if (text) |msg| return msg;
    }
    return null;
}

pub fn drafterChosen(io: std.Io, allocator: std.mem.Allocator, cfg: *ModelConfig, drafter_dir: []const u8, no_drafter: bool, mtp_on: bool) !void {
    const tag = arch_config.tagOf(cfg) orelse return;
    switch (tag) {
        inline else => |t| if (comptime rt(t).load_drafter_chosen) |f| try f(io, allocator, cfg, drafter_dir, no_drafter, mtp_on),
    }
}

pub fn loadDflash(io: std.Io, allocator: std.mem.Allocator, xfm: *Trunk, dir: []const u8) !dflash_mod.DflashModel {
    switch (xfm.arch) {
        inline else => |t| if (comptime rt(t).load_dflash) |f| return f(io, allocator, xfm, dir),
    }
    return dflash_mod.loadDflash(io, allocator, mlx.gpuStream(), dir);
}

pub fn bindDflash(allocator: std.mem.Allocator, xfm: *Trunk, d: *dflash_mod.DflashModel, kv: trunk_mod.KVQuantConfig, tok: *tokenizer_mod.Tokenizer) !bool {
    switch (xfm.arch) {
        inline else => |t| return if (comptime rt(t).load_bind_dflash) |f| try f(allocator, xfm, d, kv, tok) else false,
    }
}

pub fn dflashRowBounds(cfg: *const ModelConfig, min: ?u32, max: ?u32, drafter_block: u32) !?u32 {
    const tag = arch_config.tagOf(cfg) orelse return null;
    switch (tag) {
        inline else => |t| return if (comptime rt(t).load_dflash_row_bounds) |f| try f(min, max, drafter_block) else null,
    }
}

pub fn logLoad(cfg: *const ModelConfig, kv: trunk_mod.KVQuantConfig, mtp_on: bool, params: anytype) void {
    const tag = arch_config.tagOf(cfg) orelse return;
    const info: traits.LoadLogInfo = .{
        .ssm_checkpoint_stride = params.ssm_checkpoint_stride,
        .ssm_checkpoint_max = params.ssm_checkpoint_max,
    };
    switch (tag) {
        inline else => |t| if (comptime rt(t).load_log_load) |f| f(cfg, kv, mtp_on, info),
    }
}

pub fn logDflashReady(cfg: *const ModelConfig, block_size: u32) void {
    const tag = arch_config.tagOf(cfg) orelse return;
    switch (tag) {
        inline else => |t| if (comptime rt(t).load_log_dflash_ready) |f| f(block_size),
    }
}

pub fn warmUbench(allocator: std.mem.Allocator, xfm: *Trunk, kv: trunk_mod.KVQuantConfig, tok: *tokenizer_mod.Tokenizer) void {
    switch (xfm.arch) {
        inline else => |t| if (comptime rt(t).load_warm_ubench) |f| f(allocator, xfm, kv, tok),
    }
}

pub fn ubenchMark(xfm: *Trunk) !bool {
    switch (xfm.arch) {
        inline else => |t| return if (comptime rt(t).load_ubench_mark) |f| try f(xfm) else false,
    }
}

pub fn ubenchRollback(xfm: *Trunk, ctx: *ForwardCtx) !void {
    switch (xfm.arch) {
        inline else => |t| if (comptime rt(t).load_ubench_rollback) |f| try f(xfm, ctx),
    }
}

pub fn ubenchDropMark(xfm: *Trunk) void {
    switch (xfm.arch) {
        inline else => |t| if (comptime rt(t).load_ubench_drop_mark) |f| f(xfm),
    }
}

// ============================================================================
// MoE Routing Hooks (folded from moe.zig)
// ============================================================================

pub fn routerLogits(t: *Trunk, x: mlx.mlx_array, mw: *const trunk_mod.MoeMlpWeights) !?mlx.mlx_array {
    const tag = arch_config.tagOf(&t.config) orelse return null;
    return switch (tag) {
        inline else => |g| if (comptime rt(g).moe_router_logits) |f| try f(t, x, mw) else null,
    };
}

/// Optional live cache-bias hot-update for archs whose stream engine does not live on `Trunk.expert_stream`.
/// `adaptive` marks the controller preset; `layout_key` is the probe-resolved prefix-cache layout discriminator.
/// Returns null when the arch uses `Trunk.expert_stream`, true when updated, false when rejected (e.g. disk prefix lock).
pub fn applyCacheBias(t: *Trunk, bias: f32, label: ?[]const u8, auto: bool, adaptive: bool, layout_key: f32, has_disk_prefix: bool) ?bool {
    const tag = arch_config.tagOf(&t.config) orelse return null;
    return switch (tag) {
        inline else => |g| if (comptime rt(g).apply_cache_bias) |f| f(t, bias, label, auto, adaptive, layout_key, has_disk_prefix) else null,
    };
}

pub fn biasRouting(t: *const Trunk, logits: mlx.mlx_array, bias: mlx.mlx_array) !Trunk.MoeRouting {
    const tag = arch_config.tagOf(&t.config) orelse return error.BiasRoutingUnsupported;
    return switch (tag) {
        inline else => |g| if (comptime rt(g).moe_bias_routing) |f| f(t, logits, bias) else error.BiasRoutingUnsupported,
    };
}

pub fn widensRouter(cfg: *const ModelConfig) bool {
    const tag = arch_config.tagOf(cfg) orelse return false;
    return switch (tag) {
        inline else => |g| if (comptime rt(g).moe_widens_router) |f| f(cfg) else false,
    };
}

// ============================================================================
// Adaptive Serving Hooks (folded from adaptive.zig)
// ============================================================================

pub fn enabled(t: *Trunk) bool {
    switch (t.arch) {
        inline else => |k| return if (comptime rt(k).adaptive_enabled) |f| f(t) else false,
    }
}

pub fn attachProfiles(t: *Trunk, reg: ?*const ablation.Registry) void {
    switch (t.arch) {
        inline else => |k| if (comptime rt(k).adaptive_attach_profiles) |f| f(t, reg),
    }
}

pub fn rebind(t: *Trunk, rank: u32, size: u32) !void {
    switch (t.arch) {
        inline else => |k| return if (comptime rt(k).adaptive_rebind) |f| f(t, rank, size) else error.UnsupportedModel,
    }
}

pub fn follow(t: *Trunk) !void {
    switch (t.arch) {
        inline else => |k| return if (comptime rt(k).adaptive_follow) |f| f(t) else error.UnsupportedModel,
    }
}

pub fn stampIdentity(c: *ModelConfig, t: *Trunk, quant: kv_quant_config.KVQuantConfig) void {
    switch (t.arch) {
        inline else => |k| if (comptime rt(k).adaptive_stamp_identity) |f| f(c, t, quant),
    }
}

pub fn served(c: *const ModelConfig) ablation.Served {
    const loop_on = c.loop.active or c.loop.planned_active or (!c.loop.probed and c.loop.spec.isRequested());
    const supports = !loop_on and if (registry.ofModelType(c.model_type)) |tag| switch (tag) {
        inline else => |k| registry.Mod(k).billing_traits.supports_adaptive,
    } else false;
    return .{ .hidden = c.hidden_size, .config_sha256 = if (supports and c.config_sha256 != null) std.fmt.bytesToHex(c.config_sha256.?, .lower) else null };
}

pub fn requestAblated(request: anytype) bool {
    const req = if (request.*) |*r| r else return false;
    if (comptime @hasField(@TypeOf(req.*), "member")) switch (req.member) {
        inline else => |*r| if (comptime @hasField(@TypeOf(r.*), "ablation")) return r.ablation != null,
    };
    return false;
}

pub fn stamp(req: anytype, active: ?ablation.Active, session: [32]u8) void {
    if (comptime @hasField(@TypeOf(req.*), "member")) switch (req.member) {
        inline else => |*r| if (comptime @hasField(@TypeOf(r.*), "ablation")) {
            r.ablation = active;
            r.session_tag = session;
        },
    };
}

pub fn capture(lm: *model_registry.LoadedModel, a: std.mem.Allocator, session: []const u8, budget: cache_transfer.Budget) !cache_transfer.Snapshot {
    switch (trunk(lm.handle.?).arch) {
        inline else => |k| return if (comptime rt(k).adaptive_capture) |f| f(lm, a, session, budget) else error.UnsupportedModel,
    }
}

pub fn parkAll(lm: *model_registry.LoadedModel, a: std.mem.Allocator, io: std.Io, dst: *cache_transfer.ParkedExportStore, budget: cache_transfer.Budget) usize {
    switch (trunk(lm.handle.?).arch) {
        inline else => |k| return if (comptime rt(k).adaptive_park_all) |f| f(lm, a, io, dst, budget) else 0,
    }
}

pub fn attach(lm: *model_registry.LoadedModel, session: []const u8, view: cache_transfer.Decoded, budget: cache_transfer.Budget, reg: ?*const ablation.Registry) !void {
    switch (trunk(lm.handle.?).arch) {
        inline else => |k| return if (comptime rt(k).adaptive_attach) |f| f(lm, session, view, budget, reg) else error.UnsupportedModel,
    }
}

// ============================================================================
// Per-Arch State, Forward Context & Slot Requests (folded from arch_state.zig)
// ============================================================================

fn Decl(comptime t: registry.Tag, comptime name: []const u8) type {
    return if (@hasDecl(registry.Mod(t), name)) @field(registry.Mod(t), name) else void;
}

fn defaultOf(comptime T: type) *const anyopaque {
    const v: T = if (T == void) {} else .{};
    return &v;
}

fn PerArch(comptime name: []const u8) type {
    var names: [tags.len][]const u8 = undefined;
    var types: [tags.len]type = undefined;
    var attrs: [tags.len]std.lang.Type.Struct.FieldAttributes = undefined;
    for (tags, &names, &types, &attrs) |t, *n, *ty, *a| {
        n.* = @tagName(t);
        ty.* = Decl(t, name);
        a.* = .{ .default_value_ptr = defaultOf(ty.*) };
    }
    return @Struct(.auto, null, &names, &types, &attrs);
}

/// `Trunk.arch_state`: each enabled arch's model-lifetime state.
pub const State = PerArch("State");
/// `ForwardCtx.arch_ctx`: each enabled arch's per-forward context.
pub const Ctx = PerArch("Ctx");

fn hasStateDecl(comptime T: type, comptime name: []const u8) bool {
    return T != void and @hasDecl(T, name);
}

pub fn ctxOf(s: *State) Ctx {
    var out: Ctx = .{};
    inline for (tags) |t| {
        if (comptime hasStateDecl(Decl(t, "State"), "ctx")) @field(out, @tagName(t)) = @field(s, @tagName(t)).ctx();
    }
    return out;
}

pub fn runsOwnModel(s: *const State) bool {
    inline for (tags) |t| {
        if (comptime hasStateDecl(Decl(t, "State"), "runsOwnModel")) if (@field(s, @tagName(t)).runsOwnModel()) return true;
    }
    return false;
}

pub fn servedWarmBegin(s: *State) void {
    inline for (tags) |t| {
        if (comptime hasStateDecl(Decl(t, "State"), "servedWarmBegin")) @field(s, @tagName(t)).servedWarmBegin();
    }
}

pub fn servedWarmEnd(s: *State) void {
    inline for (tags) |t| {
        if (comptime hasStateDecl(Decl(t, "State"), "servedWarmEnd")) @field(s, @tagName(t)).servedWarmEnd();
    }
}

pub fn sharesReadonly(s: *const State) bool {
    inline for (tags) |t| {
        if (comptime hasStateDecl(Decl(t, "State"), "sharesReadonly")) if (@field(s, @tagName(t)).sharesReadonly()) return true;
    }
    return false;
}

pub const CompileSet = enum { gates, all };

fn trunkHook(comptime name: []const u8, args: anytype) void {
    inline for (tags) |t| {
        if (comptime hasStateDecl(Decl(t, "State"), name)) @call(.auto, @field(Decl(t, "State"), name), args);
    }
}

fn trunkHookTry(comptime name: []const u8, args: anytype) !void {
    inline for (tags) |t| {
        if (comptime hasStateDecl(Decl(t, "State"), name)) try @call(.auto, @field(Decl(t, "State"), name), args);
    }
}

pub fn compile(t: *Trunk, set: CompileSet) void {
    trunkHook("compile", .{ t, set });
}

pub fn applyHeadKvQuant(t: *Trunk, kv: trunk_mod.KVQuantConfig) !void {
    try trunkHookTry("applyHeadKvQuant", .{ t, kv });
}

pub fn buildDraftRerank(t: *Trunk) !bool {
    inline for (tags) |tag| {
        const S = Decl(tag, "State");
        if (comptime hasStateDecl(S, "buildDraftRerank")) if (try S.buildDraftRerank(t)) return true;
    }
    return false;
}

pub fn draftShortlists(t: *Trunk, x: mlx.mlx_array, suppress: ?mlx.mlx_array, out: []mtp.Shortlist) !bool {
    inline for (tags) |tag| {
        const S = Decl(tag, "State");
        if (comptime hasStateDecl(S, "draftShortlists")) return S.draftShortlists(t, x, suppress, out);
    }
    return error.NoMtpHead;
}

pub fn markHeadCheckpoint(t: *Trunk, row: usize) !void {
    try trunkHookTry("markHeadCheckpoint", .{ t, row });
}

pub fn markHeadCheckpointLogged(t: *Trunk, row: usize) void {
    markHeadCheckpoint(t, row) catch |e| trunkHook("logHeadCheckpointFailure", .{e});
}

pub fn markTablesStale(t: *Trunk) void {
    trunkHook("markTablesStale", .{t});
}

pub fn resetTables(t: *Trunk) void {
    trunkHook("resetTables", .{t});
}

pub fn releaseGroup(t: *Trunk, ctx: *ForwardCtx) !void {
    try trunkHookTry("releaseGroup", .{ t, ctx });
}

pub fn dropGroup(t: *Trunk, entries: []trunk_mod.SSMCacheEntry) !void {
    try trunkHookTry("dropGroup", .{ t, entries });
}

pub fn flushDeferred(t: *Trunk, ctx: *ForwardCtx) !void {
    try trunkHookTry("flushDeferred", .{ t, ctx });
}

pub fn flushDeferredGroup(t: *Trunk, ctxs: []const *ForwardCtx) !void {
    try trunkHookTry("flushDeferredGroup", .{ t, ctxs });
}

pub fn discardDeferred(t: *Trunk, ctx: *ForwardCtx) void {
    trunkHook("discardDeferred", .{ t, ctx });
}

pub fn outStream(t: *const Trunk, s: mlx.mlx_stream) mlx.mlx_stream {
    var out = s;
    inline for (tags) |tg| {
        if (comptime hasStateDecl(Decl(tg, "State"), "outStream")) out = @field(t.arch_state, @tagName(tg)).outStream(out);
    }
    return out;
}

pub fn mropeOf(c: *const Ctx) ?mrope.PositionContext {
    inline for (tags) |t| {
        if (comptime hasStateDecl(Decl(t, "Ctx"), "mrope")) if (@field(c, @tagName(t)).mrope()) |p| return p;
    }
    return null;
}

pub fn setLayerCapture(c: *Ctx, input: ?mlx.mlx_array, skip_ple: bool) void {
    inline for (tags) |t| {
        if (comptime hasStateDecl(Decl(t, "Ctx"), "setLayerCapture")) @field(c, @tagName(t)).setLayerCapture(input, skip_ple);
    }
}

pub fn setMrope(c: *Ctx, pos: ?[]const i32, total: usize, delta: i32) void {
    inline for (tags) |t| {
        if (comptime hasStateDecl(Decl(t, "Ctx"), "setMrope")) @field(c, @tagName(t)).setMrope(pos, total, delta);
    }
}

pub fn setVerifyRows(cfg: *const ModelConfig, c: *Ctx, on: bool) void {
    const tag = arch_config.tagOf(cfg) orelse return;
    switch (tag) {
        inline else => |t| if (comptime hasStateDecl(Decl(t, "Ctx"), "setVerifyRows")) @field(c, @tagName(t)).setVerifyRows(on),
    }
}

pub fn verifyRowsMax(cfg: *const ModelConfig) ?usize {
    const tag = arch_config.tagOf(cfg) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime hasStateDecl(Decl(t, "Ctx"), "verifyRowsMax")) Decl(t, "Ctx").verifyRowsMax(cfg) else null,
    };
}

pub fn logMeters(c: *Ctx) void {
    inline for (tags) |t| {
        if (comptime hasStateDecl(Decl(t, "Ctx"), "logMeters")) @field(c, @tagName(t)).logMeters();
    }
}

pub fn specRollsBack(s: *const State) bool {
    inline for (tags) |t| {
        if (comptime hasStateDecl(Decl(t, "State"), "specRollsBack")) if (@field(s, @tagName(t)).specRollsBack()) return true;
    }
    return false;
}

pub fn rowVerify(s: *const State) bool {
    inline for (tags) |t| {
        if (comptime hasStateDecl(Decl(t, "State"), "rowVerify")) if (@field(s, @tagName(t)).rowVerify()) return true;
    }
    return false;
}

pub fn headCache(s: *const State) ?*const trunk_mod.KVCache {
    inline for (tags) |t| {
        if (comptime hasStateDecl(Decl(t, "State"), "headCache")) if (@field(s, @tagName(t)).headCache()) |c| return c;
    }
    return null;
}

pub fn headEntry(s: *State) ?*trunk_mod.SSMCacheEntry {
    inline for (tags) |t| {
        if (comptime hasStateDecl(Decl(t, "State"), "headEntry")) if (@field(s, @tagName(t)).headEntry()) |e| return e;
    }
    return null;
}

pub fn verifyRowsGrouped(t: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *ForwardCtx) bool {
    inline for (tags) |tag| {
        const S = Decl(tag, "State");
        if (comptime hasStateDecl(S, "verifyRowsGrouped")) if (S.verifyRowsGrouped(t, token_rows, ctxs)) return true;
    }
    return false;
}

pub fn forwardVerifyRowsGrouped(t: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *ForwardCtx, logits: []mlx.mlx_array, last: []mlx.mlx_array, all: []mlx.mlx_array) !void {
    inline for (tags) |tag| {
        const S = Decl(tag, "State");
        if (comptime hasStateDecl(S, "forwardVerifyRowsGrouped")) return S.forwardVerifyRowsGrouped(t, token_rows, ctxs, logits, last, all);
    }
    return error.NoGroupedVerify;
}

/// Optional arch hook: pre-warm sidecar token tables (e.g. Qwen4 PLE n-gram rows) asynchronously
/// for already-known tokens (`t1` + prompt-lookup drafts) while GPU runs `mtp_draft`.
pub fn warmDraftTokens(t: *Trunk, ctxs: []const *ForwardCtx, tokens: []const []const u32) void {
    inline for (tags) |tag| {
        const S = Decl(tag, "State");
        if (comptime hasStateDecl(S, "warmDraftTokens")) S.warmDraftTokens(t, ctxs, tokens);
    }
}

pub fn rawEmbedding(s: *const State, ids: mlx.mlx_array) !?mlx.mlx_array {
    inline for (tags) |t| {
        if (comptime hasStateDecl(Decl(t, "State"), "rawEmbedding")) if (try @field(s, @tagName(t)).rawEmbedding(ids)) |e| return e;
    }
    return null;
}

pub const InitArgs = struct {
    allocator: std.mem.Allocator,
    config: *const ModelConfig,
    weights: *Weights,
    prefix: []const u8,
    name_buf: *[256]u8,
    s: mlx.mlx_stream,
    owned_bf16: *?[]mlx.mlx_array,
};

pub fn initState(s: *State, args: InitArgs) !?Trunk.ExpertStreamParts {
    const tag = arch_config.tagOf(args.config) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime hasStateDecl(Decl(t, "State"), "init")) try @field(s, @tagName(t)).init(args) else null,
    };
}

pub fn headShortlist(t: *const Trunk, x: mlx.mlx_array) !?mlx.mlx_array {
    inline for (tags) |tg| {
        if (comptime hasStateDecl(Decl(tg, "State"), "headShortlist")) if (try @field(t.arch_state, @tagName(tg)).headShortlist(t, x)) |out| return out;
    }
    return null;
}

pub const request_archs = blk: {
    var list: [tags.len]registry.Tag = undefined;
    var n: usize = 0;
    for (tags) |t| if (Decl(t, "Ctx") != void and @hasField(Decl(t, "Ctx"), "request")) {
        list[n] = t;
        n += 1;
    };
    const out = list[0..n].*;
    break :blk out;
};

pub fn keepsRequest(comptime t: registry.Tag) bool {
    for (request_archs) |r| if (r == t) return true;
    return false;
}

pub fn RequestType(comptime t: registry.Tag) type {
    return @typeInfo(@typeInfo(@FieldType(Decl(t, "Ctx"), "request")).optional.child).pointer.child;
}

fn tagOfMember(comptime m: anytype) registry.Tag {
    return @field(registry.Tag, @tagName(m));
}

fn RequestUnion(comptime Of: fn (comptime registry.Tag) type) type {
    var names: [request_archs.len][]const u8 = undefined;
    var values: [request_archs.len]u8 = undefined;
    var types: [request_archs.len]type = undefined;
    for (request_archs, &names, &values, &types, 0..) |t, *name, *value, *ty, i| {
        name.* = @tagName(t);
        value.* = i;
        ty.* = Of(t);
    }
    return @Union(.auto, @Enum(u8, .exhaustive, &names, &values), &names, &types, &@splat(.{}));
}

fn RequestPtr(comptime t: registry.Tag) type {
    return *RequestType(t);
}

pub const NoRequest = struct {
    pub fn deinit(_: *NoRequest) void {}
    pub fn reset(_: *NoRequest) void {}
    pub fn residentBytes(_: *const NoRequest) u64 {
        return 0;
    }
};

pub const SlotRequest = if (request_archs.len == 0) NoRequest else struct {
    member: RequestUnion(RequestType),

    pub fn of(comptime t: registry.Tag, request: RequestType(t)) @This() {
        return .{ .member = @unionInit(@FieldType(@This(), "member"), @tagName(t), request) };
    }

    pub fn as(self: *@This(), comptime t: registry.Tag) ?*RequestType(t) {
        return switch (self.member) {
            inline else => |*r, m| if (comptime tagOfMember(m) == t) r else null,
        };
    }

    pub fn ref(self: *@This()) RequestRef {
        return switch (self.member) {
            inline else => |*r, m| .{ .member = @unionInit(@FieldType(RequestRef, "member"), @tagName(m), r) },
        };
    }

    pub fn deinit(self: *@This()) void {
        switch (self.member) {
            inline else => |*r| r.deinit(),
        }
    }

    pub fn reset(self: *@This()) void {
        switch (self.member) {
            inline else => |*r| r.reset(),
        }
    }

    pub fn residentBytes(self: *const @This()) u64 {
        return switch (self.member) {
            inline else => |*r| r.residentBytes(),
        };
    }
};

pub const RequestRef = if (request_archs.len == 0) struct {
    pub fn arch(_: RequestRef) registry.Tag {
        unreachable;
    }
    pub fn position(_: RequestRef) usize {
        unreachable;
    }
} else struct {
    member: RequestUnion(RequestPtr),

    pub fn arch(self: RequestRef) registry.Tag {
        return switch (self.member) {
            inline else => |_, m| tagOfMember(m),
        };
    }

    pub fn position(self: RequestRef) usize {
        return switch (self.member) {
            inline else => |r| if (comptime @hasDecl(@TypeOf(r.*), "position")) r.position() else r.offset,
        };
    }
};

pub fn requestOf(ctx: *const ForwardCtx) ?RequestRef {
    inline for (request_archs) |t| {
        if (@field(ctx.arch_ctx, @tagName(t)).request) |r| return .{ .member = @unionInit(@FieldType(RequestRef, "member"), @tagName(t), r) };
    }
    return null;
}

pub fn ctxForSlot(request: ?*SlotRequest) Ctx {
    var out: Ctx = .{};
    if (comptime request_archs.len == 0) return out;
    const r = request orelse return out;
    switch (r.member) {
        inline else => |*own, m| @field(out, @tagName(m)).request = own,
    }
    return out;
}

// ============================================================================
// Unit Tests
// ============================================================================

test "beside a held scope each side's items run in that side's turn, in their order; with no hold they run as one" {
    try mlx.requireGpu();
    const Item = struct { id: u8, own: bool };
    const Seen = struct {
        runs: usize = 0,
        ids: [2][4]u8 = @splat(@splat(0)),
        lens: [2]usize = .{ 0, 0 },
        own: [2]bool = .{ false, false },
        active: [2]bool = .{ false, false },
        rest: [2]bool = .{ false, false },

        fn run(self: *@This(), items: []Item, own: bool) anyerror!void {
            const at = self.runs;
            self.runs += 1;
            for (items, 0..) |it, i| self.ids[at][i] = it.id;
            self.lens[at] = items.len;
            self.own[at] = own;
            self.active[at] = mlx.engine.active;
            self.rest[at] = mlx.engine.mlx_at_rest.on.load(.acquire);
        }
    };
    const onEngineOf = struct {
        fn f(it: Item) bool {
            return it.own;
        }
    }.f;
    var items = [_]Item{ .{ .id = 1, .own = true }, .{ .id = 2, .own = false }, .{ .id = 3, .own = true }, .{ .id = 4, .own = false } };
    var alone: Seen = .{};
    try perSide(Item, &items, onEngineOf, &alone, Seen.run);
    try std.testing.expectEqual(@as(usize, 1), alone.runs);
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3, 4 }, alone.ids[0][0..alone.lens[0]]);
    try std.testing.expect(!alone.own[0]);

    const was_enabled = mlx.engine.enabled;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer engineHoldEnd();
    const swallows = mlx.rest_swallows.load(.monotonic);
    var held: Seen = .{};
    try perSide(Item, &items, onEngineOf, &held, Seen.run);
    try std.testing.expectEqual(@as(usize, 2), held.runs);
    try std.testing.expectEqualSlices(u8, &.{ 2, 4 }, held.ids[0][0..held.lens[0]]);
    try std.testing.expectEqualSlices(u8, &.{ 1, 3 }, held.ids[1][0..held.lens[1]]);
    try std.testing.expectEqual([2]bool{ false, true }, held.own);
    try std.testing.expectEqual([2]bool{ false, true }, held.active);
    try std.testing.expectEqual([2]bool{ false, true }, held.rest);
    try std.testing.expect(mlx.engine.active and mlx.engine.mlx_at_rest.on.load(.acquire));
    try std.testing.expectEqual(swallows, mlx.rest_swallows.load(.monotonic));
}

test "the last model on MLX's side gives back the arrays the EXL3 module cached for that side; one still held keeps them" {
    try mlx.requireGpu();
    dropHostArrays(0);
    const active = struct {
        fn read() usize {
            var n: usize = 0;
            _ = mlx.mlx_get_active_memory(&n);
            return n;
        }
    }.read;
    var models: MlxModels = .{};
    const before = active();
    models.held();
    models.held();
    _ = try sushi_exl3.linear.gemmInputs(3, 70, 32);
    const cached = active();
    try std.testing.expect(cached > before);
    models.gone();
    try std.testing.expectEqual(cached, active());
    models.gone();
    try std.testing.expectEqual(before, active());
}

test "a handle reads back the trunk it was made from, its stream and config" {
    inline for (comptime tags) |tag| {
        var t: Trunk = undefined;
        t.arch = tag;
        t.s = mlx.gpuStream();
        t.config = .{ .model_type = "handle-test" };
        const h = handleOf(&t);
        try std.testing.expectEqual(tag, std.meta.activeTag(h));
        try std.testing.expectEqual(&t, trunk(h));
        try std.testing.expectEqual(t.s.ctx, stream(h).ctx);
        try std.testing.expectEqualStrings("handle-test", config(h).model_type);
    }
}

test "a model type no arch names goes to the default arch" {
    if (registry.default == null) return;
    try std.testing.expectEqual(registry.default.?, try route("mistral"));
    try std.testing.expectEqual(registry.default.?, try route(""));
}

test "a served type the build left out is refused, a built one is routed to its arch" {
    for (model.served_model_types) |t| {
        if (registry.ofModelType(t)) |tag| {
            try std.testing.expectEqual(tag, try route(t));
        } else {
            try expectError(error.ArchitectureUnsupported, route(t));
        }
    }
}

test "an arch that declares no load hooks takes every default" {
    var cfg = ModelConfig{ .model_type = "not_a_served_arch" };
    try std.testing.expect((try weights(std.testing.io, std.testing.allocator, "", &cfg, false)) == null);
    try std.testing.expect((try residentLoadBytes(std.testing.io, std.testing.allocator, "", &cfg, false, false)) == null);
    try std.testing.expect(!try drafterOff(&cfg, ""));
    try std.testing.expect((try stageDrafter(std.testing.io, std.testing.allocator, &cfg, "", "", false)) == null);
    try std.testing.expect((try prepareDrafter(std.testing.io, std.testing.allocator, &cfg, "", "", null)) == null);
    try std.testing.expect((try dflashRowBounds(&cfg, null, null, 0)) == null);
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

test "cooler: warmLogitsDtypes dispatches each enabled arch's declaration or default" {
    const t = std.testing;
    inline for (comptime tags) |tag| {
        const expected = rt(tag).warm_logits_dtypes orelse default_warm_logits_dtypes;
        const got = warmLogitsDtypes(tag);
        try t.expect(got.len > 0);
        try t.expectEqualSlices(mlx.mlx_dtype, expected, got);
    }
}

test "serve: followLoop is a no-op for null handle and non-follower arch handles" {
    try followLoop(null);
    inline for (comptime tags) |tag| {
        if (comptime rt(tag).follow_loop == null) {
            var xfm: Trunk = undefined;
            xfm.arch = tag;
            try followLoop(registry.handleOf(&xfm));
        }
    }
}

test "a slot request is one arch's: each arch that keeps one has its own member, and the context points only its own arch at it" {
    if (comptime request_archs.len == 0) return error.SkipZigTest;
    inline for (request_archs) |t| {
        var r = SlotRequest.of(t, try RequestType(t).init(std.testing.allocator, 2));
        defer r.deinit();
        try std.testing.expect(r.as(t) != null);
        try std.testing.expectEqual(t, r.ref().arch());
        var fctx: ForwardCtx = undefined;
        fctx.arch_ctx = ctxForSlot(&r);
        try std.testing.expectEqual(t, requestOf(&fctx).?.arch());
        inline for (request_archs) |other| {
            const points = @field(fctx.arch_ctx, @tagName(other)).request != null;
            try std.testing.expectEqual(other == t, points);
            if (other != t) try std.testing.expect(r.as(other) == null);
        }
    }
}

test "arch_state and arch_ctx have a field per enabled arch, its declared type or void" {
    inline for (.{ .{ State, "State" }, .{ Ctx, "Ctx" } }) |c| {
        const names = @typeInfo(c[0]).@"struct".field_names;
        try std.testing.expectEqual(tags.len, names.len);
        inline for (names, tags) |name, t| {
            try std.testing.expectEqualStrings(@tagName(t), name);
            try std.testing.expect(@FieldType(c[0], name) == Decl(t, c[1]));
        }
    }
    const empty: Ctx = .{};
    _ = empty;
}

const arch_named_fields = [_][]const u8{};

fn namesTerm(comptime field: []const u8, comptime term: []const u8) bool {
    var i: usize = 0;
    while (i + term.len <= field.len) : (i += 1) {
        const starts = i == 0 or field[i - 1] == '_';
        const ends = i + term.len == field.len or field[i + term.len] == '_';
        if (starts and ends and std.mem.eql(u8, field[i..][0..term.len], term)) return true;
    }
    return false;
}

fn stem(comptime name: []const u8) []const u8 {
    var n = name.len;
    while (n > 0 and std.ascii.isDigit(name[n - 1])) n -= 1;
    return name[0..n];
}

test "no field of Trunk, ForwardCtx or Slot names an arch beyond the allowlist, and every allowlisted one still exists" {
    comptime {
        @setEvalBranchQuota(200_000);
        const handles = .{ @import("../trunk.zig").Trunk, @import("../trunk.zig").ForwardCtx, @import("../scheduler.zig").Slot };
        var offenders: []const u8 = "";
        var seen: [arch_named_fields.len]bool = @splat(false);
        for (handles) |T| for (@typeInfo(T).@"struct".field_names) |field| {
            const type_name = @typeName(T);
            const qualified = type_name[if (std.mem.lastIndexOfScalar(u8, type_name, '.')) |i| i + 1 else 0..] ++ "." ++ field;
            const names_arch = for (registry.registered_names) |arch| {
                if (std.mem.indexOf(u8, field, stem(arch)) != null) break true;
            } else for (registry.registered_seam_terms) |term| {
                if (namesTerm(field, term)) break true;
            } else false;
            if (names_arch) {
                const at: ?usize = for (arch_named_fields, 0..) |allowed, i| {
                    if (std.mem.eql(u8, allowed, qualified)) break i;
                } else null;
                if (at) |i| {
                    seen[i] = true;
                } else {
                    offenders = offenders ++ " " ++ qualified;
                }
            }
        };
        for (arch_named_fields, seen) |allowed, s| {
            if (!s) offenders = offenders ++ " stale:" ++ allowed;
        }
        if (offenders.len > 0) @compileError("arch-named handle fields:" ++ offenders);
    }
}
