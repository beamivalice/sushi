const std = @import("std");
const dsv41_state = @import("dsv41_state.zig");
const mlx = @import("../mlx.zig");
const trunk_mod = @import("../trunk.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const token_mask = @import("../text/token_mask.zig");
const rp_mod = @import("../reasoning_protocol.zig");
const depth_bounds = @import("../mtp_depth_bounds.zig");
const Trunk = trunk_mod.Trunk;
const Tokenizer = tokenizer_mod.Tokenizer;
const SSMCheckpoint = trunk_mod.SSMCheckpoint;
const mlx_ops = @import("../mlx_ops.zig");
const dsv41_prefix = @import("dsv41_prefix.zig");
const dsv41_serving = @import("dsv41_serving.zig");
const dsv41_borrow = @import("dsv41_borrow.zig");
const dsv41_config = @import("dsv41_config.zig");
const dsv41_weights = @import("dsv41_weights.zig");
const dsv41_moe = @import("dsv41_moe.zig");
const dsv41_forward = @import("dsv41_forward.zig");
const dsv41_snapshot = @import("dsv41_snapshot.zig");
const dsv41_warm = @import("dsv41_warm.zig");
const dsv41_store = @import("dsv41_store.zig");
const dsv41_model_test = @import("dsv41_model_test.zig");
const KVCache = trunk_mod.KVCache;
const test_support = @import("../test_support.zig");
const testing = std.testing;
const prefill_plan = @import("../prefill_plan.zig");
const CACHE_CLEAR_INTERVAL = prefill_plan.CACHE_CLEAR_INTERVAL;
const sampler = @import("../sampler.zig");
const SamplingParams = sampler.SamplingParams;
const decode_constraints = @import("../text/decode_constraints.zig");
const mtp_plan = @import("../mtp_plan.zig");
const spec_dispatch = @import("../arch/spec_dispatch.zig");
const SpecDisableReason = mtp_plan.SpecDisableReason;
const ThinkBound = decode_constraints.ThinkBound;
const generate = @import("../generate.zig");
const prefill_job = @import("../prefill_job.zig");
const dsv41_dspark = @import("dsv41_dspark.zig");
const expectError = @import("../test_expect.zig").expectError;
const dsv41_drafter = @import("dsv41_drafter.zig");
const DrafterDiag = dsv41_dspark.DrafterDiag;
const Generator = generate.Generator;
const SchemaConstraint = decode_constraints.SchemaConstraint;
const drafterEligible = dsv41_dspark.drafterEligible;
const drafterRowsForRoom = dsv41_dspark.drafterRowsForRoom;
const dsv41_max_drafts = dsv41_dspark.dsv41_max_drafts;
const dsv41_max_verify_rows = dsv41_dspark.dsv41_max_verify_rows;
const parseDrafterDiag = dsv41_dspark.parseDrafterDiag;
const LazyHeadRun = struct {
    tokens: std.ArrayList(u32) = .empty,
    logits: std.ArrayList(f32) = .empty,

    fn deinit(self: *LazyHeadRun, a: std.mem.Allocator) void {
        self.tokens.deinit(a);
        self.logits.deinit(a);
    }
};

/// A DSpark draft on the model's own state, as a context with no slot request runs it.
fn draftOnDefault(xfm: *Trunk, t1: u32) !dsv41_forward.Draft {
    var ctx = xfm.defaultCtx();
    return dsv41_serving.dsv41DraftImpl(xfm, &ctx, t1);
}

fn forwardIds(xfm: *Trunk, ctx: *trunk_mod.ForwardCtx, ids: []const u32) !mlx.mlx_array {
    const a = testing.allocator;
    const ids32 = try a.alloc(i32, ids.len);
    defer a.free(ids32);
    for (ids, ids32) |t, *o| o.* = @intCast(t);
    const shape = [_]c_int{ 1, @intCast(ids.len) };
    // On the side the forward's output is on, as the generator makes its token arrays.
    const host = mlx.engine.enter(xfm.outStream());
    const arr = mlx.mlx_array_new_data(ids32.ptr, &shape, 2, .int32);
    host.end();
    defer _ = mlx.mlx_array_free(arr);
    return xfm.forwardWith(ctx, arr);
}

fn argmaxHost(xfm: *Trunk, logits: mlx.mlx_array) !u32 {
    var am = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am);
    try mlx.check(mlx.mlx_argmax_axis(&am, logits, -1, false, xfm.outStream()));
    try mlx.check(mlx.mlx_array_eval(am));
    var v: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&v, am));
    return @intCast(v);
}

/// Greedy decode by hand: each step's token is evaluated from the logits before anything reads their bytes, as the
/// Generator does; with `lazy` the forward may hand the logits back unevaluated.
fn lazyHeadSteps(a: std.mem.Allocator, xfm: *Trunk, prompt: []const u32, steps: usize, lazy: bool) !LazyHeadRun {
    var run: LazyHeadRun = .{};
    errdefer run.deinit(a);
    try xfm.resetCache();
    var ctx = xfm.defaultCtx();
    var lg = try forwardIds(xfm, &ctx, prompt);
    var tok = try argmaxHost(xfm, lg);
    _ = mlx.mlx_array_free(lg);
    try run.tokens.append(a, tok);
    const vocab = dsv41_state.modelOf(xfm).?.cfg.vocab;
    for (0..steps) |_| {
        ctx.lazy_logits = lazy;
        lg = try forwardIds(xfm, &ctx, &.{tok});
        defer _ = mlx.mlx_array_free(lg);
        tok = try argmaxHost(xfm, lg);
        try mlx.check(mlx.mlx_array_eval(lg));
        const data = mlx.mlx_array_data_float32(lg) orelse return error.NoLogits;
        try run.logits.appendSlice(a, data[0..vocab]);
        try run.tokens.append(a, tok);
    }
    return run;
}

/// `lazyHeadSteps` with each step's token handed to the forward as the argmax array itself, read back after the forward
/// returns; `queue` lets the forward queue layer 0 ahead of it.
fn lazyIdSteps(a: std.mem.Allocator, xfm: *Trunk, prompt: []const u32, steps: usize, queue: bool) !LazyHeadRun {
    var run: LazyHeadRun = .{};
    errdefer run.deinit(a);
    const m = dsv41_state.modelOf(xfm).?;
    m.lazy_start = queue;
    defer m.lazy_start = true;
    try xfm.resetCache();
    var ctx = xfm.defaultCtx();
    var lg = try forwardIds(xfm, &ctx, prompt);
    defer _ = mlx.mlx_array_free(lg);
    const vocab = m.cfg.vocab;
    for (0..steps + 1) |step| {
        var am = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(am);
        try mlx.check(mlx.mlx_argmax_axis(&am, lg, -1, false, xfm.s));
        if (step < steps) {
            var one = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(one);
            try mlx.check(mlx.mlx_reshape(&one, am, &[_]c_int{ 1, 1 }, 2, xfm.s));
            ctx.lazy_logits = true;
            const next = try xfm.forwardWith(&ctx, one);
            _ = mlx.mlx_array_free(lg);
            lg = next;
        }
        try mlx.check(mlx.mlx_array_eval(am));
        var v: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&v, am));
        try run.tokens.append(a, @intCast(v));
        if (step < steps) {
            try mlx.check(mlx.mlx_array_eval(lg));
            try run.logits.appendSlice(a, (mlx.mlx_array_data_float32(lg) orelse return error.NoLogits)[0..vocab]);
        }
    }
    return run;
}

/// An image id the model emits has no image row behind it and is a plain token: read first or still on the GPU when
/// layer 0 is queued, the forward gives the same bytes.
fn emittedImageIdIsPlain(a: std.mem.Allocator, xfm: *Trunk, prompt: []const u32, token: u32) !void {
    const m = dsv41_state.modelOf(xfm).?;
    const vocab = m.cfg.vocab;
    const image_id = m.cfg.image_token_id;
    m.cfg.image_token_id = token;
    defer m.cfg.image_token_id = image_id;
    var logits: [2]std.ArrayList(f32) = @splat(.empty);
    defer for (&logits) |*l| l.deinit(a);
    for (&logits, [_]bool{ false, true }) |*out, queued| {
        try xfm.resetCache();
        var ctx = xfm.defaultCtx();
        const first = try forwardIds(xfm, &ctx, prompt);
        _ = mlx.mlx_array_free(first);
        const before = m.lazy_starts;
        var lg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lg);
        if (queued) {
            const base = [_]i32{ @intCast(token), 0 };
            const held = mlx.mlx_array_new_data(&base, &[_]c_int{ 1, 1 }, 2, .int32);
            defer _ = mlx.mlx_array_free(held);
            const none_ = mlx.mlx_array_new_data(&base[1], &[_]c_int{ 1, 1 }, 2, .int32);
            defer _ = mlx.mlx_array_free(none_);
            var id = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(id);
            try mlx.check(mlx.mlx_add(&id, held, none_, xfm.s));
            ctx.lazy_logits = true;
            lg = try xfm.forwardWith(&ctx, id);
        } else lg = try forwardIds(xfm, &ctx, &.{token});
        try testing.expectEqual(before + @intFromBool(queued), m.lazy_starts);
        try testing.expectEqual(prompt.len + 1, ctx.cache.step);
        try mlx.check(mlx.mlx_array_eval(lg));
        try out.appendSlice(a, (mlx.mlx_array_data_float32(lg) orelse return error.NoLogits)[0..vocab]);
    }
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(logits[0].items), std.mem.sliceAsBytes(logits[1].items));
}
/// The tiny STQ fixture loaded as the engine tests load it: engine decode on, the DSpark stages and a 64 MB cache.
const EngineFixture = struct {
    config: model_mod.ModelConfig,
    weights: model_weights.Weights,
    xfm: Trunk,
    ids: []u32,
    was_enabled: bool,

    fn open(self: *EngineFixture, dir: []const u8) !void {
        return self.openAsking(dir, null);
    }

    /// The pack loaded and run on the MLX route: where a test takes MLX's bytes from. A route is a load's for its
    /// life, so the reference is a load of its own, closed before the engine's opens.
    fn openMlx(self: *EngineFixture, dir: []const u8) !void {
        return self.openAsking(dir, .flag);
    }

    /// With `ask` the model decodes on the side `cooler_side` gives that ask, the pack and the GPU; without, the engine is forced on.
    fn openAsking(self: *EngineFixture, dir: []const u8, ask: ?@import("../arch/config.zig").CoolerAsk) !void {
        return self.openSized(dir, ask, 64 << 20);
    }

    /// `openAsking` with an expert cache of `cache_bytes`: a small one makes every forward read experts.
    fn openSized(self: *EngineFixture, dir: []const u8, ask: ?@import("../arch/config.zig").CoolerAsk, cache_bytes: u64) !void {
        try self.prepare(dir, ask, cache_bytes);
        try self.load(dir);
    }

    fn openWarmed(self: *EngineFixture, dir: []const u8) !void {
        return self.openSizedWarmed(dir, 64 << 20);
    }

    fn openSizedWarmed(self: *EngineFixture, dir: []const u8, cache_bytes: u64) !void {
        try self.prepare(dir, null, cache_bytes);
        self.config.test_skip_warm = false;
        try self.load(dir);
        errdefer self.deinit();
        try @import("arch.zig").warmup(&self.xfm);
    }

    /// What the test reads before a load: the fixture's token ids and the pack's config, with the route chosen.
    fn prepare(self: *EngineFixture, dir: []const u8, ask: ?@import("../arch/config.zig").CoolerAsk, cache_bytes: u64) !void {
        const a = testing.allocator;
        const io = std.Io.Threaded.global_single_threaded.io();
        self.was_enabled = mlx.engine.enabled;
        mlx.engine.enabled = true;
        errdefer self.restore();
        var fx = try dsv41_model_test.loadFixture(dir, "fixture_noqat.safetensors");
        defer fx.deinit();
        var sc = @import("dsv41_scope.zig").Scope.plain(a, mlx.gpuStream());
        defer sc.deinit();
        self.ids = try dsv41_model_test.tokens(&sc, &fx);
        errdefer a.free(self.ids);
        self.config = try model_parse.parseConfig(io, a, dir);
        errdefer self.config.deinit(a);
        self.config.expert_streaming = true;
        self.config.stream_mtp_head = true;
        self.config.expert_cache_bytes = cache_bytes;
        self.config.expert_source_dir = try a.dupe(u8, dir);
        // The side is the load's: every copy of this config carries it for the model's life.
        if (ask) |x| self.config.cooler.ask = x;
        self.config.cooler.for_test = self.config.cooler.ask == .none;
        self.config.test_skip_warm = true;
    }

    /// The load itself: the weights and the model over them.
    fn load(self: *EngineFixture, dir: []const u8) !void {
        const a = testing.allocator;
        const io = std.Io.Threaded.global_single_threaded.io();
        errdefer {
            self.config.deinit(a);
            a.free(self.ids);
            self.restore();
        }
        self.weights = try model_weights.loadWeightsForConfig(io, a, dir, &self.config, false);
        errdefer self.weights.deinit();
        self.xfm = try @import("../model_load/weights.zig").initTrunk(io, a, &self.config, &self.weights);
    }

    fn restore(self: *EngineFixture) void {
        test_support.restoreEngine(self.was_enabled);
    }

    fn deinit(self: *EngineFixture) void {
        self.xfm.deinit();
        self.weights.deinit();
        self.config.deinit(testing.allocator);
        testing.allocator.free(self.ids);
        self.restore();
    }

    fn model(self: *EngineFixture) *@import("dsv41_model.zig").Model {
        return dsv41_state.modelOf(&self.xfm).?;
    }

    /// `n` token ids, wrapping over the fixture's own.
    fn prompt(self: *const EngineFixture, buf: []u32) []const u32 {
        for (buf, 0..) |*t, i| t.* = self.ids[(i * 5 + 3) % self.ids.len];
        return buf;
    }
};

/// A prompt prefilled in one wide forward, then `k` more rows as the last prefill forward (a follow-up turn's tail), then
/// `steps` greedy one-row steps: the bytes of the tail's logits and of every step's, and the tokens.
fn shortPrefillBytes(a: std.mem.Allocator, xfm: *Trunk, prompt: []const u32, lead: usize, k: usize, steps: usize) !std.ArrayList(u8) {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    const vocab = dsv41_state.modelOf(xfm).?.cfg.vocab;
    try xfm.resetCache();
    var ctx = xfm.defaultCtx();
    const first = try forwardIds(xfm, &ctx, prompt[0..lead]);
    _ = mlx.mlx_array_free(first);
    var lg = try forwardIds(xfm, &ctx, prompt[lead..][0..k]);
    errdefer _ = mlx.mlx_array_free(lg);
    for (0..steps + 1) |_| {
        try mlx.check(mlx.mlx_array_eval(lg));
        const data = (mlx.mlx_array_data_float32(lg) orelse return error.NoLogits)[0..vocab];
        try out.appendSlice(a, std.mem.sliceAsBytes(data));
        const tok: u32 = @intCast(std.mem.indexOfMax(f32, data));
        try out.appendSlice(a, std.mem.asBytes(&tok));
        _ = mlx.mlx_array_free(lg);
        lg = .{ .ctx = null };
        lg = try forwardIds(xfm, &ctx, &.{tok});
    }
    _ = mlx.mlx_array_free(lg);
    return out;
}

/// A prompt of 40 rows whose rows 5 to 14 are image tokens that take `rows`, fed in chunks ending at `cuts`, then
/// `steps` greedy one-row steps: the bytes of every forward's logits.
fn imagePromptBytes(a: std.mem.Allocator, fx: *EngineFixture, rows: mlx.mlx_array, cuts: []const usize, steps: usize) !std.ArrayList(u8) {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    const m = fx.model();
    var buf: [40]u32 = undefined;
    var ids = fx.prompt(&buf)[0..40].*;
    for (ids[5..15]) |*id| id.* = m.cfg.image_token_id;
    try fx.xfm.resetCache();
    var ctx = fx.xfm.defaultCtx();
    ctx.vision_embeddings = rows;
    var at: usize = 0;
    var lg: mlx.mlx_array = .{ .ctx = null };
    errdefer _ = mlx.mlx_array_free(lg);
    for (cuts) |end| {
        _ = mlx.mlx_array_free(lg);
        lg = .{ .ctx = null };
        lg = try forwardIds(&fx.xfm, &ctx, ids[at..end]);
        ctx.vision_splice_offset += std.mem.count(u32, ids[at..end], &.{m.cfg.image_token_id});
        at = end;
    }
    for (0..steps + 1) |_| {
        try mlx.check(mlx.mlx_array_eval(lg));
        const data = (mlx.mlx_array_data_float32(lg) orelse return error.NoLogits)[0..m.cfg.vocab];
        try out.appendSlice(a, std.mem.sliceAsBytes(data));
        const tok: u32 = @intCast(std.mem.indexOfMax(f32, data));
        _ = mlx.mlx_array_free(lg);
        lg = .{ .ctx = null };
        lg = try forwardIds(&fx.xfm, &ctx, &.{tok});
    }
    _ = mlx.mlx_array_free(lg);
    return out;
}

/// The fixture has no tower: its last id stands for the image token, every layer gets an image routing bias far from
/// the text one (a row that took the wrong bias picks other experts), and ten bf16 rows stand for a tower's.
const ImageStandIn = struct {
    fx: *EngineFixture,
    image_was: u32,
    rows: mlx.mlx_array,

    fn give(a: std.mem.Allocator, fx: *EngineFixture) !ImageStandIn {
        const m = fx.model();
        var self: ImageStandIn = .{ .fx = fx, .image_was = m.cfg.image_token_id, .rows = mlx.mlx_array_new() };
        m.cfg.image_token_id = m.cfg.vocab - 1;
        errdefer self.drop();
        // The image biases and the tower's rows are the load's own: of the side the model forwards on.
        const host = mlx.engine.enter(fx.xfm.outStream());
        defer host.end();
        for (m.layers[0..m.cfg.layers]) |*ly| {
            try mlx.check(mlx.mlx_array_eval(ly.gate_bias));
            const bias = (mlx.mlx_array_data_float32(ly.gate_bias) orelse return error.NoBias)[0..mlx.mlx_array_size(ly.gate_bias)];
            const shifted = try a.alloc(f32, bias.len);
            defer a.free(shifted);
            for (bias, shifted, 0..) |b, *o, e| o.* = b + (if (e % 2 == 0) @as(f32, 6) else -6);
            ly.gate_bias_vl = mlx.mlx_array_new_data(shifted.ptr, &[_]c_int{ 1, @intCast(bias.len) }, 2, .float32);
        }
        const span = try a.alloc(f32, 10 * m.cfg.dim);
        defer a.free(span);
        var state: u32 = 0x1a6e;
        for (span) |*v| {
            state = state *% 1664525 +% 1013904223;
            v.* = @as(f32, @floatFromInt(state >> 8)) / 16777216.0 - 0.5;
        }
        const wide = mlx.mlx_array_new_data(span.ptr, &[_]c_int{ 10, @intCast(m.cfg.dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(wide);
        try mlx.check(mlx.mlx_astype(&self.rows, wide, .bfloat16, fx.xfm.outStream()));
        try mlx.check(mlx.mlx_array_eval(self.rows));
        return self;
    }

    fn drop(self: *ImageStandIn) void {
        const m = self.fx.model();
        _ = mlx.mlx_array_free(self.rows);
        for (m.layers[0..m.cfg.layers]) |*ly| {
            if (ly.gate_bias_vl.ctx != null) _ = mlx.mlx_array_free(ly.gate_bias_vl);
            ly.gate_bias_vl = .{ .ctx = null };
        }
        m.cfg.image_token_id = self.image_was;
    }
};
/// What one phase of a request asked of MLX: every call into mlx-c, and the ops among them.
/// What a phase asked of MLX: calls into it, ops built on it, and settings asked of its allocator at rest, which
/// reach nothing (`mlx.rest_swallows`).
const Asked = struct { calls: u64, ops: u64, swallows: u64 = 0 };

const Census = struct {
    calls: u64,
    ops: u64,
    swallows: u64 = 0,
    names: std.ArrayList(mlx.NameCount) = .empty,
    stats: @TypeOf(mlx.engine.stats()) = undefined,
    /// The engine's dispatches of the phase `end` closed.
    dispatched: u64 = 0,

    fn begin() !Census {
        var self: Census = .{ .calls = mlx.engine.mlxCalls(), .ops = mlx.engine.mlx_ops, .swallows = mlx.rest_swallows.load(.monotonic), .stats = mlx.engine.stats() };
        try mlx.callsByName(&self.names, testing.allocator);
        return self;
    }

    /// Ends it. `SUSHI_DSV41_CENSUS_TRACE` prints the phase's calls by entry point.
    fn end(self: *Census, comptime phase: []const u8) !Asked {
        defer {
            self.names.deinit(testing.allocator);
            self.names = .empty;
        }
        const asked: Asked = .{ .calls = mlx.engine.mlxCalls() - self.calls, .ops = mlx.engine.mlx_ops - self.ops, .swallows = mlx.rest_swallows.load(.monotonic) - self.swallows };
        self.dispatched = mlx.engine.stats().dispatches - self.stats.dispatches;
        if (std.c.getenv("SUSHI_DSV41_CENSUS_TRACE") == null) return asked;
        var now: std.ArrayList(mlx.NameCount) = .empty;
        defer now.deinit(testing.allocator);
        try mlx.callsByName(&now, testing.allocator);
        std.debug.print("[census] {s}: {d} calls, {d} ops, {d} settings at rest\n", .{ phase, asked.calls, asked.ops, asked.swallows });
        const now_stats = mlx.engine.stats();
        std.debug.print("[census]   engine: {d} dispatches, {d} submits, imports {d}, lends {d}, appends in place {d}, copied {d}\n", .{ now_stats.dispatches - self.stats.dispatches, now_stats.submits - self.stats.submits, now_stats.imports - self.stats.imports, now_stats.lends - self.stats.lends, now_stats.updates_in_place - self.stats.updates_in_place, now_stats.updates_copied - self.stats.updates_copied });
        for (now.items) |n| {
            var was: u64 = 0;
            for (self.names.items) |b| if (std.mem.eql(u8, b.name, n.name)) {
                was = b.count;
            };
            if (n.count != was) std.debug.print("[census]   {s} {d}\n", .{ n.name, n.count - was });
        }
        return asked;
    }
};

/// One load, the phases of a request, the unload: what each asked of MLX. With `own_weights` the engine wraps the
/// pack's weights itself.
/// What each phase of a Cooler load's life asks of MLX, and the engine's dispatches of each in `work`.
/// With `throwaway`, a load of `dir` first that is not counted; without, the caller has loaded it already.
fn censusOf(dir: []const u8, work: *[9]u64, throwaway: bool) ![9]Asked {
    const a = testing.allocator;
    var asked: [9]Asked = undefined;
    var fx: EngineFixture = undefined;
    if (throwaway) {
        HeldFixtures.releaseHeld();
        // What a process asks once (the device's description, a kernel probe) is its first load's: the load counted
        // is never that one, so a row reads the same alone and after other tests.
        var first: EngineFixture = undefined;
        try first.open(dir);
        first.deinit();
    }
    // The fixture's own reads (its token ids, the config) are the test's, not the load's.
    try fx.prepare(dir, null, 64 << 20);
    mlx.noteAllocator();
    var c = try Census.begin();
    errdefer c.names.deinit(a);
    try fx.load(dir);
    var open = true;
    defer if (open) fx.deinit();
    asked[8] = try c.end("the load");
    work[8] = c.dispatched;
    const m = fx.model();
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var buf: [48]u32 = undefined;
    const prompt = fx.prompt(&buf)[0..24];
    var image = try ImageStandIn.give(a, &fx);
    var image_given = true;
    defer if (image_given) image.drop();
    try dsv41_warm.warmOwnImages(m);

    const Request = struct {
        fn run(f: *EngineFixture, t: *Tokenizer, ids: []const u32, sampling: SamplingParams, opts: Generator.InitOptions) !void {
            const al = testing.allocator;
            try f.xfm.resetCache();
            var gen = try prefill_job.initWithOptions(std.Io.Threaded.global_single_threaded.io(), al, &f.xfm, t, ids, 6, sampling, &.{}, opts);
            defer gen.deinit(al);
            if (opts.drafter_enabled) {
                gen.drafter_diag = .sweep;
                while (try spec_dispatch.nextDrafterRound(&gen, al)) |r| al.free(r.tokens);
            } else while (try gen.next(al)) |_| {}
        }
    };
    // Once through everything first: the expert cache, the pools and the pipelines are a load's, not a request's.
    const greedy: SamplingParams = .{ .temperature = 0.0 };
    const seeded: SamplingParams = .{ .temperature = 0.8, .top_p = 0.95, .seed = 5 };
    const penalized: SamplingParams = .{ .temperature = 0.0, .presence_penalty = 0.5 };
    try Request.run(&fx, &tok, prompt, greedy, .{ .drafter_enabled = true });
    try Request.run(&fx, &tok, prompt, seeded, .{ .drafter_enabled = true });
    try Request.run(&fx, &tok, prompt, penalized, .{ .skip_lazy_preforward = true });

    c = try Census.begin();
    try Request.run(&fx, &tok, prompt, greedy, .{ .drafter_enabled = true });
    asked[0] = try c.end("greedy rounds: a 40-row prefill and 12 tokens");
    work[0] = c.dispatched;

    c = try Census.begin();
    try Request.run(&fx, &tok, prompt, seeded, .{ .drafter_enabled = true });
    asked[1] = try c.end("seeded rounds");
    work[1] = c.dispatched;

    c = try Census.begin();
    try Request.run(&fx, &tok, prompt, penalized, .{ .skip_lazy_preforward = true });
    asked[2] = try c.end("serial steps with a penalty");
    work[2] = c.dispatched;

    try fx.xfm.resetCache();
    var ctx = fx.xfm.defaultCtx();
    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, prompt));
    c = try Census.begin();
    var cp = try dsv41_prefix.capture(a, m, prompt.len);
    defer cp.deinit(a);
    asked[3] = try c.end("a restore point captured");
    work[3] = c.dispatched;

    try fx.xfm.resetCache();
    c = try Census.begin();
    try dsv41_prefix.restore(m, &cp, prompt);
    asked[4] = try c.end("the point restored");
    work[4] = c.dispatched;

    ctx = fx.xfm.defaultCtx();
    ctx.cache.step = prompt.len;
    c = try Census.begin();
    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, &.{prompt[3]}));
    asked[5] = try c.end("a step on the restored state");
    work[5] = c.dispatched;

    c = try Census.begin();
    var bytes = try imagePromptBytes(a, &fx, image.rows, &.{ 8, 16, 40 }, 2);
    bytes.deinit(a);
    asked[6] = try c.end("an image prompt in three chunks and 2 steps");
    work[6] = c.dispatched;

    image.drop();
    image_given = false;
    // Configs other tests launched on MLX and this load's requests dropped are MLX's to free, in a turn of its own as
    // a server gives it: the unload counted is the load's alone.
    mlx.engine.turnTo(false).end();
    try testing.expect(!mlx.owes());
    c = try Census.begin();
    open = false;
    fx.deinit();
    asked[7] = try c.end("the unload");
    work[7] = c.dispatched;

    return asked;
}
fn expectCoolerAsksNothing(dir: []const u8) !void {
    var work: [2][9]u64 = undefined;
    const asked = try censusOf(dir, &work[0], true);
    // A Cooler load holds the engine's scope from its first tensor to its unload: nothing is asked of MLX, whose
    // allocator the census read before the load as a served process does at the end of its boot.
    for (asked) |got| try testing.expectEqual(Asked{ .calls = 0, .ops = 0 }, got);
    // The engine's own work is the load's and the request's alone: a later load of the process dispatches the same.
    // The census before was this process's load of the pack too, so no uncounted load goes first.
    _ = try censusOf(dir, &work[1], false);
    try testing.expectEqualSlices(u64, &work[0], &work[1]);
}

/// The SSD tier as the scheduler arms it for a Cooler load, on a 256-token grid.
fn coolerTier(f: *EngineFixture, at: []const u8) !@import("../prefix_cache.zig").HotPrefixCache {
    return coolerTierOf(&f.config, at);
}

/// The SSD-first hybrid tier a Cooler load builds for `config`, at `at`.
fn coolerTierOf(config: *const model_mod.ModelConfig, at: []const u8) !@import("../prefix_cache.zig").HotPrefixCache {
    const kv_disk_cache = @import("../kv_disk_cache.zig");
    var hc = @import("../prefix_cache.zig").HotPrefixCache.initWithMem(testing.allocator, 0, 0);
    errdefer hc.deinit();
    hc.ssd_first = true;
    hc.hybrid = true;
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, testing.io, at, "dsv41-census", 0, 128);
    hc.disk.?.ssd_first = true;
    hc.disk.?.armTestSpace(256 << 30, 1 << 40);
    hc.disk.?.enableBackgroundWriter();
    hc.disk.?.ssm_max_per_entry = dsv41_prefix.disk_checkpoint_cap;
    try dsv41_prefix.setDiskGrownSpec(testing.allocator, config, &hc.disk.?);
    hc.disk.?.grown.?.span = 256;
    hc.arrays_on = @import("../cooler_side.zig").stream(config);
    hc.disk.?.arrays_on = hc.arrays_on;
    return hc;
}
/// A load or an unload as the scheduler runs it (`model_load.JobTurn`).
const LoadJob = struct {
    turn: mlx.engine.Turn,
    own: bool,

    fn begin(own: bool) LoadJob {
        const t = mlx.engine.turnTo(own);
        if (own) mlx.engine.hold();
        return .{ .turn = t, .own = own };
    }

    fn end(self: LoadJob) void {
        if (self.own) @import("../arch/handle.zig").engineHoldEnd();
        self.turn.end();
    }
};
/// What a prefill leaves and what decode does after it: the state's digest and the last row's logits after the prefill,
/// the digest after the decode, and the decode's tokens.
const WideRun = struct {
    prefill_dispatches: u64 = 0,
    prefill_digest: [32]u8 = undefined,
    final_digest: [32]u8 = undefined,
    logits: std.ArrayList(f32) = .empty,
    tokens: std.ArrayList(u32) = .empty,

    fn deinit(self: *WideRun, a: std.mem.Allocator) void {
        self.logits.deinit(a);
        self.tokens.deinit(a);
    }

    fn expectSame(want: *const WideRun, got: *const WideRun) !void {
        try testing.expectEqualSlices(u8, &want.prefill_digest, &got.prefill_digest);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want.logits.items), std.mem.sliceAsBytes(got.logits.items));
        try testing.expectEqualSlices(u32, want.tokens.items, got.tokens.items);
        try testing.expectEqualSlices(u8, &want.final_digest, &got.final_digest);
    }
};

fn stateHash(m: *@import("dsv41_model.zig").Model) ![32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    try dsv41_prefix.stateDigest(m, &h, m.s);
    return h.finalResult();
}

/// `stateHash` over what a later pass reads: of a decoder layer's window ring only the last `window` positions, as a
/// state-only chunk leaves the ring's `ring_slack` rows as an earlier pass wrote them (dsv41-arch, state-only chunks).
fn liveStateHash(m: *@import("dsv41_model.zig").Model) ![32]u8 {
    const dsv41_model = @import("dsv41_model.zig");
    const restore_dump = @import("../restore_dump.zig");
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    const n = (try dsv41_model.ensureState(m)).n;
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, n)));
    const slots = try m.gpa.alloc(dsv41_store.Slot, dsv41_snapshot.slotCount(m));
    defer m.gpa.free(slots);
    @memset(slots, dsv41_store.nil_slot);
    try dsv41_snapshot.captureStateShared(m, slots);
    defer for (slots) |*sl| dsv41_snapshot.freeSlot(sl);
    for (slots, 0..) |sl, i| for (sl, 0..) |x, k| {
        const ring = k == 0 and i % 2 == 0 and i < 2 * m.cfg.layers and i / 2 >= m.ced_split.?;
        if (!ring) {
            try restore_dump.feedArray(&h, x, m.s);
            continue;
        }
        const cap = mlx.getShape(x)[0];
        const w = mlx.getShape(x)[1];
        for (n - m.cfg.window..n) |pos| {
            const r: c_int = @intCast(pos % @as(usize, @intCast(cap)));
            var row = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(row);
            try mlx.check(mlx.mlx_slice(&row, x, &[_]c_int{ r, 0 }, 2, &[_]c_int{ r + 1, w }, 2, &[_]c_int{ 1, 1 }, 2, m.s));
            try restore_dump.feedArray(&h, row, m.s);
        }
    };
    return h.finalResult();
}

/// A prompt in `chunks`, the way the Generator hands it over (each chunk says how many rows the next has), then `steps`
/// greedy one-row decodes.
fn wideRun(a: std.mem.Allocator, xfm: *Trunk, prompt: []const u32, chunks: []const usize, steps: usize) !WideRun {
    var run: WideRun = .{};
    errdefer run.deinit(a);
    const m = dsv41_state.modelOf(xfm).?;
    try xfm.resetCache();
    var ctx = xfm.defaultCtx();
    var at: usize = 0;
    var tok: u32 = 0;
    const dispatches = mlx.engine.stats().dispatches;
    for (chunks, 0..) |n, i| {
        ctx.ahead_min_rows = if (i + 1 < chunks.len) chunks[i + 1] else 0;
        const lg = try forwardIds(xfm, &ctx, prompt[at..][0..n]);
        defer _ = mlx.mlx_array_free(lg);
        at += n;
        if (i + 1 < chunks.len) continue;
        tok = try argmaxHost(xfm, lg);
        try mlx.check(mlx.mlx_array_eval(lg));
        try run.logits.appendSlice(a, (mlx.mlx_array_data_float32(lg) orelse return error.NoLogits)[0..m.cfg.vocab]);
    }
    run.prefill_dispatches = mlx.engine.stats().dispatches - dispatches;
    run.prefill_digest = try stateHash(m);
    ctx.ahead_min_rows = 0;
    for (0..steps) |_| {
        try run.tokens.append(a, tok);
        const lg = try forwardIds(xfm, &ctx, &.{tok});
        defer _ = mlx.mlx_array_free(lg);
        tok = try argmaxHost(xfm, lg);
    }
    run.final_digest = try stateHash(m);
    return run;
}

/// Each of `plans` (a prompt cut into chunks) run on a Cooler load that holds every expert and then on one whose
/// `cache_bytes`, below the experts of the pack, makes the chunks stream (the union and the staged fill); `stall_ns`
/// pauses the staged fill after each rate group, on the streamed run only. With `refused`, the streamed run stages the
/// fill on the engine, which must stop with an error that names it.
fn wideChunkProof(dir: []const u8, plans: []const []const usize, cache_bytes: u64, stall_ns: u64, refused: ?[]const u8) !void {
    try mlx.requireGpu();
    // A refused forward unwinds without freeing what it held: it runs on an allocator that does not report that, and the
    // slabs it still holds time out their release at the end.
    const a = if (refused != null) std.heap.smp_allocator else testing.allocator;
    const timeouts = @import("../expert_stream/slabs.zig").slab_release_timeouts.load(.monotonic);
    defer if (refused != null) @import("../expert_stream/slabs.zig").slab_release_timeouts.store(timeouts, .monotonic);
    const io = std.Io.Threaded.global_single_threaded.io();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    var fx = try dsv41_model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = @import("dsv41_scope.zig").Scope.plain(a, mlx.gpuStream());
    defer sc.deinit();
    const ids = try dsv41_model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    var prompt: [1100]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = ids[(i * 5 + 3) % ids.len];
    var wants: std.ArrayList(WideRun) = .empty;
    defer {
        for (wants.items) |*w| w.deinit(a);
        wants.deinit(a);
    }
    // The reference is a load whose cache holds every expert: no chunk fills through the union.
    for ([_]bool{ false, true }) |streamed| {
        // A refusal is checked on the streamed load alone: the reference would go unread.
        if (!streamed and refused != null) continue;
        var config = try model_parse.parseConfig(io, a, dir);
        defer config.deinit(a);
        config.expert_streaming = true;
        config.expert_cache_bytes = if (streamed) cache_bytes else 64 << 20;
        config.expert_source_dir = try a.dupe(u8, dir);
        config.cooler.for_test = true;
        var weights = try model_weights.loadWeightsForConfig(io, a, dir, &config, false);
        defer weights.deinit();
        var xfm = try Trunk.init(io, a, config, &weights);
        defer xfm.deinit();
        try testing.expect(dsv41_state.modelOf(&xfm).?.onEngine());
        const hook = dsv41_state.stqExpertsOf(&xfm).?;
        for (plans, 0..) |chunks, pi| {
            if (!streamed) {
                try wants.append(a, try wideRun(a, &xfm, &prompt, chunks, 6));
                continue;
            }
            hook.stall_ns = stall_ns;
            hook.stage_on_engine = refused != null;
            const filled = hook.engine.fill_bytes_total;
            defer {
                hook.stall_ns = 0;
                hook.stage_on_engine = false;
            }
            if (refused) |name| {
                const scope_was = mlx.engine.active;
                if (wideRun(a, &xfm, &prompt, chunks, 6)) |ran| {
                    var r = ran;
                    r.deinit(a);
                    return error.ExpectedRefusal;
                } else |_| {}
                var buf: [512]u8 = undefined;
                const said = mlx.takeError(&buf) orelse return error.NoRefusalMessage;
                // A refused forward gives the scope back as it found it.
                try testing.expectEqual(scope_was, mlx.engine.active);
                try testing.expect(std.mem.indexOf(u8, said, name) != null);
                // A refused launch is its own failure: the kernel arm it used stays on for the process.
                try testing.expect(!@import("sushi_exl3").kernels.gemm_nax_failed);
                return;
            }
            const want = &wants.items[pi];
            var got = wideRun(a, &xfm, &prompt, chunks, 6) catch |e| {
                var buf: [512]u8 = undefined;
                if (mlx.takeError(&buf)) |said| std.debug.print("{s}\n", .{said});
                return e;
            };
            defer got.deinit(a);
            try testing.expect(got.prefill_dispatches > 0);
            try testing.expect(hook.engine.fill_bytes_total > filled);
            // The GPU has everything encoded before a read of the route began.
            try testing.expectEqual(@as(u64, 0), hook.held_at_read);
            try want.expectSame(&got);
            // An expert's scales are read from the SSD once; a later miss of it copies them and reads its trellis only.
            const kept = hook.engine.kept.?;
            try testing.expect(kept.read > 0 and kept.read <= kept.entries.len);
            try testing.expect(kept.served > 0);
        }
    }
}
/// `tail`: DSpark rounds up to the bound, then the old behavior (the forced commit, serial ticks after it).
const ThinkBoundMode = union(enum) { serial, tail, spark: DrafterDiag };

const ThinkBoundOutcome = struct {
    tokens: std.ArrayList(u32) = .empty,
    /// Tokens published when the bound fired.
    fired_at: ?usize = null,
    rounds_after: u64 = 0,
    drafted_after: u64 = 0,
    /// Rounds by verify width before the bound fired.
    rows_before: [dsv41_max_drafts + 2]u32 = @splat(0),
    resumed: bool = false,

    fn deinit(self: *ThinkBoundOutcome, a: std.mem.Allocator) void {
        self.tokens.deinit(a);
    }
};

/// The scheduler's order for one request: the bound is checked before every tick, `commitThoughtClose` commits the
/// forced ids and (DSpark) drains them back to a round entry.
fn thinkBoundRun(
    a: std.mem.Allocator,
    io: std.Io,
    xfm: *Trunk,
    tok: *Tokenizer,
    prompt: []const u32,
    want: u32,
    budget: u32,
    forced: []const u32,
    mode: ThinkBoundMode,
    params: SamplingParams,
) !ThinkBoundOutcome {
    var bound = ThinkBound{ .budget = budget, .opener_id = null, .closer_id = forced[forced.len - 2], .forced = forced, .in_think = true };
    try xfm.resetCache();
    var sampling = params;
    sampling.think_bound = &bound;
    var gen = try prefill_job.initWithOptions(io, a, xfm, tok, prompt, want, sampling, &.{}, switch (mode) {
        .serial => .{ .skip_lazy_preforward = true },
        .tail, .spark => .{ .drafter_enabled = true },
    });
    defer gen.deinit(a);
    if (mode != .serial) {
        try testing.expect(gen.drafter_on);
        gen.drafter_diag = if (mode == .spark) mode.spark else .{ .rows = 1 };
    }
    var out = ThinkBoundOutcome{};
    errdefer out.deinit(a);
    var at_fire = gen.drafter_stats;
    while (true) {
        bound.observe(gen.generated_ids.items);
        if (bound.due()) {
            bound.fired = true;
            out.fired_at = gen.generated_ids.items.len;
            at_fire = gen.drafter_stats;
            out.rows_before = at_fire.rows_hist;
            const r = try gen.commitForcedTokens(a, forced);
            defer a.free(r.emitted);
            try out.tokens.appendSlice(a, r.emitted);
            if (r.stopped) break;
            if (mode == .spark) switch (try spec_dispatch.drafterResumeAfterForced(&gen, a)) {
                .resumed => |closer| {
                    try out.tokens.append(a, closer);
                    out.resumed = true;
                    try testing.expect(!gen.spec_disabled_runtime);
                    try testing.expectEqual(SpecDisableReason.none, gen.spec_disable_reason);
                },
                .stopped => break,
                .refused => {},
            };
            continue;
        }
        if (mode != .serial and (!bound.fired or out.resumed)) {
            const r = (try spec_dispatch.nextDrafterRound(&gen, a)) orelse break;
            defer a.free(r.tokens);
            try out.tokens.appendSlice(a, r.tokens);
        } else {
            const t = (try gen.next(a)) orelse break;
            try out.tokens.append(a, t);
        }
    }
    out.rounds_after = gen.drafter_stats.rounds - at_fire.rounds;
    out.drafted_after = gen.drafter_stats.drafted - at_fire.drafted;
    return out;
}
/// A request over the tiny pack whose prefill leaves the decoder tails nothing reads (or runs them all), kept with its
/// restore points so they can be continued on the model.
const TailArm = struct {
    xfm: *Trunk,
    gen: Generator,
    tokens: std.ArrayList(u32) = .empty,
    /// The chunks this request's prefill left as state only.
    skipped: u64,

    fn start(a: std.mem.Allocator, xfm: *Trunk, tok: *Tokenizer, prompt: []const u32, offset: usize, skip: bool) !*TailArm {
        const io = std.Io.Threaded.global_single_threaded.io();
        const self = try a.create(TailArm);
        errdefer a.destroy(self);
        self.* = .{ .xfm = xfm, .gen = undefined, .skipped = 0 };
        const m = dsv41_state.modelOf(xfm).?;
        try xfm.resetCache();
        if (offset > 0) {
            _ = mlx.mlx_array_free(try @import("dsv41_model.zig").extend(m, prompt[0..offset], .last));
            xfm.cache.step = offset;
        }
        const only_before = m.state_only_used;
        const opts: Generator.InitOptions = .{
            .skip_lazy_preforward = true,
            .pinned_prefill_chunk = 256,
            .adaptive_chunk_width = false,
            .ssm_checkpoint_stride = 512,
            .ssm_checkpoint_max = 8,
            .ssm_checkpoint_pos_offset = offset,
            .skip_unread_tails = skip,
        };
        self.gen = try prefill_job.initWithOptions(io, a, xfm, tok, prompt[offset..], 6, .{ .temperature = 0.0 }, &.{}, opts);
        errdefer self.gen.deinit(a);
        errdefer self.tokens.deinit(a);
        try self.tokens.append(a, self.gen.next_token_id);
        while (try self.gen.next(a)) |t| try self.tokens.append(a, t);
        self.skipped = m.state_only_used - only_before;
        return self;
    }

    fn destroy(self: *TailArm, a: std.mem.Allocator) void {
        self.tokens.deinit(a);
        self.gen.deinit(a);
        a.destroy(self);
    }

    /// The logits of what a request does after restore point `i`: a pass of fewer rows than the window, then decode.
    fn continueAt(self: *TailArm, a: std.mem.Allocator, sc: *@import("dsv41_scope.zig").Scope, i: usize, prompt: []const u32) ![]f32 {
        const dsv41_model = @import("dsv41_model.zig");
        const m = dsv41_state.modelOf(self.xfm).?;
        const cp = &self.gen.ssm_checkpoints.items[i];
        try dsv41_prefix.restore(m, cp, prompt);
        var rows: std.ArrayList(f32) = .empty;
        errdefer rows.deinit(a);
        var at = cp.pos;
        for ([_]usize{ 5, 1, 1, 1 }) |n| {
            const lg = try dsv41_model.extend(m, prompt[at..][0..n], .all);
            defer _ = mlx.mlx_array_free(lg);
            const h = try dsv41_model_test.hostRows(sc, lg);
            defer a.free(h);
            try rows.appendSlice(a, h);
            at += n;
        }
        return rows.toOwnedSlice(a);
    }
};
const grammar_test_schema =
    \\{"type":"object","properties":{"a":{"type":"boolean"},"b":{"type":"integer"}},"required":["a","b"],"additionalProperties":false}
;

/// JSON bytes cycled over the tiny vocabulary (id 0 pad), `closer` spelling the reasoning close.
fn grammarTestBytes(a: std.mem.Allocator, vocab: usize, closer: u32, eos: u32) !token_mask.TokenBytes {
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const bytes = try arena.allocator().alloc(?[]const u8, vocab);
    const chars = "{}\":,abtruefals0123456789 -";
    for (bytes, 0..) |*b, i| b.* = if (i < 2) null else chars[(i - 2) % chars.len ..][0..1];
    bytes[closer] = rp_mod.BARE_THINK_CLOSER;
    bytes[eos] = null;
    return token_mask.TokenBytes.init(arena, bytes, eos);
}

const GrammarMode = union(enum) { serial, spark: ?DrafterDiag };

const GrammarOutcome = struct {
    tokens: std.ArrayList(u32) = .empty,
    /// Where the answer starts in the token stream, null when the reasoning never closed.
    payload_from: ?usize = null,
    finish: []const u8 = "",
    rounds: u64 = 0,
    drafted: u64 = 0,
    serial: u64 = 0,
    /// The answer's bytes, owned.
    payload: []u8 = &.{},

    fn deinit(self: *GrammarOutcome, a: std.mem.Allocator) void {
        self.tokens.deinit(a);
        a.free(self.payload);
    }
};

fn grammarRun(
    a: std.mem.Allocator,
    io: std.Io,
    xfm: *Trunk,
    tok: *Tokenizer,
    prompt: []const u32,
    want: u32,
    tb: *const token_mask.TokenBytes,
    closer: ?u32,
    eos: u32,
    params: SamplingParams,
    mode: GrammarMode,
) !GrammarOutcome {
    var parsed = try std.json.parseFromSlice(std.json.Value, a, grammar_test_schema, .{});
    defer parsed.deinit();
    var sc: SchemaConstraint = undefined;
    try sc.initFromValue(a, parsed.value, tb);
    defer sc.deinit();
    var proto = rp_mod.Protocol{};
    var candidates = [_]u32{closer orelse 0};
    if (closer != null) {
        try testing.expect(proto.setCloser(rp_mod.BARE_THINK_CLOSER));
        proto.closer_span_candidates = &candidates;
        try testing.expect(proto.setForced(&.{closer.?}));
        sc.deferWithProtocol(&proto);
    }
    sc.constraint.row_masks = true;
    var sampling = params;
    sampling.constraint = &sc.constraint;
    try xfm.resetCache();
    var gen = try prefill_job.initWithOptions(io, a, xfm, tok, prompt, want, sampling, &.{eos}, switch (mode) {
        .serial => .{ .skip_lazy_preforward = true },
        .spark => .{ .drafter_enabled = true },
    });
    defer gen.deinit(a);
    var out = GrammarOutcome{};
    errdefer out.deinit(a);
    switch (mode) {
        .serial => while (try gen.next(a)) |t| try out.tokens.append(a, t),
        .spark => |diag| {
            try testing.expect(gen.drafter_on);
            if (diag) |d| gen.drafter_diag = d;
            blocks: while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
                defer a.free(r.tokens);
                for (r.tokens) |t| {
                    if (t == eos) break :blocks;
                    try out.tokens.append(a, t);
                }
            }
        },
    }
    out.finish = gen.finish_reason;
    out.rounds = gen.drafter_stats.rounds;
    out.drafted = gen.drafter_stats.drafted;
    out.serial = gen.drafter_stats.serial;
    var payload: std.ArrayList(u8) = .empty;
    errdefer payload.deinit(a);
    var lead: usize = 0;
    if (closer == null) {
        out.payload_from = 0;
    } else if (sc.constraint.pending_span) |span| {
        out.payload_from = span.token_index;
        lead = span.byte_offset;
    }
    if (out.payload_from) |from| for (out.tokens.items[@min(from, out.tokens.items.len)..]) |t| try payload.appendSlice(a, tb.bytes[t] orelse "");
    out.payload = try a.dupe(u8, payload.items[@min(lead, payload.items.len)..]);
    payload.deinit(a);
    return out;
}

/// A finished answer is JSON the schema accepts: both fields, nothing else.
fn expectAnswer(a: std.mem.Allocator, out: GrammarOutcome) !void {
    if (!std.mem.eql(u8, out.finish, "stop") or out.payload_from == null) return;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, out.payload, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    const b = obj.get("b").?;
    // RFC 8259 / JSON Schema "integer" permits `-0`, which `std.json` parses as `.float = -0.0`.
    const b_int = b == .integer or (b == .float and b.float == 0 and std.math.signbit(b.float));
    try testing.expect(obj.get("a").? == .bool and b_int and obj.count() == 2);
}
const WidthProbe = struct {
    const dsv41_model = @import("dsv41_model.zig");
    const A = mlx.mlx_array;

    /// One forward of `ids` as the server runs it: a verify round, or a plain chunk when `plain`.
    fn forward(xfm: *Trunk, ids: []const u32, plain: bool) !A {
        const m = dsv41_state.modelOf(xfm).?;
        const engine = xfm.expert_stream.?;
        const st = try dsv41_model.ensureState(m);
        try @import("dsv41_borrow.zig").beforeForward(engine, &xfm.config, &m.cfg, ids.len, st.n + ids.len, 0, .{});
        engine.beginForward();
        const out = if (plain) try dsv41_model.extendAhead(m, ids, .last, dsv41_weights.SPAN, null, &.{}) else try dsv41_forward.verify(m, ids);
        engine.finishForward(ids.len);
        try mlx.check(mlx.mlx_array_eval(out));
        return out;
    }

    fn last(t: *const dsv41_weights.Trace, name: []const u8) ?A {
        var i = t.items.items.len;
        while (i > 0) {
            i -= 1;
            if (std.mem.eql(u8, t.items.items[i].name, name)) return t.items.items[i].arr;
        }
        return null;
    }

    const TraceHost = struct {
        const Entry = struct {
            name: []const u8,
            data: []const f32,
            row_len: usize,
            arr: A,
        };
        entries: std.ArrayList(Entry) = .empty,
        index: std.StringHashMapUnmanaged(usize) = .empty,

        fn init(a: std.mem.Allocator, s: mlx.mlx_stream, t: *const dsv41_weights.Trace) !TraceHost {
            var self: TraceHost = .{};
            errdefer self.deinit(a);
            var arrs: std.ArrayList(A) = .empty;
            defer arrs.deinit(a);
            for (t.items.items) |it| {
                if (self.index.contains(it.name) or std.mem.startsWith(u8, it.name, "ffn_")) continue;
                const src = last(t, it.name).?;
                const sh = mlx.getShape(src);
                var row_len: usize = 1;
                for (sh[1..]) |d| row_len *= @intCast(d);
                var f = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(f);
                try mlx.check(mlx.mlx_astype(&f, src, .float32, s));
                var c = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(c);
                try mlx.check(mlx.mlx_contiguous(&c, f, false, s));
                _ = mlx.mlx_array_free(f);
                const owned_name = try a.dupe(u8, it.name);
                errdefer a.free(owned_name);
                try self.index.put(a, owned_name, self.entries.items.len);
                try self.entries.append(a, .{ .name = owned_name, .data = &.{}, .row_len = row_len, .arr = c });
                try arrs.append(a, c);
            }
            if (arrs.items.len > 0) {
                const vec = mlx.mlx_vector_array_new_data(arrs.items.ptr, arrs.items.len);
                defer _ = mlx.mlx_vector_array_free(vec);
                try mlx.check(mlx.mlx_eval(vec));
                for (self.entries.items) |*e| {
                    const p = mlx.mlx_array_data_float32(e.arr) orelse return error.HostRead;
                    e.data = p[0..mlx.mlx_array_size(e.arr)];
                }
            }
            return self;
        }

        fn deinit(self: *TraceHost, a: std.mem.Allocator) void {
            for (self.entries.items) |e| {
                a.free(e.name);
                _ = mlx.mlx_array_free(e.arr);
            }
            self.entries.deinit(a);
            self.index.deinit(a);
        }

        fn rowSlice(self: *const TraceHost, name: []const u8, row: usize) ?[]const f32 {
            const idx = self.index.get(name) orelse return null;
            const e = self.entries.items[idx];
            return e.data[row * e.row_len ..][0..e.row_len];
        }
    };

    /// Counts the elements of row `row` of `wide` that differ from row 0 of `narrow`; reports each name that differs.
    fn diffRowHost(wide: *const TraceHost, narrow: *const TraceHost, row: usize, verbose: bool) !usize {
        var differing: usize = 0;
        for (wide.entries.items) |e| {
            const nr = narrow.rowSlice(e.name, 0) orelse continue;
            const wr = e.data[row * e.row_len ..][0..e.row_len];
            if (std.mem.startsWith(u8, e.name, "a_topk")) {
                // A wider block carries more picks, -1 past the row's own; packed picks index rows gathered per call,
                // so only which entries are -1 compares across widths.
                var same = wr.len >= nr.len;
                if (same) for (wr, 0..) |v, j| {
                    same = same and (v == -1) == (j >= nr.len or nr[j] == -1);
                };
                if (!same) {
                    differing += 1;
                    if (verbose) std.debug.print("  row {d} {s}: the picks differ (wide {d}, narrow {d})\n", .{ row, e.name, wr.len, nr.len });
                }
                continue;
            }
            if (wr.len != nr.len) return error.ShapeMismatch;
            var cnt: usize = 0;
            var maxd: f32 = 0;
            var maxv: f32 = 0;
            for (wr, nr) |x, y| {
                if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) cnt += 1;
                maxd = @max(maxd, @abs(x - y));
                maxv = @max(maxv, @abs(y));
            }
            if (cnt > 0) {
                differing += 1;
                if (verbose) std.debug.print("  row {d} {s}: {d}/{d} differ, max |d| {e:.3} (max |x| {e:.3})\n", .{ row, e.name, cnt, wr.len, maxd, maxv });
            }
        }
        return differing;
    }

    fn at(a: std.mem.Allocator, xfm: *Trunk, prompt: []const u32, cont: []const u32, W: usize, verbose: bool) !usize {
        @setRuntimeSafety(true);
        if (W == 0 or W > dsv41_max_verify_rows or cont.len <= W) return error.BadProbeWidth;
        defer dsv41_weights.width_probe = null;
        const m = dsv41_state.modelOf(xfm).?;
        // One-row rounds, each traced and evaluated once into host f32.
        dsv41_model.resetState(m);
        _ = mlx.mlx_array_free(try forward(xfm, prompt, true));
        var narrow: [dsv41_max_verify_rows + 1]TraceHost = @splat(.{});
        defer for (&narrow) |*t| t.deinit(a);
        for (0..W + 1) |i| {
            var tr: dsv41_weights.Trace = .{ .gpa = a };
            defer tr.deinit();
            dsv41_weights.width_probe = &tr;
            defer dsv41_weights.width_probe = null;
            _ = mlx.mlx_array_free(try forward(xfm, cont[i .. i + 1], false));
            try dsv41_forward.finishVerify(m, 0);
            narrow[i] = try TraceHost.init(a, m.s, &tr);
        }

        // The same tokens as one W-row verify that keeps every row, then a one-row round after it.
        dsv41_model.resetState(m);
        _ = mlx.mlx_array_free(try forward(xfm, prompt, true));
        var wide: dsv41_weights.Trace = .{ .gpa = a };
        defer wide.deinit();
        var after: dsv41_weights.Trace = .{ .gpa = a };
        defer after.deinit();
        {
            dsv41_weights.width_probe = &wide;
            defer dsv41_weights.width_probe = null;
            _ = mlx.mlx_array_free(try forward(xfm, cont[0..W], false));
            try dsv41_forward.finishVerify(m, W - 1);
        }
        {
            dsv41_weights.width_probe = &after;
            defer dsv41_weights.width_probe = null;
            _ = mlx.mlx_array_free(try forward(xfm, cont[W .. W + 1], false));
            try dsv41_forward.finishVerify(m, 0);
        }
        var wide_h = try TraceHost.init(a, m.s, &wide);
        defer wide_h.deinit(a);
        var after_h = try TraceHost.init(a, m.s, &after);
        defer after_h.deinit(a);
        const kept = @min(2, W);
        var bad: usize = 0;
        for (0..W) |r| bad += try diffRowHost(&wide_h, &narrow[r], r, verbose);
        if (verbose) std.debug.print("  -- the one-row round after the wide verify\n", .{});
        bad += try diffRowHost(&after_h, &narrow[W], 0, verbose);

        // A W-row verify that keeps two rows (its drafts after the first are wrong), then one-row rounds over the rest.
        dsv41_model.resetState(m);
        _ = mlx.mlx_array_free(try forward(xfm, prompt, true));
        {
            var ids: [dsv41_max_verify_rows]u32 = undefined;
            @memcpy(ids[0..W], cont[0..W]);
            for (kept..W) |k| ids[k] = (cont[k] + 1) % @as(u32, @intCast(m.cfg.vocab));
            var t: dsv41_weights.Trace = .{ .gpa = a };
            defer t.deinit();
            dsv41_weights.width_probe = &t;
            _ = mlx.mlx_array_free(try forward(xfm, ids[0..W], false));
            dsv41_weights.width_probe = null;
            try dsv41_forward.finishVerify(m, kept - 1);
            var th = try TraceHost.init(a, m.s, &t);
            defer th.deinit(a);
            if (verbose) std.debug.print("  -- rejected verify: kept rows\n", .{});
            for (0..kept) |r| bad += try diffRowHost(&th, &narrow[r], r, verbose);
        }
        for (kept..W + 1) |i| {
            var t: dsv41_weights.Trace = .{ .gpa = a };
            defer t.deinit();
            dsv41_weights.width_probe = &t;
            _ = mlx.mlx_array_free(try forward(xfm, cont[i .. i + 1], false));
            dsv41_weights.width_probe = null;
            try dsv41_forward.finishVerify(m, 0);
            var th = try TraceHost.init(a, m.s, &t);
            defer th.deinit(a);
            if (verbose) std.debug.print("  -- one-row round {d} after the rollback\n", .{i});
            bad += try diffRowHost(&th, &narrow[i], 0, verbose);
        }

        // One-row rounds with a draft pass before each, as a drafted round runs it.
        dsv41_model.resetState(m);
        _ = mlx.mlx_array_free(try forward(xfm, prompt, true));
        for (0..W + 1) |i| {
            var d = try dsv41_forward.draftHeads(m, cont[i], .conf);
            d.deinit();
            var t: dsv41_weights.Trace = .{ .gpa = a };
            defer t.deinit();
            dsv41_weights.width_probe = &t;
            _ = mlx.mlx_array_free(try forward(xfm, cont[i .. i + 1], false));
            dsv41_weights.width_probe = null;
            try dsv41_forward.finishVerify(m, 0);
            var th = try TraceHost.init(a, m.s, &t);
            defer th.deinit(a);
            if (verbose) std.debug.print("  -- one-row round {d} behind a draft\n", .{i});
            bad += try diffRowHost(&th, &narrow[i], 0, verbose);
        }
        return bad;
    }
};
/// A cache of 1.5 MB is under the tiny pack's experts, so the load streams; 64 MB holds them all.
fn prefetchAt(dir: []const u8, budget_gb: u64, mode: ?model_mod.SsdPrefetchMode, cache_bytes: u64) !bool {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var config = try model_parse.parseConfig(io, a, dir);
    defer config.deinit(a);
    config.expert_streaming = true;
    config.expert_cache_bytes = cache_bytes;
    config.expert_ssd_budget_bytes = budget_gb << 30;
    config.ssd_prefetch = mode;
    config.expert_source_dir = try a.dupe(u8, dir);
    config.test_skip_warm = true;
    var weights = try model_weights.loadWeightsForConfig(io, a, dir, &config, false);
    defer weights.deinit();
    var xfm = try Trunk.init(io, a, config, &weights);
    defer xfm.deinit();
    const on = xfm.expert_stream.?.prefetcher != null;
    try testing.expectEqual(on, dsv41_state.modelOf(&xfm).?.prefetch_lead_rows != 0);
    return on;
}
/// The ops a request puts on MLX in `want` serial ticks.
fn opsOver(gen: *Generator, a: std.mem.Allocator, want: usize) !u64 {
    const before = mlx.engine.mlx_ops;
    for (0..want) |_| {
        _ = try gen.next(a);
    }
    return mlx.engine.mlx_ops - before;
}
/// One request on the engine through `mode`, its ids.
const Mode = enum { serial, serial_lazy, rows1, rows3, sweep, adaptive };

fn engineIds(fx: *EngineFixture, tok: *Tokenizer, prompt: []const u32, want: u32, sampling: SamplingParams, mode: Mode, out: *std.ArrayList(u32)) !void {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    try fx.xfm.resetCache();
    const opts: Generator.InitOptions = switch (mode) {
        .serial => .{ .skip_lazy_preforward = true },
        .serial_lazy => .{},
        else => .{ .drafter_enabled = true },
    };
    var gen = try prefill_job.initWithOptions(io, a, &fx.xfm, tok, prompt, want, sampling, &.{}, opts);
    defer gen.deinit(a);
    switch (mode) {
        .serial, .serial_lazy => while (try gen.next(a)) |t| try out.append(a, t),
        else => {
            gen.drafter_diag = switch (mode) {
                .rows1 => .{ .rows = 1 },
                .rows3 => .{ .rows = 3 },
                .sweep => .sweep,
                else => .off,
            };
            while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
                defer a.free(r.tokens);
                try out.appendSlice(a, r.tokens);
            }
        },
    }
}
/// The first `n` greedy tokens after a prompt of 30.
fn greedyRun(fx: *EngineFixture, prompt: []const u32, comptime n: usize) ![n]u32 {
    try fx.xfm.resetCache();
    var ctx = fx.xfm.defaultCtx();
    var lg = try forwardIds(&fx.xfm, &ctx, prompt[0..30]);
    var out: [n]u32 = undefined;
    for (&out) |*tok| {
        tok.* = try argmaxHost(&fx.xfm, lg);
        _ = mlx.mlx_array_free(lg);
        lg = try forwardIds(&fx.xfm, &ctx, &.{tok.*});
    }
    _ = mlx.mlx_array_free(lg);
    return out;
}

// ── What the bug hunt's scratch tests proved, kept ──

/// The engine's pool and mappings as a balance sheet, read with every pass handed over.
const Sheet = struct {
    in_use: u64,
    asked: u64,
    mapped: u64,

    fn now() Sheet {
        mlx.engine.close();
        const s = mlx.engine.stats();
        return .{ .in_use = s.pool_bytes - s.pool_free, .asked = s.pool_asked, .mapped = s.mapped_bytes };
    }
};

/// A request of `n` tokens as the Generator serves it: DSpark rounds swept over their widths, or serial steps. Its
/// tokens go to `out`, and it is dropped after `stop_after` rounds or steps, as a client that leaves.
fn runRequest(f: *EngineFixture, t: *Tokenizer, ids: []const u32, sampling: SamplingParams, opts: Generator.InitOptions, n: u32, stop_after: ?usize, out: ?*std.ArrayList(u32)) !void {
    const al = testing.allocator;
    try f.xfm.resetCache();
    var gen = try prefill_job.initWithOptions(std.Io.Threaded.global_single_threaded.io(), al, &f.xfm, t, ids, n, sampling, &.{}, opts);
    defer gen.deinit(al);
    var done: usize = 0;
    if (opts.drafter_enabled) {
        gen.drafter_diag = .sweep;
        while (try spec_dispatch.nextDrafterRound(&gen, al)) |r| {
            defer al.free(r.tokens);
            if (out) |o| try o.appendSlice(al, r.tokens);
            done += 1;
            if (stop_after) |k| if (done >= k) return;
        }
    } else while (try gen.next(al)) |x| {
        if (out) |o| try o.append(al, x);
        done += 1;
        if (stop_after) |k| if (done >= k) return;
    }
}

/// The bytes of `logits`, evaluated.
fn logitBytes(a: std.mem.Allocator, out: *std.ArrayList(u8), logits: mlx.mlx_array) !void {
    try mlx.check(mlx.mlx_array_eval(logits));
    const n = mlx.mlx_array_size(logits) * mlx.mlx_array_itemsize(logits);
    try out.appendSlice(a, (mlx.mlx_array_data_uint8(logits) orelse return error.NoLogits)[0..n]);
}

/// The logits of `ids[from..]` on the state at `from` and of `steps` greedy tokens after them.
fn continueBytes(a: std.mem.Allocator, fx: *EngineFixture, ids: []const u32, from: usize, steps: usize) !std.ArrayList(u8) {
    return continueBytesAs(a, fx, ids, from, steps, null);
}

/// `continueBytes` as a slot's forwards run it, over `request`'s decode state.
fn continueBytesAs(a: std.mem.Allocator, fx: *EngineFixture, ids: []const u32, from: usize, steps: usize, request: ?*@import("dsv41_model.zig").Request) !std.ArrayList(u8) {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var ctx = fx.xfm.defaultCtx();
    ctx.arch_ctx.dsv41.request = request;
    ctx.cache.step = from;
    var l = try forwardIds(&fx.xfm, &ctx, ids[from..]);
    defer _ = mlx.mlx_array_free(l);
    var pos = ids.len;
    for (0..steps) |_| {
        try logitBytes(a, &out, l);
        const t = try argmaxHost(&fx.xfm, l);
        _ = mlx.mlx_array_free(l);
        l = mlx.mlx_array_new();
        ctx = fx.xfm.defaultCtx();
        ctx.arch_ctx.dsv41.request = request;
        ctx.cache.step = pos;
        l = try forwardIds(&fx.xfm, &ctx, &.{t});
        pos += 1;
    }
    return out;
}

/// The request's state at `pos` as bytes: every array of its restore point.
fn stateBytes(a: std.mem.Allocator, m: *@import("dsv41_model.zig").Model, pos: usize) !std.ArrayList(u8) {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var cp = try dsv41_prefix.capture(a, m, pos);
    defer cp.deinit(a);
    for (cp.layers) |l| for ([_]mlx.mlx_array{ l.conv_state, l.ssm_state }) |x| {
        if (x.ctx != null) try logitBytes(a, &out, x);
    };
    return out;
}
/// The tokens a serial request publishes when the pool buffer of its fourth step at `point` is refused, as the scheduler
/// sees them: a step that fails, or that returns with an error latched, ends the request. False when no buffer was.
fn refusedStepTokens(fx: *EngineFixture, t: *Tokenizer, ids: []const u32, sampling: SamplingParams, point: ?mlx.FaultSites.SitePoint, out: *std.ArrayList(u32)) !bool {
    const a = testing.allocator;
    try fx.xfm.resetCache();
    var gen = try prefill_job.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, &fx.xfm, t, ids, 5, sampling, &.{}, .{ .skip_lazy_preforward = true });
    defer gen.deinit(a);
    for (0..2) |_| try out.append(a, (try gen.next(a)).?);
    if (point) |p| mlx.engine.fault.armAt(p);
    const step = gen.next(a);
    const fired = point != null and !mlx.engine.fault.armed();
    mlx.engine.fault.disarm();
    var got = step catch return fired;
    while (got) |tok| {
        try out.append(a, tok);
        if (mlx.errorPending()) return fired;
        got = gen.next(a) catch return fired;
    }
    return fired;
}
/// A prompt whose first 25 tokens are `first`'s and whose rest are other ids: a second turn that parts from the first.
fn partingPrompt(fx: *const EngineFixture, first: []const u32, out: *[40]u32) void {
    @memcpy(out[0..25], first[0..25]);
    for (out[25..], 25..) |*t, i| t.* = (fx.ids[i % fx.ids.len] + 1) % 90;
}

/// `ids[0..20]` prefilled cold in chunks of 12 and 8, then `continueBytes` from there.
fn coldContinue(a: std.mem.Allocator, fx: *EngineFixture, ids: []const u32) !std.ArrayList(u8) {
    try fx.xfm.resetCache();
    var at: usize = 0;
    for ([_]usize{ 12, 8 }) |n| {
        var ctx = fx.xfm.defaultCtx();
        ctx.cache.step = at;
        _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, ids[at .. at + n]));
        at += n;
    }
    return continueBytes(a, fx, ids, 20, 6);
}
/// A request's forward of `ids` from its state's position, its state lent to the model as a slot's would be.
fn forwardOn(fx: *EngineFixture, r: *@import("dsv41_model.zig").Request, ids: []const u32) !mlx.mlx_array {
    const lent = @import("dsv41_model.zig").lend(fx.model(), r);
    defer lent.end();
    var ctx = fx.xfm.defaultCtx();
    ctx.cache.step = r.position();
    return forwardIds(&fx.xfm, &ctx, ids);
}
/// The caps as `serve` installs them, with the engine's own budget live: what a forward and a request's end move.
const ServedCaps = struct {
    was_cap: u64,

    fn install() ServedCaps {
        const self: ServedCaps = .{ .was_cap = dsv41_borrow.pool_ram_cap };
        dsv41_borrow.pool_ram_cap = 1 << 40;
        return self;
    }

    fn restore(self: ServedCaps) void {
        dsv41_borrow.pool_ram_cap = self.was_cap;
        mlx.engine.budget(std.math.maxInt(u64)) catch {};
    }

    fn setOwn(bytes: u64) void {
        mlx.engine.budget(bytes) catch {};
    }
    fn ignore(_: u64) void {}
    fn clear() void {}
    const ops: dsv41_borrow.PoolOps = .{ .set_limit = &ignore, .clear = &clear, .set_transient = &ignore, .set_own = &setOwn, .restore_ram = &ignore };
};

/// `shortPrefillBytes` with a greedy token fed back: a `lead`-row prefill, `k` rows, `steps` steps, each one's logits
/// and token. `spoil` writes that byte over the pool's free buffers before every forward.
fn greedyBytes(a: std.mem.Allocator, xfm: *Trunk, prompt: []const u32, lead: usize, k: usize, steps: usize, spoil: ?u8) !std.ArrayList(u8) {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    const vocab = dsv41_state.modelOf(xfm).?.cfg.vocab;
    try xfm.resetCache();
    if (spoil) |b| _ = mlx.engine.poison.free(b);
    var ctx = xfm.defaultCtx();
    _ = mlx.mlx_array_free(try forwardIds(xfm, &ctx, prompt[0..lead]));
    if (spoil) |b| _ = mlx.engine.poison.free(b);
    var lg = try forwardIds(xfm, &ctx, prompt[lead..][0..k]);
    defer _ = mlx.mlx_array_free(lg);
    for (0..steps + 1) |_| {
        try mlx.check(mlx.mlx_array_eval(lg));
        const data = (mlx.mlx_array_data_float32(lg) orelse return error.NoLogits)[0..vocab];
        try out.appendSlice(a, std.mem.sliceAsBytes(data));
        const tok: u32 = @intCast(std.mem.indexOfMax(f32, data));
        try out.appendSlice(a, std.mem.asBytes(&tok));
        _ = mlx.mlx_array_free(lg);
        lg = mlx.mlx_array_new();
        if (spoil) |b| _ = mlx.engine.poison.free(b);
        lg = try forwardIds(xfm, &ctx, &.{tok});
    }
    return out;
}
/// A prefill, then one-row steps and verify rounds of chosen widths and accept counts, a draft after each: the logits'
/// bytes, the drafts and the state's hash at the end. `rebuild_all` lets every layer of a pass rebuild after a missed pick.
fn roundMixBytes(a: std.mem.Allocator, fx: *EngineFixture, prompt: []const u32, rebuild_all: bool) !std.ArrayList(u8) {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    const m = fx.model();
    if (rebuild_all) m.route_spec_rebuilds = std.math.maxInt(u32);
    const vocab = m.cfg.vocab;
    try fx.xfm.resetCache();
    var ctx = fx.xfm.defaultCtx();
    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, prompt[0..20]));
    var at: usize = 20;
    for ([_][2]usize{ .{ 5, 2 }, .{ 0, 0 }, .{ 6, 0 }, .{ 4, 3 }, .{ 0, 0 }, .{ 3, 1 }, .{ 0, 0 }, .{ 2, 1 }, .{ 7, 6 }, .{ 0, 0 } }) |round| {
        const verify_rows, const accepted = round;
        const rows = @max(verify_rows, 1);
        if (at + rows > prompt.len) break;
        const lg = if (verify_rows == 0) try forwardIds(&fx.xfm, &ctx, prompt[at..][0..1]) else try dsv41_serving.dsv41VerifyImpl(&fx.xfm, &ctx, prompt[at..][0..rows]);
        defer _ = mlx.mlx_array_free(lg);
        try mlx.check(mlx.mlx_array_eval(lg));
        try out.appendSlice(a, std.mem.sliceAsBytes((mlx.mlx_array_data_float32(lg) orelse return error.NoLogits)[0 .. vocab * rows]));
        if (verify_rows != 0) try dsv41_serving.dsv41FinishImpl(&fx.xfm, &ctx, accepted);
        at += if (verify_rows == 0) 1 else accepted + 1;
        var d = try draftOnDefault(&fx.xfm, prompt[at - 1]);
        defer d.deinit();
        try out.appendSlice(a, std.mem.sliceAsBytes(d.ids));
        try out.appendSlice(a, std.mem.sliceAsBytes(d.conf));
    }
    try out.appendSlice(a, &(try stateHash(m)));
    return out;
}
/// `imagePromptBytes` with the image ids at `spans`, which take `rows` in order.
fn imageSpanBytes(a: std.mem.Allocator, fx: *EngineFixture, rows: mlx.mlx_array, spans: []const [2]usize, cuts: []const usize, steps: usize) !std.ArrayList(u8) {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    const m = fx.model();
    var buf: [48]u32 = undefined;
    var ids = fx.prompt(&buf)[0..48].*;
    for (spans) |span| for (ids[span[0]..span[1]]) |*id| {
        id.* = m.cfg.image_token_id;
    };
    try fx.xfm.resetCache();
    var ctx = fx.xfm.defaultCtx();
    ctx.vision_embeddings = rows;
    var at: usize = 0;
    var lg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lg);
    for (cuts) |end| {
        _ = mlx.mlx_array_free(lg);
        lg = mlx.mlx_array_new();
        lg = try forwardIds(&fx.xfm, &ctx, ids[at..end]);
        ctx.vision_splice_offset += std.mem.count(u32, ids[at..end], &.{m.cfg.image_token_id});
        at = end;
    }
    for (0..steps + 1) |_| {
        try mlx.check(mlx.mlx_array_eval(lg));
        const data = (mlx.mlx_array_data_float32(lg) orelse return error.NoLogits)[0..m.cfg.vocab];
        try out.appendSlice(a, std.mem.sliceAsBytes(data));
        const tok: u32 = @intCast(std.mem.indexOfMax(f32, data));
        _ = mlx.mlx_array_free(lg);
        lg = mlx.mlx_array_new();
        lg = try forwardIds(&fx.xfm, &ctx, &.{tok});
    }
    return out;
}
fn roundIds(fx: *EngineFixture, tok: *Tokenizer, prompt: []const u32, want: u32, sampling: SamplingParams, diag: DrafterDiag, out: *std.ArrayList(u32)) !void {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    try fx.xfm.resetCache();
    var gen = try prefill_job.initWithOptions(io, a, &fx.xfm, tok, prompt, want, sampling, &.{}, .{ .drafter_enabled = true });
    defer gen.deinit(a);
    gen.drafter_diag = diag;
    while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
        defer a.free(r.tokens);
        try out.appendSlice(a, r.tokens);
    }
    try testing.expectEqualStrings("length", gen.finish_reason);
}
/// A digest of the logits past `steps` tokens fed `ids[at..]`: pushes the cut rows past the window in one chunk,
/// then hashes its logits and two trailing one-row decode steps.
fn tailDigest(fx: *EngineFixture, ctx: *trunk_mod.ForwardCtx, ids: []const u32, at: usize, steps: usize) ![32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    const vocab = fx.model().cfg.vocab;
    for (0..steps) |j| {
        const lg = try forwardIds(&fx.xfm, ctx, ids[at + j ..][0..1]);
        defer _ = mlx.mlx_array_free(lg);
        try mlx.check(mlx.mlx_array_eval(lg));
        h.update(std.mem.sliceAsBytes((mlx.mlx_array_data_float32(lg) orelse return error.NoLogits)[0..vocab]));
    }
    return h.finalResult();
}
/// `want` greedy DSpark tokens over `prompt` at `mode`.
fn dsparkTokens(a: std.mem.Allocator, fx: *EngineFixture, prompt: []const u32, want: u32, mode: ?DrafterDiag) !std.ArrayList(u32) {
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    try fx.xfm.resetCache();
    var gen = try prefill_job.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, &fx.xfm, &tok, prompt, want, .{ .temperature = 0.0 }, &.{}, .{ .drafter_enabled = true });
    defer gen.deinit(a);
    if (mode) |d| gen.drafter_diag = d;
    var got: std.ArrayList(u32) = .empty;
    errdefer got.deinit(a);
    while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
        defer a.free(r.tokens);
        try got.appendSlice(a, r.tokens);
    }
    try testing.expectEqual(@as(usize, want), got.items.len);
    return got;
}
/// Four prompts, each through DSpark under a dear and a cheap round-cost model: a dear plain step makes the policy draft
/// wide, a cheap one keeps it plain, and the two texts must be one.
fn expectOneTextAtEveryCost(fx: *EngineFixture, sampling: SamplingParams) !void {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var parted: usize = 0;
    for (0..2) |shift| {
        var buf: [20]u32 = undefined;
        for (&buf, 0..) |*t, i| t.* = fx.ids[(i * 5 + 3 + shift * 11) % fx.ids.len];
        var said: [2]std.ArrayList(u32) = @splat(.empty);
        defer for (&said) |*s| s.deinit(a);
        for ([_]bool{ true, false }, &said) |dear, *got| {
            try fx.xfm.resetCache();
            var gen = try prefill_job.initWithOptions(io, a, &fx.xfm, &tok, &buf, 12, sampling, &.{}, .{ .drafter_enabled = true });
            defer gen.deinit(a);
            gen.drafter_policy.cost = if (dear) .{ .plain_ms = 900, .step_ms = 3, .draft_ms = 1, .prior = 3, .streamed = false } else .{ .plain_ms = 5, .step_ms = 40, .draft_ms = 1, .prior = 40, .streamed = false };
            gen.drafter_timing = gen.drafter_policy.cost;
            while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
                defer a.free(r.tokens);
                try got.appendSlice(a, r.tokens);
            }
        }
        if (!std.mem.eql(u32, said[0].items, said[1].items)) {
            std.debug.print("prompt {d}: the dear and the cheap cost model part at token {d}\n", .{ shift, std.mem.indexOfDiff(u32, said[0].items, said[1].items).? });
            parted += 1;
        }
    }
    try testing.expectEqual(@as(usize, 0), parted);
}

test "SUSHI_DSV41_DSPARK_ROWS never forces a verify wider than dsv41VerifyImpl accepts" {
    const limit = dsv41_max_verify_rows;
    try testing.expectEqual(DrafterDiag{ .rows = limit }, parseDrafterDiag("17"));
    try testing.expectEqual(DrafterDiag{ .rows = limit }, parseDrafterDiag("255"));
    try testing.expectEqual(DrafterDiag{ .rows = 7 }, parseDrafterDiag("7"));
    try testing.expectEqual(DrafterDiag{ .rows = 1 }, parseDrafterDiag("0"));
    try testing.expectEqual(DrafterDiag.sweep, parseDrafterDiag("sweep"));
    try testing.expectEqual(DrafterDiag.off, parseDrafterDiag("wide"));
}

test "dsv41 generator: on MLX's route a seeded sampled request verifies at one width whatever the cost model says (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dsv41_model = @import("dsv41_model.zig");
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const hfx = try heldStqMlx();
    const xfm = &hfx.xfm;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const prompt = hfx.ids[0..17];
    const want: u32 = 6;
    dsv41_model.setDsparkExact(dsv41_state.modelOf(xfm).?, false);
    defer dsv41_model.setDsparkExact(dsv41_state.modelOf(xfm).?, true);

    const Perturb = enum { none, dear, cheap, owed };
    var base_hist: [dsv41_max_drafts + 2]u32 = undefined;
    var base_tokens: std.ArrayList(u32) = .empty;
    defer base_tokens.deinit(a);
    for ([_]Perturb{ .none, .dear, .cheap, .owed }) |perturb| {
        try xfm.resetCache();
        var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, want, .{ .temperature = 0.8, .seed = 7 }, &.{}, .{ .drafter_enabled = true });
        defer gen.deinit(a);
        try testing.expect(gen.drafter_on);
        switch (perturb) {
            .none => {},
            .dear => {
                gen.drafter_policy.cost = .{ .plain_ms = 900, .step_ms = 3, .draft_ms = 1, .prior = 3 };
                gen.drafter_timing = gen.drafter_policy.cost;
            },
            .cheap => {
                gen.drafter_policy.cost = .{ .plain_ms = 5, .step_ms = 40, .draft_ms = 1, .prior = 40 };
                gen.drafter_timing = gen.drafter_policy.cost;
            },
            .owed => {
                gen.drafter_policy.gate.owed = 6;
                gen.drafter_policy.gate.period = 8;
            },
        }
        var got: std.ArrayList(u32) = .empty;
        defer got.deinit(a);
        while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
            defer a.free(r.tokens);
            try got.appendSlice(a, r.tokens);
        }
        try testing.expectEqual(@as(usize, want), got.items.len);
        if (perturb == .none) {
            base_hist = gen.drafter_stats.rows_hist;
            try base_tokens.appendSlice(a, got.items);
            continue;
        }
        try testing.expectEqualSlices(u32, &base_hist, &gen.drafter_stats.rows_hist);
        try testing.expectEqualSlices(u32, base_tokens.items, got.items);
    }

    // An unseeded request keeps the adaptive policy: the cost model still moves its width.
    var widths: [2][dsv41_max_drafts + 2]u32 = undefined;
    for ([_]Perturb{ .dear, .cheap }, 0..) |perturb, i| {
        try xfm.resetCache();
        var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, 10, .{ .temperature = 0.8 }, &.{}, .{ .drafter_enabled = true });
        defer gen.deinit(a);
        gen.drafter_policy.cost = if (perturb == .dear) .{ .plain_ms = 900, .step_ms = 3, .draft_ms = 1, .prior = 3 } else .{ .plain_ms = 5, .step_ms = 40, .draft_ms = 1, .prior = 40 };
        gen.drafter_timing = gen.drafter_policy.cost;
        while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| a.free(r.tokens);
        widths[i] = gen.drafter_stats.rows_hist;
    }
    try testing.expect(!std.mem.eql(u32, &widths[0], &widths[1]));
}

test "dsv41 generator: DSpark requests leave the MLX active memory flat (DSV41_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const hfx = try heldTinyMlx();
    const xfm = &hfx.xfm;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();

    var baseline: usize = 0;
    var active: usize = 0;
    for (0..4) |i| {
        try xfm.resetCache();
        var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, hfx.ids[0..17], 6, .{ .temperature = 0.0 }, &.{}, .{ .drafter_enabled = true });
        while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| a.free(r.tokens);
        gen.deinit(a);
        if (i == 1) try mlx.check(mlx.mlx_get_active_memory(&baseline));
    }
    try mlx.check(mlx.mlx_get_active_memory(&active));
    try testing.expect(active <= baseline + 64 * 1024);
}

test "dsv41 generator: the restore point behind a thought's closer, written mid-decode, restores from an SSD file to the live state's continuation bit for bit (DSV41_TINY)" {
    try mlx.requireGpu();
    const dsv41_model = @import("dsv41_model.zig");
    const prefix_cache = @import("../prefix_cache.zig");
    const kv_disk_cache = @import("../kv_disk_cache.zig");
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const hfx = try heldTinyMlx();
    const ids = hfx.ids;
    const config = hfx.config;
    const xfm = &hfx.xfm;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const s = xfm.s;
    var prompt: [520]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = ids[(i * 5 + 3) % ids.len];
    const want: u32 = 12;
    // The suffix is what the next turn adds after the thought.
    var suffix: [8]u32 = undefined;
    for (&suffix, 0..) |*t, i| t.* = (ids[(i * 3 + 1) % ids.len] + 1) % 90;
    const greedy = SamplingParams{ .temperature = 0.0 };

    // The id a round is told to end behind: a token the plain run emits early.
    var plain: std.ArrayList(u32) = .empty;
    defer plain.deinit(a);
    {
        var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, &prompt, 8, greedy, &.{}, .{ .drafter_enabled = true });
        defer gen.deinit(a);
        gen.drafter_diag = .{ .rows = 4 };
        while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
            defer a.free(r.tokens);
            try plain.appendSlice(a, r.tokens);
        }
    }
    const end_id = plain.items[5];

    // The live state's continuation: the request stops where the round ended and the suffix runs on its state.
    var point: usize = 0;
    var next_buf: [520 + 12 + 8]u32 = undefined;
    var want_logits: ?mlx.mlx_array = null;
    defer if (want_logits) |w| {
        _ = mlx.mlx_array_free(w);
    };
    {
        try xfm.resetCache();
        var cache = try KVCache.initWithConfig(a, config.num_hidden_layers, trunk_mod.KVQuantConfig.engine_default);
        defer cache.deinit();
        if (config.swaRingTokens() > 0) cache.setSwaRing(config.sliding_window);
        var off: usize = 0;
        var ctx = xfm.defaultCtx();
        ctx.cache = &cache;
        ctx.moe_seq_offset = &off;
        var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, &prompt, want, greedy, &.{}, .{ .ctx = ctx, .drafter_enabled = true });
        defer gen.deinit(a);
        gen.drafter_diag = .{ .rows = 4 };
        gen.drafter_round_ends_at = end_id;
        while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
            defer a.free(r.tokens);
            if (r.tokens[r.tokens.len - 1] != end_id) continue;
            point = prompt.len + gen.generated_ids.items.len;
            @memcpy(next_buf[0..prompt.len], &prompt);
            @memcpy(next_buf[prompt.len..point], gen.generated_ids.items);
            @memcpy(next_buf[point .. point + suffix.len], &suffix);
            want_logits = try dsv41_model.extend(dsv41_state.modelOf(xfm).?, &suffix, .all);
            break;
        }
    }
    try testing.expect(point > prompt.len);
    const next = next_buf[0 .. point + suffix.len];

    // The same request again, writing the point where the round ends and decoding on to the end.
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
    {
        var hc = prefix_cache.HotPrefixCache.initWithMem(a, 0, 0);
        defer hc.deinit();
        hc.ssd_first = true;
        hc.hybrid = true;
        hc.cp_thin = .min_span_recency;
        hc.disk = try kv_disk_cache.DiskTier.init(a, testing.io, base, "dsv41-thought", 0, 128);
        hc.disk.?.ssd_first = true;
        hc.disk.?.cp_thin = .min_span_recency;
        hc.disk.?.armTestSpace(256 << 30, 1 << 40);
        hc.disk.?.enableBackgroundWriter();

        try xfm.resetCache();
        var cache = try KVCache.initWithConfig(a, config.num_hidden_layers, trunk_mod.KVQuantConfig.engine_default);
        defer cache.deinit();
        if (config.swaRingTokens() > 0) cache.setSwaRing(config.sliding_window);
        var off: usize = 0;
        var ctx = xfm.defaultCtx();
        ctx.cache = &cache;
        ctx.moe_seq_offset = &off;
        var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, &prompt, want, greedy, &.{}, .{ .ctx = ctx, .drafter_enabled = true });
        defer gen.deinit(a);
        gen.drafter_diag = .{ .rows = 4 };
        gen.drafter_round_ends_at = end_id;
        var written = false;
        while (true) {
            const armed = gen.drafter_round_ends_at != null;
            const r = (try spec_dispatch.nextDrafterRound(&gen, a)) orelse break;
            defer a.free(r.tokens);
            if (!armed or r.tokens[r.tokens.len - 1] != end_id) continue;
            gen.drafter_round_ends_at = null;
            try testing.expectEqual(point, prompt.len + gen.generated_ids.items.len);
            try dsv41_prefix.writeDecodePointDsv41(&hc, &cache, dsv41_state.modelOf(xfm).?, next[0..point], false, .{});
            written = true;
        }
        try testing.expect(written);
        // The end-of-request commit: the generator's own points (none here) and the whole token record.
        try dsv41_prefix.markRows(&cache, s);
        var all = std.ArrayList(u32).empty;
        defer all.deinit(a);
        try all.appendSlice(a, &prompt);
        try all.appendSlice(a, gen.generated_ids.items);
        const st = try hc.commitWithRing(&cache, all.items, false, 0, 0, null, null, null, null, prompt.len, .{});
        try testing.expect(st == .disk_only);
        hc.flushPendingDisk(s);
        hc.disk.?.drainWriter();
        try testing.expectEqual(@as(u64, 0), hc.disk.?.writeErrors());
        try testing.expectEqualSlices(u32, &.{@intCast(point)}, hc.disk.?.entries.items[0].ssm_positions);
    }

    // A tier that never saw the write restores the point and runs the suffix to the same bits.
    var hc = prefix_cache.HotPrefixCache.initWithMem(a, 0, 0);
    defer hc.deinit();
    hc.ssd_first = true;
    hc.hybrid = true;
    hc.cp_thin = .min_span_recency;
    hc.disk = try kv_disk_cache.DiskTier.init(a, testing.io, base, "dsv41-thought", 0, 128);
    hc.disk.?.ssd_first = true;
    hc.disk.?.cp_thin = .min_span_recency;
    hc.disk.?.armTestSpace(256 << 30, 1 << 40);
    hc.disk.?.enableBackgroundWriter();
    try xfm.resetCache();
    var target = try KVCache.initWithConfig(a, config.num_hidden_layers, trunk_mod.KVQuantConfig.engine_default);
    defer target.deinit();
    var moe: usize = 0;
    const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, dsv41_state.modelOf(xfm).?, s, next, false, 0, null, &.{}, 9, false);
    try testing.expectEqual(point, res.matched);
    try testing.expect(hc.last_restored_disk_id != null);
    const got = try dsv41_model.extend(dsv41_state.modelOf(xfm).?, &suffix, .all);
    defer _ = mlx.mlx_array_free(got);
    try mlx_ops.expectArrayBits(want_logits.?, got);
}

test "dsv41 generator: a one-row decode that hands its logits back unevaluated and queues layer 0 ahead of its token gives the evaluated head's tokens and logits bit for bit (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const hfx = try heldStqMlx();
    const xfm = &hfx.xfm;
    const m = dsv41_state.modelOf(xfm).?;
    try testing.expect(m.dspark != null);
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const prompt = hfx.ids[0..17];
    const steps: usize = 4;

    // The warm-up's DSpark verifies defer their heads too.
    const warmed = m.heads_deferred;
    var want = try lazyHeadSteps(a, xfm, prompt, steps, false);
    defer want.deinit(a);
    try testing.expectEqual(warmed, m.heads_deferred);
    var got = try lazyHeadSteps(a, xfm, prompt, steps, true);
    defer got.deinit(a);
    try testing.expectEqual(warmed + steps, m.heads_deferred);
    try testing.expectEqualSlices(u32, want.tokens.items, got.tokens.items);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want.logits.items), std.mem.sliceAsBytes(got.logits.items));

    // The Generator's pipelined greedy decode takes the same path and says the same tokens: the waited head, the
    // deferred head, and the deferred head with layer 0 queued ahead of the token.
    var served: [3]std.ArrayList(u32) = @splat(.empty);
    defer for (&served) |*r| r.deinit(a);
    var used: [3]u64 = undefined;
    var started: [3]u64 = undefined;
    for (&served, &used, &started, [_][2]bool{ .{ false, false }, .{ true, false }, .{ true, true } }) |*out, *n, *started_n, arm| {
        m.lazy_head, m.lazy_start = arm;
        const before = m.heads_deferred;
        const before_starts = m.lazy_starts;
        try xfm.resetCache();
        var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, @intCast(steps + 1), .{ .temperature = 0.0 }, &.{}, .{});
        defer gen.deinit(a);
        while (try gen.next(a)) |t| try out.append(a, t);
        n.* = m.heads_deferred - before;
        started_n.* = m.lazy_starts - before_starts;
    }
    m.lazy_head = true;
    m.lazy_start = true;
    try testing.expectEqual(@as(u64, 0), used[0]);
    try testing.expect(used[1] >= steps - 2);
    try testing.expectEqual([_]u64{ 0, 0 }, started[0..2].*);
    try testing.expect(started[2] >= steps - 2);
    try testing.expectEqual(@as(usize, steps + 1), served[0].items.len);
    try testing.expectEqualSlices(u32, served[0].items, served[1].items);
    try testing.expectEqualSlices(u32, served[0].items, served[2].items);

    // A token still on the GPU, as the Generator's argmax is: the logits and tokens match the token read first.
    var held_back = try lazyIdSteps(a, xfm, prompt, steps, false);
    defer held_back.deinit(a);
    const queued_before = m.lazy_starts;
    var queued = try lazyIdSteps(a, xfm, prompt, steps, true);
    defer queued.deinit(a);
    try testing.expectEqual(@as(u64, steps), m.lazy_starts - queued_before);
    try testing.expectEqualSlices(u32, want.tokens.items, queued.tokens.items);
    try testing.expectEqualSlices(u32, held_back.tokens.items, queued.tokens.items);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(held_back.logits.items), std.mem.sliceAsBytes(queued.logits.items));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want.logits.items), std.mem.sliceAsBytes(queued.logits.items));

    try emittedImageIdIsPlain(a, xfm, prompt, want.tokens.items[0]);

    // A request that reads the logits themselves keeps the evaluated head.
    const kept = m.heads_deferred;
    try xfm.resetCache();
    var penalised = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, 4, .{ .temperature = 0.0, .presence_penalty = 0.5 }, &.{}, .{});
    defer penalised.deinit(a);
    while (try penalised.next(a)) |_| {}
    try testing.expectEqual(kept, m.heads_deferred);
}

test "dsv41 engine: the load clock times every phase of a load and the phases add up to its total (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const load_clock = @import("../load_clock.zig");
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    var config = try model_parse.parseConfig(io, a, dir);
    defer config.deinit(a);
    config.expert_streaming = true;
    config.stream_mtp_head = true;
    config.expert_cache_bytes = 64 << 20;
    config.expert_source_dir = try a.dupe(u8, dir);
    config.cooler.for_test = true;
    const made_before = mlx.engine.pipelinesMade();
    load_clock.begin();
    var weights = try model_weights.loadWeightsForConfig(io, a, dir, &config, false);
    defer weights.deinit();
    const build_clock = load_clock.outer();
    var xfm = try Trunk.init(io, a, config, &weights);
    defer xfm.deinit();
    load_clock.buildDone(build_clock);
    try @import("arch.zig").warmup(&xfm);
    const wired_t0 = load_clock.now();
    _ = mlx.applyWiredPolicy();
    load_clock.wiredDone(wired_t0);
    const cache_t0 = load_clock.now();
    try xfm.expert_stream.?.warmCache();
    load_clock.cacheDone(cache_t0);
    load_clock.end();
    const p = load_clock.load;
    try testing.expect((p.catalog_ns > 0 or p.headers_ns > 0) and p.read_ns > 0 and p.read_bytes > 0);
    // The wired phase of a Cooler load asks MLX nothing (its limit is not MLX's to set under a hold): it may read zero.
    try testing.expect(p.build_ns > 0 and p.warm_ns > 0 and p.cache_ns > 0);
    try testing.expectEqual(mlx.engine.pipelinesMade().count - made_before.count, p.compiled);
    try testing.expect(p.otherNs() * 20 <= p.total_ns);
}

test "dsv41 engine: a Cooler load, its requests and its unload ask nothing of MLX, phase by phase, and dispatch the same work at a later load (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    try expectCoolerAsksNothing(std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest));
}

test "dsv41 engine: a Cooler load of the release's layout (FP8 trunk, MXFP4 experts), its requests and its unload ask nothing of MLX, phase by phase (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    var work: [9]u64 = undefined;
    for (try censusOf(dir, &work, true)) |got| try testing.expectEqual(Asked{ .calls = 0, .ops = 0 }, got);
}

test "dsv41 engine: a load with Sushi Cooler off, by the setting or the flag, runs no engine dispatch, and one with it on does (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    for ([_]@import("../arch/config.zig").CoolerAsk{ .none, .setting, .flag }) |ask| {
        errdefer std.debug.print("dsv41 engine: Cooler asked {t}\n", .{ask});
        var fx: EngineFixture = undefined;
        try fx.openAsking(dir, ask);
        defer fx.deinit();
        try testing.expectEqual(ask == .none, fx.model().onEngine());
        var buf: [48]u32 = undefined;
        const before = mlx.engine.stats().dispatches;
        var bytes = try shortPrefillBytes(a, &fx.xfm, fx.prompt(&buf), 16, 2, 2);
        bytes.deinit(a);
        try testing.expectEqual(ask == .none, mlx.engine.stats().dispatches > before);
    }
}

test "dsv41 serving: a model another model's load evicts writes its live restore points to the SSD tier first (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const io = testing.io;
    const registry_mod = @import("../model_registry.zig");
    const scheduler_mod = @import("../scheduler.zig");
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const reg = try registry_mod.ModelRegistry.init(a, io, null, 3, 0, null);
    defer reg.deinit();

    // The victim as a load leaves it: config, weights and trunk on the heap, an SSD-first tier.
    const victim = try reg.registerStub("victim", dir, 0);
    const config = try a.create(model_mod.ModelConfig);
    victim.config = config;
    config.* = try model_parse.parseConfig(io, a, dir);
    config.expert_streaming = true;
    config.stream_mtp_head = true;
    config.expert_cache_bytes = 64 << 20;
    config.expert_source_dir = try a.dupe(u8, dir);
    config.cooler.for_test = true;
    const weights = try a.create(model_weights.Weights);
    weights.* = try model_weights.loadWeightsForConfig(io, a, dir, config, false);
    victim.weights = weights;
    const t = try a.create(Trunk);
    t.* = try Trunk.init(io, a, config.*, weights);
    victim.handle = @import("../arch/handle.zig").handleOf(t);
    victim.prefix_cache = try coolerTierOf(config, base);
    const hc = &victim.prefix_cache.?;

    // A turn whose prompt ends off the tier's 128-token grid: only the live record holds that point.
    const m = dsv41_state.modelOf(t).?;
    var buf: [520]u32 = undefined;
    for (&buf, 0..) |*id, i| id.* = @intCast((i * 7 + 3) % 90);
    const point = buf.len;
    try t.resetCache();
    var ctx = t.defaultCtx();
    _ = mlx.mlx_array_free(try forwardIds(t, &ctx, &buf));
    ctx.cache.step = point;
    {
        var cp = try dsv41_prefix.capture(a, m, point);
        defer cp.deinit(a);
        try dsv41_prefix.liveOf(hc).keep(a, m, &cp, null);
    }
    try testing.expect(try dsv41_prefix.publishLiveDsv41(hc, m, &buf, false, .{}, ctx.cache.config));
    try testing.expect(dsv41_prefix.liveOf(hc).unflushed(&hc.disk.?));
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(victim, 0);
    reg.markEvictingLocked(victim);
    reg.mutex.unlock(io);

    // Another model's load evicts it; that load then fails at the arch gate, which leaves the eviction done.
    const other = try reg.registerStub("other", base, 0);
    reg.mutex.lockUncancelable(io);
    try testing.expect(reg.tryBeginLoadLocked(other));
    reg.mutex.unlock(io);
    var other_config: model_mod.ModelConfig = .{};
    var victims = [_]*registry_mod.LoadedModel{victim};
    var sch = scheduler_mod.Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.registry = reg;
    sch.io = io;
    sch.allocator = a;
    var req: scheduler_mod.LoadRequest = .{ .entry = other, .config = &other_config, .tok = undefined, .chat_config = undefined, .model_dir = base, .evict_entries = &victims };
    try testing.expect(!@import("../model_load.zig").runLoadRequest(&sch, &req));
    try testing.expectEqualStrings("ArchitectureUnsupported", req.outcome.errorName().?);
    try testing.expectEqual(registry_mod.LoadState.unloaded, victim.state);
    try testing.expect(victim.handle == null);
    try testing.expect(!mlx.errorPending());

    var tier = try @import("../kv_disk_cache.zig").DiskTier.init(a, io, base, "dsv41-census", 0, 128);
    defer tier.deinit();
    var found = false;
    for (tier.entries.items) |*e| found = found or std.mem.indexOfScalar(u32, e.ssm_positions, point) != null;
    try testing.expect(found);
}

test "dsv41 engine: a Cooler load holds the engine's scope from its load to its unload, its trunk's stream the engine's (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const dsv41_model = @import("dsv41_model.zig");
    try testing.expect(!mlx.engine.active and !mlx.engine.holding());
    {
        var fx: EngineFixture = undefined;
        try fx.open(dir);
        defer fx.deinit();
        const m = fx.model();
        try testing.expect(mlx.engine.active and mlx.engine.holding());
        try testing.expect(mlx.engine.isStream(fx.xfm.s) and mlx.engine.isStream(m.s));
        var logits = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(logits);
        try mlx.check(mlx.mlx_zeros(&logits, &[_]c_int{ 1, 2, @intCast(m.cfg.vocab) }, 3, .float32, fx.xfm.s));
        const sampling: SamplingParams = .{ .temperature = 0.8, .top_k = 40, .draw_root = 3 };

        // A forward's scope and a sampled draw give it back as they found it.
        const was = dsv41_model.ownBegin(m);
        const again = dsv41_model.ownBegin(m);
        dsv41_model.ownEnd(m, again);
        try testing.expect(mlx.engine.active);
        dsv41_model.ownEnd(m, was);
        try testing.expect(mlx.engine.active);
        _ = mlx.mlx_array_free(try dsv41_serving.sampledDraws(sampling, logits, 2, fx.xfm.s));
        try testing.expect(mlx.engine.active);

        // The idle tick keeps the engine's queue and asks nothing of MLX's.
        const calls = mlx.engine.mlxCalls();
        mlx.gpuTouch();
        try testing.expectEqual(calls, mlx.engine.mlxCalls());

        // A second load's unload leaves the first one's hold.
        {
            var other: EngineFixture = undefined;
            try other.open(dir);
            other.deinit();
        }
        try testing.expect(mlx.engine.active and mlx.engine.holding());
    }
    try testing.expect(!mlx.engine.active and !mlx.engine.holding());
}

test "dsv41 engine: a Cooler model beside a model on MLX, in phases: the wired limit, each side's own turn and bytes, the pool's room after the other's request, the idle flush, and either one's unload leaving the other serving (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const io = testing.io;
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const ram_cap = dsv41_borrow.pool_ram_cap;
    defer {
        dsv41_borrow.pool_ram_cap = ram_cap;
        mlx.engine.budget(std.math.maxInt(u64)) catch {};
    }
    const max_rec = mlx.maxRecommendedWorkingSet();
    if (max_rec == 0) return error.SkipZigTest;
    var orig: usize = 0;
    try mlx.check(mlx.mlx_set_wired_limit(&orig, 0));
    try mlx.check(mlx.mlx_set_wired_limit(&orig, orig));
    defer {
        const t = mlx.engine.turnTo(false);
        var unused: usize = 0;
        _ = mlx.mlx_set_wired_limit(&unused, orig);
        t.end();
    }
    // The policy as a model on MLX's load job applies it with no engine held.
    const alone = mlx.applyWiredPolicy() orelse return error.SkipZigTest;
    // The server's unload hook runs on a config that outlives the model: the Cooler's, which names its side.
    var kept = try model_parse.parseConfig(std.Io.Threaded.global_single_threaded.io(), a, dir);
    defer kept.deinit(a);
    kept.cooler.for_test = true;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var ids_own: [24]u32 = undefined;
    var ids_run: [48]u32 = undefined;
    var ids_tier: [600]u32 = undefined;

    // Phase load: the Cooler's load job holds the engine's scope; the policy it applies under that hold sets nothing now.
    var cooler: EngineFixture = undefined;
    var cooler_up = false;
    defer if (cooler_up) cooler.deinit();
    {
        const job = LoadJob.begin(true);
        defer job.end();
        try cooler.open(dir);
        cooler_up = true;
    }
    try testing.expectEqual(@as(?usize, null), mlx.applyWiredPolicy());
    const mapped: usize = @intCast(mlx.engine.mappedTotal());
    try testing.expect(mapped > 0);

    // Each side's own bytes are the reference: the Cooler's before the model on MLX loads, the other's beside it.
    var want_own = blk: {
        const turn = mlx.engine.turnTo(true);
        defer turn.end();
        break :blk try shortPrefillBytes(a, &cooler.xfm, cooler.prompt(&ids_own), 16, 8, 2);
    };
    defer want_own.deinit(a);
    // The Cooler's first request, as served: its end leaves free buffers in the pool the other model's hooks must leave alone.
    {
        const caps = ServedCaps.install();
        defer caps.restore();
        try runRequest(&cooler, &tok, cooler.prompt(&ids_run)[0..40], .{ .temperature = 0.0 }, .{}, 6, null, null);
        dsv41_borrow.endRequestMlx(&cooler.config);
    }
    dsv41_borrow.pool_ram_cap = 8 << 30;
    {
        var first = try shortPrefillBytes(a, &cooler.xfm, cooler.prompt(&ids_own), 16, 8, 2);
        first.deinit(a);
        dsv41_borrow.endRequestMlx(&cooler.config);
    }
    const free_before = mlx.engine.poolFree();
    try testing.expect(free_before > 0);

    // Phase turn and wired limit: a model on MLX loads, runs and ends its request inside its own turn, and that turn's
    // wired limit is the working set less the mappings the engine wraps.
    var on_mlx: EngineFixture = undefined;
    var mlx_up = false;
    defer {
        if (mlx_up) {
            const turn = mlx.engine.turnTo(false);
            defer turn.end();
            on_mlx.deinit();
        }
    }
    var want_mlx: std.ArrayList(u8) = .empty;
    defer want_mlx.deinit(a);
    {
        const job = LoadJob.begin(false);
        defer job.end();
        try testing.expect(!mlx.engine.active);
        try on_mlx.openMlx(dir);
        mlx_up = true;
        try testing.expect(!mlx.engine.active);
        try testing.expect(!mlx.engine.isStream(on_mlx.xfm.s));
        // Read by setting it: the call hands back the limit it replaces, which then goes back.
        var now: usize = 0;
        try mlx.check(mlx.mlx_set_wired_limit(&now, alone));
        var unused: usize = 0;
        try mlx.check(mlx.mlx_set_wired_limit(&unused, now));
        try testing.expectEqual(max_rec - mapped, now);
        // MLX's allocator answers for itself while its model works: a model's weights are in it.
        var held_by_mlx: usize = 0;
        try mlx.check(mlx.mlx_get_active_memory(&held_by_mlx));
        try testing.expect(held_by_mlx > 0);
        var ids: [24]u32 = undefined;
        want_mlx = try shortPrefillBytes(a, &on_mlx.xfm, on_mlx.prompt(&ids), 16, 8, 2);
        dsv41_borrow.endRequestMlx(&on_mlx.config);
    }
    // Back in the Cooler's turn: its scope holds, its pool is as it left it, and its forwards ask MLX nothing.
    try testing.expect(mlx.engine.active and mlx.engine.holding());
    try testing.expect(mlx.engine.poolFree() >= free_before);
    {
        const turn = mlx.engine.turnTo(true);
        defer turn.end();
        var census = try Census.begin();
        errdefer census.names.deinit(a);
        var got = try shortPrefillBytes(a, &cooler.xfm, cooler.prompt(&ids_own), 16, 8, 2);
        defer got.deinit(a);
        try testing.expectEqual(Asked{ .calls = 0, .ops = 0 }, try census.end("the Cooler's forwards after another model's turn"));
    }
    mlx.engine.budget(std.math.maxInt(u64)) catch {};
    dsv41_borrow.pool_ram_cap = ram_cap;

    // Phase own bytes: the configs the model on MLX launched are in the caches both share, and the Cooler's request drops some.
    {
        const turn = mlx.engine.turnTo(true);
        defer turn.end();
        var census = try Census.begin();
        errdefer census.names.deinit(a);
        var got = try shortPrefillBytes(a, &cooler.xfm, cooler.prompt(&ids_own), 16, 8, 2);
        defer got.deinit(a);
        try testing.expectEqualSlices(u8, want_own.items, got.items);
        try testing.expectEqual(Asked{ .calls = 0, .ops = 0 }, try census.end("the Cooler's request beside a model on MLX"));
    }

    // Phase pool room: after the other model's request and its end, a serial request and a DSpark one each have the
    // engine's room (any kind fails on a budget another model's request end lowered).
    {
        const caps = ServedCaps.install();
        defer caps.restore();
        const greedy: SamplingParams = .{ .temperature = 0.0 };
        const Variant = struct { sampling: SamplingParams, opts: Generator.InitOptions };
        const variants = [_]Variant{
            .{ .sampling = greedy, .opts = .{} },
            .{ .sampling = greedy, .opts = .{ .drafter_enabled = true } },
        };
        for (variants) |v| {
            {
                // The other model's request and its end, in its own turn as the scheduler runs them.
                const turn = mlx.engine.turnTo(false);
                defer turn.end();
                var ids: [24]u32 = undefined;
                var bytes = try shortPrefillBytes(a, &on_mlx.xfm, on_mlx.prompt(&ids), 16, 8, 2);
                bytes.deinit(a);
                dsv41_borrow.endRequestMlx(&on_mlx.config);
            }
            const turn = mlx.engine.turnTo(true);
            defer turn.end();
            try runRequest(&cooler, &tok, cooler.prompt(&ids_run)[0..40], v.sampling, v.opts, 6, null, null);
            dsv41_borrow.endRequestMlx(&cooler.config);
            try testing.expect(!mlx.errorPending());
        }
    }

    // Phase idle flush: the Cooler's live restore points reach the SSD tier at an idle flush, the model on MLX having
    // served in between or not.
    {
        const caps = ServedCaps.install();
        defer caps.restore();
        const m = cooler.model();
        const prompt = cooler.prompt(&ids_tier);
        const point = 512;
        for ([_]bool{ false, true }) |other_served| {
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();
            var path_buf: [512]u8 = undefined;
            const base = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
            var hc = try coolerTier(&cooler, base);
            defer hc.deinit();
            {
                // The Cooler's request: a prefill to the point, which it keeps live, then its end.
                const turn = mlx.engine.turnTo(true);
                defer turn.end();
                try cooler.xfm.resetCache();
                var ctx = cooler.xfm.defaultCtx();
                _ = dsv41_borrow.enterForward(point, point, &cooler.config, &cooler.config.dsv41.?, ServedCaps.ops);
                _ = mlx.mlx_array_free(try forwardIds(&cooler.xfm, &ctx, prompt[0..point]));
                ctx.cache.step = point;
                var cp = try dsv41_prefix.capture(a, m, point);
                defer cp.deinit(a);
                try dsv41_prefix.liveOf(&hc).keep(a, m, &cp, null);
                try testing.expect(try dsv41_prefix.publishLiveDsv41(&hc, m, prompt[0..point], false, .{}, ctx.cache.config));
                dsv41_borrow.endRequestMlx(&cooler.config);
            }
            if (other_served) {
                const turn = mlx.engine.turnTo(false);
                defer turn.end();
                var ids: [24]u32 = undefined;
                var bytes = try shortPrefillBytes(a, &on_mlx.xfm, on_mlx.prompt(&ids), 16, 8, 2);
                bytes.deinit(a);
                dsv41_borrow.endRequestMlx(&on_mlx.config);
            }
            const turn = mlx.engine.turnTo(true);
            defer turn.end();
            dsv41_prefix.flushLiveDsv41(&hc, m, "idle");
            hc.disk.?.drainWriter();
            try testing.expect(!mlx.errorPending());
            try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
            try testing.expect(!dsv41_prefix.liveOf(&hc).unflushed(&hc.disk.?));
            try runRequest(&cooler, &tok, prompt[0..40], .{ .temperature = 0.0 }, .{}, 4, null, null);
        }
    }

    // Phase the model on MLX's unload: inside its own turn, the Cooler's hold is as it was after, its pool keeps its
    // free buffers and its forwards ask MLX nothing.
    dsv41_borrow.pool_ram_cap = 8 << 30;
    const free_pre = mlx.engine.poolFree();
    {
        const turn = mlx.engine.turnTo(false);
        defer turn.end();
        dsv41_borrow.endRequestMlx(&on_mlx.config);
        dsv41_borrow.unloadModelMlx(&on_mlx.config);
        on_mlx.deinit();
        mlx_up = false;
    }
    try testing.expect(mlx.engine.active and mlx.engine.holding());
    try testing.expect(mlx.engine.poolFree() >= free_pre);
    {
        const turn = mlx.engine.turnTo(true);
        defer turn.end();
        var census = try Census.begin();
        errdefer census.names.deinit(a);
        var got = try shortPrefillBytes(a, &cooler.xfm, cooler.prompt(&ids_own), 16, 8, 2);
        defer got.deinit(a);
        try testing.expectEqual(Asked{ .calls = 0, .ops = 0 }, try census.end("the Cooler's forwards after the other model's unload"));
    }
    mlx.engine.budget(std.math.maxInt(u64)) catch {};
    dsv41_borrow.pool_ram_cap = ram_cap;

    // Phase the Cooler's unload: it leaves the model on MLX (a load of its own beside it, as the unload above ended the
    // first) serving its own bytes.
    {
        const job = LoadJob.begin(false);
        defer job.end();
        try on_mlx.openMlx(dir);
        mlx_up = true;
    }
    {
        const job = LoadJob.begin(true);
        defer job.end();
        cooler.deinit();
        cooler_up = false;
        dsv41_borrow.unloadModelMlx(&kept);
    }
    try testing.expect(!mlx.engine.holding() and !mlx.engine.active and !mlx.engine.mlx_at_rest.on.load(.acquire));
    {
        var ids: [24]u32 = undefined;
        var got = try shortPrefillBytes(a, &on_mlx.xfm, on_mlx.prompt(&ids), 16, 8, 2);
        defer got.deinit(a);
        try testing.expectEqualSlices(u8, want_mlx.items, got.items);
    }
    const job = LoadJob.begin(false);
    defer job.end();
    dsv41_borrow.unloadModelMlx(&on_mlx.config);
    on_mlx.deinit();
    mlx_up = false;
}

test "dsv41 engine: a Cooler load that fails beside a resident Cooler model leaves that model's scope and seal as they were (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    defer mlx.engine.budget(std.math.maxInt(u64)) catch {};
    var fx: EngineFixture = undefined;
    try fx.open(dir);
    defer fx.deinit();
    // A served load's warm ends sealed (`arch_cooler.warmEnded`); the fixture runs only DeepSeek's own warm.
    @import("../arch/handle.zig").warmEnded(&fx.xfm);
    dsv41_borrow.warm_budget_override = 0;
    var failed: EngineFixture = undefined;
    const got = failed.openWarmed(dir);
    dsv41_borrow.warm_budget_override = null;
    try expectError(error.PoolOverBudget, got);
    try testing.expect(mlx.engine.holding());
    try testing.expect(mlx.engine.sealed());
}

test "dsv41 engine: a NAX GEMM kernel that cannot be proven on the engine is the load's error, and the arm is not declined for the process" {
    try mlx.requireGpu();
    const exl3 = @import("sushi_exl3");
    if (!mlx.engine.matrixUnits() or !exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    defer mlx.engine.fault.disarm();
    // A window no pack of the tests names: its kernel is proven here for the first time.
    const dec = exl3.format.Decode.tabled(.mul1, .w11);
    mlx.engine.fault.arm(1);
    const refused = exl3.kernels.prepareGemmNax(dec, .pack, s);
    mlx.engine.fault.disarm();
    try expectError(error.MetalKernelCompileFailed, refused);
    try testing.expect(mlx.takeErrorIf("PoolOverBudget"));
    try testing.expect(exl3.kernels.gemmNaxOn());
    try exl3.kernels.prepareGemmNax(dec, .pack, s);
}

test "dsv41 engine: a restore point's copies take their own room in the pool, whatever cap the last forward left (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    var fx: EngineFixture = undefined;
    try fx.openWarmed(dir);
    defer fx.deinit();
    const m = fx.model();
    var buf: [48]u32 = undefined;
    const prompt = fx.prompt(&buf)[0..40];
    try fx.xfm.resetCache();
    var ctx = fx.xfm.defaultCtx();
    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, prompt));
    // A later test sees no limit.
    defer mlx.engine.budget(1 << 62) catch {};
    // A cap with nothing to spare beyond what the tensors in use hold.
    try mlx.engine.budget(0);
    const made = mlx.engine.pipelinesMade().count;
    var cp = try dsv41_prefix.capture(a, m, prompt.len);
    defer cp.deinit(a);
    // The load warmed the copies' pipelines.
    try testing.expectEqual(made, mlx.engine.pipelinesMade().count);
    // Every row the point holds is a tensor of the engine's (an absent slot is a placeholder).
    var held_rows: usize = 0;
    for (cp.layers) |l| for ([_]mlx.mlx_array{ l.conv_state, l.ssm_state }) |x| {
        if (!dsv41_store.present(x)) continue;
        held_rows += 1;
        try testing.expect(mlx.engine.isOurs(x));
    };
    try testing.expect(held_rows > 0);
    var said: [256]u8 = undefined;
    try testing.expectEqualStrings("", mlx.takeError(&said) orelse "");
}

test "dsv41 engine: a wide chunk whose experts stream through the union gives the resident load's state, logits and decode, though the fill is slow (DSV41_STQ_TINY)" {
    // Three experts a layer: the cache is below the union, so every chunk fills.
    const cache = 3 * 8 * (256 * 128 * 3 * 64 / 128);
    try wideChunkProof(std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest), &.{&.{ 64, 64, 33 }}, cache, 2 * std.time.ns_per_ms, null);
}

test "dsv41 engine: a pass that reads a slab its fill is still writing is refused by name, not run (DSV41_STQ_TINY)" {
    const cache = 3 * 8 * (256 * 128 * 3 * 64 / 128);
    try wideChunkProof(std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest), &.{&.{ 64, 64, 33 }}, cache, 1 * std.time.ns_per_ms, "ReadsFillingSlab");
}

test "dsv41 engine: an image warm and an image prompt whose routes read experts take the engine's order on a Cooler load (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    // A cache this small misses at every forward, so each route fills slabs before its kernels read them.
    const small = 3 * 8 * (256 * 128 * 3 * 64 / 128);
    var fx: EngineFixture = undefined;
    try fx.openSized(dir, null, small);
    defer fx.deinit();
    var image = try ImageStandIn.give(a, &fx);
    defer image.drop();
    // The load's image warm calls the model outside a request's scope, on the engine's stream all the same: its wide
    // routes take the engine's order, a group's kernels after that group has landed, never MLX's.
    try dsv41_warm.warmOwnImages(fx.model());
    var got = try imagePromptBytes(a, &fx, image.rows, &.{40}, 3);
    got.deinit(a);
    try testing.expectEqual(@as(u64, 0), dsv41_state.stqExpertsOf(&fx.xfm).?.mlx_order_routes);
    var said: [256]u8 = undefined;
    try testing.expectEqualStrings("", mlx.takeError(&said) orelse "");
}

test "dsv41 engine: the load's warm runs every engine forward, decode-width and wide, under a serve forward's budget, and one that does not fit fails the load by name (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = std.heap.smp_allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    var config = try model_parse.parseConfig(io, a, dir);
    config.expert_streaming = true;
    config.expert_cache_bytes = 3 * 8 * (256 * 128 * 3 * 64 / 128);
    config.expert_source_dir = try a.dupe(u8, dir);
    config.cooler.for_test = true;
    var weights = try model_weights.loadWeightsForConfig(io, a, dir, &config, false);
    defer weights.deinit();
    // The Cooler load holds the engine's scope until it is freed: the tests after this one need it gone.
    var xfm = try Trunk.init(io, a, config, &weights);
    defer xfm.deinit();
    const m = dsv41_state.modelOf(&xfm).?;
    const stq = dsv41_state.stqExpertsOf(&xfm);
    try testing.expect(m.onEngine());
    defer {
        dsv41_borrow.warm_budget = false;
        dsv41_borrow.warm_budget_override = null;
        // The budget is the engine's for the process: the tests after this one run with none.
        mlx.engine.budget(std.math.maxInt(u64)) catch {};
    }
    // The budget serve gives each forward covers the tiny model's forwards.
    try dsv41_serving.warmAllAt(&xfm, m, stq, .all, 256);
    // The wide warm installs a wide chunk's budget before its first work on the engine: the one a decode-width forward
    // left before it (a few KB here) covers no chunk.
    dsv41_borrow.warm_budget = true;
    try mlx.engine.budget(16 << 10);
    try dsv41_serving.warmWide(&xfm, m, stq, 256);
    // No budget fits: the decode-width forwards fail the load, wide chunks or not.
    dsv41_borrow.warm_budget_override = 0;
    try expectError(error.PoolOverBudget, dsv41_serving.warmAllAt(&xfm, m, stq, .all, 256));
    // And the wide chunks do when the decode-width forwards come from a manifest.
    dsv41_borrow.warm_budget = true;
    try expectError(error.MlxError, dsv41_serving.warmWide(&xfm, m, stq, 256));
    try testing.expect(mlx.takeErrorIf("PoolOverBudget"));
}

test "a DSpark round never verifies past the position serial decode closes the thought at" {
    // Serial decode fires when the thought holds `budget` tokens; a round emits t1 plus its accepted drafts.
    for ([_]u32{ 1, 2, 3, 9, 48 }) |budget| {
        for ([_]usize{ 1, 2, 3, 6 }) |width| {
            for ([_]u32{ 0, 1, 2, 5 }) |accept_every| {
                var tb = ThinkBound{ .budget = budget, .opener_id = null, .closer_id = 99, .forced = &.{99}, .in_think = true };
                var emitted: u32 = 0;
                while (!tb.due()) {
                    const rows = drafterRowsForRoom(width, tb.room());
                    try testing.expect(rows >= 1);
                    emitted += 1 + @min(@as(u32, @intCast(rows - 1)), accept_every);
                    tb.count = emitted;
                    try testing.expect(emitted <= budget);
                }
                try testing.expectEqual(budget, emitted);
            }
        }
    }
    try testing.expectEqual(@as(usize, 5), drafterRowsForRoom(5, null));
    try testing.expectEqual(@as(usize, 1), drafterRowsForRoom(5, 0));
    try testing.expectEqual(@as(usize, 2), drafterRowsForRoom(5, 2));
}

test "dspark eligibility: sampled, penalized and thinking-bound requests draft" {
    try testing.expect(drafterEligible(.{ .temperature = 0.0 }));
    try testing.expect(drafterEligible(.{ .temperature = 1.0, .top_p = 0.9, .top_k = 40 }));
    try testing.expect(drafterEligible(.{ .temperature = 1.0, .repeat_penalty = 1.1 }));
    try testing.expect(drafterEligible(.{ .temperature = 0.0, .presence_penalty = 0.5 }));
    var bound = ThinkBound{ .budget = 10, .opener_id = null, .closer_id = 1, .forced = &.{}, .in_think = true };
    try testing.expect(drafterEligible(.{ .temperature = 1.0, .think_bound = &bound }));
}

test "dsv41 DSpark: on the real pack each row of a wide verify is the bits of its own one-row round (SUSHI_DSV41_REAL_PACK)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("SUSHI_DSV41_REAL_PACK") orelse return error.SkipZigTest);
    const W: usize = if (std.c.getenv("SUSHI_DSV41_PROBE_WIDTH")) |v| try std.fmt.parseInt(usize, std.mem.span(v), 10) else 4;
    const verbose = std.c.getenv("SUSHI_DSV41_PROBE_VERBOSE") != null;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var config = try model_parse.parseConfig(io, a, dir);
    defer config.deinit(a);
    config.stream_mtp_head = true;
    config.has_vision = false;
    const budget: u64 = 40 << 30;
    const model_load_streaming = @import("../model_load/streaming.zig");
    const streaming_budget = @import("../billing/budget.zig");
    const plan = try model_load_streaming.planExpertStreamingWith(io, a, &config, dir, budget, false, 0);
    streaming_budget.applyStreamingPlan(&config, plan, budget);
    config.expert_source_dir = try a.dupe(u8, dir);
    var weights = try model_weights.loadWeightsForConfig(io, a, dir, &config, false);
    defer weights.deinit();
    var xfm = try Trunk.init(io, a, config, &weights);
    defer xfm.deinit();
    const m = dsv41_state.modelOf(&xfm).?;
    try testing.expect(m.dspark != null);
    var tok = try tokenizer_mod.loadTokenizer(io, a, dir);
    defer tok.deinit();
    var text_buf: []u8 = &.{};
    defer a.free(text_buf);
    const text: []const u8 = if (std.c.getenv("SUSHI_DSV41_PROBE_TEXT")) |path| blk: {
        text_buf = try std.Io.Dir.cwd().readFileAlloc(io, std.mem.span(path), a, .limited(1 << 20));
        break :blk text_buf;
    } else "Write a long, detailed story about a lighthouse keeper and the storms of one winter. The keeper climbed the iron stairs each night, counting the steps as the wind rose over the black water and the lamp turned.";
    const all = try tok.encode(a, text);
    defer a.free(all);
    var at_it = std.mem.tokenizeScalar(u8, if (std.c.getenv("SUSHI_DSV41_PROBE_AT")) |v| std.mem.span(v) else "17", ',');
    var bad: usize = 0;
    while (at_it.next()) |at_s| {
        const P = try std.fmt.parseInt(usize, at_s, 10);
        if (P >= all.len or W >= all.len - P) return error.ProbeTextTooShort;
        if (verbose) std.debug.print("== context {d}, width {d}\n", .{ P, W });
        bad += try WidthProbe.at(a, &xfm, all[0..P], all[P..], W, verbose);
    }
    try testing.expectEqual(@as(usize, 0), bad);
}

test "dsv41 prefetch: --ssd-prefetch 0 and the default create no prefetch machinery, any other value does on a streamed load at any budget (DSV41_STQ_TINY)" {
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const streamed: u64 = 3 << 19;
    try testing.expect(!try prefetchAt(dir, 108, .{ .pct = 0 }, streamed));
    try testing.expect(!try prefetchAt(dir, 108, null, streamed));
    try testing.expect(try prefetchAt(dir, 1, .{ .pct = 65 }, streamed));
    try testing.expect(try prefetchAt(dir, 1, .auto, streamed));
    try testing.expect(!try prefetchAt(dir, 108, .{ .pct = 65 }, 64 << 20));
    try testing.expect(!try prefetchAt(dir, 108, .auto, 64 << 20));
}

test "dsv41 engine: a restore point the MLX route wrote to the SSD tier restores on a Cooler load as its own cold state (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const io = testing.io;
    var buf: [600]u32 = undefined;
    const point = 512;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var mlx_state: std.ArrayList(u8) = .empty;
    defer mlx_state.deinit(a);
    {
        var fx: EngineFixture = undefined;
        try fx.openMlx(dir);
        defer fx.deinit();
        const prompt = fx.prompt(&buf);
        var hc = try coolerTier(&fx, base);
        defer hc.deinit();
        try fx.xfm.resetCache();
        // The host shell has no KV entries. MLX writes row markers into a request slot.
        var slot = try trunk_mod.KVCache.initWithConfig(a, fx.model().cfg.layers, fx.xfm.cache.config);
        defer slot.deinit();
        var ctx = fx.xfm.defaultCtx();
        ctx.cache = &slot;
        _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, prompt[0..point]));
        mlx_state = try stateBytes(a, fx.model(), point);
        ctx.cache.step = point;
        const cps = try a.alloc(trunk_mod.SSMCheckpoint, 1);
        cps[0] = (try dsv41_prefix.captureCheckpoint(a, &fx.xfm, &ctx, point, true)).?;
        dsv41_prefix.writeThroughDsv41(&hc, fx.model(), ctx.cache, prompt[0..point], false, .{}, cps, .chunk);
        try dsv41_prefix.markRows(ctx.cache, @import("dsv41_model.zig").stateStream(fx.model()));
        _ = try hc.commitWithState(ctx.cache, prompt[0..point], false, 0, cps, null, null);
        hc.flushPendingDisk(fx.xfm.s);
        hc.disk.?.drainWriter();
        try testing.expectEqual(@as(u64, 0), hc.disk.?.writeErrors());
    }
    var fx: EngineFixture = undefined;
    try fx.open(dir);
    defer fx.deinit();
    const prompt = fx.prompt(&buf);
    try fx.xfm.resetCache();
    var ctx = fx.xfm.defaultCtx();
    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, prompt[0..point]));
    var want = try stateBytes(a, fx.model(), point);
    defer want.deinit(a);
    var hc = try coolerTier(&fx, base);
    defer hc.deinit();
    try fx.xfm.resetCache();
    const cold = fx.xfm.defaultCtx();
    var moe: usize = 0;
    const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, cold.cache, &moe, fx.model(), fx.xfm.s, prompt, false, 0, null, &.{}, null, false);
    try testing.expectEqual(@as(usize, point), res.matched);
    var got = try stateBytes(a, fx.model(), point);
    defer got.deinit(a);
    // 1. Cross-route SSD roundtrip (MLX write -> Cooler restore) is bit-exact over every state array.
    try testing.expectEqualSlices(u8, mlx_state.items, got.items);
    // CED replays the last window on different HC reductions. FP8-rounded KV and downstream
    // DSpark rings can differ across cold forwards. The serialized bytes above must still match.
    try testing.expectEqual(want.items.len, got.items.len);
    var cp = try dsv41_prefix.capture(a, fx.model(), point);
    defer cp.deinit(a);
    const backbone_layers = fx.model().cfg.layers * 4;
    const decoder_start = 4 * (fx.model().ced_split orelse fx.model().cfg.layers);
    var off: usize = 0;
    for (cp.layers, 0..) |l, li| for ([_]mlx.mlx_array{ l.conv_state, l.ssm_state }, 0..) |x, field| {
        if (x.ctx == null) continue;
        const n = mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x);
        errdefer std.debug.print("cold checkpoint layer {d} field {d} offset {d}\n", .{ li, field, off });
        const decoder_win = li >= decoder_start and li < backbone_layers and li % 4 == 0 and field == 0;
        if ((decoder_win or li >= backbone_layers) and mlx.mlx_array_dtype(x) == .bfloat16) {
            const count = n / 2;
            var max_abs: f32 = 0;
            var dot: f64 = 0;
            var nw: f64 = 0;
            var ng: f64 = 0;
            for (0..count) |j| {
                const wb: u32 = @as(u32, std.mem.readInt(u16, want.items[off + j * 2 ..][0..2], .little)) << 16;
                const gb: u32 = @as(u32, std.mem.readInt(u16, got.items[off + j * 2 ..][0..2], .little)) << 16;
                const wf: f32 = @bitCast(wb);
                const gf: f32 = @bitCast(gb);
                max_abs = @max(max_abs, @abs(wf - gf));
                dot += @as(f64, wf) * @as(f64, gf);
                nw += @as(f64, wf) * @as(f64, wf);
                ng += @as(f64, gf) * @as(f64, gf);
            }
            const cos = dot / @sqrt(nw * ng);
            errdefer std.debug.print("ring max abs {d} cosine {d}\n", .{ max_abs, cos });
            try testing.expect(max_abs <= 0.125 and cos >= 0.9999);
        } else {
            try testing.expectEqualSlices(u8, want.items[off .. off + n], got.items[off .. off + n]);
        }
        off += n;
    };
    try testing.expectEqual(want.items.len, off);
}

test "dsv41 engine: a Cooler load of the release's layout builds the DSpark expert banks in owned memory, out of the forward pool (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    // The release's banks are gigabytes; the fixture's are under the import floor, which the test lowers.
    const min = model_mod.import_min_bytes;
    model_mod.import_min_bytes = 1;
    defer model_mod.import_min_bytes = min;
    var fx: EngineFixture = undefined;
    try fx.open(dir);
    defer fx.deinit();
    const m = fx.model();
    try testing.expect(m.onEngine());
    for (m.dspark.?.banks) |set| inline for (.{ set.gate, set.up, set.down }) |bank| {
        inline for (.{ bank.w, bank.s }) |arr| {
            try testing.expect(mlx.engine.isOurs(arr));
            try testing.expect(mlx.engine.isMapped(arr));
        }
    };
}

test "dsv41 engine: the trunk bill is what the release layout's load holds, on Sushi Cooler and on MLX (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;
    for ([_]?@import("../arch/config.zig").CoolerAsk{ null, .flag }) |ask| {
        const owned0 = model_mod.owned_bytes.load(.monotonic);
        var fx: EngineFixture = undefined;
        try fx.prepare(dir, ask, 64 << 20);
        fx.config.stream_mtp_head = false;
        try fx.load(dir);
        defer fx.deinit();
        const m = fx.model();
        try testing.expect(m.dspark == null);
        try testing.expectEqual(ask == null, m.onEngine());
        // Mapped weights are their regions; every other array its bytes, once per buffer.
        var seen: std.AutoHashMapUnmanaged(usize, u64) = .empty;
        defer seen.deinit(a);
        for (m.owned.items) |arr| {
            if (arr.ctx == null) continue;
            try mlx.check(mlx.mlx_array_eval(arr));
            const p: [*]const u8 = if (mlx.engine.isOurs(arr)) mlx.engine.storePointer(arr) else mlx.mlx_array_data_uint8(arr) orelse continue;
            if (model_weights.ownsPointer(p)) continue;
            if (arr.ctx == m.rope_plain.freqs.ctx or arr.ctx == m.rope_yarn.freqs.ctx) continue;
            const gop = try seen.getOrPut(a, @intFromPtr(p));
            const n = mlx.mlx_array_size(arr) * mlx.mlx_array_itemsize(arr);
            if (!gop.found_existing or gop.value_ptr.* < n) gop.value_ptr.* = n;
        }
        var held: u64 = model_mod.owned_bytes.load(.monotonic) - owned0;
        var it = seen.valueIterator();
        while (it.next()) |v| held += v.*;
        try testing.expectEqual(try @import("dsv41_source.zig").residentBytes(io, a, dir, m.onEngine()), held);
    }
}

test "dsv41 engine: two Cooler loads in one process each find their own engine budget at their turn: one with no cap yet starts its first request under no cap the other installed and says the other's tokens, and each finds its own cap whatever the other installed (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const arch_handle = @import("../arch/handle.zig");
    var first: EngineFixture = undefined;
    try first.open(dir);
    defer first.deinit();
    var second: EngineFixture = undefined;
    try second.open(dir);
    defer second.deinit();
    defer mlx.engine.budget(std.math.maxInt(u64)) catch {};
    {
        // As serve sets it: each forward and each request end installs the model's cap.
        dsv41_borrow.pool_ram_cap = 1 << 40;
        defer dsv41_borrow.pool_ram_cap = 0;
        var buf: [48]u32 = undefined;
        const want = blk: {
            const turn = arch_handle.turnFor(arch_handle.handleOf(&first.xfm), &first.config);
            defer turn.end();
            const out = try greedyRun(&first, first.prompt(&buf), 8);
            dsv41_borrow.endRequestMlx(&first.config);
            break :blk out;
        };
        const firsts = mlx.engine.poolLimit();
        const turn = arch_handle.turnFor(arch_handle.handleOf(&second.xfm), &second.config);
        defer turn.end();
        try testing.expect(firsts != null);
        try testing.expect(mlx.engine.poolLimit() != firsts);
        const got = try greedyRun(&second, second.prompt(&buf), 8);
        dsv41_borrow.endRequestMlx(&second.config);
        try testing.expectEqualSlices(u32, &want, &got);
    }
    const loads = [_]*EngineFixture{ &first, &second };
    const caps = [_]u64{ 7 << 20, 2 << 20 };
    for (loads, caps) |fx, cap| {
        const turn = arch_handle.turnFor(arch_handle.handleOf(&fx.xfm), &fx.config);
        defer turn.end();
        try mlx.engine.budget(cap);
    }
    for ([_]usize{ 0, 1, 0 }) |i| {
        const st = mlx.engine.stats();
        const turn = arch_handle.turnFor(arch_handle.handleOf(&loads[i].xfm), &loads[i].config);
        defer turn.end();
        try testing.expectEqual(st.pool_bytes - st.pool_free + caps[i], mlx.engine.poolLimit().?);
    }
}

test "dsv41 engine: a fully resident load the user put on MLX keeps one request at a time, by name (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const sched = @import("../arch/sched.zig");
    const dsv41_sched = @import("dsv41_sched.zig");
    var fx: EngineFixture = undefined;
    try fx.prepare(dir, .flag, 64 << 20);
    fx.config.expert_resident = true;
    const rows = dsv41_sched.coolerRows(&fx.config);
    try testing.expectEqual(@as(usize, 1), rows.rows);
    try testing.expect(std.mem.indexOf(u8, rows.why.?, "MLX") != null);
    try testing.expect(!sched.batches(&fx.config));
    try testing.expectEqual(@as(u64, 0), @import("../billing/legacy_mlx.zig").admissionCommitBytes(&fx.config, 64, 8, 16, 2048, .{}));
    try fx.load(dir);
    defer fx.deinit();
    try testing.expect(!fx.model().serves_rows);
    try testing.expect(fx.xfm.ownsModuleDecodeState());
}

test "dsv41 serving: a load hands the wide arms it serves to the config the caller bills from, where its probe differs from the parse's guess (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const kernels = @import("dsv41_kernels.zig");
    // The parse guesses the expand arm from the GPU class; the load serves what its probe says, here the other arm.
    const probed = !@import("sushi_exl3").kernels.gemmNaxOn();
    kernels.hc_expand_probe_override = probed;
    defer kernels.hc_expand_probe_override = null;
    var fx: EngineFixture = undefined;
    try fx.open(dir);
    defer fx.deinit();
    const served = fx.model().cfg.wide_arms.?;
    errdefer std.debug.print("served {any}, trunk's config {any}, caller's config {any}\n", .{ served, fx.xfm.config.dsv41.?.wide_arms, fx.config.dsv41.?.wide_arms });
    try testing.expectEqual(dsv41_config.WideArms.of(true, probed), served);
    try testing.expectEqual(served, fx.xfm.config.dsv41.?.wide_arms.?);
    try testing.expectEqual(served, fx.config.dsv41.?.wide_arms.?);
}

test "dsv41 engine: a streamed expert cache with working-set headroom unlocks joined decode with bit-for-bit solo parity while a tight cache refuses rows (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const dsv41_model = @import("dsv41_model.zig");
    const dsv41_sched = @import("dsv41_sched.zig");

    // A streamed cache (6..7/8 slots/layer on DSV41_STQ_TINY, not resident): tight slots refuse rows,
    // caches with multi-row headroom (`streamedRowsCap > 1`) join rows and reproduce solo decode bit-for-bit across live SSD fills.
    const streamed = 3 * 10 * (256 * 128 * 3 * 64 / 128);
    var fx: EngineFixture = undefined;
    try fx.prepare(dir, null, streamed);
    fx.config.expert_resident = false;
    try fx.load(dir);
    defer fx.deinit();
    const m = fx.model();
    const eng = fx.xfm.expert_stream.?;
    const slots = eng.plan.slots_per_layer;
    errdefer std.debug.print("streamed test: resident={} slots={d}/{d} top_k={d} fills={d}\n", .{ eng.plan.resident, slots, m.cfg.experts, m.cfg.top_k, eng.fill_experts_total });
    try testing.expect(!eng.plan.resident);
    try testing.expect(slots >= 2 * m.cfg.top_k and slots < m.cfg.experts);
    // Tight cache (below multi-row working-set headroom) is refused by name; rows past the cache-aware cap are refused too.
    try expectError(error.Dsv41ResidencyMismatch, dsv41_serving.applyRowsWithSlots(m, 2, false, 2 * m.cfg.top_k - 1));
    try testing.expect(!m.serves_rows);
    fx.xfm.config.expert_cache_slots = @intCast(slots);
    const rows = dsv41_sched.coolerRows(&fx.xfm.config);
    try testing.expect(rows.rows >= 2);
    try expectError(error.Dsv41ResidencyMismatch, dsv41_serving.applyRowsWithSlots(m, rows.rows + 1, eng.plan.resident, slots));
    try dsv41_serving.applyRowsWithSlots(m, rows.rows, eng.plan.resident, slots);
    defer {
        m.serves_rows = false;
        m.joined_rows_cap = 0;
    }
    try testing.expect(m.serves_rows);
    try testing.expectEqual(rows.rows, m.servedJoinedRows());
    try testing.expect(!fx.xfm.ownsModuleDecodeState());

    var buf: [48]u32 = undefined;
    const base = fx.prompt(&buf);
    var solo: [2]dsv41_model.Request = @splat(.{});
    defer for (&solo) |*r| r.deinit();
    var joined: [2]dsv41_model.Request = @splat(.{});
    defer for (&joined) |*r| r.deinit();
    var next: [2]u32 = undefined;
    for (0..2) |i| {
        const len: usize = 9 + i * 5;
        var pr: [16]u32 = undefined;
        for (pr[0..len], 0..) |*t, j| t.* = base[(j * (i + 3) + i) % base.len];
        const l0 = try forwardOn(&fx, &solo[i], pr[0..len]);
        defer _ = mlx.mlx_array_free(l0);
        const l1 = try forwardOn(&fx, &joined[i], pr[0..len]);
        defer _ = mlx.mlx_array_free(l1);
        next[i] = try argmaxHost(&fx.xfm, l0);
    }

    // 3 plain joined decode steps over the streamed cache: exact byte parity vs solo.
    for (0..3) |_| {
        const ids0 = [_]u32{next[0]};
        const ids1 = [_]u32{next[1]};
        const out = try dsv41_serving.forwardRows(&fx.xfm, &.{
            .{ .request = &joined[0], .ids = &ids0 },
            .{ .request = &joined[1], .ids = &ids1 },
        });
        defer _ = mlx.mlx_array_free(out);
        var got_all: std.ArrayList(u8) = .empty;
        defer got_all.deinit(a);
        try logitBytes(a, &got_all, out);
        const row_bytes = got_all.items.len / 2;
        for (0..2) |i| {
            const solo_row = try forwardOn(&fx, &solo[i], &.{next[i]});
            defer _ = mlx.mlx_array_free(solo_row);
            var want_b: std.ArrayList(u8) = .empty;
            defer want_b.deinit(a);
            try logitBytes(a, &want_b, solo_row);
            try testing.expectEqualSlices(u8, want_b.items, got_all.items[i * row_bytes ..][0..row_bytes]);
            next[i] = try argmaxHost(&fx.xfm, solo_row);
        }
    }
    try testing.expect(eng.fill_experts_total > 0);
}

test "dsv41 engine: STQ load without drafter, joined rows, NAX GEMM, sampled DSpark, image splice, and streamed wide chunks compile nothing after warm (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dsv41_model = @import("dsv41_model.zig");
    const kernels = @import("dsv41_kernels.zig");
    const kn = @import("../tensor/kernel.zig");
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    // 1. No drafter runs BEFORE any DSpark pipeline enters the process cache.
    {
        var fx: EngineFixture = undefined;
        try fx.prepare(dir, null, 64 << 20);
        fx.config.test_skip_warm = false;
        fx.config.stream_mtp_head = false;
        try fx.load(dir);
        defer fx.deinit();
        const m = fx.model();
        try testing.expect(m.onEngine() and m.dspark == null);
        try dsv41_warm.warmKernels(m);
        mlx.engine.seal(true);
        defer mlx.engine.seal(false);
        var buf: [48]u32 = undefined;
        const prompt = fx.prompt(&buf);
        const late = mlx.engine.latePipelines();
        const keys = mlx.kernel_keys.trackForTest();
        for (1..17) |k| {
            try fx.xfm.resetCache();
            var ctx = fx.xfm.defaultCtx();
            _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, prompt[0..30]));
            const lg = try forwardIds(&fx.xfm, &ctx, prompt[30..][0..k]);
            defer _ = mlx.mlx_array_free(lg);
            try mlx.check(mlx.mlx_array_eval(lg));
        }
        for ([_]usize{ 0, 1 }) |lead| for ([_]usize{ 1, 2, 3, 8, 9, 16 }) |k| {
            try fx.xfm.resetCache();
            var ctx = fx.xfm.defaultCtx();
            if (lead > 0) _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, prompt[0..lead]));
            const lg = try forwardIds(&fx.xfm, &ctx, prompt[lead..][0..k]);
            defer _ = mlx.mlx_array_free(lg);
            try mlx.check(mlx.mlx_array_eval(lg));
        };
        for ([_]usize{ 2, 3, 8 }) |lead| for ([_]usize{ 1, 2, 8, 16 }) |k| {
            try fx.xfm.resetCache();
            var ctx = fx.xfm.defaultCtx();
            _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, prompt[0..lead]));
            const lg = try forwardIds(&fx.xfm, &ctx, prompt[lead..][0..k]);
            defer _ = mlx.mlx_array_free(lg);
            try mlx.check(mlx.mlx_array_eval(lg));
        };
        try testing.expectEqual(late, mlx.engine.latePipelines());
        try testing.expectEqual(keys, mlx.kernel_keys.count());
    }

    // 2. Joined rows, first with DSpark off then on (`warmKernels` runs once per mode with `serves_rows`).
    for ([_]bool{ false, true }) |dspark| {
        var fx: EngineFixture = undefined;
        try fx.prepare(dir, null, 64 << 20);
        fx.config.stream_mtp_head = dspark;
        fx.config.overrides.mtp = dspark;
        fx.config.expert_resident = true;
        try fx.load(dir);
        defer fx.deinit();
        const m = fx.model();
        try testing.expectEqual(dspark, m.dspark != null);
        m.serves_rows = true;
        defer m.serves_rows = false;
        var buf: [8]u32 = undefined;
        const base = fx.prompt(&buf);
        const most = @min(m.maxJoinedRows(), dsv41_store.max_joined_slots);
        m.joined_rows_cap = @intCast(most);
        defer m.joined_rows_cap = 0;
        var prompts: [dsv41_store.max_joined_slots][]const u32 = undefined;
        for (prompts[0..most], 0..) |*p, i| p.* = base[0 .. 3 + i % 5];
        mlx.engine.seal(false);
        {
            const own = dsv41_model.lendOwn(m);
            defer own.end();
            try dsv41_warm.warmKernels(m);
        }
        for (0..5) |i| {
            const solo = try @import("dsv41_contract.zig").greedyRows(a, &fx.xfm, prompts[i .. i + 1], 1);
            for (solo) |*o| o.deinit(a);
            a.free(solo);
        }
        var reqs: [dsv41_store.max_joined_slots]dsv41_model.Request = @splat(.{});
        defer for (reqs[0..most]) |*r| r.deinit();
        var next_ids: [dsv41_store.max_joined_slots]u32 = undefined;
        for (0..most) |i| {
            const lg = try forwardOn(&fx, &reqs[i], prompts[i]);
            defer _ = mlx.mlx_array_free(lg);
            next_ids[i] = try argmaxHost(&fx.xfm, lg);
        }
        mlx.engine.seal(true);
        defer mlx.engine.seal(false);
        const late = mlx.engine.latePipelines();
        mlx.engine.late_names.clear();
        const full_out = try @import("dsv41_contract.zig").greedyRows(a, &fx.xfm, prompts[0..most], 2);
        for (full_out) |*o| o.deinit(a);
        a.free(full_out);
        var segs: [dsv41_store.max_joined_slots]dsv41_forward.Seg = undefined;
        for (2..most + 1) |k| {
            for (0..k) |i| segs[i] = .{ .request = &reqs[i], .ids = @as(*const [1]u32, &next_ids[i]) };
            const rows = try dsv41_serving.forwardRows(&fx.xfm, segs[0..k]);
            defer _ = mlx.mlx_array_free(rows);
            try mlx.check(mlx.mlx_array_eval(rows));
        }
        if (mlx.engine.latePipelines() != late) std.debug.print("dsv41 engine: DSpark {}: {d} pipelines compiled after the warm at joined rows of 2..{d}:\n{f}\n", .{ dspark, mlx.engine.latePipelines() - late, most, mlx.engine.late_names.snapshot() });
        try testing.expectEqual(late, mlx.engine.latePipelines());
    }

    // 3. Single warmed STQ fixture: NAX GEMM, sampled DSpark, image splice, and wide window DSpark fills.
    {
        var fx: EngineFixture = undefined;
        try fx.prepare(dir, null, 64 << 20);
        fx.config.test_skip_warm = false;
        try fx.load(dir);
        defer fx.deinit();
        defer mlx.engine.budget(std.math.maxInt(u64)) catch {};
        fx.xfm.config.static_prefill_chunk = 64;
        try @import("arch.zig").warmup(&fx.xfm);
        fx.xfm.config.static_prefill_chunk = 0;
        const xfm = &fx.xfm;
        const m = fx.model();
        try testing.expect(!@import("sushi_exl3").kernels.gemm_nax_failed);
        try testing.expect(m.onEngine() and m.dspark != null);
        var phase: []const u8 = "the load";
        errdefer std.debug.print("failed at: {s}\n", .{phase});
        var buf: [48]u32 = undefined;
        const prompt = fx.prompt(&buf);
        var late = mlx.engine.latePipelines();

        phase = "a forward of every width from 1 to 16 and a DSpark round";
        const keys = mlx.kernel_keys.trackForTest();
        for (1..17) |k| {
            try xfm.resetCache();
            var ctx = xfm.defaultCtx();
            _ = mlx.mlx_array_free(try forwardIds(xfm, &ctx, prompt[0..30]));
            const lg = try forwardIds(xfm, &ctx, prompt[30..][0..k]);
            defer _ = mlx.mlx_array_free(lg);
            try mlx.check(mlx.mlx_array_eval(lg));
            const tok = try argmaxHost(xfm, lg);
            var d = try draftOnDefault(xfm, tok);
            defer d.deinit();
            const rows = 1 + k % dsv41_max_verify_rows;
            const logits = try dsv41_serving.dsv41VerifyImpl(xfm, &ctx, d.ids[0..@min(rows, d.ids.len)]);
            defer _ = mlx.mlx_array_free(logits);
            try mlx.check(mlx.mlx_array_eval(logits));
            try dsv41_serving.dsv41FinishImpl(xfm, &ctx, 0);
        }
        try testing.expectEqual(late, mlx.engine.latePipelines());
        try testing.expectEqual(keys, mlx.kernel_keys.count());

        phase = "a round whose rows take two attention split counts";
        {
            m.attn_apart = true;
            defer m.attn_apart = false;
            for (2..dsv41_max_verify_rows + 1) |w| {
                try xfm.resetCache();
                var ctx = xfm.defaultCtx();
                const lg = try forwardIds(xfm, &ctx, prompt[0..30]);
                defer _ = mlx.mlx_array_free(lg);
                try mlx.check(mlx.mlx_array_eval(lg));
                const tail = try forwardIds(xfm, &ctx, prompt[30..][0..w]);
                defer _ = mlx.mlx_array_free(tail);
                try mlx.check(mlx.mlx_array_eval(tail));
                var d = try draftOnDefault(xfm, try argmaxHost(xfm, tail));
                defer d.deinit();
                var round: [dsv41_max_verify_rows]u32 = undefined;
                for (round[0..w], 0..) |*id, i| id.* = d.ids[@min(i, d.ids.len - 1)];
                const logits = try dsv41_serving.dsv41VerifyImpl(xfm, &ctx, round[0..w]);
                defer _ = mlx.mlx_array_free(logits);
                try mlx.check(mlx.mlx_array_eval(logits));
                try dsv41_serving.dsv41FinishImpl(xfm, &ctx, 0);
                errdefer std.debug.print("at {d} rows\n", .{w});
                try testing.expectEqual(late, mlx.engine.latePipelines());
            }
        }

        phase = "a restore point captured at any position";
        {
            try xfm.resetCache();
            var ctx = xfm.defaultCtx();
            for (1..prompt.len + 1) |n| {
                _ = mlx.mlx_array_free(try forwardIds(xfm, &ctx, prompt[n - 1 .. n]));
                var cp = try dsv41_prefix.capture(a, m, n);
                cp.deinit(a);
                errdefer std.debug.print("at {d} tokens\n", .{n});
                try testing.expectEqual(late, mlx.engine.latePipelines());
            }
            for ([_]usize{ 30, 31 }) |n| {
                try xfm.resetCache();
                var pctx = xfm.defaultCtx();
                _ = mlx.mlx_array_free(try forwardIds(xfm, &pctx, prompt[0..n]));
                var cp = try dsv41_prefix.capture(a, m, n);
                cp.deinit(a);
                try testing.expectEqual(late, mlx.engine.latePipelines());
            }
        }

        phase = "the kernel instance keys of a decode forward, a draft and a verify round run a second time";
        {
            try xfm.resetCache();
            var ctx = xfm.defaultCtx();
            var lg = try forwardIds(xfm, &ctx, fx.ids[0..30]);
            var tok = try argmaxHost(xfm, lg);
            _ = mlx.mlx_array_free(lg);
            var steady: [3]u64 = undefined;
            for (0..2) |_| {
                const before = kn.key_builds;
                lg = try forwardIds(xfm, &ctx, &.{tok});
                tok = try argmaxHost(xfm, lg);
                _ = mlx.mlx_array_free(lg);
                steady[0] = kn.key_builds - before;
                const draft_before = kn.key_builds;
                var d = try draftOnDefault(xfm, tok);
                defer d.deinit();
                steady[1] = kn.key_builds - draft_before;
                const verify_before = kn.key_builds;
                const logits = try dsv41_serving.dsv41VerifyImpl(xfm, &ctx, d.ids[0..4]);
                defer _ = mlx.mlx_array_free(logits);
                try mlx.check(mlx.mlx_array_eval(logits));
                steady[2] = kn.key_builds - verify_before;
                try dsv41_serving.dsv41FinishImpl(xfm, &ctx, 1);
                tok = d.ids[1];
            }
            try testing.expectEqual([3]u64{ 0, 0, 0 }, steady);
        }

        mlx.engine.seal(true);
        defer mlx.engine.seal(false);
        late = mlx.engine.latePipelines();

        phase = "a step or round of any width";
        {
            try xfm.resetCache();
            var ctx = xfm.defaultCtx();
            const first = try forwardIds(xfm, &ctx, fx.ids[0..30]);
            var tok = try argmaxHost(xfm, first);
            _ = mlx.mlx_array_free(first);
            var round: [dsv41_max_verify_rows]u32 = undefined;
            for (0..@as(usize, dsv41_max_verify_rows)) |r| {
                const one = try forwardIds(xfm, &ctx, &.{tok});
                tok = try argmaxHost(xfm, one);
                _ = mlx.mlx_array_free(one);
                var d = try draftOnDefault(xfm, tok);
                defer d.deinit();
                const rows = 1 + r % dsv41_max_verify_rows;
                for (round[0..rows], 0..) |*id, i| id.* = d.ids[@min(i, d.ids.len - 1)];
                const logits = try dsv41_serving.dsv41VerifyImpl(xfm, &ctx, round[0..rows]);
                defer _ = mlx.mlx_array_free(logits);
                try mlx.check(mlx.mlx_array_eval(logits));
                try dsv41_serving.dsv41FinishImpl(xfm, &ctx, r % rows);
                tok = round[r % rows];
            }
            try testing.expectEqual(late, mlx.engine.latePipelines());
        }

        phase = "the split top-k a one-row step takes over 131072 keys";
        {
            const stream = dsv41_model.ownBegin(m);
            defer dsv41_model.ownEnd(m, stream);
            var sc = m.scope();
            defer sc.deinit();
            const k: usize = m.cfg.index_topk;
            const picks = try kernels.topkIndicesSplit(&sc, try sc.zeros(&.{ 1, @intCast(kernels.topk_splits * k) }, .float32), k, kernels.topk_splits);
            try mlx.check(mlx.mlx_array_eval(picks));
            try testing.expectEqual(late, mlx.engine.latePipelines());
        }

        phase = "a sampled DSpark request under filters or mask";
        {
            var tok = Tokenizer.initEmpty(a);
            defer tok.deinit();
            const flags = try a.alloc(bool, m.cfg.vocab);
            defer a.free(flags);
            for (flags, 0..) |*f, id| f.* = id % 7 == 0;
            const mask = mlx.mlx_array_new_data(flags.ptr, &[_]c_int{@intCast(m.cfg.vocab)}, 1, .bool_);
            defer _ = mlx.mlx_array_free(mask);
            for ([_]?u64{ 7, null }) |seed| for ([_]bool{ false, true }) |masked| for ([_][2]f32{ .{ 0, 1 }, .{ 40, 1 }, .{ 0, 0.95 }, .{ 40, 0.95 } }) |filter| {
                const sampled = SamplingParams{ .temperature = 0.8, .top_k = @intFromFloat(filter[0]), .top_p = filter[1], .seed = seed };
                try xfm.resetCache();
                var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, fx.ids[0..12], 12, sampled, &.{}, .{ .drafter_enabled = true });
                defer gen.deinit(a);
                if (masked) gen.sampling.suppress_mask = mask;
                gen.drafter_diag = .sweep;
                while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| a.free(r.tokens);
                try testing.expectEqual(late, mlx.engine.latePipelines());
            };
            const serial = [_]struct { sampling: SamplingParams, masked: bool = false }{
                .{ .sampling = .{ .temperature = 0.0 } },
                .{ .sampling = .{ .temperature = 0.0 }, .masked = true },
                .{ .sampling = .{ .temperature = 0.8, .top_k = 40, .top_p = 0.95, .seed = 7 }, .masked = true },
                .{ .sampling = .{ .temperature = 0.8, .top_k = 40, .seed = 7 } },
                .{ .sampling = .{ .temperature = 0.8, .top_p = 0.9 } },
                .{ .sampling = .{ .temperature = 0.8, .repeat_penalty = 1.2, .seed = 7 } },
                .{ .sampling = .{ .temperature = 0.0, .presence_penalty = 0.5, .frequency_penalty = 0.3 } },
                .{ .sampling = .{ .temperature = 0.8, .top_k = 40, .top_p = 0.95, .seed = 7, .repeat_penalty = 1.2, .presence_penalty = 0.5 } },
            };
            for (serial) |c| for ([_]bool{ true, false }) |skip_lazy| {
                try xfm.resetCache();
                var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, fx.ids[0..12], 4, c.sampling, &.{}, .{ .skip_lazy_preforward = skip_lazy });
                defer gen.deinit(a);
                if (c.masked) gen.sampling.suppress_mask = mask;
                while (try gen.next(a)) |_| {}
                try testing.expectEqual(late, mlx.engine.latePipelines());
            };
            for ([_]SamplingParams{
                .{ .temperature = 0.8, .repeat_penalty = 1.2, .seed = 7 },
                .{ .temperature = 0.0, .presence_penalty = 0.5, .frequency_penalty = 0.3 },
            }) |c| {
                try xfm.resetCache();
                var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, fx.ids[0..12], 12, c, &.{}, .{ .drafter_enabled = true });
                defer gen.deinit(a);
                gen.drafter_diag = .sweep;
                while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| a.free(r.tokens);
                try testing.expectEqual(late, mlx.engine.latePipelines());
            }
        }

        phase = "an image splice forward at prefill and decode widths";
        {
            mlx.engine.seal(false);
            defer mlx.engine.seal(false);
            var image = try ImageStandIn.give(a, &fx);
            defer image.drop();
            try @import("dsv41_warm.zig").warmOwnImages(m);
            for ([_][]const usize{ &.{40}, &.{ 8, 16, 40 }, &.{ 4, 12, 13, 20, 40 } }) |cuts| {
                const ops = mlx.engine.mlx_ops;
                const made = mlx.engine.pipelinesMade().count;
                var got = try imagePromptBytes(a, &fx, image.rows, cuts, 3);
                got.deinit(a);
                try testing.expectEqual(ops, mlx.engine.mlx_ops);
                try testing.expectEqual(made, mlx.engine.pipelinesMade().count);
            }
        }

        // Last on this fixture: it widens `m.cfg.window` to 80.
        phase = "a draft at any fill of the stages' windows";
        {
            m.cfg.window = 80;
            try dsv41_warm.warmKernels(m);
            mlx.engine.seal(true);
            late = mlx.engine.latePipelines();
            try xfm.resetCache();
            var ctx = xfm.defaultCtx();
            for (0..m.cfg.window + 2) |i| {
                const one = try forwardIds(xfm, &ctx, &.{fx.ids[i % fx.ids.len]});
                _ = mlx.mlx_array_free(one);
                var d = try draftOnDefault(xfm, fx.ids[i % fx.ids.len]);
                d.deinit();
            }
            try testing.expectEqual(late, mlx.engine.latePipelines());
        }
    }

    // 4. Streamed union cache at wide chunk widths up to 256 (warmed once at 256).
    {
        const was = mlx.engine.enabled;
        mlx.engine.enabled = true;
        defer test_support.restoreEngine(was);
        var fx_w = try dsv41_model_test.loadFixture(dir, "fixture_noqat.safetensors");
        defer fx_w.deinit();
        var sc = @import("dsv41_scope.zig").Scope.plain(a, mlx.gpuStream());
        defer sc.deinit();
        const ids = try dsv41_model_test.tokens(&sc, &fx_w);
        defer a.free(ids);
        var config = try model_parse.parseConfig(io, a, dir);
        defer config.deinit(a);
        config.expert_streaming = true;
        config.expert_cache_bytes = 3 * 8 * (256 * 128 * 3 * 64 / 128);
        config.expert_source_dir = try a.dupe(u8, dir);
        config.cooler.for_test = true;
        config.test_skip_warm = true;
        var weights = try model_weights.loadWeightsForConfig(io, a, dir, &config, false);
        defer weights.deinit();
        var xfm = try Trunk.init(io, a, config, &weights);
        defer xfm.deinit();
        const m = dsv41_state.modelOf(&xfm).?;
        try testing.expect(m.onEngine());
        try dsv41_serving.warmAllAt(&xfm, m, dsv41_state.stqExpertsOf(&xfm), .all, 256);
        mlx.engine.seal(true);
        defer mlx.engine.seal(false);
        const late = mlx.engine.latePipelines();
        var prompt: [1100]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = ids[(i * 5 + 3) % ids.len];
        for ([_][]const usize{ &.{ 64, 64, 33 }, &.{25}, &.{ 90, 31 }, &.{ 200, 31 }, &.{128}, &.{ 256, 256 } }) |chunks| {
            var run = try wideRun(a, &xfm, &prompt, chunks, 1);
            run.deinit(a);
            errdefer std.debug.print("after the chunks {any}\n", .{chunks});
            try testing.expectEqual(late, mlx.engine.latePipelines());
        }
    }
}

test "dsv41 engine: the release's layout (FP8 trunk, MXFP4 experts) on Sushi Cooler with no drafter and with DSpark on a streamed cache asks MLX nothing and compiles nothing after warm (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;

    // No drafter first, before DSpark warms pipelines on this layout.
    {
        var fx: EngineFixture = undefined;
        try fx.prepare(dir, null, 64 << 20);
        fx.config.test_skip_warm = false;
        fx.config.stream_mtp_head = false;
        try fx.load(dir);
        defer fx.deinit();
        const m = fx.model();
        try testing.expect(m.onEngine() and m.dspark == null);
        try dsv41_warm.warmKernels(m);
        mlx.engine.seal(true);
        defer mlx.engine.seal(false);
        var buf: [48]u32 = undefined;
        const prompt = fx.prompt(&buf);
        const late = mlx.engine.latePipelines();
        const keys = mlx.kernel_keys.trackForTest();
        for (1..17) |k| {
            try fx.xfm.resetCache();
            var ctx = fx.xfm.defaultCtx();
            _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, prompt[0..30]));
            const lg = try forwardIds(&fx.xfm, &ctx, prompt[30..][0..k]);
            defer _ = mlx.mlx_array_free(lg);
            try mlx.check(mlx.mlx_array_eval(lg));
        }
        for ([_]usize{ 0, 1 }) |lead| for ([_]usize{ 1, 2, 3, 8, 9, 16 }) |k| {
            try fx.xfm.resetCache();
            var ctx = fx.xfm.defaultCtx();
            if (lead > 0) _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, prompt[0..lead]));
            const lg = try forwardIds(&fx.xfm, &ctx, prompt[lead..][0..k]);
            defer _ = mlx.mlx_array_free(lg);
            try mlx.check(mlx.mlx_array_eval(lg));
        };
        for ([_]usize{ 2, 3, 8 }) |lead| for ([_]usize{ 1, 2, 8, 16 }) |k| {
            try fx.xfm.resetCache();
            var ctx = fx.xfm.defaultCtx();
            _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, prompt[0..lead]));
            const lg = try forwardIds(&fx.xfm, &ctx, prompt[lead..][0..k]);
            defer _ = mlx.mlx_array_free(lg);
            try mlx.check(mlx.mlx_array_eval(lg));
        };
        try testing.expectEqual(late, mlx.engine.latePipelines());
        try testing.expectEqual(keys, mlx.kernel_keys.count());
    }

    // Streamed DSpark on the release layout asks MLX nothing and compiles nothing after warm.
    {
        const small = 3 * 8 * try @import("../expert_plan.zig").mxfp4ExpertBytes(128, 128);
        const cases = [_]struct { mode: ?DrafterDiag, want: u32 }{
            .{ .mode = .{ .rows = 1 }, .want = 6 },
            .{ .mode = .{ .rows = 3 }, .want = 8 },
            .{ .mode = .sweep, .want = 16 },
        };
        var buf: [48]u32 = undefined;
        var fx: EngineFixture = undefined;
        try fx.prepare(dir, null, small);
        fx.config.test_skip_warm = false;
        try fx.load(dir);
        defer fx.deinit();
        fx.xfm.config.static_prefill_chunk = 64;
        try @import("arch.zig").warmup(&fx.xfm);
        fx.xfm.config.static_prefill_chunk = 0;
        try testing.expect(fx.model().onEngine());
        const ops = mlx.engine.mlx_ops;
        const made = mlx.engine.pipelinesMade().count;
        var got = try shortPrefillBytes(a, &fx.xfm, fx.prompt(&buf), 30, 4, 2);
        got.deinit(a);
        for (cases) |c| {
            var tokens = try dsparkTokens(a, &fx, fx.prompt(&buf)[0..16], c.want, c.mode);
            tokens.deinit(a);
        }
        try testing.expectEqual(ops, mlx.engine.mlx_ops);
        try testing.expectEqual(made, mlx.engine.pipelinesMade().count);
    }
}

const HeldFixtures = struct {
    stq: ?*EngineFixture = null,
    tiny: ?*EngineFixture = null,
    stq_mlx: ?*EngineFixture = null,
    tiny_mlx: ?*EngineFixture = null,
    stq_warmed: bool = false,
    was_enabled: bool = false,
    enabled_saved: bool = false,

    var current: HeldFixtures = .{};

    fn rest(w: *std.Io.Writer) bool {
        var left = false;
        if (current.stq) |fx| {
            fx.model().serves_rows = false;
            fx.model().joined_rows_cap = 0;
            fx.xfm.config.expert_resident = false;
            if (fx.xfm.expert_stream) |es| es.borrow_from = std.math.maxInt(u16);
            fx.xfm.resetCache() catch |e| {
                w.print("resetCache on held STQ fixture failed: {s}", .{@errorName(e)}) catch {};
                left = true;
            };
        }
        if (current.tiny) |fx| {
            fx.model().serves_rows = false;
            fx.model().joined_rows_cap = 0;
            fx.xfm.config.expert_resident = false;
            if (fx.xfm.expert_stream) |es| es.borrow_from = std.math.maxInt(u16);
            fx.xfm.resetCache() catch |e| {
                w.print("resetCache on held TINY fixture failed: {s}", .{@errorName(e)}) catch {};
                left = true;
            };
        }
        if (current.stq_mlx) |fx| {
            const turn = mlx.engine.turnTo(false);
            defer turn.end();
            fx.xfm.resetCache() catch |e| {
                w.print("resetCache on held STQ MLX fixture failed: {s}", .{@errorName(e)}) catch {};
                left = true;
            };
        }
        if (current.tiny_mlx) |fx| {
            const turn = mlx.engine.turnTo(false);
            defer turn.end();
            fx.xfm.resetCache() catch |e| {
                w.print("resetCache on held TINY MLX fixture failed: {s}", .{@errorName(e)}) catch {};
                left = true;
            };
        }
        mlx.engine.close();
        mlx.engine.seal(false);
        return left;
    }

    fn close(w: *std.Io.Writer) bool {
        const gpa = std.heap.smp_allocator;
        if (current.tiny_mlx) |fx| {
            const turn = mlx.engine.turnTo(false);
            defer turn.end();
            fx.xfm.deinit();
            fx.weights.deinit();
            fx.config.deinit(gpa);
            gpa.free(fx.ids);
            gpa.destroy(fx);
            current.tiny_mlx = null;
        }
        if (current.stq_mlx) |fx| {
            const turn = mlx.engine.turnTo(false);
            defer turn.end();
            fx.xfm.deinit();
            fx.weights.deinit();
            fx.config.deinit(gpa);
            gpa.free(fx.ids);
            gpa.destroy(fx);
            current.stq_mlx = null;
        }
        if (current.tiny) |fx| {
            fx.xfm.deinit();
            fx.weights.deinit();
            fx.config.deinit(gpa);
            gpa.free(fx.ids);
            gpa.destroy(fx);
            current.tiny = null;
        }
        if (current.stq) |fx| {
            fx.xfm.deinit();
            fx.weights.deinit();
            fx.config.deinit(gpa);
            gpa.free(fx.ids);
            gpa.destroy(fx);
            current.stq = null;
        }
        current.stq_warmed = false;
        if (current.enabled_saved) {
            test_support.restoreEngine(current.was_enabled);
            current.enabled_saved = false;
        }
        mlx.engine.close();
        @import("../test_rest.zig").held = .{};
        const sheet = Sheet.now();
        if (sheet.in_use != 0) {
            w.print("held close left engine buffers open (in_use={d})", .{sheet.in_use}) catch {};
            return true;
        }
        return false;
    }

    fn releaseHeld() void {
        var empty: [0]u8 = .{};
        var w = std.Io.Writer.fixed(&empty);
        _ = close(&w);
    }

    fn syncRest() void {
        const test_rest = @import("../test_rest.zig");
        const count: u32 = @as(u32, @intFromBool(current.stq != null)) + @as(u32, @intFromBool(current.tiny != null));
        const ws: usize = @as(usize, @intFromBool(if (current.stq) |f| f.xfm.warm_skipped else false)) +
            @as(usize, @intFromBool(if (current.tiny) |f| f.xfm.warm_skipped else false)) +
            @as(usize, @intFromBool(if (current.stq_mlx) |f| f.xfm.warm_skipped else false)) +
            @as(usize, @intFromBool(if (current.tiny_mlx) |f| f.xfm.warm_skipped else false));
        test_rest.held = .{ .holds = count, .warm_skipped = ws, .rest = rest, .close = close };
    }

    fn anyOpen() bool {
        return current.stq != null or current.tiny != null or current.stq_mlx != null or current.tiny_mlx != null;
    }

    fn openSlotMlx(slot: *?*EngineFixture, dir: []const u8, cache_bytes: ?u64) !*EngineFixture {
        if (slot.*) |fx| return fx;
        const test_rest = @import("../test_rest.zig");
        if (!anyOpen()) {
            if (test_rest.held.close) |prev_close| {
                var dummy: [0]u8 = .{};
                var dw = std.Io.Writer.fixed(&dummy);
                _ = prev_close(&dw);
            }
        }
        const gpa = std.heap.smp_allocator;
        const io = std.Io.Threaded.global_single_threaded.io();
        const turn = mlx.engine.turnTo(false);
        defer turn.end();
        const fx = try gpa.create(EngineFixture);
        errdefer gpa.destroy(fx);
        const ids = blk: {
            var fxb = try dsv41_model_test.loadFixture(dir, "fixture_noqat.safetensors");
            defer fxb.deinit();
            var sc = @import("dsv41_scope.zig").Scope.plain(gpa, mlx.gpuStream());
            defer sc.deinit();
            const tmp_ids = try dsv41_model_test.tokens(&sc, &fxb);
            defer testing.allocator.free(tmp_ids);
            break :blk try gpa.dupe(u32, tmp_ids);
        };
        errdefer gpa.free(ids);
        fx.ids = ids;
        fx.config = try model_parse.parseConfig(io, gpa, dir);
        errdefer fx.config.deinit(gpa);
        fx.config.expert_streaming = true;
        fx.config.stream_mtp_head = true;
        fx.config.expert_cache_bytes = cache_bytes orelse (3 * fx.config.num_hidden_layers * try @import("dsv41_stream.zig").expertBytes(&fx.config.dsv41.?));
        fx.config.expert_source_dir = try gpa.dupe(u8, dir);
        fx.config.test_skip_warm = true;
        fx.weights = try model_weights.loadWeightsForConfig(io, gpa, dir, &fx.config, false);
        errdefer fx.weights.deinit();
        fx.xfm = try Trunk.init(io, gpa, fx.config, &fx.weights);
        fx.was_enabled = false;
        slot.* = fx;
        syncRest();
        return fx;
    }

    fn openSlot(slot: *?*EngineFixture, dir: []const u8) !*EngineFixture {
        if (slot.*) |fx| return fx;
        const test_rest = @import("../test_rest.zig");
        if (current.stq == null and current.tiny == null) {
            if (!anyOpen()) {
                if (test_rest.held.close) |prev_close| {
                    var dummy: [0]u8 = .{};
                    var dw = std.Io.Writer.fixed(&dummy);
                    _ = prev_close(&dw);
                }
            }
            current.was_enabled = mlx.engine.enabled;
            current.enabled_saved = true;
            mlx.engine.enabled = true;
        }
        const gpa = std.heap.smp_allocator;
        const io = std.Io.Threaded.global_single_threaded.io();
        const fx = try gpa.create(EngineFixture);
        errdefer gpa.destroy(fx);
        const ids = blk: {
            const turn = mlx.engine.turnTo(false);
            defer turn.end();
            var fxb = try dsv41_model_test.loadFixture(dir, "fixture_noqat.safetensors");
            defer fxb.deinit();
            var sc = @import("dsv41_scope.zig").Scope.plain(gpa, mlx.gpuStream());
            defer sc.deinit();
            const tmp_ids = try dsv41_model_test.tokens(&sc, &fxb);
            defer testing.allocator.free(tmp_ids);
            break :blk try gpa.dupe(u32, tmp_ids);
        };
        errdefer gpa.free(ids);
        fx.ids = ids;
        fx.config = try model_parse.parseConfig(io, gpa, dir);
        errdefer fx.config.deinit(gpa);
        fx.config.expert_streaming = true;
        fx.config.stream_mtp_head = true;
        fx.config.expert_cache_bytes = 64 << 20;
        fx.config.expert_source_dir = try gpa.dupe(u8, dir);
        fx.config.cooler.for_test = true;
        fx.config.test_skip_warm = true;
        fx.weights = try model_weights.loadWeightsForConfig(io, gpa, dir, &fx.config, false);
        errdefer fx.weights.deinit();
        fx.xfm = try @import("../model_load/weights.zig").initTrunk(io, gpa, &fx.config, &fx.weights);
        fx.was_enabled = current.was_enabled;
        slot.* = fx;
        syncRest();
        return fx;
    }
};

pub fn releaseHeld() void {
    HeldFixtures.releaseHeld();
}

fn heldStqMlx() !*EngineFixture {
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    return HeldFixtures.openSlotMlx(&HeldFixtures.current.stq_mlx, dir, 64 << 20);
}

fn heldTinyMlx() !*EngineFixture {
    const dir = try dsv41_model_test.fixtureDir();
    return HeldFixtures.openSlotMlx(&HeldFixtures.current.tiny_mlx, dir, null);
}

fn heldStq() !*EngineFixture {
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    return HeldFixtures.openSlot(&HeldFixtures.current.stq, dir);
}

fn heldStqWarmed() !*EngineFixture {
    const fx = try heldStq();
    if (!HeldFixtures.current.stq_warmed) {
        const m = fx.model();
        const res_was = fx.xfm.config.expert_resident;
        const rows_was = m.serves_rows;
        fx.xfm.config.expert_resident = true;
        m.serves_rows = true;
        defer {
            fx.xfm.config.expert_resident = res_was;
            m.serves_rows = rows_was;
        }
        try dsv41_serving.warmAll(&fx.xfm, m, dsv41_state.stqExpertsOf(&fx.xfm), .all);
        try fx.xfm.warmupTrunk();
        HeldFixtures.current.stq_warmed = true;
    }
    return fx;
}

fn heldTiny() !*EngineFixture {
    const dir = try dsv41_model_test.fixtureDir();
    return HeldFixtures.openSlot(&HeldFixtures.current.tiny, dir);
}

test "dsv41 engine: requests joined as rows of one decode forward each get the bits of their own one-row step, as rows join and leave at ragged positions (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const dsv41_model = @import("dsv41_model.zig");
    const fx = try heldStq();
    const m = fx.model();
    m.serves_rows = true;
    defer m.serves_rows = false;
    var buf: [40]u32 = undefined;
    const base = fx.prompt(&buf);
    const n = 4;
    // Four requests over prompts of their own lengths and tokens; each is run twice, alone and joined.
    var prompts: [n][24]u32 = undefined;
    const lens = [n]usize{ 9, 14, 19, 24 };
    for (&prompts, 0..) |*pr, i| for (pr, 0..) |*t, j| {
        t.* = base[(j * (i + 3) + i) % base.len];
    };
    var solo: [n]dsv41_model.Request = @splat(.{});
    defer for (&solo) |*r| r.deinit();
    var joined: [n]dsv41_model.Request = @splat(.{});
    defer for (&joined) |*r| r.deinit();
    var next: [n]u32 = undefined;
    for (0..n) |i| {
        const p = prompts[i][0..lens[i]];
        const l = try forwardOn(fx, &solo[i], p);
        defer _ = mlx.mlx_array_free(l);
        next[i] = try argmaxHost(&fx.xfm, l);
        _ = mlx.mlx_array_free(try forwardOn(fx, &joined[i], p));
    }
    // Every width from two rows to four, rows in any order, a request sitting a round out and coming back.
    const rounds = [_][]const usize{ &.{ 0, 1, 2, 3 }, &.{ 0, 2, 3 }, &.{ 1, 3 }, &.{ 3, 0, 1, 2 }, &.{ 2, 1 }, &.{ 0, 3, 2 } };
    for (rounds) |round| {
        var segs: [n]dsv41_forward.Seg = undefined;
        for (round, 0..) |i, k| segs[k] = .{ .request = &joined[i], .ids = next[i .. i + 1] };
        const rows = try dsv41_serving.forwardRows(&fx.xfm, segs[0..round.len]);
        defer _ = mlx.mlx_array_free(rows);
        var got: std.ArrayList(u8) = .empty;
        defer got.deinit(a);
        try logitBytes(a, &got, rows);
        const row_bytes = got.items.len / round.len;
        for (round, 0..) |i, k| {
            const one = try forwardOn(fx, &solo[i], next[i .. i + 1]);
            defer _ = mlx.mlx_array_free(one);
            var want: std.ArrayList(u8) = .empty;
            defer want.deinit(a);
            try logitBytes(a, &want, one);
            try testing.expectEqualSlices(u8, want.items, got.items[k * row_bytes ..][0..row_bytes]);
            try testing.expectEqual(solo[i].position(), joined[i].position());
            next[i] = try argmaxHost(&fx.xfm, one);
        }
    }
}

test "dsv41 engine: joined decode gathers each Engram table once across ragged requests (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dsv = @import("dsv41_model.zig");
    const fx = try heldStq();
    const m = fx.model();
    m.serves_rows = true;
    defer m.serves_rows = false;
    var buf: [32]u32 = undefined;
    const ids = fx.prompt(&buf);
    var reqs: [4]dsv.Request = @splat(.{});
    defer for (&reqs) |*r| r.deinit();
    var segs: [reqs.len]dsv41_forward.Seg = undefined;
    for (&reqs, 0..) |*r, i| {
        _ = mlx.mlx_array_free(try forwardOn(fx, r, ids[i .. 2 * i + 5]));
        segs[reqs.len - 1 - i] = .{ .request = r, .ids = ids[2 * i + 5 ..][0..1] };
    }
    try testing.expect(m.engrams.len > 0);
    const before = dsv41_weights.readsAt(.engram);
    _ = mlx.mlx_array_free(try dsv41_serving.forwardRows(&fx.xfm, &segs));
    try testing.expectEqual(@as(u64, m.engrams.len), dsv41_weights.readsAt(.engram) - before);
}

fn expectLogitBytesClose(dt: mlx.mlx_dtype, want_b: []const u8, got_b: []const u8) !void {
    try testing.expectEqual(want_b.len, got_b.len);
    var dot: f64 = 0;
    var wn: f64 = 0;
    var gn: f64 = 0;
    var num: f64 = 0;
    if (dt == .bfloat16) {
        const wu = std.mem.bytesAsSlice(u16, want_b);
        const gu = std.mem.bytesAsSlice(u16, got_b);
        for (wu, gu) |wb, gb| {
            const wv: f32 = @bitCast(@as(u32, wb) << 16);
            const gv: f32 = @bitCast(@as(u32, gb) << 16);
            try testing.expect(std.math.isFinite(gv));
            const diff = @as(f64, gv) - wv;
            num += diff * diff;
            dot += @as(f64, gv) * wv;
            wn += @as(f64, wv) * wv;
            gn += @as(f64, gv) * gv;
        }
    } else {
        const wf = std.mem.bytesAsSlice(f32, want_b);
        const gf = std.mem.bytesAsSlice(f32, got_b);
        for (wf, gf) |wv, gv| {
            try testing.expect(std.math.isFinite(gv));
            const diff = @as(f64, gv) - wv;
            num += diff * diff;
            dot += @as(f64, gv) * wv;
            wn += @as(f64, wv) * wv;
            gn += @as(f64, gv) * gv;
        }
    }
    const cos = dot / @sqrt(gn * wn);
    const rms = @sqrt(num / wn);
    errdefer std.debug.print("logit parity mismatch: dt={s} cos={d:.6} rms={d:.6}\n", .{ @tagName(dt), cos, rms });
    // Full 8-layer synthetic-code STQ forward (`ROWS_SMAT` vs 1-row scalar `ROWS_SOURCE`): 1-ULP rounding can flip
    // near-tied synthetic top-k routes, so assert high cosine similarity and bounded relative RMS.
    try testing.expect(std.math.isFinite(cos) and cos > 0.90 and rms < 0.4);
}

test "dsv41 engine: the widest joined head keeps every request's solo logits and next step (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dsv = @import("dsv41_model.zig");
    const fx = try heldStq();
    fx.model().serves_rows = true;
    defer fx.model().serves_rows = false;
    const n_wide = @min(fx.model().maxJoinedRows(), dsv41_store.joinedSlotsCap());
    const n_exact = @min(fx.model().exactVerifyRows(), n_wide);
    var prompt_buf: [dsv41_store.max_joined_slots * 2 + 8]u32 = undefined;
    const tokens = fx.prompt(&prompt_buf);

    // Run bit-exact joined parity at `exactVerifyRows()` (16 NAX / 8 SIMD) and wide joined parity at
    // `maxJoinedRows()` (64 NAX / 16 SIMD) when wider than `n_exact`.
    const widths = [_]usize{ n_exact, n_wide };
    for (widths, 0..) |n, wi| {
        if (wi > 0 and n == n_exact) continue;
        errdefer std.debug.print("joined head width {d}\n", .{n});
        const exact_join = n <= fx.model().exactVerifyRows();
        const solo = try testing.allocator.alloc(dsv.Request, n);
        defer testing.allocator.free(solo);
        @memset(solo, .{});
        defer for (solo) |*r| r.deinit();
        const joined = try testing.allocator.alloc(dsv.Request, n);
        defer testing.allocator.free(joined);
        @memset(joined, .{});
        defer for (joined) |*r| r.deinit();
        // Replay the same INT8 rows in the opposite order, moving every request across the tile
        // boundary. A slot or stride error must fail even when the solo route picks different experts.
        const wide = n > @import("sushi_exl3").kernels.DECODE_ROWS_MAX;
        const replay = try testing.allocator.alloc(dsv.Request, if (wide) n else 0);
        defer testing.allocator.free(replay);
        @memset(replay, .{});
        defer for (replay) |*r| r.deinit();
        var ordered: [dsv41_store.max_joined_slots]dsv41_forward.Seg = undefined;
        var ids: [dsv41_store.max_joined_slots]u32 = undefined;
        var segs: [dsv41_store.max_joined_slots]dsv41_forward.Seg = undefined;
        for (0..n) |i| {
            const prompt = tokens[i .. i + 5 + i % 3];
            // Reserve the prompt and both decode steps before the forward cap applies, as serving does.
            for ([_]*dsv.Request{ &solo[i], &joined[i] }) |request| {
                const lent = dsv.lend(fx.model(), request);
                defer lent.end();
                try dsv.bindRequest(fx.model(), prompt.len + 2, true);
                var ctx = fx.xfm.defaultCtx();
                ctx.cache.step = 0;
                _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, prompt));
            }
            if (wide) {
                const st = &joined[i].state.?;
                const packed_state = try dsv41_snapshot.packRestoredState(testing.allocator, fx.model(), st);
                defer testing.allocator.free(packed_state);
                const lent = dsv.lend(fx.model(), &replay[i]);
                defer lent.end();
                try dsv41_snapshot.unpackRestoredState(fx.model(), st.n, prompt.len + 2, st.hist.items, packed_state);
                ordered[i] = .{ .request = &replay[i], .ids = ids[i .. i + 1] };
            }
            ids[i] = tokens[n + i];
            segs[n - 1 - i] = .{ .request = &joined[i], .ids = ids[i .. i + 1] };
        }
        var changed_experts: [dsv41_store.max_joined_slots]bool = @splat(false);
        var total_cos: f64 = 0;
        var high_cos: usize = 0;
        var total_rows_checked: usize = 0;
        for (0..2) |step| {
            const reads = dsv41_weights.readsAt(.head);
            var got: std.ArrayList(u8) = .empty;
            defer got.deinit(testing.allocator);
            {
                const rows = try dsv41_serving.forwardRows(&fx.xfm, segs[0..n]);
                defer _ = mlx.mlx_array_free(rows);
                try testing.expectEqual(@as(u64, 1), dsv41_weights.readsAt(.head) - reads);
                try logitBytes(testing.allocator, &got, rows);
            }
            const stride = @divExact(got.items.len, n);
            try testing.expectEqual(fx.model().cfg.vocab * @sizeOf(f32), stride);
            var batch_picks: dsv.RoutePicks = @splat(.{ .ctx = null });
            defer for (&batch_picks) |*x| dsv41_weights.freeHandle(x);
            if (wide) {
                dsv.route_picks_for_test = &batch_picks;
                defer dsv.route_picks_for_test = null;
                const rows = try dsv41_serving.forwardRows(&fx.xfm, ordered[0..n]);
                defer _ = mlx.mlx_array_free(rows);
                var reference: std.ArrayList(u8) = .empty;
                defer reference.deinit(testing.allocator);
                try logitBytes(testing.allocator, &reference, rows);
                try testing.expectEqual(got.items.len, reference.items.len);
                for (0..n) |i| {
                    errdefer std.debug.print("joined permutation step {d} request {d} row {d}\n", .{ step, i, n - 1 - i });
                    try testing.expectEqualSlices(u8, reference.items[i * stride ..][0..stride], got.items[(n - 1 - i) * stride ..][0..stride]);
                }
            }
            for (0..n) |i| {
                var solo_picks: dsv.RoutePicks = @splat(.{ .ctx = null });
                defer for (&solo_picks) |*x| dsv41_weights.freeHandle(x);
                if (wide) dsv.route_picks_for_test = &solo_picks;
                defer dsv.route_picks_for_test = null;
                const one = try forwardOn(fx, &solo[i], ids[i .. i + 1]);
                defer _ = mlx.mlx_array_free(one);
                var want: std.ArrayList(u8) = .empty;
                defer want.deinit(testing.allocator);
                try logitBytes(testing.allocator, &want, one);
                const got_row = got.items[(n - 1 - i) * stride ..][0..stride];
                if (exact_join) {
                    try testing.expectEqualSlices(u8, want.items, got_row);
                } else if (!wide) {
                    // Off-NAX `9..16` rows use `ROWS_SMAT` (`simdgroup_matrix<half,8,8>`) vs 1-row scalar `ROWS_SOURCE`.
                    try expectLogitBytesClose(mlx.mlx_array_dtype(one), want.items, got_row);
                } else {
                    // Keep the solo floor unless the actual expert set diverged on this or a previous
                    // step. Reordering the same top-k picks does not count as a routing change.
                    for (0..fx.model().cfg.layers) |li| {
                        const k = fx.model().layers[li].top_k;
                        try testing.expect(batch_picks[li].ctx != null and solo_picks[li].ctx != null);
                        try testing.expectEqual(n * k, mlx.mlx_array_size(batch_picks[li]));
                        try testing.expectEqual(k, mlx.mlx_array_size(solo_picks[li]));
                        const batch = mlx.mlx_array_data_uint32(batch_picks[li]) orelse return error.MissingRoutePicks;
                        const single = mlx.mlx_array_data_uint32(solo_picks[li]) orelse return error.MissingRoutePicks;
                        for (single[0..k]) |expert| {
                            if (std.mem.findScalar(u32, batch[i * k ..][0..k], expert) == null) changed_experts[i] = true;
                        }
                    }
                    const wf = std.mem.bytesAsSlice(f32, want.items);
                    const gf = std.mem.bytesAsSlice(f32, got_row);
                    var dot: f64 = 0;
                    var wn: f64 = 0;
                    var gn: f64 = 0;
                    for (wf, gf) |wv, gv| {
                        try testing.expect(std.math.isFinite(gv));
                        dot += @as(f64, gv) * wv;
                        wn += @as(f64, wv) * wv;
                        gn += @as(f64, gv) * gv;
                    }
                    const cos = dot / @sqrt(gn * wn);
                    errdefer std.debug.print("request {d} cosine {d:.6}\n", .{ i, cos });
                    try testing.expect(std.math.isFinite(cos) and (cos > 0.4 or changed_experts[i]));
                    if (!changed_experts[i]) {
                        total_cos += cos;
                        if (cos > 0.95) high_cos += 1;
                        total_rows_checked += 1;
                    }
                }
                try testing.expectEqual(solo[i].position(), joined[i].position());
                ids[i] = try argmaxHost(&fx.xfm, one);
            }
        }
        if (wide) {
            try testing.expect(total_rows_checked > 0);
            const mean_cos = total_cos / @as(f64, @floatFromInt(total_rows_checked));
            errdefer std.debug.print("joined mean cosine {d:.6}, {d}/{d} above 0.95\n", .{ mean_cos, high_cos, total_rows_checked });
            try testing.expect(mean_cos > 0.92);
            try testing.expect(high_cos * 4 >= total_rows_checked * 3);
        }
    }
}

test "dsv41 engine: 24-row and 32-row joined verify and draftBatch run on projectRowsI8 with 0 late pipelines (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const dsv = @import("dsv41_model.zig");
    const fx = try heldStqWarmed();
    const m = fx.model();
    try testing.expect(m.dspark != null);
    try testing.expectEqual(@as(usize, dsv41_weights.JOINED_NARROW_ROWS), m.maxJoinedRows());
    fx.xfm.config.expert_resident = true;
    defer fx.xfm.config.expert_resident = false;
    m.serves_rows = true;
    defer m.serves_rows = false;

    var buf: [64]u32 = undefined;
    const tokens = fx.prompt(&buf);
    const n_reqs: usize = 8;
    var reqs: [n_reqs]dsv.Request = @splat(.{});
    defer for (&reqs) |*r| r.deinit();
    for (0..n_reqs) |i| {
        _ = mlx.mlx_array_free(try forwardOn(fx, &reqs[i], tokens[i .. i + 6 + i % 3]));
    }

    mlx.engine.seal(true);
    defer mlx.engine.seal(false);
    const late0 = mlx.engine.latePipelines();
    mlx.engine.late_names.clear();

    var rptrs: [n_reqs]*dsv.Request = undefined;
    var t1s: [n_reqs]u32 = undefined;
    for (0..n_reqs) |i| {
        rptrs[i] = &reqs[i];
        t1s[i] = tokens[20 + i];
    }

    // 24-row (8x3) and 32-row (8x4) batched DSpark drafts + joined multi-row verify + joined finish.
    const block: usize = m.cfg.dspark.block;
    for ([_]usize{ 3, 4 }) |w| {
        if (w > block + 1 or w > dsv41_config.ring_slack) continue;
        const draft_w: u32 = @intCast(@min(w, block));
        var widths: [n_reqs]u32 = @splat(draft_w);
        var drafts: [n_reqs]dsv41_forward.Draft = undefined;
        var made_d: usize = 0;
        defer for (drafts[0..made_d]) |*d| d.deinit();
        {
            const armed = m.arm(.rows);
            defer armed.end();
            try dsv41_forward.draftBatch(m, &rptrs, &t1s, &widths, .conf, &drafts);
            made_d = n_reqs;
        }
        var segs: [n_reqs]dsv41_forward.Seg = undefined;
        var opened: usize = 0;
        errdefer for (0..opened) |i| dsv41_forward.dropVerifyReq(&reqs[i]);
        for (0..n_reqs) |i| {
            try dsv41_forward.beginVerifyReq(m, &reqs[i], w);
            opened = i + 1;
            segs[i] = .{ .request = &reqs[i], .ids = drafts[i].ids[0..w] };
        }
        const joined_lg = try dsv41_serving.forwardRows(&fx.xfm, &segs);
        defer _ = mlx.mlx_array_free(joined_lg);
        try testing.expectEqual(@as(c_int, @intCast(n_reqs * w)), mlx.getShape(joined_lg)[0]);
        var accepteds: [n_reqs]usize = @splat(w - 1);
        try dsv41_forward.finishVerifyJoined(m, &rptrs, &accepteds);
        opened = 0;
        for (0..n_reqs) |i| t1s[i] = drafts[i].ids[1];
        for (drafts[0..made_d]) |*d| d.deinit();
        made_d = 0;
    }

    if (mlx.engine.latePipelines() != late0) {
        std.debug.print("dsv41 row32 late pipelines ({d}):\n{f}\n", .{ mlx.engine.latePipelines() - late0, mlx.engine.late_names.snapshot() });
    }
    try testing.expectEqual(late0, mlx.engine.latePipelines());
}

test "dsv41 engine: planned 24-row and 32-row runDraftBatch, runJoined, and runFinishVerifyJoined run on D97 narrow arena with 0 PlanEscape and 0 late pipelines (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const dsv = @import("dsv41_model.zig");
    const dsv41_plan = @import("dsv41_plan.zig");
    const dsv41_sample_plan = @import("dsv41_sample_plan.zig");
    const core = @import("../tensor/core.zig");
    const plan = @import("../tensor/plan/plan_api.zig");

    var fx: EngineFixture = undefined;
    try fx.prepare(dir, null, 64 << 20);
    fx.config.stream_mtp_head = true;
    fx.config.overrides.mtp = true;
    fx.config.expert_resident = true;
    try fx.load(dir);
    defer fx.deinit();
    const m = fx.model();
    try testing.expect(m.dspark != null);
    try testing.expectEqual(@as(usize, dsv41_weights.JOINED_NARROW_ROWS), m.maxJoinedRows());
    m.serves_rows = true;
    defer m.serves_rows = false;

    const reach: usize = @min(@as(usize, m.cfg.max_pos), 64);
    {
        const own_rec = dsv.ownBegin(m);
        defer dsv.ownEnd(m, own_rec);
        const p = try dsv41_plan.record(m, m.gpa, reach, reach, m.servedJoinedRows());
        m.plans = p;
        try dsv41_sample_plan.record(m, p, .{});
        try dsv41_plan.makeArena(m, p);
        try testing.expect(dsv41_plan.groupPlanned(m));
    }

    mlx.engine.seal(false);
    {
        const own_warm = dsv.ownBegin(m);
        defer dsv.ownEnd(m, own_warm);
        try testing.expect(try dsv41_plan.makeGroupPipelines(m, m.gpa));
    }

    const own = dsv.ownBegin(m);
    defer dsv.ownEnd(m, own);

    var buf: [64]u32 = undefined;
    const tokens = fx.prompt(&buf);
    const n_reqs: usize = 8;
    var reqs: [n_reqs]dsv.Request = @splat(.{});
    defer for (&reqs) |*r| r.deinit();
    for (0..n_reqs) |i| {
        const lent = dsv.lend(m, &reqs[i]);
        defer lent.end();
        try dsv.reserveNew(m, reach);
        _ = mlx.mlx_array_free(try dsv41_plan.wide(m, tokens[i .. i + 6 + i % 3], .last, null));
        try m.makeRequestLogits(&reqs[i]);
    }

    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};
    mlx.engine.seal(true);
    defer mlx.engine.seal(false);
    const late0 = mlx.engine.latePipelines();
    mlx.engine.late_names.clear();
    const before = core.stats();

    var rptrs: [n_reqs]*dsv.Request = undefined;
    var t1s: [n_reqs]u32 = undefined;
    for (0..n_reqs) |i| {
        rptrs[i] = &reqs[i];
        t1s[i] = tokens[20 + i];
    }

    const block: usize = m.cfg.dspark.block;
    for ([_]usize{ 3, 4 }) |w| {
        if (w > block + 1 or w > dsv41_config.ring_slack) continue;
        const draft_w: u32 = @intCast(@min(w, block));
        var widths: [n_reqs]u32 = @splat(draft_w);
        var drafts: [n_reqs]dsv41_forward.Draft = undefined;
        var made_d: usize = 0;
        defer for (drafts[0..made_d]) |*d| d.deinit();
        try dsv41_plan.runDraftBatch(m, &rptrs, &t1s, &widths, &drafts);
        made_d = n_reqs;

        var segs: [n_reqs]dsv41_forward.Seg = undefined;
        var opened: usize = 0;
        errdefer for (0..opened) |i| dsv41_forward.dropVerifyReq(&reqs[i]);
        for (0..n_reqs) |i| {
            try dsv41_forward.beginVerifyReq(m, &reqs[i], w);
            opened = i + 1;
            segs[i] = .{ .request = &reqs[i], .ids = drafts[i].ids[0..w] };
        }
        var views: [n_reqs]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (&views) |*v| if (v.ctx != null) {
            _ = mlx.mlx_array_free(v.*);
            v.* = .{ .ctx = null };
        };
        try dsv41_plan.runJoined(m, &segs, false, &views);
        try mlx.check(mlx.mlx_array_eval(views[0]));
        for (&views) |*v| {
            const sh = mlx.getShape(v.*);
            try testing.expectEqual(@as(usize, 3), sh.len);
            try testing.expectEqual(@as(c_int, 1), sh[0]);
            try testing.expectEqual(@as(c_int, @intCast(w)), sh[1]);
            _ = mlx.mlx_array_free(v.*);
            v.* = .{ .ctx = null };
        }
        var accepteds: [n_reqs]usize = @splat(w - 1);
        try dsv41_plan.runFinishVerifyJoined(m, &rptrs, &accepteds);
        opened = 0;
        for (0..n_reqs) |i| t1s[i] = drafts[i].ids[1];
        for (drafts[0..made_d]) |*d| d.deinit();
        made_d = 0;
    }

    const after = core.stats();
    try testing.expect(!plan.arenaActive());
    try testing.expectEqual(before.wide_executions, after.wide_executions);
    try testing.expectEqual(before.closed_asks, after.closed_asks);
    try testing.expectEqual(before.asks, after.asks);
    if (mlx.engine.latePipelines() != late0) {
        std.debug.print("dsv41 planned row32 late pipelines ({d}):\n{f}\n", .{ mlx.engine.latePipelines() - late0, mlx.engine.late_names.snapshot() });
    }
    try testing.expectEqual(late0, mlx.engine.latePipelines());
}

test "dsv41 engine: a joined decode forward copies a request's rows out only at layers that take its own input (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dsv41_model = @import("dsv41_model.zig");
    const core = @import("../tensor/core.zig");
    const fx = try heldStq();
    const m = fx.model();
    m.serves_rows = true;
    defer m.serves_rows = false;
    var buf: [40]u32 = undefined;
    const base = fx.prompt(&buf);
    const n = 3;
    var reqs: [n]dsv41_model.Request = @splat(.{});
    defer for (&reqs) |*r| r.deinit();
    var control: [n]dsv41_model.Request = @splat(.{});
    defer for (&control) |*r| r.deinit();
    var next: [n]u32 = undefined;
    for (0..n) |i| {
        const prompt = base[i .. i + 9 + i];
        _ = mlx.mlx_array_free(try forwardOn(fx, &control[i], prompt));
        const l = try forwardOn(fx, &reqs[i], prompt);
        defer _ = mlx.mlx_array_free(l);
        next[i] = try argmaxHost(&fx.xfm, l);
    }
    const Copies = struct {
        fn of() u64 {
            var c: u64 = 0;
            // Only materialized copies and joins dispatch kernels.
            for (core.kernelProfile()) |k| if (std.mem.startsWith(u8, k.name, "sushi_ops_copy_into") or std.mem.startsWith(u8, k.name, "sushi_ops_concat")) {
                c += k.dispatches;
            };
            return c;
        }
    };
    const Joined = struct {
        fn copies(f: *EngineFixture, rs: *[n]dsv41_model.Request, ids: *[n]u32) !u64 {
            try core.sync();
            core.resetKernelProfile();
            var segs: [n]dsv41_forward.Seg = undefined;
            for (0..n) |i| segs[i] = .{ .request = &rs[i], .ids = ids[i .. i + 1] };
            const rows = try dsv41_serving.forwardRows(&f.xfm, &segs);
            _ = mlx.mlx_array_free(rows);
            try core.sync();
            const c = Copies.of();
            core.resetKernelProfile();
            return c;
        }
    };
    // Count the request-local work directly. Adjacent slice joins can be views and the HC pre stays joined.
    var inputs: [dsv41_config.max_layers]usize = @splat(0);
    dsv41_model.layer_inputs_for_test = &inputs;
    defer dsv41_model.layer_inputs_for_test = null;
    const route_spec = m.route_spec;
    m.route_spec = false;
    defer m.route_spec = route_spec;
    const hook = core.kernel_prof_hook;
    core.kernel_prof_hook = true;
    defer core.kernel_prof_hook = hook;
    const every = blk: {
        dsv41_forward.split_every_layer = true;
        defer dsv41_forward.split_every_layer = false;
        break :blk try Joined.copies(fx, &control, &next);
    };
    for (inputs[0..m.cfg.layers]) |calls| try testing.expectEqual(@as(usize, n), calls);
    @memset(&inputs, 0);
    const joined = try Joined.copies(fx, &reqs, &next);
    try testing.expectEqual(@as(usize, n), inputs[0]);
    var skipped: usize = 0;
    for (1..m.cfg.layers) |li| {
        if (m.cfg.engram.layerAt(li) != null) continue;
        try testing.expect(!dsv41_forward.layerTakesOwnInput(m, li));
        try testing.expectEqual(@as(usize, 0), inputs[li]);
        skipped += 1;
    }
    try testing.expect(skipped > 0);
    try testing.expect(joined <= every);
}

test "dsv41 engine: rounds and steps through an expert cache too small to hold a pass's experts give the big cache's bytes, a few layers rebuilt or all (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    var buf: [80]u32 = undefined;
    var want: std.ArrayList(u8) = .empty;
    defer want.deinit(a);
    {
        const ref = try heldStq();
        want = try roundMixBytes(a, ref, ref.prompt(&buf), false);
    }
    // Three layers' worth of eight experts.
    const small = 3 * 8 * (256 * 128 * 3 * 64 / 128);
    const rebuilt_before = dsv41_moe.spec_rebuilt;
    var fx: EngineFixture = undefined;
    try fx.openSized(dir, null, small);
    defer fx.deinit();
    // A few layers rebuilt first, then all (a field of the model, set from there on).
    for ([_]bool{ false, true }) |rebuild_all| {
        var got = try roundMixBytes(a, &fx, fx.prompt(&buf), rebuild_all);
        defer got.deinit(a);
        errdefer std.debug.print("every layer rebuilt: {}\n", .{rebuild_all});
        try testing.expectEqualSlices(u8, want.items, got.items);
    }
    try testing.expect(dsv41_moe.spec_rebuilt > rebuilt_before);
}

test "dsv41 engine: with joined rows a forward runs its own request's state for its span only, and a read off a forward needs the state lent (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const dsv41_model = @import("dsv41_model.zig");
    const fx = try heldStq();
    const m = fx.model();
    var buf: [40]u32 = undefined;
    const prompt = fx.prompt(&buf)[0..20];
    if (m.dec_state == null) {
        var init_ctx = fx.xfm.defaultCtx();
        _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &init_ctx, prompt[0..1]));
        fx.xfm.cache.step = 0;
    }
    m.serves_rows = true;
    defer m.serves_rows = false;
    var ra: dsv41_model.Request = .{};
    defer ra.deinit();
    var rb: dsv41_model.Request = .{};
    defer rb.deinit();

    // A forward over the request its context carries makes that request's state and lets go of it at its end.
    var ctx = fx.xfm.defaultCtx();
    ctx.arch_ctx.dsv41.request = &ra;
    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, prompt));
    try testing.expectEqual(prompt.len, ra.position());
    try testing.expect(m.bound == null);
    // A state of its own: the model's parked one is not taken.
    try testing.expect(m.dec_state.?.id != ra.state.?.id);

    // Off a forward, every read of a state (a restore, a write-through, a thought or end point, a bill) is refused until
    // a hook lends the state it means.
    try expectError(error.Dsv41StateNotLent, dsv41_model.checkLent(m));
    try expectError(error.Dsv41StateNotLent, dsv41_model.currentState(m));
    try expectError(error.Dsv41StateNotLent, dsv41_model.ensureState(m));
    try expectError(error.Dsv41StateNotLent, dsv41_prefix.capture(a, m, prompt.len));
    try expectError(error.Dsv41StateNotLent, dsv41_snapshot.liveRowsFit(m, prompt.len));

    // A prefill's checkpoint lends its own request.
    {
        var cp = (try dsv41_prefix.captureCheckpoint(a, &fx.xfm, &ctx, prompt.len, false)).?;
        defer cp.deinit(a);
        try testing.expectEqual(prompt.len, cp.pos);
        try testing.expect(m.bound == null);
    }
    // Lent, a read sees the lent request's state.
    {
        const l = dsv41_model.lend(m, &ra);
        defer l.end();
        try testing.expectEqual(prompt.len, (try dsv41_model.currentState(m)).?.n);
    }
    // A forward under another request's lend runs its own request and leaves the lend as it found it.
    {
        const l = dsv41_model.lend(m, &rb);
        defer l.end();
        ctx = fx.xfm.defaultCtx();
        ctx.arch_ctx.dsv41.request = &ra;
        ctx.cache.step = prompt.len;
        _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, buf[20..21]));
        try testing.expect(m.bound == &rb);
        try testing.expectEqual(@as(?*const dsv41_store.State, null), try dsv41_model.currentState(m));
    }
    try testing.expectEqual(prompt.len + 1, ra.position());
    try testing.expect(rb.state == null);
}

test "dsv41 engine: a fully resident load joins as many rows as a joined forward carries, a streamed one serves one, and a resident claim over a streamed plan is refused by name (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dsv41_sched = @import("dsv41_sched.zig");
    const fx = try heldStq();
    const m = fx.model();
    defer m.serves_rows = false;
    var config = fx.xfm.config;
    config.expert_resident = false;
    const streamed = dsv41_sched.coolerRows(&config);
    try testing.expectEqual(@as(usize, 1), streamed.rows);
    try testing.expect(std.mem.indexOf(u8, streamed.why.?, "stream from SSD") != null);
    config.expert_resident = true;
    const resident = dsv41_sched.coolerRows(&config);
    try testing.expectEqual(m.maxJoinedRows(), resident.rows);
    try testing.expect(std.mem.indexOf(u8, resident.note.?, "exact arm") != null);
    try dsv41_serving.applyRows(m, 1, false);
    try testing.expect(!m.serves_rows);
    try expectError(error.Dsv41ResidencyMismatch, dsv41_serving.applyRows(m, resident.rows, false));
    try expectError(error.Dsv41RowsPastJoinCap, dsv41_serving.applyRows(m, resident.rows + 1, true));
    try testing.expect(!m.serves_rows);
    try testing.expect(fx.xfm.ownsModuleDecodeState());
    try dsv41_serving.applyRows(m, resident.rows, true);
    try testing.expect(m.serves_rows);
    // Joined, each slot runs a state of its own: the load is no longer one request at a time.
    try testing.expect(!fx.xfm.ownsModuleDecodeState());
}

test "dsv41 engine: the release's layout (FP8 trunk, MXFP4 experts) serves one row though its config claims every expert resident, and its model refuses rows by name (DSV41_TINY)" {
    try mlx.requireGpu();
    const dsv41_sched = @import("dsv41_sched.zig");
    const fx = try heldTiny();
    const m = fx.model();
    try testing.expect(m.onEngine());
    var config = fx.xfm.config;
    config.expert_resident = true;
    const rows = dsv41_sched.coolerRows(&config);
    try testing.expectEqual(@as(usize, 1), rows.rows);
    try testing.expect(std.mem.indexOf(u8, rows.why.?, "beside other rows") != null);
    try expectError(error.Dsv41RowsNotWidthExact, dsv41_serving.applyRows(m, 2, true));
    try testing.expect(!m.serves_rows);
}

test "dsv41 engine: the scheduler's batched tick joins the slots' requests, each row its solo step's bytes, and moves each slot's position (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const dsv41_model = @import("dsv41_model.zig");
    const sched = @import("../arch/sched.zig");
    const fx = try heldStq();
    const m = fx.model();
    // The load a fully resident plan makes: the config's Cooler rows and the model's joined rows.
    fx.xfm.config.expert_resident = true;
    defer fx.xfm.config.expert_resident = false;
    m.serves_rows = true;
    defer m.serves_rows = false;
    var buf: [40]u32 = undefined;
    const base = fx.prompt(&buf);
    const n = 3;
    const lens = [n]usize{ 9, 14, 19 };
    var prompts: [n][24]u32 = undefined;
    for (&prompts, 0..) |*pr, i| for (pr, 0..) |*t, j| {
        t.* = base[(j * (i + 3) + i) % base.len];
    };
    var solo: [n]dsv41_model.Request = @splat(.{});
    defer for (&solo) |*r| r.deinit();
    var joined: [n]dsv41_model.Request = @splat(.{});
    defer for (&joined) |*r| r.deinit();
    var caches: [n]trunk_mod.KVCache = undefined;
    var made: usize = 0;
    defer for (caches[0..made]) |*c| c.deinit();
    var offsets: [n]usize = @splat(0);
    var ctxs_buf: [n]trunk_mod.ForwardCtx = undefined;
    var ctxs: [n]*trunk_mod.ForwardCtx = undefined;
    var next: [n]u32 = undefined;
    for (0..n) |i| {
        caches[i] = try trunk_mod.KVCache.initWithConfig(a, m.cfg.layers, @import("../kv_quant.zig").KVQuantConfig.dense);
        made += 1;
        ctxs_buf[i] = fx.xfm.defaultCtx();
        ctxs_buf[i].cache = &caches[i];
        ctxs_buf[i].moe_seq_offset = &offsets[i];
        ctxs_buf[i].arch_ctx.dsv41.request = &joined[i];
        ctxs[i] = &ctxs_buf[i];
        // Not prefilled yet: the slot cannot join, and a group with it takes no arm.
        try testing.expect(!sched.readyToBatch(&fx.xfm, ctxs[i]));
        const p = prompts[i][0..lens[i]];
        _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, ctxs[i], p));
        try testing.expectEqual(lens[i], caches[i].step);
        try testing.expect(sched.readyToBatch(&fx.xfm, ctxs[i]));
        const l = try forwardOn(fx, &solo[i], p);
        defer _ = mlx.mlx_array_free(l);
        next[i] = try argmaxHost(&fx.xfm, l);
    }
    try testing.expect(sched.modelBatches(&fx.xfm));
    const arm = sched.batchArm(&fx.xfm, &ctxs).?;
    try testing.expect(!arm.moe_positions and arm.advances_offset);
    var slots: []*@import("../scheduler.zig").Slot = &.{};
    const rope: [n]u32 = @splat(0);
    const rows = try sched.batchedForward(undefined, a, &fx.xfm, &slots, &next, &ctxs, &rope, arm, null);
    defer {
        for (rows) |r| _ = mlx.mlx_array_free(r);
        a.free(rows);
    }
    try testing.expectEqual(@as(usize, n), rows.len);
    for (0..n) |i| {
        try testing.expectEqual(lens[i] + 1, caches[i].step);
        try testing.expectEqual(lens[i] + 1, joined[i].position());
        const one = try forwardOn(fx, &solo[i], next[i .. i + 1]);
        defer _ = mlx.mlx_array_free(one);
        var want: std.ArrayList(u8) = .empty;
        defer want.deinit(a);
        try logitBytes(a, &want, one);
        var got: std.ArrayList(u8) = .empty;
        defer got.deinit(a);
        try logitBytes(a, &got, rows[i]);
        try testing.expectEqualSlices(u8, want.items, got.items);
        try testing.expectEqualSlices(c_int, mlx.getShape(one), mlx.getShape(rows[i]));
    }
}

test "dsv41 engine: a slot whose prompt held an image joins the batched tick beside a text slot, each row its solo step's bytes (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const dsv41_model = @import("dsv41_model.zig");
    const sched = @import("../arch/sched.zig");
    const fx = try heldStq();
    const m = fx.model();
    var image = try ImageStandIn.give(a, fx);
    defer image.drop();
    try @import("dsv41_warm.zig").warmOwnImages(m);
    fx.xfm.config.expert_resident = true;
    defer fx.xfm.config.expert_resident = false;
    m.serves_rows = true;
    defer m.serves_rows = false;
    var buf: [40]u32 = undefined;
    const base = fx.prompt(&buf);
    // Slot 0: 40 rows whose rows 5..14 are the image's; slot 1: 23 rows of text.
    var with_image = base[0..40].*;
    for (with_image[5..15]) |*id| id.* = m.cfg.image_token_id;
    var text: [23]u32 = undefined;
    for (&text, 0..) |*t, j| t.* = base[(j * 3 + 1) % base.len];
    const prompts = [2][]const u32{ &with_image, &text };
    const n = 2;
    var solo: [n]dsv41_model.Request = @splat(.{});
    defer for (&solo) |*r| r.deinit();
    var joined: [n]dsv41_model.Request = @splat(.{});
    defer for (&joined) |*r| r.deinit();
    var caches: [2 * n]trunk_mod.KVCache = undefined;
    var made: usize = 0;
    defer for (caches[0..made]) |*c| c.deinit();
    var offsets: [2 * n]usize = @splat(0);
    var ctxs_buf: [n]trunk_mod.ForwardCtx = undefined;
    var ctxs: [n]*trunk_mod.ForwardCtx = undefined;
    var next: [n]u32 = undefined;
    for (0..n) |i| {
        // The same prefill on each request: the image's rows spliced in, in two chunks through the span.
        for ([_]*dsv41_model.Request{ &joined[i], &solo[i] }, 0..) |r, k| {
            caches[made] = try trunk_mod.KVCache.initWithConfig(a, m.cfg.layers, @import("../kv_quant.zig").KVQuantConfig.dense);
            var ctx = fx.xfm.defaultCtx();
            ctx.cache = &caches[made];
            ctx.moe_seq_offset = &offsets[made];
            made += 1;
            ctx.arch_ctx.dsv41.request = r;
            if (i == 0) ctx.vision_embeddings = image.rows;
            const p = prompts[i];
            const cut = 9;
            _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, p[0..cut]));
            ctx.vision_splice_offset += std.mem.count(u32, p[0..cut], &.{m.cfg.image_token_id});
            const l = try forwardIds(&fx.xfm, &ctx, p[cut..]);
            defer _ = mlx.mlx_array_free(l);
            if (k == 0) {
                next[i] = try argmaxHost(&fx.xfm, l);
                ctxs_buf[i] = ctx;
                ctxs_buf[i].vision_embeddings = null;
                ctxs[i] = &ctxs_buf[i];
            }
        }
    }
    var slots: []*@import("../scheduler.zig").Slot = &.{};
    const rope: [n]u32 = @splat(0);
    for (0..3) |_| {
        const arm = sched.batchArm(&fx.xfm, &ctxs).?;
        const rows = try sched.batchedForward(undefined, a, &fx.xfm, &slots, &next, &ctxs, &rope, arm, null);
        defer {
            for (rows) |r| _ = mlx.mlx_array_free(r);
            a.free(rows);
        }
        for (0..n) |i| {
            const one = try forwardOn(fx, &solo[i], next[i .. i + 1]);
            defer _ = mlx.mlx_array_free(one);
            var want: std.ArrayList(u8) = .empty;
            defer want.deinit(a);
            try logitBytes(a, &want, one);
            var got: std.ArrayList(u8) = .empty;
            defer got.deinit(a);
            try logitBytes(a, &got, rows[i]);
            try testing.expectEqualSlices(u8, want.items, got.items);
            next[i] = try argmaxHost(&fx.xfm, rows[i]);
        }
    }
    try testing.expectEqual(prompts[0].len + 3, joined[0].position());
    try testing.expectEqual(prompts[1].len + 3, joined[1].position());
}

test "dsv41 engine: consecutive low acceptance shortens the stage draft and a recovered round restores it (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const fx = try heldStqWarmed();
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var buf: [48]u32 = undefined;
    const prompt = fx.prompt(&buf)[0..40];
    const io = std.Io.Threaded.global_single_threaded.io();
    var serial: [18]u32 = undefined;
    {
        var plain = try prefill_job.initWithOptions(io, a, &fx.xfm, &tok, prompt, serial.len, .{ .temperature = 0 }, &.{}, .{ .drafter_enabled = true });
        defer plain.deinit(a);
        plain.drafter_diag = .{ .rows = 1 };
        for (&serial) |*t| {
            const round = (try spec_dispatch.nextDrafterRound(&plain, a)).?;
            defer a.free(round.tokens);
            t.* = round.tokens[0];
        }
    }
    try fx.xfm.resetCache();
    var gen = try prefill_job.initWithOptions(io, a, &fx.xfm, &tok, prompt, serial.len, .{ .temperature = 0 }, &.{}, .{ .drafter_enabled = true });
    defer gen.deinit(a);
    gen.drafter_copy = false;
    var offset: usize = 0;
    var full_dispatches: u64 = 0;
    const late = mlx.engine.latePipelines();
    for (0..3) |phase| {
        const policy = &gen.drafter_policy;
        if (phase == 1) for (0..3) |_| policy.observeRound(&.{ 0, 0, 0, 0 }, 2, 0, 6, 28);
        if (phase == 2) policy.observeRound(&.{ 0, 0 }, 3, 2, 6, 28);
        policy.resetGate();
        var meter = dsv41_dspark.RoundMeter.init(io);
        meter.fence_draft = true;
        const round = (try dsv41_dspark.measuredRound(&gen, a, &meter)).?;
        defer a.free(round.tokens);
        try testing.expectEqualSlices(u32, serial[offset..][0..round.tokens.len], round.tokens);
        offset += round.tokens.len;
        const dispatches = meter.part(.markov).dispatches;
        errdefer std.debug.print("draft phase {d}: Markov dispatches {d}, full {d}\n", .{ phase, dispatches, full_dispatches });
        try testing.expect(dispatches > 0);
        if (phase == 0) full_dispatches = dispatches;
        if (phase == 1) try testing.expect(dispatches < full_dispatches);
        if (phase == 2) try testing.expectEqual(full_dispatches, dispatches);
        try testing.expectEqual(late, mlx.engine.latePipelines());
    }
}

test "dsv41 engine: draftBatch matches solo draftMeasured bit-for-bit across ragged positions and widths (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dsv41_model = @import("dsv41_model.zig");
    const fx = try heldStqWarmed();
    const m = fx.model();
    if (m.dspark == null) return error.SkipZigTest;
    fx.xfm.config.expert_resident = true;
    defer fx.xfm.config.expert_resident = false;
    m.serves_rows = true;
    defer m.serves_rows = false;

    var buf: [48]u32 = undefined;
    const base = fx.prompt(&buf);
    const n = 8;
    const lens = [n]usize{ 9, 14, 19, 25, 11, 16, 21, 13 };
    var solo: [n]dsv41_model.Request = @splat(.{});
    defer for (&solo) |*r| r.deinit();
    var joined: [n]dsv41_model.Request = @splat(.{});
    defer for (&joined) |*r| r.deinit();
    var t1s: [n]u32 = undefined;
    for (0..n) |i| {
        var pr: [25]u32 = undefined;
        for (pr[0..lens[i]], 0..) |*t, j| t.* = base[(j * (i + 2) + i) % base.len];
        const l0 = try forwardOn(fx, &solo[i], pr[0..lens[i]]);
        defer _ = mlx.mlx_array_free(l0);
        const l1 = try forwardOn(fx, &joined[i], pr[0..lens[i]]);
        defer _ = mlx.mlx_array_free(l1);
        t1s[i] = try argmaxHost(&fx.xfm, l0);
    }

    const blk = m.cfg.dspark.block;
    const Case = struct { count: usize, widths: [n]u32 };
    const cases = [_]Case{
        .{ .count = 2, .widths = .{ 1, @min(blk, 2), 1, 1, 1, 1, 1, 1 } },
        .{ .count = 3, .widths = .{ @min(blk, 2), 1, blk, 1, 1, 1, 1, 1 } },
        .{ .count = 4, .widths = .{ 1, @min(blk, 2), @min(blk, 3), blk, 1, 1, 1, 1 } },
        .{ .count = 5, .widths = .{ 1, @min(blk, 2), 1, @min(blk, 2), 1, 1, 1, 1 } },
        .{ .count = 8, .widths = .{ 1, 1, 1, 1, 1, 1, 1, 1 } },
    };
    const late_before = mlx.engine.latePipelines();
    for (cases) |case| {
        var total_w: usize = 0;
        for (case.widths[0..case.count]) |w| total_w += w;
        if (total_w > m.servedJoinedRows()) continue;
        var reqs: [n]*dsv41_model.Request = undefined;
        for (0..case.count) |i| reqs[i] = &joined[i];
        var got: [n]dsv41_forward.Draft = undefined;
        var made: usize = 0;
        defer for (got[0..made]) |*d| d.deinit();
        try dsv41_serving.dsv41DraftBatch(&fx.xfm, reqs[0..case.count], t1s[0..case.count], case.widths[0..case.count], got[0..case.count], false);
        made = case.count;
        for (0..case.count) |i| {
            const scope = try dsv41_model.enterForward(m, &solo[i]);
            defer scope.endForward();
            const own = dsv41_model.ownBegin(m);
            defer dsv41_model.ownEnd(m, fx.xfm.s);
            _ = own;
            var want = try dsv41_forward.draftMeasured(m, t1s[i], .conf, case.widths[i], null);
            defer want.deinit();
            try testing.expectEqualSlices(u32, want.ids, got[i].ids);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want.conf), std.mem.sliceAsBytes(got[i].conf));
        }
    }
    try testing.expectEqual(late_before, mlx.engine.latePipelines());
}

test "dsv41 engine: grouped DSpark multi-row verify + finishVerifyJoined reproduces solo decode across partial acceptance, rollback, and mixed plain+drafting slots (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const dsv41_model = @import("dsv41_model.zig");
    const fx = try heldStqWarmed();
    const m = fx.model();
    if (m.dspark == null) return error.SkipZigTest;
    fx.xfm.config.expert_resident = true;
    defer fx.xfm.config.expert_resident = false;
    m.serves_rows = true;
    defer m.serves_rows = false;

    var buf: [48]u32 = undefined;
    const base = fx.prompt(&buf);
    const n = 3;
    const lens = [n]usize{ 9, 14, 19 };
    var solo: [n]dsv41_model.Request = @splat(.{});
    defer for (&solo) |*r| r.deinit();
    var joined: [n]dsv41_model.Request = @splat(.{});
    defer for (&joined) |*r| r.deinit();
    var next: [n]u32 = undefined;
    for (0..n) |i| {
        var pr: [19]u32 = undefined;
        for (pr[0..lens[i]], 0..) |*t, j| t.* = base[(j * (i + 3) + i) % base.len];
        const l0 = try forwardOn(fx, &solo[i], pr[0..lens[i]]);
        defer _ = mlx.mlx_array_free(l0);
        const l1 = try forwardOn(fx, &joined[i], pr[0..lens[i]]);
        defer _ = mlx.mlx_array_free(l1);
        next[i] = try argmaxHost(&fx.xfm, l0);
    }

    const Round = struct { widths: [n]usize, accept: [n]usize, drafting: [n]bool };
    const rounds = [_]Round{
        // All 3 drafting: 0-accept, partial-accept, full-accept.
        .{ .widths = .{ 3, 3, 3 }, .accept = .{ 0, 1, 2 }, .drafting = .{ true, true, true } },
        // All 3 drafting and keeping > 8 total rows (12 kept when maxJoinedRows() >= 12): pins exact projectRows
        // mode (sc.rows.exact and sc.rows.wide) in finishVerifyJoined instead of dropping onto sorted GEMM.
        .{ .widths = .{ 4, 4, 4 }, .accept = .{ 3, 3, 3 }, .drafting = .{ true, true, true } },
        // Mixed: slot 1 is plain (no verify snapshot), slots 0 & 2 draft at ragged widths.
        .{ .widths = .{ 4, 1, 3 }, .accept = .{ 2, 0, 1 }, .drafting = .{ true, false, true } },
        // Single drafting slot keeping 1 row beside 2 plain slots: pins n_drafting == 1 and exact 1-row commitMain.
        .{ .widths = .{ 2, 1, 1 }, .accept = .{ 0, 0, 0 }, .drafting = .{ true, false, false } },
        // Another drafting round after mixed rollback.
        .{ .widths = .{ 2, 3, 2 }, .accept = .{ 1, 0, 1 }, .drafting = .{ true, true, true } },
        // Final plain joined tick to confirm every slot's state matches solo after all rollbacks.
        .{ .widths = .{ 1, 1, 1 }, .accept = .{ 0, 0, 0 }, .drafting = .{ false, false, false } },
    };

    const late_before = mlx.engine.latePipelines();
    for (rounds, 0..) |rd, r_idx| {
        var round_rows: usize = 0;
        for (rd.widths) |w| round_rows += w;
        if (round_rows > m.exactVerifyRows()) continue;
        var ids_buf: [n][4]u32 = undefined;
        var draft_reqs: [n]*dsv41_model.Request = undefined;
        var draft_t1s: [n]u32 = undefined;
        var draft_w: [n]u32 = undefined;
        var draft_idx: [n]usize = undefined;
        var nd: usize = 0;
        for (0..n) |i| {
            if (rd.drafting[i]) {
                draft_reqs[nd] = &joined[i];
                draft_t1s[nd] = next[i];
                draft_w[nd] = @intCast(rd.widths[i] - 1);
                draft_idx[nd] = i;
                nd += 1;
            }
        }
        var drafts: [n]dsv41_forward.Draft = undefined;
        var d_made: usize = 0;
        defer for (drafts[0..d_made]) |*d| d.deinit();
        if (nd > 0) {
            try dsv41_serving.dsv41DraftBatch(&fx.xfm, draft_reqs[0..nd], draft_t1s[0..nd], draft_w[0..nd], drafts[0..nd], false);
            d_made = nd;
        }

        var segs: [n]dsv41_forward.Seg = undefined;
        var d_pos: usize = 0;
        for (0..n) |i| {
            if (rd.drafting[i]) {
                @memcpy(ids_buf[i][0..rd.widths[i]], drafts[d_pos].ids[0..rd.widths[i]]);
                try dsv41_forward.beginVerifyReq(m, &joined[i], rd.widths[i]);
                d_pos += 1;
            } else {
                ids_buf[i][0] = next[i];
            }
            segs[i] = .{ .request = &joined[i], .ids = ids_buf[i][0..rd.widths[i]] };
        }
        const out = try dsv41_serving.forwardRows(&fx.xfm, &segs);
        defer _ = mlx.mlx_array_free(out);
        var got_all: std.ArrayList(u8) = .empty;
        defer got_all.deinit(a);
        try logitBytes(a, &got_all, out);
        var total_rows: usize = 0;
        for (rd.widths) |w| total_rows += w;
        const row_bytes = got_all.items.len / total_rows;

        // Check every kept row's logits bit-for-bit against solo 1-row steps, and advance solo by the kept rows.
        var row_off: usize = 0;
        for (0..n) |i| {
            const keep = rd.accept[i] + 1;
            for (0..keep) |k| {
                const solo_row = try forwardOn(fx, &solo[i], ids_buf[i][k .. k + 1]);
                defer _ = mlx.mlx_array_free(solo_row);
                var want_b: std.ArrayList(u8) = .empty;
                defer want_b.deinit(a);
                try logitBytes(a, &want_b, solo_row);
                errdefer std.debug.print("round {d} slot {d} row k={d}/{d} pos={d}\n", .{ r_idx, i, k, rd.widths[i], solo[i].position() });
                try testing.expectEqualSlices(u8, want_b.items, got_all.items[(row_off + k) * row_bytes ..][0..row_bytes]);
                if (k + 1 == keep) next[i] = try argmaxHost(&fx.xfm, solo_row);
            }
            row_off += rd.widths[i];
        }

        if (nd > 0) {
            var accs: [n]usize = undefined;
            for (0..nd) |di| accs[di] = rd.accept[draft_idx[di]];
            try dsv41_serving.dsv41FinishGroupVerify(&fx.xfm, draft_reqs[0..nd], accs[0..nd], false);
        }
        // Positions AND next DSpark drafts must match solo identically after rollback + commitMain!
        for (0..n) |i| {
            try testing.expectEqual(solo[i].position(), joined[i].position());
            const sc_s = try dsv41_model.enterForward(m, &solo[i]);
            _ = dsv41_model.ownBegin(m);
            var ds_solo = try dsv41_forward.draftMeasured(m, next[i], .conf, 2, null);
            dsv41_model.ownEnd(m, fx.xfm.s);
            sc_s.endForward();
            defer ds_solo.deinit();
            const sc_j = try dsv41_model.enterForward(m, &joined[i]);
            _ = dsv41_model.ownBegin(m);
            var ds_join = try dsv41_forward.draftMeasured(m, next[i], .conf, 2, null);
            dsv41_model.ownEnd(m, fx.xfm.s);
            sc_j.endForward();
            defer ds_join.deinit();
            try testing.expectEqualSlices(u32, ds_solo.ids, ds_join.ids);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ds_solo.conf), std.mem.sliceAsBytes(ds_join.conf));
        }
    }
    // Off-NAX SIMD (`exactVerifyRows() == 8 < maxJoinedRows() == 16`): also exercise 9-row and 12-row `ROWS_SMAT`
    // grouped verify + finishVerifyJoined on fresh requests, verifying exact positions, 0 late pipelines, and high cosine.
    if (m.maxJoinedRows() > m.exactVerifyRows() and !@import("sushi_exl3").kernels.gemmNaxOn()) {
        var solo_smat: [n]dsv41_model.Request = @splat(.{});
        defer for (&solo_smat) |*r| r.deinit();
        var join_smat: [n]dsv41_model.Request = @splat(.{});
        defer for (&join_smat) |*r| r.deinit();
        var next_smat: [n]u32 = undefined;
        for (0..n) |i| {
            var pr: [19]u32 = undefined;
            for (pr[0..lens[i]], 0..) |*t, j| t.* = base[(j * (i + 3) + i) % base.len];
            const l0 = try forwardOn(fx, &solo_smat[i], pr[0..lens[i]]);
            defer _ = mlx.mlx_array_free(l0);
            const l1 = try forwardOn(fx, &join_smat[i], pr[0..lens[i]]);
            defer _ = mlx.mlx_array_free(l1);
            next_smat[i] = try argmaxHost(&fx.xfm, l0);
        }
        for (rounds[0..2]) |rd| {
            var round_rows: usize = 0;
            for (rd.widths) |w| round_rows += w;
            if (round_rows > m.maxJoinedRows()) continue;
            var ids_buf: [n][4]u32 = undefined;
            var draft_reqs: [n]*dsv41_model.Request = undefined;
            var draft_w: [n]u32 = undefined;
            for (0..n) |i| {
                draft_reqs[i] = &join_smat[i];
                draft_w[i] = @intCast(rd.widths[i] - 1);
            }
            var drafts: [n]dsv41_forward.Draft = undefined;
            try dsv41_serving.dsv41DraftBatch(&fx.xfm, &draft_reqs, &next_smat, &draft_w, &drafts, false);
            defer for (&drafts) |*d| d.deinit();
            var segs: [n]dsv41_forward.Seg = undefined;
            for (0..n) |i| {
                @memcpy(ids_buf[i][0..rd.widths[i]], drafts[i].ids[0..rd.widths[i]]);
                try dsv41_forward.beginVerifyReq(m, &join_smat[i], rd.widths[i]);
                segs[i] = .{ .request = &join_smat[i], .ids = ids_buf[i][0..rd.widths[i]] };
            }
            const out = try dsv41_serving.forwardRows(&fx.xfm, &segs);
            defer _ = mlx.mlx_array_free(out);
            var got_all: std.ArrayList(u8) = .empty;
            defer got_all.deinit(a);
            try logitBytes(a, &got_all, out);
            const row_bytes = got_all.items.len / round_rows;
            var row_off: usize = 0;
            for (0..n) |i| {
                const keep = rd.accept[i] + 1;
                for (0..keep) |k| {
                    const solo_row = try forwardOn(fx, &solo_smat[i], ids_buf[i][k .. k + 1]);
                    defer _ = mlx.mlx_array_free(solo_row);
                    var want_b: std.ArrayList(u8) = .empty;
                    defer want_b.deinit(a);
                    try logitBytes(a, &want_b, solo_row);
                    try expectLogitBytesClose(mlx.mlx_array_dtype(solo_row), want_b.items, got_all.items[(row_off + k) * row_bytes ..][0..row_bytes]);
                    if (k + 1 == keep) next_smat[i] = try argmaxHost(&fx.xfm, solo_row);
                }
                row_off += rd.widths[i];
            }
            try dsv41_serving.dsv41FinishGroupVerify(&fx.xfm, &draft_reqs, &rd.accept, false);
            for (0..n) |i| try testing.expectEqual(solo_smat[i].position(), join_smat[i].position());
        }
    }
    try testing.expectEqual(late_before, mlx.engine.latePipelines());
}

test "dsv41 engine: the release's layout (FP8 trunk, MXFP4 experts) on Sushi Cooler gives the same logits and DSpark tokens at each round-width mix, every expert cached or read at each forward (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const small = 3 * 8 * try @import("../expert_plan.zig").mxfp4ExpertBytes(128, 128);
    const modes = [_]?DrafterDiag{ .{ .rows = 1 }, .{ .rows = 3 }, .sweep };
    var buf: [48]u32 = undefined;
    var want_logits: std.ArrayList(u8) = .empty;
    defer want_logits.deinit(a);
    var want_tokens: [modes.len]std.ArrayList(u32) = @splat(.empty);
    defer for (&want_tokens) |*t| t.deinit(a);
    {
        const ref = try heldTiny();
        try testing.expect(ref.model().onEngine());
        want_logits = try shortPrefillBytes(a, &ref.xfm, ref.prompt(&buf), 30, 4, 3);
        for (modes, &want_tokens) |mode, *t| t.* = try dsparkTokens(a, ref, ref.prompt(&buf)[0..20], 12, mode);
    }
    var fx: EngineFixture = undefined;
    try fx.openSized(dir, null, small);
    defer fx.deinit();
    try testing.expect(fx.model().onEngine());
    var got = try shortPrefillBytes(a, &fx.xfm, fx.prompt(&buf), 30, 4, 3);
    defer got.deinit(a);
    try testing.expectEqualSlices(u8, want_logits.items, got.items);
    for (modes, want_tokens) |mode, want| {
        var tokens = try dsparkTokens(a, &fx, fx.prompt(&buf)[0..20], 12, mode);
        defer tokens.deinit(a);
        try testing.expectEqualSlices(u32, want.items, tokens.items);
    }
}

test "dsv41 generator: DSpark rounds through the Generator keep the budget, the stats and the first token (DSV41_TINY)" {
    try mlx.requireGpu();
    const hfx = try heldTiny();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const ids = hfx.ids;
    const xfm = &hfx.xfm;
    try testing.expect(dsv41_state.modelOf(xfm).?.dspark != null and xfm.moduleStateSpecRollback());
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const greedy = SamplingParams{ .temperature = 0.0 };
    const prompt = ids[0..16];
    const want: u32 = 8;

    var serial: std.ArrayList(u32) = .empty;
    defer serial.deinit(a);
    {
        var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, want, greedy, &.{}, .{ .skip_lazy_preforward = true });
        defer gen.deinit(a);
        while (try gen.next(a)) |t| try serial.append(a, t);
    }
    try testing.expectEqual(@as(usize, want), serial.items.len);
    try xfm.resetCache();

    var spec: std.ArrayList(u32) = .empty;
    defer spec.deinit(a);
    var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, want, greedy, &.{}, .{ .drafter_enabled = true });
    defer gen.deinit(a);
    try testing.expect(gen.drafter_on);
    var accepted_sum: u64 = 0;
    while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
        defer a.free(r.tokens);
        try testing.expectEqual(@as(usize, r.accepted_tokens) + 1, r.tokens.len);
        accepted_sum += r.accepted_tokens;
        try spec.appendSlice(a, r.tokens);
    }
    // The bf16 span rows and the one-row decode round differently, so a near-tie may break either way: byte
    // identity with serial is pinned on the exact stream in dsv41_model.zig and on a real pack by the live check.
    try testing.expectEqual(serial.items.len, spec.items.len);
    try testing.expectEqual(serial.items[0], spec.items[0]);
    try testing.expect(gen.drafter_stats.rounds > 0);
    try testing.expectEqual(accepted_sum, gen.drafter_stats.accepted);
    try testing.expect(gen.drafter_stats.accepted <= gen.drafter_stats.drafted);
    try testing.expectEqualStrings("length", gen.finish_reason);

    // A forced verify width keeps the budget and the first token; one row is the serial decode step itself.
    for ([_]u8{ 1, 6 }) |width| {
        try xfm.resetCache();
        var w = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, want, greedy, &.{}, .{ .drafter_enabled = true });
        defer w.deinit(a);
        w.drafter_diag = .{ .rows = width };
        var got: std.ArrayList(u32) = .empty;
        defer got.deinit(a);
        while (try spec_dispatch.nextDrafterRound(&w, a)) |r| {
            defer a.free(r.tokens);
            try testing.expect(r.tokens.len <= width);
            try got.appendSlice(a, r.tokens);
        }
        try testing.expectEqual(serial.items.len, got.items.len);
        try testing.expectEqual(serial.items[0], got.items[0]);
        try testing.expect(w.drafter_stats.drafted <= w.drafter_stats.rounds * (width - 1));
        if (width == 1) try testing.expectEqualSlices(u32, serial.items, got.items);
    }

    // `--mtp-min-depth` / `--mtp-max-depth` set the width a DSpark request may verify: depth + 1 rows.
    {
        const saved = depth_bounds.active;
        defer depth_bounds.active = saved;
        depth_bounds.active = .{ .min = 2, .max = 2 };
        try xfm.resetCache();
        var pin = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, want, greedy, &.{}, .{ .drafter_enabled = true });
        defer pin.deinit(a);
        try testing.expectEqual(@as(u32, 3), pin.drafter_policy.range.min_rows);
        try testing.expectEqual(@as(u32, 3), pin.drafter_policy.range.max_rows);
        while (try spec_dispatch.nextDrafterRound(&pin, a)) |r| a.free(r.tokens);
        try testing.expect(pin.drafter_stats.rounds > 0);
        // Only the closing round, cut to the tokens the budget still allows, may verify fewer rows.
        try testing.expect(pin.drafter_stats.plain <= 1);
        for (pin.drafter_stats.rows_hist, 0..) |n, rows| if (rows > 3) try testing.expectEqual(@as(u32, 0), n);
        depth_bounds.active = .{ .max = 1 };
        try xfm.resetCache();
        var cap = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, want, greedy, &.{}, .{ .drafter_enabled = true });
        defer cap.deinit(a);
        while (try spec_dispatch.nextDrafterRound(&cap, a)) |r| a.free(r.tokens);
        try testing.expect(cap.drafter_stats.drafted <= cap.drafter_stats.rounds);
    }

    // A repeat penalty shifts the verify rows by the ids before them, as a serial tick does: no id repeats.
    const penalized_params = SamplingParams{ .temperature = 0.0, .repeat_penalty = 10.0 };
    var distinct: [2]std.ArrayList(u32) = .{ .empty, .empty };
    defer for (&distinct) |*r| r.deinit(a);
    {
        try xfm.resetCache();
        var g = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, want, penalized_params, &.{}, .{ .skip_lazy_preforward = true });
        defer g.deinit(a);
        while (try g.next(a)) |t| try distinct[0].append(a, t);
        try xfm.resetCache();
        var d = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, want, penalized_params, &.{}, .{ .drafter_enabled = true });
        defer d.deinit(a);
        try testing.expect(d.drafter_on);
        while (try spec_dispatch.nextDrafterRound(&d, a)) |r| {
            defer a.free(r.tokens);
            try distinct[1].appendSlice(a, r.tokens);
        }
        try testing.expect(d.drafter_stats.rounds > 0);
    }
    for (distinct) |list| {
        try testing.expectEqual(@as(usize, want), list.items.len);
        for (list.items, 0..) |t, i| try testing.expect(std.mem.indexOfScalar(u32, list.items[0..i], t) == null);
    }

    // One verified row of a sampled request draws its pending token from the filtered row, not a placeholder.
    var single: std.ArrayList(u32) = .empty;
    defer single.deinit(a);
    {
        try xfm.resetCache();
        var one = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, want, .{ .temperature = 0.8, .seed = 7 }, &.{}, .{ .drafter_enabled = true });
        defer one.deinit(a);
        try testing.expect(one.drafter_on);
        one.drafter_diag = .{ .rows = 1 };
        while (try spec_dispatch.nextDrafterRound(&one, a)) |r| {
            defer a.free(r.tokens);
            try single.appendSlice(a, r.tokens);
        }
    }
    try testing.expectEqual(@as(usize, want), single.items.len);
    try testing.expect(std.mem.count(u32, single.items, &.{single.items[1]}) < want - 1);
}

test "dsv41 generator: copy rounds keep greedy text the serial decode's, whole or partly wrong copies alike (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const hfx = try heldStq();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const ids = hfx.ids;
    const xfm = &hfx.xfm;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const greedy = SamplingParams{ .temperature = 0.0 };
    const prompt = ids[0..30];
    const want: u32 = 40;

    // One row a round is the serial decode, which exact DSpark rounds reproduce at every width.
    var serial: std.ArrayList(u32) = .empty;
    defer serial.deinit(a);
    {
        try xfm.resetCache();
        var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, want, greedy, &.{}, .{ .drafter_enabled = true });
        defer gen.deinit(a);
        gen.drafter_diag = .{ .rows = 1 };
        while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
            defer a.free(r.tokens);
            try serial.appendSlice(a, r.tokens);
        }
    }
    try testing.expectEqual(@as(usize, want), serial.items.len);

    // Copy rounds keep to the widest verify whose rows are the serial step's (`Model.exactVerifyRows`).
    // The lookup context is the prompt, the output the model is about to write, and the prompt again: the generated
    // tail then matches the output's start, and the copy is the model's own continuation. `wrong_every` spoils drafts.
    const Case = struct { spoil: usize, suffix: ?usize = null, kept: f32 = 5, whole: u8 = 0, agrees: ?usize = null, first_drafts: ?u32 = null };
    for ([_]Case{
        .{ .spoil = 0 },
        .{ .spoil = 7, .suffix = 4, .agrees = 6, .first_drafts = 6 },
        .{ .spoil = 7, .suffix = 4, .agrees = 3, .first_drafts = 0 },
        .{ .spoil = 11 },
        .{ .spoil = 7, .suffix = 22, .whole = 2, .first_drafts = 7 },
        .{ .spoil = 7, .suffix = 18, .agrees = 3, .first_drafts = 0 },
        .{ .spoil = 11, .kept = 0, .first_drafts = 2 },
        .{ .spoil = 7, .suffix = 6, .first_drafts = 0 },
    }) |case| {
        const wrong_every = case.spoil;
        const segment = prompt.len + serial.items.len;
        const ctx = try a.alloc(u32, prompt.len + segment * @as(usize, if (case.agrees == null) 1 else 2));
        defer a.free(ctx);
        @memcpy(ctx[0..prompt.len], prompt);
        @memcpy(ctx[prompt.len..][0..serial.items.len], serial.items);
        if (wrong_every > 0) {
            ctx[prompt.len + 2] +%= 1;
            var i: usize = wrong_every;
            while (i < serial.items.len) : (i += wrong_every) ctx[prompt.len + i] +%= 1;
        }
        if (case.suffix) |suffix| ctx[prompt.len - suffix] +%= 1;
        if (case.agrees) |n| {
            @memcpy(ctx[segment..][0..segment], ctx[0..segment]);
            ctx[segment + prompt.len + n + 1] +%= 1;
        }
        @memcpy(ctx[ctx.len - prompt.len ..], prompt);
        try xfm.resetCache();
        var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, want, greedy, &.{}, .{ .drafter_enabled = true, .lookup_prompt = ctx });
        defer gen.deinit(a);
        gen.drafter_copy = true;
        gen.drafter_copy_backoff.kept = case.kept;
        gen.drafter_copy_backoff.whole = case.whole;
        var got: std.ArrayList(u32) = .empty;
        defer got.deinit(a);
        while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
            defer a.free(r.tokens);
            if (got.items.len == 0) if (case.first_drafts) |n| {
                try testing.expectEqual(@as(u32, @intFromBool(n > 0)), gen.drafter_stats.copy_rounds);
                try testing.expectEqual(n, gen.drafter_stats.copy_drafted);
                if (n > 0) try testing.expectEqual(@as(u32, 1), r.accepted_tokens);
            };
            try got.appendSlice(a, r.tokens);
        }
        try testing.expectEqualSlices(u32, serial.items, got.items);
        const st = gen.drafter_stats;
        if (case.suffix == null) try testing.expect(st.copy_rounds > 0);
        try testing.expect(st.copy_accepted <= st.copy_drafted);
        try testing.expect(wrong_every > 0 or st.copy_accepted == st.copy_drafted);
        if (case.suffix == null) try testing.expect(wrong_every == 0 or st.copy_accepted < st.copy_drafted);
        // A copy that keeps landing whole widens to the widest verify whose rows are the serial step's.
        const widest = dsv41_state.modelOf(xfm).?.exactVerifyRows();
        var at_widest: u32 = 0;
        for (st.rows_hist[widest..]) |n| at_widest += n;
        try testing.expect(wrong_every > 0 or at_widest > 0);
        for (st.rows_hist[widest + 1 ..]) |n| try testing.expectEqual(@as(u32, 0), n);
    }
}

test "dsv41 engine: a seeded sampled DSpark request under a suppress mask repeats at every round-width mix on the engine of our own (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const want: u32 = 24;
    const fx = try heldStq();
    const m = fx.model();
    try testing.expect(m.dspark != null and m.onEngine());
    // Every seventh id suppressed: the mask is the model's own array, which the engine imports.
    const vocab: usize = m.cfg.vocab;
    const flags = try a.alloc(bool, vocab);
    defer a.free(flags);
    for (flags, 0..) |*f, id| f.* = id % 7 == 0;
    const mask = mlx.mlx_array_new_data(flags.ptr, &[_]c_int{@intCast(vocab)}, 1, .bool_);
    defer _ = mlx.mlx_array_free(mask);
    // A seeded draw is keyed by its position, so every round mix says the same tokens.
    var first: std.ArrayList(u32) = .empty;
    defer first.deinit(a);
    for ([_]?DrafterDiag{ .{ .rows = 1 }, .sweep, null }, 0..) |mode, i| {
        try fx.xfm.resetCache();
        var gen = try prefill_job.initWithOptions(io, a, &fx.xfm, &tok, fx.ids[0..30], want, .{ .temperature = 0.8, .top_k = 40, .top_p = 0.95, .seed = 7 }, &.{}, .{ .drafter_enabled = true });
        defer gen.deinit(a);
        gen.sampling.suppress_mask = mask;
        if (mode) |d| gen.drafter_diag = d;
        var got: std.ArrayList(u32) = .empty;
        defer got.deinit(a);
        while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
            defer a.free(r.tokens);
            try got.appendSlice(a, r.tokens);
        }
        try testing.expectEqual(@as(usize, want), got.items.len);
        if (i == 0) try first.appendSlice(a, got.items) else try testing.expectEqualSlices(u32, first.items, got.items);
    }
}

test "dsv41 generator: a DSpark round ends right behind the id it is told to, at any verify width, with the state standing there (DSV41_TINY)" {
    try mlx.requireGpu();
    const hfx = try heldTiny();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const ids = hfx.ids;
    const xfm = &hfx.xfm;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const greedy = SamplingParams{ .temperature = 0.0 };
    const prompt = ids[0..17];
    const want: u32 = 13;

    for ([_]u8{ 2, 6 }) |width| {
        var plain: std.ArrayList(u32) = .empty;
        defer plain.deinit(a);
        try xfm.resetCache();
        {
            var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, want, greedy, &.{}, .{ .drafter_enabled = true });
            defer gen.deinit(a);
            gen.drafter_diag = .{ .rows = width };
            while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
                defer a.free(r.tokens);
                try plain.appendSlice(a, r.tokens);
            }
        }
        const end_id = plain.items[9];
        try xfm.resetCache();
        var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, want, greedy, &.{}, .{ .drafter_enabled = true });
        defer gen.deinit(a);
        gen.drafter_diag = .{ .rows = width };
        gen.drafter_round_ends_at = end_id;
        var total: usize = 0;
        var ended_rounds: usize = 0;
        while (true) {
            const armed = gen.drafter_round_ends_at != null;
            const r = (try spec_dispatch.nextDrafterRound(&gen, a)) orelse break;
            defer a.free(r.tokens);
            total += r.tokens.len;
            // No round runs past the id, and the state stands on the committed tokens, so a restore point can be taken there.
            if (armed) if (std.mem.indexOfScalar(u32, r.tokens, end_id)) |at| {
                try testing.expectEqual(r.tokens.len - 1, at);
                var cp = try dsv41_prefix.capture(a, dsv41_state.modelOf(xfm).?, prompt.len + total);
                cp.deinit(a);
                ended_rounds += 1;
                gen.drafter_round_ends_at = null;
            };
        }
        try testing.expectEqual(@as(usize, 1), ended_rounds);
        try testing.expectEqual(@as(usize, want), total);
    }
}

test "dsv41 generator: a DSpark round verifies an end-of-turn draft and nothing past it, with the state standing behind the reply (DSV41_TINY)" {
    try mlx.requireGpu();
    const hfx = try heldTiny();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const ids = hfx.ids;
    const xfm = &hfx.xfm;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const greedy = SamplingParams{ .temperature = 0.0 };
    const prompt = ids[0..30];
    const want: u32 = 30;

    for ([_]u8{6}) |width| {
        try xfm.resetCache();
        // The end-of-turn id is read through this slice, so the test names it one round ahead: that round's first draft.
        var eos = [_]u32{std.math.maxInt(u32)};
        var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, want, greedy, &eos, .{ .drafter_enabled = true });
        defer gen.deinit(a);
        gen.drafter_diag = .{ .rows = width };
        var total: usize = 0;
        errdefer std.debug.print("[end-draft] width {d}: {d} tokens in, end id {d}\n", .{ width, total, eos[0] });
        for (0..2) |_| {
            const r = (try spec_dispatch.nextDrafterRound(&gen, a)) orelse return error.TurnEndedEarly;
            defer a.free(r.tokens);
            total += r.tokens.len;
        }
        {
            var block = try draftOnDefault(xfm, gen.next_token_id);
            defer block.deinit();
            try testing.expect(block.ids.len >= 3 and block.ids[1] != block.ids[0]);
            eos[0] = block.ids[1];
        }
        const drafted = gen.drafter_stats.drafted;
        const r = (try spec_dispatch.nextDrafterRound(&gen, a)) orelse return error.TurnEndedEarly;
        defer a.free(r.tokens);
        total += r.tokens.len;
        // The round verified the end-of-turn draft and no row past it, so the state stands on what it committed.
        try testing.expectEqual(drafted + 1, gen.drafter_stats.drafted);
        if (std.mem.indexOfScalar(u32, r.tokens, eos[0])) |at| try testing.expectEqual(r.tokens.len - 1, at);
        var cp = try dsv41_prefix.capture(a, dsv41_state.modelOf(xfm).?, prompt.len + total);
        cp.deinit(a);
    }
}

test "dsv41 generator: serial decode serves sampling and penalties, one request after another (DSV41_TINY)" {
    try mlx.requireGpu();
    const hfx = try heldTiny();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const ids = hfx.ids;
    const xfm = &hfx.xfm;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const prompt = ids[0..20];
    const cases = [_]struct { sampling: SamplingParams, want: u32 = 6, cross_clear: bool = false }{
        .{ .sampling = .{ .temperature = 0.8, .top_p = 0.9, .top_k = 20, .seed = 5 } },
        .{ .sampling = .{ .temperature = 0.8, .repeat_penalty = 1.3, .presence_penalty = 0.5, .seed = 5 } },
        .{ .sampling = .{ .temperature = 0.0 }, .want = 6, .cross_clear = true },
        .{ .sampling = .{ .temperature = 0.0, .presence_penalty = 0.5 } },
    };
    for (cases) |c| {
        var runs: [2]std.ArrayList(u32) = .{ .empty, .empty };
        defer for (&runs) |*r| r.deinit(a);
        for (&runs) |*out| {
            try xfm.resetCache();
            const max_tok: u32 = if (c.cross_clear) CACHE_CLEAR_INTERVAL + 2 else c.want;
            var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, max_tok, c.sampling, &.{}, .{ .skip_lazy_preforward = true });
            defer gen.deinit(a);
            if (c.cross_clear) gen.step = CACHE_CLEAR_INTERVAL + 2 - c.want;
            while (try gen.next(a)) |t| try out.append(a, t);
            if (c.cross_clear) try testing.expect(gen.last_cache_clear_step > 0);
        }
        try testing.expectEqual(@as(usize, c.want), runs[0].items.len);
        try testing.expectEqualSlices(u32, runs[0].items, runs[1].items);
    }
}

test "dsv41 engine: a forward through the Trunk while a verify is open runs on the engine, with no op on MLX (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dsv41_model = @import("dsv41_model.zig");
    const fx = try heldStq();
    const m = fx.model();
    var buf: [48]u32 = undefined;
    const prompt = fx.prompt(&buf);
    try fx.xfm.resetCache();
    var ctx = fx.xfm.defaultCtx();
    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, prompt[0..30]));
    const rows = try dsv41_serving.dsv41VerifyImpl(&fx.xfm, &ctx, prompt[30..33]);
    try mlx.check(mlx.mlx_array_eval(rows));
    _ = mlx.mlx_array_free(rows);
    ctx.cache.step = (try dsv41_model.ensureState(m)).n;
    const ops = mlx.engine.mlx_ops;
    const lg = try forwardIds(&fx.xfm, &ctx, prompt[33..34]);
    defer _ = mlx.mlx_array_free(lg);
    try mlx.check(mlx.mlx_array_eval(lg));
    try testing.expectEqual(ops, mlx.engine.mlx_ops);
}

test "dsv41 serving: a live point the SSD tier dropped after it was flushed is written again at the next flush (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = testing.io;
    const fx = try heldStq();
    const m = fx.model();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var hc = try coolerTier(fx, base);
    defer hc.deinit();
    // A prompt end off the tier's 128-token grid: only the live record holds that point until a flush.
    var buf: [520]u32 = undefined;
    const prompt = fx.prompt(&buf);
    const point = prompt.len;
    try fx.xfm.resetCache();
    var ctx = fx.xfm.defaultCtx();
    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, prompt));
    ctx.cache.step = point;
    {
        var cp = try dsv41_prefix.capture(a, m, point);
        defer cp.deinit(a);
        try dsv41_prefix.liveOf(&hc).keep(a, m, &cp, null);
    }
    const Tier = struct {
        fn holds(t: *@import("../prefix_cache.zig").HotPrefixCache, pos: usize) bool {
            for (t.disk.?.entries.items) |*e| if (std.mem.indexOfScalar(u32, e.ssm_positions, @intCast(pos)) != null) return true;
            return false;
        }
    };
    try testing.expect(try dsv41_prefix.publishLiveDsv41(&hc, m, prompt, false, .{}, ctx.cache.config));
    dsv41_prefix.flushLiveDsv41(&hc, m, "idle");
    hc.disk.?.drainWriter();
    try testing.expect(Tier.holds(&hc, point));
    try testing.expect(!try dsv41_prefix.publishLiveDsv41(&hc, m, prompt, false, .{}, ctx.cache.config));

    // The tier drops the entry without a word to the record (here an admin cache clear).
    hc.clearDisk();
    try testing.expect(!Tier.holds(&hc, point));
    try testing.expect(try dsv41_prefix.publishLiveDsv41(&hc, m, prompt, false, .{}, ctx.cache.config));
    dsv41_prefix.flushLiveDsv41(&hc, m, "idle");
    hc.disk.?.drainWriter();
    try testing.expect(Tier.holds(&hc, point));
    try testing.expect(!mlx.errorPending());
}

test "dsv41 engine: a write-through or a restore that fails and is handled leaves no error latched for the next request (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = testing.io;
    const fx = try heldStq();
    defer mlx.engine.fault.disarm();
    const m = fx.model();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var buf: [600]u32 = undefined;
    const prompt = fx.prompt(&buf);
    const point = 512;
    var hc = try coolerTier(fx, base);
    defer hc.deinit();
    try fx.xfm.resetCache();
    // Exercise the marker allocation failure explicitly, even on the state-only Cooler route.
    hc.disk.?.points_hold_state = false;
    var slot = try trunk_mod.KVCache.initWithConfig(a, m.cfg.layers, fx.xfm.cache.config);
    defer slot.deinit();
    var ctx = fx.xfm.defaultCtx();
    ctx.cache = &slot;
    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, prompt[0..point]));
    ctx.cache.step = point;
    // The write-through's rows are refused: it says so in the log and the request goes on.
    {
        var cps = [1]trunk_mod.SSMCheckpoint{(try dsv41_prefix.captureCheckpoint(a, &fx.xfm, &ctx, point, true)).?};
        defer cps[0].deinit(a);
        mlx.engine.fault.arm(1);
        dsv41_prefix.writeThroughDsv41(&hc, m, ctx.cache, prompt[0..point], false, .{}, &cps, .chunk);
        mlx.engine.fault.disarm();
        try testing.expectEqual(@as(usize, 0), hc.disk.?.entryCount());
        try testing.expect(!mlx.errorPending());
    }
    // A point on SSD, then restores that are refused at one buffer after another: each falls back or serves, none
    // leaves the latch set, and none costs the entry (a refusal for memory says nothing of its files).
    {
        const cps = try a.alloc(trunk_mod.SSMCheckpoint, 1);
        cps[0] = (try dsv41_prefix.captureCheckpoint(a, &fx.xfm, &ctx, point, true)).?;
        dsv41_prefix.writeThroughDsv41(&hc, m, ctx.cache, prompt[0..point], false, .{}, cps, .chunk);
        try dsv41_prefix.markRows(ctx.cache, @import("dsv41_model.zig").stateStream(m));
        _ = try hc.commitWithState(ctx.cache, prompt[0..point], false, 0, cps, null, null);
        hc.flushPendingDisk(fx.xfm.s);
        hc.disk.?.drainWriter();
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    }
    const Restore = struct {
        fx: *EngineFixture,
        hc: *@import("../prefix_cache.zig").HotPrefixCache,
        prompt: []const u32,
        fn go(q: @This()) anyerror!usize {
            try q.fx.xfm.resetCache();
            var cold = try trunk_mod.KVCache.initWithConfig(testing.allocator, q.fx.model().cfg.layers, q.fx.xfm.cache.config);
            defer cold.deinit();
            var moe: usize = 0;
            return (try dsv41_prefix.lookupAndRestoreDsv41(q.hc, &cold, &moe, q.fx.model(), q.fx.xfm.s, q.prompt, false, 0, null, &.{}, null, false)).matched;
        }
        fn run(q: @This()) anyerror!void {
            _ = try go(q);
        }
    };
    const restore: Restore = .{ .fx = fx, .hc = &hc, .prompt = prompt };
    // Each pool-buffer site the restore reaches, refused at its first ask: one refusal per unwinding.
    const sites = &mlx.engine.fault.sites;
    sites.lasts = false;
    const points = blk: {
        defer sites.* = .{};
        break :blk try mlx.sweepSites(a, sites, restore, Restore.run);
    };
    defer a.free(points);
    for (points) |pt| {
        mlx.engine.fault.armAt(pt);
        const res = restore.go();
        mlx.engine.fault.disarm();
        _ = res catch {
            var msg: [300]u8 = undefined;
            _ = mlx.takeError(&msg);
            continue;
        };
        try testing.expect(!mlx.errorPending());
    }
    // The point still serves after every failure before it.
    try testing.expectEqual(@as(usize, point), try restore.go());
    try testing.expect(!mlx.errorPending());
}

test "dsv41 engine: a Cooler load writes a restore point to the SSD tier and restores it, byte for byte, with nothing asked of MLX (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = testing.io;
    const fx = try heldStq();
    const m = fx.model();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var buf: [600]u32 = undefined;
    const prompt = fx.prompt(&buf);
    const point = 512;

    var asked: [2]Asked = undefined;
    // The state at the point as an owned copy, for the bytes the restore must give back.
    var want: trunk_mod.SSMCheckpoint = undefined;
    var wanted = false;
    defer if (wanted) want.deinit(a);
    {
        var hc = try coolerTier(fx, base);
        defer hc.deinit();
        try fx.xfm.resetCache();
        var ctx = fx.xfm.defaultCtx();
        _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, prompt[0..point]));
        ctx.cache.step = point;
        want = try dsv41_prefix.capture(a, m, point);
        wanted = true;
        var c = try Census.begin();
        errdefer c.names.deinit(a);
        const cps = try a.alloc(trunk_mod.SSMCheckpoint, 1);
        cps[0] = (try dsv41_prefix.captureCheckpoint(a, &fx.xfm, &fx.xfm.defaultCtx(), point, true)).?;
        dsv41_prefix.writeThroughDsv41(&hc, m, ctx.cache, prompt[0..point], false, .{}, cps, .chunk);
        try testing.expect(cps[0].isReleased());
        try testing.expect(hc.disk.?.points_hold_state);
        _ = try hc.commitWithState(ctx.cache, prompt[0..point], false, 0, cps, null, null);
        hc.flushPendingDisk(fx.xfm.s);
        hc.disk.?.drainWriter();
        asked[0] = try c.end("a 512-row restore point written to the SSD tier");
        try testing.expectEqual(@as(u64, 0), hc.disk.?.writeErrors());
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    }
    {
        var hc = try coolerTier(fx, base);
        defer hc.deinit();
        try fx.xfm.resetCache();
        const ctx = fx.xfm.defaultCtx();
        var moe: usize = 0;
        var c = try Census.begin();
        errdefer c.names.deinit(a);
        const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, ctx.cache, &moe, m, fx.xfm.s, prompt, false, 0, null, &.{}, null, false);
        asked[1] = try c.end("the point restored from the SSD tier");
        try testing.expectEqual(@as(usize, point), res.matched);
        var got = try dsv41_prefix.capture(a, m, point);
        defer got.deinit(a);
        try testing.expectEqual(want.layers.len, got.layers.len);
        for (want.layers, got.layers) |w, g| {
            for ([_][2]mlx.mlx_array{ .{ w.conv_state, g.conv_state }, .{ w.ssm_state, g.ssm_state } }) |pair| {
                try testing.expect(mlx.engine.isOurs(pair[1]));
                try testing.expectEqual(mlx.mlx_array_dtype(pair[0]), mlx.mlx_array_dtype(pair[1]));
                try testing.expectEqualSlices(c_int, mlx.getShape(pair[0]), mlx.getShape(pair[1]));
                const bytes = mlx.mlx_array_size(pair[0]) * mlx.mlx_array_itemsize(pair[0]);
                if (bytes == 0) continue;
                try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(pair[0]).?[0..bytes], mlx.mlx_array_data_uint8(pair[1]).?[0..bytes]);
            }
        }
    }
    for (asked) |got| try testing.expectEqual(Asked{ .calls = 0, .ops = 0 }, got);
}

test "dsv41 engine: each row of a verify, at every width the model accepts, is the bits of the serial step at its position, an image id the model emitted among them or not (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    // The image id is the model's field, so both arms of it run on one load.
    const fx = try heldStq();
    // The widest verify whose rows are the serial step's bits on this GPU (`Model.exactVerifyRows`).
    try testing.expect(fx.model().widthExact());
    const widest: usize = @min(dsv41_max_verify_rows, fx.model().exactVerifyRows());
    const vocab = fx.model().cfg.vocab;
    var buf: [48]u32 = undefined;
    const ids = fx.prompt(&buf);
    const lead = 20;
    const own_image_id = fx.model().cfg.image_token_id;
    defer fx.model().cfg.image_token_id = own_image_id;
    for ([_]bool{ false, true }) |emits_image_id| {
        errdefer std.debug.print("an image id emitted: {}\n", .{emits_image_id});
        // No image rows stand behind an id the model emits: it is a plain token to the step and to the verify.
        fx.model().cfg.image_token_id = if (emits_image_id) ids[lead + 2] else own_image_id;
        try fx.xfm.resetCache();
        var ctx = fx.xfm.defaultCtx();
        _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, ids[0..lead]));
        const serial = try a.alloc(f32, widest * vocab);
        defer a.free(serial);
        for (0..widest) |j| {
            const lg = try forwardIds(&fx.xfm, &ctx, ids[lead + j ..][0..1]);
            defer _ = mlx.mlx_array_free(lg);
            try mlx.check(mlx.mlx_array_eval(lg));
            @memcpy(serial[j * vocab ..][0..vocab], (mlx.mlx_array_data_float32(lg) orelse return error.NoLogits)[0..vocab]);
        }
        for (1..widest + 1) |w| {
            try fx.xfm.resetCache();
            ctx = fx.xfm.defaultCtx();
            _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, ids[0..lead]));
            const lg = try dsv41_serving.dsv41VerifyImpl(&fx.xfm, &ctx, ids[lead..][0..w]);
            defer _ = mlx.mlx_array_free(lg);
            try mlx.check(mlx.mlx_array_eval(lg));
            const rows = (mlx.mlx_array_data_float32(lg) orelse return error.NoLogits)[0 .. w * vocab];
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(serial[0 .. w * vocab]), std.mem.sliceAsBytes(rows));
            try dsv41_serving.dsv41FinishImpl(&fx.xfm, &ctx, w - 1);
        }
    }
}

test "dsv41 engine: a prompt's tokens and the logits after them do not depend on the width its prefill was cut at (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const fx = try heldStq();
    const m = fx.model();
    // Wider than a decode-width pass, as the release's window is.
    const own_window = m.cfg.window;
    defer m.cfg.window = own_window;
    m.cfg.window = 20;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const long = try a.alloc(u32, 9000);
    defer a.free(long);
    for (long, 0..) |*t, i| t.* = fx.ids[(i * 5 + 3) % fx.ids.len];
    // Each case's first width is its one chunk. A prompt longer than the served start width cut at every rung of the
    // served ladder; and a short one at the widths either side of the dense product's kernel switch at this fixture's
    // shapes (128 rows) and the narrowest. Not under 33, nor narrow on the long prompt: this fixture has two heads, which
    // the one-pass attention kernel does not take, so its attention is the op chain, whose own dense products change
    // kernel with the keys a narrow span holds. The release's kernel is proven cut by cut (`dsv41 fused attention: a
    // row's heads are the same bits in one span and in any two`).
    // Under INT8 NAX prefill, the served ladder (`16384..512`, all multiples of `SPAN = 256`) preserves every span's
    // key-window alignment on this 2-head op-chain fixture and matches bit-for-bit; narrower cuts (`33`) shift `w0`
    // across `p @ kw` K-tiles (1 f32 ULP in the 2-head op chain, which can cross an INT8 rounding midpoint), so the
    // short `{1024, 129, 128, 127, 33}` ladder is pinned to `int8_prefill_force = false` (matching `dsv41_stream.zig`).
    const exl3 = @import("sushi_exl3");
    const Case = struct { prompt: []const u32, widths: []const usize, force_f16: bool };
    const cases = [_]Case{
        .{ .prompt = long, .widths = &.{ 16384, 8192, 4096, 2048, 1024, 512 }, .force_f16 = false },
        .{ .prompt = long[0..600], .widths = &.{ 1024, 129, 128, 127, 33 }, .force_f16 = true },
    };
    const was_i8 = exl3.kernels.int8_prefill_force;
    defer exl3.kernels.int8_prefill_force = was_i8;
    for (cases) |case| {
        exl3.kernels.int8_prefill_force = if (case.force_f16) false else was_i8;
        var want_tokens: std.ArrayList(u32) = .empty;
        defer want_tokens.deinit(a);
        var want_logits: std.ArrayList(f32) = .empty;
        defer want_logits.deinit(a);
        for (case.widths, 0..) |width, run| {
            try fx.xfm.resetCache();
            var gen = try prefill_job.initWithOptions(io, a, &fx.xfm, &tok, case.prompt, 4, .{ .temperature = 0.0 }, &.{}, .{
                .skip_lazy_preforward = true,
                .pinned_prefill_chunk = width,
                .adaptive_chunk_width = false,
                .skip_unread_tails = true,
            });
            defer gen.deinit(a);
            var tokens: std.ArrayList(u32) = .empty;
            defer tokens.deinit(a);
            try tokens.append(a, gen.next_token_id);
            while (try gen.next(a)) |t| try tokens.append(a, t);
            const lg = try forwardIds(&fx.xfm, &gen.ctx, &.{case.prompt[0]});
            defer _ = mlx.mlx_array_free(lg);
            try mlx.check(mlx.mlx_array_eval(lg));
            const logits = (mlx.mlx_array_data_float32(lg) orelse return error.NoLogits)[0..m.cfg.vocab];
            if (run == 0) {
                try want_tokens.appendSlice(a, tokens.items);
                try want_logits.appendSlice(a, logits);
                continue;
            }
            // The bytes were proven on the matrix-unit class (natively and rehearsing an M1 to M4); a real M1 sums this
            // fixture's two-head op chain otherwise at some cuts, which is hardware divergence.
            if (!exl3.device.systemChip().contains(.matrix_g17)) continue;
            errdefer std.debug.print("a {d}-token prefill cut at {d} rows gives other bytes than one chunk\n", .{ case.prompt.len, width });
            try testing.expectEqualSlices(u32, want_tokens.items, tokens.items);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_logits.items), std.mem.sliceAsBytes(logits));
        }
    }
}

test "dsv41 engine: GEMM inputs the pool refused are an error, nothing of them is kept, and an op given an empty handle says so (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    _ = try heldStq();
    defer mlx.engine.fault.disarm();
    const lin = @import("sushi_exl3").linear;
    // Three host arrays a key no warm made: each refused in turn.
    for (1..4) |k| {
        mlx.engine.fault.arm(k);
        const refused = lin.gemmInputs(3, 770 + k, 32);
        mlx.engine.fault.disarm();
        try expectError(error.HostArrayRefused, refused);
        try testing.expect(mlx.takeErrorIf("PoolOverBudget"));
        const made = try lin.gemmInputs(3, 770 + k, 32);
        for ([_]mlx.mlx_array{ made.slots, made.tab.starts, made.tab.nlives }) |arr| try testing.expect(arr.ctx != null);
    }
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    try expectError(error.MlxError, mlx.check(mlx.mlx_reshape(&out, mlx.mlx_array_new(), &[_]c_int{1}, 1, mlx.engine.stream())));
    try testing.expect(mlx.takeErrorIf("TensorNull"));
    try testing.expectEqual(@as(usize, 0), mlx.getShape(mlx.mlx_array_new()).len);
}

test "dsv41 engine: the first step after a restore from a point someone keeps copies no rows of the state: what it takes beyond a cold step does not grow with the context (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const fx = try heldStq();
    defer mlx.engine.budget(std.math.maxInt(u64)) catch {};
    const m = fx.model();
    const ids = try a.alloc(u32, 8192 + 8);
    defer a.free(ids);
    _ = fx.prompt(ids);
    // The fixed arrays a point shares (the window rings, the open group, the DSpark stages) are copied at their first
    // write, the same bytes at any length; the rows, which grow with the context, are the state's own from the bind.
    var beyond: [2]u64 = undefined;
    for ([_]usize{ 4096, 8192 }, &beyond) |n, *extra| {
        var growth: [2]u64 = undefined;
        for ([_]bool{ false, true }, &growth) |restored, *g| {
            try fx.xfm.resetCache();
            var ctx = fx.xfm.defaultCtx();
            var at: usize = 0;
            while (at < n) : (at += 2048) {
                ctx = fx.xfm.defaultCtx();
                ctx.cache.step = at;
                _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, ids[at .. at + 2048]));
            }
            // What a RAM entry keeps: the point, held while the state restored from it runs on.
            var cp = try dsv41_prefix.capture(a, m, n);
            defer cp.deinit(a);
            if (restored) {
                try fx.xfm.resetCache();
                try dsv41_prefix.restore(m, &cp, ids[0..n]);
            }
            // As `Generator` binds a request to its last row before its first forward: the restored rows are copied once,
            // there, into the stores the forward then finds whole.
            ctx = fx.xfm.defaultCtx();
            ctx.cache.step = n;
            try dsv41_prefix.bindRows(&fx.xfm, &ctx, n + 16);
            mlx.engine.close();
            const before = mlx.engine.stats();
            ctx = fx.xfm.defaultCtx();
            ctx.cache.step = n;
            _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, ids[n .. n + 1]));
            mlx.engine.close();
            const after = mlx.engine.stats();
            g.* = (after.pool_bytes - after.pool_free) -| (before.pool_bytes - before.pool_free);
        }
        extra.* = growth[1] -| growth[0];
    }
    try testing.expect(beyond[1] <= beyond[0]);
}

test "dsv41 engine: the warm's restore-point copies include an open pooling group's rows from any position (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dsv41_model = @import("dsv41_model.zig");
    const fx = try heldStq();
    const m = fx.model();
    try testing.expect(m.onEngine());
    // A position every layer's ratio divides: no pooling group is open there, so a point taken there copies no such row.
    var whole: usize = 1;
    for (m.cfg.ratios[0..m.cfg.layers]) |r| if (r > 1) {
        whole = whole / std.math.gcd(whole, r) * r;
    };
    var ids: [512]u32 = undefined;
    if (whole == 1 or whole >= ids.len) return error.SkipZigTest;
    for (&ids, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % m.cfg.vocab);
    try fx.xfm.resetCache();
    var ctx = fx.xfm.defaultCtx();
    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, ids[0..whole]));

    var from = mlx.engine.stats().dispatches;
    var closed = try dsv41_prefix.capture(testing.allocator, m, whole);
    closed.deinit(testing.allocator);
    const closed_cost = mlx.engine.stats().dispatches - from;

    from = mlx.engine.stats().dispatches;
    try dsv41_warm.warmOwnCapture(m);
    const warm_cost = mlx.engine.stats().dispatches - from;

    // The warm leaves the state at the position whose groups it copied open.
    const at = (try dsv41_model.ensureState(m)).n;
    from = mlx.engine.stats().dispatches;
    var open = try dsv41_prefix.capture(testing.allocator, m, at);
    open.deinit(testing.allocator);
    const open_cost = mlx.engine.stats().dispatches - from;
    errdefer std.debug.print("whole {d}, left at {d}; dispatches: closed {d}, open {d}, warm {d}\n", .{ whole, at, closed_cost, open_cost, warm_cost });
    try testing.expect(at % whole != 0);
    try testing.expect(warm_cost >= closed_cost + open_cost);
}

test "dsv41 engine: a prompt prefilled in chunks on the engine of our own with state-only chunks gives the tokens and restore points of the full passes (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const hfx = try heldStq();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const ids = hfx.ids;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var prompt: [1400]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = ids[(i * 5 + 3) % ids.len];
    const xfm = &hfx.xfm;
    const m = dsv41_state.modelOf(xfm).?;
    try testing.expect(m.onEngine());
    // Wider than a decode-width pass, as the release's window is: a narrower replay reads the ring below its floor.
    const saved_w = m.cfg.window;
    defer m.cfg.window = saved_w;
    m.cfg.window = 20;
    var runs: [2]struct { tokens: std.ArrayList(u32) = .empty, points: std.ArrayList([32]u8) = .empty, positions: std.ArrayList(usize) = .empty, state_only: u64 = 0 } = .{ .{}, .{} };
    defer for (&runs) |*r| {
        r.tokens.deinit(a);
        r.points.deinit(a);
        r.positions.deinit(a);
    };
    for (&runs, [_]bool{ false, true }) |*r, skip| {
        try xfm.resetCache();
        const only_before = m.state_only_used;
        var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, &prompt, 12, .{ .temperature = 0.0 }, &.{}, .{
            .skip_lazy_preforward = true,
            .pinned_prefill_chunk = 256,
            .adaptive_chunk_width = false,
            .ssm_checkpoint_stride = 512,
            .ssm_checkpoint_max = 8,
            .skip_unread_tails = skip,
        });
        defer gen.deinit(a);
        try r.tokens.append(a, gen.next_token_id);
        while (try gen.next(a)) |t| try r.tokens.append(a, t);
        r.state_only = m.state_only_used - only_before;
        for (gen.ssm_checkpoints.items) |*cp| {
            try dsv41_prefix.restore(m, cp, &prompt);
            try r.points.append(a, try liveStateHash(m));
            try r.positions.append(a, cp.pos);
        }
    }
    try testing.expectEqual(@as(u64, 0), runs[0].state_only);
    try testing.expect(runs[1].state_only > 0);
    try testing.expect(runs[0].points.items.len >= 2);
    try testing.expectEqualSlices(usize, runs[0].positions.items, runs[1].positions.items);
    try testing.expectEqualSlices(u32, runs[0].tokens.items, runs[1].tokens.items);
    for (runs[0].points.items, runs[1].points.items) |want, got| try testing.expectEqualSlices(u8, &want, &got);
}

test "dsv41 generator: a thinking bound that fires mid-round cuts it at the serial token, and DSpark decodes the answer (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dsv41_model = @import("dsv41_model.zig");
    const hfx = try heldStq();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const ids = hfx.ids;
    const xfm = &hfx.xfm;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const prompt = ids[0..20];
    const want: u32 = 14;
    const forced = [_]u32{ 3, 4, 10 };

    // A bound that fires in the first rounds, and one that fires mid-round at the forced widths.
    for ([_]u32{ 2, 7 }) |budget| {
        // One-row rounds that do not sum by width are the serial step, and the forced commit takes one width whatever
        // state the bound fired in, so serial decode says the whole stream.
        dsv41_model.setDsparkExact(dsv41_state.modelOf(xfm).?, false);
        var serial = try thinkBoundRun(a, io, xfm, &tok, prompt, want, budget, &forced, .serial, .{ .temperature = 0.0 });
        defer serial.deinit(a);
        var tail = try thinkBoundRun(a, io, xfm, &tok, prompt, want, budget, &forced, .tail, .{ .temperature = 0.0 });
        defer tail.deinit(a);
        var one = try thinkBoundRun(a, io, xfm, &tok, prompt, want, budget, &forced, .{ .spark = .{ .rows = 1 } }, .{ .temperature = 0.0 });
        defer one.deinit(a);
        try testing.expectEqual(@as(?usize, budget), serial.fired_at);
        try testing.expectEqual(serial.fired_at, one.fired_at);
        try testing.expect(one.resumed and one.rounds_after > 0);
        try testing.expectEqualSlices(u32, serial.tokens.items, one.tokens.items);
        try testing.expectEqualSlices(u32, tail.tokens.items, one.tokens.items);

        // Exact rounds (the STQ trunk) give a row the same bytes at every width: any mix, cut by the budget, equals the
        // one-row stream.
        dsv41_model.setDsparkExact(dsv41_state.modelOf(xfm).?, true);
        var base = try thinkBoundRun(a, io, xfm, &tok, prompt, want, budget, &forced, .{ .spark = .{ .rows = 1 } }, .{ .temperature = 0.0 });
        defer base.deinit(a);
        try testing.expectEqual(@as(?usize, budget), base.fired_at);
        for ([_]DrafterDiag{ .{ .rows = 6 }, .sweep, .off }) |diag| {
            var got = try thinkBoundRun(a, io, xfm, &tok, prompt, want, budget, &forced, .{ .spark = diag }, .{ .temperature = 0.0 });
            defer got.deinit(a);
            try testing.expectEqual(base.fired_at, got.fired_at);
            for (got.rows_before, 0..) |n, rows| if (rows > budget) try testing.expectEqual(@as(u32, 0), n);
            try testing.expect(got.resumed and got.rounds_after > 0);
            try testing.expectEqualSlices(u32, base.tokens.items, got.tokens.items);
            if (diag == .rows and diag.rows > 1) try testing.expect(got.drafted_after > 0);
        }

        // A seeded sampled request draws per generated position, so the round mix (the adaptive width follows
        // measured ms) changes neither the thought nor the answer behind the forced close.
        defer dsv41_model.setDsparkExact(dsv41_state.modelOf(xfm).?, true);
        const sampled = SamplingParams{ .temperature = 0.8, .seed = 7 };
        var seeded = try thinkBoundRun(a, io, xfm, &tok, prompt, want, budget, &forced, .{ .spark = .{ .rows = 1 } }, sampled);
        defer seeded.deinit(a);
        for ([_]DrafterDiag{ .sweep, .off }) |diag| {
            var got = try thinkBoundRun(a, io, xfm, &tok, prompt, want, budget, &forced, .{ .spark = diag }, sampled);
            defer got.deinit(a);
            try testing.expect(got.resumed and got.rounds_after > 0);
            try testing.expectEqualSlices(u32, seeded.tokens.items, got.tokens.items);
        }
    }
}

test "dsv41 generator: a chat prompt's snapshot sits before its last assistant opener, and a restore there runs the two-row tail to the cold tokens (DSV41_TINY)" {
    try mlx.requireGpu();
    const hfx = try heldTiny();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const ids = hfx.ids;
    const config = hfx.config;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    // The last id of the vocabulary, which no prompt token below takes.
    const opener: u32 = @intCast(config.vocab_size - 1);
    try tok.special_tokens.put(try a.dupe(u8, "<\u{ff5c}Assistant\u{ff5c}>"), opener);
    const greedy = SamplingParams{ .temperature = 0.0 };
    const opts: Generator.InitOptions = .{ .skip_lazy_preforward = true, .ssm_checkpoint_stride = 16, .ssm_checkpoint_max = 4 };

    // A turn as the template ends it: the opener, then one think tag.
    var prompt: [100]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = ids[i % ids.len] % opener;
    prompt[98] = opener;

    const xfm = &hfx.xfm;
    var want: std.ArrayList(u32) = .empty;
    defer want.deinit(a);
    var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, &prompt, 6, greedy, &.{}, opts);
    defer gen.deinit(a);
    try testing.expectEqual(@as(usize, 1), gen.ssm_checkpoints.items.len);
    try testing.expectEqual(@as(usize, 98), gen.ssm_checkpoints.items[0].pos);
    try want.append(a, gen.next_token_id);
    while (try gen.next(a)) |t| try want.append(a, t);

    // An opener further than a decode-width pass from the end keeps the shared tail.
    try xfm.resetCache();
    var far = prompt;
    far[98] = 5;
    far[70] = opener;
    {
        var shared = try prefill_job.initWithOptions(io, a, xfm, &tok, &far, 1, greedy, &.{}, opts);
        defer shared.deinit(a);
        try testing.expectEqual(@as(usize, 69), shared.ssm_checkpoints.items[0].pos);
    }

    try xfm.resetCache();
    try dsv41_prefix.restore(dsv41_state.modelOf(xfm).?, &gen.ssm_checkpoints.items[0], &prompt);
    xfm.cache.step = 98;
    var warm_opts = opts;
    warm_opts.ssm_checkpoint_pos_offset = 98;
    var warm = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt[98..], 6, greedy, &.{}, warm_opts);
    defer warm.deinit(a);
    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(a);
    try got.append(a, warm.next_token_id);
    while (try warm.next(a)) |t| try got.append(a, t);
    try testing.expectEqualSlices(u32, want.items, got.items);
}

test "dsv41 generator: under a write-through every restore point the tier takes is gone before the next forward, and the tokens do not move (DSV41_TINY)" {
    try mlx.requireGpu();
    const floor = @import("../kv_disk_cache.zig").MIN_PERSIST_TOKENS;
    const hfx = try heldTiny();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const ids = hfx.ids;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const greedy = SamplingParams{ .temperature = 0.0 };
    var prompt: [1400]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = ids[(i * 5 + 3) % ids.len];
    const base: Generator.InitOptions = .{ .skip_lazy_preforward = true, .pinned_prefill_chunk = 256, .adaptive_chunk_width = false, .ssm_checkpoint_stride = 256, .ssm_checkpoint_max = 4 };

    const xfm = &hfx.xfm;
    var want: std.ArrayList(u32) = .empty;
    defer want.deinit(a);
    {
        var kept = try prefill_job.initWithOptions(io, a, xfm, &tok, &prompt, 6, greedy, &.{}, base);
        defer kept.deinit(a);
        try want.append(a, kept.next_token_id);
        while (try kept.next(a)) |t| try want.append(a, t);
    }

    // The tier's part: past its floor it takes every point it is shown and releases it, the newest too.
    const Tier = struct {
        seen: [256]usize = undefined,
        ends: [256]bool = undefined,
        n: usize = 0,
        fn call(ctx: *anyopaque, pos: usize, cps: []SSMCheckpoint, prompt_end: bool) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.seen[self.n] = pos;
            self.ends[self.n] = prompt_end;
            self.n += 1;
            if (pos < floor) return;
            for (cps) |*cp| cp.release();
        }
    };
    var tier = Tier{};
    var opts = base;
    opts.write_through_hook = .{ .ctx = &tier, .call = Tier.call };
    try xfm.resetCache();
    var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, &prompt, 6, greedy, &.{}, opts);
    defer gen.deinit(a);
    // Points at 256, 512 and 768 and the prompt-end snapshot at 1369, which the tier sees before the final span runs.
    try testing.expectEqual(@as(usize, 1369), tier.seen[tier.n - 1]);
    // Only that call is told the prompt ends there: a chunk's write may keep no point off the tier's grid.
    try testing.expect(tier.n > 1);
    for (tier.seen[0..tier.n], tier.ends[0..tier.n]) |pos, end| try testing.expectEqual(pos == 1369, end);
    try testing.expectEqual(@as(usize, 4), gen.ssm_checkpoints.items.len);
    for (gen.ssm_checkpoints.items) |*cp| try testing.expect(cp.isReleased());
    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(a);
    try got.append(a, gen.next_token_id);
    while (try gen.next(a)) |t| try got.append(a, t);
    try testing.expectEqualSlices(u32, want.items, got.items);
}

test "dsv41 generator: a prefill that skips the decoder tails nothing reads gives the tokens and restore points of the full passes, and a short continuation after each (DSV41_TINY)" {
    try mlx.requireGpu();
    const hfx = try heldTiny();
    const a = testing.allocator;
    const ids = hfx.ids;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var prompt: [1400]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = ids[(i * 5 + 3) % ids.len];
    const xfm = &hfx.xfm;
    var sc = @import("dsv41_scope.zig").Scope.plain(a, xfm.s);
    defer sc.deinit();
    const m = dsv41_state.modelOf(xfm).?;
    // Wider than a decode-width pass, as the release's window is: a narrower replay reads the ring below its floor.
    const saved_window = m.cfg.window;
    defer m.cfg.window = saved_window;
    m.cfg.window = 20;
    m.s = xfm.s;

    // Offset 0: chunks end at 256, 512, 768 and 1369 (a merged tail); points at 512 and the prompt end. The chunks
    // ending at 256 and 768 leave state only. Offset 246: the chunk ending at 502 is followed by one of ten rows,
    // which a skipped tail would leave stale; only the chunk ending at 768 is skipped.
    for ([_]struct { offset: usize, skipped: u64 }{ .{ .offset = 0, .skipped = 2 }, .{ .offset = 246, .skipped = 1 } }) |c| {
        const full = try TailArm.start(a, xfm, &tok, &prompt, c.offset, false);
        defer full.destroy(a);
        const lean = try TailArm.start(a, xfm, &tok, &prompt, c.offset, true);
        defer lean.destroy(a);
        try testing.expectEqual(@as(u64, 0), full.skipped);
        try testing.expectEqual(c.skipped, lean.skipped);
        try testing.expectEqualSlices(u32, full.tokens.items, lean.tokens.items);
        try testing.expectEqual(@as(usize, 2), full.gen.ssm_checkpoints.items.len);
        try testing.expectEqual(full.gen.ssm_checkpoints.items.len, lean.gen.ssm_checkpoints.items.len);
        for (full.gen.ssm_checkpoints.items, lean.gen.ssm_checkpoints.items, 0..) |f, l, i| {
            try testing.expectEqual(f.pos, l.pos);
            const want = try full.continueAt(a, &sc, i, &prompt);
            defer a.free(want);
            const got = try lean.continueAt(a, &sc, i, &prompt);
            defer a.free(got);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
        }
    }
}

test "dsv41 generator: a chunked prefill tells the model the tokens after each chunk, and the next pass takes their Engram rows (DSV41_TINY)" {
    try mlx.requireGpu();
    const hfx = try heldTiny();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const ids = hfx.ids;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const greedy = SamplingParams{ .temperature = 0.0 };
    var prompt: [1400]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = ids[(i * 5 + 3) % ids.len];

    // The hook runs once a chunk and once more at the prompt end, before the final span.
    const Count = struct {
        n: usize = 0,
        fn call(ctx: *anyopaque, _: usize, _: []SSMCheckpoint, _: bool) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.n += 1;
        }
    };
    var count = Count{};
    const opts: Generator.InitOptions = .{ .skip_lazy_preforward = true, .pinned_prefill_chunk = 256, .adaptive_chunk_width = false, .ssm_checkpoint_stride = 256, .ssm_checkpoint_max = 4, .write_through_hook = .{ .ctx = &count, .call = Count.call } };
    const xfm = &hfx.xfm;
    const used0 = dsv41_state.modelOf(xfm).?.engram_ahead_used;
    var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, &prompt, 6, greedy, &.{}, opts);
    defer gen.deinit(a);
    try testing.expect(count.n > 4);
    // Every forward but the first, the final span included, started with the rows read during the one before it.
    try testing.expectEqual(@as(u64, count.n - 1), dsv41_state.modelOf(xfm).?.engram_ahead_used - used0);
    try testing.expect(dsv41_state.modelOf(xfm).?.engram_ahead == null);
}

test "dsv41 DSpark: --max-mtp-ctx ends drafting once the context passes it (DSV41_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const hfx = try heldTiny();
    const xfm = &hfx.xfm;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const prompt = hfx.ids[0..30];
    const saved = generate.max_mtp_ctx;
    defer generate.max_mtp_ctx = saved;
    // The prompt is admitted (30 <= 34); the ceiling is crossed a few tokens into the reply.
    generate.max_mtp_ctx = 34;
    var g = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, 30, .{ .temperature = 0.0 }, &.{}, .{ .drafter_enabled = true });
    defer g.deinit(a);
    g.drafter_diag = .{ .rows = 3 };
    var drafted_past: u64 = 0;
    while (true) {
        const ctx_before = prompt.len + g.generated_ids.items.len;
        const drafted_before = g.drafter_stats.drafted;
        const r = (try spec_dispatch.nextDrafterRound(&g, a)) orelse break;
        a.free(r.tokens);
        if (ctx_before > generate.max_mtp_ctx) drafted_past += g.drafter_stats.drafted - drafted_before;
    }
    if (drafted_past > 0) {
        std.debug.print("DSpark drafted {d} rows past --max-mtp-ctx {d}\n", .{ drafted_past, generate.max_mtp_ctx });
        return error.DsparkIgnoresMaxMtpCtx;
    }
    try testing.expectEqual(SpecDisableReason.max_ctx, g.spec_disable_reason);
}

test "dsv41 DSpark: a drafted image-token id rides the verify chunk as a plain token (DSV41_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const hfx = try heldTiny();
    const xfm = &hfx.xfm;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var g = try prefill_job.initWithOptions(io, a, xfm, &tok, hfx.ids[0..30], 8, .{ .temperature = 0.0 }, &.{}, .{ .drafter_enabled = true });
    defer g.deinit(a);
    g.drafter_diag = .{ .rows = 4 };

    // The draft heads score the whole vocabulary, so the image id is one of their possible picks; this pack's
    // image id is made an id the draft already holds past row 1.
    const dsv = dsv41_state.modelOf(xfm).?;
    var d = try draftOnDefault(xfm, g.next_token_id);
    defer d.deinit();
    const k = for (2..4) |i| {
        if (d.ids[i] != d.ids[0] and d.ids[i] != d.ids[1]) break i;
    } else return error.NoDistinctDraft;
    const saved_img = dsv.cfg.image_token_id;
    defer dsv.cfg.image_token_id = saved_img;
    dsv.cfg.image_token_id = d.ids[k];
    const r = (try spec_dispatch.nextDrafterRound(&g, a)) orelse return error.NoRound;
    defer a.free(r.tokens);
    try testing.expectEqual(@as(u64, 3), g.drafter_stats.drafted);
    try testing.expectEqual(@as(usize, r.accepted_tokens) + 1, r.tokens.len);
}

test "dsv41 generator: DSpark rounds under a grammar emit serial decode's tokens, behind a reasoning boundary and from the first token (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dsv41_model = @import("dsv41_model.zig");
    const hfx = try heldStq();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const ids = hfx.ids;
    const xfm = &hfx.xfm;
    try testing.expect(dsv41_state.modelOf(xfm).?.dspark != null);
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const greedy = SamplingParams{ .temperature = 0.0 };
    const prompt = ids[0..30];
    const want: u32 = 18;
    const vocab = dsv41_state.modelOf(xfm).?.cfg.vocab;

    // The reasoning ends on a token the model picks a few steps in, so the boundary lands inside the request.
    var free: std.ArrayList(u32) = .empty;
    defer free.deinit(a);
    {
        var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, 12, greedy, &.{}, .{ .skip_lazy_preforward = true });
        defer gen.deinit(a);
        while (try gen.next(a)) |t| try free.append(a, t);
    }
    const closer: u32 = for (free.items[6..]) |t| {
        if (t >= 2) break t;
    } else 2;
    var tb = try grammarTestBytes(a, vocab, closer, 1);
    defer tb.deinit();

    // A one-row round is the serial step when the rows do not sum by width, so every token must match.
    defer dsv41_model.setDsparkExact(dsv41_state.modelOf(xfm).?, true);
    dsv41_model.setDsparkExact(dsv41_state.modelOf(xfm).?, false);
    for ([_]?u32{ closer, null }) |c| {
        var serial = try grammarRun(a, io, xfm, &tok, prompt, want, &tb, c, 1, greedy, .serial);
        defer serial.deinit(a);
        var plain = try grammarRun(a, io, xfm, &tok, prompt, want, &tb, c, 1, greedy, .{ .spark = .{ .rows = 1 } });
        defer plain.deinit(a);
        try testing.expect(serial.tokens.items.len > 8);
        try testing.expectEqualSlices(u32, serial.tokens.items, plain.tokens.items);
        try testing.expectEqualStrings(serial.finish, plain.finish);
        try testing.expect(plain.rounds > 0);
        try testing.expectEqual(serial.payload_from, plain.payload_from);
        try testing.expectEqualStrings(serial.payload, plain.payload);
        try expectAnswer(a, plain);
    }

    // Exact rounds give a row the same bytes at every width: any mix equals the one-row stream.
    dsv41_model.setDsparkExact(dsv41_state.modelOf(xfm).?, true);
    const modes = [_]?DrafterDiag{ .sweep, null };
    for ([_]?u32{ closer, null }) |c| {
        var base = try grammarRun(a, io, xfm, &tok, prompt, want, &tb, c, 1, greedy, .{ .spark = .{ .rows = 1 } });
        defer base.deinit(a);
        for (modes) |mode| {
            var got = try grammarRun(a, io, xfm, &tok, prompt, want, &tb, c, 1, greedy, .{ .spark = mode });
            defer got.deinit(a);
            try testing.expectEqualSlices(u32, base.tokens.items, got.tokens.items);
            try testing.expectEqualStrings(base.payload, got.payload);
            // The planner's own width may draft nothing on this checkpoint, and when the strict JSON schema is active
            // from token 0 (`c == null`), `row_grammar.plan` may legitimately trim every random draft to 1 row; behind
            // a reasoning boundary (`c != null`) a forced width always drafts.
            try testing.expect(got.rounds > 0 and (mode == null or c == null or got.drafted > 0));
            try expectAnswer(a, got);
        }
    }

    // An EOS inside the reasoning forces the boundary instead of stopping, whichever round samples it.
    const eos_in_reasoning = free.items[3];
    try testing.expect(eos_in_reasoning >= 2 and eos_in_reasoning != closer);
    var forced_tb = try grammarTestBytes(a, vocab, closer, eos_in_reasoning);
    defer forced_tb.deinit();
    var base = try grammarRun(a, io, xfm, &tok, prompt, want, &forced_tb, closer, eos_in_reasoning, greedy, .{ .spark = .{ .rows = 1 } });
    defer base.deinit(a);
    try testing.expect(base.payload_from != null);
    for (modes) |mode| {
        var got = try grammarRun(a, io, xfm, &tok, prompt, want, &forced_tb, closer, eos_in_reasoning, greedy, .{ .spark = mode });
        defer got.deinit(a);
        try testing.expectEqualSlices(u32, base.tokens.items, got.tokens.items);
        try expectAnswer(a, got);
    }
    defer dsv41_model.setDsparkExact(dsv41_state.modelOf(xfm).?, true);
    dsv41_model.setDsparkExact(dsv41_state.modelOf(xfm).?, false);
    var serial = try grammarRun(a, io, xfm, &tok, prompt, want, &forced_tb, closer, eos_in_reasoning, greedy, .serial);
    defer serial.deinit(a);
    var plain = try grammarRun(a, io, xfm, &tok, prompt, want, &forced_tb, closer, eos_in_reasoning, greedy, .{ .spark = .{ .rows = 1 } });
    defer plain.deinit(a);
    try testing.expectEqualSlices(u32, serial.tokens.items, plain.tokens.items);
    dsv41_model.setDsparkExact(dsv41_state.modelOf(xfm).?, true);

    // A sampled request keeps to the grammar and repeats at a forced width.
    const sampled = SamplingParams{ .temperature = 0.8, .seed = 7 };
    for ([_]?u32{ closer, null }) |c| {
        var first = try grammarRun(a, io, xfm, &tok, prompt, want, &tb, c, 1, sampled, .{ .spark = .{ .rows = 3 } });
        defer first.deinit(a);
        var again = try grammarRun(a, io, xfm, &tok, prompt, want, &tb, c, 1, sampled, .{ .spark = .{ .rows = 3 } });
        defer again.deinit(a);
        try testing.expectEqualSlices(u32, first.tokens.items, again.tokens.items);
        try expectAnswer(a, first);
    }
}

test "every generator start path copies the launch round options (DSV41_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const hfx = try heldTiny();
    const xfm = &hfx.xfm;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const saved_lookup = generate.mtp_lookup_disabled;
    const saved_ctx = generate.max_mtp_ctx;
    defer {
        generate.mtp_lookup_disabled = saved_lookup;
        generate.max_mtp_ctx = saved_ctx;
    }
    generate.mtp_lookup_disabled = true;
    generate.max_mtp_ctx = 77;
    const starts = [_]Generator.InitOptions{ .{}, .{ .skip_lazy_preforward = true }, .{ .drafter_enabled = true } };
    for (starts) |opts| {
        var g = try prefill_job.initWithOptions(io, a, xfm, &tok, hfx.ids[0..30], 8, .{ .temperature = 0.0 }, &.{}, opts);
        defer g.deinit(a);
        try testing.expect(g.opts.lookup_disabled);
        try testing.expectEqual(@as(u32, 77), g.opts.max_mtp_ctx);
    }
}

test "dsv41 generator: a DFlash round is refused by name, not asserted (DSV41_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const hfx = try heldTiny();
    const xfm = &hfx.xfm;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var g = try prefill_job.initWithOptions(io, a, xfm, &tok, hfx.ids[0..30], 8, .{ .temperature = 0.0 }, &.{}, .{});
    defer g.deinit(a);
    try expectError(error.DrafterUnsupported, spec_dispatch.nextDflash(&g, a));
}

test "dsv41 engine: a request's first token and every serial step put no op on MLX, greedy, seeded, penalized or with a mask (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const fx = try heldStq();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var buf: [48]u32 = undefined;
    const prompt = fx.prompt(&buf)[0..30];
    const m = fx.model();
    const flags = try a.alloc(bool, m.cfg.vocab);
    defer a.free(flags);
    for (flags, 0..) |*f, id| f.* = id % 7 == 0;
    const mask = mlx.mlx_array_new_data(flags.ptr, &[_]c_int{@intCast(m.cfg.vocab)}, 1, .bool_);
    defer _ = mlx.mlx_array_free(mask);
    const filtered: SamplingParams = .{ .temperature = 0.8, .top_p = 0.9, .top_k = 20, .seed = 5 };
    const cases = [_]struct { sampling: SamplingParams, masked: bool = false, opts: Generator.InitOptions = .{} }{
        .{ .sampling = .{ .temperature = 0.0 } },
        .{ .sampling = .{ .temperature = 0.0 }, .masked = true },
        .{ .sampling = filtered, .opts = .{ .skip_lazy_preforward = true }, .masked = true },
        .{ .sampling = .{ .temperature = 0.8 } },
        .{ .sampling = .{ .temperature = 0.8, .repeat_penalty = 1.3, .presence_penalty = 0.5, .seed = 5 }, .opts = .{ .skip_lazy_preforward = true } },
    };
    for (cases) |c| {
        // The first token: the prefill is MLX's, what it is sampled and read with is not.
        {
            try fx.xfm.resetCache();
            var ctx = fx.xfm.defaultCtx();
            const lg = try forwardIds(&fx.xfm, &ctx, prompt);
            defer _ = mlx.mlx_array_free(lg);
            try mlx.check(mlx.mlx_array_eval(lg));
            var sampling = c.sampling;
            sampling.draw_root = 5;
            if (c.masked) sampling.suppress_mask = mask;
            const before = mlx.engine.mlx_ops;
            const lazy = try generate.firstTokenSample(&fx.xfm, lg, sampling, fx.xfm.outStream());
            defer _ = mlx.mlx_array_free(lazy);
            try mlx.check(mlx.mlx_array_eval(lazy));
            var first: i32 = 0;
            try mlx.check(mlx.mlx_array_item_int32(&first, lazy));
            try testing.expectEqual(before, mlx.engine.mlx_ops);
        }
        try fx.xfm.resetCache();
        var gen = try prefill_job.initWithOptions(io, a, &fx.xfm, &tok, prompt, 12, c.sampling, &.{}, c.opts);
        defer gen.deinit(a);
        if (c.masked) gen.sampling.suppress_mask = mask;
        _ = try opsOver(&gen, a, 2);
        try testing.expectEqual(@as(u64, 0), try opsOver(&gen, a, 8));
    }
}

test "dsv41 engine: a DSpark round with penalties puts no op on MLX (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const fx = try heldStq();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var buf: [48]u32 = undefined;
    const prompt = fx.prompt(&buf)[0..30];
    const cases = [_]SamplingParams{
        .{ .temperature = 0.8, .repeat_penalty = 1.3, .seed = 5 },
        .{ .temperature = 0.0, .frequency_penalty = 0.4, .presence_penalty = 0.2 },
    };
    for (cases) |c| {
        try fx.xfm.resetCache();
        var gen = try prefill_job.initWithOptions(io, a, &fx.xfm, &tok, prompt, 30, c, &.{}, .{ .drafter_enabled = true });
        defer gen.deinit(a);
        gen.drafter_diag = .sweep;
        if (try spec_dispatch.nextDrafterRound(&gen, a)) |r| a.free(r.tokens);
        const before = mlx.engine.mlx_ops;
        var rounds: usize = 0;
        while (rounds < 5) : (rounds += 1) {
            const r = (try spec_dispatch.nextDrafterRound(&gen, a)) orelse break;
            a.free(r.tokens);
        }
        try testing.expect(rounds > 0);
        try testing.expectEqual(before, mlx.engine.mlx_ops);
    }
}

test "dsv41 engine: a seeded sampled request takes the adaptive widths and copy rounds, and says the fixed width's tokens (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const fx = try heldStq();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var buf: [48]u32 = undefined;
    const prompt = fx.prompt(&buf)[0..30];
    const want: u32 = 60;
    const seeded: SamplingParams = .{ .temperature = 0.8, .seed = 7 };

    var checked: []const u8 = "the fixed width's run";
    errdefer std.debug.print("failed at: {s}\n", .{checked});
    var fixed: std.ArrayList(u32) = .empty;
    defer fixed.deinit(a);
    try engineIds(fx, &tok, prompt, want, seeded, .rows3, &fixed);
    try testing.expectEqual(@as(usize, want), fixed.items.len);

    // The cost model moves the widths of a seeded request, never its tokens.
    var widths: [2][dsv41_max_drafts + 2]u32 = undefined;
    var drafted: [2]u64 = undefined;
    var plain_steps: [2]u32 = undefined;
    for ([_]bool{ true, false }, &widths, &drafted, &plain_steps) |dear, *hist, *d, *plain| {
        checked = if (dear) "tokens under a dear cost model" else "tokens under a cheap cost model";
        try fx.xfm.resetCache();
        var gen = try prefill_job.initWithOptions(io, a, &fx.xfm, &tok, prompt, want, seeded, &.{}, .{ .drafter_enabled = true });
        defer gen.deinit(a);
        gen.drafter_policy.cost = if (dear) .{ .plain_ms = 900, .step_ms = 3, .draft_ms = 1, .prior = 3, .streamed = false } else .{ .plain_ms = 5, .step_ms = 40, .draft_ms = 1, .prior = 40, .streamed = false };
        gen.drafter_timing = gen.drafter_policy.cost;
        var got: std.ArrayList(u32) = .empty;
        defer got.deinit(a);
        while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
            defer a.free(r.tokens);
            try got.appendSlice(a, r.tokens);
        }
        try testing.expectEqualSlices(u32, fixed.items, got.items);
        hist.* = gen.drafter_stats.rows_hist;
        d.* = gen.drafter_stats.drafted;
        plain.* = gen.drafter_policy.gate.plain_tokens;
    }
    checked = "the widths move with the cost model";
    try testing.expect(!std.mem.eql(u32, &widths[0], &widths[1]));
    try testing.expect(drafted[0] > 0);
    try testing.expectEqual(@as(u64, 0), drafted[1]);
    try testing.expect(plain_steps[1] > 0);
    checked = "tokens and copy rounds";

    // The prompt, the text the request is about to write, and the prompt again: its tail copies its own continuation.
    const ctx = try a.alloc(u32, prompt.len * 2 + fixed.items.len);
    defer a.free(ctx);
    @memcpy(ctx[0..prompt.len], prompt);
    @memcpy(ctx[prompt.len..][0..fixed.items.len], fixed.items);
    @memcpy(ctx[prompt.len + fixed.items.len ..], prompt);
    try fx.xfm.resetCache();
    var gen = try prefill_job.initWithOptions(io, a, &fx.xfm, &tok, prompt, want, seeded, &.{}, .{ .drafter_enabled = true, .lookup_prompt = ctx });
    defer gen.deinit(a);
    gen.drafter_copy = true;
    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(a);
    while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
        defer a.free(r.tokens);
        try got.appendSlice(a, r.tokens);
    }
    try testing.expectEqualSlices(u32, fixed.items, got.items);
    try testing.expect(gen.drafter_stats.copy_rounds > 0);
}

test "dsv41 engine: a seeded request gives the same tokens, the first one included, at every serial mix and in DSpark rounds, streamed or not (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const fx = try heldStq();
    const a = testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var buf: [48]u32 = undefined;
    const prompt = fx.prompt(&buf)[0..30];
    const want: u32 = 20;
    const seeded: SamplingParams = .{ .temperature = 0.8, .top_k = 40, .top_p = 0.95, .seed = 7 };
    const penalized: SamplingParams = .{ .temperature = 0.8, .repeat_penalty = 1.3, .presence_penalty = 0.5, .seed = 7 };
    // A one-row decode and a one-row verify differ in the last bits of their logits, so a serial request and a round
    // request are two texts of one seed; each is the same at every mix of its own kind. The first token is one function's.
    // Every round mix is held to the serial text in `a request gives one text serial and in rounds of any width`.
    const groups = [_][]const Mode{ &.{ .serial, .serial_lazy }, &.{.rows1} };
    for ([_]SamplingParams{ seeded, penalized }) |sampling| {
        var first: ?u32 = null;
        for (groups) |modes| {
            var ref: std.ArrayList(u32) = .empty;
            defer ref.deinit(a);
            for (modes) |mode| {
                var got: std.ArrayList(u32) = .empty;
                defer got.deinit(a);
                try engineIds(fx, &tok, prompt, want, sampling, mode, &got);
                try testing.expectEqual(@as(usize, want), got.items.len);
                if (ref.items.len == 0) try ref.appendSlice(a, got.items) else try testing.expectEqualSlices(u32, ref.items, got.items);
            }
            if (first) |f| try testing.expectEqual(f, ref.items[0]) else first = ref.items[0];
            // A request that stops sooner is a prefix, first token and all.
            var short: std.ArrayList(u32) = .empty;
            defer short.deinit(a);
            try engineIds(fx, &tok, prompt, 7, sampling, modes[0], &short);
            try testing.expectEqualSlices(u32, ref.items[0..7], short.items);
            // Another seed, and requests with none, draw other tokens.
            var other: std.ArrayList(u32) = .empty;
            defer other.deinit(a);
            var changed = sampling;
            changed.seed = 8;
            try engineIds(fx, &tok, prompt, want, changed, modes[0], &other);
            try testing.expect(!std.mem.eql(u32, ref.items, other.items));
            var unseeded0: std.ArrayList(u32) = .empty;
            defer unseeded0.deinit(a);
            changed.seed = null;
            try engineIds(fx, &tok, prompt, want, changed, modes[0], &unseeded0);
            var differed = false;
            for (0..4) |_| {
                var unseeded1: std.ArrayList(u32) = .empty;
                defer unseeded1.deinit(a);
                try engineIds(fx, &tok, prompt, want, changed, modes[0], &unseeded1);
                if (!std.mem.eql(u32, unseeded0.items, unseeded1.items)) {
                    differed = true;
                    break;
                }
            }
            try testing.expect(differed);
        }
    }
}

test "dsv41 engine: a request dropped after any round or step leaks nothing, and the next request's tokens are as they were (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const fx = try heldStq();
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var buf: [48]u32 = undefined;
    const prompt = fx.prompt(&buf)[0..40];
    const greedy: SamplingParams = .{ .temperature = 0.0 };
    const seeded: SamplingParams = .{ .temperature = 0.8, .top_p = 0.95, .seed = 7 };
    for ([_]SamplingParams{ greedy, seeded }) |sampling| for ([_]bool{ true, false }) |spark| {
        const opts: Generator.InitOptions = .{ .drafter_enabled = spark };
        var want: std.ArrayList(u32) = .empty;
        defer want.deinit(a);
        try runRequest(fx, &tok, prompt, sampling, opts, 16, null, &want);
        try fx.xfm.resetCache();
        const base = Sheet.now();
        // Dropped with the first round's or step's work still pending, and mid-request.
        for ([_]usize{ 1, 4 }) |cut| {
            try runRequest(fx, &tok, prompt, sampling, opts, 16, cut, null);
            try fx.xfm.resetCache();
            try testing.expectEqual(base, Sheet.now());
            var again: std.ArrayList(u32) = .empty;
            defer again.deinit(a);
            try runRequest(fx, &tok, prompt, sampling, opts, 16, null, &again);
            try testing.expectEqualSlices(u32, want.items, again.items);
        }
    };
}

test "dsv41 engine: a serial step refused at any of its pool buffers leaks nothing and loses no token (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const fx = try heldStq();
    defer mlx.engine.fault.disarm();
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var buf: [48]u32 = undefined;
    const prompt = fx.prompt(&buf)[0..10];
    var msg: [300]u8 = undefined;
    for ([_]SamplingParams{ .{ .temperature = 0.0 }, .{ .temperature = 0.8, .top_p = 0.95, .seed = 7 } }) |sampling| {
        var want: std.ArrayList(u32) = .empty;
        defer want.deinit(a);
        _ = try refusedStepTokens(fx, &tok, prompt, sampling, null, &want);
        try testing.expectEqual(@as(usize, 5), want.items.len);
        // Each pool-buffer site the third step reaches, refused at its first ask in that step.
        const Step = struct {
            fx: *EngineFixture,
            t: *Tokenizer,
            ids: []const u32,
            sampling: SamplingParams,
            fn run(q: @This()) anyerror!void {
                try q.fx.xfm.resetCache();
                var gen = try prefill_job.initWithOptions(std.Io.Threaded.global_single_threaded.io(), testing.allocator, &q.fx.xfm, q.t, q.ids, 5, q.sampling, &.{}, .{ .skip_lazy_preforward = true });
                defer gen.deinit(testing.allocator);
                for (0..2) |_| _ = (try gen.next(testing.allocator)).?;
                // A recording counts from an arm: the third step's asks alone.
                mlx.engine.fault.arm(0);
                defer mlx.engine.fault.disarm();
                _ = (try gen.next(testing.allocator)).?;
            }
        };
        const sites = &mlx.engine.fault.sites;
        sites.lasts = false;
        const points = blk: {
            defer sites.* = .{};
            break :blk try mlx.sweepSites(a, sites, Step{ .fx = fx, .t = &tok, .ids = prompt, .sampling = sampling }, Step.run);
        };
        defer a.free(points);
        try fx.xfm.resetCache();
        const base = Sheet.now();
        for (points) |pt| {
            var got: std.ArrayList(u32) = .empty;
            defer got.deinit(a);
            const fired = try refusedStepTokens(fx, &tok, prompt, sampling, pt, &got);
            _ = mlx.takeError(&msg);
            try fx.xfm.resetCache();
            if (!fired) {
                try testing.expect(!pt.strict);
                continue;
            }
            // The refused step ends the request: it emits nothing, or the token before it with the error latched.
            try testing.expect(got.items.len >= 2 and got.items.len <= 3);
            try testing.expectEqualSlices(u32, want.items[0..got.items.len], got.items);
            // `asked` follows the capacities a cut history leaves, so pages and mappings are the balance.
            const now = Sheet.now();
            try testing.expectEqual(base.in_use, now.in_use);
            try testing.expectEqual(base.mapped, now.mapped);
        }
    }
}

test "dsv41 engine: a DSpark round refused at any of its pool buffers leaks nothing, at widths on both sides of the routed chains' edge and the widest (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const fx = try heldStq();
    defer mlx.engine.fault.disarm();
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var buf: [48]u32 = undefined;
    const prompt = fx.prompt(&buf)[0..10];
    var msg: [300]u8 = undefined;
    const Round = struct {
        fx: *EngineFixture,
        tok: *Tokenizer,
        prompt: []const u32,
        width: u8,

        /// A request's second round with the pool buffer at `point` refused; with none, a recording takes the round's asks
        /// alone (it counts from an arm). Whether the refusal fired.
        fn third(q: @This(), point: ?mlx.FaultSites.SitePoint) !bool {
            const al = testing.allocator;
            try q.fx.xfm.resetCache();
            var gen = try prefill_job.initWithOptions(std.Io.Threaded.global_single_threaded.io(), al, &q.fx.xfm, q.tok, q.prompt, 64, .{ .temperature = 0.0 }, &.{}, .{ .drafter_enabled = true, .skip_lazy_preforward = true });
            defer gen.deinit(al);
            gen.drafter_diag = .{ .rows = q.width };
            {
                const r = (try spec_dispatch.nextDrafterRound(&gen, al)) orelse return error.TurnEndedEarly;
                al.free(r.tokens);
            }
            if (point) |pt| mlx.engine.fault.armAt(pt) else mlx.engine.fault.arm(0);
            const r = spec_dispatch.nextDrafterRound(&gen, al);
            const fired = point != null and !mlx.engine.fault.armed();
            mlx.engine.fault.disarm();
            if (r) |maybe| {
                if (maybe) |x| al.free(x.tokens);
            } else |e| if (point == null) return e;
            return fired;
        }

        fn run(q: @This()) anyerror!void {
            _ = try q.third(null);
        }
    };
    // Each pool-buffer site a round reaches, refused at its first ask, on the first width that reaches it. Both sides of
    // the widest pass that still queues its routed chains, and the widest; a one-row round is the serial step.
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(a);
    const spec: u8 = @intCast(dsv41_config.route_spec_rows);
    for ([_]u8{ spec - 1, spec, dsv41_max_verify_rows }) |width| {
        const round: Round = .{ .fx = fx, .tok = &tok, .prompt = prompt, .width = width };
        _ = try round.third(null);
        try fx.xfm.resetCache();
        const base = Sheet.now();
        const sites = &mlx.engine.fault.sites;
        sites.lasts = false;
        const points = blk: {
            defer sites.* = .{};
            break :blk try mlx.sweepSites(a, sites, round, Round.run);
        };
        defer a.free(points);
        for (points) |pt| {
            if ((try seen.getOrPut(a, pt.site)).found_existing) continue;
            const fired = try round.third(pt);
            _ = mlx.takeError(&msg);
            try fx.xfm.resetCache();
            if (!fired) {
                try testing.expect(!pt.strict);
                continue;
            }
            const now = Sheet.now();
            try testing.expectEqual(base.in_use, now.in_use);
            try testing.expectEqual(base.mapped, now.mapped);
        }
    }
}

test "dsv41 engine: on a Cooler load a prefill that releases the decoder's pools and reads them back gives the same logits, with nothing asked of MLX and no slab left waiting (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const es = @import("../expert_stream.zig");
    const es_slabs = @import("../expert_stream/slabs.zig");
    const fx = try heldStq();
    const m = fx.model();
    const engine = fx.xfm.expert_stream.?;
    var buf: [96]u32 = undefined;
    const prompt = fx.prompt(&buf);
    // A 40-row prefill, a 20-row chunk with the decoder's layers out on loan, two steps with them back.
    const Steps = struct {
        fn run(al: std.mem.Allocator, f: *EngineFixture, p: []const u32, borrow: ?*es.Engine) !std.ArrayList(u8) {
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(al);
            const decoder_from = f.model().ced_split.?;
            const layers = f.model().cfg.layers;
            try f.xfm.resetCache();
            var at: usize = 0;
            for ([_]usize{ 40, 20, 1, 1 }, 0..) |n, i| {
                if (i == 1) if (borrow) |e| for (decoder_from..layers) |li| {
                    _ = try e.borrowLayer(@intCast(li));
                };
                if (i == 2) if (borrow) |e| for (decoder_from..layers) |li| try e.restoreLayer(@intCast(li));
                var ctx = f.xfm.defaultCtx();
                ctx.cache.step = at;
                const l = try forwardIds(&f.xfm, &ctx, p[at .. at + n]);
                defer _ = mlx.mlx_array_free(l);
                try logitBytes(al, &out, l);
                at += n;
            }
            return out;
        }
    };
    var want = try Steps.run(a, fx, prompt, null);
    defer want.deinit(a);
    const borrow_was = engine.borrow_from;
    engine.borrow_from = @intCast(m.ced_split.?);
    defer engine.borrow_from = borrow_was;
    const timeouts = es_slabs.slab_release_timeouts.load(.monotonic);
    const mapped = Sheet.now().mapped;
    var c = try Census.begin();
    errdefer c.names.deinit(a);
    var got = try Steps.run(a, fx, prompt, engine);
    defer got.deinit(a);
    try testing.expectEqual(Asked{ .calls = 0, .ops = 0 }, try c.end("a decoder's pools borrowed and restored"));
    try testing.expectEqual(timeouts, es_slabs.slab_release_timeouts.load(.monotonic));
    try testing.expectEqual(mapped, Sheet.now().mapped);
    try testing.expectEqualSlices(u8, want.items, got.items);
}

test "dsv41 engine: a RAM entry restored twice on a Cooler load continues like cold both times (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const pc = @import("../prefix_cache.zig");
    const dense = trunk_mod.KVQuantConfig.dense;
    const fx = try heldStq();
    const m = fx.model();
    var buf: [48]u32 = undefined;
    const first = fx.prompt(&buf)[0..30];
    var hc = pc.HotPrefixCache.init(a, 4);
    defer hc.deinit();
    try fx.xfm.resetCache();
    var cps: std.ArrayList(trunk_mod.SSMCheckpoint) = .empty;
    errdefer {
        for (cps.items) |*cp| cp.deinit(a);
        cps.deinit(a);
    }
    var at: usize = 0;
    for ([_]usize{ 12, 8, 10 }, 0..) |n, i| {
        var ctx = fx.xfm.defaultCtx();
        ctx.cache.step = at;
        _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, first[at .. at + n]));
        at += n;
        if (i < 2) try cps.append(a, try dsv41_prefix.capture(a, m, at));
    }
    var cache = try KVCache.initWithConfig(a, m.cfg.layers, dense);
    defer cache.deinit();
    cache.step = first.len;
    _ = try hc.commitWithState(&cache, first, false, 0, try cps.toOwnedSlice(a), null, null);
    var next: [40]u32 = undefined;
    partingPrompt(fx, first, &next);
    var cold = try coldContinue(a, fx, &next);
    defer cold.deinit(a);
    for (0..2) |_| {
        try fx.xfm.resetCache();
        var target = try KVCache.initWithConfig(a, m.cfg.layers, dense);
        defer target.deinit();
        var off: usize = 0;
        const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &off, m, fx.xfm.s, &next, false, 0, null, &.{}, null, false);
        try testing.expectEqual(@as(usize, 20), res.matched);
        var got = try continueBytes(a, fx, &next, 20, 6);
        defer got.deinit(a);
        try testing.expectEqualSlices(u8, cold.items, got.items);
    }
}

test "dsv41 engine: a Cooler state rolled back in place to a point it kept continues like cold, turn after turn (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const pc = @import("../prefix_cache.zig");
    const dense = trunk_mod.KVQuantConfig.dense;
    const fx = try heldStq();
    const m = fx.model();
    var buf: [48]u32 = undefined;
    const first = fx.prompt(&buf)[0..30];
    var hc = pc.HotPrefixCache.init(a, 4);
    defer hc.deinit();
    var next: [40]u32 = undefined;
    partingPrompt(fx, first, &next);
    var cold = try coldContinue(a, fx, &next);
    defer cold.deinit(a);
    for (0..2) |_| {
        // Turn one, its points at 12 and 20 kept live, and a few decoded tokens.
        try fx.xfm.resetCache();
        var at: usize = 0;
        for ([_]usize{ 12, 8, 10 }, 0..) |n, i| {
            var ctx = fx.xfm.defaultCtx();
            ctx.cache.step = at;
            _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, first[at .. at + n]));
            at += n;
            if (i < 2) {
                var cp = try dsv41_prefix.capture(a, m, at);
                defer cp.deinit(a);
                try dsv41_prefix.liveOf(&hc).keep(a, m, &cp, null);
            }
        }
        var all: [31]u32 = undefined;
        @memcpy(all[0..30], first);
        all[30] = first[3];
        var decoded = try continueBytes(a, fx, &all, 30, 4);
        decoded.deinit(a);
        _ = try dsv41_prefix.publishLiveDsv41(&hc, m, all[0..30], false, .{}, dense);
        // Turn two parts at 25: the state rolls back to 20 in place.
        var target = try KVCache.initWithConfig(a, m.cfg.layers, dense);
        defer target.deinit();
        var off: usize = 0;
        const res = dsv41_prefix.rollbackLive(&hc, m, &target, &off, fx.xfm.s, &next, false, .{}, null) orelse return error.NoRollback;
        try testing.expectEqual(@as(usize, 20), res.matched);
        var got = try continueBytes(a, fx, &next, 20, 6);
        defer got.deinit(a);
        try testing.expectEqualSlices(u8, cold.items, got.items);
    }
}

test "dsv41 engine: the SSD namespace names the Engram token map the load runs, so a pack whose map changed reads no state stored under the old one (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const fx = try heldStq();
    const dir = fx.config.expert_source_dir.?;
    const m = fx.model();
    try testing.expect(m.token_map.len > 0);
    const before = (try dsv41_prefix.diskLayoutKey(a, &fx.xfm.config, dir, &fx.xfm)).?;
    defer a.free(before);
    m.token_map[0] +%= 1;
    defer m.token_map[0] -%= 1;
    const after = (try dsv41_prefix.diskLayoutKey(a, &fx.xfm.config, dir, &fx.xfm)).?;
    defer a.free(after);
    try testing.expect(!std.mem.eql(u8, before, after));
}

test "dsv41 engine: a finished request's state is the next turn's deepest point, and the turn continues from it as the state itself would (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const pc = @import("../prefix_cache.zig");
    const dense = trunk_mod.KVQuantConfig.dense;
    const fx = try heldStq();
    const m = fx.model();
    var buf: [40]u32 = undefined;
    const turns = fx.prompt(&buf);
    const reply_end: usize = 30;
    var sch = @import("../scheduler.zig").Scheduler.initForTest(std.testing.io, a);
    sch.live_unflushed = .init(false);
    var lm: @import("../model_registry.zig").LoadedModel = undefined;
    lm.handle = @import("../arch/handle.zig").handleOf(&fx.xfm);
    var slot = @import("../scheduler.zig").Slot.initForTest(std.testing.io, a, &lm);
    slot.bindCtxForTest();
    slot.model = &lm;
    slot.vision_key = 0;
    slot.media_start = null;
    slot.has_tools = false;
    slot.cache = try KVCache.initWithConfig(a, m.cfg.layers, dense);
    defer slot.cache.deinit();
    var hc = pc.HotPrefixCache.init(a, 4);
    defer hc.deinit();
    var straight: std.ArrayList(u8) = .empty;
    defer straight.deinit(a);
    for ([_]bool{ false, true }) |through_record| {
        errdefer std.debug.print("[reply-end] through the record {}: state at {d}, {d} live points, record ready {}\n", .{ through_record, if (@import("dsv41_model.zig").currentState(m) catch null) |st| st.n else 0, dsv41_prefix.liveOf(&hc).points.items.len, dsv41_prefix.liveOf(&hc).ready });
        // Turn one: a prompt of 20 whose point at 12 is kept live, then the reply's ten tokens as decode forwards.
        try fx.xfm.resetCache();
        var at: usize = 0;
        for ([_]usize{ 12, 8, 1, 3, 1, 5 }, 0..) |n, i| {
            var ctx = fx.xfm.defaultCtx();
            // A served slot forwards over its own cache: the one its commit names as the state's owner.
            ctx.cache = &slot.cache;
            ctx.cache.step = at;
            _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, turns[at .. at + n]));
            at += n;
            if (i == 0) {
                var cp = try dsv41_prefix.capture(a, m, at);
                defer cp.deinit(a);
                try dsv41_prefix.liveOf(&hc).keep(a, m, &cp, null);
            }
        }
        if (through_record) {
            @import("dsv41_sched.zig").publishLive(&sch, &slot, &hc, turns[0..reply_end]);
            // Without an SSD tier, publishing keeps the reply-end point live in RAM without arming idle disk flush.
            try testing.expect(!sch.live_unflushed.load(.acquire));
            try testing.expect(dsv41_prefix.liveOf(&hc).unflushed(null));
            var tmp = testing.tmpDir(.{});
            defer tmp.cleanup();
            var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
            const tmp_root = tmp_buf[0..try tmp.dir.realPath(testing.io, &tmp_buf)];
            hc.disk = try @import("../kv_disk_cache.zig").DiskTier.init(a, testing.io, tmp_root, "dsv41-reply-end", 0, 128);
            defer if (hc.disk) |*d| {
                d.deinit();
                hc.disk = null;
            };
            @import("dsv41_sched.zig").publishLive(&sch, &slot, &hc, turns[0..reply_end]);
            try testing.expect(sch.live_unflushed.load(.acquire));
            var target = try KVCache.initWithConfig(a, m.cfg.layers, dense);
            defer target.deinit();
            var off: usize = 0;
            const res = dsv41_prefix.rollbackLive(&hc, m, &target, &off, fx.xfm.s, turns, false, .{}, null) orelse return error.NoRollback;
            try testing.expectEqual(reply_end, res.matched);
        }
        var got = try continueBytes(a, fx, turns, reply_end, 6);
        defer got.deinit(a);
        if (through_record) try testing.expectEqualSlices(u8, straight.items, got.items) else try straight.appendSlice(a, got.items);
    }
}

test "dsv41 engine: a slot request holds the one decode state while it runs and parks it at its end; the next turn rolls back onto it from RAM, a miss serves from it reset, and the bill follows the state (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const pc = @import("../prefix_cache.zig");
    const dsv41_model = @import("dsv41_model.zig");
    const thought_point = @import("dsv41_thought_point.zig");
    const dense = trunk_mod.KVQuantConfig.dense;
    const fx = try heldStq();
    const m = fx.model();
    var buf: [40]u32 = undefined;
    const turns = fx.prompt(&buf);
    var other: [24]u32 = undefined;
    for (&other, 0..) |*t, i| t.* = turns[(i * 7 + 3) % turns.len];
    const reply_end: usize = 30;
    var sch = @import("../scheduler.zig").Scheduler.initForTest(std.testing.io, a);
    sch.live_unflushed = .init(false);
    var lm: @import("../model_registry.zig").LoadedModel = undefined;
    lm.handle = @import("../arch/handle.zig").handleOf(&fx.xfm);
    lm.prefix_cache = null;
    var slot = @import("../scheduler.zig").Slot.initForTest(std.testing.io, a, &lm);
    slot.bindCtxForTest();
    slot.model = &lm;
    slot.vision_key = 0;
    slot.media_start = null;
    slot.has_tools = false;
    slot.legacy_gen = null;
    slot.ssm_entries = null;
    slot.ring_cps = .{};
    slot.cache = try KVCache.initWithConfig(a, m.cfg.layers, dense);
    defer slot.cache.deinit();
    const scheduler = @import("../scheduler.zig");
    // DeepSeek commits no growth at admission, so a slot's outstanding growth is none either way: the bill is the total.
    try testing.expectEqual(@as(u64, 0), @import("../billing/legacy_mlx.zig").admissionCommitBytes(&fx.config, 40, 6, 16, 2048, .{}));
    var main_running: u64 = 0;
    var main_parked: u64 = 0;
    // Main's path (no slot request) first, then the slots' over the same turns: the same bytes.
    var main_hit: std.ArrayList(u8) = .empty;
    defer main_hit.deinit(a);
    var main_miss: std.ArrayList(u8) = .empty;
    defer main_miss.deinit(a);
    for ([_]bool{ false, true }) |slots| {
        var hc = pc.HotPrefixCache.init(a, 4);
        defer hc.deinit();
        slot.request = if (slots) @import("../arch/handle.zig").SlotRequest.of(.dsv41, .{}) else null;
        defer if (slot.request) |*r| r.deinit();
        var unused: dsv41_model.Request = .{};
        const first = if (slot.request) |*r| r.as(.dsv41).? else &unused;
        var next: dsv41_model.Request = .{};
        defer next.deinit();
        var miss: dsv41_model.Request = .{};
        defer miss.deinit();
        try fx.xfm.resetCache();
        var at: usize = 0;
        for ([_]usize{ 12, 8, 1, 3, 1, 5 }, 0..) |n, i| {
            var ctx = fx.xfm.defaultCtx();
            // A served slot forwards over its own cache: the one its commit names as the state's owner.
            ctx.cache = &slot.cache;
            if (slots) ctx.arch_ctx.dsv41.request = first;
            ctx.cache.step = at;
            _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, turns[at .. at + n]));
            at += n;
            if (i == 0) {
                var cp = try dsv41_prefix.capture(a, m, at);
                defer cp.deinit(a);
                try dsv41_prefix.liveOf(&hc).keep(a, m, &cp, null);
            }
        }
        const cur_st = (try dsv41_model.currentState(m)).?;
        const held = if (m.onEngine()) @import("dsv41_store.zig").heldBytes(cur_st) else dsv41_store.stateBytes(cur_st);
        if (slots) {
            // Running, the request holds the state and bills it; the model parks none.
            try testing.expect(m.dec_state == null and first.state != null);
            try testing.expectEqual(held, first.residentBytes());
            try testing.expectEqual(@as(u64, 0), thought_point.dsv41StateBytes(&slot));
            try testing.expectEqual(main_running, scheduler.slotStateBytes(&slot));
        } else main_running = scheduler.slotStateBytes(&slot);
        @import("dsv41_sched.zig").publishLive(&sch, &slot, &hc, turns[0..reply_end]);
        first.reset();
        if (slots) {
            // Ended, the state is parked and the model bills it: the same bytes, one state.
            try testing.expect(m.dec_state != null and first.state == null);
            try testing.expectEqual(@as(u64, 0), first.residentBytes());
            try testing.expectEqual(held, thought_point.dsv41StateBytes(&slot));
            try testing.expectEqual(main_parked, scheduler.slotStateBytes(&slot));
        } else main_parked = scheduler.slotStateBytes(&slot);
        const parked_layers = (try dsv41_model.currentState(m)).?.layers.ptr;
        var target = try KVCache.initWithConfig(a, m.cfg.layers, dense);
        defer target.deinit();
        var off: usize = 0;
        const res = dsv41_prefix.rollbackLive(&hc, m, &target, &off, fx.xfm.s, turns, false, .{}, null) orelse return error.NoRollback;
        try testing.expectEqual(reply_end, res.matched);
        var hit = try continueBytesAs(a, fx, turns, reply_end, 6, if (slots) &next else null);
        defer hit.deinit(a);
        if (slots) {
            // The next turn took the parked state itself over: rolled back in RAM, not rebuilt.
            try testing.expect(m.dec_state == null and next.state != null);
            try testing.expectEqual(parked_layers, next.state.?.layers.ptr);
            try testing.expectEqualSlices(u8, main_hit.items, hit.items);
        } else try main_hit.appendSlice(a, hit.items);
        next.reset();
        var cold = try continueBytesAs(a, fx, &other, 0, 6, if (slots) &miss else null);
        defer cold.deinit(a);
        if (slots) {
            // A miss serves from the parked state reset: still one state, the miss request's.
            try testing.expect(m.dec_state == null and next.state == null and miss.state != null);
            try testing.expectEqualSlices(u8, main_miss.items, cold.items);
        } else try main_miss.appendSlice(a, cold.items);
        miss.reset();
    }
}

test "dsv41 engine: a slot's first forward whose pipeline wait fails, or whose request already holds a state, moves no state and fails by name (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dsv41_model = @import("dsv41_model.zig");
    const fx = try heldStq();
    const m = fx.model();
    var buf: [40]u32 = undefined;
    const turns = fx.prompt(&buf);
    try fx.xfm.resetCache();
    var ctx = fx.xfm.defaultCtx();
    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, turns[0..12]));
    const parked = (try dsv41_model.currentState(m)).?.layers.ptr;
    var r: dsv41_model.Request = .{};
    defer r.deinit();
    ctx = fx.xfm.defaultCtx();
    ctx.arch_ctx.dsv41.request = &r;
    ctx.cache.step = 12;
    m.drain_fault = error.Dsv41TestDrainFault;
    try expectError(error.Dsv41TestDrainFault, forwardIds(&fx.xfm, &ctx, turns[12..13]));
    m.drain_fault = null;
    try testing.expect(m.bound == null and r.state == null);
    try testing.expectEqual(parked, m.dec_state.?.layers.ptr);
    // A request holding a state of its own beside the parked one breaks the one-state rule: refused, both kept.
    var two: dsv41_model.Request = .{ .state = try dsv41_model.newState(m) };
    defer two.deinit();
    ctx.arch_ctx.dsv41.request = &two;
    try expectError(error.Dsv41TwoStatesResident, forwardIds(&fx.xfm, &ctx, turns[12..13]));
    try testing.expect(m.bound == null and two.state != null);
    try testing.expectEqual(parked, m.dec_state.?.layers.ptr);
    // The wait that succeeds hands the parked state over, and the forward runs on it.
    ctx.arch_ctx.dsv41.request = &r;
    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, turns[12..13]));
    try testing.expect(m.bound == &r and m.dec_state == null);
    try testing.expectEqual(parked, r.state.?.layers.ptr);
    try testing.expectEqual(@as(usize, 13), r.position());
}

test "dsv41 engine: a record of the live state picks only while the model runs that state: a miss resets it, and the old record never matches what follows (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const pc = @import("../prefix_cache.zig");
    const fx = try heldStq();
    const m = fx.model();
    var buf: [40]u32 = undefined;
    const turns = fx.prompt(&buf);
    var hc = pc.HotPrefixCache.init(a, 4);
    defer hc.deinit();
    try fx.xfm.resetCache();
    var ctx = fx.xfm.defaultCtx();
    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, turns[0..12]));
    var cp = try dsv41_prefix.capture(a, m, 12);
    defer cp.deinit(a);
    const live = dsv41_prefix.liveOf(&hc);
    try live.keep(a, m, &cp, null);
    ctx = fx.xfm.defaultCtx();
    ctx.cache.step = 12;
    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, turns[12..20]));
    try live.publish(a, m, turns[0..20], false, 0, null);
    try testing.expect(try live.pick(m, turns[0..30], false, 30) != null);
    // A miss: the next prompt's forward from the start resets the state, the same length as the record's.
    var other: [20]u32 = undefined;
    for (&other, 0..) |*t, i| t.* = turns[(i * 7 + 5) % turns.len];
    try fx.xfm.resetCache();
    ctx = fx.xfm.defaultCtx();
    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, &other));
    try testing.expect(try live.pick(m, turns[0..30], false, 30) == null);
}

test "dsv41 engine: forwards and requests give the same bytes whatever the pool's buffers held: each one handed out, and the free ones, written over (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const fx = try heldStq();
    defer mlx.engine.poison.byte = null;
    const a = testing.allocator;
    var buf: [48]u32 = undefined;
    const ids = fx.prompt(&buf);
    // A one-row prompt, and the narrowest and widest rows a forward after a prefill takes. NaN and a huge finite value.
    for ([_][2]usize{ .{ 1, 1 }, .{ 17, 3 }, .{ 17, 16 } }) |cut| {
        var clean = try greedyBytes(a, &fx.xfm, ids, cut[0], cut[1], 1, null);
        defer clean.deinit(a);
        for ([_]u8{ 0xFF, 0x7F }) |b| {
            mlx.engine.poison.byte = b;
            defer mlx.engine.poison.byte = null;
            var got = try greedyBytes(a, &fx.xfm, ids, cut[0], cut[1], 1, b);
            defer got.deinit(a);
            try testing.expectEqualSlices(u8, clean.items, got.items);
        }
    }
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const prompt = ids[0..12];
    const seeded: SamplingParams = .{ .temperature = 0.8, .top_k = 40, .top_p = 0.95, .seed = 7 };
    const penalized: SamplingParams = .{ .temperature = 0.8, .repeat_penalty = 1.3, .presence_penalty = 0.5, .frequency_penalty = 0.3, .seed = 9 };
    for ([_]Mode{ .serial, .sweep }) |mode| for ([_]SamplingParams{ seeded, .{ .temperature = 0 }, penalized }) |sampling| {
        var clean: std.ArrayList(u32) = .empty;
        defer clean.deinit(a);
        try engineIds(fx, &tok, prompt, 6, sampling, mode, &clean);
        mlx.engine.poison.byte = 0xFF;
        defer mlx.engine.poison.byte = null;
        try fx.xfm.resetCache();
        _ = mlx.engine.poison.free(0xFF);
        var got: std.ArrayList(u32) = .empty;
        defer got.deinit(a);
        try engineIds(fx, &tok, prompt, 6, sampling, mode, &got);
        try testing.expectEqualSlices(u32, clean.items, got.items);
    };
}

test "dsv41 engine: a request gives one text serial and in rounds of any width, after other requests (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const seeded: SamplingParams = .{ .temperature = 0.8, .top_k = 40, .top_p = 0.95, .seed = 7 };
    const cases = [_]SamplingParams{
        seeded,
        .{ .temperature = 0.8, .repeat_penalty = 1.3, .presence_penalty = 0.5, .frequency_penalty = 0.3, .seed = 9 },
        .{ .temperature = 0 },
        .{ .temperature = 0, .repeat_penalty = 1.5 },
    };
    // Serial, one fixed width, every width in turn (`sweep` cycles 1 to 8 rows) and the served adaptive widths.
    const modes = [_]Mode{ .serial, .rows3, .sweep, .adaptive };
    const fx = try heldStq();
    var buf: [48]u32 = undefined;
    const prompt = fx.prompt(&buf)[0..12];
    for (cases, 0..) |sampling, ci| {
        var first: [8]u32 = undefined;
        for (modes, 0..) |mode, mi| {
            var got: std.ArrayList(u32) = .empty;
            defer got.deinit(a);
            try engineIds(fx, &tok, prompt, 8, sampling, mode, &got);
            try testing.expectEqual(@as(usize, 8), got.items.len);
            if (mi == 0) @memcpy(&first, got.items);
            try testing.expectEqualSlices(u32, &first, got.items);
            // Another request between, of another prompt length.
            var other: std.ArrayList(u32) = .empty;
            defer other.deinit(a);
            try engineIds(fx, &tok, fx.prompt(&buf)[0 .. 5 + ci * 3 + mi], 1, seeded, .rows3, &other);
        }
    }
}

test "dsv41 engine: image spans cut at their edges and inside, a chunk of image rows only, two images, a span at row 0 or to the end: the same bytes whether the pool's buffers were written over or not (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const Case = struct { spans: []const [2]usize, cuts: []const usize };
    const cases = [_]Case{
        .{ .spans = &.{.{ 5, 15 }}, .cuts = &.{ 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 40 } },
        .{ .spans = &.{.{ 0, 10 }}, .cuts = &.{ 1, 40 } },
        .{ .spans = &.{ .{ 3, 8 }, .{ 30, 35 } }, .cuts = &.{ 6, 33, 40 } },
        .{ .spans = &.{.{ 30, 40 }}, .cuts = &.{ 39, 40 } },
    };
    const fx = try heldStq();
    defer mlx.engine.poison.byte = null;
    var image = try ImageStandIn.give(a, fx);
    defer image.drop();
    try dsv41_warm.warmOwnImages(fx.model());
    for (cases) |c| {
        var clean = try imageSpanBytes(a, fx, image.rows, c.spans, c.cuts, 3);
        defer clean.deinit(a);
        mlx.engine.poison.byte = 0xFF;
        defer mlx.engine.poison.byte = null;
        var got = try imageSpanBytes(a, fx, image.rows, c.spans, c.cuts, 3);
        defer got.deinit(a);
        try testing.expectEqualSlices(u8, clean.items, got.items);
    }
}

test "dsv41 engine: at the filters' edges a sampled token is one the filters allow, and the serial draw and the round's draw are the same token (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const fx = try heldStq();
    const vocab = fx.model().cfg.vocab;
    const flags = try testing.allocator.alloc(bool, vocab);
    defer testing.allocator.free(flags);
    const host = try testing.allocator.alloc(f32, vocab);
    defer testing.allocator.free(host);
    const s = mlx.engine.stream();
    const Edge = struct { temp: f32, k: u32, p: f32, greedy: bool = false };
    const edges = [_]Edge{
        .{ .temp = 0.8, .k = 1, .p = 1, .greedy = true },
        .{ .temp = 0.8, .k = 0, .p = 0, .greedy = true },
        .{ .temp = 0.8, .k = @intCast(vocab + 5), .p = 1 },
        .{ .temp = 0.8, .k = @intCast(vocab), .p = 0.5 },
        .{ .temp = 0.0100001, .k = 0, .p = 1 },
        .{ .temp = 1000, .k = 0, .p = 1 },
        .{ .temp = 0.8, .k = 2, .p = 1e-30 },
    };
    const Shape = enum { spread, tie_at_top, all_masked_but_two };
    for (edges) |e| for (std.enums.values(Shape)) |shape| for (0..6) |position| {
        for (host, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * 2654435761 + position * 40503) % 1000)) / 250.0;
        @memset(flags, false);
        const top = std.mem.indexOfMax(f32, host);
        if (shape == .tie_at_top) host[(top + 17) % vocab] = host[top];
        if (shape == .all_masked_but_two) {
            @memset(flags, true);
            flags[(top + 3) % vocab] = false;
            flags[(top + 5) % vocab] = false;
        }
        const mask = mlx.mlx_array_new_data(flags.ptr, &[_]c_int{@intCast(vocab)}, 1, .bool_);
        defer _ = mlx.mlx_array_free(mask);
        const logits = mlx.mlx_array_new_data(host.ptr, &[_]c_int{ 1, 1, @intCast(vocab) }, 3, .float32);
        defer _ = mlx.mlx_array_free(logits);
        const sampling = SamplingParams{ .temperature = e.temp, .top_k = e.k, .top_p = e.p, .draw = position, .draw_root = 5, .suppress_mask = if (shape == .all_masked_but_two) mask else null };
        const serial = try sampler.sampleTokenLazy(logits, sampling, s);
        defer _ = mlx.mlx_array_free(serial);
        var drawn: i32 = -1;
        try mlx.check(mlx.mlx_array_eval(serial));
        try mlx.check(mlx.mlx_array_item_int32(&drawn, serial));
        const round = try dsv41_serving.sampledDraws(sampling, logits, 1, s);
        defer _ = mlx.mlx_array_free(round);
        var in_round: i32 = -1;
        try mlx.check(mlx.mlx_array_eval(round));
        try mlx.check(mlx.mlx_array_item_int32(&in_round, round));
        try testing.expectEqual(drawn, in_round);
        try testing.expect(drawn >= 0 and drawn < vocab and !flags[@intCast(drawn)]);
        if (e.greedy and shape == .spread) try testing.expectEqual(@as(i32, @intCast(top)), drawn);
    };
}

test "dsv41 sampled rounds: a request stopped by max_tokens inside a round is the prefix of the longer one, at every verify width, and every width gives one text (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const fx = try heldStq();
    const a = testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var buf: [48]u32 = undefined;
    const prompt = fx.prompt(&buf)[0..17];
    const cases = [_]SamplingParams{
        .{ .temperature = 0.8, .top_k = 40, .top_p = 0.95, .seed = 7 },
        .{ .temperature = 0.8, .repeat_penalty = 1.3, .presence_penalty = 0.5, .frequency_penalty = 0.3, .seed = 9 },
    };
    // A fixed width, and the sweep through every width.
    const diags = [_]DrafterDiag{ .{ .rows = 5 }, .sweep };
    const block: usize = fx.model().cfg.dspark.block;
    for (cases) |sampling| {
        var base: std.ArrayList(u32) = .empty;
        defer base.deinit(a);
        for (diags, 0..) |diag, di| {
            var full: std.ArrayList(u32) = .empty;
            defer full.deinit(a);
            try roundIds(fx, &tok, prompt, 12, sampling, diag, &full);
            try testing.expectEqual(@as(usize, 12), full.items.len);
            if (di == 0) try base.appendSlice(a, full.items) else try testing.expectEqualSlices(u32, base.items, full.items);
            // The first token, and both sides of a round's width (a varying width's: the stages' block).
            const w: usize = switch (diag) {
                .rows => |r| r,
                else => block,
            };
            for ([_]usize{ 1, w, w + 1 }) |n| {
                var cut: std.ArrayList(u32) = .empty;
                defer cut.deinit(a);
                try roundIds(fx, &tok, prompt, @intCast(n), sampling, diag, &cut);
                errdefer std.debug.print("{any} cut at {d}\n", .{ diag, n });
                try testing.expectEqualSlices(u32, full.items[0..n], cut.items);
            }
        }
    }
}

test "dsv41 engine: a verify of w rows cut back to a accepted drafts continues, bit for bit, as the serial feed of a + 1 tokens, at the widths and accepted counts at their edges (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const fx = try heldStq();
    const widest: usize = @min(dsv41_dspark.dsv41_max_verify_rows, fx.model().exactVerifyRows());
    var buf: [120]u32 = undefined;
    const ids = fx.prompt(&buf);
    // Past the window: the cut rows leave it within the tail and are read back as their pooled rows.
    const tail = fx.model().cfg.window + 2;
    // The narrowest widths, both sides of the widest pass that still queues its routed chains, and the widest.
    const spec: usize = dsv41_config.route_spec_rows;
    const widths = [_]usize{ 1, 2, spec, spec + 1, widest };
    // Odd and even leads, under and past two windows.
    for ([_]usize{ 9, 16, 33 }) |lead| {
        var serial: [dsv41_dspark.dsv41_max_verify_rows + 1]?[32]u8 = @splat(null);
        var last_w: usize = 0;
        for (widths) |w| {
            if (w <= last_w or w > widest) continue;
            last_w = w;
            // No draft accepted, half of them, all of them.
            var last_a: ?usize = null;
            for ([_]usize{ 0, (w - 1) / 2, w - 1 }) |accepted| {
                if (last_a != null and accepted <= last_a.?) continue;
                last_a = accepted;
                const k = accepted + 1;
                if (serial[k] == null) {
                    try fx.xfm.resetCache();
                    var ctx = fx.xfm.defaultCtx();
                    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, ids[0..lead]));
                    for (0..k) |j| _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, ids[lead + j ..][0..1]));
                    serial[k] = try tailDigest(fx, &ctx, ids, lead + 40, tail);
                }
                try fx.xfm.resetCache();
                var ctx = fx.xfm.defaultCtx();
                _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, ids[0..lead]));
                const v = try dsv41_serving.dsv41VerifyImpl(&fx.xfm, &ctx, ids[lead..][0..w]);
                defer _ = mlx.mlx_array_free(v);
                try mlx.check(mlx.mlx_array_eval(v));
                try dsv41_serving.dsv41FinishImpl(&fx.xfm, &ctx, accepted);
                const got = try tailDigest(fx, &ctx, ids, lead + 40, tail);
                testing.expectEqualSlices(u8, &serial[k].?, &got) catch |e| {
                    std.debug.print("lead {d} width {d} accepted {d}\n", .{ lead, w, accepted });
                    return e;
                };
            }
        }
    }
}

test "dsv41 engine: on the release's layout (FP8 trunk, MXFP4 experts) on Sushi Cooler a seeded DSpark request says one text whatever its rounds cost (DSV41_TINY)" {
    try mlx.requireGpu();
    const fx = try heldTiny();
    try testing.expect(fx.model().onEngine());
    // Its FP8 linears and FP4 experts take MLX's product plan by row count: rows differ by width.
    try testing.expect(!fx.model().widthExact());
    try expectOneTextAtEveryCost(fx, .{ .temperature = 0.8, .top_k = 40, .top_p = 0.95, .seed = 7 });
}

test "dsv41 engine: on the release's layout (FP8 trunk, MXFP4 experts) on Sushi Cooler a greedy DSpark request says one text whatever its rounds cost (DSV41_TINY)" {
    try mlx.requireGpu();
    const fx = try heldTiny();
    try testing.expect(fx.model().onEngine());
    try testing.expect(!fx.model().widthExact());
    try expectOneTextAtEveryCost(fx, .{ .temperature = 0.0 });
}

test "dsv41 engine: a wide forward's in-use peak is its cap's shape sum, a resident load's cap pricing no spill pool, under, at and past one router tile; between two 2,048-row chunks the pool holds no more than the request's billed state, its rows' growth and a page an array (DSV41_STQ_TINY, DSV41_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const wide_bytes = @import("dsv41_wide_bytes.zig");
    const pool_class = @import("../tensor/pool_class.zig");
    // Page-sized tables and constants the shape sum counts that a route of these fixtures reuses: 10 on the STQ tinies.
    const pages_over: u64 = 16 * pool_class.page_bytes;
    // DSV41_STQ_TINY_PM is not loaded: it differs from DSV41_STQ_TINY only in its experts' tile order, which the fill
    // reshuffles into before the slab (`expert_stream.GroupedLayer.fillSpan`), so no forward's pool sees it.
    var ran = false;
    for ([_][:0]const u8{ "DSV41_STQ_TINY", "DSV41_TINY" }) |env| {
        const fx = (if (std.mem.eql(u8, env, "DSV41_STQ_TINY")) heldStq() else heldTiny()) catch |e| switch (e) {
            error.SkipZigTest => continue,
            else => return e,
        };
        defer mlx.engine.budget(std.math.maxInt(u64)) catch {};
        const c = &fx.model().cfg;

        // A wide forward's in-use peak, one row in, against its cap's shape sum.
        const top: usize = 8192;
        {
            const ids = try a.alloc(u32, top + 1);
            defer a.free(ids);
            _ = fx.prompt(ids);
            // The router's dense product runs in 2,048-row tiles: one partial tile, one whole, several.
            for ([_]usize{ 512, 2048, top }) |w| {
                try fx.xfm.resetCache();
                var ctx = fx.xfm.defaultCtx();
                // One row first, so the request's state exists before the measured forward.
                _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, ids[0..1]));
                mlx.engine.close();
                const s = mlx.engine.stats();
                const in0 = s.pool_bytes - s.pool_free;
                mlx.engine.resetPoolPeak(.process);
                _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, ids[1 .. 1 + w]));
                // Past the forward's start: less the ids array the caller made.
                const peak = mlx.engine.poolPeak(.process) - in0 - pool_class.poolBytes(4 * w);
                const seq = 1 + w;
                const cap = c.forwardCap(w, seq);
                // Every expert is cached, so the plan is resident and its route makes no spill pool for the cap to bill; the
                // load hands that to the trunk's config and the caller's, which the server bills from.
                if (c.expert_dec != null) {
                    try testing.expect(!c.spill_pools);
                    try testing.expect(!fx.xfm.config.dsv41.?.spill_pools);
                    try testing.expect(!fx.config.dsv41.?.spill_pools);
                }
                // The context term: a grow's slack and its copy, which a chunk at the start of a request does not make.
                const bill_margin = @import("../billing/policy.zig").BILL_MARGIN_BYTES;
                const growth = cap - wide_bytes.bytes(c, w, seq) - bill_margin;
                errdefer std.debug.print("{s} {d} rows: peak {d}, cap {d} (shape sum {d}, growth {d})\n", .{ env, w, peak, cap, wide_bytes.bytes(c, w, seq), growth });
                try testing.expect(peak <= cap - bill_margin);
                try testing.expect(cap <= peak + growth + bill_margin + pages_over);
            }
        }

        // A wide forward with image rows stays within the same shape sum: `engramWrite` and `router` must not leave
        // unbilled image-branch intermediates pinned in the layer scope past their own use.
        {
            var image = try ImageStandIn.give(a, fx);
            defer image.drop();
            const w: usize = top;
            const ids = try a.alloc(u32, w + 1);
            defer a.free(ids);
            _ = fx.prompt(ids);
            for (ids[11..21]) |*t| t.* = c.image_token_id;
            try fx.xfm.resetCache();
            var ctx = fx.xfm.defaultCtx();
            _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, ids[0..1]));
            mlx.engine.close();
            ctx.vision_embeddings = image.rows;
            const s = mlx.engine.stats();
            const in0 = s.pool_bytes - s.pool_free;
            mlx.engine.resetPoolPeak(.process);
            _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, ids[1 .. 1 + w]));
            const peak = mlx.engine.poolPeak(.process) - in0 - pool_class.poolBytes(4 * w);
            const seq = 1 + w;
            const shape_sum = wide_bytes.bytes(c, w, seq);
            errdefer std.debug.print("{s} image {d} rows: peak {d}, shape sum {d}\n", .{ env, w, peak, shape_sum });
            try testing.expect(peak <= shape_sum);
        }

        // Between two 2,048-row chunks: what the pool holds against the state's bill.
        {
            const chunk: usize = 2048;
            // The pool rounds each array the state holds up to its page: a layer's window ring, a compressor's open group
            // (kv and gate), the codes and scales of a KV source's rows and of an owner's keys, a DSpark stage's ring.
            var arrays: u64 = if (fx.config.drafterOn()) c.n_mtp else 0;
            for (0..c.layers) |l| {
                arrays += 1;
                if (c.isKvSource(l)) arrays += if (c.ratios[l] > 1) 4 else 2;
                if (c.isOwner(l)) arrays += 2;
            }
            const pages = arrays * pool_class.page_bytes;
            const ids = try a.alloc(u32, 1 + 2 * chunk);
            defer a.free(ids);
            _ = fx.prompt(ids);
            // A first pass reads the route's experts, so the measured one finds what it reads in place.
            for (0..2) |pass| {
                try fx.xfm.resetCache();
                var ctx = fx.xfm.defaultCtx();
                mlx.engine.close();
                const s0 = mlx.engine.stats();
                const in0 = s0.pool_bytes - s0.pool_free;
                // One row first: each ratio-2 compressor then ends every chunk with a row pending.
                _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, ids[0..1]));
                for (0..2) |k| {
                    const seq = 1 + (k + 1) * chunk;
                    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, ids[seq - chunk .. seq]));
                    if (pass == 0) continue;
                    mlx.engine.close();
                    const s = mlx.engine.stats();
                    const held = s.pool_bytes - s.pool_free - in0;
                    const billed = seq * c.stateBytesPerToken() + c.stateFixedBytes(fx.config.drafterOn());
                    // The rows' slack a grow leaves, which the forward cap's growth term bills.
                    const growth = seq * c.stateBytesPerToken() / dsv41_config.rows_grow_div;
                    errdefer std.debug.print("{s} after {d} rows: the pool holds {d}, the state bills {d} (growth {d})\n", .{ env, seq, held, billed, growth });
                    try testing.expect(held <= billed + growth + pages);
                }
            }
        }
        ran = true;
    }
    if (!ran) return error.SkipZigTest;
}

test "dsv41 engine: the round meter accounts for the served dispatches and waits on a plain and a staged round (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const fx = try heldStq();
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var buf: [48]u32 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    var gen = try prefill_job.initWithOptions(io, a, &fx.xfm, &tok, fx.prompt(&buf)[0..40], 32, .{ .temperature = 0 }, &.{}, .{ .drafter_enabled = true });
    defer gen.deinit(a);
    for ([_]u8{ 1, 3, 3 }, [_]bool{ false, false, true }) |width, fence| {
        gen.drafter_diag = .{ .rows = width };
        var meter = dsv41_dspark.RoundMeter.init(io);
        meter.fence_draft = fence;
        const before = mlx.engine.stats();
        const result = (try dsv41_dspark.measuredRound(&gen, a, &meter)).?;
        defer a.free(result.tokens);
        const after = mlx.engine.stats();
        var dispatches: u64 = 0;
        var waits: u64 = 0;
        for (meter.parts) |part| {
            dispatches += part.dispatches;
            waits += part.waits;
        }
        try testing.expectEqual(after.dispatches - before.dispatches, dispatches);
        try testing.expectEqual(after.waits - before.waits, waits);
        try testing.expect(meter.part(.verify).dispatches > 0);
        try testing.expect(meter.part(.verdict).waits > 0);
        try testing.expectEqual(if (width == 1) @as(u32, 0) else fx.model().cfg.n_mtp, meter.part(.stage).calls);
        try testing.expectEqual(width > 1, meter.part(.markov).dispatches > 0);
        if (fence) {
            try testing.expectEqual(fx.model().cfg.n_mtp, meter.part(.stage).waits);
            try testing.expectEqual(@as(u64, 1), meter.part(.head).waits);
            try testing.expectEqual(@as(u64, 1), meter.part(.markov).waits);
        } else if (width > 1) {
            try testing.expectEqual(@as(u64, 0), meter.part(.stage).waits + meter.part(.head).waits + meter.part(.markov).waits);
            try testing.expectEqual(@as(u64, 1), meter.part(.draft_read).waits);
        }
        try testing.expectEqual(@as(u32, 1), meter.part(.finish).calls);
    }
}

test "dsv41 DSpark: the widest verify probe also traces the following serial row (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const fx = try heldStq();
    const w = @min(dsv41_max_verify_rows, fx.model().exactVerifyRows());
    var cont: [dsv41_max_verify_rows + 1]u32 = undefined;
    for (cont[0 .. w + 1], 0..) |*id, i| id.* = fx.ids[i % fx.ids.len];
    try std.testing.expectEqual(@as(usize, 0), try WidthProbe.at(std.testing.allocator, &fx.xfm, fx.ids[0..8], cont[0 .. w + 1], w, false));
    try std.testing.expectEqual(@as(usize, 0), try WidthProbe.at(std.testing.allocator, &fx.xfm, fx.ids[0..8], cont[0 .. w + 1], 1, false));
    for ([_]usize{ 0, dsv41_max_verify_rows + 1 }) |invalid| {
        try expectError(error.BadProbeWidth, WidthProbe.at(std.testing.allocator, &fx.xfm, fx.ids[0..8], cont[0 .. w + 1], invalid, false));
    }
}

test "dsv41 engine: a full stage block found in history verifies its continuation and leaves the serial successor (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const fx = try heldStq();
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var buf: [48]u32 = undefined;
    const prompt = fx.prompt(&buf)[0..40];
    const block = fx.model().cfg.dspark.block;
    var lookup: [2 * dsv41_max_drafts + 3]u32 = undefined;
    const greedy = SamplingParams{ .temperature = 0 };
    var serial: [24]u32 = undefined;
    {
        var probe = try prefill_job.initWithOptions(io, a, &fx.xfm, &tok, prompt, serial.len, greedy, &.{}, .{ .drafter_enabled = true });
        defer probe.deinit(a);
        var draft = try dsv41_serving.dsv41DraftImpl(&fx.xfm, &probe.ctx, probe.next_token_id);
        defer draft.deinit();
        @memcpy(lookup[0..block], draft.ids[1..]);
        for (lookup[block..][0..block], 0..) |*t, i| t.* = @intCast(47 + i);
        @memcpy(lookup[block * 2 ..][0..3], &[_]u32{ 250, 249, 248 });
        probe.drafter_diag = .{ .rows = 1 };
        for (&serial) |*t| {
            const r = (try spec_dispatch.nextDrafterRound(&probe, a)).?;
            defer a.free(r.tokens);
            t.* = r.tokens[0];
        }
    }
    const Case = struct { allow: bool, shallow: bool = false, drafts: usize };
    const max_copy_drafts = @min(2 * block, fx.model().exactVerifyRows() - 1);
    for ([_]Case{
        .{ .allow = false, .drafts = block },
        .{ .allow = true, .drafts = max_copy_drafts },
        .{ .allow = false, .shallow = true, .drafts = 1 },
        .{ .allow = true, .shallow = true, .drafts = 1 },
    }) |case| {
        try fx.xfm.resetCache();
        var gen = try prefill_job.initWithOptions(io, a, &fx.xfm, &tok, prompt, serial.len, greedy, &.{}, .{ .drafter_enabled = true, .lookup_prompt = lookup[0 .. 2 * block + 3] });
        defer gen.deinit(a);
        gen.drafter_copy = case.allow;
        if (case.shallow) {
            gen.drafter_policy.cost = .{ .plain_ms = 15, .step_ms = 3.3, .draft_ms = 2.7 };
            gen.drafter_policy.calib = .{ .hit = @splat(400), .seen = @splat(1000) };
            gen.drafter_policy.calib_tail = gen.drafter_policy.calib;
        } else {
            gen.drafter_policy.calib.hit = @splat(1000);
            gen.drafter_policy.calib_tail.hit = @splat(1000);
        }
        const result = (try spec_dispatch.nextDrafterRound(&gen, a)).?;
        defer a.free(result.tokens);
        try testing.expectEqual(@as(u32, 0), gen.drafter_stats.copy_rounds);
        try testing.expectEqual(case.drafts, gen.drafter_stats.drafted);
        try testing.expectEqualSlices(u32, serial[0..result.tokens.len], result.tokens);
        gen.drafter_diag = .{ .rows = 1 };
        for (serial[result.tokens.len..]) |expected| {
            const r = (try spec_dispatch.nextDrafterRound(&gen, a)).?;
            defer a.free(r.tokens);
            try testing.expectEqual(expected, r.tokens[0]);
        }
    }
}

test "planned serving runs ablated wide and narrow passes, verification and mixed DSpark ticks under their bills (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    try checkPlannedAblation(dir, false);
}

test "adaptive real plan probes and full-width ablated TP2 draft (DSV41_STQ_TINY_ADAPTIVE)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY_ADAPTIVE") orelse return error.SkipZigTest);
    try checkPlannedAblation(dir, true);
}

fn checkPlannedAblation(dir: []const u8, adaptive: bool) !void {
    const tp = @import("../tp.zig");
    const mode = @import("dsv41_mode.zig");
    const dsv = @import("dsv41_model.zig");
    const plans = @import("dsv41_plan.zig");
    const bill = @import("dsv41_bill.zig");
    const core = @import("../tensor/core.zig");
    const Peak = struct {
        fn begin() u64 {
            mlx.engine.resetPoolPeak(.process);
            return mlx.engine.poolPeak(.process);
        }
        fn check(base: u64, limit: u64) !void {
            try core.sync();
            try testing.expect(mlx.engine.poolPeak(.process) -| base <= limit);
        }
    };
    var fx: EngineFixture = undefined;
    try fx.prepare(dir, null, 64 << 20);
    fx.config.adaptive_tp = adaptive;
    fx.config.overrides.mtp = true;
    fx.config.expert_resident = true;
    try fx.load(dir);
    defer fx.deinit();
    const m = fx.model();
    try testing.expect(m.dspark != null);
    // GroupTicks.blockMax requires joined >= 3 (one >=2-row verify block beside another request)
    // so joined finish_verify_joined and draft_batch probes execute during plans.record.
    const joined_rows: usize = 3;
    try dsv41_serving.applyRows(m, joined_rows, true);
    const reach: usize = 32;
    {
        const own = dsv.ownBegin(m);
        defer dsv.ownEnd(m, own);
        const Need = @import("../tensor/plan/plan_api.zig").region.Need;
        var single_n: Need = .{};
        var single_w: Need = .{};
        if (adaptive) {
            m.adaptive_tp = false;
            defer m.adaptive_tp = true;
            const single = try plans.record(m, m.gpa, reach, 18, joined_rows);
            defer m.gpa.destroy(single);
            defer single.deinit();
            single_n = single.narrow;
            single_w = single.region;
        }
        const saved_size = tp.planned_size;
        const full_inter = m.cfg.moe_inter;
        const greedy_heads = dsv.dry_greedy_heads_for_test;
        const previous = plans.sharded_probes_for_test;
        const p = try plans.record(m, m.gpa, reach, 0, joined_rows);
        m.recorded = p;
        const wide = try plans.regionAt(m, p, 18);
        if (adaptive) {
            try testing.expectEqual(saved_size, tp.planned_size);
            try testing.expectEqual(full_inter, m.cfg.moe_inter);
            try testing.expectEqual(m.cfg.vocab, m.vocab_hi - m.vocab_lo);
            try testing.expectEqual(p.narrow, p.narrow.max(single_n));
            try testing.expectEqual(wide, wide.max(single_w));
            try testing.expect(dsv.dry_greedy_heads_for_test > greedy_heads);
            for ([_]plans.Phase{ .draft, .draft_batch, .joined, .finish_verify, .finish_verify_joined }) |phase| try testing.expect(plans.sharded_probes_for_test.get(phase) > previous.get(phase));
        }
        m.recorded = null;
        m.plans = p;
        try plans.makeArena(m, p);
    }
    var prompt: [18]u32 = undefined;
    const ids = fx.prompt(&prompt);
    const direction = try testing.allocator.alloc(f32, m.cfg.dim);
    defer testing.allocator.free(direction);
    @memset(direction, 0);
    direction[0] = 1;
    var plain: dsv.Request = .{};
    var active: dsv.Request = .{ .ablation = .{ .direction = direction, .strength = 0.75, .profile_idx = 0, .hash = 1 } };
    defer plain.deinit();
    defer active.deinit();
    var ctx = fx.xfm.defaultCtx();
    ctx.cache.end_tokens = reach;
    ctx.arch_ctx.dsv41.request = &plain;
    _ = mlx.mlx_array_free(try forwardIds(&fx.xfm, &ctx, ids[0..1]));
    ctx.cache.step = 0;
    ctx.arch_ctx.dsv41.request = &active;
    for ([_][]const u32{ ids, ids[0..1] }) |chunk| {
        const limit = bill.forwardCapOnWith(&m.cfg, true, @max(chunk.len, dsv41_config.verify_rows), ctx.cache.step + chunk.len, true);
        const base = Peak.begin();
        const logits = try forwardIds(&fx.xfm, &ctx, chunk);
        defer _ = mlx.mlx_array_free(logits);
        try mlx.check(mlx.mlx_array_eval(logits));
        try Peak.check(base, limit);
    }
    const step = ctx.cache.step;
    {
        const full_inter = m.cfg.moe_inter;
        if (adaptive) {
            try mode.rebindTpMode(m, 0, 2);
            defer mode.rebindTpMode(m, 0, 1) catch unreachable;
            const old_size = tp.size;
            const old_rank = tp.rank;
            tp.size = 2;
            tp.rank = 0;
            defer {
                tp.size = old_size;
                tp.rank = old_rank;
            }
            // Warm all three greedy-head PSOs before pool refusal / seal, then verify 0 late compiles.
            try dsv41_warm.warmOwnGreedyHead(m);
            const pso_after_warm = core.pipelines;
            const gate = core.poolGate();
            try core.closePool(.refuse);
            defer core.closePool(gate) catch {};
            const input = (try @import("arch.zig").forwardIds(&fx.xfm, &.{1})).?;
            defer _ = mlx.mlx_array_free(input);
            try mlx.check(mlx.mlx_array_eval(input));
            // With no peer attached, the compact head reduces only the local shard.
            var single_cache = ctx.cache.*;
            single_cache.step = plain.position();
            var single_ctx = ctx;
            single_ctx.cache = &single_cache;
            single_ctx.arch_ctx.dsv41.request = &plain;
            single_ctx.argmax_only = true;
            single_ctx.lazy_logits = false;
            // Release this view before the two verifies reuse the request's pair of pick buffers.
            {
                const pick = try dsv41_serving.forwardDsv41With(&fx.xfm, &single_ctx, input, m);
                defer _ = mlx.mlx_array_free(pick);
                try mlx.check(mlx.mlx_array_eval(pick));
                try testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(pick));
                try testing.expectEqual(@as(usize, 1), mlx.mlx_array_size(pick));
            }

            // Multi-row sharded dsv41VerifyImpl with argmax_only=true: unmasked, masked, undersized-mask
            // leader fallback, and follower error when allow_suppress cannot prepare its slice.
            {
                const verify_ids = [_]u32{ ids[0], ids[1], ids[2] };
                var vcache = ctx.cache.*;
                vcache.step = plain.position();
                var vctx = ctx;
                vctx.cache = &vcache;
                vctx.arch_ctx.dsv41.request = &plain;
                vctx.argmax_only = true;
                vctx.allow_suppress = true;
                const prev_sm = fx.xfm.suppress_mask;
                defer fx.xfm.suppress_mask = prev_sm;

                // 1. Unmasked greedy verify returns [L] uint32 with 0 late PSOs.
                fx.xfm.suppress_mask = null;
                const vpick = try dsv41_serving.dsv41VerifyImpl(&fx.xfm, &vctx, &verify_ids);
                defer _ = mlx.mlx_array_free(vpick);
                try mlx.check(mlx.mlx_array_eval(vpick));
                try testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(vpick));
                try testing.expectEqual(@as(usize, 1), mlx.mlx_array_ndim(vpick));
                try testing.expectEqual(verify_ids.len, mlx.mlx_array_size(vpick));
                const unmasked_top0 = (mlx.mlx_array_data_uint32(vpick) orelse return error.TestUnexpectedResult)[0];
                try dsv41_serving.dsv41FinishImpl(&fx.xfm, &vctx, 0);
                // Rewind plain state back to `vcache.step`? No, finishVerify advanced by 1; update vcache.step!
                vcache.step = plain.position();

                // 2. Masked greedy verify suppressing `unmasked_top0` returns [L] uint32 with 0 late PSOs
                //    and never picks the suppressed token id.
                const mask_buf = try testing.allocator.alloc(bool, m.cfg.vocab);
                defer testing.allocator.free(mask_buf);
                @memset(mask_buf, false);
                try testing.expect(unmasked_top0 >= m.vocab_lo and unmasked_top0 < m.vocab_hi);
                mask_buf[unmasked_top0] = true;
                const mask_sh = [_]c_int{@intCast(m.cfg.vocab)};
                // Only fixture allocation may use the pool. An empty mask selects full-vocab gather,
                // which cannot stitch two shards in this peerless test.
                const full_mask = blk: {
                    const owned = mlx.engine.widePhase();
                    defer owned.end();
                    break :blk try mlx.newData(mask_buf.ptr, &mask_sh, .bool_);
                };
                defer _ = mlx.mlx_array_free(full_mask);
                fx.xfm.suppress_mask = full_mask;
                const mpick = try dsv41_serving.dsv41VerifyImpl(&fx.xfm, &vctx, &verify_ids);
                defer _ = mlx.mlx_array_free(mpick);
                try mlx.check(mlx.mlx_array_eval(mpick));
                try testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(mpick));
                try testing.expectEqual(verify_ids.len, mlx.mlx_array_size(mpick));
                try testing.expectEqual(pso_after_warm, core.pipelines);
                const masked_data = mlx.mlx_array_data_uint32(mpick) orelse return error.TestUnexpectedResult;
                for (0..verify_ids.len) |r| try testing.expect(masked_data[r] != unmasked_top0);
                try dsv41_serving.dsv41FinishImpl(&fx.xfm, &vctx, 0);
                vcache.step = plain.position();

                // 3. Undersized suppress_mask on leader (prepareSuppressSlice == false): must NOT bypass
                //    suppression; resolveGreedyHead forces greedy_head=false so ranks stay on allGatherVocab.
                const tiny_mask_data = [_]bool{true};
                const tiny_mask_sh = [_]c_int{1};
                const tiny_mask = blk: {
                    const owned = mlx.engine.widePhase();
                    defer owned.end();
                    break :blk try mlx.newData(&tiny_mask_data, &tiny_mask_sh, .bool_);
                };
                defer _ = mlx.mlx_array_free(tiny_mask);
                fx.xfm.suppress_mask = tiny_mask;
                const gh = try dsv41_serving.resolveGreedyHead(&fx.xfm, m, &vctx);
                try testing.expect(!gh.greedy_head);
                try testing.expect(!gh.use_suppress);

                // 4. TP follower with allow_suppress=true and missing/undersized suppress_mask must fail
                //    with Dsv41InvalidTpPayload rather than silently running unmasked.
                tp.rank = 1;
                defer tp.rank = 0;
                fx.xfm.suppress_mask = null;
                try expectError(error.Dsv41InvalidTpPayload, dsv41_serving.dsv41VerifyImpl(&fx.xfm, &vctx, &verify_ids));
                fx.xfm.suppress_mask = tiny_mask;
                try expectError(error.Dsv41InvalidTpPayload, dsv41_serving.dsv41VerifyImpl(&fx.xfm, &vctx, &verify_ids));
            }
            const draft_base = Peak.begin();
            const sharded_cap = bill.forwardCapOnWith(&m.cfg, true, dsv41_config.verify_rows, step + 1, true);
            var local = try dsv41_serving.dsv41DraftMeasured(&fx.xfm, &ctx, ids[0], 1, null);
            defer local.deinit();
            try testing.expectEqual(full_inter / 2, dsv41_serving.projection_for_test.inter);
            try testing.expectEqual(sharded_cap, dsv41_serving.projection_for_test.cap);
            try Peak.check(draft_base, sharded_cap);
        }
        const base = Peak.begin();
        var draft = try dsv41_serving.dsv41DraftMeasured(&fx.xfm, &ctx, ids[0], 1, null);
        defer draft.deinit();
        try Peak.check(base, bill.forwardCapOnWith(&m.cfg, true, dsv41_config.verify_rows, step + 1, true));
        const verify_base = Peak.begin();
        const logits = try dsv41_serving.dsv41VerifyImpl(&fx.xfm, &ctx, draft.ids);
        defer _ = mlx.mlx_array_free(logits);
        try mlx.check(mlx.mlx_array_eval(logits));
        try Peak.check(verify_base, bill.forwardCapOnWith(&m.cfg, true, dsv41_config.verify_rows, step + draft.ids.len, true));
        try dsv41_serving.dsv41FinishImpl(&fx.xfm, &ctx, 0);
    }
    const reqs = [_]*dsv.Request{ &plain, &active };
    const segs = [_]dsv41_forward.Seg{ .{ .request = &plain, .ids = ids[0..1] }, .{ .request = &active, .ids = ids[1..2] } };
    for ([_]bool{ false, true }) |drafting| {
        const ends = [_]u64{ plain.state.?.n + 1, active.state.?.n + 1 };
        const limit = bill.joinedGroupsCapOnWith(&m.cfg, true, &.{ 1, 1 }, &ends, true);
        const base = Peak.begin();
        if (drafting) {
            var drafts: [2]dsv41_forward.Draft = undefined;
            try dsv41_serving.dsv41DraftBatch(&fx.xfm, &reqs, ids[0..2], &.{ 1, 1 }, &drafts, true);
            defer for (&drafts) |*d| d.deinit();
            for (&drafts) |*d| try testing.expectEqual(@as(usize, 2), d.ids.len);
        } else {
            var views: [2]mlx.mlx_array = undefined;
            try dsv41_serving.forwardRowsViews(&fx.xfm, &segs, false, &views);
            defer for (views) |v| {
                _ = mlx.mlx_array_free(v);
            };
            for (views) |v| try mlx.check(mlx.mlx_array_eval(v));
        }
        try Peak.check(base, limit);
    }
}

test "dsv41 serving: 64-slot joined decode executes B=20, B=32, B=64 via forwardRowsDeferred, forwardRowsViews, draftBatch, and finishGroupVerify without Dsv41RowsWidth, and caps at 16 on SIMD (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const exl3 = @import("sushi_exl3");
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const dsv = @import("dsv41_model.zig");
    const dsv41_plan = @import("dsv41_plan.zig");
    const dsv41_sample_plan = @import("dsv41_sample_plan.zig");

    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    var fx: EngineFixture = undefined;
    try fx.prepare(dir, null, 64 << 20);
    fx.config.stream_mtp_head = true;
    fx.config.overrides.mtp = true;
    fx.config.expert_resident = true;
    try fx.load(dir);
    defer fx.deinit();

    const m = fx.model();
    try testing.expect(m.dspark != null);
    try testing.expectEqual(@as(usize, dsv41_weights.JOINED_NARROW_ROWS), m.maxJoinedRows());
    m.serves_rows = true;
    m.joined_rows_cap = 0;
    defer m.serves_rows = false;

    const reach: usize = @min(@as(usize, m.cfg.max_pos), 64);
    const n_max: usize = dsv41_store.max_joined_slots;
    var buf: [96]u32 = undefined;
    const tokens = fx.prompt(&buf);

    var reqs: [n_max]dsv.Request = @splat(.{});
    defer for (&reqs) |*r| r.deinit();
    var seg_ids: [n_max][1]u32 = undefined;
    var segs: [n_max]dsv41_forward.Seg = undefined;
    var rptrs: [n_max]*dsv.Request = undefined;
    var t1s: [n_max]u32 = undefined;

    // Seed all 64 requests with live states in the wide region first.
    {
        const own = dsv.ownBegin(m);
        defer dsv.ownEnd(m, own);
        for (0..n_max) |i| {
            const lent = dsv.lend(m, &reqs[i]);
            defer lent.end();
            try dsv.reserveNew(m, reach);
            const pre = try dsv.extend(m, tokens[i % 16 .. i % 16 + 4], .last);
            try mlx.check(mlx.mlx_array_eval(pre));
            _ = mlx.mlx_array_free(pre);
            seg_ids[i] = .{tokens[20 + (i % 32)]};
            segs[i] = .{ .request = &reqs[i], .ids = &seg_ids[i] };
            rptrs[i] = &reqs[i];
            t1s[i] = tokens[20 + (i % 32)];
        }
    }

    // 1. Wide (unplanned) serving entrypoints: B=20, B=32, B=64 via forwardRowsDeferred, dsv41DraftBatch, dsv41FinishGroupVerify.
    for ([_]usize{ 20, 32, 64 }) |B| {
        const lg = try dsv41_serving.forwardRowsDeferred(&fx.xfm, segs[0..B]);
        defer _ = mlx.mlx_array_free(lg);
        try mlx.check(mlx.mlx_array_eval(lg));
        const sh = mlx.getShape(lg);
        try testing.expectEqual(@as(usize, 2), sh.len);
        try testing.expectEqual(@as(c_int, @intCast(B)), sh[0]);
        try testing.expectEqual(@as(c_int, @intCast(m.cfg.vocab)), sh[1]);
        const data = (mlx.mlx_array_data_float32(lg) orelse return error.NoLogits)[0 .. B * m.cfg.vocab];
        for (data[0..@min(data.len, 64)]) |v| try testing.expect(std.math.isFinite(v));
    }

    // 20-slot grouped DSpark draftBatch + verify + finishGroupVerify through dsv41_serving (1 row/slot draft -> 2 rows/slot verify = 40 total rows).
    {
        const B_grp: usize = 20;
        var widths: [B_grp]u32 = @splat(1);
        var drafts: [B_grp]dsv41_forward.Draft = undefined;
        var made_d: usize = 0;
        defer for (drafts[0..made_d]) |*d| d.deinit();
        try dsv41_serving.dsv41DraftBatch(&fx.xfm, rptrs[0..B_grp], t1s[0..B_grp], &widths, &drafts, false);
        made_d = B_grp;

        var v_segs: [B_grp]dsv41_forward.Seg = undefined;
        var opened: usize = 0;
        errdefer for (0..opened) |i| dsv41_forward.dropVerifyReq(&reqs[i]);
        for (0..B_grp) |i| {
            try dsv41_forward.beginVerifyReq(m, &reqs[i], 2);
            opened = i + 1;
            v_segs[i] = .{ .request = &reqs[i], .ids = drafts[i].ids[0..2] };
        }
        const v_lg = try dsv41_serving.forwardRowsDeferred(&fx.xfm, &v_segs);
        defer _ = mlx.mlx_array_free(v_lg);
        try mlx.check(mlx.mlx_array_eval(v_lg));
        try testing.expectEqual(@as(c_int, @intCast(B_grp * 2)), mlx.getShape(v_lg)[0]);

        var accepteds: [B_grp]usize = @splat(1);
        try dsv41_serving.dsv41FinishGroupVerify(&fx.xfm, rptrs[0..B_grp], &accepteds, false);
        opened = 0;
    }

    // 2. Planned serving path (dsv41_plan.record + makeArena + forwardRowsViews -> runJoined) at B=20, B=32, B=64.
    {
        const own_rec = dsv.ownBegin(m);
        defer dsv.ownEnd(m, own_rec);
        const p = try dsv41_plan.record(m, m.gpa, reach, reach, m.servedJoinedRows());
        m.plans = p;
        try dsv41_sample_plan.record(m, p, .{});
        try dsv41_plan.makeArena(m, p);
        try testing.expectEqual(@as(usize, dsv41_weights.JOINED_NARROW_ROWS), p.joined);
        for (0..n_max) |i| try m.makeRequestLogits(&reqs[i]);
    }
    for ([_]usize{ 20, 32, 64 }) |B| {
        var views: [n_max]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (views[0..B]) |*v| if (v.ctx != null) {
            _ = mlx.mlx_array_free(v.*);
            v.* = .{ .ctx = null };
        };
        try dsv41_serving.forwardRowsViews(&fx.xfm, segs[0..B], false, views[0..B]);
        try mlx.check(mlx.mlx_array_eval(views[0]));
        for (views[0..B]) |v| {
            const sh = mlx.getShape(v);
            try testing.expectEqual(@as(usize, 3), sh.len);
            try testing.expectEqual(@as(c_int, 1), sh[0]);
            try testing.expectEqual(@as(c_int, 1), sh[1]);
            try testing.expectEqual(@as(c_int, @intCast(m.cfg.vocab)), sh[2]);
        }
    }

    // 3. Non-NAX SIMD gate (`forceMatrix(false)`): cleanly caps at 16 slots and returns `Dsv41RowsWidth` at B=17.
    {
        const simd_scope = exl3.device.forceMatrix(false);
        defer simd_scope.end();
        try testing.expectEqual(@as(usize, 16), dsv41_store.joinedSlotsCap());
        try testing.expectEqual(@as(usize, 16), m.maxJoinedRows());
        try expectError(error.Dsv41RowsWidth, dsv41_serving.forwardRowsDeferred(&fx.xfm, segs[0..17]));
        var views17: [17]mlx.mlx_array = @splat(.{ .ctx = null });
        try expectError(error.Dsv41RowsWidth, dsv41_serving.forwardRowsViews(&fx.xfm, segs[0..17], false, &views17));
        try expectError(error.Dsv41RowsWidth, dsv41_plan.runJoined(m, segs[0..17], false, &views17));
        var views16: [16]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (&views16) |*v| if (v.ctx != null) {
            _ = mlx.mlx_array_free(v.*);
            v.* = .{ .ctx = null };
        };
        try dsv41_serving.forwardRowsViews(&fx.xfm, segs[0..16], false, &views16);
        try mlx.check(mlx.mlx_array_eval(views16[0]));
    }
}

test "dsv41 generator: head-less lookup rounds keep greedy text the serial decode's, whole, partly wrong and past-output drafts alike (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const hfx = try heldStq();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const ids = hfx.ids;
    const xfm = &hfx.xfm;
    const m = dsv41_state.modelOf(xfm).?;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const greedy = SamplingParams{ .temperature = 0.0 };
    const prompt = ids[0..30];
    const want: u32 = 40;

    // The reference: one row a round, with the stages present (the DSpark state of the same build).
    var serial: std.ArrayList(u32) = .empty;
    defer serial.deinit(a);
    {
        try xfm.resetCache();
        var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, want, greedy, &.{}, .{ .drafter_enabled = true });
        defer gen.deinit(a);
        gen.drafter_diag = .{ .rows = 1 };
        while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
            defer a.free(r.tokens);
            try serial.appendSlice(a, r.tokens);
        }
    }
    try testing.expectEqual(@as(usize, want), serial.items.len);

    // From here the stages are hidden: the load is `--no-mtp` with `SUSHI_LOOKUP_SPEC=1`, the backbone rings carry
    // verify rollback slack (`hasVerifySlack`) with zero `st.ds` stage rings, and rounds draft from lookups alone.
    const lookup_spec = @import("../lookup_spec.zig");
    const head = m.dspark;
    try testing.expect(head != null);
    m.dspark = null;
    m.lookup_spec = true;
    defer {
        m.dspark = head;
        m.lookup_spec = false;
        lookup_spec.resetForTest();
        xfm.resetCache() catch {};
    }
    try testing.expect(m.hasVerifySlack());
    try testing.expect(dsv41_drafter.headOf(xfm, false, null) != null);
    lookup_spec.resetForTest();
    const prm = lookup_spec.params();

    // One-row rounds with no head: the plain round of a lookup load is the serial decode, byte for byte,
    // and the rebuilt state holds zero `st.ds` stage rings.
    {
        try xfm.resetCache();
        try testing.expectEqual(@as(usize, 0), (try @import("dsv41_model.zig").ensureState(m)).ds.len);
        var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, want, greedy, &.{}, .{ .drafter_enabled = true });
        defer gen.deinit(a);
        try testing.expect(gen.drafter_on);
        gen.drafter_diag = .{ .rows = 1 };
        var got: std.ArrayList(u32) = .empty;
        defer got.deinit(a);
        while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
            defer a.free(r.tokens);
            try got.appendSlice(a, r.tokens);
        }
        try testing.expectEqualSlices(u32, serial.items, got.items);
    }

    // Lookup rounds: the context is the prompt, the output the model is about to write, and the prompt again, so the
    // generated tail matches the output's start. `spoil` makes every n-th copied token wrong: a verify that keeps a prefix of
    // its rows and rolls the rest back, at every width up to the cap. The last case opts in to `global_tokens` and has no
    // context of its own (`no_ctx`): earlier requests' outputs (published at `deinit`) supply the cross-request index.
    lookup_spec.resetForTestWith(.{ .global_tokens = 4096 });
    const Case = struct { spoil: usize, no_ctx: bool = false };
    for ([_]Case{
        .{ .spoil = 0 },
        .{ .spoil = 3 },
        .{ .spoil = 7 },
        .{ .spoil = 11 },
        .{ .spoil = 0, .no_ctx = true },
    }) |case| {
        const segment = prompt.len + serial.items.len;
        const ctx = try a.alloc(u32, segment + prompt.len);
        defer a.free(ctx);
        @memcpy(ctx[0..prompt.len], prompt);
        @memcpy(ctx[prompt.len..][0..serial.items.len], serial.items);
        if (case.spoil > 0) {
            ctx[prompt.len + 2] +%= 1;
            var i: usize = case.spoil;
            while (i < serial.items.len) : (i += case.spoil) ctx[prompt.len + i] +%= 1;
        }
        @memcpy(ctx[segment..], prompt);
        try xfm.resetCache();
        var gen = try prefill_job.initWithOptions(io, a, xfm, &tok, prompt, want, greedy, &.{}, .{
            .drafter_enabled = true,
            .lookup_prompt = if (case.no_ctx) null else ctx,
        });
        defer gen.deinit(a);
        gen.drafter_copy = true;
        var got: std.ArrayList(u32) = .empty;
        defer got.deinit(a);
        while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
            defer a.free(r.tokens);
            try got.appendSlice(a, r.tokens);
        }
        try testing.expectEqualSlices(u32, serial.items, got.items);
        try testing.expect(gen.lookup_spec_used);
        const st = gen.drafter_stats;
        try testing.expect(st.copy_accepted <= st.copy_drafted);
        if (case.spoil == 0 and !case.no_ctx) try testing.expect(st.copy_rounds > 0 and st.copy_accepted == st.copy_drafted);
        // No round is wider than the policy's cap, and none carries more than `max_draft` drafts.
        if (prm.width_cap + 1 < st.rows_hist.len) for (st.rows_hist[prm.width_cap + 1 ..]) |n| try testing.expectEqual(@as(u32, 0), n);
    }

    // Cross-mode prefix checkpoint: capture under `--no-mtp + lookup_spec` (main KV rings only, zero `st.ds` slots)
    // and restore cleanly onto BOTH plain `--no-mtp` (remapping `window + ring_slack -> window`) and `--mtp` (`st.ds`
    // zeroed) with identical next-token continuation, plus TP pack/unpack round-trip across modes.
    {
        const dsv41_model = @import("dsv41_model.zig");
        try xfm.resetCache();
        const pref = try dsv41_model.extend(m, prompt, .last);
        defer _ = mlx.mlx_array_free(pref);
        try mlx.check(mlx.mlx_array_eval(pref));
        const st_lookup = try dsv41_model.ensureState(m);
        try testing.expectEqual(@as(usize, 0), st_lookup.ds.len);
        try testing.expectEqual(@as(usize, m.cfg.window + dsv41_config.ring_slack), st_lookup.layers[0].win.cap);
        try testing.expectEqual(@as(usize, 2 * m.cfg.layers), dsv41_snapshot.slotCount(m));

        var cp = try dsv41_prefix.capture(a, m, prompt.len);
        defer cp.deinit(a);
        try testing.expectEqual(@as(usize, 4 * m.cfg.layers), cp.layers.len);

        const packed_lookup = try dsv41_snapshot.packRestoredState(a, m, st_lookup);
        defer a.free(packed_lookup);
        const hist_copy = try a.dupe(u32, st_lookup.hist.items);
        defer a.free(hist_copy);

        // 1. Restore onto plain `--no-mtp` (`dspark == null, lookup_spec == false`).
        m.dspark = null;
        m.lookup_spec = false;
        try xfm.resetCache();
        try dsv41_prefix.restore(m, &cp, prompt);
        const st_plain = try dsv41_model.ensureState(m);
        try testing.expectEqual(@as(usize, 0), st_plain.ds.len);
        try testing.expectEqual(@as(usize, m.cfg.window), st_plain.layers[0].win.cap);
        const next_plain = try dsv41_model.extend(m, &.{serial.items[0]}, .last);
        defer _ = mlx.mlx_array_free(next_plain);
        try mlx.check(mlx.mlx_array_eval(next_plain));
        // TP pack/unpack from lookup_spec -> plain `--no-mtp`.
        try dsv41_snapshot.unpackRestoredState(m, prompt.len, prompt.len, hist_copy, packed_lookup);

        // 2. Restore onto `--mtp` (`dspark != null, lookup_spec == false`).
        m.dspark = head;
        m.lookup_spec = false;
        try xfm.resetCache();
        try dsv41_prefix.restore(m, &cp, prompt);
        const st_mtp = try dsv41_model.ensureState(m);
        try testing.expectEqual(@as(usize, m.cfg.n_mtp), st_mtp.ds.len);
        try testing.expectEqual(@as(usize, m.cfg.window + dsv41_config.ring_slack), st_mtp.layers[0].win.cap);
        const next_mtp = try dsv41_model.extend(m, &.{serial.items[0]}, .last);
        defer _ = mlx.mlx_array_free(next_mtp);
        try mlx.check(mlx.mlx_array_eval(next_mtp));
        // TP pack/unpack from lookup_spec -> `--mtp`.
        try dsv41_snapshot.unpackRestoredState(m, prompt.len, prompt.len, hist_copy, packed_lookup);

        // Restore lookup_spec state for defer cleanup.
        m.dspark = null;
        m.lookup_spec = true;
    }
}
