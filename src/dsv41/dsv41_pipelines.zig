//! DeepSeek's load and the engine's pipeline manifest (`src/pipeline_manifest.zig`): which manifest a load starts from,
//! what it makes ahead of the warm, and the manifest it leaves behind. Every case is one `[pipelines]` line.

const std = @import("std");
const manifest = @import("../pipeline_manifest.zig");
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const shared = @import("../arch/cooler_pipelines.zig");
const dsv41_loop = @import("dsv41_loop.zig");
const expectError = @import("../test_expect.zig").expectError;

const ModelConfig = model_mod.ModelConfig;

/// DeepSeek's variables that select which kernels the engine makes or what their source says (beside
/// `cooler_pipelines.recipe_env`).
const recipe_env = [_][*:0]const u8{
    "SUSHI_DSV41_COMPOSED",
    "SUSHI_DSV41_DSPARK_EXACT",
    "SUSHI_DSV41_DSPARK_ROWS",
    "SUSHI_DSV41_HEAD_ROWS",
    "SUSHI_DSV41_STQ_ROUTER_SCALE",
    "SUSHI_DSV41_CAPTURE_LEAN",
    "SUSHI_DSV41_ATTN_SMAT",
    "SUSHI_DSV41_INDEX_SMAT",
    "SUSHI_LOOP_LIVE",
    "SUSHI_LOOKUP_SPEC",
    "SUSHI_LOOKUP_WIDTH",
    "SUSHI_DSV41_M5U_MARKOV_TGS",
};

fn m5uEnvBool(raw: ?[*:0]const u8) ?bool {
    const p = raw orelse return null;
    const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
    if (s.len == 0) return null;
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on")) return true;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off")) return false;
    return null;
}

/// Mirrors `dsv41_mla.woPairOptOn()` without pulling `dsv41_forward` into the `dsv41` unit closure.
fn m5uWoPairOn() bool {
    if (m5uEnvBool(std.c.getenv("SUSHI_DSV41_M5U_WO_PAIR"))) |v| return v;
    return m5uEnvBool(std.c.getenv("SUSHI_M5U_KERNEL_OPT")) orelse true;
}

/// Mirrors `dsv41_kernels.markovGridGroups` cap toggle without pulling `dsv41_forward` into `dsv41`.
fn m5uMarkovCapOn() bool {
    if (m5uEnvBool(std.c.getenv("SUSHI_DSV41_M5U_MARKOV_CAP"))) |v| return v;
    return m5uEnvBool(std.c.getenv("SUSHI_M5U_KERNEL_OPT")) orelse true;
}

/// What a DeepSeek load's pipeline manifest is keyed by: the pack geometry, quant/tile layout, residency, expert drop,
/// drafter state, and kernel-selecting env vars; the build part is `cooler_pipelines.buildKey`. Pure over `config` so
/// `model_load.beginPipelinesAsync` can overlap Metal pipeline preloading with trunk weight I/O.
pub fn scopeKey(config: *const ModelConfig) [16]u8 {
    const dsv41_config = @import("dsv41_config.zig");
    const c = dsv41_config.ofPtr(config) orelse return @splat('0');
    const eff_dspark_block: u32 = if (config.drafterOn() and config.loop.folded_dspark_block_size > 0)
        config.loop.folded_dspark_block_size
    else
        c.dspark.block;
    var d: manifest.Digest = .{};
    d.add("model type", config.model_type);
    for ([_]struct { []const u8, u64 }{
        .{ "vocab", c.vocab },
        .{ "dim", c.dim },
        .{ "layers", c.layers },
        .{ "heads", c.heads },
        .{ "head dim", c.head_dim },
        .{ "rope dim", c.rope_dim },
        .{ "q lora", c.q_lora },
        .{ "o lora", c.o_lora },
        .{ "o groups", c.o_groups },
        .{ "window", c.window },
        .{ "experts", c.experts },
        .{ "top k", c.top_k },
        .{ "moe inter", c.moe_inter },
        .{ "swiglu limit", @as(u32, @bitCast(c.swiglu_limit)) },
        .{ "norm topk", @intFromBool(c.norm_topk) },
        .{ "kv sources", c.kv_sources },
        .{ "index sources", c.index_sources },
        .{ "index heads", c.index_heads },
        .{ "index head dim", c.index_head_dim },
        .{ "index topk", c.index_topk },
        .{ "cand source", @bitCast(@as(i64, c.cand_source)) },
        .{ "candidate blocks", c.cand_blocks },
        .{ "cand block size", c.cand_block_size },
        .{ "hc mult", c.hc_mult },
        .{ "hc iters", c.hc_iters },
        .{ "engram n", c.engram.n },
        .{ "engram head dim", c.engram.head_dim },
        .{ "engram max ngram", c.engram.max_ngram },
        .{ "engram heads", c.engram.heads },
        .{ "n mtp", c.n_mtp },
        .{ "dspark block", eff_dspark_block },
        .{ "dspark n targets", c.dspark.n_targets },
        .{ "dspark experts", c.dspark.experts },
        .{ "dspark top k", c.dspark.top_k },
        .{ "dspark rank", c.dspark.rank },
        .{ "dspark", @intFromBool(config.drafterOn()) },
        .{ "expert layout", @backingInt(config.expert_layout) },
        .{ "tile order", @backingInt(config.expert_tile_order) },
        .{ "expert codebook", if (c.expert_dec) |dec| @backingInt(dec.codebook) else 0x100 },
        .{ "expert window", if (c.expert_dec) |dec| @backingInt(dec.window) else 0x100 },
        .{ "expert table", if (c.expert_dec) |dec| (dec.table orelse 0x100) else 0x100 },
        .{ "expert rate", config.expert_quant_rate.n },
        .{ "expert rates lo", @truncate(config.expert_quant_rates orelse 0) },
        .{ "expert rates hi", @truncate((config.expert_quant_rates orelse 0) >> 64) },
        .{ "trunk codebook", if (c.trunk_dec) |dec| @backingInt(dec.codebook) else 0x100 },
        .{ "trunk window", if (c.trunk_dec) |dec| @backingInt(dec.window) else 0x100 },
        .{ "trunk table", if (c.trunk_dec) |dec| (dec.table orelse 0x100) else 0x100 },
        .{ "trunk rate", if (config.trunk_quant_rate) |r| r.n else 0 },
        .{ "rate groups", @max(c.rate_groups, config.expert_rate_groups) },
        .{ "streamed", @intFromBool(config.expert_streaming) },
        .{ "resident", @intFromBool(config.expert_resident) },
        .{ "has vision", @intFromBool(c.vision != null) },
    }) |f| d.addInt(f[0], f[1]);
    d.add("ratios", c.ratios[0..@min(c.layers, c.ratios.len)]);
    for (c.dspark.targets[0..@min(c.dspark.n_targets, c.dspark.targets.len)]) |tl| d.addInt("dspark target", tl);
    for (c.engram.layers[0..@min(c.engram.n, c.engram.layers.len)]) |el| d.addInt("engram layer", el);
    for (c.engram.rows[0..@min(c.engram.n, c.engram.rows.len)]) |er| d.addInt("engram rows", er);
    if (c.vision) |v| {
        for ([_]struct { []const u8, u64 }{
            .{ "vision layers", v.layers },
            .{ "vision hidden", v.hidden },
            .{ "vision heads", v.heads },
            .{ "vision inter", v.inter },
            .{ "vision patch", v.patch },
            .{ "vision downsample", v.downsample },
            .{ "vision max tokens", v.max_tokens },
        }) |f| d.addInt(f[0], f[1]);
    }
    for (recipe_env) |name| if (std.c.getenv(name)) |v| d.add(std.mem.span(name), std.mem.span(v));
    d.addInt("m5u wo pair", @intFromBool(m5uWoPairOn()));
    d.addInt("m5u markov cap", @intFromBool(m5uMarkovCapOn()));
    if (dsv41_config.verifyMaskTau() > 0.0) d.addInt("verify mask", 1);
    const has_slack = config.drafterOn() or c.lookupSpecOn(config.drafterOn());
    if (has_slack) {
        const tp_active = @import("../tp_types.zig").on() or
            (if (config.tp.size) |sz| sz > 1 else false) or
            config.tp.ibv_devices != null;
        const vslack = dsv41_config.verifySlackFor(config.expert_resident, tp_active, @import("sushi_trellis").kernels.gemmNaxOn());
        if (vslack > dsv41_config.ring_slack) d.addInt("burst edit slack", vslack);
    }
    if (c.lookupSpecOn(config.drafterOn())) {
        d.addInt("lookup spec", 1);
        d.addInt("lookup width", @import("../lookup_spec.zig").params().width_cap);
    }
    if (config.loop.spec.isRequested() or config.loop.active) {
        const eff_depth: u32 = if (config.loop.active or config.loop.probed) config.loop.depth else (config.loop.spec.depth orelse 0);
        d.addInt("loop active", 1);
        if (eff_depth >= 2) d.addInt("loop multi pass", 1);
        d.addInt("loop trained passes", config.loop.trained_passes);
        if (config.loop.folded_rate_n != 0) d.addInt("loop folded rate n", config.loop.folded_rate_n);
        if (config.drafterOn() and config.loop.folded_dspark_rate_n != 0) {
            d.addInt("loop folded dspark rate n", config.loop.folded_dspark_rate_n);
            if (config.loop.folded_dspark_has_extras) d.addInt("loop folded dspark extras", 1);
            if (config.loop.folded_dspark_block_size != 0) d.addInt("loop folded dspark block size", config.loop.folded_dspark_block_size);
        }
        if (config.loop.delta_rms_match) d.addInt("loop delta rms match", 1);
        const early_exit_active = if (config.loop.active)
            (config.loop.exit_cos > 0 and config.loop.exit_cos < @import("../loop_spec.zig").default_exit_cos)
        else
            dsv41_loop.resolveEarlyExitCos(config.loop.spec) > 0;
        if (!@import("../tp_types.zig").on() and eff_depth >= 3 and early_exit_active) d.addInt("loop early exit", 1);
        const rw = dsv41_loop.ringWindow();
        if (rw != 0) d.addInt("loop ring window", rw);
    }
    shared.addRecipeEnv(&d);
    return d.hex();
}

// ── Tests ──

const testing = std.testing;
const mlx = @import("../tensor.zig");
const dsv41_model = @import("dsv41_forward_call.zig");
const dsv41_mla = @import("dsv41_forward_call.zig");
const dsv41_warm = @import("dsv41_forward_call.zig");
const dsv41_model_test = @import("dsv41_fixture_io.zig");
const Plan = shared.Plan;
const forget = shared.forget;
const rewriteLate = shared.rewriteLate;
const begin = shared.begin;
const Case = shared.Case;
const trunk_mod = @import("../trunk.zig");
const tokenizer_mod = @import("../text_chat.zig").tokenizer;
const dsv41_state = @import("dsv41_state.zig");
const test_support = @import("../test_support.zig");
const dsv41_serving = @import("dsv41_serving.zig");
const dsv41_scope = @import("dsv41_scope.zig");

/// A tiny STQ DeepSeek served on the engine of our own, as a load builds it, without the warm.
const Served = struct {
    a: std.mem.Allocator,
    config: ModelConfig,
    weights: model_weights.Weights,
    xfm: trunk_mod.Trunk,
    tok: tokenizer_mod.Tokenizer,
    ids: []u32,
    was_enabled: bool,

    fn init(self: *Served, a: std.mem.Allocator) !void {
        const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
        const io = std.Io.Threaded.global_single_threaded.io();
        self.a = a;
        self.was_enabled = mlx.engine.setEnabled(true);
        errdefer test_support.restoreEngine(self.was_enabled);
        var fx = try dsv41_model_test.loadFixture(dir, "fixture_noqat.safetensors");
        defer fx.deinit();
        var sc = dsv41_scope.Scope.plain(a, mlx.gpuStream());
        defer sc.deinit();
        self.ids = try dsv41_model_test.tokens(&sc, &fx);
        errdefer a.free(self.ids);
        self.config = try model_parse.parseConfig(io, a, dir);
        errdefer self.config.deinit(a);
        self.config.expert_streaming = true;
        self.config.stream_mtp_head = true;
        self.config.expert_cache_bytes = 64 << 20;
        self.config.expert_source_dir = try a.dupe(u8, dir);
        self.config.test_skip_warm = true;
        self.weights = try model_weights.loadWeightsForConfig(io, a, dir, &self.config, false);
        errdefer self.weights.deinit();
        self.xfm = try trunk_mod.Trunk.init(io, a, self.config, &self.weights);
        errdefer self.xfm.deinit();
        self.tok = tokenizer_mod.Tokenizer.initEmpty(a);
    }

    fn deinit(self: *Served) void {
        mlx.engine.budget(std.math.maxInt(u64)) catch {};
        self.tok.deinit();
        self.xfm.deinit();
        self.weights.deinit();
        self.config.deinit(self.a);
        self.a.free(self.ids);
        test_support.restoreEngine(self.was_enabled);
    }

    fn model(self: *Served) *dsv41_model.Model {
        return dsv41_state.modelOf(&self.xfm).?;
    }

    /// One load's warm as `initDsv41` runs it: settle the plan, warm what it says, store after a full warm.
    fn load(self: *Served, plan: *Plan) !dsv41_warm.WarmScope {
        const scope = dsv41_serving.warmScopeOf(plan.settle());
        try dsv41_serving.warmAllAt(&self.xfm, self.model(), null, scope, 64);
        if (scope == .all) plan.store();
        return scope;
    }

    /// One wide chunk through the forward a request takes, from the start of the cache when `ids` is the first.
    fn prefillChunk(self: *Served, ids: []const u32) !void {
        var ctx = self.xfm.defaultCtx();
        if ((try dsv41_model.currentState(self.model())) == null) try self.xfm.resetCache();
        ctx.cache.step = if (try dsv41_model.currentState(self.model())) |st| st.n else 0;
        const arr = try mlx.newData(ids.ptr, &[_]c_int{ 1, @intCast(ids.len) }, .int32);
        defer _ = mlx.mlx_array_free(arr);
        const out = try dsv41_serving.forwardDsv41With(&self.xfm, &ctx, arr, self.model());
        defer _ = mlx.mlx_array_free(out);
        if (out.ctx != null) try mlx.check(mlx.mlx_array_eval(out));
    }

    /// 8 greedy tokens of the first prompt, through DSpark rounds.
    fn tokens(self: *Served) ![]u32 {
        const a = self.a;
        try self.xfm.resetCache();
        var gen = try @import("../prefill_job.zig").initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, &self.xfm, &self.tok, self.ids[0..16], 8, .{ .temperature = 0.0 }, &.{}, .{ .drafter_enabled = true });
        defer gen.deinit(a);
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        while (try @import("dsv41_dspark.zig").nextDrafterRound(&gen, a)) |r| {
            defer a.free(r.tokens);
            try out.appendSlice(a, r.tokens);
        }
        return out.toOwnedSlice(a);
    }
};

fn testKey(build: *const [16]u8) manifest.Key {
    return .{ .scope = "5c0pe5c0pe5c0pe5".*, .build = build.* };
}

fn plainBegin(root: std.Io.Dir, key: manifest.Key) Plan {
    return begin(testing.allocator, std.Io.Threaded.global_single_threaded.io(), root, "", key, 0);
}

fn engineDispatches() u64 {
    return mlx.engine.stats().dispatches;
}

test "dsv41 pipelines: a load with no manifest writes one with the wide chunks' recipes, and a load from it skips the engine's forwards, serves the same tokens and compiles none inside a prompt or tiled index scan (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    var served: Served = undefined;
    try served.init(testing.allocator);
    defer served.deinit();
    const m = served.model();
    // The fixture's window of 8 rows is a span the indexer scans a row at a time: a wider one is scored in tiles.
    m.cfg.window = 32;
    const served_tile = m.index_stream_tile;
    defer m.index_stream_tile = served_tile;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const key = testKey("b1b1b1b1b1b1b1b1");

    // A load given no manifest root keeps none, says so, and warms in full.
    var rootless = shared.beginFor(testing.allocator, std.Io.Threaded.global_single_threaded.io(), &served.config).?;
    defer rootless.deinit();
    try testing.expectEqual(Case.off, rootless.case);
    try testing.expect(rootless.root == null);
    try testing.expectEqualStrings("no manifest root was given", rootless.why);
    try testing.expectEqual(dsv41_warm.WarmScope.all, dsv41_serving.warmScopeOf(rootless.settle()));

    var first = plainBegin(tmp.dir, key);
    defer first.deinit();
    try testing.expectEqual(Case.none, first.case);
    const before_full = engineDispatches();
    const state_only = m.state_only_used;
    try testing.expectEqual(dsv41_warm.WarmScope.all, try served.load(&first));
    const full = engineDispatches() - before_full;
    // The wide warm ran before the manifest was stored, so it holds the wide recipes.
    try testing.expect(m.state_only_used > state_only);
    mlx.engine.seal(true);
    defer mlx.engine.seal(false);
    const late_full = mlx.engine.latePipelines();
    const warmed = try served.tokens();
    defer testing.allocator.free(warmed);

    var prompt: [97]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = served.ids[(i * 5 + 3) % served.ids.len];
    try testing.expectEqual(late_full, mlx.engine.latePipelines());
    const streams_full = dsv41_mla.indexStreams();
    // The fixture's context is under one served tile of keys: the smallest tile makes its second chunk span two.
    m.index_stream_tile = dsv41_mla.indexStreamTileMin(&m.cfg, m.act);
    try served.xfm.resetCache();
    try served.prefillChunk(prompt[0..64]);
    try served.prefillChunk(prompt[64..97]);
    try testing.expect(dsv41_mla.indexStreams() > streams_full);
    try testing.expectEqual(late_full, mlx.engine.latePipelines());

    var written = try manifest.lookup(testing.allocator, std.Io.Threaded.global_single_threaded.io(), tmp.dir, key);
    defer written.deinit();
    try testing.expect(written == .same);
    try testing.expect(written.same.recipes.len > 0);

    mlx.engine.seal(false);
    m.index_stream_tile = served_tile;
    var second = plainBegin(tmp.dir, key);
    defer second.deinit();
    try testing.expectEqual(Case.same, second.case);
    const before_skip = engineDispatches();
    const state_only_second = m.state_only_used;
    try testing.expectEqual(dsv41_warm.WarmScope.mlx, try served.load(&second));
    try testing.expect(engineDispatches() - before_skip < full);
    try testing.expectEqual(state_only_second, m.state_only_used);
    mlx.engine.seal(true);
    const late = mlx.engine.latePipelines();
    const from_manifest = try served.tokens();
    defer testing.allocator.free(from_manifest);
    try testing.expectEqualSlices(u32, warmed, from_manifest);
    try served.xfm.resetCache();
    try served.prefillChunk(prompt[0..64]);
    try served.prefillChunk(prompt[64..97]);
    try testing.expectEqual(late, mlx.engine.latePipelines());
    try served.xfm.resetCache();
    const streams_manifest = dsv41_mla.indexStreams();
    m.index_stream_tile = dsv41_mla.indexStreamTileMin(&m.cfg, m.act);
    try served.prefillChunk(prompt[0..64]);
    try served.prefillChunk(prompt[64..97]);
    try testing.expect(dsv41_mla.indexStreams() > streams_manifest);
    try testing.expectEqual(late, mlx.engine.latePipelines());
}

test "dsv41 pipelines: a load whose warm did not finish leaves no manifest, and a later warm writes none in its place" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    defer forget();
    const io = std.Io.Threaded.global_single_threaded.io();
    const key = testKey("c2c2c2c2c2c2c2c2");
    var plan = plainBegin(tmp.dir, key);
    defer plan.deinit();
    try testing.expect(!plan.settle());
    rewriteLate();
    var unfinished = try manifest.lookup(testing.allocator, io, tmp.dir, key);
    defer unfinished.deinit();
    try testing.expect(unfinished == .none);

    plan.store();
    rewriteLate();
    var stored = try manifest.lookup(testing.allocator, io, tmp.dir, key);
    defer stored.deinit();
    try testing.expect(stored == .same);
}

test "dsv41 pipelines: a manifest of another build is recompiled, the warm runs in full, and the older builds' directories go but the newest other's" {
    try mlx.requireGpu();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    defer forget();
    const oldest = testKey("0a0a0a0a0a0a0a0a");
    const old = testKey("0c0c0c0c0c0c0c0c");
    const new = testKey("0b0b0b0b0b0b0b0b");
    const io = std.Io.Threaded.global_single_threaded.io();

    var first = plainBegin(tmp.dir, oldest);
    defer first.deinit();
    try testing.expect(!first.settle());
    first.store();
    try manifest.setWrittenForTest(io, tmp.dir, oldest, 1000);
    var middle = plainBegin(tmp.dir, old);
    defer middle.deinit();
    _ = middle.settle();
    middle.store();
    try manifest.setWrittenForTest(io, tmp.dir, old, 2000);

    var second = plainBegin(tmp.dir, new);
    defer second.deinit();
    try testing.expectEqual(Case.other_build, second.case);
    try testing.expectEqual(dsv41_warm.WarmScope.all, dsv41_serving.warmScopeOf(second.settle()));
    second.store();

    var now = try manifest.lookup(testing.allocator, io, tmp.dir, new);
    defer now.deinit();
    try testing.expect(now == .same);
    var kept = try manifest.lookup(testing.allocator, io, tmp.dir, old);
    defer kept.deinit();
    try testing.expect(kept == .same);
    var gone = try manifest.lookup(testing.allocator, io, tmp.dir, oldest);
    defer gone.deinit();
    try testing.expect(gone == .other);
}

test "dsv41 pipelines: a truncated manifest is reported by name and rebuilt, never trusted" {
    try mlx.requireGpu();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    defer forget();
    const io = std.Io.Threaded.global_single_threaded.io();
    const key = testKey("c1c1c1c1c1c1c1c1");

    var first = plainBegin(tmp.dir, key);
    defer first.deinit();
    try testing.expect(!first.settle());
    first.store();

    var name_buf: [manifest.Key.dir_len]u8 = undefined;
    var path_buf: [64]u8 = undefined;
    const file = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ key.dirName(&name_buf), manifest.file_name });
    const whole = try tmp.dir.readFileAlloc(io, file, testing.allocator, .limited(1 << 30));
    defer testing.allocator.free(whole);
    // A tail cut, whatever size the recipes this GPU recorded make the file: it keeps the fixed header and a digest's
    // length, so the checksum, not the header check, names it.
    try tmp.dir.writeFile(io, .{ .sub_path = file, .data = whole[0 .. whole.len - 1] });

    var second = plainBegin(tmp.dir, key);
    defer second.deinit();
    try testing.expectEqual(Case.unreadable, second.case);
    try testing.expectEqualStrings("ManifestChecksum", second.why);
    try testing.expectEqual(dsv41_warm.WarmScope.all, dsv41_serving.warmScopeOf(second.settle()));
    second.store();

    var rebuilt = try manifest.lookup(testing.allocator, io, tmp.dir, key);
    defer rebuilt.deinit();
    try testing.expect(rebuilt == .same);
    try testing.expectEqual(whole.len, (try tmp.dir.statFile(io, file, .{})).size);
}

test "dsv41 setSeats: resizes idle seats in place and refuses when held or parked" {
    var m: dsv41_model.Model = undefined;
    m.gpa = testing.allocator;
    m.seats = &.{};
    defer if (m.seats.len > 0) testing.allocator.free(m.seats);

    // Initial allocation, grow in place, idempotent same-size call, and shrink in place while idle.
    try dsv41_model.setSeats(&m, 2);
    try testing.expectEqual(@as(usize, 2), m.seats.len);
    try dsv41_model.setSeats(&m, 4);
    try testing.expectEqual(@as(usize, 4), m.seats.len);
    try dsv41_model.setSeats(&m, 4);
    try testing.expectEqual(@as(usize, 4), m.seats.len);
    try dsv41_model.setSeats(&m, 2);
    try testing.expectEqual(@as(usize, 2), m.seats.len);
    for (m.seats, 0..) |*seat, i| try testing.expectEqual(@as(?u8, @intCast(i)), seat.req.seat);

    // Held seat refuses live resize without corrupting existing seats.
    var dummy_req: dsv41_model.Request = .{};
    m.seats[0].holder = &dummy_req;
    try expectError(error.Dsv41SeatsInUse, dsv41_model.setSeats(&m, 3));
    try testing.expectEqual(@as(usize, 2), m.seats.len);
    m.seats[0].holder = null;

    // Parked live state refuses live resize.
    const parked_state: @TypeOf(m.seats[1].req.state.?) = undefined;
    m.seats[1].req.state = parked_state;
    try expectError(error.Dsv41SeatsInUse, dsv41_model.setSeats(&m, 3));
    try testing.expectEqual(@as(usize, 2), m.seats.len);
    m.seats[1].req.state = null;
}

test "dsv41 pipelines: scopeKey keys verifyMaskTau as boolean" {
    const dsv41_config = @import("dsv41_config.zig");
    const own = try dsv41_config.parseText(dsv41_config.release_config);
    const cfg: ModelConfig = (ModelConfig{ .model_type = "deepseek_v41" }).withOwnConfig(own);
    const prev_tau = dsv41_config.verifyMaskTauForTestPtr().*;
    defer dsv41_config.verifyMaskTauForTestPtr().* = prev_tau;
    dsv41_config.verifyMaskTauForTestPtr().* = 0.0;
    const k_off = scopeKey(&cfg);
    dsv41_config.verifyMaskTauForTestPtr().* = 0.12;
    const k_on1 = scopeKey(&cfg);
    dsv41_config.verifyMaskTauForTestPtr().* = 0.25;
    const k_on2 = scopeKey(&cfg);
    try testing.expect(!std.mem.eql(u8, &k_off, &k_on1));
    try testing.expectEqualSlices(u8, &k_on1, &k_on2);
}

test "dsv41 pipelines: scopeKey normalizes default-ON m5u wo pair and k6 trunk with =0 opt-out" {
    const dsv41_config = @import("dsv41_config.zig");
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const wo_env: [*:0]const u8 = "SUSHI_DSV41_M5U_WO_PAIR";
    const k6_env: [*:0]const u8 = "SUSHI_TRELLIS_M5U_K6_TRUNK";
    const opt_env: [*:0]const u8 = "SUSHI_M5U_KERNEL_OPT";
    const saved_wo = if (std.c.getenv(wo_env)) |v| try testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_wo) |v| testing.allocator.free(v);
    defer _ = if (saved_wo) |v| env.setenv(wo_env, v, 1) else env.unsetenv(wo_env);
    const saved_k6 = if (std.c.getenv(k6_env)) |v| try testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_k6) |v| testing.allocator.free(v);
    defer _ = if (saved_k6) |v| env.setenv(k6_env, v, 1) else env.unsetenv(k6_env);
    const saved_opt = if (std.c.getenv(opt_env)) |v| try testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_opt) |v| testing.allocator.free(v);
    defer _ = if (saved_opt) |v| env.setenv(opt_env, v, 1) else env.unsetenv(opt_env);

    const own = try dsv41_config.parseText(dsv41_config.release_config);
    const cfg: ModelConfig = (ModelConfig{ .model_type = "deepseek_v41" }).withOwnConfig(own);

    _ = env.unsetenv(wo_env);
    _ = env.unsetenv(k6_env);
    _ = env.unsetenv(opt_env);
    const k_def = scopeKey(&cfg);

    // Explicit =1/true matches default-ON scopeKey cleanly.
    _ = env.setenv(wo_env, "1", 1);
    _ = env.setenv(k6_env, "true", 1);
    try testing.expectEqualSlices(u8, &k_def, &scopeKey(&cfg));

    // Explicit WO_PAIR=0/false invalidates scopeKey and normalizes identically.
    _ = env.unsetenv(k6_env);
    _ = env.setenv(wo_env, "0", 1);
    const k_wo_off = scopeKey(&cfg);
    try testing.expect(!std.mem.eql(u8, &k_def, &k_wo_off));
    _ = env.setenv(wo_env, "false", 1);
    try testing.expectEqualSlices(u8, &k_wo_off, &scopeKey(&cfg));

    // Explicit K6_TRUNK=0 invalidates scopeKey independently.
    _ = env.unsetenv(wo_env);
    _ = env.setenv(k6_env, "0", 1);
    const k_k6_off = scopeKey(&cfg);
    try testing.expect(!std.mem.eql(u8, &k_def, &k_k6_off));
    try testing.expect(!std.mem.eql(u8, &k_wo_off, &k_k6_off));

    // Umbrella SUSHI_M5U_KERNEL_OPT=0 invalidates scopeKey and differs from default-ON.
    _ = env.unsetenv(k6_env);
    _ = env.setenv(opt_env, "0", 1);
    const k_opt_off = scopeKey(&cfg);
    try testing.expect(!std.mem.eql(u8, &k_def, &k_opt_off));
    _ = env.setenv(wo_env, "1", 1);
    try testing.expect(!std.mem.eql(u8, &k_opt_off, &scopeKey(&cfg)));
}
