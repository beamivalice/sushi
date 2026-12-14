const std = @import("std");
const testTrunk = @import("../test_support.zig").testTrunk;
const cost_profile = @import("qwen4_cost_profile.zig");
const mlx = @import("../mlx.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const trunk = @import("../trunk.zig");
const kv_cache = @import("../kv_cache.zig");
const qwen4_forward = @import("qwen4_forward.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_mtp = @import("qwen4_mtp.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");
const model_mod = @import("../model.zig");
const io_util = @import("../io_util.zig");
const mtp_mod = @import("../mtp.zig");
const round_cost = @import("../round_cost.zig");
const group_planner = @import("../mtp_group_planner.zig");
const depth_bounds = @import("../mtp_depth_bounds.zig");
const Trunk = trunk.Trunk;
const Tokenizer = tokenizer_mod.Tokenizer;
const ForwardCtx = trunk.ForwardCtx;
const kv_disk_cache_mod = @import("../kv_disk_cache.zig");
const KVCache = trunk.KVCache;
const testing = std.testing;
const expectError = @import("../test_expect.zig").expectError;
const sampler = @import("../sampler.zig");
const SamplingParams = sampler.SamplingParams;
const sampleRows = sampler.sampleRows;
const mtp_plan = @import("../mtp_plan.zig");
const ThoughtPoint = mtp_plan.ThoughtPoint;
const prefill_plan = @import("../prefill_plan.zig");
const effectiveSsmCheckpointStride = prefill_plan.effectiveSsmCheckpointStride;
const reservedPrefillTokens = prefill_plan.reservedPrefillTokens;
const walkChunkEnds = prefill_plan.walkChunkEnds;
const generate = @import("../generate.zig");
const spec_dispatch = @import("../arch/spec_dispatch.zig");
const Generator = generate.Generator;
const mtp_round = @import("../mtp_round.zig");
const mtp_policy = @import("../mtp_policy.zig");
const prefill_job = @import("../prefill_job.zig");
const spec_types = @import("../spec_types.zig");
const MtpHeadRef = generate.MtpHeadRef;
const MtpCacheRef = MtpHeadRef.Cache;
const qwen4_state = @import("qwen4_state.zig");
const MtpPreDraft = spec_types.MtpPreDraft;
const MtpRoundOpen = mtp_round.MtpRoundOpen;
const sharedQwen4TestModel = @import("qwen4_fixture_test.zig").sharedQwen4TestModel;

test "a 40k Qwen prefill checkpoints every 8192 tokens at any chunk width the ladder takes" {
    for ([_]usize{ 8192, 4096, 2048, 512 }) |width| {
        const stride = effectiveSsmCheckpointStride(256, @max(width, @import("../settings_resolve.zig").chunk_rung_top));
        try testing.expectEqual(@as(usize, kv_disk_cache_mod.POINT_GRID), stride);
        var buf: [128]usize = undefined;
        const ends = walkChunkEnds(&buf, 39969, &.{width}, true, stride, 0);
        var grid: [8]usize = undefined;
        var n: usize = 0;
        for (ends) |end| {
            if (end % stride != 0) continue;
            grid[n] = end;
            n += 1;
        }
        try testing.expectEqualSlices(usize, &.{ 8192, 16384, 24576, 32768 }, grid[0..n]);
    }
}

test "MTP EV seed round-trips on the qwen4 head; a fresh or absent head reads null" {
    // The in-checkpoint head stores the seed on `Qwen4Mtp` — per loaded model.
    // Before this it was a
    // null/no-op stub, so every qwen4 request re-warmed the controller from
    // scratch. Only the two seed fields are touched here; the rest of the head
    // (and of the Trunk) is never read on this path.
    var t = testTrunk("qwen4_exp");
    t.arch_state.qwen4.mtp = null;
    const ref = MtpHeadRef.of("qwen4", &t);

    // `--no-mtp`: no head to seed, and setting one must not fault.
    try testing.expect(ref.evSeed() == null);
    var zeros: [mtp_mod.MAX_DEPTH]f32 = @splat(0.5);
    ref.setEvSeed(zeros, 4);
    try testing.expect(ref.evSeed() == null);

    var head: qwen4_mtp.Qwen4Mtp = undefined;
    head.ev_seed_accept = null;
    head.ev_seed_m_lo = 1;
    t.arch_state.qwen4.mtp = head;
    // A head that has never published reads null — not a zeroed surface.
    try testing.expect(ref.evSeed() == null);

    var accept: [mtp_mod.MAX_DEPTH]f32 = @splat(0.0);
    accept[0] = 0.91;
    accept[1] = 0.80;
    accept[2] = 0.68;
    ref.setEvSeed(accept, 5);
    const got = ref.evSeed() orelse return error.SeedMissing;
    try testing.expectEqual(@as(u32, 5), got.m_lo);
    try testing.expectEqualSlices(f32, &accept, &got.accept);

    // Overwrite, not accumulate: the LAST healthy request wins.
    zeros[0] = 0.10;
    ref.setEvSeed(zeros, 2);
    const again = ref.evSeed() orelse return error.SeedMissing;
    try testing.expectEqual(@as(u32, 2), again.m_lo);
    try testing.expectEqualSlices(f32, &zeros, &again.accept);
}

test "Qwen4 mixed MTP cost prior prices the measured width-seven fallback" {
    const costs = cost_profile.MTP_EV_G17_NAX_QWEN4_MIXED_4_8_GS64_COSTS;
    // The 8k forced-depth echo sweep measures about 5 ms per position
    // through depth 5, then an approximately 8 ms step at depth 6.
    // Width 7 is outside the single-stream verifier's optimized envelope.
    const optimized = mtp_policy.mtpEvMarginalCost(costs, 5);
    const fallback = mtp_policy.mtpEvMarginalCost(costs, 6);
    try testing.expect(fallback > 1.4 * optimized);
    try testing.expect(mtp_policy.mtpEvMarginalCost(costs, 7) < fallback);

    // At this confidence the old smooth ramp picks depth 6. The measured
    // fallback cost makes depth 5 the better cold-start expected rate.
    const acceptance: [6]f32 = @splat(0.97);
    const plan = mtp_policy.mtpEvPlanFor(&acceptance, 6, costs, 6);
    try testing.expectEqual(@as(u32, 5), plan.m_lo);
}

test "mtpEvPlanFor: realistic warmup EMAs stop the generic surface early and never open qwen4 to depth 8" {
    const p = spec_types.MTP_EV_PRIOR;
    const a = [_]f32{ 0.97, 0.89, p, p, p, p, p, p };

    // The M1-M4 surface stops at the first expensive ramp position.
    const generic = mtp_policy.mtpEvPlanFor(&a, 8, spec_types.MTP_EV_DEFAULT_COSTS, 3);
    try testing.expectEqual(@as(u32, 3), generic.m_lo);
    try testing.expect(generic.m_hi < 8);

    // qwen4_exp's measured surface has no NAX takeover — a verify row is
    // bytes at every width — so the same base depth stands but the same
    // evidence must NOT extend to depth 8.
    const qwen4_plan = mtp_policy.mtpEvPlanFor(&a, 8, cost_profile.MTP_EV_G17_NAX_QWEN4_Q4_GS64_COSTS, 3);
    try testing.expectEqual(@as(u32, 3), qwen4_plan.m_lo);
    try testing.expect(qwen4_plan.m_hi < 8);

    const cold = [_]f32{ 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1 };
    const cold_plan = mtp_policy.mtpEvPlanFor(&cold, 8, cost_profile.MTP_EV_G17_NAX_QWEN4_Q4_GS64_COSTS, 8);
    try testing.expectEqual(@as(u32, 1), cold_plan.m_lo);
    try testing.expectEqual(@as(u32, 1), cold_plan.m_hi);
}

test "qwen4: the coarse rerank head is READY before any draft has run" {
    // The head is a full `requantizeRows` of the trunk lm_head plus a
    // synchronous eval of its ~240 MB. Built lazily it landed inside the
    // FIRST request's draft chain — on the inference thread, mid-round,
    // draining the stream, and paid as first-token latency by whoever
    // happened to be first after a load. `qwen4BuildDraftRerank` is that
    // build as a standalone LOAD-time step: no Generator, no chain, no
    // request. Afterwards `canRerankDrafts()` is a pure read.
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    var fx = try mtp_mod.RerankFixture.init(s, mtp_mod.TOP32_MIN_ROWS + 96, 256, 8, 64, 0xC0DE);
    defer fx.deinit();
    // Only the rerank fields are read by the build; the rest of the head is
    // the trunk's business.
    var head: qwen4_mtp.Qwen4Mtp = undefined;
    head.rerank = null;
    head.rerank_logged = false;
    head.rerank_tried = false;
    fx.xfm.arch_state.qwen4.mtp = head;
    defer if (fx.xfm.arch_state.qwen4.mtp) |*m| {
        if (m.rerank) |*rc| rc.deinit();
    };

    // Nothing is built by construction...
    try testing.expect(fx.xfm.arch_state.qwen4.mtp.?.rerank == null);
    // ...the eager build stands on its own...
    try testing.expect(try qwen4_mtp.qwen4BuildDraftRerank(&fx.xfm));
    const built = fx.xfm.arch_state.qwen4.mtp.?.rerank orelse return error.NoCoarseHead;
    try testing.expectEqual(fx.vocab, built.rows);
    try testing.expect(built.bits > 0 and built.bits < 8);

    // ...and the draft path now only READS it. Same mlx handle => the ask
    // did not rebuild anything (which is what the lazy path did).
    const head_ctx = built.q.w.ctx;
    const ref = MtpHeadRef.of("qwen4", &fx.xfm);
    try testing.expect(ref.canRerankDrafts());
    try testing.expectEqual(head_ctx, fx.xfm.arch_state.qwen4.mtp.?.rerank.?.q.w.ctx);

    // One-shot: a second eager build (both load paths firing, a re-probe)
    // keeps the head it already has.
    try testing.expect(try qwen4_mtp.qwen4BuildDraftRerank(&fx.xfm));
    try testing.expectEqual(head_ctx, fx.xfm.arch_state.qwen4.mtp.?.rerank.?.q.w.ctx);
}

test "mtpAdaptiveVoteFor: four real switch events of the qwen4 A/B" {
    // Four switches the v1 controller made on a 62.7k prose prompt where MTP was the faster
    // arm (56.8 vs 51.6 tok/s): the modeled token count ran 12-31% under the cell's own `tok`.
    const margin = mtp_policy.MTP_ADAPTIVE_MARGIN;
    const Event = struct {
        name: []const u8,
        table_ms_tok: f32, // Table.msPerTok(m_lo, bucket), from `table=` in [spec-stats]
        serial_ms_tok: f32, // serial_cell= at the moment of the switch
        window_ms_tok: f32, // round_ms EMA / (avg_per_round + 1)
        window_full: bool, // rounds run before the vote >= MTP_PRICE_WINDOW
    };
    const events = [_]Event{
        .{ .name = "b1 long1", .table_ms_tok = 16.12, .serial_ms_tok = 19.20, .window_ms_tok = 15.40, .window_full = true },
        // Voted at round ~3 on prefix-cache-restore warmup rounds; the full-window gate saves it.
        .{ .name = "b1 long2", .table_ms_tok = 15.85, .serial_ms_tok = 18.16, .window_ms_tok = 24.17, .window_full = false },
        .{ .name = "b4 long1", .table_ms_tok = 17.28, .serial_ms_tok = 19.53, .window_ms_tok = 16.63, .window_full = true },
        .{ .name = "b4 long2", .table_ms_tok = 17.91, .serial_ms_tok = 17.08, .window_ms_tok = 15.97, .window_full = true },
    };
    for (events) |e| {
        try testing.expectEqual(
            spec_types.MtpAdaptiveVote.mtp,
            mtp_policy.mtpAdaptiveVoteFor(e.table_ms_tok, e.table_ms_tok, e.serial_ms_tok, margin),
        );
        // Must not vote serial on any row; an unfilled window is `.undecided`.
        const win: ?f32 = if (e.window_full) e.window_ms_tok else null;
        const got = mtp_policy.mtpAdaptiveVoteFor(e.table_ms_tok, win, e.serial_ms_tok, margin);
        try testing.expect(got != .serial);
        try testing.expectEqual(
            if (e.window_full) spec_types.MtpAdaptiveVote.mtp else spec_types.MtpAdaptiveVote.undecided,
            got,
        );
    }
    // Rule B ungated reproduces the b1-long2 mistake.
    const b1l2 = events[1];
    try testing.expectEqual(
        spec_types.MtpAdaptiveVote.serial,
        mtp_policy.mtpAdaptiveVoteFor(30.0, b1l2.window_ms_tok, b1l2.serial_ms_tok, margin),
    );
}

test "reservedPrefillTokens: the KV capacity reservation is qwen4_exp-only; every other arch keeps proportional growth" {
    // The reservation pre-buys prompt + generation headroom + slack past 32k; a pure cost on an
    // arch nobody measured, so it is gated.
    const t = std.testing;
    const chunk: u64 = 4096;
    const seq: u64 = 200_000;
    const max_tokens: u64 = 2048;

    var qwen4 = model_mod.ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 1_048_576 };
    const KVC = trunk.KVCache;
    try t.expectEqual(
        KVC.reservedTokens(seq, max_tokens, chunk, 1_048_576),
        reservedPrefillTokens(&qwen4, seq, max_tokens, chunk, 0),
    );
    try t.expect(reservedPrefillTokens(&qwen4, seq, max_tokens, chunk, 0) > seq);

    // Every other arch: zero, which leaves `KVCache.heldRows` the policy alone.
    for ([_][]const u8{ "glm5_next", "deepseek_v41", "not_a_served_arch" }) |mt| {
        var cfg = model_mod.ModelConfig{ .model_type = mt, .max_position_embeddings = 262_144 };
        try t.expectEqual(@as(u64, 0), reservedPrefillTokens(&cfg, seq, max_tokens, chunk, 0));
    }

    var cache = try KVC.init(t.allocator, 4);
    defer cache.deinit();
    cache.reserve(0);
    try t.expectEqual(@as(usize, 0), cache.reserve_tokens);
}

const MtpChainTestSlot = struct {
    cache: KVCache,
    off: usize = 0,
    entries: []trunk.SSMCacheEntry,
    gen: ?Generator = null,

    fn init(a: std.mem.Allocator, io: std.Io, xfm: *Trunk, tok: *Tokenizer, prompt: []const u32, depth: u32) !*@This() {
        const slot = try a.create(@This());
        errdefer a.destroy(slot);
        var cache = try KVCache.init(a, xfm.config.num_hidden_layers);
        errdefer cache.deinit();
        const entries = try a.alloc(trunk.SSMCacheEntry, xfm.config.num_hidden_layers);
        slot.* = .{ .cache = cache, .entries = entries };
        for (entries) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
        errdefer {
            for (entries) |*e| {
                _ = mlx.mlx_array_free(e.conv_state);
                _ = mlx.mlx_array_free(e.ssm_state);
                qwen4_qsa_state.ssmFreeQsaState(e);
            }
            a.free(entries);
        }
        const ctx: ForwardCtx = .{ .cache = &slot.cache, .moe_seq_offset = &slot.off, .ssm_entries = entries, .capture_hidden = null, .vision_embeddings = null };
        slot.gen = try prefill_job.initWithOptions(io, a, xfm, tok, prompt, 256, .{ .temperature = 0 }, &.{}, .{
            .ctx = ctx,
            .mtp = MtpHeadRef.of("qwen4", xfm),
            .mtp_enabled = true,
            .model_has_mtp = true,
            .mtp_depth = depth,
            .skip_lazy_preforward = true,
        });
        return slot;
    }

    fn deinit(slot: *@This(), a: std.mem.Allocator) void {
        if (slot.gen) |*g| g.deinit(a);
        for (slot.entries) |*e| {
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
            qwen4_qsa_state.ssmFreeQsaState(e);
        }
        a.free(slot.entries);
        slot.cache.deinit();
        a.destroy(slot);
    }

    fn begin(g: *Generator, a: std.mem.Allocator, depth: u32, confidence: bool) !mtp_round.MtpRoundOpen {
        g.mtp_depth_current = depth;
        g.spec_cost_solo = false;
        g.mtp_batch_head = true;
        defer g.mtp_batch_head = false;
        const begun = try mtp_round.mtpRoundBegin(g, a);
        var open = switch (begun) {
            .open => |o| o,
            .verify => |v| {
                var st = v;
                st.deinit(a);
                return error.ExpectedOpenRound;
            },
            .done => |r| {
                if (r) |result| a.free(result.tokens);
                return error.MtpRoundDeclined;
            },
        };
        errdefer open.chain.deinit(a);
        try testing.expectEqual(depth, open.chain.m);
        if (confidence) {
            if (open.chain.conf_arrs != null) std.debug.print("[mtp fixture] existing confidence plan={any}\n", .{open.chain.plan});
            try testing.expect(open.chain.conf_arrs == null);
            open.chain.drafts = try a.realloc(open.chain.drafts, depth + 1);
            open.chain.conf_arrs = try a.alloc(mlx.mlx_array, depth);
            open.chain.plan.m_hi = depth + 1;
            open.chain.plan.tau_ln = 1;
        }
        return open;
    }

    fn queueEqual(list: *std.ArrayList(mlx.mlx_array), alloc: std.mem.Allocator, a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !void {
        if (a.ctx == null or b.ctx == null) {
            try testing.expect(a.ctx == null and b.ctx == null);
            return;
        }
        var same = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(same);
        try mlx.check(mlx.mlx_array_equal(&same, a, b, false, s));
        try list.append(alloc, same);
    }

    fn flushEqual(list: *std.ArrayList(mlx.mlx_array)) !void {
        if (list.items.len == 0) return;
        const vec = mlx.mlx_vector_array_new_data(list.items.ptr, list.items.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
        for (list.items, 0..) |same, index| {
            errdefer std.debug.print("[mtp compare] array {d} of {d}\n", .{ index, list.items.len });
            var yes = false;
            try mlx.check(mlx.mlx_array_item_bool(&yes, same));
            try testing.expect(yes);
        }
        for (list.items) |same| _ = mlx.mlx_array_free(same);
        list.clearRetainingCapacity();
    }

    fn equal(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream, name: []const u8) !void {
        if (a.ctx == null or b.ctx == null) {
            try testing.expect(a.ctx == null and b.ctx == null);
            return;
        }
        var same = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(same);
        try mlx.check(mlx.mlx_array_equal(&same, a, b, false, s));
        try mlx.check(mlx.mlx_array_eval(same));
        var yes = false;
        try mlx.check(mlx.mlx_array_item_bool(&yes, same));
        if (!yes) std.debug.print("[mtp round mismatch] {s}: {any} vs {any}\n", .{ name, mlx.getShape(a), mlx.getShape(b) });
        try testing.expect(yes);
    }
};

test "qwen4: the spec warm-up runs a prefill-shaped forward through the grouped expert GEMM (QWEN4_TEST_MODEL)" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    if (xfm.arch_state.qwen4.mtp == null) return error.SkipZigTest;
    // A rate-group pack prefills through its grouped chains, a uniform one through the grouped GEMM.
    const api = @import("sushi_exl3");
    const before = api.rate_groups.prefill_chains + api.kernels.prefill_calls;
    try @import("qwen4_load.zig").warmVerify(&xfm.config, xfm, 1, @import("../kv_quant.zig").KVQuantConfig.engine_default);
    try testing.expect(api.rate_groups.prefill_chains + api.kernels.prefill_calls > before);
}

test "Generator rounds preserve acceptance and next-round stashes at N=4" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const predraft = mtp_round.mtp_predraft_enabled;
    const bounds_before = depth_bounds.active;
    const planner = group_planner.enabled_override;
    defer {
        mtp_round.mtp_predraft_enabled = predraft;
        depth_bounds.active = bounds_before;
        group_planner.enabled_override = planner;
    }
    // Observe the completed-round stash before any successor consumes it.
    mtp_round.mtp_predraft_enabled = false;
    group_planner.enabled_override = true;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const coarse_before = trunk.mtp_coarse_pair_dispatches;
    const hc_prepared_before = qwen4_common.mtp_verify_hc_prepared_calls;
    const verify_kernel_before = trunk.mtp_verify_kernel_calls;
    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const config = xfm.config;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var prompt: [96]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast(1 + (i * 7919) % 40000);
    // Rows 0 and 1 of four are what two rows run; the second round is the first to take a stash.
    for ([_]usize{4}) |n| {
        for ([_]u32{ 1, 4 }) |depth| {
            depth_bounds.active = .{ .min = depth, .max = depth };
            var solo: [4]?*MtpChainTestSlot = @splat(null);
            var batch: [4]?*MtpChainTestSlot = @splat(null);
            defer for (solo, batch) |ss, bs| {
                if (ss) |x| x.deinit(a);
                if (bs) |x| x.deinit(a);
            };
            for (0..n) |i| {
                const ids = prompt[0..if (i % 2 == 0) @as(usize, 96) else 61];
                solo[i] = try MtpChainTestSlot.init(a, io, xfm, &tok, ids, depth);
                batch[i] = try MtpChainTestSlot.init(a, io, xfm, &tok, ids, depth);
            }
            for (0..2) |round| {
                var ss: [4]?mtp_round.MtpRoundState = @splat(null);
                var results: [4]?Generator.DrafterStepResult = @splat(null);
                defer for (&ss, results) |*state, result| {
                    if (state.*) |*v| v.deinit(a);
                    if (result) |r| a.free(r.tokens);
                };
                for (0..n) |i| {
                    const g = &solo[i].?.gen.?;
                    const open = try MtpChainTestSlot.begin(g, a, depth, i % 2 == 1);
                    ss[i] = try mtp_round.mtpRoundContinue(g, a, open);
                    try mtp_round.mtpRoundVerify(g, &ss[i].?);
                }
                var opens: [4]mtp_round.MtpRoundOpen = undefined;
                var chains: [4]spec_types.MtpPreDraft = undefined;
                var owns: [4]bool = @splat(false);
                var gens: [4]*Generator = undefined;
                defer for (&chains, owns) |*chain, owned| {
                    if (owned) chain.deinit(a);
                };
                for (0..n) |i| {
                    gens[i] = &batch[i].?.gen.?;
                    opens[i] = try MtpChainTestSlot.begin(gens[i], a, depth, i % 2 == 1);
                    chains[i] = opens[i].chain;
                    owns[i] = true;
                }
                try mtp_round.mtpChainBuildBatched(gens[0..n], chains[0..n], 0, depth);
                var batch_states: [4]?mtp_round.MtpRoundState = @splat(null);
                defer for (&batch_states) |*state| {
                    if (state.*) |*p| p.deinit(a);
                };
                var batch_ptrs: [4]*mtp_round.MtpRoundState = undefined;
                for (0..n) |i| {
                    opens[i].chain = chains[i];
                    owns[i] = false;
                    batch_states[i] = try mtp_round.mtpRoundContinue(gens[i], a, opens[i]);
                    batch_ptrs[i] = &batch_states[i].?;
                }
                const grouped_verify = @import("../mtp_group_planner.zig").enabled();
                if (grouped_verify) {
                    try mtp_round.mtpGroupVerify(gens[0..n], batch_ptrs[0..n]);
                    try mtp_round.mtpGroupAccept(gens[0..n], batch_ptrs[0..n]);
                } else {
                    for (gens[0..n], batch_ptrs[0..n]) |g, state| try mtp_round.mtpRoundVerify(g, state);
                }
                var eq_batch: std.ArrayList(mlx.mlx_array) = .empty;
                defer {
                    for (eq_batch.items) |arr| _ = mlx.mlx_array_free(arr);
                    eq_batch.deinit(a);
                }
                for (0..n) |i| {
                    const bs = batch_ptrs[i];
                    errdefer std.debug.print("[mtp compare] N={d} depth={d} round={d} row={d}\n", .{ n, depth, round, i });
                    try testing.expectEqual(depth, bs.chain.m);
                    for (ss[i].?.chain.draft_arrs[0..depth], bs.chain.draft_arrs[0..depth]) |x, y| try MtpChainTestSlot.queueEqual(&eq_batch, a, x, y, xfm.s);
                    try MtpChainTestSlot.queueEqual(&eq_batch, a, ss[i].?.verify_logits, bs.verify_logits, xfm.s);
                    const sg = &solo[i].?.gen.?;
                    results[i] = try mtp_round.mtpRoundFinish(sg, a, &ss[i].?);
                    try testing.expect(results[i] != null);
                    const result = (try mtp_round.mtpRoundFinish(gens[i], a, bs)) orelse return error.MtpRoundDeclined;
                    defer a.free(result.tokens);
                    try testing.expectEqualSlices(u32, results[i].?.tokens, result.tokens);
                    try testing.expectEqual(ss[i].?.retained, bs.retained);
                    try testing.expectEqual(sg.next_token_id, gens[i].next_token_id);
                    try testing.expectEqual(sg.mtp_accepted_tokens, gens[i].mtp_accepted_tokens);
                    try testing.expectEqual(solo[i].?.off, batch[i].?.off);
                    try MtpChainTestSlot.queueEqual(&eq_batch, a, sg.last_hidden, gens[i].last_hidden, xfm.s);
                    const sh = sg.mtp_hist_stash orelse return error.MissingSoloStash;
                    const bh = gens[i].mtp_hist_stash orelse return error.MissingBatchStash;
                    try testing.expectEqual(sh.off0, bh.off0);
                    try MtpChainTestSlot.queueEqual(&eq_batch, a, sh.ids, bh.ids, xfm.s);
                    try MtpChainTestSlot.queueEqual(&eq_batch, a, sh.hidden, bh.hidden, xfm.s);
                    const hs = sg.mtp_cache.?.as("qwen4").batchState();
                    const hb = gens[i].mtp_cache.?.as("qwen4").batchState();
                    try testing.expectEqual(hs.meta(), hb.meta());
                    try MtpChainTestSlot.queueEqual(&eq_batch, a, hs.entry.aux_state, hb.entry.aux_state, xfm.s);
                    try MtpChainTestSlot.queueEqual(&eq_batch, a, hs.entry.qsa_pooled, hb.entry.qsa_pooled, xfm.s);
                    for (solo[i].?.entries, batch[i].?.entries) |se, be| {
                        try MtpChainTestSlot.queueEqual(&eq_batch, a, se.conv_state, be.conv_state, xfm.s);
                        try MtpChainTestSlot.queueEqual(&eq_batch, a, se.ssm_state, be.ssm_state, xfm.s);
                        try MtpChainTestSlot.queueEqual(&eq_batch, a, se.aux_state, be.aux_state, xfm.s);
                        try MtpChainTestSlot.queueEqual(&eq_batch, a, se.qsa_pooled, be.qsa_pooled, xfm.s);
                        try testing.expectEqual(se.ple_prev_valid, be.ple_prev_valid);
                        if (se.ple_prev_valid) try testing.expectEqualSlices(u32, &se.ple_prev, &be.ple_prev);
                    }
                }
                errdefer std.debug.print("[mtp compare] N={d} depth={d} round={d}\n", .{ n, depth, round });
                try MtpChainTestSlot.flushEqual(&eq_batch);
            }
        }
    }
    // The coarse pairs, the prepared hyper-connection read and the verify kernels serve the served geometry (hidden
    // 2560, experts 640 wide): a narrower pack verifies through the general paths, and its rows above still match.
    // Each verify kernel serves one pack layout, at the served geometry: the coarse pairs any built 3-bit/gs64 coarse
    // head (affine, BF16, or 4D STQ), the joined trunk projection an affine trunk, the prepared hyper-connection read
    // and its kernel every served pack, the sorted routing pack affine (split) experts. A pack without the layout
    // verifies through the general path.
    if (trunk.verifySharedHardware() and config.hidden_size == 2560) {
        const coarse_3b_head = if (qwen4_state.mtpOfConst(xfm)) |h|
            if (h.rerank) |r| r.bits == 3 and r.group_size == 64 and r.rows == 248320 else false
        else
            false;
        const affine_trunk = config.trunk_quant == null;
        const affine_experts = config.expert_layout == .quantized_split;
        try testing.expectEqual(coarse_3b_head, trunk.mtp_coarse_pair_dispatches > coarse_before);
        try testing.expect(qwen4_common.mtp_verify_hc_prepared_calls > hc_prepared_before);
        try testing.expectEqual(affine_trunk, trunk.mtp_verify_kernel_calls[0] > verify_kernel_before[0]);
        try testing.expect(trunk.mtp_verify_kernel_calls[1] > verify_kernel_before[1]);
        try testing.expectEqual(affine_experts, trunk.mtp_verify_kernel_calls[2] > verify_kernel_before[2]);
    }
}

test "sampled qwen4 chains hand the verify the density each depth drew from (QWEN4_TEST_MODEL)" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const predraft = mtp_round.mtp_predraft_enabled;
    const bounds_before = depth_bounds.active;
    const planner = group_planner.enabled_override;
    defer {
        mtp_round.mtp_predraft_enabled = predraft;
        depth_bounds.active = bounds_before;
        group_planner.enabled_override = planner;
    }
    mtp_round.mtp_predraft_enabled = false;
    group_planner.enabled_override = false;
    const depth: u32 = 3;
    depth_bounds.active = .{ .min = depth, .max = depth };
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var prompt: [96]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast(1 + (i * 7919) % 40000);

    const Check = struct {
        fn chain(c: *const spec_types.MtpPreDraft, s: mlx.mlx_stream) !void {
            const qs = c.q_probs orelse return error.ExpectedProposalRows;
            try testing.expectEqual(c.m, c.n_qp);
            var sums: [mtp_mod.MAX_DEPTH]mlx.mlx_array = @splat(.{ .ctx = null });
            var probs: [mtp_mod.MAX_DEPTH]mlx.mlx_array = @splat(.{ .ctx = null });
            defer for (0..c.m) |i| {
                if (sums[i].ctx != null) _ = mlx.mlx_array_free(sums[i]);
                if (probs[i].ctx != null) _ = mlx.mlx_array_free(probs[i]);
            };
            const ev = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ev);
            for (0..c.m) |i| {
                var q32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q32);
                try mlx.check(mlx.mlx_astype(&q32, qs[i], .float32, s));
                sums[i] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_sum(&sums[i], q32, false, s));
                var flat = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(flat);
                try mlx.check(mlx.mlx_reshape(&flat, q32, &[_]c_int{@intCast(mlx.mlx_array_size(q32))}, 1, s));
                var idx = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(idx);
                try mlx.check(mlx.mlx_astype(&idx, c.draft_arrs[i], .uint32, s));
                probs[i] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_take_axis(&probs[i], flat, idx, 0, s));
                _ = mlx.mlx_vector_array_append_value(ev, sums[i]);
                _ = mlx.mlx_vector_array_append_value(ev, probs[i]);
            }
            try mlx.check(mlx.mlx_eval(ev));
            for (0..c.m) |i| {
                var sum: f32 = 0;
                try mlx.check(mlx.mlx_array_item_float32(&sum, sums[i]));
                var p: f32 = 0;
                try mlx.check(mlx.mlx_array_item_float32(&p, probs[i]));
                try testing.expect(@abs(sum - 1.0) < 1e-3 and p > 0);
            }
        }
    };

    // Solo chains (`mtpChainBuild`), then two rows through the grouped head
    // (`mtpChainBuildBatched`); every round then verifies and commits.
    var slots: [3]?*MtpChainTestSlot = @splat(null);
    defer for (slots) |slot| {
        if (slot) |x| x.deinit(a);
    };
    for (&slots, 0..) |*slot, i| {
        slot.* = try MtpChainTestSlot.init(a, io, xfm, &tok, prompt[0..if (i == 1) @as(usize, 61) else 96], depth);
        const g = &slot.*.?.gen.?;
        g.sampling = .{ .temperature = 1.0, .top_p = 0.95, .top_k = 20, .seed = 11 + i, .suppress_mask = g.sampling.suppress_mask };
    }
    for (0..2) |_| {
        const g = &slots[0].?.gen.?;
        var st = try mtp_round.mtpRoundContinue(g, a, try MtpChainTestSlot.begin(g, a, depth, false));
        defer st.deinit(a);
        try Check.chain(&st.chain, xfm.s);
        try mtp_round.mtpRoundVerify(g, &st);
        const r = (try mtp_round.mtpRoundFinish(g, a, &st)) orelse return error.MtpRoundDeclined;
        a.free(r.tokens);
    }
    for (0..2) |_| {
        var gens: [2]*Generator = undefined;
        var opens: [2]mtp_round.MtpRoundOpen = undefined;
        var chains: [2]spec_types.MtpPreDraft = undefined;
        var owns: [2]bool = @splat(false);
        defer for (&chains, owns) |*c, owned| {
            if (owned) c.deinit(a);
        };
        for (0..2) |i| {
            gens[i] = &slots[1 + i].?.gen.?;
            opens[i] = try MtpChainTestSlot.begin(gens[i], a, depth, false);
            chains[i] = opens[i].chain;
            owns[i] = true;
        }
        try mtp_round.mtpChainBuildBatched(&gens, &chains, 0, depth);
        var states: [2]?mtp_round.MtpRoundState = @splat(null);
        defer for (&states) |*st| {
            if (st.*) |*v| v.deinit(a);
        };
        for (0..2) |i| try Check.chain(&chains[i], xfm.s);
        for (0..2) |i| {
            opens[i].chain = chains[i];
            owns[i] = false;
            states[i] = try mtp_round.mtpRoundContinue(gens[i], a, opens[i]);
        }
        for (0..2) |i| {
            try mtp_round.mtpRoundVerify(gens[i], &states[i].?);
            const r = (try mtp_round.mtpRoundFinish(gens[i], a, &states[i].?)) orelse return error.MtpRoundDeclined;
            a.free(r.tokens);
        }
    }
}

test "acceptance failure restores every unfinished row after verify returns" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var prompt: [96]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast(1 + (i * 7919) % 40000);
    var slots: [2]?*MtpChainTestSlot = @splat(null);
    defer for (slots) |slot| {
        if (slot) |p| p.deinit(a);
    };
    var states: [2]?mtp_round.MtpRoundState = @splat(null);
    defer for (&states) |*state| {
        if (state.*) |*p| p.deinit(a);
    };
    var gens: [2]*Generator = undefined;
    var ptrs: [2]*mtp_round.MtpRoundState = undefined;
    var before: [2]usize = undefined;
    var old_keys: [2]mlx.mlx_array = @splat(.{ .ctx = null });
    var layers: [2]usize = undefined;
    var saved_ssm: [2][]trunk.SSMCacheEntrySnapshot = undefined;
    var saved_rows: usize = 0;
    defer for (saved_ssm[0..saved_rows]) |snapshots| {
        for (snapshots) |*snapshot| trunk.ssmSnapshotDeinit(snapshot);
        a.free(snapshots);
    };
    const Prefix = struct {
        fn equal(left: mlx.mlx_array, right: mlx.mlx_array, len: usize, s: mlx.mlx_stream) !void {
            const lsh = mlx.getShape(left);
            const rsh = mlx.getShape(right);
            var left_slice = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(left_slice);
            var right_slice = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(right_slice);
            try mlx.check(mlx.mlx_slice(&left_slice, left, &.{ 0, 0, 0, 0 }, 4, &.{ lsh[0], lsh[1], @intCast(len), lsh[3] }, 4, &.{ 1, 1, 1, 1 }, 4, s));
            try mlx.check(mlx.mlx_slice(&right_slice, right, &.{ 0, 0, 0, 0 }, 4, &.{ rsh[0], rsh[1], @intCast(len), rsh[3] }, 4, &.{ 1, 1, 1, 1 }, 4, s));
            try MtpChainTestSlot.equal(left_slice, right_slice, s, "KV valid prefix");
        }
        fn state(saved: []const trunk.SSMCacheEntrySnapshot, current: []const trunk.SSMCacheEntry, s: mlx.mlx_stream) !void {
            try testing.expectEqual(saved.len, current.len);
            for (saved, current) |snapshot, entry| {
                try testing.expectEqual(snapshot.initialized, entry.initialized);
                try MtpChainTestSlot.equal(snapshot.conv_state, entry.conv_state, s, "restored conv state");
                try MtpChainTestSlot.equal(snapshot.ssm_state, entry.ssm_state, s, "restored SSM state");
                try MtpChainTestSlot.equal(snapshot.aux_state, entry.aux_state, s, "restored QSA/PLE state");
                try MtpChainTestSlot.equal(snapshot.qsa_pooled, entry.qsa_pooled, s, "restored QSA pool");
                try testing.expectEqual(snapshot.qsa_ratio, entry.qsa_ratio);
                try testing.expectEqual(snapshot.ple_prev_valid, entry.ple_prev_valid);
                try testing.expectEqualSlices(u32, &snapshot.ple_prev, &entry.ple_prev);
            }
        }
    };
    defer for (old_keys) |keys| {
        if (keys.ctx != null) _ = mlx.mlx_array_free(keys);
    };
    for (0..2) |i| {
        slots[i] = try MtpChainTestSlot.init(a, io, xfm, &tok, prompt[0..if (i == 0) @as(usize, 96) else 61], 1);
        const slot = slots[i].?;
        gens[i] = &slot.gen.?;
        states[i] = try mtp_round.mtpRoundContinue(gens[i], a, try MtpChainTestSlot.begin(gens[i], a, 1, false));
        ptrs[i] = &states[i].?;
        before[i] = slot.off;
        for (slot.cache.entries, 0..) |entry, layer| {
            if (!entry.initialized) continue;
            layers[i] = layer;
            old_keys[i] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&old_keys[i], entry.keys.array));
            break;
        }
        try testing.expect(old_keys[i].ctx != null);
        saved_ssm[i] = try a.alloc(trunk.SSMCacheEntrySnapshot, slot.entries.len);
        for (slot.entries, saved_ssm[i]) |*entry, *snapshot| snapshot.* = trunk.ssmSnapshot(entry, xfm.s);
        saved_rows += 1;
    }
    const syncs = kv_cache.deferred_ple_group_syncs;
    try mtp_round.mtpGroupVerify(&gens, &ptrs);
    try testing.expectEqual(@as(u64, 1), kv_cache.deferred_ple_group_syncs - syncs);
    for (states) |state| try testing.expect(state.?.verify_rollback != null);
    mlx.fault.arm(1);
    const result = mtp_round.mtpGroupAccept(&gens, &ptrs);
    mlx.fault.disarm();
    try testing.expect(mlx.fault.didFire());
    try testing.expectError(error.MlxError, result);
    for (&states, 0..) |*state, i| {
        state.*.?.deinit(a);
        state.* = null;
        const slot = slots[i].?;
        try testing.expectEqual(before[i], slot.off);
        try testing.expectEqual(before[i], slot.cache.entries[layers[i]].offset);
        try Prefix.equal(old_keys[i], slot.cache.entries[layers[i]].keys.array, before[i], xfm.s);
        try Prefix.state(saved_ssm[i], slot.entries, xfm.s);
        for (slot.entries) |entry| {
            try testing.expectEqual(@as(u32, 0), entry.spec_ple_len);
            try testing.expect(entry.spec_state_seq.ctx == null);
        }
    }
    for (0..2) |i| {
        states[i] = try mtp_round.mtpRoundContinue(gens[i], a, try MtpChainTestSlot.begin(gens[i], a, 1, false));
        ptrs[i] = &states[i].?;
    }
    try mtp_round.mtpGroupVerify(&gens, &ptrs);
    try mtp_round.mtpGroupAccept(&gens, &ptrs);
    try mlx.check(mlx.mlx_synchronize(xfm.s));
    for (&states, 0..) |*state, i| {
        state.*.?.deinit(a);
        state.* = null;
        const slot = slots[i].?;
        try testing.expectEqual(before[i], slot.off);
        try testing.expectEqual(before[i], slot.cache.entries[layers[i]].offset);
        try Prefix.equal(old_keys[i], slot.cache.entries[layers[i]].keys.array, before[i], xfm.s);
        try Prefix.state(saved_ssm[i], slot.entries, xfm.s);
        for (slot.entries) |entry| {
            try testing.expectEqual(@as(u32, 0), entry.spec_ple_len);
            try testing.expect(entry.spec_state_seq.ctx == null);
        }
    }
}

const L11PlainReplay = struct {
    fn tick(xfm: *Trunk, slots: []const *MtpChainTestSlot, capture: bool) !void {
        const a = testing.allocator;
        var tokens: [4]u32 = undefined;
        var offsets: [4]u32 = undefined;
        var contexts: [4]*ForwardCtx = undefined;
        var params: [4]SamplingParams = undefined;
        for (slots, 0..) |slot, i| {
            const gen = &slot.gen.?;
            tokens[i] = gen.next_token_id;
            offsets[i] = @intCast(slot.off);
            contexts[i] = &gen.ctx;
            params[i] = gen.sampling;
        }
        var hidden: ?[]mlx.mlx_array = null;
        defer if (hidden) |rows| {
            for (rows) |row| _ = mlx.mlx_array_free(row);
            a.free(rows);
        };
        const logits = try qwen4_forward.forwardMoeBatchedDecode(xfm, tokens[0..slots.len], contexts[0..slots.len], offsets[0..slots.len], if (capture) &hidden else null);
        defer {
            for (logits) |row| _ = mlx.mlx_array_free(row);
            a.free(logits);
        }
        var sampled: [4]i32 = undefined;
        try sampleRows(sampled[0..slots.len], logits, params[0..slots.len], xfm.s);
        for (slots, 0..) |slot, i| {
            const gen = &slot.gen.?;
            try gen.generated_ids.append(a, gen.next_token_id);
            gen.advanceStep(1);
            gen.next_token_id = @intCast(sampled[i]);
            gen.sampling.draw = params[i].draw;
            slot.off += 1;
            gen.mtp_hidden_stale = !capture;
            if (hidden) |rows| {
                if (gen.has_last_hidden) _ = mlx.mlx_array_free(gen.last_hidden);
                gen.last_hidden = rows[i];
                rows[i] = .{ .ctx = null };
                gen.has_last_hidden = true;
            }
        }
    }
};

test "plain to prime resumes the same MTP history and next draft as legacy hidden capture" {
    const path = std.c.getenv("MTP_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const xfm = try sharedQwen4TestModel(std.mem.span(path));
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const previous = group_planner.enabled_override;
    group_planner.enabled_override = true;
    defer group_planner.enabled_override = previous;
    var prompt: [96]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast(1 + (i * 7919) % 40000);
    var reference: [2]*MtpChainTestSlot = undefined;
    var planned: [2]*MtpChainTestSlot = undefined;
    var built: usize = 0;
    defer for (reference[0..built], planned[0..built]) |ref, candidate| {
        ref.deinit(a);
        candidate.deinit(a);
    };
    for (0..2) |row| {
        const ids = prompt[0..if (row == 0) @as(usize, 96) else 61];
        reference[row] = try MtpChainTestSlot.init(a, io, xfm, &tok, ids, 2);
        planned[row] = MtpChainTestSlot.init(a, io, xfm, &tok, ids, 2) catch |err| {
            reference[row].deinit(a);
            return err;
        };
        built += 1;
        for ([_]*MtpChainTestSlot{ reference[row], planned[row] }) |slot| {
            const gen = &slot.gen.?;
            gen.mtp_planner_owned = true;
            gen.mtp_planner_width = 2;
            gen.mtp_batch_head = true;
            const result = (try mtp_round.nextMtp(gen, a)) orelse return error.MissingInitialMtpRound;
            a.free(result.tokens);
            try testing.expect(gen.mtp_hist_stash != null);
            try mtp_round.mtpDetachHead(gen, a, true);
        }
    }
    for (0..48) |_| {
        try L11PlainReplay.tick(xfm, &reference, true);
        try L11PlainReplay.tick(xfm, &planned, false);
    }
    for (planned) |slot| try expectError(error.MtpHiddenStale, mtp_round.mtpRoundBegin(&slot.gen.?, a));
    try L11PlainReplay.tick(xfm, &reference, true);
    try L11PlainReplay.tick(xfm, &planned, true);
    for (reference, planned) |ref, candidate| {
        const rg = &ref.gen.?;
        const cg = &candidate.gen.?;
        try testing.expectEqual(rg.next_token_id, cg.next_token_id);
        try testing.expectEqual(ref.off, candidate.off);
        try MtpChainTestSlot.equal(rg.last_hidden, cg.last_hidden, xfm.s, "resumed hidden");
        const rh = rg.mtp_cache.?.as("qwen4").batchState();
        const ch = cg.mtp_cache.?.as("qwen4").batchState();
        try testing.expectEqual(rh.meta(), ch.meta());
        try MtpChainTestSlot.equal(rh.entry.aux_state, ch.entry.aux_state, xfm.s, "resumed head keys");
        try MtpChainTestSlot.equal(rh.entry.qsa_pooled, ch.entry.qsa_pooled, xfm.s, "resumed head pool");
        var rs = try mtp_round.mtpRoundContinue(rg, a, try MtpChainTestSlot.begin(rg, a, 2, false));
        defer rs.deinit(a);
        var cs = try mtp_round.mtpRoundContinue(cg, a, try MtpChainTestSlot.begin(cg, a, 2, false));
        defer cs.deinit(a);
        for (rs.chain.draft_arrs[0..2], cs.chain.draft_arrs[0..2]) |left, right| {
            try MtpChainTestSlot.equal(left, right, xfm.s, "resumed draft ids");
        }
        try mtp_round.mtpRoundVerify(rg, &rs);
        try mtp_round.mtpRoundVerify(cg, &cs);
        try MtpChainTestSlot.equal(rs.verify_logits, cs.verify_logits, xfm.s, "resumed verify logits");
        rg.mtp_batch_head = true;
        cg.mtp_batch_head = true;
        const rr = (try mtp_round.mtpRoundFinish(rg, a, &rs)) orelse return error.MissingReferenceRound;
        defer a.free(rr.tokens);
        const cr = (try mtp_round.mtpRoundFinish(cg, a, &cs)) orelse return error.MissingPlannedRound;
        defer a.free(cr.tokens);
        try testing.expectEqualSlices(u32, rr.tokens, cr.tokens);
        try testing.expectEqual(rr.accepted_tokens, cr.accepted_tokens);
        try testing.expectEqual(rg.next_token_id, cg.next_token_id);
        try MtpChainTestSlot.equal(rg.mtp_hist_stash.?.ids, cg.mtp_hist_stash.?.ids, xfm.s, "next draft stash ids");
        try MtpChainTestSlot.equal(rg.mtp_hist_stash.?.hidden, cg.mtp_hist_stash.?.hidden, xfm.s, "next draft stash hidden");
    }
}

test "cold grouped MTP rounds detach and resume exactly like solo heads" {
    const path = std.c.getenv("MTP_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const xfm = try sharedQwen4TestModel(std.mem.span(path));
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const prior = group_planner.enabled_override;
    group_planner.enabled_override = true;
    defer group_planner.enabled_override = prior;
    var prompt: [96]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast(1 + (i * 7919) % 40000);
    var solo: [2]*MtpChainTestSlot = undefined;
    var grouped: [2]*MtpChainTestSlot = undefined;
    var built: usize = 0;
    defer for (solo[0..built], grouped[0..built]) |ref, row| {
        ref.deinit(a);
        row.deinit(a);
    };
    for (0..2) |row| {
        const ids = prompt[0..if (row == 0) @as(usize, 96) else 61];
        solo[row] = try MtpChainTestSlot.init(a, io, xfm, &tok, ids, 1);
        grouped[row] = MtpChainTestSlot.init(a, io, xfm, &tok, ids, 1) catch |err| {
            solo[row].deinit(a);
            return err;
        };
        built += 1;
        for ([_]*MtpChainTestSlot{ solo[row], grouped[row] }) |slot| {
            const gen = &slot.gen.?;
            try testing.expect(gen.mtp_hist_stash == null and gen.mtp_pre_draft == null);
            gen.mtp_cache.?.activate();
            try qwen4_mtp.qwen4MtpReset(xfm);
            gen.mtp_planner_owned = true;
            gen.mtp_planner_width = 1;
            gen.mtp_batch_head = true;
        }
    }
    for (0..2) |_| {
        for (solo) |slot| {
            const result = (try mtp_round.nextMtp(&slot.gen.?, a)) orelse return error.MissingSoloRound;
            a.free(result.tokens);
        }
        var gens: [2]*Generator = undefined;
        var opens: [2]mtp_round.MtpRoundOpen = undefined;
        var chains: [2]spec_types.MtpPreDraft = undefined;
        var owns: [2]bool = @splat(false);
        defer for (&chains, owns) |*chain, owned| {
            if (owned) chain.deinit(a);
        };
        for (grouped, 0..) |slot, row| {
            gens[row] = &slot.gen.?;
            opens[row] = try MtpChainTestSlot.begin(gens[row], a, 1, false);
            gens[row].mtp_batch_head = true;
            chains[row] = opens[row].chain;
            owns[row] = true;
        }
        try mtp_round.mtpChainBuildBatched(&gens, &chains, 0, 1);
        var states: [2]?mtp_round.MtpRoundState = @splat(null);
        defer for (&states) |*state| {
            if (state.*) |*value| value.deinit(a);
        };
        var pointers: [2]*mtp_round.MtpRoundState = undefined;
        for (0..2) |row| {
            opens[row].chain = chains[row];
            owns[row] = false;
            states[row] = try mtp_round.mtpRoundContinue(gens[row], a, opens[row]);
            pointers[row] = &states[row].?;
        }
        try mtp_round.mtpGroupVerify(&gens, &pointers);
        try mtp_round.mtpGroupAccept(&gens, &pointers);
        for (gens, pointers) |gen, state| {
            const result = (try mtp_round.mtpRoundFinish(gen, a, state)) orelse return error.MissingGroupedRound;
            a.free(result.tokens);
        }
    }
    for (solo, grouped) |ref, row| {
        const rg = &ref.gen.?;
        const bg = &row.gen.?;
        try testing.expect(bg.mtp_hist_stash.?.off0 > 0);
        try mtp_round.mtpDetachHead(bg, a, true);
        try mtp_round.mtpDetachHead(rg, a, true);
        const rh = rg.mtp_cache.?.as("qwen4").batchState();
        const bh = bg.mtp_cache.?.as("qwen4").batchState();
        try testing.expectEqual(@as(c_int, 1), bh.pos_base);
        try testing.expectEqual(rh.meta(), bh.meta());
        try testing.expectEqualSlices(u32, rg.generated_ids.items, bg.generated_ids.items);
        try MtpChainTestSlot.equal(rg.last_hidden, bg.last_hidden, xfm.s, "cold head committed hidden");
        try MtpChainTestSlot.equal(rh.entry.aux_state, bh.entry.aux_state, xfm.s, "cold head QSA keys");
        try MtpChainTestSlot.equal(rh.entry.qsa_pooled, bh.entry.qsa_pooled, xfm.s, "cold head QSA pool");
        const rr = (try mtp_round.nextMtp(rg, a)) orelse return error.MissingSoloResume;
        defer a.free(rr.tokens);
        const br = (try mtp_round.nextMtp(bg, a)) orelse return error.MissingGroupedResume;
        defer a.free(br.tokens);
        try testing.expectEqualSlices(u32, rr.tokens, br.tokens);
        try testing.expectEqual(rr.accepted_tokens, br.accepted_tokens);
        try MtpChainTestSlot.equal(rg.mtp_hist_stash.?.ids, bg.mtp_hist_stash.?.ids, xfm.s, "cold resumed stash ids");
        try MtpChainTestSlot.equal(rg.mtp_hist_stash.?.hidden, bg.mtp_hist_stash.?.hidden, xfm.s, "cold resumed stash hidden");
    }
}

test "a Qwen round below 8192 KV prices widths by realized tokens and follows the hardware depth policy" {
    // The acceptance EMAs promise deep rounds; the table measured that a wider round realizes fewer tokens per ms.
    // The NAX acceptance policy keeps the base alone. Other devices retain the confidence gate.
    var xfm = testTrunk("qwen4_exp");
    xfm.spec.round_cost = .{ .layout = .long, .first_use_logged = true };
    for (0..round_cost.MIN_SAMPLES) |_| {
        _ = xfm.spec.round_cost.observe(2, 1000, 29.0, 2.6, true, false);
        _ = xfm.spec.round_cost.observe(3, 1000, 31.0, 2.9, true, false);
        _ = xfm.spec.round_cost.observe(4, 1000, 36.0, 3.1, true, false);
        _ = xfm.spec.round_cost.observe(5, 1000, 42.0, 3.5, true, false);
    }
    var prompt: [1000]u32 = @splat(0);
    var gen = Generator{
        .opts = .{},
        .xfm = &xfm,
        .ctx = undefined,
        .tok = undefined,
        .next_token_id = 0,
        .step = 0,
        .max_tokens = 1,
        .sampling = .{ .temperature = 0 },
        .prompt_tokens = 0,
        .completion_tokens = 0,
        .finish_reason = "length",
        .done = false,
        .eos_token_ids = &.{},
        .generated_ids = .empty,
        .timeout_ns = 0,
        .timer = io_util.Stopwatch.init(testing.io),
        .last_hidden = .{ .ctx = null },
        .has_last_hidden = false,
        .prompt_ids_owned = &prompt,
        .mtp_depth = 6,
        .mtp_depth_free = 6,
        .mtp_ev_rounds = 64,
        .mtp_ev_accept = .{ 0.92, 0.9, 0.88, 0.86, 0.84, 0.8, 0.8, 0.8 },
        .mtp_ev_m_lo_prev = 4,
        .spec_cost_solo = false,
    };
    const plan = mtp_policy.mtpRoundPlan(&gen);
    try testing.expectEqual(@as(u32, 3), plan.m_lo);
    if (mtp_policy.mtpLongCtxAccept(.long)) {
        try testing.expectEqual(plan.m_lo, plan.m_hi);
        try testing.expectEqual(@as(f32, 0), plan.tau_ln);
    } else {
        try testing.expect(plan.m_hi > plan.m_lo);
        try testing.expect(plan.tau_ln < 0.0);
    }
}

test "a Qwen STQ round drafts no wider than the rows its trellis trunk keeps at their decode bits, read each round" {
    const sushi_exl3 = @import("sushi_exl3");
    var xfm = testTrunk("qwen4_exp");
    xfm.config.trunk_quant = sushi_exl3.format.Decode.tabled(.spec1, .w15);
    var prompt: [1000]u32 = @splat(0);
    var gen = Generator{
        .opts = .{},
        .xfm = &xfm,
        .ctx = undefined,
        .tok = undefined,
        .next_token_id = 0,
        .step = 0,
        .max_tokens = 1,
        .sampling = .{ .temperature = 0 },
        .prompt_tokens = 0,
        .completion_tokens = 0,
        .finish_reason = "length",
        .done = false,
        .eos_token_ids = &.{},
        .generated_ids = .empty,
        .timeout_ns = 0,
        .timer = io_util.Stopwatch.init(testing.io),
        .last_hidden = .{ .ctx = null },
        .has_last_hidden = false,
        .prompt_ids_owned = &prompt,
        .mtp_depth = mtp_mod.MAX_DEPTH,
        .mtp_depth_free = mtp_mod.MAX_DEPTH,
        .mtp_depth_current = mtp_mod.MAX_DEPTH,
        .spec_cost_solo = false,
    };
    // The wide arm lost after the load, as a failed first launch leaves it: the load's own clamp read the wider cap.
    const previous = sushi_exl3.kernels.gemm_nax_failed;
    defer sushi_exl3.kernels.gemm_nax_failed = previous;
    sushi_exl3.kernels.gemm_nax_failed = true;
    const rows: u32 = @intCast(sushi_exl3.project_rows.exactRowsMax());
    try testing.expect(rows < mtp_mod.MAX_DEPTH + 1);
    const plan = mtp_policy.mtpRoundPlan(&gen);
    try testing.expectEqual(rows - 1, plan.m_lo);
    try testing.expectEqual(rows - 1, plan.m_hi);
}

test "qwen4 thought point: MTP rounds cut at the closer emit the tokens the uncut rounds do, and the state behind the closer is the newest checkpoint (MTP_TEST_MODEL)" {
    const path = std.c.getenv("MTP_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const xfm = try sharedQwen4TestModel(std.mem.span(path));
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var prompt: [96]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast(1 + (i * 7919) % 40000);
    const want: usize = 48;

    const whole = try MtpChainTestSlot.init(a, io, xfm, &tok, &prompt, 4);
    defer whole.deinit(a);
    while (whole.gen.?.generated_ids.items.len < want) {
        const round = (try mtp_round.nextMtp(&whole.gen.?, a)) orelse return error.MtpRoundDeclined;
        a.free(round.tokens);
    }
    const reference = whole.gen.?.generated_ids.items;
    // A token the stream emits mid-way stands in for the closer; its first occurrence is where the point sits.
    const closer = reference[20];
    const at = std.mem.indexOfScalar(u32, reference, closer).?;

    const cut = try MtpChainTestSlot.init(a, io, xfm, &tok, &prompt, 4);
    defer cut.deinit(a);
    const gen = &cut.gen.?;
    gen.thought_point = .{ .closer = closer, .grid = 1, .min_tokens = 0, .base = prompt.len };
    while (gen.generated_ids.items.len < want) {
        const round = (try mtp_round.nextMtp(gen, a)) orelse return error.MtpRoundDeclined;
        a.free(round.tokens);
        // The round that took the point ended on the closer, and the state stands right behind it.
        if (gen.thought_point.?.state == .taken and gen.ssm_checkpoints.items.len == 1 and gen.generated_ids.items.len == at + 1) {
            try testing.expectEqual(closer, gen.generated_ids.items[at]);
            try testing.expectEqual(prompt.len + at + 1, gen.ssm_checkpoints.items[0].pos);
            try testing.expectEqual(prompt.len + at + 1, cut.off);
        }
    }
    try testing.expectEqual(ThoughtPoint.State.taken, gen.thought_point.?.state);
    try testing.expectEqual(@as(usize, 1), gen.ssm_checkpoints.items.len);
    try testing.expectEqual(prompt.len + at + 1, gen.ssm_checkpoints.items[0].pos);
    try testing.expectEqualSlices(u32, reference[0..want], gen.generated_ids.items[0..want]);
}

/// Per row: the KL of `got`'s next-token distribution from `want`'s, and whether their argmaxes agree.
fn decodeEndRowsAgree(want: mlx.mlx_array, got: mlx.mlx_array, s: mlx.mlx_stream, max_kl: f32) !void {
    var lp: [2]mlx.mlx_array = undefined;
    for ([_]mlx.mlx_array{ want, got }, &lp) |logits, *out| {
        var f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f);
        try mlx.check(mlx.mlx_astype(&f, logits, .float32, s));
        var lse = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lse);
        try mlx.check(mlx.mlx_logsumexp_axis(&lse, f, -1, true, s));
        out.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_subtract(out, f, lse, s));
    }
    defer for (lp) |x| {
        _ = mlx.mlx_array_free(x);
    };
    var p = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(p);
    try mlx.check(mlx.mlx_exp(&p, lp[0], s));
    var diff = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(diff);
    try mlx.check(mlx.mlx_subtract(&diff, lp[0], lp[1], s));
    var terms = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(terms);
    try mlx.check(mlx.mlx_multiply(&terms, p, diff, s));
    var kl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kl);
    try mlx.check(mlx.mlx_sum_axis(&kl, terms, -1, false, s));
    var am: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (am) |x| {
        _ = mlx.mlx_array_free(x);
    };
    try mlx.check(mlx.mlx_argmax_axis(&am[0], lp[0], -1, false, s));
    try mlx.check(mlx.mlx_argmax_axis(&am[1], lp[1], -1, false, s));
    for ([_]mlx.mlx_array{ kl, am[0], am[1] }) |x| try mlx.check(mlx.mlx_array_eval(x));
    const rows: usize = @intCast(mlx.mlx_array_size(kl));
    const kls = mlx.mlx_array_data_float32(kl).?[0..rows];
    const a0 = mlx.mlx_array_data_uint32(am[0]).?[0..rows];
    const a1 = mlx.mlx_array_data_uint32(am[1]).?[0..rows];
    errdefer std.debug.print("[decode-end] KL per row {any}, argmax {any} vs {any}\n", .{ kls, a0, a1 });
    for (kls, a0, a1) |k, x, y| {
        try testing.expect(k < max_kl);
        try testing.expectEqual(x, y);
    }
}

fn decodeEndForward(xfm: *Trunk, ctx: *ForwardCtx, ids: []const u32) !mlx.mlx_array {
    var buf: [8]i32 = undefined;
    for (ids, 0..) |id, i| buf[i] = @intCast(id);
    const shape = [_]c_int{ 1, @intCast(ids.len) };
    const input = mlx.mlx_array_new_data(&buf, &shape, 2, .int32);
    defer _ = mlx.mlx_array_free(input);
    return xfm.forwardWith(ctx, input);
}

test "qwen4 decode-end point: an MTP finish hands over the state behind the reply, a cold forward of the same tokens agrees, and a serial finish takes none (MTP_TEST_MODEL)" {
    const path = std.c.getenv("MTP_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const xfm = try sharedQwen4TestModel(std.mem.span(path));
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var prompt: [96]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast(1 + (i * 7919) % 40000);
    const want: usize = 64;

    const whole = try MtpChainTestSlot.init(a, io, xfm, &tok, &prompt, 4);
    defer whole.deinit(a);
    while (whole.gen.?.generated_ids.items.len < want) {
        const round = (try mtp_round.nextMtp(&whole.gen.?, a)) orelse return error.MtpRoundDeclined;
        a.free(round.tokens);
    }
    const reference = whole.gen.?.generated_ids.items;
    // A token the stream emits stands in for the end of turn; its first occurrence ends the reply.
    const eos = [_]u32{reference[40]};
    const at = std.mem.indexOfScalar(u32, reference, eos[0]).?;
    const end = prompt.len + at;

    // MTP to the end: the round carrying the end-of-turn token stops before it, and the state stands there.
    const spec = try MtpChainTestSlot.init(a, io, xfm, &tok, &prompt, 4);
    defer spec.deinit(a);
    const gen = &spec.gen.?;
    gen.eos_token_ids = &eos;
    gen.end_point_armed = true;
    while (try mtp_round.nextMtp(gen, a)) |round| a.free(round.tokens);
    try testing.expectEqual(@as(?u32, eos[0]), gen.stop_token);
    try testing.expectEqualSlices(u32, reference[0..at], gen.generated_ids.items);
    const kept = gen.ssm_checkpoints.items.len;
    try testing.expectEqual(mtp_plan.EndPoint.taken, gen.handOverEndPoint(end, eos[0]));
    try testing.expectEqual(kept + 1, gen.ssm_checkpoints.items.len);
    const cp = &gen.ssm_checkpoints.items[kept];
    try testing.expectEqual(end, cp.pos);
    // The MTP head's history reaches the point, so a restore there adopts it whole.
    errdefer std.debug.print("[decode-end] cp.pos {d} committed {d} base {d}\n", .{ cp.pos, gen.mtpCommittedHistoryLen(), gen.mtp_position_base });
    try testing.expectEqual(end - gen.mtp_position_base, gen.mtpCommittedHistoryLen());

    // Restored from the point against a cold prefill of the same tokens, over the same continuation.
    // As a commit and a restore do: the slot's QSA history rides the newest point, cut to it.
    try qwen4_qsa_state.handoffQsaHistoryToLatest(gen.ssm_checkpoints.items, spec.entries, xfm.s);
    try trunk.restoreSsmCheckpoint(spec.entries, cp, mlx.gpuStream());
    try qwen4_qsa_state.applyQsaHistoryAt(spec.entries, cp, cp.pos, xfm.s, false);
    var cold_prompt: [96 + want]u32 = undefined;
    @memcpy(cold_prompt[0..prompt.len], &prompt);
    @memcpy(cold_prompt[prompt.len..end], reference[0..at]);
    const cold = try MtpChainTestSlot.init(a, io, xfm, &tok, cold_prompt[0..end], 4);
    defer cold.deinit(a);
    errdefer std.debug.print("[decode-end] end {d} cold.off {d} spec.off {d} committed {d} base {d}\n", .{ end, cold.off, spec.off, gen.mtpCommittedHistoryLen(), gen.mtp_position_base });
    try testing.expectEqual(end, cold.off);
    try testing.expectEqual(end, spec.off);
    const next = [_]u32{ eos[0], reference[at + 1], reference[at + 2] };
    const warm_logits = try decodeEndForward(xfm, &gen.ctx, &next);
    defer _ = mlx.mlx_array_free(warm_logits);
    const cold_logits = try decodeEndForward(xfm, &cold.gen.?.ctx, &next);
    defer _ = mlx.mlx_array_free(cold_logits);
    try decodeEndRowsAgree(cold_logits, warm_logits, xfm.s, 0.05);

    // A switch to serial with the end-of-turn token pending still ends on the round's state.
    const switched = try MtpChainTestSlot.init(a, io, xfm, &tok, &prompt, 4);
    defer switched.deinit(a);
    const sw = &switched.gen.?;
    sw.eos_token_ids = &eos;
    sw.end_point_armed = true;
    while (sw.next_token_id != eos[0]) {
        const round = (try mtp_round.nextMtp(sw, a)) orelse return error.MtpRoundDeclined;
        a.free(round.tokens);
    }
    errdefer std.debug.print("[decode-end] switched: next {d} off {d} generated {d} round_end {?d} stop {?d}\n", .{ sw.next_token_id, switched.off, sw.generated_ids.items.len, sw.trunk_stands_at, sw.stop_token });
    sw.spec_disabled_runtime = true;
    sw.spec_disable_reason = .max_ctx;
    try testing.expect(try mtp_round.nextMtp(sw, a) == null);
    try testing.expectEqual(mtp_plan.EndPoint.taken, sw.handOverEndPoint(end, eos[0]));

    // Serial decode to the end: its trunk ran past the reply, so no point is taken and the state stays with the slot.
    const serial = try MtpChainTestSlot.init(a, io, xfm, &tok, &prompt, 4);
    defer serial.deinit(a);
    const sg = &serial.gen.?;
    sg.eos_token_ids = &eos;
    sg.end_point_armed = true;
    for (0..2) |_| {
        const round = (try mtp_round.nextMtp(sg, a)) orelse return error.MtpRoundDeclined;
        a.free(round.tokens);
    }
    sg.spec_disabled_runtime = true;
    sg.spec_disable_reason = .max_ctx;
    errdefer std.debug.print("[decode-end] serial: off {d} generated {d} round_end {?d} stop {?d}\n", .{ serial.off, sg.generated_ids.items.len, sg.trunk_stands_at, sg.stop_token });
    while (try mtp_round.nextMtp(sg, a)) |round| a.free(round.tokens);
    try testing.expectEqualSlices(u32, reference[0..at], sg.generated_ids.items);
    const serial_kept = sg.ssm_checkpoints.items.len;
    try testing.expectEqual(mtp_plan.EndPoint.serial_finish, sg.handOverEndPoint(end, eos[0]));
    try testing.expectEqual(serial_kept, sg.ssm_checkpoints.items.len);
    var holds = false;
    for (serial.entries) |*e| holds = holds or e.ssm_state.ctx != null;
    try testing.expect(holds);
}

test "batched MTP state includes the last row activated by round begin" {
    if (comptime !@import("../arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    const allocator = testing.allocator;
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    const q4 = qwen4_state.stateOf(&xfm);
    const q4f = @import("qwen4_mtp.zig");
    var head: qwen4_mtp.Qwen4Mtp = undefined;
    head.cache = try KVCache.init(allocator, 1);
    head.entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    head.qsa_marks = .{};
    head.seq_offset = 0;
    head.pos_base = 0;
    q4.mtp = head;
    defer q4.mtp.?.cache.deinit();
    var a: q4f.Qwen4MtpState = .{ .cache = try KVCache.init(allocator, 1), .entry = head.entry };
    defer a.deinit();
    var b: q4f.Qwen4MtpState = .{ .cache = try KVCache.init(allocator, 1), .entry = head.entry };
    defer b.deinit();
    q4f.qwen4MtpActivate(&xfm, &a);
    q4.mtp.?.seq_offset = 7;
    q4.mtp.?.cache.step = 7;
    q4.mtp.?.pos_base = 3;
    q4f.qwen4MtpActivate(&xfm, &b);
    q4.mtp.?.seq_offset = 2;
    q4.mtp.?.cache.step = 2;
    q4.mtp.?.pos_base = 11;
    const caches = [_]MtpCacheRef{
        MtpCacheRef.of("qwen4", .{ .t = &xfm, .st = &a, .allocator = allocator }),
        MtpCacheRef.of("qwen4", .{ .t = &xfm, .st = &b, .allocator = allocator }),
    };
    const want = [_]q4f.Qwen4MtpState.Meta{
        .{ .stash_len = 7, .origin = 3, .cache_step = 7 },
        .{ .stash_len = 2, .origin = 11, .cache_step = 2 },
    };
    for (caches, want) |cache, meta| {
        const state = cache.as("qwen4").batchState();
        try testing.expectEqual(meta, state.meta());
    }
    try testing.expect(q4.mtp_owner == null);
}

test "MTP continuation releases its owned chain when drafting fails" {
    if (comptime !@import("../arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var xfm = testTrunk("qwen4_exp");
    xfm.s = s;
    var state: @import("qwen4_mtp.zig").Qwen4MtpState = undefined;
    var gen: Generator = undefined;
    gen.xfm = &xfm;
    gen.mtp = MtpHeadRef.of("qwen4", &xfm);
    gen.mtp_cache = MtpCacheRef.of("qwen4", .{ .t = &xfm, .st = &state, .allocator = allocator });
    gen.sampling = .{ .temperature = 0 };
    gen.ctx.arch_ctx = .{};
    gen.mtp_hist_stash = null;
    gen.last_hidden = .{ .ctx = null };
    const chain: MtpPreDraft = .{
        .plan = .{ .m_lo = 1, .m_hi = 2, .tau_ln = 0 },
        .off0 = 0,
        .t1 = 1,
        .t1_arr = mlx.mlx_array_new(),
        .drafts = try allocator.alloc(u32, 2),
        .draft_arrs = undefined,
        .n_drafted = 0,
        .conf_arrs = try allocator.alloc(mlx.mlx_array, 1),
        .n_conf = 0,
        .q_probs = try allocator.alloc(mlx.mlx_array, 2),
        .n_qp = 0,
        .h_chain = null,
        .m = 1,
    };
    const open: MtpRoundOpen = .{
        .chain = chain,
        .tracing = false,
        .ph = undefined,
        .round_watch = undefined,
    };
    try expectError(error.NoMtpHead, mtp_round.mtpRoundContinue(&gen, allocator, open));
}

test "PrefillJob.init frees unadopted restored MTP cache on early error or disabled mode" {
    if (comptime !@import("../arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.gpuStream();
    var xfm = testTrunk("qwen4_exp");
    xfm.arch = @import("../arch/registry.zig").ofModelType("qwen4_exp").?;
    xfm.config.vocab_size = 1024;
    xfm.config.num_hidden_layers = 1;
    xfm.config.max_position_embeddings = 4096;
    xfm.s = s;
    xfm.allocator = a;
    xfm.suppress_mask = null;
    const q4 = qwen4_state.stateOf(&xfm);
    var head: qwen4_mtp.Qwen4Mtp = undefined;
    head.cache = try KVCache.init(a, 2);
    head.entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    head.qsa_marks = .{};
    head.seq_offset = 0;
    head.pos_base = -1;
    q4.mtp = head;
    defer q4.mtp.?.cache.deinit();

    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var slot_kv = try KVCache.init(a, 1);
    defer slot_kv.deinit();
    var slot_off: usize = 0;
    const ctx: ForwardCtx = .{
        .cache = &slot_kv,
        .moe_seq_offset = &slot_off,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };
    const mtp_head = MtpHeadRef.of("qwen4", &xfm);

    const makeRestored = struct {
        fn call(alloc: std.mem.Allocator, h: MtpHeadRef, stream: mlx.mlx_stream) !generate.MtpRestored {
            var mc = try h.makeCache(alloc);
            errdefer mc.deinit();
            const kv = mc.kv().?;
            kv.bound(1024);
            var rows = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rows);
            try mlx.check(mlx.mlx_zeros(&rows, &[_]c_int{ 1, 2, 1024, 64 }, 4, .bfloat16, stream));
            var view = try kv.update(0, rows, rows, stream, 0);
            defer view.deinit();
            try mlx.check(mlx.mlx_array_eval(kv.entries[0].keys.array));
            try mlx.check(mlx.mlx_array_eval(kv.entries[0].values.array));
            try mlx.check(mlx.mlx_synchronize(stream));
            return .{ .cache = mc, .base = 0 };
        }
    }.call;

    try mlx.check(mlx.mlx_synchronize(s));
    var base_active: usize = 0;
    _ = mlx.mlx_get_active_memory(&base_active);

    // (a) EmptyPrompt
    {
        const restored = try makeRestored(a, mtp_head, s);
        var active_with: usize = 0;
        _ = mlx.mlx_get_active_memory(&active_with);
        try testing.expect(active_with > base_active);
        try testing.expectError(error.EmptyPrompt, prefill_job.PrefillJob.init(
            io,
            a,
            &xfm,
            &tok,
            &.{},
            4,
            .{ .temperature = 0 },
            &.{},
            .{ .ctx = ctx, .mtp_enabled = true, .mtp = mtp_head, .mtp_cache_restored = restored },
        ));
        try mlx.check(mlx.mlx_synchronize(s));
        var active_after: usize = 0;
        _ = mlx.mlx_get_active_memory(&active_after);
        try testing.expectEqual(base_active, active_after);
    }

    // (b) PromptTokenOutOfVocab
    {
        const restored = try makeRestored(a, mtp_head, s);
        try testing.expectError(error.PromptTokenOutOfVocab, prefill_job.PrefillJob.init(
            io,
            a,
            &xfm,
            &tok,
            &.{1024},
            4,
            .{ .temperature = 0 },
            &.{},
            .{ .ctx = ctx, .mtp_enabled = true, .mtp = mtp_head, .mtp_cache_restored = restored },
        ));
        try mlx.check(mlx.mlx_synchronize(s));
        var active_after: usize = 0;
        _ = mlx.mlx_get_active_memory(&active_after);
        try testing.expectEqual(base_active, active_after);
    }

    // (c) Disabled mode (mtp_enabled = false) on happy path
    {
        const restored = try makeRestored(a, mtp_head, s);
        var job = try prefill_job.PrefillJob.init(
            io,
            a,
            &xfm,
            &tok,
            &.{1},
            4,
            .{ .temperature = 0 },
            &.{},
            .{ .ctx = ctx, .mtp_enabled = false, .mtp = mtp_head, .mtp_cache_restored = restored },
        );
        job.deinit();
        try mlx.check(mlx.mlx_synchronize(s));
        var active_after: usize = 0;
        _ = mlx.mlx_get_active_memory(&active_after);
        try testing.expectEqual(base_active, active_after);
    }

    // (d) Allocation failure (ids_i32 OOM) after early validation
    {
        const restored = try makeRestored(a, mtp_head, s);
        var failing = testing.FailingAllocator.init(a, .{ .fail_index = 0 });
        try testing.expectError(error.OutOfMemory, prefill_job.PrefillJob.init(
            io,
            failing.allocator(),
            &xfm,
            &tok,
            &.{1},
            4,
            .{ .temperature = 0 },
            &.{},
            .{ .ctx = ctx, .mtp_enabled = true, .mtp = mtp_head, .mtp_cache_restored = restored },
        ));
        try mlx.check(mlx.mlx_synchronize(s));
        var active_after: usize = 0;
        _ = mlx.mlx_get_active_memory(&active_after);
        try testing.expectEqual(base_active, active_after);
    }
}

test "PrefillJob.init reserves Qwen4 MTP head QSA only for its own MTP cache and relative to mtp_position_base" {
    if (comptime !@import("../arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.gpuStream();
    var xfm = testTrunk("qwen4_exp");
    xfm.arch = @import("../arch/registry.zig").ofModelType("qwen4_exp").?;
    xfm.config.vocab_size = 1024;
    xfm.config.num_hidden_layers = 1;
    xfm.config.max_position_embeddings = 4096;
    xfm.s = s;
    xfm.allocator = a;
    xfm.suppress_mask = null;
    const q4 = qwen4_state.stateOf(&xfm);
    var head: qwen4_mtp.Qwen4Mtp = undefined;
    head.cache = try KVCache.init(a, 2);
    head.entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    head.qsa_marks = .{};
    head.seq_offset = 0;
    head.pos_base = -1;
    q4.mtp = head;
    defer q4.mtp.?.cache.deinit();

    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const mtp_head = MtpHeadRef.of("qwen4", &xfm);
    const SpecWarmSlot = @import("../trunk_ops.zig").SpecWarmSlot;

    // Slot A: short MTP request.
    var slot_a = try SpecWarmSlot.init(&xfm, .dense, 1);
    defer slot_a.deinit(a);
    const prompt_short: [16]u32 = @splat(1);
    var job_a = try prefill_job.PrefillJob.init(
        io,
        a,
        &xfm,
        &tok,
        &prompt_short,
        8,
        .{ .temperature = 0 },
        &.{},
        .{ .ctx = slot_a.ctx, .pinned_prefill_chunk = 8, .mtp_enabled = true, .mtp = mtp_head },
    );
    defer job_a.deinit();
    const a_head_reserve = qwen4_qsa_state.qsaAccelConst(&q4.mtp.?.entry).reserve_rows;
    const a_head_end = qwen4_qsa_state.qsaAccelConst(&q4.mtp.?.entry).end_rows;
    try testing.expectEqual(@as(usize, 16), a_head_reserve);
    try testing.expectEqual(slot_a.cache.end_tokens, a_head_end);

    // Slot B: long non-MTP request while Slot A's MTP head is still active on `xfm`.
    // Slot B must reserve its own trunk SSM entries without clobbering Slot A's active head QSA hold.
    var slot_b = try SpecWarmSlot.init(&xfm, .dense, 1);
    defer slot_b.deinit(a);
    const prompt_long: [64]u32 = @splat(2);
    var job_b = try prefill_job.PrefillJob.init(
        io,
        a,
        &xfm,
        &tok,
        &prompt_long,
        100,
        .{ .temperature = 0 },
        &.{},
        .{ .ctx = slot_b.ctx, .pinned_prefill_chunk = 8, .mtp_enabled = false, .mtp = null },
    );
    defer job_b.deinit();
    try testing.expectEqual(@as(usize, 64), qwen4_qsa_state.qsaAccelConst(&slot_b.entries[0]).reserve_rows);
    try testing.expectEqual(slot_b.cache.end_tokens, qwen4_qsa_state.qsaAccelConst(&slot_b.entries[0]).end_rows);
    try testing.expectEqual(a_head_reserve, qwen4_qsa_state.qsaAccelConst(&q4.mtp.?.entry).reserve_rows);
    try testing.expectEqual(a_head_end, qwen4_qsa_state.qsaAccelConst(&q4.mtp.?.entry).end_rows);

    job_b.deinit();
    job_a.deinit();

    // Slot C: warm MTP request with mtp_position_base > 0 (blind start at ssm_checkpoint_pos_offset = 64).
    // Head QSA reservation must be relative to mtp_position_base while trunk SSM entries stay absolute.
    var slot_c = try SpecWarmSlot.init(&xfm, .dense, 1);
    defer slot_c.deinit(a);
    const prompt_tail: [24]u32 = @splat(3);
    var job_c = try prefill_job.PrefillJob.init(
        io,
        a,
        &xfm,
        &tok,
        &prompt_tail,
        20,
        .{ .temperature = 0 },
        &.{},
        .{
            .ctx = slot_c.ctx,
            .pinned_prefill_chunk = 8,
            .ssm_checkpoint_pos_offset = 64,
            .mtp_enabled = true,
            .mtp = mtp_head,
        },
    );
    defer job_c.deinit();
    try testing.expectEqual(@as(usize, 64), job_c.mtp_position_base);
    try testing.expectEqual(@as(usize, 88 - 64), qwen4_qsa_state.qsaAccelConst(&q4.mtp.?.entry).reserve_rows);
    try testing.expectEqual(slot_c.cache.end_tokens - 64, qwen4_qsa_state.qsaAccelConst(&q4.mtp.?.entry).end_rows);
    try testing.expectEqual(slot_c.cache.end_tokens, qwen4_qsa_state.qsaAccelConst(&slot_c.entries[0]).end_rows);
}

test "PrefillJob.init + Generator.mtpResetLocalWindowIfNeeded bound Qwen4 local MTP window under trunk-only offload" {
    if (comptime !@import("../arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.gpuStream();
    const qwen4_offload = @import("qwen4_offload.zig");
    var rt_local: qwen4_offload.Runtime = undefined;
    rt_local.mtp_layer_ord = null;

    var xfm = testTrunk("qwen4_moe");
    xfm.arch = @import("../arch/registry.zig").ofModelType("qwen4_moe").?;
    xfm.config.vocab_size = 1024;
    xfm.config.num_hidden_layers = 1;
    xfm.config.max_position_embeddings = 8192;
    xfm.config.indexer_budget = 64;
    xfm.config.indexer_compress_ratio = 4;
    xfm.s = s;
    xfm.allocator = a;
    xfm.suppress_mask = null;
    const q4 = qwen4_state.stateOf(&xfm);
    q4.kv_offload = &rt_local;
    defer q4.kv_offload = null;

    var head: qwen4_mtp.Qwen4Mtp = undefined;
    head.cache = try KVCache.init(a, 2);
    head.entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    head.qsa_marks = .{};
    head.seq_offset = 0;
    head.pos_base = -1;
    q4.mtp = head;
    defer q4.mtp.?.cache.deinit();

    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const mtp_head = MtpHeadRef.of("qwen4", &xfm);
    const SpecWarmSlot = @import("../trunk_ops.zig").SpecWarmSlot;

    // 1. Cold prefill primes only the trailing `budget / 2` prompt rows (`mtp_start_pos = 127 - 32 = 95`)
    //    and caps MTP hold to `indexer_budget` (64).
    var slot_a = try SpecWarmSlot.init(&xfm, .dense, 1);
    defer slot_a.deinit(a);
    const prompt_long: [128]u32 = @splat(5);
    var job_a = try prefill_job.PrefillJob.init(
        io,
        a,
        &xfm,
        &tok,
        &prompt_long,
        200,
        .{ .temperature = 0 },
        &.{},
        .{ .ctx = slot_a.ctx, .pinned_prefill_chunk = 32, .mtp_enabled = true, .mtp = mtp_head },
    );
    defer job_a.deinit();
    try testing.expectEqual(@as(usize, 95), job_a.mtp_start_pos);
    try testing.expectEqual(@as(usize, 95), job_a.mtp_position_base);
    try testing.expect(!job_a.mtp_history_started);
    try testing.expectEqual(@as(usize, 64), qwen4_qsa_state.qsaAccelConst(&q4.mtp.?.entry).end_rows);
    try testing.expectEqual(@as(usize, 64), q4.mtp.?.cache.end_tokens);
    job_a.deinit();

    // 2. Warm prefix hit whose new tail exceeds `prompt_prime` (32) drops stale restored `mtp_given` to prevent `MtpPositionGap`.
    var slot_b = try SpecWarmSlot.init(&xfm, .dense, 1);
    defer slot_b.deinit(a);
    const restored_b = try mtp_head.makeCache(a);
    q4.mtp.?.seq_offset = 12;
    const prompt_tail: [40]u32 = @splat(6);
    var job_b = try prefill_job.PrefillJob.init(
        io,
        a,
        &xfm,
        &tok,
        &prompt_tail,
        32,
        .{ .temperature = 0 },
        &.{},
        .{
            .ctx = slot_b.ctx,
            .pinned_prefill_chunk = 8,
            .ssm_checkpoint_pos_offset = 100,
            .mtp_enabled = true,
            .mtp = mtp_head,
            .mtp_cache_restored = .{ .cache = restored_b, .base = 88 },
        },
    );
    defer job_b.deinit();
    try testing.expect(!job_b.mtp_history_started);
    try testing.expectEqual(@as(usize, 107), job_b.mtp_position_base);
    try testing.expectEqual(@as(usize, 0), job_b.mtp_cache.?.step());
    job_b.deinit();

    // 3. Warm prefix hit with a short tail fitting inside `(prompt_prime, max_tokens)` preserves restored MTP history seamlessly.
    var slot_c = try SpecWarmSlot.init(&xfm, .dense, 1);
    defer slot_c.deinit(a);
    const restored_c = try mtp_head.makeCache(a);
    q4.mtp.?.seq_offset = 20;
    const prompt_short_tail: [8]u32 = @splat(7);
    var job_c = try prefill_job.PrefillJob.init(
        io,
        a,
        &xfm,
        &tok,
        &prompt_short_tail,
        32,
        .{ .temperature = 0 },
        &.{},
        .{
            .ctx = slot_c.ctx,
            .pinned_prefill_chunk = 8,
            .ssm_checkpoint_pos_offset = 100,
            .mtp_enabled = true,
            .mtp = mtp_head,
            .mtp_cache_restored = .{ .cache = restored_c, .base = 80 },
        },
    );
    defer job_c.deinit();
    try testing.expect(job_c.mtp_history_started);
    try testing.expectEqual(@as(usize, 80), job_c.mtp_position_base);
    try testing.expectEqual(@as(usize, 20), job_c.mtp_cache.?.step());

    // 4. `Generator.mtpResetLocalWindowIfNeeded` resets when `off0 + stash_n + extra_rows > max_tokens`
    //    and advances `mtp_position_base` by `off0 + stash_n`, preserving exact absolute coordinates.
    var gen: Generator = undefined;
    gen.xfm = &xfm;
    gen.mtp = mtp_head;
    gen.mtp_cache = job_c.mtp_cache;
    job_c.mtp_cache = null;
    defer if (gen.mtp_cache) |*mc| mc.deinit();
    gen.mtp_position_base = 500;
    gen.mtp_hist_stash = null;
    defer if (gen.mtp_hist_stash) |*st| st.deinit();

    q4.mtp.?.seq_offset = 60;
    // 60 + 0 + 4 <= 64 -> stays warm.
    try testing.expect(!(try gen.mtpResetLocalWindowIfNeeded(4)));
    try testing.expectEqual(@as(usize, 60), gen.mtp_cache.?.step());
    try testing.expectEqual(@as(usize, 500), gen.mtp_position_base);

    // Pending stash of 3 rows starting at off0 = 58: 58 + 3 + 4 = 65 > 64 -> resets and advances base to 500 + 61 = 561!
    gen.mtp_hist_stash = .{
        .ids = mlx.mlx_array_new(),
        .hidden = mlx.mlx_array_new(),
        .off0 = 58,
        .n = 3,
    };
    try testing.expect(try gen.mtpResetLocalWindowIfNeeded(4));
    try testing.expect(gen.mtp_hist_stash == null);
    try testing.expectEqual(@as(usize, 0), gen.mtp_cache.?.step());
    try testing.expectEqual(@as(usize, 561), gen.mtp_position_base);

    // 5. `mtpChainInit` clamps `plan.m_hi`/`plan.m_lo` (and stochastic `q_probs`/`drafts` slices)
    //    to `win.max_tokens` when `indexer_budget < plan.m_lo`, and `mtpChainDispatch` bounds cleanly on `chain.m`.
    xfm.config.indexer_budget = 3;
    gen.sampling = .{ .temperature = 0.7 };
    gen.opts = .{};
    var chain = try mtp_round.mtpChainInit(&gen, a, .{ .m_lo = 4, .m_hi = 6, .tau_ln = 0 }, 42);
    defer chain.deinit(a);
    try testing.expectEqual(@as(u32, 3), chain.plan.m_hi);
    try testing.expectEqual(@as(u32, 3), chain.plan.m_lo);
    try testing.expectEqual(@as(u32, 3), chain.m);
    try testing.expectEqual(@as(usize, 3), chain.drafts.len);
    try testing.expectEqual(@as(usize, 3), chain.q_probs.?.len);
    // `mtpChainDispatch(&chain, 0, chain.m)` (what `mtpMaybePreDraft`/`mtpRoundBegin` call) stays in-bounds on `chain.m`.
    for (0..chain.m) |i| {
        const v: i32 = @intCast(i + 1);
        chain.draft_arrs[i] = try mlx.newData(&v, &[_]c_int{1}, .int32);
        chain.q_probs.?[i] = try mlx.newData(&v, &[_]c_int{1}, .int32);
        chain.n_drafted = @intCast(i + 1);
        chain.n_qp = @intCast(i + 1);
    }
    try mtp_round.mtpChainDispatch(&chain, 0, chain.m);
}

test "PrefillJob.init on Qwen4 Cooler keeps another slot MTP head QSA hold intact and subtracts mtp_position_base (QWEN4_STQ_TINY)" {
    if (comptime !@import("../arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    const contract = @import("../cooler_contract_test.zig");
    const arch_handle = @import("../arch/handle.zig");
    const arch_sched = @import("../arch/sched.zig");
    const SpecWarmSlot = @import("../trunk_ops.zig").SpecWarmSlot;
    try contract.servedOn("qwen4", &.{"QWEN4_STQ_TINY"}, struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const io = std.Io.Threaded.global_single_threaded.io();
            var ld: contract.Load = undefined;
            try ld.openLight(C, dir, true);
            defer _ = ld.close();
            const turn = arch_handle.turnFor(ld.h, &ld.config);
            defer turn.end();
            defer arch_sched.endRequest(&ld.config);

            const q4 = qwen4_state.stateOf(ld.xfm);
            try testing.expect(q4.mtp != null);
            try testing.expect(q4.plans != null);
            const mtp_head = MtpHeadRef.fromModel(ld.xfm, true, null) orelse return error.MissingMtpHead;
            var tok = Tokenizer.initEmpty(a);
            defer tok.deinit();

            // Slot A: short MTP request.
            var slot_a = try SpecWarmSlot.init(ld.xfm, .dense, 1);
            defer slot_a.deinit(a);
            var job_a = try prefill_job.PrefillJob.init(
                io,
                a,
                ld.xfm,
                &tok,
                ids[0..8],
                4,
                .{ .temperature = 0 },
                &.{},
                .{ .ctx = slot_a.ctx, .mtp_enabled = true, .mtp = mtp_head },
            );
            defer job_a.deinit();
            const a_head_reserve = qwen4_qsa_state.qsaAccelConst(&q4.mtp.?.entry).reserve_rows;
            const a_head_end = qwen4_qsa_state.qsaAccelConst(&q4.mtp.?.entry).end_rows;
            try testing.expectEqual(slot_a.cache.end_tokens, a_head_reserve);
            try testing.expectEqual(slot_a.cache.end_tokens, a_head_end);

            // Slot B: long non-MTP request must not clobber Slot A's active head QSA hold.
            var slot_b = try SpecWarmSlot.init(ld.xfm, .dense, 1);
            defer slot_b.deinit(a);
            var job_b = try prefill_job.PrefillJob.init(
                io,
                a,
                ld.xfm,
                &tok,
                ids,
                64,
                .{ .temperature = 0 },
                &.{},
                .{ .ctx = slot_b.ctx, .mtp_enabled = false, .mtp = null },
            );
            defer job_b.deinit();
            try testing.expectEqual(a_head_reserve, qwen4_qsa_state.qsaAccelConst(&q4.mtp.?.entry).reserve_rows);
            try testing.expectEqual(a_head_end, qwen4_qsa_state.qsaAccelConst(&q4.mtp.?.entry).end_rows);

            job_b.deinit();
            job_a.deinit();

            // Slot C: warm MTP request with mtp_position_base = 64.
            var slot_c = try SpecWarmSlot.init(ld.xfm, .dense, 1);
            defer slot_c.deinit(a);
            var job_c = try prefill_job.PrefillJob.init(
                io,
                a,
                ld.xfm,
                &tok,
                ids[0..16],
                12,
                .{ .temperature = 0 },
                &.{},
                .{
                    .ctx = slot_c.ctx,
                    .ssm_checkpoint_pos_offset = 64,
                    .mtp_enabled = true,
                    .mtp = mtp_head,
                },
            );
            defer job_c.deinit();
            try testing.expectEqual(slot_c.cache.end_tokens - 64, qwen4_qsa_state.qsaAccelConst(&q4.mtp.?.entry).reserve_rows);
            try testing.expectEqual(slot_c.cache.end_tokens - 64, qwen4_qsa_state.qsaAccelConst(&q4.mtp.?.entry).end_rows);
            try testing.expectEqual(slot_c.cache.end_tokens, qwen4_qsa_state.qsaAccelConst(&slot_c.entries[0]).end_rows);
        }
    }.run);
}

test "qwen4MtpStateNew starts with clean QSA reservation metadata instead of inheriting the active slot" {
    if (comptime !@import("../arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.gpuStream();
    var xfm = testTrunk("qwen4_exp");
    xfm.arch = @import("../arch/registry.zig").ofModelType("qwen4_exp").?;
    xfm.config.vocab_size = 1024;
    xfm.config.num_hidden_layers = 1;
    xfm.config.max_position_embeddings = 4096;
    xfm.s = s;
    xfm.allocator = a;
    xfm.suppress_mask = null;
    const q4 = qwen4_state.stateOf(&xfm);
    var head: qwen4_mtp.Qwen4Mtp = undefined;
    head.cache = try KVCache.init(a, 2);
    head.entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = 8 };
    head.qsa_marks = .{};
    head.seq_offset = 0;
    head.pos_base = -1;
    q4.mtp = head;
    defer q4.mtp.?.cache.deinit();

    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const mtp_head = MtpHeadRef.of("qwen4", &xfm);
    const SpecWarmSlot = @import("../trunk_ops.zig").SpecWarmSlot;

    // Slot A: long MTP request leaves a large QSA reservation active on `q4.mtp`.
    var slot_a = try SpecWarmSlot.init(&xfm, .dense, 1);
    defer slot_a.deinit(a);
    const prompt_long: [64]u32 = @splat(1);
    var job_a = try prefill_job.PrefillJob.init(
        io,
        a,
        &xfm,
        &tok,
        &prompt_long,
        128,
        .{ .temperature = 0 },
        &.{},
        .{ .ctx = slot_a.ctx, .pinned_prefill_chunk = 8, .mtp_enabled = true, .mtp = mtp_head },
    );
    defer job_a.deinit();
    try testing.expectEqual(@as(usize, 64), qwen4_qsa_state.qsaAccelConst(&q4.mtp.?.entry).reserve_rows);
    try testing.expectEqual(slot_a.cache.end_tokens, qwen4_qsa_state.qsaAccelConst(&q4.mtp.?.entry).end_rows);

    // Direct qwen4MtpStateNew while Slot A is active must preserve qsa_ratio only and zero QSA holds.
    var fresh = try qwen4_mtp.qwen4MtpStateNew(&xfm);
    defer fresh.deinit();
    try testing.expectEqual(@as(c_int, 8), fresh.entry.qsa_ratio);
    try testing.expectEqual(@as(usize, 0), qwen4_qsa_state.qsaAccelConst(&fresh.entry).reserve_rows);
    try testing.expectEqual(@as(usize, 0), qwen4_qsa_state.qsaAccelConst(&fresh.entry).end_rows);

    // Slot B: short MTP request initialized while Slot A is active must get its own reservation (16), not Slot A's (64).
    var slot_b = try SpecWarmSlot.init(&xfm, .dense, 1);
    defer slot_b.deinit(a);
    const prompt_short: [16]u32 = @splat(2);
    var job_b = try prefill_job.PrefillJob.init(
        io,
        a,
        &xfm,
        &tok,
        &prompt_short,
        8,
        .{ .temperature = 0 },
        &.{},
        .{ .ctx = slot_b.ctx, .pinned_prefill_chunk = 8, .mtp_enabled = true, .mtp = mtp_head },
    );
    defer job_b.deinit();
    try testing.expectEqual(@as(usize, 16), qwen4_qsa_state.qsaAccelConst(&q4.mtp.?.entry).reserve_rows);
    try testing.expectEqual(slot_b.cache.end_tokens, qwen4_qsa_state.qsaAccelConst(&q4.mtp.?.entry).end_rows);
}

test "PrefillJob DFlash stepping, mid-prefill abort, and fault unwind (QWEN4_STQ_TINY)" {
    if (comptime !@import("../arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    const contract = @import("../cooler_contract_test.zig");
    const dflash_mod = @import("../dflash.zig");
    const safetensors = @import("../safetensors.zig");
    try contract.servedOn("qwen4", &.{"QWEN4_STQ_TINY"}, struct {
        fn writeSlidingAssistant(io: std.Io, alloc: std.mem.Allocator, dir: std.Io.Dir, dir_path: []const u8, hidden: usize, sliding_window: usize, s: mlx.mlx_stream) !void {
            const cfg_json = try std.fmt.allocPrint(alloc,
                \\{{
                \\  "architectures": ["DFlashDraftModel"],
                \\  "model_type": "qwen3_dflash",
                \\  "is_causal": false,
                \\  "block_size": 4,
                \\  "mask_token_id": 0,
                \\  "target_layer_ids": [0, 3],
                \\  "hidden_size": {d},
                \\  "intermediate_size": {d},
                \\  "num_hidden_layers": 1,
                \\  "num_attention_heads": 4,
                \\  "num_key_value_heads": 2,
                \\  "head_dim": 32,
                \\  "rms_norm_eps": 1e-5,
                \\  "rope_theta": 10000.0,
                \\  "sliding_window": {d},
                \\  "vocab_size": 128,
                \\  "layer_types": ["sliding_attention"]
                \\}}
            , .{ hidden, hidden, sliding_window });
            defer alloc.free(cfg_json);
            try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
            const st_path = try std.fmt.allocPrint(alloc, "{s}/model.safetensors", .{dir_path});
            defer alloc.free(st_path);
            var map = safetensors.Loaded.init(alloc);
            defer map.deinit();
            const putZeros = struct {
                fn f(m: *safetensors.Loaded, ev: mlx.mlx_vector_array, key: []const u8, shape: []const c_int, st: mlx.mlx_stream) !void {
                    var arr = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(arr);
                    try mlx.check(mlx.mlx_zeros(&arr, shape.ptr, @intCast(shape.len), .bfloat16, st));
                    _ = mlx.mlx_vector_array_append_value(ev, arr);
                    try m.put(key, arr);
                }
            }.f;
            const putOnes = struct {
                fn f(m: *safetensors.Loaded, ev: mlx.mlx_vector_array, key: []const u8, len: c_int, st: mlx.mlx_stream) !void {
                    var arr = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(arr);
                    const sh = [_]c_int{len};
                    try mlx.check(mlx.mlx_ones(&arr, &sh, 1, .bfloat16, st));
                    _ = mlx.mlx_vector_array_append_value(ev, arr);
                    try m.put(key, arr);
                }
            }.f;
            const ev = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ev);
            const h: c_int = @intCast(hidden);
            try putZeros(&map, ev, "encoder.fc.weight", &.{ h, 2 * h }, s);
            try putOnes(&map, ev, "encoder.output_norm_enc.weight", h, s);
            try putOnes(&map, ev, "norm.weight", h, s);
            try putOnes(&map, ev, "layers.0.input_layernorm.weight", h, s);
            try putOnes(&map, ev, "layers.0.post_attention_layernorm.weight", h, s);
            try putZeros(&map, ev, "layers.0.self_attn.q_proj.weight", &.{ 128, h }, s);
            try putOnes(&map, ev, "layers.0.self_attn.q_norm.weight", 32, s);
            try putZeros(&map, ev, "layers.0.self_attn.k_proj.weight", &.{ 64, h }, s);
            try putOnes(&map, ev, "layers.0.self_attn.k_norm.weight", 32, s);
            try putZeros(&map, ev, "layers.0.self_attn.v_proj.weight", &.{ 64, h }, s);
            try putZeros(&map, ev, "layers.0.self_attn.o_proj.weight", &.{ h, 128 }, s);
            try putZeros(&map, ev, "layers.0.mlp.gate_proj.weight", &.{ h, h }, s);
            try putZeros(&map, ev, "layers.0.mlp.up_proj.weight", &.{ h, h }, s);
            try putZeros(&map, ev, "layers.0.mlp.down_proj.weight", &.{ h, h }, s);
            try mlx.check(mlx.mlx_eval(ev));
            _ = try map.writeFile(io, st_path, s);
        }

        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const io = std.Io.Threaded.global_single_threaded.io();
            var ld: contract.Load = undefined;
            try ld.openLight(C, dir, false);
            defer _ = ld.close();

            const chunk_w = prefill_plan.prefillWidth(&ld.xfm.config, 0, 64);
            var tmp_dir = testing.tmpDir(.{});
            defer tmp_dir.cleanup();
            var path_buf: [512]u8 = undefined;
            const dir_path = path_buf[0..try tmp_dir.dir.realPathFile(io, ".", &path_buf)];
            // `nextChunkEnd` merges remainders <= TAIL_MERGE_MAX (512) when non-adaptive; add +2 past 2*chunk_w + TAIL_MERGE_MAX
            // so two full chunks run before the merged final prefix chunk, and size the sliding window past the whole prefix.
            const prompt_len = 2 * chunk_w + prefill_plan.TAIL_MERGE_MAX + 2;
            try writeSlidingAssistant(io, a, tmp_dir.dir, dir_path, ld.config.hidden_size, prompt_len + 64, ld.xfm.s);

            var assistant = try dflash_mod.loadDflashQuant(io, a, ld.xfm.s, dir_path, 0);
            defer assistant.deinit();
            assistant.sliding_serving = true;
            try assistant.bind(ld.xfm);

            const prompt = try a.alloc(u32, prompt_len);
            defer a.free(prompt);
            for (prompt, 0..) |*t, i| t.* = ids[i % ids.len];
            const dfl_opts: Generator.InitOptions = .{
                .pinned_prefill_chunk = 64,
                .dflash_enabled = true,
                .dflash = &assistant,
            };

            var tok = Tokenizer.initEmpty(a);
            defer tok.deinit();

            // Baseline whole prefill with DFlash enabled.
            var whole: std.ArrayList(u32) = .empty;
            defer whole.deinit(a);
            {
                try ld.xfm.resetCache();
                var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, prompt, 6, .{ .temperature = 0.0 }, &.{}, dfl_opts);
                defer gen.deinit(a);
                try testing.expectEqual(prompt.len, gen.dflash_ctx.?.absLen());
                while (try spec_dispatch.nextDflash(&gen, a)) |r| {
                    defer a.free(r.tokens);
                    try whole.appendSlice(a, r.tokens);
                }
            }

            // Full stepped DFlash prefill matches whole prefill and clears capture_layers between chunks.
            {
                try ld.xfm.resetCache();
                var job = try prefill_job.PrefillJob.init(io, a, ld.xfm, &tok, prompt, 6, .{ .temperature = 0.0 }, &.{}, dfl_opts);
                defer job.deinit();
                try testing.expect(job.dflash_active);
                try testing.expect(job.dflash_ctx != null);
                var more: usize = 0;
                errdefer std.debug.print("dflash stepped: chunk_w={d} prompt_len={d} loop_end={d} pos={d} more={d}\n", .{ chunk_w, prompt.len, job.loop_end, job.pos, more });
                while (try job.step(0) == .more) : (more += 1) {
                    try testing.expect(job.ctx.capture_layers == null);
                    try testing.expectEqual(job.pos, job.dflash_ctx.?.absLen());
                }
                try testing.expect(more >= 2);
                try testing.expect(job.ctx.capture_layers == null);
                try testing.expectEqual(job.loop_end, job.dflash_ctx.?.absLen());
                var gen = try job.finish();
                defer gen.deinit(a);
                try testing.expect(job.dflash_ctx == null);
                try testing.expectEqual(prompt.len, gen.dflash_ctx.?.absLen());
                var got: std.ArrayList(u32) = .empty;
                defer got.deinit(a);
                while (try spec_dispatch.nextDflash(&gen, a)) |r| {
                    defer a.free(r.tokens);
                    try got.appendSlice(a, r.tokens);
                }
                try testing.expectEqualSlices(u32, whole.items, got.items);
            }

            // Mid-prefill DFlash abort frees dflash_ctx and dfl_out_buf cleanly on idempotent deinit().
            {
                try ld.xfm.resetCache();
                var job = try prefill_job.PrefillJob.init(io, a, ld.xfm, &tok, prompt, 6, .{ .temperature = 0.0 }, &.{}, dfl_opts);
                defer job.deinit();
                try testing.expectEqual(prefill_job.PrefillJob.Step.more, try job.step(0));
                try testing.expect(job.ctx.capture_layers == null);
                try testing.expectEqual(job.pos, job.dflash_ctx.?.absLen());
                job.deinit();
                try testing.expect(job.dflash_ctx == null);
                try testing.expectEqual(@as(usize, 0), job.dfl_out_buf.len);
                try testing.expectEqual(.finished, job.phase);
                job.deinit();
            }

            // Latching MLX fault inside step() with DFlash active unwinds capture_layers, transitions to .failed, and leaks nothing.
            {
                try ld.xfm.resetCache();
                var job = try prefill_job.PrefillJob.init(io, a, ld.xfm, &tok, prompt, 6, .{ .temperature = 0.0 }, &.{}, dfl_opts);
                defer job.deinit();
                mlx.armLatchingFaultForTest(1);
                defer mlx.armLatchingFaultForTest(0);
                const step_res = job.step(0);
                const fired = mlx.latchingFaultFiredForTest();
                mlx.armLatchingFaultForTest(0);
                var latch_buf: [256]u8 = undefined;
                _ = mlx.takeError(&latch_buf);
                try testing.expect(fired);
                try testing.expectError(error.MlxError, step_res);
                try testing.expect(job.ctx.capture_layers == null);
                try testing.expectEqual(.failed, job.phase);
                job.deinit();
                try testing.expect(job.dflash_ctx == null);
                try testing.expectEqual(@as(usize, 0), job.dfl_out_buf.len);
                try testing.expectEqual(.finished, job.phase);
                job.deinit();
            }
        }
    }.run);
}

test "qwen4: qwen4MtpShrinkToRows settles and evicts oversized stores under a tight cap, shrinks detached views, and guards empty shapes" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const mlx_pages = @import("../mlx_pages.zig");
    const test_support = @import("../test_support.zig");
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    defer mlx.engine.budget(std.math.maxInt(u64)) catch {};

    const s = mlx.engine.stream();
    var t = testTrunk("qwen4_exp");
    t.s = s;
    var head: qwen4_mtp.Qwen4Mtp = undefined;
    head.cache = try KVCache.init(testing.allocator, 1);
    head.entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
    head.qsa_marks = .{};
    head.seq_offset = 0;
    head.pos_base = 0;
    t.arch_state.qwen4.mtp = head;
    defer {
        const m = &t.arch_state.qwen4.mtp.?;
        qwen4_qsa_state.ssmFreeQsaState(&m.entry);
        m.qsa_marks.deinit();
        m.cache.deinit();
    }

    const live_entry = &t.arch_state.qwen4.mtp.?.entry;
    const cap_blocks: c_int = 2048; // 512 KiB reservation store
    const used_blocks: c_int = 8; // 2 KiB live slice
    const hd: c_int = 128;

    // Case 1: direct view over oversized pooled_buf.
    // Under a zero-slack pool budget (`budget(0)`), shrink must take room via `roomFor`,
    // evaluate the copy, and settle/evict the 512 KiB store immediately WITHOUT `mlx.engine.close()`.
    {
        const qa = qwen4_qsa_state.qsaAccel(live_entry);
        qa.pooled_buf = try mlx_pages.reserveBuffer(&.{ 1, cap_blocks, hd }, .bfloat16, s);
        live_entry.qsa_pooled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(
            &live_entry.qsa_pooled,
            qa.pooled_buf.array,
            &[_]c_int{ 0, 0, 0 },
            3,
            &[_]c_int{ 1, used_blocks, hd },
            3,
            &[_]c_int{ 1, 1, 1 },
            3,
            s,
        ));
        qa.pooled_blocks = used_blocks;
        mlx.engine.close();
        mlx.engine.trim();

        const big_len = core.of(live_entry.qsa_pooled).store.len;
        const small_len = core.of(live_entry.qsa_pooled).nbytes();
        try testing.expectEqual(@as(usize, @intCast(cap_blocks * hd * 2)), big_len);
        try testing.expectEqual(@as(usize, @intCast(used_blocks * hd * 2)), small_len);
        const before_total = mlx.engine.poolTotal();

        try mlx.engine.budget(0);
        try qwen4_mtp.qwen4MtpShrinkToRows(&t);
        try mlx.engine.budget(std.math.maxInt(u64));

        // Still NO `mlx.engine.close()` before `trim()`: the old 512 KiB store must already be settled and evicted.
        mlx.engine.trim();
        const after_total = mlx.engine.poolTotal();
        try testing.expect(qwen4_qsa_state.qsaAccelConst(live_entry).pooled_buf.array.ctx == null);
        try testing.expectEqual(small_len, core.of(live_entry.qsa_pooled).store.len);
        try testing.expect(after_total < before_total);
        try testing.expect(before_total - after_total >= 256 * 1024);

        // Idempotent when there is no slack left.
        const shrunk_ctx = live_entry.qsa_pooled.ctx;
        try qwen4_mtp.qwen4MtpShrinkToRows(&t);
        try testing.expectEqual(shrunk_ctx, live_entry.qsa_pooled.ctx);
        qwen4_qsa_state.ssmFreeQsaState(live_entry);
        mlx.engine.close();
        mlx.engine.trim();
    }

    // Case 2: detached view left by `qwen4MtpTruncate` staying within the same QSA block
    // (`pooled_buf == .none` while `qsa_pooled` still pins the 512 KiB reservation store).
    {
        const m = &t.arch_state.qwen4.mtp.?;
        m.seq_offset = 35;
        live_entry.qsa_ratio = 4;
        live_entry.qsa_hist_rows = 35;
        const qa = qwen4_qsa_state.qsaAccel(live_entry);
        qa.key_rows = 3;
        live_entry.aux_state = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&live_entry.aux_state, &[_]c_int{ 1, 3, hd }, 3, .bfloat16, s));
        qa.pooled_buf = try mlx_pages.reserveBuffer(&.{ 1, cap_blocks, hd }, .bfloat16, s);
        live_entry.qsa_pooled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(
            &live_entry.qsa_pooled,
            qa.pooled_buf.array,
            &[_]c_int{ 0, 0, 0 },
            3,
            &[_]c_int{ 1, used_blocks, hd },
            3,
            &[_]c_int{ 1, 1, 1 },
            3,
            s,
        ));
        qa.pooled_blocks = used_blocks;
        mlx.engine.close();
        mlx.engine.trim();

        // Truncate 35 -> 34 stays in block 8 (`34 / 4 == 8 == used_blocks`): `pooled_buf` is cleared
        // to `.none` and `truncatePooled` returns early, leaving `qsa_pooled` as a detached view over 512 KiB.
        try qwen4_mtp.qwen4MtpTruncate(&t, 34);
        mlx.engine.close();
        mlx.engine.trim();
        try testing.expect(qwen4_qsa_state.qsaAccelConst(live_entry).pooled_buf.array.ctx == null);
        try testing.expect(live_entry.qsa_pooled.ctx != null);
        const small_len = core.of(live_entry.qsa_pooled).nbytes();
        try testing.expect(core.of(live_entry.qsa_pooled).store.len > small_len);
        const before_total = mlx.engine.poolTotal();

        try qwen4_mtp.qwen4MtpShrinkToRows(&t);
        mlx.engine.trim();
        const after_total = mlx.engine.poolTotal();
        try testing.expectEqual(small_len, core.of(live_entry.qsa_pooled).store.len);
        try testing.expect(after_total < before_total);
        try testing.expect(before_total - after_total >= 256 * 1024);

        qwen4_qsa_state.ssmFreeQsaState(live_entry);
        mlx.engine.close();
        mlx.engine.trim();
    }

    // Case 3: rank < 2 or zero-block pooled bank cleanly frees to null instead of panicking or copying 0 elements.
    {
        const qa = qwen4_qsa_state.qsaAccel(live_entry);
        qa.pooled_buf = try mlx_pages.reserveBuffer(&.{ 1, cap_blocks, hd }, .bfloat16, s);
        live_entry.qsa_pooled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&live_entry.qsa_pooled, &[_]c_int{4}, 1, .bfloat16, s));
        qa.pooled_blocks = 1;
        try qwen4_mtp.qwen4MtpShrinkToRows(&t);
        try testing.expect(live_entry.qsa_pooled.ctx == null);
        try testing.expect(qwen4_qsa_state.qsaAccelConst(live_entry).pooled_buf.array.ctx == null);
        try testing.expectEqual(@as(c_int, 0), qwen4_qsa_state.qsaAccelConst(live_entry).pooled_blocks);

        qwen4_qsa_state.qsaAccel(live_entry).pooled_buf = try mlx_pages.reserveBuffer(&.{ 1, cap_blocks, hd }, .bfloat16, s);
        live_entry.qsa_pooled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&live_entry.qsa_pooled, &[_]c_int{ 1, 0, hd }, 3, .bfloat16, s));
        qwen4_qsa_state.qsaAccel(live_entry).pooled_blocks = 1;
        try qwen4_mtp.qwen4MtpShrinkToRows(&t);
        try testing.expect(live_entry.qsa_pooled.ctx == null);
        try testing.expect(qwen4_qsa_state.qsaAccelConst(live_entry).pooled_buf.array.ctx == null);
        try testing.expectEqual(@as(c_int, 0), qwen4_qsa_state.qsaAccelConst(live_entry).pooled_blocks);
    }
}

test "thoughtPointTake activates the owning slot MTP state before marking head checkpoints" {
    if (comptime !@import("../arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    const allocator = testing.allocator;
    const q4f = @import("qwen4_mtp.zig");
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var xfm = testTrunk("qwen4_exp");
    xfm.arch = .qwen4;
    xfm.s = s;
    xfm.allocator = allocator;
    const q4 = &xfm.arch_state.qwen4;
    q4.plans = null;
    var head: q4f.Qwen4Mtp = undefined;
    head.cache = try KVCache.init(allocator, 1);
    head.entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    head.qsa_marks = .{};
    head.seq_offset = 0;
    head.pos_base = 0;
    q4.mtp = head;
    defer {
        const hm = &q4.mtp.?;
        @import("qwen4_qsa_state.zig").ssmFreeQsaState(&hm.entry);
        hm.qsa_marks.deinit();
        hm.cache.deinit();
    }

    var zeros_a = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&zeros_a, &[_]c_int{ 1, 5, 4 }, 3, .float32, s));
    var zeros_b = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&zeros_b, &[_]c_int{ 1, 5, 4 }, 3, .float32, s));
    try mlx.check(mlx.mlx_array_eval(zeros_a));
    try mlx.check(mlx.mlx_array_eval(zeros_b));

    var st_a: q4f.Qwen4MtpState = .{
        .cache = try KVCache.init(allocator, 1),
        .entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .aux_state = zeros_a, .qsa_ratio = 4, .qsa_hist_rows = 5, .initialized = true },
        .seq_offset = 5,
        .pos_base = 0,
    };
    defer {
        q4f.qwen4MtpRelease(&xfm, &st_a);
        st_a.deinit();
    }
    var st_b: q4f.Qwen4MtpState = .{
        .cache = try KVCache.init(allocator, 1),
        .entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .aux_state = zeros_b, .qsa_ratio = 4, .qsa_hist_rows = 5, .initialized = true },
        .seq_offset = 5,
        .pos_base = 0,
    };
    defer {
        q4f.qwen4MtpRelease(&xfm, &st_b);
        st_b.deinit();
    }

    // Slot B is currently active on the shared MTP module when Slot A takes its thought point.
    q4f.qwen4MtpActivate(&xfm, &st_b);
    try testing.expectEqual(@intFromPtr(&st_b), @intFromPtr(q4.mtp_owner.?));

    var cache_a = try KVCache.init(allocator, 0);
    defer cache_a.deinit();
    var off_a: usize = 5;
    var ssm_a = [_]@import("../trunk.zig").SSMCacheEntry{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true }};

    var gen_a: Generator = undefined;
    gen_a.xfm = &xfm;
    gen_a.ctx = .{ .cache = &cache_a, .moe_seq_offset = &off_a, .ssm_entries = &ssm_a, .capture_hidden = null, .vision_embeddings = null };
    gen_a.mtp_cache = MtpCacheRef.of("qwen4", .{ .t = &xfm, .st = &st_a, .allocator = allocator });
    gen_a.mtp_position_base = 0;
    gen_a.ssm_checkpoint_alloc = allocator;
    gen_a.ssm_checkpoints = .empty;
    defer {
        for (gen_a.ssm_checkpoints.items) |*cp| cp.deinit(allocator);
        gen_a.ssm_checkpoints.deinit(allocator);
    }
    gen_a.thought_point = .{ .closer = 1, .grid = 1, .min_tokens = 1, .base = 0, .state = .cut, .at = 5 };

    gen_a.thoughtPointTake();

    // Release both back off the module so each state struct holds its own marks cleanly.
    q4f.qwen4MtpRelease(&xfm, &st_a);
    q4f.qwen4MtpRelease(&xfm, &st_b);
    try testing.expectEqual(@as(usize, 1), st_a.qsa_marks.slice().len);
    try testing.expectEqual(@as(c_int, 5), st_a.qsa_marks.slice()[0].pos);
    try testing.expectEqual(@as(usize, 0), st_b.qsa_marks.slice().len);
}
