//! The Sushi Cooler contract's late-kernel cells: after a load's served warm nothing compiles. Each runs alone, in a
//! process of its own (`alone_tests` in build.zig), since the pipeline cache is the process's. The runner and the
//! shared helpers are in `cooler_contract_test.zig`.

const std = @import("std");
const testing = std.testing;
const mlx = @import("tensor.zig");
const arch_handle = @import("arch/handle.zig");
const arch_sched = @import("arch/sched.zig");
const SamplingParams = @import("sampler.zig").SamplingParams;
const io = std.Io.Threaded.global_single_threaded.io();
const contract = @import("cooler_contract_test.zig");
const Load = contract.Load;
const Served = contract.Served;
const greedy = contract.greedy;
const serialWith = contract.serialWith;

/// Opens `dir` on `C` with the full verify cap warmed once (no double-warm), then verifies that:
/// 1. greedy lengths `1..narrow_max+1` (`n = 1`) and `40` (`n = 4`, plus speculative & sampled at 40),
/// 2. when `indexer_budget > 0`, the widest chunk, past-budget, penalties, joined rows, image, and restore-past-budget checks,
/// 3. live-state restore behind a reply, and
/// 4. the release bench's first request (`n = 4`)
/// compile no kernel after the load's served warm.
const narrow_max = @import("sampler_draw.zig").max_rows * 2 + 1;

fn runMtpRounds(gen: *@import("generate.zig").Generator, a: std.mem.Allocator, rounds: usize) !void {
    const mtp_round = @import("mtp_round.zig");
    for (0..rounds) |_| {
        const r = (try mtp_round.nextMtp(gen, a)) orelse break;
        a.free(r.tokens);
    }
}

fn setLiveSampling(gen: *@import("generate.zig").Generator, sp: SamplingParams) void {
    var live = sp;
    live.draw_root = gen.sampling.draw_root;
    live.draw = gen.sampling.draw;
    gen.sampling = live;
}

/// Appends a single `width`-row prefill chunk directly onto `xfm`'s live cache.
fn forwardLiveWidth(xfm: *@import("trunk.zig").Trunk, ids: []const u32, width: usize, skip_lm_head: bool) !void {
    const generate = @import("generate.zig");
    var ctx = xfm.defaultCtx();
    ctx.skip_lm_head = skip_lm_head;
    const row = try testing.allocator.alloc(i32, width);
    defer testing.allocator.free(row);
    for (row, 0..) |*t, i| t.* = @intCast(ids[i % ids.len]);
    const shape = [2]c_int{ 1, @intCast(width) };
    const in = try generate.idsArray(xfm, row.ptr, &shape);
    defer _ = mlx.mlx_array_free(in);
    const logits = try xfm.forwardWith(&ctx, in);
    defer _ = mlx.mlx_array_free(logits);
    if (logits.ctx != null) try mlx.check(mlx.mlx_array_eval(logits));
}

/// Appends every narrow chunk width `1..narrow_max` directly onto `xfm`'s live cache (already past `indexer_budget`),
/// avoiding a duplicate cold prefill of `budget + 61` tokens.
fn narrowAfterLive(xfm: *@import("trunk.zig").Trunk, ids: []const u32) !void {
    const generate = @import("generate.zig");
    var ctx = xfm.defaultCtx();
    var row: [narrow_max]i32 = undefined;
    for (&row, 0..) |*t, i| t.* = @intCast(ids[i % ids.len]);
    for (1..narrow_max + 1) |n| {
        const shape = [2]c_int{ 1, @intCast(n) };
        const in = try generate.idsArray(xfm, &row, &shape);
        defer _ = mlx.mlx_array_free(in);
        const logits = try xfm.forwardWith(&ctx, in);
        defer _ = mlx.mlx_array_free(logits);
        try mlx.check(mlx.mlx_array_eval(logits));
    }
}

fn checkLateFixture(comptime C: type, dir: []const u8, ids: []const u32) !void {
    const a = testing.allocator;
    const mtp_policy = @import("mtp_policy.zig");
    const prefill_job = @import("prefill_job.zig");
    const Tokenizer = @import("text_chat.zig").tokenizer.Tokenizer;
    var cooler: Load = undefined;
    try cooler.prepare(C, dir, true);
    // This contract test exercises concurrent joined rounds and image splicing after `warmServed`;
    // opt into both paths explicitly since `warmServed` skips them on single-stream text-only loads.
    // Opt into `vision_dynamic` when the fixture has a vision config: `Load.load` overwrites
    // `keeps_tower = self.vision and has_vision` (`false` when trunk-only), whereas `vision_dynamic`
    // keeps `visionEnabled() == true` across `planRecord`, `regionAt`, and `warmServed` without
    // loading resident tower weights into `Load.weights`.
    cooler.config.max_concurrent = @max(cooler.config.max_concurrent, 4);
    if (cooler.config.has_vision and cooler.config.image_token_id != 0) cooler.config.vision_dynamic = true;
    const verify_cap: ?usize = if (@hasDecl(C, "specTokens")) mtp_policy.mtpVerifyDraftsMax(&cooler.config) else null;
    const warms = @import("cooler_warm.zig").runsForTestPtr().*;
    try cooler.loadServedWith(dir, verify_cap);
    defer cooler.close();
    if (cooler.config.has_vision and cooler.config.image_token_id != 0)
        try testing.expect(cooler.xfm.config.visionEnabled());
    // A served warm that ran its requests ran one chunk at the width a prefill takes beside a decoding request.
    const beside = cooler.config.interleave_prefill_chunk;
    if (@import("cooler_warm.zig").runsForTestPtr().* != warms and beside != 0 and beside < cooler.config.static_prefill_chunk)
        try testing.expectEqual(beside, @import("cooler_warm.zig").besideRowsForTestPtr().*);
    if (!std.meta.eql(cooler.xfm.cache.config, @import("billing/policy.zig").kvCacheForLaunch(&cooler.config, null).config)) {
        const turn = arch_handle.turnFor(cooler.h, &cooler.config);
        defer turn.end();
        const cap: ?u32 = if (verify_cap) |v| @intCast(v) else null;
        try @import("model_load/warmup.zig").warmLoad(io, a, &cooler.config, cooler.xfm, cap, null, cooler.xfm.cache.config);
    }

    const late = mlx.engine.latePipelines();
    mlx.engine.late_names.clear();
    var first_late: ?[]const u8 = null;

    // 1. Prompt lengths 1..narrow_max+1 (every narrow/row32 prefill width 0..33) plus 40 (greedy, speculative, sampled).
    {
        var long: [40]u32 = undefined;
        for (&long, 0..) |*t, i| t.* = ids[i % ids.len];
        for (1..narrow_max + 2) |len| {
            var short = try serialWith(&cooler, long[0..len], 1, .{ .temperature = 0 }, .{ .skip_lazy_preforward = true });
            short.deinit(a);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "a short prompt length";
        }

        var got = try greedy(&cooler, &long, 4);
        got.deinit(a);
        if (@hasDecl(C, "specTokens") and C.headLoaded(cooler.xfm)) {
            const turn = arch_handle.turnFor(cooler.h, &cooler.config);
            defer turn.end();
            defer arch_sched.endRequest(&cooler.config);
            var spec = try C.specTokens(a, cooler.xfm, &long, 4);
            spec.deinit(a);
        }
        if (@hasDecl(C, "specTokensWith") and C.headLoaded(cooler.xfm)) {
            const turn = arch_handle.turnFor(cooler.h, &cooler.config);
            defer turn.end();
            defer arch_sched.endRequest(&cooler.config);
            var sampled = try C.specTokensWith(a, cooler.xfm, &long, 4, .{ .temperature = 0.7, .top_p = 0.9, .seed = 7 });
            sampled.deinit(a);
        }
        if (first_late == null and mlx.engine.latePipelines() != late) first_late = "a 40-token prompt";
    }

    const chunk: usize = if (cooler.config.static_prefill_chunk != 0) cooler.config.static_prefill_chunk else 4096;
    const plan_reach: usize = @max(@as(usize, @import("billing/ledger_plan.zig").planReach(&cooler.config)), 2 * chunk + 128);
    const follow_tail: usize = if (plan_reach >= 8192 + 805 + 16)
        805
    else if (plan_reach >= 8192 + 69 + 16)
        69
    else
        0;
    const follow_len: usize = if (follow_tail > 0)
        8192 + follow_tail + 1
    else if (plan_reach >= chunk + 805 + 16)
        chunk + 805 + 1
    else
        0;
    const run_beside = beside != 0 and beside < cooler.config.static_prefill_chunk;
    var follow_done = false;

    // 2. Widest chunk and past-budget sparse-indexer checks (when the arch has an indexer budget).
    const budget: usize = cooler.config.indexer_budget;
    if (budget > 0) {
        const depth_cap = mtp_policy.mtpDepthCapForSurface(0, true, .generic);
        const widest = @min(@max(depth_cap, mtp_policy.mtpLookupDraftCap(&cooler.config)), mtp_policy.mtpVerifyDraftsMax(&cooler.config));
        // A 4097-token prompt (4096-row widest chunk + 1 tail, already past `budget` on both tinies and cut) with a
        // 61-token cycle so prompt lookup drafts on the same live cache.
        const wide = try a.alloc(u32, 4097);
        defer a.free(wide);
        const vocab = @max(cooler.config.vocab_size, 1);
        for (wide, 0..) |*t, i| t.* = (ids[i % 61 % ids.len] +% @as(u32, @intCast(i % 61))) % vocab;
        const fuse_follow = follow_tail > 0 and wide.len > budget;
        const wide_max_tokens: u32 = @intCast(@max(@as(usize, 512), if (fuse_follow) follow_len - wide.len + 128 else 512));

        // 2a + 2b + 2c fused onto ONE live cache progression: widest chunk (4096 + 1 tail, already past `budget`),
        // everyPlan, top-p/top-k, pinned widths 1..widest, greedy/sampled spec, all 3 penalties, plain greedy,
        // narrow widths 1..narrow_max, 100-row chunk past budget, and (when `follow_tail > 0`) interleave + past-8192
        // unaligned follow-up without resetting and re-prefilling 4097 + 2448 + 8998 tokens separately.
        if (comptime @hasDecl(C, "specTokensAt") and @hasDecl(C, "specOptions")) {
            const mtp_round = @import("mtp_round.zig");
            const policy = @import("mtp_policy.zig");
            const depth_bounds = @import("mtp_depth_bounds.zig");
            const saved = depth_bounds.shared().active;
            defer depth_bounds.shared().active = saved;
            var plans: [64]@import("spec_types.zig").MtpRoundPlan = undefined;
            const turn = arch_handle.turnFor(cooler.h, &cooler.config);
            defer turn.end();
            defer arch_sched.endRequest(&cooler.config);
            var tok = Tokenizer.initEmpty(a);
            defer tok.deinit();
            try cooler.xfm.resetCache();
            {
                var gen = try prefill_job.initWithOptions(io, a, cooler.xfm, &tok, wide, wide_max_tokens, .{ .temperature = 0 }, &.{}, C.specOptions(cooler.xfm, widest));
                defer gen.deinit(a);
                {
                    policy.shared().warm_plans = policy.everyPlan(&plans, widest);
                    defer policy.shared().warm_plans = &.{};
                    const rounds_before = policy.shared().warm_plan_at;
                    while (policy.shared().warm_plan_at - rounds_before < policy.shared().warm_plans.len) {
                        const r = (try mtp_round.nextMtp(&gen, a)) orelse break;
                        a.free(r.tokens);
                    }
                    try testing.expect(policy.shared().warm_plan_at - rounds_before >= policy.shared().warm_plans.len);
                    if (first_late == null and mlx.engine.latePipelines() != late) first_late = "every round shape at the widest chunk";
                }
                setLiveSampling(&gen, .{ .temperature = 0, .top_p = 0.95, .top_k = 20 });
                try runMtpRounds(&gen, a, 1);
                if (first_late == null and mlx.engine.latePipelines() != late) first_late = "speculative at the widest chunk with top-p and top-k";

                var width: u32 = 1;
                while (width <= widest) : (width += 1) {
                    depth_bounds.shared().active = .{ .min = width, .max = width };
                    try runMtpRounds(&gen, a, 1);
                }
                depth_bounds.shared().active = saved;
                if (first_late == null and mlx.engine.latePipelines() != late) first_late = "each pinned width past the budget";

                for ([_]SamplingParams{ .{ .temperature = 0 }, .{ .temperature = 0.7, .top_p = 0.9, .seed = 7 } }) |sp| {
                    setLiveSampling(&gen, sp);
                    try runMtpRounds(&gen, a, 1);
                    if (first_late == null and mlx.engine.latePipelines() != late) first_late = if (sp.temperature == 0) "speculative past the budget" else "sampled speculative past the budget";
                }

                for ([_]SamplingParams{
                    .{ .temperature = 0, .repeat_penalty = 1.3 },
                    .{ .temperature = 0, .presence_penalty = 1.0, .frequency_penalty = 0.7 },
                    .{ .temperature = 0.8, .top_k = 20, .seed = 3, .repeat_penalty = 1.3, .presence_penalty = 1.0, .frequency_penalty = 0.7 },
                }) |sp| {
                    setLiveSampling(&gen, sp);
                    try runMtpRounds(&gen, a, 1);
                    if (first_late == null and mlx.engine.latePipelines() != late) first_late = "speculative with penalties";
                }

                setLiveSampling(&gen, .{ .temperature = 0 });
                for (0..2) |_| {
                    if ((try gen.next(a)) == null) break;
                }
                if (first_late == null and mlx.engine.latePipelines() != late) first_late = "the widest chunk";
            }
            try narrowAfterLive(cooler.xfm, wide);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "every narrow width past the budget";
            try forwardLiveWidth(cooler.xfm, wide, 100, true);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "a 100-row chunk past the budget";
            if (fuse_follow) {
                var pos: usize = 0;
                for (cooler.xfm.cache.entries) |entry| if (entry.initialized) {
                    pos = @max(pos, entry.base + entry.offset);
                };
                if (run_beside and pos + beside <= 8192) {
                    try forwardLiveWidth(cooler.xfm, wide, beside, true);
                    pos += beside;
                    if (first_late == null and mlx.engine.latePipelines() != late) first_late = "the interleave chunk";
                }
                while (pos < 8192) {
                    const step = @min(chunk, 8192 - pos);
                    try forwardLiveWidth(cooler.xfm, wide, step, true);
                    pos += step;
                }
                try forwardLiveWidth(cooler.xfm, wide, follow_tail, true);
                try forwardLiveWidth(cooler.xfm, wide, 1, false);
                try forwardLiveWidth(cooler.xfm, wide, 1, false);
                if (first_late == null and mlx.engine.latePipelines() != late) first_late = "a follow-up prefill past 8192 tokens";
                follow_done = true;
            }
        } else {
            var got = try greedy(&cooler, wide, 4);
            got.deinit(a);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "the widest chunk";
            const turn = arch_handle.turnFor(cooler.h, &cooler.config);
            defer turn.end();
            defer arch_sched.endRequest(&cooler.config);
            try narrowAfterLive(cooler.xfm, wide);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "every narrow width past the budget";
            try forwardLiveWidth(cooler.xfm, wide, 100, true);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "a 100-row chunk past the budget";
        }

        {
            var got = try serialWith(&cooler, wide[0..101], 1, .{ .temperature = 0 }, .{ .pinned_prefill_chunk = 100 });
            got.deinit(a);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "a 100-row chunk";
        }
        if (follow_done and run_beside) {
            var got = try serialWith(&cooler, wide[0 .. beside + 1], 1, .{ .temperature = 0 }, .{ .pinned_prefill_chunk = beside });
            got.deinit(a);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "the interleave chunk";
        }

        if (@hasDecl(C, "specTokensAt")) {
            if (budget > 16) for ([_]SamplingParams{ .{ .temperature = 0 }, .{ .temperature = 0.7, .top_p = 0.9, .seed = 7 } }) |sp| {
                const turn = arch_handle.turnFor(cooler.h, &cooler.config);
                defer turn.end();
                defer arch_sched.endRequest(&cooler.config);
                var spec = try C.specTokensWith(a, cooler.xfm, wide[0 .. budget - 8], 10, sp);
                spec.deinit(a);
                if (first_late == null and mlx.engine.latePipelines() != late) first_late = "speculative across the budget";
            };

            const MtpHeadRef = @import("generate.zig").MtpHeadRef;
            const drafter = MtpHeadRef.fromModel(cooler.xfm, true, null).?;
            for ([_]SamplingParams{ .{ .temperature = 0 }, .{ .temperature = 0.7, .top_p = 0.9, .seed = 7 } }) |sp| {
                const prompts = [_][]const u32{ wide[0..8], wide[0..15], wide[0..11] };
                for ([_]usize{ 2, 3 }) |rows| {
                    const turn = arch_handle.turnFor(cooler.h, &cooler.config);
                    defer turn.end();
                    defer arch_sched.endRequest(&cooler.config);
                    try @import("cooler_warm.zig").joinedRounds(io, a, cooler.xfm, drafter, prompts[0..rows], sp, 2);
                    if (first_late == null and mlx.engine.latePipelines() != late) first_late = "joined speculative rows";
                }
            }

            if (cooler.config.image_token_id != 0 and cooler.config.image_token_id < cooler.config.vocab_size) {
                for ([_]?MtpHeadRef{ drafter, null }) |d| {
                    const turn = arch_handle.turnFor(cooler.h, &cooler.config);
                    defer turn.end();
                    defer arch_sched.endRequest(&cooler.config);
                    try @import("cooler_warm.zig").imageRequest(io, a, cooler.xfm, d, .{ .temperature = 0 }, 100, 16, 2);
                    if (first_late == null and mlx.engine.latePipelines() != late) first_late = "an image request";
                }
            }

            var sv: Served = undefined;
            try sv.init(&cooler, dir);
            defer sv.deinit();
            try sv.concurrent(&.{ wide[0..20], wide[0..41] }, 4, .{ .temperature = 0 }, true);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "two concurrent requests";
            const restored = @max(budget, 544) + 64;
            try sv.concurrent(&.{wide[0..restored]}, 2, .{ .temperature = 0 }, true);
            try sv.concurrent(&.{wide[0 .. restored + 64]}, 2, .{ .temperature = 0 }, true);
            try testing.expect(sv.reused > 0);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "a request restored past the budget";
            const reused_before = sv.reused;
            var from: u32 = 0;
            var again = try sv.request(wide[0 .. restored + 64], 2, &from);
            again.deinit(a);
            try testing.expect(sv.reused > reused_before);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "a request restored behind its reply";
        }

        if (cooler.config.image_token_id != 0) {
            const turn = @import("test_support.zig").openTurn(cooler.h, &cooler.config);
            defer turn.end();
            const s = cooler.xfm.s;
            const rows: c_int = 300;
            const hidden: c_int = @intCast(cooler.config.hidden_size);
            var tids: [300]i32 = undefined;
            for (&tids, 0..) |*t, i| t.* = if (i >= 40 and i < 104) @intCast(cooler.config.image_token_id) else @intCast(ids[i % ids.len]);
            const scope = mlx.engine.enter(s);
            defer scope.end();
            const tid = try mlx.newData(&tids, &[_]c_int{ 1, rows }, .int32);
            defer _ = mlx.mlx_array_free(tid);
            var ve = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ve);
            try mlx.check(mlx.mlx_zeros(&ve, &[_]c_int{ 1, 64, hidden }, 3, .bfloat16, s));
            var h = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&h, &[_]c_int{ 1, rows, hidden }, 3, .bfloat16, s));
            const spliced = try @import("trunk.zig").Trunk.spliceVisionRows(h, tid, ve, cooler.config.image_token_id, cooler.config.video_token_id, 0, s);
            defer _ = mlx.mlx_array_free(spliced);
            try mlx.check(mlx.mlx_array_eval(spliced));
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "an image's rows spliced into the prompt";
        }
    }

    // 2b & 2c (standalone for arches without an indexer budget or when not fused above).
    if (!follow_done) {
        if (follow_len > 0) {
            const prompt = try a.alloc(u32, follow_len);
            defer a.free(prompt);
            const vocab = @max(cooler.config.vocab_size, 1);
            for (prompt, 0..) |*t, i| t.* = (ids[i % ids.len] +% @as(u32, @intCast((i / ids.len) % 61))) % vocab;
            const turn = arch_handle.turnFor(cooler.h, &cooler.config);
            defer turn.end();
            defer arch_sched.endRequest(&cooler.config);
            var tok = Tokenizer.initEmpty(a);
            defer tok.deinit();
            try cooler.xfm.resetCache();
            var job = try prefill_job.PrefillJob.init(io, a, cooler.xfm, &tok, prompt, 2, .{ .temperature = 0 }, &.{}, .{ .pinned_prefill_chunk = chunk });
            defer job.deinit();
            if (run_beside) {
                var beside_steps: usize = 0;
                while (beside_steps < 2 and try job.step(beside) == .more) : (beside_steps += 1) {}
                if (first_late == null and mlx.engine.latePipelines() != late) first_late = "the interleave chunk";
            }
            while (try job.step(chunk) == .more) {}
            var gen = try job.finish();
            defer gen.deinit(a);
            while (try gen.next(a)) |_| {}
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "a follow-up prefill past 8192 tokens";
        } else if (run_beside) {
            const len: usize = if (budget > 0) @max(budget + 400, beside + 1) else beside + 1;
            const prompt = try a.alloc(u32, len);
            defer a.free(prompt);
            for (prompt, 0..) |*t, i| t.* = if (budget > 0)
                ids[i % 61 % ids.len] +% @as(u32, @intCast(i % 61))
            else
                ids[i % ids.len];
            const turn = arch_handle.turnFor(cooler.h, &cooler.config);
            defer turn.end();
            defer arch_sched.endRequest(&cooler.config);
            var tok = Tokenizer.initEmpty(a);
            defer tok.deinit();
            try cooler.xfm.resetCache();
            var job = try prefill_job.PrefillJob.init(io, a, cooler.xfm, &tok, prompt, 2, .{ .temperature = 0 }, &.{}, .{ .pinned_prefill_chunk = cooler.config.static_prefill_chunk });
            defer job.deinit();
            while (try job.step(beside) == .more) {}
            var gen = try job.finish();
            defer gen.deinit(a);
            while (try gen.next(a)) |_| {}
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "the interleave chunk";
        }
    }

    // 3. Served request that restores live state behind its reply (already covered on `sv` above when `budget > 0` with spec).
    if (!(budget > 0 and @hasDecl(C, "specTokensAt"))) {
        var long: [1300]u32 = undefined;
        for (&long, 0..) |*t, i| t.* = ids[i % ids.len];
        var sv: Served = undefined;
        try sv.init(&cooler, dir);
        defer sv.deinit();
        var from: u32 = 0;
        var first = try sv.request(&long, 2, &from);
        first.deinit(a);
        var again = try sv.request(&long, 2, &from);
        again.deinit(a);
        try testing.expect(sv.reused > 0);
        if (first_late == null and mlx.engine.latePipelines() != late) first_late = "a request restored behind its reply";
    }

    // 4. Release bench's first request through the scheduler (fresh Served so no prefix cache hit).
    {
        const prompt = try a.alloc(u32, 4096);
        defer a.free(prompt);
        for (prompt, 0..) |*t, i| t.* = ids[i % ids.len];
        var sv: Served = undefined;
        try sv.init(&cooler, dir);
        defer sv.deinit();
        var from: u32 = 0;
        var got = try sv.requestWith(prompt, 2, .{ .temperature = 0, .top_p = 0.95, .top_k = 20 }, false, &from);
        got.deinit(a);
        if (first_late == null and mlx.engine.latePipelines() != late) first_late = "the release bench's first request";
    }

    errdefer std.debug.print("cooler contract: from {?s} on, requests compiled:\n{f}", .{ first_late, mlx.engine.late_names.snapshot() });
    try testing.expectEqual(late, mlx.engine.latePipelines());
}

/// A dense-KV (`--kv-quant off`) Cooler load followed by a follow-up prefill past `QSA_GATHER_MIN_KV_DEFAULT = 8192`:
/// with NAX gather off (non-NAX hardware or non-release geometry), the gather path only engages past 8192 keys, so
/// served warm must pre-compile `gatherQsa256` before the seal.
fn checkLateDenseFollowUp(comptime C: type, dir: []const u8, ids: []const u32) !void {
    const a = testing.allocator;
    const qsa_gather = @import("qwen4/qwen4_qsa_gather.zig");
    const settings = @import("settings_resolve.zig");
    const prev_nax = qsa_gather.qsa_nax_override;
    qsa_gather.qsa_nax_override = false;
    defer qsa_gather.qsa_nax_override = prev_nax;
    // Pin chunk to 512 and disable unused MTP drafter: `checkLateDenseFollowUp` tests the plain non-NAX dense-KV
    // `gatherQsa256` follow-up past 8192 keys, so `warmServed` still runs its full dense trunk + `warmPackedGather`
    // warm and seals without paying for duplicate MTP/4096 warmups already proven by `checkLateFixture`.
    const was_launch = settings.shared().launch;
    settings.shared().launch = .{ .prefill_chunk_max = 512, .prefill_chunk_min = 512 };
    defer settings.shared().launch = was_launch;
    var cooler: Load = undefined;
    try cooler.prepare(C, dir, true);
    cooler.config.overrides.kv_quant = @import("kv_quant.zig").KVQuantConfig.dense;
    cooler.config.overrides.mtp = false;
    try cooler.loadServedWith(dir, null);
    defer cooler.close();

    const late = mlx.engine.latePipelines();
    mlx.engine.late_names.clear();
    const chunk: usize = if (cooler.config.static_prefill_chunk != 0) cooler.config.static_prefill_chunk else 512;
    const follow_len: usize = 8192 + 69 + 1;
    const prompt = try a.alloc(u32, follow_len);
    defer a.free(prompt);
    const vocab = @max(cooler.config.vocab_size, 1);
    for (prompt, 0..) |*t, i| t.* = (ids[i % ids.len] +% @as(u32, @intCast((i / ids.len) % 61))) % vocab;
    const turn = arch_handle.turnFor(cooler.h, &cooler.config);
    defer turn.end();
    defer arch_sched.endRequest(&cooler.config);
    var tok = @import("text_chat.zig").tokenizer.Tokenizer.initEmpty(a);
    defer tok.deinit();
    try cooler.xfm.resetCache();
    var job = try @import("prefill_job.zig").PrefillJob.init(io, a, cooler.xfm, &tok, prompt, 2, .{ .temperature = 0 }, &.{}, .{ .pinned_prefill_chunk = chunk });
    defer job.deinit();
    while (try job.step(chunk) == .more) {}
    var gen = try job.finish();
    defer gen.deinit(a);
    while (try gen.next(a)) |_| {}
    errdefer std.debug.print("cooler contract (kv_quant=off): follow-up prefill past 8192 tokens compiled:\n{f}", .{mlx.engine.late_names.snapshot()});
    try testing.expectEqual(late, mlx.engine.latePipelines());
}

test "cooler contract: after a Cooler load's served warm, lengths, widest chunk, restore and bench compile no kernel, on the Qwen tinies" {
    try contract.servedOn("qwen4", &.{ "QWEN4_STQ_TINY", "QWEN4_BF16_TINY" }, checkLateFixture);
    try contract.servedOn("qwen4", &.{"QWEN4_STQ_TINY"}, checkLateDenseFollowUp);
}

test "cooler contract: after a Cooler load's served warm, lengths, widest chunk, restore and bench compile no kernel, on the Qwen cut" {
    try contract.servedOn("qwen4", &.{"QWEN4_TEST_MODEL"}, checkLateFixture);
}

test "cooler contract: after a Cooler load's served warm, lengths, restore and bench compile no kernel, on DeepSeek" {
    try contract.servedOn("dsv41", &.{ "DSV41_STQ_TINY", "DSV41_TINY" }, checkLateFixture);
}

test "cooler contract: after a Cooler load's served warm, lengths, restore and bench compile no kernel, on Mistral 5" {
    try contract.servedOn("mistral5", &.{"MISTRAL5_TINY"}, checkLateFixture);
}

/// A box whose free memory is `base` plus what the decoder pools gave back: a prefill chunk that does not fit it
/// releases pools until it does (the lend `dsv41_borrow.beforeForward` makes).
const LendProbe = struct {
    var engine: ?*@import("expert_stream_types.zig").Engine = null;
    var base: u64 = 0;
    /// The most pools out on loan at one read.
    var most: usize = 0;

    fn headroom(_: *const @import("model.zig").ModelConfig) @import("billing/policy.zig").Headroom {
        const e = engine.?;
        var lent: u64 = 0;
        var out: usize = 0;
        for (e.borrow_from..e.layers.len) |li| {
            lent += e.lentBytes(@intCast(li));
            out += @intFromBool(e.isBorrowed(@intCast(li)));
        }
        most = @max(most, out);
        return .{ .live = base + lent };
    }
};

/// A prompt whose chunks after the first need more than the free memory holds, so its decoder pools are lent, through
/// the scheduler; the pools released and the kernels compiled late. Null where the load lends nothing.
fn lendingPrefill(ld: *Load, dir: []const u8, ids: []const u32) !?struct { released: usize, late: u64 } {
    const borrow = @import("dsv41/dsv41_borrow.zig");
    const xfm = arch_handle.trunk(ld.h);
    const engine = xfm.expert_stream orelse return null;
    if (engine.borrow_from >= engine.layers.len) return null;
    if (@import("billing/ledger_plan.zig").ledgerArch(&ld.config)) {
        var aliased: usize = 0;
        for (engine.borrow_from..engine.layers.len) |li| aliased += @intFromBool(engine.layers[li].aliased);
        // Static-bill loads alias the decoder pools on every wide chunk (from chunk 1) and plan tiny fixtures to
        // 2 * chunk + 128 (4224) tokens; two chunks plus the held-back span (4129 + 4 reply tokens) stays within reach.
        const prompt = try testing.allocator.alloc(u32, 2 * 2048 + @import("prefill_plan.zig").SSM_SNAPSHOT_BACKOFF + 1);
        defer testing.allocator.free(prompt);
        for (prompt, 0..) |*t, i| t.* = ids[(i * 7 + i / ids.len) % ids.len];
        var sv: Served = undefined;
        try sv.init(ld, dir);
        defer sv.deinit();
        const late = mlx.engine.latePipelines();
        mlx.engine.late_names.clear();
        var from: u32 = 0;
        var got = try sv.requestWith(prompt, 4, .{ .temperature = 0 }, false, &from);
        got.deinit(testing.allocator);
        return .{ .released = aliased, .late = mlx.engine.latePipelines() - late };
    }
    const m = @import("dsv41/dsv41_state.zig").modelOf(xfm).?;
    ld.config.pinned_prefill_chunk = 2048;
    const need = borrow.prefillNeed(&m.cfg, 2048, 4096);
    LendProbe.engine = engine;
    defer LendProbe.engine = null;
    LendProbe.most = 0;
    LendProbe.base = need - engine.poolBytes(@intCast(engine.layers.len - 1)) / 2;
    borrow.headroom_fn = &LendProbe.headroom;
    defer borrow.headroom_fn = null;
    // Three chunks and the held-back span: the first fits, the second and third release pools.
    const prompt = try testing.allocator.alloc(u32, 3 * 2048 + @import("prefill_plan.zig").SSM_SNAPSHOT_BACKOFF + 1);
    defer testing.allocator.free(prompt);
    for (prompt, 0..) |*t, i| t.* = ids[(i * 7 + i / ids.len) % ids.len];
    var sv: Served = undefined;
    try sv.init(ld, dir);
    defer sv.deinit();
    const late = mlx.engine.latePipelines();
    mlx.engine.late_names.clear();
    var from: u32 = 0;
    var got = try sv.requestWith(prompt, 4, .{ .temperature = 0 }, false, &from);
    got.deinit(testing.allocator);
    return .{ .released = LendProbe.most, .late = mlx.engine.latePipelines() - late };
}

test "cooler contract: after a Cooler load's warm, and after one whose served warm its manifest skipped, a prefill that lends decoder pools compiles no kernel" {
    try contract.servedOn("dsv41", &.{"DSV41_STQ_TINY"}, struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const shared = @import("arch/cooler_pipelines.zig");
            const cooler_warm = @import("cooler_warm.zig");
            const dsv41_plan = @import("dsv41/dsv41_plan.zig");
            const was_force_alias = dsv41_plan.forceAliasForTestPtr().*;
            dsv41_plan.forceAliasForTestPtr().* = true;
            defer dsv41_plan.forceAliasForTestPtr().* = was_force_alias;
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();
            shared.shared().root_hook = tmp.dir;
            defer shared.shared().root_hook = null;
            defer shared.forget();
            mlx.engine.pipeline_registry.resetForTest();
            // The second load is a new process as far as its manifest goes: the pipelines the first made stay made in
            // this one, so what it shows is that the manifest's trust skips the served warm and the lend still compiles
            // nothing.
            for (0..2) |load| {
                if (load == 1) mlx.engine.pipeline_registry.resetForTest();
                const runs = cooler_warm.runsForTestPtr().*;
                var ld: Load = undefined;
                try ld.open(C, dir, true);
                defer ld.close();
                try testing.expectEqual(@as(u32, if (load == 0) 1 else 0), cooler_warm.runsForTestPtr().* - runs);
                const r = (try lendingPrefill(&ld, dir, ids)) orelse return error.SkipZigTest;
                errdefer std.debug.print("cooler contract: load {d}: a prefill that lent {d} pools compiled:\n{f}", .{ load, r.released, mlx.engine.late_names.snapshot() });
                try testing.expect(r.released > 0);
                try testing.expectEqual(@as(u64, 0), r.late);
            }
        }
    }.run);
}
