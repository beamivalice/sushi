//! The Sushi Cooler contract's late-kernel cells: after a load's served warm nothing compiles. Each runs alone, in a
//! process of its own (`alone_tests` in build.zig), since the pipeline cache is the process's. The runner and the
//! shared helpers are in `cooler_contract_test.zig`.

const std = @import("std");
const testing = std.testing;
const mlx = @import("mlx.zig");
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
    const Tokenizer = @import("text/tokenizer.zig").Tokenizer;
    var cooler: Load = undefined;
    try cooler.prepare(C, dir, true);
    const verify_cap: ?usize = if (@hasDecl(C, "specTokens")) mtp_policy.mtpVerifyDraftsMax(&cooler.config) else null;
    const warms = @import("cooler_warm.zig").runs_for_test;
    try cooler.loadServedWith(dir, verify_cap);
    defer _ = cooler.close();
    // A served warm that ran its requests ran one chunk at the width a prefill takes beside a decoding request.
    const beside = cooler.config.interleave_prefill_chunk;
    if (@import("cooler_warm.zig").runs_for_test != warms and beside != 0 and beside < cooler.config.static_prefill_chunk)
        try testing.expectEqual(beside, @import("cooler_warm.zig").beside_rows_for_test);
    if (!std.meta.eql(cooler.xfm.cache.config, @import("bills_policy.zig").kvCacheForLaunch(&cooler.config, null).config)) {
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
        for (1..long.len + 1) |len| {
            if (len > narrow_max + 1 and len < long.len) continue;
            const prompt = long[0..len];
            var got = try greedy(&cooler, prompt, if (len < long.len) 1 else 4);
            got.deinit(a);
            if (len != long.len) {
                if (first_late == null and mlx.engine.latePipelines() != late) first_late = "a short prompt length";
                continue;
            }
            if (@hasDecl(C, "specTokens") and C.headLoaded(cooler.xfm)) {
                const turn = arch_handle.turnFor(cooler.h, &cooler.config);
                defer turn.end();
                defer arch_sched.endRequest(&cooler.config);
                var spec = try C.specTokens(a, cooler.xfm, prompt, 4);
                spec.deinit(a);
            }
            if (@hasDecl(C, "specTokensWith") and C.headLoaded(cooler.xfm)) {
                const turn = arch_handle.turnFor(cooler.h, &cooler.config);
                defer turn.end();
                defer arch_sched.endRequest(&cooler.config);
                var sampled = try C.specTokensWith(a, cooler.xfm, prompt, 4, .{ .temperature = 0.7, .top_p = 0.9, .seed = 7 });
                sampled.deinit(a);
            }
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "a 40-token prompt";
        }
    }

    // 2. Widest chunk and past-budget sparse-indexer checks (when the arch has an indexer budget).
    const budget: usize = cooler.config.indexer_budget;
    if (budget > 0) {
        const depth_cap = mtp_policy.mtpDepthCapForSurface(0, true, .generic);
        const widest = @min(@max(depth_cap, mtp_policy.mtpLookupDraftCap(&cooler.config)), mtp_policy.mtpVerifyDraftsMax(&cooler.config));
        // A chunk of 4096 rows is what a short prompt's request takes; a cycle of 61 tokens is what prompt lookup drafts.
        const wide = try a.alloc(u32, 4097);
        defer a.free(wide);
        for (wide, 0..) |*t, i| t.* = ids[i % ids.len] +% @as(u32, @intCast(i / ids.len));
        const past = try a.alloc(u32, budget + 400);
        defer a.free(past);
        for (past, 0..) |*t, i| t.* = ids[i % 61 % ids.len] +% @as(u32, @intCast(i % 61));

        // 2a. Widest chunk (4096 + 1 tail): share one 4097-token prefill across everyPlan rounds, top-p/top-k spec,
        // and plain greedy decode instead of three redundant 4097-token cold prefills.
        if (comptime @hasDecl(C, "specTokensAt") and @hasDecl(C, "specOptions")) {
            const mtp_round = @import("mtp_round.zig");
            const policy = @import("mtp_policy.zig");
            var plans: [64]@import("spec_types.zig").MtpRoundPlan = undefined;
            const turn = arch_handle.turnFor(cooler.h, &cooler.config);
            defer turn.end();
            defer arch_sched.endRequest(&cooler.config);
            var tok = Tokenizer.initEmpty(a);
            defer tok.deinit();
            try cooler.xfm.resetCache();
            var gen = try prefill_job.initWithOptions(io, a, cooler.xfm, &tok, wide, 512, .{ .temperature = 0 }, &.{}, C.specOptions(cooler.xfm, 0));
            defer gen.deinit(a);
            {
                policy.warm_plans = policy.everyPlan(&plans, widest);
                defer policy.warm_plans = &.{};
                const rounds_before = policy.warm_plan_at;
                while (policy.warm_plan_at - rounds_before < policy.warm_plans.len) {
                    const r = (try mtp_round.nextMtp(&gen, a)) orelse break;
                    a.free(r.tokens);
                }
                try testing.expect(policy.warm_plan_at - rounds_before >= policy.warm_plans.len);
                if (first_late == null and mlx.engine.latePipelines() != late) first_late = "every round shape at the widest chunk";
            }
            setLiveSampling(&gen, .{ .temperature = 0, .top_p = 0.95, .top_k = 20 });
            try runMtpRounds(&gen, a, 2);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "speculative at the widest chunk with top-p and top-k";
            setLiveSampling(&gen, .{ .temperature = 0 });
            for (0..3) |_| {
                if ((try gen.next(a)) == null) break;
            }
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "the widest chunk";
        } else {
            var got = try greedy(&cooler, wide, 4);
            got.deinit(a);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "the widest chunk";
        }

        // 2b. Past-budget checks: share one `past` prefill across pinned widths 1..widest, greedy/sampled spec,
        // all three penalty configs, plain greedy decode, and narrow widths 1..narrow_max on the live cache.
        if (comptime @hasDecl(C, "specTokensAt") and @hasDecl(C, "specOptions")) {
            const depth_bounds = @import("mtp_depth_bounds.zig");
            const saved = depth_bounds.active;
            defer depth_bounds.active = saved;
            const turn = arch_handle.turnFor(cooler.h, &cooler.config);
            defer turn.end();
            defer arch_sched.endRequest(&cooler.config);
            var tok = Tokenizer.initEmpty(a);
            defer tok.deinit();
            try cooler.xfm.resetCache();
            {
                var gen = try prefill_job.initWithOptions(io, a, cooler.xfm, &tok, past, 512, .{ .temperature = 0 }, &.{}, C.specOptions(cooler.xfm, widest));
                defer gen.deinit(a);
                var width: u32 = 1;
                while (width <= widest) : (width += 1) {
                    depth_bounds.active = .{ .min = width, .max = width };
                    try runMtpRounds(&gen, a, 2);
                }
                depth_bounds.active = saved;
                if (first_late == null and mlx.engine.latePipelines() != late) first_late = "each pinned width past the budget";

                for ([_]SamplingParams{ .{ .temperature = 0 }, .{ .temperature = 0.7, .top_p = 0.9, .seed = 7 } }) |sp| {
                    setLiveSampling(&gen, sp);
                    try runMtpRounds(&gen, a, 2);
                    if (first_late == null and mlx.engine.latePipelines() != late) first_late = if (sp.temperature == 0) "speculative past the budget" else "sampled speculative past the budget";
                }

                for ([_]SamplingParams{
                    .{ .temperature = 0, .repeat_penalty = 1.3 },
                    .{ .temperature = 0, .presence_penalty = 1.0, .frequency_penalty = 0.7 },
                    .{ .temperature = 0.8, .top_k = 20, .seed = 3, .repeat_penalty = 1.3, .presence_penalty = 1.0, .frequency_penalty = 0.7 },
                }) |sp| {
                    setLiveSampling(&gen, sp);
                    try runMtpRounds(&gen, a, 2);
                    if (first_late == null and mlx.engine.latePipelines() != late) first_late = "speculative with penalties";
                }

                setLiveSampling(&gen, .{ .temperature = 0 });
                for (0..4) |_| {
                    if ((try gen.next(a)) == null) break;
                }
                if (first_late == null and mlx.engine.latePipelines() != late) first_late = "greedy past the budget";
            }
            try narrowAfterLive(cooler.xfm, past);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "every narrow width past the budget";
        } else {
            var got = try greedy(&cooler, past, 6);
            got.deinit(a);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "greedy past the budget";
            const turn = arch_handle.turnFor(cooler.h, &cooler.config);
            defer turn.end();
            defer arch_sched.endRequest(&cooler.config);
            try narrowAfterLive(cooler.xfm, past);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "every narrow width past the budget";
        }

        {
            var got = try serialWith(&cooler, past, 1, .{ .temperature = 0 }, .{ .pinned_prefill_chunk = 100 });
            got.deinit(a);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "a 100-row chunk past the budget";
        }

        if (@hasDecl(C, "specTokensAt")) {
            if (budget > 16) for ([_]SamplingParams{ .{ .temperature = 0 }, .{ .temperature = 0.7, .top_p = 0.9, .seed = 7 } }) |sp| {
                const turn = arch_handle.turnFor(cooler.h, &cooler.config);
                defer turn.end();
                defer arch_sched.endRequest(&cooler.config);
                var spec = try C.specTokensWith(a, cooler.xfm, past[0 .. budget - 8], 10, sp);
                spec.deinit(a);
                if (first_late == null and mlx.engine.latePipelines() != late) first_late = "speculative across the budget";
            };

            const MtpHeadRef = @import("generate.zig").MtpHeadRef;
            const drafter = MtpHeadRef.fromModel(cooler.xfm, true, null).?;
            for ([_]SamplingParams{ .{ .temperature = 0 }, .{ .temperature = 0.7, .top_p = 0.9, .seed = 7 } }) |sp| {
                const prompts = [_][]const u32{ past[0..40], past[0..101], past[0..77] };
                for ([_]usize{ 2, 3 }) |rows| {
                    const turn = arch_handle.turnFor(cooler.h, &cooler.config);
                    defer turn.end();
                    defer arch_sched.endRequest(&cooler.config);
                    try @import("cooler_warm.zig").joinedRounds(io, a, cooler.xfm, drafter, prompts[0..rows], sp, 4);
                    if (first_late == null and mlx.engine.latePipelines() != late) first_late = "joined speculative rows";
                }
            }

            if (cooler.config.image_token_id != 0 and cooler.config.image_token_id < cooler.config.vocab_size) {
                for ([_]?MtpHeadRef{ drafter, null }) |d| {
                    const turn = arch_handle.turnFor(cooler.h, &cooler.config);
                    defer turn.end();
                    defer arch_sched.endRequest(&cooler.config);
                    try @import("cooler_warm.zig").imageRequest(io, a, cooler.xfm, d, .{ .temperature = 0 }, 300, 64, 4);
                    if (first_late == null and mlx.engine.latePipelines() != late) first_late = "an image request";
                }
            }

            var sv: Served = undefined;
            try sv.init(&cooler, dir);
            defer sv.deinit();
            try sv.concurrent(&.{ wide[0..40], wide[0..101] }, 6, .{ .temperature = 0 }, true);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "two concurrent requests";
            const restored = @max(budget, 1300) + 300;
            try sv.concurrent(&.{wide[0..restored]}, 4, .{ .temperature = 0 }, true);
            try sv.concurrent(&.{wide[0 .. restored + 100]}, 6, .{ .temperature = 0 }, true);
            try testing.expect(sv.reused > 0);
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "a request restored past the budget";
            const reused_before = sv.reused;
            var from: u32 = 0;
            var again = try sv.request(wide[0 .. restored + 100], 4, &from);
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

    // 2b. Interleave chunk width (beside a decoding request): runs on every load where interleave_prefill_chunk < static_prefill_chunk.
    if (beside != 0 and beside < cooler.config.static_prefill_chunk) {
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

    // 2c. Follow-up prefill past 8192 tokens (past QSA_GATHER_MIN_KV_DEFAULT and sliding-window/indexer thresholds),
    // ending in an unaligned chunk (`805` rows when planned reach holds it, else `69`) so multi-span tails and
    // context-depth-keyed attention kernels are exercised after the served warm.
    {
        const chunk: usize = if (cooler.config.static_prefill_chunk != 0) cooler.config.static_prefill_chunk else 4096;
        const plan_reach: usize = @max(@as(usize, @import("bills_ledger.zig").planReach(&cooler.config)), 2 * chunk + 128);
        const follow_len: usize = if (plan_reach >= 8192 + 805 + 16)
            8192 + 805 + 1
        else if (plan_reach >= 8192 + 69 + 16)
            8192 + 69 + 1
        else if (plan_reach >= chunk + 805 + 16)
            chunk + 805 + 1
        else
            0;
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
            while (try job.step(chunk) == .more) {}
            var gen = try job.finish();
            defer gen.deinit(a);
            while (try gen.next(a)) |_| {}
            if (first_late == null and mlx.engine.latePipelines() != late) first_late = "a follow-up prefill past 8192 tokens";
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
        var first = try sv.request(&long, 4, &from);
        first.deinit(a);
        var again = try sv.request(&long, 4, &from);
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
        var got = try sv.requestWith(prompt, 4, .{ .temperature = 0, .top_p = 0.95, .top_k = 20 }, false, &from);
        got.deinit(a);
        if (first_late == null and mlx.engine.latePipelines() != late) first_late = "the release bench's first request";
    }

    errdefer std.debug.print("cooler contract: from {?s} on, requests compiled:\n{f}", .{ first_late, mlx.engine.late_names.snapshot() });
    try testing.expectEqual(late, mlx.engine.latePipelines());
}

/// A dense-KV (`--kv-quant off`) Cooler load followed by a follow-up prefill past `QSA_GATHER_MIN_KV_DEFAULT = 8192`:
/// with NAX gather off (non-NAX hardware or non-release `block_topk`), the gather path only engages past 8192 keys, so
/// served warm must pre-compile `gatherQsa256` before the seal.
fn checkLateDenseFollowUp(comptime C: type, dir: []const u8, ids: []const u32) !void {
    const a = testing.allocator;
    const qsa_gather = @import("qwen4/qwen4_qsa_gather.zig");
    const prev_nax = qsa_gather.qsa_nax_override;
    qsa_gather.qsa_nax_override = false;
    defer qsa_gather.qsa_nax_override = prev_nax;
    var cooler: Load = undefined;
    try cooler.prepare(C, dir, true);
    cooler.config.overrides.kv_quant = @import("kv_quant.zig").KVQuantConfig.dense;
    const verify_cap: ?usize = if (@hasDecl(C, "specTokens")) @import("mtp_policy.zig").mtpVerifyDraftsMax(&cooler.config) else null;
    try cooler.loadServedWith(dir, verify_cap);
    defer _ = cooler.close();

    const late = mlx.engine.latePipelines();
    mlx.engine.late_names.clear();
    const chunk: usize = if (cooler.config.static_prefill_chunk != 0) cooler.config.static_prefill_chunk else 4096;
    const follow_len: usize = 8192 + 69 + 1;
    const prompt = try a.alloc(u32, follow_len);
    defer a.free(prompt);
    const vocab = @max(cooler.config.vocab_size, 1);
    for (prompt, 0..) |*t, i| t.* = (ids[i % ids.len] +% @as(u32, @intCast((i / ids.len) % 61))) % vocab;
    const turn = arch_handle.turnFor(cooler.h, &cooler.config);
    defer turn.end();
    defer arch_sched.endRequest(&cooler.config);
    var tok = @import("text/tokenizer.zig").Tokenizer.initEmpty(a);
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
    try contract.servedOn("qwen4", &.{"QWEN4_STQ_TINY"}, checkLateDenseFollowUp);
    try contract.servedOn("qwen4", &.{ "QWEN4_STQ_TINY", "QWEN4_BF16_TINY" }, checkLateFixture);
}

test "cooler contract: after a Cooler load's served warm, lengths, widest chunk, restore and bench compile no kernel, on the Qwen cut" {
    try contract.servedOn("qwen4", &.{"QWEN4_TEST_MODEL"}, checkLateFixture);
}

test "cooler contract: after a Cooler load's served warm, lengths, restore and bench compile no kernel, on DeepSeek" {
    try contract.servedOn("dsv41", &.{ "DSV41_STQ_TINY", "DSV41_TINY" }, checkLateFixture);
}

test "cooler contract: after a Cooler load's served warm, lengths, restore and bench compile no kernel, on Hy4" {
    try contract.servedOn("hy4flash", &.{ "HY4_BF16_TINY", "HY4_STQ_TINY" }, checkLateFixture);
}

test "cooler contract: after a Cooler load's served warm, lengths, restore and bench compile no kernel, on Step5" {
    try contract.servedOn("step5", &.{"STEP5_BF16_TINY"}, checkLateFixture);
}

/// A box whose free memory is `base` plus what the decoder pools gave back: a prefill chunk that does not fit it
/// releases pools until it does (the lend `dsv41_borrow.beforeForward` makes).
const LendProbe = struct {
    var engine: ?*@import("expert_stream.zig").Engine = null;
    var base: u64 = 0;
    /// The most pools out on loan at one read.
    var most: usize = 0;

    fn headroom(_: *const @import("model.zig").ModelConfig) @import("bills_policy.zig").Headroom {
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
    if (@import("bills_ledger.zig").ledgerArch(&ld.config)) {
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
    const need = borrow.prefillNeed(&m.cfg, @import("cooler_side.zig").onEngine(&ld.config), 2048, 4096);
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
            const was_force_alias = dsv41_plan.force_alias_for_test;
            dsv41_plan.force_alias_for_test = true;
            defer dsv41_plan.force_alias_for_test = was_force_alias;
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();
            shared.root_hook = tmp.dir;
            defer shared.root_hook = null;
            defer shared.forget();
            mlx.engine.pipeline_registry.resetForTest();
            // The second load is a new process as far as its manifest goes: the pipelines the first made stay made in
            // this one, so what it shows is that the manifest's trust skips the served warm and the lend still compiles
            // nothing.
            for (0..2) |load| {
                if (load == 1) mlx.engine.pipeline_registry.resetForTest();
                const runs = cooler_warm.runs_for_test;
                var ld: Load = undefined;
                try ld.open(C, dir, true);
                defer _ = ld.close();
                try testing.expectEqual(@as(u32, if (load == 0) 1 else 0), cooler_warm.runs_for_test - runs);
                const r = (try lendingPrefill(&ld, dir, ids)) orelse return error.SkipZigTest;
                errdefer std.debug.print("cooler contract: load {d}: a prefill that lent {d} pools compiled:\n{f}", .{ load, r.released, mlx.engine.late_names.snapshot() });
                try testing.expect(r.released > 0);
                try testing.expectEqual(@as(u64, 0), r.late);
            }
        }
    }.run);
}
