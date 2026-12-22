//! Scheduler- and `arch/sched`-coupled unit tests for `mistral5_sched.zig`.
//! Kept separate from `mistral5_sched.zig` so `mistral5.o` and `bento_mistral5.o`
//! never pull `src/scheduler.zig` or `src/arch/sched.zig` into their compile closures.
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx = @import("../tensor.zig");
const group_policy = @import("../group_spec_policy.zig");
const generate = @import("../generate.zig");
const Generator = generate.Generator;
const Config = @import("../model.zig").ModelConfig;
const M5Config = @import("mistral5_config.zig").Config;
const Trunk = @import("../trunk.zig").Trunk;
const sched_types = @import("../arch/sched_types.zig");
const Slot = sched_types.SlotView;
const expectError = @import("../test_expect.zig").expectError;
const model = @import("mistral5_model.zig");
const state = @import("mistral5_state.zig");
const drafter = @import("mistral5_drafter.zig");
const m5_sched = @import("mistral5_sched.zig");

const GroupTraits = m5_sched.GroupTraits;
const max_rows = group_policy.max_rows;

test "mistral5 packed dispatch rejects empty input" {
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    xfm.config = .{ .model_type = "mistral5" };
    try expectError(error.PackedPrefillUnsupported, @import("../arch/sched.zig").forwardPrefillRows(&xfm, &.{}, &.{}, &.{}));
}

test "mistral5 plainGreedyBatchEligible gates fast6_g1 only with strict greedy and suppress parity" {
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    xfm.config = .{ .model_type = "mistral5" };
    var loaded: @import("../model_registry.zig").LoadedModel = undefined;
    loaded.config = &xfm.config;
    xfm.arch = .mistral5;
    loaded.handle = @import("../arch/handle.zig").handleOf(&xfm);

    var m: model.Model = undefined;
    var cfg: @import("mistral5_config.zig").Config = undefined;
    cfg.vocab_size = 131072;
    var weights: @import("mistral5_weights.zig").ModelWeights = undefined;
    weights.output = .{ .weight = api.none, .mode = .fast6_g1 };
    m.greedy_head = true;
    m.mtp_enabled = true;
    m.config = cfg;
    m.weights = weights;

    const RealSlot = @import("../scheduler.zig").Slot;
    var slots: [9]RealSlot = undefined;
    var views: [9]Slot = undefined;
    var ptrs: [9]*Slot = undefined;
    for (&slots, &views, 0..) |*s, *v, i| {
        s.* = RealSlot.initForTest(std.testing.io, std.testing.allocator, &loaded);
        s.ctx.cache = &s.cache;
        s.legacy_gen = Generator.initForTest(&xfm, s.ctx, &.{}, std.testing.io);
        s.legacy_gen.?.sampling = .{ .temperature = 0.0 };
        v.* = @import("../arch/sched.zig").slotView(s, @intCast(i));
        ptrs[i] = v;
    }

    // Empty and > 8 batches rejected.
    try std.testing.expect(m5_sched.plainGreedyBatchEligible(&m, &.{}) == null);
    try std.testing.expect(m5_sched.plainGreedyBatchEligible(&m, ptrs[0..9]) == null);

    // fast6_g1 eligible for 1..8 slots on both 131072 and 262144 vocabs (even with MTP enabled).
    try std.testing.expect(m5_sched.plainGreedyBatchEligible(&m, ptrs[0..1]) != null);
    try std.testing.expect(m5_sched.plainGreedyBatchEligible(&m, ptrs[0..8]) != null);
    m.config.vocab_size = 262144;
    try std.testing.expect(m5_sched.plainGreedyBatchEligible(&m, ptrs[0..4]) != null);

    // fast8 (MXFP4) excluded for both 131072 and 262144 vocabs.
    m.weights.output.mode = .fast8;
    try std.testing.expect(m5_sched.plainGreedyBatchEligible(&m, ptrs[0..4]) == null);
    m.config.vocab_size = 131072;
    try std.testing.expect(m5_sched.plainGreedyBatchEligible(&m, ptrs[0..4]) == null);

    // Restore fast6_g1 131072.
    m.weights.output.mode = .fast6_g1;

    // Non-greedy temperature rejected.
    slots[1].legacy_gen.?.sampling.temperature = 0.7;
    try std.testing.expect(m5_sched.plainGreedyBatchEligible(&m, ptrs[0..2]) == null);
    slots[1].legacy_gen.?.sampling.temperature = 0.0;

    // Active penalty rejected.
    slots[0].legacy_gen.?.sampling.repeat_penalty = 1.1;
    try std.testing.expect(m5_sched.plainGreedyBatchEligible(&m, ptrs[0..2]) == null);
    slots[0].legacy_gen.?.sampling.repeat_penalty = 1.0;

    // top_logprobs / want_logprobs rejected.
    views[0].top_logprobs = 5;
    try std.testing.expect(m5_sched.plainGreedyBatchEligible(&m, ptrs[0..2]) == null);
    views[0].top_logprobs = null;
    slots[1].legacy_gen.?.ctx.want_logprobs = true;
    try std.testing.expect(m5_sched.plainGreedyBatchEligible(&m, ptrs[0..2]) == null);
    slots[1].legacy_gen.?.ctx.want_logprobs = false;

    // Conflicting suppress_mask rejected; shared handle allowed.
    const fake_a: mlx.mlx_array = .{ .ctx = @ptrFromInt(0x1000) };
    const fake_b: mlx.mlx_array = .{ .ctx = @ptrFromInt(0x2000) };
    slots[0].legacy_gen.?.sampling.suppress_mask = fake_a;
    slots[1].legacy_gen.?.sampling.suppress_mask = null;
    try std.testing.expect(m5_sched.plainGreedyBatchEligible(&m, ptrs[0..2]) == null);
    slots[1].legacy_gen.?.sampling.suppress_mask = fake_b;
    try std.testing.expect(m5_sched.plainGreedyBatchEligible(&m, ptrs[0..2]) == null);
    slots[1].legacy_gen.?.sampling.suppress_mask = fake_a;
    const ok = m5_sched.plainGreedyBatchEligible(&m, ptrs[0..2]).?;
    try std.testing.expectEqual(fake_a.ctx, ok.suppress.?.ctx);
}

test "mistral5 verifyGreedyBatchEligible and DraftScope.predraftGated" {
    var m: model.Model = undefined;
    var cfg: @import("mistral5_config.zig").Config = undefined;
    cfg.vocab_size = 262144;
    var weights: @import("mistral5_weights.zig").ModelWeights = undefined;
    weights.output = .{ .weight = api.none, .mode = .fast6_g1 };
    m.config = cfg;
    m.weights = weights;
    m.greedy_head = true;

    const seg2 = [_]u32{ 1, 2 };
    const seg3 = [_]u32{ 1, 2, 3 };
    const seg4 = [_]u32{ 1, 2, 3, 4 };
    const seg1 = [_]u32{1};

    // Valid single-pass greedy_multi envelopes (total in 2..8, every slot strictly verifying).
    try std.testing.expect(m5_sched.verifyGreedyBatchEligible(&m, true, &.{ &seg4, &seg4 }, 8));
    try std.testing.expect(m5_sched.verifyGreedyBatchEligible(&m, true, &.{ &seg2, &seg3, &seg3 }, 8));
    try std.testing.expect(m5_sched.verifyGreedyBatchEligible(&m, true, &.{ &seg2, &seg2, &seg2, &seg2 }, 8));
    try std.testing.expect(m5_sched.verifyGreedyBatchEligible(&m, true, &.{&seg2}, 2));

    // Rejected: scope not greedy, non-fast6_g1 output, vocab unsupported, greedy_head disabled.
    try std.testing.expect(!m5_sched.verifyGreedyBatchEligible(&m, false, &.{ &seg4, &seg4 }, 8));
    m.weights.output.mode = .fast8;
    try std.testing.expect(!m5_sched.verifyGreedyBatchEligible(&m, true, &.{ &seg4, &seg4 }, 8));
    m.weights.output.mode = .fast6_g1;
    m.greedy_head = false;
    try std.testing.expect(!m5_sched.verifyGreedyBatchEligible(&m, true, &.{ &seg4, &seg4 }, 8));
    m.greedy_head = true;
    m.config.vocab_size = 1000;
    try std.testing.expect(!m5_sched.verifyGreedyBatchEligible(&m, true, &.{ &seg4, &seg4 }, 8));
    m.config.vocab_size = 262144;

    // Rejected: mixed plain (len == 1), total > 8, empty, or mismatched total.
    try std.testing.expect(!m5_sched.verifyGreedyBatchEligible(&m, true, &.{ &seg2, &seg1 }, 3));
    try std.testing.expect(!m5_sched.verifyGreedyBatchEligible(&m, true, &.{ &seg3, &seg3, &seg3 }, 9));
    try std.testing.expect(!m5_sched.verifyGreedyBatchEligible(&m, true, &.{}, 0));
    try std.testing.expect(!m5_sched.verifyGreedyBatchEligible(&m, true, &.{ &seg2, &seg2 }, 5));

    // DraftScope.predraftGated marks only gated greedy slots in mixed copy+greedy batches and bounds-checks index.
    var scope: GroupTraits.DraftScope = .{};
    try std.testing.expect(!scope.predraftGated(0));
    try std.testing.expect(!scope.predraftGated(max_rows));
    scope.predraft_gated_slots[1] = true;
    scope.predraft_gated_slots[3] = true;
    try std.testing.expect(!scope.predraftGated(0));
    try std.testing.expect(scope.predraftGated(1));
    try std.testing.expect(!scope.predraftGated(2));
    try std.testing.expect(scope.predraftGated(3));
    try std.testing.expect(!scope.predraftGated(max_rows + 5));

    // Exercise both direct skip (.gain) and mixed copy + skipped greedy (predraftGated) in draftGroupWithCopy.
    const device = @import("sushi_device");
    const nax = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
    defer nax.end();
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    xfm.arch = .mistral5;
    xfm.config = .{ .model_type = "mistral5" };
    M5Config.set(&xfm.config, try M5Config.parseParamsJson(std.testing.allocator, @import("mistral5_fixtures.zig").config));
    const mc = M5Config.ofMut(&xfm.config).?;
    defer mc.deinit(std.testing.allocator);
    mc.pack = .{ .expert_format = .pair1 };
    mc.moe.expert_hidden_dim = 4096;
    const RealSlot = @import("../scheduler.zig").Slot;
    const Scheduler = @import("../scheduler.zig").Scheduler;
    var loaded: @import("../model_registry.zig").LoadedModel = undefined;
    loaded.config = &xfm.config;
    loaded.handle = @import("../arch/handle.zig").handleOf(&xfm);

    const s0 = try std.testing.allocator.create(RealSlot);
    s0.* = RealSlot.initForTest(std.testing.io, std.testing.allocator, &loaded);
    defer s0.deinit();
    const s1 = try std.testing.allocator.create(RealSlot);
    s1.* = RealSlot.initForTest(std.testing.io, std.testing.allocator, &loaded);
    defer s1.deinit();
    const AllLines = struct {
        pub fn hasNewline(_: @This(), _: u32) bool {
            return true;
        }
    };
    const copy_prompt = [_]u32{
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        30, 31, 32, 33, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
        22, 23, 24,
    };
    var g0 = Generator.initForTest(&xfm, s0.ctx, &.{}, std.testing.io);
    g0.drafter_on = true;
    g0.drafter_copy = true;
    g0.prompt_ids_owned = try std.testing.allocator.dupe(u32, &copy_prompt);
    g0.prompt_ids_alloc = std.testing.allocator;
    var g0_installed = false;
    errdefer if (!g0_installed) {
        std.testing.allocator.free(g0.prompt_ids_owned);
        g0.prompt_ids_owned = &.{};
        g0.prompt_ids_alloc = null;
    };
    var idx = @import("../mtp_lookup.zig").Index.init(std.testing.allocator);
    errdefer if (!g0_installed) idx.deinit();
    try idx.extend(g0.prompt_ids_owned, AllLines{});
    g0.mtp_lookup.idx = idx;
    g0.mtp_lookup.gen = 0;
    g0.next_token_id = 25;
    g0.max_tokens = 32;
    g0.completion_tokens = 0;
    g0.drafter_policy.range = .{ .min_rows = 1, .max_rows = 4 };
    g0.drafter_policy.group_accept_prior = 0.45;
    g0.sampling = .{ .temperature = 0.0 };
    var g1 = Generator.initForTest(&xfm, s1.ctx, &.{}, std.testing.io);
    g1.drafter_on = true;
    g1.drafter_copy = false;
    g1.next_token_id = 99;
    g1.max_tokens = 32;
    g1.completion_tokens = 0;
    g1.drafter_policy.range = .{ .min_rows = 1, .max_rows = 4 };
    g1.drafter_policy.group_accept_prior = 0.45;
    g1.sampling = .{ .temperature = 0.0 };
    _ = s0.installDecodeState(g0);
    g0_installed = true;
    _ = s1.installDecodeState(g1);
    var r0: model.Request = .{ .limit = 64 };
    var r1: model.Request = .{ .limit = 64 };
    r0.cache.pos = copy_prompt.len;
    r1.cache.pos = copy_prompt.len;
    s0.cache.step = copy_prompt.len;
    s1.cache.step = copy_prompt.len;
    s0.ctx.cache = &s0.cache;
    s1.ctx.cache = &s1.cache;
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    const arch_sched = @import("../arch/sched.zig");
    var v0 = arch_sched.slotView(s0, 0);
    var v1 = arch_sched.slotView(s1, 1);
    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(m5_sched.costPolicyFor(&xfm.config), true);
    gs.gates[2].trial = false;
    gs.cost.observePlain(2, 9.0);
    gs.cost.row_samples = 4;
    gs.cost.draft_ms = 6.0;
    m.s = api.stream();
    var mixed: GroupTraits.DraftScope = .{};
    defer mixed.deinit();
    const mixed_res = try GroupTraits.draftGroupWithCopy(
        arch_sched.batchCtx(&sch),
        std.testing.allocator,
        &xfm,
        &m,
        &gs,
        &.{ &v0, &v1 },
        &.{ &s0.ctx, &s1.ctx },
        &.{ &r0, &r1 },
        &.{ true, true },
        32,
        false,
        &mixed,
    );
    try std.testing.expect(mixed.greedy_batch_ok);
    try std.testing.expect(mixed.greedy_suppress == null);
    try std.testing.expectEqual(@as(?group_policy.PlainReason, null), mixed_res);
    try std.testing.expectEqual(@as(usize, 1), mixed.n_drafting);
    try std.testing.expect(mixed.isCopy(0));
    try std.testing.expect(!mixed.predraftGated(0));
    try std.testing.expect(mixed.predraftGated(1));
    try std.testing.expect(!gs.tick_predraft_skip);
    // Copy-disabled s0 produces direct predraft skip (.gain) with no predraft_gated_slots marked.
    s0.decodeState().?.drafter_copy = false;
    var all_skipped: GroupTraits.DraftScope = .{};
    defer all_skipped.deinit();
    const skip_reason = try GroupTraits.draftGroupWithCopy(
        arch_sched.batchCtx(&sch),
        std.testing.allocator,
        &xfm,
        &m,
        &gs,
        &.{ &v0, &v1 },
        &.{ &s0.ctx, &s1.ctx },
        &.{ &r0, &r1 },
        &.{ true, true },
        32,
        false,
        &all_skipped,
    );
    try std.testing.expectEqual(@as(?group_policy.PlainReason, .gain), skip_reason);
    try std.testing.expect(gs.tick_predraft_skip);
    try std.testing.expect(!all_skipped.predraftGated(0));
    try std.testing.expect(!all_skipped.predraftGated(1));
}

test "mistral5 sched: armDecodeEndPoint, takeDecodeEndPoint, and commitGroupedVerdict track exact decode-end points" {
    try api.requireGpu();
    const t = std.testing;
    const a = t.allocator;
    const pc = @import("../prefix_cache.zig");
    const mtp_plan = @import("../mtp_plan.zig");
    const prefix = @import("mistral5_prefix.zig");
    const tokenizer_mod = @import("../text_chat.zig").tokenizer;
    const model_registry = @import("../model_registry.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var tok_arena = std.heap.ArenaAllocator.init(a);
    defer tok_arena.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, tok_arena.allocator(), &.{
        "</s>", "[/INST]", "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]",
    });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("</s>").?;
    const inst_close_id = tok.specialTokenId("[/INST]").?;
    const call_open_id = tok.specialTokenId("[TOOL_CALLS]").?;
    const args_open_id = tok.specialTokenId("[ARGS]").?;
    const think_open_id = tok.specialTokenId("[THINK]").?;
    const think_close_id = tok.specialTokenId("[/THINK]").?;

    var m: model.Model = undefined;
    m.s = s;
    m.kv_offload = null;
    m.sidecar_slots = @splat(.{});

    var xfm: Trunk = undefined;
    xfm.arch = .mistral5;
    xfm.config = .{ .model_type = "mistral5" };
    xfm.arch_state = .{};
    @import("mistral5_state.zig").of(&xfm).model = &m;

    var cfg: Config = .{ .model_type = "mistral5" };
    var lm: model_registry.LoadedModel = undefined;
    lm.config = &cfg;
    lm.tokenizer = &tok;
    lm.handle = @import("../arch/handle.zig").fixtureHandle(&xfm);
    lm.prefix_cache = pc.HotPrefixCache.initWithMem(a, 4, 64 << 20);
    lm.prefix_cache.?.arrays_on = s;
    lm.prefix_cache.?.ssm_checkpoint_max = prefix.entryCheckpointMax(16);
    lm.prefix_cache.?.lean_points = prefix.leanPoints;
    defer if (lm.prefix_cache) |*hc| hc.deinit();

    const prompt_ids = [_]u32{ 'H', 'i', '!', inst_close_id };
    const RealSlot = @import("../scheduler.zig").Slot;
    const slot = try a.create(RealSlot);
    slot.* = RealSlot.initForTest(t.io, a, &lm);
    defer slot.deinit();
    slot.full_prompt = try a.dupe(u32, &prompt_ids);
    slot.eos_token_ids = try a.dupe(u32, &.{eos_id});

    const req_spec: state.Spec = .{
        .gdp_count = 1,
        .dsa_count = 1,
        .gdp_heads = 1,
        .trunk_fp8_kv = true,
        .mtp_fp8_kv = false,
    };
    var req = model.Request{ .spec = req_spec, .dim = 4, .mtp_enabled = true, .limit = 128 };
    defer req.deinit();
    try req.reserve(64);
    {
        const g = &req.cache.gdpSlice()[0];
        const h_shape = api.getShape(g.hist);
        const s_shape = api.getShape(g.state);
        const h_buf = try a.alloc(f32, @intCast(h_shape[0] * h_shape[1]));
        defer a.free(h_buf);
        @memset(h_buf, 0.5);
        const s_buf = try a.alloc(f32, @intCast(s_shape[0] * s_shape[1] * s_shape[2]));
        defer a.free(s_buf);
        @memset(s_buf, -0.25);
        const h_arr = try api.newData(h_buf.ptr, h_shape, .float32);
        defer api.free(h_arr);
        const s_arr = try api.newData(s_buf.ptr, s_shape, .float32);
        defer api.free(s_arr);
        try api.copyInto(g.hist, h_arr);
        try api.copyInto(g.state, s_arr);
        g.cold = false;
        const hid = [_]u16{ 0x3F00, 0xBF80, 0x4000, 0xBE80 };
        req.hidden = try api.newData(&hid, &.{ 1, 4 }, .bfloat16);
    }

    slot.ctx.cache = &slot.cache;
    @import("mistral5_state.zig").ctxOf(&slot.ctx).request = &req;
    var gen = Generator.initForTest(&xfm, slot.ctx, &.{eos_id}, t.io);
    gen.ssm_checkpoint_alloc = a;
    _ = slot.installDecodeState(gen);
    const gp = slot.decodeState().?;
    const hc = &lm.prefix_cache.?;
    const arch_sched = @import("../arch/sched.zig");

    // armDecodeEndPoint gates on checkpoints_on and prefix_cache presence.
    var sv = arch_sched.slotView(slot, 0);
    m5_sched.armDecodeEndPoint(&sv, gp, false);
    try t.expect(!gp.end_point_armed);
    try t.expectEqual(@as(?mtp_plan.EndPoint, null), m5_sched.takeDecodeEndPoint(&sv, hc, gp));
    m5_sched.armDecodeEndPoint(&sv, gp, true);
    try t.expect(gp.end_point_armed);

    // Non-EOS / cancelled / empty guards.
    try t.expectEqual(@as(?mtp_plan.EndPoint, .not_eos), m5_sched.takeDecodeEndPoint(&sv, hc, gp));
    gp.stop_token = eos_id;
    try t.expectEqual(@as(?mtp_plan.EndPoint, .not_eos), m5_sched.takeDecodeEndPoint(&sv, hc, gp));

    // Commit a grouped drafter verdict `[THINK]ok[/THINK]yes` and verify `trunk_stands_at` tracks `ctx.cache.step`.
    const reply = [_]u32{ think_open_id, 'o', 'k', think_close_id, 'y', 'e', 's' };
    req.cache.pos = prompt_ids.len + reply.len;
    slot.cache.step = req.cache.pos;
    gp.ctx.cache = &slot.cache;
    const committed = try drafter.rounds.commitGroupedVerdict(gp, a, &reply, &.{}, .{ .accepted = reply.len - 1, .pending = eos_id }, 0, 0, .{});
    defer a.free(committed.tokens);
    try t.expectEqual(@as(?usize, prompt_ids.len + reply.len), gp.trunk_stands_at);

    // Cancelled slot refuses decode-end capture.
    slot.cancelled.store(true, .release);
    try t.expectEqual(@as(?mtp_plan.EndPoint, .not_eos), m5_sched.takeDecodeEndPoint(&sv, hc, gp));
    slot.cancelled.store(false, .release);

    // Natural EOS capture succeeds and commits to HotPrefixCache.
    try t.expectEqual(@as(?mtp_plan.EndPoint, .taken), m5_sched.takeDecodeEndPoint(&sv, hc, gp));
    try t.expectEqual(@as(usize, 1), gp.ssm_checkpoints.items.len);
    try t.expectEqual(prompt_ids.len + reply.len, gp.ssm_checkpoints.items[0].pos);

    // Drafted EOS accepted (`generated_ids` ends with `</s>`): also captured at `prompt + reply + 1`!
    gp.ssm_checkpoints.items[0].deinit(a);
    gp.ssm_checkpoints.clearRetainingCapacity();
    try gp.generated_ids.append(a, eos_id);
    req.cache.pos = prompt_ids.len + reply.len + 1;
    slot.cache.step = req.cache.pos;
    gp.trunk_stands_at = req.cache.pos;
    try t.expectEqual(@as(?mtp_plan.EndPoint, .taken), m5_sched.takeDecodeEndPoint(&sv, hc, gp));
    try t.expectEqual(@as(usize, 1), gp.ssm_checkpoints.items.len);
    try t.expectEqual(prompt_ids.len + reply.len + 1, gp.ssm_checkpoints.items[0].pos);

    // Bad template edges (unclosed `[THINK]`) -> `.edges` and no checkpoint appended.
    gp.ssm_checkpoints.items[0].deinit(a);
    gp.ssm_checkpoints.clearRetainingCapacity();
    gp.generated_ids.clearRetainingCapacity();
    try gp.generated_ids.appendSlice(a, &.{ think_open_id, 'o', 'k' });
    req.cache.pos = prompt_ids.len + 3;
    slot.cache.step = req.cache.pos;
    gp.trunk_stands_at = req.cache.pos;
    try t.expectEqual(@as(?mtp_plan.EndPoint, .edges), m5_sched.takeDecodeEndPoint(&sv, hc, gp));
    try t.expectEqual(@as(usize, 0), gp.ssm_checkpoints.items.len);

    // Tool-call reply with `has_tools = true` -> `.taken`.
    slot.has_tools = true;
    sv = arch_sched.slotView(slot, 0);
    gp.generated_ids.clearRetainingCapacity();
    const tool_reply = [_]u32{ think_open_id, 'p', think_close_id, call_open_id, 'f', args_open_id, '{', '}' };
    try gp.generated_ids.appendSlice(a, &tool_reply);
    req.cache.pos = prompt_ids.len + tool_reply.len;
    slot.cache.step = req.cache.pos;
    gp.trunk_stands_at = req.cache.pos;
    try t.expectEqual(@as(?mtp_plan.EndPoint, .taken), m5_sched.takeDecodeEndPoint(&sv, hc, gp));
    try t.expectEqual(@as(usize, 1), gp.ssm_checkpoints.items.len);
    try t.expectEqual(prompt_ids.len + tool_reply.len, gp.ssm_checkpoints.items[0].pos);
}
