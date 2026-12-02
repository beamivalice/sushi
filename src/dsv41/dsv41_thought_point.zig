const std = @import("std");
const test_note = @import("../test_note.zig");
const testTrunk = @import("../test_support.zig").testTrunk;
const arch_handle = @import("../arch/handle.zig");
const sched_policy = @import("../sched_policy.zig");
const dsv41_state = @import("dsv41_state.zig");
const mlx = @import("../mlx.zig");
const transformer_mod = @import("../trunk.zig");
const generate_mod = @import("../generate.zig");
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const prefix_cache_mod = @import("../prefix_cache.zig");
const dsv41_prefix = @import("dsv41_prefix.zig");
const prefix_arch = @import("../arch/prefix.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const model_registry_mod = @import("../model_registry.zig");
const model_settings = @import("../model_settings.zig");
const log = @import("../log.zig");
const dsv41_model = @import("dsv41_model.zig");
const dsv41_store = @import("dsv41_store.zig");
const dsv41_model_test = @import("dsv41_model_test.zig");
const Trunk = transformer_mod.Trunk;
const ModelConfig = model_mod.ModelConfig;
const Generator = generate_mod.Generator;
const decode_constraints = @import("../text/decode_constraints.zig");
const testing = std.testing;
const scheduler_mod = @import("../scheduler.zig");
const bills_policy = @import("../bills_policy.zig");
const model_load_settings = @import("../model_load/settings.zig");
const model_load_streaming = @import("../model_load/streaming.zig");
const streaming_budget = @import("../streaming_budget.zig");
const Scheduler = scheduler_mod.Scheduler;
const Slot = scheduler_mod.Slot;
const SpecParadigm = sched_policy.SpecParadigm;
const billedFillPeakBytes = bills_policy.billedFillPeakBytes;
const coldLoadVision = model_load_settings.coldLoadVision;
const commitCancelledAtCleanup = scheduler_mod.commitCancelledAtCleanup;
const cullDecodingWith = scheduler_mod.cullDecodingWith;
const loadStagingBytes = bills_policy.loadStagingBytes;
const planExpertStreaming = model_load_streaming.planExpertStreaming;
const resolveExpertCache = streaming_budget.resolveExpertCache;
const resolveStreamedVision = streaming_budget.resolveStreamedVision;
const slotStateBytes = scheduler_mod.slotStateBytes;
const specParadigm = sched_policy.specParadigm;
const thinkBoundForcesPlain = scheduler_mod.thinkBoundForcesPlain;
const visionChoiceFor = model_load_settings.visionChoiceFor;

test "a DeepSeek ledger carries the MLX pool and gives that many bytes up from the expert cache" {
    const GiB: u64 = 1 << 30;
    var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .num_hidden_layers = 40, .num_experts = 384, .num_experts_per_tok = 6 };
    const split = model_weights.ResidentSplit{ .trunk = 5_350_000_000, .mtp = 3_920_000_000 };
    const before = try resolveExpertCache(108 * GiB, &cfg, split, true, 8_100_000);
    cfg.expert_shape.pool_bytes = cfg.expertPoolBytes();
    const after = try resolveExpertCache(108 * GiB, &cfg, split, true, 8_100_000);
    try testing.expectEqual(cfg.expertPoolBytes(), after.ledger.?.pool_bytes);
    try testing.expectEqual(@as(u64, 0), before.ledger.?.pool_bytes);
    try testing.expect(after.cache_bytes < before.cache_bytes);
    const l = after.ledger.?;
    try testing.expect(l.trunk_bytes + l.mtp_bytes + l.workspace_bytes + l.selected_bytes + l.bounce_bytes + l.pool_bytes + l.cache_bytes <= 108 * GiB);
}

test "a default-on DeepSeek-V4.1 tower is billed in the ssd budget exactly as a --vision load bills it" {
    const t = testing;
    const saved = model_settings.vision_flag;
    defer model_settings.vision_flag = saved;
    model_settings.vision_flag = null;
    const cfg = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .num_hidden_layers = 48,
        .num_experts = 512,
        .num_experts_per_tok = 10,
        .hidden_size = 2560,
        .moe_intermediate_size = 640,
        .has_vision = true,
    };
    const split = model_weights.ResidentSplit{ .trunk = 9_900_000_000, .mtp = 0, .vision = 970_000_000 };
    const GiB: u64 = 1 << 30;
    const by_default = try resolveStreamedVision(60 * GiB, &cfg, split, 9_830_400, coldLoadVision(&cfg, true));
    model_settings.vision_flag = true;
    const by_flag = try resolveStreamedVision(60 * GiB, &cfg, split, 9_830_400, coldLoadVision(&cfg, true));
    try t.expect(by_default.cost.on);
    try t.expectEqual(split.vision, by_default.resolved.ledger.?.vision_bytes);
    try t.expectEqual(by_flag.resolved.ledger.?, by_default.resolved.ledger.?);
    try t.expectEqual(by_flag.cost, by_default.cost);
}

test "visionChoiceFor: DeepSeek-V4.1 loads its tower by default streamed or resident; --no-vision and the per-model vision:false skip it; other archs keep the streamed default off" {
    const saved = model_settings.vision_flag;
    defer model_settings.vision_flag = saved;
    var ds = ModelConfig{ .has_vision = true, .model_type = "deepseek_v41" };
    var qwen = ModelConfig{ .has_vision = true, .model_type = "qwen4_exp" };
    model_settings.vision_flag = null;
    try std.testing.expect(visionChoiceFor(&ds, true).on);
    try std.testing.expectEqualStrings("default", visionChoiceFor(&ds, true).sourceName());
    try std.testing.expect(coldLoadVision(&ds, true));
    try std.testing.expect(visionChoiceFor(&ds, false).on);
    try std.testing.expect(!visionChoiceFor(&qwen, true).on);
    try std.testing.expect(visionChoiceFor(&qwen, false).on);
    model_settings.vision_flag = false;
    try std.testing.expect(!visionChoiceFor(&ds, true).on);
    try std.testing.expect(!coldLoadVision(&ds, true));
    model_settings.vision_flag = null;
    ds.overrides.vision = false;
    try std.testing.expect(!visionChoiceFor(&ds, true).on);
    try std.testing.expectEqualStrings("model-settings.json", visionChoiceFor(&ds, true).sourceName());
    model_settings.vision_flag = true;
    try std.testing.expect(visionChoiceFor(&ds, true).on);
    try std.testing.expectEqualStrings("--vision", visionChoiceFor(&ds, true).sourceName());
    qwen.overrides.vision = false;
    try std.testing.expect(visionChoiceFor(&qwen, true).on);
}

test "a streamed DeepSeek load bills its union workspace and MLX pool and no fill peak" {

    try test_note.needArchs(&.{"qwen4"});
    const fill: u64 = 9_911 << 20;
    const workspace: u64 = 3_525 << 20;
    const ds = ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true };
    const qwen = ModelConfig{ .model_type = "qwen4_exp", .expert_streaming = true };
    const mimo = ModelConfig{ .model_type = "mimo_v2", .expert_streaming = true };
    try testing.expectEqual(@as(u64, 0), billedFillPeakBytes(&ds, fill));
    try testing.expect(ds.expertPoolBytes() > 0);
    try testing.expectEqual(workspace + ds.expertPoolBytes(), loadStagingBytes(&ds, billedFillPeakBytes(&ds, fill), workspace));
    try testing.expectEqual(@as(u64, 0), loadStagingBytes(&qwen, billedFillPeakBytes(&qwen, fill), workspace));
    try testing.expectEqual(fill, loadStagingBytes(&mimo, billedFillPeakBytes(&mimo, fill), workspace));
}

/// DeepSeek's decode state outside the slot request: the state the model parks between requests (a running request's
/// is billed as its slot request's, `sched.requestBytes`), and the live restore points the record keeps. With joined
/// rows, the record of the seat the slot's request holds (on Cooler, token ids only since `point_slots` live in `heldBytes`).
pub fn dsv41StateBytes(s: *const Slot) u64 {
    const dsv = arch_handle.trunk(s.model.handle orelse return 0).arch_state.dsv41.model orelse return 0;
    if (!dsv.serves_rows) return dsv41ModelStateBytes(s.model);
    const hc = if (s.model.prefix_cache) |*p| p else return 0;
    const r = if (s.request) |*sr| @constCast(sr).as(.dsv41) orelse return 0 else return 0;
    const rec = &hc.arch.dsv41.recs[r.seat orelse return 0];
    return if (dsv.onEngine()) @as(u64, rec.tokens.len) * @sizeOf(u32) else rec.bytes();
}

/// `dsv41StateBytes` of the model alone, with no request on it: what it keeps for the next one, a joined load every
/// parked seat's state and record (`dsv41_prefix.seatsBytes`), a one-row Cooler load `heldBytes` plus record token ids
/// (matching `seatBytes`, avoiding double-counting `point_slots` views while a request holds `st`).
pub fn dsv41ModelStateBytes(entry: *model_registry_mod.LoadedModel) u64 {
    const dsv = arch_handle.trunk(entry.handle orelse return 0).arch_state.dsv41.model orelse return 0;
    if (dsv.serves_rows) return if (entry.prefix_cache) |*hc| dsv41_prefix.seatsBytes(hc, dsv) else 0;
    if (dsv.onEngine()) {
        var bytes: u64 = if (dsv.dec_state) |*st| @import("dsv41_store.zig").heldBytes(st) else 0;
        if (entry.prefix_cache) |*hc| {
            const live = dsv41_prefix.liveOf(hc);
            bytes += @as(u64, live.tokens.len) * @sizeOf(u32);
        }
        return bytes;
    }
    var bytes: u64 = if (dsv.dec_state) |*st| dsv41_store.stateBytes(st) else 0;
    if (entry.prefix_cache) |*hc| bytes += dsv41_prefix.liveBytes(hc);
    return bytes;
}

/// The request over a DeepSeek model's state finished with `tokens`: its record is published, and the idle flush armed
/// when the record holds points that are not on SSD.
pub fn publishLive(sch: *Scheduler, slot: *Slot, hc: *prefix_cache_mod.HotPrefixCache, tokens: []const u32) void {
    const dsv = arch_handle.trunk(slot.model.handle orelse return).arch_state.dsv41.model orelse return;
    const media = prefix_cache_mod.MediaStamp.of(slot.vision_key, slot.media_start);
    // With joined rows the commit reads the slot's own state, lent for it.
    const lent = dsv41_model.lendFor(dsv, if (slot.request) |*r| r.as(.dsv41) else null);
    defer if (lent) |l| l.end();
    if (dsv41_prefix.liveFor(hc, dsv) == null) return writeEndPoint(hc, dsv, slot, tokens, media);
    // A commit deferred past another request's forward would label this request's tokens with that request's points.
    const owned = dsv41_model.ownedBy(dsv, &slot.cache) catch |e| return log.err("[dsv41-prefix] the request's record not published: {s}\n", .{@errorName(e)});
    if (!owned) return log.err("[dsv41-prefix] the request's record not published: Dsv41StateNotOwned (another request has moved the state since)\n", .{});
    const kept = dsv41_prefix.keepEndPointDsv41(hc, dsv, tokens.len) catch |e| return log.err("[dsv41-prefix] the request's record not published: {s}\n", .{@errorName(e)});
    if (kept) log.info("[dsv41-prefix] restore point behind the reply at {d}\n", .{tokens.len});
    hc.commit_media_chain = slot.media_chain;
    const unflushed = dsv41_prefix.publishLiveDsv41(hc, dsv, tokens, slot.has_tools, media, slot.cache.config) catch |e| return log.err("[dsv41-prefix] the request's record not published: {s}\n", .{@errorName(e)});
    if (hc.disk != null and unflushed) sch.live_unflushed.store(true, .release);
}

/// A joined request with no seat keeps no live record: the restore point behind the reply goes straight to the SSD
/// tier, where a record's handover would have written it.
fn writeEndPoint(hc: *prefix_cache_mod.HotPrefixCache, dsv: *dsv41_model.Model, slot: *Slot, tokens: []const u32, media: prefix_cache_mod.MediaStamp) void {
    if (hc.disk == null or !hc.ssd_first or tokens.len < kv_disk_cache.MIN_PERSIST_TOKENS) return;
    const lent = dsv41_model.lendFor(dsv, if (slot.request) |*r| r.as(.dsv41) else null);
    defer if (lent) |l| l.end();
    const st = (dsv41_model.currentState(dsv) catch |e| return log.err("[dsv41-prefix] no restore point behind the reply: {s}\n", .{@errorName(e)})) orelse return;
    if (st.n != tokens.len) return;
    hc.commit_restored = slot.restored_disk;
    hc.commit_media_chain = slot.media_chain;
    dsv41_prefix.writeDecodePointDsv41(hc, &slot.cache, dsv, tokens, slot.has_tools, media) catch |e| return log.warn("[dsv41-prefix] no restore point behind the reply: {s}\n", .{@errorName(e)});
    log.info("[dsv41-prefix] restore point behind the reply at {d}, to SSD\n", .{tokens.len});
}

/// DeepSeek: a thinking request with tools is re-rendered with its thought, so the state right behind the generated
/// `</think>` is a restore point the next turn's prompt shares (docs/dsv41-arch.md#prefix-cache). Only a DSpark round
/// leaves the state on the emitted tokens, and only an SSD-first prefill has a tier to hand the point to.
pub fn armDsv41ThoughtPoint(slot: *Slot, gen: *Generator, tier_takes_points: bool) void {
    if (!tier_takes_points or !gen.drafter_on or !slot.has_tools or !slot.enable_thinking) return;
    if (slot.full_prompt.len < kv_disk_cache.MIN_PERSIST_TOKENS) return;
    const tok = slot.model.tokenizer orelse return;
    const open = tok.specialTokenId("<think>") orelse return;
    const close = tok.specialTokenId("</think>") orelse return;
    if (slot.full_prompt[slot.full_prompt.len - 1] != open) return;
    gen.drafter_round_ends_at = close;
}

/// The round that committed `</think>` ended right behind it: its state goes to the SSD tier as one restore point.
pub fn writeDsv41ThoughtPoint(slot: *Slot, gen: *Generator, block: []const u32) void {
    // The round's own finish committed and published the live record; a point written now would clear it.
    if (slot.finished or slot.error_code != null) return;
    const close = gen.drafter_round_ends_at orelse return;
    if (block.len == 0 or block[block.len - 1] != close) return;
    gen.drafter_round_ends_at = null;
    const generated = gen.generated_ids.items;
    const thought = generated.len - 1;
    const hc: *prefix_cache_mod.HotPrefixCache = if (slot.model.prefix_cache) |*p| p else return;
    const xfm = arch_handle.trunk(slot.model.handle orelse return);
    const tok = slot.model.tokenizer orelse return;
    const dsv = dsv41_state.modelOf(xfm) orelse return;
    if (thought < dsv41_prefix.min_thought_tokens) {
        log.debug("[dsv41-prefix] no decode restore point: a {d}-token thought is cheaper to prefill than to keep\n", .{thought});
        return;
    }
    const first = tok.decode(slot.allocator, generated[0..1]) catch return;
    defer slot.allocator.free(first);
    const last = tok.decode(slot.allocator, generated[thought - 1 .. thought]) catch return;
    defer slot.allocator.free(last);
    if (!dsv41_prefix.thoughtEdgesSurviveTrim(first, last)) {
        log.info("[dsv41-prefix] no decode restore point: the thought starts or ends in whitespace the next prompt trims\n", .{});
        return;
    }
    const pos = slot.full_prompt.len + generated.len;
    if (slot.cache.step != pos) return;
    const tokens = slot.allocator.alloc(u32, pos) catch return;
    defer slot.allocator.free(tokens);
    @memcpy(tokens[0..slot.full_prompt.len], slot.full_prompt);
    @memcpy(tokens[slot.full_prompt.len..], generated);
    const media = prefix_cache_mod.truncatedMediaKey(slot.media_chain, slot.vision_key, slot.media_start, pos);
    hc.commit_restored = slot.restored_disk;
    hc.commit_media_chain = slot.media_chain;
    dsv41_prefix.writeDecodePointDsv41(hc, &slot.cache, dsv, tokens, slot.has_tools, media) catch |err| {
        log.warn("[dsv41-prefix] decode restore point not written: {s}\n", .{@errorName(err)});
    };
}

test "a fired thinking bound keeps a DSpark slot in DSpark ticks, unless the close left it disabled" {
    var forced = [_]u32{7};
    var tb = decode_constraints.ThinkBound{ .budget = 4, .opener_id = null, .closer_id = 7, .forced = &forced, .in_think = true, .fired = true };
    var gen: Generator = undefined;
    gen.sampling = .{ .think_bound = &tb };
    gen.think_closed_by_loop = false;
    gen.mtp = null;
    gen.drafter_on = true;
    gen.dflash = null;
    // What commitThoughtClose leaves behind after `drafterResumeAfterForced` drained the commit.
    gen.spec_disabled_runtime = false;
    gen.spec_disable_reason = .none;
    try testing.expect(!thinkBoundForcesPlain(&gen));
    try testing.expectEqual(SpecParadigm.parallel_block, specParadigm(true, gen.mtp != null, gen.drafter_on, false, false));
    // A refused resume (a grammar, `--max-mtp-ctx`) disables the slot at the close: plain.
    gen.spec_disabled_runtime = true;
    gen.spec_disable_reason = .think_bound;
    try testing.expect(thinkBoundForcesPlain(&gen));
}

test "a DeepSeek STQ pack's ssd budget bills its tower as the requantized 8-bit codes" {
    const t = std.testing;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try @import("../test_models.zig").packPath(&path_buf, "DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw");
    var config = model_parse.parseConfig(t.io, t.allocator, path) catch return error.SkipZigTest;
    defer config.deinit(t.allocator);
    if (!config.has_vision) return error.SkipZigTest;
    const stored_tower: u64 = 970_536_960 + 40 * 1536;
    const report = std.c.getenv("SUSHI_VISION_Q8_REPORT") != null;
    for ([_]u64{ 96, 108 }) |gb| {
        const plan = try planExpertStreaming(t.io, t.allocator, &config, path, gb << 30, true);
        try t.expect(plan.vision.on);
        // 483M of the tower's 485M parameters at a byte and 4/128 byte each: the codes, scales and biases.
        try t.expect(plan.split.vision > 490_000_000 and plan.split.vision < 520_000_000);
        const l = plan.resolved.ledger.?;
        try t.expectEqual(plan.split.vision, l.vision_bytes);
        const per_slot = l.cache_bytes / l.slots_per_layer;
        const fixed = l.trunk_bytes + l.mtp_bytes + l.workspace_bytes + l.selected_bytes + l.bounce_bytes + l.pool_bytes;
        const slots_stored: u64 = (l.budget_bytes - fixed - stored_tower) / per_slot;
        try t.expect(plan.cache.slots_per_layer >= slots_stored);
        if (report) std.debug.print("[vision-q8] ssd budget {d}: tower {d} B (stored {d} B), slots/layer without {d}, with {d} (stored tower: {d}), per slot {d} B\n", .{ gb, plan.split.vision, stored_tower, plan.vision.slots_without, plan.cache.slots_per_layer, slots_stored, per_slot });
    }
}

fn dsv41CullScaffold(sch: *Scheduler, model: *model_registry_mod.LoadedModel, xfm: *Trunk, slot: *Slot) void {
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    sch.queue_mu = .init;
    sch.metrics = null;
    sch.live_session_count = 0;
    sch.decoding = .empty;
    model.id = "org/dsv41-cull";
    model.prefix_cache = null;
    model.handle = arch_handle.fixtureHandle(xfm);
    model.config = null;
    slot.model = model;
    slot.cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense };
    slot.ssm_entries = null;
    slot.ring_cps = .{};
    slot.restored_entry = 0;
    slot.restored_disk = null;
    slot.full_prompt = &.{};
    slot.prompt_tokens = 4;
    slot.completion_tokens = 0;
    slot.cached_tokens = 0;
    slot.request_id = 0;
    slot.max_tokens = 8;
    slot.legacy_gen = null;
    slot.request = null;
    slot.finished = false;
    slot.error_code = null;
    slot.cancelled = .init(false);
    slot.prefix_committed = false;
    slot.state_released = false;
}

test "a cancelled DeepSeek slot commits when it is culled and not again at the cleanup drain" {
    const Hook = struct {
        var commits: usize = 0;
        fn commit(_: *Scheduler, _: *Slot) void {
            commits += 1;
        }
    };
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.current_model = null;
    var model: model_registry_mod.LoadedModel = undefined;
    var xfm = testTrunk("deepseek_v41");
    xfm.arch_state.dsv41.model = @ptrFromInt(@alignOf(@import("dsv41_model.zig").Model));
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    slot.bindCtxForTest();
    dsv41CullScaffold(&sch, &model, &xfm, &slot);
    defer sch.decoding.deinit(testing.allocator);
    try sch.decoding.append(testing.allocator, &slot);
    Hook.commits = 0;
    slot.cancelled.store(true, .release);

    // The slot leaves `decoding` here, and the next exclusive request is admitted over the model's state at once:
    // its live record has to be published before that, not at the drain behind `complete()`.
    cullDecodingWith(&sch, Hook.commit);
    try testing.expectEqual(@as(usize, 0), sch.decoding.items.len);
    try testing.expectEqual(@as(usize, 1), Hook.commits);
    commitCancelledAtCleanup(&sch, &slot, Hook.commit);
    try testing.expectEqual(@as(usize, 1), Hook.commits);
}

test "a finished DeepSeek slot is not committed again by the cull" {
    const Hook = struct {
        var commits: usize = 0;
        fn commit(_: *Scheduler, _: *Slot) void {
            commits += 1;
        }
    };
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.current_model = null;
    var model: model_registry_mod.LoadedModel = undefined;
    var xfm = testTrunk("deepseek_v41");
    xfm.arch_state.dsv41.model = @ptrFromInt(@alignOf(@import("dsv41_model.zig").Model));
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    slot.bindCtxForTest();
    dsv41CullScaffold(&sch, &model, &xfm, &slot);
    defer sch.decoding.deinit(testing.allocator);
    try sch.decoding.append(testing.allocator, &slot);
    Hook.commits = 0;
    slot.finished = true;
    slot.cancelled.store(true, .release);
    cullDecodingWith(&sch, Hook.commit);
    try testing.expectEqual(@as(usize, 0), Hook.commits);
}

test "a DSpark round that finished the slot leaves the thought point to the commit" {
    var model: model_registry_mod.LoadedModel = undefined;
    model.prefix_cache = null;
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    slot.bindCtxForTest();
    slot.model = &model;
    slot.error_code = null;
    var gen: Generator = undefined;
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    try gen.generated_ids.appendSlice(testing.allocator, &.{ 5, 6, 7, 9 });
    const block = [_]u32{ 7, 9 };

    // The round's finish already committed and published the live record, which a point written now would clear.
    slot.finished = true;
    gen.drafter_round_ends_at = 9;
    writeDsv41ThoughtPoint(&slot, &gen, &block);
    try testing.expectEqual(@as(?u32, 9), gen.drafter_round_ends_at);

    slot.finished = false;
    writeDsv41ThoughtPoint(&slot, &gen, &block);
    try testing.expectEqual(@as(?u32, null), gen.drafter_round_ends_at);
}

test "a DeepSeek slot's state bytes hold the model's rows and windows and the live points, and with no request on it they stay in the live KV bill (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    const dir = try dsv41_model_test.fixtureDir();
    var fx = try dsv41_model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = @import("dsv41_scope.zig").Scope.plain(a, mlx.gpuStream());
    defer sc.deinit();
    const ids = try dsv41_model_test.tokens(&sc, &fx);
    defer a.free(ids);
    const m = try dsv41_model_test.tinyModel(dir, .{ .act = .bfloat16, .dspark = true }, mlx.gpuStream());
    defer m.deinit();
    _ = mlx.mlx_array_free(try dsv41_model.extend(m, ids[0..40], .last));

    var xfm = testTrunk("deepseek_v41");
    xfm.arch_state.dsv41.model = m;
    var model: model_registry_mod.LoadedModel = undefined;
    model.config = &xfm.config;
    model.prefix_cache = prefix_cache_mod.HotPrefixCache.init(a, 2);
    defer model.prefix_cache.?.deinit();
    model.handle = arch_handle.fixtureHandle(&xfm);
    const hc = &model.prefix_cache.?;
    var cp = try dsv41_prefix.capture(a, m, 40);
    defer cp.deinit(a);
    try dsv41_prefix.liveOf(hc).keep(a, m, &cp, null);
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    slot.bindCtxForTest();
    slot.model = &model;
    slot.cache = .{ .entries = &.{}, .step = 0, .allocator = a, .config = .dense };
    slot.ssm_entries = null;
    slot.ring_cps = .{};
    slot.request = null;
    slot.legacy_gen = null;

    const rows_and_windows = dsv41_store.stateBytes(&m.dec_state.?);
    try testing.expect(rows_and_windows > 0);
    try testing.expect(dsv41_prefix.liveOf(hc).bytes() > 0);
    try testing.expectEqual(rows_and_windows + dsv41_prefix.liveOf(hc).bytes(), slotStateBytes(&slot));

    // The request ended: its slot is culled, and the model keeps its state for the next one.
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.allocator = a;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.metrics = null;
    sch.live_session_count = 0;
    sch.decoding = .empty;
    sch.resident_live_kv_bytes = .init(0);
    sch.current_model = &model;
    cullDecodingWith(&sch, struct {
        fn commit(_: *Scheduler, _: *Slot) void {}
    }.commit);
    try testing.expectEqual(rows_and_windows + dsv41_prefix.liveOf(hc).bytes(), sch.resident_live_kv_bytes.load(.monotonic));
}
