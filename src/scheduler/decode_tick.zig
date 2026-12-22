//! Acyclic leaf owning decode tick dispatch, batching/bucketing eligibility, single-slot
//! decode ticks, batched decode ticks, and token-sink / loop-guard wrappers.
//!
//! Kept strictly acyclic under `src/scheduler/`: never imports `../scheduler.zig`,
//! `../server.zig`, `../slot_admission.zig`, `../slot_outcome.zig`, `../mtp_tick.zig`,
//! `../arch/spec_dispatch.zig`, or architecture modules. Concrete `Scheduler`, `Slot`,
//! and hooks are supplied by `src/scheduler.zig` via `Deps`.
const std = @import("std");
const mtp_tick = @import("../mtp_tick.zig");
const sched = @import("../arch/sched.zig");
const scheduler_mod = @import("../scheduler.zig");
const slot_admission = @import("../slot_admission.zig");
const slot_outcome = @import("../slot_outcome.zig");
const spec_dispatch = @import("../arch/spec_dispatch.zig");
const arch_handle = @import("../arch/handle.zig");
const generate_mod = @import("../generate.zig");
const group_cost_mod = @import("../mtp_group_cost.zig");
const io_util = @import("../io_util.zig");
const log = @import("../log.zig");
const metrics_mod = @import("../metrics.zig");
const timeline = @import("../timeline_trace.zig");
const mlx = @import("../mlx.zig");
const model_handle = @import("../model_handle.zig");
const Planner = @import("../mtp_group_planner.zig");
const sampler = @import("../sampler.zig");
const sched_policy = @import("../sched_policy.zig");
const token_sink = @import("token_sink.zig");
const trunk = @import("../trunk.zig");

const ForwardCtx = model_handle.ForwardCtx;
const Generator = generate_mod.Generator;
const Trunk = trunk.Trunk;

var kv_skew_split_logged: bool = false; // one-shot log guard

/// Whether a single-slot tick runs the per-tick guards (`loopGuardTick`), or finds them run for this tick already.
pub const Guards = enum { run, done };

pub const BatchedTickAction = struct { record: bool, publish: bool };

pub fn batchedTickAction(cancelled: bool) BatchedTickAction {
    // The KV row is already written, so the ledger records it even when cancelled.
    return .{ .record = true, .publish = !cancelled };
}

/// Count the pending token once, immediately before forwarding it. Sampling and
/// planner preflight must not count it: a slot may change decode paths between ticks.
pub fn batchEntryStops(gen: *Generator) !bool {
    return gen.checkStop();
}

const Scheduler = scheduler_mod.Scheduler;
const Slot = scheduler_mod.Slot;
const JoinedRows = union(enum) { none, alone: *Slot, joined: usize };

/// Does this slot's next decode tick actually run the regular (non-speculative)
/// path? The slot's `enable_*` flags carry the REQUEST's wish; `specParadigm` is
/// the authoritative dispatch answer, and a generator can also have turned spec
/// off at runtime. Same class as "a guard that shapes INIT options does not bind DISPATCH".
pub fn slotTicksRegular(slot: *const Slot) bool {
    if (Planner.enabled() and slot.plannerForcePlain()) return true;
    const gen = slot.decodeStateConst() orelse return !(slot.enable_drafter or slot.enable_mtp);
    // A runtime-disabled generator is already ticking regular, so batching it
    // dispatches what it was going to dispatch anyway.
    return gen.spec_disabled_runtime or sched_policy.specParadigm(
        slot.enable_mtp,
        gen.mtp != null,
        gen.drafter_on,
        slot.enable_drafter,
        gen.dflash != null,
    ) == .none;
}

/// Does this slot owe a module-head release? One single-slot tick lands it.
pub fn slotReleasePending(slot: *const Slot) bool {
    const gen = slot.decodeStateConst() orelse return false;
    return spec_dispatch.releasePending(gen);
}

/// Why a slot does or does not ride the batched kernel. `.ok` batches; every
/// other arm decodes serial this tick and is what the `[batched] serial` line
/// and `decode_serial_total{reason}` name.
pub fn batchVerdict(slot: *const Slot) sched_policy.BatchVerdict {
    return sched_policy.batchVerdictOf(.{
        .ticks_regular = slotTicksRegular(slot),
        .release_pending = slotReleasePending(slot),
        .grammar = slot.sampling.constraint != null,
        .forced_call_pending = if (slot.sampling.call_force) |cf| cf.pending() else false,
        .penalty = sampler.penaltyActive(slot.sampling) or slot.top_logprobs != null,
        .model_batches = if (slot.model.handle) |h| sched.modelBatches(arch_handle.trunk(h)) else null,
    });
}

/// A decode tick that failed fails the slots it ran, by its settled error's name.
/// One unit of a tick (a row, a joined group, a planner's round): its requests fail by its error, settled, and the
/// tick goes on to the next unit. A unit is the work one error can reach.
pub fn tickUnit(slots: []const *Slot, result: anyerror!void, tag: []const u8) void {
    result catch |e| failTick(slots, e, tag);
}

pub fn failTick(active: []const *Slot, err: anyerror, tag: []const u8) void {
    var detail_buf: [512]u8 = undefined;
    const settled = mlx.settledErrorDetail(err, &detail_buf);
    const name = @errorName(settled.err);
    const req_id: u64 = if (active.len == 0) 0 else active[0].request_id;
    if (settled.detail) |detail| {
        if (active.len == 1) {
            log.err("{s} decode tick failed: {s} ({s}) [req={d}, arena={s}, suspended={}]\n", .{ tag, name, detail, req_id, mlx.engine.sessionModeName(), mlx.engine.isSuspended() });
        } else {
            log.err("{s} decode tick failed: {s} ({s}) [reqs={d}, first={d}, arena={s}, suspended={}]\n", .{ tag, name, detail, active.len, req_id, mlx.engine.sessionModeName(), mlx.engine.isSuspended() });
        }
    } else {
        log.err("{s} decode tick failed: {s}\n", .{ tag, name });
    }
    for (active) |s| s.markError(name);
    // An execution a failed tick left open would refuse the next tick: unwind it before the next request runs.
    if (mlx.engine.recoverTickState()) |recovered| log.warn("[engine] recovered {s} after failed decode tick\n", .{recovered});
}

pub fn slotOnEngine(s: *Slot) bool {
    return arch_handle.onEngine(s.model.handle, s.model.config);
}

fn modelBwSpec(lm: anytype) metrics_mod.ModelBwSpec {
    const c = lm.config orelse return .{ .bytes_resident = lm.bytes_resident };
    const expert_bits_x16: u32 = switch (c.expert_layout) {
        .exl3_k4 => c.expert_quant_rate.n,
        .pair1_w12 => 36, // STQ pair1 (~2.0-2.4 bpw; calibrated to bytes_on_disk / bytes_resident)
        .mxfp4_split, .mxfp4_individual, .mxfp4_w123, .mxfp4_w12, .mxfp4_w12_ragged => 4 * 16 + 4,
        .fp8_individual => 8 * 16 + 4,
        .bf16_individual, .bf16_fused, .bf16_split => if (c.quant_bits == 0) 16 * 16 else 0,
        .quantized_split => 0,
    };
    const trunk_bits_x16: u32 = if (c.trunk_quant_rate) |r|
        r.n
    else if (c.fp8_block128_trunk)
        8 * 16 + 2
    else
        0;
    const loop_depth: u32 = if (c.loop.active) @max(c.loop.depth, 1) else 1;
    const loop_core_layers: u32 = if (c.loop.active and c.loop.core_end > c.loop.core_start)
        c.loop.core_end - c.loop.core_start
    else
        0;
    return .{
        .vocab_size = c.vocab_size,
        .hidden_size = c.hidden_size,
        .intermediate_size = c.intermediate_size,
        .num_hidden_layers = c.num_hidden_layers,
        .attn_layers = c.attnCacheLayerCount(),
        .num_attention_heads = c.num_attention_heads,
        .num_key_value_heads = c.num_key_value_heads,
        .head_dim = c.head_dim,
        .v_head_dim = c.v_head_dim,
        .mla_q_lora_rank = c.mla_q_lora_rank,
        .mla_kv_lora_rank = c.mla_kv_lora_rank,
        .mla_qk_nope_head_dim = c.mla_qk_nope_head_dim,
        .mla_qk_rope_head_dim = c.mla_qk_rope_head_dim,
        .mla_v_head_dim = c.mla_v_head_dim,
        .linear_num_key_heads = c.linear_num_key_heads,
        .linear_num_value_heads = c.linear_num_value_heads,
        .linear_key_head_dim = c.linear_key_head_dim,
        .linear_value_head_dim = c.linear_value_head_dim,
        .num_experts = c.num_experts,
        .num_experts_per_tok = c.num_experts_per_tok,
        .moe_layers = if (c.isMoe()) c.expertLayerCount() else 0,
        .moe_intermediate_size = c.moe_intermediate_size,
        .shared_expert_intermediate_size = c.shared_expert_intermediate_size,
        .expert_hidden = c.expert_hidden,
        .tie_word_embeddings = c.tie_word_embeddings,
        .quant_bits = c.quant_bits,
        .quant_group_size = c.quant_group_size,
        .quant_has_biases = c.quant_mode.hasBiases(),
        .expert_bits_x16 = expert_bits_x16,
        .trunk_bits_x16 = trunk_bits_x16,
        .bytes_resident = lm.bytes_resident,
        .bytes_on_disk = lm.bytes_on_disk orelse 0,
        .expert_streaming = c.expert_streaming,
        .loop_depth = loop_depth,
        .loop_core_layers = loop_core_layers,
    };
}

/// Record active weight bytes for one completed decode forward pass (serial or joined batch) of `rows` effective
/// tokens on `lm`. Dense weights are counted once per forward; MoE experts scale via `expectedDistinctExperts(rows)`.
pub fn noteForwardWeightBytes(sch: *Scheduler, lm: anytype, rows: u64) void {
    if (sch.metrics == null or rows == 0) return;
    const r: u32 = @intCast(@min(rows, std.math.maxInt(u32)));
    sch.tick_step_weight_bytes +|= metrics_mod.estimateStepWeightBytes(modelBwSpec(lm), r);
}

/// Fallback per-tick weight-byte estimator when no forward site called `noteForwardWeightBytes` (e.g. unit harnesses).
/// Attributes speculative tokens past the serial slots to the joined batch rather than capping joined rows to slot count.
pub fn estimateFallbackTickWeightBytes(specs: []const metrics_mod.ModelBwSpec, joined_raw: u32, emitted: u64) u64 {
    if (specs.len == 0 or emitted == 0) return 0;
    const joined: usize = @min(@as(usize, @intCast(joined_raw)), specs.len);
    var weight_bytes: u64 = 0;
    if (specs.len == 1) {
        const rows: u32 = @intCast(@min(emitted, std.math.maxInt(u32)));
        weight_bytes = metrics_mod.estimateStepWeightBytes(specs[0], rows);
    } else if (joined >= 2) {
        const serial: u64 = @intCast(specs.len - joined);
        const joined_rows: u32 = @intCast(@max(@as(u64, joined), @min(emitted -| serial, std.math.maxInt(u32))));
        weight_bytes +|= metrics_mod.estimateStepWeightBytes(specs[0], joined_rows);
        for (specs[joined..]) |sp| {
            weight_bytes +|= metrics_mod.estimateStepWeightBytes(sp, 1);
        }
    } else {
        const per_slot_rows: u32 = @intCast(@max(@as(u64, 1), @min(emitted / specs.len, std.math.maxInt(u32))));
        for (specs) |sp| {
            weight_bytes +|= metrics_mod.estimateStepWeightBytes(sp, per_slot_rows);
        }
    }
    return weight_bytes;
}

pub fn runDecodeTick(sch: *Scheduler, active: []*Slot) !void {
    if (active.len == 0) return;
    sch.beginTickJoined();
    // Reset only at the outer decode-step boundary so reentrant hosted narrow ticks (`runHostedNarrowTick` ->
    // `beginTickJoined`) preserve weight bytes already accumulated across the same `step_sw` wall window.
    sch.tick_step_weight_bytes = 0;
    defer sch.publishTickJoined();
    defer for (active) |s| s.clearEpochMoved();

    const m = sch.metrics;
    var step_sw = if (m != null) io_util.Stopwatch.init(sch.io) else undefined;
    const live_before: u64 = if (m) |mm| mm.generation_tokens_live.load() else 0;
    var kv_bytes_before: u64 = 0;
    var spec_buf: [sched_policy.MAX_BATCH_GROUP]metrics_mod.ModelBwSpec = undefined;
    const cap_n: usize = if (m != null) @min(active.len, spec_buf.len) else 0;
    if (m != null) {
        for (active[0..cap_n], 0..) |s, i| {
            spec_buf[i] = modelBwSpec(s.model);
            kv_bytes_before +|= scheduler_mod.slotStateBytes(s);
        }
    }

    try decodeTickRows(sch, active);

    if (m) |mm| {
        const emitted = mm.generation_tokens_live.load() -| live_before;
        if (emitted > 0 and cap_n > 0) {
            const step_ns = step_sw.read();
            const weight_bytes: u64 = if (sch.tick_step_weight_bytes > 0)
                sch.tick_step_weight_bytes
            else
                estimateFallbackTickWeightBytes(spec_buf[0..cap_n], sch.tick_joined_rows, emitted);
            mm.recordDecodeStep(weight_bytes, kv_bytes_before, step_ns);
        }
    }
}

/// `runDecodeTick` for rows of a tick that is already running (the planner's, over the rows it has left).
pub fn decodeTickRows(sch: *Scheduler, active: []*Slot) !void {
    if (active.len == 0) return;

    // Publish the live-token gauge after the whole tick (all decode work + any finishSlot calls) on every
    // return path: O(active), never per token. Finished slots are excluded, so the last slot's completion
    // drives the gauge to the total (live == total at rest).
    defer scheduler_mod.publishLiveTokens(sch.metrics, active);

    // Contention discipline for the spec cost model's kv term: it learns
    // from realized round times, and contention only ever ADDS time. Rather
    // than try to correct for it, a busy server simply stops sampling.
    for (active) |s| {
        s.enterEpoch(sch.work_epoch);
        s.setSpecCostSolo(active.len == 1);
    }

    // A planner's round, a head detached and a group's forward are their model's work: each side's slots are a tick
    // of their own, in that side's turn. No latch outlives the tick, whatever its exit.
    try arch_handle.perSide(*Slot, active, slotOnEngine, sch, runSideTick);
    try mlx.checkLatch();
}

/// One tick of the slots of one side: models on MLX (`own` false), or on the engine's own stream.
pub fn runSideTick(sch: *Scheduler, all: []*Slot, own: bool) anyerror!void {
    // MLX's command buffers are a model on MLX's; the engine commits its own.
    const buffers: ?mlx.DecodeBuffers = if (own) null else .begin();
    defer if (buffers) |b| b.end();

    // The slots the planner's tick did not take: the regular path's.
    var active = all;
    if (Planner.enabled()) {
        for (all) |slot| if (slot.decodeState()) |gen| {
            gen.mtp_planner_width = null;
            gen.mtp_planner_probe = false;
            gen.mtp_planner_recovering = false;
            if (slot.exec_phase == .decoding) {
                slot.exec_phase.decoding.planner_plain_transition = false;
                slot.exec_phase.decoding.planner_force_plain = false;
            }
        };
        active = all[mtp_tick.runPlannerTicks(sch, all)..];
        // A slot the planner owns and did not take decodes plain this tick, not in a round of its own.
        for (active) |slot| {
            if (slot.exec_phase == .decoding) slot.exec_phase.decoding.planner_last_group_sig = 0;
            if (slot.decodeState()) |gen| {
                if (gen.mtp_planner_owned) slot.setPlannerForcePlain(true);
            }
        }
        if (active.len == 0) return;
    }
    defer if (Planner.enabled()) for (active) |slot| {
        slot.setPlannerForcePlain(false);
        if (slot.decodeState()) |gen| gen.mtp_planner_pending = false;
    };

    // Phase 3 gate: at len==1, route to legacy single-slot path. Bit-identical
    // to pre-Phase-2 behavior including PLD/drafter speculative decoding.
    // Phase A7 test hook: `SUSHI_FORCE_BATCHED=1` bypasses the gate so the
    // byte-equivalence test can run the batched kernel at active.len==1 and
    // assert it matches the single-slot path token-for-token.
    if (active.len == 1 and !sch.force_batched) {
        tickUnit(active[0..1], runSingleDecodeTick(sch, active[0]), "[scheduler] a row");
        return;
    }

    // active.len >= 2 (or force_batched at len==1): split into batchable +
    // non-batchable. Batchable slots share one `forwardBatchedDecode` call.
    // Non-batchable (slots running PLD/drafter or grammar-constrained) fall
    // back to legacy single-slot decode this tick.
    //
    // Plan 05 Phase D: batched decode requires all participating slots to
    // share a transformer. We partition `batchable` by `slot.model` and
    // emit one batched call per model. The non-batchable bucket doesn't
    // care — each slot runs against its own `slot.model.handle`.
    var batchable_buf: [sched_policy.MAX_BATCH_GROUP]*Slot = undefined;
    var batchable_n: usize = 0;
    defer for (batchable_buf[0..batchable_n]) |s| s.setMtpPlainTick(false);
    var mtp_buf: [sched_policy.MAX_BATCH_GROUP]*Slot = undefined;
    var mtp_n: usize = 0;
    var rows_buf: [sched_policy.MAX_BATCH_GROUP]*Slot = undefined;
    var rows_n: usize = 0;
    for (active) |s| {
        const why = sch.batchVerdict(s);
        switch (sched_policy.bucketOf(why, sched.tickClass(s), .{ .batch = batchable_n, .mtp = mtp_n, .rows = rows_n })) {
            .batch => {
                batchable_buf[batchable_n] = s;
                batchable_n += 1;
            },
            .mtp => {
                mtp_buf[mtp_n] = s;
                mtp_n += 1;
            },
            .rows => {
                rows_buf[rows_n] = s;
                rows_n += 1;
            },
            .serial => {
                // legacy single-slot for spec / grammar / overflow
                slot_admission.noteSerial(sch, s, why);
                tickUnit((&s)[0..1], runSingleDecodeTick(sch, s), "[scheduler] a serial row");
            },
        }
    }
    // A crowded MTP group (measured past 3 slots on the 27B) beats its sub-grouped verify
    // rounds with ONE plain batched tick; those slots keep their head resumable by
    // capturing the hidden the tick forwards (`mtp_plain_tick`).
    var mtp_group_n: usize = 0;
    {
        sched_policy.sortByModel(*Slot, mtp_buf[0..mtp_n]);
        var i: usize = 0;
        while (i < mtp_n) {
            const j = sched_policy.modelRunEnd(*Slot, mtp_buf[0..mtp_n], i);
            if (sched_policy.crowdFits(j - i, mtp_tick.mtpCrowdThresholdFor(mtp_buf[i]), batchable_n) and !mtp_tick.anyPenalised(mtp_buf[i..j])) {
                for (mtp_buf[i..j]) |slot| {
                    const gen = slot.decodeState().?;
                    spec_dispatch.detachForPlainBatch(gen, slot.allocator, true) catch |e| {
                        failTick(&.{slot}, e, "[mtp]");
                        continue;
                    };
                    gen.mtp_group_cap = 0;
                    slot.setMtpPlainTick(true);
                    batchable_buf[batchable_n] = slot;
                    batchable_n += 1;
                }
            } else {
                for (mtp_buf[i..j]) |slot| {
                    mtp_buf[mtp_group_n] = slot;
                    mtp_group_n += 1;
                }
            }
            i = j;
        }
    }
    if (mtp_group_n > 0) {
        timeline.registerMainThread();
        const prev_mtp_pp = mlx.engine.setPassPhase(.{
            .kind = if (mtp_group_n > 1) .decode_verify_mixed else .mtp_verify,
            .active_slots = @intCast(@min(mtp_group_n, std.math.maxInt(u16))),
            .total_rows = @intCast(@min(mtp_group_n, std.math.maxInt(u16))),
        });
        defer _ = mlx.engine.setPassPhase(prev_mtp_pp);
        mtp_tick.runMtpGroups(sch, mtp_buf[0..mtp_group_n]);
    }
    // A DFlash2 GLM slot in company decodes as a plain row of the grouped tick (a row for another
    // request beats a draft row, glm5-arch#concurrency); alone it drafts.
    for (rows_buf[0..rows_n]) |slot| {
        if (sched.rowsInCompany(slot, rows_buf[0..rows_n], batchable_buf[0..batchable_n]) and batchable_n < batchable_buf.len) {
            batchable_buf[batchable_n] = slot;
            batchable_n += 1;
        } else tickUnit((&slot)[0..1], runSingleDecodeTick(sch, slot), "[scheduler] a row");
    }
    if (batchable_n == 0) return;

    // Group batchable slots by model pointer (in-place partition by sort).
    // The order of slots within a model doesn't matter for batched decode;
    // we only need contiguous runs per model.
    sched_policy.sortByModel(*Slot, batchable_buf[0..batchable_n]);

    var start: usize = 0;
    while (start < batchable_n) {
        const end = sched_policy.modelRunEnd(*Slot, batchable_buf[0..batchable_n], start);
        var group = batchable_buf[start..end];
        const row_cap = sched_policy.rowsKept(group.len, group[0].facts.row_cap);
        if (group.len > row_cap) {
            for (group[row_cap..]) |s| {
                s.setMtpPlainTick(false);
                slot_admission.noteSerial(sch, s, .row_cap);
                tickUnit((&s)[0..1], runSingleDecodeTick(sch, s), "[scheduler] a row past the group's cap");
            }
            group = group[0..row_cap];
        }
        // One predicate for both halves of the pad-waste change: the kv-length rule and the sort.
        const gate_batch_kv_len = group[0].facts.long_ctx;
        // Per-row attention reads each slot's own cache: nothing pads.
        const pads = group[0].facts.pads_batch;
        // Cap the group by padding waste: the batched kernel pads every slot's
        // KV to the longest in the group, so one long-context stream would make
        // its short neighbours build a tensor orders of magnitude bigger than
        // they need. Sort ascending by kv_len and let `batchedKvKeepCount` say
        // how many still fit; the tail decodes serially this tick.
        if (pads and group.len >= 2) {
            var kv_lens: [sched_policy.MAX_BATCH_GROUP]u32 = undefined;
            const keep = slot_admission.padWasteKeepCount(group, gate_batch_kv_len, &kv_lens);
            if (keep < group.len) {
                if (!kv_skew_split_logged) {
                    kv_skew_split_logged = true;
                    log.info("[batched] pad-waste cap: kept {d} of {d} slots (waste {d:.2}x, kv_len {d}..{d}), rest serial\n", .{
                        keep,
                        group.len,
                        sched_policy.batchedPadWaste(kv_lens[0..group.len]),
                        kv_lens[0],
                        kv_lens[group.len - 1],
                    });
                }
                for (group[keep..]) |s| {
                    s.setMtpPlainTick(false);
                    slot_admission.noteSerial(sch, s, .pad_waste);
                    tickUnit((&s)[0..1], runSingleDecodeTick(sch, s), "[scheduler] a row past the pad-waste cap");
                }
                group = group[0..keep];
            }
        }
        // Honor force_batched even when only one slot is batchable so the
        // test hook actually exercises forwardBatchedDecode at N=1.
        if (group.len >= 2 or (sch.force_batched and group.len == 1)) {
            timeline.registerMainThread();
            const g_n: u16 = @intCast(@min(group.len, std.math.maxInt(u16)));
            const prev_dec_pp = mlx.engine.setPassPhase(.{ .kind = .decode, .active_slots = g_n, .total_rows = g_n });
            defer _ = mlx.engine.setPassPhase(prev_dec_pp);
            tickUnit(group, runBatchedDecodeTick(sch, group), "[batched] a joined group");
        } else if (group.len == 1) {
            timeline.registerMainThread();
            const prev_dec_pp = mlx.engine.setPassPhase(.{ .kind = .decode, .active_slots = 1, .total_rows = 1 });
            defer _ = mlx.engine.setPassPhase(prev_dec_pp);
            group[0].setMtpPlainTick(false);
            tickUnit(group, runSingleDecodeTick(sch, group[0]), "[scheduler] a row");
        }
        start = end;
    }
}

pub fn finishWithDecision(sch: *Scheduler, slot: *Slot, d: token_sink.FinishDecision) void {
    if (d.details) |details| slot.finish_details = details;
    if (d.trim_start) |trim| slot.loop_trim_start = trim;
    if (d.stop_path.len > 0) slot.setStopPath(d.stop_path);
    slot_outcome.finishSlot(sch, slot, d.reason);
}

pub fn applyEmitOutcome(sch: *Scheduler, slot: *Slot, outcome: token_sink.EmitOutcome) bool {
    switch (outcome) {
        .continue_gen => return false,
        .finish => |d| {
            finishWithDecision(sch, slot, d);
            return true;
        },
    }
}

pub fn publishSpeculativeBlock(sch: *Scheduler, slot: *Slot, gen: *Generator, tokens: []const u32) void {
    var target = slot.sinkTarget();
    _ = applyEmitOutcome(sch, slot, token_sink.emitBlock(&target, gen, tokens));
}

pub fn publishSpeculativeResult(sch: *Scheduler, slot: *Slot, gen: *Generator, result: ?Generator.DrafterStepResult) void {
    var target = slot.sinkTarget();
    _ = applyEmitOutcome(sch, slot, token_sink.emitSpeculativeResult(&target, gen, result));
}

pub fn checkDispatchStop(sch: *Scheduler, slot: *Slot, gen: *Generator) !bool {
    var target = slot.sinkTarget();
    return applyEmitOutcome(sch, slot, try token_sink.checkDispatchStop(&target, gen));
}

/// Every single-slot decode tick funnels through here, so a decode-time MLX failure is
/// attributed to the slot whose forward raised it instead of the next request's prefill.
/// The repetition-loop and thinking-budget guard every decode tick runs first. True = the slot is finished or spent.
pub fn loopGuardTick(sch: *Scheduler, slot: *Slot, gen: *Generator) !bool {
    const tok0: u32 = slot.completion_tokens;
    defer {
        const delta: u64 = slot.completion_tokens -| tok0;
        if (delta > 0) noteForwardWeightBytes(sch, slot.model, delta);
    }
    var target = slot.sinkTarget();
    switch (try token_sink.runLoopGuards(&target, gen, sch.in_hosted_tick, sch.services.thinking, sch.services.spec)) {
        .proceed => return false,
        .spent => return true,
        .finish => |d| {
            finishWithDecision(sch, slot, d);
            return true;
        },
    }
}

/// Drive one Generator step (regular / DFlash / MTP) and push emitted
/// tokens into the slot's output ring. Mirrors the existing
/// `StreamingTokenStream` adapter contract: 0..N tokens per call, with EOS
/// stopping the slot but NOT being emitted.
pub fn runSingleDecodeTick(sch: *Scheduler, slot: *Slot) !void {
    return runSingleTick(sch, slot, .run);
}

pub fn runSingleTick(sch: *Scheduler, slot: *Slot, guards: Guards) !void {
    const turn = arch_handle.turnFor(slot.model.handle, slot.model.config);
    defer turn.end();
    var inner_err: ?anyerror = null;
    runSingleDecodeTickInner(sch, slot, guards) catch |e| switch (e) {
        // A reasoning-protocol dead end is this request's failure; the tick
        // error path would fail every active slot.
        error.NoValidProtocolToken, error.InvalidProtocolTransition, error.InvalidProtocolPayload => {
            log.err("[grammar] reasoning protocol failed ({s}); failing this request only req={d}\n", .{ @errorName(e), slot.request_id });
            slot.markError(@errorName(e));
        },
        else => inner_err = e,
    };
    mlx.checkErrorDecode() catch |mlx_err| {
        log.err("[scheduler] decode aborted: MLX failure mid-generation ({s}) — failing this request, the server keeps serving req={d}\n", .{ @errorName(mlx_err), slot.request_id });
        slot.markError(@errorName(mlx_err));
        if (mlx.engine.recoverTickState()) |recovered| log.warn("[engine] recovered {s} after MLX decode failure\n", .{recovered});
        return;
    };
    if (inner_err) |e| return e;
}

fn runSingleDecodeTickInner(sch: *Scheduler, slot: *Slot, guards: Guards) !void {
    const gen = slot.decodeState() orelse {
        slot.markError("no_generator");
        return;
    };

    if (guards == .run and try loopGuardTick(sch, slot, gen)) return;
    const tok0: u32 = slot.completion_tokens;
    defer {
        const delta: u64 = slot.completion_tokens -| tok0;
        if (delta > 0) noteForwardWeightBytes(sch, slot.model, delta);
    }
    if (Planner.enabled() and slot.plannerForcePlain()) {
        gen.mtp_hidden_stale = true;
    }
    if (slot.model.handle) |h| try arch_handle.releaseGroup(arch_handle.trunk(h), &slot.ctx);

    // NOTE: no `!gen.spec_disabled_runtime` short-circuit here — the
    // paradigm runners handle the disabled fallback internally.
    const paradigm = spec_dispatch.tickParadigm(
        slot.enable_mtp,
        slot.enable_drafter,
        gen,
        Planner.enabled() and slot.plannerForcePlain(),
    );
    if (paradigm != .none) {
        const result = try spec_dispatch.soloStep(paradigm, gen, slot.allocator);
        defer if (result) |r| slot.allocator.free(r.tokens);
        publishSpeculativeResult(sch, slot, gen, result);
        if (paradigm == .parallel_block) {
            if (result) |r| sched.afterSpecBlock(slot, gen, r.tokens);
        }
        return;
    }

    // Regular path. A request that never armed MTP teaches the round-cost table what a plain
    // serial token costs; `observeSerialTick` owns the drop rules and `serialCellWanted`.
    const tick_on = generate_mod.tickUbenchArmed();
    var tick_sw = if (tick_on) io_util.Stopwatch.init(sch.io) else undefined;
    const tok_opt = try gen.next(slot.allocator);
    const next_ns: u64 = if (tick_on) tick_sw.read() else 0;
    var target = slot.sinkTarget();
    _ = applyEmitOutcome(sch, slot, token_sink.emitSerialToken(&target, gen, tok_opt, Planner.enabled() and slot.plannerForcePlain(), sch.services.spec));
    if (tok_opt != null and tick_on) {
        const rest_ns = tick_sw.read() - next_ns;
        log.info("[tick-ubench] sched next={d:.3} ms rest={d:.3} ms\n", .{
            @as(f64, @floatFromInt(next_ns)) / 1e6,
            @as(f64, @floatFromInt(rest_ns)) / 1e6,
        });
    }
}

/// One joined tick of `active`. A group the filter leaves narrower than its arch's joined width ticks its one
/// survivor as a single row, outside the batched turn.
pub fn runBatchedDecodeTick(sch: *Scheduler, active: []*Slot) !void {
    if (try runJoinedRows(sch, active)) |alone| {
        tickUnit((&alone)[0..1], runSingleTick(sch, alone, .done), "[batched] a row its group left alone");
    }
}

fn runJoinedRows(sch: *Scheduler, active: []*Slot) !?*Slot {
    const turn = arch_handle.turnFor(active[0].model.handle, active[0].model.config);
    defer turn.end();
    var inner_err: ?anyerror = null;
    var alone: ?*Slot = null;
    if (runBatchedDecodeTickInner(sch, active)) |row| alone = row else |e| inner_err = e;
    mlx.checkErrorDecode() catch |mlx_err| {
        log.err("[scheduler] batched decode aborted: MLX failure ({s}) — failing all {d} slots in the group\n", .{ @errorName(mlx_err), active.len });
        for (active) |s| s.markError(@errorName(mlx_err));
        if (mlx.engine.recoverTickState()) |recovered| log.warn("[engine] recovered {s} after MLX batched decode failure\n", .{recovered});
        return null;
    };
    if (inner_err) |e| return e;
    return alone;
}

/// The slots a plain batched tick forwards, in `live`: each past the per-tick guards every decode
/// path runs (loop stop, thinking budget), drained of its pipeline state, the ones that finish
/// or spend their tick left out.
pub fn batchedTickRows(sch: *Scheduler, active: []*Slot, live: []*Slot) !usize {
    const drained = try drainTickRows(sch, active, live);
    var pads: [sched_policy.MAX_BATCH_GROUP]u32 = undefined;
    return try entryStopRows(sch, live[0..drained], &pads);
}

/// The first half of `batchedTickRows`: the guards and the drain, the rows that end there left out.
fn drainTickRows(sch: *Scheduler, active: []*Slot, live: []*Slot) !usize {
    var live_n: usize = 0;
    for (active) |slot| {
        const gen = slot.decodeState() orelse {
            slot.markError("no_generator");
            continue;
        };
        if (try loopGuardTick(sch, slot, gen)) continue;
        if (gen.pending != null) {
            const emitted = gen.drainPipelineForBatch(slot.allocator) catch |err| {
                failTick(&.{slot}, err, "[batched]");
                continue;
            };
            var target = slot.sinkTarget();
            if (applyEmitOutcome(sch, slot, token_sink.emitPipelineDrain(&target, gen, emitted))) continue;
        }
        live[live_n] = slot;
        live_n += 1;
    }
    return live_n;
}

/// The second half of `batchedTickRows`: a drain sampled a NEW pending token, which needs the same accounting as a
/// token carried from a previous batch. Compacts `rows` to the ones that go on; `pads` takes each one's pad run from
/// before its count, so a row that then ticks alone can be counted again by its own path.
fn entryStopRows(sch: *Scheduler, rows: []*Slot, pads: []u32) !usize {
    var kept: usize = 0;
    for (rows) |slot| {
        const gen = slot.decodeState().?;
        const pad = gen.consecutive_pad;
        var target = slot.sinkTarget();
        if (applyEmitOutcome(sch, slot, try token_sink.checkBatchEntryStop(&target, gen))) continue;
        rows[kept] = slot;
        pads[kept] = pad;
        kept += 1;
    }
    return kept;
}

/// The rows of a joined tick of `active` after the filter, in `live`, against the narrowest forward the arch runs
/// (`width_min`, one or two): a row left alone ticks as a single slot, which runs the guards and counts its pending
/// token itself, so this leaves neither of them run.
fn joinedTickRows(sch: *Scheduler, active: []*Slot, live: []*Slot, width_min: usize) !JoinedRows {
    std.debug.assert(width_min >= 1 and width_min <= 2);
    const drained = try drainTickRows(sch, active, live);
    var pads: [sched_policy.MAX_BATCH_GROUP]u32 = undefined;
    const kept = if (drained >= width_min) try entryStopRows(sch, live[0..drained], &pads) else drained;
    if (kept >= width_min) return .{ .joined = kept };
    if (kept == 0) return .none;
    if (drained >= width_min) live[0].decodeState().?.consecutive_pad = pads[0];
    return .{ .alone = live[0] };
}

/// A GDN group with a slot that has no recurrent state yet cannot merge: it decodes serially this
/// tick (skipping would advance nothing, so a group that never becomes ready would spin). Decided
/// before `batchedTickRows` so a slot's pending token is stop-checked on exactly one path.
pub fn serialFallback(sch: *Scheduler, xfm: *const Trunk, active: []*Slot, comptime serial: anytype) !bool {
    const all_ready = for (active) |s| {
        const gen = s.decodeState() orelse continue;
        if (!sched.readyToBatch(xfm, &gen.ctx)) break false;
    } else true;
    if (all_ready) return false;
    for (active) |s| s.setMtpPlainTick(false);
    for (active) |s| try serial(sch, s);
    return true;
}

pub fn runBatchedDecodeTickInner(sch: *Scheduler, active: []*Slot) !?*Slot {
    const N = active.len;
    if (N == 0) return null;
    defer for (active) |s| {
        s.setMtpPlainTick(false);
        s.setFusedSample(null);
    };
    const allocator = sch.allocator;

    // Phase D: all batched slots must share the same model — the caller
    // (`runDecodeTick`) partitions by `slot.model` before dispatching here.
    // The first slot's transformer is authoritative; debug-assert the rest
    // match to surface partitioning bugs early.
    const xfm_ptr: *Trunk = arch_handle.trunk(active[0].model.handle.?);
    if (std.debug.runtime_safety) {
        for (active) |s| std.debug.assert(arch_handle.trunk(s.model.handle.?) == xfm_ptr);
    }

    if (try serialFallback(sch, xfm_ptr, active, runSingleDecodeTick)) return null;

    const observe_plain = Planner.enabled() and sched.plannerObservesPlainRows(xfm_ptr) and N <= Planner.MAX_ROWS;
    var price_watch = io_util.Stopwatch.init(active[0].io);
    var price_key: group_cost_mod.GroupShape = .{};
    var price_clean = observe_plain;
    if (observe_plain) {
        const zeros: [Planner.MAX_ROWS]u8 = @splat(0);
        price_key = mtp_tick.plannerShape(active, zeros[0..N]);
        xfm_ptr.spec.cost_trace = .{ .active = true };
        for (active) |slot| {
            const gen = slot.decodeState().?;
            const plain_tr = if (slot.decodingPhase()) |d| d.planner_plain_transition else false;
            if (gen.pending != null or plain_tr or slot.mtpPlainTick() or gen.epoch_moved) price_clean = false;
        }
    }
    defer if (observe_plain) {
        xfm_ptr.spec.cost_trace.active = false;
    };

    // Legacy→batched transition: a slot arriving from a legacy single-slot
    // tick (or fresh from prefill) carries lazy pipeline state — a lookahead
    // token ALREADY FORWARDED into its KV cache plus `pending.logits` for
    // the position after it. Consume that state via `drainPipelineForBatch`.
    if (N > sched_policy.MAX_BATCH_GROUP) return error.BatchGroupTooWide;
    var live_buf: [sched_policy.MAX_BATCH_GROUP]*Slot = undefined;
    const live = live_buf[0..N];
    // The width the arch's joined forward runs is its own: a group the filter leaves narrower ticks its row alone.
    const tick_rows = try joinedTickRows(sch, active, live, if (sch.force_batched) 1 else sched.joinedRowsMin(xfm_ptr));
    const live_n = switch (tick_rows) {
        .none => return null,
        .alone => |slot| return slot,
        .joined => |n| n,
    };
    var batch = live[0..live_n];

    // Build inputs.
    var next_tokens_buf: [sched_policy.MAX_BATCH_GROUP]u32 = undefined;
    const next_tokens = next_tokens_buf[0..live_n];
    var ctxs_buf: [sched_policy.MAX_BATCH_GROUP]*ForwardCtx = undefined;
    const ctxs = ctxs_buf[0..live_n];
    var rope_offsets_buf: [sched_policy.MAX_BATCH_GROUP]u32 = undefined;
    const rope_offsets = rope_offsets_buf[0..live_n];

    for (batch, 0..) |slot, i| {
        const gen = slot.decodeState().?;
        next_tokens[i] = gen.next_token_id;
        ctxs[i] = &gen.ctx;
    }

    // The arch names the kernel the group takes; a slot that has not prefilled yet carries no recurrent state to
    // merge, so that tick stays serial rather than merging a wrong width.
    const arm_ready = sched.batchArm(xfm_ptr, ctxs);
    // Position source is per PATH: a GDN trunk positions from the slot's `moe_seq_offset` -- `KVCache.step` only
    // advances on layer 0, which is a linear layer there, so it reads 0 forever and every batched token was
    // roped at position 0.
    for (batch, 0..) |slot, i| rope_offsets[i] = @intCast(if (arm_ready != null and arm_ready.?.moe_positions) slot.moe_seq_offset else slot.cache.step);
    var want_hidden = false;
    for (batch) |slot| {
        const plain_tick = slot.mtpPlainTick();
        want_hidden = want_hidden or plain_tick;
        if (Planner.enabled() and slot.decodeState().?.mtp_planner_owned) {
            const gen = slot.decodeState().?;
            if (plain_tick) gen.mtp_planner_prime_ticks += 1 else {
                gen.mtp_hidden_stale = true;
                gen.mtp_planner_plain_ticks += 1;
            }
        }
    }
    var hidden_rows: ?[]mlx.mlx_array = null;
    defer if (hidden_rows) |rows| {
        for (rows) |a| _ = mlx.mlx_array_free(a);
        allocator.free(rows);
    };
    const arm = arm_ready orelse return error.NoBatchedKernel;
    for (batch) |s| s.setFusedSample(null);
    // Snapshot slots & token counts before `batchedForward`: grouped speculative arches (DSpark / Mistral 5 MTP)
    // publish verified tokens inside `batchedForward` and shrink `batch` to remaining plain slots.
    var pre_slots: [sched_policy.MAX_BATCH_GROUP]*Slot = undefined;
    var tok0: [sched_policy.MAX_BATCH_GROUP]u32 = undefined;
    const pre_n: usize = @min(batch.len, pre_slots.len);
    for (batch[0..pre_n], 0..) |s, i| {
        pre_slots[i] = s;
        tok0[i] = s.completion_tokens;
    }
    const batch_model = batch[0].model;
    var forward_ran = false;
    defer if (forward_ran) {
        var delta: u64 = 0;
        for (pre_slots[0..pre_n], 0..) |s, i| delta +|= s.completion_tokens -| tok0[i];
        // Scale by effective accepted tokens (floored at `pre_n`), matching `runSingleDecodeTickInner` so
        // Zipfian MoE estimates stay consistent across c=1 and c>=2 without crediting rejected drafts.
        noteForwardWeightBytes(sch, batch_model, @max(delta, @as(u64, pre_n)));
    };
    sch.noteJoinedForward(batch.len);
    var tick_watch = io_util.Stopwatch.init(active[0].io);
    const logits_arr = try sched.batchedForward(sch, allocator, xfm_ptr, &batch, next_tokens, ctxs, rope_offsets, arm, if (want_hidden) &hidden_rows else null);
    forward_ran = true;
    defer {
        for (logits_arr) |a| _ = mlx.mlx_array_free(a);
        allocator.free(logits_arr);
    }
    if (hidden_rows) |rows| {
        for (batch, 0..) |slot, i| {
            if (!slot.mtpPlainTick()) continue;
            slot.setMtpPlainTick(false);
            const gen = slot.decodeState().?;
            if (gen.has_last_hidden) _ = mlx.mlx_array_free(gen.last_hidden);
            gen.last_hidden = rows[i];
            rows[i] = mlx.mlx_array_new();
            gen.has_last_hidden = true;
            if (Planner.enabled()) gen.mtp_hidden_stale = false;
        }
    }
    for (batch) |slot| slot.setMtpPlainTick(false);
    // The batched forward advances only its scratch offset; each slot's own
    // position moves here so a slot leaving the batch resumes serial from
    // the right place (qwen4's QSA reads it for kv length + tail rule).
    if (arm.advances_offset) {
        for (batch) |slot| slot.moe_seq_offset += 1;
    }

    // `gen.sampling`, not `slot.sampling`: the Generator's copy passed
    // the initWithOptions chokepoint and carries the model's
    // reserved-token suppression mask; the slot's copy is the raw
    // request params.
    var sample_params: [sched_policy.MAX_BATCH_GROUP]sampler.SamplingParams = undefined;
    var sample_rows: [sched_policy.MAX_BATCH_GROUP]mlx.mlx_array = undefined;
    var sample_ids: [sched_policy.MAX_BATCH_GROUP]i32 = undefined;
    std.debug.assert(batch.len == logits_arr.len);
    std.debug.assert(batch.len <= sample_params.len);
    {
        var gens: [sched_policy.MAX_BATCH_GROUP]*Generator = undefined;
        var unfused_idx: [sched_policy.MAX_BATCH_GROUP]usize = undefined;
        var unfused_n: usize = 0;
        for (batch, 0..) |slot, i| {
            if (slot.takeFusedSample()) |tok| {
                sample_ids[i] = tok;
                slot.decodeState().?.sampling.draw +%= 1;
                continue;
            }
            const gen = slot.decodeState().?;
            gens[unfused_n] = gen;
            sample_params[unfused_n] = gen.sampling;
            sample_rows[unfused_n] = logits_arr[i];
            unfused_idx[unfused_n] = i;
            unfused_n += 1;
        }
        if (unfused_n > 0) {
            var unfused_ids: [sched_policy.MAX_BATCH_GROUP]i32 = undefined;
            // An arch that plans its samples draws each row through its own request's root; every other load samples the
            // rows as one batch.
            const planned = try sched.sampleJoinedRows(xfm_ptr, gens[0..unfused_n], sample_rows[0..unfused_n], sample_params[0..unfused_n], unfused_ids[0..unfused_n]);
            if (!planned) {
                try sampler.sampleRows(unfused_ids[0..unfused_n], sample_rows[0..unfused_n], sample_params[0..unfused_n], xfm_ptr.s);
            }
            for (0..unfused_n) |ui| {
                const i = unfused_idx[ui];
                sample_ids[i] = unfused_ids[ui];
                batch[i].decodeState().?.sampling.draw = sample_params[ui].draw;
            }
        }
    }

    // Sample per slot, emit prev id, set new next_token_id.
    for (batch, 0..) |slot, i| {
        const gen = slot.decodeState().?;
        const act = batchedTickAction(slot.cancelled.load(.acquire));
        const sampled: ?i32 = if (act.publish) sample_ids[i] else null;

        const emit = gen.next_token_id;
        gen.generated_ids.append(slot.allocator, emit) catch |err| {
            slot.markError(@errorName(err));
            continue;
        };
        gen.advanceStep(1);
        // The tick forwarded `emit` and nothing past it: the trunk stands right behind the committed tokens.
        if (gen.end_point_armed) gen.trunk_stands_at = if (arm.moe_positions) gen.ctx.moe_seq_offset.* else gen.ctx.cache.step;
        var target = slot.sinkTarget();
        if (applyEmitOutcome(sch, slot, token_sink.emitBatchedRow(&target, gen, emit, sampled))) continue;
    }
    sched.observeBatchedTick(xfm_ptr, tick_watch.read());
    if (price_clean and live_n == N) {
        for (batch) |slot| {
            if (slot.state != .decoding or slot.cancelled.load(.acquire)) return null;
        }
        price_key.attention = xfm_ptr.spec.cost_trace.attention;
        price_key.moe = xfm_ptr.spec.cost_trace.moe;
        const emitted: [Planner.MAX_ROWS]u32 = @splat(1);
        const ms = @as(f32, @floatFromInt(price_watch.read())) / std.time.ns_per_ms;
        _ = xfm_ptr.spec.group_size_cost.observe(N, ms, xfm_ptr.spec.mtp_group_cost.shape_seq);
        _ = xfm_ptr.spec.mtp_group_cost.observeShape(price_key, ms, emitted[0..N], .round);
    }
    for (batch) |slot| slot.clearEpochMoved();
    return null;
}
