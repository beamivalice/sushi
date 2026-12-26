//! DeepSeek-V4.1 as the scheduler sees it: a streamed load runs one request at a time over a decode state its slot
//! request holds while it runs and the model parks between requests; a fully resident load joins its slots' requests as
//! rows of one decode forward, each over a state of its own. Restore points always go to SSD, and a thought point is
//! written behind a DSpark round.
const std = @import("std");
const testTrunk = @import("../test_support.zig").testTrunk;
const mlx = @import("../tensor.zig");
const model = @import("../model.zig");
const transformer = @import("../trunk.zig");
const prefix_cache = @import("../prefix_cache_client.zig");
const prefix_arch = @import("../arch/prefix.zig");
const generate = @import("../generate.zig");
const sched = @import("../arch/sched_types.zig");
const group_policy = @import("../group_spec_policy.zig");
const group_sched = @import("../group_sched.zig");
const dsv41_prefix = @import("dsv41_prefix.zig");
const dsv41_borrow = @import("dsv41_borrow.zig");
const thought_point = @import("dsv41_thought_point.zig");
const dsv41_config = @import("dsv41_config.zig");
const dsv41_loop = @import("dsv41_loop.zig");
const dsv41_model = @import("dsv41_forward_call.zig");
const dsv41_forward = @import("dsv41_forward_call.zig");
const dsv41_snapshot = @import("dsv41_forward_call.zig");
const dsv41_state = @import("dsv41_state.zig");
const dsv41_serving = @import("dsv41_serving.zig");
const log = @import("../log.zig");
const dsv41_plan = @import("dsv41_kld_aux_call.zig");

const Slot = sched.SlotView;
const LoadedView = sched.LoadedView;
const PublishCtx = sched.PublishCtx;
const BatchCtx = sched.BatchCtx;
const Trunk = transformer.Trunk;
const ForwardCtx = transformer.ForwardCtx;
const Generator = generate.Generator;
const ModelConfig = model.ModelConfig;

pub fn facts(config: *const ModelConfig) sched.Facts {
    _ = config;
    return .{ .always_write_through = true };
}

/// Single-request streamed DSv4.1 loads (`--max-concurrent 1`) stay 1-row (`serves_rows = false`) so they avoid
/// exact-arm overhead on 1-row SIMD GEMV, grouped-DSpark warmup, and extra host-ring arena.
pub const single_request_streamed_one_row: bool = true;

pub const coolerRows = @import("dsv41_bill.zig").coolerRows;

/// The rows the load joins; 1 for a streamed load.
fn joinedRows(config: *const ModelConfig) usize {
    return coolerRows(config).rows;
}

pub fn batches(config: *const ModelConfig) bool {
    return joinedRows(config) > 1;
}

pub fn allowsHostedNarrow(slot: *const sched.SlotConstView) bool {
    const xfm = slot.model.trunk orelse return false;
    const m = dsv41_state.modelOf(xfm) orelse return false;
    const p = m.plans orelse return false;
    return group_sched.allowsHostedNarrow(slot, p.host.narrow_arena != null, true, dsv41_plan.groupPlanned(m), dsv41_plan.groupVerifyMax(m));
}

pub fn sampleJoinedRows(
    xfm: *Trunk,
    gens: []const *Generator,
    rows: []const mlx.mlx_array,
    params: []@import("../sampler.zig").SamplingParams,
    out: []i32,
) !bool {
    const m = dsv41_state.modelOf(xfm) orelse return false;
    const p = m.plans orelse return false;
    return @import("../arch/sample_rows.zig").sampleJoinedRows(xfm, &p.sample, 0, gens, rows, params, out);
}

/// Compile-time capacity of concurrent request slots (decoupled from the grouped DSpark verify
/// ceiling); the live admission is `joinedSlotsCap()` below, hardware-gated at 64 on NAX / 16 on SIMD.
pub const max_concurrent_slots: usize = @import("dsv41_store.zig").max_joined_slots;

/// Live hardware ceiling on concurrent joined decode slots for this GPU: 64 with matrix units, 16 on
/// the SIMD arm. `B=17..64` joined ticks admit only where `joinedSlotsCap() >= B`.
fn joinedSlotsCap() usize {
    return @import("dsv41_store.zig").joinedSlotsCap();
}

pub fn rowCap(config: *const ModelConfig) ?usize {
    return group_sched.rowCapFrom(@min(joinedRows(config), joinedSlotsCap()));
}

pub fn modelBatches(xfm: *const Trunk) bool {
    const m = dsv41_state.modelOf(xfm) orelse return false;
    return m.serves_rows;
}

const packed_prefill = @import("dsv41_forward_call.zig");

pub const packedMaxTokens = packed_prefill.packedMaxTokens;
pub const forwardPrefillRows = packed_prefill.forwardPrefillRows;

pub fn packedPrefillEligible(slot: *const sched.SlotConstView) bool {
    const xfm = slot.model.trunk orelse return false;
    if (!packed_prefill.supported(xfm)) return false;
    if (slot.cancelled.load(.acquire) or slot.cached_tokens != 0 or slot.cache.step != 0) return false;
    if (slot.has_vision_embeddings or slot.has_deferred_media or slot.media_start != null or
        slot.media_chain.len != 0 or slot.mrope_pos != null or slot.top_logprobs != null) return false;
    if (slot.prefill_driver_started or slot.prefill_hot_matched) return false;
    const req = if (slot.request.*) |*r| r.asConst(.dsv41, dsv41_model.Request) orelse return false else return false;
    if (req.ablation != null) return false;
    const limit = @min(packedMaxTokens(xfm), @import("../prefill_job.zig").PACKED_GROUP_MAX_TAIL);
    return slot.full_prompt.len > 0 and slot.full_prompt.len <= limit;
}

/// Each row's attention reads its own request's state: nothing pads.
pub fn padsBatch(config: *const ModelConfig) bool {
    return joinedRows(config) <= 1;
}

/// Two or more DeepSeek slots decoding together join into one tick: when DSpark is active, `group_sched` runs batched
/// DSpark drafting + joined multi-row verify across the group instead of serializing one slot at a time.
pub const rows_company_min: usize = 2;

/// A DSpark slot on a load that joins rows joins the group tick when in company (running grouped DSpark); alone it
/// runs solo DSpark.
pub fn tickClass(slot: *const sched.SlotConstView) sched.TickClass {
    return group_sched.drafterTickClass(slot, modelBatches);
}

/// A slot joins once its prefill made its request's state.
pub fn readyToBatch(xfm: *const Trunk, ctx: *ForwardCtx) bool {
    const m = dsv41_state.modelOf(xfm) orelse return true;
    if (!m.serves_rows) return true;
    const r = dsv41_state.requestOf(ctx) orelse return false;
    return r.state != null;
}

/// Rows are positioned by each request's state; the tick moves the slot's offset as a solo step would leave it.
pub fn batchArm(xfm: *Trunk, ctxs: []const *ForwardCtx) ?sched.BatchArm {
    const m = dsv41_state.modelOf(xfm) orelse return null;
    if (!m.serves_rows) return null;
    for (ctxs) |c| if (!readyToBatch(xfm, c)) return null;
    return .{ .moe_positions = false, .advances_offset = true };
}

const max_rows: usize = group_policy.max_rows;

const cost_policy: group_policy.CostPolicy = .{
    // Post-#543/#544 resident DSv4.1 stays on decode kernels through 32 joined rows (cliff_rows = 0);
    // streamed DSv4.1 with roomy partial caches (> 16 rows) still crosses DECODE_ROWS_MAX cliffs, so keep
    // cliff_rows = DECODE_ROWS_MAX on `.streamed`. `base_ms = 24.0, row_ms = 2.0` matches resident Stock 40L
    // without cold-start over-pruning while `GroupCost.plainAt` extrapolates from any measured `plain_ms[k]`.
    // Streamed starts at `row_ms = 5.0` (matching partial-resident streaming ~3-5 ms/row) so cold-start
    // `require_measured_plain` does not lock out high-hit streamed loads at `q_min > 0.93`; slower SSD-bound
    // loads converge upward within 2 dense verify rounds.
    // A short verify can spread fixed overhead over just a few extra rows.
    // Limit its slope sample to 1.5x the larger of the prior and learned slope
    // so repeated slow rounds can still raise the break-even probability.
    .resident = .{ .base_ms = 24.0, .row_ms = 2.0, .draft_ms = 4.5, .cliff_rows = 0, .outlier_cap_mult = 1.5, .moe_row_decay = 378.0 / 384.0, .moe_floor_frac = 0.15 },
    .streamed = .{
        .base_ms = 35.0,
        .row_ms = 5.0,
        .draft_ms = 5.0,
        .cliff_rows = @import("sushi_trellis").kernels.DECODE_ROWS_MAX,
        .plain_row_drift = 0.08,
        .outlier_cap_mult = 2.0,
    },
    .plain_row_drift = 0.02,
    .require_measured_plain = true,
    .guard_sparse_verify = true,
    .stale_plain_rounds = 16,
    .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
};

/// Total draft-token budget across `n_drafting` drafting slots inside a `cap`-row joined forward over `n` active
/// slots: delegates to `group_policy.dsparkDraftCapWithCopy` with zero sibling copy slots.
fn groupDraftCap(cap: usize, n: usize, n_drafting: usize) usize {
    return group_policy.dsparkDraftCapWithCopy(cap, n, n_drafting, &.{});
}

/// Feeds one verified grouped DSpark slot's raw confidence logits and accepted count into the model-wide `gs.calib`.
fn observeGroupCalib(gs: *group_policy.GroupSchedState, conf_logits: []const f32, verified_drafts: usize, accepted: u32) void {
    const n_conf = @min(verified_drafts, @min(conf_logits.len, max_rows));
    if (n_conf == 0) return;
    var probs: [max_rows]f32 = undefined;
    for (conf_logits[0..n_conf], probs[0..n_conf]) |c, *p| {
        p.* = group_policy.unitProbF32(group_policy.sigmoidF32(c));
    }
    gs.calib.observeRound(probs[0..n_conf], @intCast(n_conf), accepted);
}

/// Per-drafting-slot verify row budget (including `t1`) when `n_drafting` of `n_slots` slots draft inside `cap` total
/// joined rows: plain slots reserve 1 row each, and remaining rows divide evenly across drafting slots up to `block + 1`.
pub fn groupBudget(block: usize, cap: usize, n_slots: usize, n_drafting: usize) usize {
    if (n_drafting == 0 or n_slots > cap) return 1;
    const avail = cap -| (n_slots - n_drafting);
    return @min(block + 1, @max(1, avail / n_drafting));
}

fn clampGroupPrior(p: f32) f64 {
    return if (!std.math.isFinite(p)) 0.75 else std.math.clamp(@as(f64, p), 0.05, 0.98);
}

/// Minimum acceptance prior for a slot to participate in the fair-share draft-depth pass (`cap / n_drafting`)
/// before surplus drafts spill greedily to the highest-prior slots. Includes cold-start turns (`0.75`) and
/// high-acceptance streams after a single miss while letting genuinely weak (`< 0.70`) slots cede budget.
const fair_draft_min_prior: f64 = 0.70;

/// Confidence-weighted greedy draft width allocator across `n_drafting` slots (`sum(out_widths) <= cap`):
/// reserves at least `min_d[i]` (>= 1, clamped so remaining slots keep >= 1) per slot, fills healthy slots
/// (`prior >= fair_draft_min_prior`) up to the fair share `cap / n_drafting` (when `>= 2`) so noisy EMA
/// priors cannot hoard 5 drafts and starve peers to 1 draft / extra Markov steps, then spills any remaining
/// budget greedily by marginal survival probability `prior^width`, breaking ties with `rr_offset`.
fn allocateDraftWidths(
    n_drafting: usize,
    cap: usize,
    min_d: []const usize,
    max_d: []const usize,
    priors: []const f32,
    rr_offset: usize,
    out_widths: []u32,
) void {
    allocateDraftWidthsWithFloor(n_drafting, cap, min_d, max_d, priors, &.{}, 0.0, rr_offset, out_widths);
}

/// Like `allocateDraftWidths`, with an optional streamed acceptance-prior floor (`min_prior > 0`):
/// non-forced slots whose clamped `priors[i] < min_prior` receive `0` drafts (excluded from `dsv41DraftBatch`)
/// so draft budget concentrates on slots that can beat `q_min`. When `min_prior <= 0`, reduces identically
/// to `allocateDraftWidths` (100% unchanged for full-resident loads and periodic exploration probes).
pub fn allocateDraftWidthsWithFloor(
    n_drafting: usize,
    cap: usize,
    min_d: []const usize,
    max_d: []const usize,
    priors: []const f32,
    forced: []const bool,
    min_prior: f64,
    rr_offset: usize,
    out_widths: []u32,
) void {
    if (n_drafting == 0 or n_drafting > max_rows or min_d.len < n_drafting or max_d.len < n_drafting or priors.len < n_drafting or out_widths.len < n_drafting) {
        @memset(out_widths[0..@min(n_drafting, out_widths.len)], 0);
        return;
    }
    const use_floor = std.math.isFinite(min_prior) and min_prior > 0.0;
    var active: [max_rows]bool = @splat(false);
    var clamped: [max_rows]f64 = @splat(0.0);
    var n_active: usize = 0;
    if (!use_floor) {
        if (cap < n_drafting) {
            @memset(out_widths[0..n_drafting], 0);
            return;
        }
        for (max_d[0..n_drafting]) |hi| if (hi == 0) {
            @memset(out_widths[0..n_drafting], 0);
            return;
        };
        for (0..n_drafting) |i| {
            active[i] = true;
            clamped[i] = clampGroupPrior(priors[i]);
        }
        n_active = n_drafting;
    } else {
        for (0..n_drafting) |i| {
            const p = clampGroupPrior(priors[i]);
            clamped[i] = p;
            const is_forced = i < forced.len and forced[i];
            if (max_d[i] > 0 and (is_forced or p >= min_prior)) {
                active[i] = true;
                n_active += 1;
            } else {
                out_widths[i] = 0;
            }
        }
        if (n_active == 0 or cap < n_active) {
            @memset(out_widths[0..n_drafting], 0);
            return;
        }
    }

    var used: usize = 0;
    var surv: [max_rows]f64 = @splat(0.0);
    var rem_active: usize = n_active;
    for (0..n_drafting) |i| {
        if (!active[i]) continue;
        rem_active -= 1;
        const cap_here = @max(@as(usize, 1), cap -| used -| rem_active);
        const lo = @max(@as(usize, 1), @min(@min(min_d[i], max_d[i]), cap_here));
        out_widths[i] = @intCast(lo);
        used += lo;
        surv[i] = std.math.pow(f64, clamped[i], @floatFromInt(lo));
    }
    const fair_d = cap / n_active;
    if (fair_d >= 2) {
        while (used < cap) {
            var best_i: ?usize = null;
            var best_surv: f64 = -1.0;
            for (0..n_drafting) |k| {
                const idx = (rr_offset + k) % n_drafting;
                if (!active[idx] or clamped[idx] < fair_draft_min_prior) continue;
                const lim = @min(max_d[idx], fair_d);
                if (out_widths[idx] >= lim) continue;
                if (surv[idx] > best_surv) {
                    best_surv = surv[idx];
                    best_i = idx;
                }
            }
            const bi = best_i orelse break;
            out_widths[bi] += 1;
            used += 1;
            surv[bi] *= clamped[bi];
        }
    }
    while (used < cap) {
        var best_i: ?usize = null;
        var best_surv: f64 = -1.0;
        for (0..n_drafting) |k| {
            const idx = (rr_offset + k) % n_drafting;
            if (!active[idx] or out_widths[idx] >= max_d[idx]) continue;
            if (surv[idx] > best_surv) {
                best_surv = surv[idx];
                best_i = idx;
            }
        }
        const bi = best_i orelse break;
        out_widths[bi] += 1;
        used += 1;
        surv[bi] *= clamped[bi];
    }
}

/// Widest verify row count allowed for a single grouped copy slot on `m`, honoring `ring_slack`,
/// `exactVerifyRows`, narrow plan `groupVerifyMax`, suspended narrow verify cap, `drafter_copy_rows`,
/// and any lowered `--mtp-max-depth` (`range.max_rows < block + 1`).
fn slotCopyVerifyMax(
    xfm: *Trunk,
    m: *const dsv41_model.Model,
    gen: *const Generator,
    arm: @import("../drafter_round.zig").CopyArm,
    planned: bool,
) usize {
    const dsv41_dspark = @import("dsv41_dspark.zig");
    var v_max: usize = if (dsv41_dspark.Hooks.burstArm(xfm, gen.sampling)) |ba|
        ba.max_rows
    else
        @min(@as(usize, dsv41_config.ring_slack), arm.exact_rows);
    if (planned) v_max = @min(v_max, dsv41_plan.groupVerifyMax(m));
    if (mlx.engine.isSuspended()) {
        if (dsv41_dspark.Hooks.narrowVerifyMax(xfm)) |nv| v_max = @min(v_max, nv);
    }
    if (gen.drafter_copy_rows) |cr| v_max = @min(v_max, cr);
    if (gen.drafter_policy.range.max_rows < arm.block + 1) v_max = @min(v_max, gen.drafter_policy.range.max_rows);
    return v_max;
}

/// Whether `gen` may use `mtp_lookup` prompt-lookup copy-drafting in a grouped tick: mirrors solo
/// `drafter_round.zig`'s exactness and adaptive rules (`widthExact`, `!lookup_disabled`, `.off`/`.log`
/// diagnostics, `drafterFixedRows == null`, and at least `NGRAM - 1` context tokens).
fn slotCopyEligible(gen: *const Generator, stream_exact: bool, layout_exact: bool) bool {
    if (!layout_exact or !gen.drafter_copy or gen.opts.lookup_disabled) return false;
    if (gen.drafter_diag != .off and gen.drafter_diag != .log) return false;
    if (@import("dsv41_dspark.zig").drafterFixedRows(gen.sampling, gen.drafter_policy.range, stream_exact, layout_exact) != null) return false;
    return gen.prompt_ids_owned.len + gen.generated_ids.items.len >= @import("../mtp_lookup.zig").NGRAM - 1;
}

/// Resident grouped cost priors when TP (`world >= 2`) is active: on TP2+ M5 Ultra, `rows <= 16`
/// (`DECODE_ROWS_MAX`) stays on fused decode MoE + `rows_nax_16_*` (`~1.35 ms/row`, `plain_ms[4] ~ 16.4 ms`,
/// `plain_ms[8] ~ 21.8 ms`), while `rows > 16` switches to sorted `k4_gemm_nax_kpar_tm` + `dense_row32_i8`
/// with a step cliff. Setting `cliff_rows = DECODE_ROWS_MAX` isolates `rows > 16` step jumps into `cliff_ms`
/// + `wide_row_ms` so narrow `row_ms` stays uncontaminated (preventing false `plain_gain` aborts on `c=4`/`c=8`)
/// while still allowing `c=8` to cross `> 16` whenever batch confidence beats the measured cliff.
const tp2_resident_priors: group_policy.CostPriors = .{
    .base_ms = 11.0,
    .row_ms = 1.35,
    .draft_ms = 3.0,
    .cliff_rows = @import("sushi_trellis").kernels.DECODE_ROWS_MAX,
    .plain_row_drift = 0.08,
    .outlier_cap_mult = 1.5,
    .moe_row_decay = 378.0 / 384.0,
    .moe_floor_frac = 0.15,
};

const tp4_resident_priors: group_policy.CostPriors = .{
    .base_ms = 10.0,
    .row_ms = 0.8,
    .draft_ms = 2.0,
    .cliff_rows = @import("sushi_trellis").kernels.DECODE_ROWS_MAX,
    .plain_row_drift = 0.08,
    .outlier_cap_mult = 1.5,
    .moe_row_decay = 378.0 / 384.0,
    .moe_floor_frac = 0.15,
};

fn tpWorldSize(m: ?*const dsv41_model.Model) u32 {
    const tp = @import("../tp_types.zig");
    if (tp.on()) return @max(tp.effSize(), 2);
    if (m) |mod| if (mod.head_plan) |pl| return @max(pl.size, 1);
    return 1;
}

pub fn groupCostPolicy(layers: usize, extra: usize) group_policy.CostPolicy {
    return groupCostPolicyFor(layers, extra, 1);
}

fn groupCostPolicyFor(layers: usize, extra: usize, tp_world: u32) group_policy.CostPolicy {
    var policy = cost_policy;
    if (tp_world >= 4) {
        policy.resident = tp4_resident_priors;
    } else if (tp_world >= 2) {
        policy.resident = tp2_resident_priors;
    }
    if (layers > 0 and extra > 0) {
        const ratio = @as(f64, @floatFromInt(layers + extra)) / @as(f64, @floatFromInt(layers));
        policy.resident.base_ms *= ratio;
        policy.resident.row_ms *= ratio;
    }
    return policy;
}

fn groupPhase(kind: mlx.engine.PassPhase.Kind, n: usize, rows: usize) mlx.engine.PassPhase {
    return .{
        .kind = kind,
        .active_slots = @intCast(n),
        .total_rows = @intCast(rows),
        .verify_rows = @intCast(rows - n),
    };
}

const GroupTraits = struct {
    pub const Model = *dsv41_model.Model;
    pub const Request = *dsv41_model.Request;
    pub const Rounds = @import("dsv41_dspark.zig");
    pub const cost_policy = dsv41_cost_policy;
    pub const joined_rows_min: usize = 1;
    pub const deferred_tick_obs: bool = true;
    pub const uniform_widths_in_test: bool = false;
    pub const NoModelErr = error.Dsv41NoModel;
    pub const NoRequestErr = error.Dsv41NoRequest;
    pub const NoGeneratorErr = error.Dsv41NoRequest;
    pub const RowsWidthErr = error.Dsv41RowsWidth;

    pub const DraftScope = struct {
        blocks: [max_rows]dsv41_forward.Draft = undefined,
        n_dspark_blocks: usize = 0,
        ids_buf: [max_rows][@import("../drafter_rows.zig").max_drafts + 1]u32 = undefined,
        ids_len: [max_rows]usize = @splat(0),
        /// Number of DSpark-generated drafts at the start of `ids_buf[d][1..]` (0 for pure copy slots;
        /// `< ids_len[d] - 1` when a DSpark block was extended by context copy).
        dspark_drafts: [max_rows]usize = @splat(0),
        block_idx: [max_rows]?usize = @splat(null),
        is_copy: [max_rows]bool = @splat(false),
        copy_strong: [max_rows]bool = @splat(false),
        predraft_gated: [max_rows]bool = @splat(false),
        slot_draft_idx: [max_rows]?usize = @splat(null),
        n_drafting: usize = 0,
        draft_ns: u64 = 0,
        planned: bool = false,
        wide: ?@import("../tensor/core.zig").Wide = null,
        /// Non-blocking early Engram Table 0 warm-up launched before grouped DSpark; finished in `deinit`.
        engram_warm: ?*@import("dsv41_engram.zig").Prefetch = null,

        pub fn reset(self: *DraftScope) void {
            self.n_dspark_blocks = 0;
            @memset(&self.ids_len, 0);
            @memset(&self.dspark_drafts, 0);
            @memset(&self.block_idx, null);
            @memset(&self.is_copy, false);
            @memset(&self.copy_strong, false);
            @memset(&self.predraft_gated, false);
            @memset(&self.slot_draft_idx, null);
            self.n_drafting = 0;
            self.draft_ns = 0;
            self.planned = false;
            self.wide = null;
            self.engram_warm = null;
        }

        pub fn deinit(self: *DraftScope) void {
            if (self.engram_warm) |pf| pf.finish();
            self.engram_warm = null;
            if (self.wide) |w| w.end();
            for (self.blocks[0..self.n_dspark_blocks]) |*b| b.deinit();
            self.wide = null;
            self.predraft_gated = @splat(false);
            self.n_dspark_blocks = 0;
            self.n_drafting = 0;
        }

        pub fn predraftGated(self: *const DraftScope, slot_i: usize) bool {
            return slot_i < max_rows and self.predraft_gated[slot_i];
        }

        pub fn idsFor(self: *const DraftScope, d: usize) []const u32 {
            return self.ids_buf[d][0..self.ids_len[d]];
        }

        pub fn confFor(self: *const DraftScope, d: usize) []const f32 {
            const bi = self.block_idx[d] orelse return &.{};
            const full = self.blocks[bi].conf;
            return full[0..@min(self.dspark_drafts[d], full.len)];
        }

        pub fn isCopy(self: *const DraftScope, d: usize) bool {
            return self.is_copy[d];
        }

        pub fn allCopy(self: *const DraftScope) bool {
            return self.n_drafting > 0 and self.n_dspark_blocks == 0;
        }
    };

    pub fn modelOf(xfm: *const Trunk) ?Model {
        return dsv41_state.modelOf(xfm);
    }

    pub fn groupSched(xfm: *Trunk) *group_policy.GroupSchedState {
        const gs = &dsv41_state.of(xfm).group_sched;
        // The shared scheduler's subsequent ensure is idempotent.
        if (!gs.inited and xfm.config.expert_resident) {
            const m = modelOf(xfm);
            const tp_world = tpWorldSize(m);
            const layers: usize = if (m) |mod| mod.cfg.layers else 0;
            const extra: usize = if (m) |mod| (if (mod.loop) |lp| (if (lp.depth > 1) lp.extraLayers() else 0) else 0) else 0;
            if (tp_world > 1 or extra > 0) {
                gs.ensure(groupCostPolicyFor(layers, extra, tp_world), true);
            }
        }
        return gs;
    }

    pub fn requestOf(ctx: *const ForwardCtx) ?Request {
        return dsv41_state.requestOf(ctx);
    }

    pub fn hasDrafter(xfm: *const Trunk) bool {
        return if (dsv41_state.modelOf(xfm)) |m| m.dspark != null else false;
    }

    pub fn groupsAllowed(xfm: *const Trunk) bool {
        return hasDrafter(xfm);
    }

    pub fn joinedCap(_: *const Trunk, m: Model) usize {
        return m.servedJoinedRows();
    }

    pub fn plainRowsCap(_: Model) usize {
        return @import("dsv41_store.zig").joinedSlotsCap();
    }

    pub fn draftBlockLen(m: Model) usize {
        return m.cfg.dspark.block;
    }

    pub fn groupFitsCap(m: Model, cap: usize, n: usize) bool {
        return m.cfg.dspark.block > 0 and n <= @import("dsv41_store.zig").joinedSlotsCap() and n < cap;
    }

    pub fn groupEligible(gen: *const Generator) bool {
        return Rounds.groupEligible(gen);
    }

    pub fn slotReadyToDraft(_: Model, gen: *const Generator, _: *const ForwardCtx, _: Request) bool {
        return group_sched.slotWantsGroupDraft(gen, Rounds.groupEligible(gen));
    }

    pub fn lmHeadNaxEligible(m: Model) bool {
        return m.dspark_exact;
    }

    pub fn hasOpenVerify(req: Request) bool {
        return if (req.state) |st| st.verify != null else false;
    }

    pub fn requestPos(req: Request) ?usize {
        return if (req.state) |st| st.n else null;
    }

    pub fn samplePlanned(_: Model, scope: *const DraftScope) bool {
        return scope.planned;
    }

    pub const verdictStream = dsv41_serving.verdictStream;

    pub fn resetRequest(m: Model, req: Request) void {
        if (req.state != null) {
            const lent = dsv41_model.lend(m, req);
            defer lent.end();
            dsv41_model.resetState(m);
        }
    }

    pub fn dropGroupVerify(xfm: *Trunk, ctx: *ForwardCtx, _: bool) void {
        dsv41_serving.dsv41DropGroupVerify(xfm, ctx);
    }

    pub fn onPlainForwardEnter(gs: *group_policy.GroupSchedState, n: usize) void {
        if (!gs.rows_logged) {
            gs.rows_logged = true;
            log.info("[dsv41-rows] joined decode tick engaged: {d} rows\n", .{n});
        }
    }

    pub fn forwardPlain(
        allocator: std.mem.Allocator,
        xfm: *Trunk,
        m: Model,
        next_tokens: []const u32,
        reqs: []const Request,
        nax_ok: bool,
        _: ?*@import("../io_util.zig").Stopwatch,
        forwarded: *bool,
    ) !group_sched.PlainForwardRaw {
        const n = reqs.len;
        var segs: [max_rows]dsv41_forward.Seg = undefined;
        var ids: [max_rows][1]u32 = undefined;
        for (reqs, next_tokens, 0..) |req, t, i| {
            ids[i] = .{t};
            segs[i] = .{ .request = req, .ids = &ids[i], .loop_cd = dsv41_loop.cdApplies(req.thinking, true) };
        }
        if (m.plans != null) {
            if (m.logits_fixed[0] != null) for (segs[0..n]) |sg| try m.makeRequestLogits(sg.request);
            var raw_views: [max_rows]mlx.mlx_array = @splat(mlx.mlx_array_new());
            errdefer for (raw_views[0..n]) |v| if (v.ctx != null) {
                _ = mlx.mlx_array_free(v);
            };
            forwarded.* = true;
            {
                const push_nax = if (nax_ok) m.pushRowsLmHeadNax(true) else null;
                defer if (push_nax) |p| p.end();
                try dsv41_serving.forwardRowsViews(xfm, segs[0..n], true, raw_views[0..n]);
            }
            const out = try allocator.alloc(mlx.mlx_array, n);
            for (raw_views[0..n], 0..) |v, i| {
                out[i] = v;
                raw_views[i] = mlx.mlx_array_new();
            }
            return .{ .out = out, .eval_ns = 0 };
        }
        forwarded.* = true;
        const joined = blk: {
            const push_nax = if (nax_ok) m.pushRowsLmHeadNax(true) else null;
            defer if (push_nax) |p| p.end();
            break :blk try dsv41_serving.forwardRowsDeferred(xfm, segs[0..n]);
        };
        defer _ = mlx.mlx_array_free(joined);
        const out = try group_sched.rowsOf(allocator, joined, n, dsv41_serving.verdictStream(xfm, xfm.s));
        return .{ .out = out, .eval_ns = 0 };
    }

    pub fn draftGroupWithCopy(
        sch: BatchCtx,
        allocator: std.mem.Allocator,
        xfm: *Trunk,
        m: Model,
        gs: *group_policy.GroupSchedState,
        batch: []const *Slot,
        _: []const *ForwardCtx,
        reqs: []const Request,
        wants_draft: []const bool,
        cap: usize,
        copy_only: bool,
        scope: *DraftScope,
    ) !?group_policy.PlainReason {
        const io_util = @import("../io_util.zig");
        const drafter_rows = @import("../drafter_rows.zig");
        gs.cost.sunk_draft_ms = 0;
        const n = batch.len;
        const planned = dsv41_plan.groupPlanned(m);
        const copy_arm = Rounds.Hooks.copyArm(xfm);
        const layout_exact = copy_arm != null;
        const stream_exact = layout_exact;

        var copy_draft_lens: [max_rows]usize = undefined;
        var n_copy: usize = 0;

        var dspark_slot_idx: [max_rows]usize = undefined;
        var draft_reqs: [max_rows]Request = undefined;
        var draft_t1s: [max_rows]u32 = undefined;
        var slot_min_d: [max_rows]usize = undefined;
        var slot_max_d: [max_rows]usize = undefined;
        var slot_priors: [max_rows]f32 = undefined;
        var slot_forced: [max_rows]bool = @splat(false);
        var dspark_copy_elig: [max_rows]bool = @splat(false);
        var n_dspark: usize = 0;
        var any_dspark_forced = false;

        for (batch, reqs, 0..) |slot, req, i| {
            if (!wants_draft[i]) continue;
            const gen = slot.decodeState().?;
            const verify_rows_max: usize = if (planned) dsv41_plan.groupVerifyMax(m) else dsv41_config.verifySlack();
            const max_d = group_sched.slotMaxDraftsForGroup(gen, m.cfg.dspark.block, verify_rows_max, cap, n, &gs.cost);
            var min_d: usize = 1;
            switch (gen.drafter_diag) {
                .rows => |r| min_d = @min(max_d, @max(@as(usize, 1), r -| 1)),
                .off, .log => min_d = @min(max_d, @max(@as(usize, 1), gen.drafter_policy.range.min_rows -| 1)),
                .sweep => {},
            }
            if (max_d == 0) continue;

            const copy_elig = slotCopyEligible(gen, stream_exact, layout_exact);
            if (copy_elig) {
                const arm = copy_arm.?;
                const copy_v_max = slotCopyVerifyMax(xfm, m, gen, arm, planned);
                const idx = try gen.ensureLookupIndex(allocator);
                var copy_len: usize = 0;
                var copy_strong: bool = false;
                if (Rounds.Hooks.burstArm(xfm, gen.sampling)) |ba| {
                    const b_cap = @min(
                        @min(scope.ids_buf[n_copy][1..].len, drafter_rows.max_drafts),
                        @min((gen.max_tokens -| gen.completion_tokens) -| 1, @min(copy_v_max -| 1, cap -| n)),
                    );
                    const b_floor: usize = if (copy_only) @max(@min(b_cap, 2), min_d) -| 1 else @max(@min(max_d, 3), min_d) -| 1;
                    if (b_cap > 0) {
                        if (idx.matchBurst(gen.next_token_id, @intCast(b_cap), b_floor)) |bm| {
                            const proposed = gen.drafter_burst.propose(bm, b_cap, b_floor, ba.resident, Rounds.Hooks.copy_narrow);
                            if (proposed > 0) {
                                @memcpy(scope.ids_buf[n_copy][1 .. 1 + proposed], bm.match.draft[0..proposed]);
                                idx.lockBurst(bm);
                                copy_len = proposed;
                                copy_strong = bm.from_prediction or bm.tier == .cursor_direct or bm.match.suffix >= @import("../mtp_lookup.zig").STRONG_SUFFIX;
                            }
                        }
                    }
                } else {
                    const res = group_policy.probeGroupCopy(
                        idx,
                        gen.next_token_id,
                        &gen.drafter_copy_backoff,
                        .{
                            .verify_rows_cap = copy_v_max,
                            .rem_tokens = gen.max_tokens -| gen.completion_tokens,
                            .cap = cap,
                            .n = n,
                            .stage_max_d = max_d,
                            .min_d = min_d,
                            .copy_narrow = Rounds.Hooks.copy_narrow,
                            .max_drafts_cap = drafter_rows.max_drafts,
                            .copy_only = copy_only,
                        },
                        scope.ids_buf[n_copy][1..],
                    );
                    copy_len = res.len;
                    copy_strong = res.strong;
                }
                if (copy_len > 0) {
                    scope.ids_buf[n_copy][0] = gen.next_token_id;
                    scope.ids_len[n_copy] = 1 + copy_len;
                    scope.dspark_drafts[n_copy] = 0;
                    scope.block_idx[n_copy] = null;
                    scope.is_copy[n_copy] = true;
                    scope.copy_strong[n_copy] = copy_strong;
                    scope.slot_draft_idx[i] = n_copy;
                    copy_draft_lens[n_copy] = copy_len;
                    n_copy += 1;
                    continue;
                }
            }
            if (copy_only) continue;

            const forced = group_sched.slotForcesDraft(gen);
            dspark_slot_idx[n_dspark] = i;
            draft_reqs[n_dspark] = req;
            draft_t1s[n_dspark] = gen.next_token_id;
            slot_min_d[n_dspark] = min_d;
            slot_max_d[n_dspark] = max_d;
            slot_priors[n_dspark] = gen.drafter_policy.group_accept_prior;
            slot_forced[n_dspark] = forced;
            if (forced) any_dspark_forced = true;
            dspark_copy_elig[n_dspark] = copy_elig;
            n_dspark += 1;
        }
        if (n_copy == 0 and n_dspark == 0) return if (copy_only) .gate else .ineligible;

        const dspark_cap = group_policy.dsparkDraftCapWithCopy(cap, n, n_dspark, copy_draft_lens[0..n_copy]);
        if (n_copy == 0 and dspark_cap == 0) return .cap;

        var dspark_widths: [max_rows]u32 = undefined;
        if (n_dspark > 0 and dspark_cap > 0) {
            // Streamed-only pre-draft batch/slot gating: skip `dsv41DraftBatch` (`~5.4 ms` + GPU drain) when
            // slot priors cannot beat `plainAt(n)` after paying `draft_ms`, and allow low-prior slots to take
            // `0` drafts on non-probe ticks while keeping periodic exploration probes to prevent death spirals.
            if (gs.shouldSkipPredraftBatch(n, cap, slot_priors[0..n_dspark], slot_max_d[0..n_dspark], any_dspark_forced)) {
                for (dspark_slot_idx[0..n_dspark]) |si| scope.predraft_gated[si] = true;
                n_dspark = 0;
                if (n_copy == 0) {
                    gs.tick_predraft_skip = true;
                    return .gain;
                }
            } else {
                const min_prior = gs.predraftSlotMinPrior(n, any_dspark_forced);
                allocateDraftWidthsWithFloor(
                    n_dspark,
                    dspark_cap,
                    slot_min_d[0..n_dspark],
                    slot_max_d[0..n_dspark],
                    slot_priors[0..n_dspark],
                    slot_forced[0..n_dspark],
                    min_prior,
                    gs.draft_rr,
                    dspark_widths[0..n_dspark],
                );
                var n_active: usize = 0;
                for (0..n_dspark) |k| {
                    if (dspark_widths[k] == 0) {
                        scope.predraft_gated[dspark_slot_idx[k]] = true;
                        continue;
                    }
                    if (n_active != k) {
                        dspark_slot_idx[n_active] = dspark_slot_idx[k];
                        draft_reqs[n_active] = draft_reqs[k];
                        draft_t1s[n_active] = draft_t1s[k];
                        dspark_widths[n_active] = dspark_widths[k];
                        dspark_copy_elig[n_active] = dspark_copy_elig[k];
                    }
                    n_active += 1;
                }
                n_dspark = n_active;
                if (n_dspark == 0 and n_copy == 0) {
                    gs.tick_predraft_skip = true;
                    return .gain;
                }
            }
        }

        // A load whose plans hold the tick runs its draft, verify rows, verdicts, and finish as narrow
        // executions on the arena. Any other planned load takes the wide region only once grouped DSpark runs.
        scope.planned = planned;
        if (m.plans) |p| if (!planned) {
            scope.wide = @import("../tensor/core.zig").widePhase();
            if (@import("build_options").test_seams) dsv41_plan.shared().group_wide_ticks_for_test += 1;
            try p.releaseAliasLease();
        };

        // Copy spans and every other slot's next token are already known. Warm just
        // those rows during DSpark. A full speculative warm after drafting can race
        // the actual verify gather for the same misses and serialized pool batch.
        warmDraftScopeEngram(m, batch, reqs, scope);

        // Every eligible slot was satisfied by free context copy (or no DSpark cap remained): skip `dsv41DraftBatch` completely.
        if (n_dspark == 0 or dspark_cap == 0) {
            scope.n_drafting = n_copy;
            scope.n_dspark_blocks = 0;
            scope.draft_ns = 0;
            return null;
        }
        gs.draft_rr +%= 1;

        var draft_timer = io_util.Stopwatch.init(sch.io);
        {
            const prev_pp = mlx.engine.setPassPhase(groupPhase(.mtp_draft, n_dspark, n_dspark));
            defer _ = mlx.engine.setPassPhase(prev_pp);
            try dsv41_serving.dsv41DraftBatch(xfm, draft_reqs[0..n_dspark], draft_t1s[0..n_dspark], dspark_widths[0..n_dspark], scope.blocks[0..n_dspark], planned);
        }
        scope.n_dspark_blocks = n_dspark;
        scope.draft_ns = draft_timer.read();
        gs.cost.sunk_draft_ms = @as(f64, @floatFromInt(scope.draft_ns)) / 1e6;

        const explicit_depth = @import("../mtp_depth_bounds.zig").shared().active.explicit();
        for (0..n_dspark) |k| {
            const d = n_copy + k;
            const slot_i = dspark_slot_idx[k];
            const w: usize = dspark_widths[k];
            const src_ids = scope.blocks[k].ids[0 .. 1 + w];
            @memcpy(scope.ids_buf[d][0 .. 1 + w], src_ids);
            scope.ids_len[d] = 1 + w;
            scope.dspark_drafts[d] = w;
            scope.block_idx[d] = k;
            scope.is_copy[d] = false;
            scope.copy_strong[d] = false;
            scope.slot_draft_idx[slot_i] = d;

            if (dspark_copy_elig[k] and !explicit_depth) {
                const gen = batch[slot_i].decodeState().?;
                const arm = copy_arm.?;
                const ext_v_max = slotCopyVerifyMax(xfm, m, gen, arm, planned);
                if (ext_v_max > 1 + w) {
                    const idx = try gen.ensureLookupIndex(allocator);
                    const ext = group_policy.probeGroupCopyExtend(
                        idx,
                        scope.ids_buf[d][0 .. 1 + w],
                        @min(arm.block, drafter_rows.default_block),
                        ext_v_max,
                        gen.max_tokens -| gen.completion_tokens,
                        cap,
                        n,
                        drafter_rows.max_drafts,
                        scope.ids_buf[d][1 + w ..],
                    );
                    if (ext.len > 0) {
                        scope.ids_len[d] = 1 + w + ext.len;
                        scope.copy_strong[d] = ext.strong;
                    }
                }
            }
        }
        scope.n_drafting = n_copy + n_dspark;
        return null;
    }

    fn warmDraftScopeEngram(m: Model, batch: []const *Slot, reqs: []const Request, scope: *DraftScope) void {
        if (m.engram_pool == null or m.engrams.len == 0 or !m.decode_engram_ahead) return;
        if (scope.engram_warm != null) return;
        var req_ptrs: [max_rows]*const dsv41_model.Request = undefined;
        var plain_toks: [max_rows][1]u32 = undefined;
        var tok_slices: [max_rows][]const u32 = undefined;
        var cnt: usize = 0;
        for (batch, reqs, 0..) |slot, req, i| {
            if (cnt >= max_rows) break;
            const toks: []const u32 = if (scope.slot_draft_idx[i]) |d|
                scope.idsFor(d)
            else if (slot.decodeState()) |g| blk: {
                plain_toks[cnt] = .{g.next_token_id};
                break :blk &plain_toks[cnt];
            } else continue;
            if (toks.len == 0) continue;
            req_ptrs[cnt] = req;
            tok_slices[cnt] = toks;
            cnt += 1;
        }
        if (cnt == 0) return;
        scope.engram_warm = dsv41_serving.warmJoinedEngramEarly(m, req_ptrs[0..cnt], tok_slices[0..cnt]);
    }

    pub fn fillSlotBounds(
        m: Model,
        gs: *const group_policy.GroupSchedState,
        batch: []const *Slot,
        scope: *const DraftScope,
        cap: usize,
        n: usize,
        min_rows_slot: []usize,
        max_rows_slot: []usize,
        prob_buf: *[max_rows][max_rows]f32,
        prob_slices: [][]const f32,
        _: []usize,
    ) void {
        const fair_budget = groupBudget(m.cfg.dspark.block, cap, n, scope.n_drafting);
        for (batch, 0..) |slot, i| {
            const d = scope.slot_draft_idx[i] orelse continue;
            const gen = slot.decodeState().?;
            const ids = scope.idsFor(d);
            var cut = Rounds.roundRows(gen, ids, ids.len);
            cut = @import("../mtp_plan.zig").rowsThroughId(ids[0..cut], gen.drafter_round_ends_at);
            const max_verify: usize = if (scope.planned) dsv41_plan.groupVerifyMax(m) else @as(usize, dsv41_config.verifySlack());
            cut = @min(cut, max_verify);
            max_rows_slot[i] = cut;
            min_rows_slot[i] = group_sched.minRowsForDiag(gen, cut, fair_budget);
            const n_drafts = cut -| 1;
            if (scope.is_copy[d]) {
                const p_copy = gs.copy_accept.probability(scope.copy_strong[d]);
                @memset(prob_buf[i][0..n_drafts], p_copy);
            } else {
                const conf = scope.confFor(d);
                const n_conf = @min(n_drafts, conf.len);
                for (0..n_conf) |j| {
                    prob_buf[i][j] = gs.calib.probability(group_policy.unitProbF32(group_policy.sigmoidF32(conf[j])));
                }
                if (n_drafts > n_conf) {
                    const p_copy = gs.copy_accept.probability(scope.copy_strong[d]);
                    @memset(prob_buf[i][n_conf..n_drafts], p_copy);
                }
            }
            const surv_tau = dsv41_config.survCutoff();
            if (surv_tau > 0.0 and n_drafts > 0) {
                const kept = group_policy.survivalDraftCount(prob_buf[i][0..n_drafts], surv_tau);
                const surv_rows = @max(min_rows_slot[i], 1 + kept);
                if (surv_rows < max_rows_slot[i]) {
                    max_rows_slot[i] = surv_rows;
                }
            }
            prob_slices[i] = prob_buf[i][0..@min(n_drafts, max_rows_slot[i] -| 1)];
        }
    }

    pub fn finalizeWidths(
        m: Model,
        gs: *group_policy.GroupSchedState,
        n: usize,
        cap: usize,
        any_forced: bool,
        min_rows_slot: []const usize,
        max_rows_slot: []const usize,
        prob_slices: []const []const f32,
        _: []const usize,
        _: []usize,
        final_rows: []usize,
    ) group_sched.FinalizeWidthsDecision {
        // Both fallback and verify pay the completed draft. Keep the measured plain baseline intact.
        var allocation = gs.cost;
        const paid = std.math.isFinite(allocation.sunk_draft_ms) and allocation.sunk_draft_ms > 0;
        if (paid) allocation.plain_ms[n] = gs.cost.plainAt(n) + allocation.sunk_draft_ms;
        group_policy.allocateGroupWidthsPiecewise(
            &allocation,
            n,
            cap,
            min_rows_slot,
            max_rows_slot,
            prob_slices,
            final_rows,
        );
        var any_verify = false;
        for (final_rows[0..n]) |w| {
            if (w >= 2) {
                any_verify = true;
                break;
            }
        }
        // Charge predicted draft overhead only when no completed draft was timed.
        if (any_verify and !paid and gs.cost.stream_mode and !any_forced and !gs.tick_all_copy and gs.cost.plainReady(n) and gs.cost.verifyReady()) {
            if (!group_policy.allocationBeatsPlainWithDraft(&gs.cost, n, final_rows[0..n], prob_slices, gs.cost.draft_ms)) {
                @memset(final_rows[0..n], 1);
                any_verify = false;
            }
        }
        if (any_verify) {
            gs.resetPlainGain();
            return .proceed;
        }
        if (comptime !@import("build_options").test_seams) {
            if (!any_forced and n > 0 and n <= max_rows and gs.gates[n].mode != .plain and gs.maybeProbePlainGain(n, cap, max_rows_slot, prob_slices, final_rows)) {
                return .proceed;
            }
        }
        if (m.plans == null or dsv41_plan.groupPlanned(m)) {
            return .{ .plain_fallback = .{
                .allow_plain = !@import("build_options").test_seams and !any_forced,
                .template_cap_blocked = false,
            } };
        }
        return .proceed;
    }

    pub fn beginGroupVerify(xfm: *Trunk, ctx: *ForwardCtx, ids: []const u32) !void {
        return dsv41_serving.dsv41BeginGroupVerify(xfm, ctx, ids.len);
    }

    pub fn onVerifyForwardEnter(
        gs: *group_policy.GroupSchedState,
        n: usize,
        n_verifying: usize,
        total_rows: usize,
        _: []const usize,
        _: []const usize,
    ) void {
        if (!gs.group_logged and n_verifying > 0) {
            gs.group_logged = true;
            log.info("[dsv41-dspark] grouped DSpark engaged: {d} slots ({d} verifying, {d} total rows)\n", .{ n, n_verifying, total_rows });
        }
    }

    pub fn forwardVerify(
        xfm: *Trunk,
        m: Model,
        reqs: []const Request,
        _: []const usize,
        seg_ids: []const []const u32,
        total_rows: usize,
        nax_ok: bool,
        scope: *const DraftScope,
        rollback_reset: *bool,
        views_out: []mlx.mlx_array,
    ) !mlx.mlx_array {
        const n = reqs.len;
        var segs: [max_rows]dsv41_forward.Seg = undefined;
        for (0..n) |i| segs[i] = .{ .request = reqs[i], .ids = seg_ids[i], .loop_cd = dsv41_loop.cdApplies(reqs[i].thinking, true) };
        // On the plans each request's rows land in its own logits block (`[1, rows, vocab]`); in the wide region they
        // are views of the one joined array.
        if (scope.planned and m.logits_fixed[0] != null) for (segs[0..n]) |sg| try m.makeRequestLogits(sg.request);
        rollback_reset.* = true;
        const joined = blk: {
            const prev_pp = mlx.engine.setPassPhase(groupPhase(.decode_verify_mixed, n, total_rows));
            defer _ = mlx.engine.setPassPhase(prev_pp);
            const push_nax = if (nax_ok) m.pushRowsLmHeadNax(true) else null;
            defer if (push_nax) |p| p.end();
            if (scope.planned) {
                try dsv41_serving.forwardRowsViews(xfm, segs[0..n], true, views_out[0..n]);
                break :blk mlx.mlx_array_new();
            }
            break :blk try dsv41_serving.forwardRowsDeferred(xfm, segs[0..n]);
        };
        errdefer _ = mlx.mlx_array_free(joined);
        if (!scope.planned) {
            const vs = dsv41_serving.verdictStream(xfm, xfm.s);
            const vocab: c_int = mlx.getShape(joined)[1];
            var row_off: usize = 0;
            for (segs[0..n], 0..) |sg, i| {
                const rows_i = sg.ids.len;
                const start = [2]c_int{ @intCast(row_off), 0 };
                const stop = [2]c_int{ @intCast(row_off + rows_i), vocab };
                const step = [2]c_int{ 1, 1 };
                var slice2 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(slice2);
                try mlx.check(mlx.mlx_slice(&slice2, joined, &start, 2, &stop, 2, &step, 2, vs));
                const shape3 = [3]c_int{ 1, @intCast(rows_i), vocab };
                try mlx.check(mlx.mlx_reshape(&views_out[i], slice2, &shape3, 3, vs));
                row_off += rows_i;
            }
        }
        return joined;
    }

    pub fn finishGroupVerify(
        xfm: *Trunk,
        _: []const *ForwardCtx,
        verify_reqs: []const Request,
        _: []const usize,
        accepteds: []const usize,
        scope: *const DraftScope,
        opened_ctxs: []?*ForwardCtx,
    ) !void {
        // Cut back all verifying requests and commit kept main rows in ONE joined `ds.main_proj` pass.
        try dsv41_serving.dsv41FinishGroupVerify(xfm, verify_reqs, accepteds, scope.planned);
        if (@import("build_options").test_seams and scope.planned) dsv41_plan.shared().group_plan_ticks_for_test += 1;
        @memset(opened_ctxs, null);
    }

    pub fn onPlainSlotAfterDraft(gen: *Generator, draft_idx: ?usize, probs: []const f32) void {
        if (draft_idx != null and probs.len > 0) {
            gen.drafter_policy.observeGroupPrior(probs[0], 1.0);
        }
    }

    pub fn beforePublishVerifySlot(slot: *Slot, req: Request) void {
        slot.moe_seq_offset.* = req.state.?.n;
    }

    pub fn afterPublishVerifySlot(
        gs: *group_policy.GroupSchedState,
        slot: *Slot,
        gen: *Generator,
        tokens: []const u32,
        conf_slice: []const f32,
        ids: []const u32,
        verdict: Rounds.Verdict,
    ) void {
        afterSpecBlock(slot, gen, tokens);
        const verified_drafts = ids.len -| 1;
        if (verified_drafts == 0) return;
        if (conf_slice.len == 0) {
            // Pure context-copy slot: track empirical copy acceptance without touching DSpark `calib` or `group_accept_prior`.
            gs.copy_accept.observe(verified_drafts, verdict.accepted);
            return;
        }
        const dspark_verified = @min(verified_drafts, conf_slice.len);
        const dspark_accepted: u32 = @min(verdict.accepted, @as(u32, @intCast(dspark_verified)));
        const trials = @min(dspark_accepted + 1, dspark_verified);
        gen.drafter_policy.observeGroupPrior(@floatFromInt(dspark_accepted), @floatFromInt(trials));
        if (comptime !@import("build_options").test_seams) {
            if (gen.drafter_diag == .off or gen.drafter_diag == .log) {
                observeGroupCalib(gs, conf_slice, dspark_verified, dspark_accepted);
            }
        }
        if (verified_drafts > dspark_verified and verdict.accepted >= dspark_verified) {
            // Verification reached the copy-extended tail past the DSpark prefix.
            gs.copy_accept.observe(verified_drafts - dspark_verified, verdict.accepted - @as(u32, @intCast(dspark_verified)));
        }
    }
};

const dsv41_cost_policy = cost_policy;
const group_rt = group_sched.Runtime(GroupTraits);

/// Encodes all verifying slots' verdicts lazily inside at most ONE `cooler.beginSample` scope, waits ONCE via
/// `mlx_eval`, reads all verdicts, frees every `LazyVerdict` (releasing narrow-arena allocations) before `run.end()`,
/// and aborts `run` cleanly after `LazyVerdict` teardown on any error.
pub fn evalGroupVerdicts(
    xfm: *Trunk,
    batch: []const *Slot,
    views: []const mlx.mlx_array,
    segs: []const dsv41_forward.Seg,
    verify_slot_idx: []const usize,
    planned: bool,
    verdicts_out: []@import("dsv41_dspark.zig").Verdict,
    accepteds_out: []usize,
) !void {
    const n_verifying = verify_slot_idx.len;
    if (n_verifying == 0) return;
    if (n_verifying > max_rows) return error.Dsv41RowsWidth;
    var verify_logits: [max_rows]mlx.mlx_array = undefined;
    var verify_ids: [max_rows][]const u32 = undefined;
    for (verify_slot_idx, 0..) |si, vi| {
        verify_logits[vi] = views[si];
        verify_ids[vi] = segs[si].ids;
    }
    return group_rt.evalGroupVerdicts(xfm, batch, verify_slot_idx, verify_logits[0..n_verifying], verify_ids[0..n_verifying], planned, verdicts_out, accepteds_out);
}

pub fn observeBatchedTick(xfm: *Trunk, tick_ns: u64) void {
    group_rt.observeBatchedTick(xfm, tick_ns);
}

/// One decode forward over the group's requests: runs grouped DSpark (`group_sched.Runtime.groupForward`) whenever any
/// slot in the batch is DSpark-eligible and fits in the joined row budget, else plain joined rows.
pub fn batchedForward(
    sch: BatchCtx,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    batch: *[]*Slot,
    next_tokens: []const u32,
    ctxs: []const *ForwardCtx,
    rope_offsets: []const u32,
    arm: sched.BatchArm,
    hidden_rows: ?*?[]mlx.mlx_array,
) ![]mlx.mlx_array {
    for (batch.*, ctxs) |slot, ctx| {
        ctx.enable_thinking = slot.enable_thinking;
        if (slotRequest(slot)) |r| r.thinking = slot.enable_thinking;
    }
    return group_rt.batchedForward(sch, allocator, xfm, batch, next_tokens, ctxs, rope_offsets, arm, hidden_rows);
}

/// A slot's request holds the decode state while it runs; the model parks it between requests.
pub fn initRequest(allocator: std.mem.Allocator, config: *const ModelConfig) !?dsv41_model.Request {
    _ = config;
    return try dsv41_model.Request.init(allocator, 0);
}

pub fn modelStateBytes(slot: *const sched.SlotConstView) u64 {
    return thought_point.dsv41StateBytes(slot);
}

pub fn parkedStateBytes(entry: LoadedView) u64 {
    const xfm = entry.trunk orelse return 0;
    const m = dsv41_state.modelOf(xfm) orelse return 0;
    if (!m.serves_rows and group_sched.singleRowStateActive(entry, xfm)) return 0;
    return thought_point.dsv41ModelStateBytes(entry);
}

/// Drops the parked state and unreleased live prefix points when admission reclaims them: a one-row load's one state,
/// a joined load's seats least recently used first until `ask.bytes` went (`dsv41_prefix.releaseSeats`).
pub fn releaseParked(entry: LoadedView, ask: sched.ParkedAsk) void {
    const xfm = entry.trunk orelse return;
    const m = dsv41_state.modelOf(xfm) orelse return;
    if (m.serves_rows) {
        const hc = entry.prefix_cache orelse return;
        const freed = if (@import("../billing/policy.zig").isPricingAblation())
            dsv41_prefix.releaseSeatsForVariant(hc, m, ask.bytes, ask.prompt, ask.has_tools, ask.media_limits)
        else
            dsv41_prefix.releaseSeatsFor(hc, m, ask.bytes, ask.prompt, ask.has_tools, ask.media_limits, null);
        if (freed > 0) group_sched.syncAndTrim();
        return;
    }
    // Single-row load with an active request owning the sole state: never reset or release it as parked.
    if (group_sched.singleRowStateActive(entry, xfm)) return;
    if (entry.prefix_cache) |hc| dsv41_prefix.releaseLive(hc, m, "admission");
    dsv41_model.resetState(m);
    group_sched.syncAndTrim();
}

/// The next exclusive request is admitted as soon as the slot leaves `decoding` and takes the record over, so a
/// commit at the cleanup drain would publish onto its state.
pub fn commitsAtCull(slot: *const sched.SlotConstView) bool {
    const xfm = slot.model.trunk orelse return false;
    return dsv41_state.modelOf(xfm) != null;
}

pub const prepare_commit_label = "DeepSeek row marker";
pub const cancelled_entry_label = "a DeepSeek entry";

/// Non-thinking requests under an armed LoopCD-Hidden load (`cd_omega != 0`) bypass the prefix cache completely
/// (lookup, write-through, live publish, and end-of-turn commit) so non-CD state never poisons thinking turns.
fn skipLoopCdPrefix(dsv: *const dsv41_model.Model, slot: *const Slot) bool {
    return if (dsv.loop) |lp| lp.cdArmed() and !slot.enable_thinking else false;
}

/// No-op on Cooler (`points_hold_state` is always true).
pub fn prepareCommit(_: *Slot) !void {}

pub fn publishLive(pub_ctx: PublishCtx, slot: *Slot, hc: *prefix_cache.HotPrefixCache, tokens: []const u32) void {
    thought_point.publishLive(pub_ctx, slot, hc, tokens);
}

pub fn commitOwn(
    hc: *prefix_cache.HotPrefixCache,
    slot: *Slot,
    gen: ?*Generator,
    tokens: []const u32,
    cps: ?[]transformer.SSMCheckpoint,
    prompt_len: usize,
) bool {
    const dsv = dsv41_state.modelOf(slot.model.trunk orelse return false) orelse return false;
    const drop_prefix = skipLoopCdPrefix(dsv, slot) or (if (slotRequest(slot)) |r| r.ablation != null else false);
    if (drop_prefix) {
        if (cps) |all| {
            const alloc = if (gen) |g| (g.ssm_checkpoint_alloc orelse hc.allocator) else hc.allocator;
            for (all) |*cp| cp.deinit(alloc);
            alloc.free(all);
        }
        return true;
    }
    const disk = if (hc.disk) |*d| d else return false;
    if (!disk.kvp_required) return false;
    // Under SSD-first KV-offload, a finished turn's `publishLive` has already kept its live seat points
    // (flushed with `.kvp` via `afterFlush`) or persisted an unseated turn's end point via `writeEndPoint`
    // (with `.kvp` via `afterWriteThrough`). Free any remaining prefill checkpoints and skip the generic
    // `commitWithRing` path, which runs after `publishLive` unbound `slot.request` in joined-rows mode.
    if (gen != null and hc.ssd_first) {
        if (cps) |all| {
            const alloc = gen.?.ssm_checkpoint_alloc orelse hc.allocator;
            for (all) |*cp| cp.deinit(alloc);
            alloc.free(all);
        }
        return true;
    }
    // Cancelled prefill (or non-SSD-first KV-offload fallback): commit with `slot.request` lent so
    // `commitKvOffloadSidecarFor` can snapshot the request's offload slot even when `m.serves_rows` is true.
    const lent = lendSlot(slot);
    defer if (lent) |l| l.end();
    const media = if (gen == null)
        prefix_cache.truncatedMediaKey(slot.media_chain, slot.vision_key, slot.media_start, tokens.len)
    else
        prefix_cache.MediaStamp.of(slot.vision_key, slot.media_start);
    const media_start: ?usize = if (media.start) |v| @as(usize, v) else null;
    const st = hc.commitWithMediaStateMeta(
        slot.cache,
        tokens,
        slot.has_tools,
        media.key,
        slot.cache_key,
        media_start,
        cps,
        null,
        prompt_len,
        .{
            .restored = slot.restored_disk,
            .media_chain = slot.media_chain,
            .slot_id = @intFromPtr(slot),
        },
    ) catch |err| {
        log.warn("[dsv41-prefix] kv-offload disk commit failed: {s}\n", .{mlx.settledErrorName(err)});
        return true;
    };
    if (st == .disk_only) {
        const s = dsv41_model.stateStream(dsv);
        hc.flushPendingDisk(s);
        if (hc.disk_only_written_id) |eid| {
            dsv41_prefix.commitKvOffloadSidecarFor(dsv, disk, eid, tokens.len);
        }
    }
    return true;
}

/// A restore point is the whole state, so a cancelled prefill with none restores as a miss.
pub fn cancelledNeedsCheckpoints() bool {
    return true;
}

/// With joined rows the restore installs into the slot's own request, lent until `restoreEnd`: it first takes the seat
/// its prompt continues (`dsv41_prefix.seatRequest`), whose parked state the lookup then rolls back in place.
/// On Cooler, reserves the state to the request's end before lookup so a restore asks the pool for nothing.
pub fn restoreTarget(slot: *Slot, xfm: *Trunk) ?sched.RestoreTarget {
    const dsv = dsv41_state.modelOf(xfm) orelse return null;
    dsv.lookup_ablation = if (slotRequest(slot)) |r| r.ablation else null;
    if (slotRequest(slot)) |r| r.thinking = slot.enable_thinking;
    if (skipLoopCdPrefix(dsv, slot)) {
        dsv.lookup_ablation = null;
        if (!dsv.serves_rows) if (slot.model.prefix_cache) |hc| dsv41_prefix.handover(hc, dsv, xfm.s);
        if (slot.skip_prefix_cache) |sp| sp.* = true;
        return null;
    }
    if (dsv.serves_rows) {
        // Nothing is lent at a lookup, so `restoreEnd` ends this lend by clearing it.
        std.debug.assert(dsv.bound == null);
        if (slotRequest(slot)) |r| if (slot.model.prefix_cache) |hc| {
            const rule: prefix_cache.MediaRule = .{ .vision_key = slot.vision_key, .media_start = slot.media_start, .chain = slot.media_chain };
            dsv41_prefix.seatRequest(hc, dsv, r, slot.full_prompt, slot.has_tools, rule.limits(), slot.request_id);
        };
        _ = dsv41_model.lendFor(dsv, slotRequest(slot));
    }
    {
        const had = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had);
        reserveSlot(dsv, slot, xfm) catch |e|
            log.warn("[dsv41-prefix] the request's state was not reserved before its lookup ({t}): its restore reserves it req={d}\n", .{ e, slot.request_id });
    }
    return .{ .rec = prefix_arch.recurrent("dsv41", dsv), .log_tag = "[dsv41-prefix]" };
}

/// The state the model runs reserved to `slot`'s request (`dsv41_prefix.reserveRequest`).
fn reserveSlot(dsv: *dsv41_model.Model, slot: *const Slot, xfm: *const Trunk) !void {
    try dsv41_prefix.reserveRequest(dsv, slot.full_prompt.len, slot.max_tokens, group_sched.slotPastEnd(slot, xfm));
}

/// What a load that joins rows parks beside its running requests: the other conversations' seats.
pub fn parkedBesideLive(entry: LoadedView) u64 {
    const dsv = dsv41_state.modelOf(entry.trunk orelse return 0) orelse return 0;
    if (!dsv.serves_rows) return 0;
    return if (entry.prefix_cache) |hc| dsv41_prefix.seatsBytes(hc, dsv) else 0;
}

/// A joined request's end, before its state parks on its seat (`Request.reset`): empty, unpublished, errored, or
/// orphan states park nothing (freeing `r.state` and clearing `live`, including any orphan prefill points).
pub fn parkState(slot: *Slot) void {
    const r = slotRequest(slot) orelse return;
    const had = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had);
    const seat = r.seat orelse {
        const m = r.model orelse return;
        if (!m.serves_rows) return;
        const had_state = r.state != null;
        r.dropState();
        if (had_state or mlx.engine.poolFree() > 0) group_sched.syncAndTrim();
        return;
    };
    const hc = slot.model.prefix_cache orelse {
        const has_model = r.model != null;
        const had_state = r.state != null;
        r.dropState();
        if (has_model and (had_state or mlx.engine.poolFree() > 0)) group_sched.syncAndTrim();
        return;
    };
    const live = &dsv41_prefix.lives(hc).recs[seat];
    const reusable = blk: {
        if (slot.error_code.* != null) break :blk false;
        const st = &(r.state orelse break :blk false);
        if (st.n == 0 or !live.ready or live.state_id != st.id or live.tokens.len == 0) break :blk false;
        const bound = @min(live.tokens.len, st.n);
        for (live.points.items) |p| if (p.pos <= bound) break :blk true;
        break :blk false;
    };
    if (!reusable) {
        live.clear(hc.allocator);
        const has_model = r.model != null;
        const had_state = r.state != null;
        r.dropState();
        if (has_model and (had_state or mlx.engine.poolFree() > 0)) group_sched.syncAndTrim();
        return;
    }
    if (live.open) {
        live.dropPointsPast(hc.allocator, @min(live.tokens.len, r.state.?.n));
        live.open = false;
    }
}

/// The restore has reads left that call nothing of the model (`sched.restorePause`): the lend goes, the seat stays.
pub fn restorePause(slot: *Slot, xfm: *Trunk) void {
    group_sched.restorePause(RestoreHooks, slot, xfm);
}

pub fn restoreResume(slot: *Slot, xfm: *Trunk) void {
    group_sched.restoreResume(RestoreHooks, slot, xfm);
}

const RestoreHooks = struct {
    pub const log_tag = "[dsv41-prefix]";
    pub fn modelOf(xfm: *Trunk) ?*dsv41_model.Model {
        return dsv41_state.modelOf(xfm);
    }
    pub fn servesMulti(dsv: *dsv41_model.Model) bool {
        return dsv.serves_rows;
    }
    pub fn assertBound(dsv: *dsv41_model.Model, slot: *Slot) void {
        std.debug.assert(dsv.bound == slotRequest(slot));
    }
    pub fn assertUnbound(dsv: *dsv41_model.Model) void {
        std.debug.assert(dsv.bound == null);
    }
    pub fn lendRestore(dsv: *dsv41_model.Model, slot: *Slot) void {
        _ = dsv41_model.lendFor(dsv, slotRequest(slot));
    }
    pub fn clearLiveAndReset(slot: *Slot, dsv: *dsv41_model.Model) void {
        if (slot.model.prefix_cache) |hc| if (dsv41_prefix.liveFor(hc, dsv)) |live| live.clear(hc.allocator);
        dsv41_model.resetState(dsv);
    }
    pub fn reserveSlot(dsv: *dsv41_model.Model, slot: *Slot, xfm: *Trunk) !void {
        return @This().reserve(dsv, slot, xfm);
    }
    fn reserve(dsv: *dsv41_model.Model, slot: *const Slot, xfm: *const Trunk) !void {
        return dsv41_prefix.reserveRequest(dsv, slot.full_prompt.len, slot.max_tokens, group_sched.slotPastEnd(slot, xfm));
    }
    pub fn heldBytes(dsv: *dsv41_model.Model) u64 {
        return if (dsv41_model.currentState(dsv) catch null) |st| @import("dsv41_store.zig").heldBytes(st) else 0;
    }
    pub fn storesExceed(dsv: *dsv41_model.Model, end: usize) bool {
        return dsv41_snapshot.storesExceed(dsv, end);
    }
    pub fn unbind(dsv: *dsv41_model.Model) void {
        dsv41_model.unbindRows(dsv, null);
    }
};

/// The lookup runs off any forward, where nothing is lent: the lend `restoreTarget` opened is the only one to end.
/// On a cold miss (`slot.cache.step == 0`), any evicted seat state (or pre-lookup reserve) is reset and trimmed before
/// `syncParked` lets `.parked` drop it; on a hit (`slot.cache.step > 0`) on Cooler, shrinks or resizes the stores to the
/// incoming request's own bill, or drops an unshrinkable oversized state back to cold prefill.
pub fn restoreEnd(slot: *Slot, xfm: *Trunk) void {
    defer if (dsv41_state.modelOf(xfm)) |dsv| {
        dsv.lookup_ablation = null;
    };
    group_sched.restoreEnd(RestoreHooks, slot, xfm);
}

/// The slot's DeepSeek request; null when it holds none.
fn slotRequest(slot: *Slot) ?*dsv41_model.Request {
    return if (slot.request.*) |*r| r.as(.dsv41, dsv41_model.Request) else null;
}

/// With joined rows a hook reads the slot's own state, lent for its span (`dsv41_model.lendFor`).
fn lendSlot(slot: *Slot) ?dsv41_model.Lent {
    const xfm = slot.model.trunk orelse return null;
    return dsv41_model.lendFor(dsv41_state.modelOf(xfm) orelse return null, slotRequest(slot));
}

pub fn writeThrough(
    hc: *prefix_cache.HotPrefixCache,
    slot: *Slot,
    entry_id: *?u64,
    prompt: []const u32,
    media: prefix_cache.MediaStamp,
    cps: []transformer.SSMCheckpoint,
    prompt_end: bool,
    _: mlx.mlx_stream,
) bool {
    _ = entry_id;
    const dsv = dsv41_state.modelOf(slot.model.trunk orelse return false) orelse return false;
    if (skipLoopCdPrefix(dsv, slot)) {
        // Nothing is staged, but a point at or past `MIN_PERSIST_TOKENS` was captured sharing the request's own row
        // buffers (`captureShared`): it goes now, as `writeThroughChain` releases it, or the next chunk's append copies
        // every shared buffer inside its plan's wide band and the forward fails `PlanEscape`.
        for (cps) |*cp| cp.release();
        return true;
    }
    const lent = lendSlot(slot);
    defer if (lent) |l| l.end();
    dsv41_prefix.writeThroughDsv41WithMeta(hc, dsv, slot.cache, prompt, slot.has_tools, media, .{
        .restored = slot.restored_disk,
        .media_chain = slot.media_chain,
    }, cps, if (prompt_end) .prompt_end else .chunk);
    return true;
}

pub fn armThoughtPoint(slot: *Slot, gen: *Generator, tier_takes_points: bool) void {
    thought_point.armDsv41ThoughtPoint(slot, gen, tier_takes_points);
}

pub fn afterSpecBlock(slot: *Slot, gen: *Generator, block: []const u32) void {
    const lent = lendSlot(slot);
    defer if (lent) |l| l.end();
    thought_point.writeDsv41ThoughtPoint(slot, gen, block);
}

pub fn endRequest(config: *const ModelConfig) void {
    if (!@import("../billing/ledger_plan.zig").ledgerArch(config)) dsv41_borrow.endRequest();
}

pub fn flushResident(entry: LoadedView, why: []const u8) void {
    dsv41_prefix.flushResident(entry, why);
}

const TestSlotBox = struct {
    kv: transformer.KVCache = .{ .entries = &.{}, .step = 0, .allocator = std.testing.allocator, .config = .dense },
    moe_off: usize = 0,
    req: ?sched.NativeRequest = null,
    ctx: ForwardCtx = undefined,
    gen: ?Generator = null,
    err_code: ?[]const u8 = null,
    cancelled: std.atomic.Value(bool) = .init(false),
    skip_pc: bool = false,
    slot: Slot = undefined,

    fn init(self: *TestSlotBox, xfm: ?*Trunk, cfg: ?*const ModelConfig, hc: ?*prefix_cache.HotPrefixCache) *Slot {
        self.* = .{};
        self.slot = .{
            .raw = @ptrCast(self),
            .model = .{ .config = cfg, .trunk = xfm, .prefix_cache = hc },
            .cache = &self.kv,
            .moe_seq_offset = &self.moe_off,
            .request = &self.req,
            .ctx = &self.ctx,
            .legacy_gen = &self.gen,
            .skip_prefix_cache = &self.skip_pc,
            .error_code = &self.err_code,
            .cancelled = &self.cancelled,
        };
        return &self.slot;
    }
};

test "an arch whose request state lives in the model restores into it under its own log tag and needs checkpoints from a cancelled prefill" {
    var xfm = testTrunk("deepseek_v41");
    xfm.config = .{ .model_type = "deepseek_v41" };
    var box: TestSlotBox = .{};
    const slot = box.init(&xfm, &xfm.config, null);
    // A model the hooks only name, and read only as a one-row load.
    const m = try std.testing.allocator.create(@import("dsv41_types.zig").Model);
    defer std.testing.allocator.destroy(m);
    m.* = .{
        .gpa = std.testing.allocator,
        .s = mlx.engine.stream(),
        .cfg = .{
            .layers = 0,
            .window = 8,
            .n_mtp = 0,
            .dim = 64,
            .hc_mult = 4,
            .vocab = 64,
            .max_pos = 64,
            .eps = 1e-6,
        },
        .serves_rows = false,
        .act = .bfloat16,
        .qat_on = false,
        .fused = true,
        .embed = .{ .w = .{} },
        .head = .{ .w = .{} },
        .norm = .{},
        .layers = &.{},
        .rope_plain = .{ .freqs = .{} },
        .rope_yarn = .{ .freqs = .{} },
        .loop = null,
    };
    defer if (m.dec_state) |*st| st.deinit();
    dsv41_state.of(&xfm).model = m;
    const target = restoreTarget(slot, &xfm).?;
    try std.testing.expectEqualStrings("[dsv41-prefix]", target.log_tag);
    try std.testing.expect(!target.takes_mtp);
    try std.testing.expect(cancelledNeedsCheckpoints());
    try std.testing.expect(commitsAtCull(&slot.asConst()));
    dsv41_state.of(&xfm).model = null;
    try std.testing.expect(restoreTarget(slot, &xfm) == null);
    try std.testing.expect(!commitsAtCull(&slot.asConst()));
}

test "a non-thinking DeepSeek slot under armed LoopCD-Hidden bypasses prefix restore, write-through, live publish, and commitOwn" {
    const gpa = std.testing.allocator;
    var xfm = testTrunk("deepseek_v41");
    xfm.config = .{ .model_type = "deepseek_v41" };
    var box: TestSlotBox = .{};
    const slot = box.init(&xfm, &xfm.config, null);
    slot.enable_thinking = false;

    const m = try gpa.create(dsv41_model.Model);
    defer gpa.destroy(m);
    m.serves_rows = false;
    var lp: dsv41_model.Loop = .{
        .meta = .{
            .core_start = 1,
            .core_end = 2,
            .passes = 2,
            .entry_rank = 4,
            .dim = 64,
            .hc = 4,
            .lora_scale = 1.0,
            .round = .trainer,
            .control = false,
            .entry_sha256 = @splat(0),
            .has_core = false,
            .has_coda = false,
        },
        .depth = 2,
        .entries = &.{},
        .core = &.{},
        .coda = &.{},
        .digest = 0xaaaa_aaaa_aaaa_aaaa,
        .cd_omega = 0.5,
    };
    m.loop = &lp;
    dsv41_state.of(&xfm).model = m;

    // 1. restoreTarget returns null and marks prefilling skip_prefix_cache.
    try std.testing.expect(restoreTarget(slot, &xfm) == null);
    try std.testing.expect(box.skip_pc);

    // 2. writeThrough returns true without touching prefix cache or live points, and releases every point the prefill
    //    captured sharing the request's rows (a held one makes the next chunk copy them inside its wide band: PlanEscape).
    var hc = prefix_cache.HotPrefixCache.init(gpa, 1 << 20);
    defer hc.deinit();
    var entry_id: ?u64 = null;
    const prompt = [_]u32{ 1, 2, 3, 4 };
    var wt_cps = [_]transformer.SSMCheckpoint{ .{ .pos = 2, .layers = try gpa.alloc(@import("../ssm_cache.zig").SSMCacheEntrySnapshot, 0) }, .{ .pos = 4, .layers = try gpa.alloc(@import("../ssm_cache.zig").SSMCacheEntrySnapshot, 0) } };
    defer for (&wt_cps) |*cp| cp.deinit(gpa);
    try std.testing.expect(writeThrough(&hc, slot, &entry_id, &prompt, .{}, &wt_cps, true, undefined));
    for (&wt_cps) |*cp| try std.testing.expect(cp.isReleased());
    try std.testing.expectEqual(@as(usize, 0), hc.entries.items.len);
    try std.testing.expect(!dsv41_prefix.liveOf(&hc).ready);

    // 3. publishLive returns early without populating live record or touching scheduler.
    var live_unflushed = std.atomic.Value(bool).init(false);
    publishLive(.{ .io = std.testing.io, .live_unflushed = &live_unflushed }, slot, &hc, &prompt);
    try std.testing.expect(!dsv41_prefix.liveOf(&hc).ready);

    // 4. commitOwn frees any SSM checkpoints without leaking and returns true.
    const cps = try gpa.alloc(transformer.SSMCheckpoint, 1);
    cps[0] = .{ .pos = 4, .layers = try gpa.alloc(@import("../ssm_cache.zig").SSMCacheEntrySnapshot, 0) };
    try std.testing.expect(commitOwn(&hc, slot, null, &prompt, cps, prompt.len));
    try std.testing.expectEqual(@as(usize, 0), hc.entries.items.len);

    // 5. Contrast: a thinking slot under armed LoopCD-Hidden does NOT skip commitOwn (returns false).
    slot.enable_thinking = true;
    try std.testing.expect(!commitOwn(&hc, slot, null, &prompt, null, prompt.len));
}

test "issue 1198: dsv41 commitOwn under ssd_first + kvp_required frees finished turn checkpoints without falling through unbound" {
    const gpa = std.testing.allocator;
    var xfm = testTrunk("deepseek_v41");
    xfm.config = .{ .model_type = "deepseek_v41" };
    var box: TestSlotBox = .{};
    const slot = box.init(&xfm, &xfm.config, null);
    const m = try gpa.create(dsv41_model.Model);
    defer gpa.destroy(m);
    m.gpa = gpa;
    m.serves_rows = true;
    m.bound = null;
    m.own_lent = false;
    m.loop = null;
    m.kv_offload = null;
    dsv41_state.of(&xfm).model = m;

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(std.testing.io, &buf)];
    var hc = prefix_cache.HotPrefixCache.initWithMem(gpa, 0, 0);
    defer hc.deinit();
    hc.ssd_first = true;
    hc.disk = try @import("../kv_disk_client.zig").DiskTier.init(gpa, std.testing.io, base, "dsv41-commitown-kvp", 0, 128);
    hc.disk.?.kvp_required = true;

    var gen: Generator = undefined;
    gen.ssm_checkpoint_alloc = gpa;
    const cps = try gpa.alloc(transformer.SSMCheckpoint, 1);
    cps[0] = .{ .pos = 32, .layers = try gpa.alloc(@import("../ssm_cache.zig").SSMCacheEntrySnapshot, 0) };
    const prompt = [_]u32{ 1, 2, 3, 4 };
    try std.testing.expect(commitOwn(&hc, slot, &gen, &prompt, cps, prompt.len));
    try std.testing.expectEqual(@as(usize, 0), hc.disk.?.entryCount());
}

test "R2L-04: single-row DeepSeek restoreTarget under skipLoopCdPrefix hands over live record before state reset" {
    const gpa = std.testing.allocator;
    var xfm = testTrunk("deepseek_v41");
    xfm.config = .{ .model_type = "deepseek_v41" };
    var hc = prefix_cache.HotPrefixCache.init(gpa, 1 << 20);
    defer hc.deinit();
    var box: TestSlotBox = .{};
    const slot = box.init(&xfm, &xfm.config, &hc);
    slot.enable_thinking = false;

    const m = try gpa.create(dsv41_model.Model);
    defer gpa.destroy(m);
    m.gpa = gpa;
    m.serves_rows = false;
    m.bound = null;
    m.dec_state = null;
    var lp: dsv41_model.Loop = .{
        .meta = .{
            .core_start = 1,
            .core_end = 2,
            .passes = 2,
            .entry_rank = 4,
            .dim = 64,
            .hc = 4,
            .lora_scale = 1.0,
            .round = .trainer,
            .control = false,
            .entry_sha256 = @splat(0),
            .has_core = false,
            .has_coda = false,
        },
        .depth = 2,
        .entries = &.{},
        .core = &.{},
        .coda = &.{},
        .digest = 0xaaaa_aaaa_aaaa_aaaa,
        .cd_omega = 0.5,
    };
    m.loop = &lp;
    dsv41_state.of(&xfm).model = m;

    const live = dsv41_prefix.liveOf(&hc);
    live.tokens = try gpa.dupe(u32, &.{ 10, 20, 30, 40 });
    live.ready = true;
    defer live.clear(gpa);

    try std.testing.expect(restoreTarget(slot, &xfm) == null);
    try std.testing.expect(!dsv41_prefix.liveOf(&hc).ready);
}

test "streamed DeepSeek coolerRows joins rows with working-set headroom" {
    try std.testing.expectEqual(@as(usize, 1), sched.streamedRowsCap(384, 8, 0, 16));
    try std.testing.expectEqual(@as(usize, 1), sched.streamedRowsCap(384, 8, 55, 16));
    try std.testing.expectEqual(@as(usize, 2), sched.streamedRowsCap(384, 8, 56, 16));
    try std.testing.expectEqual(@as(usize, 2), sched.streamedRowsCap(384, 8, 64, 16));
    try std.testing.expectEqual(@as(usize, 5), sched.streamedRowsCap(384, 8, 128, 16));
    try std.testing.expectEqual(@as(usize, 16), sched.streamedRowsCap(384, 8, 262, 16));
    try std.testing.expectEqual(@as(usize, 1), sched.streamedRowsCap(8, 3, 5, 16));
    try std.testing.expectEqual(@as(usize, 2), sched.streamedRowsCap(8, 3, 6, 16));
    try std.testing.expectEqual(@as(usize, 3), sched.streamedRowsCap(8, 2, 6, 16));
    var cfg = ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true };
    cfg.setOwnConfig(try dsv41_config.releaseStqForTest());
    // Unset or tight streamed cache stays exclusive (1 row).
    try std.testing.expectEqual(@as(usize, 1), coolerRows(&cfg).rows);
    cfg.expert_cache_slots = 34;
    try std.testing.expectEqual(@as(usize, 1), coolerRows(&cfg).rows);
    // Roomy streamed cache unlocks joined rows capped by working-set headroom on Cooler.
    cfg.expert_cache_slots = 48;
    try std.testing.expectEqual(@min(sched.hwJoinedRowsMax(), @as(usize, 2)), coolerRows(&cfg).rows);
    cfg.expert_cache_slots = 113;
    try std.testing.expectEqual(@min(sched.hwJoinedRowsMax(), @as(usize, 6)), coolerRows(&cfg).rows);
    cfg.expert_cache_slots = 320;
    try std.testing.expectEqual(@min(sched.hwJoinedRowsMax(), @as(usize, 40)), coolerRows(&cfg).rows);
    cfg.expert_cache_slots = 384;
    try std.testing.expectEqual(sched.hwJoinedRowsMax(), coolerRows(&cfg).rows);
    try std.testing.expect(batches(&cfg));
}

test "dsv41 groupForward error unwind resets plain slots even when st.n still equals ctx.cache.step" {
    const testing = std.testing;
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    const m = try testing.allocator.create(dsv41_model.Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 0, .window = 4 },
        .serves_rows = true,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = mlx.mlx_array_new() },
        .head = .{ .w = mlx.mlx_array_new() },
        .norm = mlx.mlx_array_new(),
        .layers = &.{},
        .rope_plain = .{ .freqs = mlx.mlx_array_new() },
        .rope_yarn = .{ .freqs = mlx.mlx_array_new() },
    };
    defer m.deinit();

    var xfm = testTrunk("deepseek_v41");
    xfm.s = s;
    xfm.arch = .dsv41;
    dsv41_state.of(&xfm).model = m;
    defer dsv41_state.of(&xfm).model = null;

    var req_plain: dsv41_model.Request = .{ .model = m };
    defer req_plain.deinit();
    req_plain.state = .{ .gpa = testing.allocator, .n = 5, .layers = try testing.allocator.alloc(@import("dsv41_store.zig").LState, 0) };
    var req_verify: dsv41_model.Request = .{ .model = m };
    defer req_verify.deinit();
    req_verify.state = .{ .gpa = testing.allocator, .n = 5, .layers = try testing.allocator.alloc(@import("dsv41_store.zig").LState, 0) };

    var kv0 = try @import("../kv_cache.zig").KVCache.init(testing.allocator, 0);
    defer kv0.deinit();
    kv0.step = 5;
    var kv1 = try @import("../kv_cache.zig").KVCache.init(testing.allocator, 0);
    defer kv1.deinit();
    kv1.step = 5;
    var off0: usize = 0;
    var off1: usize = 0;
    var ctx0 = ForwardCtx{ .cache = &kv0, .moe_seq_offset = &off0, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var ctx1 = ForwardCtx{ .cache = &kv1, .moe_seq_offset = &off1, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    dsv41_state.ctxOf(&ctx0).request = &req_plain;
    dsv41_state.ctxOf(&ctx1).request = &req_verify;
    const reqs = [_]*dsv41_model.Request{ &req_plain, &req_verify };
    try dsv41_forward.beginVerifyReq(m, &req_verify, 2);

    // Simulate extendRows mutating layer state before advancePass updates st.n (so st.n == ctx.cache.step == 5).
    group_rt.unwindGroupForwardOnError(&xfm, m, &.{ &ctx0, &ctx1 }, &reqs, &.{ null, &ctx1 }, true);
    try testing.expect(req_plain.state == null);
    try testing.expectEqual(@as(usize, 0), ctx0.cache.step);
    // Verifying slot was rolled back cleanly to n0 == ctx.cache.step by dsv41DropGroupVerify.
    try testing.expect(req_verify.state != null);
    try testing.expectEqual(@as(usize, 5), ctx1.cache.step);

    // resetAllSlotsOnError (used by plainBatchedForward and post-finish groupForward OOM) resets all slots.
    group_rt.resetAllSlotsOnError(m, &.{ &ctx0, &ctx1 }, &reqs);
    try testing.expect(req_verify.state == null);
    try testing.expectEqual(@as(usize, 0), ctx1.cache.step);
}

test "dsv41 groupForward error unwind resets verifying slots committed before a late finish failure" {
    const testing = std.testing;
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    const m = try testing.allocator.create(dsv41_model.Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 0, .window = 4 },
        .serves_rows = true,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = mlx.mlx_array_new() },
        .head = .{ .w = mlx.mlx_array_new() },
        .norm = mlx.mlx_array_new(),
        .layers = &.{},
        .rope_plain = .{ .freqs = mlx.mlx_array_new() },
        .rope_yarn = .{ .freqs = mlx.mlx_array_new() },
    };
    defer m.deinit();

    var xfm = testTrunk("deepseek_v41");
    xfm.s = s;
    xfm.arch = .dsv41;
    dsv41_state.of(&xfm).model = m;
    defer dsv41_state.of(&xfm).model = null;

    var req_plain: dsv41_model.Request = .{ .model = m };
    defer req_plain.deinit();
    req_plain.state = .{ .gpa = testing.allocator, .n = 5, .layers = try testing.allocator.alloc(@import("dsv41_store.zig").LState, 0) };
    var req_verify: dsv41_model.Request = .{ .model = m };
    defer req_verify.deinit();
    req_verify.state = .{ .gpa = testing.allocator, .n = 5, .layers = try testing.allocator.alloc(@import("dsv41_store.zig").LState, 0) };

    var kv0 = try @import("../kv_cache.zig").KVCache.init(testing.allocator, 0);
    defer kv0.deinit();
    kv0.step = 5;
    var kv1 = try @import("../kv_cache.zig").KVCache.init(testing.allocator, 0);
    defer kv1.deinit();
    kv1.step = 5;
    var off0: usize = 0;
    var off1: usize = 0;
    var ctx0 = ForwardCtx{ .cache = &kv0, .moe_seq_offset = &off0, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var ctx1 = ForwardCtx{ .cache = &kv1, .moe_seq_offset = &off1, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    dsv41_state.ctxOf(&ctx0).request = &req_plain;
    dsv41_state.ctxOf(&ctx1).request = &req_verify;
    const reqs = [_]*dsv41_model.Request{ &req_plain, &req_verify };

    // Case 1: Error while snapshot is still open -> rolls verifying slot back to n0 == ctx.cache.step.
    try dsv41_forward.beginVerifyReq(m, &req_verify, 3);
    req_verify.state.?.n = 8;
    group_rt.unwindGroupForwardOnError(&xfm, m, &.{ &ctx0, &ctx1 }, &reqs, &.{ null, &ctx1 }, true);
    try testing.expect(req_plain.state == null);
    try testing.expectEqual(@as(usize, 0), ctx0.cache.step);
    try testing.expect(req_verify.state != null);
    try testing.expect(req_verify.state.?.verify == null);
    try testing.expectEqual(@as(usize, 5), req_verify.state.?.n);
    try testing.expectEqual(@as(usize, 5), ctx1.cache.step);

    // Case 2: finishVerifyJoined already advanced st.n = 7 and dropped st.verify = null, then narrow.finish() failed
    // before `opened_ctxs` cleared: verifying slot must be reset rather than left half-committed with st.n != ctx.cache.step.
    req_plain.state = .{ .gpa = testing.allocator, .n = 6, .layers = try testing.allocator.alloc(@import("dsv41_store.zig").LState, 0) };
    kv0.step = 5;
    req_verify.state.?.n = 7;
    kv1.step = 5;
    group_rt.unwindGroupForwardOnError(&xfm, m, &.{ &ctx0, &ctx1 }, &reqs, &.{ null, &ctx1 }, true);
    try testing.expect(req_plain.state == null);
    try testing.expectEqual(@as(usize, 0), ctx0.cache.step);
    try testing.expect(req_verify.state == null);
    try testing.expectEqual(@as(usize, 0), ctx1.cache.step);
}

test "dsv41 Request.deinit on a leased seated request clears m.lessee and seat.req.deinit never re-parks onto itself" {
    const testing = std.testing;
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    const m = try testing.allocator.create(dsv41_model.Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 0, .window = 4 },
        .serves_rows = true,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = mlx.mlx_array_new() },
        .head = .{ .w = mlx.mlx_array_new() },
        .norm = mlx.mlx_array_new(),
        .layers = &.{},
        .rope_plain = .{ .freqs = mlx.mlx_array_new() },
        .rope_yarn = .{ .freqs = mlx.mlx_array_new() },
    };
    defer m.deinit();
    try dsv41_model.setSeats(m, 1);

    var req: dsv41_model.Request = .{};
    dsv41_model.takeSeat(m, &req, 0);
    m.lessee = &req;
    // Deinit directly (without reset) on a leased seated request must clear m.lessee and release seat.holder.
    req.deinit();
    try testing.expectEqual(@as(?*const dsv41_model.Request, null), m.lessee);
    try testing.expectEqual(@as(?*dsv41_model.Request, null), m.seats[0].holder);
    // Lending seat.req can leave seat.req.model set; m.deinit() -> seat.req.deinit() must not trip seat.holder == self.
    m.seats[0].req.model = m;
}

test "dsv41 Request.deinit trims pre-reserved slack rows before parking onto seat" {
    const testing = std.testing;
    const store = @import("dsv41_store.zig");
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    const m = try testing.allocator.create(dsv41_model.Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 1, .window = 4 },
        .serves_rows = true,
        .act = .float32,
        .qat_on = false,
        .embed = .{ .w = mlx.mlx_array_new() },
        .head = .{ .w = mlx.mlx_array_new() },
        .norm = mlx.mlx_array_new(),
        .layers = &.{},
        .rope_plain = .{ .freqs = mlx.mlx_array_new() },
        .rope_yarn = .{ .freqs = mlx.mlx_array_new() },
    };
    defer m.deinit();
    try dsv41_model.setSeats(m, 1);

    var req: dsv41_model.Request = .{};
    dsv41_model.takeSeat(m, &req, 0);

    const layers = try testing.allocator.alloc(store.LState, 1);
    var comp: store.Rows = .{ .width = 128, .dtype = .float32 };
    try comp.bind(4096, s);
    comp.used = 64;
    layers[0] = .{ .win = try store.Ring.init(4, 4, .float32, s), .comp = comp };
    req.state = .{ .gpa = testing.allocator, .n = 64, .reach = 4096, .layers = layers };
    const cap_before = req.state.?.layers[0].comp.?.cap;

    // Deinit directly (e.g. cleanup without reset) must trim reserved slack down before parking on seat 0.
    req.deinit();
    const parked = m.seats[0].req.state orelse return error.ExpectedParkedState;
    try testing.expect(parked.layers[0].comp.?.cap < cap_before);
}

test "epoch-move suppression: dsv41 grouped cost and gate skip samples when any batch slot moved epoch" {
    const testing = std.testing;

    var box0: TestSlotBox = .{};
    var box1: TestSlotBox = .{};
    const slot0 = box0.init(null, null, null);
    const slot1 = box1.init(null, null, null);
    var g0: Generator = undefined;
    g0.work_epoch = 1;
    g0.epoch_moved = false;
    g0.mtp_regime_clock = .{};
    g0.mtp_serial_clock = .{};
    g0.mtp_serial_warm = 0;
    g0.spec_round_prev_width = null;
    g0.spec_round_prev_width2 = null;
    const g1 = g0;
    box0.gen = g0;
    box1.gen = g1;
    const batch = [_]*Slot{ slot0, slot1 };
    try testing.expect(!group_sched.anyEpochMoved(&batch));

    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(cost_policy, true);
    gs.cost.observePlain(2, 18.0);
    gs.gates[2].serial_ms = 10.0;
    gs.observeVerify(2, 6, 4.0, 20.0, 2.0, 5, false, group_sched.anyEpochMoved(&batch));
    try testing.expectEqual(@as(u32, 1), gs.cost.row_samples);
    try testing.expectEqual(@as(u32, 1), gs.gates[2].window);
    const row_ms_before = gs.cost.row_ms;
    const gate_ms_before = gs.gates[2].ms;
    const plain_ms_before = gs.cost.plain_ms[2];

    // One slot moves epoch: both group verify and group plain must skip updates.
    box1.gen.?.enterEpoch(2);
    try testing.expect(group_sched.anyEpochMoved(&batch));
    gs.observeVerify(2, 6, 50.0, 500.0, 50.0, 5, false, group_sched.anyEpochMoved(&batch));
    try testing.expectEqual(@as(u32, 1), gs.cost.row_samples);
    try testing.expectEqual(row_ms_before, gs.cost.row_ms);
    try testing.expectEqual(@as(u32, 1), gs.gates[2].window);
    try testing.expectEqual(gate_ms_before, gs.gates[2].ms);

    gs.observePlain(2, 500.0, null, group_sched.anyEpochMoved(&batch));
    try testing.expectEqual(plain_ms_before, gs.cost.plain_ms[2]);
    try testing.expectEqual(@as(u32, 0), gs.gates[2].plain_tokens);

    gs.observePlain(2, 500.0, 10.0, group_sched.anyEpochMoved(&batch));
    try testing.expectEqual(plain_ms_before, gs.cost.plain_ms[2]);
    try testing.expectEqual(@as(u32, 1), gs.gates[2].window);
}

test "dsv41 State.group_sched isolates per-model gates/cost, pins cost_policy priors, and applies zero-token + reprice guards" {
    var st_resident: dsv41_state.State = .{};
    var st_streamed: dsv41_state.State = .{};
    st_resident.group_sched.ensure(cost_policy, true);
    st_streamed.group_sched.ensure(cost_policy, false);

    try std.testing.expectApproxEqAbs(@as(f64, 24.0), st_resident.group_sched.cost.base_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), st_resident.group_sched.cost.row_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 4.5), st_resident.group_sched.cost.draft_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 35.0), st_streamed.group_sched.cost.base_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), st_streamed.group_sched.cost.row_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), st_streamed.group_sched.cost.draft_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.02), cost_policy.plain_row_drift, 1e-9);
    try std.testing.expectEqual(@as(?f64, null), cost_policy.resident.plain_row_drift);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), cost_policy.resident.outlier_cap_mult, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.08), cost_policy.streamed.plain_row_drift.?, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), cost_policy.streamed.outlier_cap_mult, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.02), st_resident.group_sched.cost.plain_row_drift, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), st_resident.group_sched.cost.outlier_cap_mult, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.08), st_streamed.group_sched.cost.plain_row_drift, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), st_streamed.group_sched.cost.outlier_cap_mult, 1e-9);
    try std.testing.expect(cost_policy.require_measured_plain);
    try std.testing.expect(cost_policy.guard_sparse_verify);
    try std.testing.expectEqual(@as(usize, 0), cost_policy.resident.cliff_rows);
    try std.testing.expectEqual(@as(usize, @import("sushi_trellis").kernels.DECODE_ROWS_MAX), cost_policy.streamed.cliff_rows);
    try std.testing.expectEqual(@as(usize, 0), st_resident.group_sched.cost.cliff_rows);
    try std.testing.expectEqual(@as(usize, @import("sushi_trellis").kernels.DECODE_ROWS_MAX), st_streamed.group_sched.cost.cliff_rows);
    try std.testing.expectEqual(group_policy.RowAlpha{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } }, cost_policy.row_alpha);
    try std.testing.expect(GroupTraits.deferred_tick_obs);
    try std.testing.expectEqual(@as(u32, 1), st_resident.group_sched.gates[0].reprobe_scale);
    for (1..max_rows + 1) |n| {
        try std.testing.expectEqual(@as(u32, @intCast(n)), st_resident.group_sched.gates[n].reprobe_scale);
        try std.testing.expectEqual(@as(u32, @intCast(n)), st_streamed.group_sched.gates[n].reprobe_scale);
    }

    // Mutating one model's State.group_sched never leaks into a second model's State.
    st_resident.group_sched.draft_rr = 7;
    st_resident.group_sched.cost.observePlain(8, 40.0);
    st_resident.group_sched.gates[8].mode = .plain;
    try std.testing.expectEqual(@as(usize, 0), st_streamed.group_sched.draft_rr);
    try std.testing.expectEqual(@as(f64, 0), st_streamed.group_sched.cost.plain_ms[8]);
    try std.testing.expectEqual(@TypeOf(st_streamed.group_sched.gates[8].mode).rounds, st_streamed.group_sched.gates[8].mode);

    // Zero-token verify rounds never corrupt the cost gate (with measured plain_ms[2], row_samples still updates).
    st_streamed.group_sched.cost.observePlain(2, 20.0);
    st_streamed.group_sched.observeVerify(2, 6, 4.0, 28.0, 1.0, 0, false, false);
    try std.testing.expectEqual(@as(u32, 1), st_streamed.group_sched.cost.row_samples);
    try std.testing.expectEqual(@as(u32, 0), st_streamed.group_sched.gates[2].window);

    // Plain batch observations advance plain_tokens by n and cleanly reprice stale serial_ms on ticks 2 and 3.
    st_resident.group_sched.gates[8] = .{
        .cfg = .{ .episode_reprice = true },
        .mode = .plain,
        .ms = 392.0,
        .tokens = 80.0,
        .serial_ms = 2.0,
        .retrial = 64,
        .reprobe_scale = 8,
    };
    st_resident.group_sched.observePlain(8, 42.4, null, false);
    st_resident.group_sched.observePlain(8, 42.4, null, false);
    st_resident.group_sched.observePlain(8, 42.4, null, false);
    try std.testing.expectApproxEqAbs(@as(f64, 5.30), st_resident.group_sched.gates[8].serial_ms.?, 1e-9);
    try std.testing.expectEqual(@import("../spec_cost_gate.zig").Action.round, st_resident.group_sched.gates[8].next());

    // State.deinit resets group_sched cleanly.
    st_resident.deinit(std.testing.allocator);
    try std.testing.expect(!st_resident.group_sched.inited);
    try std.testing.expectEqual(@as(usize, 0), st_resident.group_sched.draft_rr);
}

test "grouped plain census leaves rows_hist scoped to rounds and classifies max_rows <= 1 as ineligible" {
    const testing = std.testing;
    try testing.expectEqual(group_policy.PlainReason.ineligible, group_policy.classifyGroupPlain(null, 3, false));
    try testing.expectEqual(group_policy.PlainReason.ineligible, group_policy.classifyGroupPlain(0, 1, false));
    try testing.expectEqual(group_policy.PlainReason.ineligible, group_policy.classifyGroupPlain(0, 1, true));
    try testing.expectEqual(group_policy.PlainReason.cap, group_policy.classifyGroupPlain(0, 3, true));
    try testing.expectEqual(group_policy.PlainReason.gain, group_policy.classifyGroupPlain(0, 3, false));

    var prompt_buf = [_]u32{ 1, 2 };
    var gen_elig: Generator = undefined;
    gen_elig.drafter_on = true;
    gen_elig.done = false;
    gen_elig.spec_disabled_runtime = false;
    gen_elig.sampling = .{};
    gen_elig.top_logprobs = null;
    gen_elig.max_tokens = 32;
    gen_elig.completion_tokens = 0;
    gen_elig.opts = .{ .max_mtp_ctx = 4096 };
    gen_elig.prompt_ids_owned = &prompt_buf;
    gen_elig.generated_ids = .empty;
    gen_elig.drafter_diag = .off;
    gen_elig.drafter_policy = .{};
    gen_elig.drafter_stats = .{ .rounds = 2 };
    gen_elig.drafter_stats.rows_hist[3] = 2;

    var gen_max1 = gen_elig;
    gen_max1.drafter_policy.range.max_rows = 1;
    gen_max1.drafter_stats = .{};

    try testing.expect(group_sched.slotWantsGroupDraft(&gen_elig, GroupTraits.groupEligible(&gen_elig)));
    try testing.expect(!group_sched.slotWantsGroupDraft(&gen_max1, GroupTraits.groupEligible(&gen_max1)));

    var box_elig: TestSlotBox = .{};
    var box_max1: TestSlotBox = .{};
    const slot_elig = box_elig.init(null, null, null);
    const slot_max1 = box_max1.init(null, null, null);
    box_elig.gen = gen_elig;
    box_max1.gen = gen_max1;

    group_rt.recordPlainBatch(null, &.{ slot_elig, slot_max1 }, null, 12_000_000, .cap);

    const st_elig = box_elig.gen.?.drafter_stats;
    try testing.expectEqual(@as(u64, 1), st_elig.group_plain);
    try testing.expectEqual(@as(u64, 12_000_000), st_elig.group_plain_ns);
    try testing.expectEqual(@as(u64, 1), st_elig.group_plain_cap);
    try testing.expectEqual(@as(u64, 0), st_elig.group_plain_inelig);
    try testing.expectEqual(@as(u32, 0), st_elig.rows_hist[1]);
    try testing.expectEqual(@as(u32, 2), st_elig.rows_hist[3]);

    const st_max1 = box_max1.gen.?.drafter_stats;
    try testing.expectEqual(@as(u64, 1), st_max1.group_plain);
    try testing.expectEqual(@as(u64, 0), st_max1.group_plain_cap);
    try testing.expectEqual(@as(u64, 1), st_max1.group_plain_inelig);
    try testing.expectEqual(@as(u32, 0), st_max1.rows_hist[1]);
}

test "allocateDraftWidths cold-start uniform priors split evenly at N=8, cap=16" {
    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(5);
    const priors: [8]f32 = @splat(0.75);
    var out: [8]u32 = undefined;
    allocateDraftWidths(8, 16, &mins, &maxs, &priors, 0, &out);
    try std.testing.expectEqual([8]u32{ 2, 2, 2, 2, 2, 2, 2, 2 }, out);
}

test "allocateDraftWidths non-divisible uniform priors rotate fairly with rr_offset" {
    const mins: [6]usize = @splat(1);
    const maxs: [6]usize = @splat(5);
    const priors: [6]f32 = @splat(0.75);
    var out0: [6]u32 = undefined;
    allocateDraftWidths(6, 16, &mins, &maxs, &priors, 0, &out0);
    try std.testing.expectEqual([6]u32{ 3, 3, 3, 3, 2, 2 }, out0);

    var out2: [6]u32 = undefined;
    allocateDraftWidths(6, 16, &mins, &maxs, &priors, 2, &out2);
    try std.testing.expectEqual([6]u32{ 2, 2, 3, 3, 3, 3 }, out2);

    var sum2: u32 = 0;
    for (out2) |w| sum2 += w;
    try std.testing.expectEqual(@as(u32, 16), sum2);
}

test "allocateDraftWidths concentrates widths on high-prior slots in heterogeneous mixed batches" {
    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(5);
    const priors = [8]f32{ 0.95, 0.95, 0.95, 0.50, 0.50, 0.50, 0.50, 0.50 };
    var out: [8]u32 = undefined;
    allocateDraftWidths(8, 16, &mins, &maxs, &priors, 0, &out);

    var sum: u32 = 0;
    for (out) |w| sum += w;
    try std.testing.expectEqual(@as(u32, 16), sum);
    for (out[0..3]) |w| try std.testing.expect(w >= 3 and w <= 4);
    for (out[3..8]) |w| try std.testing.expectEqual(@as(u32, 1), w);
}

test "allocateDraftWidths spills excess rows past tight max_d without exceeding bounds" {
    const mins: [4]usize = @splat(1);
    const maxs = [4]usize{ 2, 2, 5, 5 };
    const priors = [4]f32{ 0.98, 0.98, 0.70, 0.70 };
    var out: [4]u32 = undefined;
    allocateDraftWidths(4, 14, &mins, &maxs, &priors, 0, &out);

    try std.testing.expectEqual([4]u32{ 2, 2, 5, 5 }, out);
    var sum: u32 = 0;
    for (out, maxs) |w, hi| {
        try std.testing.expect(w >= 1 and w <= hi);
        sum += w;
    }
    try std.testing.expect(sum <= 14);
}

test "allocateDraftWidths clamps forced min_d so every slot keeps >= 1 and sum <= cap" {
    const mins: [8]usize = @splat(4);
    const maxs: [8]usize = @splat(5);
    const priors: [8]f32 = @splat(0.75);
    var out: [8]u32 = undefined;
    allocateDraftWidths(8, 16, &mins, &maxs, &priors, 0, &out);

    var sum: u32 = 0;
    for (out) |w| {
        try std.testing.expect(w >= 1);
        sum += w;
    }
    try std.testing.expect(sum <= 16);
}

test "allocateDraftWidths handles non-finite and extreme priors and guard cases safely" {
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    const mins: [4]usize = @splat(1);
    const maxs: [4]usize = @splat(5);
    const priors = [4]f32{ nan, 0.0, 1.0, inf };
    var out: [4]u32 = undefined;
    allocateDraftWidths(4, 12, &mins, &maxs, &priors, 0, &out);

    var sum: u32 = 0;
    for (out, maxs) |w, hi| {
        try std.testing.expect(w >= 1 and w <= hi);
        sum += w;
    }
    try std.testing.expectEqual(@as(u32, 12), sum);

    // Guard paths: cap < n_drafting or any max_d[i] == 0 zeroes out_widths.
    var guarded: [4]u32 = @splat(99);
    allocateDraftWidths(4, 3, &mins, &maxs, &priors, 0, &guarded);
    try std.testing.expectEqual([4]u32{ 0, 0, 0, 0 }, guarded);

    guarded = @splat(99);
    const zero_maxs = [4]usize{ 3, 0, 3, 3 };
    allocateDraftWidths(4, 12, &mins, &zero_maxs, &priors, 0, &guarded);
    try std.testing.expectEqual([4]u32{ 0, 0, 0, 0 }, guarded);
}

test "dsv41 grouped .rows pushRowsLmHeadNax eligibility predicate requires unseeded non-greedy slots and > 8 rows" {
    const testing = std.testing;
    const exl3 = @import("sushi_trellis");
    const prof = exl3.device.withProfile(exl3.device.Profile.from("g17d", .{ .major = 26, .minor = 2 }, false));
    defer prof.end();

    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    const m = try testing.allocator.create(dsv41_model.Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 0, .window = 4 },
        .serves_rows = true,
        .dspark_exact = true,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = mlx.mlx_array_new() },
        .head = .{ .w = mlx.mlx_array_new() },
        .norm = mlx.mlx_array_new(),
        .layers = &.{},
        .rope_plain = .{ .freqs = mlx.mlx_array_new() },
        .rope_yarn = .{ .freqs = mlx.mlx_array_new() },
    };
    defer m.deinit();

    var b_unseeded0: TestSlotBox = .{};
    var b_unseeded1: TestSlotBox = .{};
    var b_greedy: TestSlotBox = .{};
    var b_seeded: TestSlotBox = .{};
    const s_unseeded0 = b_unseeded0.init(null, null, null);
    const s_unseeded1 = b_unseeded1.init(null, null, null);
    const s_greedy = b_greedy.init(null, null, null);
    const s_seeded = b_seeded.init(null, null, null);
    var g_unseeded: Generator = undefined;
    g_unseeded.sampling = .{ .temperature = 0.8, .top_p = 0.95, .seed = null };
    var g_greedy = g_unseeded;
    g_greedy.sampling = .{ .temperature = 0.0, .seed = null };
    var g_seeded = g_unseeded;
    g_seeded.sampling = .{ .temperature = 0.8, .top_p = 0.95, .seed = 7 };
    b_unseeded0.gen = g_unseeded;
    b_unseeded1.gen = g_unseeded;
    b_greedy.gen = g_greedy;
    b_seeded.gen = g_seeded;

    const all_unseeded = [_]*Slot{ s_unseeded0, s_unseeded1 };
    const with_greedy = [_]*Slot{ s_unseeded0, s_greedy };
    const with_seeded = [_]*Slot{ s_unseeded0, s_seeded };

    try testing.expect(group_sched.allSlotsUnseededNonGreedy(&all_unseeded));
    try testing.expect(!group_sched.allSlotsUnseededNonGreedy(&with_greedy));
    try testing.expect(!group_sched.allSlotsUnseededNonGreedy(&with_seeded));
    try testing.expect(!group_sched.allSlotsUnseededNonGreedy(&.{}));

    // Enabled only when dspark_exact == true, > 8 total rows, and every slot is unseeded non-greedy.
    try testing.expect(group_sched.batchAllowsLmHeadNax(m.dspark_exact, &all_unseeded, 9));
    try testing.expect(group_sched.batchAllowsLmHeadNax(m.dspark_exact, &all_unseeded, 16));
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.dspark_exact, &all_unseeded, 8));
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.dspark_exact, &with_greedy, 16));
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.dspark_exact, &with_seeded, 16));

    // When dspark_exact == false, rowsOf(.rows).lm_head_nax is already true by default; override is unneeded.
    m.dspark_exact = false;
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.dspark_exact, &all_unseeded, 16));
    m.dspark_exact = true;

    // Also checks fallback to slot.sampling when legacy_gen is null, deterministic argmax configs, and NaN safety.
    b_unseeded0.gen = null;
    s_unseeded0.sampling = .{ .temperature = 0.8, .seed = null };
    try testing.expect(group_sched.batchAllowsLmHeadNax(m.dspark_exact, &all_unseeded, 12));
    s_unseeded0.sampling.top_k = 1;
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.dspark_exact, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.8, .top_p = 0.0, .seed = null };
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.dspark_exact, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.8, .top_p = std.math.nan(f32), .seed = null };
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.dspark_exact, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.8, .min_p = 1.0, .seed = null };
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.dspark_exact, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.8, .min_p = std.math.nan(f32), .seed = null };
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.dspark_exact, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = std.math.nan(f32), .seed = null };
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.dspark_exact, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.8, .seed = 42 };
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.dspark_exact, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.0, .seed = null };
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.dspark_exact, &all_unseeded, 12));
}

test "dsv41 evalGroupVerdicts batches multi-slot verdicts with greedy and seeded parity" {
    const testing = std.testing;
    const dspark = @import("dsv41_dspark.zig");
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    var xfm = testTrunk("deepseek_v41");
    xfm.s = s;
    xfm.arch = .dsv41;

    const vocab: usize = 16;
    const n_slots: usize = 3;
    const id0 = [_]u32{ 1, 2, 3 };
    const id1 = [_]u32{ 4, 5 };
    const id2 = [_]u32{ 6, 7, 8, 9 };
    const ids_list = [n_slots][]const u32{ &id0, &id1, &id2 };

    var views: [n_slots]mlx.mlx_array = @splat(mlx.mlx_array_new());
    defer for (&views) |v| if (v.ctx != null) {
        _ = mlx.mlx_array_free(v);
    };
    for (ids_list, 0..) |ids, si| {
        var data: [4 * 16]f32 = @splat(-5.0);
        for (0..ids.len) |r| {
            const target: usize = if (r + 1 < ids.len) ids[r + 1] else (10 + si);
            data[r * vocab + target] = 12.0;
        }
        const shape = [_]c_int{ 1, @intCast(ids.len), @intCast(vocab) };
        const raw = mlx.mlx_array_new_data(&data, &shape, 3, .float32);
        defer _ = mlx.mlx_array_free(raw);
        try mlx.check(mlx.mlx_astype(&views[si], raw, .float32, s));
    }

    var boxes: [n_slots]TestSlotBox = undefined;
    var batch: [n_slots]*Slot = undefined;
    for (&boxes, 0..) |*bx, si| {
        batch[si] = bx.init(null, null, null);
        var g: Generator = undefined;
        g.xfm = &xfm;
        g.generated_ids = .empty;
        g.sampling = switch (si) {
            0 => .{ .temperature = 0.0, .draw_root = 101 },
            1 => .{ .temperature = 0.7, .top_p = 0.95, .seed = 7, .draw_root = 202 },
            else => .{ .temperature = 0.0, .draw_root = 303 },
        };
        bx.gen = g;
    }
    const segs = [_]dsv41_forward.Seg{
        .{ .request = undefined, .ids = &id0 },
        .{ .request = undefined, .ids = &id1 },
        .{ .request = undefined, .ids = &id2 },
    };
    const verify_idx = [_]usize{ 0, 1, 2 };

    var want: [n_slots]dspark.Verdict = undefined;
    for (0..n_slots) |si| {
        want[si] = try dspark.verdictOf(dspark.verdictInFor(batch[si].decodeState().?, views[si], segs[si].ids, null));
    }

    var got: [n_slots]dspark.Verdict = undefined;
    var accepteds: [n_slots]usize = undefined;
    try evalGroupVerdicts(&xfm, &batch, &views, &segs, &verify_idx, false, &got, &accepteds);
    for (0..n_slots) |si| {
        try testing.expectEqual(want[si], got[si]);
        try testing.expectEqual(@as(usize, want[si].accepted), accepteds[si]);
    }
}

test "dsv41 rows: c = 8 grouped DSpark allocates up to the hardware joined ceiling while rowCap caps concurrent slots at it (64 NAX / 16 SIMD)" {
    const testing = std.testing;
    const store_mod = @import("dsv41_store.zig");

    // On matrix hardware, resident DSv4.1 joins up to `JOINED_NARROW_ROWS` (192) verify rows across at most
    // `hwJoinedRowsMax()` (64) concurrent slots; on SIMD both stay at 16.
    {
        const scope = @import("sushi_trellis").device.forceMatrix(true);
        defer scope.end();
        var cfg = ModelConfig{ .model_type = "deepseek_v41", .expert_resident = true };
        cfg.setOwnConfig(try dsv41_config.releaseStqForTest());
        const hw = sched.hwJoinedRowsMax();
        const w_mod = @import("dsv41_types.zig");
        const want_rows: usize = if (!w_mod.weightsShared().exact_matmul and @import("sushi_trellis").kernels.gemmNaxOn()) w_mod.JOINED_NARROW_ROWS else hw;
        try testing.expectEqual(want_rows, coolerRows(&cfg).rows);
        try testing.expectEqual(@as(?usize, sched.hwJoinedRowsMax()), rowCap(&cfg));
        try testing.expectEqual(@as(usize, 64), store_mod.max_joined_slots);
        try testing.expectEqual(hw, store_mod.joinedSlotsCap());
        try testing.expect(hw == 64 or hw == 16);
    }
    {
        // SIMD fallback: no matrix units, so admission stays at the 16-slot ceiling.
        const scope = @import("sushi_trellis").device.forceMatrix(false);
        defer scope.end();
        var cfg = ModelConfig{ .model_type = "deepseek_v41", .expert_resident = true };
        cfg.setOwnConfig(try dsv41_config.releaseStqForTest());
        try testing.expectEqual(@as(usize, 16), coolerRows(&cfg).rows);
        try testing.expectEqual(@as(?usize, 16), rowCap(&cfg));
        try testing.expectEqual(@as(usize, 16), store_mod.joinedSlotsCap());
        try testing.expectEqual(@as(usize, 16), joinedSlotsCap());
    }

    // c = 8 grouped DSpark with cap = 32 and block = 5 allocates 4 verify rows/slot (32 total, > 16)
    // and caps total draft tokens at cap - n = 24 (3 drafts/slot, eliminating 8 guaranteed-discarded drafts).
    try testing.expectEqual(@as(usize, 4), groupBudget(5, 32, 8, 8));
    try testing.expectEqual(@as(usize, 24), groupDraftCap(32, 8, 8));
    var draft_w: [8]u32 = undefined;
    const min_d: [8]usize = @splat(1);
    const max_d: [8]usize = @splat(5);
    const priors: [8]f32 = @splat(0.85);
    allocateDraftWidths(8, groupDraftCap(32, 8, 8), &min_d, &max_d, &priors, 0, &draft_w);
    var sum_draft: usize = 0;
    for (draft_w) |w| {
        try testing.expectEqual(@as(u32, 3), w);
        sum_draft += w;
    }
    try testing.expectEqual(@as(usize, 24), sum_draft);

    // Verify-row allocator (`group_policy.allocateGroupWidths`) schedules > 16 (full 32) rows for c = 8
    // under realistic M5 NAX 32-row tile cost slope (fixed weight-stream base, low marginal row cost).
    const high_p = [_]f32{ 0.92, 0.90, 0.88, 0.85 };
    const probs: [8][]const f32 = @splat(&high_p);
    const min_v: [8]usize = @splat(2);
    const max_v: [8]usize = @splat(5);
    var verify_w: [8]usize = undefined;
    group_policy.allocateGroupWidths(8, 32, 35.0, 0.8, &min_v, &max_v, &probs, &verify_w);
    var total_v: usize = 0;
    for (verify_w) |w| {
        try testing.expectEqual(@as(usize, 4), w);
        total_v += w;
    }
    try testing.expectEqual(@as(usize, 32), total_v);
}

test "dsv41 groupDraftCap avoids wasted drafts at cap - n and preserves non-zero widths when cap - n < n_drafting" {
    const testing = std.testing;

    // Standard cases where cap - n >= n_drafting: exact cap - n budget (0 guaranteed-discarded drafts).
    try testing.expectEqual(@as(usize, 24), groupDraftCap(32, 8, 8));
    try testing.expectEqual(@as(usize, 25), groupDraftCap(32, 7, 7));
    try testing.expectEqual(@as(usize, 16), groupDraftCap(32, 16, 16));
    try testing.expectEqual(@as(usize, 8), groupDraftCap(16, 8, 8));
    try testing.expectEqual(@as(usize, 24), groupDraftCap(32, 8, 4));

    // Tight cap case (e.g. cap=16, n=10, n_drafting=10): floors at n_drafting=10 so allocateDraftWidths gives
    // every drafting slot width 1 (never 0, avoiding Dsv41RowsWidth in dsv41DraftBatch).
    try testing.expectEqual(@as(usize, 10), groupDraftCap(16, 10, 10));
    var tight_w: [10]u32 = undefined;
    const tight_min: [10]usize = @splat(1);
    const tight_max: [10]usize = @splat(5);
    const tight_priors: [10]f32 = @splat(0.85);
    allocateDraftWidths(10, groupDraftCap(16, 10, 10), &tight_min, &tight_max, &tight_priors, 0, &tight_w);
    for (tight_w) |w| try testing.expectEqual(@as(u32, 1), w);

    // Exhausted cap or zero drafting slots returns 0.
    try testing.expectEqual(@as(usize, 0), groupDraftCap(32, 32, 8));
    try testing.expectEqual(@as(usize, 0), groupDraftCap(32, 8, 0));
}

test "dsv41 shared gs.calib learns from raw confidence logits via observeGroupCalib across turns" {
    const testing = std.testing;
    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(cost_policy, true);

    // Raw logit 0.944 -> sigmoid ≈ 0.72; when DSpark actually accepts 3/3 drafts repeatedly, shared gs.calib
    // lifts the calibrated probability for subsequent short turns far above the cold identity prior.
    const logit: f32 = 0.944;
    const raw_p = group_policy.unitProbF32(group_policy.sigmoidF32(logit));
    const cold_p = gs.calib.probability(raw_p);
    try testing.expectApproxEqAbs(raw_p, cold_p, 1e-5);

    const conf_logits = [_]f32{ logit, logit, logit };
    for (0..20) |_| {
        observeGroupCalib(&gs, &conf_logits, 3, 3);
    }
    const warm_p = gs.calib.probability(raw_p);
    try testing.expect(warm_p > cold_p + 0.12);
    try testing.expect(warm_p > 0.85);

    // Partial rejection (accepted = 1 of 3): draft 0 (accepted) lifts its bin, draft 1 (first rejection)
    // lowers its bin, and draft 2 (unreached past first rejection) leaves its bin untouched.
    var gs_part: group_policy.GroupSchedState = .{};
    gs_part.ensure(cost_policy, true);
    const l0: f32 = 0.0; // sigmoid = 0.50
    const l1: f32 = 1.5; // sigmoid ≈ 0.818
    const l2: f32 = 3.0; // sigmoid ≈ 0.953
    const p0 = group_policy.unitProbF32(group_policy.sigmoidF32(l0));
    const p1 = group_policy.unitProbF32(group_policy.sigmoidF32(l1));
    const p2 = group_policy.unitProbF32(group_policy.sigmoidF32(l2));
    const before0 = gs_part.calib.probability(p0);
    const before1 = gs_part.calib.probability(p1);
    const before2 = gs_part.calib.probability(p2);
    observeGroupCalib(&gs_part, &.{ l0, l1, l2 }, 3, 1);
    try testing.expect(gs_part.calib.probability(p0) > before0);
    try testing.expect(gs_part.calib.probability(p1) < before1);
    try testing.expectEqual(before2, gs_part.calib.probability(p2));
}

test "dsv41 8x post-cliff policy: n=6..8 at 92-96% sustains full 32-row d>=3 allocation with 0 plain_cap while pruning <40% slots" {
    const testing = std.testing;
    const sched_policy = @import("../sched_policy.zig");

    // 1. 1x single-stream bypasses grouped policy completely (rows_company_min == 2).
    try testing.expectEqual(@as(usize, 2), rows_company_min);
    try testing.expectEqual(sched_policy.TickBucket.serial, sched_policy.bucketOf(.spec_active, .none, .{}));

    // 2. Fair draft-width allocation at n=6, 7, 8 inside cap=32 (draft_cap = 26, 25, 24) with realistic noisy
    //    92-96% + cold-start 0.75 priors: no lucky 0.98 slot hoards width=5 while starving peers to width=1.
    const noisy_priors8 = [8]f32{ 0.98, 0.96, 0.95, 0.94, 0.90, 0.86, 0.82, 0.75 };
    const min_d8: [8]usize = @splat(1);
    const max_d8: [8]usize = @splat(5);
    {
        var dw8: [8]u32 = undefined;
        allocateDraftWidths(8, groupDraftCap(32, 8, 8), &min_d8, &max_d8, &noisy_priors8, 0, &dw8);
        try testing.expectEqual([8]u32{ 3, 3, 3, 3, 3, 3, 3, 3 }, dw8);
    }
    {
        var dw7: [7]u32 = undefined;
        allocateDraftWidths(7, groupDraftCap(32, 7, 7), min_d8[0..7], max_d8[0..7], noisy_priors8[0..7], 0, &dw7);
        // Pass 1 gives all 7 healthy slots fair_d=3; Pass 2 spills 4 remaining drafts by p^w (0.98^4=0.922 > 0.94^3=0.831).
        try testing.expectEqual([7]u32{ 5, 4, 4, 3, 3, 3, 3 }, dw7);
    }
    {
        var dw6: [6]u32 = undefined;
        allocateDraftWidths(6, groupDraftCap(32, 6, 6), min_d8[0..6], max_d8[0..6], noisy_priors8[0..6], 0, &dw6);
        try testing.expectEqual([6]u32{ 5, 5, 4, 4, 4, 4 }, dw6);
    }

    // Genuinely weak (<40%) priors at n=8, draft_cap=24 still cede budget to high-prior peers (rows=6).
    {
        const mixed_priors = [8]f32{ 0.95, 0.95, 0.95, 0.95, 0.35, 0.35, 0.35, 0.35 };
        var dw_mix: [8]u32 = undefined;
        allocateDraftWidths(8, groupDraftCap(32, 8, 8), &min_d8, &max_d8, &mixed_priors, 0, &dw_mix);
        try testing.expectEqual([8]u32{ 5, 5, 5, 5, 1, 1, 1, 1 }, dw_mix);
    }

    // 3. End-to-end Loop3 64L simulation across n=6, 7, 8 (plain_ms measured only at n=7, 3.45 ms initial marginal cost):
    //    proves 0 plain_cap, 0 plain_gain oscillation at 92-96% acceptance, and clean pruning at <40%.
    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(cost_policy, true);
    // Sum the marginal costs independently of the geometric sum used by observeVerify.
    var timing: [33]f64 = undefined;
    timing[0] = 36.0;
    var untouched: f64 = 1.0;
    for (1..timing.len) |i| {
        timing[i] = timing[i - 1] + 3.45 * (0.15 + 0.85 * untouched);
        untouched *= 378.0 / 384.0;
    }
    gs.cost.observePlain(7, timing[7]);

    const p94 = [_]f32{ 0.94, 0.94, 0.94, 0.94, 0.94 };
    const p92 = [_]f32{ 0.92, 0.92, 0.92, 0.92, 0.92 };
    const p35 = [_]f32{ 0.35, 0.30, 0.25, 0.20, 0.15 };
    const probs_hi = [8][]const f32{ &p94, &p94, &p94, &p94, &p92, &p92, &p92, &p92 };
    const ns = [_]usize{ 8, 7, 6, 8, 7, 8 };

    for (0..60) |tick| {
        const n = ns[tick % ns.len];
        var dw: [8]u32 = @splat(0);
        allocateDraftWidths(n, groupDraftCap(32, n, n), min_d8[0..n], max_d8[0..n], noisy_priors8[0..n], tick % n, dw[0..n]);

        var min_r: [8]usize = @splat(1);
        var max_r: [8]usize = @splat(1);
        var p_slices: [8][]const f32 = @splat(&.{});
        for (0..n) |i| {
            max_r[i] = 1 + dw[i];
            p_slices[i] = probs_hi[i][0..dw[i]];
        }

        var desired: [8]usize = @splat(1);
        var final_r: [8]usize = @splat(1);
        var census: group_policy.AllocCensus = .{};
        group_policy.allocateGroupWidthsWithCensus(n, 32, gs.cost.plainAt(n), gs.cost.row_ms, min_r[0..n], max_r[0..n], p_slices[0..n], desired[0..n], &census);
        group_policy.allocateGroupWidthsPiecewise(&gs.cost, n, 32, min_r[0..n], max_r[0..n], p_slices[0..n], final_r[0..n]);

        // With cliff_rows == 0, piecewise matches desired identically (0 plain_cap overrides).
        try testing.expectEqualSlices(usize, desired[0..n], final_r[0..n]);
        var total_rows: usize = 0;
        for (0..n) |i| {
            try testing.expect(!census.cap_blocked_first_draft[i]);
            try testing.expect(final_r[i] >= 4); // sustained d>=3 across n=6,7,8 with 0 plain_gain
            total_rows += final_r[i];
        }
        try testing.expectEqual(@as(usize, 32), total_rows);

        gs.cost.observeVerify(n, total_rows, timing[total_rows], 0.5, 4.9);
    }
    try testing.expectApproxEqAbs(@as(f64, 3.45), gs.cost.row_ms, 0.35);

    // Genuinely low-acceptance (<40%) slots under the converged Loop3 cost model are pruned cleanly to 1 row.
    {
        const mins: [8]usize = @splat(1);
        const maxs: [8]usize = @splat(6);
        const probs_mixed = [8][]const f32{ &p94, &p94, &p94, &p94, &p35, &p35, &p35, &p35 };
        var out_mix: [8]usize = undefined;
        group_policy.allocateGroupWidthsPiecewise(&gs.cost, 8, 32, &mins, &maxs, &probs_mixed, &out_mix);
        try testing.expectEqual([8]usize{ 6, 6, 6, 6, 1, 1, 1, 1 }, out_mix);

        const probs_all_low: [8][]const f32 = @splat(&p35);
        var out_low: [8]usize = undefined;
        group_policy.allocateGroupWidthsPiecewise(&gs.cost, 8, 32, &mins, &maxs, &probs_all_low, &out_low);
        try testing.expectEqual([8]usize{ 1, 1, 1, 1, 1, 1, 1, 1 }, out_low);
    }
}

test "dsv41 streamed c=4 M5 Max 114GB workload keeps DSpark engaged under SSD jitter while slow 14ms/row <40% prunes safely" {
    const testing = std.testing;
    const spec_cost_gate = @import("../spec_cost_gate.zig");

    const mins4: [4]usize = @splat(1);
    const maxs4_16: [4]usize = @splat(4);
    const maxs4_32: [4]usize = @splat(6);
    const p93 = [_]f32{ 0.93, 0.92, 0.91, 0.90, 0.89 };
    const p90 = [_]f32{ 0.90, 0.90, 0.89, 0.88, 0.87 };
    const probs_hi = [4][]const f32{ &p93, &p93, &p90, &p90 };

    // 1. M5 Max 114GB streamed c=4 (273/384 resident experts: plain_ms[4] ≈ 55ms, real row_ms ≈ 4ms,
    //    draft_ms = 5ms, 90-95% acceptance, periodic SSD expert-miss jitter spikes) across both cap=16 and cap=32.
    const plain_jitter = [_]f64{ 0.0, -5.0, 8.0, -3.0, 15.0, -4.0, 4.0, 22.0 };
    const verify_jitter = [_]f64{ 0.0, 6.0, -4.0, 12.0, -3.0, 5.0, 45.0, -2.0, 8.0, 75.0 };
    for ([_]struct { cap: usize, maxs: [4]usize }{
        .{ .cap = 16, .maxs = maxs4_16 },
        .{ .cap = 32, .maxs = maxs4_32 },
    }) |cfg| {
        var gs: group_policy.GroupSchedState = .{};
        gs.ensure(cost_policy, false);

        var spec_rounds: usize = 0;
        var plain_gain: usize = 0;
        var plain_gate: usize = 0;
        for (0..120) |tick| {
            const p_ms = 55.0 + plain_jitter[tick % plain_jitter.len];
            if (gs.gates[4].next() == .plain) {
                plain_gate += 1;
                gs.observePlain(4, p_ms, null, false);
                continue;
            }
            var p_slices: [4][]const f32 = undefined;
            for (0..4) |i| p_slices[i] = probs_hi[i][0 .. cfg.maxs[i] - 1];

            var final_r: [4]usize = @splat(1);
            group_policy.allocateGroupWidthsPiecewise(&gs.cost, 4, cfg.cap, &mins4, &cfg.maxs, &p_slices, &final_r);
            var any_verify = false;
            for (final_r) |w| if (w >= 2) {
                any_verify = true;
                break;
            };
            if (!any_verify) {
                if (gs.maybeProbePlainGain(4, cfg.cap, &cfg.maxs, &p_slices, &final_r)) {
                    any_verify = true;
                } else {
                    plain_gain += 1;
                    gs.observePlain(4, p_ms, 5.0, false);
                    continue;
                }
            }
            gs.plain_gain_streak = 0;
            spec_rounds += 1;
            var total_rows: usize = 0;
            var expected_tok: f64 = 0.0;
            for (final_r, 0..) |w, i| {
                total_rows += w;
                expected_tok += 1.0;
                var surv: f64 = 1.0;
                for (0..w -| 1) |j| {
                    surv *= @as(f64, p_slices[i][j]);
                    expected_tok += surv;
                }
            }
            const extra: f64 = @floatFromInt(total_rows - 4);
            const cliff_add: f64 = if (total_rows > 16) 14.0 else 0.0;
            const verify_ms = 55.0 + cliff_add + extra * 4.0 + verify_jitter[tick % verify_jitter.len];
            const emitted: u32 = @intFromFloat(@round(expected_tok));
            gs.observeVerify(4, total_rows, 5.0, verify_ms, 1.5, emitted, false, false);
        }
        try testing.expect(spec_rounds >= 105);
        try testing.expectEqual(@as(usize, 0), plain_gain);
        try testing.expect(plain_gate <= 6);
        try testing.expect(gs.gates[4].mode != .plain);
        try testing.expect(gs.cost.row_ms < 6.5);
    }

    // 2. Even if an extreme outlier stall spikes row_ms to 14.0 after plain_ms[4] is measured, downward-only
    //    drift plus dense maybeProbePlainGain recovers full DSpark engagement without locking gates[4] to .plain.
    {
        var gs: group_policy.GroupSchedState = .{};
        gs.ensure(cost_policy, false);
        gs.cost.observePlain(4, 55.0);
        gs.gates[4].serial_ms = 55.0 / 4.0;
        gs.cost.row_ms = 14.0;
        var p_slices: [4][]const f32 = undefined;
        for (0..4) |i| p_slices[i] = probs_hi[i][0..3];

        var full_spec_after_recovery: usize = 0;
        for (0..40) |tick| {
            try testing.expect(gs.gates[4].mode != .plain);
            var final_r: [4]usize = @splat(1);
            group_policy.allocateGroupWidthsPiecewise(&gs.cost, 4, 16, &mins4, &maxs4_16, &p_slices, &final_r);
            var any_verify = false;
            for (final_r) |w| if (w >= 2) {
                any_verify = true;
                break;
            };
            if (!any_verify) {
                if (!gs.maybeProbePlainGain(4, 16, &maxs4_16, &p_slices, &final_r)) {
                    gs.observePlain(4, 55.0, 5.0, false);
                    continue;
                }
            } else {
                gs.plain_gain_streak = 0;
                if (tick >= 12) full_spec_after_recovery += 1;
            }
            var total_rows: usize = 0;
            for (final_r) |w| total_rows += w;
            const extra = total_rows - 4;
            const verify_ms = 55.0 + @as(f64, @floatFromInt(extra)) * 4.0;
            const emitted: u32 = @intCast(4 + (extra * 9) / 10);
            gs.observeVerify(4, total_rows, 5.0, verify_ms, 1.5, emitted, false, false);
        }
        try testing.expect(full_spec_after_recovery >= 20);
        try testing.expect(gs.cost.row_ms < 7.5);
    }

    // 3. Truly slow SSD-bound 14 ms/row + low-acceptance (<40%) streamed load still converges upward, prunes
    //    safely to plain_gain, and trips EpisodeGate into .plain to avoid wasting draft_ms.
    {
        var gs: group_policy.GroupSchedState = .{};
        gs.ensure(cost_policy, false);
        const p32 = [_]f32{ 0.32, 0.25, 0.20 };
        const probs_lo: [4][]const f32 = @splat(&p32);

        var spec_rounds: usize = 0;
        var plain_gain: usize = 0;
        var plain_gate: usize = 0;
        var entered_plain_gate = false;
        for (0..100) |_| {
            if (gs.gates[4].next() == .plain) {
                plain_gate += 1;
                if (gs.gates[4].mode == .plain) entered_plain_gate = true;
                gs.observePlain(4, 60.0, null, false);
                continue;
            }
            var final_r: [4]usize = @splat(1);
            group_policy.allocateGroupWidthsPiecewise(&gs.cost, 4, 16, &mins4, &maxs4_16, &probs_lo, &final_r);
            var any_verify = false;
            for (final_r) |w| if (w >= 2) {
                any_verify = true;
                break;
            };
            if (!any_verify) {
                if (!gs.maybeProbePlainGain(4, 16, &maxs4_16, &probs_lo, &final_r)) {
                    plain_gain += 1;
                    gs.observePlain(4, 60.0, 5.0, false);
                    continue;
                }
            }
            spec_rounds += 1;
            var total_rows: usize = 0;
            for (final_r) |w| total_rows += w;
            const extra = total_rows - 4;
            const verify_ms = 60.0 + @as(f64, @floatFromInt(extra)) * 14.0;
            const emitted: u32 = @intCast(4 + extra / 3);
            gs.observeVerify(4, total_rows, 5.0, verify_ms, 1.5, emitted, false, false);
        }
        try testing.expect(entered_plain_gate);
        try testing.expect(plain_gain > 0);
        try testing.expect(plain_gate > 20);
        try testing.expect(spec_rounds < 15);
        try testing.expectEqual(spec_cost_gate.Action.plain, gs.gates[4].next());
    }

    // 4. Slow 14 ms/row streamed load at 38% acceptance (>= plain_gain_probe_min_prob, clearing initial
    //    row_ms = 5.0 cutoff at plain_ms = 60ms): dense verify measures 14 ms/row upward cleanly, then
    //    prunes to plain_gain and trips EpisodeGate into .plain.
    {
        var gs: group_policy.GroupSchedState = .{};
        gs.ensure(cost_policy, false);
        const p38 = [_]f32{ 0.38, 0.32, 0.28 };
        const probs_38: [4][]const f32 = @splat(&p38);

        var spec_rounds: usize = 0;
        var plain_gain: usize = 0;
        var peak_row_ms: f64 = 0.0;
        var entered_plain_gate = false;
        for (0..100) |_| {
            if (gs.gates[4].next() == .plain) {
                if (gs.gates[4].mode == .plain) entered_plain_gate = true;
                gs.observePlain(4, 60.0, null, false);
                continue;
            }
            var final_r: [4]usize = @splat(1);
            group_policy.allocateGroupWidthsPiecewise(&gs.cost, 4, 16, &mins4, &maxs4_16, &probs_38, &final_r);
            var any_verify = false;
            for (final_r) |w| if (w >= 2) {
                any_verify = true;
                break;
            };
            if (!any_verify) {
                if (!gs.maybeProbePlainGain(4, 16, &maxs4_16, &probs_38, &final_r)) {
                    plain_gain += 1;
                    gs.observePlain(4, 60.0, 5.0, false);
                    continue;
                }
            }
            spec_rounds += 1;
            var total_rows: usize = 0;
            for (final_r) |w| total_rows += w;
            const extra = total_rows - 4;
            const verify_ms = 60.0 + @as(f64, @floatFromInt(extra)) * 14.0;
            const emitted: u32 = @intCast(4 + (extra * 38) / 100);
            gs.observeVerify(4, total_rows, 5.0, verify_ms, 1.5, emitted, false, false);
            peak_row_ms = @max(peak_row_ms, gs.cost.row_ms);
        }
        try testing.expect(gs.cost.row_samples >= 1);
        try testing.expect(peak_row_ms > 7.0);
        try testing.expect(entered_plain_gate);
        try testing.expect(plain_gain > 0);
        try testing.expect(spec_rounds < 20);
    }
}

test "dsv41 streamed cost_policy adapts wide_row_ms upward on flat wide curve and keeps 8x4 width" {
    const testing = std.testing;
    const mins8: [8]usize = @splat(1);
    const maxs8: [8]usize = @splat(4);
    const p90 = [_]f32{ 0.90, 0.90, 0.90 };
    const probs8: [8][]const f32 = @splat(&p90);

    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(cost_policy, false);
    gs.cost.observePlain(8, 60.0);
    for (0..50) |_| {
        gs.observeVerify(8, 32, 5.0, 60.0 + 24.0 * 7.5, 1.0, 26, false, false);
    }
    try testing.expect(gs.cost.wide_row_ms > 6.5);
    try testing.expect(gs.cost.cliff_ms < 10.0);

    var gs_wide: group_policy.GroupSchedState = .{};
    gs_wide.ensure(cost_policy, false);
    gs_wide.cost.observePlain(8, 110.0);
    for (0..50) |_| {
        gs_wide.observeVerify(8, 32, 5.0, 110.0 + 24.0 * 7.5, 1.0, 26, false, false);
    }
    try testing.expect(gs_wide.cost.wide_row_ms > 6.5);
    try testing.expect(gs_wide.cost.cliff_ms < 10.0);
    var out_pw: [8]usize = undefined;
    group_policy.allocateGroupWidthsPiecewise(&gs_wide.cost, 8, 32, &mins8, &maxs8, &probs8, &out_pw);
    var sum: usize = 0;
    for (out_pw) |w| sum += w;
    try testing.expectEqual(@as(usize, 32), sum);
}

test "dsv41 streamed plain_gain ticks with prior strike/window do not trip EpisodeGate lockout before tick-8 probe" {
    const testing = std.testing;
    const mins4: [4]usize = @splat(1);
    const maxs4: [4]usize = @splat(4);
    const p95 = [_]f32{ 0.95, 0.95, 0.95 };
    const probs95: [4][]const f32 = @splat(&p95);

    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(cost_policy, false);
    gs.cost.observePlain(4, 55.0);
    gs.gates[4].serial_ms = 55.0 / 4.0;
    gs.gates[4].strike = true;
    gs.gates[4].window = 2;
    gs.cost.row_ms = 14.0;
    for (0..12) |_| {
        try testing.expect(gs.gates[4].next() != .plain);
        var out4: [4]usize = @splat(1);
        group_policy.allocateGroupWidthsPiecewise(&gs.cost, 4, 16, &mins4, &maxs4, &probs95, &out4);
        var any_v = false;
        for (out4) |w| if (w >= 2) {
            any_v = true;
            break;
        };
        if (!any_v) {
            if (!gs.maybeProbePlainGain(4, 16, &maxs4, &probs95, &out4)) {
                gs.observePlain(4, 55.0, 5.0, false);
                continue;
            }
        }
        var total_rows: usize = 0;
        for (out4) |w| total_rows += w;
        const emitted: u32 = @intFromFloat(@round(4.0 + @as(f64, @floatFromInt(total_rows - 4)) * 0.95));
        gs.observeVerify(4, total_rows, 5.0, 55.0 + @as(f64, @floatFromInt(total_rows - 4)) * 4.0, 1.5, emitted, false, false);
    }
    try testing.expect(gs.cost.row_ms < 8.0);
}

test "dsv41 grouped copy: slotCopyEligible, slotCopyVerifyMax, DraftScope, calib isolation, and penalty/constraint guards" {
    const testing = std.testing;
    const dsv41_dspark = @import("dsv41_dspark.zig");
    const decode_constraints = @import("../text_chat.zig").decode_constraints;

    // 1. slotCopyEligible mirrors solo drafter_round exactness & adaptive rules across greedy/seeded/sampled modes.
    var gen: Generator = undefined;
    gen.drafter_on = true;
    gen.done = false;
    gen.spec_disabled_runtime = false;
    gen.drafter_copy = true;
    gen.drafter_copy_rows = null;
    gen.drafter_round_ends_at = null;
    gen.opts = .{};
    gen.drafter_diag = .off;
    gen.drafter_policy = .{};
    gen.sampling = .{ .temperature = 0.0, .seed = null };
    gen.max_tokens = 64;
    gen.completion_tokens = 0;
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    var prompt_toks = [_]u32{ 1, 2, 3, 4 };
    gen.prompt_ids_owned = &prompt_toks;

    // Greedy on widthExact layout is eligible; non-widthExact disables copy.
    try testing.expect(slotCopyEligible(&gen, true, true));
    try testing.expect(slotCopyEligible(&gen, false, true)); // greedy depends on layout_exact
    try testing.expect(!slotCopyEligible(&gen, true, false));

    // Seeded sampled requires stream_exact (engine stream + widthExact); unseeded sampled is always adaptive on widthExact.
    gen.sampling = .{ .temperature = 0.7, .seed = 42 };
    try testing.expect(slotCopyEligible(&gen, true, true));
    try testing.expect(!slotCopyEligible(&gen, false, true));
    gen.sampling = .{ .temperature = 0.7, .seed = null };
    try testing.expect(slotCopyEligible(&gen, false, true));

    // Explicit disables: drafter_copy=false, --no-mtp-lookup, diagnostic .rows/.sweep, and < NGRAM-1 context.
    gen.drafter_copy = false;
    try testing.expect(!slotCopyEligible(&gen, true, true));
    gen.drafter_copy = true;
    gen.opts.lookup_disabled = true;
    try testing.expect(!slotCopyEligible(&gen, true, true));
    gen.opts.lookup_disabled = false;
    gen.drafter_diag = .{ .rows = 4 };
    try testing.expect(!slotCopyEligible(&gen, true, true));
    gen.drafter_diag = .sweep;
    try testing.expect(!slotCopyEligible(&gen, true, true));
    gen.drafter_diag = .off;
    gen.prompt_ids_owned = prompt_toks[0..2];
    try testing.expect(!slotCopyEligible(&gen, true, true));
    gen.prompt_ids_owned = &prompt_toks;

    // 2. groupEligible rejects penalties, grammar constraints, think_bound, and call_force.
    gen.sampling = .{ .temperature = 0.7, .repeat_penalty = 1.1 };
    try testing.expect(!dsv41_dspark.groupEligible(&gen));
    var dummy_constraint: decode_constraints.Constraint = undefined;
    gen.sampling = .{ .temperature = 0.0, .constraint = &dummy_constraint };
    try testing.expect(!dsv41_dspark.groupEligible(&gen));
    gen.sampling = .{ .temperature = 0.0 };

    // 3. slotCopyVerifyMax caps at groupVerifyMax(m) on planned loads and exactVerifyRows on unplanned loads.
    var xfm = testTrunk("deepseek_v41");
    var m: dsv41_model.Model = undefined;
    m.cfg = .{ .dspark = .{ .block = 5 } };
    m.plans = null;
    const arm = @import("../drafter_round.zig").CopyArm{ .exact_rows = 16, .block = 5 };
    try testing.expectEqual(@as(usize, 6), slotCopyVerifyMax(&xfm, &m, &gen, arm, true));
    try testing.expectEqual(@as(usize, 16), slotCopyVerifyMax(&xfm, &m, &gen, arm, false));
    gen.drafter_copy_rows = 10;
    try testing.expectEqual(@as(usize, 6), slotCopyVerifyMax(&xfm, &m, &gen, arm, true));
    try testing.expectEqual(@as(usize, 10), slotCopyVerifyMax(&xfm, &m, &gen, arm, false));
    gen.drafter_copy_rows = null;
    gen.drafter_policy.range.max_rows = 4; // lowered --mtp-max-depth 3
    try testing.expectEqual(@as(usize, 4), slotCopyVerifyMax(&xfm, &m, &gen, arm, true));
    try testing.expectEqual(@as(usize, 4), slotCopyVerifyMax(&xfm, &m, &gen, arm, false));

    // 4. DraftScope distinguishes all-copy vs mixed ticks cleanly and keeps confFor empty on copy slots.
    var scope: GroupTraits.DraftScope = .{};
    defer scope.deinit();
    scope.ids_buf[0][0] = 10;
    scope.ids_buf[0][1] = 11;
    scope.ids_buf[0][2] = 12;
    scope.ids_len[0] = 3;
    scope.is_copy[0] = true;
    scope.block_idx[0] = null;
    scope.n_drafting = 1;
    scope.n_dspark_blocks = 0;
    try testing.expect(scope.allCopy());
    try testing.expect(scope.isCopy(0));
    try testing.expectEqualSlices(u32, &.{ 10, 11, 12 }, scope.idsFor(0));
    try testing.expectEqual(@as(usize, 0), scope.confFor(0).len);

    // 5. Pure copy outcomes update gs.copy_accept without touching gs.calib or gen.drafter_policy.group_accept_prior.
    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(cost_policy, true);
    const prior_before = gen.drafter_policy.group_accept_prior;
    const calib_before = gs.calib.seen;
    const copy_p_before = gs.copy_accept.probability(false);
    var box: TestSlotBox = .{};
    const slot = box.init(null, null, null);
    GroupTraits.afterPublishVerifySlot(&gs, slot, &gen, &.{ 10, 11, 12, 13 }, &.{}, &.{ 10, 11, 12, 13 }, .{ .accepted = 3, .pending = 14 });
    try testing.expectEqual(prior_before, gen.drafter_policy.group_accept_prior);
    try testing.expectEqual(calib_before, gs.calib.seen);
    try testing.expect(gs.copy_accept.probability(false) > copy_p_before);
}

test "dsv41 streamed c=3 Loop-3 resists fwd=2112 SSD cold-miss spikes without plain_gain lockout while sustained 20ms/row still prunes" {
    const testing = std.testing;
    const mins3: [3]usize = @splat(1);
    const maxs3: [3]usize = @splat(4);
    const p86 = [_]f32{ 0.863, 0.863, 0.863 };
    const probs3: [3][]const f32 = @splat(&p86);

    // 1. Live M5 Max Loop-3 c=3 trace: plain_ms[3]=60ms, steady ~8ms/row at 86.3% acceptance,
    //    hit by periodic fwd=2112 cold-miss spikes (wall=238ms, fill=46.8ms -> 59.3 ms/row raw)
    //    and a back-to-back 2-round burst: must sustain speculation with zero plain_gain lockout.
    {
        var gs: group_policy.GroupSchedState = .{};
        gs.ensure(cost_policy, false);
        var spec_rounds: usize = 0;
        var plain_gain: usize = 0;
        for (0..80) |tick| {
            if (gs.gates[3].next() == .plain) {
                gs.observePlain(3, 60.0, null, false);
                continue;
            }
            var out3: [3]usize = @splat(1);
            group_policy.allocateGroupWidthsPiecewise(&gs.cost, 3, 16, &mins3, &maxs3, &probs3, &out3);
            var any_v = false;
            for (out3) |w| if (w >= 2) {
                any_v = true;
                break;
            };
            if (!any_v) {
                if (!gs.maybeProbePlainGain(3, 16, &maxs3, &probs3, &out3)) {
                    plain_gain += 1;
                    gs.observePlain(3, 60.0, 5.0, false);
                    continue;
                }
            }
            gs.resetPlainGain();
            spec_rounds += 1;
            var total_rows: usize = 0;
            for (out3) |w| total_rows += w;
            const extra: f64 = @floatFromInt(total_rows - 3);
            const is_spike = tick == 5 or tick == 20 or tick == 21 or tick == 45 or tick == 65;
            const fill_ms: f64 = if (is_spike) 46.8 else 7.0;
            const verify_ms: f64 = if (is_spike) 60.0 + extra * 59.3 else 60.0 + extra * 8.0;
            const emitted: u32 = @intCast(3 + (total_rows - 3) * 86 / 100);
            gs.observeVerifyWithLookupFill(3, total_rows, 5.0, verify_ms, 1.5, fill_ms, emitted, false, false, false);
        }
        try testing.expectEqual(@as(usize, 0), plain_gain);
        try testing.expect(spec_rounds >= 75);
        try testing.expect(gs.cost.row_ms < 10.5);
        try testing.expect(gs.gates[3].mode != .plain);
    }

    // 2. Sustained genuine 20 ms/row slowdown on c=3 (every round truly 20 ms/row) still converges
    //    upward and triggers plain_gain cleanly at 86.3% acceptance.
    {
        var gs: group_policy.GroupSchedState = .{};
        gs.ensure(cost_policy, false);
        gs.cost.observePlain(3, 60.0);
        gs.gates[3].serial_ms = 20.0;
        var saw_plain_gain = false;
        for (0..40) |_| {
            var out3: [3]usize = @splat(1);
            group_policy.allocateGroupWidthsPiecewise(&gs.cost, 3, 16, &mins3, &maxs3, &probs3, &out3);
            var any_v = false;
            for (out3) |w| if (w >= 2) {
                any_v = true;
                break;
            };
            if (!any_v) {
                saw_plain_gain = true;
                break;
            }
            var total_rows: usize = 0;
            for (out3) |w| total_rows += w;
            const extra: f64 = @floatFromInt(total_rows - 3);
            gs.observeVerifyWithLookupFill(3, total_rows, 5.0, 60.0 + extra * 20.0, 1.5, 36.0, 5, false, false, false);
        }
        try testing.expect(saw_plain_gain);
        try testing.expect(gs.cost.row_ms > 17.2);
    }
}

test "dsv41 Wave-4B: allocateDraftWidthsWithFloor zeroes doomed streamed slots while preserving forced slots and full-resident parity" {
    const testing = std.testing;
    const min_d = [_]usize{ 1, 1, 1 };
    const max_d = [_]usize{ 5, 5, 5 };
    const priors = [_]f32{ 0.88, 0.38, 0.35 };
    const not_forced = [_]bool{ false, false, false };
    const slot1_forced = [_]bool{ false, true, false };

    // 1. Full-resident / exploration probe (min_prior == 0.0): matches allocateDraftWidths identically (lo >= 1).
    var w_legacy: [3]u32 = undefined;
    var w_floor0: [3]u32 = undefined;
    allocateDraftWidths(3, 13, &min_d, &max_d, &priors, 0, &w_legacy);
    allocateDraftWidthsWithFloor(3, 13, &min_d, &max_d, &priors, &not_forced, 0.0, 0, &w_floor0);
    try testing.expectEqual(w_legacy, w_floor0);
    for (w_floor0) |w| try testing.expect(w >= 1);

    // 2. Streamed floor (q_min * 0.85 = 0.562 * 0.85 = 0.478): slots 1 & 2 (< 0.478) get 0 drafts,
    //    concentrating full draft depth on slot 0 (0.88).
    var w_gated: [3]u32 = undefined;
    allocateDraftWidthsWithFloor(3, 13, &min_d, &max_d, &priors, &not_forced, 0.478, 0, &w_gated);
    try testing.expectEqual([3]u32{ 5, 0, 0 }, w_gated);

    // 3. Forced slot (e.g. --mtp-min-depth / diag.rows) keeps >= 1 draft even below min_prior.
    var w_forced: [3]u32 = undefined;
    allocateDraftWidthsWithFloor(3, 13, &min_d, &max_d, &priors, &slot1_forced, 0.478, 0, &w_forced);
    try testing.expectEqual(@as(u32, 5), w_forced[0]);
    try testing.expect(w_forced[1] >= 1);
    try testing.expectEqual(@as(u32, 0), w_forced[2]);

    // 4. All slots below floor -> all widths 0 (signals skip dsv41DraftBatch).
    var w_all_low: [3]u32 = undefined;
    allocateDraftWidthsWithFloor(3, 13, &min_d, &max_d, &.{ 0.40, 0.38, 0.35 }, &not_forced, 0.478, 0, &w_all_low);
    try testing.expectEqual([3]u32{ 0, 0, 0 }, w_all_low);
}

test "dsv41 Wave-4B: streamed B=3 skips wasted drafting on low prior, approves rows=6, rejects unprofitable rows=4, and recovers on high-accept shift" {
    const testing = std.testing;
    var m_dummy: dsv41_model.Model = undefined;
    m_dummy.plans = null;

    const mins3: [3]usize = @splat(1);
    const maxs3: [3]usize = @splat(4);
    const desired_dummy: [3]usize = @splat(1);
    var perm_dummy: [3]usize = .{ 0, 1, 2 };

    // 1. Live Wave-3 B=3 numbers: rows=3 63.1ms (fill=3.4), rows=6 98.6ms (fill=4.2), rows=8 139.3ms (fill=14.1), draft=5.4ms.
    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(cost_policy, false);
    gs.cost.observePlainWithFill(3, 63.1, 3.4);
    gs.gates[3].serial_ms = 63.1 / 3.0;
    for (0..50) |i| {
        if (i % 5 < 3) {
            gs.observeVerifyWithLookupFill(3, 6, 5.4, 98.6, 1.0, 4.2, 5, false, false, false);
        } else {
            gs.observeVerifyWithLookupFill(3, 8, 5.4, 139.3, 1.0, 14.1, 6, false, false, false);
        }
    }
    try testing.expect(gs.cost.row_ms >= 11.5 and gs.cost.row_ms <= 12.2);

    // 2. GroupTraits.finalizeWidths approves profitable rows=6 (p=0.65..0.85) and rejects unprofitable rows=4
    //    (1 slot at 0.65 -> 5.4 + 74.9 = 80.3ms for 3.65 tok < plain 47.5 tok/s) without resetting plain_gain_streak.
    const p65 = [_]f32{ 0.65, 0.45, 0.35 };
    const p85 = [_]f32{ 0.85, 0.80, 0.75 };
    const p40 = [_]f32{ 0.40, 0.30, 0.20 };
    {
        var out6: [3]usize = @splat(1);
        const dec6 = GroupTraits.finalizeWidths(&m_dummy, &gs, 3, 16, false, &mins3, &maxs3, &.{ &p65, &p65, &p65 }, &desired_dummy, &perm_dummy, &out6);
        try testing.expect(dec6 == .proceed);
        try testing.expectEqual([3]usize{ 2, 2, 2 }, out6);

        var out6_hi: [3]usize = @splat(1);
        const dec6_hi = GroupTraits.finalizeWidths(&m_dummy, &gs, 3, 16, false, &mins3, &maxs3, &.{ &p85, &p85, &p85 }, &desired_dummy, &perm_dummy, &out6_hi);
        try testing.expect(dec6_hi == .proceed);
        for (out6_hi) |w| try testing.expect(w >= 3);

        gs.plain_gain_streak = 2;
        var out4: [3]usize = @splat(1);
        for ([_]f64{ 0, -1, std.math.nan(f64), std.math.inf(f64) }) |invalid| {
            gs.cost.sunk_draft_ms = invalid;
            const dec4 = GroupTraits.finalizeWidths(&m_dummy, &gs, 3, 16, false, &mins3, &maxs3, &.{ &p65, &p40, &p40 }, &desired_dummy, &perm_dummy, &out4);
            try testing.expect(dec4 == .plain_fallback);
            try testing.expectEqual([3]usize{ 1, 1, 1 }, out4);
            try testing.expectEqual(@as(u32, 2), gs.plain_gain_streak);
        }
        gs.cost.sunk_draft_ms = 0;

        // Zero-draft all-copy tick (tick_all_copy = true) is NOT penalized by draft_ms.
        gs.tick_all_copy = true;
        var out4_copy: [3]usize = @splat(1);
        const dec4_copy = GroupTraits.finalizeWidths(&m_dummy, &gs, 3, 16, false, &mins3, &maxs3, &.{ &p65, &p40, &p40 }, &desired_dummy, &perm_dummy, &out4_copy);
        gs.tick_all_copy = false;
        try testing.expect(dec4_copy == .proceed);
        try testing.expectEqual([3]usize{ 2, 1, 1 }, out4_copy);
    }

    // 3. Full-resident parity: identical marginal rows=4 on resident (!stream_mode) is untouched by draft_ms gate.
    {
        var gs_res: group_policy.GroupSchedState = .{};
        gs_res.ensure(cost_policy, true);
        gs_res.cost.observePlain(3, 63.1);
        gs_res.cost.row_ms = 11.83;
        gs_res.cost.row_samples = 8;
        gs_res.cost.draft_ms = 5.4;
        var out_res: [3]usize = @splat(1);
        const dec_res = GroupTraits.finalizeWidths(&m_dummy, &gs_res, 3, 16, false, &mins3, &maxs3, &.{ &p65, &p40, &p40 }, &desired_dummy, &perm_dummy, &out_res);
        try testing.expect(dec_res == .proceed);
        try testing.expectEqual([3]usize{ 2, 1, 1 }, out_res);
    }

    // 4. Low-acceptance phase skips >=85% of drafting, then high-acceptance shift (p=0.88) recovers via periodic probe.
    {
        var priors = [_]f32{ 0.40, 0.38, 0.36 };
        const max5 = [_]usize{ 5, 5, 5 };
        var drafts_low: usize = 0;
        var skips_low: usize = 0;
        for (0..30) |_| {
            if (gs.shouldSkipPredraftBatch(3, 16, &priors, &max5, false)) {
                skips_low += 1;
                gs.observePlainPredraft(3, 63.1, 3.4, false);
            } else {
                drafts_low += 1;
                gs.observePlainWithFill(3, 63.1, 3.4, 5.4, false);
            }
        }
        try testing.expect(skips_low >= 26); // >= 86% of wasted 5.4ms drafts eliminated!
        try testing.expect(drafts_low >= 2 and drafts_low <= 4);

        // Context shifts to high-acceptance code (true p = 0.88): periodic probe fires within <= 10 ticks,
        // verifies rows>=6, lifts priors above q_min, and sustains full speculation afterwards!
        var recovered_tick: ?usize = null;
        var spec_after_recovery: usize = 0;
        for (0..25) |tick| {
            if (gs.shouldSkipPredraftBatch(3, 16, &priors, &max5, false)) {
                gs.observePlainPredraft(3, 63.1, 3.4, false);
                continue;
            }
            var out_rec: [3]usize = @splat(1);
            const dec = GroupTraits.finalizeWidths(&m_dummy, &gs, 3, 16, false, &mins3, &maxs3, &.{ &p85, &p85, &p85 }, &desired_dummy, &perm_dummy, &out_rec);
            try testing.expect(dec == .proceed);
            if (recovered_tick == null) recovered_tick = tick;
            spec_after_recovery += 1;
            // Simulate observeGroupPrior lift after verified round.
            for (&priors) |*pr| pr.* = 0.75 * pr.* + 0.25 * 0.88 + 0.25;
            for (&priors) |*pr| pr.* = @min(pr.*, 0.88);
            gs.observeVerifyWithLookupFill(3, 6, 5.4, 98.6, 1.0, 4.2, 5, false, false, false);
        }
        try testing.expect(recovered_tick != null and recovered_tick.? <= group_policy.GroupSchedState.predraft_probe_interval);
        try testing.expect(spec_after_recovery >= 15);
    }
}

test "dsv41_sched: block=16 fillSlotBounds clamps verify rows to ring_slack" {
    const testing = std.testing;
    var m: dsv41_model.Model = undefined;
    m.cfg = .{ .dspark = .{ .block = 16 } };
    m.plans = null;

    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(cost_policy, true);

    var gen: Generator = undefined;
    gen.drafter_on = true;
    gen.done = false;
    gen.spec_disabled_runtime = false;
    gen.drafter_copy = false;
    gen.drafter_copy_rows = null;
    gen.drafter_round_ends_at = null;
    gen.opts = .{};
    gen.drafter_diag = .off;
    gen.drafter_policy = .{ .range = .{ .min_rows = 2, .max_rows = 17 } };
    gen.sampling = .{ .temperature = 0.0, .seed = null };
    gen.max_tokens = 64;
    gen.completion_tokens = 0;
    gen.eos_token_ids = &.{2};
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    gen.prompt_ids_owned = &.{};

    var box1: TestSlotBox = .{};
    const slot = box1.init(null, null, null);
    box1.gen = gen;
    defer box1.gen.?.generated_ids.deinit(testing.allocator);
    var box2: TestSlotBox = .{};
    const slot2 = box2.init(null, null, null);
    box2.gen = gen;
    defer box2.gen.?.generated_ids.deinit(testing.allocator);

    var scope: GroupTraits.DraftScope = .{};
    defer scope.deinit();
    // Simulate a 16-draft block (17 total rows: 1 pending + 16 drafts) produced for slot 0.
    for (0..17) |j| scope.ids_buf[0][j] = @intCast(10 + j);
    scope.ids_len[0] = 17;
    scope.is_copy[0] = true;
    scope.slot_draft_idx[0] = 0;
    scope.n_drafting = 1;

    const batch = [_]*Slot{ slot, slot2 };
    var min_rows = [_]usize{ 1, 1 };
    var max_rows_slot = [_]usize{ 1, 1 };
    var prob_buf: [max_rows][max_rows]f32 = undefined;
    var prob_slices: [2][]const f32 = .{ &.{}, &.{} };
    var unused = [_]usize{ 0, 0 };
    GroupTraits.fillSlotBounds(&m, &gs, &batch, &scope, 32, 2, &min_rows, &max_rows_slot, &prob_buf, &prob_slices, &unused);
    try testing.expect(max_rows_slot[0] <= dsv41_config.ring_slack);
    try testing.expect(group_sched.slotMaxDrafts(&gen, m.cfg.dspark.block, dsv41_config.ring_slack, 32, 2) <= dsv41_config.ring_slack - 1);
}

test "dsv41_sched grouped phase counts and loop priors" {
    const testing = std.testing;
    try testing.expectEqual(mlx.engine.PassPhase{ .kind = .mtp_draft, .active_slots = 3, .total_rows = 3 }, groupPhase(.mtp_draft, 3, 3));
    try testing.expectEqual(mlx.engine.PassPhase{ .kind = .decode_verify_mixed, .active_slots = 4, .total_rows = 11, .verify_rows = 7 }, groupPhase(.decode_verify_mixed, 4, 11));
    const loop = groupCostPolicy(40, 24);
    try testing.expectApproxEqAbs(@as(f64, 38.4), loop.resident.base_ms, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 3.2), loop.resident.row_ms, 1e-9);
    try testing.expectEqual(cost_policy.streamed, loop.streamed);
    try testing.expectEqual(cost_policy.resident, groupCostPolicy(40, 0).resident);
}

test "dsv41_sched paid draft changes marginal width without changing plain timing" {
    var m: dsv41_model.Model = undefined;
    m.plans = null;
    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(cost_policy, true);
    gs.cost.observePlain(4, 32);
    const mins: [4]usize = @splat(1);
    const maxs: [4]usize = @splat(2);
    // Row five costs 1.896 ms. Break-even falls from 4 * 1.896 / 32 to 4 * 1.896 / 35.6.
    const p = [_]f32{0.225};
    const probs: [4][]const f32 = @splat(&p);
    var perm: [4]usize = undefined;
    var out: [4]usize = undefined;
    for ([_]f64{ 0, 3.6 }, 1..) |paid, width| {
        gs.cost.sunk_draft_ms = paid;
        _ = GroupTraits.finalizeWidths(&m, &gs, 4, 8, false, &mins, &maxs, &probs, &mins, &perm, &out);
        try std.testing.expectEqual(@as([4]usize, @splat(width)), out);
        try std.testing.expectEqual(@as(f64, 32), gs.cost.plainAt(4));
    }
}

test "dsv41_sched resident short verifies do not price profitable c=2..8 drafts out of the batch" {
    var m: dsv41_model.Model = undefined;
    m.plans = null;
    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(groupCostPolicy(40, 0), true);
    // Synthetic 24 ms grouped plain baseline. Two short verifies charge all
    // overhead to eight extra rows before the median window fills.
    for (2..9) |n| gs.cost.observePlain(n, 24);
    for (0..2) |_| gs.cost.observeVerify(8, 16, 64.05, 0, 5.62);
    gs.cost.sunk_draft_ms = 5.62;
    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(4);
    var perm: [8]usize = undefined;
    var out: [8]usize = undefined;
    for (2..9) |n| {
        for ([_]f32{ 0.807, 0.75, 0.85 }) |q| {
            const p: [3]f32 = @splat(q);
            const probs: [8][]const f32 = @splat(&p);
            _ = GroupTraits.finalizeWidths(&m, &gs, n, 32, false, mins[0..n], maxs[0..n], probs[0..n], mins[0..n], perm[0..n], out[0..n]);
            for (out[0..n]) |w| try std.testing.expect(w >= 2);
        }
    }
    const low: [3]f32 = @splat(0.34);
    const high: [3]f32 = @splat(0.807);
    for ([_][]const f32{ &low, &high }, 0..) |p, i| {
        if (i == 1) {
            // Repeated expensive verifies must still defeat high confidence.
            for (0..12) |_| gs.cost.observeVerify(8, 16, 64.05, 0, 5.62);
        }
        const probs: [8][]const f32 = @splat(p);
        _ = GroupTraits.finalizeWidths(&m, &gs, 8, 32, false, &mins, &maxs, &probs, &mins, &perm, &out);
        try std.testing.expectEqual(mins, out);
    }
}

test "dsv41_sched cost_model bounded narrow verify spike and stale plain recovery" {
    var cost = group_policy.GroupCost.forLoad(cost_policy, true);
    cost.observePlain(4, 32);
    cost.observeVerify(4, 8, 320, 0, 0);
    try std.testing.expectApproxEqAbs(@as(f64, 2.25), cost.row_ms, 1e-9);
    for (0..15) |_| cost.observePlainWithFillOptDrift(4, 34, null, false);
    try std.testing.expectEqual(@as(f64, 2.25), cost.row_ms);
    for (0..32) |_| cost.observePlainWithFillOptDrift(4, 34, null, false);
    try std.testing.expect(cost.row_ms < 2.1 and cost.row_ms >= 2);
}

test "dsv41 packed prefill admits cold text with or without LoopCD and respects the billed width" {
    const testing = std.testing;
    var xfm = testTrunk("deepseek_v41");
    xfm.config = .{ .model_type = "deepseek_v41", .static_prefill_chunk = 8192 };
    var box: TestSlotBox = .{};
    const slot = box.init(&xfm, &xfm.config, null);
    var engine: @import("../expert_stream_types.zig").Engine = undefined;
    engine.layers = &.{};
    xfm.expert_stream = &engine;
    const m = try testing.allocator.create(dsv41_model.Model);
    defer testing.allocator.destroy(m);
    m.serves_rows = true;
    const Hook = struct {
        fn allResident(ctx: *anyopaque) callconv(.c) bool {
            const e: *@import("../expert_stream_types.zig").Engine = @ptrCast(@alignCast(ctx));
            return e.allResident();
        }
    };
    m.experts = .{ .hook = .{
        .ctx = &engine,
        .apply = undefined,
        .lease = undefined,
        .release = undefined,
        .all_resident = Hook.allResident,
    } };
    m.tap = null;
    m.trace = null;
    m.profile = null;
    m.head_plan = null;
    m.loop = null;
    var plans: dsv41_plan.Plans = .{ .gpa = testing.allocator, .reach = 8192, .region_rows = 8192 };
    m.plans = &plans;
    dsv41_state.of(&xfm).model = m;
    box.req = try sched.NativeRequest.create(.dsv41, testing.allocator, dsv41_model.Request{});
    defer if (box.req) |*r| r.deinit();
    var ids: [@import("../prefill_job.zig").PACKED_GROUP_MAX_TAIL + 1]u32 = undefined;
    slot.full_prompt = ids[0..294];
    const offload = @import("dsv41_offload.zig");
    try testing.expect(offload.max_slots_cap >= @import("../kv_cache.zig").MAX_BATCH_ROWS);
    const rt = try testing.allocator.create(offload.Runtime);
    defer testing.allocator.destroy(rt);
    m.kv_offload = rt;
    try testing.expect(!packedPrefillEligible(&slot.asConst()));
    m.kv_offload = null;
    try testing.expect(packedPrefillEligible(&slot.asConst()));
    m.experts.hook.all_resident = null;
    try testing.expect(!packedPrefillEligible(&slot.asConst()));
    m.experts.hook.all_resident = Hook.allResident;
    try testing.expectEqual(8192, packedMaxTokens(&xfm));
    plans.region_rows = 16384;
    xfm.config.static_prefill_chunk = 16384;
    try testing.expectEqual(8 * 2048, packedMaxTokens(&xfm));
    var lp: dsv41_model.Loop = undefined;
    lp.depth = 3;
    lp.cd_omega = 0.15;
    lp.cd_ref = .prev;
    lp.early_exit_cos = 0;
    m.loop = &lp;
    slot.enable_mtp = true;
    slot.has_mtp = true;
    try testing.expect(packedPrefillEligible(&slot.asConst()));
    lp.early_exit_cos = 0.9;
    try testing.expect(!packedPrefillEligible(&slot.asConst()));
    lp.early_exit_cos = 0;
    box.req.?.as(.dsv41, dsv41_model.Request).?.ablation = .{ .direction = &.{}, .strength = 1, .profile_idx = 0, .hash = 0 };
    try testing.expect(!packedPrefillEligible(&slot.asConst()));
    box.req.?.as(.dsv41, dsv41_model.Request).?.ablation = null;
    slot.top_logprobs = 1;
    try testing.expect(!packedPrefillEligible(&slot.asConst()));
    slot.top_logprobs = null;
    slot.full_prompt = ids[0 .. ids.len - 1];
    try testing.expect(packedPrefillEligible(&slot.asConst()));
    slot.full_prompt = &ids;
    try testing.expect(!packedPrefillEligible(&slot.asConst()));
    slot.full_prompt = ids[0..0];
    try testing.expect(!packedPrefillEligible(&slot.asConst()));
    slot.full_prompt = ids[0..294];
    slot.cached_tokens = 1;
    try testing.expect(!packedPrefillEligible(&slot.asConst()));
    slot.cached_tokens = 0;
    slot.media_start = 0;
    try testing.expect(!packedPrefillEligible(&slot.asConst()));
    slot.media_start = null;
    box.cancelled.store(true, .release);
    try testing.expect(!packedPrefillEligible(&slot.asConst()));
    box.cancelled.store(false, .release);
    m.serves_rows = false;
    try testing.expect(!packedPrefillEligible(&slot.asConst()));
    m.serves_rows = true;
    plans.region_rows = 3072;
    try testing.expectEqual(3072, packedMaxTokens(&xfm));
    xfm.config.static_prefill_chunk = 256;
    try testing.expectEqual(256, packedMaxTokens(&xfm));
    try testing.expect(!packedPrefillEligible(&slot.asConst()));
    xfm.config.static_prefill_chunk = 0;
    try testing.expectEqual(0, packedMaxTokens(&xfm));
}

test "dsv41_sched: fillSlotBounds applies SUSHI_DSV41_SURV_CUTOFF per stream while honoring min_rows_slot" {
    const testing = std.testing;
    const prev_tau = dsv41_config.survCutoffForTestPtr().*;
    defer dsv41_config.survCutoffForTestPtr().* = prev_tau;

    var m: dsv41_model.Model = undefined;
    m.cfg = .{ .dspark = .{ .block = 5 } };
    m.plans = null;

    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(cost_policy, true);

    var gen_a: Generator = undefined;
    gen_a.drafter_on = true;
    gen_a.done = false;
    gen_a.spec_disabled_runtime = false;
    gen_a.drafter_copy = false;
    gen_a.drafter_copy_rows = null;
    gen_a.drafter_round_ends_at = null;
    gen_a.opts = .{};
    gen_a.drafter_diag = .off;
    gen_a.drafter_policy = .{ .range = .{ .min_rows = 1, .max_rows = 6 } };
    gen_a.sampling = .{ .temperature = 0.0, .seed = null };
    gen_a.max_tokens = 64;
    gen_a.completion_tokens = 0;
    gen_a.eos_token_ids = &.{2};
    gen_a.generated_ids = .empty;
    gen_a.prompt_ids_owned = &.{};

    var box_a: TestSlotBox = .{};
    const slot_a = box_a.init(null, null, null);
    box_a.gen = gen_a;
    defer box_a.gen.?.generated_ids.deinit(testing.allocator);

    var box_b: TestSlotBox = .{};
    const slot_b = box_b.init(null, null, null);
    box_b.gen = gen_a;
    defer box_b.gen.?.generated_ids.deinit(testing.allocator);

    var scope: GroupTraits.DraftScope = .{};
    defer scope.deinit();
    // Slot 0 (low tail confidence: p ≈ [0.75, 0.10, 0.10, 0.10, 0.10] -> surv = [0.75, 0.075, ...]).
    for (0..6) |j| scope.ids_buf[0][j] = @intCast(10 + j);
    scope.ids_len[0] = 6;
    scope.blocks[0] = .{
        .gpa = testing.allocator,
        .ids = try testing.allocator.dupe(u32, scope.ids_buf[0][0..6]),
        .logits = &.{},
        .conf = try testing.allocator.dupe(f32, &.{ 1.1, -2.2, -2.2, -2.2, -2.2 }),
    };
    scope.block_idx[0] = 0;
    scope.dspark_drafts[0] = 5;
    scope.slot_draft_idx[0] = 0;
    scope.n_dspark_blocks = 1;
    // Slot 1 (high confidence: p ≈ [0.99, 0.99, 0.99, 0.99, 0.99] -> all 5 survive).
    for (0..6) |j| scope.ids_buf[1][j] = @intCast(30 + j);
    scope.ids_len[1] = 6;
    scope.blocks[1] = .{
        .gpa = testing.allocator,
        .ids = try testing.allocator.dupe(u32, scope.ids_buf[1][0..6]),
        .logits = &.{},
        .conf = try testing.allocator.dupe(f32, &.{ 5.0, 5.0, 5.0, 5.0, 5.0 }),
    };
    scope.block_idx[1] = 1;
    scope.dspark_drafts[1] = 5;
    scope.slot_draft_idx[1] = 1;
    scope.n_dspark_blocks = 2;
    scope.n_drafting = 2;

    const batch = [_]*Slot{ slot_a, slot_b };
    var min_rows = [_]usize{ 1, 1 };
    var max_rows_slot = [_]usize{ 1, 1 };
    var prob_buf: [max_rows][max_rows]f32 = undefined;
    var prob_slices: [2][]const f32 = .{ &.{}, &.{} };
    var unused = [_]usize{ 0, 0 };

    // Cutoff off: both slots keep full 6 rows.
    dsv41_config.survCutoffForTestPtr().* = 0.0;
    GroupTraits.fillSlotBounds(&m, &gs, &batch, &scope, 32, 2, &min_rows, &max_rows_slot, &prob_buf, &prob_slices, &unused);
    try testing.expectEqual(@as(usize, 6), max_rows_slot[0]);
    try testing.expectEqual(@as(usize, 6), max_rows_slot[1]);

    // Cutoff = 0.12: slot 0 truncates to 2 rows (1 surviving draft), slot 1 keeps all 6 rows.
    dsv41_config.survCutoffForTestPtr().* = 0.12;
    GroupTraits.fillSlotBounds(&m, &gs, &batch, &scope, 32, 2, &min_rows, &max_rows_slot, &prob_buf, &prob_slices, &unused);
    try testing.expectEqual(@as(usize, 2), max_rows_slot[0]);
    try testing.expectEqual(@as(usize, 1), prob_slices[0].len);
    try testing.expectEqual(@as(usize, 6), max_rows_slot[1]);
    try testing.expectEqual(@as(usize, 5), prob_slices[1].len);
}

test "dsv41_sched: TP2 resident policy selects cliff_rows=16, keeps TP1 untouched, and wins across c=1, c=4, and c=8" {
    const testing = std.testing;
    const tp = @import("../tp_types.zig");
    const plan_api = @import("../tensor/plan/plan_api.zig");
    const dsv41_drafter = @import("dsv41_drafter.zig");
    const drafter_rows = @import("../drafter_rows.zig");
    const cliff_16: usize = @import("sushi_trellis").kernels.DECODE_ROWS_MAX;

    // 1. Policy selection invariants: TP1 stays bit-identical (cliff_rows == 0), TP2/TP4 get cliff_rows == 16
    //    and realistic TP priors, and Loop scaling applies cleanly on both TP1 and TP2.
    const tp1 = groupCostPolicyFor(40, 0, 1);
    const tp2 = groupCostPolicyFor(40, 0, 2);
    const tp4 = groupCostPolicyFor(40, 0, 4);
    const tp2_loop = groupCostPolicyFor(40, 24, 2);
    try testing.expectEqual(cost_policy.resident, tp1.resident);
    try testing.expectEqual(@as(usize, 0), tp1.resident.cliff_rows);
    try testing.expectEqual(cliff_16, tp2.resident.cliff_rows);
    try testing.expectApproxEqAbs(@as(f64, 11.0), tp2.resident.base_ms, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 1.35), tp2.resident.row_ms, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 3.0), tp2.resident.draft_ms, 1e-9);
    try testing.expectEqual(cliff_16, tp4.resident.cliff_rows);
    try testing.expectApproxEqAbs(@as(f64, 0.8), tp4.resident.row_ms, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 17.6), tp2_loop.resident.base_ms, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 2.16), tp2_loop.resident.row_ms, 1e-9);
    try testing.expectEqual(cliff_16, tp2_loop.resident.cliff_rows);

    // 2. GroupTraits.groupSched wires TP2 resident policy automatically under tp.on() while leaving TP1 lazy/untouched.
    {
        const prev_mode = plan_api.current().mode;
        const prev_planned = tp.shared().planned_size;
        defer {
            plan_api.current().mode = prev_mode;
            tp.shared().planned_size = prev_planned;
        }
        var m_dummy: dsv41_model.Model = undefined;
        m_dummy.cfg = .{ .layers = 40 };
        m_dummy.head_plan = null;
        m_dummy.loop = null;

        // Non-TP1: groupSched leaves gs uninitialized for shared runtime's default cost_policy (cliff_rows == 0).
        plan_api.current().mode = .off;
        tp.shared().planned_size = 1;
        var xfm_tp1 = testTrunk("deepseek_v41");
        xfm_tp1.config = .{ .model_type = "deepseek_v41", .expert_resident = true };
        dsv41_state.of(&xfm_tp1).model = &m_dummy;
        const gs_tp1 = GroupTraits.groupSched(&xfm_tp1);
        try testing.expect(!gs_tp1.inited);
        gs_tp1.ensure(GroupTraits.cost_policy, true);
        try testing.expectEqual(@as(usize, 0), gs_tp1.cost.cliff_rows);
        try testing.expectApproxEqAbs(@as(f64, 24.0), gs_tp1.cost.base_ms, 1e-9);

        // Active TP2 (dry-plan tp.on()): groupSched pre-initializes TP2 resident policy (cliff_rows == 16).
        plan_api.current().mode = .dry;
        tp.shared().planned_size = 2;
        try testing.expect(tp.on());
        var xfm_tp2 = testTrunk("deepseek_v41");
        xfm_tp2.config = .{ .model_type = "deepseek_v41", .expert_resident = true };
        dsv41_state.of(&xfm_tp2).model = &m_dummy;
        const gs_tp2 = GroupTraits.groupSched(&xfm_tp2);
        try testing.expect(gs_tp2.inited);
        try testing.expectEqual(cliff_16, gs_tp2.cost.cliff_rows);
        try testing.expectApproxEqAbs(@as(f64, 11.0), gs_tp2.cost.base_ms, 1e-9);
        try testing.expectApproxEqAbs(@as(f64, 1.35), gs_tp2.cost.row_ms, 1e-9);
        // Subsequent shared ensure(Traits.cost_policy, true) is an idempotent no-op.
        gs_tp2.ensure(GroupTraits.cost_policy, true);
        try testing.expectEqual(cliff_16, gs_tp2.cost.cliff_rows);
        try testing.expectApproxEqAbs(@as(f64, 1.35), gs_tp2.cost.row_ms, 1e-9);
    }

    // 3. c=1 solo TP2: soloCostPriors + default survCutoff()==0.0 preserves full adaptive verify width at 72.8% acceptance.
    {
        var m_solo: dsv41_model.Model = undefined;
        m_solo.cfg = .{ .layers = 40, .dspark = .{ .block = 5 } };
        m_solo.head_plan = try tp.SlicePlan.initWithVocab(0, 2, 2, 256, 129280);
        m_solo.loop = null;
        var xfm_solo = testTrunk("deepseek_v41");
        xfm_solo.config = .{ .model_type = "deepseek_v41", .expert_resident = true };
        dsv41_state.of(&xfm_solo).model = &m_solo;
        const solo_priors = dsv41_drafter.soloCostPriors(&xfm_solo).?;
        try testing.expectApproxEqAbs(@as(f32, 11.7), solo_priors.plain_ms, 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 1.2), solo_priors.step_ms, 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 1.55), solo_priors.draft_ms, 1e-6);

        const prev_tau = dsv41_config.survCutoffForTestPtr().*;
        defer dsv41_config.survCutoffForTestPtr().* = prev_tau;
        dsv41_config.survCutoffForTestPtr().* = 0.0;
        const solo_pol = drafter_rows.Policy.initWithPriors(.{}, 5, solo_priors);
        // Raw logit 0.985 -> sigmoid ≈ 0.728. Solo TP2 picks 4-5 rows (3-4 drafts) cleanly.
        const conf72 = [_]f32{ 0.985, 0.985, 0.985, 0.985, 0.985 };
        const solo_w = solo_pol.rowsWithCutoff(&conf72, dsv41_config.survCutoff());
        try testing.expect(solo_w >= 4 and solo_w <= 6);
    }

    var m: dsv41_model.Model = undefined;
    m.plans = null;

    // 4. c=4 TP2 grouped: Wave-0 curve (plain=16.4ms, narrow=1.35ms/row, +20.5ms cliff at rows > 16).
    //    Stays <= 16 rows (4x4 = 3 drafts/slot), keeps row_ms clean after a cliff hit, and produces 0 plain_gain aborts at 72.8%.
    {
        var gs: group_policy.GroupSchedState = .{};
        gs.ensure(tp2, true);
        gs.cost.observePlain(4, 16.4);
        // Inject a Wave-0 cliff hit (T=19, +20.5ms step jump): must NOT contaminate narrow row_ms.
        gs.cost.observeVerify(4, 19, 16.4 + 20.5 + 1.30 * 15.0, 0.5, 2.8);
        try testing.expect(gs.cost.row_ms <= 1.40);
        try testing.expect(gs.cost.cliff_ms >= 9.0);

        const mins4: [4]usize = @splat(1);
        const maxs4: [4]usize = @splat(6);
        const p728 = [_]f32{ 0.728, 0.728, 0.728, 0.728, 0.728 };
        const p90 = [_]f32{ 0.90, 0.90, 0.90, 0.90, 0.90 };
        var perm4: [4]usize = undefined;
        var out4: [4]usize = undefined;
        gs.cost.sunk_draft_ms = 2.8;

        for ([_][]const f32{ &p728, &p90 }) |p_vec| {
            const probs4: [4][]const f32 = @splat(p_vec);
            var cross: usize = 0;
            var plain_gain: usize = 0;
            for (0..30) |_| {
                const dec = GroupTraits.finalizeWidths(&m, &gs, 4, 32, false, &mins4, &maxs4, &probs4, &mins4, &perm4, &out4);
                try testing.expectEqual(group_sched.FinalizeWidthsDecision.proceed, dec);
                var sum: usize = 0;
                for (out4) |w| {
                    if (w < 2) plain_gain += 1;
                    sum += w;
                }
                if (sum > cliff_16) cross += 1;
                const v_ms = if (sum <= cliff_16)
                    16.4 + 1.35 * @as(f64, @floatFromInt(sum - 4))
                else
                    16.4 + 20.5 + 1.30 * @as(f64, @floatFromInt(sum - 4));
                gs.cost.observeVerify(4, sum, v_ms, 0.5, 2.8);
            }
            try testing.expectEqual(@as(usize, 0), plain_gain);
            try testing.expectEqual(@as(usize, 0), cross);
            // High-confidence c=4 fills full 16-row narrow envelope (4x4 = 3 drafts/slot).
            if (p_vec[0] > 0.85) try testing.expectEqual([4]usize{ 4, 4, 4, 4 }, out4);
        }
    }

    // 5. c=8 TP2 grouped under real +18ms cliff: learns cliff_ms rapidly, stays at T=16 (8x2),
    //    and has ZERO false plain_gain aborts at 72.8% acceptance (contrast with cliff_rows=0 poisoning row_ms).
    {
        var gs8: group_policy.GroupSchedState = .{};
        gs8.ensure(tp2, true);
        gs8.cost.observePlain(8, 21.8);
        gs8.cost.sunk_draft_ms = 3.9;
        const mins8: [8]usize = @splat(1);
        const maxs8: [8]usize = @splat(4);
        const p728 = [_]f32{ 0.728, 0.728, 0.728 };
        const probs8: [8][]const f32 = @splat(&p728);
        var perm8: [8]usize = undefined;
        var out8: [8]usize = undefined;
        var cross8: usize = 0;
        var plain_gain8: usize = 0;
        for (0..40) |_| {
            const dec = GroupTraits.finalizeWidths(&m, &gs8, 8, 32, false, &mins8, &maxs8, &probs8, &mins8, &perm8, &out8);
            try testing.expectEqual(group_sched.FinalizeWidthsDecision.proceed, dec);
            var sum: usize = 0;
            for (out8) |w| {
                if (w < 2) plain_gain8 += 1;
                sum += w;
            }
            if (sum > cliff_16) cross8 += 1;
            const v_ms = if (sum <= cliff_16)
                21.8 + 1.35 * @as(f64, @floatFromInt(sum - 8))
            else
                21.8 + 18.0 + 1.30 * @as(f64, @floatFromInt(sum - 8));
            gs8.cost.observeVerify(8, sum, v_ms, 0.5, 3.9);
        }
        try testing.expectEqual(@as(usize, 0), plain_gain8);
        try testing.expect(cross8 <= 2);
        try testing.expectEqual([8]usize{ 2, 2, 2, 2, 2, 2, 2, 2 }, out8);
        try testing.expect(gs8.cost.row_ms < 1.70);
    }

    // 6. c=8 TP2 grouped under mild (+6ms) or zero cliff with high acceptance (90%):
    //    piecewise model is NOT a hard cap — it crosses > 16 to width 2-3 drafts/slot (24..32 total rows)!
    {
        var gs8_wide: group_policy.GroupSchedState = .{};
        gs8_wide.ensure(tp2, true);
        gs8_wide.cost.observePlain(8, 21.8);
        gs8_wide.cost.sunk_draft_ms = 3.9;
        const mins8: [8]usize = @splat(1);
        const maxs8: [8]usize = @splat(4);
        const p90 = [_]f32{ 0.90, 0.90, 0.90 };
        const probs8: [8][]const f32 = @splat(&p90);
        var perm8: [8]usize = undefined;
        var out8: [8]usize = undefined;
        var last_sum: usize = 0;
        for (0..30) |_| {
            const dec = GroupTraits.finalizeWidths(&m, &gs8_wide, 8, 32, false, &mins8, &maxs8, &probs8, &mins8, &perm8, &out8);
            try testing.expectEqual(group_sched.FinalizeWidthsDecision.proceed, dec);
            var sum: usize = 0;
            for (out8) |w| {
                try testing.expect(w >= 2);
                sum += w;
            }
            last_sum = sum;
            const v_ms = 21.8 + 6.0 + 1.05 * @as(f64, @floatFromInt(sum - 8));
            gs8_wide.cost.observeVerify(8, sum, v_ms, 0.5, 3.9);
        }
        try testing.expect(last_sum >= 24);
    }
}

test "dsv41_sched cost_model: resident cliff_rows with outlier_cap_mult learns step cliff rapidly without contaminating narrow row_ms" {
    const t = std.testing;
    const tp2 = groupCostPolicyFor(40, 0, 2);

    // 1. Cold-start c=8 wide rounds (row_samples == 0) hitting a +20ms cliff at T=24:
    //    cliff_ms absorbs the step within 2 rounds while narrow row_ms stays uncontaminated at 1.35.
    {
        var cost = group_policy.GroupCost.forLoad(tp2, true);
        cost.observePlain(8, 21.8);
        const extra24 = cost.effExtraRows(8, 24);
        const v24 = 21.8 + 20.0 + 1.35 * extra24;
        cost.observeVerify(8, 24, v24, 0.5, 3.9);
        try t.expectApproxEqAbs(@as(f64, 1.35), cost.row_ms, 1e-9);
        try t.expectApproxEqAbs(@as(f64, 1.35), cost.wide_row_ms, 1e-9);
        try t.expectApproxEqAbs(@as(f64, 10.0), cost.cliff_ms, 0.2);

        cost.observeVerify(8, 24, v24, 0.5, 3.9);
        try t.expectApproxEqAbs(@as(f64, 1.35), cost.row_ms, 1e-9);
        try t.expectApproxEqAbs(@as(f64, 15.0), cost.cliff_ms, 0.2);
    }

    // 2. Zero-cliff resident wide rounds keep cliff_ms == 0.0 and fit wide pair slope accurately under moe_row_decay < 1.
    {
        var flat = group_policy.GroupCost.forLoad(tp2, true);
        flat.observePlain(8, 21.8);
        const v20 = 21.8 + 1.35 * flat.effExtraRows(8, 20);
        const v28 = 21.8 + 1.35 * flat.effExtraRows(8, 28);
        flat.observeVerify(8, 20, v20, 0.5, 3.9);
        flat.observeVerify(8, 28, v28, 0.5, 3.9);
        try t.expectApproxEqAbs(@as(f64, 0.0), flat.cliff_ms, 1e-9);
        try t.expectApproxEqAbs(@as(f64, 1.35), flat.wide_row_ms, 0.05);
        try t.expectEqual(@as(u32, 1), flat.wide_pair_samples);
    }

    // 3. Transient single-round stall (+200ms) on cold-start wide sample #1 is bounded (not unbounded 200ms cliff)
    //    and decays back down when clean wide rounds follow.
    {
        var stall = group_policy.GroupCost.forLoad(tp2, true);
        stall.observePlain(8, 21.8);
        stall.observeVerify(8, 24, 21.8 + 200.0, 0.5, 3.9);
        try t.expect(stall.cliff_ms <= 23.0);
        try t.expectApproxEqAbs(@as(f64, 1.35), stall.row_ms, 1e-9);
        for (0..30) |_| stall.observeVerify(8, 24, 21.8 + 1.35 * stall.effExtraRows(8, 24), 0.5, 3.9);
        try t.expect(stall.cliff_ms < 4.0);
    }
}

test "dsv41_sched: Wave-2 c=8 plain_gain trajectory, c=4 trajectory, downward cliff_ms convergence, and TP1/streamed invariance" {
    const t = std.testing;
    const tp2 = groupCostPolicyFor(40, 0, 2);
    const tp4 = groupCostPolicyFor(40, 0, 4);
    const tp1 = groupCostPolicyFor(40, 0, 1);

    // Hardware latency curve matching Wave-2 TP2 DS4.1-Flash (f23263289):
    // plain(4)=16.4ms, plain(8)=19.5ms, narrow T=9..16 hits g2->g4 + rows_nax_8->16 (29..32ms),
    // wide T=17..32 runs sorted kpar_tm with verify(24) ≈ 37.0ms, verify(32) ≈ 41.0ms.
    const hwMs = struct {
        fn eval(total: usize) f64 {
            if (total <= 4) return 16.4;
            if (total <= 8) return 16.4 + (19.5 - 16.4) * @as(f64, @floatFromInt(total - 4)) / 4.0;
            if (total <= 16) return 29.0 + (32.0 - 29.0) * @as(f64, @floatFromInt(total - 9)) / 7.0;
            return 34.0 + (41.0 - 34.0) * @as(f64, @floatFromInt(total - 17)) / 15.0;
        }
    }.eval;

    var m: dsv41_model.Model = undefined;
    m.plans = null;

    // 1. Reproduce Wave-2 c=4 -> c=8 trajectory:
    //    c=4 runs narrow T=10..16 (inflating row_ms via g2->g4) + an occasional wide T=19 cliff hit,
    //    then c=8 runs 100 heterogeneous ticks (p = 0.72..0.88 per-draft mix, plain(8)=19.5ms, draft=3.86ms).
    {
        var gs: group_policy.GroupSchedState = .{};
        gs.ensure(tp2, true);
        gs.cost.observePlain(4, 16.4);
        gs.cost.sunk_draft_ms = 2.80;

        const mins4: [4]usize = @splat(1);
        const maxs4: [4]usize = @splat(6);
        var perm4: [4]usize = undefined;
        var out4: [4]usize = undefined;
        const c4_levels = [_]f32{ 0.92, 0.85, 0.78, 0.72, 0.65, 0.55 };
        var c4_pg: usize = 0;
        var c4_tok: f64 = 0;
        var c4_ms: f64 = 0;
        for (0..80) |tick| {
            var pbuf4: [4][5]f32 = undefined;
            var probs4: [4][]const f32 = undefined;
            for (0..4) |i| {
                const bp = c4_levels[(tick * 3 + i * 2) % c4_levels.len];
                var d: f32 = bp;
                for (0..5) |j| {
                    pbuf4[i][j] = d;
                    d *= 0.94;
                }
                probs4[i] = &pbuf4[i];
            }
            _ = GroupTraits.finalizeWidths(&m, &gs, 4, 64, false, &mins4, &maxs4, &probs4, &mins4, &perm4, &out4);
            var tot: usize = 0;
            for (out4, 0..) |w, i| {
                if (w < 2) c4_pg += 1;
                tot += w;
                c4_tok += 1.0;
                var surv: f64 = 1.0;
                for (0..w -| 1) |j| {
                    surv *= pbuf4[i][j];
                    c4_tok += surv;
                }
            }
            if (tot == 4) {
                c4_ms += 16.4 + 2.80;
                gs.cost.observePlain(4, 16.4);
            } else {
                const v_ms = hwMs(tot);
                c4_ms += v_ms + 2.80;
                gs.cost.observeVerify(4, tot, v_ms, 0.5, 2.80);
            }
        }
        // Inject 2 c=4 copy-extended wide T=19 cliff hits (like warmup/c4 rows=8..9) that raise cliff_ms.
        gs.cost.observeVerify(4, 19, 46.0, 0.5, 2.80);
        gs.cost.observeVerify(4, 19, 46.0, 0.5, 2.80);
        try t.expect(c4_pg <= 15);
        try t.expect(1000.0 * c4_tok / c4_ms > 300.0);

        // Transition to c=8: initial plain probe (3 EpisodeGate probe ticks at 19.5ms) then 100 decode ticks.
        for (0..4) |_| gs.cost.observePlain(8, 19.5);
        gs.cost.sunk_draft_ms = 3.86;
        const mins8: [8]usize = @splat(1);
        const maxs8: [8]usize = @splat(6);
        var perm8: [8]usize = undefined;
        var out8: [8]usize = undefined;
        const c8_levels = [_]f32{ 0.92, 0.86, 0.82, 0.78, 0.74, 0.72, 0.65, 0.58 };
        var c8_pg: usize = 0;
        var c8_wide: usize = 0;
        var c8_tok: f64 = 0;
        var c8_ms: f64 = 0;
        for (0..100) |tick| {
            var pbuf8: [8][5]f32 = undefined;
            var probs8: [8][]const f32 = undefined;
            for (0..8) |i| {
                const bp = c8_levels[(tick * 5 + i * 3) % c8_levels.len];
                var d: f32 = bp;
                for (0..5) |j| {
                    pbuf8[i][j] = d;
                    d *= 0.94;
                }
                probs8[i] = &pbuf8[i];
            }
            _ = GroupTraits.finalizeWidths(&m, &gs, 8, 64, false, &mins8, &maxs8, &probs8, &mins8, &perm8, &out8);
            var tot: usize = 0;
            for (out8, 0..) |w, i| {
                if (w < 2) c8_pg += 1;
                tot += w;
                c8_tok += 1.0;
                var surv: f64 = 1.0;
                for (0..w -| 1) |j| {
                    surv *= pbuf8[i][j];
                    c8_tok += surv;
                }
            }
            if (tot == 8) {
                c8_ms += 19.5 + 3.86;
                gs.cost.observePlain(8, 19.5);
            } else {
                if (tot > 16) c8_wide += 1;
                const v_ms = hwMs(tot);
                c8_ms += v_ms + 3.86;
                gs.cost.observeVerify(8, tot, v_ms, 0.5, 3.86);
            }
        }
        // Before fix: narrow g2->g4 slope poisons wide_row_ms and sticky cliff_ms locks c=8 into narrow
        // (c8_pg > 200, c8_wide == 0, pred24 > 50ms). After fix: c8_pg <= 80, pred24 ≈ 37ms, high wide engagement.
        try t.expect(c8_pg <= 80);
        try t.expect(c8_wide >= 80);
        try t.expectApproxEqAbs(hwMs(24), gs.cost.expectedMs(8, 24), 2.5);
        try t.expect(1000.0 * c8_tok / c8_ms > 460.0);
    }

    // 2. Resident TP2 downward cliff_ms convergence: an inflated cliff_ms (18ms) decays promptly when
    //    clean verify(24)=37.0ms rounds arrive (raw_cliff < cliff_ms), without affecting streamed loads.
    {
        var res = group_policy.GroupCost.forLoad(tp2, true);
        res.observePlain(8, 19.5);
        res.cliff_ms = 18.0;
        res.wide_samples = 10;
        for (0..5) |_| res.observeVerify(8, 24, 37.0, 0.5, 3.86);
        try t.expect(res.cliff_ms < 5.0);
        try t.expectApproxEqAbs(@as(f64, 37.0), res.expectedMs(8, 24), 4.0);
    }

    // 3. Resident TP2/TP4 drift & probe interval vs TP1 and streamed invariance.
    {
        var gs_tp1: group_policy.GroupSchedState = .{};
        gs_tp1.ensure(tp1, true);
        try t.expectEqual(@as(usize, 0), gs_tp1.cost.cliff_rows);
        try t.expectApproxEqAbs(@as(f64, 0.02), gs_tp1.cost.plain_row_drift, 1e-9);
        try t.expectEqual(group_policy.GroupSchedState.plain_gain_probe_interval, gs_tp1.plainGainProbeInterval());

        var gs_tp2: group_policy.GroupSchedState = .{};
        gs_tp2.ensure(tp2, true);
        try t.expectApproxEqAbs(@as(f64, 0.08), gs_tp2.cost.plain_row_drift, 1e-9);
        try t.expectEqual(@as(u32, 3), gs_tp2.plainGainProbeInterval());

        var gs_tp4: group_policy.GroupSchedState = .{};
        gs_tp4.ensure(tp4, true);
        try t.expectApproxEqAbs(@as(f64, 0.08), gs_tp4.cost.plain_row_drift, 1e-9);
        try t.expectEqual(@as(u32, 3), gs_tp4.plainGainProbeInterval());

        // Streamed path remains 100% untouched: slow cliff alpha and original drift/probe interval.
        var gs_str: group_policy.GroupSchedState = .{};
        gs_str.ensure(tp2, false);
        try t.expect(gs_str.cost.stream_mode);
        try t.expectApproxEqAbs(@as(f64, 0.08), gs_str.cost.plain_row_drift, 1e-9);
        try t.expectEqual(group_policy.GroupSchedState.streamed_plain_gain_probe_interval, gs_str.plainGainProbeInterval());
        gs_str.cost.observePlain(8, 60.0);
        gs_str.cost.cliff_ms = 18.0;
        gs_str.cost.wide_samples = 10;
        gs_str.cost.wide_row_ms = 5.0;
        const extra24 = gs_str.cost.effExtraRows(8, 24);
        gs_str.cost.observeVerify(8, 24, 60.0 + 5.0 * extra24, 0.5, 5.0);
        // alpha = 1 / min(11 + 3, 24) = 1/14 -> streamed cliff_ms decays by exactly 1/14 (not resident 0.25).
        try t.expectApproxEqAbs(18.0 * (13.0 / 14.0), gs_str.cost.cliff_ms, 0.05);
    }
}
