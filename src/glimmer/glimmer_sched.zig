//! Scheduler hooks for Muse-Glimmer-1.5: per-request hybrid KV init, KV-quant admission,
//! joined plain decode batching, grouped DFlash-2 speculative verify, packed prefill, and prefix restore targeting.
//! NOTE: Every `pub` decl in this file is checked by `src/arch/registry_test.zig:known_sched_hooks`!
const std = @import("std");
const build_options = @import("build_options");
const api = @import("../tensor/api.zig");
const mlx = @import("../tensor.zig");
const ForwardCtx = @import("../trunk.zig").ForwardCtx;
const Config = @import("../model.zig").ModelConfig;
const Trunk = @import("../trunk.zig").Trunk;
const PrefilledRow = @import("../model_handle.zig").PrefilledRow;
const KVQuantConfig = @import("../kv_quant_config.zig").KVQuantConfig;
const sched = @import("../arch/sched_types.zig");
const group_sched = @import("../group_sched.zig");
const group_policy = @import("../group_spec_policy.zig");
const Generator = @import("../generate.zig").Generator;
const Stopwatch = @import("../io_util.zig").Stopwatch;
const max_rows = group_policy.max_rows;

const g_cfg = @import("glimmer_config.zig");
const g_flags = @import("glimmer_flags.zig");
const types = @import("glimmer_types.zig");
const state = @import("glimmer_state.zig");
const fwd_call = @import("glimmer_forward_call.zig");
const drafter = @import("glimmer_drafter.zig");

const Slot = sched.SlotView;
const SlotConst = sched.SlotConstView;
const BatchCtx = sched.BatchCtx;

pub const max_concurrent_slots: usize = types.max_batch;

/// Keep solo requests on the fast solo DFlash-2 path; route `>= 2` concurrent slots
/// into `group_rt.batchedForward` (grouped DFlash-2 verify when a drafter is loaded,
/// plain `modelJoinPlain` otherwise).
pub const rows_company_min: usize = 2;
pub const joined_rows_min: usize = GroupTraits.joined_rows_min;

pub const row_cap_override: sched.RowCapOverride = .{
    .rows = 64,
    .why = "Muse-Glimmer-1.5 dense resident model schedules up to 64 concurrent slots",
};

/// Grouped verify row budget: caps total joined verify rows at 32 (up to 2 `BM=16` NAX tiles on M5 Max).
/// `allocateGroupWidthsPiecewise` with `cliff_rows=16` stays inside 1 tile (`<=16` rows, e.g. `4×4`)
/// unless acceptance justifies crossing into 2 tiles (`17..32` rows).
fn draftBudget(rows: usize) usize {
    return @min(rows, 32);
}

var groups_on_for_test = true;

pub fn initRequest(_: std.mem.Allocator, config: *const Config) !?state.Request {
    const c = g_cfg.Config.ofPtr(config) orelse return error.GlimmerConfigMissing;
    const kv_mode = types.GlobalKvMode.ofModelConfig(config) orelse return error.GlimmerKvWidthUnsupported;
    return state.Request.initFor(c, kv_mode);
}

pub fn checkKvQuant(_: *const Config, kv: KVQuantConfig) !void {
    if (!g_flags.storesKv(kv)) return error.GlimmerKvWidthUnsupported;
}

pub fn coolerRows(_: *const Config) sched.CoolerRows {
    return .{
        .rows = row_cap_override.rows,
        .why = row_cap_override.why,
    };
}

pub fn batches(config: *const Config) bool {
    return coolerRows(config).rows > 1;
}

pub fn modelBatches(xfm: *const Trunk) bool {
    return batches(&xfm.config) and (fwd_call.of(xfm) catch null) != null;
}

pub fn rowCap(config: *const Config) ?usize {
    return group_sched.rowCapFrom(@min(max_concurrent_slots, coolerRows(config).rows));
}

pub fn padsBatch(_: *const Config) bool {
    return false;
}

pub fn tickClass(slot: *const SlotConst) sched.TickClass {
    if (!slot.is_decoding or slot.top_logprobs != null) return .none;
    if (slot.sampling.call_force) |cf| if (cf.pending()) return .none;
    return group_sched.drafterTickClass(slot, modelBatches);
}

pub fn facts(_: *const Config) sched.Facts {
    return .{ .bills_checkpoints = true, .caps_ssm_checkpoints = true };
}

pub fn readyToBatch(xfm: *const Trunk, ctx: *ForwardCtx) bool {
    if (state.ofConst(xfm).model == null) return false;
    const r = state.requestOf(ctx) orelse return false;
    return r.verify_start_pos == null and r.cache.pos > 0 and r.cache.pos == ctx.cache.step;
}

pub fn batchArm(xfm: *Trunk, ctxs: []const *ForwardCtx) ?sched.BatchArm {
    if (ctxs.len == 0 or ctxs.len > (rowCap(&xfm.config) orelse return null)) return null;
    for (ctxs) |ctx| if (!readyToBatch(xfm, ctx)) return null;
    return .{ .moe_positions = false, .advances_offset = false };
}

/// Hardware-aware grouped cost policy matching `glimmer_drafter.soloCostPriors`.
/// On G17/NAX, `cliff_rows = 16` isolates the `BM = 16` tile boundary in `nax_kpar_f16_bn32`.
pub fn costPolicyFor(_: *const Config) group_policy.CostPolicy {
    const has_g17 = @import("sushi_device").current().has(.matrix_g17);
    const priors: group_policy.CostPriors = .{
        .base_ms = 30.0,
        .row_ms = 0.55,
        .draft_ms = 4.0,
        .cliff_rows = if (has_g17) 16 else 0,
    };
    return .{
        .resident = priors,
        .streamed = priors,
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .stale_plain_rounds = 16,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };
}

fn slicePlainRows(allocator: std.mem.Allocator, joined: api.Arr, n: usize) ![]mlx.mlx_array {
    const jsh = api.getShape(joined);
    const vocab = jsh[1];
    const out_logits = try allocator.alloc(mlx.mlx_array, n);
    var built: usize = 0;
    errdefer {
        for (out_logits[0..built]) |a| api.free(a);
        allocator.free(out_logits);
    }
    for (0..n) |i| {
        const row_view = try types.rows(joined, i, i + 1);
        defer api.free(row_view);
        out_logits[i] = try api.reshape(row_view, &.{ 1, 1, vocab });
        built += 1;
    }
    return out_logits;
}

pub const GroupTraits = struct {
    pub const Model = *fwd_call.ModelOpaque;
    pub const Request = *state.Request;
    pub const Rounds = drafter.rounds;
    pub const joined_rows_min: usize = 2;
    pub const deferred_tick_obs = true;
    pub const uniform_widths_in_test = false;
    pub const NoModelErr = error.GlimmerModelMissing;
    pub const NoRequestErr = error.GlimmerNoRequest;
    pub const NoGeneratorErr = error.GlimmerNoGenerator;
    pub const RowsWidthErr = error.InvalidGlimmerInput;
    pub const cost_policy: group_policy.CostPolicy = .{
        .resident = .{ .base_ms = 30.0, .row_ms = 0.55, .draft_ms = 4.0 },
        .streamed = .{ .base_ms = 30.0, .row_ms = 0.55, .draft_ms = 4.0 },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .stale_plain_rounds = 16,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };

    pub fn modelOf(xfm: *const Trunk) ?Model {
        return state.ofConst(xfm).model;
    }

    pub fn groupSched(xfm: *Trunk) *group_policy.GroupSchedState {
        return &state.of(xfm).group_sched;
    }

    pub fn requestOf(ctx: *const ForwardCtx) ?Request {
        return state.requestOf(ctx);
    }

    pub fn hasDrafter(xfm: *const Trunk) bool {
        return if (modelOf(xfm)) |m| fwd_call.modelHasDrafter(m) else false;
    }

    pub fn groupsOnForTest() bool {
        return groups_on_for_test;
    }

    pub fn groupsAllowed(xfm: *const Trunk) bool {
        return hasDrafter(xfm) and (!build_options.test_seams or groupsOnForTest());
    }

    pub fn joinedCap(xfm: *const Trunk, _: Model) usize {
        return draftBudget(coolerRows(&xfm.config).rows);
    }

    pub fn plainRowsCap(_: Model) usize {
        return max_concurrent_slots;
    }

    pub fn draftBlockLen(m: Model) usize {
        const bs = fwd_call.modelDrafterBlockSize(m);
        if (bs >= 2) return @min(@as(usize, bs - 1), types.dflash2_max_drafts);
        return types.dflash2_max_drafts;
    }

    pub fn groupFitsCap(_: Model, cap: usize, n: usize) bool {
        return n <= types.max_batch and draftBudget(cap) >= 2 * n;
    }

    pub fn groupEligible(gen: *const Generator) bool {
        return gen.drafter_on and !gen.done and !gen.spec_disabled_runtime and !gen.samplesSync() and
            gen.sampling.constraint == null and gen.sampling.think_bound == null and gen.sampling.call_force == null;
    }

    pub fn slotReadyToDraft(_: Model, gen: *const Generator, ctx: *const ForwardCtx, req: Request) bool {
        return req.verify_start_pos == null and req.cache.pos > 0 and req.cache.pos == ctx.cache.step and
            req.limit -| req.cache.pos > 1 and group_sched.slotWantsGroupDraft(gen, groupEligible(gen));
    }

    pub fn lmHeadNaxEligible(_: Model) bool {
        return false;
    }

    pub fn hasOpenVerify(req: Request) bool {
        return req.verify_start_pos != null;
    }

    pub fn requestPos(req: Request) ?usize {
        return req.cache.pos;
    }

    pub fn samplePlanned(_: Model, _: *const DraftScope) bool {
        return false;
    }

    pub const verdictStream = drafter.Hooks.verdictStream;

    pub fn resetRequest(_: Model, req: Request) void {
        req.reset();
    }

    pub fn dropGroupVerify(xfm: *Trunk, ctx: *ForwardCtx, _: bool) void {
        const m = fwd_call.of(xfm) catch return;
        const r = fwd_call.modelRequest(m, ctx);
        const scope = api.enter(fwd_call.modelStream(m));
        defer scope.end();
        fwd_call.modelAbortVerify(m, r);
        ctx.cache.step = r.cache.pos;
    }

    pub fn forwardPlain(
        allocator: std.mem.Allocator,
        _: *Trunk,
        m: Model,
        ids: []const u32,
        reqs: []const Request,
        _: bool,
        _: ?*Stopwatch,
        forwarded: *bool,
    ) !group_sched.PlainForwardRaw {
        const n = reqs.len;
        if (n == 0 or n > max_concurrent_slots or n != ids.len) return error.InvalidGlimmerInput;
        const prev_pp = mlx.engine.setPassPhase(.{ .kind = .decode, .active_slots = @intCast(n), .total_rows = @intCast(n) });
        defer _ = mlx.engine.setPassPhase(prev_pp);
        forwarded.* = true;
        const joined = try fwd_call.modelJoinPlain(m, reqs, ids);
        defer api.free(joined);
        return .{ .out = try slicePlainRows(allocator, joined, n) };
    }

    pub const DraftScope = struct {
        blocks: [types.max_batch]types.Draft = undefined,
        slot_draft_idx: [types.max_batch]?usize = @splat(null),
        n_drafting: usize = 0,
        draft_ns: u64 = 0,

        pub fn deinit(self: *DraftScope) void {
            for (self.blocks[0..self.n_drafting]) |*b| b.deinit();
            self.n_drafting = 0;
        }

        pub fn idsFor(self: *const DraftScope, d: usize) []const u32 {
            return self.blocks[d].ids;
        }

        pub fn confFor(self: *const DraftScope, d: usize) []const f32 {
            return self.blocks[d].conf;
        }
    };

    pub fn draftGroup(
        sch: BatchCtx,
        xfm: *Trunk,
        m: Model,
        gs: *group_policy.GroupSchedState,
        batch: []const *Slot,
        ctxs: []const *ForwardCtx,
        reqs: []const Request,
        wants: []const bool,
        cap: usize,
        scope: *DraftScope,
    ) !?group_policy.PlainReason {
        _ = xfm;
        gs.cost.sunk_draft_ms = 0;
        const n = batch.len;
        const block_d = draftBlockLen(m);
        if (block_d == 0) return .ineligible;

        const api_scope = api.enter(fwd_call.modelStream(m));
        defer api_scope.end();

        var batch_reqs: [types.max_batch]Request = undefined;
        var batch_t1s: [types.max_batch]u32 = undefined;
        var batch_widths: [types.max_batch]u32 = undefined;
        var batch_slot_idx: [types.max_batch]usize = undefined;
        var n_elig: usize = 0;
        var total_rows: usize = 0;

        for (batch, ctxs, reqs, wants, 0..) |slot, ctx, req, want, i| {
            if (!want) continue;
            const gen = slot.decodeState() orelse return NoGeneratorErr;
            const room = req.limit -| req.cache.pos;
            const limit = group_sched.slotMaxDrafts(gen, block_d, @min(room, types.dflash2_max_block), cap, n);
            if (limit == 0) continue;
            const width: u32 = @intCast(@min(limit, cap / n -| 1));
            if (width == 0) continue;
            if (req.cache.pos != ctx.cache.step or req.verify_start_pos != null) return error.GlimmerCachePositionMismatch;
            batch_reqs[n_elig] = req;
            batch_t1s[n_elig] = gen.next_token_id;
            batch_widths[n_elig] = width;
            batch_slot_idx[n_elig] = i;
            total_rows += width + 1;
            n_elig += 1;
        }
        if (n_elig == 0) return .ineligible;

        const prev_pp = mlx.engine.setPassPhase(.{
            .kind = .mtp_draft,
            .active_slots = @intCast(n_elig),
            .total_rows = @intCast(@min(total_rows, std.math.maxInt(u16))),
        });
        defer _ = mlx.engine.setPassPhase(prev_pp);

        var timer = Stopwatch.init(sch.io);
        if (n_elig == 1) {
            scope.blocks[0] = try fwd_call.modelDraftBlock(m, batch_reqs[0], batch_t1s[0], batch_widths[0], 0.0, null);
        } else {
            try fwd_call.modelDraftBlocksBatch(
                m,
                batch_reqs[0..n_elig],
                batch_t1s[0..n_elig],
                batch_widths[0..n_elig],
                0.0,
                null,
                scope.blocks[0..n_elig],
            );
        }
        scope.draft_ns = timer.read();
        scope.n_drafting = n_elig;
        for (0..n_elig) |d| {
            scope.slot_draft_idx[batch_slot_idx[d]] = d;
        }
        gs.cost.sunk_draft_ms = @as(f64, @floatFromInt(scope.draft_ns)) / 1e6;
        return null;
    }

    pub fn fillSlotBounds(
        _: Model,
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
        for (batch, 0..) |slot, i| {
            const d = scope.slot_draft_idx[i] orelse continue;
            const gen = slot.decodeStateConst().?;
            const ids = scope.idsFor(d);
            const conf = scope.confFor(d);
            const cut = Rounds.roundRows(gen, ids, ids.len);
            const width = @import("../mtp_plan.zig").rowsThroughId(ids[0..cut], gen.drafter_round_ends_at);
            max_rows_slot[i] = width;
            min_rows_slot[i] = group_sched.minRowsForDiag(gen, width, cap / n);
            const n_conf = @min(width -| 1, conf.len);
            const probs = prob_buf[i][0..n_conf];
            for (probs, 0..) |*p, j| {
                // `modelDraftBlock` stores log-odds (`sigmoid(conf) = p`).
                p.* = gs.calib.probability(group_policy.unitProbF32(group_policy.sigmoidF32(conf[j])));
            }
            prob_slices[i] = probs;
        }
    }

    pub fn finalizeWidths(
        _: Model,
        gs: *group_policy.GroupSchedState,
        n: usize,
        cap: usize,
        any_forced: bool,
        min_rows_slot: []const usize,
        max_rows_slot: []const usize,
        prob_slices: []const []const f32,
        _: []const usize,
        perm: []usize,
        final_rows: []usize,
    ) group_sched.FinalizeWidthsDecision {
        // Both fallback and verify pay the completed draft. Keep the measured plain baseline intact.
        var allocation = gs.cost;
        const paid = std.math.isFinite(allocation.sunk_draft_ms) and allocation.sunk_draft_ms > 0;
        if (paid and n > 0 and n <= max_rows) allocation.plain_ms[n] = gs.cost.plainAt(n) + allocation.sunk_draft_ms;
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
        if (any_verify) {
            group_policy.sortPermByDesired(n, final_rows, prob_slices, perm);
            gs.resetPlainGain();
            return .proceed;
        }
        if (comptime !build_options.test_seams) {
            if (!any_forced and n > 0 and n <= max_rows and gs.gates[n].mode != .plain and
                gs.maybeProbePlainGain(n, cap, max_rows_slot, prob_slices, final_rows))
            {
                group_policy.sortPermByDesired(n, final_rows, prob_slices, perm);
                return .proceed;
            }
        }
        return .{ .plain_fallback = .{
            .allow_plain = !build_options.test_seams and !any_forced,
            .template_cap_blocked = false,
        } };
    }

    pub fn beginGroupVerify(xfm: *Trunk, ctx: *ForwardCtx, ids: []const u32) !void {
        const m = try fwd_call.of(xfm);
        const r = fwd_call.modelRequest(m, ctx);
        if (r.verify_start_pos != null or r.cache.pos != ctx.cache.step) return error.GlimmerCachePositionMismatch;
        if (ids.len == 0 or ids.len > types.dflash2_max_block) return error.InvalidGlimmerInput;
        const end_pos = std.math.add(usize, r.cache.pos, ids.len) catch return error.GlimmerContextExceeded;
        try r.reserve(end_pos);
        r.verify_start_pos = r.cache.pos;
        r.verify_tap_count = 0;
    }

    pub fn onVerifyForwardEnter(
        gs: *group_policy.GroupSchedState,
        n: usize,
        _: usize,
        _: usize,
        perm: []const usize,
        final_rows: []const usize,
    ) void {
        if (!build_options.test_seams and !gs.group_logged) {
            gs.group_logged = true;
            var widths: [max_rows]u16 = undefined;
            for (0..n) |k| widths[k] = @intCast(final_rows[perm[k]]);
            @import("../log.zig").info("[glimmer-groups] grouped DFlash-2 engaged: {d} slots (widths {any})\n", .{ n, widths[0..n] });
        }
    }

    pub fn forwardVerify(
        _: *Trunk,
        m: Model,
        reqs: []const Request,
        perm: []const usize,
        ids: []const []const u32,
        total: usize,
        _: bool,
        _: *const DraftScope,
        rollback_reset: *bool,
        views: []api.Arr,
    ) !api.Arr {
        const n = reqs.len;
        if (n == 0 or n > max_concurrent_slots or perm.len != n or total == 0 or total > types.max_group_rows) {
            return error.InvalidGlimmerInput;
        }
        const m_cfg = fwd_call.modelConfig(m);
        const has_drafter = fwd_call.modelHasDrafter(m);
        var tap_layers_buf: [types.max_tap_layers]usize = undefined;
        const n_taps: usize = if (has_drafter) fwd_call.modelDrafterTapLayers(m, &tap_layers_buf) else 0;
        const tap_layers = tap_layers_buf[0..n_taps];
        if (has_drafter) {
            if (n_taps == 0 or n_taps > types.max_tap_layers) return error.InvalidDFlash2TapCount;
            for (tap_layers) |lid| {
                if (lid >= m_cfg.num_hidden_layers) return error.InvalidDFlash2TapCount;
            }
        }

        var groups: [max_concurrent_slots]state.Group = undefined;
        var start_pos: [max_concurrent_slots]usize = undefined;
        var is_plain: [max_concurrent_slots]bool = undefined;
        var flat_ids: [types.max_group_rows]u32 = undefined;
        var total_check: usize = 0;
        for (perm, 0..) |orig, k| {
            const req = reqs[orig];
            const seg = ids[orig];
            if (seg.len == 0 or seg.len > types.dflash2_max_block) return error.InvalidGlimmerInput;
            for (groups[0..k]) |prev_g| {
                if (prev_g.req == req) return error.InvalidGlimmerInput;
            }
            if (has_drafter and req.verify_tap_count > 0) return error.GlimmerVerifyOpen;
            if (seg.len == 1) {
                if (req.verify_start_pos != null) return error.GlimmerVerifyOpen;
                const next_pos = std.math.add(usize, req.cache.pos, 1) catch return error.GlimmerContextExceeded;
                try req.reserve(next_pos);
                is_plain[k] = true;
            } else {
                if (req.verify_start_pos != req.cache.pos) return error.GlimmerCachePositionMismatch;
                is_plain[k] = false;
            }
            if (total_check + seg.len > total or total_check + seg.len > flat_ids.len) return error.InvalidGlimmerInput;
            @memcpy(flat_ids[total_check .. total_check + seg.len], seg);
            total_check += seg.len;
            groups[k] = .{ .req = req, .rows = seg.len };
            start_pos[k] = req.cache.pos;
        }
        if (total_check != total) return error.InvalidGlimmerInput;

        const emb = try fwd_call.modelEmbedNormed(m, flat_ids[0..total], null);
        defer api.free(emb);

        var tap_outs: [types.max_tap_layers]api.Arr = @splat(api.none);
        defer for (tap_outs[0..n_taps]) |*a| {
            api.free(a.*);
            a.* = api.none;
        };
        const tap_opt: ?types.TapSpec = if (has_drafter) .{
            .layers = tap_layers,
            .outputs = tap_outs[0..n_taps],
        } else null;

        const prev_pp = mlx.engine.setPassPhase(.{
            .kind = .mtp_verify,
            .active_slots = @intCast(n),
            .total_rows = @intCast(total),
            .verify_rows = @intCast(total),
        });
        defer _ = mlx.engine.setPassPhase(prev_pp);

        rollback_reset.* = true;
        const h = try fwd_call.modelForwardGroupsRaw(m, groups[0..n], emb, tap_opt);
        defer api.free(h);
        const joined = try fwd_call.modelLmHead(m, h, false);
        errdefer api.free(joined);

        const vocab_size = m_cfg.vocab_size;
        var off: usize = 0;
        for (perm, groups[0..n]) |orig, g| {
            const block = try types.rows(joined, off, off + g.rows);
            defer api.free(block);
            views[orig] = try api.reshape(block, &.{ 1, @intCast(g.rows), @intCast(vocab_size) });
            off += g.rows;
        }

        off = 0;
        for (groups[0..n], start_pos[0..n], is_plain[0..n]) |g, spos, plain| {
            const end = off + g.rows;
            try g.req.cache.advance(g.rows);
            if (has_drafter) {
                for (0..n_taps) |ti| {
                    if (tap_outs[ti].ctx == null) return error.GlimmerVerifyNotOpen;
                    g.req.verify_taps[ti] = if (n == 1)
                        try api.retain(tap_outs[ti])
                    else
                        try types.rows(tap_outs[ti], off, end);
                    g.req.verify_tap_count = ti + 1;
                }
                if (plain) {
                    g.req.verify_start_pos = spos;
                    errdefer g.req.clearVerify();
                    try fwd_call.modelFinishVerify(m, g.req, 0);
                }
            }
            off = end;
        }
        return joined;
    }

    pub fn finishGroupVerify(
        xfm: *Trunk,
        verify_ctxs: []const *ForwardCtx,
        _: []const Request,
        verify_slot_idx: []const usize,
        accepteds: []const usize,
        _: *const DraftScope,
        opened_ctxs: []?*ForwardCtx,
    ) !void {
        const vc = verify_ctxs.len;
        if (vc == 0) return;
        const m = try fwd_call.of(xfm);
        const scope = api.enter(fwd_call.modelStream(m));
        defer scope.end();
        if (vc == 1) {
            const r = fwd_call.modelRequest(m, verify_ctxs[0]);
            try fwd_call.modelFinishVerify(m, r, accepteds[0]);
            verify_ctxs[0].cache.step = r.cache.pos;
            opened_ctxs[verify_slot_idx[0]] = null;
            return;
        }
        var reqs_buf: [types.max_batch]Request = undefined;
        for (0..vc) |vi| {
            reqs_buf[vi] = fwd_call.modelRequest(m, verify_ctxs[vi]);
        }
        try fwd_call.modelFinishVerifyBatch(m, reqs_buf[0..vc], accepteds[0..vc]);
        for (0..vc) |vi| {
            verify_ctxs[vi].cache.step = reqs_buf[vi].cache.pos;
            opened_ctxs[verify_slot_idx[vi]] = null;
        }
    }

    pub fn onPlainSlotAfterDraft(gen: *Generator, d: ?usize, probs: []const f32) void {
        if (d != null and probs.len > 0) gen.drafter_policy.observeGroupPrior(probs[0], 1);
    }

    pub fn afterPublishVerifySlot(
        gs: *group_policy.GroupSchedState,
        _: *Slot,
        gen: *Generator,
        _: []const u32,
        conf: []const f32,
        _: []const u32,
        verdict: Rounds.Verdict,
    ) void {
        if (conf.len == 0) return;
        var probs: [types.dflash2_max_drafts]f32 = undefined;
        const n_c = @min(conf.len, probs.len);
        for (conf[0..n_c], 0..) |c, j| {
            probs[j] = group_policy.unitProbF32(group_policy.sigmoidF32(c));
        }
        gs.calib.observeRound(probs[0..n_c], @intCast(n_c), verdict.accepted);
        gen.drafter_policy.observeGroupPrior(@floatFromInt(verdict.accepted), @floatFromInt(@min(n_c, verdict.accepted + 1)));
    }
};

const group_rt = group_sched.Runtime(GroupTraits);
pub const observeBatchedTick = group_rt.observeBatchedTick;

pub fn evalGroupVerdicts(
    xfm: *Trunk,
    batch: []const *Slot,
    verify_slot_idx: []const usize,
    verify_logits: []const mlx.mlx_array,
    verify_ids: []const []const u32,
    planned: bool,
    verdicts_out: []drafter.rounds.Verdict,
) !void {
    return group_rt.evalGroupVerdicts(xfm, batch, verify_slot_idx, verify_logits, verify_ids, planned, verdicts_out, null);
}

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
    if (hidden_rows) |out| out.* = null;
    const n = ctxs.len;
    if (n == 0 or n != batch.len or n != next_tokens.len or n > max_concurrent_slots) {
        return error.InvalidGlimmerInput;
    }
    const m = try fwd_call.of(xfm);
    const scope = api.enter(fwd_call.modelStream(m));
    defer scope.end();

    for (ctxs, 0..) |ctx, i| {
        const r = state.requestOf(ctx) orelse return error.GlimmerNoRequest;
        if (r.verify_start_pos != null or r.cache.pos != ctx.cache.step) return error.GlimmerCachePositionMismatch;
        for (ctxs[0..i]) |prev_ctx| {
            const prev_r = state.requestOf(prev_ctx).?;
            if (prev_r == r or prev_ctx.cache == ctx.cache) return error.InvalidGlimmerInput;
        }
    }

    GroupTraits.groupSched(xfm).ensure(costPolicyFor(&xfm.config), true);
    return group_rt.batchedForward(sch, allocator, xfm, batch, next_tokens, ctxs, rope_offsets, arm, hidden_rows);
}

pub fn packedMaxTokens(xfm: *const Trunk) usize {
    if (state.ofConst(xfm).model == null) return 0;
    const cfg = &xfm.config;
    var limit: usize = types.max_group_rows;
    for ([_]u32{ cfg.static_prefill_chunk, cfg.pinned_prefill_chunk, cfg.interleave_prefill_chunk }) |cap| {
        if (cap != 0) limit = @min(limit, cap);
    }
    return limit;
}

pub fn packedPrefillEligible(slot: *const SlotConst) bool {
    const xfm = slot.model.trunk orelse return false;
    if (slot.full_prompt.len == 0 or slot.full_prompt.len > packedMaxTokens(xfm)) return false;
    if (slot.cancelled.load(.acquire) or slot.cached_tokens != 0 or slot.cache.step != 0) return false;
    if (slot.has_vision_embeddings or slot.has_deferred_media or slot.media_start != null or
        slot.media_chain.len != 0 or slot.mrope_pos != null or slot.top_logprobs != null) return false;
    if (slot.prefill_driver_started or slot.prefill_hot_matched) return false;
    const gr = (if (slot.request.*) |*r| r.asConst(.glimmer, state.Request) else null) orelse return false;
    return gr.verify_start_pos == null and slot.full_prompt.len <= gr.limit;
}

pub fn forwardPrefillRows(xfm: *Trunk, tokens: []const mlx.mlx_array, ctxs: []const *ForwardCtx, rows: []const *PrefilledRow) !void {
    const n = tokens.len;
    const limit = packedMaxTokens(xfm);
    if (n == 0 or n > max_concurrent_slots or n != ctxs.len or n != rows.len or limit == 0) {
        return error.PackedPrefillUnsupported;
    }
    const m = try fwd_call.of(xfm);
    const m_cfg = fwd_call.modelConfig(m);
    const scope = api.enter(fwd_call.modelStream(m));
    defer scope.end();

    var ids_buf: [types.max_group_rows]u32 = undefined;
    var groups: [max_concurrent_slots]state.Group = undefined;
    var total: usize = 0;

    for (tokens, ctxs, rows, 0..) |a, ctx, row, i| {
        const sh = api.getShape(a);
        if (sh.len != 2 or sh[0] != 1 or sh[1] <= 0) return error.InvalidGlimmerInput;
        const len: usize = @intCast(sh[1]);
        if (ctx.vision_embeddings != null or ctx.skip_lm_head != ctxs[0].skip_lm_head or
            row.n_spans >= row.spans.len or total + len > limit) return error.PackedPrefillUnsupported;
        const r = state.requestOf(ctx) orelse return error.GlimmerNoRequest;
        if (r.verify_start_pos != null or (ctx.cache.step != 0 and r.cache.pos != ctx.cache.step)) return error.GlimmerCachePositionMismatch;
        for (groups[0..i], ctxs[0..i], rows[0..i]) |prev_g, prev_ctx, prev_row| {
            if (prev_g.req == r or prev_ctx.cache == ctx.cache or prev_row == row) return error.InvalidGlimmerInput;
        }
        if (len > r.limit -| ctx.cache.step) return error.GlimmerContextExceeded;
        if (api.dtype(a) != .int32 and api.dtype(a) != .uint32) return error.InvalidGlimmerInput;
        const host = try api.hostResult(u32, a, m_cfg.vocab_size);
        @memcpy(ids_buf[total .. total + len], host);
        groups[i] = .{ .req = r, .rows = len };
        total += len;
    }

    const prev_pp = mlx.engine.setPassPhase(.{ .kind = .prefill, .active_slots = @intCast(n), .total_rows = @intCast(total) });
    defer _ = mlx.engine.setPassPhase(prev_pp);

    var committed_spans: usize = 0;
    var mutated_kv = false;
    errdefer {
        for (rows[0..committed_spans]) |row| {
            if (row.n_spans > 0) {
                row.n_spans -= 1;
                const sp = &row.spans[row.n_spans];
                api.free(sp.logits);
                sp.logits = api.none;
                sp.len = 0;
            }
        }
        for (groups[0..n], ctxs) |g, ctx| {
            if (mutated_kv or ctx.cache.step == 0) {
                g.req.reset();
                ctx.cache.step = 0;
            }
        }
    }
    for (groups[0..n], ctxs) |g, ctx| {
        if (ctx.cache.step == 0) g.req.reset();
        try g.req.reserve(@max(ctx.cache.step + g.rows, @min(g.req.limit, ctx.cache.end_tokens)));
    }

    const emb = try fwd_call.modelEmbedNormed(m, ids_buf[0..total], null);
    defer api.free(emb);
    mutated_kv = true;
    const h = try fwd_call.modelForwardGroupsAutoTaps(m, groups[0..n], emb);
    defer api.free(h);

    var start: usize = 0;
    for (groups[0..n], ctxs, rows) |g, ctx, row| {
        const end = start + g.rows;
        try g.req.cache.advance(g.rows);
        ctx.cache.step = g.req.cache.pos;
        const span = &row.spans[row.n_spans];
        if (!ctx.skip_lm_head) {
            const last = try types.rows(h, end - 1, end);
            defer api.free(last);
            const logits = try fwd_call.modelLmHead(m, last, false);
            defer api.free(logits);
            span.logits = try api.reshape(logits, &.{ 1, 1, @intCast(m_cfg.vocab_size) });
        } else {
            span.logits = api.none;
        }
        span.len = g.rows;
        row.n_spans += 1;
        committed_spans += 1;
        start = end;
    }
}

pub fn modelStateBytes(slot: *const SlotConst) u64 {
    const r = if (slot.request.*) |*req| req.asConst(.glimmer, state.Request) else null;
    return if (r) |req| req.residentBytes() else 0;
}

pub fn restoreTarget(slot: *Slot, xfm: *Trunk) ?sched.RestoreTarget {
    const m = fwd_call.of(xfm) catch return null;
    const r = if (slot.request.*) |*req| req.as(.glimmer, state.Request) orelse return null else fwd_call.modelOwn(m);
    return .{ .rec = @import("../arch/prefix.zig").recurrent("glimmer", r), .log_tag = "[glimmer-prefix]" };
}

pub fn restoreEnd(_: *Slot, _: *Trunk) void {}

test "glimmer_sched: readyToBatch rejects open verify frame, pos 0, and cache mismatch" {
    const testing = std.testing;
    var xfm: Trunk = undefined;
    xfm.config = .{};
    xfm.arch_state = .{};
    var dummy_model: u8 = 0;
    state.of(&xfm).model = @ptrCast(&dummy_model);

    var req = state.Request{};
    req.cache.pos = 4;
    var kv: @import("../trunk.zig").KVCache = undefined;
    kv.step = 4;
    var ctx: ForwardCtx = undefined;
    ctx.cache = &kv;
    ctx.arch_ctx = .{};
    state.ctxOf(&ctx).request = &req;

    try testing.expect(readyToBatch(&xfm, &ctx));
    req.verify_start_pos = 4;
    try testing.expect(!readyToBatch(&xfm, &ctx));
    req.verify_start_pos = null;
    req.cache.pos = 0;
    kv.step = 0;
    try testing.expect(!readyToBatch(&xfm, &ctx));
    req.cache.pos = 5;
    kv.step = 4;
    try testing.expect(!readyToBatch(&xfm, &ctx));
}

test "glimmer_sched: tickClass classifies active DFlash-2 slots as rows_company with rows_company_min=2" {
    const testing = std.testing;
    const KVCache = @import("../trunk.zig").KVCache;
    try testing.expectEqual(@as(usize, 2), rows_company_min);
    try testing.expectEqual(@as(usize, 2), joined_rows_min);

    var xfm: Trunk = undefined;
    xfm.config = .{};
    xfm.arch_state = .{};
    var dummy_model: u8 = 0;
    state.of(&xfm).model = @ptrCast(&dummy_model);

    var gen_val: Generator = undefined;
    gen_val.drafter_on = true;
    gen_val.done = false;
    var gen_opt: ?Generator = gen_val;
    var kv: KVCache = undefined;
    var moe_off: usize = 0;
    var req_opt: std.meta.Child(@FieldType(SlotConst, "request")) = null;
    var ctx: ForwardCtx = undefined;
    var cancel = std.atomic.Value(bool).init(false);

    var slot: SlotConst = .{
        .is_decoding = true,
        .model = .{ .trunk = &xfm },
        .cache = &kv,
        .moe_seq_offset = &moe_off,
        .request = &req_opt,
        .ctx = &ctx,
        .legacy_gen = &gen_opt,
        .cancelled = &cancel,
    };

    try testing.expectEqual(sched.TickClass.rows_company, tickClass(&slot));

    slot.is_decoding = false;
    try testing.expectEqual(sched.TickClass.none, tickClass(&slot));
    slot.is_decoding = true;

    slot.top_logprobs = 1;
    try testing.expectEqual(sched.TickClass.none, tickClass(&slot));
    slot.top_logprobs = null;

    gen_opt.?.drafter_on = false;
    try testing.expectEqual(sched.TickClass.none, tickClass(&slot));
}

test "glimmer_sched: grouped DFlash-2 row budget, costPolicyFor, slotReadyToDraft, and finalizeWidths" {
    const testing = std.testing;
    const device = @import("sushi_device");
    var dummy_m_byte: u8 = 0;
    const dummy_m: *types.ModelOpaque = @ptrCast(&dummy_m_byte);

    var xfm: Trunk = undefined;
    xfm.config = .{ .model_type = "muse_glimmer" };
    xfm.arch_state = .{};

    // Row budget caps at 32 independent of 64 plain concurrent slots.
    const cap = GroupTraits.joinedCap(&xfm, dummy_m);
    try testing.expectEqual(@as(usize, 32), cap);
    try testing.expectEqual(@as(usize, 64), GroupTraits.plainRowsCap(dummy_m));
    for ([_]usize{ 2, 3, 4, 8, 16, 17, 32, 64 }, [_]bool{ true, true, true, true, true, false, false, false }) |n, fits| {
        try testing.expectEqual(fits, GroupTraits.groupFitsCap(dummy_m, cap, n));
    }
    try testing.expectEqual(@as(usize, 12), draftBudget(12));

    // costPolicyFor isolates BM=16 NAX tile cliff on G17 and disables it on SIMD-only devices.
    var cfg: Config = .{ .model_type = "muse_glimmer" };
    {
        const nax = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
        defer nax.end();
        const p = costPolicyFor(&cfg);
        try testing.expectEqual(@as(usize, 16), p.resident.cliff_rows);
        try testing.expectApproxEqAbs(@as(f64, 30.0), p.resident.base_ms, 1e-9);
        try testing.expectApproxEqAbs(@as(f64, 0.55), p.resident.row_ms, 1e-9);
        try testing.expectApproxEqAbs(@as(f64, 4.0), p.resident.draft_ms, 1e-9);
        try testing.expect(p.require_measured_plain);
    }
    {
        const simd = device.withProfile(device.simdOnly());
        defer simd.end();
        try testing.expectEqual(@as(usize, 0), costPolicyFor(&cfg).resident.cliff_rows);
    }

    // groupEligible / slotReadyToDraft gate on open verify frame, room, cache sync, and generator flags.
    var req = state.Request{};
    req.cache.pos = 8;
    req.limit = 32;
    var kv: @import("../trunk.zig").KVCache = undefined;
    kv.step = 8;
    var ctx: ForwardCtx = undefined;
    ctx.cache = &kv;
    ctx.arch_ctx = .{};

    var gen: Generator = undefined;
    gen.drafter_on = true;
    gen.done = false;
    gen.spec_disabled_runtime = false;
    gen.sampling = .{};
    gen.max_tokens = 64;
    gen.completion_tokens = 10;
    gen.drafter_diag = .off;
    gen.drafter_policy = .{};

    try testing.expect(GroupTraits.groupEligible(&gen));
    try testing.expect(GroupTraits.slotReadyToDraft(dummy_m, &gen, &ctx, &req));

    req.verify_start_pos = 8;
    try testing.expect(!GroupTraits.slotReadyToDraft(dummy_m, &gen, &ctx, &req));
    req.verify_start_pos = null;

    req.limit = 9; // room == 1 -> no room to verify draft
    try testing.expect(!GroupTraits.slotReadyToDraft(dummy_m, &gen, &ctx, &req));
    req.limit = 32;

    kv.step = 7; // desynced
    try testing.expect(!GroupTraits.slotReadyToDraft(dummy_m, &gen, &ctx, &req));
    kv.step = 8;

    gen.max_tokens = 11; // rem_tokens == 1
    try testing.expect(!GroupTraits.slotReadyToDraft(dummy_m, &gen, &ctx, &req));
    gen.max_tokens = 64;

    gen.spec_disabled_runtime = true;
    try testing.expect(!GroupTraits.groupEligible(&gen));
    try testing.expect(!GroupTraits.slotReadyToDraft(dummy_m, &gen, &ctx, &req));
    gen.spec_disabled_runtime = false;

    gen.sampling.constraint = null;
    gen.sampling.temperature = 0.0;
    gen.sampling.seed = 42;
    try testing.expect(GroupTraits.groupEligible(&gen));

    // finalizeWidths respects BM=16 cliff for c=4: moderate acceptance stays inside 16 rows (4×4 = 1 tile),
    // while high acceptance with zero/tiny cliff scales up to 32 rows (2 tiles).
    const nax = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
    defer nax.end();
    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(costPolicyFor(&cfg), true);
    gs.cost.observePlain(4, 32.0);
    gs.cost.wide_samples = 4;
    gs.cost.cliff_ms = 24.0;
    gs.cost.wide_row_ms = 0.8;
    const mins: [4]usize = @splat(1);
    const maxs: [4]usize = @splat(8);
    const desired: [4]usize = @splat(4);
    const med_p = [_]f32{ 0.80, 0.70, 0.60, 0.40, 0.30, 0.20, 0.10 };
    const med_probs: [4][]const f32 = @splat(&med_p);
    var perm = [_]usize{ 0, 1, 2, 3 };
    var final_rows: [4]usize = @splat(1);
    const dec_narrow = GroupTraits.finalizeWidths(dummy_m, &gs, 4, 32, false, &mins, &maxs, &med_probs, &desired, &perm, &final_rows);
    try testing.expect(dec_narrow == .proceed);
    var sum_narrow: usize = 0;
    for (final_rows) |w| sum_narrow += w;
    try testing.expect(sum_narrow <= 16);
    try testing.expect(sum_narrow > 4);

    // High acceptance + small cliff unlocks 2nd BM=16 tile (>16 total rows).
    gs.cost.cliff_ms = 1.0;
    gs.cost.wide_row_ms = 0.55;
    const hi_p = [_]f32{ 0.96, 0.95, 0.94, 0.93, 0.92, 0.90, 0.88 };
    const hi_probs: [4][]const f32 = @splat(&hi_p);
    perm = .{ 0, 1, 2, 3 };
    final_rows = @splat(1);
    const dec_wide = GroupTraits.finalizeWidths(dummy_m, &gs, 4, 32, false, &mins, &maxs, &hi_probs, &desired, &perm, &final_rows);
    try testing.expect(dec_wide == .proceed);
    var sum_wide: usize = 0;
    for (final_rows) |w| sum_wide += w;
    try testing.expect(sum_wide > 16 and sum_wide <= 32);

    // Sunk draft cost prevents discarding borderline drafts while preserving measured plain_ms[4].
    gs.cost.cliff_ms = 25.0;
    gs.cost.wide_row_ms = 5.0;
    gs.cost.row_ms = 5.0;
    const low_p = [_]f32{ 0.45, 0.25, 0.15 };
    const low_probs: [4][]const f32 = @splat(&low_p);
    gs.cost.sunk_draft_ms = 0.0;
    perm = .{ 0, 1, 2, 3 };
    final_rows = @splat(1);
    const dec_fb = GroupTraits.finalizeWidths(dummy_m, &gs, 4, 32, false, &mins, &.{ 4, 4, 4, 4 }, &low_probs, &.{ 1, 1, 1, 1 }, &perm, &final_rows);
    try testing.expect(dec_fb == .plain_fallback);
    gs.cost.sunk_draft_ms = 16.0;
    perm = .{ 0, 1, 2, 3 };
    final_rows = @splat(1);
    const dec_sunk = GroupTraits.finalizeWidths(dummy_m, &gs, 4, 32, false, &mins, &.{ 4, 4, 4, 4 }, &low_probs, &.{ 1, 1, 1, 1 }, &perm, &final_rows);
    try testing.expect(dec_sunk == .proceed);
    try testing.expectApproxEqAbs(@as(f64, 32.0), gs.cost.plain_ms[4], 1e-9);
}

test "glimmer_sched: grouped deferred observations belong to Trunk state and reset on deinit" {
    const testing = std.testing;
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    const st = state.of(&xfm);
    const gs = &st.group_sched;
    gs.ensure(GroupTraits.cost_policy, true);
    try testing.expectApproxEqAbs(@as(f64, 30.0), gs.cost.base_ms, 1e-9);
    gs.pending_tick_obs = .{ .plain = .{ .n = 4, .round_draft_ms = null, .epoch_moved = false } };
    observeBatchedTick(&xfm, 34_000_000);
    try testing.expect(gs.pending_tick_obs == null);
    st.deinit(testing.allocator);
    try testing.expect(!gs.inited);
    gs.ensure(GroupTraits.cost_policy, true);
    try testing.expect(gs.inited);
}
