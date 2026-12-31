//! Hy4.1-Flash Cooler kernel warmup (`warmAll` across kernels, joined decode, DFly2.1 drafter, joined groups, and span tails).
//! Drops legacy affine `kv8` and `hidden_correction` warmups; adds `sym_i8_gs16` and `DFly2.1` warmups.
const std = @import("std");
const api = @import("../tensor/api.zig");
const core = @import("../tensor/core.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const fixed_ring = @import("../tensor/plan/plan_host.zig").fixed_ring;
const tp = @import("../tp_types.zig");
const log = @import("../log.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const kv_quant = @import("../kv_quant.zig");
const expert_stream = @import("../expert_stream_types.zig");
const fwd = @import("hy4_forward_call.zig").fwd;
const hy4_index = @import("hy4_forward_call.zig").index;
const hy4_latent = @import("hy4_forward_call.zig").latent;
const hy4_row = @import("hy4_forward_call.zig").row;
const hy4_absorb = @import("hy4_forward_call.zig").absorb;
const hy4_chain = @import("hy4_forward_call.zig").chain;
const hy4_stq = @import("hy4_forward_call.zig").stq;
const hy4_dfly = @import("hy4_dfly.zig");
const hy4_plan = @import("hy4_plan.zig");
const hy4_moe = @import("hy4_forward_call.zig").moe;
const hy4_model = @import("hy4_model.zig");
const hy4_joined = @import("hy4_joined.zig");
const trellis = @import("sushi_trellis");
const stq_embed = trellis.stq_embed;

const Model = hy4_model.Model;
const Request = hy4_model.Request;

/// Scoped warmup suppression for `expert_stream` (`bias_auto` / `bias_adaptive`), preserving nested callers.
const WarmBiasGuard = struct {
    experts: ?*expert_stream.Engine,
    prev: bool,

    fn begin(experts: ?*expert_stream.Engine) WarmBiasGuard {
        const prev = if (experts) |e| e.warming else false;
        if (experts) |e| e.setBiasWarmup(true);
        return .{ .experts = experts, .prev = prev };
    }

    fn end(self: WarmBiasGuard) void {
        if (self.experts) |e| e.setBiasWarmup(self.prev);
    }
};

pub fn canDryWarm(self: *const Model) bool {
    return plan_api.dryWarmEligibleNow(api.isStream(self.s), self.plans != null or self.recorded != null, self.tp_shard != null or tp.on());
}

fn runDryStage(m: *Model, stage: *plan_api.DryStage, ctx: anytype, comptime body: anytype) !void {
    const Wrap = struct { m: *Model, inner: @TypeOf(ctx) };
    _ = try stage.run(Wrap{ .m = m, .inner = ctx }, struct {
        fn run(w: Wrap) !void {
            defer hy4_moe.dropLastMoeAcc(&w.m.last_moe_acc);
            try body(w.inner);
        }
    }.run);
}

fn seedWarmReq(self: *Model, req_: *Request, need_handover: bool) !void {
    const lent = self.lend(req_);
    defer lent.end();
    if (core.dryOn()) {
        const reach: usize = @max(@as(usize, self.config.window) + 1, 512);
        try self.dryState(1, reach);
        if (need_handover) try self.dryHandover();
        return;
    }
    const bias_guard = WarmBiasGuard.begin(self.experts);
    defer bias_guard.end();
    if (self.experts) |e| e.beginForward();
    defer if (self.experts) |e| e.finishForward(1);
    const ro: Model.Readout = if (self.hasLmHead()) .all else .none;
    const logits = try self.forwardReadout(&.{0}, ro);
    if (logits.ctx != null) api.free(logits);
}

const KernelsCtx = struct { m: *Model, kv: kv_quant.KVQuantConfig };
const JoinedCtx = struct { m: *Model, rows: usize, kv: kv_quant.KVQuantConfig };
const DrafterCtx = struct { m: *Model, d: *const hy4_dfly.Drafter, kv: kv_quant.KVQuantConfig };
const GroupsDraftCtx = struct { m: *Model, d: *const hy4_dfly.Drafter, rows: usize, kv: kv_quant.KVQuantConfig };

/// Runs all Hy4.1-Flash warmup stages (`warmKernels`, `warmJoined`, and when present DFly2.1 `warmDrafter` +
/// `warmJoinedGroups`) under `sym_i8_gs16` or BF16 KV. Under TP, `drafter_on` keeps rank 0 and rank 1 in exact
/// collective lockstep even though `drafter` is null on followers (`drafter_locality = .rank0_local`).
pub noinline fn warmAll(self: *Model, drafter: ?*const hy4_dfly.Drafter, rows: usize, kv: kv_quant.KVQuantConfig, drafter_on: bool) !void {
    const bias_guard = WarmBiasGuard.begin(self.experts);
    defer bias_guard.end();
    if (canDryWarm(self)) {
        if (self.plans) |p| try p.host.releaseAliasLease();
        const dry_guard = plan_api.DryMakesGuard.begin();
        defer dry_guard.end();
        var stage = plan_api.DryStage.init(self.gpa);
        defer stage.deinit();
        const made0 = api.engine.pipelinesMade().count;
        const t0 = @import("../load_clock.zig").now();
        try runDryStage(self, &stage, KernelsCtx{ .m = self, .kv = kv }, struct {
            fn run(c: KernelsCtx) !void {
                try warmKernelsBody(c.m, c.kv);
            }
        }.run);
        try runDryStage(self, &stage, JoinedCtx{ .m = self, .rows = rows, .kv = kv }, struct {
            fn run(c: JoinedCtx) !void {
                try warmJoinedBody(c.m, c.rows, c.kv);
            }
        }.run);
        if (drafter) |d| {
            try runDryStage(self, &stage, DrafterCtx{ .m = self, .d = d, .kv = kv }, struct {
                fn run(c: DrafterCtx) !void {
                    try warmDrafterDraftsBody(c.m, c.d, c.kv);
                }
            }.run);
            try runDryStage(self, &stage, DrafterCtx{ .m = self, .d = d, .kv = kv }, struct {
                fn run(c: DrafterCtx) !void {
                    try warmDrafterVerifyBody(c.m, c.kv);
                }
            }.run);
            try runDryStage(self, &stage, GroupsDraftCtx{ .m = self, .d = d, .rows = rows, .kv = kv }, struct {
                fn run(c: GroupsDraftCtx) !void {
                    try warmJoinedGroupsDraftBody(c.m, c.d, c.rows, c.kv);
                }
            }.run);
            try runDryStage(self, &stage, JoinedCtx{ .m = self, .rows = rows, .kv = kv }, struct {
                fn run(c: JoinedCtx) !void {
                    try warmJoinedGroupsExtendBody(c.m, c.rows, c.kv);
                }
            }.run);
        }
        const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
        log.info("[hy4-warm] dry arch warm (sym_i8_gs16/DFly2.1): {d} pipelines in {d} ms\n", .{ api.engine.pipelinesMade().count - made0, ms });
        return;
    }
    try warmKernelsBody(self, kv);
    try warmJoinedBody(self, rows, kv);
    if (drafter_on) {
        try warmDrafterBody(self, drafter, kv);
        try warmJoinedGroupsBody(self, drafter, rows, kv);
    }
}

noinline fn warmJoinedBody(self: *Model, rows: usize, kv: kv_quant.KVQuantConfig) !void {
    const max_plain = @min(@as(usize, @intCast(fwd.joinedRowsMax())), @import("hy4_config.zig").max_concurrent_slots);
    const cap = @min(rows, max_plain);
    if (cap < 2) return;
    const dry = core.dryOn();
    const grouped_arms: []const bool = if (dry) &.{false} else &.{ false, true };
    const GemmScope = trellis.linear.GemmScope;
    const reqs = try self.gpa.alloc(Request, cap);
    defer self.gpa.free(reqs);
    var made: usize = 0;
    defer for (reqs[0..made]) |*r| r.deinit();
    for (0..cap) |i| {
        reqs[i] = try Request.init(self.gpa, 0);
        made = i + 1;
        reqs[i].kv = kv;
        try seedWarmReq(self, &reqs[i], false);
    }
    var segs: [@import("hy4_config.zig").max_concurrent_slots]hy4_joined.Seg = undefined;
    var w: usize = 2;
    while (w <= cap) : (w += 1) {
        for (0..w) |i| segs[i] = .{ .request = &reqs[i], .id = 0 };
        for ([_]bool{ false, true }) |nax| {
            if (nax and (w <= @as(usize, @intCast(trellis.project_rows.PROJECT_ROWS_MAX)) or !trellis.kernels.gemmNaxOn())) continue;
            const push = self.pushRowsLmHeadNax(if (nax) true else null);
            defer push.end();
            for (grouped_arms) |grouped| {
                self.warm_grouped = grouped;
                defer self.warm_grouped = false;
                const scope = try GemmScope.begin();
                defer scope.end();
                const bias_guard = WarmBiasGuard.begin(if (!dry) self.experts else null);
                defer bias_guard.end();
                if (!dry) if (self.experts) |e| e.beginForward();
                defer if (!dry) if (self.experts) |e| e.finishForward(w);
                const out = try hy4_joined.extendRows(self, segs[0..w]);
                if (out.ctx != null) {
                    defer api.free(out);
                    try api.eval(out);
                }
            }
        }
    }
    if (dry) {
        // Also cover cold `p0 == 0` joinedTail and deep sparse `p0 >= thr` (where `w.selected >= 2`
        // concatenates sparse picks/keep even on `--no-mtp` loads).
        const thr: usize = @as(usize, self.config.indexer.group_topk) * self.config.indexer.group;
        const depth_caps = [_]struct { n: usize, reach: usize }{
            .{ .n = 0, .reach = @max(@as(usize, self.config.window) + 1, 512) },
            .{ .n = thr + 1, .reach = thr + 64 },
        };
        for (depth_caps, 0..) |dc, di| {
            if (di == 1 and (self.config.sparseCount() == 0 or thr == 0)) continue;
            for (0..cap) |i| {
                const lent = self.lend(&reqs[i]);
                defer lent.end();
                try self.dryState(dc.n, dc.reach);
            }
            const widths = [_]usize{ 2, cap };
            for (widths, 0..) |dw, wi| {
                if (wi > 0 and dw == widths[0]) continue;
                for (0..dw) |i| segs[i] = .{ .request = &reqs[i], .id = 0 };
                const scope = try GemmScope.begin();
                defer scope.end();
                const out = try hy4_joined.extendRows(self, segs[0..dw]);
                if (out.ctx != null) {
                    defer api.free(out);
                    try api.eval(out);
                }
            }
        }
    }
}

noinline fn warmDrafterBody(self: *Model, drafter: ?*const hy4_dfly.Drafter, kv: kv_quant.KVQuantConfig) !void {
    var req_ = try Request.init(self.gpa, 0);
    defer req_.deinit();
    req_.kv = kv;
    const keep_was = self.keep_hidden;
    self.keep_hidden = drafter != null or keep_was;
    defer self.keep_hidden = keep_was;
    const lent = self.lend(&req_);
    defer lent.end();
    const ro: Model.Readout = if (self.hasLmHead()) .all else .none;
    {
        const bias_guard = WarmBiasGuard.begin(self.experts);
        defer bias_guard.end();
        if (self.experts) |e| e.beginForward();
        defer if (self.experts) |e| e.finishForward(1);
        const logits = try self.forwardReadout(&.{0}, ro);
        if (logits.ctx != null) api.free(logits);
    }
    // DFly2.1: rank0-local draft warmup (0 collectives), reusing the seeded request above.
    if (drafter) |d| if (self.config.dfly.draft > 0) {
        for (1..@as(usize, self.config.dfly.draft)) |d_w| {
            var d_w_out = try d.draftLimit(self, 0, d_w);
            d_w_out.deinit();
        }
        var d_full = try d.draft(self, 0);
        d_full.deinit();
    };
    var zeros: [@import("hy4_config.zig").burst_verify_rows_max]u32 = @splat(0);
    const verify_max: usize = @intCast(fwd.verify_rows_max);
    const start_w: usize = @min(@as(usize, self.config.dfly.draft) + 2, verify_max + 1);
    for (start_w..verify_max + 1) |w| {
        const bias_guard = WarmBiasGuard.begin(self.experts);
        defer bias_guard.end();
        if (self.experts) |e| e.beginForward();
        defer if (self.experts) |e| e.finishForward(w);
        const logits = try self.forwardReadout(zeros[0..w], ro);
        if (logits.ctx != null) api.free(logits);
    }
    if (self.verify_rows_cap > verify_max) {
        const cap: usize = @min(@as(usize, self.verify_rows_cap), zeros.len);
        const cliffs = [_]usize{ 16, 32, 64, cap };
        for (cliffs, 0..) |w, ci| {
            if (w <= verify_max or w > cap) continue;
            var dup = false;
            for (cliffs[0..ci]) |prev| if (prev == w) {
                dup = true;
                break;
            };
            if (dup) continue;
            const scope = try trellis.linear.GemmScope.begin();
            defer scope.end();
            const bias_guard = WarmBiasGuard.begin(self.experts);
            defer bias_guard.end();
            if (self.experts) |e| e.beginForward();
            defer if (self.experts) |e| e.finishForward(w);
            const logits = try self.forwardReadout(zeros[0..w], ro);
            if (logits.ctx != null) api.free(logits);
        }
    }
}

noinline fn warmDrafterDraftsBody(self: *Model, drafter: *const hy4_dfly.Drafter, kv: kv_quant.KVQuantConfig) !void {
    if (self.config.dfly.draft == 0) return;
    var req_ = try Request.init(self.gpa, 0);
    defer req_.deinit();
    req_.kv = kv;
    const keep_was = self.keep_hidden;
    self.keep_hidden = true;
    defer self.keep_hidden = keep_was;
    try seedWarmReq(self, &req_, true);
    const lent = self.lend(&req_);
    defer lent.end();
    for (1..@as(usize, self.config.dfly.draft)) |d_w| {
        var d_w_out = try drafter.draftLimit(self, 0, d_w);
        d_w_out.deinit();
    }
    var d_full = try drafter.draft(self, 0);
    d_full.deinit();
}

noinline fn warmDrafterVerifyBody(self: *Model, kv: kv_quant.KVQuantConfig) !void {
    const verify_max: usize = @intCast(fwd.verify_rows_max);
    const solo_max: usize = @min(@max(verify_max, @as(usize, self.verify_rows_cap)), @import("hy4_config.zig").burst_verify_rows_max);
    const start_w: usize = @min(@as(usize, self.config.dfly.draft) + 2, verify_max + 1);
    if (start_w > verify_max and solo_max <= verify_max) return;
    const dry = core.dryOn();
    var req_ = try Request.init(self.gpa, 0);
    defer req_.deinit();
    req_.kv = kv;
    const keep_was = self.keep_hidden;
    self.keep_hidden = true;
    defer self.keep_hidden = keep_was;
    try seedWarmReq(self, &req_, false);
    const lent = self.lend(&req_);
    defer lent.end();
    var zeros: [@import("hy4_config.zig").burst_verify_rows_max]u32 = @splat(0);
    for (start_w..verify_max + 1) |w| {
        const bias_guard = WarmBiasGuard.begin(if (!dry) self.experts else null);
        defer bias_guard.end();
        if (!dry) if (self.experts) |e| e.beginForward();
        defer if (!dry) if (self.experts) |e| e.finishForward(w);
        const logits = try self.forwardReadout(zeros[0..w], .all);
        api.free(logits);
    }
    if (solo_max > verify_max) {
        const cliffs = [_]usize{ 16, 32, 64, solo_max };
        for (cliffs, 0..) |w, ci| {
            if (w <= verify_max or w > solo_max) continue;
            var dup = false;
            for (cliffs[0..ci]) |prev| if (prev == w) {
                dup = true;
                break;
            };
            if (dup) continue;
            const scope = try trellis.linear.GemmScope.begin();
            defer scope.end();
            const bias_guard = WarmBiasGuard.begin(if (!dry) self.experts else null);
            defer bias_guard.end();
            if (!dry) if (self.experts) |e| e.beginForward();
            defer if (!dry) if (self.experts) |e| e.finishForward(w);
            const logits = try self.forwardReadout(zeros[0..w], .all);
            api.free(logits);
        }
    }
}

noinline fn warmJoinedGroupsDraftBody(self: *Model, drafter: *const hy4_dfly.Drafter, rows: usize, kv: kv_quant.KVQuantConfig) !void {
    const cap = @min(rows, @as(usize, @intCast(fwd.joinedRowsMax())));
    if (cap < 4) return;
    const Drafter = hy4_dfly.Drafter;
    const GemmScope = trellis.linear.GemmScope;
    const max_slots = @min(cap / 2, Drafter.max_batch_slots);
    if (max_slots < 2) return;
    const reqs = try self.gpa.alloc(Request, max_slots);
    defer self.gpa.free(reqs);
    var made: usize = 0;
    defer for (reqs[0..made]) |*r| r.deinit();
    const keep_was = self.keep_hidden;
    self.keep_hidden = true;
    defer self.keep_hidden = keep_was;
    for (0..max_slots) |i| {
        reqs[i] = try Request.init(self.gpa, 0);
        made = i + 1;
        reqs[i].kv = kv;
        try seedWarmReq(self, &reqs[i], true);
    }
    var req_ptrs: [Drafter.max_batch_slots]*Request = undefined;
    var t1s: [Drafter.max_batch_slots]u32 = @splat(0);
    var drafts: [Drafter.max_batch_slots]Drafter.Draft = undefined;
    for (2..max_slots + 1) |slots| {
        const max_n_use = hy4_plan.groupDraftWidth(@as(usize, self.config.dfly.draft), cap, slots);
        if (max_n_use == 0) continue;
        for (0..slots) |i| req_ptrs[i] = &reqs[i];
        for (1..max_n_use + 1) |n_use| {
            if (slots * drafter.queryWidth(n_use) > 64) continue;
            const scope = try GemmScope.begin();
            defer scope.end();
            try drafter.draftBatch(self, req_ptrs[0..slots], t1s[0..slots], n_use, drafts[0..slots]);
            for (drafts[0..slots]) |*d| d.deinit();
        }
    }
}

noinline fn warmExtendGroups(self: *Model, groups: []const hy4_joined.Group, total_rows: usize, dry: bool) !void {
    const grouped_arms: []const bool = if (dry) &.{false} else &.{ false, true };
    const GemmScope = trellis.linear.GemmScope;
    for (grouped_arms) |grouped| {
        self.warm_grouped = grouped;
        defer self.warm_grouped = false;
        const scope = try GemmScope.begin();
        defer scope.end();
        const bias_guard = WarmBiasGuard.begin(if (!dry) self.experts else null);
        defer bias_guard.end();
        if (!dry) if (self.experts) |e| e.beginForward();
        defer if (!dry) if (self.experts) |e| e.finishForward(total_rows);
        const out = try hy4_joined.extendGroups(self, groups);
        if (out.ctx != null) {
            defer api.free(out);
            try api.eval(out);
        }
    }
}

noinline fn warmJoinedGroupsExtendWithDrafter(self: *Model, drafter: ?*const hy4_dfly.Drafter, rows: usize, kv: kv_quant.KVQuantConfig) !void {
    const cap = @min(rows, @as(usize, @intCast(fwd.joinedRowsMax())));
    if (cap < 4) return;
    const dry = core.dryOn();
    const Drafter = hy4_dfly.Drafter;
    const GemmScope = trellis.linear.GemmScope;
    const max_g: usize = @intCast(trellis.project_rows.NAX_ROWS_MAX);
    const max_slots = @min(cap / 2, Drafter.max_batch_slots);
    if (max_slots < 2) return;
    const reqs = try self.gpa.alloc(Request, max_slots);
    defer self.gpa.free(reqs);
    var made: usize = 0;
    defer for (reqs[0..made]) |*r| r.deinit();
    const keep_was = self.keep_hidden;
    self.keep_hidden = drafter != null or keep_was or dry;
    defer self.keep_hidden = keep_was;
    for (0..max_slots) |i| {
        reqs[i] = try Request.init(self.gpa, 0);
        made = i + 1;
        reqs[i].kv = kv;
        try seedWarmReq(self, &reqs[i], false);
    }
    // Rank-0-local DFly2.1 batch draft warmup (0 collectives), reusing the seeded requests above.
    if (drafter) |d| {
        var req_ptrs: [Drafter.max_batch_slots]*Request = undefined;
        var t1s: [Drafter.max_batch_slots]u32 = @splat(0);
        var drafts: [Drafter.max_batch_slots]Drafter.Draft = undefined;
        for (2..max_slots + 1) |slots| {
            const max_n_use = hy4_plan.groupDraftWidth(@as(usize, self.config.dfly.draft), cap, slots);
            if (max_n_use == 0) continue;
            for (0..slots) |i| req_ptrs[i] = &reqs[i];
            for (1..max_n_use + 1) |n_use| {
                if (slots * d.queryWidth(n_use) > 64) continue;
                const scope = try GemmScope.begin();
                defer scope.end();
                try d.draftBatch(self, req_ptrs[0..slots], t1s[0..slots], n_use, drafts[0..slots]);
                for (drafts[0..slots]) |*dr| dr.deinit();
            }
        }
    }
    var zeros: [fwd.verify_rows_max]u32 = @splat(0);
    var groups: [Drafter.max_batch_slots]hy4_joined.Group = undefined;
    var seen_w: u32 = 0;
    var warmed_w: u32 = 0;
    for (2..max_slots + 1) |slots| {
        var templates: [hy4_plan.max_group_templates][max_g]u16 = undefined;
        const n_tpl = hy4_plan.groupWidthTemplates(@as(usize, self.config.dfly.draft), cap, slots, &templates);
        for (templates[0..n_tpl]) |tpl| for (tpl[0..slots]) |tw| if (tw >= 2 and tw <= fwd.verify_rows_max) {
            seen_w |= @as(u32, 1) << @intCast(tw);
        };
        const w = fwd.groupRows(@as(usize, self.config.dfly.draft), cap, slots);
        if (w < 2 or slots * w > cap) continue;
        warmed_w |= @as(u32, 1) << @intCast(w);
        for (0..slots) |i| groups[i] = .{ .request = &reqs[i], .ids = zeros[0..w] };
        try warmExtendGroups(self, groups[0..slots], slots * w, dry);
    }
    for (2..@as(usize, @intCast(fwd.verify_rows_max)) + 1) |w| {
        const bit = @as(u32, 1) << @intCast(w);
        if ((seen_w & bit) == 0 or (warmed_w & bit) != 0 or w + 1 > cap) continue;
        groups[0] = .{ .request = &reqs[0], .ids = zeros[0..w] };
        groups[1] = .{ .request = &reqs[1], .ids = zeros[0..1] };
        try warmExtendGroups(self, groups[0..2], w + 1, dry);
    }
    const row_lo: usize = @import("hy4_config.zig").max_concurrent_slots;
    const v_max = @min(@as(usize, self.config.dfly.draft) + 1, @as(usize, @intCast(fwd.verify_rows_max)));
    if (cap > row_lo and v_max >= 2) {
        for (row_lo + 1..cap + 1) |total_rows| {
            const k: usize = @max(2, (total_rows + v_max - 1) / v_max);
            if (k > max_slots) continue;
            var rem = total_rows;
            for (0..k) |i| {
                const slots_left = k - i;
                const wi = @min(v_max, (rem + slots_left - 1) / slots_left);
                groups[i] = .{ .request = &reqs[i], .ids = zeros[0..wi] };
                rem -= wi;
            }
            for ([_]bool{ false, true }) |nax| {
                if (nax and !trellis.kernels.gemmNaxOn()) continue;
                const push = self.pushRowsLmHeadNax(if (nax) true else null);
                defer push.end();
                try warmExtendGroups(self, groups[0..k], total_rows, dry);
            }
        }
    }
}

noinline fn warmJoinedGroupsExtendBody(self: *Model, rows: usize, kv: kv_quant.KVQuantConfig) !void {
    try warmJoinedGroupsExtendWithDrafter(self, null, rows, kv);
}

fn warmJoinedGroupsBody(self: *Model, drafter: ?*const hy4_dfly.Drafter, rows: usize, kv: kv_quant.KVQuantConfig) !void {
    try warmJoinedGroupsExtendWithDrafter(self, drafter, rows, kv);
}

noinline fn warmKernelsBody(self: *Model, kv: kv_quant.KVQuantConfig) !void {
    if (self.embed_gpu) |g| {
        var ids: [stq_embed.group_blocks]u32 = undefined;
        for (&ids, 0..) |*id, b| id.* = @intCast(b * 128);
        var n: usize = 1;
        while (n <= ids.len) : (n *= 2) {
            const e = try g.rows(self.gpa, self.s, ids[0..n]);
            defer api.free(e);
            try api.eval(e);
        }
        var many: [ids.len + 1]u32 = undefined;
        for (&many, 0..) |*id, b| id.* = @intCast((b * 7 % many.len) * 128);
        const e = try g.rows(self.gpa, self.s, &many);
        defer api.free(e);
        try api.eval(e);
        const id0 = try api.newData(&[_]u32{0}, &.{1}, .uint32);
        defer api.free(id0);
        const r0 = try g.rowFromId(self.s, id0);
        defer api.free(r0);
        try api.eval(r0);
    }
    if (api.streamIsGpu(self.s) and self.config.indexer.heads == 16 and @rem(self.config.indexer.head_dim, 16) == 0) {
        const ih: c_int = @intCast(self.config.indexer.heads);
        const ihd: c_int = @intCast(self.config.indexer.head_dim);
        const l_warm: c_int = hy4_index.rows_max + 1;
        const nb_warm: c_int = 64;
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const q = try o.zeros(&.{ l_warm, ih, ihd }, .float32);
        const k = try o.zeros(&.{ nb_warm, ihd }, .float32);
        const w = try o.zeros(&.{ l_warm, ih }, .float32);
        if (hy4_index.wideScoresNaxApply(self.s, q, k, w)) {
            const sc = try o.own(try hy4_index.wideScoresNax(self.s, q, k, w, 1.0, 0, @intCast(self.config.indexer.group)));
            try api.eval(sc);
        }
    }
    if (self.config.vision != null and !self.isFollower()) {
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const rows = try o.own(try api.zeros(&.{ 1, @intCast(self.config.dim) }, .float32));
        const streams = try self.embedStreamsWith(&.{self.config.image_id}, .{ .rows = rows });
        defer api.free(streams);
        try api.eval(streams);
    }
    try warmSpanTails(self, kv);
    // Warm multi-way concat kernels across dtypes used by packed prefill (`y` f32/bf16) and joined
    // sparse picks (`u32`/`bool`) so `ops.warmConcat` populates k=2,3,4,8,16 (+ packed w8) before seal.
    for ([_]api.Dtype{ .float32, .bfloat16, .uint32, .bool_ }) |dt| {
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const a = try o.zeros(&.{ 1, 4 }, dt);
        const b = try o.zeros(&.{ 1, 4 }, dt);
        const joined_ab = try o.concat(&.{ a, b }, 0);
        try api.eval(joined_ab);
    }
    try warmKvRollbackOps(self, kv);
    // Warm standalone `fwd.norm` for BF16/F32 attention outputs against `attn.post_norm` (used when
    // packed prefill mixes `t > span` unnormed segments with `t <= span` already-normed segments).
    if (api.streamIsGpu(self.s) and self.config.layers > 0) {
        const dim: c_int = @intCast(self.config.dim);
        var seen_norm: [8]struct { dt: api.Dtype, eps: u32 } = undefined;
        var seen_norm_n: usize = 0;
        for (self.layers[0..self.config.layers]) |*layer| {
            const wdt = api.dtype(layer.attn.post_norm);
            const eps_bits: u32 = @bitCast(layer.geometry.eps);
            var dup = false;
            for (seen_norm[0..seen_norm_n]) |sn| if (sn.dt == wdt and sn.eps == eps_bits) {
                dup = true;
                break;
            };
            if (dup) continue;
            if (seen_norm_n < seen_norm.len) {
                seen_norm[seen_norm_n] = .{ .dt = wdt, .eps = eps_bits };
                seen_norm_n += 1;
            }
            for ([_]api.Dtype{ .bfloat16, .float32 }) |xdt| {
                var o: Ops = .{ .s = self.s };
                defer o.deinit();
                const x = try o.zeros(&.{ 1, dim }, xdt);
                const yn = try fwd.norm(&o, x, layer.attn.post_norm, layer.geometry.eps);
                try api.eval(yn);
            }
        }
    }
    var size: c_int = 16;
    while (size <= 16384) : (size *= 2) {
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const range = try o.own(try api.arange(0, @floatFromInt(size), 1, .float32));
        const row = try o.reshape(range, &.{ 1, size });
        const order = try o.own(try api.argpartitionAxis(try o.unary(.negative, row), @min(size - 1, 15), -1));
        try api.eval(order);
        const ids = try o.own(try api.astype(range, .uint32));
        const by = try o.own(try api.argsortAxis(ids, 0));
        try api.eval(by);
    }
}

noinline fn warmSpanTails(self: *Model, kv: kv_quant.KVQuantConfig) !void {
    const exact = api.engine.exactF32();
    defer exact.end();
    const TailKey = struct { in_dim: c_int, out_dim: c_int, packed_n: c_int, dtype: api.Dtype };
    var seen_tails: [64]TailKey = undefined;
    var seen_tail_n: usize = 0;
    var warmed_kv_a = false;
    for (self.layers[0..self.config.layers]) |*layer| {
        for ([_]struct { fwd.Lin, api.Dtype }{ .{ layer.attn.gate, .float32 }, .{ layer.attn.o, .bfloat16 } }) |pair| {
            if (pair[0].stq) |bank| {
                const sh = api.getShape(bank.w);
                const key: TailKey = .{ .in_dim = bank.inDim(), .out_dim = bank.outDim(), .packed_n = if (sh.len > 0) sh[sh.len - 1] else 0, .dtype = pair[1] };
                var dup = false;
                for (seen_tails[0..seen_tail_n]) |s| if (std.meta.eql(s, key)) {
                    dup = true;
                    break;
                };
                if (dup) continue;
                if (seen_tail_n < seen_tails.len) {
                    seen_tails[seen_tail_n] = key;
                    seen_tail_n += 1;
                }
                var rows: c_int = 1;
                while (!trellis.trunk.gemmRows(@intCast(rows), true)) : (rows += 1) {
                    const gscope = if (rows > trellis.project_rows.ROWS_NAX_BF16_MAX) try trellis.linear.GemmScope.begin() else null;
                    defer if (gscope) |sc| sc.end();
                    var o: Ops = .{ .s = self.s };
                    defer o.deinit();
                    const x = try o.own(try api.zeros(&.{ rows, bank.inDim() }, pair[1]));
                    try api.eval(try fwd.linearStored(&o, x, pair[0]));
                }
            } else if (api.dtype(pair[0].w) == .bfloat16) {
                const ws = api.getShape(pair[0].w);
                const key: TailKey = .{ .in_dim = ws[1], .out_dim = ws[0], .packed_n = 0, .dtype = pair[1] };
                var dup = false;
                for (seen_tails[0..seen_tail_n]) |s| if (std.meta.eql(s, key)) {
                    dup = true;
                    break;
                };
                if (dup) continue;
                if (seen_tail_n < seen_tails.len) {
                    seen_tails[seen_tail_n] = key;
                    seen_tail_n += 1;
                }
                const in_dim = ws[1];
                var rows: c_int = 1;
                while (rows <= fwd.verify_rows_max) : (rows += 1) {
                    var o: Ops = .{ .s = self.s };
                    defer o.deinit();
                    const x = try o.own(try api.zeros(&.{ rows, in_dim }, pair[1]));
                    if (!hy4_row.appliesStored(self.s, x, pair[0].w)) break;
                    try api.eval(try fwd.linearStored(&o, x, pair[0]));
                }
            }
        }
        if (!warmed_kv_a and layer.attn.kv_a.stq == null and api.dtype(layer.attn.kv_a.w) == .bfloat16) {
            warmed_kv_a = true;
            const in_dim = api.getShape(layer.attn.kv_a.w)[1];
            var rows: c_int = 1;
            while (rows <= fwd.verify_rows_max) : (rows += 1) {
                var o: Ops = .{ .s = self.s };
                defer o.deinit();
                const x = try o.own(try api.zeros(&.{ rows, in_dim }, .float32));
                if (!hy4_row.appliesStored(self.s, x, layer.attn.kv_a.w)) break;
                try api.eval(try fwd.linearStored(&o, x, layer.attn.kv_a));
            }
        }
    }
    if (fwd.horizFrontOn()) {
        // Warm horizontal decode fronts ahead of `seal(true)` so `late_pipelines == 0`:
        // - `sushi_hy4_row_horiz_wide` (`RB ∈ {1, 4}`, `R = 1..4`) is only reached past `thr = 2048`
        //   (`need_recall`), which `seedWarmReq` (`reach = 513`) never crosses.
        // - `sushi_hy4_gemv_horiz` (`RB ∈ {1, 4, 8}`, `R = 1..8`) is deduplicated by `(K, xdt, odt)`
        //   because `(N_A, N_B)` live in 32 B `HorizontalGridParams`, not function constants.
        var warmed_wide_horiz = false;
        const GemvHorizWarmKey = struct { k: c_int, xdt: api.Dtype, odt: api.Dtype };
        var seen_gemv_horiz: [16]GemvHorizWarmKey = undefined;
        var seen_gemv_horiz_n: usize = 0;
        for (self.layers[0..self.config.layers]) |*layer| {
            if (!warmed_wide_horiz) if (layer.indexer) |iw| {
                warmed_wide_horiz = true;
                const in_dim = api.getShape(iw.token_key)[1];
                var rows: c_int = 1;
                while (rows <= hy4_row.wide_horiz_max_rows) : (rows += 1) {
                    var o: Ops = .{ .s = self.s };
                    defer o.deinit();
                    const x = try o.own(try api.zeros(&.{ rows, in_dim }, .float32));
                    if (!hy4_row.appliesWideHoriz(self.s, x, iw.token_key, iw.head_weight)) break;
                    const pair = try hy4_row.rowF32WideHoriz(self.s, x, iw.token_key, iw.head_weight);
                    const a = o.own(pair.a) catch |e| {
                        api.free(pair.b);
                        return e;
                    };
                    const b = try o.own(pair.b);
                    try api.evalAll(&.{ a, b });
                }
            };
            const bf_pairs = [_]?struct { a: fwd.Lin, b: fwd.Lin }{
                .{ .a = layer.attn.q_a, .b = layer.attn.kv_a },
                switch (layer.ffn) {
                    .dense => |d| .{ .a = d.sw.gate, .b = d.sw.up },
                    .moe => |m| .{ .a = m.shared.gate, .b = m.shared.up },
                },
            };
            for (bf_pairs) |maybe_p| {
                const pair_w = maybe_p orelse continue;
                if (pair_w.a.stq != null or pair_w.b.stq != null) continue;
                if (api.dtype(pair_w.a.w) != .bfloat16 or api.dtype(pair_w.b.w) != .bfloat16) continue;
                const in_dim = api.getShape(pair_w.a.w)[1];
                for ([_]struct { xdt: api.Dtype, odt: api.Dtype }{
                    .{ .xdt = .float32, .odt = .float32 },
                    .{ .xdt = .float32, .odt = .bfloat16 },
                    .{ .xdt = .bfloat16, .odt = .float32 },
                    .{ .xdt = .bfloat16, .odt = .bfloat16 },
                }) |dts| {
                    const wk: GemvHorizWarmKey = .{ .k = in_dim, .xdt = dts.xdt, .odt = dts.odt };
                    var dup = false;
                    for (seen_gemv_horiz[0..seen_gemv_horiz_n]) |s| if (std.meta.eql(s, wk)) {
                        dup = true;
                        break;
                    };
                    if (dup) continue;
                    var warmed_any = false;
                    var rows: c_int = 1;
                    while (rows <= hy4_row.gemv_horiz_max_rows) : (rows += 1) {
                        var o: Ops = .{ .s = self.s };
                        defer o.deinit();
                        const x = try o.own(try api.zeros(&.{ rows, in_dim }, dts.xdt));
                        if (!hy4_row.appliesThruHoriz(self.s, x, pair_w.a.w, pair_w.b.w)) break;
                        const pair = try hy4_row.rowsThruHoriz(self.s, x, pair_w.a.w, pair_w.b.w, dts.odt);
                        const a = o.own(pair.a) catch |e| {
                            api.free(pair.b);
                            return e;
                        };
                        const b = try o.own(pair.b);
                        try api.evalAll(&.{ a, b });
                        warmed_any = true;
                    }
                    if (warmed_any and seen_gemv_horiz_n < seen_gemv_horiz.len) {
                        seen_gemv_horiz[seen_gemv_horiz_n] = wk;
                        seen_gemv_horiz_n += 1;
                    }
                }
            }
        }
    }
    if (api.isStream(self.s)) {
        if (kv.scheme != .off and kv.bits == 8 and kv.group_size >= 4 and kv.group_size % 4 == 0 and self.config.kv_lora % kv.group_size == 0) {
            var o_lat: Ops = .{ .s = self.s };
            defer o_lat.deinit();
            const codes = try o_lat.zeros(&.{ 1, @intCast(self.config.kv_lora) }, .uint8);
            const scales = try o_lat.zeros(&.{ 1, @intCast(self.config.kv_lora / kv.group_size) }, .float16);
            try api.eval(try o_lat.own(try hy4_latent.range(self.s, codes, scales, kv.group_size)));
        }
        const GatedKey = struct { h: c_int, nope: c_int, v: c_int, latent: c_int, o_in_dt: api.Dtype, gate_dt: api.Dtype, suh_dt: ?api.Dtype, sink_dt: api.Dtype };
        const RingKey = struct { h: c_int, latent: c_int, rope: c_int, n: c_int, sparse: bool };
        var seen_gated: [16]GatedKey = undefined;
        var seen_gated_n: usize = 0;
        var seen_ring: [16]RingKey = undefined;
        var seen_ring_n: usize = 0;
        var warmed_v: [2]bool = .{ false, false };
        var warmed_sm_hf: [2]bool = .{ false, false };
        for (self.layers[0..self.config.layers]) |*layer| {
            const kind: usize = @intFromBool(layer.indexer != null);
            if (!warmed_v[kind]) {
                warmed_v[kind] = true;
                const ag: hy4_absorb.Geometry = .{ .heads = layer.geometry.heads, .nope = layer.geometry.nope, .v = layer.geometry.v, .latent = layer.geometry.latent };
                var rows: c_int = 1;
                while (rows <= fwd.verify_rows_max) : (rows += 1) {
                    if (!hy4_absorb.applies(self.s, layer.attn.kv_b, ag, rows)) break;
                    var o: Ops = .{ .s = self.s };
                    defer o.deinit();
                    const q = try o.own(try api.zeros(&.{ ag.heads, rows, ag.nope }, .float32));
                    const q_out = try o.own(try hy4_absorb.queryLatent(self.s, q, layer.attn.kv_b, ag));
                    try api.eval(q_out);
                    const u = try o.own(try api.zeros(&.{ ag.heads, rows, ag.latent }, .float32));
                    const out = try o.own(try hy4_absorb.valueOut(self.s, u, layer.attn.kv_b, ag));
                    try api.eval(out);
                }
            }
            const sink_dt = api.dtype(layer.attn.sinks);
            if ((sink_dt == .float32 or sink_dt == .bfloat16) and std.mem.eql(c_int, api.getShape(layer.attn.sinks), &.{layer.geometry.heads})) {
                const sink_dt_k: usize = @intFromBool(sink_dt == .bfloat16);
                if (!warmed_sm_hf[sink_dt_k]) {
                    warmed_sm_hf[sink_dt_k] = true;
                    var os: Ops = .{ .s = self.s };
                    defer os.deinit();
                    const sc = try os.zeros(&.{ layer.geometry.heads, 1, 32 }, .float32);
                    const p = try os.own(try hy4_chain.sinkSoftmaxCausalSingle(self.s, sc, layer.attn.sinks, 1.0, 31, 0, true));
                    try api.eval(p);
                }
            }
            const h = layer.geometry.heads;
            const v = layer.geometry.v;
            const o_in_dt = fwd.linearInputDtype(layer.attn.o);
            const gate_dt: api.Dtype = if (layer.attn.gate.stq == null and api.dtype(layer.attn.gate.w) == .float32) .float32 else .bfloat16;
            const suh_dt: ?api.Dtype = if (layer.attn.o.stq) |bank| api.dtype(bank.suh) else null;
            const gkey: GatedKey = .{ .h = h, .nope = layer.geometry.nope, .v = v, .latent = layer.geometry.latent, .o_in_dt = o_in_dt, .gate_dt = gate_dt, .suh_dt = suh_dt, .sink_dt = sink_dt };
            var gdup = false;
            for (seen_gated[0..seen_gated_n]) |sg| if (std.meta.eql(sg, gkey)) {
                gdup = true;
                break;
            };
            if (!gdup) {
                if (seen_gated_n < seen_gated.len) {
                    seen_gated[seen_gated_n] = gkey;
                    seen_gated_n += 1;
                }
                const ag: hy4_absorb.Geometry = .{ .heads = h, .nope = layer.geometry.nope, .v = v, .latent = layer.geometry.latent };
                {
                    var o: Ops = .{ .s = self.s };
                    defer o.deinit();
                    const u = try o.zeros(&.{ h, 1, v }, .float32);
                    const g = try o.zeros(&.{ 1, h * v }, gate_dt);
                    const dst = try o.slot();
                    try api.check(api.engine.freshArray(dst, &.{ 1, h * v }, o_in_dt));
                    if (hy4_chain.gatedIntoApplies(self.s, u, g, dst.*)) {
                        try hy4_chain.gatedInto(self.s, u, g, dst.*, 0);
                        try api.eval(dst.*);
                    }
                    if (layer.attn.o.stq) |bank| if (@rem(h * v, 128) == 0) {
                        const dst_p = try o.slot();
                        try api.check(api.engine.freshArray(dst_p, &.{ 1, h * v }, .float16));
                        if (hy4_chain.gatedPreparedIntoApplies(self.s, u, g, bank.suh, dst_p.*)) {
                            try hy4_chain.gatedPreparedInto(self.s, u, g, bank.suh, dst_p.*, 0);
                            try api.eval(dst_p.*);
                        }
                    };
                }
                {
                    const wrows: c_int = hy4_absorb.max_rows + 1;
                    var ow: Ops = .{ .s = self.s };
                    defer ow.deinit();
                    const uw = try ow.zeros(&.{ h, wrows, ag.latent }, .float32);
                    const gw = try ow.zeros(&.{ wrows, h * v }, gate_dt);
                    const dstw = try ow.slot();
                    try api.check(api.engine.freshArray(dstw, &.{ wrows, h * v }, o_in_dt));
                    if (hy4_absorb.wideSgGatedApplies(self.s, uw, layer.attn.kv_b, ag, gw, dstw.*)) {
                        try hy4_absorb.valueOutWideSgGatedInto(self.s, uw, layer.attn.kv_b, ag, gw, dstw.*, 0);
                        try api.eval(dstw.*);
                    }
                    if (hy4_absorb.wideSgGatedApplies(self.s, uw, layer.attn.kv_b, ag, gw, null)) {
                        const out = try ow.own(try hy4_absorb.valueOutWideSgGated(self.s, uw, layer.attn.kv_b, ag, gw));
                        try api.eval(out);
                    }
                    if (layer.attn.o.stq) |bank| if (@rem(h * v, 128) == 0) {
                        const dst_pw = try ow.slot();
                        try api.check(api.engine.freshArray(dst_pw, &.{ wrows, h * v }, .float16));
                        if (hy4_absorb.wideSgPreparedIntoApplies(self.s, uw, layer.attn.kv_b, ag, gw, bank.suh, dst_pw.*)) {
                            try hy4_absorb.valueOutWideSgPreparedInto(self.s, uw, layer.attn.kv_b, ag, gw, bank.suh, dst_pw.*, 0);
                            try api.eval(dst_pw.*);
                        }
                    };
                }
                try fwd.warmRangeBf16(self.s, layer.attn.kv_b, layer.attn.sinks, layer.geometry, gate_dt, o_in_dt, if (layer.attn.o.stq) |bank| bank.suh else null);
            }
            const is_sparse = layer.indexer != null;
            const r_n: c_int = if (is_sparse) blk: {
                const ig = self.indexerGeometry();
                break :blk ig.group_topk * ig.ratio;
            } else @intCast(self.config.window);
            if (r_n > 0) {
                const rkey: RingKey = .{ .h = h, .latent = layer.geometry.latent, .rope = layer.geometry.rope, .n = r_n, .sparse = is_sparse };
                var rdup = false;
                for (seen_ring[0..seen_ring_n]) |sr| if (std.meta.eql(sr, rkey)) {
                    rdup = true;
                    break;
                };
                if (!rdup) {
                    if (seen_ring_n < seen_ring.len) {
                        seen_ring[seen_ring_n] = rkey;
                        seen_ring_n += 1;
                    }
                    if (!is_sparse) {
                        var o: Ops = .{ .s = self.s };
                        defer o.deinit();
                        const t_tail: c_int = 2;
                        const ql = try o.zeros(&.{ h, t_tail, layer.geometry.latent }, .float32);
                        const qp = try o.zeros(&.{ h, t_tail, layer.geometry.rope }, .float32);
                        const c_win = try o.zeros(&.{ r_n + t_tail - 1, layer.geometry.latent }, .float32);
                        const pe_win = try o.zeros(&.{ r_n + t_tail - 1, layer.geometry.rope }, .bfloat16);
                        const u = try fwd.causalLatent(&o, ql, qp, c_win, pe_win, layer.attn, layer.geometry, .{ .causal = .{ .p0 = r_n - 1, .window = r_n, .ring_p0 = r_n } });
                        try api.eval(u);
                    } else if (hy4_chain.steelScoresGroupsFits(h, r_n, layer.geometry.latent, layer.geometry.rope) and hy4_chain.steelValuesGroupsFits(h, r_n, layer.geometry.latent)) {
                        var o: Ops = .{ .s = self.s };
                        defer o.deinit();
                        const t_tail: c_int = 2;
                        const ql = try o.zeros(&.{ h, t_tail, layer.geometry.latent }, .float32);
                        const qp = try o.zeros(&.{ h, t_tail, layer.geometry.rope }, .float32);
                        const c_g = try o.zeros(&.{ t_tail * r_n, layer.geometry.latent }, .float32);
                        const pe_g = try o.zeros(&.{ t_tail * r_n, layer.geometry.rope }, .bfloat16);
                        const keep = try o.zeros(&.{ t_tail, r_n }, .bool_);
                        const u = try fwd.rowsLatent(&o, ql, qp, c_g, pe_g, keep, layer.attn, layer.geometry);
                        try api.eval(u);
                    }
                    // Under BF16 KV (`--kv-quant off`), `soloCacheFits` is false so 1-row decode below the
                    // window/selection threshold dispatches `sushi_hy4_steel_{scores,values}` across `NPART`
                    // buckets. Warm every reachable `(NPART, PK)` bucket once so req=1 compiles zero PSOs.
                    if (kv.scheme == .off) {
                        for ([_]c_int{ 32, 64, 128, 256, 512, 1024, 2048 }) |sn| {
                            if (sn > r_n) continue;
                            var os: Ops = .{ .s = self.s };
                            defer os.deinit();
                            const ql1 = try os.zeros(&.{ h, 1, layer.geometry.latent }, .float32);
                            const qp1 = try os.zeros(&.{ h, 1, layer.geometry.rope }, .float32);
                            const c1 = try os.zeros(&.{ sn, layer.geometry.latent }, .float32);
                            const pe1 = try os.zeros(&.{ sn, layer.geometry.rope }, .bfloat16);
                            const u_out = try fwd.causalLatent(&os, ql1, qp1, c1, pe1, layer.attn, layer.geometry, .{ .causal = .{ .p0 = sn - 1, .window = if (is_sparse) 0 else r_n } });
                            try api.eval(u_out);
                        }
                        if (is_sparse) {
                            var os: Ops = .{ .s = self.s };
                            defer os.deinit();
                            const ql1 = try os.zeros(&.{ h, 1, layer.geometry.latent }, .float32);
                            const qp1 = try os.zeros(&.{ h, 1, layer.geometry.rope }, .float32);
                            const c1 = try os.zeros(&.{ r_n, layer.geometry.latent }, .float32);
                            const pe1 = try os.zeros(&.{ r_n, layer.geometry.rope }, .bfloat16);
                            const keep1 = try os.zeros(&.{ 1, r_n }, .bool_);
                            const u_out = try fwd.rowsLatent(&os, ql1, qp1, c1, pe1, keep1, layer.attn, layer.geometry);
                            try api.eval(u_out);
                        }
                    }
                }
            }
        }
    }
    if (self.lm_head_stq) |bank| {
        const head_max = @max(fwd.verify_rows_max, @max(self.logits_rows, fwd.joinedRowsMax()));
        var rows: c_int = 2;
        while (rows <= head_max) : (rows += 1) {
            for ([_]bool{ false, true }) |nax| {
                if (nax and (rows <= trellis.project_rows.PROJECT_ROWS_MAX or !trellis.kernels.gemmNaxOn())) continue;
                const gscope = if (rows > trellis.project_rows.ROWS_NAX_BF16_MAX) try trellis.linear.GemmScope.begin() else null;
                defer if (gscope) |sc| sc.end();
                var o: Ops = .{ .s = self.s };
                defer o.deinit();
                const x = try o.own(try api.zeros(&.{ rows, bank.inDim() }, .float32));
                try api.eval(try hy4_stq.applyWith(&o, x, bank, nax));
            }
        }
    }
}

/// Warms every op used by `hy4_kv` rollback, mark, point-capture, and handover helpers (`keepHandover`,
/// `keepSparse`, `restoreRing`/`copySpan`, `copySmallSpan`, `rollbackFrom`, `captureFixed`, `setPicks`)
/// that execute outside a forward so `seal(true)` leaves `late_pipelines == 0` on cold manifests.
pub noinline fn warmKvRollbackOps(self: *Model, kv: kv_quant.KVQuantConfig) !void {
    if (!api.isStream(self.s)) return;
    // 1. `keepHandover` sparse picks clamp (`u32 -> f32 -> min(vec, scalar) -> u32`) and `setPicks`
    //    fixed-ring writes (`u32` and `bool_`).
    {
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const width: c_int = 4;
        const picks_r = try o.zeros(&.{ 2, width }, .uint32);
        const picks_k = try o.zeros(&.{ 2, width }, .bool_);
        const last = try o.scalar(0.0, .float32);
        const r = try o.contiguous(try o.cast(try o.binary(.min, try o.cast(try o.reshape(try o.slice(picks_r, 0, 1, 2), &.{width}), .float32), last), .uint32));
        const k = try o.contiguous(try o.slice(picks_k, 0, 1, 2));
        var pf0: ?api.Arr = null;
        defer fixed_ring.freeOne(&pf0);
        var pf1: ?api.Arr = null;
        defer fixed_ring.freeOne(&pf1);
        try fixed_ring.writeFixed(&pf0, r, &.{width}, self.s);
        try fixed_ring.writeFixed(&pf1, k, &.{ 1, width }, self.s);
        try api.evalAll(&.{ pf0.?, pf1.? });
    }
    // 2. `keepHandover` 1-row hidden-head collapse (`fwd.head` -> `hidden_fixed`) when head_mix weights are loaded.
    if (self.head_mix.fn_.ctx != null and self.head_mix.base.ctx != null and self.head_mix.scale.ctx != null and
        self.config.hc_mult > 0 and self.config.dim > 0)
    {
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const streams = try o.zeros(&.{ 1, @intCast(self.config.hc_mult), @intCast(self.config.dim) }, .float32);
        const h = try o.contiguous(try fwd.head(&o, streams, self.head_mix, @intCast(self.config.hc_mult), self.config.hc_eps, self.config.eps));
        var hf: ?api.Arr = null;
        defer fixed_ring.freeOne(&hf);
        try fixed_ring.writeFixed(&hf, h, api.getShape(h), self.s);
        try api.eval(hf.?);
    }
    // 3. `keepSparse` open-group reconstruction (`concat` on `f32`), `copyOwned` (`captureFixed` /
    //    `captureLayerSmall`), and `fixed_ring.writeFixed` (`rollbackFrom`, `openFrom`, `openBlockFrom`,
    //    `copySpan` fallback, `fillRestoredArrays`, `writeFixedRowsAt`) across every KV/picks dtype.
    {
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const a = try o.zeros(&.{ 1, 4 }, .float32);
        const b = try o.zeros(&.{ 1, 4 }, .float32);
        try api.eval(try o.concat(&.{ a, b }, 0));
    }
    for ([_]api.Dtype{ .float32, .bfloat16, .float16, .uint8, .uint32, .bool_ }) |dt| {
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const src = try o.zeros(&.{ 1, 4 }, dt);
        const owned = try o.own(try api.copyOwned(src));
        var dst: ?api.Arr = null;
        defer fixed_ring.freeOne(&dst);
        try fixed_ring.writeFixed(&dst, owned, &.{ 1, 4 }, self.s);
        try api.eval(dst.?);
    }
    // 4. `copySpan` fused `sym_i8_gs16` sliding-ring copy (`sushi_hy4_latent_copy_ring`) used by
    //    `mark`, `markSpan`, `point`, `restoreRing`, `keepRows`, and `rollbackFrom`.
    if (kv.scheme != .off and kv.bits == 8 and kv.group_size == hy4_latent.group_size and
        self.config.kv_lora > 0 and self.config.kv_lora % kv.group_size == 0 and self.config.rope_dim > 0)
    {
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const lat: c_int = @intCast(self.config.kv_lora);
        const groups: c_int = @intCast(self.config.kv_lora / kv.group_size);
        const rope: c_int = @intCast(self.config.rope_dim);
        const src: [3]api.Arr = .{
            try o.zeros(&.{ 1, lat }, .uint8),
            try o.zeros(&.{ 1, groups }, .float16),
            try o.zeros(&.{ 1, rope }, .bfloat16),
        };
        const dst: [3]api.Arr = .{
            try o.zeros(&.{ 1, lat }, .uint8),
            try o.zeros(&.{ 1, groups }, .float16),
            try o.zeros(&.{ 1, rope }, .bfloat16),
        };
        if (hy4_latent.copyRingApplies(self.s, src[0], src[1], src[2], 1)) {
            try hy4_latent.copyRing(self.s, src, dst, 1, 0, 0, 1, 1);
            try api.evalAll(&dst);
        }
    }
}

test "hy4_warm: dry warmKvRollbackOps compiles 0 late PSOs across sealed markSpan, captureFixed, keepRows/keepHandover, and rollbackFrom" {
    const testing = std.testing;
    const hy4_config = @import("hy4_config.zig");
    const hy4_kv = @import("hy4_kv.zig");
    try api.requireGpu();
    const eng_was = api.engine.enabled;
    api.engine.enable();
    defer @import("../test_support.zig").restoreEngine(eng_was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const wide = api.engine.widePhase();
    defer wide.end();

    const hc: usize = 2;
    const dim: usize = 4;
    const lat: usize = 16;
    const rope: usize = 4;
    const g: usize = 4;
    const group_topk: usize = 2;
    const width: usize = group_topk * g; // 8
    const win: usize = 32;
    const idx_d: usize = 4;

    var cfg: hy4_config.Config = .{};
    cfg.layers = 2; // layer 0 = sparse, layer 1 = sliding
    cfg.kinds[0] = .sparse;
    cfg.kinds[1] = .sliding;
    cfg.dim = dim;
    cfg.hc_mult = hc;
    cfg.hc_eps = 1e-6;
    cfg.eps = 1e-6;
    cfg.kv_lora = lat;
    cfg.rope_dim = rope;
    cfg.window = win;
    cfg.indexer = .{ .heads = 1, .head_dim = idx_d, .group = g, .group_topk = group_topk };

    var eye_idx: [idx_d * idx_d]f32 = @splat(0);
    for (0..idx_d) |i| eye_idx[i * idx_d + i] = 1.0;
    const ones_idx: [idx_d]f32 = @splat(1.0);
    const zeros_ape: [g * idx_d]f32 = @splat(0.0);
    const w_kv = try api.newData(&eye_idx, &.{ idx_d, idx_d }, .float32);
    defer api.free(w_kv);
    const w_kg = try api.newData(&eye_idx, &.{ idx_d, idx_d }, .float32);
    defer api.free(w_kg);
    const w_ape = try api.newData(&zeros_ape, &.{ g, idx_d }, .float32);
    defer api.free(w_ape);
    const w_kn = try api.newData(&ones_idx, &.{idx_d}, .float32);
    defer api.free(w_kn);

    const zeros_fn: [hc * hc * dim]f32 = @splat(0.0);
    const zeros_base: [hc]f32 = @splat(0.0);
    const ones_scale: [hc]f32 = @splat(1.0);
    const mix_fn = try api.newData(&zeros_fn, &.{ hc, hc * dim }, .float32);
    defer api.free(mix_fn);
    const mix_base = try api.newData(&zeros_base, &.{hc}, .float32);
    defer api.free(mix_base);
    const mix_scale = try api.newData(&ones_scale, &.{hc}, .float32);
    defer api.free(mix_scale);

    const m = try testing.allocator.create(Model);
    defer testing.allocator.destroy(m);
    m.* = .{
        .gpa = testing.allocator,
        .config = cfg,
        .s = es,
        .embed = api.none,
        .lm_head = api.none,
        .final_norm = api.none,
        .head_mix = .{ .fn_ = mix_fn, .base = mix_base, .scale = mix_scale },
        .keep_hidden = true,
    };
    m.layers[0].indexer = .{
        .query = api.none,
        .head_weight = api.none,
        .token_key = api.none,
        .token_key_norm = api.none,
        .key_value = w_kv,
        .key_gate = w_kg,
        .ape = w_ape,
        .key_norm = w_kn,
    };
    m.layers[1].indexer = null;

    const ig: fwd.IndexerGeometry = .{ .heads = 1, .dim = idx_d, .rope = 2, .ratio = g, .group_topk = group_topk, .theta = 10000.0, .eps = 1e-6 };

    for ([_]kv_quant.KVQuantConfig{ kv_quant.KVQuantConfig.symI8(), kv_quant.KVQuantConfig.dense }) |kv| {
        // 1. Cold-manifest dry warmup pass (`DryMakesGuard` + `DryStage`), matching `warmAll`.
        {
            const dry_guard = plan_api.DryMakesGuard.begin();
            defer dry_guard.end();
            var stage = plan_api.DryStage.init(testing.allocator);
            defer stage.deinit();
            try runDryStage(m, &stage, KernelsCtx{ .m = m, .kv = kv }, struct {
                fn run(c: KernelsCtx) !void {
                    try warmKvRollbackOps(c.m, c.kv);
                }
            }.run);
        }

        const p0: usize = 5; // open0 = 1 (`5 % 4`)
        const verify_t: usize = 4; // closes group [4..8) and leaves open [8..9)
        const keep: usize = 2; // pk = 7 -> first = 0 < open0 = 1 -> exercises keepSparse prefix+suffix concat
        const pk: usize = p0 + keep;

        var req = try Request.init(testing.allocator, 0);
        defer req.deinit();
        req.kv = kv;
        const env = m.kvEnv();
        const rm = req.kvMut();
        try hy4_kv.reserveStoresAndBlocks(env, rm, p0 + verify_t + 8);

        // 2. Seed pre-verify state unsealed (forward-path ops only; no rollback/handover/capture ops).
        {
            var o: Ops = .{ .s = es };
            defer o.deinit();
            const c0 = try o.zeros(&.{ @intCast(p0), lat }, .bfloat16);
            const k0 = try o.zeros(&.{ @intCast(p0), rope }, .bfloat16);
            try hy4_kv.appendLatent(req.kv, &o, &req.state[0], c0, k0);
            const pk_arr = try o.zeros(&.{ @intCast(p0), idx_d }, .float32);
            try hy4_kv.poolClosed(&o, &req.state[0], pk_arr, m.layers[0].indexer.?, ig, null, env.journal_rows_cap);
            if (kv.scheme != .off) {
                try hy4_kv.writeRingLatent(es, win, kv, &req.state[1], c0, k0, 0, @intCast(p0));
            } else {
                var fr0: hy4_kv.SlidingRing = .{ .c = c0, .k_pe = k0 };
                try hy4_kv.writeRing(es, win, &req.state[1], &fr0, 0, @intCast(p0));
            }
            const pre_ids: [p0]u32 = @splat(1);
            try hy4_kv.appendHistory(env, rm, &pre_ids);
            req.pos = p0;
            const h0 = try o.zeros(&.{ 1, dim }, .float32);
            try fixed_ring.writeFixed(&req.hidden_fixed, h0, &.{ 1, dim }, es);
            try hy4_kv.shareInto(&req.last_hidden, req.hidden_fixed);
            try api.engine.sync();
        }

        // 3. Under seal: `markSpan` (`copySpan`/`copyRing`) + `captureFixed` (`copyOwned`) must compile 0 PSOs.
        const sealed_was = api.engine.sealed();
        defer api.engine.seal(sealed_was);
        var mk: hy4_kv.Mark = undefined;
        {
            api.engine.seal(true);
            const pipes0 = api.engine.pipelinesMade().count;
            const late0 = api.engine.latePipelines();
            mk = try hy4_kv.markSpan(env, rm, verify_t);
            var snap: [2][hy4_kv.point_arrays]?api.Arr = @splat(@splat(null));
            defer hy4_kv.freeArrays(&snap);
            try hy4_kv.captureFixed(env, rm.asConst(), &snap);
            try api.engine.sync();
            try testing.expectEqual(pipes0, api.engine.pipelinesMade().count);
            try testing.expectEqual(late0, api.engine.latePipelines());
            api.engine.seal(false);
        }
        defer hy4_kv.dropMark(rm, &mk);

        // 4. Populate verify state + journal buffers unsealed WITHOUT calling `keepHidden` or `setPicks`.
        {
            var o: Ops = .{ .s = es };
            defer o.deinit();
            const cv = try o.zeros(&.{ @intCast(verify_t), lat }, .bfloat16);
            const kv_r = try o.zeros(&.{ @intCast(verify_t), rope }, .bfloat16);
            try hy4_kv.appendLatent(req.kv, &o, &req.state[0], cv, kv_r);
            const vk_arr = try o.zeros(&.{ @intCast(verify_t), idx_d }, .float32);
            try hy4_kv.poolClosed(&o, &req.state[0], vk_arr, m.layers[0].indexer.?, ig, &req.key_journal[0], env.journal_rows_cap);
            if (kv.scheme != .off) {
                try hy4_kv.writeRingLatent(es, win, kv, &req.state[1], cv, kv_r, @intCast(p0), @intCast(verify_t));
            } else {
                var frv: hy4_kv.SlidingRing = .{ .c = cv, .k_pe = kv_r };
                try hy4_kv.writeRing(es, win, &req.state[1], &frv, @intCast(p0), @intCast(verify_t));
            }
            const jcap = @max(env.journal_rows_cap, fwd.verify_rows_max);
            // Populate `picks_rows[0]` with ids exceeding `pk - 1` so `keepHandover` exercises `u32 -> f32 -> min -> u32`.
            var p_ids: [verify_t * width]u32 = undefined;
            var p_keep: [verify_t * width]bool = undefined;
            for (0..verify_t) |ri| for (0..width) |wi| {
                p_ids[ri * width + wi] = @intCast(pk + wi);
                p_keep[ri * width + wi] = ((ri + wi) % 2 == 0);
            };
            const r_arr = try o.own(try api.newData(&p_ids, &.{ @intCast(verify_t), width }, .uint32));
            const k_arr = try o.own(try api.newData(&p_keep, &.{ @intCast(verify_t), width }, .bool_));
            try fixed_ring.writeFixed(&req.picks_rows[0][0], r_arr, &.{ jcap, width }, es);
            try fixed_ring.writeFixed(&req.picks_rows[0][1], k_arr, &.{ jcap, width }, es);
            req.picks_cut[0] = 0;
            req.picks_held[0] = @intCast(verify_t);

            var hs_data: [verify_t * hc * dim]f32 = undefined;
            for (0..verify_t) |r| for (0..hc * dim) |ci| {
                hs_data[r * hc * dim + ci] = @floatFromInt(r + 1);
            };
            const hs_arr = try o.own(try api.newData(&hs_data, &.{ @intCast(verify_t), hc, dim }, .float32));
            try fixed_ring.writeFixed(&req.rows_streams, hs_arr, &.{ jcap, hc, dim }, es);
            req.journal_pos = p0;
            req.journal_rows = verify_t;

            const ver_ids: [verify_t]u32 = @splat(2);
            try hy4_kv.appendHistory(env, rm, &ver_ids);
            req.pos = p0 + verify_t;
            try api.engine.sync();
        }

        try testing.expect(hy4_kv.keepRowsApplies(env, rm.asConst(), &mk, keep));

        // 5. Under seal: `keepRows` (`keepSparse` + `restoreRing` + `keepHandover`) and `rollbackFrom`
        //    (span + full ring) must compile 0 late PSOs.
        {
            api.engine.seal(true);
            const pipes1 = api.engine.pipelinesMade().count;
            const late1 = api.engine.latePipelines();

            try hy4_kv.keepRows(env, rm, &mk, keep);
            const lp = req.last_picks[0] orelse return error.TestUnexpectedResult;
            try api.evalAll(&.{ lp.rows, lp.keep, req.last_hidden.? });
            const got_r = try api.hostResult(u32, lp.rows, null);
            const got_k = try api.hostResult(bool, lp.keep, null);
            const got_h = try api.hostResult(f32, req.last_hidden.?, null);
            try testing.expectEqual(width, got_r.len);
            try testing.expectEqual(width, got_k.len);
            try testing.expectEqual(dim, got_h.len);
            for (0..width) |wi| {
                try testing.expectEqual(@as(u32, @intCast(pk - 1)), got_r[wi]);
                try testing.expectEqual(((keep - 1 + wi) % 2 == 0), got_k[wi]);
            }
            for (got_h) |v| try testing.expect(std.math.isFinite(v));

            const arrays = hy4_kv.heldBlocks(cfg.layers, &req.mark_fixed, &mk.held);
            var mutated = false;
            try hy4_kv.rollbackFrom(env, rm, .{
                .pos = mk.pos,
                .arrays = arrays[0..cfg.layers],
                .hidden = if (mk.hidden) req.mark_hidden else null,
                .open_rows = mk.open[0..cfg.layers],
                .ring_span = true,
            }, req.pos, &mutated);
            try hy4_kv.rollbackFrom(env, rm, .{
                .pos = mk.pos,
                .arrays = arrays[0..cfg.layers],
                .hidden = if (mk.hidden) req.mark_hidden else null,
                .open_rows = mk.open[0..cfg.layers],
                .ring_span = false,
            }, req.pos, &mutated);
            try api.engine.sync();

            try testing.expectEqual(pipes1, api.engine.pipelinesMade().count);
            try testing.expectEqual(late1, api.engine.latePipelines());
            api.engine.seal(false);
        }
    }
}
