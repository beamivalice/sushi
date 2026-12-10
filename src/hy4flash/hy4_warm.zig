//! Hy4-Flash Cooler kernel warmup (`warmKernels`, `warmJoined`, `warmDrafter`, `warmJoinedGroups`, `warmSpanTails`).
//!
//! Tier-3 orchestrator of the `src/hy4flash/` model split: imports `hy4_model.zig`, `hy4_joined.zig`, `hy4_dfly.zig`,
//! `hy4_plan.zig`, and lower leaves; never imported by `hy4_weights`, `hy4_kv`, `hy4_moe`, `hy4_model`, or `hy4_plan`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const core = @import("../tensor/core.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const tp = @import("../tp.zig");
const log = @import("../log.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const kv_quant = @import("../kv_quant.zig");
const fwd = @import("hy4_forward.zig");
const hy4_embed = @import("hy4_embed.zig");
const hy4_index = @import("hy4_index.zig");
const hy4_gemv = @import("hy4_gemv.zig");
const hy4_absorb = @import("hy4_absorb.zig");
const hy4_chain = @import("hy4_chain.zig");
const hy4_stq = @import("hy4_stq.zig");
const hy4_dfly = @import("hy4_dfly.zig");
const hy4_plan = @import("hy4_plan.zig");
const hy4_moe = @import("hy4_moe.zig");
const hy4_model = @import("hy4_model.zig");
const hy4_joined = @import("hy4_joined.zig");
const exl3 = @import("sushi_exl3");

const Model = hy4_model.Model;
const Request = hy4_model.Request;

/// True when a Cooler D97 planned load (`plans != null or recorded != null`) can dry-discover Metal PSOs
/// under `core.dry_makes = true` instead of executing real GPU forwards.
pub fn canDryWarm(self: *const Model) bool {
    return api.isStream(self.s) and
        (self.plans != null or self.recorded != null) and
        !core.sealed and
        !tp.on() and
        plan_api.session.mode == .off;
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
    if (self.experts) |e| e.beginForward();
    defer if (self.experts) |e| e.finishForward(1);
    const logits = try self.forward(&.{0});
    api.free(logits);
}

const JoinedCtx = struct { m: *Model, rows: usize, kv: kv_quant.KVQuantConfig };
const DrafterCtx = struct { m: *Model, d: *const hy4_dfly.Drafter, kv: kv_quant.KVQuantConfig };
const GroupsDraftCtx = struct { m: *Model, d: *const hy4_dfly.Drafter, rows: usize, kv: kv_quant.KVQuantConfig };

/// Runs all Hy4-Flash arch warmup stages (`warmKernels`, `warmJoined`, and when present `warmDrafter` +
/// `warmJoinedGroups`): dry under `core.dry_makes = true` with per-stage `plan.Driver` branch exploration on
/// unsealed D97 Cooler loads, and on the real GPU otherwise.
pub fn warmAll(self: *Model, drafter: ?*const hy4_dfly.Drafter, rows: usize, kv: kv_quant.KVQuantConfig) !void {
    if (canDryWarm(self)) {
        if (self.plans) |p| try p.host.releaseAliasLease();
        const dry_guard = plan_api.DryMakesGuard.begin();
        defer dry_guard.end();
        var stage = plan_api.DryStage.init(self.gpa);
        defer stage.deinit();
        const made0 = core.pipelines;
        const t0 = @import("../load_clock.zig").now();
        try runDryStage(self, &stage, self, warmKernelsBody);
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
        log.info("[hy4-warm] dry arch warm: {d} pipelines in {d} ms\n", .{ core.pipelines - made0, ms });
        return;
    }
    try warmKernelsBody(self);
    try warmJoinedBody(self, rows, kv);
    if (drafter) |d| {
        try warmDrafterBody(self, d, kv);
        try warmJoinedGroupsBody(self, d, rows, kv);
    }
}

/// A joined tick at each width 2..`min(rows, max_concurrent_slots)` over requests at the load's kv, once per attention
/// arm (each row's own, the grouped chain forced): the kernels of both are made here, at load, never inside the first such tick.
pub fn warmJoined(self: *Model, rows: usize, kv: kv_quant.KVQuantConfig) !void {
    if (canDryWarm(self)) {
        if (self.plans) |p| try p.host.releaseAliasLease();
        _ = try plan_api.runDryPasses(self.gpa, JoinedCtx{ .m = self, .rows = rows, .kv = kv }, struct {
            fn run(c: JoinedCtx) !void {
                defer hy4_moe.dropLastMoeAcc(&c.m.last_moe_acc);
                try warmJoinedBody(c.m, c.rows, c.kv);
            }
        }.run);
        return;
    }
    try warmJoinedBody(self, rows, kv);
}

fn warmJoinedBody(self: *Model, rows: usize, kv: kv_quant.KVQuantConfig) !void {
    const max_plain = @min(@as(usize, @intCast(fwd.joinedRowsMax())), @import("hy4_config.zig").max_concurrent_slots);
    const cap = @min(rows, max_plain);
    if (cap < 2) return;
    const dry = core.dryOn();
    const grouped_arms: []const bool = if (dry) &.{false} else &.{ false, true };
    const GemmScope = exl3.linear.GemmScope;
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
            if (nax and (w <= @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX)) or !exl3.kernels.gemmNaxOn())) continue;
            const push = self.pushRowsLmHeadNax(if (nax) true else null);
            defer push.end();
            for (grouped_arms) |grouped| {
                self.warm_grouped = grouped;
                defer self.warm_grouped = false;
                const scope = try GemmScope.begin();
                defer scope.end();
                if (!dry) if (self.experts) |e| e.beginForward();
                defer if (!dry) if (self.experts) |e| e.finishForward(w);
                const out = try hy4_joined.extendRows(self, segs[0..w]);
                defer api.free(out);
                try api.eval(out);
            }
        }
    }
}

/// Warms solo DFly2 drafts across `1..dfly.draft` and wide verify blocks up to `verify_rows_max`
/// (for `copyArm`) so neither clamped/short-draft nor copy-round ticks ever compile a late Metal pipeline.
pub fn warmDrafter(self: *Model, drafter: *const hy4_dfly.Drafter, kv: kv_quant.KVQuantConfig) !void {
    if (canDryWarm(self)) {
        if (self.plans) |p| try p.host.releaseAliasLease();
        const dry_guard = plan_api.DryMakesGuard.begin();
        defer dry_guard.end();
        var stage = plan_api.DryStage.init(self.gpa);
        defer stage.deinit();
        try runDryStage(self, &stage, DrafterCtx{ .m = self, .d = drafter, .kv = kv }, struct {
            fn run(c: DrafterCtx) !void {
                try warmDrafterDraftsBody(c.m, c.d, c.kv);
            }
        }.run);
        try runDryStage(self, &stage, DrafterCtx{ .m = self, .d = drafter, .kv = kv }, struct {
            fn run(c: DrafterCtx) !void {
                try warmDrafterVerifyBody(c.m, c.kv);
            }
        }.run);
        return;
    }
    try warmDrafterBody(self, drafter, kv);
}

fn warmDrafterBody(self: *Model, drafter: *const hy4_dfly.Drafter, kv: kv_quant.KVQuantConfig) !void {
    var req_ = try Request.init(self.gpa, 0);
    defer req_.deinit();
    req_.kv = kv;
    const keep_was = self.keep_hidden;
    self.keep_hidden = true;
    defer self.keep_hidden = keep_was;
    const lent = self.lend(&req_);
    defer lent.end();
    {
        if (self.experts) |e| e.beginForward();
        defer if (self.experts) |e| e.finishForward(1);
        const logits = try self.forward(&.{0});
        api.free(logits);
    }
    // Warm every solo draft count `1..dfly.draft` so clamped rounds (`--mtp-max-depth`, `nd == 1`) compile nothing late.
    if (self.config.dfly.draft > 0) {
        for (1..@as(usize, self.config.dfly.draft)) |d_w| {
            var d_w_out = try drafter.draftLimit(self, 0, d_w);
            d_w_out.deinit();
        }
        var d_full = try drafter.draft(self, 0);
        d_full.deinit();
    }
    var zeros: [fwd.verify_rows_max]u32 = @splat(0);
    const start_w: usize = @min(@as(usize, self.config.dfly.draft) + 2, @as(usize, @intCast(fwd.verify_rows_max)) + 1);
    for (start_w..@as(usize, @intCast(fwd.verify_rows_max)) + 1) |w| {
        if (self.experts) |e| e.beginForward();
        defer if (self.experts) |e| e.finishForward(w);
        const logits = try self.forwardReadout(zeros[0..w], .all);
        api.free(logits);
    }
}

fn warmDrafterDraftsBody(self: *Model, drafter: *const hy4_dfly.Drafter, kv: kv_quant.KVQuantConfig) !void {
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

fn warmDrafterVerifyBody(self: *Model, kv: kv_quant.KVQuantConfig) !void {
    const verify_max: usize = @intCast(fwd.verify_rows_max);
    const start_w: usize = @min(@as(usize, self.config.dfly.draft) + 2, verify_max + 1);
    if (start_w > verify_max) return;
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
    var zeros: [fwd.verify_rows_max]u32 = @splat(0);
    for (start_w..verify_max + 1) |w| {
        if (!dry) if (self.experts) |e| e.beginForward();
        defer if (!dry) if (self.experts) |e| e.finishForward(w);
        const logits = try self.forwardReadout(zeros[0..w], .all);
        api.free(logits);
    }
}

/// Warms `draftBatch` and `extendGroups` across every planned grouped-DFly2 width `(slots, n_use)`, every distinct
/// template row width `w >= 2`, and every total grouped row width `17..cap` (`projectRowsI8` + `moePrefillEarlyTo`
/// + `hy4_absorb` `R = 17..32`) so no grouped speculative tick ever compiles a late Metal pipeline.
pub fn warmJoinedGroups(self: *Model, drafter: *const hy4_dfly.Drafter, rows: usize, kv: kv_quant.KVQuantConfig) !void {
    if (canDryWarm(self)) {
        if (self.plans) |p| try p.host.releaseAliasLease();
        const dry_guard = plan_api.DryMakesGuard.begin();
        defer dry_guard.end();
        var stage = plan_api.DryStage.init(self.gpa);
        defer stage.deinit();
        try runDryStage(self, &stage, GroupsDraftCtx{ .m = self, .d = drafter, .rows = rows, .kv = kv }, struct {
            fn run(c: GroupsDraftCtx) !void {
                try warmJoinedGroupsDraftBody(c.m, c.d, c.rows, c.kv);
            }
        }.run);
        try runDryStage(self, &stage, JoinedCtx{ .m = self, .rows = rows, .kv = kv }, struct {
            fn run(c: JoinedCtx) !void {
                try warmJoinedGroupsExtendBody(c.m, c.rows, c.kv);
            }
        }.run);
        return;
    }
    try warmJoinedGroupsBody(self, drafter, rows, kv);
}

fn warmJoinedGroupsDraftBody(self: *Model, drafter: *const hy4_dfly.Drafter, rows: usize, kv: kv_quant.KVQuantConfig) !void {
    const cap = @min(rows, @as(usize, @intCast(fwd.joinedRowsMax())));
    if (cap < 4) return;
    const Drafter = hy4_dfly.Drafter;
    const GemmScope = exl3.linear.GemmScope;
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
            if (slots * (n_use + 1) > 64) continue;
            const scope = try GemmScope.begin();
            defer scope.end();
            try drafter.draftBatch(self, req_ptrs[0..slots], t1s[0..slots], n_use, drafts[0..slots]);
            for (drafts[0..slots]) |*d| d.deinit();
        }
    }
}

fn warmJoinedGroupsExtendBody(self: *Model, rows: usize, kv: kv_quant.KVQuantConfig) !void {
    const cap = @min(rows, @as(usize, @intCast(fwd.joinedRowsMax())));
    if (cap < 4) return;
    const dry = core.dryOn();
    const grouped_arms: []const bool = if (dry) &.{false} else &.{ false, true };
    const Drafter = hy4_dfly.Drafter;
    const GemmScope = exl3.linear.GemmScope;
    const max_g: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);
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
        try seedWarmReq(self, &reqs[i], false);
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
        const scope = try GemmScope.begin();
        defer scope.end();
        for (grouped_arms) |grouped| {
            self.warm_grouped = grouped;
            defer self.warm_grouped = false;
            if (!dry) if (self.experts) |e| e.beginForward();
            defer if (!dry) if (self.experts) |e| e.finishForward(slots * w);
            const out = try hy4_joined.extendGroups(self, groups[0..slots]);
            defer api.free(out);
            try api.eval(out);
        }
    }
    // Warm any non-uniform template width `w >= 2` (e.g. `ringWindows(ROWS)` for `w = 3/5/6` when `cap = 8`).
    for (2..@as(usize, @intCast(fwd.verify_rows_max)) + 1) |w| {
        const bit = @as(u32, 1) << @intCast(w);
        if ((seen_w & bit) == 0 or (warmed_w & bit) != 0 or w + 1 > cap) continue;
        groups[0] = .{ .request = &reqs[0], .ids = zeros[0..w] };
        groups[1] = .{ .request = &reqs[1], .ids = zeros[0..1] };
        const scope = try GemmScope.begin();
        defer scope.end();
        for (grouped_arms) |grouped| {
            self.warm_grouped = grouped;
            defer self.warm_grouped = false;
            if (!dry) if (self.experts) |e| e.beginForward();
            defer if (!dry) if (self.experts) |e| e.finishForward(w + 1);
            const out = try hy4_joined.extendGroups(self, groups[0..2]);
            defer api.free(out);
            try api.eval(out);
        }
    }
    // Warm every total grouped verify row width past `max_concurrent_slots` (`17..cap`) so asymmetric templates
    // never compile `hy4_absorb(R)`, `projectRowsI8`, or `moePrefillEarlyTo` late on the first live 17..32-row tick.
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
                if (nax and !exl3.kernels.gemmNaxOn()) continue;
                const push = self.pushRowsLmHeadNax(if (nax) true else null);
                defer push.end();
                for (grouped_arms) |grouped| {
                    self.warm_grouped = grouped;
                    defer self.warm_grouped = false;
                    const scope = try GemmScope.begin();
                    defer scope.end();
                    if (!dry) if (self.experts) |e| e.beginForward();
                    defer if (!dry) if (self.experts) |e| e.finishForward(total_rows);
                    const out = try hy4_joined.extendGroups(self, groups[0..k]);
                    defer api.free(out);
                    try api.eval(out);
                }
            }
        }
    }
}

fn warmJoinedGroupsBody(self: *Model, drafter: *const hy4_dfly.Drafter, rows: usize, kv: kv_quant.KVQuantConfig) !void {
    const cap = @min(rows, @as(usize, @intCast(fwd.joinedRowsMax())));
    if (cap < 4) return;
    const Drafter = hy4_dfly.Drafter;
    const GemmScope = exl3.linear.GemmScope;
    const max_g: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);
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
        const lent = self.lend(&reqs[i]);
        defer lent.end();
        if (self.experts) |e| e.beginForward();
        defer if (self.experts) |e| e.finishForward(1);
        const logits = try self.forward(&.{0});
        api.free(logits);
    }
    var req_ptrs: [Drafter.max_batch_slots]*Request = undefined;
    var t1s: [Drafter.max_batch_slots]u32 = @splat(0);
    var zeros: [fwd.verify_rows_max]u32 = @splat(0);
    var groups: [Drafter.max_batch_slots]hy4_joined.Group = undefined;
    var drafts: [Drafter.max_batch_slots]Drafter.Draft = undefined;
    var seen_w: u32 = 0;
    var warmed_w: u32 = 0;
    for (2..max_slots + 1) |slots| {
        const max_n_use = hy4_plan.groupDraftWidth(@as(usize, self.config.dfly.draft), cap, slots);
        if (max_n_use > 0) {
            for (0..slots) |i| req_ptrs[i] = &reqs[i];
            for (1..max_n_use + 1) |n_use| {
                if (slots * (n_use + 1) > 64) continue;
                const scope = try GemmScope.begin();
                defer scope.end();
                try drafter.draftBatch(self, req_ptrs[0..slots], t1s[0..slots], n_use, drafts[0..slots]);
                for (drafts[0..slots]) |*d| d.deinit();
            }
        }
        var templates: [hy4_plan.max_group_templates][max_g]u16 = undefined;
        const n_tpl = hy4_plan.groupWidthTemplates(@as(usize, self.config.dfly.draft), cap, slots, &templates);
        for (templates[0..n_tpl]) |tpl| for (tpl[0..slots]) |tw| if (tw >= 2 and tw <= fwd.verify_rows_max) {
            seen_w |= @as(u32, 1) << @intCast(tw);
        };
        const w = fwd.groupRows(@as(usize, self.config.dfly.draft), cap, slots);
        if (w < 2 or slots * w > cap) continue;
        warmed_w |= @as(u32, 1) << @intCast(w);
        for (0..slots) |i| groups[i] = .{ .request = &reqs[i], .ids = zeros[0..w] };
        const scope = try GemmScope.begin();
        defer scope.end();
        for ([_]bool{ false, true }) |grouped| {
            self.warm_grouped = grouped;
            defer self.warm_grouped = false;
            if (self.experts) |e| e.beginForward();
            defer if (self.experts) |e| e.finishForward(slots * w);
            const out = try hy4_joined.extendGroups(self, groups[0..slots]);
            defer api.free(out);
            try api.eval(out);
        }
    }
    // Warm any non-uniform template width `w >= 2` (e.g. `ringWindows(ROWS)` for `w = 3/5/6` when `cap = 8`).
    for (2..@as(usize, @intCast(fwd.verify_rows_max)) + 1) |w| {
        const bit = @as(u32, 1) << @intCast(w);
        if ((seen_w & bit) == 0 or (warmed_w & bit) != 0 or w + 1 > cap) continue;
        groups[0] = .{ .request = &reqs[0], .ids = zeros[0..w] };
        groups[1] = .{ .request = &reqs[1], .ids = zeros[0..1] };
        const scope = try GemmScope.begin();
        defer scope.end();
        for ([_]bool{ false, true }) |grouped| {
            self.warm_grouped = grouped;
            defer self.warm_grouped = false;
            if (self.experts) |e| e.beginForward();
            defer if (self.experts) |e| e.finishForward(w + 1);
            const out = try hy4_joined.extendGroups(self, groups[0..2]);
            defer api.free(out);
            try api.eval(out);
        }
    }
    // Warm every total grouped verify row width past `max_concurrent_slots` (`17..cap`) so asymmetric templates
    // never compile `hy4_absorb(R)`, `projectRowsI8`, or `moePrefillEarlyTo` late on the first live 17..32-row tick.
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
                if (nax and !exl3.kernels.gemmNaxOn()) continue;
                const push = self.pushRowsLmHeadNax(if (nax) true else null);
                defer push.end();
                for ([_]bool{ false, true }) |grouped| {
                    self.warm_grouped = grouped;
                    defer self.warm_grouped = false;
                    const scope = try GemmScope.begin();
                    defer scope.end();
                    if (self.experts) |e| e.beginForward();
                    defer if (self.experts) |e| e.finishForward(total_rows);
                    const out = try hy4_joined.extendGroups(self, groups[0..k]);
                    defer api.free(out);
                    try api.eval(out);
                }
            }
        }
    }
}

/// Makes the kernels whose variant follows a size the served warm's prompts do not reach: the sort the indexer's
/// picks run over every pooled group picks its block by the group count, which grows with the context, so a
/// partition at each power of two from 16 to 16,384 (past the multi-block sort) makes every variant at load, and an
/// argsort of as many uint32 ids makes the routed experts' slot sort's (rows * top_k ids); the embedding gather's
/// block counts and a span's short tail (`warmSpanTails`) likewise.
pub fn warmKernels(self: *Model) !void {
    if (canDryWarm(self)) {
        if (self.plans) |p| try p.host.releaseAliasLease();
        _ = try plan_api.runDryPasses(self.gpa, self, struct {
            fn run(m: *Model) !void {
                defer hy4_moe.dropLastMoeAcc(&m.last_moe_acc);
                try warmKernelsBody(m);
            }
        }.run);
        return;
    }
    try warmKernelsBody(self);
}

fn warmKernelsBody(self: *Model) !void {
    // The GPU embedding gather's decode at each launch width (`hy4_embed.launchBlocks`), one id a block.
    if (self.embed_gpu) |g| {
        var ids: [hy4_embed.group_blocks]u32 = undefined;
        for (&ids, 0..) |*id, b| id.* = @intCast(b * 128);
        var n: usize = 1;
        while (n <= ids.len) : (n *= 2) {
            const e = try g.rows(self.gpa, self.s, ids[0..n]);
            defer api.free(e);
            try api.eval(e);
        }
        // Past one launch's group the parts are joined and taken back into the ids' order: a second group, out of order.
        var many: [ids.len + 1]u32 = undefined;
        for (&many, 0..) |*id, b| id.* = @intCast((b * 7 % many.len) * 128);
        const e = try g.rows(self.gpa, self.s, &many);
        defer api.free(e);
        try api.eval(e);
        // Single-token fused Hadamard gather (`sushi_exl3_stq_embed_row_from_id` + index math), used by DFly2 draft steps.
        const id0 = try api.newData(&[_]u32{0}, &.{1}, .uint32);
        defer api.free(id0);
        const r0 = try g.rowFromId(self.s, id0);
        defer api.free(r0);
        try api.eval(r0);
    }
    // NAX wide indexer scores (`sushi_hy4_index_wide_nax`): warm once per model geometry so loads whose warm
    // chunk never crosses `group_topk * group` (e.g. `--prefill-chunk-max 512`) never compile it late.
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
    // An image prompt's splice takes the embedding's and the tower's rows through one take, which no text prompt makes.
    if (self.config.vision != null) {
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const rows = try o.own(try api.zeros(&.{ 1, @intCast(self.config.dim) }, .float32));
        const streams = try self.embedStreamsWith(&.{self.config.image_id}, .{ .rows = rows });
        defer api.free(streams);
        try api.eval(streams);
    }
    try warmSpanTails(self);
    var size: c_int = 16;
    while (size <= 16384) : (size *= 2) {
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const range = try o.own(try api.arange(0, @floatFromInt(size), 1, .float32));
        const row = try o.reshape(range, &.{ 1, size });
        const order = try o.own(try api.argpartitionAxis(try o.unary(.negative, row), @min(size - 1, 15), -1));
        try api.eval(order);
        // The routed experts' slot sort (`expert_exl3_kernels`, `rate_groups`) sorts uint32 ids, rows * top_k of
        // them, and picks its block by that count too.
        const ids = try o.own(try api.astype(range, .uint32));
        const by = try o.own(try api.argsortAxis(ids, 0));
        try api.eval(by);
    }
}

/// The short last span of a chunk launches the gate and W_o of a layer alone (`fwd.linearSpans`), at any width below
/// its span's. A trellis bank's rows arms take that width as a template value, so each width they serve (the wide
/// arm's past the narrow's too) is made at load; past them the sorted GEMM serves every width with the pipelines the
/// whole spans make.
fn warmSpanTails(self: *Model) !void {
    const exact = api.engine.exactF32();
    defer exact.end();
    // The gate reads the attention norm's rows in f32, W_o the gated rows narrow (`fwd.linearInput`).
    // Deduplicate by `(in, out, packed_n, dtype)` so identical geometries across 64 layers warm once instead of 64x.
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
                while (!exl3.trunk.gemmRows(@intCast(rows), true)) : (rows += 1) {
                    const gscope = if (rows > exl3.project_rows.ROWS_NAX_BF16_MAX) try exl3.linear.GemmScope.begin() else null;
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
                    if (!hy4_gemv.appliesStored(self.s, x, pair[0].w)) break;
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
                if (!hy4_gemv.appliesStored(self.s, x, layer.attn.kv_a.w)) break;
                try api.eval(try fwd.linearStored(&o, x, layer.attn.kv_a));
            }
        }
    }
    // Multi-span gated attention writes (prepared STQ and unprepared dense/BF16 tails) and short-tail ring/sparse
    // attention pipelines, made at load as follow-up chunks with unaligned remainders take them.
    if (api.isStream(self.s)) {
        const GatedKey = struct { h: c_int, nope: c_int, v: c_int, latent: c_int, o_in_dt: api.Dtype, gate_dt: api.Dtype, suh_dt: ?api.Dtype };
        const RingKey = struct { h: c_int, latent: c_int, rope: c_int, n: c_int, sparse: bool };
        var seen_gated: [16]GatedKey = undefined;
        var seen_gated_n: usize = 0;
        var seen_ring: [16]RingKey = undefined;
        var seen_ring_n: usize = 0;
        var warmed_v: [2]bool = .{ false, false };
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
                    const u = try o.own(try api.zeros(&.{ ag.heads, rows, ag.latent }, .float32));
                    const out = try o.own(try hy4_absorb.valueOut(self.s, u, layer.attn.kv_b, ag));
                    try api.eval(out);
                }
            }
            const h = layer.geometry.heads;
            const v = layer.geometry.v;
            const o_in_dt = fwd.linearInputDtype(layer.attn.o);
            const gate_dt: api.Dtype = if (layer.attn.gate.stq == null and api.dtype(layer.attn.gate.w) == .float32) .float32 else .bfloat16;
            const suh_dt: ?api.Dtype = if (layer.attn.o.stq) |bank| api.dtype(bank.suh) else null;
            const gkey: GatedKey = .{ .h = h, .nope = layer.geometry.nope, .v = v, .latent = layer.geometry.latent, .o_in_dt = o_in_dt, .gate_dt = gate_dt, .suh_dt = suh_dt };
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
                // Short-tail gated write into `rows_block` (unprepared, when `rem_o` is not a GEMM width or W_o is dense).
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
                // Wide-span gated write (unprepared `.bfloat16`/`.float32` into `rows_block`, standalone `.float32`, and prepared STQ `.float16`).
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
            }
            // Multi-span short tail (`2 <= rows <= verify_rows_max` when `direct_layer = false`):
            // sliding layers take `attendGatedRing` -> `causalLatent` (`ringKeysAs(.bfloat16)` + `steel*Groups`);
            // sparse layers past `thr` take `attendRowsGated` -> `rowsLatent` (`steel*Groups` / `steel*`).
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
                }
            }
        }
    }
    if (self.lm_head_stq) |bank| {
        // Each width a readout takes: a verify block's, and a joined/grouped tick's up to `joinedRowsMax()`.
        const head_max = @max(fwd.verify_rows_max, @max(self.logits_rows, fwd.joinedRowsMax()));
        var rows: c_int = 2;
        while (rows <= head_max) : (rows += 1) {
            for ([_]bool{ false, true }) |nax| {
                if (nax and (rows <= exl3.project_rows.PROJECT_ROWS_MAX or !exl3.kernels.gemmNaxOn())) continue;
                const gscope = if (rows > exl3.project_rows.ROWS_NAX_BF16_MAX) try exl3.linear.GemmScope.begin() else null;
                defer if (gscope) |sc| sc.end();
                var o: Ops = .{ .s = self.s };
                defer o.deinit();
                const x = try o.own(try api.zeros(&.{ rows, bank.inDim() }, .float32));
                try api.eval(try hy4_stq.applyWith(&o, x, bank, nax));
            }
        }
    }
}
