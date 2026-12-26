//! Type-erased speculative drafter handle (`Drafter`) and committed history cache (`DraftCache`),
//! dispatched via `arch/vtable.zig` (zero `registry.zig`).
const std = @import("std");
const drafter_rows = @import("../drafter_rows.zig");
const mlx = @import("../tensor.zig");
const mtp_mod = @import("../mtp.zig");
const meta = @import("meta.zig");
const handles = @import("handles.zig");
const vtable = @import("vtable.zig");
const spec_kind = @import("../spec_kind.zig");
const spec_types = @import("../spec_types.zig");
const trunk = @import("../trunk.zig");
const Trunk = trunk.Trunk;
const KVCache = trunk.KVCache;

pub const Drafter = struct {
    tag: meta.Tag,
    head: *Trunk,

    pub const Cache = DraftCache;
    pub const Tag = meta.Tag;

    fn dvt(self: Drafter) *const vtable.DrafterVTable {
        return &vtable.get(self.tag).drafter;
    }

    pub fn has(comptime name: []const u8) bool {
        return meta.hasDrafter(name);
    }

    /// The drafter a loaded model gets, from the first enabled arch that claims it.
    pub fn fromModel(model: *Trunk, mtp_enabled: bool, aux: ?*anyopaque) ?Drafter {
        for (vtable.all()) |vt| {
            if (vt.drafter.head) |head| {
                if (head.head_of(model.toOpaque(), mtp_enabled, aux)) |h| return .{ .tag = vt.tag, .head = Trunk.fromOpaque(h) };
            }
        }
        return null;
    }

    /// Constructs a `Drafter` for the arch identified by `tag`.
    pub fn of(comptime tag: meta.Tag, head: *Trunk) Drafter {
        return .{ .tag = tag, .head = head };
    }

    /// Constructs a `Drafter` for the enabled arch named `name` (arch-drop safe inside `comptime Drafter.has(name)`).
    pub fn ofName(comptime name: []const u8, head: *Trunk) Drafter {
        return .{ .tag = @field(meta.Tag, name), .head = head };
    }

    pub fn kind(self: Drafter) spec_types.Kind {
        return self.dvt().head_kind.?;
    }

    fn vtUsesDrafterRounds(d: *const vtable.DrafterVTable) bool {
        const hk = d.head_kind orelse return false;
        return hk.blockDrafter() or d.uses_drafter_rounds;
    }

    pub fn usesDrafterRounds(self: Drafter) bool {
        return vtUsesDrafterRounds(self.dvt());
    }

    pub fn blockKindOf(model: *trunk.Trunk) ?spec_types.Kind {
        for (vtable.get(model.arch).drafter.kinds) |k| if (k.blockDrafter()) return k;
        return null;
    }

    pub fn roundKindOf(model: *trunk.Trunk) ?spec_types.Kind {
        const d = &vtable.get(model.arch).drafter;
        return if (vtUsesDrafterRounds(d)) d.head_kind else null;
    }

    /// Is this head a head-less lookup-only drafter (no stage/head weights loaded)?
    pub fn isLookupOnly(self: Drafter) bool {
        if (self.dvt().head) |head| if (head.lookup_only) |f| return f(self.head.toOpaque());
        return false;
    }

    /// Is this head's decode state module-owned (one per model) rather than per-request? Both the scheduler and the
    /// sticky-serial arm ask this.
    pub fn moduleOwned(self: Drafter) bool {
        if (self.dvt().head) |head| if (head.module_owned) |f| return f(self.head.toOpaque());
        return false;
    }

    pub fn batchesHeadRows(self: Drafter) bool {
        return self.dvt().batches_head_rows;
    }

    pub fn forwardBatchedStep(
        self: Drafter,
        target: *Trunk,
        caches: []const *const Cache,
        rows: []const spec_types.MtpBatchRowView,
        step: u32,
        to: u32,
        want: mtp_mod.StepWant,
        outs: []mtp_mod.StepOut,
    ) !void {
        const head = self.dvt().head orelse return error.DrafterHasNoBatchedRows;
        const f = head.forward_batched_step orelse return error.DrafterHasNoBatchedRows;
        var raw_caches: [trunk.MAX_BATCH_ROWS]*const handles.DraftCacheHandle = undefined;
        if (caches.len > raw_caches.len) return error.MtpBatchTooWide;
        for (caches, raw_caches[0..caches.len]) |c, *dst| dst.* = &c.handle;
        return f(self.head.toOpaque(), target.toOpaque(), raw_caches[0..caches.len], rows, step, to, want, outs).unwrap();
    }

    pub fn draftSelectBatched(
        self: Drafter,
        target: *Trunk,
        stacked_x: mlx.mlx_array,
        suppress_mask: ?mlx.mlx_array,
    ) !mlx.mlx_array {
        const head = self.dvt().head orelse return error.DrafterHasNoBatchedRows;
        const f = head.draft_select_batched orelse return error.DrafterHasNoBatchedRows;
        return f(self.head.toOpaque(), target.toOpaque(), stacked_x, suppress_mask).unwrap();
    }

    pub fn destroyHead(self: Drafter, allocator: std.mem.Allocator) void {
        if (self.dvt().head) |head| if (head.destroy_head) |f| f(self.head.toOpaque(), allocator);
    }

    pub fn makeCache(self: Drafter, allocator: std.mem.Allocator) !Cache {
        const head = self.dvt().head orelse return error.DrafterHasNoHeadCache;
        const f = head.make_cache orelse return error.DrafterHasNoHeadCache;
        return .{ .handle = try f(self.head.toOpaque(), allocator).unwrap() };
    }

    pub fn forward(
        self: Drafter,
        target: *Trunk,
        cache: *Cache,
        id_arr: mlx.mlx_array,
        hidden: mlx.mlx_array,
        rope_offset: c_int,
        want: mtp_mod.StepWant,
        mrope_ctx: ?mtp_mod.MropeContext,
        host_ids: ?[]const u32,
    ) !mtp_mod.StepOut {
        const head = self.dvt().head orelse return error.DrafterHasNoHeadStep;
        const f = head.forward orelse return error.DrafterHasNoHeadStep;
        return f(self.head.toOpaque(), target.toOpaque(), &cache.handle, id_arr, hidden, rope_offset, want, mrope_ctx, host_ids).unwrap();
    }

    pub fn appendHistory(
        self: Drafter,
        target: *Trunk,
        cache: *Cache,
        token_ids: []const u32,
        hidden: mlx.mlx_array,
        rope_offset: c_int,
        mrope_ctx: ?mtp_mod.MropeContext,
        allocator: std.mem.Allocator,
    ) !void {
        const head = self.dvt().head orelse return error.DrafterHasNoHeadStep;
        const f = head.append_history orelse return error.DrafterHasNoHeadStep;
        return f(self.head.toOpaque(), target.toOpaque(), &cache.handle, token_ids, hidden, rope_offset, mrope_ctx, allocator).unwrap();
    }

    pub fn canRerankDrafts(self: Drafter) bool {
        if (self.dvt().head) |head| if (head.can_rerank_drafts) |f| return f(self.head.toOpaque());
        return false;
    }

    pub fn draftSelect(self: Drafter, target: *Trunk, x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array) !mlx.mlx_array {
        const head = self.dvt().head orelse return error.DrafterHasNoHeadStep;
        const f = head.draft_select orelse return error.DrafterHasNoHeadStep;
        return f(self.head.toOpaque(), target.toOpaque(), x, suppress_mask).unwrap();
    }

    pub fn draftShortlist(self: Drafter, target: *Trunk, x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array) !?mtp_mod.Shortlist {
        if (self.dvt().head) |head| if (head.draft_shortlist) |f| return f(self.head.toOpaque(), target.toOpaque(), x, suppress_mask).unwrap();
        return null;
    }

    pub fn costSurface(self: Drafter, target: *const Trunk, kv: trunk.KVQuantConfig) spec_kind.MtpCostSurface {
        if (self.dvt().head) |head| if (head.cost_surface) |f| return f(self.head.toOpaque(), target.toOpaqueConst(), kv);
        return .generic;
    }

    pub fn evSeed(self: Drafter) ?spec_types.EvSeed {
        if (self.dvt().head) |head| if (head.ev_seed) |f| return f(self.head.toOpaque());
        return null;
    }

    pub fn setEvSeed(self: Drafter, accept: [mtp_mod.MAX_DEPTH]f32, m_lo: u32) void {
        if (self.dvt().head) |head| if (head.set_ev_seed) |f| f(self.head.toOpaque(), accept, m_lo);
    }

    pub fn localHistoryWindow(self: Drafter, target: *const Trunk) ?spec_types.LocalHistoryWindow {
        if (self.dvt().head) |head| if (head.local_history_window) |f| return f(self.head.toOpaque(), target.toOpaqueConst());
        return null;
    }
};

/// Type-erased head committed-history cache.
pub const DraftCache = struct {
    handle: handles.DraftCacheHandle,

    pub fn empty(comptime tag: meta.Tag) DraftCache {
        return .{ .handle = .{ .tag = tag } };
    }

    pub fn fromValue(comptime tag: meta.Tag, comptime T: type, value: T) DraftCache {
        return .{ .handle = handles.DraftCacheHandle.of(tag, value) };
    }

    pub fn as(self: *const DraftCache, comptime T: type) *const T {
        return self.handle.as(T);
    }

    fn dvt(self: *const DraftCache) *const vtable.DrafterVTable {
        return &vtable.get(self.handle.tag).drafter;
    }

    pub fn activate(self: *const DraftCache) void {
        if (self.dvt().cache) |c| c.activate(&self.handle);
    }

    pub fn step(self: *const DraftCache) usize {
        return self.dvt().cache.?.step(&self.handle);
    }

    pub fn kv(self: *const DraftCache) ?*KVCache {
        return self.dvt().cache.?.kv(&self.handle);
    }

    pub fn head(self: *const DraftCache) ?*Trunk {
        if (self.dvt().cache) |c| if (c.head) |f| return if (f(&self.handle)) |h| Trunk.fromOpaque(h) else null;
        return null;
    }

    pub fn truncate(self: *DraftCache, len: usize, s: mlx.mlx_stream) !void {
        try self.dvt().cache.?.truncate(&self.handle, len, s).unwrap();
    }

    pub fn deinit(self: *DraftCache) void {
        if (self.dvt().cache) |c| c.deinit(&self.handle);
    }

    pub fn appendEvalArrays(self: *const DraftCache, vec: mlx.mlx_vector_array) void {
        if (self.dvt().cache) |c| c.append_eval_arrays(&self.handle, vec);
    }

    pub fn rebuiltFromTail(self: *const DraftCache) bool {
        return if (self.dvt().cache) |c| c.rebuilt_from_tail else false;
    }

    pub fn positionDrift(self: *const DraftCache, off0: usize) i64 {
        if (self.dvt().cache) |c| if (c.position_drift) |f| return f(&self.handle, off0);
        return 0;
    }

    pub fn reserve(self: *const DraftCache, hold: trunk.Hold, s: mlx.mlx_stream) !void {
        if (self.dvt().cache) |c| try c.reserve(&self.handle, hold, s).unwrap();
    }

    pub fn reseedAfterForcedCommit(self: *const DraftCache) !bool {
        if (self.dvt().cache) |c| if (c.reseed_after_forced_commit) |f| return f(&self.handle).unwrap();
        return false;
    }
};

pub const default_block: u32 = drafter_rows.default_block;

pub fn drafterDiag(xfm: *const Trunk) drafter_rows.Diag {
    if (vtable.get(xfm.arch).drafter.drafter_diag) |f| return f();
    return .off;
}

pub fn stageBlock(xfm: *const Trunk) u32 {
    if (vtable.get(xfm.arch).drafter.stage_block) |f| return f(xfm.toOpaqueConst());
    return default_block;
}

pub fn soloCostPriors(xfm: *const Trunk) ?drafter_rows.CostPriors {
    if (vtable.get(xfm.arch).drafter.solo_cost_priors) |f| return f(xfm.toOpaqueConst());
    return null;
}

pub fn runTestLoopCostPriors() !void {
    for (vtable.all()) |vt| {
        if (vt.drafter.test_loop_cost_priors) |f| try f().unwrap();
    }
}

test "an arch has a head prong exactly when its drafter runs from a head" {
    var heads: usize = 0;
    for (vtable.all()) |vt| {
        const d = vt.drafter;
        const from_head = blk: {
            for (d.kinds) |k| if (k == .mtp or k.blockDrafter()) break :blk true;
            break :blk false;
        };
        try std.testing.expectEqual(from_head, d.hasHead());
        if (from_head) {
            heads += 1;
            var declares = false;
            for (d.kinds) |k| declares = declares or k == d.head_kind.?;
            try std.testing.expect(declares);
        }
        if (d.hasCache()) try std.testing.expect(d.hasHead());
    }
    try std.testing.expect(heads > 0);
}
