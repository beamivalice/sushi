//! Flash-Next's drafters: the in-checkpoint MTP head (`Head`, `Cache`) behind `arch/drafter.zig`.
const qwen4_cost_profile = @import("qwen4_cost_profile.zig");
const std = @import("std");
const dflash_policy = @import("../dflash_policy.zig");
const qwen4_mtp = @import("qwen4_mtp.zig");
const mlx = @import("../mlx.zig");
const trunk_mod = @import("../trunk.zig");
const mtp_mod = @import("../mtp.zig");
const spec_kind = @import("../spec_kind.zig");
const spec_types = @import("../spec_types.zig");
const Trunk = trunk_mod.Trunk;
const KVCache = trunk_mod.KVCache;
/// DFlash2 is opt-in on a Qwen pack that ships a block drafter.
pub const kinds = [_]spec_types.Kind{ .mtp, .dflash2 };
pub const head_kind: spec_types.Kind = .mtp;

/// Flash-Next verifies a DFlash2 block by rows that cost expert bytes, so the round picks its rows.
pub const dflash_adaptive_rows = true;

/// Verify forward ms by rows (index = rows, 0 unused) on an M5 Max, Qwen3.8-Flash-Next-SushiTrellisQ-2.75, kv8:
/// the decode meter's mean over 1K and 8K context, two boots each. Rows past 8 continue at the 2..8 slope.
pub const dflash_verify_ms = [_]f32{ 0, 17.22, 20.38, 22.37, 25.07, 27.46, 30.78, 34.53, 37.37 };
/// What a DFlash2 round pays however many rows it verifies: the drafter, head/selector, accept and append.
pub const dflash_fixed_ms: f32 = 4.0;
pub const dflash_cost_ladder: dflash_policy.CostLadder = .{
    .verify_ms = &dflash_verify_ms,
    .fixed_ms = dflash_fixed_ms,
};

/// Chains of several requests build in one head forward.
pub const batches_head_rows = true;

/// The head and its history live on the Trunk (`qwen4_mtp`, module-owned, so single-flight); row r of the
/// history is (pre-mixer stream at position r, token r+1), query position r+1.
pub const Head = *Trunk;

/// This arch's head for a loaded model: the in-checkpoint head, when MTP is on and the pack ships one.
pub fn headOf(xfm: *Trunk, mtp_enabled: bool, _: ?*anyopaque) ?Head {
    return if (mtp_enabled and xfm.arch_state.qwen4.mtp != null) xfm else null;
}

const qwen4_mtp_batch = @import("qwen4_mtp_batch.zig");

pub fn forwardBatchedStep(
    _: Head,
    target: *Trunk,
    caches: []const *const Cache,
    rows: []const spec_types.MtpBatchRowView,
    step_idx: u32,
    to: u32,
    want: mtp_mod.StepWant,
    outs: []mtp_mod.StepOut,
) !void {
    var states: [trunk_mod.MAX_BATCH_ROWS]*qwen4_mtp.Qwen4MtpState = undefined;
    if (caches.len > states.len) return error.MtpBatchTooWide;
    if (caches.len != rows.len or caches.len != outs.len) return error.MtpBatchLengthMismatch;
    for (caches, states[0..caches.len]) |c, *dst| dst.* = c.batchState();
    return qwen4_mtp_batch.forwardStep(target, states[0..caches.len], rows, step_idx, to, want, outs);
}

pub fn draftSelectBatched(_: Head, target: *Trunk, stacked_x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array) !mlx.mlx_array {
    return qwen4_mtp.qwen4DraftSelectBatched(target, stacked_x, suppress_mask);
}

/// The in-checkpoint head plus this request's own half of it.
pub const Cache = struct {
    t: *Trunk,
    st: *qwen4_mtp.Qwen4MtpState,
    allocator: std.mem.Allocator,

    /// Installs this request's state on the head.
    pub fn activate(self: *const Cache) void {
        qwen4_mtp.qwen4MtpActivate(self.t, self.st);
    }

    pub fn batchState(self: *const Cache) *qwen4_mtp.Qwen4MtpState {
        qwen4_mtp.qwen4MtpRelease(self.t, self.st);
        return self.st;
    }

    pub fn step(self: *const Cache) usize {
        self.activate();
        return self.t.arch_state.qwen4.mtp.?.seq_offset;
    }

    /// The KVCache the prefix cache snapshots; the head's state is not KV-only, so a caller must also carry `head()`.
    /// Null when head persistence is off.
    pub fn kv(self: *const Cache) ?*KVCache {
        self.activate();
        return if (persistEnabled()) &self.t.arch_state.qwen4.mtp.?.cache else null;
    }

    /// The Trunk owning the head; null whenever `kv()` is null.
    pub fn head(self: *const Cache) ?*Trunk {
        self.activate();
        return if (persistEnabled()) self.t else null;
    }

    /// The head's KV and QSA history at the request's reserved rows, billed as `bills.mtpHeadKvBytesPerToken` per reserved token.
    pub fn reserve(self: *const Cache, hold: trunk_mod.Hold, s: mlx.mlx_stream) !void {
        self.activate();
        const m = &self.t.arch_state.qwen4.mtp.?;
        const local_win = localHistoryWindow(self.t, self.t);
        const eff_hold: trunk_mod.Hold = if (local_win) |win| .{
            .reserve = @min(hold.reserve, win.max_tokens),
            .end = @min(hold.end, win.max_tokens),
        } else hold;
        if (self.t.arch_state.qwen4.plans != null) {
            var live = qwen4_mtp.qwen4MtpLiveModule(m);
            try @import("qwen4_store.zig").reserveMtpLive(self.t, &live, @intCast(@max(eff_hold.reserve, eff_hold.end)));
            return;
        }
        const kv_cache = &m.cache;
        if (local_win != null) {
            kv_cache.reserve(@intCast(eff_hold.reserve));
            kv_cache.bound(@intCast(eff_hold.end));
            try kv_cache.growToReservation(s);
        } else if (self.t.arch_state.qwen4.kv_offload != null and self.t.config.indexer_budget > 0) {
            const cap: usize = @min(@as(usize, @intCast(@max(eff_hold.reserve, eff_hold.end))), @as(usize, self.t.config.indexer_budget) + @as(usize, @max(self.t.config.indexer_compress_ratio, 1)));
            kv_cache.reserve(cap);
            kv_cache.bound(cap);
            if (kv_cache.step <= cap) try kv_cache.growToReservation(s);
        } else {
            kv_cache.reserve(@intCast(eff_hold.reserve));
            kv_cache.bound(@intCast(eff_hold.end));
            try kv_cache.growToReservation(s);
        }
        @import("qwen4_qsa_state.zig").reserveQsaHistory((&m.entry)[0..1], eff_hold);
    }

    pub fn truncate(self: *const Cache, len: usize, _: mlx.mlx_stream) !void {
        self.activate();
        try qwen4_mtp.qwen4MtpTruncate(self.t, len);
    }

    /// How far the head's position has drifted from where the next round would read it: a serial block advances the
    /// trunk while the head's `seq_offset` stays put. `off0` is the round's first head row.
    pub fn positionDrift(self: *const Cache, off0: usize) i64 {
        self.activate();
        const m = &(self.t.arch_state.qwen4.mtp orelse return 0);
        return spec_types.headPositionDrift(@intCast(m.pos_base), m.seq_offset, @intCast(off0 + 1));
    }

    /// A forced commit ran plain through the trunk, leaving a hole in the history; the head's positions refuse a
    /// gap, so it starts over.
    pub fn reseedAfterForcedCommit(self: *const Cache) !void {
        self.activate();
        try qwen4_mtp.qwen4MtpReset(self.t);
    }

    pub fn deinit(self: *const Cache) void {
        qwen4_mtp.qwen4MtpRelease(self.t, self.st);
        self.st.deinit();
        self.allocator.destroy(self.st);
    }

    /// Adds this cache's storage, its KV and its state, to a prefill eval batch, so the chunk's graph is freed with
    /// the chunk.
    pub fn appendEvalArrays(self: *const Cache, vec: mlx.mlx_vector_array) void {
        self.activate();
        const m = &self.t.arch_state.qwen4.mtp.?;
        m.cache.appendEvalArrays(vec);
        @import("../ssm_cache.zig").appendEvalArrays(vec, &m.entry);
    }
};

var persist_env: ?bool = null;

/// Only a literal "0" turns head-history persistence off.
pub fn persistFromEnv(raw: ?[]const u8) bool {
    const v = raw orelse return true;
    return !std.mem.eql(u8, v, "0");
}

/// `SUSHI_MTP_HEAD_PERSIST=0`: the head's committed history is neither snapshotted into a prefix-cache entry nor
/// restored from one.
pub fn persistEnabled() bool {
    if (persist_env) |v| return v;
    const raw = std.c.getenv("SUSHI_MTP_HEAD_PERSIST");
    const on = persistFromEnv(if (raw) |r| std.mem.sliceTo(r, 0) else null);
    persist_env = on;
    return on;
}

/// Per-request state swaps onto the module (`Qwen4MtpState`); nothing is shared.
pub fn moduleOwned(_: Head) bool {
    return false;
}

pub fn makeCache(t: Head, allocator: std.mem.Allocator) !Cache {
    const st = try allocator.create(qwen4_mtp.Qwen4MtpState);
    errdefer allocator.destroy(st);
    st.* = try qwen4_mtp.qwen4MtpStateNew(t);
    qwen4_mtp.qwen4MtpActivate(t, st);
    return .{ .t = t, .st = st, .allocator = allocator };
}

/// The head projects only what the caller consumes: this step wants the LAST row (`want_logits`) or no logits at
/// all, never the S-row block.
pub fn forward(t: Head, _: *Trunk, cache: *Cache, id_arr: mlx.mlx_array, hidden: mlx.mlx_array, rope_offset: c_int, want: mtp_mod.StepWant, mrope_ctx: ?mtp_mod.MropeContext, _: ?[]const u32) !mtp_mod.StepOut {
    cache.activate();
    return step(t, id_arr, hidden, rope_offset, want, mrope_ctx);
}

fn step(t: Head, id_arr: mlx.mlx_array, hidden: mlx.mlx_array, rope_offset: c_int, want: mtp_mod.StepWant, mrope_ctx: ?mtp_mod.MropeContext) !mtp_mod.StepOut {
    // `.mixed` is NOT `.none`: a rerank draft still needs the mixer output, which is the vector the lm_head
    // consumes. `hidden_next` is the PRE-mixer stream here and would be a silent shape error there.
    const project: qwen4_mtp.Qwen4MtpProject = switch (want) {
        .logits => .last_row,
        .mixed => .mixed_last_row,
        .none => .none,
    };
    const out = try qwen4_mtp.qwen4MtpForward(t, hidden, id_arr, rope_offset + 1, mrope_ctx, project);
    return .{ .logits = out.logits, .hidden_next = out.stream, .rerank_x = out.mixed };
}

pub fn appendHistory(t: Head, _: *Trunk, cache: *Cache, token_ids: []const u32, hidden: mlx.mlx_array, rope_offset: c_int, mrope_ctx: ?mtp_mod.MropeContext, allocator: std.mem.Allocator) !void {
    const plan_mod = @import("qwen4_plan_exec.zig");
    const store_mod = @import("qwen4_store.zig");
    cache.activate();
    if (t.arch_state.qwen4.plans != null and @import("../tensor/plan/plan_api.zig").session.mode == .off) {
        if (t.arch_state.qwen4.mtp) |*m| {
            var live = qwen4_mtp.qwen4MtpLiveModule(m);
            try store_mod.reserveMtpLive(t, &live, @max(live.cache.end_tokens, live.seq_offset.* + token_ids.len));
        }
    }
    const narrow_max: usize = @intCast(plan_mod.narrowMaxRows(t));
    var ex = try plan_mod.beginExec(t, token_ids.len > narrow_max);
    errdefer plan_mod.abortExec(&ex);
    {
        var ids_buf: [mtp_mod.MAX_DEPTH + 1]i32 = undefined;
        const on_heap = token_ids.len > ids_buf.len;
        const ids_i32 = if (on_heap) try allocator.alloc(i32, token_ids.len) else ids_buf[0..token_ids.len];
        defer if (on_heap) allocator.free(ids_i32);
        for (token_ids, 0..) |tok, i| ids_i32[i] = @intCast(tok);
        const shape = [_]c_int{@intCast(token_ids.len)};
        const id_arr = (try plan_mod.idsInput(t, ids_i32)) orelse try mlx.newData(ids_i32.ptr, &shape, .int32);
        defer _ = mlx.mlx_array_free(id_arr);
        const out = try step(t, id_arr, hidden, rope_offset, .none, mrope_ctx);
        _ = mlx.mlx_array_free(out.hidden_next);
    }
    try plan_mod.endExec(&ex);
}

/// Built lazily on the first ask: `loadQwen4Mtp` runs while the Trunk is still under construction and its
/// lm_head, which the coarse head is a copy of, is not assigned yet.
pub fn canRerankDrafts(t: Head) bool {
    return qwen4_mtp.qwen4DraftRerankReady(t);
}

/// `x` is the MIXER output the target's lm_head consumes, never the pre-mixer `[B,S,hc*H]` stream.
pub fn draftSelect(t: Head, _: *Trunk, x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array) !mlx.mlx_array {
    return qwen4_mtp.qwen4DraftSelect(t, x, suppress_mask);
}

pub fn draftShortlist(t: Head, _: *Trunk, x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array) !?mtp_mod.Shortlist {
    return qwen4_mtp.qwen4DraftShortlist(t, x, suppress_mask);
}

pub fn costSurface(t: Head, _: *const Trunk, kv: trunk_mod.KVQuantConfig) spec_kind.MtpCostSurface {
    return qwen4_cost_profile.qwen4G17CostSurfaceForKv(t, kv);
}

pub fn evSeed(t: Head) ?spec_types.EvSeed {
    const m = if (t.arch_state.qwen4.mtp) |*m| m else return null;
    const a = m.ev_seed_accept orelse return null;
    return .{ .accept = a, .m_lo = m.ev_seed_m_lo };
}

/// A model served with `--no-mtp` has no head to seed.
pub fn setEvSeed(t: Head, accept: [mtp_mod.MAX_DEPTH]f32, m_lo: u32) void {
    if (t.arch_state.qwen4.mtp) |*m| {
        m.ev_seed_accept = accept;
        m.ev_seed_m_lo = m_lo;
    }
}

/// Under SSD KV offload with trunk-only paging (`rt.mtp_layer_ord == null`), the MTP head stays
/// strictly RAM-resident in a local window bounded to `indexer_budget`, priming only the prompt's
/// trailing half-budget during prefill so decode starts warm while leaving half the window before
/// the first reset. All-RAM loads keep full-prompt MTP history unchanged.
pub fn localHistoryWindow(_: Head, target: *const Trunk) ?spec_types.LocalHistoryWindow {
    const rt = target.arch_state.qwen4.kv_offload orelse return null;
    if (rt.mtp_layer_ord != null) return null;
    const budget: usize = if (target.config.indexer_budget > 0) @intCast(target.config.indexer_budget) else 2048;
    return .{ .prompt_prime = budget / 2, .max_tokens = budget };
}

test "MTP head persistence kill switch: only a literal 0 turns it off" {
    try std.testing.expect(persistFromEnv(null));
    try std.testing.expect(persistFromEnv(""));
    try std.testing.expect(persistFromEnv("1"));
    try std.testing.expect(!persistFromEnv("0"));
}

test "qwen4 DFlash2 cost ladder pins measured verify curve and break-even drafts" {
    const c = dflash_cost_ladder.costs();
    try std.testing.expectEqual(@as(f32, 1), c[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.15), c[2], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.37), c[4], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.95), c[8], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 0.42), dflash_cost_ladder.breakEvenDrafts(2), 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 0.69), dflash_cost_ladder.breakEvenDrafts(4), 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.40), dflash_cost_ladder.breakEvenDrafts(8), 0.01);
    try std.testing.expectEqual(@as(u32, 3), dflash_policy.chooseRows(&[_]f32{ 0.4, 0.4, 0.4 }, &c).rows);
}

test "qwen4_drafter: localHistoryWindow engages only under trunk-only SSD KV offload (qwen4_moe + qwen4_exp)" {
    const qwen4_offload = @import("qwen4_offload.zig");
    var rt_local: qwen4_offload.Runtime = undefined;
    rt_local.mtp_layer_ord = null;
    var rt_mtp_off: qwen4_offload.Runtime = undefined;
    rt_mtp_off.mtp_layer_ord = 12;

    for ([_][]const u8{ "qwen4_moe", "qwen4_exp" }) |mt| {
        var xfm: Trunk = undefined;
        xfm.config = .{ .model_type = mt, .indexer_budget = 2048 };
        xfm.arch_state = .{ .qwen4 = .{} };

        // RAM-resident serving keeps full-prompt MTP history.
        try std.testing.expectEqual(@as(?spec_types.LocalHistoryWindow, null), localHistoryWindow(&xfm, &xfm));

        // Trunk-only offload enables local-window MTP bounded to `indexer_budget`.
        xfm.arch_state.qwen4.kv_offload = &rt_local;
        const win = localHistoryWindow(&xfm, &xfm).?;
        try std.testing.expectEqual(@as(usize, 1024), win.prompt_prime);
        try std.testing.expectEqual(@as(usize, 2048), win.max_tokens);

        // Explicit MTP-offloaded runtime (unit test fixture) leaves full history active.
        xfm.arch_state.qwen4.kv_offload = &rt_mtp_off;
        try std.testing.expectEqual(@as(?spec_types.LocalHistoryWindow, null), localHistoryWindow(&xfm, &xfm));
    }
}
