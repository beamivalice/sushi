//! Qwen4 ("D97 Everywhere", Option A) static-bill arena plan state, fixed-ring owners,
//! and execution guards (`beginExec` / `endExec` / `abortExec` / `keep*`).
//!
//! Pure leaf below `qwen4_forward`, `qwen4_mtp`, `qwen4_sample_plan`, `qwen4_encode_plan`,
//! and `qwen4_plan` so forward/MTP/sample/encode paths never import `qwen4_plan.zig`.
const std = @import("std");
const shared_cell = @import("../shared_cell.zig");
const mlx = @import("../tensor.zig");
const core = @import("../tensor/core.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const fixed_ring = plan_host.fixed_ring;
const mtp_mod = @import("../mtp.zig");
const trunk_mod = @import("../trunk.zig");
const qwen4_state = @import("qwen4_state.zig");

const Trunk = trunk_mod.Trunk;
const MAX_BATCH_ROWS = trunk_mod.MAX_BATCH_ROWS;
const Arr = mlx.mlx_array;

pub const max_mtp_joined_slots = qwen4_state.max_mtp_joined_slots;
pub const ids_slots = qwen4_state.ids_slots;
pub const verify_logits_slots = qwen4_state.verify_logits_slots;
pub const hidden_slots = qwen4_state.hidden_slots;
pub const hidden_all_slots = qwen4_state.hidden_all_slots;
pub const capture_layers_slots = qwen4_state.capture_layers_slots;
pub const mtp_stream_slots = qwen4_state.mtp_stream_slots;
pub const draft_tok_slots = qwen4_state.draft_tok_slots;
pub const shortlist_slots = qwen4_state.shortlist_slots;
pub const glue_i32_slots = qwen4_state.glue_i32_slots;
pub const glue_i64_slots = qwen4_state.glue_i64_slots;
pub const glue_u32_slots = qwen4_state.glue_u32_slots;
pub const glue_f32_small_slots = qwen4_state.glue_f32_small_slots;
pub const glue_f32_vocab_slots = qwen4_state.glue_f32_vocab_slots;
pub const glue_f32_verify_slots = qwen4_state.glue_f32_verify_slots;
pub const glue_bf16_small_slots = qwen4_state.glue_bf16_small_slots;
pub const glue_bf16_slots = qwen4_state.glue_bf16_slots;

pub const ArenaHost = qwen4_state.ArenaHost;
pub const BorrowMode = qwen4_state.BorrowMode;
pub const SampleState = qwen4_state.SampleState;
pub const Plans = qwen4_state.Plans;

/// Maximum sequence length routed to the narrow arena for a serial Qwen4 forward or MTP history step.
/// Mirrors `qwen4_plan.record()`, which probes verify rows `2..MAX_DEPTH+1` into `p.narrow` only when
/// `p.has_mtp` (`xfm.arch_state.qwen4.mtp != null`); without MTP, `p.narrow` is sized for 1-row decode
/// (plus joined rows when active), so multi-row forwards (`tok_seq > 1`) must run on the wide arena.
pub fn narrowMaxRows(xfm: *const Trunk) c_int {
    return if (qwen4_state.ofConst(xfm).mtp != null)
        @intCast(@min(mtp_mod.MAX_DEPTH + 1, 17))
    else
        1;
}

/// Active planned `logits_rows` cap during dry recording (`qwen4_plan.recordPass`), mirroring
/// `ex.plans.logits_rows` during live execution so wide `skip_lm_head = false` probes past
/// `logits_rows` slice to last-row logits identically in both dry and live paths.
pub const dry_logits_cap_cell = shared_cell.SharedOwned(.qwen4, ?c_int, "qwen4_dry_logits_cap", null);
pub inline fn dryLogitsCap() *?c_int {
    return dry_logits_cap_cell.get();
}

/// Active Cooler execution guard on `qwen4`: opens `plan_host.dispatch.enterArena` when not already
/// inside a plan/recording session, automatically unwinding the tail alias lease on abort or `endWide` error.
pub const Exec = struct {
    guard: plan_host.dispatch.Guard = .{},
    plans: ?*Plans = null,
    xfm: ?*Trunk = null,
    gemm_scope: ?@import("sushi_trellis").linear.GemmScope = null,
};

pub fn beginExec(xfm: *Trunk, wide: bool) !Exec {
    const p = qwen4_state.ofConst(xfm).plans orelse return .{};
    if (plan.current().mode != .off) return .{};
    const gs = try @import("sushi_trellis").linear.GemmScope.begin();
    errdefer gs.end();
    const kind: plan_host.dispatch.ExecKind = if (wide) .wide else .narrow;
    const guard = try plan_host.dispatch.enterArena(&p.host, kind, 0);
    ownExecCaches(xfm);
    return .{
        .guard = guard,
        .plans = p,
        .xfm = xfm,
        .gemm_scope = gs,
    };
}

/// Logs a narrow or wide arena refusal on `ex` when `core.refused_wide` latched.
pub fn logExecRefusal(ex: *const Exec, rows: usize, at: usize) bool {
    const p = ex.plans orelse return false;
    return plan_host.dispatch.logArenaRefusal("[qwen4-plan]", rows, at, p.region_rows);
}

pub fn ownExecCaches(xfm: *Trunk) void {
    qwen4_state.of(xfm).exec_caches_owned = true;
    xfm.qk_angle_cache_owned = true;
}

pub fn clearExecCaches(xfm: *Trunk) void {
    xfm.clearQkAngleCache();
    xfm.qk_angle_cache_owned = false;
    const qs = qwen4_state.of(xfm);
    qs.qsa_pooled_rope.deinit();
    qs.exec_caches_owned = false;
}

pub fn endExec(ex: *Exec) !void {
    if (!ex.guard.isActive()) return;
    if (ex.xfm) |xfm| clearExecCaches(xfm);
    if (ex.gemm_scope) |gs| {
        gs.end();
        ex.gemm_scope = null;
    }
    try ex.guard.finish();
}

pub fn abortExec(ex: *Exec) void {
    if (!ex.guard.isActive()) return;
    if (ex.xfm) |xfm| clearExecCaches(xfm);
    if (ex.gemm_scope) |gs| {
        gs.end();
        ex.gemm_scope = null;
    }
    ex.guard.deinit();
}

pub fn idsInput(xfm: *Trunk, ids: []const i32) !?Arr {
    const p = qwen4_state.ofConst(xfm).plans orelse return null;
    if (ids.len == 0 or ids.len > @as(usize, @intCast(p.ids_cap))) return null;
    try p.makeIdsBlock(xfm);
    const turn = try pickSoleSlice(&p.ids_fixed, &p.ids_turn, xfm.s);
    const blk_arr = p.ids_fixed[turn].?;
    const host = std.mem.bytesAsSlice(i32, try mlx.engine.hostWritable(blk_arr));
    @memcpy(host[0..ids.len], ids);
    var head = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(head);
    try mlx.check(mlx.mlx_slice(&head, blk_arr, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(ids.len), 1 }, 2, &[_]c_int{ 1, 1 }, 2, xfm.s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, head, &[_]c_int{ 1, @intCast(ids.len) }, 2, xfm.s));
    return out;
}

fn pickSoleSlice(blocks: []?Arr, turn_ptr: *usize, s: mlx.mlx_stream) !usize {
    return fixed_ring.pickSoleSlice(blocks, turn_ptr, s) catch |e| switch (e) {
        error.FixedBlocksHeld => error.Qwen4FixedBlocksHeld,
        else => e,
    };
}

/// Copies a live transient tensor into a sole slot of a multi-slot fixed ring bank.
pub fn keepInFixedSlice(blocks: []?Arr, turn_ptr: *usize, arr: *Arr, min_cap: c_int, s: mlx.mlx_stream) !void {
    return fixed_ring.keepSlice(blocks, turn_ptr, arr, min_cap, s) catch |e| switch (e) {
        error.FixedBlocksHeld => error.Qwen4FixedBlocksHeld,
        else => e,
    };
}

/// Copies a live transient tensor into the matching pre-allocated fixed ring owner so it outlives `endNarrow`/`endWide`.
pub fn keepInFixed(blocks: *[2]?Arr, turn_ptr: *u1, arr: *Arr, min_cap: c_int, s: mlx.mlx_stream) !void {
    return fixed_ring.keepPair(blocks, turn_ptr, arr, min_cap, s) catch |e| switch (e) {
        error.FixedBlocksHeld => error.Qwen4FixedBlocksHeld,
        else => e,
    };
}

fn keepInFixedMatrix(
    comptime cols: usize,
    comptime Turn: type,
    rows: *[MAX_BATCH_ROWS][cols]?Arr,
    turns: *[MAX_BATCH_ROWS]Turn,
    preferred_row: usize,
    arr: *Arr,
    s: mlx.mlx_stream,
) !void {
    if (arr.ctx == null) return;
    if (!mlx.engine.isOurs(arr.*)) return;
    const n = std.math.cast(c_int, mlx.mlx_array_size(arr.*)) orelse return error.TensorShape;
    const dt = mlx.mlx_array_dtype(arr.*);
    const sealed = core.poolGate() != .open or plan.arenaActive();
    const start_row = preferred_row % MAX_BATCH_ROWS;

    // Pass 1: reuse any sole pre-allocated slot across all rows (starting at `preferred_row` so
    // batched MTP row `i` hits its own row in O(1) while concurrent solo MTP rows spill cleanly
    // across all pre-allocated `mtp_rows` without ever touching a closed pool).
    for (0..MAX_BATCH_ROWS) |row_off| {
        const ri = (start_row + row_off) % MAX_BATCH_ROWS;
        const first: usize = @as(usize, turns[ri]) % cols;
        for (0..cols) |col_off| {
            const ci = (first + col_off) % cols;
            const b = rows[ri][ci] orelse continue;
            if (sealed) {
                const bsh = mlx.getShape(b);
                if (mlx.mlx_array_dtype(b) != dt or bsh.len != 2 or bsh[1] != 1 or bsh[0] < n) continue;
            }
            if (!mlx.engine.isOurs(b) or try mlx.engine.sole(b)) {
                turns[ri] = @intCast((ci + 1) % cols);
                const cur_cap = @max(mlx.getShape(b)[0], @max(@as(c_int, 1), n));
                const fixed = fixed_ring.storeFixed(&rows[ri][ci], arr.*, cur_cap, s) catch |e| switch (e) {
                    error.FixedBlocksHeld => return error.Qwen4FixedBlocksHeld,
                    else => return e,
                };
                _ = mlx.mlx_array_free(arr.*);
                arr.* = fixed;
                return;
            }
        }
    }

    // Pass 2: under an open pool outside any active arena (dry probes / unsealed tests), populate the
    // first `null` slot starting at `preferred_row`. Sealed pools and active arenas strictly refuse `null` slots.
    if (core.poolGate() == .open and !plan.arenaActive()) {
        for (0..MAX_BATCH_ROWS) |row_off| {
            const ri = (start_row + row_off) % MAX_BATCH_ROWS;
            const first: usize = @as(usize, turns[ri]) % cols;
            for (0..cols) |col_off| {
                const ci = (first + col_off) % cols;
                if (rows[ri][ci] == null) {
                    turns[ri] = @intCast((ci + 1) % cols);
                    const fixed = fixed_ring.storeFixed(&rows[ri][ci], arr.*, @max(@as(c_int, 1), n), s) catch |e| switch (e) {
                        error.FixedBlocksHeld => return error.Qwen4FixedBlocksHeld,
                        else => return e,
                    };
                    _ = mlx.mlx_array_free(arr.*);
                    arr.* = fixed;
                    return;
                }
            }
        }
    }

    return error.Qwen4FixedBlocksHeld;
}

/// Copies a live MTP stream tensor into a sole slot of `p.mtp_stream_fixed`, preferring `preferred_row`
/// and spilling across all pre-allocated MTP rows so concurrent solo MTP slots never contend on row 0 alone.
pub fn keepMtpStream(p: *Plans, preferred_row: usize, arr: *Arr, s: mlx.mlx_stream) !void {
    return keepInFixedMatrix(mtp_stream_slots, usize, &p.mtp_stream_fixed, &p.mtp_stream_turn, preferred_row, arr, s);
}

/// Copies a live MTP rerank-mixed tensor into a sole slot of `p.mtp_mixed_fixed`, preferring `preferred_row`
/// and spilling across all pre-allocated MTP rows.
pub fn keepMtpMixed(p: *Plans, preferred_row: usize, arr: *Arr, s: mlx.mlx_stream) !void {
    return keepInFixedMatrix(4, usize, &p.mtp_mixed_fixed, &p.mtp_mixed_turn, preferred_row, arr, s);
}

/// Copies a live MTP logits tensor into a sole slot of `p.mtp_logits_fixed`, preferring `preferred_row`
/// and spilling across all pre-allocated MTP rows.
pub fn keepMtpLogits(p: *Plans, preferred_row: usize, arr: *Arr, s: mlx.mlx_stream) !void {
    return keepInFixedMatrix(2, u1, &p.mtp_logits_fixed, &p.mtp_logits_turn, preferred_row, arr, s);
}

/// Copies a live transient tensor into a single pre-allocated fixed ring slot so it outlives `endWide`.
pub fn keepInFixedOne(slot: *?Arr, arr: *Arr, min_cap: c_int, s: mlx.mlx_stream) !void {
    return fixed_ring.keepOne(slot, arr, min_cap, s) catch |e| switch (e) {
        error.FixedBlocksHeld => error.Qwen4FixedBlocksHeld,
        else => e,
    };
}

/// Retains a `ctx.capture_layers` slice (tap / `cl.input`) into `p.capture_layers_fixed`
/// before `endExec` so arena-backed layer captures never escape with `error.PlanEscape` and an
/// oversized capture never reallocates a ring slot inside the active scratch arena.
pub fn keepCaptureLayer(xfm: *Trunk, p: *Plans, arr: *Arr) !void {
    if (arr.ctx == null) return;
    const s = xfm.s;
    if (!mlx.engine.isOurs(arr.*)) return;
    const dt = mlx.mlx_array_dtype(arr.*);
    if (dt != .bfloat16) {
        try keepGlue(xfm, arr);
        return;
    }
    const n_usize = mlx.mlx_array_size(arr.*);
    if (n_usize > std.math.maxInt(c_int)) return error.TensorShape;
    const n: c_int = @intCast(n_usize);
    const idx = try pickSoleSlice(&p.capture_layers_fixed, &p.capture_layers_turn, s);
    const slot = &p.capture_layers_fixed[idx];
    const fits = if (slot.*) |b| blk: {
        const bsh = mlx.getShape(b);
        break :blk mlx.mlx_array_dtype(b) == dt and bsh.len == 2 and bsh[1] == 1 and bsh[0] >= n;
    } else false;
    if (!fits) {
        if (core.poolGate() != .open or plan.arenaActive()) return error.Qwen4FixedBlocksHeld;
        const wide = core.widePhase();
        defer wide.end();
        fixed_ring.ensureCap(slot, n, dt, s) catch |e| switch (e) {
            error.FixedBlocksHeld => return error.Qwen4FixedBlocksHeld,
            else => return e,
        };
    }
    const kept = fixed_ring.storeFixed(slot, arr.*, 1, s) catch |e| switch (e) {
        error.FixedBlocksHeld => return error.Qwen4FixedBlocksHeld,
        else => return e,
    };
    _ = mlx.mlx_array_free(arr.*);
    arr.* = kept;
}

/// Keeps a generic glue result from `mtp_round.zig` / `qwen4_mtp_batch.zig` inside `Plans` fixed ring banks.
pub fn keepGlue(xfm: *Trunk, arr: *Arr) !void {
    if (arr.ctx == null) return;
    const p = qwen4_state.ofConst(xfm).plans orelse return;
    if (!mlx.engine.isOurs(arr.*)) return;
    const dt = mlx.mlx_array_dtype(arr.*);
    const n: c_int = @intCast(mlx.mlx_array_size(arr.*));
    const s = xfm.s;
    const bank: struct { slice: []?Arr, turn: *usize } = switch (dt) {
        .int32 => .{ .slice = &p.glue_i32, .turn = &p.glue_i32_turn },
        .int64 => .{ .slice = &p.glue_i64, .turn = &p.glue_i64_turn },
        .uint32 => .{ .slice = &p.glue_u32, .turn = &p.glue_u32_turn },
        .bfloat16 => blk: {
            if (p.glue_bf16_small[0]) |b| if (n <= mlx.getShape(b)[0]) break :blk .{ .slice = &p.glue_bf16_small, .turn = &p.glue_bf16_small_turn };
            if (p.glue_bf16[0]) |b| if (n <= mlx.getShape(b)[0]) break :blk .{ .slice = &p.glue_bf16, .turn = &p.glue_bf16_turn };
            if (p.decode_logits_fixed[0]) |b| if (n <= mlx.getShape(b)[0]) break :blk .{ .slice = &p.decode_logits_fixed, .turn = &p.decode_logits_turn };
            break :blk .{ .slice = &p.verify_logits_fixed, .turn = &p.verify_logits_turn };
        },
        .float32 => blk: {
            const fsmall_cap: c_int = if (p.glue_f32_small[0]) |b| mlx.getShape(b)[0] else @intCast(@max(MAX_BATCH_ROWS * 16, 128));
            if (n <= fsmall_cap) break :blk .{ .slice = &p.glue_f32_small, .turn = &p.glue_f32_small_turn };
            if (p.glue_f32_vocab[0]) |b| if (n <= mlx.getShape(b)[0]) break :blk .{ .slice = &p.glue_f32_vocab, .turn = &p.glue_f32_vocab_turn };
            break :blk .{ .slice = &p.glue_f32_verify, .turn = &p.glue_f32_verify_turn };
        },
        else => return error.Qwen4GlueUnsupportedDtype,
    };
    try keepInFixedSlice(bank.slice, bank.turn, arr, 1, s);
}

/// Keeps a `Shortlist` emitted by `qwen4DraftShortlist` / `qwen4DraftShortlistsBatched` outside the arena.
pub fn keepShortlist(xfm: *Trunk, sl: *mtp_mod.Shortlist) !void {
    const p = qwen4_state.ofConst(xfm).plans orelse return;
    const s = xfm.s;
    const n = p.shortlist_idx_fixed.len;
    const first = p.shortlist_turn % n;
    var chosen: ?usize = null;
    const open = core.poolGate() == .open and !plan.arenaActive();
    for (0..n) |off| {
        const idx = (first + off) % n;
        const idx_ok = if (p.shortlist_idx_fixed[idx]) |b| (!mlx.engine.isOurs(b) or try mlx.engine.sole(b)) else open;
        const lp_ok = if (p.shortlist_lp_fixed[idx]) |b| (!mlx.engine.isOurs(b) or try mlx.engine.sole(b)) else open;
        if (idx_ok and lp_ok) {
            chosen = idx;
            break;
        }
    }
    const idx_slot = chosen orelse return error.Qwen4FixedBlocksHeld;
    p.shortlist_turn = (idx_slot + 1) % n;
    if (sl.cands.ctx != null and mlx.engine.isOurs(sl.cands)) {
        const cap = if (p.shortlist_idx_fixed[idx_slot]) |b| mlx.getShape(b)[0] else @as(c_int, @intCast(mlx.mlx_array_size(sl.cands)));
        try keepInFixedOne(&p.shortlist_idx_fixed[idx_slot], &sl.cands, cap, s);
    }
    if (sl.exact.ctx != null and mlx.engine.isOurs(sl.exact)) {
        const cap = if (p.shortlist_lp_fixed[idx_slot]) |b| mlx.getShape(b)[0] else @as(c_int, @intCast(mlx.mlx_array_size(sl.exact)));
        try keepInFixedOne(&p.shortlist_lp_fixed[idx_slot], &sl.exact, cap, s);
    }
}
