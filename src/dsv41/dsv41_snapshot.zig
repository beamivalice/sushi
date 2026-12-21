//! DeepSeek-V4.1-Flash prefix-cache restore points, rollback, and TP state pack/unpack.
//!
//! Tier-3 orchestrator of the `src/dsv41/` model split: imports `dsv41_model.zig` and lower leaves;
//! never imported by `dsv41_weights`, `dsv41_mla`, `dsv41_moe`, or `dsv41_model`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const mlx_pages = @import("../mlx_pages.zig");
const sc_mod = @import("dsv41_scope.zig");
const store_mod = @import("dsv41_store.zig");
const moe_mod = @import("dsv41_moe.zig");
const dsv41_model = @import("dsv41_model.zig");
const dsv41_offload = @import("dsv41_offload.zig");
const core = @import("../tensor/core.zig");

const A = sc_mod.A;
const S = sc_mod.S;
const none = sc_mod.none;
const dim = sc_mod.dim;
const ci = sc_mod.ci;

const Rows = store_mod.Rows;
const State = store_mod.State;
const Slot = store_mod.Slot;
const present = store_mod.present;
const Model = dsv41_model.Model;

/// Host row-piece byte widths of an offloaded `ls.comp` store: packed FP4 codes + scales
/// (mirroring `Rows.growTo`'s packed shapes); unpacked stores use the row's own dtype width.
fn offloadRowWidths(r: Rows, layout: dsv41_offload.SlabLayout) struct { codes: usize, scales: usize } {
    if (r.pack != null) return .{ .codes = layout.codes_bytes, .scales = layout.scales_bytes };
    const item: usize = @intCast(@import("../tensor/core.zig").itemSize(r.dtype));
    return .{ .codes = r.width * item, .scales = 0 };
}

fn offloadOrd(m: *const Model, li: usize) ?u8 {
    return dsv41_offload.kvSourceOrdinal(&m.cfg, li);
}

/// Host bytes of `arr` (a checkpoint slot array) routed to `dst`, or a mismatch.
fn hostBytesOf(arr: A, dst: []u8) !void {
    if (dst.len == 0) return;
    if (!present(arr)) return error.Dsv41CheckpointMismatch;
    const raw = try mlx.engine.hostWritable(arr);
    if (raw.len < dst.len) return error.Dsv41CheckpointMismatch;
    @memcpy(dst, raw[0..dst.len]);
}

/// Slots a restore point holds: per layer the window ring with the open pooling group, then the compressed and
/// index rows; then one per DSpark stage window.
pub fn slotCount(m: *const Model) usize {
    return store_mod.slotCountFor(&m.cfg, m.dspark != null);
}

/// The request's state at `st.n` as owned copies in `out` (`slotCount` nil slots); frees them on a failure.
pub fn captureState(m: *Model, out: []Slot) !void {
    return captureInto(m, out, false, false);
}

/// `captureState` omitting offloaded `ls.comp` rows (which ride `.kvp` sidecars on a `kvp_required` SSD tier),
/// while still copying non-offloaded arrays so the checkpoint owns its rows across subsequent forwards.
pub fn captureStateOmittingOffloadComp(m: *Model, out: []Slot) !void {
    return captureInto(m, out, false, true);
}

/// `captureState` whose compressed rows and index keys are views of the request's own rows: no copy, so the caller
/// must drop them before the next forward appends, or that append copies the whole store.
pub fn captureStateShared(m: *Model, out: []Slot) !void {
    return captureInto(m, out, true, true);
}

fn captureInto(m: *Model, out: []Slot, share: bool, omit_offload_comp: bool) !void {
    // A resident state-only chunk returns with its last layers in flight.
    try moe_mod.pipeDrain(m.pipeCtx());
    const st = try dsv41_model.ensureState(m);
    if (st.verify != null) return error.Dsv41VerifyOpen;
    if (out.len != slotCount(m)) return error.Dsv41CheckpointMismatch;
    errdefer for (out) |*sl| freeSlot(sl);
    const s = dsv41_model.stateStream(m);
    const host = mlx.engine.enter(s);
    defer host.end();
    const copy_small = !(mlx.engine.isStream(s) and share);
    const owned = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned) |o| o.end();
    if (mlx.engine.isStream(s) and !share) {
        // The copies are the pool's and outlive the last forward's cap: the pool is told of each first.
        const lens = try m.gpa.alloc(usize, 7 * st.layers.len + st.ds.len);
        defer m.gpa.free(lens);
        @memset(lens, 0);
        for (st.layers, 0..) |*ls, li| {
            const of = lens[7 * li ..][0..7];
            of[0] = store_mod.rowBytes(ls.win.buf.array, ls.win.cap);
            of[1] = store_mod.rowBytes(ls.pend_kv, store_mod.rowsOf(ls.pend_kv));
            of[2] = store_mod.rowBytes(ls.pend_gate, store_mod.rowsOf(ls.pend_gate));
            for ([_]?Rows{ ls.comp, ls.idx_k }, 0..) |rows, k| if (rows) |r| {
                if (k == 0 and st.offload_rt != null) {
                    if (omit_offload_comp) continue;
                    // `ls.comp` lives in the slab pool, not a Cooler pool array: no room ask.
                    const w = offloadRowWidths(r, st.offload_rt.?.layout);
                    of[3] = r.used * w.codes;
                    of[4] = r.used * w.scales;
                    continue;
                }
                of[3 + 2 * k] = store_mod.rowBytes(r.buf.array, r.used);
                of[4 + 2 * k] = store_mod.rowBytes(r.sbuf.array, r.used);
            };
        }
        for (st.ds, 0..) |r, si| lens[7 * st.layers.len + si] = store_mod.rowBytes(r.buf.array, r.cap);
        mlx.engine.room(lens);
    }
    const evals = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(evals);
    for (st.layers, 0..) |*ls, li| {
        const a = &out[2 * li];
        if (copy_small) {
            a[0] = try store_mod.ownedRows(ls.win.buf.array, ls.win.cap, s);
            a[1] = try store_mod.ownedRows(ls.pend_kv, store_mod.rowsOf(ls.pend_kv), s);
            a[2] = try store_mod.ownedRows(ls.pend_gate, store_mod.rowsOf(ls.pend_gate), s);
        } else {
            try store_mod.shareInto(&a[0], ls.win.buf.array);
            try store_mod.shareInto(&a[1], ls.pend_kv);
            try store_mod.shareInto(&a[2], ls.pend_gate);
        }
        const b = &out[2 * li + 1];
        // Disk-bound capture (`omit_offload_comp`): an offloaded `ls.comp` rides the .kvp sidecar, so it
        // stays absent here (no host copy); the RAM-only owned path still reads rows host-side.
        if (ls.comp) |r| {
            if (omit_offload_comp and st.offload_rt != null) {
                // skipped: b[0]/b[1] stay none
            } else if (st.offload_rt) |rt| blk: {
                if (r.used == 0) break :blk;
                const ord = offloadOrd(m, li) orelse break :blk;
                const slot = if (core.dryOn()) 0 else (try st.ensureOffloadSlot()) orelse break :blk;
                const w = offloadRowWidths(r, rt.layout);
                const gpa = m.gpa;
                const codes_buf = try gpa.alloc(u8, r.used * w.codes);
                defer gpa.free(codes_buf);
                const scales_buf: []u8 = if (w.scales > 0) try gpa.alloc(u8, r.used * w.scales) else &.{};
                defer if (scales_buf.len > 0) gpa.free(scales_buf);
                try rt.readRowsHost(slot, ord, r.used, codes_buf, scales_buf);
                b[0] = try mlx.newData(codes_buf.ptr, &.{ ci(r.used), ci(w.codes) }, .uint8);
                if (w.scales > 0) {
                    b[1] = try mlx.newData(scales_buf.ptr, &.{ ci(r.used), ci(w.scales) }, .uint8);
                }
            } else {
                b[0] = try if (share) store_mod.headRows(r.buf.array, r.used, s) else store_mod.ownedRows(r.buf.array, r.used, s);
                b[1] = try if (share) store_mod.headRows(r.sbuf.array, r.used, s) else store_mod.ownedRows(r.sbuf.array, r.used, s);
            }
        }
        if (ls.idx_k) |r| {
            b[2] = try if (share) store_mod.headRows(r.buf.array, r.used, s) else store_mod.ownedRows(r.buf.array, r.used, s);
            b[3] = try if (share) store_mod.headRows(r.sbuf.array, r.used, s) else store_mod.ownedRows(r.sbuf.array, r.used, s);
        }
    }
    for (st.ds, 0..) |r, si| {
        if (copy_small) {
            out[2 * st.layers.len + si][0] = try store_mod.ownedRows(r.buf.array, r.cap, s);
        } else {
            try store_mod.shareInto(&out[2 * st.layers.len + si][0], r.buf.array);
        }
    }
    for (out) |sl| for (sl) |x| if (x.ctx != null) try mlx.check(mlx.mlx_vector_array_append_value(evals, x));
    try mlx.check(mlx.mlx_eval(evals));
}

pub fn freeSlot(sl: *Slot) void {
    for (sl) |*x| {
        if (x.ctx != null) _ = mlx.mlx_array_free(x.*);
        x.* = none;
    }
}

fn restoreRows(r: *Rows, buf: A, sbuf: A, want: usize, s: S, on_engine: bool) !void {
    const used: usize = if (present(buf)) dim(buf, 0) else 0;
    if (used != want or (r.pack != null and used > 0 and !present(sbuf))) return error.Dsv41CheckpointMismatch;
    if (used == 0) return;
    if (on_engine) {
        try r.reserveFor(@max(r.goal, used), s);
        const next0 = blk: {
            var up0 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(up0);
            break :blk try r.buf.write(&up0, buf, &.{ 0, 0 }, &.{ ci(used), ci(dim(buf, 1)) }, s);
        };
        _ = mlx.mlx_array_free(r.buf.array);
        r.buf = next0;
        try next0.landed(s);
        if (r.pack != null) {
            const next1 = blk: {
                var up1 = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(up1);
                break :blk try r.sbuf.write(&up1, sbuf, &.{ 0, 0 }, &.{ ci(used), ci(dim(sbuf, 1)) }, s);
            };
            _ = mlx.mlx_array_free(r.sbuf.array);
            r.sbuf = next1;
            try next1.landed(s);
        }
        r.used = used;
        return;
    }
    try store_mod.shareBuf(&r.buf, buf, .paged);
    try store_mod.shareBuf(&r.sbuf, sbuf, .paged);
    r.used = used;
    r.cap = used;
}

/// Makes the request's state the restore point `slots` at position `n`, over the first `n` of the request's
/// token ids (the Engram history). A failure leaves the state reset.
pub fn restoreState(m: *Model, slots: []const Slot, n: usize, ids: []const u32) !void {
    return restoreStateWithDspark(m, slots, m.dspark != null, n, ids);
}

/// Like `restoreState`, allowing checkpoints captured under any `(dspark, verify_slack)` combination:
/// remaps live trunk window rows `[n - min(n, window), n)` across `window` <-> `window + ring_slack` and ignores/zeroes
/// optional DSpark stage rings so trunk state is 100% bit-exact.
pub fn restoreStateWithDspark(m: *Model, slots: []const Slot, saved_has_ds: bool, n: usize, ids: []const u32) !void {
    try moe_mod.pipeDrain(m.pipeCtx());
    const expected_slots = store_mod.slotCountFor(&m.cfg, saved_has_ds);
    if (slots.len != expected_slots or ids.len < n) return error.Dsv41CheckpointMismatch;
    const s = dsv41_model.stateStream(m);
    const owned = if (m.onEngine()) mlx.engine.widePhase() else null;
    defer if (owned) |o| o.end();
    errdefer dsv41_model.resetState(m);
    const st = if (m.onEngine()) blk: {
        const cur = try dsv41_model.ensureState(m);
        try store_mod.emptyForRestoreWith(cur, &m.cfg, m.act, m.dspark != null, m.hasVerifySlack(), true, @max(n, cur.reach), s);
        break :blk cur;
    } else blk: {
        dsv41_model.resetState(m);
        break :blk try dsv41_model.ensureState(m);
    };
    if (m.bound) |r| if (m.logits_fixed[0] != null) try m.makeRequestLogits(r);
    const expected_win_cap: usize = if (st.layers.len > 0) blk: {
        const a0 = slots[0][0];
        if (!present(a0)) return error.Dsv41CheckpointMismatch;
        const w0 = dim(a0, 0);
        if (w0 != m.cfg.window and w0 != m.cfg.window + store_mod.ring_slack) return error.Dsv41CheckpointMismatch;
        if (saved_has_ds and w0 != m.cfg.window + store_mod.ring_slack) return error.Dsv41CheckpointMismatch;
        break :blk w0;
    } else m.cfg.window;
    for (st.layers, 0..) |*ls, li| {
        const a = slots[2 * li];
        const b = slots[2 * li + 1];
        if (!present(a[0]) or dim(a[0], 0) != expected_win_cap) return error.Dsv41CheckpointMismatch;
        if (expected_win_cap == ls.win.cap) {
            if (m.onEngine()) {
                try ls.win.writeAll(a[0], s);
                ls.win.dt = mlx.mlx_array_dtype(a[0]);
            } else {
                try store_mod.shareBuf(&ls.win.buf, a[0], .ring);
                ls.win.dt = mlx.mlx_array_dtype(a[0]);
            }
        } else {
            const src_dt = mlx.mlx_array_dtype(a[0]);
            ls.win.dt = src_dt;
            if (m.onEngine()) {
                @memset(try mlx.engine.hostWritable(ls.win.buf.array), 0);
            }
            const src_ring: store_mod.Ring = .{
                .buf = mlx_pages.InPlace.adopt(a[0], .ring),
                .cap = expected_win_cap,
                .width = ls.win.width,
                .dt = src_dt,
            };
            try ls.win.copyRowsFrom(&src_ring, 0, n, s);
        }
        if (m.onEngine()) {
            const r = m.ratio(li);
            if (m.cfg.isKvSource(li) and r > 1) {
                if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
                if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
                ls.pend_kv = none;
                ls.pend_gate = none;
                if (present(a[1])) {
                    try store_mod.writeFixed(&ls.pend_kv_buf, a[1], &.{ ci(r - 1), ci(m.cfg.head_dim) }, s);
                    ls.pend_kv = try store_mod.headRows(ls.pend_kv_buf.?, store_mod.rowsOf(a[1]), s);
                }
                if (present(a[2])) {
                    try store_mod.writeFixed(&ls.pend_gate_buf, a[2], &.{ ci(r - 1), ci(m.cfg.head_dim) }, s);
                    ls.pend_gate = try store_mod.headRows(ls.pend_gate_buf.?, store_mod.rowsOf(a[2]), s);
                }
            }
        } else {
            try store_mod.shareInto(&ls.pend_kv, a[1]);
            try store_mod.shareInto(&ls.pend_gate, a[2]);
        }
        const r = m.ratio(li);
        if (ls.comp) |*rows| {
            const want: usize = n / r;
            var restored = false;
            if (st.offload_rt) |rt| if (offloadOrd(m, li)) |ord| {
                const slot = if (core.dryOn()) 0 else (try st.ensureOffloadSlot()) orelse return error.Dsv41CheckpointMismatch;
                const w = offloadRowWidths(rows.*, rt.layout);
                const used: usize = if (present(b[0])) dim(b[0], 0) else 0;
                if (used == 0 and want > 0) {
                    // DiskTier `.kvp` sidecar checkpoint: safetensors intentionally omits `ls.comp`
                    // (1D placeholder); caller (`restoreDiskFallback`) restores the offload slot from `.kvp`.
                    rows.used = want;
                    restored = true;
                } else {
                    if (used != want) return error.Dsv41CheckpointMismatch;
                    if (want > 0) {
                        const gpa = m.gpa;
                        const codes_bytes = try gpa.alloc(u8, want * w.codes);
                        defer gpa.free(codes_bytes);
                        const scales_bytes: []u8 = if (w.scales > 0) try gpa.alloc(u8, want * w.scales) else &.{};
                        defer if (scales_bytes.len > 0) gpa.free(scales_bytes);
                        try hostBytesOf(b[0], codes_bytes);
                        if (w.scales > 0) try hostBytesOf(b[1], scales_bytes);
                        try rt.writeRowsHost(slot, ord, want, codes_bytes, scales_bytes);
                    } else {
                        try rt.writeRowsHost(slot, ord, 0, &.{}, &.{});
                    }
                    rows.used = want;
                    restored = true;
                }
            };
            if (!restored) try restoreRows(rows, b[0], b[1], want, s, m.onEngine());
        }
        if (ls.idx_k) |*rows| try restoreRows(rows, b[2], b[3], n / r, s, m.onEngine());
    }
    if (saved_has_ds) {
        for (st.ds, 0..) |*ring, si| {
            const a = slots[2 * st.layers.len + si][0];
            if (!present(a) or dim(a, 0) != ring.cap) return error.Dsv41CheckpointMismatch;
            if (m.onEngine()) try ring.writeAll(a, s) else try store_mod.shareBuf(&ring.buf, a, .ring);
        }
    } else if (m.onEngine()) {
        for (st.ds) |*ring| @memset(try mlx.engine.hostWritable(ring.buf.array), 0);
    }
    st.n = n;
    st.tp_sync_needed = true;
    if (m.hash != null) {
        try st.hist.ensureTotalCapacity(m.gpa, n);
        for (ids[0..n]) |t| st.hist.appendAssumeCapacity(m.compressedId(t));
    }
}

/// Readies the request's state for `DiskTier.beginPoint` at `pos` tokens (`dsv41_store.emptyForRestore`), zero pool asks.
pub fn restoreBegin(m: *Model, pos: usize) !void {
    try moe_mod.pipeDrain(m.pipeCtx());
    if (!m.onEngine()) return error.Dsv41RestoreOffEngine;
    const st = try dsv41_model.ensureState(m);
    try store_mod.emptyForRestoreWith(st, &m.cfg, m.act, m.dspark != null, m.hasVerifySlack(), true, pos, dsv41_model.stateStream(m));
    if (m.bound) |r| if (m.logits_fixed[0] != null) try m.makeRequestLogits(r);
}

pub fn restoreDest(m: *Model, snap_li: usize, field: u1, row: usize, dtype: mlx.mlx_dtype, shape: []const c_int) ![]u8 {
    const st = try dsv41_model.ensureState(m);
    return store_mod.restoreDest(st, &m.cfg, snap_li, field, row, dtype, shape);
}

pub fn restoreEnd(m: *Model, pos: usize, ids: []const u32, counts: []const [2]usize) !void {
    const st = try dsv41_model.ensureState(m);
    errdefer dsv41_model.resetState(m);
    const Ctx = struct {
        m: *const Model,
        fn map(ctx: @This(), t: u32) u32 {
            return ctx.m.compressedId(t);
        }
    };
    try store_mod.restoreEnd(st, &m.cfg, m.hash != null, Ctx{ .m = m }, Ctx.map, pos, ids, counts, dsv41_model.stateStream(m));
    st.tp_sync_needed = true;
}

fn appendHostBytes(gpa: std.mem.Allocator, out: *std.ArrayList(u8), arr: A, nbytes: usize) !void {
    if (nbytes == 0) return;
    const raw = try mlx.engine.hostWritable(arr);
    if (raw.len < nbytes) return error.Dsv41CheckpointMismatch;
    try out.appendSlice(gpa, raw[0..nbytes]);
}

fn copyHostBytes(dst_arr: A, src: []const u8, at: *usize, nbytes: usize) !void {
    if (nbytes == 0) return;
    if (at.* + nbytes > src.len) return error.Dsv41CheckpointMismatch;
    const raw = try mlx.engine.hostWritable(dst_arr);
    if (raw.len < nbytes) return error.Dsv41CheckpointMismatch;
    @memcpy(raw[0..nbytes], src[at.*..][0..nbytes]);
    at.* += nbytes;
}

fn appendRing(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ring: store_mod.Ring, pos: usize, scrub: bool) !void {
    const size = store_mod.arrayBytes(ring.buf.array);
    const used = if (scrub and pos < ring.cap) store_mod.rowBytes(ring.buf.array, pos) else size;
    try appendHostBytes(gpa, out, ring.buf.array, used);
    try out.appendNTimes(gpa, 0, size - used);
}

/// Packs Rank 0's restored/rolled-back Cooler `State` into a flat host byte buffer for TP broadcast.
/// Caller frees the returned slice with `gpa`.
pub fn packRestoredState(gpa: std.mem.Allocator, m: *Model, st: *const State) ![]u8 {
    return packState(gpa, m, st, false);
}

pub fn packState(gpa: std.mem.Allocator, m: *Model, st: *const State, scrub: bool) ![]u8 {
    if (!m.onEngine()) return error.Dsv41RestoreOffEngine;
    try moe_mod.pipeDrain(m.pipeCtx());
    try mlx.engine.submit();
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    const pos = st.n;
    for (st.layers, 0..) |*ls, li| {
        const r = m.cfg.ratios[li];
        const open_want: usize = if (ls.comp != null and r > 1) pos % r else 0;
        const used_rows: usize = if (r > 0) pos / r else 0;
        try appendRing(gpa, &out, ls.win, pos, scrub);
        if (open_want > 0) {
            const kv_src = ls.pend_kv_buf orelse ls.pend_kv;
            const gate_src = ls.pend_gate_buf orelse ls.pend_gate;
            try appendHostBytes(gpa, &out, kv_src, store_mod.rowBytes(kv_src, open_want));
            try appendHostBytes(gpa, &out, gate_src, store_mod.rowBytes(gate_src, open_want));
        }
        if (ls.comp) |rows| if (used_rows > 0) {
            if (st.offload_rt) |rt| blk: {
                const ord = offloadOrd(m, li) orelse break :blk;
                const slot = if (core.dryOn()) 0 else st.offload_slot orelse break :blk;
                const w = offloadRowWidths(rows, rt.layout);
                const codes_buf = try gpa.alloc(u8, used_rows * w.codes);
                defer gpa.free(codes_buf);
                const scales_buf: []u8 = if (w.scales > 0) try gpa.alloc(u8, used_rows * w.scales) else &.{};
                defer if (scales_buf.len > 0) gpa.free(scales_buf);
                try rt.readRowsHost(slot, ord, used_rows, codes_buf, scales_buf);
                try out.appendSlice(gpa, codes_buf);
                if (scales_buf.len > 0) try out.appendSlice(gpa, scales_buf);
            } else {
                try appendHostBytes(gpa, &out, rows.buf.array, store_mod.rowBytes(rows.buf.array, used_rows));
                if (rows.pack != null) try appendHostBytes(gpa, &out, rows.sbuf.array, store_mod.rowBytes(rows.sbuf.array, used_rows));
            }
        };
        if (ls.idx_k) |rows| if (used_rows > 0) {
            try appendHostBytes(gpa, &out, rows.buf.array, store_mod.rowBytes(rows.buf.array, used_rows));
            if (rows.pack != null) try appendHostBytes(gpa, &out, rows.sbuf.array, store_mod.rowBytes(rows.sbuf.array, used_rows));
        };
    }
    for (st.ds) |ring| {
        try appendRing(gpa, &out, ring, pos, scrub);
    }
    return out.toOwnedSlice(gpa);
}

fn packedStateBytes(m: *const Model, st: *const State, pos: usize, has_ds: bool, has_slack: bool) usize {
    const win_cap = m.cfg.window + (if (has_ds or has_slack) store_mod.ring_slack else 0);
    const win_row_bytes: usize = m.cfg.head_dim * @as(usize, @intCast(@import("../tensor/core.zig").itemSize(m.act)));
    var total: usize = 0;
    for (st.layers, 0..) |*ls, li| {
        const r = m.cfg.ratios[li];
        const open_want: usize = if (ls.comp != null and r > 1) pos % r else 0;
        const used_rows: usize = if (r > 0) pos / r else 0;
        total += win_cap * win_row_bytes;
        if (open_want > 0) {
            if (ls.pend_kv_buf) |b| total += store_mod.rowBytes(b, open_want);
            if (ls.pend_gate_buf) |b| total += store_mod.rowBytes(b, open_want);
        }
        if (ls.comp) |rows| if (used_rows > 0) {
            if (st.offload_rt) |rt| {
                const w = offloadRowWidths(rows, rt.layout);
                total += used_rows * (w.codes + w.scales);
            } else {
                total += store_mod.rowBytes(rows.buf.array, used_rows);
                if (rows.pack != null) total += store_mod.rowBytes(rows.sbuf.array, used_rows);
            }
        };
        if (ls.idx_k) |rows| if (used_rows > 0) {
            total += store_mod.rowBytes(rows.buf.array, used_rows);
            if (rows.pack != null) total += store_mod.rowBytes(rows.sbuf.array, used_rows);
        };
    }
    if (has_ds) {
        total += m.cfg.n_mtp * m.cfg.window * win_row_bytes;
    }
    return total;
}

/// Unpacks a broadcast state buffer from `packRestoredState` into Rank > 0's `State` at `pos`.
/// Supports cross-`dspark` transfer snapshots by detecting the source layout from `src.len` and
/// remapping live trunk window rows across `window` <-> `window + ring_slack`.
pub fn unpackRestoredState(m: *Model, pos: usize, goal: usize, hist: []const u32, src: []const u8) !void {
    if (!m.onEngine()) return error.Dsv41RestoreOffEngine;
    try moe_mod.pipeDrain(m.pipeCtx());
    const s = dsv41_model.stateStream(m);
    const owned = mlx.engine.widePhase();
    defer owned.end();
    errdefer dsv41_model.resetState(m);
    const st = try dsv41_model.ensureState(m);
    const dst_has_ds = m.dspark != null;
    const dst_has_slack = m.hasVerifySlack();
    try store_mod.emptyForRestoreWith(st, &m.cfg, m.act, dst_has_ds, dst_has_slack, true, @max(pos, goal), s);
    if (m.bound) |r| if (m.logits_fixed[0] != null) try m.makeRequestLogits(r);
    const SrcLayout = struct { has_ds: bool, has_slack: bool };
    const src_layout: SrcLayout = blk: {
        if (src.len == packedStateBytes(m, st, pos, dst_has_ds, dst_has_slack)) break :blk .{ .has_ds = dst_has_ds, .has_slack = dst_has_slack };
        inline for ([_]SrcLayout{
            .{ .has_ds = false, .has_slack = false },
            .{ .has_ds = false, .has_slack = true },
            .{ .has_ds = true, .has_slack = true },
        }) |cand| {
            if (src.len == packedStateBytes(m, st, pos, cand.has_ds, cand.has_slack)) break :blk cand;
        }
        return error.Dsv41CheckpointMismatch;
    };
    const src_has_ds = src_layout.has_ds;
    const src_win_cap = m.cfg.window + (if (src_layout.has_ds or src_layout.has_slack) store_mod.ring_slack else 0);
    const win_row_bytes: usize = m.cfg.head_dim * @as(usize, @intCast(@import("../tensor/core.zig").itemSize(m.act)));
    const src_win_bytes = src_win_cap * win_row_bytes;
    var at: usize = 0;
    for (st.layers, 0..) |*ls, li| {
        const r = m.cfg.ratios[li];
        const open_want: usize = if (ls.comp != null and r > 1) pos % r else 0;
        const used_rows: usize = if (r > 0) pos / r else 0;
        if (src_win_cap == ls.win.cap) {
            try copyHostBytes(ls.win.buf.array, src, &at, @intCast(store_mod.arrayBytes(ls.win.buf.array)));
        } else {
            if (at + src_win_bytes > src.len) return error.Dsv41CheckpointMismatch;
            const dst_raw = try mlx.engine.hostWritable(ls.win.buf.array);
            const dst_bytes: usize = @intCast(store_mod.arrayBytes(ls.win.buf.array));
            if (dst_raw.len < dst_bytes) return error.Dsv41CheckpointMismatch;
            store_mod.Ring.remapHostBytes(dst_raw[0..dst_bytes], ls.win.cap, src[at..][0..src_win_bytes], src_win_cap, pos);
            at += src_win_bytes;
        }
        ls.win.dt = m.act;
        if (open_want > 0) {
            const kv_dst = ls.pend_kv_buf orelse return error.Dsv41CheckpointMismatch;
            const gate_dst = ls.pend_gate_buf orelse return error.Dsv41CheckpointMismatch;
            try copyHostBytes(kv_dst, src, &at, store_mod.rowBytes(kv_dst, open_want));
            try copyHostBytes(gate_dst, src, &at, store_mod.rowBytes(gate_dst, open_want));
            ls.pend_kv = try store_mod.headRows(kv_dst, open_want, s);
            ls.pend_gate = try store_mod.headRows(gate_dst, open_want, s);
        }
        if (ls.comp) |*rows| {
            var unpacked = false;
            if (st.offload_rt) |rt| if (offloadOrd(m, li)) |ord| {
                const slot = if (core.dryOn()) 0 else (try st.ensureOffloadSlot()) orelse return error.Dsv41CheckpointMismatch;
                const w = offloadRowWidths(rows.*, rt.layout);
                if (used_rows > 0) {
                    if (at + used_rows * (w.codes + w.scales) > src.len) return error.Dsv41CheckpointMismatch;
                    const gpa = m.gpa;
                    const codes_bytes = try gpa.alloc(u8, used_rows * w.codes);
                    defer gpa.free(codes_bytes);
                    @memcpy(codes_bytes, src[at..][0..codes_bytes.len]);
                    at += codes_bytes.len;
                    const scales_bytes: []u8 = if (w.scales > 0) try gpa.alloc(u8, used_rows * w.scales) else &.{};
                    defer if (scales_bytes.len > 0) gpa.free(scales_bytes);
                    if (w.scales > 0) {
                        @memcpy(scales_bytes, src[at..][0..scales_bytes.len]);
                        at += scales_bytes.len;
                    }
                    try rt.writeRowsHost(slot, ord, used_rows, codes_bytes, scales_bytes);
                } else {
                    try rt.writeRowsHost(slot, ord, 0, &.{}, &.{});
                }
                rows.used = used_rows;
                unpacked = true;
            };
            if (!unpacked) {
                if (used_rows > 0) {
                    try copyHostBytes(rows.buf.array, src, &at, store_mod.rowBytes(rows.buf.array, used_rows));
                    if (rows.pack != null) try copyHostBytes(rows.sbuf.array, src, &at, store_mod.rowBytes(rows.sbuf.array, used_rows));
                }
                rows.used = used_rows;
            }
        }
        if (ls.idx_k) |*rows| {
            if (used_rows > 0) {
                try copyHostBytes(rows.buf.array, src, &at, store_mod.rowBytes(rows.buf.array, used_rows));
                if (rows.pack != null) try copyHostBytes(rows.sbuf.array, src, &at, store_mod.rowBytes(rows.sbuf.array, used_rows));
            }
            rows.used = used_rows;
        }
    }
    if (src_has_ds and dst_has_ds) {
        for (st.ds) |ring| {
            try copyHostBytes(ring.buf.array, src, &at, @intCast(store_mod.arrayBytes(ring.buf.array)));
        }
    } else if (src_has_ds and !dst_has_ds) {
        const skip_ds = m.cfg.n_mtp * m.cfg.window * win_row_bytes;
        if (at + skip_ds > src.len) return error.Dsv41CheckpointMismatch;
        at += skip_ds;
    } else if (!src_has_ds and dst_has_ds) {
        for (st.ds) |ring| {
            @memset(try mlx.engine.hostWritable(ring.buf.array), 0);
        }
    }
    if (at != src.len) return error.Dsv41CheckpointMismatch;
    if (m.hash != null) {
        try st.hist.ensureTotalCapacity(m.gpa, hist.len);
        st.hist.appendSliceAssumeCapacity(hist);
    }
    st.n = pos;
    st.main_lazy = false;
    st.tp_sync_needed = false;
    st.owner = 0;
}

/// Whether any layer's row store holds more capacity than a request of `reach` tokens reserves (`storeRows`).
pub fn storesExceed(m: *const Model, reach: usize) bool {
    const st = (dsv41_model.currentState(m) catch return false) orelse return false;
    const s = dsv41_model.stateStream(m);
    for (st.layers, 0..) |*ls, li| {
        const billed: usize = @intCast(m.cfg.storeRows(li, reach));
        if (ls.comp) |r| if (st.offload_rt == null and !r.fitsBill(billed, s)) return true;
        if (ls.idx_k) |r| if (!r.fitsBill(billed, s)) return true;
    }
    return false;
}

/// Whether no row buffer of the live state is larger than a `prompt_len`-token request's own would be, with the
/// quarter its bill adds (`server.prefillNeededAtChunk`): only then is it paid for (`rollbackState` trims one that is not).
pub fn liveRowsFit(m: *const Model, prompt_len: usize) !bool {
    const st = (try dsv41_model.currentState(m)) orelse return false;
    const keep = @max(prompt_len, st.reach);
    for (st.layers, 0..) |*ls, li| for ([_]?Rows{ ls.comp, ls.idx_k }, 0..) |rows_, k| if (rows_) |r| {
        if (k == 0 and st.offload_rt != null) continue;
        if (!r.fitsBill(billedRows(m.ratio(li), keep), dsv41_model.stateStream(m))) return false;
    };
    return true;
}

/// The rows a store of ratio `ratio` is billed for a `prompt_len`-token request: its own with the quarter the bill adds
/// (`server.prefillNeededAtChunk`).
pub fn billedRows(ratio: usize, prompt_len: usize) usize {
    return @max((prompt_len / ratio + 1) * 5 / 4, 64);
}

/// Makes the live state its own earlier self at `n`: `slots` are the fixed arrays a restore point of the same
/// request held there (`captureState`'s rows are not needed), and the compressed and index rows keep their first
/// `n / ratio`, because rows are append-only. Checked whole before anything changes; the caller guarantees the first `n`
/// of `ids` are the tokens the state was built from.
pub fn rollbackState(m: *Model, slots: []const Slot, n: usize, ids: []const u32) !void {
    try moe_mod.pipeDrain(m.pipeCtx());
    const st = if ((try dsv41_model.liveSlot(m)).*) |*st| st else return error.Dsv41NoLiveState;
    if (st.verify != null or slots.len != slotCount(m) or ids.len < n or st.n < n) return error.Dsv41CheckpointMismatch;
    if (m.hash != null and st.hist.items.len < n) return error.Dsv41CheckpointMismatch;
    for (st.layers, 0..) |*ls, li| {
        const a = slots[2 * li];
        if (!present(a[0]) or dim(a[0], 0) != ls.win.cap) return error.Dsv41CheckpointMismatch;
        for ([_]?Rows{ ls.comp, ls.idx_k }) |rows_| if (rows_) |rows| if (rows.used < n / m.ratio(li)) return error.Dsv41CheckpointMismatch;
    }
    for (st.ds, 0..) |*ring, si| {
        const a = slots[2 * st.layers.len + si][0];
        if (!present(a) or dim(a, 0) != ring.cap) return error.Dsv41CheckpointMismatch;
    }
    errdefer dsv41_model.resetState(m);
    st.owner = 0;
    const s = dsv41_model.stateStream(m);
    for (st.layers, 0..) |*ls, li| {
        const a = slots[2 * li];
        if (m.onEngine()) {
            try ls.win.writeAll(a[0], s);
            ls.win.dt = mlx.mlx_array_dtype(a[0]);
            const r = m.ratio(li);
            if (m.cfg.isKvSource(li) and r > 1) {
                if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
                if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
                ls.pend_kv = none;
                ls.pend_gate = none;
                if (present(a[1])) {
                    try store_mod.writeFixed(&ls.pend_kv_buf, a[1], &.{ ci(r - 1), ci(m.cfg.head_dim) }, s);
                    ls.pend_kv = try store_mod.headRows(ls.pend_kv_buf.?, store_mod.rowsOf(a[1]), s);
                }
                if (present(a[2])) {
                    try store_mod.writeFixed(&ls.pend_gate_buf, a[2], &.{ ci(r - 1), ci(m.cfg.head_dim) }, s);
                    ls.pend_gate = try store_mod.headRows(ls.pend_gate_buf.?, store_mod.rowsOf(a[2]), s);
                }
            }
        } else {
            try store_mod.shareBuf(&ls.win.buf, a[0], .ring);
            ls.win.dt = mlx.mlx_array_dtype(a[0]);
            try store_mod.shareInto(&ls.pend_kv, a[1]);
            try store_mod.shareInto(&ls.pend_gate, a[2]);
        }
        if (ls.comp) |*rows| {
            try st.rollbackOffloadComp(&m.cfg, li, rows.used, n / m.ratio(li));
            rows.used = n / m.ratio(li);
        }
        if (ls.idx_k) |*rows| rows.used = n / m.ratio(li);
    }
    for (st.ds, 0..) |*ring, si| {
        const src = slots[2 * st.layers.len + si][0];
        if (m.onEngine()) try ring.writeAll(src, s) else try store_mod.shareBuf(&ring.buf, src, .ring);
    }
    st.n = n;
    st.main_lazy = false;
    st.tp_sync_needed = true;
    if (m.hash != null) st.hist.shrinkRetainingCapacity(n);
    // A buffer sized for the reply rolled back from, past what the `ids.len`-token request bills, is cut to the state's
    // own as a restore makes it, as the state's room and not a forward's.
    if (try liveRowsFit(m, ids.len)) return;
    const cap = mlx.engine.uncapped();
    defer mlx.engine.capped(cap);
    const owned = mlx.engine.widePhase();
    defer owned.end();
    const keep = @max(ids.len, st.reach);
    for (st.layers, 0..) |*ls, li| for ([_]*?Rows{ &ls.comp, &ls.idx_k }, 0..) |rows_, k| if (rows_.*) |*rows| {
        if (k == 0 and st.offload_rt != null) continue;
        if (!rows.fitsBill(billedRows(m.ratio(li), keep), s)) try rows.trim(s);
    };
}

/// The restore point `fixed` (a kept point's fixed arrays) at `n` as `captureStateShared` would hold it, for a state that
/// has since moved on: the fixed arrays are shared, and the compressed and index rows are views of the live rows' first
/// `n / ratio`, which are the point's own because rows are append-only. Checked whole before anything is taken.
pub fn captureLiveShared(m: *Model, fixed: []const Slot, n: usize, out: []Slot) !void {
    const st = if ((try dsv41_model.liveSlot(m)).*) |*st| st else return error.Dsv41NoLiveState;
    if (st.verify != null or fixed.len != slotCount(m) or out.len != slotCount(m) or st.n < n) return error.Dsv41CheckpointMismatch;
    for (st.layers, 0..) |*ls, li| for ([_]?Rows{ ls.comp, ls.idx_k }) |rows_| if (rows_) |rows| if (rows.used < n / m.ratio(li)) return error.Dsv41CheckpointMismatch;
    errdefer for (out) |*sl| freeSlot(sl);
    const s = dsv41_model.stateStream(m);
    for (st.layers, 0..) |*ls, li| {
        const a = &out[2 * li];
        for (0..3) |k| try store_mod.shareInto(&a[k], fixed[2 * li][k]);
        if (ls.comp == null and ls.idx_k == null) continue;
        const r = n / m.ratio(li);
        const b = &out[2 * li + 1];
        if (ls.comp) |rows| {
            if (st.offload_rt != null) {
                // Offloaded comp rows live in slabs (and, on disk, the .kvp sidecar): no host view.
                b[0] = none;
                b[1] = none;
            } else {
                b[0] = try store_mod.headRows(rows.buf.array, r, s);
                b[1] = try store_mod.headRows(rows.sbuf.array, r, s);
            }
        }
        if (ls.idx_k) |rows| {
            b[2] = try store_mod.headRows(rows.buf.array, r, s);
            b[3] = try store_mod.headRows(rows.sbuf.array, r, s);
        }
    }
    for (st.ds, 0..) |_, si| try store_mod.shareInto(&out[2 * st.layers.len + si][0], fixed[2 * st.layers.len + si][0]);
}
