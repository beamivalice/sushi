//! Step-5-Preview per-layer KV & DSA summary state storage.
//!
//! - Sliding layers: fixed `window`-token ring buffer (`BF16`, `kv8`, `kv6`, or `kv4`). Supports single-chunk
//!   prefill, chunked prefill (chronological history extraction when `pos > 0`), decode, and zero-allocation
//!   D97 pre-reservation (`reserve`).
//! - Full DSA layers: `row_store.Store` (`div = 16`, matching `step5_bill.zig`) for full K/V + `row_store.Store`
//!   for FP8 E4M3fn completed-region summaries `[num_regions, proxy_dim]` UINT8 + pre-allocated fixed BF16
//!   `pending_k_buf`/`pending_z_buf` `[region_size, proxy_dim]` tail buffers (views `pending_k`/`pending_z`
//!   updated in-place with zero per-forward allocations).
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx_pages = @import("../tensor_pages.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const kv_quant = @import("../kv_quant.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const step5_kv = @import("step5_kv.zig");
const step5_index = @import("step5_index.zig");
const step5_attn = @import("step5_attn.zig");
const step5_offload = @import("step5_offload.zig");
const types = @import("step5_types.zig");
const expectError = @import("../test_expect.zig").expectError;
const Arr = api.Arr;

/// Growth divisor for `row_store.Store` (matches `step5_bill.zig` `rows_grow_div = 16`).
pub const rows_grow_div = types.rows_grow_div;

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// Writes `src` into `slot.*` starting at `row0` along axis 0 (and 0 along remaining axes), in place when `slot.*`
/// already holds a compatible `shape` / dtype ring buffer (zero allocation inside forward!).
pub fn writeFixedAt(slot: *?Arr, src: Arr, row0: usize, shape: []const c_int, s: api.Stream) !void {
    const src_sh = api.getShape(src);
    if (src_sh.len != shape.len or src_sh.len > 4) return error.Step5PointMismatch;
    const dt = api.dtype(src);
    const is_cooler = api.isStream(s);
    const arena_on = plan.arenaActive();
    const fits = if (slot.*) |b|
        api.dtype(b) == dt and std.mem.eql(c_int, api.getShape(b), shape)
    else
        false;
    const is_sole = if (fits and is_cooler and arena_on) blk: {
        const b = slot.*.?;
        break :blk try api.engine.sole(b);
    } else true;
    switch (plan.fixedWriteAction(is_cooler, arena_on, fits, is_sole)) {
        .refuse_missing_in_arena => {
            api.engine.setRefusal("step5_store.writeFixedAt: fixed block missing or mismatched during an arena execution");
            return error.FixedBlocksHeld;
        },
        .refuse_held => {
            api.engine.setRefusal("step5_store.writeFixedAt: fixed block is held by another live view during an arena execution");
            return error.FixedBlocksHeld;
        },
        .allocate => {
            if (slot.*) |b| {
                api.free(b);
                slot.* = null;
            }
            const owned = if (is_cooler) api.engine.widePhase() else null;
            defer if (owned) |w| w.end();
            slot.* = (try mlx_pages.ringBuffer(shape, dt, s)).array;
        },
        .in_place => {},
    }
    var start: [4]c_int = @splat(0);
    var stop: [4]c_int = @splat(0);
    for (src_sh, 0..) |d, i| stop[i] = d;
    if (row0 > 0) {
        start[0] = ci(row0);
        stop[0] += ci(row0);
    }
    const next = blk: {
        var up = api.empty();
        errdefer api.free(up);
        break :blk try mlx_pages.InPlace.adopt(slot.*.?, .ring).write(&up, src, start[0..shape.len], stop[0..shape.len], s);
    };
    api.free(slot.*.?);
    slot.* = next.array;
    next.landed(s) catch |e| {
        if (api.isStream(s) and api.engine.arenaActive()) api.engine.dropPending(next.array);
        return e;
    };
}

/// Writes `src` into `slot.*` starting at index 0 along every axis.
pub fn writeFixed(slot: *?Arr, src: Arr, shape: []const c_int, s: api.Stream) !void {
    return writeFixedAt(slot, src, 0, shape, s);
}

pub const headRows = types.headRows;
pub const QuantKv = types.QuantKv;
pub const KvPair = types.KvPair;
pub const SlidingState = types.SlidingState;
pub const DsaOffload = types.DsaOffload;
pub const PreparedTails = types.PreparedTails;
pub const DsaState = types.DsaState;
pub const LayerState = types.LayerState;

inline fn asOffload(rt: *types.OffloadRuntimeOpaque) *step5_offload.Runtime {
    return @ptrCast(@alignCast(rt));
}

pub fn dsaEmptyOffload(self: *DsaState) void {
    if (self.offload) |*off| {
        const rt = asOffload(off.rt);
        for (0..off.tails.len) |i| {
            rt.releaseTail(off.tails.frames[i].slab);
        }
        off.tails.len = 0;
        rt.noteLayerPos(off.req_slot, off.sparse_layer, 0);
    }
}

fn ensureAllocated(self: *SlidingState, s: api.Stream) !void {
    if (!self.kv_cfg.isQuant()) {
        if (self.k_bf16 != null and self.v_bf16 != null) return;
    } else {
        if (self.k_q != null and self.k_s != null and self.v_q != null and self.v_s != null and
            (!self.kv_cfg.hasBiases() or (self.k_b != null and self.v_b != null))) return;
    }
    try self.reserve(s);
}

fn writeSpan2d(dst: *Arr, src: Arr, start_slot: usize, count: usize, cols: usize, s: api.Stream) !void {
    if (api.isStream(s) and api.engine.arenaActive()) {
        if (dst.ctx == null or !api.engine.isOurs(dst.*) or !(try api.engine.sole(dst.*))) {
            api.engine.setRefusal("step5_store.SlidingState.writeSpan2d: ring buffer held by another live view during an active arena execution");
            return error.FixedBlocksHeld;
        }
    }
    const w = @as(usize, @intCast(api.getShape(dst.*)[0]));
    const first = @min(count, w - start_slot);
    {
        const part = try api.slice(src, &.{ 0, 0 }, &.{ ci(first), ci(cols) }, &.{ 1, 1 });
        defer api.free(part);
        const written = blk: {
            var up = api.empty();
            errdefer api.free(up);
            break :blk try mlx_pages.InPlace.adopt(dst.*, .ring).write(
                &up,
                part,
                &[_]c_int{ ci(start_slot), 0 },
                &[_]c_int{ ci(start_slot + first), ci(cols) },
                s,
            );
        };
        api.free(dst.*);
        dst.* = written.array;
        try written.landed(s);
    }
    if (first < count) {
        const rem = count - first;
        const part = try api.slice(src, &.{ ci(first), 0 }, &.{ ci(count), ci(cols) }, &.{ 1, 1 });
        defer api.free(part);
        const written = blk: {
            var up = api.empty();
            errdefer api.free(up);
            break :blk try mlx_pages.InPlace.adopt(dst.*, .ring).write(
                &up,
                part,
                &[_]c_int{ 0, 0 },
                &[_]c_int{ ci(rem), ci(cols) },
                s,
            );
        };
        api.free(dst.*);
        dst.* = written.array;
        try written.landed(s);
    }
}

/// Appends `k [T, hkv, head_dim]` and `v [T, hkv, head_dim]` BF16 into the sliding ring buffer.
pub fn slidingAppend(self: *SlidingState, k_in: Arr, v_in: Arr, s: api.Stream) !void {
    const sh = api.getShape(k_in);
    const total_t: usize = @intCast(sh[0]);
    if (total_t == 0) return;
    try ensureAllocated(self, s);

    const cols = self.hkv * self.head_dim;
    var o: Ops = .{ .s = s };
    defer o.deinit();
    var kf = try o.reshape(try o.contiguous(k_in), &.{ ci(total_t), ci(cols) });
    var vf = try o.reshape(try o.contiguous(v_in), &.{ ci(total_t), ci(cols) });

    var start_pos = self.pos;
    var count = total_t;
    if (count > self.window) {
        const drop = count - self.window;
        kf = try o.slice(kf, 0, ci(drop), ci(count));
        vf = try o.slice(vf, 0, ci(drop), ci(count));
        start_pos += drop;
        count = self.window;
    }
    const start_slot = start_pos % self.window;

    if (!self.kv_cfg.isQuant()) {
        const fast = try step5_kv.ringWriteInPlace(s, kf, vf, self.k_bf16.?, self.v_bf16.?, ci(start_slot), ci(self.window));
        if (!fast) {
            try writeSpan2d(&self.k_bf16.?, kf, start_slot, count, cols, s);
            try writeSpan2d(&self.v_bf16.?, vf, start_slot, count, cols, s);
        }
    } else if (self.kv_cfg.scheme == .sym_i8) {
        var kq = try step5_kv.quantizeSymI8Rows(s, kf, self.kv_cfg);
        defer kq.deinit();
        var vq = try step5_kv.quantizeSymI8Rows(s, vf, self.kv_cfg);
        defer vq.deinit();
        const words = step5_kv.packedWordsPerRow(self.hkv, self.head_dim, 8);
        const groups = step5_kv.groupsPerRowFor(self.hkv, self.head_dim, self.kv_cfg);
        try writeSpan2d(&self.k_q.?, kq.q, start_slot, count, words, s);
        try writeSpan2d(&self.k_s.?, kq.scales, start_slot, count, groups, s);
        try writeSpan2d(&self.v_q.?, vq.q, start_slot, count, words, s);
        try writeSpan2d(&self.v_s.?, vq.scales, start_slot, count, groups, s);
    } else {
        const fast_q8 = if (self.kv_cfg.bits == 8 and self.kv_cfg.group_size == 64)
            try step5_kv.appendQ8InPlace(
                s,
                kf,
                vf,
                .{ self.k_q.?, self.k_s.?, self.k_b.?, self.v_q.?, self.v_s.?, self.v_b.? },
                ci(start_slot),
                ci(self.window),
            )
        else
            false;
        if (!fast_q8) {
            var kq = try step5_kv.quantizeRows(s, kf, self.kv_cfg);
            defer kq.deinit();
            var vq = try step5_kv.quantizeRows(s, vf, self.kv_cfg);
            defer vq.deinit();
            const words = step5_kv.packedWordsPerRow(self.hkv, self.head_dim, self.kv_cfg.bits);
            const groups = step5_kv.groupsPerRow(self.hkv, self.head_dim);
            try writeSpan2d(&self.k_q.?, kq.q, start_slot, count, words, s);
            try writeSpan2d(&self.k_s.?, kq.scales, start_slot, count, groups, s);
            try writeSpan2d(&self.k_b.?, kq.biases, start_slot, count, groups, s);
            try writeSpan2d(&self.v_q.?, vq.q, start_slot, count, words, s);
            try writeSpan2d(&self.v_s.?, vq.scales, start_slot, count, groups, s);
            try writeSpan2d(&self.v_b.?, vq.biases, start_slot, count, groups, s);
        }
    }
    self.pos += total_t;
}

/// Returns the live ring tokens `[live, hkv, head_dim]` BF16 owned by `o`.
/// When `chronological == true`, reorders a wrapped ring so index 0 is oldest (`pos - window`) and index `live - 1`
/// is newest (`pos - 1`), aligning 1-row decode key accumulation order with multi-row verify and chunked prefill.
pub fn slidingReadBf16(self: *const SlidingState, o: *Ops, chronological: bool) !KvPair {
    const live = self.liveLen();
    if (live == 0) return error.Step5EmptySlidingCache;

    const can_wrap = chronological and self.pos > self.window;
    const wrapped_real = can_wrap and (self.pos % self.window) != 0;
    const oldest_real = if (self.pos > self.window) (self.pos % self.window) else 0;

    var k2: Arr = undefined;
    var v2: Arr = undefined;
    if (!self.kv_cfg.isQuant()) {
        const wrapped = if (can_wrap) plan.choose(@src(), bool, wrapped_real) else false;
        if (wrapped) {
            const split = if (oldest_real > 0) oldest_real else 1;
            k2 = try o.concat(&.{ try o.slice(self.k_bf16.?, 0, ci(split), ci(self.window)), try o.slice(self.k_bf16.?, 0, 0, ci(split)) }, 0);
            v2 = try o.concat(&.{ try o.slice(self.v_bf16.?, 0, ci(split), ci(self.window)), try o.slice(self.v_bf16.?, 0, 0, ci(split)) }, 0);
        } else {
            k2 = try o.slice(self.k_bf16.?, 0, 0, ci(live));
            v2 = try o.slice(self.v_bf16.?, 0, 0, ci(live));
        }
    } else if (self.kv_cfg.scheme == .sym_i8) {
        const kd = try o.own(try step5_kv.dequantizeSymI8Rows(
            o.s,
            try o.slice(self.k_q.?, 0, 0, ci(live)),
            try o.slice(self.k_s.?, 0, 0, ci(live)),
            self.kv_cfg,
        ));
        const vd = try o.own(try step5_kv.dequantizeSymI8Rows(
            o.s,
            try o.slice(self.v_q.?, 0, 0, ci(live)),
            try o.slice(self.v_s.?, 0, 0, ci(live)),
            self.kv_cfg,
        ));
        const wrapped = if (can_wrap) plan.choose(@src(), bool, wrapped_real) else false;
        if (wrapped) {
            const split = if (oldest_real > 0) oldest_real else 1;
            k2 = try o.concat(&.{ try o.slice(kd, 0, ci(split), ci(self.window)), try o.slice(kd, 0, 0, ci(split)) }, 0);
            v2 = try o.concat(&.{ try o.slice(vd, 0, ci(split), ci(self.window)), try o.slice(vd, 0, 0, ci(split)) }, 0);
        } else {
            k2 = kd;
            v2 = vd;
        }
    } else if (self.kv_cfg.bits == 8 and self.kv_cfg.group_size == 64 and api.streamIsGpu(o.s)) {
        const start_r: c_int = if (wrapped_real) ci(oldest_real) else 0;
        const rlen: c_int = if (wrapped_real) ci(self.window) else 0;
        k2 = try o.own(try step5_kv.dequantQ8(o.s, self.k_q.?, self.k_s.?, self.k_b.?, ci(live), start_r, rlen));
        v2 = try o.own(try step5_kv.dequantQ8(o.s, self.v_q.?, self.v_s.?, self.v_b.?, ci(live), start_r, rlen));
    } else {
        const kd = try o.own(try step5_kv.dequantizeRows(
            o.s,
            try o.slice(self.k_q.?, 0, 0, ci(live)),
            try o.slice(self.k_s.?, 0, 0, ci(live)),
            try o.slice(self.k_b.?, 0, 0, ci(live)),
            self.kv_cfg,
        ));
        const vd = try o.own(try step5_kv.dequantizeRows(
            o.s,
            try o.slice(self.v_q.?, 0, 0, ci(live)),
            try o.slice(self.v_s.?, 0, 0, ci(live)),
            try o.slice(self.v_b.?, 0, 0, ci(live)),
            self.kv_cfg,
        ));
        const wrapped = if (can_wrap) plan.choose(@src(), bool, wrapped_real) else false;
        if (wrapped) {
            const split = if (oldest_real > 0) oldest_real else 1;
            k2 = try o.concat(&.{ try o.slice(kd, 0, ci(split), ci(self.window)), try o.slice(kd, 0, 0, ci(split)) }, 0);
            v2 = try o.concat(&.{ try o.slice(vd, 0, ci(split), ci(self.window)), try o.slice(vd, 0, 0, ci(split)) }, 0);
        } else {
            k2 = kd;
            v2 = vd;
        }
    }
    return .{
        .k = try o.reshape(k2, &.{ ci(live), ci(self.hkv), ci(self.head_dim) }),
        .v = try o.reshape(v2, &.{ ci(live), ci(self.hkv), ci(self.head_dim) }),
    };
}

/// Attaches this sparse DSA layer to a Step-5 SSD-offload runtime, freeing any RAM KV stores
/// so `reserveFor` / `needsReserve` / `stateArrays` keep zero RAM KV buffers for this layer.
pub fn dsaAttachOffload(self: *DsaState, rt: *step5_offload.Runtime, req_slot: u8, sparse_layer: u8) void {
    dsaDetachOffload(self);
    if (self.kv_bf16) |*st| {
        st.deinit();
        self.kv_bf16 = null;
    }
    if (self.k_qstore) |*st| {
        st.deinit();
        self.k_qstore = null;
    }
    if (self.v_qstore) |*st| {
        st.deinit();
        self.v_qstore = null;
    }
    self.offload = .{
        .rt = @ptrCast(rt),
        .req_slot = req_slot,
        .sparse_layer = sparse_layer,
    };
    rt.attachLayer(req_slot, sparse_layer);
}

pub fn dsaDetachOffload(self: *DsaState) void {
    if (self.offload) |*off| {
        for (0..off.tails.len) |i| {
            asOffload(off.rt).releaseTail(off.tails.frames[i].slab);
        }
        off.tails.len = 0;
        asOffload(off.rt).detachLayer(off.req_slot, off.sparse_layer);
        self.offload = null;
    }
}

/// Sets `pending_k_buf`/`pending_z_buf` from fixed block copies (`[rows, proxy_dim]` or `[region_size, proxy_dim]` BF16)
/// with `rows` live rows.
pub fn dsaSetPendingFromBlock(self: *DsaState, src_k: ?Arr, src_z: ?Arr, rows: usize, s: api.Stream) !void {
    self.pending_len = rows;
    if (rows == 0 or self.proxy_dim == 0 or self.region_size <= 1) return;
    const sk = src_k orelse return error.Step5PointMismatch;
    const sz = src_z orelse return error.Step5PointMismatch;
    const shape = [_]c_int{ ci(self.region_size), ci(self.proxy_dim) };
    try writeFixed(&self.pending_k_buf, sk, &shape, s);
    try writeFixed(&self.pending_z_buf, sz, &shape, s);
}

/// Pre-allocates pinned tail slabs for `[self.pos .. self.pos + t)` BEFORE `encodeExternalSignal`
/// so the CPU listener always hits `.pinned_tail` for `curr_reg` instead of `PageNotOnDisk`.
pub fn dsaPrepareTailSlabs(self: *DsaState, t: usize, s: api.Stream) !PreparedTails {
    const off = &(self.offload orelse return error.Step5OffloadInactive);
    if (t == 0) return .{};
    const first_page: u32 = @intCast(self.pos / self.region_size);
    const last_page: u32 = @intCast((self.pos + t - 1) / self.region_size);
    const n_pages_u32: u32 = last_page - first_page + 1;
    if (n_pages_u32 > step5_offload.max_tail_frames) return error.Step5TailOverflow;

    var out: PreparedTails = .{
        .first_page = first_page,
        .n_pages = @intCast(n_pages_u32),
    };
    if (api.core_mod.dryOn()) {
        for (0..out.n_pages) |i| out.phys[i] = 0;
        return out;
    }

    // Count how many new pages we need; if adding them would overflow `TailTracker`,
    // sync GPU and seal completed older tail frames first.
    var missing: usize = 0;
    var p: u32 = first_page;
    while (p <= last_page) : (p += 1) {
        if (off.tails.find(p) == null) missing += 1;
    }
    if (off.tails.len + missing > step5_offload.max_tail_frames) {
        try asOffload(off.rt).flushEpoch(s);
        sealCompletedTailsNow(self, off, first_page, 0);
    }

    p = first_page;
    while (p <= last_page) : (p += 1) {
        const slab = if (off.tails.find(p)) |idx|
            off.tails.frames[idx].slab
        else blk: {
            const s_id = asOffload(off.rt).allocTail(off.req_slot, off.sparse_layer, p) catch |e| retry: {
                if (e == error.PoolExhausted and asOffload(off.rt).hasDeferredSeals(off.req_slot)) {
                    try asOffload(off.rt).flushEpoch(s);
                    asOffload(off.rt).flushDeferredSealsForSlot(off.req_slot, null, false);
                    break :retry try asOffload(off.rt).allocTail(off.req_slot, off.sparse_layer, p);
                }
                return e;
            };
            errdefer asOffload(off.rt).releaseTail(s_id);
            try off.tails.append(.{ .page_id = p, .slab = s_id, .write_seq = 0 });
            break :blk s_id;
        };
        out.phys[p - first_page] = @intCast(slab);
    }
    return out;
}

/// Appends `k_in [T, hkv, D]` and `v_in [T, hkv, D]` directly into pre-allocated `slab_pool`
/// tail slabs via `step5_attn.appendKvSlab`, then defers sealing of completed pages past
/// `keep_unsealed_tails` until `ev_gpu_step` guarantees GPU write completion.
pub fn dsaAppendKvOffloadPrepared(
    self: *DsaState,
    k_in: Arr,
    v_in: Arr,
    s: api.Stream,
    prep: PreparedTails,
    signal_seq: u64,
) !void {
    const off = &(self.offload orelse return error.Step5OffloadInactive);
    const sh = api.getShape(k_in);
    const t: usize = @intCast(sh[0]);
    if (t == 0) return;

    const tail_phys = try api.newData(prep.phys[0..prep.n_pages].ptr, &.{@intCast(prep.n_pages)}, .int32);
    defer api.free(tail_phys);
    try step5_attn.appendKvSlab(
        s,
        asOffload(off.rt).layout,
        asOffload(off.rt).slab_pool_arr,
        tail_phys,
        k_in,
        v_in,
        ci(self.pos),
        ci(prep.first_page),
    );

    const old_pos = self.pos;
    self.pos += t;
    asOffload(off.rt).noteLayerPos(off.req_slot, off.sparse_layer, self.pos);

    if (!api.core_mod.dryOn()) {
        const first_page: u32 = @intCast(old_pos / self.region_size);
        const last_page: u32 = @intCast((self.pos - 1) / self.region_size);
        const safe_seq: u64 = (if (signal_seq > 0) signal_seq else asOffload(off.rt).next_seq) + 1;
        for (0..off.tails.len) |i| {
            const f = &off.tails.frames[i];
            if (f.page_id >= first_page and f.page_id <= last_page) {
                f.write_seq = @max(f.write_seq, safe_seq);
            }
        }
        sealAgedTails(self, off);
    }
}

/// Chunked offload KV append supporting arbitrary `T` (including wide prefills `T = 64..4096`)
/// without exceeding `TailTracker` capacity or exhausting `slab_pool` tail pins.
pub fn dsaAppendKvOffloadChunked(self: *DsaState, k_in: Arr, v_in: Arr, s: api.Stream) !void {
    const off = &(self.offload orelse return error.Step5OffloadInactive);
    const sh = api.getShape(k_in);
    const t: usize = @intCast(sh[0]);
    if (t == 0) return;

    const max_chunk: usize = self.region_size * 2;
    if (t <= max_chunk) {
        const prep = try dsaPrepareTailSlabs(self, t, s);
        try dsaAppendKvOffloadPrepared(self, k_in, v_in, s, prep, 0);
        return;
    }

    var o: Ops = .{ .s = s };
    defer o.deinit();
    var c0: usize = 0;
    while (c0 < t) {
        const c1 = @min(t, c0 + max_chunk);
        const kc = try o.contiguous(try o.slice(k_in, 0, ci(c0), ci(c1)));
        const vc = try o.contiguous(try o.slice(v_in, 0, ci(c0), ci(c1)));
        const prep = try dsaPrepareTailSlabs(self, c1 - c0, s);
        try dsaAppendKvOffloadPrepared(self, kc, vc, s, prep, 0);
        if (!api.core_mod.dryOn() and
            (off.tails.len >= step5_offload.max_tail_frames - 2 or
                (asOffload(off.rt).hasDeferredSeals(off.req_slot) and asOffload(off.rt).manager.poolPtr().occupiedCount() + 4 >= asOffload(off.rt).n_slabs)))
        {
            try asOffload(off.rt).flushEpoch(s);
            asOffload(off.rt).flushDeferredSealsForSlot(off.req_slot, null, false);
            const cur_page: u32 = @intCast(self.pos / self.region_size);
            sealCompletedTailsNow(self, off, cur_page, asOffload(off.rt).keep_unsealed_tails);
        }
        c0 = c1;
    }
}

/// Seals all pinned tail slabs (including any partial boundary page) after syncing GPU,
/// used before `manager.endRequest(req_slot, commit_entry)` to persist 100% of pages to `.kvp`.
pub fn dsaSealAllTails(self: *DsaState, s: api.Stream) !void {
    const off = &(self.offload orelse return);
    if (api.core_mod.dryOn()) return;
    try asOffload(off.rt).flushEpoch(s);
    while (off.tails.len > 0) {
        const removed = off.tails.orderedRemove(0);
        asOffload(off.rt).sealTailNow(removed.slab);
    }
}

fn sealAgedTails(self: *DsaState, off: *DsaOffload) void {
    const cur_page: u32 = @intCast(self.pos / self.region_size);
    const keep: usize = asOffload(off.rt).keep_unsealed_tails;
    var i: usize = 0;
    while (i < off.tails.len and off.tails.len > keep) {
        const f = off.tails.frames[i];
        if (f.page_id < cur_page) {
            const removed = off.tails.orderedRemove(i);
            asOffload(off.rt).deferSeal(off.req_slot, removed.page_id, removed.slab, removed.write_seq);
        } else {
            i += 1;
        }
    }
}

fn sealCompletedTailsNow(self: *DsaState, off: *DsaOffload, before_page: u32, keep: usize) void {
    _ = self;
    var i: usize = 0;
    while (i < off.tails.len and off.tails.len > keep) {
        const f = off.tails.frames[i];
        if (f.page_id < before_page) {
            const removed = off.tails.orderedRemove(i);
            asOffload(off.rt).sealTailNow(removed.slab);
        } else {
            i += 1;
        }
    }
}

/// Appends `k [T, hkv, head_dim]` and `v [T, hkv, head_dim]` BF16 into the DSA K/V row store
/// (or directly into `slab_pool` when SSD KV-offload is attached).
pub fn dsaAppendKv(self: *DsaState, k_in: Arr, v_in: Arr, s: api.Stream) !void {
    if (self.offload != null) {
        return dsaAppendKvOffloadChunked(self, k_in, v_in, s);
    }
    const sh = api.getShape(k_in);
    const t: usize = @intCast(sh[0]);
    if (t == 0) return;
    if (self.kv_cfg.isQuant() and self.head_dim % 64 != 0) return error.Step5KvWidthUnsupported;
    const cols = self.hkv * self.head_dim;
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const kf = try o.reshape(try o.contiguous(k_in), &.{ ci(t), ci(cols) });
    const vf = try o.reshape(try o.contiguous(v_in), &.{ ci(t), ci(cols) });

    if (!self.kv_cfg.isQuant()) {
        const st = &self.kv_bf16.?;
        if (st.used + t > st.cap) {
            if (api.isStream(s) and api.engine.arenaActive()) {
                api.engine.setRefusal("step5_store.DsaState.appendKv: kv_bf16 growth refused during an active arena execution");
                return error.FixedBlocksHeld;
            }
            const owned = if (api.isStream(s)) api.engine.widePhase() else null;
            defer if (owned) |w| w.end();
            try st.reserveAppend(t, s);
        }
        try st.appendN(&.{ kf, vf }, t, s);
    } else {
        var ks = &self.k_qstore.?;
        var vs = &self.v_qstore.?;
        if (ks.used + t > ks.cap or vs.used + t > vs.cap) {
            if (api.isStream(s) and api.engine.arenaActive()) {
                api.engine.setRefusal("step5_store.DsaState.appendKv: quantized kv store growth refused during an active arena execution");
                return error.FixedBlocksHeld;
            }
            const owned = if (api.isStream(s)) api.engine.widePhase() else null;
            defer if (owned) |w| w.end();
            try ks.reserveAppend(t, s);
            try vs.reserveAppend(t, s);
        }
        if (self.kv_cfg.scheme == .sym_i8) {
            var kq = try step5_kv.quantizeSymI8Rows(s, kf, self.kv_cfg);
            defer kq.deinit();
            var vq = try step5_kv.quantizeSymI8Rows(s, vf, self.kv_cfg);
            defer vq.deinit();
            try ks.appendN(&.{ kq.q, kq.scales }, t, s);
            try vs.appendN(&.{ vq.q, vq.scales }, t, s);
            self.pos += t;
            return;
        }
        const try_fast = self.kv_cfg.bits == 8 and self.kv_cfg.group_size == 64 and api.isStream(s);
        if (try_fast) {
            const wrote = try step5_kv.appendQ8InPlace(
                s,
                kf,
                vf,
                .{ ks.buf(0), ks.buf(1), ks.buf(2), vs.buf(0), vs.buf(1), vs.buf(2) },
                ci(ks.used),
                0,
            );
            if (wrote) {
                ks.used += t;
                vs.used += t;
                self.pos += t;
                return;
            }
        }
        var kq = try step5_kv.quantizeRows(s, kf, self.kv_cfg);
        defer kq.deinit();
        var vq = try step5_kv.quantizeRows(s, vf, self.kv_cfg);
        defer vq.deinit();
        try ks.appendN(&.{ kq.q, kq.scales, kq.biases }, t, s);
        try vs.appendN(&.{ vq.q, vq.scales, vq.biases }, t, s);
    }
    self.pos += t;
}

/// Appends `index_k [T, proxy_dim]` and `index_z [T, proxy_dim]` BF16, compressing every completed
/// `region_size`-token block into FP8 E4M3fn summaries and retaining the ragged `< region_size` tail in-place
/// inside `pending_k_buf` / `pending_z_buf` (zero per-forward state allocation and zero buffer aliasing!).
pub fn dsaAppendIndex(self: *DsaState, index_k: Arr, index_z: Arr, s: api.Stream, use_gpu_kernel: bool) !void {
    const sh = api.getShape(index_k);
    const t: usize = @intCast(sh[0]);
    if (t == 0) return;

    var o: Ops = .{ .s = s };
    defer o.deinit();

    const k_cur = try o.contiguous(try o.cast(index_k, .bfloat16));
    const z_cur = try o.contiguous(try o.cast(index_z, .bfloat16));

    const prev_len = self.pending_len;
    const total = prev_len + t;
    const n_full = total / self.region_size;
    const rem = total % self.region_size;
    const block_sh = [_]c_int{ ci(self.region_size), ci(self.proxy_dim) };

    if (n_full > 0) {
        const full_toks = n_full * self.region_size;
        const take_cur = full_toks - prev_len;
        // Scope `o_full` so all references to `pending_*_buf` drop after `summary.appendN` settles,
        // leaving `pending_*_buf` sole (refcount == 1) for the subsequent in-place tail write.
        {
            var o_full: Ops = .{ .s = s };
            defer o_full.deinit();
            const kf = if (prev_len > 0) blk: {
                const pk = try o_full.slice(self.pending_k_buf.?, 0, 0, ci(prev_len));
                const ck = if (take_cur < t) try o_full.slice(k_cur, 0, 0, ci(take_cur)) else k_cur;
                break :blk try o_full.contiguous(try o_full.concat(&.{ pk, ck }, 0));
            } else if (take_cur < t)
                try o_full.contiguous(try o_full.slice(k_cur, 0, 0, ci(take_cur)))
            else
                k_cur;
            const zf = if (prev_len > 0) blk: {
                const pz = try o_full.slice(self.pending_z_buf.?, 0, 0, ci(prev_len));
                const cz = if (take_cur < t) try o_full.slice(z_cur, 0, 0, ci(take_cur)) else z_cur;
                break :blk try o_full.contiguous(try o_full.concat(&.{ pz, cz }, 0));
            } else if (take_cur < t)
                try o_full.contiguous(try o_full.slice(z_cur, 0, 0, ci(take_cur)))
            else
                z_cur;
            const sum_fp8 = if (use_gpu_kernel and api.streamIsGpu(s))
                try o_full.own(try step5_index.compressRegions(s, kf, zf, ci(self.region_size)))
            else
                try compressRegionsHost(&o_full, kf, zf, n_full, self.region_size, self.proxy_dim);
            if (self.summary.used + n_full > self.summary.cap) {
                if (api.isStream(s) and api.engine.arenaActive()) {
                    api.engine.setRefusal("step5_store.DsaState.appendIndex: summary growth refused during an active arena execution");
                    return error.FixedBlocksHeld;
                }
                const owned = if (api.isStream(s)) api.engine.widePhase() else null;
                defer if (owned) |w| w.end();
                try self.summary.reserveAppend(n_full, s);
            }
            try self.summary.appendN(&.{sum_fp8}, n_full, s);
        }
        if (rem > 0) {
            const rem_k = try o.contiguous(try o.slice(k_cur, 0, ci(take_cur), ci(t)));
            const rem_z = try o.contiguous(try o.slice(z_cur, 0, ci(take_cur), ci(t)));
            try writeFixedAt(&self.pending_k_buf, rem_k, 0, &block_sh, s);
            try writeFixedAt(&self.pending_z_buf, rem_z, 0, &block_sh, s);
        }
    } else if (rem > 0) {
        // `prev_len + t < region_size`: append directly into `[prev_len .. prev_len + t]` without reading `pending_*_buf`.
        try writeFixedAt(&self.pending_k_buf, k_cur, prev_len, &block_sh, s);
        try writeFixedAt(&self.pending_z_buf, z_cur, prev_len, &block_sh, s);
    }
    self.pending_len = rem;
}

/// Returns all `pos` live tokens `[pos, hkv, head_dim]` BF16 owned by `o`.
pub fn dsaReadAllKvBf16(self: *const DsaState, o: *Ops) !KvPair {
    if (self.pos == 0) return error.Step5EmptyDsaCache;
    var k2: Arr = undefined;
    var v2: Arr = undefined;
    if (!self.kv_cfg.isQuant()) {
        k2 = try o.own(try self.kv_bf16.?.held(0, o.s));
        v2 = try o.own(try self.kv_bf16.?.held(1, o.s));
    } else if (self.kv_cfg.scheme == .sym_i8) {
        const ks = &self.k_qstore.?;
        const vs = &self.v_qstore.?;
        k2 = try o.own(try step5_kv.dequantizeSymI8Rows(
            o.s,
            try o.own(try ks.held(0, o.s)),
            try o.own(try ks.held(1, o.s)),
            self.kv_cfg,
        ));
        v2 = try o.own(try step5_kv.dequantizeSymI8Rows(
            o.s,
            try o.own(try vs.held(0, o.s)),
            try o.own(try vs.held(1, o.s)),
            self.kv_cfg,
        ));
    } else if (self.kv_cfg.bits == 8 and self.kv_cfg.group_size == 64 and api.streamIsGpu(o.s)) {
        const ks = &self.k_qstore.?;
        const vs = &self.v_qstore.?;
        k2 = try o.own(try step5_kv.dequantQ8(o.s, ks.buf(0), ks.buf(1), ks.buf(2), ci(self.pos), 0, 0));
        v2 = try o.own(try step5_kv.dequantQ8(o.s, vs.buf(0), vs.buf(1), vs.buf(2), ci(self.pos), 0, 0));
    } else {
        const ks = &self.k_qstore.?;
        const vs = &self.v_qstore.?;
        k2 = try o.own(try step5_kv.dequantizeRows(
            o.s,
            try o.own(try ks.held(0, o.s)),
            try o.own(try ks.held(1, o.s)),
            try o.own(try ks.held(2, o.s)),
            self.kv_cfg,
        ));
        v2 = try o.own(try step5_kv.dequantizeRows(
            o.s,
            try o.own(try vs.held(0, o.s)),
            try o.own(try vs.held(1, o.s)),
            try o.own(try vs.held(2, o.s)),
            self.kv_cfg,
        ));
    }
    return .{
        .k = try o.reshape(k2, &.{ ci(self.pos), ci(self.hkv), ci(self.head_dim) }),
        .v = try o.reshape(v2, &.{ ci(self.pos), ci(self.hkv), ci(self.head_dim) }),
    };
}

/// Returns completed-region FP8 summaries `[completeRegions(), proxy_dim]` UINT8 owned by `o`.
pub fn dsaReadSummariesFp8(self: *const DsaState, o: *Ops) !Arr {
    return o.own(try self.summary.held(0, o.s));
}

pub fn dsaTruncate(self: *DsaState, new_pos: usize) !void {
    if (new_pos > self.pos) return error.Step5TruncatePastPos;
    if (self.proxy_dim > 0 and self.region_size > 1) {
        const cur_regions = @max(self.pos / self.region_size, self.summary.used);
        if ((new_pos / self.region_size) < cur_regions and (new_pos % self.region_size) != 0) {
            return error.Step5TruncateMidRegion;
        }
    }
    return truncateUnchecked(self, new_pos);
}

/// Truncates KV/summary lengths during rollback when the caller immediately restores `pending_*_buf` from a snapshot.
pub fn dsaTruncateForRollback(self: *DsaState, new_pos: usize) !void {
    if (new_pos > self.pos) return error.Step5TruncatePastPos;
    return truncateUnchecked(self, new_pos);
}

fn truncateUnchecked(self: *DsaState, new_pos: usize) !void {
    if (self.offload) |*off| {
        try asOffload(off.rt).truncateLayer(off.req_slot, off.sparse_layer, new_pos, &off.tails, api.stream());
    }
    if (self.kv_bf16) |*st| try st.truncate(new_pos);
    if (self.k_qstore) |*st| try st.truncate(new_pos);
    if (self.v_qstore) |*st| try st.truncate(new_pos);
    if (self.proxy_dim > 0) {
        const new_regions = new_pos / self.region_size;
        if (new_regions < self.summary.used) try self.summary.truncate(new_regions);
        self.pending_len = new_pos % self.region_size;
    } else {
        self.pending_len = 0;
    }
    self.pos = new_pos;
}

fn bf16Round(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return x;
    const lsb = (bits >> 16) & 1;
    return @bitCast((bits +% 0x7FFF +% lsb) & 0xFFFF_0000);
}

/// CPU/reference CSA block-8 compression matching `kernel.py:283-345` bit-for-bit (used on CPU stream or when `kernels_on=false`).
fn compressRegionsHost(o: *Ops, k: Arr, z: Arr, n_regions: usize, rsize: usize, d: usize) !Arr {
    const gpa = std.heap.c_allocator;
    const kf = try o.contiguous(try o.cast(k, .float32));
    const zf = try o.contiguous(try o.cast(z, .float32));
    try api.eval(kf);
    try api.eval(zf);
    const total = n_regions * rsize * d;
    const kd = (try api.data(f32, kf))[0..total];
    const zd = (try api.data(f32, zf))[0..total];

    const out = try gpa.alloc(u8, n_regions * d);
    defer gpa.free(out);

    for (0..n_regions) |r| {
        const base = r * rsize * d;
        var shift: f32 = -std.math.inf(f32);
        for (0..rsize * d) |i| shift = @max(shift, zd[base + i]);
        for (0..d) |c| {
            var denom: f32 = 0.0;
            var num: f32 = 0.0;
            for (0..rsize) |t| {
                const idx = base + t * d + c;
                const w = @exp(zd[idx] - shift);
                denom += w;
                num += w * kd[idx];
            }
            const val: f32 = if (denom > 0.0) num / @max(denom, 1e-20) else 0.0;
            out[r * d + c] = step5_index.hostF32ToE4m3(bf16Round(val));
        }
    }
    return o.own(try api.newData(out.ptr, &.{ ci(n_regions), ci(d) }, .uint8));
}

// ── Tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

test "step5 store: chunked DSA index compression matches single-chunk compression byte-for-byte" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const n_tok: usize = 20;
    const d: usize = 64;
    var prng = std.Random.DefaultPrng.init(555);
    const k_buf = try testing.allocator.alloc(f32, n_tok * d);
    defer testing.allocator.free(k_buf);
    const z_buf = try testing.allocator.alloc(f32, n_tok * d);
    defer testing.allocator.free(z_buf);
    for (k_buf) |*v| v.* = @floatCast(prng.random().floatNorm(f64));
    for (z_buf) |*v| v.* = @floatCast(prng.random().floatNorm(f64));

    var o: Ops = .{ .s = s };
    defer o.deinit();
    const k_all = try o.cast(try o.own(try api.newData(k_buf.ptr, &.{ ci(n_tok), ci(d) }, .float32)), .bfloat16);
    const z_all = try o.cast(try o.own(try api.newData(z_buf.ptr, &.{ ci(n_tok), ci(d) }, .float32)), .bfloat16);

    // Single chunk of 20 -> 2 complete regions + 4 pending
    var st1 = DsaState.init(4, 192, d, 8, .dense);
    defer st1.deinit();
    try dsaAppendIndex(&st1, k_all, z_all, s, true);
    try testing.expectEqual(@as(usize, 2), st1.completeRegions());
    try testing.expectEqual(@as(usize, 4), st1.pending_len);

    // Split 5 + 7 + 8 = 20 -> must produce identical FP8 summary bytes!
    var st2 = DsaState.init(4, 192, d, 8, .dense);
    defer st2.deinit();
    for ([_][2]c_int{ .{ 0, 5 }, .{ 5, 12 }, .{ 12, 20 } }) |span| {
        try dsaAppendIndex(&st2, try o.slice(k_all, 0, span[0], span[1]), try o.slice(z_all, 0, span[0], span[1]), s, true);
    }
    try testing.expectEqual(@as(usize, 2), st2.completeRegions());
    try testing.expectEqual(@as(usize, 4), st2.pending_len);

    const s1 = try dsaReadSummariesFp8(&st1, &o);
    const s2 = try dsaReadSummariesFp8(&st2, &o);
    try api.eval(s1);
    try api.eval(s2);
    const b1 = (try api.data(u8, s1))[0 .. 2 * d];
    const b2 = (try api.data(u8, s2))[0 .. 2 * d];
    try testing.expectEqualSlices(u8, b1, b2);
}

test "step5 store: DsaState.truncate refuses cross-region mid-block truncation and supports rollback helper" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const n_tok: usize = 24;
    const d: usize = 64;
    var prng = std.Random.DefaultPrng.init(9911);
    const k_buf = try testing.allocator.alloc(f32, n_tok * d);
    defer testing.allocator.free(k_buf);
    const z_buf = try testing.allocator.alloc(f32, n_tok * d);
    defer testing.allocator.free(z_buf);
    const kv_buf = try testing.allocator.alloc(f32, n_tok * 4 * 192);
    defer testing.allocator.free(kv_buf);
    for (k_buf) |*v| v.* = @floatCast(prng.random().floatNorm(f64));
    for (z_buf) |*v| v.* = @floatCast(prng.random().floatNorm(f64));
    for (kv_buf) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.2);

    var o: Ops = .{ .s = s };
    defer o.deinit();
    const k_all = try o.cast(try o.own(try api.newData(k_buf.ptr, &.{ ci(n_tok), ci(d) }, .float32)), .bfloat16);
    const z_all = try o.cast(try o.own(try api.newData(z_buf.ptr, &.{ ci(n_tok), ci(d) }, .float32)), .bfloat16);
    const kv_all = try o.cast(try o.own(try api.newData(kv_buf.ptr, &.{ ci(n_tok), 4, 192 }, .float32)), .bfloat16);

    // 1. Exact region multiple (16 toks -> pending_k_buf == null): cross-region mid-block truncate(11) MUST fail!
    var st = DsaState.init(4, 192, d, 8, .dense);
    defer st.deinit();
    try dsaAppendKv(&st, try o.slice(kv_all, 0, 0, 16), try o.slice(kv_all, 0, 0, 16), s);
    try dsaAppendIndex(&st, try o.slice(k_all, 0, 0, 16), try o.slice(z_all, 0, 0, 16), s, true);
    try expectError(error.Step5TruncateMidRegion, dsaTruncate(&st, 11));
    try testing.expectEqual(@as(usize, 16), st.pos);
    try testing.expectEqual(@as(usize, 2), st.completeRegions());
    try testing.expectEqual(@as(usize, 0), st.pending_len);

    // Region-aligned truncation (16 -> 8) MUST succeed!
    try dsaTruncate(&st, 8);
    try testing.expectEqual(@as(usize, 8), st.pos);
    try testing.expectEqual(@as(usize, 1), st.completeRegions());
    try testing.expectEqual(@as(usize, 0), st.pending_len);

    // 2. Append 11 more (total 19 -> 2 complete + 3 pending): cross-region mid-block truncate(11) MUST fail!
    try dsaAppendKv(&st, try o.slice(kv_all, 0, 8, 19), try o.slice(kv_all, 0, 8, 19), s);
    try dsaAppendIndex(&st, try o.slice(k_all, 0, 8, 19), try o.slice(z_all, 0, 8, 19), s, true);
    try expectError(error.Step5TruncateMidRegion, dsaTruncate(&st, 11));
    try testing.expectEqual(@as(usize, 19), st.pos);
    try testing.expectEqual(@as(usize, 3), st.pending_len);

    // Same-region truncation (19 -> 17) MUST succeed and preserve pending_k_buf[0..1], matching single-pass at 24!
    try dsaTruncate(&st, 17);
    try testing.expectEqual(@as(usize, 17), st.pos);
    try testing.expectEqual(@as(usize, 1), st.pending_len);
    try dsaAppendKv(&st, try o.slice(kv_all, 0, 17, 24), try o.slice(kv_all, 0, 17, 24), s);
    try dsaAppendIndex(&st, try o.slice(k_all, 0, 17, 24), try o.slice(z_all, 0, 17, 24), s, true);

    var ref_st = DsaState.init(4, 192, d, 8, .dense);
    defer ref_st.deinit();
    try dsaAppendKv(&ref_st, kv_all, kv_all, s);
    try dsaAppendIndex(&ref_st, k_all, z_all, s, true);
    const got_sum = try dsaReadSummariesFp8(&st, &o);
    const want_sum = try dsaReadSummariesFp8(&ref_st, &o);
    try api.eval(got_sum);
    try api.eval(want_sum);
    const gb = (try api.data(u8, got_sum))[0 .. 3 * d];
    const wb = (try api.data(u8, want_sum))[0 .. 3 * d];
    try testing.expectEqualSlices(u8, wb, gb);

    // 3. `truncateForRollback` allows arbitrary rollback (caller immediately restores pending_*_buf).
    try dsaTruncateForRollback(&st, 11);
    try testing.expectEqual(@as(usize, 11), st.pos);
    try testing.expectEqual(@as(usize, 1), st.completeRegions());
    try testing.expectEqual(@as(usize, 3), st.pending_len);
}

test "step5 store: SlidingState.ensureAllocated refills missing scale/bias buffers and KV quant refuses head_dim % 64 != 0" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    // Non-multiple-of-64 head_dim refused on quantized sliding and DSA stores.
    var bad_sl = SlidingState.init(8, 2, 96, kv_quant.KVQuantConfig.affine(8));
    defer bad_sl.deinit();
    try expectError(error.Step5KvWidthUnsupported, bad_sl.reserve(s));

    var bad_dsa = DsaState.init(2, 96, 64, 8, kv_quant.KVQuantConfig.affine(4));
    defer bad_dsa.deinit();
    try expectError(error.Step5KvWidthUnsupported, bad_dsa.reserveFor(8, s));

    // Partial quant allocation (e.g. `k_s` or `v_b` dropped as non-sole while `k_q`/`v_q` remain) must reallocate all 6.
    var sl = SlidingState.init(8, 2, 192, kv_quant.KVQuantConfig.affine(8));
    defer sl.deinit();
    try sl.reserve(s);
    api.free(sl.k_s.?);
    sl.k_s = null;
    api.free(sl.v_b.?);
    sl.v_b = null;

    var o: Ops = .{ .s = s };
    defer o.deinit();
    const kv = try o.zeros(&.{ 2, 2, 192 }, .bfloat16);
    try slidingAppend(&sl, kv, kv, s);
    try testing.expect(sl.k_s != null and sl.v_b != null);
    try testing.expectEqual(@as(usize, 2), sl.pos);
}

test "step5 store: writeFixedAt refuses held, missing, or mismatched slots inside active wide arena without PlanEscape or poison" {
    try api.requireGpu();
    const core = @import("../tensor/core.zig");
    const was = api.engine.enabled;
    api.engine.enable();
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    var slot: ?Arr = null;
    defer if (slot) |a| api.free(a);
    {
        const w = core.widePhase();
        defer w.end();
        slot = (try mlx_pages.ringBuffer(&.{ 4, 2 }, .float32, s)).array;
    }
    const ptr0 = api.engine.storePointer(slot.?);
    var held_view = try api.slice(slot.?, &.{ 0, 0 }, &.{ 2, 2 }, &.{ 1, 1 });
    defer if (held_view.ctx != null) api.free(held_view);

    {
        try core.beginWide();
        errdefer core.abortWide();
        {
            const vals = [_]f32{ 1, 2, 3, 4 };
            const src = try api.newData(&vals, &.{ 2, 2 }, .float32);
            defer api.free(src);

            var empty_slot: ?Arr = null;
            defer if (empty_slot) |a| api.free(a);
            try expectError(error.FixedBlocksHeld, writeFixedAt(&empty_slot, src, 0, &.{ 4, 2 }, s));
            try testing.expect(empty_slot == null);
            try expectError(error.FixedBlocksHeld, writeFixedAt(&slot, src, 0, &.{ 4, 2 }, s));
            try expectError(error.FixedBlocksHeld, writeFixedAt(&slot, src, 0, &.{ 8, 2 }, s));
            try expectError(error.Step5PointMismatch, writeFixedAt(&slot, src, 0, &.{ 4, 2, 1 }, s));
            try testing.expectEqual(ptr0, api.engine.storePointer(slot.?));
            _ = core.takeRefusal();
        }
        try core.endWide();
    }

    api.free(held_view);
    held_view = api.empty();
    {
        try core.beginWide();
        errdefer core.abortWide();
        {
            const vals2 = [_]f32{ 5, 6, 7, 8 };
            const src2 = try api.newData(&vals2, &.{ 2, 2 }, .float32);
            defer api.free(src2);
            try writeFixedAt(&slot, src2, 2, &.{ 4, 2 }, s);
        }
        try core.endWide();
    }
    try testing.expectEqual(ptr0, api.engine.storePointer(slot.?));
    try api.eval(slot.?);
    try testing.expectEqualSlices(f32, &.{ 5, 6, 7, 8 }, (try api.data(f32, slot.?))[4..8]);
}
