//! Four-rank fast-path mesh exchange (`exchangeFour`) and zero-credit fixed-bucket sum/gather (`sumFixed`, `sumFixedChunked`, `gatherFixed`).
const std = @import("std");
const log = @import("../../log.zig");
const rpc = @import("../rpc.zig");
const contract = @import("../contract.zig");
const common = @import("common.zig");
const reduce = @import("reduce.zig");
const transport = @import("transport.zig");
const c = common.c;
const MAX_PEERS = common.MAX_PEERS;
const PIPELINE = common.PIPELINE;
const MAX_BUFFER_SIZE = common.MAX_BUFFER_SIZE;
const DType = common.DType;
const RECV_POOL = common.RECV_POOL;
const MAX_SEND_WR = common.MAX_SEND_WR;
const MAX_RECV_WR = common.MAX_RECV_WR;
const TB5_MAX_POSTED_RECV_BYTES = common.TB5_MAX_POSTED_RECV_BYTES;
const FailureState = common.FailureState;
const ArrivedRecv = common.ArrivedRecv;
const reduceAddTwoSlice = reduce.reduceAddTwoSlice;
const SharedBuffer = transport.SharedBuffer;
const WrId = transport.WrId;

const four_exchange_alignment = 64;

pub fn fitsFourExchange(payload: usize, capacity: usize) bool {
    // Rounding the capacity down also handles payloads too large to round up.
    return payload <= std.mem.alignBackward(usize, capacity, four_exchange_alignment);
}

pub const MeshPeer = struct {
    ctx: *anyopaque,
    recv_data_fn: *const fn (*anyopaque, u8) [*]const u8,
    arrived_len_fn: *const fn (*anyopaque) usize,
    pending_sends_fn: *const fn (*anyopaque) usize,
    post_recv_bytes_fn: *const fn (*anyopaque, usize, usize) anyerror!void,
    announce_ready_fn: *const fn (*anyopaque) anyerror!void,
    await_ready_fn: *const fn (*anyopaque, ?*[PIPELINE]usize) anyerror!void,
    poll_events_fn: *const fn (*anyopaque, ?*[PIPELINE]usize) anyerror!usize,
    pop_arrived_fn: *const fn (*anyopaque) ?ArrivedRecv,

    pub fn from(comptime T: type, ptr: *T) MeshPeer {
        const Adapter = struct {
            fn recvData(ctx: *anyopaque, slot: u8) [*]const u8 {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.recv_pool[slot].data;
            }
            fn arrivedLen(ctx: *anyopaque) usize {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.arrived_len;
            }
            fn pendingSends(ctx: *anyopaque) usize {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.pending_sends;
            }
            fn postRecvBytes(ctx: *anyopaque, slot: usize, bytes: usize) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.postRecvBytes(slot, bytes);
            }
            fn announceReady(ctx: *anyopaque) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.announceReady();
            }
            fn awaitReady(ctx: *anyopaque, done: ?*[PIPELINE]usize) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.awaitReady(done);
            }
            fn pollEvents(ctx: *anyopaque, done: ?*[PIPELINE]usize) anyerror!usize {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.pollEvents(done);
            }
            fn popArrived(ctx: *anyopaque) ?ArrivedRecv {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.popArrived();
            }
        };
        return .{
            .ctx = @ptrCast(ptr),
            .recv_data_fn = Adapter.recvData,
            .arrived_len_fn = Adapter.arrivedLen,
            .pending_sends_fn = Adapter.pendingSends,
            .post_recv_bytes_fn = Adapter.postRecvBytes,
            .announce_ready_fn = Adapter.announceReady,
            .await_ready_fn = Adapter.awaitReady,
            .poll_events_fn = Adapter.pollEvents,
            .pop_arrived_fn = Adapter.popArrived,
        };
    }

    fn postRecvBytes(self: MeshPeer, slot: usize, bytes: usize) !void {
        return self.post_recv_bytes_fn(self.ctx, slot, bytes);
    }
    pub fn announceReady(self: MeshPeer) !void {
        return self.announce_ready_fn(self.ctx);
    }
    fn awaitReady(self: MeshPeer, done: ?*[PIPELINE]usize) !void {
        return self.await_ready_fn(self.ctx, done);
    }
    fn pollEvents(self: MeshPeer, done: ?*[PIPELINE]usize) !usize {
        return self.poll_events_fn(self.ctx, done);
    }
    fn popArrived(self: MeshPeer) ?ArrivedRecv {
        return self.pop_arrived_fn(self.ctx);
    }
};

pub const FourExchangeHost = struct {
    ctx: *anyopaque,
    rank: usize,
    peers: []const MeshPeer,
    drain_wire_sends_fn: *const fn (*anyopaque, usize) anyerror!void,
    send_buf_slice_fn: *const fn (*anyopaque, usize, usize) []u8,
    post_send_all_bytes_fn: *const fn (*anyopaque, usize, usize, usize) anyerror!void,

    pub fn from(comptime T: type, ptr: *T, peers: []const MeshPeer) FourExchangeHost {
        const Adapter = struct {
            fn drainWireSends(ctx: *anyopaque, w: usize) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.drainWireSends(w);
            }
            fn sendBufSlice(ctx: *anyopaque, w: usize, slot: usize) []u8 {
                const self: *T = @ptrCast(@alignCast(ctx));
                const b = self.sendBuf(w, slot);
                return b.data[0..b.num_bytes];
            }
            fn postSendAllBytes(ctx: *anyopaque, w: usize, slot: usize, bytes: usize) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.postSendAllBytes(w, slot, bytes);
            }
        };
        return .{
            .ctx = @ptrCast(ptr),
            .rank = ptr.rank,
            .peers = peers,
            .drain_wire_sends_fn = Adapter.drainWireSends,
            .send_buf_slice_fn = Adapter.sendBufSlice,
            .post_send_all_bytes_fn = Adapter.postSendAllBytes,
        };
    }
};

pub const FixedPeer = struct {
    ctx: *anyopaque,
    failure: ?*FailureState,
    recv_data_fn: *const fn (*anyopaque, u8) [*]const u8,
    arrived_len_fn: *const fn (*anyopaque) usize,
    pending_sends_fn: *const fn (*anyopaque) usize,
    post_recv_bytes_fn: *const fn (*anyopaque, usize, usize) anyerror!void,
    post_send_bytes_fn: *const fn (*anyopaque, *const SharedBuffer, usize, u64) anyerror!void,
    poll_events_fn: *const fn (*anyopaque, ?*[PIPELINE]usize) anyerror!usize,
    pop_arrived_fn: *const fn (*anyopaque) ?ArrivedRecv,
    reset_stall_fn: *const fn (*anyopaque) void,

    pub fn from(comptime T: type, ptr: *T) FixedPeer {
        const Adapter = struct {
            fn recvData(ctx: *anyopaque, slot: u8) [*]const u8 {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.recv_pool[slot].data;
            }
            fn arrivedLen(ctx: *anyopaque) usize {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.arrived_len;
            }
            fn pendingSends(ctx: *anyopaque) usize {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.pending_sends;
            }
            fn postRecvBytes(ctx: *anyopaque, slot: usize, bytes: usize) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.postRecvBytes(slot, bytes);
            }
            fn postSendBytes(ctx: *anyopaque, tx: *const SharedBuffer, bytes: usize, wr_id: u64) anyerror!void {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.postSendBytes(tx, bytes, wr_id);
            }
            fn pollEvents(ctx: *anyopaque, done: ?*[PIPELINE]usize) anyerror!usize {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.pollEvents(done);
            }
            fn popArrived(ctx: *anyopaque) ?ArrivedRecv {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.popArrived();
            }
            fn resetStall(ctx: *anyopaque) void {
                if (comptime @hasDecl(T, "resetStall")) {
                    const self: *T = @ptrCast(@alignCast(ctx));
                    self.resetStall();
                }
            }
        };
        return .{
            .ctx = @ptrCast(ptr),
            .failure = if (comptime @hasField(T, "failure")) ptr.failure else null,
            .recv_data_fn = Adapter.recvData,
            .arrived_len_fn = Adapter.arrivedLen,
            .pending_sends_fn = Adapter.pendingSends,
            .post_recv_bytes_fn = Adapter.postRecvBytes,
            .post_send_bytes_fn = Adapter.postSendBytes,
            .poll_events_fn = Adapter.pollEvents,
            .pop_arrived_fn = Adapter.popArrived,
            .reset_stall_fn = Adapter.resetStall,
        };
    }

    fn postRecvBytes(self: FixedPeer, slot: usize, bytes: usize) !void {
        return self.post_recv_bytes_fn(self.ctx, slot, bytes);
    }
    fn postSendBytes(self: FixedPeer, tx: *const SharedBuffer, bytes: usize, wr_id: u64) !void {
        return self.post_send_bytes_fn(self.ctx, tx, bytes, wr_id);
    }
    fn pollEvents(self: FixedPeer, done: ?*[PIPELINE]usize) !usize {
        return self.poll_events_fn(self.ctx, done);
    }
    fn popArrived(self: FixedPeer) ?ArrivedRecv {
        return self.pop_arrived_fn(self.ctx);
    }
    fn resetStall(self: FixedPeer) void {
        self.reset_stall_fn(self.ctx);
    }
};

/// Every peer posts its receives and announces them before any rank waits for readiness or sends.
pub fn prepareMeshReceives(peers: []const MeshPeer, rank: usize, chunks: usize, bytes: usize) !void {
    std.debug.assert(chunks <= PIPELINE);
    for (peers, 0..) |conn, peer| {
        if (peer == rank) continue;
        for (0..chunks) |slot| try conn.postRecvBytes(slot, bytes);
        try conn.announceReady();
    }
    for (peers, 0..) |conn, peer| {
        if (peer != rank) try conn.awaitReady(null);
    }
}

/// One padded payload to each of three peers, then a rank-ordered BF16 sum or a gather.
pub fn exchangeFour(comptime op: enum { bf16_sum, gather }, host: FourExchangeHost, w: usize, input: []const u8, out: [*]u8) !void {
    try host.drain_wire_sends_fn(host.ctx, w);
    const local = host.send_buf_slice_fn(host.ctx, w, 0);
    if (!fitsFourExchange(input.len, local.len)) return error.JacclSendTooLarge;
    const bytes = std.mem.alignForward(usize, input.len, four_exchange_alignment);
    @memcpy(local[0..input.len], input);
    @memset(local[input.len..bytes], 0);
    var parts: [4][*]const u8 = undefined;
    parts[host.rank] = local.ptr;
    try prepareMeshReceives(host.peers, host.rank, 1, bytes);
    try host.post_send_all_bytes_fn(host.ctx, w, 0, bytes);
    for (host.peers, 0..) |conn, p| {
        if (p == host.rank) continue;
        while (conn.arrived_len_fn(conn.ctx) == 0 or conn.pending_sends_fn(conn.ctx) != 0) _ = try conn.pollEvents(null);
        parts[p] = conn.recv_data_fn(conn.ctx, conn.popArrived().?.slot);
    }
    switch (op) {
        .bf16_sum => c.ibv_shim_bf16_sum4(@ptrCast(@alignCast(parts[0])), @ptrCast(@alignCast(parts[1])), @ptrCast(@alignCast(parts[2])), @ptrCast(@alignCast(parts[3])), @ptrCast(@alignCast(out)), input.len / 2),
        .gather => for (parts, 0..) |part, rank| @memcpy(out[rank * input.len ..][0..input.len], part[0..input.len]),
    }
}

/// Fixed payload buckets for zero-credit sums/gathers (TP2 and TP4).
/// Apple macOS TB5 `librdma` caps QPs at 3 per PD (1 base mesh QP + 2 fixed QPs), so two buckets
/// cover 100% of single-row decode (`Bucket 0 = 16 KiB`: DS4.1 10,240 B, Mistral-5 Nano 7,680 B,
/// Mistral-5 Flash fused `[5632 || 1536]` 14,336 B), single-frame multi-row verify widths (`Bucket 1 = 60 KiB`),
/// and 2-rank multi-frame zero-credit verify widths (`60..480 KiB`, 2..8 frames on Bucket 1 using 4 pre-posted
/// receives: `240 KiB << 4 MiB` TB5 cap, 0 extra QPs).
pub const fixed_sum_bucket_bytes = [_]usize{
    16384, // 16 KiB: T=1 for DS4.1 (10,240 B) and Mistral-5 Nano/Flash (7,680 / 14,336 B)
    61440, // 60 KiB: multi-row verify single-frame & 2..8-frame chunked (60..480 KiB) on 2-rank meshes
};

/// Pre-posted receive depth per fixed bucket.
/// Bucket 0 uses depth 2 (`W = 1`, `D = 2 >= 2*W`).
/// Bucket 1 uses depth 4 (`4 * 60 KiB = 240 KiB << 4 MiB` TB5 cap, `<= RECV_POOL`) so 2-rank
/// `sumFixedChunked` pipelines `W = 2` frames in flight with `D = 4 >= 2*W`, proving zero UC RX
/// underrun across arbitrary back-to-back single- and multi-frame collectives.
pub const fixed_sum_bucket_recv_depth = [_]usize{
    2,
    4,
};

pub const fixed_chunked_bucket_idx: usize = 1;
pub const fixed_chunked_window: usize = 2;
pub const fixed_chunked_max_frames: usize = 8;
pub const fixed_sum_chunked_max_bytes: usize = fixed_sum_bucket_bytes[fixed_chunked_bucket_idx] * fixed_chunked_max_frames;

comptime {
    std.debug.assert(fixed_sum_bucket_bytes.len > 0);
    std.debug.assert(fixed_sum_bucket_recv_depth.len == fixed_sum_bucket_bytes.len);
    std.debug.assert(fixed_chunked_bucket_idx < fixed_sum_bucket_bytes.len);
    for (fixed_sum_bucket_bytes, fixed_sum_bucket_recv_depth, 0..) |cap, depth, idx| {
        std.debug.assert(cap > 0 and (cap & 1) == 0 and cap <= MAX_BUFFER_SIZE);
        std.debug.assert(depth >= 2 and depth <= RECV_POOL);
        std.debug.assert(cap * depth < TB5_MAX_POSTED_RECV_BYTES);
        std.debug.assert(depth <= MAX_RECV_WR);
        if (idx > 0) std.debug.assert(cap > fixed_sum_bucket_bytes[idx - 1]);
    }
    contract.WireGeometry.bf16Row(5120).validateBucket0(fixed_sum_bucket_bytes[0]) catch @compileError("DS4.1 T=1 row exceeds Bucket 0");
    contract.WireGeometry.bf16Row(3840).validateBucket0(fixed_sum_bucket_bytes[0]) catch @compileError("Mistral-5 Nano T=1 fused row exceeds Bucket 0");
    contract.WireGeometry.bf16Row(7168).validateBucket0(fixed_sum_bucket_bytes[0]) catch @compileError("Mistral-5 Flash T=1 fused row exceeds Bucket 0");
    // UC RX-underrun safety invariant: D >= 2 * W guarantees P_A - S_B >= D - 2*W >= 0 across back-to-back collectives.
    std.debug.assert(fixed_sum_bucket_recv_depth[fixed_chunked_bucket_idx] >= 2 * fixed_chunked_window);
    // Multi-frame TX & CQ capacity: rotated PIPELINE slots * max_frames fits inside MAX_SEND_WR, CQ depth, and one send buffer.
    std.debug.assert(PIPELINE * fixed_chunked_max_frames <= MAX_SEND_WR);
    std.debug.assert(PIPELINE * fixed_chunked_max_frames + fixed_sum_bucket_recv_depth[fixed_chunked_bucket_idx] <= MAX_SEND_WR + MAX_RECV_WR);
    std.debug.assert(fixed_sum_chunked_max_bytes <= MAX_BUFFER_SIZE);
    // Bucket 1 wire size is 64-byte aligned (hence element-aligned for all DTypes: 1, 2, 4 B).
    std.debug.assert(fixed_sum_bucket_bytes[fixed_chunked_bucket_idx] % 64 == 0);
}

/// Smallest zero-credit fixed-sum bucket (`16 KiB`).
pub const fixed_sum_bytes = fixed_sum_bucket_bytes[0];

pub fn fixedBucketIndex(total_bytes: usize) ?usize {
    if (total_bytes == 0 or (total_bytes & 1) != 0) return null;
    for (fixed_sum_bucket_bytes, 0..) |cap, idx| {
        if (total_bytes <= cap) return idx;
    }
    return null;
}

pub const FixedChunkPlan = struct {
    frame_bytes: usize,
    n_frames: usize,
    last_frame_bytes: usize,
};

/// Plans a 2..`max_frames` element-aligned split of `total_bytes` across fixed-size `wire_bytes` frames.
/// Returns null if `total_bytes` fits in a single frame, exceeds `max_frames * frame_bytes`,
/// is zero, or is not a multiple of `dt.elemBytes()`.
pub fn fixedChunkPlan(dt: DType, total_bytes: usize, wire_bytes: usize, max_frames: usize) ?FixedChunkPlan {
    const elem_b = dt.elemBytes();
    if (total_bytes == 0 or (total_bytes % elem_b) != 0) return null;
    if (max_frames < 2) return null;
    const frame_bytes = (wire_bytes / elem_b) * elem_b;
    if (frame_bytes == 0) return null;
    if (total_bytes <= frame_bytes) return null;
    const n_frames = (total_bytes + frame_bytes - 1) / frame_bytes;
    if (n_frames > max_frames) return null;
    const last_frame_bytes = total_bytes - (n_frames - 1) * frame_bytes;
    return .{
        .frame_bytes = frame_bytes,
        .n_frames = n_frames,
        .last_frame_bytes = last_frame_bytes,
    };
}

pub fn allFixedQueuesReady(channel: rpc.Channel, local_error: ?anyerror, size: usize) !bool {
    std.debug.assert(size > 0 and size <= MAX_PEERS);
    const ready = [1]u8{@intFromBool(local_error == null)};
    var peers: [MAX_PEERS]u8 = undefined;
    try channel.allGather(&ready, peers[0..size]);
    if (local_error) |err| log.warn("[jaccl] fixed BF16 queue unavailable: {s}\n", .{@errorName(err)});
    return std.mem.indexOfScalar(u8, peers[0..size], 0) == null;
}

pub fn primeFixedReceivesDepth(conn: FixedPeer, wire_bytes: usize, depth: usize) !void {
    std.debug.assert(depth >= 2 and depth <= RECV_POOL);
    for (0..depth) |slot| try conn.postRecvBytes(slot, wire_bytes);
}

pub fn primeFixedReceives(conn: FixedPeer, wire_bytes: usize) !void {
    return primeFixedReceivesDepth(conn, wire_bytes, 2);
}

fn fixedFailureLatched(peers: []const FixedPeer, rank: usize) bool {
    for (peers, 0..) |conn, peer| {
        if (peer == rank) continue;
        if (conn.failure) |f| if (f.isFailed() or f.isCancelled()) return true;
    }
    return false;
}

fn latchFixedFailure(peers: []const FixedPeer, rank: usize) void {
    for (peers, 0..) |conn, peer| {
        if (peer == rank) continue;
        if (conn.failure) |f| f.failed.store(true, .release);
    }
}

pub fn drainFixedSends(peers: []const FixedPeer, rank: usize) void {
    for (peers, 0..) |conn, peer| {
        if (peer == rank) continue;
        while (conn.pending_sends_fn(conn.ctx) > 0) {
            _ = conn.pollEvents(null) catch break;
        }
    }
}

pub const FixedSendTracker = struct {
    slot: usize = 0,
    pending: [PIPELINE]usize = @splat(0),
    bucket: [PIPELINE]?usize = @splat(null),

    pub fn reap(self: *FixedSendTracker, bucket_idx: usize, done: [PIPELINE]usize) void {
        for (0..PIPELINE) |s| {
            if (done[s] > 0 and self.bucket[s] == bucket_idx) {
                self.pending[s] -|= done[s];
                if (self.pending[s] == 0) self.bucket[s] = null;
            }
        }
    }

    pub fn hasPendingBucket(self: *const FixedSendTracker, bucket_idx: usize) bool {
        for (0..PIPELINE) |s| {
            if (self.bucket[s] == bucket_idx and self.pending[s] > 0) return true;
        }
        return false;
    }

    pub fn clearBucket(self: *FixedSendTracker, bucket_idx: usize) void {
        for (0..PIPELINE) |s| {
            if (self.bucket[s] == bucket_idx) {
                self.pending[s] = 0;
                self.bucket[s] = null;
            }
        }
    }
};

pub fn drainFixedSlotWith(
    tracker: *FixedSendTracker,
    buckets: []const ?[]const FixedPeer,
    rank: usize,
    slot: usize,
) !void {
    std.debug.assert(slot < PIPELINE);
    if (tracker.pending[slot] == 0) return;
    const b_idx = tracker.bucket[slot] orelse {
        tracker.pending[slot] = 0;
        return;
    };
    const peers = (if (b_idx < buckets.len) buckets[b_idx] else null) orelse {
        tracker.pending[slot] = 0;
        tracker.bucket[slot] = null;
        return;
    };
    for (peers, 0..) |conn, p| {
        if (p != rank) conn.resetStall();
    }
    while (tracker.pending[slot] > 0) {
        var any_pending = false;
        var done: [PIPELINE]usize = @splat(0);
        for (peers, 0..) |conn, p| {
            if (p == rank or conn.pending_sends_fn(conn.ctx) == 0) continue;
            any_pending = true;
            _ = try conn.pollEvents(&done);
        }
        if (!any_pending) {
            tracker.pending[slot] = 0;
            tracker.bucket[slot] = null;
            break;
        }
        tracker.reap(b_idx, done);
    }
}

pub fn drainAllFixedSendsWith(
    tracker: *FixedSendTracker,
    buckets: []const ?[]const FixedPeer,
    rank: usize,
) !void {
    for (0..PIPELINE) |s| {
        if (tracker.pending[s] != 0) try drainFixedSlotWith(tracker, buckets, rank, s);
    }
}

/// Optional early completion signal fired as soon as the output buffer is written, before RX slots are re-posted.
pub const ReadySignal = struct {
    ptr: *std.atomic.Value(u32),
    value: u32,
    signalled: bool = false,

    pub inline fn fire(self: *ReadySignal) void {
        if (!self.signalled) {
            self.ptr.store(self.value, .release);
            self.signalled = true;
        }
    }
};

/// Zero-credit fixed-bucket BF16 sum across 2 or 4 ranks.
/// Each peer keeps two receives pre-posted at `wire_bytes` and re-posts after reduction.
/// When `tracker` is provided, sends rotate across `tx_slot` (0/1) and return as soon as peer
/// receives arrive, overlapping local TX completion with the next GPU layer.
/// When `ready` is provided, it fires immediately after `out` is written and before re-posting receives
/// so a spinning GPU consumer resumes in parallel with `ibv_post_recv`.
pub fn sumFixed(
    peers: []const FixedPeer,
    rank: usize,
    wire_bytes: usize,
    tx: *SharedBuffer,
    tx_slot: usize,
    bucket_idx: usize,
    tracker: ?*FixedSendTracker,
    ready: ?*ReadySignal,
    input: []const u8,
    out: [*]u8,
) !void {
    std.debug.assert(peers.len == 2 or peers.len == 4);
    std.debug.assert(tx_slot < PIPELINE);
    std.debug.assert(wire_bytes <= tx.num_bytes);
    std.debug.assert(input.len > 0 and (input.len & 1) == 0 and input.len <= wire_bytes);
    if (fixedFailureLatched(peers, rank)) return error.JacclPeerFailed;
    @memcpy(tx.data[0..input.len], input);

    var parts: [4][*]const u16 = undefined;
    var slots: [4]u8 = undefined;
    parts[rank] = @ptrCast(@alignCast(tx.data));

    if (tracker) |tr| {
        std.debug.assert(tr.pending[tx_slot] == 0);
        tr.bucket[tx_slot] = bucket_idx;
        tr.pending[tx_slot] = 0;
    }
    var posted_count: usize = 0;
    errdefer {
        const needs_drain = posted_count > 0 or (if (tracker) |tr| tr.hasPendingBucket(bucket_idx) else false);
        if (needs_drain) drainFixedSends(peers, rank);
        if (tracker) |tr| tr.clearBucket(bucket_idx);
        latchFixedFailure(peers, rank);
    }
    for (peers, 0..) |conn, peer| {
        if (peer == rank) continue;
        try conn.postSendBytes(tx, wire_bytes, WrId.send(tx_slot, peer).toU64());
        posted_count += 1;
        if (tracker) |tr| tr.pending[tx_slot] += 1;
    }

    for (peers, 0..) |conn, peer| {
        if (peer == rank) continue;
        while (conn.arrived_len_fn(conn.ctx) == 0 or (tracker == null and conn.pending_sends_fn(conn.ctx) != 0)) {
            if (tracker) |tr| {
                var done: [PIPELINE]usize = @splat(0);
                _ = try conn.pollEvents(&done);
                tr.reap(bucket_idx, done);
            } else {
                _ = try conn.pollEvents(null);
            }
        }
        const msg = conn.popArrived().?;
        const max_slots: usize = if (bucket_idx < fixed_sum_bucket_recv_depth.len) fixed_sum_bucket_recv_depth[bucket_idx] else 2;
        if (msg.byte_len != wire_bytes or msg.slot >= max_slots) {
            return error.JacclUnexpectedFixedSum;
        }
        parts[peer] = @ptrCast(@alignCast(conn.recv_data_fn(conn.ctx, msg.slot)));
        slots[peer] = msg.slot;
    }

    if (peers.len == 4) {
        c.ibv_shim_bf16_sum4(parts[0], parts[1], parts[2], parts[3], @ptrCast(@alignCast(out)), input.len / 2);
    } else {
        const p0: [*]const u8 = @ptrCast(parts[0]);
        const p1: [*]const u8 = @ptrCast(parts[1]);
        reduceAddTwoSlice(.bf16, p0[0..input.len], p1[0..input.len], out[0..input.len]);
    }
    if (ready) |r| r.fire();
    for (peers, 0..) |conn, peer| {
        if (peer != rank) try conn.postRecvBytes(slots[peer], wire_bytes);
    }
}

/// Zero-credit multi-frame fixed-bucket element-wise sum across 2 ranks (`2..8` frames of `wire_bytes`).
///
/// UC RX-underrun safety invariant (`D = recv_depth >= 2 * W`, `W = fixed_chunked_window = 2`):
/// Numbering all frames sent on this QP monotonically across back-to-back collectives (`K in {1..8}`):
/// let `S_X` be total sends posted by rank X, `C_X` peer frames popped (`C_X <= S_peer`), and
/// `P_X` total RX WRs posted (`D` primed + reposts; `P_X <= D + C_X`). Before posting send `base + f`
/// (`f >= W`), rank X pops, reduces, and reposts peer frame `base + (f - W)`, maintaining
/// `P_X >= D + S_X - W` and `S_X - C_X <= W` (`S_peer <= S_X + W`). Thus at every instant:
///   `P_X - S_peer >= D - 2*W >= 0` (zero UC RX drop) and `S_peer - C_X <= D <= RECV_POOL` (zero FIFO overflow).
/// Frames `0..K-2` repost immediately after reduction; at `ready.fire()` only frame `K-1` remains to repost,
/// leaving `P_X - S_peer >= D - 1 - W >= 1` spare RX slot until the final repost completes before return.
pub fn sumFixedChunked(
    comptime dt: DType,
    peers: []const FixedPeer,
    rank: usize,
    wire_bytes: usize,
    recv_depth: usize,
    tx: *SharedBuffer,
    tx_slot: usize,
    bucket_idx: usize,
    tracker: ?*FixedSendTracker,
    ready: ?*ReadySignal,
    input: []const u8,
    out: [*]u8,
) !void {
    std.debug.assert(peers.len == 2);
    std.debug.assert(rank < 2);
    std.debug.assert(tx_slot < PIPELINE);
    std.debug.assert(recv_depth >= 2 * fixed_chunked_window and recv_depth <= RECV_POOL);

    const plan = fixedChunkPlan(dt, input.len, wire_bytes, fixed_chunked_max_frames) orelse unreachable;
    std.debug.assert((plan.n_frames - 1) * plan.frame_bytes + wire_bytes <= tx.num_bytes);

    if (fixedFailureLatched(peers, rank)) return error.JacclPeerFailed;

    const peer_rank: usize = 1 - rank;
    const peer_conn = peers[peer_rank];

    // Copy full payload into the registered TX slot before writing `out`, keeping in-place aliasing safe.
    @memcpy(tx.data[0..input.len], input);

    const wr_id: u64 = WrId.send(tx_slot, peer_rank).toU64();
    if (tracker) |tr| {
        std.debug.assert(tr.pending[tx_slot] == 0);
        tr.bucket[tx_slot] = bucket_idx;
        tr.pending[tx_slot] = 0;
    }

    var posted_count: usize = 0;
    errdefer {
        const needs_drain = posted_count > 0 or (if (tracker) |tr| tr.hasPendingBucket(bucket_idx) else false);
        if (needs_drain) drainFixedSends(peers, rank);
        if (tracker) |tr| tr.clearBucket(bucket_idx);
        latchFixedFailure(peers, rank);
    }

    const postFrameSend = struct {
        fn call(
            conn: FixedPeer,
            base_tx: *const SharedBuffer,
            frame_idx: usize,
            frame_bytes: usize,
            w_bytes: usize,
            send_wr_id: u64,
            b_idx: usize,
            slot: usize,
            tr_opt: ?*FixedSendTracker,
            posted: *usize,
        ) !void {
            const off = frame_idx * frame_bytes;
            var frame_tx = base_tx.*;
            frame_tx.data += off;
            frame_tx.num_bytes -= off;
            try conn.postSendBytes(&frame_tx, w_bytes, send_wr_id);
            posted.* += 1;
            if (tr_opt) |tr| {
                // Re-stamp bucket in case an earlier poll reaped pending[slot] to 0 and cleared bucket[slot].
                tr.bucket[slot] = b_idx;
                tr.pending[slot] += 1;
            }
        }
    }.call;

    // Blast the initial sliding window (`W = 2` frames = 120 KiB > TB5 BDP) with zero credit RTT.
    var next_send: usize = 0;
    while (next_send < @min(fixed_chunked_window, plan.n_frames)) : (next_send += 1) {
        try postFrameSend(peer_conn, tx, next_send, plan.frame_bytes, wire_bytes, wr_id, bucket_idx, tx_slot, tracker, &posted_count);
    }

    var last_slot: u8 = 0;
    for (0..plan.n_frames) |f| {
        const is_last = (f + 1 == plan.n_frames);
        while (peer_conn.arrived_len_fn(peer_conn.ctx) == 0 or (is_last and tracker == null and peer_conn.pending_sends_fn(peer_conn.ctx) != 0)) {
            if (tracker) |tr| {
                var done: [PIPELINE]usize = @splat(0);
                _ = try peer_conn.pollEvents(&done);
                tr.reap(bucket_idx, done);
            } else {
                _ = try peer_conn.pollEvents(null);
            }
        }
        const msg = peer_conn.popArrived().?;
        if (msg.byte_len != wire_bytes or msg.slot >= recv_depth) {
            return error.JacclUnexpectedFixedSum;
        }

        const off = f * plan.frame_bytes;
        const chunk_len = if (is_last) plan.last_frame_bytes else plan.frame_bytes;
        const local_slice = tx.data[off..][0..chunk_len];
        const remote_slice = peer_conn.recv_data_fn(peer_conn.ctx, msg.slot)[0..chunk_len];
        const dst_slice = out[off..][0..chunk_len];
        if (rank == 0) {
            reduceAddTwoSlice(dt, local_slice, remote_slice, dst_slice);
        } else {
            reduceAddTwoSlice(dt, remote_slice, local_slice, dst_slice);
        }

        if (!is_last) {
            // Repost RX BEFORE posting send `f + W` so `P_X >= D + S_X - W` holds at every instant.
            try peer_conn.postRecvBytes(msg.slot, wire_bytes);
            if (next_send < plan.n_frames) {
                try postFrameSend(peer_conn, tx, next_send, plan.frame_bytes, wire_bytes, wr_id, bucket_idx, tx_slot, tracker, &posted_count);
                next_send += 1;
            }
        } else {
            last_slot = msg.slot;
        }
    }

    if (ready) |r| r.fire();
    try peer_conn.postRecvBytes(last_slot, wire_bytes);
}

/// Zero-credit fixed-bucket byte allGather across 2 or 4 ranks on `fixed_sum_buckets[0]`.
pub fn gatherFixed(
    peers: []const FixedPeer,
    rank: usize,
    wire_bytes: usize,
    tx: *SharedBuffer,
    tx_slot: usize,
    bucket_idx: usize,
    tracker: ?*FixedSendTracker,
    ready: ?*ReadySignal,
    input: []const u8,
    out: [*]u8,
) !void {
    std.debug.assert(peers.len == 2 or peers.len == 4);
    std.debug.assert(tx_slot < PIPELINE);
    std.debug.assert(wire_bytes <= tx.num_bytes);
    std.debug.assert(input.len > 0 and input.len <= wire_bytes);
    if (fixedFailureLatched(peers, rank)) return error.JacclPeerFailed;
    @memcpy(tx.data[0..input.len], input);

    var parts: [4][*]const u8 = undefined;
    var slots: [4]u8 = undefined;
    parts[rank] = tx.data;

    if (tracker) |tr| {
        std.debug.assert(tr.pending[tx_slot] == 0);
        tr.bucket[tx_slot] = bucket_idx;
        tr.pending[tx_slot] = 0;
    }
    var posted_count: usize = 0;
    errdefer {
        const needs_drain = posted_count > 0 or (if (tracker) |tr| tr.hasPendingBucket(bucket_idx) else false);
        if (needs_drain) drainFixedSends(peers, rank);
        if (tracker) |tr| tr.clearBucket(bucket_idx);
        latchFixedFailure(peers, rank);
    }
    for (peers, 0..) |conn, peer| {
        if (peer == rank) continue;
        try conn.postSendBytes(tx, wire_bytes, WrId.send(tx_slot, peer).toU64());
        posted_count += 1;
        if (tracker) |tr| tr.pending[tx_slot] += 1;
    }

    for (peers, 0..) |conn, peer| {
        if (peer == rank) continue;
        while (conn.arrived_len_fn(conn.ctx) == 0 or (tracker == null and conn.pending_sends_fn(conn.ctx) != 0)) {
            if (tracker) |tr| {
                var done: [PIPELINE]usize = @splat(0);
                _ = try conn.pollEvents(&done);
                tr.reap(bucket_idx, done);
            } else {
                _ = try conn.pollEvents(null);
            }
        }
        const msg = conn.popArrived().?;
        const max_slots: usize = if (bucket_idx < fixed_sum_bucket_recv_depth.len) fixed_sum_bucket_recv_depth[bucket_idx] else 2;
        if (msg.byte_len != wire_bytes or msg.slot >= max_slots) {
            return error.JacclUnexpectedFixedSum;
        }
        parts[peer] = conn.recv_data_fn(conn.ctx, msg.slot);
        slots[peer] = msg.slot;
    }

    for (0..peers.len) |p| {
        @memcpy(out[p * input.len ..][0..input.len], parts[p][0..input.len]);
    }
    if (ready) |r| r.fire();
    for (peers, 0..) |conn, peer| {
        if (peer != rank) try conn.postRecvBytes(slots[peer], wire_bytes);
    }
}

/// Sends with no readiness credit: each peer keeps two receives posted, and a slot is re-posted after its
/// reduction and before this rank's next send, which is what lets a peer advance one more sum.
pub fn sumFourFixed(peers: []const FixedPeer, rank: usize, tx: *SharedBuffer, input: []const u8, out: [*]u8) !void {
    std.debug.assert(input.len > 0 and (input.len & 1) == 0 and input.len <= fixed_sum_bytes);
    return sumFixed(peers, rank, fixed_sum_bytes, tx, 0, 0, null, null, input, out);
}
