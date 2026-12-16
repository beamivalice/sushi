//! Sliding-window wide RDMA collective engine (`>= WIDE_MIN_BYTES`) over `WidePeer` / `WideHost`.
const std = @import("std");
const common = @import("common.zig");
const reduce = @import("reduce.zig");
const wide_pool = @import("wide_pool.zig");
const MAX_PEERS = common.MAX_PEERS;
const RING_MAX_CONNS = common.RING_MAX_CONNS;
const PIPELINE = common.PIPELINE;
const MAX_BUFFER_SIZE = common.MAX_BUFFER_SIZE;
const WIDE_PIPELINE = common.WIDE_PIPELINE;
const DType = common.DType;
const ArrivedRecv = common.ArrivedRecv;
const twoRankWireBytes = common.twoRankWireBytes;
const wideChunkWireCap = common.wideChunkWireCap;
const widePipelineDepth = common.widePipelineDepth;
const wideChunkWireBytes = common.wideChunkWireBytes;
const validateWideArrived = common.validateWideArrived;
const reduceAddTwoSlice = reduce.reduceAddTwoSlice;
const WidePool = wide_pool.WidePool;

/// Peer vtable for the sliding-window wide RDMA engine (used over `Connection` in production
/// and over a strict TB5-invariant loopback simulator in unit tests).
pub const WidePeer = struct {
    ctx: *anyopaque,
    recv_data_fn: *const fn (*anyopaque, u8) [*]const u8,
    ready_received_fn: *const fn (*anyopaque) usize,
    consume_ready_fn: *const fn (*anyopaque) void,
    arrived_len_fn: *const fn (*anyopaque) usize,
    pending_sends_fn: *const fn (*anyopaque) usize,
    post_recv_bytes_fn: *const fn (*anyopaque, usize, usize) anyerror!void,
    announce_ready_fn: *const fn (*anyopaque) anyerror!void,
    await_ready_fn: *const fn (*anyopaque, ?*[PIPELINE]usize) anyerror!void,
    poll_events_fn: *const fn (*anyopaque, ?*[PIPELINE]usize) anyerror!usize,
    pop_arrived_fn: *const fn (*anyopaque) ?ArrivedRecv,
    reset_stall_fn: *const fn (*anyopaque) void,

    pub fn from(comptime T: type, ptr: *T, comptime use_wide_recv: bool) WidePeer {
        const Adapter = struct {
            fn recvData(ctx: *anyopaque, slot: u8) [*]const u8 {
                const self: *T = @ptrCast(@alignCast(ctx));
                return if (use_wide_recv) self.wide_recv_pool[slot].data else self.recv_pool[slot].data;
            }
            fn readyReceived(ctx: *anyopaque) usize {
                const self: *T = @ptrCast(@alignCast(ctx));
                return self.ready_received;
            }
            fn consumeReady(ctx: *anyopaque) void {
                const self: *T = @ptrCast(@alignCast(ctx));
                self.ready_received -= 1;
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
                return if (use_wide_recv) self.postWideRecvBytes(slot, bytes) else self.postRecvBytes(slot, bytes);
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
            fn resetStall(ctx: *anyopaque) void {
                const self: *T = @ptrCast(@alignCast(ctx));
                self.resetStall();
            }
        };
        return .{
            .ctx = @ptrCast(ptr),
            .recv_data_fn = Adapter.recvData,
            .ready_received_fn = Adapter.readyReceived,
            .consume_ready_fn = Adapter.consumeReady,
            .arrived_len_fn = Adapter.arrivedLen,
            .pending_sends_fn = Adapter.pendingSends,
            .post_recv_bytes_fn = Adapter.postRecvBytes,
            .announce_ready_fn = Adapter.announceReady,
            .await_ready_fn = Adapter.awaitReady,
            .poll_events_fn = Adapter.pollEvents,
            .pop_arrived_fn = Adapter.popArrived,
            .reset_stall_fn = Adapter.resetStall,
        };
    }

    pub fn recvData(self: WidePeer, slot: u8) [*]const u8 {
        return self.recv_data_fn(self.ctx, slot);
    }
    pub fn readyReceived(self: WidePeer) usize {
        return self.ready_received_fn(self.ctx);
    }
    pub fn consumeReady(self: WidePeer) void {
        self.consume_ready_fn(self.ctx);
    }
    pub fn pendingSends(self: WidePeer) usize {
        return self.pending_sends_fn(self.ctx);
    }
    pub fn postRecvBytes(self: WidePeer, slot: usize, bytes: usize) !void {
        return self.post_recv_bytes_fn(self.ctx, slot, bytes);
    }
    pub fn announceReady(self: WidePeer) !void {
        return self.announce_ready_fn(self.ctx);
    }
    pub fn awaitReady(self: WidePeer, done: ?*[PIPELINE]usize) !void {
        return self.await_ready_fn(self.ctx, done);
    }
    pub fn pollEvents(self: WidePeer, done: ?*[PIPELINE]usize) !usize {
        return self.poll_events_fn(self.ctx, done);
    }
    pub fn popArrived(self: WidePeer) ?ArrivedRecv {
        return self.pop_arrived_fn(self.ctx);
    }
    pub fn resetStall(self: WidePeer) void {
        self.reset_stall_fn(self.ctx);
    }
};

pub const WideHost = struct {
    ctx: *anyopaque,
    rank: usize,
    peers: []const WidePeer,
    send_buf_fn: *const fn (*anyopaque, usize, usize) [*]u8,
    post_send_peer_fn: *const fn (*anyopaque, usize, usize, usize) anyerror!void,

    pub fn sendBuf(self: WideHost, slot: usize, peer: usize) [*]u8 {
        return self.send_buf_fn(self.ctx, slot, peer);
    }
    pub fn postSendToPeer(self: WideHost, peer: usize, slot: usize, byte_len: usize) !void {
        return self.post_send_peer_fn(self.ctx, peer, slot, byte_len);
    }
};

fn drainWideSends(host: WideHost, send_inflight: *[WIDE_PIPELINE]usize) !void {
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank) continue;
        peer.resetStall();
    }
    while (true) {
        var any = false;
        for (host.peers, 0..) |peer, p| {
            if (p == host.rank) continue;
            if (peer.pendingSends() > 0) {
                any = true;
                var done: [PIPELINE]usize = @splat(0);
                _ = try peer.pollEvents(&done);
                for (0..WIDE_PIPELINE) |s| send_inflight[s] -|= done[s];
            }
        }
        if (!any) break;
    }
}

/// Sliding-window wide direct allReduce (used for TP2 >= 1 MiB, and valid for any mesh size 2..8).
/// Overlaps chunk `r + 1` wire transmission with multi-threaded NEON reduction of chunk `r`.
/// Safe for in-place (`in_ptr == out_ptr`): own rank reads from `sendBuf(r % WIDE_PIPELINE)`.
pub fn wideAllReduceDirectWith(
    comptime dt: DType,
    host: WideHost,
    in_ptr: [*]const u8,
    out_ptr: [*]u8,
    count: usize,
    chunk_bytes_in: usize,
    depth_in: usize,
    pool: ?*WidePool,
) !void {
    if (count == 0) return;
    const elem_b = dt.elemBytes();
    if (chunk_bytes_in == 0) return error.JacclRecvTooLarge;
    const chunk_elems = @max(@as(usize, 1), chunk_bytes_in / elem_b);
    const chunk_bytes = chunk_elems * elem_b;
    if (wideChunkWireCap(chunk_bytes) == null) return error.JacclRecvTooLarge;
    const total_bytes = count * elem_b;
    const total_chunks = (count + chunk_elems - 1) / chunk_elems;
    const size = host.peers.len;
    const active_depth: usize = @min(@max(depth_in, 1), @min(widePipelineDepth(chunk_bytes), total_chunks));

    var send_inflight: [WIDE_PIPELINE]usize = @splat(0);

    // Prime chunk 0 recv + credit before waiting for any peer.
    const wire0 = wideChunkWireBytes(0, total_bytes, chunk_bytes);
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank) continue;
        try peer.postRecvBytes(0, wire0);
        try peer.announceReady();
    }
    const len0 = @min(chunk_bytes, total_bytes);
    const sbuf0 = host.sendBuf(0, 0);
    WidePool.parallelCopy(pool, sbuf0[0..len0], in_ptr[0..len0]);
    if (wire0 > len0) @memset(sbuf0[len0..wire0], 0);
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank) continue;
        try peer.awaitReady(null);
    }
    for (host.peers, 0..) |_, p| {
        if (p == host.rank) continue;
        try host.postSendToPeer(p, 0, wire0);
        send_inflight[0] += 1;
    }

    // Pipeline chunk 1 recv + credit while chunk 0 flies on the wire.
    if (active_depth == 2) {
        const wire1 = wideChunkWireBytes(1, total_bytes, chunk_bytes);
        for (host.peers, 0..) |peer, p| {
            if (p == host.rank) continue;
            try peer.postRecvBytes(1, wire1);
            try peer.announceReady();
        }
    }

    for (0..total_chunks) |r| {
        const r_slot = r % active_depth;
        const next_c = r + 1;
        const has_next = next_c < total_chunks;
        const pipeline_next = (active_depth == 2) and has_next;
        const next_slot = next_c % active_depth;
        const next_off = next_c * chunk_bytes;
        const next_len = if (has_next) @min(chunk_bytes, total_bytes - next_off) else 0;
        const next_wire = if (has_next) wideChunkWireBytes(next_c, total_bytes, chunk_bytes) else 0;

        var got_data: [MAX_PEERS]bool = @splat(false);
        var recv_slots: [MAX_PEERS]u8 = @splat(0);
        var sent_next: [MAX_PEERS]bool = @splat(!pipeline_next);
        var next_buf_prepared = !pipeline_next;
        got_data[host.rank] = true;
        sent_next[host.rank] = true;

        for (host.peers, 0..) |peer, p| {
            if (p != host.rank) peer.resetStall();
        }

        while (true) {
            if (!next_buf_prepared and send_inflight[next_slot] == 0) {
                const sbuf = host.sendBuf(next_slot, 0);
                WidePool.parallelCopy(pool, sbuf[0..next_len], in_ptr[next_off..][0..next_len]);
                if (next_wire > next_len) @memset(sbuf[next_len..next_wire], 0);
                next_buf_prepared = true;
            }
            var all_done = true;
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                if (!got_data[p] or !sent_next[p] or (!next_buf_prepared and peer.pendingSends() > 0)) {
                    var done: [PIPELINE]usize = @splat(0);
                    _ = try peer.pollEvents(&done);
                    for (0..WIDE_PIPELINE) |s| send_inflight[s] -|= done[s];
                }
                if (!got_data[p]) {
                    if (peer.popArrived()) |arr| {
                        recv_slots[p] = try validateWideArrived(arr, wideChunkWireBytes(r, total_bytes, chunk_bytes));
                        got_data[p] = true;
                    }
                }
                if (!sent_next[p] and next_buf_prepared and peer.readyReceived() > 0) {
                    peer.consumeReady();
                    try host.postSendToPeer(p, next_slot, next_wire);
                    send_inflight[next_slot] += 1;
                    sent_next[p] = true;
                }
                if (!got_data[p] or !sent_next[p]) all_done = false;
            }
            if (all_done) break;
        }

        // Chunk `r + 1` (if `pipeline_next`) is now in flight on the wire while we reduce chunk `r`.
        const r_off = r * chunk_bytes;
        const r_len = @min(chunk_bytes, total_bytes - r_off);
        const dst_slice = out_ptr[r_off..][0..r_len];
        const own_slice = host.sendBuf(r_slot, 0)[0..r_len];
        if (size == 2) {
            const peer_rank: usize = 1 - host.rank;
            const peer_slice = host.peers[peer_rank].recvData(recv_slots[peer_rank])[0..r_len];
            if (host.rank == 0) {
                WidePool.parallelReduceAdd2(pool, dt, own_slice, peer_slice, dst_slice);
            } else {
                WidePool.parallelReduceAdd2(pool, dt, peer_slice, own_slice, dst_slice);
            }
        } else if (size == 4) {
            var slices: [4][]const u8 = undefined;
            for (0..4) |p| {
                slices[p] = if (p == host.rank) own_slice else host.peers[p].recvData(recv_slots[p])[0..r_len];
            }
            WidePool.parallelReduceSum4(pool, dt, slices[0], slices[1], slices[2], slices[3], dst_slice);
        } else {
            for (0..size) |p| {
                const s = if (p == host.rank) own_slice else host.peers[p].recvData(recv_slots[p])[0..r_len];
                if (p == 0) {
                    WidePool.parallelCopy(pool, dst_slice, s);
                } else {
                    WidePool.parallelReduceAddInplace(pool, dt, s, dst_slice);
                }
            }
        }

        // Slot `r_slot` is consumed; re-post recv + credit for `r + 2` (or run chunk `r + 1` when depth == 1).
        if (active_depth == 2 and r + 2 < total_chunks) {
            const wire_fut = wideChunkWireBytes(r + 2, total_bytes, chunk_bytes);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.postRecvBytes(r_slot, wire_fut);
                try peer.announceReady();
            }
        } else if (active_depth == 1 and has_next) {
            try drainWideSends(host, &send_inflight);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.postRecvBytes(0, next_wire);
                try peer.announceReady();
            }
            const sbuf = host.sendBuf(0, 0);
            WidePool.parallelCopy(pool, sbuf[0..next_len], in_ptr[next_off..][0..next_len]);
            if (next_wire > next_len) @memset(sbuf[next_len..next_wire], 0);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.awaitReady(null);
            }
            for (host.peers, 0..) |_, p| {
                if (p == host.rank) continue;
                try host.postSendToPeer(p, 0, next_wire);
                send_inflight[0] += 1;
            }
        }
    }

    try drainWideSends(host, &send_inflight);
}

/// Sliding-window wide sumScatter for TP4 / size > 2: drives all `size - 1` peer TB5 links in parallel,
/// overlapping chunk `r + 1` transfers with multi-threaded 4-way rank-ordered NEON reduction of chunk `r`.
pub fn wideSumScatterWith(
    comptime dt: DType,
    host: WideHost,
    in_ptr: [*]const u8,
    out_ptr: [*]u8,
    shard_elems: usize,
    stride_elems: usize,
    chunk_bytes_in: usize,
    depth_in: usize,
    staging: []u8,
    pool: ?*WidePool,
) !void {
    if (shard_elems == 0) return;
    const elem_b = dt.elemBytes();
    if (chunk_bytes_in == 0) return error.JacclRecvTooLarge;
    const chunk_elems = @max(@as(usize, 1), chunk_bytes_in / elem_b);
    const chunk_bytes = chunk_elems * elem_b;
    if (wideChunkWireCap(chunk_bytes) == null) return error.JacclRecvTooLarge;
    const total_bytes = shard_elems * elem_b;
    const total_chunks = (shard_elems + chunk_elems - 1) / chunk_elems;
    const size = host.peers.len;
    const active_depth: usize = @min(@max(depth_in, 1), @min(widePipelineDepth(chunk_bytes), total_chunks));
    const our_in = in_ptr + host.rank * stride_elems * elem_b;

    var send_inflight: [WIDE_PIPELINE]usize = @splat(0);

    const stagePeerChunks = struct {
        fn copy(
            h: WideHost,
            slot: usize,
            in_base: [*]const u8,
            stride_b: usize,
            off_b: usize,
            actual_b: usize,
            wire_b: usize,
            wp: ?*WidePool,
        ) void {
            var dsts: [MAX_PEERS][*]u8 = undefined;
            var srcs: [MAX_PEERS][*]const u8 = undefined;
            var n: usize = 0;
            for (0..h.peers.len) |p| {
                if (p == h.rank) continue;
                dsts[n] = h.sendBuf(slot, p);
                srcs[n] = in_base + p * stride_b + off_b;
                n += 1;
            }
            WidePool.parallelCopyMulti(wp, dsts[0..n], srcs[0..n], actual_b);
            if (wire_b > actual_b) {
                for (dsts[0..n]) |d| @memset(d[actual_b..wire_b], 0);
            }
        }
    }.copy;

    const stride_bytes = stride_elems * elem_b;

    const wire0 = wideChunkWireBytes(0, total_bytes, chunk_bytes);
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank) continue;
        try peer.postRecvBytes(0, wire0);
        try peer.announceReady();
    }
    const len0 = @min(chunk_bytes, total_bytes);
    stagePeerChunks(host, 0, in_ptr, stride_bytes, 0, len0, wire0, pool);
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank) continue;
        try peer.awaitReady(null);
    }
    for (host.peers, 0..) |_, p| {
        if (p == host.rank) continue;
        try host.postSendToPeer(p, 0, wire0);
        send_inflight[0] += 1;
    }

    if (active_depth == 2) {
        const wire1 = wideChunkWireBytes(1, total_bytes, chunk_bytes);
        for (host.peers, 0..) |peer, p| {
            if (p == host.rank) continue;
            try peer.postRecvBytes(1, wire1);
            try peer.announceReady();
        }
    }

    for (0..total_chunks) |r| {
        const r_slot = r % active_depth;
        const next_c = r + 1;
        const has_next = next_c < total_chunks;
        const pipeline_next = (active_depth == 2) and has_next;
        const next_slot = next_c % active_depth;
        const next_off = next_c * chunk_bytes;
        const next_len = if (has_next) @min(chunk_bytes, total_bytes - next_off) else 0;
        const next_wire = if (has_next) wideChunkWireBytes(next_c, total_bytes, chunk_bytes) else 0;

        var got_data: [MAX_PEERS]bool = @splat(false);
        var recv_slots: [MAX_PEERS]u8 = @splat(0);
        var sent_next: [MAX_PEERS]bool = @splat(!pipeline_next);
        var next_buf_prepared = !pipeline_next;
        got_data[host.rank] = true;
        sent_next[host.rank] = true;

        for (host.peers, 0..) |peer, p| {
            if (p != host.rank) peer.resetStall();
        }

        while (true) {
            if (!next_buf_prepared and send_inflight[next_slot] == 0) {
                stagePeerChunks(host, next_slot, in_ptr, stride_bytes, next_off, next_len, next_wire, pool);
                next_buf_prepared = true;
            }
            var all_done = true;
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                if (!got_data[p] or !sent_next[p] or (!next_buf_prepared and peer.pendingSends() > 0)) {
                    var done: [PIPELINE]usize = @splat(0);
                    _ = try peer.pollEvents(&done);
                    for (0..WIDE_PIPELINE) |s| send_inflight[s] -|= done[s];
                }
                if (!got_data[p]) {
                    if (peer.popArrived()) |arr| {
                        recv_slots[p] = try validateWideArrived(arr, wideChunkWireBytes(r, total_bytes, chunk_bytes));
                        got_data[p] = true;
                    }
                }
                if (!sent_next[p] and next_buf_prepared and peer.readyReceived() > 0) {
                    peer.consumeReady();
                    try host.postSendToPeer(p, next_slot, next_wire);
                    send_inflight[next_slot] += 1;
                    sent_next[p] = true;
                }
                if (!got_data[p] or !sent_next[p]) all_done = false;
            }
            if (all_done) break;
        }

        const r_off = r * chunk_bytes;
        const r_len = @min(chunk_bytes, total_bytes - r_off);
        const dst_slice = out_ptr[r_off..][0..r_len];
        const own_slice = our_in[r_off..][0..r_len];
        if (size == 4) {
            var slices: [4][]const u8 = undefined;
            for (0..4) |p| {
                slices[p] = if (p == host.rank) own_slice else host.peers[p].recvData(recv_slots[p])[0..r_len];
            }
            WidePool.parallelReduceSum4(pool, dt, slices[0], slices[1], slices[2], slices[3], dst_slice);
        } else {
            const need_stage = (our_in == out_ptr) and (host.rank > 0);
            const own_src: []const u8 = if (need_stage) blk: {
                WidePool.parallelCopy(pool, staging[0..r_len], own_slice);
                break :blk staging[0..r_len];
            } else own_slice;
            for (0..size) |p| {
                const s = if (p == host.rank) own_src else host.peers[p].recvData(recv_slots[p])[0..r_len];
                if (p == 0) {
                    if (s.ptr != dst_slice.ptr) WidePool.parallelCopy(pool, dst_slice, s);
                } else {
                    WidePool.parallelReduceAddInplace(pool, dt, s, dst_slice);
                }
            }
        }

        if (active_depth == 2 and r + 2 < total_chunks) {
            const wire_fut = wideChunkWireBytes(r + 2, total_bytes, chunk_bytes);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.postRecvBytes(r_slot, wire_fut);
                try peer.announceReady();
            }
        } else if (active_depth == 1 and has_next) {
            try drainWideSends(host, &send_inflight);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.postRecvBytes(0, next_wire);
                try peer.announceReady();
            }
            stagePeerChunks(host, 0, in_ptr, stride_bytes, next_off, next_len, next_wire, pool);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.awaitReady(null);
            }
            for (host.peers, 0..) |_, p| {
                if (p == host.rank) continue;
                try host.postSendToPeer(p, 0, next_wire);
                send_inflight[0] += 1;
            }
        }
    }

    try drainWideSends(host, &send_inflight);
}

/// Fused continuous 2-deep sliding-window reduce-scatter + all-gather for TP4 / `size > 2` (`total_chunks >= 2`).
/// Eliminates the inter-phase wire drain and cold allGather handshake while keeping exact rank-ordered parity.
pub fn wideAllSumMeshWith(
    comptime dt: DType,
    sc_host: WideHost,
    ag_host: WideHost,
    in_ptr: [*]const u8,
    out_ptr: [*]u8,
    shard_elems: usize,
    chunk_bytes_in: usize,
    depth_in: usize,
    staging: []u8,
    pool: ?*WidePool,
) !void {
    if (shard_elems == 0) return;
    const elem_b = dt.elemBytes();
    if (chunk_bytes_in == 0) return error.JacclRecvTooLarge;
    const chunk_elems = @max(@as(usize, 1), chunk_bytes_in / elem_b);
    const chunk_bytes = chunk_elems * elem_b;
    if (wideChunkWireCap(chunk_bytes) == null) return error.JacclRecvTooLarge;
    const total_bytes = shard_elems * elem_b;
    const total_chunks = (shard_elems + chunk_elems - 1) / chunk_elems;
    const size = sc_host.peers.len;
    const shard_out = out_ptr + sc_host.rank * total_bytes;
    if (total_chunks < 2 or depth_in < 2 or widePipelineDepth(chunk_bytes) < 2) {
        try wideSumScatterWith(dt, sc_host, in_ptr, shard_out, shard_elems, shard_elems, chunk_bytes_in, depth_in, staging, pool);
        return wideAllGatherWith(ag_host, shard_out, out_ptr, total_bytes, total_bytes, chunk_bytes, depth_in, pool);
    }

    const total_rounds = 2 * total_chunks;
    const our_in = in_ptr + sc_host.rank * total_bytes;
    var send_inflight: [WIDE_PIPELINE]usize = @splat(0);

    const stageRs = struct {
        fn copy(h: WideHost, slot: usize, in_base: [*]const u8, stride_b: usize, off_b: usize, actual_b: usize, wire_b: usize, wp: ?*WidePool) void {
            var dsts: [MAX_PEERS][*]u8 = undefined;
            var srcs: [MAX_PEERS][*]const u8 = undefined;
            var n: usize = 0;
            for (0..h.peers.len) |p| {
                if (p == h.rank) continue;
                dsts[n] = h.sendBuf(slot, p);
                srcs[n] = in_base + p * stride_b + off_b;
                n += 1;
            }
            WidePool.parallelCopyMulti(wp, dsts[0..n], srcs[0..n], actual_b);
            if (wire_b > actual_b) {
                for (dsts[0..n]) |d| @memset(d[actual_b..wire_b], 0);
            }
        }
    }.copy;

    const roundWire = struct {
        fn get(k: usize, n_chunks: usize, total_b: usize, chunk_b: usize) usize {
            const ci = if (k < n_chunks) k else k - n_chunks;
            return wideChunkWireBytes(ci, total_b, chunk_b);
        }
    }.get;

    const wire0 = roundWire(0, total_chunks, total_bytes, chunk_bytes);
    for (sc_host.peers, 0..) |peer, p| {
        if (p == sc_host.rank) continue;
        try peer.postRecvBytes(0, wire0);
        try peer.announceReady();
    }
    const len0 = @min(chunk_bytes, total_bytes);
    stageRs(sc_host, 0, in_ptr, total_bytes, 0, len0, wire0, pool);
    for (sc_host.peers, 0..) |peer, p| {
        if (p == sc_host.rank) continue;
        try peer.awaitReady(null);
    }
    for (sc_host.peers, 0..) |_, p| {
        if (p == sc_host.rank) continue;
        try sc_host.postSendToPeer(p, 0, wire0);
        send_inflight[0] += 1;
    }

    const wire1 = roundWire(1, total_chunks, total_bytes, chunk_bytes);
    for (sc_host.peers, 0..) |peer, p| {
        if (p == sc_host.rank) continue;
        try peer.postRecvBytes(1, wire1);
        try peer.announceReady();
    }

    for (0..total_rounds) |r| {
        const r_slot = r % WIDE_PIPELINE;
        const next_c = r + 1;
        const has_next = next_c < total_rounds;
        const next_slot = next_c % WIDE_PIPELINE;
        const next_is_ag = next_c >= total_chunks;
        const next_ci = if (next_is_ag) next_c - total_chunks else next_c;
        const next_off = next_ci * chunk_bytes;
        const next_len = if (has_next) @min(chunk_bytes, total_bytes - next_off) else 0;
        const next_wire = if (has_next) wideChunkWireBytes(next_ci, total_bytes, chunk_bytes) else 0;

        var got_data: [MAX_PEERS]bool = @splat(false);
        var recv_slots: [MAX_PEERS]u8 = @splat(0);
        var sent_next: [MAX_PEERS]bool = @splat(!has_next);
        var next_buf_prepared = !has_next;
        got_data[sc_host.rank] = true;
        sent_next[sc_host.rank] = true;

        for (sc_host.peers, 0..) |peer, p| {
            if (p != sc_host.rank) peer.resetStall();
        }

        while (true) {
            if (!next_buf_prepared and send_inflight[next_slot] == 0) {
                if (next_is_ag) {
                    const sbuf = ag_host.sendBuf(next_slot, 0);
                    WidePool.parallelCopy(pool, sbuf[0..next_len], shard_out[next_off..][0..next_len]);
                    if (next_wire > next_len) @memset(sbuf[next_len..next_wire], 0);
                } else {
                    stageRs(sc_host, next_slot, in_ptr, total_bytes, next_off, next_len, next_wire, pool);
                }
                next_buf_prepared = true;
            }
            var all_done = true;
            for (sc_host.peers, 0..) |peer, p| {
                if (p == sc_host.rank) continue;
                if (!got_data[p] or !sent_next[p] or (!next_buf_prepared and peer.pendingSends() > 0)) {
                    var done: [PIPELINE]usize = @splat(0);
                    _ = try peer.pollEvents(&done);
                    for (0..WIDE_PIPELINE) |s| send_inflight[s] -|= done[s];
                }
                if (!got_data[p]) {
                    if (peer.popArrived()) |arr| {
                        recv_slots[p] = try validateWideArrived(arr, roundWire(r, total_chunks, total_bytes, chunk_bytes));
                        got_data[p] = true;
                    }
                }
                if (!sent_next[p] and next_buf_prepared and peer.readyReceived() > 0) {
                    peer.consumeReady();
                    if (next_is_ag) {
                        try ag_host.postSendToPeer(p, next_slot, next_wire);
                    } else {
                        try sc_host.postSendToPeer(p, next_slot, next_wire);
                    }
                    send_inflight[next_slot] += 1;
                    sent_next[p] = true;
                }
                if (!got_data[p] or !sent_next[p]) all_done = false;
            }
            if (all_done) break;
        }

        if (r < total_chunks) {
            const r_off = r * chunk_bytes;
            const r_len = @min(chunk_bytes, total_bytes - r_off);
            const dst_slice = shard_out[r_off..][0..r_len];
            const own_slice = our_in[r_off..][0..r_len];
            if (size == 4) {
                var slices: [4][]const u8 = undefined;
                for (0..4) |p| {
                    slices[p] = if (p == sc_host.rank) own_slice else sc_host.peers[p].recvData(recv_slots[p])[0..r_len];
                }
                WidePool.parallelReduceSum4(pool, dt, slices[0], slices[1], slices[2], slices[3], dst_slice);
            } else {
                const need_stage = (our_in == shard_out) and (sc_host.rank > 0);
                const own_src: []const u8 = if (need_stage) blk: {
                    WidePool.parallelCopy(pool, staging[0..r_len], own_slice);
                    break :blk staging[0..r_len];
                } else own_slice;
                for (0..size) |p| {
                    const s = if (p == sc_host.rank) own_src else sc_host.peers[p].recvData(recv_slots[p])[0..r_len];
                    if (p == 0) {
                        if (s.ptr != dst_slice.ptr) WidePool.parallelCopy(pool, dst_slice, s);
                    } else {
                        WidePool.parallelReduceAddInplace(pool, dt, s, dst_slice);
                    }
                }
            }
        } else {
            const ar = r - total_chunks;
            const r_off = ar * chunk_bytes;
            const r_len = @min(chunk_bytes, total_bytes - r_off);
            var dsts: [MAX_PEERS][*]u8 = undefined;
            var srcs: [MAX_PEERS][*]const u8 = undefined;
            var n_cp: usize = 0;
            for (sc_host.peers, 0..) |peer, p| {
                if (p == sc_host.rank) continue;
                dsts[n_cp] = out_ptr + p * total_bytes + r_off;
                srcs[n_cp] = peer.recvData(recv_slots[p]);
                n_cp += 1;
            }
            WidePool.parallelCopyMulti(pool, dsts[0..n_cp], srcs[0..n_cp], r_len);
        }

        if (r + 2 < total_rounds) {
            const wire_fut = roundWire(r + 2, total_chunks, total_bytes, chunk_bytes);
            for (sc_host.peers, 0..) |peer, p| {
                if (p == sc_host.rank) continue;
                try peer.postRecvBytes(r_slot, wire_fut);
                try peer.announceReady();
            }
        }
    }

    try drainWideSends(sc_host, &send_inflight);
}

/// Sliding-window wide allGather (fixed equal length `n_bytes` per rank, placed at `out_ptr + p * stride`).
pub fn wideAllGatherWith(
    host: WideHost,
    in_ptr: [*]const u8,
    out_ptr: [*]u8,
    n_bytes: usize,
    stride: usize,
    chunk_bytes: usize,
    depth_in: usize,
    pool: ?*WidePool,
) !void {
    if (n_bytes == 0) return;
    if (wideChunkWireCap(chunk_bytes) == null) return error.JacclRecvTooLarge;
    const our_data = out_ptr + host.rank * stride;
    if (in_ptr != our_data) {
        WidePool.parallelCopy(pool, our_data[0..n_bytes], in_ptr[0..n_bytes]);
    }
    const total_chunks = (n_bytes + chunk_bytes - 1) / chunk_bytes;
    const active_depth: usize = @min(@max(depth_in, 1), @min(widePipelineDepth(chunk_bytes), total_chunks));
    var send_inflight: [WIDE_PIPELINE]usize = @splat(0);

    const wire0 = wideChunkWireBytes(0, n_bytes, chunk_bytes);
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank) continue;
        try peer.postRecvBytes(0, wire0);
        try peer.announceReady();
    }
    const len0 = @min(chunk_bytes, n_bytes);
    const sbuf0 = host.sendBuf(0, 0);
    WidePool.parallelCopy(pool, sbuf0[0..len0], our_data[0..len0]);
    if (wire0 > len0) @memset(sbuf0[len0..wire0], 0);
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank) continue;
        try peer.awaitReady(null);
    }
    for (host.peers, 0..) |_, p| {
        if (p == host.rank) continue;
        try host.postSendToPeer(p, 0, wire0);
        send_inflight[0] += 1;
    }

    if (active_depth == 2) {
        const wire1 = wideChunkWireBytes(1, n_bytes, chunk_bytes);
        for (host.peers, 0..) |peer, p| {
            if (p == host.rank) continue;
            try peer.postRecvBytes(1, wire1);
            try peer.announceReady();
        }
    }

    for (0..total_chunks) |r| {
        const r_slot = r % active_depth;
        const next_c = r + 1;
        const has_next = next_c < total_chunks;
        const pipeline_next = (active_depth == 2) and has_next;
        const next_slot = next_c % active_depth;
        const next_off = next_c * chunk_bytes;
        const next_len = if (has_next) @min(chunk_bytes, n_bytes - next_off) else 0;
        const next_wire = if (has_next) wideChunkWireBytes(next_c, n_bytes, chunk_bytes) else 0;

        var got_data: [MAX_PEERS]bool = @splat(false);
        var recv_slots: [MAX_PEERS]u8 = @splat(0);
        var sent_next: [MAX_PEERS]bool = @splat(!pipeline_next);
        var next_buf_prepared = !pipeline_next;
        got_data[host.rank] = true;
        sent_next[host.rank] = true;

        for (host.peers, 0..) |peer, p| {
            if (p != host.rank) peer.resetStall();
        }

        while (true) {
            if (!next_buf_prepared and send_inflight[next_slot] == 0) {
                const sbuf = host.sendBuf(next_slot, 0);
                WidePool.parallelCopy(pool, sbuf[0..next_len], our_data[next_off..][0..next_len]);
                if (next_wire > next_len) @memset(sbuf[next_len..next_wire], 0);
                next_buf_prepared = true;
            }
            var all_done = true;
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                if (!got_data[p] or !sent_next[p] or (!next_buf_prepared and peer.pendingSends() > 0)) {
                    var done: [PIPELINE]usize = @splat(0);
                    _ = try peer.pollEvents(&done);
                    for (0..WIDE_PIPELINE) |s| send_inflight[s] -|= done[s];
                }
                if (!got_data[p]) {
                    if (peer.popArrived()) |arr| {
                        recv_slots[p] = try validateWideArrived(arr, wideChunkWireBytes(r, n_bytes, chunk_bytes));
                        got_data[p] = true;
                    }
                }
                if (!sent_next[p] and next_buf_prepared and peer.readyReceived() > 0) {
                    peer.consumeReady();
                    try host.postSendToPeer(p, next_slot, next_wire);
                    send_inflight[next_slot] += 1;
                    sent_next[p] = true;
                }
                if (!got_data[p] or !sent_next[p]) all_done = false;
            }
            if (all_done) break;
        }

        const r_off = r * chunk_bytes;
        const r_len = @min(chunk_bytes, n_bytes - r_off);
        var dsts: [MAX_PEERS][*]u8 = undefined;
        var srcs: [MAX_PEERS][*]const u8 = undefined;
        var n_cp: usize = 0;
        for (host.peers, 0..) |peer, p| {
            if (p == host.rank) continue;
            dsts[n_cp] = out_ptr + p * stride + r_off;
            srcs[n_cp] = peer.recvData(recv_slots[p]);
            n_cp += 1;
        }
        WidePool.parallelCopyMulti(pool, dsts[0..n_cp], srcs[0..n_cp], r_len);

        if (active_depth == 2 and r + 2 < total_chunks) {
            const wire_fut = wideChunkWireBytes(r + 2, n_bytes, chunk_bytes);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.postRecvBytes(r_slot, wire_fut);
                try peer.announceReady();
            }
        } else if (active_depth == 1 and has_next) {
            try drainWideSends(host, &send_inflight);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.postRecvBytes(0, next_wire);
                try peer.announceReady();
            }
            const sbuf = host.sendBuf(0, 0);
            WidePool.parallelCopy(pool, sbuf[0..next_len], our_data[next_off..][0..next_len]);
            if (next_wire > next_len) @memset(sbuf[next_len..next_wire], 0);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                try peer.awaitReady(null);
            }
            for (host.peers, 0..) |_, p| {
                if (p == host.rank) continue;
                try host.postSendToPeer(p, 0, next_wire);
                send_inflight[0] += 1;
            }
        }
    }

    try drainWideSends(host, &send_inflight);
}

/// Sliding-window variable-length byte `allGather` across a full mesh (supports 0-byte ranks and multi-MB ranks
/// with zero wasted zero-padding on asymmetric transfers).
pub fn wideAllGatherVarWith(
    host: WideHost,
    local: []const u8,
    out_data: []u8,
    offsets: []const usize,
    lens: []const usize,
    chunk_bytes: usize,
    depth_in: usize,
    pool: ?*WidePool,
) !void {
    const size = host.peers.len;
    std.debug.assert(offsets.len == size and lens.len == size and local.len == lens[host.rank]);
    if (local.len > 0 and local.ptr != out_data.ptr + offsets[host.rank]) {
        WidePool.parallelCopy(pool, out_data[offsets[host.rank]..][0..local.len], local);
    }

    var any_bytes = local.len > 0;
    for (0..size) |p| {
        if (p != host.rank and lens[p] > 0) any_bytes = true;
    }
    if (!any_bytes) return;
    if (wideChunkWireCap(chunk_bytes) == null) return error.JacclRecvTooLarge;

    const tx_chunks: usize = if (local.len == 0) 0 else (local.len + chunk_bytes - 1) / chunk_bytes;
    var rx_chunks: [MAX_PEERS]usize = @splat(0);
    var rounds: [MAX_PEERS]usize = @splat(0);
    var max_rounds: usize = 0;
    for (0..size) |p| {
        if (p == host.rank) continue;
        rx_chunks[p] = if (lens[p] == 0) 0 else (lens[p] + chunk_bytes - 1) / chunk_bytes;
        rounds[p] = @max(tx_chunks, rx_chunks[p]);
        max_rounds = @max(max_rounds, rounds[p]);
    }
    if (max_rounds == 0) return;

    const active_depth: usize = @min(@max(depth_in, 1), @min(widePipelineDepth(chunk_bytes), max_rounds));
    var send_inflight: [WIDE_PIPELINE]usize = @splat(0);

    // Round 0 prime on every peer with rounds[p] > 0.
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank or rounds[p] == 0) continue;
        if (0 < rx_chunks[p]) {
            try peer.postRecvBytes(0, wideChunkWireBytes(0, lens[p], chunk_bytes));
        }
        try peer.announceReady();
    }
    const wire0_tx = if (0 < tx_chunks) wideChunkWireBytes(0, local.len, chunk_bytes) else 0;
    if (0 < tx_chunks) {
        const len0 = @min(chunk_bytes, local.len);
        const sbuf0 = host.sendBuf(0, 0);
        WidePool.parallelCopy(pool, sbuf0[0..len0], local[0..len0]);
        if (wire0_tx > len0) @memset(sbuf0[len0..wire0_tx], 0);
    }
    for (host.peers, 0..) |peer, p| {
        if (p == host.rank or rounds[p] == 0) continue;
        try peer.awaitReady(null);
    }
    if (0 < tx_chunks) {
        for (host.peers, 0..) |_, p| {
            if (p == host.rank or rounds[p] == 0) continue;
            try host.postSendToPeer(p, 0, wire0_tx);
            send_inflight[0] += 1;
        }
    }

    // Pipeline round 1 recv + credit on every peer with rounds[p] >= 2.
    if (active_depth == 2) {
        for (host.peers, 0..) |peer, p| {
            if (p == host.rank or rounds[p] < 2) continue;
            if (1 < rx_chunks[p]) {
                try peer.postRecvBytes(1, wideChunkWireBytes(1, lens[p], chunk_bytes));
            }
            try peer.announceReady();
        }
    }

    for (0..max_rounds) |r| {
        const r_slot = r % active_depth;
        const next_c = r + 1;
        const next_slot = next_c % active_depth;
        const has_next_tx = next_c < tx_chunks;
        const pipeline_any_next = (active_depth == 2) and (next_c < max_rounds);
        const need_tx_buf = pipeline_any_next and has_next_tx;
        const next_off = next_c * chunk_bytes;
        const next_len = if (has_next_tx) @min(chunk_bytes, local.len - next_off) else 0;
        const next_wire_tx = if (has_next_tx) wideChunkWireBytes(next_c, local.len, chunk_bytes) else 0;

        var got_data: [MAX_PEERS]bool = @splat(true);
        var recv_slots: [MAX_PEERS]u8 = @splat(0);
        var sent_next: [MAX_PEERS]bool = @splat(true);
        var next_buf_prepared = !need_tx_buf;
        for (0..size) |p| {
            if (p == host.rank) continue;
            if (r < rx_chunks[p]) got_data[p] = false;
            if (active_depth == 2 and next_c < rounds[p]) sent_next[p] = false;
            if (r < rounds[p]) host.peers[p].resetStall();
        }

        while (true) {
            if (!next_buf_prepared and send_inflight[next_slot] == 0) {
                const sbuf = host.sendBuf(next_slot, 0);
                WidePool.parallelCopy(pool, sbuf[0..next_len], local[next_off..][0..next_len]);
                if (next_wire_tx > next_len) @memset(sbuf[next_len..next_wire_tx], 0);
                next_buf_prepared = true;
            }
            var all_done = true;
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank) continue;
                if (!got_data[p] or !sent_next[p] or (!next_buf_prepared and peer.pendingSends() > 0)) {
                    var done: [PIPELINE]usize = @splat(0);
                    _ = try peer.pollEvents(&done);
                    for (0..WIDE_PIPELINE) |s| send_inflight[s] -|= done[s];
                }
                if (!got_data[p]) {
                    if (peer.popArrived()) |arr| {
                        recv_slots[p] = try validateWideArrived(arr, wideChunkWireBytes(r, lens[p], chunk_bytes));
                        got_data[p] = true;
                    }
                }
                if (!sent_next[p] and next_buf_prepared and peer.readyReceived() > 0) {
                    peer.consumeReady();
                    if (has_next_tx) {
                        try host.postSendToPeer(p, next_slot, next_wire_tx);
                        send_inflight[next_slot] += 1;
                    }
                    sent_next[p] = true;
                }
                if (!got_data[p] or !sent_next[p]) all_done = false;
            }
            if (all_done) break;
        }

        const r_off = r * chunk_bytes;
        for (host.peers, 0..) |peer, p| {
            if (p == host.rank or r >= rx_chunks[p]) continue;
            const r_len = @min(chunk_bytes, lens[p] - r_off);
            WidePool.parallelCopy(pool, out_data[offsets[p] + r_off ..][0..r_len], peer.recvData(recv_slots[p])[0..r_len]);
        }

        if (active_depth == 2) {
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank or r + 2 >= rounds[p]) continue;
                if (r + 2 < rx_chunks[p]) {
                    try peer.postRecvBytes(r_slot, wideChunkWireBytes(r + 2, lens[p], chunk_bytes));
                }
                try peer.announceReady();
            }
        } else if (next_c < max_rounds) {
            try drainWideSends(host, &send_inflight);
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank or next_c >= rounds[p]) continue;
                if (next_c < rx_chunks[p]) {
                    try peer.postRecvBytes(0, wideChunkWireBytes(next_c, lens[p], chunk_bytes));
                }
                try peer.announceReady();
            }
            if (has_next_tx) {
                const sbuf = host.sendBuf(0, 0);
                WidePool.parallelCopy(pool, sbuf[0..next_len], local[next_off..][0..next_len]);
                if (next_wire_tx > next_len) @memset(sbuf[next_len..next_wire_tx], 0);
            }
            for (host.peers, 0..) |peer, p| {
                if (p == host.rank or next_c >= rounds[p]) continue;
                try peer.awaitReady(null);
            }
            if (has_next_tx) {
                for (host.peers, 0..) |_, p| {
                    if (p == host.rank or next_c >= rounds[p]) continue;
                    try host.postSendToPeer(p, 0, next_wire_tx);
                    send_inflight[0] += 1;
                }
            }
        }
    }

    try drainWideSends(host, &send_inflight);
}

pub const MultiWireTwoRankHost = struct {
    ctx: *anyopaque,
    rank: usize,
    peers: []const WidePeer,
    send_buf_fn: *const fn (*anyopaque, usize, usize) [*]u8,
    post_send_wire_fn: *const fn (*anyopaque, usize, usize, usize) anyerror!void,

    pub fn sendBuf(self: MultiWireTwoRankHost, wire: usize, slot: usize) [*]u8 {
        return self.send_buf_fn(self.ctx, wire, slot);
    }

    pub fn postSendWire(self: MultiWireTwoRankHost, wire: usize, slot: usize, byte_len: usize) !void {
        return self.post_send_wire_fn(self.ctx, wire, slot, byte_len);
    }
};

fn stagePadded(dst: [*]u8, src: [*]const u8, data_len: usize, wire_len: usize) void {
    @memcpy(dst[0..data_len], src[0..data_len]);
    if (wire_len > data_len) @memset(dst[data_len..wire_len], 0);
}

fn reduceTwoRankOrdered(comptime dt: DType, rank: usize, own: []const u8, peer: []const u8, dst: []u8) void {
    if (rank == 0) {
        reduceAddTwoSlice(dt, own, peer, dst);
    } else {
        reduceAddTwoSlice(dt, peer, own, dst);
    }
}

fn splitCountAcrossWires(
    count: usize,
    n_wires: usize,
    max_wire_elems: ?usize,
    offs: *[RING_MAX_CONNS]usize,
    lens: *[RING_MAX_CONNS]usize,
) usize {
    std.debug.assert(n_wires >= 1 and n_wires <= RING_MAX_CONNS);
    if (count == 0) return 0;
    const raw_per = (count + n_wires - 1) / n_wires;
    const aligned = std.mem.alignForward(usize, raw_per, 8);
    const per_wire = if (max_wire_elems) |cap| @min(cap, aligned) else aligned;
    var active: usize = 0;
    var pos: usize = 0;
    for (0..n_wires) |w| {
        if (pos >= count) break;
        const len = @min(per_wire, count - pos);
        offs[w] = pos;
        lens[w] = len;
        pos += len;
        active += 1;
    }
    return active;
}

/// Zero-thread-spawn single-chunk 2-rank allReduce striped across `host.peers.len` parallel TB5 links.
/// Safe for in-place (`in_ptr == out_ptr`): copies all wire slices into `sendBuf` before writing `out_ptr`.
/// Preserves rank-ordered reduction (`rank 0`: `own + peer`, `rank 1`: `peer + own`) identically to single-wire.
pub fn twoRankMultiWireSingleChunkWith(
    comptime dt: DType,
    host: MultiWireTwoRankHost,
    send_slot: *[RING_MAX_CONNS]usize,
    slot_busy: *[RING_MAX_CONNS][PIPELINE]bool,
    in_ptr: [*]const u8,
    out_ptr: [*]u8,
    count: usize,
) !void {
    if (count == 0) return;
    const n_wires = host.peers.len;
    std.debug.assert(n_wires >= 1 and n_wires <= RING_MAX_CONNS);
    const elem_b = dt.elemBytes();
    const max_wire_elems = MAX_BUFFER_SIZE / elem_b;
    if (count > n_wires * max_wire_elems) return error.JacclRecvTooLarge;

    var offs: [RING_MAX_CONNS]usize = @splat(0);
    var lens: [RING_MAX_CONNS]usize = @splat(0);
    const active = splitCountAcrossWires(count, n_wires, max_wire_elems, &offs, &lens);

    var slots: [RING_MAX_CONNS]usize = @splat(0);
    var byte_lens: [RING_MAX_CONNS]usize = @splat(0);
    var xfer_bytes: [RING_MAX_CONNS]usize = @splat(0);
    var sbufs: [RING_MAX_CONNS][*]u8 = undefined;

    for (0..active) |w| {
        slots[w] = send_slot[w];
        byte_lens[w] = lens[w] * elem_b;
        xfer_bytes[w] = twoRankWireBytes(byte_lens[w]);
        if (slot_busy[w][slots[w]]) host.peers[w].resetStall();
    }

    while (true) {
        var any_busy = false;
        for (0..active) |w| {
            if (!slot_busy[w][slots[w]]) continue;
            var done: [PIPELINE]usize = @splat(0);
            _ = try host.peers[w].pollEvents(&done);
            for (0..PIPELINE) |i| {
                if (done[i] > 0) slot_busy[w][i] = false;
            }
            if (slot_busy[w][slots[w]]) any_busy = true;
        }
        if (!any_busy) break;
    }

    for (0..active) |w| {
        try host.peers[w].postRecvBytes(0, xfer_bytes[w]);
        try host.peers[w].announceReady();
    }
    for (0..active) |w| {
        const b = slots[w];
        sbufs[w] = host.sendBuf(w, b);
        stagePadded(sbufs[w], in_ptr + offs[w] * elem_b, byte_lens[w], xfer_bytes[w]);
        host.peers[w].resetStall();
    }

    var sent: [RING_MAX_CONNS]bool = @splat(false);
    var arrived: [RING_MAX_CONNS]bool = @splat(false);

    while (true) {
        var all_done = true;
        for (0..active) |w| {
            if (sent[w] and arrived[w]) continue;
            var done: [PIPELINE]usize = @splat(0);
            _ = try host.peers[w].pollEvents(&done);
            for (0..PIPELINE) |i| {
                if (done[i] > 0) slot_busy[w][i] = false;
            }
            if (!sent[w] and host.peers[w].readyReceived() > 0) {
                host.peers[w].consumeReady();
                const b = slots[w];
                try host.postSendWire(w, b, xfer_bytes[w]);
                slot_busy[w][b] = true;
                send_slot[w] = (b + 1) % PIPELINE;
                sent[w] = true;
            }
            if (!arrived[w]) {
                if (host.peers[w].popArrived()) |arr| {
                    const b_len = byte_lens[w];
                    const off_b = offs[w] * elem_b;
                    reduceTwoRankOrdered(dt, host.rank, sbufs[w][0..b_len], host.peers[w].recvData(arr.slot)[0..b_len], out_ptr[off_b..][0..b_len]);
                    arrived[w] = true;
                }
            }
            if (!sent[w] or !arrived[w]) all_done = false;
        }
        if (all_done) break;
    }
}

/// Zero-thread-spawn sliding-window wide 2-rank allReduce driving `host.peers.len` parallel TB5 links
/// concurrently from a single polling loop. Safe for in-place (`in_ptr == out_ptr`) and strictly honors
/// the macOS TB5 `< 4 MiB` / `<= 7 WR` per-QP receive cap on every wire.
pub fn wideAllReduceTwoRankMultiWireWith(
    comptime dt: DType,
    host: MultiWireTwoRankHost,
    in_ptr: [*]const u8,
    out_ptr: [*]u8,
    count: usize,
    chunk_bytes_in: usize,
    depth_in: usize,
) !void {
    if (count == 0) return;
    const n_wires = host.peers.len;
    std.debug.assert(n_wires >= 1 and n_wires <= RING_MAX_CONNS);
    const elem_b = dt.elemBytes();
    if (chunk_bytes_in == 0) return error.JacclRecvTooLarge;
    const chunk_elems = @max(@as(usize, 1), chunk_bytes_in / elem_b);
    const chunk_bytes = chunk_elems * elem_b;
    if (wideChunkWireCap(chunk_bytes) == null) return error.JacclRecvTooLarge;
    const max_depth = @min(@max(depth_in, 1), widePipelineDepth(chunk_bytes));

    var offs: [RING_MAX_CONNS]usize = @splat(0);
    var lens: [RING_MAX_CONNS]usize = @splat(0);
    const active = splitCountAcrossWires(count, n_wires, null, &offs, &lens);

    const WireState = struct {
        base_b: usize = 0,
        total_b: usize = 0,
        total_chunks: usize = 0,
        active_depth: usize = 1,
        r: usize = 0,
        send_inflight: [WIDE_PIPELINE]usize = @splat(0),
        sent_cur: bool = false,
        primed_c1: bool = true,
        got_cur: bool = false,
        recv_slot: u8 = 0,
        next_prepared: bool = false,
        sent_next: bool = false,
        done: bool = true,
    };

    var ws: [RING_MAX_CONNS]WireState = @splat(.{});
    for (0..active) |w| {
        const w_total_b = lens[w] * elem_b;
        const w_chunks = (lens[w] + chunk_elems - 1) / chunk_elems;
        const w_depth = @min(max_depth, w_chunks);
        ws[w] = .{
            .base_b = offs[w] * elem_b,
            .total_b = w_total_b,
            .total_chunks = w_chunks,
            .active_depth = w_depth,
            .r = 0,
            .sent_cur = false,
            .primed_c1 = w_depth < 2,
            .got_cur = false,
            .next_prepared = !(w_depth == 2 and w_chunks > 1),
            .sent_next = !(w_depth == 2 and w_chunks > 1),
            .done = false,
        };
        const wire0 = wideChunkWireBytes(0, w_total_b, chunk_bytes);
        try host.peers[w].postRecvBytes(0, wire0);
        try host.peers[w].announceReady();
    }

    for (0..active) |w| {
        const len0 = @min(chunk_bytes, ws[w].total_b);
        const wire0 = wideChunkWireBytes(0, ws[w].total_b, chunk_bytes);
        stagePadded(host.sendBuf(w, 0), in_ptr + ws[w].base_b, len0, wire0);
        host.peers[w].resetStall();
    }

    while (true) {
        var all_done = true;
        for (0..active) |w| {
            var st = &ws[w];
            if (st.done) continue;
            all_done = false;

            const peer = host.peers[w];
            var done_ev: [PIPELINE]usize = @splat(0);
            _ = try peer.pollEvents(&done_ev);
            for (0..WIDE_PIPELINE) |s| st.send_inflight[s] -|= done_ev[s];

            const r = st.r;
            const r_slot = r % st.active_depth;
            const next_c = r + 1;
            const has_next = next_c < st.total_chunks;
            const pipeline_next = (st.active_depth == 2) and has_next;
            const next_slot = next_c % st.active_depth;

            if (!st.sent_cur and peer.readyReceived() > 0) {
                peer.consumeReady();
                const wire_r = wideChunkWireBytes(r, st.total_b, chunk_bytes);
                try host.postSendWire(w, r_slot, wire_r);
                st.send_inflight[r_slot] += 1;
                st.sent_cur = true;
                // Only prime chunk 1 after chunk 0 has been sent (strict TB5 FIFO RQ order).
                if (!st.primed_c1) {
                    const wire1 = wideChunkWireBytes(1, st.total_b, chunk_bytes);
                    try peer.postRecvBytes(1, wire1);
                    try peer.announceReady();
                    st.primed_c1 = true;
                }
            }

            if (pipeline_next and !st.next_prepared and st.send_inflight[next_slot] == 0) {
                const next_off = next_c * chunk_bytes;
                const next_len = @min(chunk_bytes, st.total_b - next_off);
                const next_wire = wideChunkWireBytes(next_c, st.total_b, chunk_bytes);
                stagePadded(host.sendBuf(w, next_slot), in_ptr + st.base_b + next_off, next_len, next_wire);
                st.next_prepared = true;
            }

            if (pipeline_next and st.sent_cur and !st.sent_next and st.next_prepared and peer.readyReceived() > 0) {
                peer.consumeReady();
                const next_wire = wideChunkWireBytes(next_c, st.total_b, chunk_bytes);
                try host.postSendWire(w, next_slot, next_wire);
                st.send_inflight[next_slot] += 1;
                st.sent_next = true;
            }

            if (!st.got_cur) {
                if (peer.popArrived()) |arr| {
                    st.recv_slot = try validateWideArrived(arr, wideChunkWireBytes(r, st.total_b, chunk_bytes));
                    st.got_cur = true;
                }
            }

            if (st.sent_cur and st.got_cur and (!pipeline_next or st.sent_next)) {
                const r_off = r * chunk_bytes;
                const r_len = @min(chunk_bytes, st.total_b - r_off);
                reduceTwoRankOrdered(dt, host.rank, host.sendBuf(w, r_slot)[0..r_len], peer.recvData(st.recv_slot)[0..r_len], out_ptr[st.base_b + r_off ..][0..r_len]);

                if (st.active_depth == 2 and r + 2 < st.total_chunks) {
                    const wire_fut = wideChunkWireBytes(r + 2, st.total_b, chunk_bytes);
                    try peer.postRecvBytes(r_slot, wire_fut);
                    try peer.announceReady();
                }

                if (!has_next) {
                    st.done = true;
                } else {
                    st.r = next_c;
                    st.got_cur = false;
                    if (st.active_depth == 2) {
                        st.sent_cur = true;
                        const has_after = (next_c + 1) < st.total_chunks;
                        st.next_prepared = !has_after;
                        st.sent_next = !has_after;
                    } else {
                        while (st.send_inflight[0] > 0) {
                            var d: [PIPELINE]usize = @splat(0);
                            _ = try peer.pollEvents(&d);
                            for (0..WIDE_PIPELINE) |s| st.send_inflight[s] -|= d[s];
                        }
                        const next_off = next_c * chunk_bytes;
                        const next_len = @min(chunk_bytes, st.total_b - next_off);
                        const next_wire = wideChunkWireBytes(next_c, st.total_b, chunk_bytes);
                        try peer.postRecvBytes(0, next_wire);
                        try peer.announceReady();
                        stagePadded(host.sendBuf(w, 0), in_ptr + st.base_b + next_off, next_len, next_wire);
                        st.sent_cur = false;
                        st.next_prepared = true;
                        st.sent_next = true;
                    }
                    peer.resetStall();
                }
            }
        }
        if (all_done) break;
    }

    for (0..active) |w| host.peers[w].resetStall();
    while (true) {
        var any = false;
        for (0..active) |w| {
            var busy = false;
            for (0..WIDE_PIPELINE) |s| if (ws[w].send_inflight[s] > 0) {
                busy = true;
                break;
            };
            if (!busy) continue;
            any = true;
            var done_ev: [PIPELINE]usize = @splat(0);
            _ = try host.peers[w].pollEvents(&done_ev);
            for (0..WIDE_PIPELINE) |s| ws[w].send_inflight[s] -|= done_ev[s];
        }
        if (!any) break;
    }
}
