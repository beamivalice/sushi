//! Ring-topology JACCL RDMA collective group (`RingGroup`).
const std = @import("std");
const common = @import("common.zig");
const reduce = @import("reduce.zig");
const side_channel = @import("side_channel.zig");
const transport = @import("transport.zig");

const c = common.c;
const NUM_BUFFERS = common.NUM_BUFFERS;
const MAX_BUFFER_SIZE = common.MAX_BUFFER_SIZE;
const SEND_WR = common.SEND_WR;
const resolvedCollectiveTimeoutNs = common.resolvedCollectiveTimeoutNs;
const DType = common.DType;
const bufferSizeFromMessage = common.bufferSizeFromMessage;
const ringWireBytes = common.ringWireBytes;
const ringStepTransfer = common.ringStepTransfer;
const FailureState = common.FailureState;

const reduceAddSlice = reduce.reduceAddSlice;

const DeviceMatrix = side_channel.DeviceMatrix;
const TcpSideChannel = side_channel.TcpSideChannel;
const FormOptions = side_channel.FormOptions;
const Formation = side_channel.Formation;

const SharedBuffer = transport.SharedBuffer;
const Connection = transport.Connection;

pub const RingGroup = struct {
    allocator: std.mem.Allocator,
    rank: usize,
    size: usize,
    n_conns: usize,
    side_channel: TcpSideChannel,
    failure: *FailureState,
    owns_failure: bool = true,
    left: []Connection,
    right: []Connection,
    /// `[buff * 2 * n_conns + dir * n_conns + wire]` (dir: 0=right/send_to_right, 1=left/send_to_left), each `MAX_BUFFER_SIZE`.
    send_buffers: []SharedBuffer,

    pub fn init(allocator: std.mem.Allocator, rank: usize, matrix: *const DeviceMatrix, coord_addr: []const u8, opts: FormOptions) !RingGroup {
        if (!matrix.isValidRing(rank)) return error.JacclInvalidRing;
        const size = matrix.size;
        const left_rank = (rank + size - 1) % size;
        const right_rank = (rank + 1) % size;
        const n_conns = matrix.at(rank, right_rank).len;

        const formation = try Formation.begin(allocator, opts);
        errdefer formation.abandon(allocator);
        const failure_state = formation.failure;
        var sc = try formation.sideChannel(allocator, rank, size, coord_addr);
        errdefer sc.deinit();

        const left = try allocator.alloc(Connection, n_conns);
        var l_made: usize = 0;
        errdefer {
            for (left[0..l_made]) |*cn| cn.deinit();
            allocator.free(left);
        }
        const right = try allocator.alloc(Connection, n_conns);
        var r_made: usize = 0;
        errdefer {
            for (right[0..r_made]) |*cn| cn.deinit();
            allocator.free(right);
        }

        for (0..n_conns) |w| {
            left[w] = try Connection.openReady(matrix.at(rank, left_rank)[w]);
            left[w].peer_rank = @intCast(left_rank);
            left[w].wire_idx = @intCast(w);
            l_made += 1;
            right[w] = try Connection.openReady(matrix.at(rank, right_rank)[w]);
            right[w].peer_rank = @intCast(right_rank);
            right[w].wire_idx = @intCast(w);
            r_made += 1;
        }

        const total_bufs = NUM_BUFFERS * 2 * n_conns;
        const send_bufs = try allocator.alloc(SharedBuffer, total_bufs);
        var sb_made: usize = 0;
        errdefer {
            for (send_bufs[0..sb_made]) |*b| b.deinit();
            allocator.free(send_bufs);
        }

        for (0..NUM_BUFFERS) |b| {
            for (0..2) |dir| {
                for (0..n_conns) |w| {
                    const idx = b * 2 * n_conns + dir * n_conns + w;
                    const send_pd = if (dir == 0) right[w].pd.? else left[w].pd.?;
                    send_bufs[idx] = try SharedBuffer.init(MAX_BUFFER_SIZE);
                    sb_made += 1;
                    try send_bufs[idx].registerPd(send_pd);
                }
            }
        }

        const local_dests = try allocator.alloc(c.ibv_shim_dest, 2 * n_conns);
        defer allocator.free(local_dests);
        for (0..n_conns) |w| {
            local_dests[w] = try left[w].queryDest();
            local_dests[n_conns + w] = try right[w].queryDest();
        }
        const all_dests = try allocator.alloc(c.ibv_shim_dest, size * 2 * n_conns);
        defer allocator.free(all_dests);
        try sc.allGather(std.mem.sliceAsBytes(local_dests), std.mem.sliceAsBytes(all_dests));

        for (0..n_conns) |w| {
            const peer_right_for_our_left = &all_dests[left_rank * 2 * n_conns + n_conns + w];
            const peer_left_for_our_right = &all_dests[right_rank * 2 * n_conns + w];
            try left[w].qpRtrRts(peer_right_for_our_left);
            try right[w].qpRtrRts(peer_left_for_our_right);
            try left[w].postReadyRecv();
            try right[w].postReadyRecv();
        }
        try sc.barrier();

        const timeout_ns = resolvedCollectiveTimeoutNs();
        if (!opts.commit_later) try sc.endFormation();
        sc.io_timeout_ms = @max(@divTrunc(timeout_ns, std.time.ns_per_ms), 1);

        const self = RingGroup{
            .allocator = allocator,
            .rank = rank,
            .size = size,
            .n_conns = n_conns,
            .side_channel = sc,
            .failure = failure_state,
            .owns_failure = formation.owns_failure,
            .left = left,
            .right = right,
            .send_buffers = send_bufs,
        };
        for (self.left) |*cn| {
            cn.failure = failure_state;
            cn.timeout_ns = timeout_ns;
        }
        for (self.right) |*cn| {
            cn.failure = failure_state;
            cn.timeout_ns = timeout_ns;
        }
        return self;
    }

    pub fn teardownRingResources(
        comptime ConnT: type,
        comptime BufT: type,
        right: []ConnT,
        left: []ConnT,
        send_buffers: []BufT,
        skip_drain: bool,
    ) void {
        if (!skip_drain) {
            for (right) |*cn| cn.drainPendingSends() catch {};
            for (left) |*cn| cn.drainPendingSends() catch {};
        }
        // Destroy QPs and CQs before deregistering send MRs so cancelling mid-collective never
        // leaves active WRs referencing those MRs (which makes `ibv_dereg_mr` fail and leaks pinned pages).
        for (right) |*cn| cn.releaseQueue();
        for (left) |*cn| cn.releaseQueue();
        for (send_buffers) |*b| b.deinit();
        for (right) |*cn| cn.deinit();
        for (left) |*cn| cn.deinit();
    }

    pub fn deinit(self: *RingGroup) void {
        const skip_drain = self.failure.isFailed() or self.failure.isCancelled();
        teardownRingResources(Connection, SharedBuffer, self.right, self.left, self.send_buffers, skip_drain);
        self.allocator.free(self.send_buffers);
        self.allocator.free(self.right);
        self.allocator.free(self.left);
        if (self.owns_failure) self.allocator.destroy(self.failure);
        self.side_channel.deinit();
        self.* = undefined;
    }

    fn sBuf(self: *RingGroup, buff: usize, dir: usize, w: usize) *SharedBuffer {
        return &self.send_buffers[buff * 2 * self.n_conns + dir * self.n_conns + w];
    }

    /// Ring step-by-step reduce-scatter + all-gather over wire 0 (left/right).
    pub fn allSum(self: *RingGroup, comptime dt: DType, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        if (count == 0) return;
        const elem_b = dt.elemBytes();
        const chunk_elems = (count + self.size - 1) / self.size;
        const total_padded = chunk_elems * self.size;
        var send_chunk: usize = self.rank;
        var recv_chunk: usize = (self.rank + self.size - 1) % self.size;

        if (in_ptr != out_ptr) {
            @memcpy(out_ptr[0 .. count * elem_b], in_ptr[0 .. count * elem_b]);
        }

        // Phase 1: Reduce-scatter (size - 1 steps).
        for (0..self.size - 1) |_| {
            try self.ringExchange(send_chunk * chunk_elems, recv_chunk * chunk_elems, chunk_elems, count, total_padded, elem_b, out_ptr, out_ptr, dt, true);
            send_chunk = recv_chunk;
            recv_chunk = (recv_chunk + self.size - 1) % self.size;
        }

        // Phase 2: All-gather (size - 1 steps).
        for (0..self.size - 1) |_| {
            try self.ringExchange(send_chunk * chunk_elems, recv_chunk * chunk_elems, chunk_elems, count, total_padded, elem_b, out_ptr, out_ptr, dt, false);
            send_chunk = recv_chunk;
            recv_chunk = (recv_chunk + self.size - 1) % self.size;
        }
    }

    fn ringExchange(
        self: *RingGroup,
        send_off_elems: usize,
        recv_off_elems: usize,
        chunk_elems: usize,
        total_elems: usize,
        _: usize,
        elem_b: usize,
        src_ptr: [*]const u8,
        dst_ptr: [*]u8,
        comptime dt: DType,
        comptime reduce_op: bool,
    ) !void {
        const max_bytes = chunk_elems * elem_b;
        if (max_bytes == 0) return;

        const step_bytes = (bufferSizeFromMessage(chunk_elems * elem_b).bytes / elem_b) * elem_b;
        var off_b: usize = 0;
        while (off_b < max_bytes) : (off_b += step_bytes) {
            const xfer = ringStepTransfer(send_off_elems, recv_off_elems, chunk_elems, total_elems, elem_b, off_b, step_bytes);
            const s_len = xfer.s_len;
            const r_len = xfer.r_len;
            const s_xfer = xfer.s_xfer;
            const r_xfer = xfer.r_xfer;
            if (r_len > 0) {
                try self.left[0].postRecvBytes(0, r_xfer);
            }
            try self.left[0].announceReady();
            try self.right[0].announceReady();
            try self.left[0].awaitReady(null);
            try self.right[0].awaitReady(null);
            if (s_len > 0) {
                @memcpy(self.sBuf(0, 0, 0).data[0..s_len], src_ptr[send_off_elems * elem_b + off_b ..][0..s_len]);
                try self.right[0].postSendBytes(self.sBuf(0, 0, 0), s_xfer, (SEND_WR << 16) | 2);
            }
            var recv_done = r_len == 0;
            while (!recv_done or self.right[0].pending_sends > 0) {
                if (!recv_done) {
                    _ = try self.left[0].pollEvents(null);
                    if (self.left[0].popArrived()) |arr| {
                        const dst_slice = dst_ptr[recv_off_elems * elem_b + off_b ..][0..r_len];
                        const rec_slice = self.left[0].recv_pool[arr.slot].data[0..r_len];
                        if (reduce_op) reduceAddSlice(dt, rec_slice, dst_slice) else @memcpy(dst_slice, rec_slice);
                        recv_done = true;
                    }
                }
                if (self.right[0].pending_sends > 0) {
                    _ = try self.right[0].pollEvents(null);
                }
            }
        }
    }

    pub fn allGather(self: *RingGroup, in_ptr: [*]const u8, out_ptr: [*]u8, n_bytes: usize) !void {
        if (n_bytes == 0) return;
        const our = out_ptr + self.rank * n_bytes;
        if (in_ptr != our) @memcpy(our[0..n_bytes], in_ptr[0..n_bytes]);
        var send_chunk: usize = self.rank;
        var recv_chunk: usize = (self.rank + self.size - 1) % self.size;
        for (0..self.size - 1) |_| {
            try self.ringExchange(send_chunk * n_bytes, recv_chunk * n_bytes, n_bytes, self.size * n_bytes, self.size * n_bytes, 1, out_ptr, out_ptr, .u8, false);
            send_chunk = recv_chunk;
            recv_chunk = (recv_chunk + self.size - 1) % self.size;
        }
    }

    pub fn allGatherVar(self: *RingGroup, local: []const u8, out_data: []u8, offsets: []const usize, lens: []const usize) !void {
        std.debug.assert(offsets.len == self.size and lens.len == self.size and local.len == lens[self.rank]);
        if (local.len > 0 and local.ptr != out_data.ptr + offsets[self.rank]) @memcpy(out_data[offsets[self.rank]..][0..local.len], local);
        var send_rank: usize = self.rank;
        var recv_rank: usize = (self.rank + self.size - 1) % self.size;
        const step_bytes = MAX_BUFFER_SIZE;
        for (0..self.size - 1) |_| {
            const s_total = lens[send_rank];
            const r_total = lens[recv_rank];
            const tx_chunks: usize = if (s_total == 0) 0 else (s_total + step_bytes - 1) / step_bytes;
            const rx_chunks: usize = if (r_total == 0) 0 else (r_total + step_bytes - 1) / step_bytes;
            const n_rounds = @max(tx_chunks, rx_chunks);
            for (0..n_rounds) |c_idx| {
                const off_b = c_idx * step_bytes;
                const has_rx = c_idx < rx_chunks;
                const has_tx = c_idx < tx_chunks;
                const r_len = if (has_rx) @min(step_bytes, r_total - off_b) else 0;
                const s_len = if (has_tx) @min(step_bytes, s_total - off_b) else 0;
                const r_xfer = ringWireBytes(r_len);
                const s_xfer = ringWireBytes(s_len);
                if (has_rx) {
                    try self.left[0].postRecvBytes(0, r_xfer);
                    try self.left[0].announceReady();
                }
                if (has_tx) try self.right[0].announceReady();
                if (has_rx) try self.left[0].awaitReady(null);
                if (has_tx) try self.right[0].awaitReady(null);
                if (has_tx) {
                    @memcpy(self.sBuf(0, 0, 0).data[0..s_len], out_data[offsets[send_rank] + off_b ..][0..s_len]);
                    if (s_xfer > s_len) @memset(self.sBuf(0, 0, 0).data[s_len..s_xfer], 0);
                    try self.right[0].postSendBytes(self.sBuf(0, 0, 0), s_xfer, (SEND_WR << 16) | 2);
                }
                var recv_done = !has_rx;
                while (!recv_done or self.right[0].pending_sends > 0) {
                    if (!recv_done) {
                        _ = try self.left[0].pollEvents(null);
                        if (self.left[0].popArrived()) |arr| {
                            @memcpy(out_data[offsets[recv_rank] + off_b ..][0..r_len], self.left[0].recv_pool[arr.slot].data[0..r_len]);
                            recv_done = true;
                        }
                    }
                    if (self.right[0].pending_sends > 0) {
                        _ = try self.right[0].pollEvents(null);
                    }
                }
            }
            send_rank = recv_rank;
            recv_rank = (recv_rank + self.size - 1) % self.size;
        }
    }
};
