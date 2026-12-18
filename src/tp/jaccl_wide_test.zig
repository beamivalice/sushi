//! Host-tier unit tests for the wide sliding-window RDMA engine, multi-threaded NEON reductions,
//! variable-length `allGatherVar`, and clean MR/buffer teardown invariants in `src/tp/jaccl.zig`.
//! Invoked from `src/tp/jaccl.zig` test blocks so `zig build test-host` discovers and runs every case
//! without modifying `build.zig`.
const std = @import("std");
const jaccl = @import("jaccl.zig");
const expectError = @import("../test_expect.zig").expectError;

const WidePool = jaccl.WidePool;
const WidePeer = jaccl.WidePeer;
const WideHost = jaccl.WideHost;
const ArrivedRecv = jaccl.ArrivedRecv;
const SharedBuffer = jaccl.SharedBuffer;

// ── Strict Apple macOS TB5 Loopback QP Simulator ────────────────────────────

const READY_BYTES: usize = 64;
const TB5_MAX_RECV_WRS: usize = 7;

const PostedRecv = struct {
    is_ready: bool,
    slot: u8,
    ready_offset: usize,
    byte_len: usize,
};

/// One unidirectional UC channel (sender -> receiver) enforcing Apple macOS TB5 `librdma` invariants:
/// - max 7 outstanding posted `ibv_post_recv` WRs (`-ENOMEM` above 7)
/// - max 4 MiB total posted recv bytes per QP (`TB5_MAX_POSTED_RECV_BYTES`)
/// - exact FIFO SGE length match between send and head posted recv (`IBV_WC_LOC_LEN_ERR` on mismatch)
/// - disjoint ready-credit buffer offsets among simultaneously posted ready recvs
const SimChannel = struct {
    mu: std.Io.Mutex = .init,
    allocator: std.mem.Allocator,
    recv_bufs: [jaccl.WIDE_PIPELINE][]u8,
    rq: [16]PostedRecv = undefined,
    rq_head: usize = 0,
    rq_len: usize = 0,
    posted_bytes: usize = 0,
    max_posted_wrs: usize = 0,
    max_posted_bytes: usize = 0,
    ready_offset_busy: [2]bool = .{ false, false },
    next_ready_offset: usize = 0,
    arrived: [jaccl.RECV_POOL]ArrivedRecv = undefined,
    arrived_head: usize = 0,
    arrived_len: usize = 0,
    ready_received: usize = 0,
    tx_done_slots: [jaccl.WIDE_PIPELINE]usize = @splat(0),
    pending_sends: usize = 0,
    /// Deferred send packets waiting if receiver's RQ wasn't populated yet (never happens in valid credit protocol,
    /// so receiving a packet on an empty RQ immediately latches `protocol_err`).
    protocol_err: ?anyerror = null,

    fn init(allocator: std.mem.Allocator, buf_bytes: usize) !SimChannel {
        var bufs: [jaccl.WIDE_PIPELINE][]u8 = undefined;
        var made: usize = 0;
        errdefer for (bufs[0..made]) |b| allocator.free(b);
        for (0..jaccl.WIDE_PIPELINE) |i| {
            bufs[i] = try allocator.alloc(u8, buf_bytes);
            @memset(bufs[i], 0);
            made += 1;
        }
        var ch: SimChannel = .{
            .allocator = allocator,
            .recv_bufs = bufs,
        };
        // Resting invariant from MeshGroup.init: 1 standing ready recv at offset 0.
        try ch.postReadyRecvLocked();
        return ch;
    }

    fn deinit(self: *SimChannel) void {
        for (self.recv_bufs) |b| self.allocator.free(b);
    }

    fn postRecvLocked(self: *SimChannel, wr: PostedRecv) !void {
        if (self.protocol_err) |e| return e;
        if (self.rq_len >= TB5_MAX_RECV_WRS) {
            self.protocol_err = error.Tb5RecvWrLimitExceeded;
            return error.Tb5RecvWrLimitExceeded;
        }
        if (self.posted_bytes + wr.byte_len > jaccl.TB5_MAX_POSTED_RECV_BYTES) {
            self.protocol_err = error.Tb5RecvByteLimitExceeded;
            return error.Tb5RecvByteLimitExceeded;
        }
        if (wr.is_ready) {
            const idx: usize = if (wr.ready_offset == 0) 0 else 1;
            if (self.ready_offset_busy[idx]) {
                self.protocol_err = error.Tb5ReadyOffsetCollision;
                return error.Tb5ReadyOffsetCollision;
            }
            self.ready_offset_busy[idx] = true;
        }
        self.rq[(self.rq_head + self.rq_len) % self.rq.len] = wr;
        self.rq_len += 1;
        self.posted_bytes += wr.byte_len;
        self.max_posted_wrs = @max(self.max_posted_wrs, self.rq_len);
        self.max_posted_bytes = @max(self.max_posted_bytes, self.posted_bytes);
    }

    fn postReadyRecvLocked(self: *SimChannel) !void {
        const off = self.next_ready_offset;
        try self.postRecvLocked(.{ .is_ready = true, .slot = 0, .ready_offset = off, .byte_len = READY_BYTES });
        self.next_ready_offset = off ^ READY_BYTES;
    }

    fn deliverFromPeer(self: *SimChannel, is_ready: bool, payload: []const u8) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.protocol_err) |e| return e;
        if (self.rq_len == 0) {
            self.protocol_err = error.Tb5RqUnderrun;
            return error.Tb5RqUnderrun;
        }
        const head = self.rq[self.rq_head];
        self.rq_head = (self.rq_head + 1) % self.rq.len;
        self.rq_len -= 1;
        self.posted_bytes -= head.byte_len;

        if (head.is_ready != is_ready or head.byte_len != payload.len) {
            self.protocol_err = error.Tb5LocLenErr;
            return error.Tb5LocLenErr;
        }
        if (head.is_ready) {
            const idx: usize = if (head.ready_offset == 0) 0 else 1;
            self.ready_offset_busy[idx] = false;
            self.ready_received += 1;
        } else {
            if (self.arrived_len >= jaccl.RECV_POOL) {
                self.protocol_err = error.JacclRecvQueueOverflow;
                return error.JacclRecvQueueOverflow;
            }
            @memcpy(self.recv_bufs[head.slot][0..payload.len], payload);
            const tail = (self.arrived_head + self.arrived_len) % jaccl.RECV_POOL;
            self.arrived[tail] = .{ .slot = head.slot, .byte_len = @intCast(payload.len) };
            self.arrived_len += 1;
        }
    }
};

const SimEndpoint = struct {
    rx: *SimChannel,
    tx: *SimChannel,
    /// Mirror of completed events visible to owning rank after `pollEvents`.
    ready_received: usize = 0,
    arrived: [jaccl.RECV_POOL]ArrivedRecv = undefined,
    arrived_head: usize = 0,
    arrived_len: usize = 0,
    pending_sends: usize = 0,
    local_tx_done: [jaccl.WIDE_PIPELINE]usize = @splat(0),

    fn recvData(ctx: *anyopaque, slot: u8) [*]const u8 {
        const self: *SimEndpoint = @ptrCast(@alignCast(ctx));
        return self.rx.recv_bufs[slot].ptr;
    }

    fn readyReceived(ctx: *anyopaque) usize {
        const self: *SimEndpoint = @ptrCast(@alignCast(ctx));
        return self.ready_received;
    }

    fn consumeReady(ctx: *anyopaque) void {
        const self: *SimEndpoint = @ptrCast(@alignCast(ctx));
        self.ready_received -= 1;
    }

    fn arrivedLen(ctx: *anyopaque) usize {
        const self: *SimEndpoint = @ptrCast(@alignCast(ctx));
        return self.arrived_len;
    }

    fn pendingSends(ctx: *anyopaque) usize {
        const self: *SimEndpoint = @ptrCast(@alignCast(ctx));
        return self.pending_sends;
    }

    fn postRecvBytes(ctx: *anyopaque, slot: usize, bytes: usize) !void {
        const self: *SimEndpoint = @ptrCast(@alignCast(ctx));
        const io = std.Io.Threaded.global_single_threaded.io();
        self.rx.mu.lockUncancelable(io);
        defer self.rx.mu.unlock(io);
        if (bytes > self.rx.recv_bufs[slot].len) return error.JacclRecvTooLarge;
        try self.rx.postRecvLocked(.{ .is_ready = false, .slot = @intCast(slot), .ready_offset = 0, .byte_len = bytes });
    }

    fn announceReady(ctx: *anyopaque) !void {
        const self: *SimEndpoint = @ptrCast(@alignCast(ctx));
        const io = std.Io.Threaded.global_single_threaded.io();
        {
            self.rx.mu.lockUncancelable(io);
            defer self.rx.mu.unlock(io);
            try self.rx.postReadyRecvLocked();
        }
        const zeros: [READY_BYTES]u8 = @splat(0);
        try self.tx.deliverFromPeer(true, &zeros);
    }

    fn pollEvents(ctx: *anyopaque, send_buf_done: ?*[jaccl.PIPELINE]usize) !usize {
        const self: *SimEndpoint = @ptrCast(@alignCast(ctx));
        const io = std.Io.Threaded.global_single_threaded.io();
        var count: usize = 0;

        {
            self.rx.mu.lockUncancelable(io);
            defer self.rx.mu.unlock(io);
            if (self.rx.protocol_err) |e| return e;
            if (self.rx.ready_received > 0) {
                self.ready_received += self.rx.ready_received;
                count += self.rx.ready_received;
                self.rx.ready_received = 0;
            }
            while (self.rx.arrived_len > 0) {
                const item = self.rx.arrived[self.rx.arrived_head];
                self.rx.arrived_head = (self.rx.arrived_head + 1) % jaccl.RECV_POOL;
                self.rx.arrived_len -= 1;
                const tail = (self.arrived_head + self.arrived_len) % jaccl.RECV_POOL;
                self.arrived[tail] = item;
                self.arrived_len += 1;
                count += 1;
            }
        }
        for (0..jaccl.WIDE_PIPELINE) |s| {
            if (self.local_tx_done[s] > 0) {
                const n = self.local_tx_done[s];
                self.local_tx_done[s] = 0;
                self.pending_sends -= n;
                if (send_buf_done) |done| done[s] += n;
                count += n;
            }
        }
        if (count == 0) std.atomic.spinLoopHint();
        return count;
    }

    fn awaitReady(ctx: *anyopaque, done: ?*[jaccl.PIPELINE]usize) !void {
        const self: *SimEndpoint = @ptrCast(@alignCast(ctx));
        while (self.ready_received == 0) {
            _ = try pollEvents(ctx, done);
        }
        self.ready_received -= 1;
    }

    fn popArrived(ctx: *anyopaque) ?ArrivedRecv {
        const self: *SimEndpoint = @ptrCast(@alignCast(ctx));
        if (self.arrived_len == 0) return null;
        const item = self.arrived[self.arrived_head];
        self.arrived_head = (self.arrived_head + 1) % jaccl.RECV_POOL;
        self.arrived_len -= 1;
        return item;
    }

    fn resetStall(_: *anyopaque) void {}

    fn asWidePeer(self: *SimEndpoint) WidePeer {
        return .{
            .ctx = @ptrCast(self),
            .recv_data_fn = recvData,
            .ready_received_fn = readyReceived,
            .consume_ready_fn = consumeReady,
            .arrived_len_fn = arrivedLen,
            .pending_sends_fn = pendingSends,
            .post_recv_bytes_fn = postRecvBytes,
            .announce_ready_fn = announceReady,
            .await_ready_fn = awaitReady,
            .poll_events_fn = pollEvents,
            .pop_arrived_fn = popArrived,
            .reset_stall_fn = resetStall,
        };
    }
};

const SimMesh = struct {
    allocator: std.mem.Allocator,
    size: usize,
    buf_bytes: usize,
    /// `channels[dst * size + src]` carries packets sent from `src` to `dst`.
    channels: []SimChannel,
    endpoints: []SimEndpoint,
    send_bufs: [][]u8, // [rank * WIDE_PIPELINE + slot]
    scatter_send_bufs: [][]u8, // [(rank * WIDE_PIPELINE + slot) * size + peer]

    fn init(allocator: std.mem.Allocator, size: usize, buf_bytes: usize) !SimMesh {
        const channels = try allocator.alloc(SimChannel, size * size);
        var ch_made: usize = 0;
        errdefer {
            for (0..ch_made) |idx| {
                if (idx / size != idx % size) channels[idx].deinit();
            }
            allocator.free(channels);
        }
        for (0..size) |dst| {
            for (0..size) |src| {
                const idx = dst * size + src;
                if (dst != src) {
                    channels[idx] = try SimChannel.init(allocator, buf_bytes);
                }
                ch_made = idx + 1;
            }
        }

        const endpoints = try allocator.alloc(SimEndpoint, size * size);
        errdefer allocator.free(endpoints);
        for (0..size) |r| {
            for (0..size) |p| {
                if (r == p) continue;
                endpoints[r * size + p] = .{
                    .rx = &channels[r * size + p],
                    .tx = &channels[p * size + r],
                };
            }
        }

        const send_bufs = try allocator.alloc([]u8, size * jaccl.WIDE_PIPELINE);
        var sb_made: usize = 0;
        errdefer {
            for (send_bufs[0..sb_made]) |b| allocator.free(b);
            allocator.free(send_bufs);
        }
        for (send_bufs) |*b| {
            b.* = try allocator.alloc(u8, buf_bytes);
            @memset(b.*, 0);
            sb_made += 1;
        }

        const scatter_send_bufs = try allocator.alloc([]u8, size * jaccl.WIDE_PIPELINE * size);
        var sc_made: usize = 0;
        errdefer {
            for (scatter_send_bufs[0..sc_made]) |b| allocator.free(b);
            allocator.free(scatter_send_bufs);
        }
        for (scatter_send_bufs) |*b| {
            b.* = try allocator.alloc(u8, buf_bytes);
            @memset(b.*, 0);
            sc_made += 1;
        }

        return .{
            .allocator = allocator,
            .size = size,
            .buf_bytes = buf_bytes,
            .channels = channels,
            .endpoints = endpoints,
            .send_bufs = send_bufs,
            .scatter_send_bufs = scatter_send_bufs,
        };
    }

    fn deinit(self: *SimMesh) void {
        for (self.scatter_send_bufs) |b| self.allocator.free(b);
        self.allocator.free(self.scatter_send_bufs);
        for (self.send_bufs) |b| self.allocator.free(b);
        self.allocator.free(self.send_bufs);
        self.allocator.free(self.endpoints);
        for (0..self.size) |dst| {
            for (0..self.size) |src| {
                if (dst != src) self.channels[dst * self.size + src].deinit();
            }
        }
        self.allocator.free(self.channels);
    }

    fn assertRestingInvariants(self: *const SimMesh) !void {
        const t = std.testing;
        for (0..self.size) |r| {
            for (0..self.size) |p| {
                if (r == p) continue;
                const ep = &self.endpoints[r * self.size + p];
                const ch = &self.channels[r * self.size + p];
                try t.expect(ch.protocol_err == null);
                try t.expectEqual(@as(usize, 1), ch.rq_len);
                try t.expect(ch.rq[ch.rq_head].is_ready);
                try t.expectEqual(@as(usize, READY_BYTES), ch.posted_bytes);
                try t.expect(ch.max_posted_wrs <= TB5_MAX_RECV_WRS);
                try t.expect(ch.max_posted_bytes <= jaccl.TB5_MAX_POSTED_RECV_BYTES);
                try t.expectEqual(@as(usize, 0), ep.ready_received);
                try t.expectEqual(@as(usize, 0), ep.arrived_len);
                try t.expectEqual(@as(usize, 0), ep.pending_sends);
                try t.expectEqual(@as(usize, 0), ch.ready_received);
                try t.expectEqual(@as(usize, 0), ch.arrived_len);
            }
        }
    }

    const RankHostCtx = struct {
        mesh: *SimMesh,
        rank: usize,
        scatter: bool,

        fn sendBuf(raw: *anyopaque, slot: usize, peer: usize) [*]u8 {
            const c0: *RankHostCtx = @ptrCast(@alignCast(raw));
            if (c0.scatter) {
                return c0.mesh.scatter_send_bufs[(c0.rank * jaccl.WIDE_PIPELINE + slot) * c0.mesh.size + peer].ptr;
            }
            return c0.mesh.send_bufs[c0.rank * jaccl.WIDE_PIPELINE + slot].ptr;
        }

        fn postSendPeer(raw: *anyopaque, peer: usize, slot: usize, byte_len: usize) !void {
            const c0: *RankHostCtx = @ptrCast(@alignCast(raw));
            const ep = &c0.mesh.endpoints[c0.rank * c0.mesh.size + peer];
            const buf = sendBuf(raw, slot, peer);
            ep.pending_sends += 1;
            try ep.tx.deliverFromPeer(false, buf[0..byte_len]);
            ep.local_tx_done[slot] += 1;
        }
    };
};

// ── Test Runners (called from src/tp/jaccl.zig `test` blocks) ───────────────

pub fn runWidePoolReductionParity() !void {
    const t = std.testing;
    const a = t.allocator;

    const pool = try WidePool.create(a, 4);
    defer pool.destroy(a);

    // Sizes: odd tail, 1 MiB, 20.97 MB (2048 * 5120 * 2), and 41.94 MB (4096 * 5120 * 2) + non-SIMD tail.
    const bf16_counts = [_]usize{ 17, 512 * 1024 + 13, 2048 * 5120, 4096 * 5120 + 7 };
    const edge_bf16 = [_]u16{
        jaccl.f32ToBf16(1.0),    jaccl.f32ToBf16(-1.25), 0x3f81, 0x3b80, 0xbf81, 0xbb80, 0x0000, 0x8000,
        0x7f80,                  0xff80,                 0x7fc1, 0x7f81, 0x0001, 0x007f, 0x7f7f, jaccl.f32ToBf16(256.0),
        jaccl.f32ToBf16(-256.0), jaccl.f32ToBf16(3.75),
    };

    for (bf16_counts) |n| {
        const r0 = try a.alloc(u16, n);
        defer a.free(r0);
        const r1 = try a.alloc(u16, n);
        defer a.free(r1);
        const r2 = try a.alloc(u16, n);
        defer a.free(r2);
        const r3 = try a.alloc(u16, n);
        defer a.free(r3);
        const got2 = try a.alloc(u16, n);
        defer a.free(got2);
        const got4 = try a.alloc(u16, n);
        defer a.free(got4);
        const got_in = try a.alloc(u16, n);
        defer a.free(got_in);

        // Fill fast with deterministic pattern + edge-case lanes at start, stride boundaries, and tail.
        for (0..n) |i| {
            r0[i] = edge_bf16[(i * 5 + 0) % edge_bf16.len];
            r1[i] = edge_bf16[(i * 7 + 3) % edge_bf16.len];
            r2[i] = edge_bf16[(i * 11 + 5) % edge_bf16.len];
            r3[i] = edge_bf16[(i * 13 + 9) % edge_bf16.len];
        }

        WidePool.parallelCopy(pool, std.mem.sliceAsBytes(got_in), std.mem.sliceAsBytes(r0));
        WidePool.parallelReduceAddInplace(pool, .bf16, std.mem.sliceAsBytes(r1), std.mem.sliceAsBytes(got_in));
        WidePool.parallelReduceAdd2(pool, .bf16, std.mem.sliceAsBytes(r0), std.mem.sliceAsBytes(r1), std.mem.sliceAsBytes(got2));
        WidePool.parallelReduceSum4(
            pool,
            .bf16,
            std.mem.sliceAsBytes(r0),
            std.mem.sliceAsBytes(r1),
            std.mem.sliceAsBytes(r2),
            std.mem.sliceAsBytes(r3),
            std.mem.sliceAsBytes(got4),
        );

        // Compare bit-exact against scalar IEEE BF16 reference (checked across entire buffer for <= 1 MiB
        // and densely at head/worker-boundaries/tail + strided samples for 20-41 MB so test finishes fast).
        const step: usize = if (n > 2 * 1024 * 1024) 997 else 1;
        var idx: usize = 0;
        while (idx < n) : (idx += step) {
            const w2 = jaccl.f32ToBf16(jaccl.bf16ToF32(r0[idx]) + jaccl.bf16ToF32(r1[idx]));
            const w3 = jaccl.f32ToBf16(jaccl.bf16ToF32(w2) + jaccl.bf16ToF32(r2[idx]));
            const w4 = jaccl.f32ToBf16(jaccl.bf16ToF32(w3) + jaccl.bf16ToF32(r3[idx]));
            if ((w2 & 0x7fff) > 0x7f80) {
                try t.expect((got2[idx] & 0x7fff) > 0x7f80);
                try t.expect((got_in[idx] & 0x7fff) > 0x7f80);
            } else {
                try t.expectEqual(w2, got2[idx]);
                try t.expectEqual(w2, got_in[idx]);
            }
            if ((w4 & 0x7fff) > 0x7f80) {
                try t.expect((got4[idx] & 0x7fff) > 0x7f80);
            } else {
                try t.expectEqual(w4, got4[idx]);
            }
        }
        // Always check last 64 elements (non-SIMD tail) bit-exact!
        const tail_start = n -| 64;
        for (tail_start..n) |i| {
            const w2 = jaccl.f32ToBf16(jaccl.bf16ToF32(r0[i]) + jaccl.bf16ToF32(r1[i]));
            const w3 = jaccl.f32ToBf16(jaccl.bf16ToF32(w2) + jaccl.bf16ToF32(r2[i]));
            const w4 = jaccl.f32ToBf16(jaccl.bf16ToF32(w3) + jaccl.bf16ToF32(r3[i]));
            if ((w2 & 0x7fff) <= 0x7f80) {
                try t.expectEqual(w2, got2[i]);
                try t.expectEqual(w2, got_in[i]);
            }
            if ((w4 & 0x7fff) <= 0x7f80) {
                try t.expectEqual(w4, got4[i]);
            }
        }

        // Verify in-place aliasing on 4-way sum (`dst == r2`).
        if (n <= 1024 * 1024) {
            const aliased = try a.dupe(u16, r2);
            defer a.free(aliased);
            WidePool.parallelReduceSum4(
                pool,
                .bf16,
                std.mem.sliceAsBytes(r0),
                std.mem.sliceAsBytes(r1),
                std.mem.sliceAsBytes(aliased),
                std.mem.sliceAsBytes(r3),
                std.mem.sliceAsBytes(aliased),
            );
            try t.expectEqualSlices(u16, got4, aliased);
        }
    }

    // F32 multi-threaded parity across odd/unaligned sizes (including 1 MiB + tail).
    for ([_]usize{ 13, 256 * 1024 + 7, 1024 * 1024 + 5 }) |n| {
        const f0 = try a.alloc(f32, n);
        defer a.free(f0);
        const f1 = try a.alloc(f32, n);
        defer a.free(f1);
        const f2 = try a.alloc(f32, n);
        defer a.free(f2);
        const f3 = try a.alloc(f32, n);
        defer a.free(f3);
        const out2 = try a.alloc(f32, n);
        defer a.free(out2);
        const out4 = try a.alloc(f32, n);
        defer a.free(out4);

        for (0..n) |i| {
            const x: f32 = @floatFromInt(i % 97);
            f0[i] = x * 0.25 - 10.0;
            f1[i] = x * -0.125 + 3.5;
            f2[i] = x * 0.5 + 1.25;
            f3[i] = -x * 0.25 + 0.0625;
        }
        WidePool.parallelReduceAdd2(pool, .f32, std.mem.sliceAsBytes(f0), std.mem.sliceAsBytes(f1), std.mem.sliceAsBytes(out2));
        WidePool.parallelReduceSum4(
            pool,
            .f32,
            std.mem.sliceAsBytes(f0),
            std.mem.sliceAsBytes(f1),
            std.mem.sliceAsBytes(f2),
            std.mem.sliceAsBytes(f3),
            std.mem.sliceAsBytes(out4),
        );
        for (0..n) |i| {
            const w2 = f0[i] + f1[i];
            const w4 = ((f0[i] + f1[i]) + f2[i]) + f3[i];
            try t.expectEqual(@as(u32, @bitCast(w2)), @as(u32, @bitCast(out2[i])));
            try t.expectEqual(@as(u32, @bitCast(w4)), @as(u32, @bitCast(out4[i])));
        }
    }

    const cp_src = try a.alloc(u8, 512 * 1024);
    defer a.free(cp_src);
    const cp_dst = try a.alloc(u8, 512 * 1024);
    defer a.free(cp_dst);
    @memset(cp_src, 0x5a);
    WidePool.parallelCopy(pool, cp_dst, cp_src);
    try t.expectEqualSlices(u8, cp_src, cp_dst);
}

pub fn runWideSlidingWindowTp2AndTp4() !void {
    const t = std.testing;
    const a = t.allocator;

    // 1. TP2 concurrent sliding-window direct allReduce (depth=2 AND depth=1, out-of-place AND in-place).
    // Uses 256 KiB chunk stride over ~1.1 MiB payload (5 chunks, partial final chunk) so every sliding-window
    // transition (prime, overlap, wrap, partial tail, drain) runs fast and deterministically.
    const tp2_chunk = 256 * 1024;
    const tp2_count = 512 * 1024 + 37; // ~1.05 MB BF16 (non-multiple of chunk and SIMD)
    for ([_]usize{ 2, 1 }) |depth| {
        for ([_]bool{ false, true }) |in_place| {
            var mesh = try SimMesh.init(a, 2, tp2_chunk);
            defer mesh.deinit();

            var inputs: [2][]u16 = undefined;
            var outputs: [2][]u16 = undefined;
            for (0..2) |r| {
                inputs[r] = try a.alloc(u16, tp2_count);
                outputs[r] = if (in_place) inputs[r] else try a.alloc(u16, tp2_count);
                for (inputs[r], 0..) |*v, i| {
                    v.* = jaccl.f32ToBf16(@as(f32, @floatFromInt((i % 29) + r * 3)) * 0.5);
                }
            }
            defer for (0..2) |r| {
                if (!in_place) a.free(outputs[r]);
                a.free(inputs[r]);
            };

            const Worker = struct {
                mesh: *SimMesh,
                rank: usize,
                in_buf: []const u16,
                out_buf: []u16,
                chunk_b: usize,
                depth: usize,
                err: ?anyerror = null,

                fn run(self: *@This()) void {
                    const pool = WidePool.create(std.heap.c_allocator, 2) catch |e| {
                        self.err = e;
                        return;
                    };
                    defer pool.destroy(std.heap.c_allocator);
                    var peers: [2]WidePeer = undefined;
                    for (0..2) |p| {
                        if (p != self.rank) peers[p] = self.mesh.endpoints[self.rank * 2 + p].asWidePeer();
                    }
                    var hctx: SimMesh.RankHostCtx = .{ .mesh = self.mesh, .rank = self.rank, .scatter = false };
                    const host: WideHost = .{
                        .ctx = @ptrCast(&hctx),
                        .rank = self.rank,
                        .peers = &peers,
                        .send_buf_fn = SimMesh.RankHostCtx.sendBuf,
                        .post_send_peer_fn = SimMesh.RankHostCtx.postSendPeer,
                    };
                    jaccl.wideAllReduceDirectWith(
                        .bf16,
                        host,
                        @ptrCast(self.in_buf.ptr),
                        @ptrCast(self.out_buf.ptr),
                        self.in_buf.len,
                        self.chunk_b,
                        self.depth,
                        pool,
                    ) catch |e| {
                        self.err = e;
                    };
                }
            };

            var w0: Worker = .{ .mesh = &mesh, .rank = 0, .in_buf = inputs[0], .out_buf = outputs[0], .chunk_b = tp2_chunk, .depth = depth };
            var w1: Worker = .{ .mesh = &mesh, .rank = 1, .in_buf = inputs[1], .out_buf = outputs[1], .chunk_b = tp2_chunk, .depth = depth };
            const th1 = try std.Thread.spawn(.{}, Worker.run, .{&w1});
            w0.run();
            th1.join();
            try t.expect(w0.err == null);
            try t.expect(w1.err == null);
            try mesh.assertRestingInvariants();

            // Verify bit-exact parity against rank-ordered scalar reference on BOTH ranks.
            for (0..tp2_count) |i| {
                const a0 = jaccl.f32ToBf16(@as(f32, @floatFromInt(i % 29)) * 0.5);
                const a1 = jaccl.f32ToBf16(@as(f32, @floatFromInt((i % 29) + 3)) * 0.5);
                const want = jaccl.f32ToBf16(jaccl.bf16ToF32(a0) + jaccl.bf16ToF32(a1));
                try t.expectEqual(want, outputs[0][i]);
                try t.expectEqual(want, outputs[1][i]);
            }
        }
    }

    // 2. TP4 concurrent sliding-window reduce-scatter + all-gather across 4 ranks (in-place AND out-of-place,
    // verifying exact rank-ordered BF16 sum4 determinism where floating-point associativity matters!).
    const tp4_chunk = 128 * 1024;
    const tp4_shard = 180 * 1024 + 19; // 4 shards = ~1.44 MB BF16 (3 chunks/shard with partial tail!)
    const tp4_total = tp4_shard * 4;
    for ([_]bool{ false, true }) |in_place| {
        var mesh = try SimMesh.init(a, 4, tp4_chunk);
        defer mesh.deinit();

        var inputs: [4][]u16 = undefined;
        var outputs: [4][]u16 = undefined;
        for (0..4) |r| {
            inputs[r] = try a.alloc(u16, tp4_total);
            outputs[r] = if (in_place) inputs[r] else try a.alloc(u16, tp4_total);
            for (inputs[r], 0..) |*v, i| {
                // Non-associative values (`256 + 1 + (-256) + k`) prove strict rank-order determinism!
                v.* = switch (r) {
                    0 => jaccl.f32ToBf16(256.0),
                    1 => jaccl.f32ToBf16(1.0),
                    2 => jaccl.f32ToBf16(-256.0),
                    else => jaccl.f32ToBf16(@floatFromInt((i % 31) + 1)),
                };
            }
        }
        defer for (0..4) |r| {
            if (!in_place) a.free(outputs[r]);
            a.free(inputs[r]);
        };

        const Worker4 = struct {
            mesh: *SimMesh,
            rank: usize,
            in_buf: []const u16,
            out_buf: []u16,
            shard_elems: usize,
            chunk_b: usize,
            err: ?anyerror = null,

            fn run(self: *@This()) void {
                const pool = WidePool.create(std.heap.c_allocator, 2) catch |e| {
                    self.err = e;
                    return;
                };
                defer pool.destroy(std.heap.c_allocator);
                var peers: [4]WidePeer = undefined;
                for (0..4) |p| {
                    if (p != self.rank) peers[p] = self.mesh.endpoints[self.rank * 4 + p].asWidePeer();
                }
                var sc_ctx: SimMesh.RankHostCtx = .{ .mesh = self.mesh, .rank = self.rank, .scatter = true };
                const sc_host: WideHost = .{
                    .ctx = @ptrCast(&sc_ctx),
                    .rank = self.rank,
                    .peers = &peers,
                    .send_buf_fn = SimMesh.RankHostCtx.sendBuf,
                    .post_send_peer_fn = SimMesh.RankHostCtx.postSendPeer,
                };
                var ag_ctx: SimMesh.RankHostCtx = .{ .mesh = self.mesh, .rank = self.rank, .scatter = false };
                const ag_host: WideHost = .{
                    .ctx = @ptrCast(&ag_ctx),
                    .rank = self.rank,
                    .peers = &peers,
                    .send_buf_fn = SimMesh.RankHostCtx.sendBuf,
                    .post_send_peer_fn = SimMesh.RankHostCtx.postSendPeer,
                };
                jaccl.wideAllSumMeshWith(
                    .bf16,
                    sc_host,
                    ag_host,
                    @ptrCast(self.in_buf.ptr),
                    @ptrCast(self.out_buf.ptr),
                    self.shard_elems,
                    self.chunk_b,
                    2,
                    &.{},
                    pool,
                ) catch |e| {
                    self.err = e;
                };
            }
        };

        var workers: [4]Worker4 = undefined;
        var threads: [3]std.Thread = undefined;
        for (0..4) |r| {
            workers[r] = .{
                .mesh = &mesh,
                .rank = r,
                .in_buf = inputs[r],
                .out_buf = outputs[r],
                .shard_elems = tp4_shard,
                .chunk_b = tp4_chunk,
            };
        }
        for (1..4) |r| threads[r - 1] = try std.Thread.spawn(.{}, Worker4.run, .{&workers[r]});
        workers[0].run();
        for (threads) |th| th.join();
        for (workers) |w| try t.expect(w.err == null);
        try mesh.assertRestingInvariants();

        // In rank order: bf16(256 + 1) = 256 -> + (-256) = 0 -> + ((i%31)+1) = (i%31)+1!
        for (0..tp4_total) |i| {
            const want = jaccl.f32ToBf16(@floatFromInt((i % 31) + 1));
            for (0..4) |r| try t.expectEqual(want, outputs[r][i]);
        }
    }
}

/// One rank's collectives in order: the reference wide `allSum` (TP2 direct, TP>2 fused mesh), then
/// `wideSumScatterWith` into its shard, then `wideAllGatherWith` of that shard back to the full tensor.
fn SumScatterAgRank(comptime dt: jaccl.DType, comptime T: type) type {
    return struct {
        mesh: *SimMesh,
        rank: usize,
        size: usize,
        input: []const T,
        sum_ref: []T,
        shard: []T,
        gathered: []T,
        chunk_b: usize,
        err: ?anyerror = null,

        fn host(self: *@This(), peers: []WidePeer, ctx: *SimMesh.RankHostCtx) WideHost {
            _ = self;
            return .{
                .ctx = @ptrCast(ctx),
                .rank = ctx.rank,
                .peers = peers,
                .send_buf_fn = SimMesh.RankHostCtx.sendBuf,
                .post_send_peer_fn = SimMesh.RankHostCtx.postSendPeer,
            };
        }

        fn run(self: *@This()) void {
            self.go() catch |e| {
                self.err = e;
            };
        }

        fn go(self: *@This()) !void {
            const pool = try WidePool.create(std.heap.c_allocator, 2);
            defer pool.destroy(std.heap.c_allocator);
            var peers: [4]WidePeer = undefined;
            for (0..self.size) |p| {
                if (p != self.rank) peers[p] = self.mesh.endpoints[self.rank * self.size + p].asWidePeer();
            }
            const ps = peers[0..self.size];
            const elem_b = dt.elemBytes();
            const shard_n = self.input.len / self.size;
            const in_p: [*]const u8 = @ptrCast(self.input.ptr);
            var sc_ctx: SimMesh.RankHostCtx = .{ .mesh = self.mesh, .rank = self.rank, .scatter = true };
            var ag_ctx: SimMesh.RankHostCtx = .{ .mesh = self.mesh, .rank = self.rank, .scatter = false };
            if (self.size == 2) {
                try jaccl.wideAllReduceDirectWith(dt, self.host(ps, &ag_ctx), in_p, @ptrCast(self.sum_ref.ptr), self.input.len, self.chunk_b, 2, pool);
            } else {
                try jaccl.wideAllSumMeshWith(dt, self.host(ps, &sc_ctx), self.host(ps, &ag_ctx), in_p, @ptrCast(self.sum_ref.ptr), shard_n, self.chunk_b, 2, &.{}, pool);
            }
            try jaccl.wideSumScatterWith(dt, self.host(ps, &sc_ctx), in_p, @ptrCast(self.shard.ptr), shard_n, shard_n, self.chunk_b, 2, &.{}, pool);
            try jaccl.wideAllGatherWith(self.host(ps, &ag_ctx), @ptrCast(self.shard.ptr), @ptrCast(self.gathered.ptr), shard_n * elem_b, shard_n * elem_b, self.chunk_b, 2, pool);
        }
    };
}

fn sumScatterAgCase(comptime dt: jaccl.DType, comptime T: type, size: usize, shard_n: usize, chunk_b: usize) !void {
    const t = std.testing;
    const a = t.allocator;
    var mesh = try SimMesh.init(a, size, chunk_b);
    defer mesh.deinit();
    const Rank = SumScatterAgRank(dt, T);
    const total = shard_n * size;
    var ranks: [4]Rank = undefined;
    var bufs: [4][4][]T = undefined;
    for (0..size) |r| {
        for (&bufs[r]) |*b| b.* = try a.alloc(T, total);
        for (bufs[r][0], 0..) |*v, i| v.* = switch (dt) {
            // Non-associative per rank (`256 + 1 - 256 + k`) so any reordering shows in the bits.
            .bf16 => jaccl.f32ToBf16(switch (r) {
                0 => 256.0,
                1 => 1.0,
                2 => -256.0,
                else => @as(f32, @floatFromInt((i % 31) + 1)),
            }),
            .f32 => @as(f32, @floatFromInt(i % 97)) * (if (r % 2 == 0) @as(f32, 1e7) else @as(f32, -0.3)) + @as(f32, @floatFromInt(r)),
            .u32 => @as(u32, 0xFFFF_FF00) +% @as(u32, @intCast((i * 7 + r * 13) % 1021)),
            else => unreachable,
        };
        ranks[r] = .{
            .mesh = &mesh,
            .rank = r,
            .size = size,
            .input = bufs[r][0],
            .sum_ref = bufs[r][1],
            .shard = bufs[r][2][0..shard_n],
            .gathered = bufs[r][3],
            .chunk_b = chunk_b,
        };
    }
    defer for (0..size) |r| for (bufs[r]) |b| a.free(b);
    var threads: [3]std.Thread = undefined;
    for (1..size) |r| threads[r - 1] = try std.Thread.spawn(.{}, Rank.run, .{&ranks[r]});
    ranks[0].run();
    for (threads[0 .. size - 1]) |th| th.join();
    for (ranks[0..size]) |rk| if (rk.err) |e| return e;
    try mesh.assertRestingInvariants();

    for (ranks[0..size]) |rk| {
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(rk.sum_ref[rk.rank * shard_n ..][0..shard_n]), std.mem.sliceAsBytes(rk.shard));
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(rk.sum_ref), std.mem.sliceAsBytes(rk.gathered));
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(ranks[0].sum_ref), std.mem.sliceAsBytes(rk.sum_ref));
    }
}

pub fn runWideSumScatterAllGatherParity() !void {
    const chunk = 64 * 1024;
    // Shards with a partial final chunk, one exactly one chunk, and a tiny one below a chunk.
    for ([_]usize{ 2, 4 }) |size| {
        try sumScatterAgCase(.bf16, u16, size, 70 * 1024 + 3, chunk);
        try sumScatterAgCase(.bf16, u16, size, chunk / 2, chunk);
        try sumScatterAgCase(.f32, f32, size, 20 * 1024 + 5, chunk);
        try sumScatterAgCase(.u32, u32, size, 17, chunk);
    }
}

pub fn runWideAllGatherVarAsymmetric() !void {
    // Test TP4 with wildly asymmetric per-rank sizes:
    // rank 0: 0 bytes (empty rank!)
    // rank 1: 37 bytes (sub-64B odd tail)
    // rank 2: 2.35 MiB (multi-MB rank spanning 3 wide chunks)
    // rank 3: 512 KiB + 11 bytes (multi-chunk asymmetric rank)
    // Plus an all-zero-byte case!
    const cases = [_][4]usize{
        .{ 0, 37, 2 * 1024 * 1024 + 350_003, 512 * 1024 + 11 },
        .{ 0, 0, 0, 0 },
        .{ 1024 * 1024 + 1, 0, 0, 1024 * 1024 },
    };
    for (cases) |lens| {
        var offsets: [4]usize = undefined;
        var total: usize = 0;
        for (0..4) |r| {
            offsets[r] = total;
            total += lens[r];
        }
        try varGatherCase(lens, offsets, total);
    }
}

fn varGatherCase(lens: [4]usize, offsets: [4]usize, total: usize) !void {
    const t = std.testing;
    const a = t.allocator;
    const chunk_b = 1024 * 1024;
    {
        for ([_]usize{ 2, 1 }) |depth| {
            var mesh = try SimMesh.init(a, 4, chunk_b);
            defer mesh.deinit();

            var locals: [4][]u8 = undefined;
            var outs: [4][]u8 = undefined;
            for (0..4) |r| {
                locals[r] = try a.alloc(u8, lens[r]);
                for (locals[r], 0..) |*b, i| b.* = @truncate((i * 31 + r * 97 + 13) & 0xff);
                outs[r] = try a.alloc(u8, total);
                @memset(outs[r], 0xee);
            }
            defer for (0..4) |r| {
                a.free(locals[r]);
                a.free(outs[r]);
            };

            const GatherWorker = struct {
                mesh: *SimMesh,
                rank: usize,
                local: []const u8,
                out_data: []u8,
                offsets: *const [4]usize,
                lens: *const [4]usize,
                chunk_b: usize,
                depth: usize,
                err: ?anyerror = null,

                fn run(self: *@This()) void {
                    const pool = WidePool.create(std.heap.c_allocator, 2) catch |e| {
                        self.err = e;
                        return;
                    };
                    defer pool.destroy(std.heap.c_allocator);
                    var peers: [4]WidePeer = undefined;
                    for (0..4) |p| {
                        if (p != self.rank) peers[p] = self.mesh.endpoints[self.rank * 4 + p].asWidePeer();
                    }
                    var hctx: SimMesh.RankHostCtx = .{ .mesh = self.mesh, .rank = self.rank, .scatter = false };
                    const host: WideHost = .{
                        .ctx = @ptrCast(&hctx),
                        .rank = self.rank,
                        .peers = &peers,
                        .send_buf_fn = SimMesh.RankHostCtx.sendBuf,
                        .post_send_peer_fn = SimMesh.RankHostCtx.postSendPeer,
                    };
                    jaccl.wideAllGatherVarWith(
                        host,
                        self.local,
                        self.out_data,
                        self.offsets,
                        self.lens,
                        self.chunk_b,
                        self.depth,
                        pool,
                    ) catch |e| {
                        self.err = e;
                    };
                }
            };

            var workers: [4]GatherWorker = undefined;
            var threads: [3]std.Thread = undefined;
            for (0..4) |r| {
                workers[r] = .{
                    .mesh = &mesh,
                    .rank = r,
                    .local = locals[r],
                    .out_data = outs[r],
                    .offsets = &offsets,
                    .lens = &lens,
                    .chunk_b = chunk_b,
                    .depth = depth,
                };
            }
            for (1..4) |r| threads[r - 1] = try std.Thread.spawn(.{}, GatherWorker.run, .{&workers[r]});
            workers[0].run();
            for (threads) |th| th.join();
            for (workers) |w| try t.expect(w.err == null);
            try mesh.assertRestingInvariants();

            for (0..4) |r| {
                for (0..4) |src_r| {
                    const got_slice = outs[r][offsets[src_r]..][0..lens[src_r]];
                    try t.expectEqualSlices(u8, locals[src_r], got_slice);
                }
            }
        }
    }
}

pub fn runWideTeardownAndSizingInvariants() !void {
    const t = std.testing;
    const a = t.allocator;

    // 1. Default wide chunk & pipeline depth stay strictly below Apple TB5 4 MiB posted-recv cap and 7 WR cap.
    try t.expectEqual(@as(usize, 1920 * 1024), jaccl.WIDE_DEFAULT_CHUNK_BYTES);
    try t.expect(jaccl.WIDE_MAX_CHUNK_BYTES + 2 * READY_BYTES < jaccl.TB5_MAX_POSTED_RECV_BYTES);
    const d1 = jaccl.widePipelineDepth(jaccl.WIDE_DEFAULT_CHUNK_BYTES);
    try t.expectEqual(@as(usize, 2), d1);
    try t.expect(d1 * jaccl.WIDE_DEFAULT_CHUNK_BYTES + 2 * READY_BYTES < jaccl.TB5_MAX_POSTED_RECV_BYTES);
    // 2 MiB, WIDE_MAX_CHUNK_BYTES, and 4 MiB chunks drop depth to 1 so posted RX never exceeds 4 MiB.
    try t.expectEqual(@as(usize, 1), jaccl.widePipelineDepth(2 * 1024 * 1024));
    try t.expectEqual(@as(usize, 1), jaccl.widePipelineDepth(jaccl.WIDE_MAX_CHUNK_BYTES));
    try t.expectEqual(@as(usize, 1), jaccl.widePipelineDepth(4 * 1024 * 1024));

    // Malformed peer completions (out-of-range slot or truncated byte_len) fail with JacclWcError,
    // and oversized chunk_bytes fails with JacclRecvTooLarge before posting any WR.
    {
        const FaultPeer = struct {
            bad_arr: ArrivedRecv,
            arrived_once: bool = false,
            buf: [64]u8 = @splat(0),
            fn postRecv(_: *anyopaque, _: usize, _: usize) anyerror!void {}
            fn announceReady(_: *anyopaque) anyerror!void {}
            fn awaitReady(_: *anyopaque, _: ?*[jaccl.PIPELINE]usize) anyerror!void {}
            fn pollEvents(_: *anyopaque, _: ?*[jaccl.PIPELINE]usize) anyerror!usize {
                return 0;
            }
            fn popArrived(ctx: *anyopaque) ?ArrivedRecv {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                if (self.arrived_once) return null;
                self.arrived_once = true;
                return self.bad_arr;
            }
            fn recvData(ctx: *anyopaque, _: u8) [*]const u8 {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                return &self.buf;
            }
            fn readyReceived(_: *anyopaque) usize {
                return 0;
            }
            fn consumeReady(_: *anyopaque) void {}
            fn arrivedLen(_: *anyopaque) usize {
                return 0;
            }
            fn pendingSends(_: *anyopaque) usize {
                return 0;
            }
            fn resetStall(_: *anyopaque) void {}
        };
        const FaultHost = struct {
            send_buf: [64]u8 = @splat(0),
            fn sendBuf(ctx: *anyopaque, _: usize, _: usize) [*]u8 {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                return &self.send_buf;
            }
            fn postSend(_: *anyopaque, _: usize, _: usize, _: usize) anyerror!void {}
        };
        var fhost: FaultHost = .{};
        for ([_]ArrivedRecv{
            .{ .slot = jaccl.WIDE_PIPELINE, .byte_len = 64 },
            .{ .slot = 0, .byte_len = 32 },
        }) |bad| {
            var fp: FaultPeer = .{ .bad_arr = bad };
            var peers = [_]WidePeer{
                undefined,
                .{
                    .ctx = &fp,
                    .recv_data_fn = FaultPeer.recvData,
                    .ready_received_fn = FaultPeer.readyReceived,
                    .consume_ready_fn = FaultPeer.consumeReady,
                    .arrived_len_fn = FaultPeer.arrivedLen,
                    .pending_sends_fn = FaultPeer.pendingSends,
                    .post_recv_bytes_fn = FaultPeer.postRecv,
                    .announce_ready_fn = FaultPeer.announceReady,
                    .await_ready_fn = FaultPeer.awaitReady,
                    .poll_events_fn = FaultPeer.pollEvents,
                    .pop_arrived_fn = FaultPeer.popArrived,
                    .reset_stall_fn = FaultPeer.resetStall,
                },
            };
            const host: WideHost = .{
                .ctx = &fhost,
                .rank = 0,
                .peers = &peers,
                .send_buf_fn = FaultHost.sendBuf,
                .post_send_peer_fn = FaultHost.postSend,
            };
            var src: [16]u32 = @splat(1);
            var dst: [16]u32 = @splat(0);
            try expectError(error.JacclWcError, jaccl.wideAllReduceDirectWith(.u32, host, std.mem.sliceAsBytes(&src).ptr, std.mem.sliceAsBytes(&dst).ptr, src.len, 64, 1, null));
            try expectError(error.JacclRecvTooLarge, jaccl.wideAllReduceDirectWith(.u32, host, std.mem.sliceAsBytes(&src).ptr, std.mem.sliceAsBytes(&dst).ptr, src.len, jaccl.TB5_MAX_POSTED_RECV_BYTES, 1, null));
        }
    }

    // Wire length alignment invariants.
    try t.expectEqual(@as(usize, 0), jaccl.wideChunkWireBytes(1, 100, 1024));
    try t.expectEqual(@as(usize, 64), jaccl.wideChunkWireBytes(0, 1, 1024));
    try t.expectEqual(@as(usize, 64), jaccl.wideChunkWireBytes(0, 64, 1024));
    try t.expectEqual(@as(usize, 128), jaccl.wideChunkWireBytes(0, 65, 1024));
    try t.expectEqual(@as(usize, 1024 * 1024), jaccl.wideChunkWireBytes(0, 20 * 1024 * 1024, 1024 * 1024));

    // 2. Clean wide buffer & MR teardown invariant (0 release_failures, 0 pinned_bytes, 0 allocator leaks,
    // including partial OOM rollback during lazy `ensureWideBuffers`).
    const pinned_before = jaccl.shared().pinned_bytes.load(.monotonic);
    const refused_before = jaccl.shared().release_failures.load(.monotonic);

    // Construct a synthetic 4-rank MeshGroup with 0-device Connections (pd == null, so SharedBuffer.init allocates
    // page-aligned backing without hitting librdma.dylib) and exercise lazy init + full teardown + OOM rollback.
    var fail_state: jaccl.FailureState = .{};
    for ([_]usize{ 2, 4 }) |sz| {
        const conns = try a.alloc([]jaccl.Connection, 1);
        conns[0] = try a.alloc(jaccl.Connection, sz);
        @memset(conns[0], .{});
        const send_bufs = try a.alloc([]SharedBuffer, 1);
        send_bufs[0] = try a.alloc(SharedBuffer, 0);
        const sc_bufs = try a.alloc([]SharedBuffer, 1);
        sc_bufs[0] = try a.alloc(SharedBuffer, 0);
        const stg = try a.alloc([]u8, 1);
        stg[0] = try a.alloc(u8, 0);

        var grp: jaccl.MeshGroup = .{
            .allocator = a,
            .rank = 0,
            .size = sz,
            .n_wires = 1,
            .ordered_rs = true,
            .side_channel = .{ .allocator = a, .rank = 0, .size = sz, .sockets = &.{}, .timeout_ms = 0 },
            .failure = &fail_state,
            .owns_failure = false,
            .conns = conns,
            .send_buffers = send_bufs,
            .scatter_send_buffers = sc_bufs,
            .staging_mem = stg,
            .wide_chunk_bytes = 64 * 1024,
        };
        try t.expect(!grp.wide_ready);
        try grp.ensureWideBuffers();
        try t.expect(grp.wide_ready);
        if (sz == 2) {
            try t.expect(grp.wide_pool == null);
        } else {
            try t.expect(grp.wide_pool != null);
        }
        // Second ensureWideBuffers is an idempotent no-op.
        try grp.ensureWideBuffers();
        // Exercise WidePool thread spawn so destroy() proves clean worker thread join.
        var dst: [256 * 1024]u8 = undefined;
        var src: [256 * 1024]u8 = @splat(0x42);
        WidePool.parallelCopy(grp.wide_pool, &dst, &src);
        try t.expectEqual(@as(u8, 0x42), dst[dst.len - 1]);
        if (sz == 4) fail_state.cancel();
        grp.deinit();
        fail_state.reset();
    }

    // OOM rollback test: every failing allocation index leaves 0 leaked memory or threads.
    for (0..8) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        const conns = try a.alloc([]jaccl.Connection, 1);
        defer a.free(conns);
        conns[0] = try a.alloc(jaccl.Connection, 4);
        defer a.free(conns[0]);
        @memset(conns[0], .{});
        var grp: jaccl.MeshGroup = .{
            .allocator = fa.allocator(),
            .rank = 0,
            .size = 4,
            .n_wires = 1,
            .ordered_rs = true,
            .side_channel = .{ .allocator = a, .rank = 0, .size = 4, .sockets = &.{}, .timeout_ms = 0 },
            .failure = &fail_state,
            .owns_failure = false,
            .conns = conns,
            .send_buffers = &.{},
            .scatter_send_buffers = &.{},
            .staging_mem = &.{},
            .wide_chunk_bytes = 64 * 1024,
        };
        if (grp.ensureWideBuffers()) |_| {
            grp.releaseWideBuffers();
        } else |err| {
            try t.expectEqual(error.OutOfMemory, err);
            try t.expect(!grp.wide_ready);
            try t.expect(grp.wide_send_buffers == null);
            try t.expect(grp.wide_scatter_send_buffers == null);
            try t.expect(grp.wide_staging == null);
            try t.expect(grp.wide_pool == null);
        }
    }

    try t.expectEqual(pinned_before, jaccl.shared().pinned_bytes.load(.monotonic));
    try t.expectEqual(refused_before, jaccl.shared().release_failures.load(.monotonic));

    // 3. Two-rank allGatherBytesWith readiness vote: 1-rank oversize rejection, output OOM, and
    //    lazy wide-buffer setup failure all wake the healthy peer immediately without entering
    //    allGatherVar or hitting a timeout, with symmetric voted_abort=true on every rank.
    {
        const Barrier = struct {
            mu: std.Io.Mutex = .init,
            cond: std.Io.Condition = .init,
            phase: usize = 0,
            arrived: usize = 0,
            // Ring of per-phase slots prevents a fast rank entering phase+1 from overwriting
            // phase's bytes before the slower rank copies them out.
            buf: [4][2][8]u8 = @splat(@splat(@splat(0))),
            var_calls: std.atomic.Value(usize) = .init(0),

            fn allGatherFixed(self: *@This(), rank: usize, in_ptr: [*]const u8, out_ptr: [*]u8, elem_bytes: usize) void {
                const io = std.Io.Threaded.global_single_threaded.io();
                self.mu.lockUncancelable(io);
                defer self.mu.unlock(io);
                const my_phase = self.phase;
                const slot = my_phase & 3;
                @memcpy(self.buf[slot][rank][0..elem_bytes], in_ptr[0..elem_bytes]);
                self.arrived += 1;
                if (self.arrived == 2) {
                    self.arrived = 0;
                    self.phase += 1;
                    self.cond.broadcast(io);
                } else {
                    while (self.phase == my_phase) self.cond.waitUncancelable(io, &self.mu);
                }
                @memcpy(out_ptr[0..elem_bytes], self.buf[slot][0][0..elem_bytes]);
                @memcpy(out_ptr[elem_bytes .. 2 * elem_bytes], self.buf[slot][1][0..elem_bytes]);
            }
        };
        const PeerCh = struct {
            bar: *Barrier,
            rank: usize,
            prepare_err: ?anyerror = null,
            prepare_calls: usize = 0,
            pub fn allGatherFixed(self: *@This(), in_ptr: [*]const u8, out_ptr: [*]u8, elem_bytes: usize) !void {
                self.bar.allGatherFixed(self.rank, in_ptr, out_ptr, elem_bytes);
            }
            pub fn prepareAllGatherVar(self: *@This(), _: usize) !void {
                self.prepare_calls += 1;
                if (self.prepare_err) |e| return e;
            }
            pub fn allGatherVar(self: *@This(), _: []const u8, _: []u8, _: []const usize, _: []const usize) !void {
                _ = self.bar.var_calls.fetchAdd(1, .monotonic);
            }
        };
        const Runner = struct {
            fn run(ch: *PeerCh, alloc: std.mem.Allocator, payload: []const u8, max_b: usize, out_err: *?anyerror, out_voted: *bool) void {
                if (jaccl.JacclGroup.allGatherBytesWith(PeerCh, ch, 2, alloc, payload, max_b, out_voted)) |g| {
                    var gm = g;
                    gm.deinit(alloc);
                } else |e| {
                    out_err.* = e;
                }
            }
        };

        // Case A: rank 0 passes 2 bytes under a 1-byte limit; rank 1 passes 1 byte.
        {
            var bar: Barrier = .{};
            var ch0: PeerCh = .{ .bar = &bar, .rank = 0 };
            var ch1: PeerCh = .{ .bar = &bar, .rank = 1 };
            var err0: ?anyerror = null;
            var err1: ?anyerror = null;
            var va0 = false;
            var va1 = false;
            const t1 = try std.Thread.spawn(.{}, Runner.run, .{ &ch1, a, "x", 1, &err1, &va1 });
            Runner.run(&ch0, a, "xy", 1, &err0, &va0);
            t1.join();
            try t.expectEqual(@as(?anyerror, error.JacclSendTooLarge), err0);
            try t.expectEqual(@as(?anyerror, error.JacclGatherAborted), err1);
            try t.expect(va0 and va1);
            try t.expectEqual(@as(usize, 0), bar.var_calls.load(.monotonic));
        }

        // Case B: rank 0 hits OOM allocating the joined payload; rank 1 has a healthy allocator.
        {
            var bar: Barrier = .{};
            var ch0: PeerCh = .{ .bar = &bar, .rank = 0 };
            var ch1: PeerCh = .{ .bar = &bar, .rank = 1 };
            var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
            var err0: ?anyerror = null;
            var err1: ?anyerror = null;
            var va0 = false;
            var va1 = false;
            const t1 = try std.Thread.spawn(.{}, Runner.run, .{ &ch1, a, "peer-ok", 64, &err1, &va1 });
            Runner.run(&ch0, fa.allocator(), "oom-me", 64, &err0, &va0);
            t1.join();
            try t.expectEqual(@as(?anyerror, error.OutOfMemory), err0);
            try t.expectEqual(@as(?anyerror, error.JacclGatherAborted), err1);
            try t.expect(va0 and va1);
            try t.expectEqual(@as(usize, 0), bar.var_calls.load(.monotonic));
        }

        // Case C: rank 0 fails lazy wide-buffer preparation before the readiness vote.
        {
            var bar: Barrier = .{};
            var ch0: PeerCh = .{ .bar = &bar, .rank = 0, .prepare_err = error.OutOfMemory };
            var ch1: PeerCh = .{ .bar = &bar, .rank = 1 };
            var err0: ?anyerror = null;
            var err1: ?anyerror = null;
            var va0 = false;
            var va1 = false;
            const t1 = try std.Thread.spawn(.{}, Runner.run, .{ &ch1, a, "peer-ok", 64, &err1, &va1 });
            Runner.run(&ch0, a, "prep-fail", 64, &err0, &va0);
            t1.join();
            try t.expectEqual(@as(?anyerror, error.OutOfMemory), err0);
            try t.expectEqual(@as(?anyerror, error.JacclGatherAborted), err1);
            try t.expect(va0 and va1);
            try t.expectEqual(@as(usize, 1), ch0.prepare_calls);
            try t.expectEqual(@as(usize, 1), ch1.prepare_calls);
            try t.expectEqual(@as(usize, 0), bar.var_calls.load(.monotonic));
        }
    }
}

pub fn runWideAdversarialEdgeCases() !void {
    const t = std.testing;
    const a = t.allocator;

    // 1. widePipelineDepth must account for 64-byte wire alignment and zero chunk_bytes so
    //    depth * alignForward(chunk_bytes, 64) + 2 * READY_BYTES stays strictly below 4 MiB.
    try t.expectEqual(@as(usize, 1), jaccl.widePipelineDepth(0));
    const unaligned_half = (jaccl.TB5_MAX_POSTED_RECV_BYTES - 2 * READY_BYTES) / 2 - 8;
    try t.expect(unaligned_half * 2 + 2 * READY_BYTES < jaccl.TB5_MAX_POSTED_RECV_BYTES);
    try t.expect(std.mem.alignForward(usize, unaligned_half, 64) * 2 + 2 * READY_BYTES >= jaccl.TB5_MAX_POSTED_RECV_BYTES);
    try t.expectEqual(@as(usize, 1), jaccl.widePipelineDepth(unaligned_half));

    // 2. All wide collectives reject unaligned chunk_bytes whose 64B-aligned wire length hits >= 4 MiB,
    //    maxInt(usize) without overflow, and chunk_bytes == 0 without division by zero.
    {
        var mesh = try SimMesh.init(a, 2, 64);
        defer mesh.deinit();
        var peers0: [2]WidePeer = undefined;
        peers0[1] = mesh.endpoints[0 * 2 + 1].asWidePeer();
        var ctx0: SimMesh.RankHostCtx = .{ .mesh = &mesh, .rank = 0, .scatter = false };
        const h0: WideHost = .{
            .ctx = @ptrCast(&ctx0),
            .rank = 0,
            .peers = &peers0,
            .send_buf_fn = SimMesh.RankHostCtx.sendBuf,
            .post_send_peer_fn = SimMesh.RankHostCtx.postSendPeer,
        };

        var src: [16]u32 = @splat(1);
        var dst: [16]u32 = @splat(0);
        var staging: [64]u8 = @splat(0);
        const unaligned_over = jaccl.TB5_MAX_POSTED_RECV_BYTES - 2 * READY_BYTES - 16;
        try t.expect(unaligned_over + 2 * READY_BYTES < jaccl.TB5_MAX_POSTED_RECV_BYTES);
        try t.expect(std.mem.alignForward(usize, unaligned_over, 64) + 2 * READY_BYTES >= jaccl.TB5_MAX_POSTED_RECV_BYTES);

        for ([_]usize{ 0, unaligned_over, std.math.maxInt(usize) }) |bad_chunk| {
            try expectError(error.JacclRecvTooLarge, jaccl.wideAllReduceDirectWith(.u32, h0, std.mem.sliceAsBytes(&src).ptr, std.mem.sliceAsBytes(&dst).ptr, src.len, bad_chunk, 1, null));
            try expectError(error.JacclRecvTooLarge, jaccl.wideSumScatterWith(.u32, h0, std.mem.sliceAsBytes(&src).ptr, std.mem.sliceAsBytes(&dst).ptr, 4, 4, bad_chunk, 1, &staging, null));
            try expectError(error.JacclRecvTooLarge, jaccl.wideAllSumMeshWith(.u32, h0, h0, std.mem.sliceAsBytes(&src).ptr, std.mem.sliceAsBytes(&dst).ptr, 4, bad_chunk, 1, &staging, null));
            try expectError(error.JacclRecvTooLarge, jaccl.wideAllGatherWith(h0, std.mem.sliceAsBytes(&src).ptr, std.mem.sliceAsBytes(&dst).ptr, 16, 16, bad_chunk, 1, null));
            const offs = [_]usize{ 0, 8 };
            const lens = [_]usize{ 8, 8 };
            try expectError(error.JacclRecvTooLarge, jaccl.wideAllGatherVarWith(h0, std.mem.sliceAsBytes(&src)[0..8], std.mem.sliceAsBytes(&dst)[0..16], &offs, &lens, bad_chunk, 1, null));
        }
    }

    // 3. In-place aliasing in WidePool.parallelCopy (both inline and multi-threaded) and wideAllGatherVarWith.
    {
        const pool = try WidePool.create(a, 4);
        defer pool.destroy(a);
        const big = try a.alloc(u8, jaccl.WIDE_POOL_MIN_BYTES + 123);
        defer a.free(big);
        for (big, 0..) |*b, i| b.* = @truncate(i *% 37 +% 11);
        WidePool.parallelCopy(null, big[0..64], big[0..64]);
        WidePool.parallelCopy(pool, big, big);
        for (big, 0..) |b, i| try t.expectEqual(@as(u8, @truncate(i *% 37 +% 11)), b);

        // Rapid back-to-back dispatches + odd SIMD tail bytes + zero/tiny counts.
        const small_a = try a.alloc(u16, 17);
        defer a.free(small_a);
        const small_b = try a.alloc(u16, 17);
        defer a.free(small_b);
        const small_out = try a.alloc(u16, 17);
        defer a.free(small_out);
        for (0..17) |i| {
            small_a[i] = jaccl.f32ToBf16(@floatFromInt(i + 1));
            small_b[i] = jaccl.f32ToBf16(@floatFromInt(2 * i + 3));
        }
        WidePool.parallelReduceAdd2(pool, .bf16, &.{}, &.{}, &.{});
        WidePool.parallelReduceAdd2(pool, .bf16, std.mem.sliceAsBytes(small_a), std.mem.sliceAsBytes(small_b), std.mem.sliceAsBytes(small_out));
        for (0..17) |i| {
            const want = jaccl.f32ToBf16(jaccl.bf16ToF32(small_a[i]) + jaccl.bf16ToF32(small_b[i]));
            try t.expectEqual(want, small_out[i]);
        }

        // In-place wideAllGatherVarWith: each rank's `local` aliases its own slice of `out_data`.
        const chunk_b: usize = 128;
        var mesh = try SimMesh.init(a, 2, chunk_b);
        defer mesh.deinit();
        const lens = [_]usize{ 195, 73 };
        const offs = [_]usize{ 0, 195 };
        const total = lens[0] + lens[1];
        const out0 = try a.alloc(u8, total);
        defer a.free(out0);
        const out1 = try a.alloc(u8, total);
        defer a.free(out1);
        @memset(out0, 0);
        @memset(out1, 0);
        for (0..lens[0]) |i| out0[offs[0] + i] = @truncate(0xA0 +% i);
        for (0..lens[1]) |i| out1[offs[1] + i] = @truncate(0x30 +% i);

        const Runner = struct {
            mesh: *SimMesh,
            rank: usize,
            out: []u8,
            offs: []const usize,
            lens: []const usize,
            chunk_b: usize,
            err: ?anyerror = null,
            fn run(self: *@This()) void {
                var peers: [2]WidePeer = undefined;
                for (0..2) |p| if (p != self.rank) {
                    peers[p] = self.mesh.endpoints[self.rank * 2 + p].asWidePeer();
                };
                var hctx: SimMesh.RankHostCtx = .{ .mesh = self.mesh, .rank = self.rank, .scatter = false };
                const host: WideHost = .{
                    .ctx = @ptrCast(&hctx),
                    .rank = self.rank,
                    .peers = &peers,
                    .send_buf_fn = SimMesh.RankHostCtx.sendBuf,
                    .post_send_peer_fn = SimMesh.RankHostCtx.postSendPeer,
                };
                const local = self.out[self.offs[self.rank]..][0..self.lens[self.rank]];
                jaccl.wideAllGatherVarWith(host, local, self.out, self.offs, self.lens, self.chunk_b, 2, null) catch |e| {
                    self.err = e;
                };
            }
        };
        var r0: Runner = .{ .mesh = &mesh, .rank = 0, .out = out0, .offs = &offs, .lens = &lens, .chunk_b = chunk_b };
        var r1: Runner = .{ .mesh = &mesh, .rank = 1, .out = out1, .offs = &offs, .lens = &lens, .chunk_b = chunk_b };
        const t1 = try std.Thread.spawn(.{}, Runner.run, .{&r1});
        r0.run();
        t1.join();
        if (r0.err) |e| return e;
        if (r1.err) |e| return e;
        try mesh.assertRestingInvariants();
        try t.expectEqualSlices(u8, out0, out1);
        for (0..lens[0]) |i| try t.expectEqual(@as(u8, @truncate(0xA0 +% i)), out0[offs[0] + i]);
        for (0..lens[1]) |i| try t.expectEqual(@as(u8, @truncate(0x30 +% i)), out0[offs[1] + i]);
    }
}

/// Host-tier loopback test for zero-thread-spawn 2-rank multi-wire allReduce (both single-chunk
/// `twoRankMultiWireSingleChunkWith` and sliding-window `wideAllReduceTwoRankMultiWireWith`) across
/// 2 and 3 parallel TB5 links, odd counts, in-place aliasing, and back-to-back send-slot rotation.
pub fn runTwoRankMultiWireZeroSpawn() !void {
    const t = std.testing;
    const a = t.allocator;

    const MultiWireSim = struct {
        const Sim = @This();
        wires: []SimMesh,
        n_wires: usize,
        allocator: std.mem.Allocator,

        fn init(alloc: std.mem.Allocator, n_wires: usize, buf_bytes: usize) !Sim {
            const ws = try alloc.alloc(SimMesh, n_wires);
            var made: usize = 0;
            errdefer {
                for (ws[0..made]) |*m| m.deinit();
                alloc.free(ws);
            }
            for (0..n_wires) |w| {
                ws[w] = try SimMesh.init(alloc, 2, buf_bytes);
                made += 1;
            }
            return .{ .wires = ws, .n_wires = n_wires, .allocator = alloc };
        }

        fn deinit(self: *Sim) void {
            for (self.wires) |*m| m.deinit();
            self.allocator.free(self.wires);
        }

        fn assertRestingInvariants(self: *Sim) !void {
            for (self.wires) |*m| try m.assertRestingInvariants();
        }

        const HostCtx = struct {
            sim: *Sim,
            rank: usize,

            fn sendBuf(raw: *anyopaque, wire: usize, slot: usize) [*]u8 {
                const self: *@This() = @ptrCast(@alignCast(raw));
                return self.sim.wires[wire].send_bufs[self.rank * jaccl.WIDE_PIPELINE + slot].ptr;
            }

            fn postSendWire(raw: *anyopaque, wire: usize, slot: usize, byte_len: usize) !void {
                const self: *@This() = @ptrCast(@alignCast(raw));
                const peer: usize = 1 - self.rank;
                const ep = &self.sim.wires[wire].endpoints[self.rank * 2 + peer];
                const buf = sendBuf(raw, wire, slot);
                ep.pending_sends += 1;
                try ep.tx.deliverFromPeer(false, buf[0..byte_len]);
                ep.local_tx_done[slot] += 1;
            }
        };

        fn bindHost(self: *Sim, rank: usize, peers: *[jaccl.RING_MAX_CONNS]WidePeer, hctx: *HostCtx) jaccl.MultiWireTwoRankHost {
            const peer: usize = 1 - rank;
            for (0..self.n_wires) |w| {
                peers[w] = self.wires[w].endpoints[rank * 2 + peer].asWidePeer();
            }
            hctx.* = .{ .sim = self, .rank = rank };
            return .{
                .ctx = @ptrCast(hctx),
                .rank = rank,
                .peers = peers[0..self.n_wires],
                .send_buf_fn = HostCtx.sendBuf,
                .post_send_wire_fn = HostCtx.postSendWire,
            };
        }
    };

    // 1. Single-chunk zero-spawn multi-wire (2 and 3 wires, odd count + boundary count, in-place & out-of-place, 3 back-to-back calls).
    for ([_]usize{ 2, 3 }) |n_wires| {
        for ([_]bool{ false, true }) |in_place| {
            var sim = try MultiWireSim.init(a, n_wires, jaccl.MAX_BUFFER_SIZE);
            defer sim.deinit();

            const counts = [_]usize{
                32771, // ~64 KiB + odd tail (right above TWO_RANK_MULTI_WIRE_MIN_BYTES)
                200_003, // ~400 KiB odd
                n_wires * (jaccl.MAX_BUFFER_SIZE / 2), // exact n_wires * MAX_BUFFER_SIZE BF16 ceiling
            };
            const max_n = counts[counts.len - 1];
            var in_bufs: [2][]u16 = undefined;
            var out_bufs: [2][]u16 = undefined;
            for (0..2) |r| {
                in_bufs[r] = try a.alloc(u16, max_n);
                out_bufs[r] = if (in_place) in_bufs[r] else try a.alloc(u16, max_n);
            }
            defer for (0..2) |r| {
                if (!in_place) a.free(out_bufs[r]);
                a.free(in_bufs[r]);
            };

            var send_slots: [2][jaccl.RING_MAX_CONNS]usize = @splat(@splat(0));
            var slot_busy: [2][jaccl.RING_MAX_CONNS][jaccl.PIPELINE]bool = @splat(@splat(@splat(false)));

            for (counts, 0..) |n, iter| {
                for (0..2) |r| {
                    for (0..n) |i| {
                        in_bufs[r][i] = jaccl.f32ToBf16(@as(f32, @floatFromInt(((i + iter * 7) % 31) + r * 5)) * 0.25);
                    }
                }
                const ref = try a.alloc(u16, n);
                defer a.free(ref);
                jaccl.reduceAddTwoSlice(.bf16, std.mem.sliceAsBytes(in_bufs[0][0..n]), std.mem.sliceAsBytes(in_bufs[1][0..n]), std.mem.sliceAsBytes(ref));

                const Runner = struct {
                    sim: *MultiWireSim,
                    rank: usize,
                    slots: *[jaccl.RING_MAX_CONNS]usize,
                    busy: *[jaccl.RING_MAX_CONNS][jaccl.PIPELINE]bool,
                    in_b: []const u16,
                    out_b: []u16,
                    err: ?anyerror = null,
                    fn run(self: *@This()) void {
                        var peers: [jaccl.RING_MAX_CONNS]WidePeer = undefined;
                        var hctx: MultiWireSim.HostCtx = undefined;
                        const host = self.sim.bindHost(self.rank, &peers, &hctx);
                        jaccl.twoRankMultiWireSingleChunkWith(
                            .bf16,
                            host,
                            self.slots,
                            self.busy,
                            std.mem.sliceAsBytes(self.in_b).ptr,
                            std.mem.sliceAsBytes(self.out_b).ptr,
                            self.in_b.len,
                        ) catch |e| {
                            self.err = e;
                        };
                    }
                };
                var r0: Runner = .{ .sim = &sim, .rank = 0, .slots = &send_slots[0], .busy = &slot_busy[0], .in_b = in_bufs[0][0..n], .out_b = out_bufs[0][0..n] };
                var r1: Runner = .{ .sim = &sim, .rank = 1, .slots = &send_slots[1], .busy = &slot_busy[1], .in_b = in_bufs[1][0..n], .out_b = out_bufs[1][0..n] };
                const t1 = try std.Thread.spawn(.{}, Runner.run, .{&r1});
                r0.run();
                t1.join();
                if (r0.err) |e| return e;
                if (r1.err) |e| return e;
                try t.expectEqualSlices(u16, ref, out_bufs[0][0..n]);
                try t.expectEqualSlices(u16, ref, out_bufs[1][0..n]);
            }
            // Drain rotated send slots and verify TB5 invariants on every wire.
            for (0..2) |r| {
                const peer: usize = 1 - r;
                for (0..n_wires) |w| {
                    var done: [jaccl.PIPELINE]usize = @splat(0);
                    _ = try sim.wires[w].endpoints[r * 2 + peer].asWidePeer().pollEvents(&done);
                }
            }
            try sim.assertRestingInvariants();
        }
    }

    // 2. Sliding-window wide zero-spawn multi-wire (2 and 3 wires, depth 2 & 1, in-place & out-of-place).
    const chunk_b: usize = 128 * 1024;
    const wide_n: usize = 512 * 1024 + 37; // ~1.05 MiB BF16 -> multiple chunks per wire + odd tail
    for ([_]usize{ 2, 3 }) |n_wires| {
        for ([_]usize{ 2, 1 }) |depth| {
            for ([_]bool{ false, true }) |in_place| {
                var sim = try MultiWireSim.init(a, n_wires, chunk_b);
                defer sim.deinit();

                var in_bufs: [2][]u16 = undefined;
                var out_bufs: [2][]u16 = undefined;
                for (0..2) |r| {
                    in_bufs[r] = try a.alloc(u16, wide_n);
                    out_bufs[r] = if (in_place) in_bufs[r] else try a.alloc(u16, wide_n);
                    for (in_bufs[r], 0..) |*v, i| {
                        v.* = jaccl.f32ToBf16(@as(f32, @floatFromInt((i % 37) + r * 4)) * 0.5);
                    }
                }
                defer for (0..2) |r| {
                    if (!in_place) a.free(out_bufs[r]);
                    a.free(in_bufs[r]);
                };

                const ref = try a.alloc(u16, wide_n);
                defer a.free(ref);
                jaccl.reduceAddTwoSlice(.bf16, std.mem.sliceAsBytes(in_bufs[0]), std.mem.sliceAsBytes(in_bufs[1]), std.mem.sliceAsBytes(ref));

                const WideRunner = struct {
                    sim: *MultiWireSim,
                    rank: usize,
                    in_b: []const u16,
                    out_b: []u16,
                    chunk_b: usize,
                    depth: usize,
                    err: ?anyerror = null,
                    fn run(self: *@This()) void {
                        var peers: [jaccl.RING_MAX_CONNS]WidePeer = undefined;
                        var hctx: MultiWireSim.HostCtx = undefined;
                        const host = self.sim.bindHost(self.rank, &peers, &hctx);
                        jaccl.wideAllReduceTwoRankMultiWireWith(
                            .bf16,
                            host,
                            std.mem.sliceAsBytes(self.in_b).ptr,
                            std.mem.sliceAsBytes(self.out_b).ptr,
                            self.in_b.len,
                            self.chunk_b,
                            self.depth,
                        ) catch |e| {
                            self.err = e;
                        };
                    }
                };
                var r0: WideRunner = .{ .sim = &sim, .rank = 0, .in_b = in_bufs[0], .out_b = out_bufs[0], .chunk_b = chunk_b, .depth = depth };
                var r1: WideRunner = .{ .sim = &sim, .rank = 1, .in_b = in_bufs[1], .out_b = out_bufs[1], .chunk_b = chunk_b, .depth = depth };
                const t1 = try std.Thread.spawn(.{}, WideRunner.run, .{&r1});
                r0.run();
                t1.join();
                if (r0.err) |e| return e;
                if (r1.err) |e| return e;
                try sim.assertRestingInvariants();
                try t.expectEqualSlices(u16, ref, out_bufs[0]);
                try t.expectEqualSlices(u16, ref, out_bufs[1]);
            }
        }
    }
}
