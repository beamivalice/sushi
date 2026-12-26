//! Full-mesh JACCL RDMA collective group (`MeshGroup`).
const std = @import("std");
const log = @import("../../log.zig");
const rpc = @import("../rpc.zig");
const common = @import("common.zig");
const reduce = @import("reduce.zig");
const wide_pool = @import("wide_pool.zig");
const side_channel = @import("side_channel.zig");
const transport = @import("transport.zig");
const wide = @import("wide.zig");
const mesh_fixed = @import("mesh_fixed.zig");

const c = common.c;
const MAX_PEERS = common.MAX_PEERS;
const RING_MAX_CONNS = common.RING_MAX_CONNS;
const PIPELINE = common.PIPELINE;
const RECV_POOL = common.RECV_POOL;
const MAX_BUFFER_SIZE = common.MAX_BUFFER_SIZE;
const WIDE_MIN_BYTES = common.WIDE_MIN_BYTES;
const WIDE_PIPELINE = common.WIDE_PIPELINE;
const WIDE_DEFAULT_CHUNK_BYTES = common.WIDE_DEFAULT_CHUNK_BYTES;
const WIDE_POOL_SHARD_MIN_BYTES = common.WIDE_POOL_SHARD_MIN_BYTES;
const MESH_RS_MIN_BYTES = common.MESH_RS_MIN_BYTES;
const MESH_MULTI_WIRE_MIN_BYTES = common.MESH_MULTI_WIRE_MIN_BYTES;
const TWO_RANK_MULTI_WIRE_MIN_BYTES = common.TWO_RANK_MULTI_WIRE_MIN_BYTES;
const resolvedCollectiveTimeoutNs = common.resolvedCollectiveTimeoutNs;
const widePipelineDepth = common.widePipelineDepth;
const DType = common.DType;
const windowChunkPlan = common.windowChunkPlan;
const twoRankWireBytes = common.twoRankWireBytes;
const FailureState = common.FailureState;

const reduceCopySlice = reduce.reduceCopySlice;
const reduceAddSlice = reduce.reduceAddSlice;
const reduceAddTwoSlice = reduce.reduceAddTwoSlice;

const WidePool = wide_pool.WidePool;
const resolvedWideThreads = wide_pool.resolvedWideThreads;

const DeviceMatrix = side_channel.DeviceMatrix;
const TcpSideChannel = side_channel.TcpSideChannel;
const FormOptions = side_channel.FormOptions;
const Formation = side_channel.Formation;

const SharedBuffer = transport.SharedBuffer;
const Connection = transport.Connection;
const WrId = transport.WrId;

const WidePeer = wide.WidePeer;
const WideHost = wide.WideHost;
const MultiWireTwoRankHost = wide.MultiWireTwoRankHost;
const twoRankMultiWireSingleChunkWith = wide.twoRankMultiWireSingleChunkWith;
const wideAllReduceTwoRankMultiWireWith = wide.wideAllReduceTwoRankMultiWireWith;
const wideAllReduceDirectWith = wide.wideAllReduceDirectWith;
const wideAllSumMeshWith = wide.wideAllSumMeshWith;
const wideAllGatherWith = wide.wideAllGatherWith;
const wideAllGatherVarWith = wide.wideAllGatherVarWith;

const fitsFourExchange = mesh_fixed.fitsFourExchange;
const MeshPeer = mesh_fixed.MeshPeer;
const FourExchangeHost = mesh_fixed.FourExchangeHost;
const FixedPeer = mesh_fixed.FixedPeer;
const prepareMeshReceives = mesh_fixed.prepareMeshReceives;
const exchangeFour = mesh_fixed.exchangeFour;
const fixed_sum_bucket_bytes = mesh_fixed.fixed_sum_bucket_bytes;
const fixed_sum_bucket_recv_depth = mesh_fixed.fixed_sum_bucket_recv_depth;
const fixed_chunked_bucket_idx = mesh_fixed.fixed_chunked_bucket_idx;
const fixed_chunked_max_frames = mesh_fixed.fixed_chunked_max_frames;
const fixedBucketIndex = mesh_fixed.fixedBucketIndex;
const fixedChunkPlan = mesh_fixed.fixedChunkPlan;
const allFixedQueuesReady = mesh_fixed.allFixedQueuesReady;
const primeFixedReceivesDepth = mesh_fixed.primeFixedReceivesDepth;
const FixedSendTracker = mesh_fixed.FixedSendTracker;
const drainFixedSlotWith = mesh_fixed.drainFixedSlotWith;
const ReadySignal = mesh_fixed.ReadySignal;
const sumFixed = mesh_fixed.sumFixed;
const sumFixedChunked = mesh_fixed.sumFixedChunked;
const gatherFixed = mesh_fixed.gatherFixed;

pub const MeshGroup = struct {
    allocator: std.mem.Allocator,
    rank: usize,
    size: usize,
    n_wires: usize,
    ordered_rs: bool,
    side_channel: TcpSideChannel,
    failure: *FailureState,
    owns_failure: bool = true,
    /// `[wire][peer]` (peer == rank has ctx == null).
    conns: [][]Connection,
    /// Two or four ranks: dedicated queues per peer for zero-credit fixed-bucket BF16 sums (`sumFixed`).
    fixed_sum_buckets: [fixed_sum_bucket_bytes.len]?[]Connection = @splat(null),
    fixed_send_tracker: FixedSendTracker = .{},
    /// `[wire][PIPELINE]` each `MAX_BUFFER_SIZE`, registered to all peer PDs on `wire`.
    send_buffers: [][]SharedBuffer,
    /// `[wire][PIPELINE * size]` (empty when size == 2), `[b * size + peer]` registered to `conns[wire][peer].pd`.
    scatter_send_buffers: [][]SharedBuffer,
    /// `[wire]` each `PIPELINE * MAX_BUFFER_SIZE`.
    staging_mem: [][]u8,
    /// Per-wire 2-slot send rotation for `allReduceTwoRankSingleChunk` so local SEND completion overlaps with next op.
    two_rank_send_slot: [RING_MAX_CONNS]usize = @splat(0),
    two_rank_slot_busy: [RING_MAX_CONNS][PIPELINE]bool = @splat(@splat(false)),
    /// Wide RDMA path (`>= WIDE_MIN_BYTES`): lazily initialized on first wide collective so decode-only
    /// groups pay 0 bytes and 0 extra threads.
    wide_rdma_enabled: bool = true,
    wide_chunk_bytes: usize = WIDE_DEFAULT_CHUNK_BYTES,
    wide_depth: usize = WIDE_PIPELINE,
    wide_ready: bool = false,
    wide_send_buffers: ?[][]SharedBuffer = null,
    wide_scatter_send_buffers: ?[][]SharedBuffer = null,
    wide_staging: ?[][]u8 = null,
    wide_pool: ?*WidePool = null,

    pub fn init(allocator: std.mem.Allocator, rank: usize, matrix: *const DeviceMatrix, coord_addr: []const u8, ordered_rs: bool, opts: FormOptions) !MeshGroup {
        if (!matrix.isValidMesh()) return error.JacclInvalidMesh;
        const size = matrix.size;
        const n_wires = matrix.meshWires();

        const formation = try Formation.begin(allocator, opts);
        errdefer formation.abandon(allocator);
        const failure_state = formation.failure;
        var sc = try formation.sideChannel(allocator, rank, size, coord_addr);
        errdefer sc.deinit();

        const conns = try allocator.alloc([]Connection, n_wires);
        var conns_made: usize = 0;
        errdefer {
            for (conns[0..conns_made]) |wire| {
                for (wire) |*cn| cn.deinit();
                allocator.free(wire);
            }
            allocator.free(conns);
        }

        const send_buffers = try allocator.alloc([]SharedBuffer, n_wires);
        var bufs_made: usize = 0;
        errdefer {
            for (send_buffers[0..bufs_made]) |wire| {
                for (wire) |*b| b.deinit();
                allocator.free(wire);
            }
            allocator.free(send_buffers);
        }

        const scatter_send_buffers = try allocator.alloc([]SharedBuffer, n_wires);
        var sbufs_made: usize = 0;
        errdefer {
            for (scatter_send_buffers[0..sbufs_made]) |wire| {
                for (wire) |*b| b.deinit();
                allocator.free(wire);
            }
            allocator.free(scatter_send_buffers);
        }

        const staging_mem = try allocator.alloc([]u8, n_wires);
        var stage_made: usize = 0;
        errdefer {
            for (staging_mem[0..stage_made]) |sm| allocator.free(sm);
            allocator.free(staging_mem);
        }

        for (0..n_wires) |w| {
            const wire = try allocator.alloc(Connection, size);
            @memset(wire, .{});
            conns[w] = wire;
            conns_made += 1;
            for (0..size) |p| {
                if (p == rank) continue;
                wire[p] = try Connection.openReady(matrix.at(rank, p)[w]);
                wire[p].peer_rank = @intCast(p);
                wire[p].wire_idx = @intCast(w);
            }

            send_buffers[w] = blk: {
                const mbufs = try allocator.alloc(SharedBuffer, PIPELINE);
                var mb_made: usize = 0;
                errdefer {
                    for (mbufs[0..mb_made]) |*b| b.deinit();
                    allocator.free(mbufs);
                }
                for (mbufs) |*buf| {
                    buf.* = try SharedBuffer.init(MAX_BUFFER_SIZE);
                    mb_made += 1;
                    for (wire) |*cn| if (cn.pd) |pd| try buf.registerPd(pd);
                }
                break :blk mbufs;
            };
            bufs_made += 1;

            if (size > 2) {
                const n_sc_bufs = PIPELINE * size;
                const sbufs = try allocator.alloc(SharedBuffer, n_sc_bufs);
                var sb_made: usize = 0;
                errdefer {
                    for (sbufs[0..sb_made]) |*b| b.deinit();
                    allocator.free(sbufs);
                }
                for (0..PIPELINE) |b| {
                    for (0..size) |p| {
                        const idx = b * size + p;
                        sbufs[idx] = try SharedBuffer.init(MAX_BUFFER_SIZE);
                        sb_made += 1;
                        if (p != rank) {
                            try sbufs[idx].registerPd(wire[p].pd.?);
                        }
                    }
                }
                scatter_send_buffers[w] = sbufs;
            } else {
                scatter_send_buffers[w] = try allocator.alloc(SharedBuffer, 0);
            }
            sbufs_made += 1;

            staging_mem[w] = try allocator.alloc(u8, PIPELINE * MAX_BUFFER_SIZE);
            stage_made += 1;
        }

        // Exchange destinations across all ranks via coordinator.
        const dest_count = n_wires * size;
        const local_dests = try allocator.alloc(c.ibv_shim_dest, dest_count);
        defer allocator.free(local_dests);
        for (0..n_wires) |w| {
            for (0..size) |p| {
                local_dests[w * size + p] = try conns[w][p].queryDest();
            }
        }
        const all_dests = try allocator.alloc(c.ibv_shim_dest, size * dest_count);
        defer allocator.free(all_dests);
        try sc.allGather(std.mem.sliceAsBytes(local_dests), std.mem.sliceAsBytes(all_dests));

        for (0..n_wires) |w| {
            for (0..size) |p| {
                if (p == rank) continue;
                const peer_dest = &all_dests[p * dest_count + w * size + rank];
                try conns[w][p].qpRtrRts(peer_dest);
                try conns[w][p].postReadyRecv();
            }
        }

        try sc.barrier();

        const timeout_ns = resolvedCollectiveTimeoutNs();
        const wide_chunk = WIDE_DEFAULT_CHUNK_BYTES;
        const wide_depth = widePipelineDepth(wide_chunk);

        var self = MeshGroup{
            .allocator = allocator,
            .rank = rank,
            .size = size,
            .n_wires = n_wires,
            .ordered_rs = ordered_rs,
            .side_channel = sc,
            .failure = failure_state,
            .owns_failure = formation.owns_failure,
            .conns = conns,
            .send_buffers = send_buffers,
            .scatter_send_buffers = scatter_send_buffers,
            .staging_mem = staging_mem,
            .wide_rdma_enabled = true,
            .wide_chunk_bytes = wide_chunk,
            .wide_depth = wide_depth,
        };
        for (self.conns) |wire| {
            for (wire) |*cn| {
                cn.failure = failure_state;
                cn.timeout_ns = timeout_ns;
            }
        }
        errdefer self.closeAllFixedBuckets();
        if (size == 2 or size == 4) try self.openFixedSum();
        if (!opts.commit_later) try self.side_channel.endFormation();
        self.side_channel.io_timeout_ms = @max(@divTrunc(timeout_ns, std.time.ns_per_ms), 1);
        return self;
    }

    fn closeFixedPeers(self: *MeshGroup, peers: []Connection) void {
        for (peers) |*conn| conn.releaseQueue();
        self.allocator.free(peers);
    }

    fn closeAllFixedBuckets(self: *MeshGroup) void {
        for (&self.fixed_sum_buckets) |*slot| {
            if (slot.*) |peers| {
                self.closeFixedPeers(peers);
                slot.* = null;
            }
        }
    }

    fn makeFixedPeers(self: *MeshGroup, wire_bytes: usize, recv_depth: usize, local: []c.ibv_shim_dest) ![]Connection {
        std.debug.assert(recv_depth >= 2 and recv_depth <= RECV_POOL);
        const peers = try self.allocator.alloc(Connection, self.size);
        @memset(peers, .{});
        errdefer self.closeFixedPeers(peers);
        for (peers, self.conns[0], 0..) |*conn, *base, peer| {
            if (peer == self.rank) continue;
            // Each extra QP borrows the original PD. Its tentative setup must not mark the live mesh failed.
            conn.* = .{ .ctx = base.ctx, .pd = base.pd, .peer_rank = @intCast(peer), .wire_idx = 0 };
            try conn.allocCqQp();
            for (0..recv_depth) |slot| {
                conn.recv_pool[slot] = try SharedBuffer.init(wire_bytes);
                conn.recv_pool_len += 1;
                try conn.recv_pool[slot].registerPd(conn.pd.?);
            }
            try conn.qpInit();
            local[peer] = try conn.queryDest();
        }
        return peers;
    }

    fn connectFixedPeers(self: *MeshGroup, peers: []Connection, wire_bytes: usize, recv_depth: usize, all: []const c.ibv_shim_dest) !void {
        for (peers, 0..) |*conn, peer| {
            if (peer == self.rank) continue;
            try conn.qpRtrRts(&all[peer * self.size + self.rank]);
            try primeFixedReceivesDepth(FixedPeer.from(Connection, conn), wire_bytes, recv_depth);
        }
    }

    /// Opens dedicated per-bucket queues per peer for `sumFixed` / `sumFixedChunked` (TP2 and TP4).
    /// Any rank's failure on a bucket leaves that bucket closed without affecting earlier buckets or the credit mesh.
    fn openFixedSum(self: *MeshGroup) !void {
        const side_ch = rpc.Channel.from(TcpSideChannel, &self.side_channel);
        const timeout_ns = self.conns[0][if (self.rank == 0) 1 else 0].timeout_ns;
        var ready_count: usize = 0;
        var min_ready_bytes: usize = 0;
        var max_ready_bytes: usize = 0;
        for (fixed_sum_bucket_bytes, fixed_sum_bucket_recv_depth, 0..) |wire_bytes, recv_depth, b_idx| {
            var local_buf = std.mem.zeroes([MAX_PEERS]c.ibv_shim_dest);
            const local = local_buf[0..self.size];
            var local_error: ?anyerror = null;
            const peers: ?[]Connection = self.makeFixedPeers(wire_bytes, recv_depth, local) catch |err| blk: {
                local_error = err;
                break :blk null;
            };
            defer if (self.fixed_sum_buckets[b_idx] == null) {
                if (peers) |p| self.closeFixedPeers(p);
            };
            if (try allFixedQueuesReady(side_ch, local_error, self.size)) {
                var all_buf: [MAX_PEERS * MAX_PEERS]c.ibv_shim_dest = undefined;
                const all = all_buf[0 .. self.size * self.size];
                try self.side_channel.allGather(std.mem.sliceAsBytes(local), std.mem.sliceAsBytes(all));
                self.connectFixedPeers(peers.?, wire_bytes, recv_depth, all) catch |err| {
                    local_error = err;
                };
                if (try allFixedQueuesReady(side_ch, local_error, self.size)) {
                    for (peers.?) |*conn| {
                        conn.failure = self.failure;
                        conn.timeout_ns = timeout_ns;
                    }
                    self.fixed_sum_buckets[b_idx] = peers;
                    ready_count += 1;
                    if (min_ready_bytes == 0) min_ready_bytes = wire_bytes;
                    max_ready_bytes = wire_bytes;
                }
            }
        }
        if (ready_count > 0) {
            log.info("[jaccl] rank {d}: TP{d} fixed BF16 sum ready, buckets={d}/{d} ({d}..{d} B) receive_depth={d}/{d} send_slots={d}\n", .{
                self.rank,
                self.size,
                ready_count,
                fixed_sum_bucket_bytes.len,
                min_ready_bytes,
                max_ready_bytes,
                fixed_sum_bucket_recv_depth[0],
                fixed_sum_bucket_recv_depth[fixed_sum_bucket_recv_depth.len - 1],
                PIPELINE,
            });
        } else {
            log.warn("[jaccl] rank {d}: TP{d} fixed BF16 sum unavailable, using mesh readiness credits\n", .{ self.rank, self.size });
        }
    }

    pub fn releaseWideBuffers(self: *MeshGroup) void {
        if (self.wide_pool) |p| {
            p.destroy(self.allocator);
            self.wide_pool = null;
        }
        if (self.wide_staging) |ws| {
            for (ws) |sm| self.allocator.free(sm);
            self.allocator.free(ws);
            self.wide_staging = null;
        }
        if (self.wide_scatter_send_buffers) |wsb| {
            for (wsb) |wire| {
                for (wire) |*b| b.deinit();
                self.allocator.free(wire);
            }
            self.allocator.free(wsb);
            self.wide_scatter_send_buffers = null;
        }
        if (self.wide_send_buffers) |wb| {
            for (wb) |wire| {
                for (wire) |*b| b.deinit();
                self.allocator.free(wire);
            }
            self.allocator.free(wb);
            self.wide_send_buffers = null;
        }
        for (self.conns) |wire| {
            for (wire) |*cn| cn.releaseWideRecvPool();
        }
        self.wide_ready = false;
    }

    pub fn ensureWideBuffers(self: *MeshGroup) !void {
        if (self.wide_ready) return;
        const buf_bytes = self.wide_chunk_bytes;
        errdefer self.releaseWideBuffers();

        for (self.conns) |wire| {
            for (wire, 0..) |*cn, p| {
                if (p == self.rank) continue;
                try cn.ensureWideRecvPool(buf_bytes);
            }
        }

        self.wide_send_buffers = blk: {
            const w_send = try self.allocator.alloc([]SharedBuffer, self.n_wires);
            var ws_made: usize = 0;
            errdefer {
                for (w_send[0..ws_made]) |wire| {
                    for (wire) |*b| b.deinit();
                    self.allocator.free(wire);
                }
                self.allocator.free(w_send);
            }
            for (0..self.n_wires) |w| {
                const mbufs = try self.allocator.alloc(SharedBuffer, WIDE_PIPELINE);
                var mb_made: usize = 0;
                errdefer {
                    for (mbufs[0..mb_made]) |*b| b.deinit();
                    self.allocator.free(mbufs);
                }
                for (mbufs) |*buf| {
                    buf.* = try SharedBuffer.init(buf_bytes);
                    mb_made += 1;
                    for (self.conns[w]) |*cn| if (cn.pd) |pd| try buf.registerPd(pd);
                }
                w_send[w] = mbufs;
                ws_made += 1;
            }
            break :blk w_send;
        };

        self.wide_scatter_send_buffers = blk: {
            const w_scatter = try self.allocator.alloc([]SharedBuffer, self.n_wires);
            var wsc_made: usize = 0;
            errdefer {
                for (w_scatter[0..wsc_made]) |wire| {
                    for (wire) |*b| b.deinit();
                    self.allocator.free(wire);
                }
                self.allocator.free(w_scatter);
            }
            for (0..self.n_wires) |w| {
                if (self.size > 2) {
                    const n_sc = WIDE_PIPELINE * self.size;
                    const sbufs = try self.allocator.alloc(SharedBuffer, n_sc);
                    var sb_made: usize = 0;
                    errdefer {
                        for (sbufs[0..sb_made]) |*b| b.deinit();
                        self.allocator.free(sbufs);
                    }
                    for (0..WIDE_PIPELINE) |b| {
                        for (0..self.size) |p| {
                            const idx = b * self.size + p;
                            if (p == self.rank) {
                                sbufs[idx] = try SharedBuffer.init(64);
                                sb_made += 1;
                            } else {
                                sbufs[idx] = try SharedBuffer.init(buf_bytes);
                                sb_made += 1;
                                if (self.conns[w][p].pd) |pd| try sbufs[idx].registerPd(pd);
                            }
                        }
                    }
                    w_scatter[w] = sbufs;
                } else {
                    w_scatter[w] = try self.allocator.alloc(SharedBuffer, 0);
                }
                wsc_made += 1;
            }
            break :blk w_scatter;
        };

        self.wide_staging = blk: {
            const w_stage = try self.allocator.alloc([]u8, self.n_wires);
            var st_made: usize = 0;
            errdefer {
                for (w_stage[0..st_made]) |sm| self.allocator.free(sm);
                self.allocator.free(w_stage);
            }
            for (0..self.n_wires) |w| {
                w_stage[w] = if (self.size > 2 and self.size != 4)
                    try self.allocator.alloc(u8, buf_bytes)
                else
                    try self.allocator.alloc(u8, 0);
                st_made += 1;
            }
            break :blk w_stage;
        };

        if (self.size > 2 and self.n_wires == 1) {
            self.wide_pool = try WidePool.create(self.allocator, resolvedWideThreads());
        }
        self.wide_ready = true;
    }

    pub fn deinit(self: *MeshGroup) void {
        const skip_drain = self.failure.isFailed() or self.failure.isCancelled();
        if (!skip_drain) {
            self.drainAllFixedSends() catch {};
        }
        self.closeAllFixedBuckets();
        if (!skip_drain) {
            for (0..self.n_wires) |w| self.drainWireSends(w) catch {};
        }
        // Destroy QPs and CQs before deregistering send/scatter/wide MRs so cancelling mid-collective never
        // leaves active WRs referencing those MRs (which makes `ibv_dereg_mr` fail and leaks pinned pages).
        for (self.conns) |wire| {
            for (wire) |*cn| cn.releaseQueue();
        }
        self.releaseWideBuffers();
        for (self.staging_mem) |sm| self.allocator.free(sm);
        self.allocator.free(self.staging_mem);
        for (self.scatter_send_buffers) |wire| {
            for (wire) |*b| b.deinit();
            self.allocator.free(wire);
        }
        self.allocator.free(self.scatter_send_buffers);
        for (self.send_buffers) |wire| {
            for (wire) |*b| b.deinit();
            self.allocator.free(wire);
        }
        self.allocator.free(self.send_buffers);
        for (self.conns) |wire| {
            for (wire) |*cn| cn.deinit();
            self.allocator.free(wire);
        }
        self.allocator.free(self.conns);
        if (self.owns_failure) self.allocator.destroy(self.failure);
        self.side_channel.deinit();
        self.* = undefined;
    }

    pub fn sendBuf(self: *MeshGroup, w: usize, buff: usize) *SharedBuffer {
        return &self.send_buffers[w][buff];
    }

    fn scatterSendBuf(self: *MeshGroup, w: usize, buff: usize, peer: usize) *SharedBuffer {
        return &self.scatter_send_buffers[w][buff * self.size + peer];
    }

    pub fn postSendAllBytes(self: *MeshGroup, w: usize, buff: usize, byte_len: usize) !void {
        const b = self.sendBuf(w, buff);
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            try self.conns[w][p].postSendBytes(b, byte_len, WrId.send(buff, p).toU64());
        }
    }

    fn scatterPostSendAllBytes(self: *MeshGroup, w: usize, buff: usize, byte_len: usize) !void {
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            try self.conns[w][p].postSendBytes(self.scatterSendBuf(w, buff, p), byte_len, WrId.send(buff, p).toU64());
        }
    }

    fn pollAll(self: *MeshGroup, w: usize, send_buf_done: ?*[PIPELINE]usize) !void {
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            _ = try self.conns[w][p].pollEvents(send_buf_done);
        }
    }

    fn anyPendingSends(self: *MeshGroup, w: usize) bool {
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            if (self.conns[w][p].pending_sends > 0) return true;
        }
        return false;
    }

    fn drainBaseWireSends(self: *MeshGroup, w: usize) !void {
        if (!self.anyPendingSends(w)) return;
        for (0..self.size) |p| {
            if (p == self.rank) continue;
            self.conns[w][p].resetStall();
        }
        while (self.anyPendingSends(w)) {
            var done: [PIPELINE]usize = @splat(0);
            for (0..self.size) |p| {
                if (p == self.rank) continue;
                if (self.conns[w][p].pending_sends == 0) continue;
                _ = try self.conns[w][p].pollEvents(&done);
            }
            for (0..PIPELINE) |i| {
                if (done[i] > 0) self.two_rank_slot_busy[w][i] = false;
            }
        }
    }

    fn drainFixedSlot(self: *MeshGroup, slot: usize) !void {
        if (self.fixed_send_tracker.pending[slot] == 0) return;
        const b_idx = self.fixed_send_tracker.bucket[slot] orelse {
            self.fixed_send_tracker.pending[slot] = 0;
            return;
        };
        var fixed_peers: [MAX_PEERS]FixedPeer = undefined;
        var buckets: [fixed_sum_bucket_bytes.len]?[]const FixedPeer = @splat(null);
        if (b_idx < self.fixed_sum_buckets.len) {
            if (self.fixed_sum_buckets[b_idx]) |peers| {
                for (peers, 0..) |*cn, i| fixed_peers[i] = FixedPeer.from(Connection, cn);
                buckets[b_idx] = fixed_peers[0..peers.len];
            }
        }
        return drainFixedSlotWith(&self.fixed_send_tracker, &buckets, self.rank, slot);
    }

    fn drainAllFixedSends(self: *MeshGroup) !void {
        for (0..PIPELINE) |s| {
            if (self.fixed_send_tracker.pending[s] != 0) try self.drainFixedSlot(s);
        }
    }

    pub fn drainWireSends(self: *MeshGroup, w: usize) !void {
        try self.drainBaseWireSends(w);
        if (w == 0) try self.drainAllFixedSends();
    }

    /// Pure routing check for 2-rank zero-credit multi-frame `sumFixedChunked` on bucket 1 (`60..480 KiB`).
    /// Single-wire 2-rank meshes (`n_wires == 1`) route `60..480 KiB` (`rows = 7..48` BF16 5120) here;
    /// multi-wire 2-rank meshes (`n_wires > 1`) prefer multi-wire striping at `>= TWO_RANK_MULTI_WIRE_MIN_BYTES`.
    pub fn shouldUseFixedChunked(size: usize, n_wires: usize, dt: DType, total_bytes: usize) bool {
        if (size != 2) return false;
        if (n_wires > 1 and total_bytes >= TWO_RANK_MULTI_WIRE_MIN_BYTES) return false;
        return fixedChunkPlan(dt, total_bytes, fixed_sum_bucket_bytes[fixed_chunked_bucket_idx], fixed_chunked_max_frames) != null;
    }

    pub fn allSum(self: *MeshGroup, comptime dt: DType, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        return self.allSumWithSignal(dt, in_ptr, out_ptr, count, null);
    }

    /// Performs an element-wise sum across ranks, firing `ready` (when non-null) as soon as `out_ptr` is
    /// written (ahead of RX WR re-posting on fixed paths) and always before normal return.
    pub fn allSumWithSignal(self: *MeshGroup, comptime dt: DType, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize, ready: ?*ReadySignal) !void {
        if (count == 0) {
            if (ready) |r| r.fire();
            return;
        }
        const elem_b = dt.elemBytes();
        const total_bytes = count * elem_b;
        if (dt == .bf16 and (self.size == 2 or self.size == 4)) {
            if (fixedBucketIndex(total_bytes)) |b_idx| {
                if (self.fixed_sum_buckets[b_idx]) |peers| {
                    try self.drainBaseWireSends(0);
                    const slot = self.fixed_send_tracker.slot;
                    try self.drainFixedSlot(slot);
                    self.fixed_send_tracker.slot = (slot + 1) % PIPELINE;
                    var fixed_peers: [4]FixedPeer = undefined;
                    for (peers, 0..) |*cn, i| fixed_peers[i] = FixedPeer.from(Connection, cn);
                    return sumFixed(
                        fixed_peers[0..self.size],
                        self.rank,
                        fixed_sum_bucket_bytes[b_idx],
                        self.sendBuf(0, slot),
                        slot,
                        b_idx,
                        &self.fixed_send_tracker,
                        ready,
                        in_ptr[0..total_bytes],
                        out_ptr,
                    );
                }
            }
        }
        if (self.wide_rdma_enabled and total_bytes >= WIDE_MIN_BYTES) {
            try self.ensureWideBuffers();
        }
        if (self.size == 2 and self.n_wires > 1 and total_bytes >= TWO_RANK_MULTI_WIRE_MIN_BYTES) {
            if (total_bytes <= self.n_wires * MAX_BUFFER_SIZE) {
                try self.allSumTwoRankMultiWire(dt, false, in_ptr, out_ptr, count);
                if (ready) |r| r.fire();
                return;
            }
            if (self.wide_rdma_enabled and self.wide_ready) {
                try self.allSumTwoRankMultiWire(dt, true, in_ptr, out_ptr, count);
                if (ready) |r| r.fire();
                return;
            }
        }
        if (shouldUseFixedChunked(self.size, self.n_wires, dt, total_bytes)) {
            const b_idx = fixed_chunked_bucket_idx;
            if (self.fixed_sum_buckets[b_idx]) |peers| {
                try self.drainBaseWireSends(0);
                const slot = self.fixed_send_tracker.slot;
                try self.drainFixedSlot(slot);
                self.fixed_send_tracker.slot = (slot + 1) % PIPELINE;
                var fixed_peers: [2]FixedPeer = undefined;
                for (peers, 0..) |*cn, i| fixed_peers[i] = FixedPeer.from(Connection, cn);
                return sumFixedChunked(
                    dt,
                    &fixed_peers,
                    self.rank,
                    fixed_sum_bucket_bytes[b_idx],
                    fixed_sum_bucket_recv_depth[b_idx],
                    self.sendBuf(0, slot),
                    slot,
                    b_idx,
                    &self.fixed_send_tracker,
                    ready,
                    in_ptr[0..total_bytes],
                    out_ptr,
                );
            }
        }
        if (self.n_wires > 1 and total_bytes >= MESH_MULTI_WIRE_MIN_BYTES) {
            try self.allSumMultiWire(dt, in_ptr, out_ptr, count);
            if (ready) |r| r.fire();
            return;
        }
        try self.allSumWire(dt, 0, in_ptr, out_ptr, count);
        if (ready) |r| r.fire();
    }

    const MeshMultiWireTwoRankCtx = struct {
        grp: *MeshGroup,
        peer: usize,
        use_wide: bool,

        fn sendBuf(raw: *anyopaque, wire: usize, slot: usize) [*]u8 {
            const c0: *MeshMultiWireTwoRankCtx = @ptrCast(@alignCast(raw));
            if (c0.use_wide) return c0.grp.wide_send_buffers.?[wire][slot].data;
            return c0.grp.sendBuf(wire, slot).data;
        }

        fn postSendWire(raw: *anyopaque, wire: usize, slot: usize, byte_len: usize) !void {
            const c0: *MeshMultiWireTwoRankCtx = @ptrCast(@alignCast(raw));
            const buf: *const SharedBuffer = if (c0.use_wide)
                &c0.grp.wide_send_buffers.?[wire][slot]
            else
                c0.grp.sendBuf(wire, slot);
            try c0.grp.conns[wire][c0.peer].postSendBytes(buf, byte_len, WrId.send(slot, c0.peer).toU64());
        }
    };

    fn allSumTwoRankMultiWire(self: *MeshGroup, comptime dt: DType, comptime use_wide: bool, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        if (use_wide) {
            for (0..self.n_wires) |w| try self.drainWireSends(w);
        } else {
            try self.drainAllFixedSends();
        }
        const peer: usize = 1 - self.rank;
        var peers_buf: [RING_MAX_CONNS]WidePeer = undefined;
        for (0..self.n_wires) |w| peers_buf[w] = WidePeer.from(Connection, &self.conns[w][peer], use_wide);
        var hctx: MeshMultiWireTwoRankCtx = .{ .grp = self, .peer = peer, .use_wide = use_wide };
        const host: MultiWireTwoRankHost = .{
            .ctx = @ptrCast(&hctx),
            .rank = self.rank,
            .peers = peers_buf[0..self.n_wires],
            .send_buf_fn = MeshMultiWireTwoRankCtx.sendBuf,
            .post_send_wire_fn = MeshMultiWireTwoRankCtx.postSendWire,
        };
        if (use_wide) {
            return wideAllReduceTwoRankMultiWireWith(dt, host, in_ptr, out_ptr, count, self.wide_chunk_bytes, self.wide_depth);
        }
        return twoRankMultiWireSingleChunkWith(dt, host, &self.two_rank_send_slot, &self.two_rank_slot_busy, in_ptr, out_ptr, count);
    }

    fn allSumMultiWire(self: *MeshGroup, comptime dt: DType, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        const elem_b = dt.elemBytes();
        const per_wire = (count + self.n_wires - 1) / self.n_wires;
        var threads: [RING_MAX_CONNS]std.Thread = undefined;
        var errs: [RING_MAX_CONNS]?anyerror = @splat(null);
        var launched: usize = 0;

        for (1..self.n_wires) |w| {
            const start = w * per_wire;
            if (start >= count) break;
            const c_w = @min(per_wire, count - start);
            const Ctx = struct {
                grp: *MeshGroup,
                wire: usize,
                ip: [*]const u8,
                op: [*]u8,
                cnt: usize,
                err_out: *?anyerror,
                fn run(ctx: @This()) void {
                    ctx.grp.allSumWire(dt, ctx.wire, ctx.ip, ctx.op, ctx.cnt) catch |e| {
                        ctx.err_out.* = e;
                        ctx.grp.failure.failed.store(true, .release);
                    };
                }
            };
            threads[launched] = std.Thread.spawn(.{}, Ctx.run, .{Ctx{
                .grp = self,
                .wire = w,
                .ip = in_ptr + start * elem_b,
                .op = out_ptr + start * elem_b,
                .cnt = c_w,
                .err_out = &errs[launched],
            }}) catch |err| {
                self.failure.failed.store(true, .release);
                for (threads[0..launched]) |thread| thread.join();
                return err;
            };
            launched += 1;
        }
        const c0 = @min(per_wire, count);
        var main_err: ?anyerror = null;
        self.allSumWire(dt, 0, in_ptr, out_ptr, c0) catch |e| {
            main_err = e;
            self.failure.failed.store(true, .release);
        };
        for (0..launched) |i| threads[i].join();
        if (main_err) |e| return e;
        for (errs[0..launched]) |maybe_e| if (maybe_e) |e| return e;
    }

    fn allSumWire(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        const elem_b = dt.elemBytes();
        const n_bytes = count * elem_b;
        if (self.size == 2 and n_bytes <= MAX_BUFFER_SIZE) return self.allReduceTwoRankSingleChunk(dt, w, in_ptr, out_ptr, count);
        if (dt == .bf16 and self.size == 4 and n_bytes <= MESH_RS_MIN_BYTES) {
            var mesh_peers: [4]MeshPeer = undefined;
            for (self.conns[w], 0..) |*cn, i| mesh_peers[i] = MeshPeer.from(Connection, cn);
            return exchangeFour(.bf16_sum, FourExchangeHost.from(MeshGroup, self, &mesh_peers), w, in_ptr[0..n_bytes], out_ptr);
        }
        if (self.wide_rdma_enabled and self.wide_ready and n_bytes >= WIDE_MIN_BYTES) {
            return self.allSumWireWide(dt, w, in_ptr, out_ptr, count);
        }
        const scatter = self.size > 2 and n_bytes > MESH_RS_MIN_BYTES;
        const window = PIPELINE * MAX_BUFFER_SIZE / elem_b;
        var off: usize = 0;
        while (off < count) : (off += window) {
            const len = @min(window, count - off);
            const src = in_ptr + off * elem_b;
            const dst = out_ptr + off * elem_b;
            if (scatter) try self.allReduceScatterGather(dt, w, src, dst, len) else try self.allReduceDirect(dt, w, src, dst, len);
        }
    }

    fn allReduceTwoRankSingleChunk(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        if (count == 0) return;
        if (w == 0) try self.drainAllFixedSends();
        const elem_b = dt.elemBytes();
        const byte_len = count * elem_b;
        const xfer_bytes = twoRankWireBytes(byte_len);
        const peer: usize = 1 - self.rank;
        const conn = &self.conns[w][peer];

        const b = self.two_rank_send_slot[w];
        if (self.two_rank_slot_busy[w][b]) conn.resetStall();
        while (self.two_rank_slot_busy[w][b]) {
            var done: [PIPELINE]usize = @splat(0);
            _ = try conn.pollEvents(&done);
            for (0..PIPELINE) |i| {
                if (done[i] > 0) self.two_rank_slot_busy[w][i] = false;
            }
        }

        try conn.postRecvBytes(0, xfer_bytes);
        try conn.announceReady();
        var completed: [PIPELINE]usize = @splat(0);
        try conn.awaitReady(&completed);
        for (completed, 0..) |n, i| if (n != 0) {
            self.two_rank_slot_busy[w][i] = false;
        };
        const send_buf = self.sendBuf(w, b);
        @memcpy(send_buf.data[0..byte_len], in_ptr[0..byte_len]);
        try conn.postSendBytes(send_buf, xfer_bytes, WrId.send(b, peer).toU64());
        self.two_rank_slot_busy[w][b] = true;
        self.two_rank_send_slot[w] = (b + 1) % PIPELINE;

        var arrived = false;
        while (!arrived) {
            var done: [PIPELINE]usize = @splat(0);
            _ = try conn.pollEvents(&done);
            for (0..PIPELINE) |i| {
                if (done[i] > 0) self.two_rank_slot_busy[w][i] = false;
            }
            if (conn.popArrived()) |arr| {
                arrived = true;
                const recv_slice = conn.recv_pool[arr.slot].data[0..byte_len];
                const send_slice = send_buf.data[0..byte_len];
                const dst_slice = out_ptr[0..byte_len];
                if (self.rank == 0) {
                    reduceAddTwoSlice(dt, send_slice, recv_slice, dst_slice);
                } else {
                    reduceAddTwoSlice(dt, recv_slice, send_slice, dst_slice);
                }
            }
        }
    }

    fn prepareReceives(self: *MeshGroup, w: usize, chunks: usize, bytes: usize) !void {
        std.debug.assert(self.conns[w].len <= MAX_PEERS);
        var mesh_peers: [MAX_PEERS]MeshPeer = undefined;
        for (self.conns[w], 0..) |*cn, i| mesh_peers[i] = MeshPeer.from(Connection, cn);
        try prepareMeshReceives(mesh_peers[0..self.conns[w].len], self.rank, chunks, bytes);
    }

    fn allReduceDirect(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        try self.drainWireSends(w);
        const elem_b = dt.elemBytes();
        const plan = windowChunkPlan(count, elem_b);
        const chunk_bytes = plan.chunk_bytes;
        const n_per_chunk = plan.elems_per_chunk;
        const total_chunks = plan.total_chunks;

        var reduce_chunk: usize = 0;
        var reduce_rank: usize = 0;

        try self.prepareReceives(w, total_chunks, chunk_bytes);

        for (0..total_chunks) |buff| {
            const off = buff * n_per_chunk;
            const elems = @min(n_per_chunk, count - off);
            const byte_len = elems * elem_b;
            const src_slice = in_ptr[off * elem_b ..][0..byte_len];
            @memcpy(self.staging_mem[w][buff * MAX_BUFFER_SIZE ..][0..byte_len], src_slice);
            @memcpy(self.sendBuf(w, buff).data[0..byte_len], src_slice);
            try self.postSendAllBytes(w, buff, chunk_bytes);
        }

        while (reduce_chunk < total_chunks or self.anyPendingSends(w)) {
            try self.pollAll(w, null);

            while (reduce_chunk < total_chunks) {
                const write_elem = reduce_chunk * n_per_chunk;
                const elems = @min(n_per_chunk, count - write_elem);
                const byte_len = elems * elem_b;
                const dst_slice = out_ptr[write_elem * elem_b ..][0..byte_len];

                if (reduce_rank == self.rank) {
                    const src_slice = self.staging_mem[w][reduce_chunk * MAX_BUFFER_SIZE ..][0..byte_len];
                    if (reduce_rank == 0) {
                        reduceCopySlice(dt, src_slice, dst_slice);
                    } else {
                        reduceAddSlice(dt, src_slice, dst_slice);
                    }
                } else {
                    const arr = self.conns[w][reduce_rank].popArrived() orelse break;
                    const src_slice = self.conns[w][reduce_rank].recv_pool[arr.slot].data[0..byte_len];
                    if (reduce_rank == 0) {
                        reduceCopySlice(dt, src_slice, dst_slice);
                    } else {
                        reduceAddSlice(dt, src_slice, dst_slice);
                    }
                }

                reduce_rank += 1;
                if (reduce_rank >= self.size) {
                    reduce_rank = 0;
                    reduce_chunk += 1;
                }
            }
        }
    }

    fn sumScatter(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize, stride_elems: usize) !void {
        if (self.ordered_rs) {
            try self.sumScatterOrdered(dt, w, in_ptr, out_ptr, count, stride_elems);
        } else {
            try self.sumScatterUnordered(dt, w, in_ptr, out_ptr, count, stride_elems);
        }
    }

    fn sumScatterOrdered(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize, stride_elems: usize) !void {
        const elem_b = dt.elemBytes();
        const our_chunk = in_ptr + self.rank * stride_elems * elem_b;
        const plan = windowChunkPlan(count, elem_b);
        const chunk_bytes = plan.chunk_bytes;
        const n_per_chunk = plan.elems_per_chunk;
        const total_chunks = plan.total_chunks;

        var reduce_chunk: usize = 0;
        var reduce_rank: usize = 0;

        try self.prepareReceives(w, total_chunks, chunk_bytes);

        for (0..total_chunks) |buff| {
            const off = buff * n_per_chunk;
            const elems = @min(n_per_chunk, count - off);
            const byte_len = elems * elem_b;
            for (0..self.size) |p| {
                if (p == self.rank) continue;
                const src = in_ptr + (p * stride_elems + off) * elem_b;
                @memcpy(self.scatterSendBuf(w, buff, p).data[0..byte_len], src[0..byte_len]);
            }
            @memcpy(self.staging_mem[w][buff * MAX_BUFFER_SIZE ..][0..byte_len], our_chunk[off * elem_b ..][0..byte_len]);
            try self.scatterPostSendAllBytes(w, buff, chunk_bytes);
        }

        while (reduce_chunk < total_chunks or self.anyPendingSends(w)) {
            try self.pollAll(w, null);

            while (reduce_chunk < total_chunks) {
                const write_elem = reduce_chunk * n_per_chunk;
                const elems = @min(n_per_chunk, count - write_elem);
                const byte_len = elems * elem_b;
                const dst_slice = out_ptr[write_elem * elem_b ..][0..byte_len];

                if (reduce_rank == self.rank) {
                    const src_slice = self.staging_mem[w][reduce_chunk * MAX_BUFFER_SIZE ..][0..byte_len];
                    if (reduce_rank == 0) {
                        reduceCopySlice(dt, src_slice, dst_slice);
                    } else {
                        reduceAddSlice(dt, src_slice, dst_slice);
                    }
                } else {
                    const arr = self.conns[w][reduce_rank].popArrived() orelse break;
                    const src_slice = self.conns[w][reduce_rank].recv_pool[arr.slot].data[0..byte_len];
                    if (reduce_rank == 0) {
                        reduceCopySlice(dt, src_slice, dst_slice);
                    } else {
                        reduceAddSlice(dt, src_slice, dst_slice);
                    }
                }

                reduce_rank += 1;
                if (reduce_rank >= self.size) {
                    reduce_rank = 0;
                    reduce_chunk += 1;
                }
            }
        }
    }

    fn sumScatterUnordered(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize, stride_elems: usize) !void {
        const elem_b = dt.elemBytes();
        const our_chunk = in_ptr + self.rank * stride_elems * elem_b;
        const plan = windowChunkPlan(count, elem_b);
        const chunk_bytes = plan.chunk_bytes;
        const n_per_chunk = plan.elems_per_chunk;
        const total_chunks = plan.total_chunks;

        var write_off: [MAX_PEERS]usize = @splat(0);

        try self.prepareReceives(w, total_chunks, chunk_bytes);

        for (0..total_chunks) |buff| {
            const off = buff * n_per_chunk;
            const elems = @min(n_per_chunk, count - off);
            const byte_len = elems * elem_b;
            for (0..self.size) |p| {
                if (p == self.rank) continue;
                const src = in_ptr + (p * stride_elems + off) * elem_b;
                @memcpy(self.scatterSendBuf(w, buff, p).data[0..byte_len], src[0..byte_len]);
            }
            try self.scatterPostSendAllBytes(w, buff, chunk_bytes);
        }

        if (out_ptr != our_chunk) {
            @memcpy(out_ptr[0 .. count * elem_b], our_chunk[0 .. count * elem_b]);
        }

        while (true) {
            var all_recvs_done = true;
            for (0..self.size) |p| {
                if (p == self.rank) continue;
                if (write_off[p] < count) {
                    all_recvs_done = false;
                    break;
                }
            }
            if (all_recvs_done and !self.anyPendingSends(w)) break;

            try self.pollAll(w, null);

            for (0..self.size) |p| {
                if (p == self.rank) continue;
                while (write_off[p] < count) {
                    const arr = self.conns[w][p].popArrived() orelse break;
                    const elems = @min(n_per_chunk, count - write_off[p]);
                    const byte_len = elems * elem_b;
                    reduceAddSlice(dt, self.conns[w][p].recv_pool[arr.slot].data[0..byte_len], out_ptr[write_off[p] * elem_b ..][0..byte_len]);
                    write_off[p] += elems;
                }
            }
        }
    }

    fn allReduceScatterGather(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        const elem_b = dt.elemBytes();
        const chunk = count / self.size;
        const base = chunk * self.size;
        if (chunk > 0) {
            const shard = out_ptr + self.rank * chunk * elem_b;
            try self.sumScatter(dt, w, in_ptr, shard, chunk, chunk);
            try self.allGatherWire(w, shard, out_ptr, chunk * elem_b, chunk * elem_b);
        }
        if (base < count) {
            try self.allReduceDirect(dt, w, in_ptr + base * elem_b, out_ptr + base * elem_b, count - base);
        }
    }

    const MeshWideCtx = struct {
        grp: *MeshGroup,
        wire: usize,
        use_wide: bool,
        use_scatter: bool,

        fn sendBuf(raw: *anyopaque, slot: usize, peer: usize) [*]u8 {
            const c0: *MeshWideCtx = @ptrCast(@alignCast(raw));
            if (c0.use_wide) {
                if (c0.use_scatter) return c0.grp.wide_scatter_send_buffers.?[c0.wire][slot * c0.grp.size + peer].data;
                return c0.grp.wide_send_buffers.?[c0.wire][slot].data;
            }
            if (c0.use_scatter) return c0.grp.scatterSendBuf(c0.wire, slot, peer).data;
            return c0.grp.sendBuf(c0.wire, slot).data;
        }

        fn postSendPeer(raw: *anyopaque, peer: usize, slot: usize, byte_len: usize) !void {
            const c0: *MeshWideCtx = @ptrCast(@alignCast(raw));
            const buf: *const SharedBuffer = if (c0.use_wide)
                (if (c0.use_scatter) &c0.grp.wide_scatter_send_buffers.?[c0.wire][slot * c0.grp.size + peer] else &c0.grp.wide_send_buffers.?[c0.wire][slot])
            else
                (if (c0.use_scatter) c0.grp.scatterSendBuf(c0.wire, slot, peer) else c0.grp.sendBuf(c0.wire, slot));
            try c0.grp.conns[c0.wire][peer].postSendBytes(buf, byte_len, WrId.send(slot, peer).toU64());
        }
    };

    fn allSumWireWide(self: *MeshGroup, comptime dt: DType, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        try self.drainWireSends(w);
        const elem_b = dt.elemBytes();
        var peers_buf: [MAX_PEERS]WidePeer = undefined;
        for (self.conns[w], 0..) |*cn, i| peers_buf[i] = WidePeer.from(Connection, cn, true);
        const peers = peers_buf[0..self.size];

        if (self.size == 2) {
            var wctx: MeshWideCtx = .{ .grp = self, .wire = w, .use_wide = true, .use_scatter = false };
            const host: WideHost = .{
                .ctx = @ptrCast(&wctx),
                .rank = self.rank,
                .peers = peers,
                .send_buf_fn = MeshWideCtx.sendBuf,
                .post_send_peer_fn = MeshWideCtx.postSendPeer,
            };
            // Single-threaded 1920 KiB saturates 2-rank TB5; WidePool only adds helper wakeup overhead.
            return wideAllReduceDirectWith(dt, host, in_ptr, out_ptr, count, self.wide_chunk_bytes, self.wide_depth, null);
        }

        // TP4 / size > 2: ONE outer reduce-scatter + ONE outer all-gather across the entire wide tensor,
        // driving all `size - 1` TB5 links simultaneously with sliding-window pipelining.
        const chunk = count / self.size;
        const base = chunk * self.size;
        const pool: ?*WidePool = if (self.n_wires == 1 and chunk * elem_b >= WIDE_POOL_SHARD_MIN_BYTES) self.wide_pool else null;
        if (chunk > 0) {
            var sc_ctx: MeshWideCtx = .{ .grp = self, .wire = w, .use_wide = true, .use_scatter = true };
            const sc_host: WideHost = .{
                .ctx = @ptrCast(&sc_ctx),
                .rank = self.rank,
                .peers = peers,
                .send_buf_fn = MeshWideCtx.sendBuf,
                .post_send_peer_fn = MeshWideCtx.postSendPeer,
            };
            var ag_ctx: MeshWideCtx = .{ .grp = self, .wire = w, .use_wide = true, .use_scatter = false };
            const ag_host: WideHost = .{
                .ctx = @ptrCast(&ag_ctx),
                .rank = self.rank,
                .peers = peers,
                .send_buf_fn = MeshWideCtx.sendBuf,
                .post_send_peer_fn = MeshWideCtx.postSendPeer,
            };
            var empty_stg: [0]u8 = .{};
            const stg: []u8 = if (self.wide_staging) |ws| ws[w] else &empty_stg;
            try wideAllSumMeshWith(dt, sc_host, ag_host, in_ptr, out_ptr, chunk, self.wide_chunk_bytes, self.wide_depth, stg, pool);
        }
        if (base < count) {
            try self.allReduceDirect(dt, w, in_ptr + base * elem_b, out_ptr + base * elem_b, count - base);
        }
    }

    pub fn allGather(self: *MeshGroup, in_ptr: [*]const u8, out_ptr: [*]u8, n_bytes: usize) !void {
        return self.allGatherWithSignal(in_ptr, out_ptr, n_bytes, null);
    }

    /// Gathers `n_bytes` from every rank into `out_ptr`, firing `ready` (when non-null) as soon as
    /// `out_ptr` is written (ahead of RX WR re-posting on fixed paths) and always before normal return.
    pub fn allGatherWithSignal(self: *MeshGroup, in_ptr: [*]const u8, out_ptr: [*]u8, n_bytes: usize, ready: ?*ReadySignal) !void {
        if (n_bytes == 0) {
            if (ready) |r| r.fire();
            return;
        }
        if ((self.size == 2 or self.size == 4) and n_bytes <= fixed_sum_bucket_bytes[0]) {
            if (self.fixed_sum_buckets[0]) |peers| {
                try self.drainBaseWireSends(0);
                const slot = self.fixed_send_tracker.slot;
                try self.drainFixedSlot(slot);
                self.fixed_send_tracker.slot = (slot + 1) % PIPELINE;
                var fixed_peers: [4]FixedPeer = undefined;
                for (peers, 0..) |*cn, i| fixed_peers[i] = FixedPeer.from(Connection, cn);
                return gatherFixed(
                    fixed_peers[0..self.size],
                    self.rank,
                    fixed_sum_bucket_bytes[0],
                    self.sendBuf(0, slot),
                    slot,
                    0,
                    &self.fixed_send_tracker,
                    ready,
                    in_ptr[0..n_bytes],
                    out_ptr,
                );
            }
        }
        if (self.size == 4 and fitsFourExchange(n_bytes, MAX_BUFFER_SIZE)) {
            var mesh_peers: [4]MeshPeer = undefined;
            for (self.conns[0], 0..) |*cn, i| mesh_peers[i] = MeshPeer.from(Connection, cn);
            try exchangeFour(.gather, FourExchangeHost.from(MeshGroup, self, &mesh_peers), 0, in_ptr[0..n_bytes], out_ptr);
            if (ready) |r| r.fire();
            return;
        }
        if (self.wide_rdma_enabled and n_bytes >= WIDE_MIN_BYTES) {
            try self.ensureWideBuffers();
            try self.drainWireSends(0);
            var peers_buf: [MAX_PEERS]WidePeer = undefined;
            for (self.conns[0], 0..) |*cn, i| peers_buf[i] = WidePeer.from(Connection, cn, true);
            var ag_ctx: MeshWideCtx = .{ .grp = self, .wire = 0, .use_wide = true, .use_scatter = false };
            const host: WideHost = .{
                .ctx = @ptrCast(&ag_ctx),
                .rank = self.rank,
                .peers = peers_buf[0..self.size],
                .send_buf_fn = MeshWideCtx.sendBuf,
                .post_send_peer_fn = MeshWideCtx.postSendPeer,
            };
            try wideAllGatherWith(host, in_ptr, out_ptr, n_bytes, n_bytes, self.wide_chunk_bytes, self.wide_depth, null);
            if (ready) |r| r.fire();
            return;
        }
        const window = PIPELINE * MAX_BUFFER_SIZE;
        var off: usize = 0;
        while (off < n_bytes) : (off += window) {
            try self.allGatherWire(0, in_ptr + off, out_ptr + off, @min(window, n_bytes - off), n_bytes);
        }
        if (ready) |r| r.fire();
    }

    pub fn allGatherVar(self: *MeshGroup, local: []const u8, out_data: []u8, offsets: []const usize, lens: []const usize) !void {
        var max_len: usize = 0;
        for (lens) |l| max_len = @max(max_len, l);
        if (max_len == 0) return;
        try self.drainWireSends(0);
        const use_wide = self.wide_rdma_enabled and max_len >= WIDE_MIN_BYTES;
        if (use_wide) try self.ensureWideBuffers();
        var peers_buf: [MAX_PEERS]WidePeer = undefined;
        for (self.conns[0], 0..) |*cn, i| {
            peers_buf[i] = if (use_wide) WidePeer.from(Connection, cn, true) else WidePeer.from(Connection, cn, false);
        }
        var ag_ctx: MeshWideCtx = .{ .grp = self, .wire = 0, .use_wide = use_wide, .use_scatter = false };
        const host: WideHost = .{
            .ctx = @ptrCast(&ag_ctx),
            .rank = self.rank,
            .peers = peers_buf[0..self.size],
            .send_buf_fn = MeshWideCtx.sendBuf,
            .post_send_peer_fn = MeshWideCtx.postSendPeer,
        };
        const chunk_b = if (use_wide) self.wide_chunk_bytes else MAX_BUFFER_SIZE;
        const depth = if (use_wide) self.wide_depth else PIPELINE;
        try wideAllGatherVarWith(host, local, out_data, offsets, lens, chunk_b, depth, null);
    }

    fn allGatherWire(self: *MeshGroup, w: usize, in_ptr: [*]const u8, out_ptr: [*]u8, n_bytes: usize, stride: usize) !void {
        try self.drainWireSends(w);
        const our_data = out_ptr + self.rank * stride;
        if (in_ptr != our_data) {
            @memcpy(our_data[0..n_bytes], in_ptr[0..n_bytes]);
        }

        const plan = windowChunkPlan(n_bytes, 1);
        const n_chunk = plan.chunk_bytes;
        const total_chunks = plan.total_chunks;

        var write_off: [MAX_PEERS]usize = @splat(0);

        try self.prepareReceives(w, total_chunks, n_chunk);

        for (0..total_chunks) |buff| {
            const off = buff * n_chunk;
            const len = @min(n_chunk, n_bytes - off);
            @memcpy(self.sendBuf(w, buff).data[0..len], our_data[off..][0..len]);
            try self.postSendAllBytes(w, buff, n_chunk);
        }

        while (true) {
            var all_recvs_done = true;
            for (0..self.size) |p| {
                if (p == self.rank) continue;
                if (write_off[p] < n_bytes) {
                    all_recvs_done = false;
                    break;
                }
            }
            if (all_recvs_done and !self.anyPendingSends(w)) break;

            try self.pollAll(w, null);

            for (0..self.size) |p| {
                if (p == self.rank) continue;
                while (write_off[p] < n_bytes) {
                    const arr = self.conns[w][p].popArrived() orelse break;
                    const len = @min(n_chunk, n_bytes - write_off[p]);
                    @memcpy(out_ptr[p * stride + write_off[p] ..][0..len], self.conns[w][p].recv_pool[arr.slot].data[0..len]);
                    write_off[p] += len;
                }
            }
        }
    }
};
