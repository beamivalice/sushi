//! Direct Zig JACCL TB5 RDMA engine (zero MLX, zero C++).
//! Mirrors MLX JACCL MeshGroup, RingGroup, TcpSideChannel, and ibverbs UC transport
//! with native subnet-bound TCP coordinator, EINTR/deadline handling, and JACCL_ORDERED_RS=1.
const std = @import("std");
const cells = @import("../expert_io_tp_cells.zig");
const log = @import("../log.zig");

const common = @import("jaccl/common.zig");
const reduce = @import("jaccl/reduce.zig");
const wide_pool = @import("jaccl/wide_pool.zig");
const side_channel = @import("jaccl/side_channel.zig");
const transport = @import("jaccl/transport.zig");
const wide = @import("jaccl/wide.zig");
const mesh_fixed = @import("jaccl/mesh_fixed.zig");
const mesh = @import("jaccl/mesh.zig");
const ring = @import("jaccl/ring.zig");

pub const c = common.c;

// ── Constants & Core Types ─────────────────────────────────────────────────

pub const MAX_PEERS = common.MAX_PEERS;
pub const RING_MAX_CONNS = common.RING_MAX_CONNS;
pub const PIPELINE = common.PIPELINE;
pub const RECV_POOL = common.RECV_POOL;
pub const NUM_BUFFERS = common.NUM_BUFFERS;
pub const BUFFER_SIZES = common.BUFFER_SIZES;
pub const FRAME_SIZE = common.FRAME_SIZE;
pub const MAX_BUFFER_SIZE = common.MAX_BUFFER_SIZE;
pub const WIDE_MIN_BYTES = common.WIDE_MIN_BYTES;
pub const WIDE_PIPELINE = common.WIDE_PIPELINE;
pub const WIDE_DEFAULT_CHUNK_BYTES = common.WIDE_DEFAULT_CHUNK_BYTES;
pub const WIDE_MAX_CHUNK_BYTES = common.WIDE_MAX_CHUNK_BYTES;
pub const WIDE_POOL_SHARD_MIN_BYTES = common.WIDE_POOL_SHARD_MIN_BYTES;
pub const WIDE_POOL_MIN_BYTES = common.WIDE_POOL_MIN_BYTES;
pub const TB5_MAX_POSTED_RECV_BYTES = common.TB5_MAX_POSTED_RECV_BYTES;
pub const MAX_SEND_WR = common.MAX_SEND_WR;
pub const MAX_RECV_WR = common.MAX_RECV_WR;
pub const SEND_WR = common.SEND_WR;
pub const RECV_WR = common.RECV_WR;
pub const MESH_RS_MIN_BYTES = common.MESH_RS_MIN_BYTES;
pub const MESH_MULTI_WIRE_MIN_BYTES = common.MESH_MULTI_WIRE_MIN_BYTES;
pub const TWO_RANK_MULTI_WIRE_MIN_BYTES = common.TWO_RANK_MULTI_WIRE_MIN_BYTES;
pub const STALL_CHECK_POLLS = common.STALL_CHECK_POLLS;
pub const STALL_QUERY_NS = common.STALL_QUERY_NS;
pub const PRE_POST_QP_CHECK_IDLE_NS = common.PRE_POST_QP_CHECK_IDLE_NS;
pub const LEADER_IDLE_HEALTH_POLL_NS = common.LEADER_IDLE_HEALTH_POLL_NS;
pub const DEFAULT_COLLECTIVE_TIMEOUT_NS = common.DEFAULT_COLLECTIVE_TIMEOUT_NS;
pub const DEFAULT_COORD_DEADLINE_MS = common.DEFAULT_COORD_DEADLINE_MS;
pub const DEFAULT_CONNECT_INITIAL_WAIT_MS = common.DEFAULT_CONNECT_INITIAL_WAIT_MS;
pub const DEFAULT_CONNECT_MAX_WAIT_MS = common.DEFAULT_CONNECT_MAX_WAIT_MS;
pub const DEFAULT_FORMATION_DEADLINE_MS = common.DEFAULT_FORMATION_DEADLINE_MS;
pub const IDLE_SPIN_NS = common.IDLE_SPIN_NS;
pub const IDLE_SLEEP_MIN_NS = common.IDLE_SLEEP_MIN_NS;
pub const IDLE_SLEEP_MAX_NS = common.IDLE_SLEEP_MAX_NS;

pub const SharedState = cells.TpJacclSharedState;
pub const state_cell = cells.tp_jaccl_state_cell;
pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub fn noteRelease(rc: c_int) void {
    if (rc != 0) _ = shared().release_failures.fetchAdd(1, .monotonic);
}

pub const resolvedCollectiveTimeoutNs = common.resolvedCollectiveTimeoutNs;
pub const widePipelineDepth = common.widePipelineDepth;
pub const wideChunkWireBytes = common.wideChunkWireBytes;
pub const DType = common.DType;
pub const GatheredBytes = common.GatheredBytes;
pub const bufferSizeFromMessage = common.bufferSizeFromMessage;
pub const windowChunkPlan = common.windowChunkPlan;
pub const twoRankWireBytes = common.twoRankWireBytes;
pub const ringStepTransfer = common.ringStepTransfer;
pub const FailureState = common.FailureState;
pub const ArrivedRecv = common.ArrivedRecv;

// ── Reductions & Wide Worker Pool ──────────────────────────────────────────

pub const bf16ToF32 = reduce.bf16ToF32;
pub const f32ToBf16 = reduce.f32ToBf16;
pub const reduceCopySlice = reduce.reduceCopySlice;
pub const reduceAddSlice = reduce.reduceAddSlice;
pub const reduceAddTwoSlice = reduce.reduceAddTwoSlice;
pub const reduceSum4Slice = reduce.reduceSum4Slice;

pub const resolvedWideThreads = wide_pool.resolvedWideThreads;
pub const WidePool = wide_pool.WidePool;

// ── Topology & TCP Side Channel ────────────────────────────────────────────

pub const DeviceMatrix = side_channel.DeviceMatrix;
pub const parseDevicesJson = side_channel.parseDevicesJson;
pub const loadDevicesJson = side_channel.loadDevicesJson;
pub const monotonicMs = side_channel.monotonicMs;
pub const sleepMs = side_channel.sleepMs;
pub const sleepCancelableMs = side_channel.sleepCancelableMs;
pub const parseHostPort = side_channel.parseHostPort;
pub const setNonBlocking = side_channel.setNonBlocking;
pub const finishConnect = side_channel.finishConnect;
pub const Listening = side_channel.Listening;
pub const ConnectOptions = side_channel.ConnectOptions;
pub const reportListening = side_channel.reportListening;
pub const TcpSideChannel = side_channel.TcpSideChannel;
pub const FormOptions = side_channel.FormOptions;
pub const Formation = side_channel.Formation;

// ── RDMA Transport ─────────────────────────────────────────────────────────

pub const SharedBuffer = transport.SharedBuffer;
pub const Connection = transport.Connection;

// ── Collectives: Wide, Four-Exchange / Fixed-Sum, Mesh, Ring ───────────────

pub const WidePeer = wide.WidePeer;
pub const WideHost = wide.WideHost;
pub const MultiWireTwoRankHost = wide.MultiWireTwoRankHost;
pub const twoRankMultiWireSingleChunkWith = wide.twoRankMultiWireSingleChunkWith;
pub const wideAllReduceTwoRankMultiWireWith = wide.wideAllReduceTwoRankMultiWireWith;
pub const wideAllReduceDirectWith = wide.wideAllReduceDirectWith;
pub const wideSumScatterWith = wide.wideSumScatterWith;
pub const wideAllSumMeshWith = wide.wideAllSumMeshWith;
pub const wideAllGatherWith = wide.wideAllGatherWith;
pub const wideAllGatherVarWith = wide.wideAllGatherVarWith;

pub const fitsFourExchange = mesh_fixed.fitsFourExchange;
pub const MeshPeer = mesh_fixed.MeshPeer;
pub const FourExchangeHost = mesh_fixed.FourExchangeHost;
pub const FixedPeer = mesh_fixed.FixedPeer;
pub const exchangeFour = mesh_fixed.exchangeFour;
pub const fixed_sum_bucket_bytes = mesh_fixed.fixed_sum_bucket_bytes;
pub const fixed_sum_bytes = mesh_fixed.fixed_sum_bytes;
pub const fixedBucketIndex = mesh_fixed.fixedBucketIndex;
pub const allFixedQueuesReady = mesh_fixed.allFixedQueuesReady;
pub const primeFixedReceives = mesh_fixed.primeFixedReceives;
pub const FixedSendTracker = mesh_fixed.FixedSendTracker;
pub const drainFixedSlotWith = mesh_fixed.drainFixedSlotWith;
pub const drainAllFixedSendsWith = mesh_fixed.drainAllFixedSendsWith;
pub const ReadySignal = mesh_fixed.ReadySignal;
pub const sumFixed = mesh_fixed.sumFixed;
pub const gatherFixed = mesh_fixed.gatherFixed;
pub const sumFourFixed = mesh_fixed.sumFourFixed;

pub const MeshGroup = mesh.MeshGroup;
pub const RingGroup = ring.RingGroup;

// ── Unified JacclGroup Public API ──────────────────────────────────────────

pub const JacclGroup = struct {
    allocator: std.mem.Allocator,
    rank: u32,
    world_size: u32,
    backend: union(enum) {
        mesh: MeshGroup,
        ring: RingGroup,
    },

    /// Launch-time formation: waits `DEFAULT_COORD_DEADLINE_MS` for ranks that are still loading.
    pub fn init(
        allocator: std.mem.Allocator,
        rank: u32,
        world_size: u32,
        ibv_devices_json: []const u8,
        coord_addr: []const u8,
        ordered_rs: bool,
    ) !JacclGroup {
        return initWithOptions(allocator, rank, world_size, ibv_devices_json, coord_addr, ordered_rs, .{ .deadline_ms = DEFAULT_COORD_DEADLINE_MS });
    }

    /// Forms a group by `opts.deadline_at_ms`, else inside `opts.deadline_ms`, or fails with every socket,
    /// queue and buffer released. `JacclCoordinatorTimeout` is the deadline, `JacclCancelled` a cancel
    /// through `opts.failure`.
    pub fn initWithOptions(
        allocator: std.mem.Allocator,
        rank: u32,
        world_size: u32,
        ibv_devices_json: []const u8,
        coord_addr: []const u8,
        ordered_rs: bool,
        opts: FormOptions,
    ) !JacclGroup {
        var matrix = try loadDevicesJson(allocator, ibv_devices_json);
        defer matrix.deinit();

        if (world_size > 0 and matrix.size != world_size) return error.JacclWorldSizeMismatch;
        if (rank >= matrix.size) return error.JacclInvalidRank;

        const force_ring = blk: {
            if (std.c.getenv("JACCL_RING")) |v| if (std.mem.eql(u8, std.mem.span(v), "1")) break :blk true;
            if (std.c.getenv("MLX_JACCL_RING")) |v| if (std.mem.eql(u8, std.mem.span(v), "1")) break :blk true;
            break :blk false;
        };

        if (!force_ring and matrix.isValidMesh()) {
            const m = try MeshGroup.init(allocator, rank, &matrix, coord_addr, ordered_rs, opts);
            log.info("[jaccl] direct Zig mesh initialized: rank {d}/{d}, wires={d}, ordered_rs={}\n", .{ rank, matrix.size, m.n_wires, ordered_rs });
            return .{
                .allocator = allocator,
                .rank = rank,
                .world_size = @intCast(matrix.size),
                .backend = .{ .mesh = m },
            };
        }
        if (matrix.isValidRing(rank)) {
            const r = try RingGroup.init(allocator, rank, &matrix, coord_addr, opts);
            log.info("[jaccl] direct Zig ring initialized: rank {d}/{d}, conns={d}\n", .{ rank, matrix.size, r.n_conns });
            return .{
                .allocator = allocator,
                .rank = rank,
                .world_size = @intCast(matrix.size),
                .backend = .{ .ring = r },
            };
        }
        return error.JacclNoValidTopology;
    }

    pub fn deinit(self: *JacclGroup) void {
        switch (self.backend) {
            .mesh => |*m| m.deinit(),
            .ring => |*r| r.deinit(),
        }
        self.* = undefined;
    }

    pub fn cancel(self: *JacclGroup) void {
        switch (self.backend) {
            .mesh => |*m| m.failure.cancel(),
            .ring => |*r| r.failure.cancel(),
        }
    }

    pub fn isFailedOrCancelled(self: *const JacclGroup) bool {
        return switch (self.backend) {
            .mesh => |*m| m.failure.isFailed() or m.failure.isCancelled(),
            .ring => |*r| r.failure.isFailed() or r.failure.isCancelled(),
        };
    }

    pub fn setCollectiveTimeoutNs(self: *JacclGroup, timeout_ns: i64) void {
        const io_ms = @max(@divTrunc(timeout_ns, std.time.ns_per_ms), 1);
        switch (self.backend) {
            .mesh => |*m| {
                m.side_channel.io_timeout_ms = io_ms;
                for (m.conns) |wire| for (wire) |*cn| {
                    cn.timeout_ns = timeout_ns;
                };
                for (m.fixed_sum_buckets) |maybe_peers| if (maybe_peers) |peers| for (peers) |*cn| {
                    cn.timeout_ns = timeout_ns;
                };
            },
            .ring => |*r| {
                r.side_channel.io_timeout_ms = io_ms;
                for (r.left) |*cn| cn.timeout_ns = timeout_ns;
                for (r.right) |*cn| cn.timeout_ns = timeout_ns;
            },
        }
    }

    fn sideChannelClosed(ctx: *const anyopaque) bool {
        const sc: *const TcpSideChannel = @ptrCast(@alignCast(ctx));
        return sc.isPeerClosed();
    }

    fn setIdleWaitHooks(self: *JacclGroup, enable: bool) void {
        switch (self.backend) {
            .mesh => |*m| {
                const closed_fn: ?*const fn (*const anyopaque) bool = if (enable) sideChannelClosed else null;
                const closed_ctx: ?*const anyopaque = if (enable) &m.side_channel else null;
                for (m.conns) |wire| for (wire) |*cn| {
                    cn.allow_idle_wait = enable;
                    cn.peer_closed_fn = closed_fn;
                    cn.peer_closed_ctx = closed_ctx;
                };
            },
            .ring => |*r| {
                const closed_fn: ?*const fn (*const anyopaque) bool = if (enable) sideChannelClosed else null;
                const closed_ctx: ?*const anyopaque = if (enable) &r.side_channel else null;
                for (r.left) |*cn| {
                    cn.allow_idle_wait = enable;
                    cn.peer_closed_fn = closed_fn;
                    cn.peer_closed_ctx = closed_ctx;
                }
                for (r.right) |*cn| {
                    cn.allow_idle_wait = enable;
                    cn.peer_closed_fn = closed_fn;
                    cn.peer_closed_ctx = closed_ctx;
                }
            },
        }
    }

    /// Broadcast used by followers waiting idle between requests: honors shutdown cancellation,
    /// QP error checks, and leader TCP side-channel close without spuriously timing out an idle server.
    pub fn broadcastIdleWait(self: *JacclGroup, buf: [*]u8, bytes: usize, root: u32) !void {
        self.setIdleWaitHooks(true);
        defer self.setIdleWaitHooks(false);
        return self.broadcast(buf, bytes, root);
    }

    /// Non-blocking idle link health probe for a parked leader: inspects the TCP side-channel for
    /// peer close/error and checks every active mesh/fixed/ring QP without refreshing `last_ok_ns`.
    pub fn checkIdleHealth(self: *JacclGroup) !void {
        if (self.isFailedOrCancelled()) return error.JacclPeerFailed;
        if (self.sideChannel().isPeerClosed()) {
            const f = switch (self.backend) {
                .mesh => |*m| m.failure,
                .ring => |*r| r.failure,
            };
            if (f.claimFirstLog()) {
                log.err("[jaccl] TCP side-channel closed by peer (idle_health): rank={d}/{d}\n", .{ self.rank, self.world_size });
            }
            f.markFailed();
            return error.JacclTcpClosed;
        }
        switch (self.backend) {
            .mesh => |*m| {
                for (m.conns) |wire| {
                    for (wire, 0..) |*cn, p| {
                        if (p == m.rank) continue;
                        try cn.checkQpHealth("idle_health");
                    }
                }
                for (m.fixed_sum_buckets) |maybe_peers| {
                    if (maybe_peers) |peers| {
                        for (peers, 0..) |*cn, p| {
                            if (p == m.rank) continue;
                            try cn.checkQpHealth("idle_health_fixed");
                        }
                    }
                }
            },
            .ring => |*r| {
                for (r.left) |*cn| try cn.checkQpHealth("idle_health_left");
                for (r.right) |*cn| try cn.checkQpHealth("idle_health_right");
            },
        }
    }

    fn sideChannel(self: *JacclGroup) *TcpSideChannel {
        return switch (self.backend) {
            .mesh => |*m| &m.side_channel,
            .ring => |*r| &r.side_channel,
        };
    }

    /// Ends a formation begun with `commit_later`, after the caller's own exchanges. Refused when the formation
    /// was cancelled or ran past its deadline meanwhile: the caller then tears the group down.
    pub fn commit(self: *JacclGroup) !void {
        try self.sideChannel().endFormation();
    }

    pub fn sideAllGather(self: *JacclGroup, src: []const u8, dst: []u8) !void {
        try self.sideChannel().allGather(src, dst);
    }

    pub fn allSum(self: *JacclGroup, dt: DType, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
        return self.allSumWithSignal(dt, in_ptr, out_ptr, count, null);
    }

    /// Performs an element-wise sum across ranks, firing `ready` (when non-null) as soon as `out_ptr` is
    /// written (ahead of RX WR re-posting on fixed mesh paths) and always before normal return.
    pub fn allSumWithSignal(self: *JacclGroup, dt: DType, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize, ready: ?*ReadySignal) !void {
        switch (dt) {
            inline else => |c_dt| switch (self.backend) {
                .mesh => |*m| try m.allSumWithSignal(c_dt, in_ptr, out_ptr, count, ready),
                .ring => |*r| {
                    try r.allSum(c_dt, in_ptr, out_ptr, count);
                    if (ready) |sig| sig.fire();
                },
            },
        }
    }

    pub fn allSumBF16(self: *JacclGroup, in_ptr: [*]const u16, out_ptr: [*]u16, count: usize) !void {
        const ip: [*]const u8 = @ptrCast(in_ptr);
        const op: [*]u8 = @ptrCast(out_ptr);
        switch (self.backend) {
            .mesh => |*m| try m.allSum(.bf16, ip, op, count),
            .ring => |*r| try r.allSum(.bf16, ip, op, count),
        }
    }

    pub fn allSumU32(self: *JacclGroup, in_ptr: [*]const u32, out_ptr: [*]u32, count: usize) !void {
        const ip: [*]const u8 = @ptrCast(in_ptr);
        const op: [*]u8 = @ptrCast(out_ptr);
        switch (self.backend) {
            .mesh => |*m| try m.allSum(.u32, ip, op, count),
            .ring => |*r| try r.allSum(.u32, ip, op, count),
        }
    }

    pub fn allGather(self: *JacclGroup, in_ptr: [*]const u8, out_ptr: [*]u8, elem_bytes: usize) !void {
        return self.allGatherWithSignal(in_ptr, out_ptr, elem_bytes, null);
    }

    /// Gathers `elem_bytes` from every rank into `out_ptr`, firing `ready` (when non-null) as soon as
    /// `out_ptr` is written (ahead of RX WR re-posting on fixed mesh paths) and always before normal return.
    pub fn allGatherWithSignal(self: *JacclGroup, in_ptr: [*]const u8, out_ptr: [*]u8, elem_bytes: usize, ready: ?*ReadySignal) !void {
        switch (self.backend) {
            .mesh => |*m| try m.allGatherWithSignal(in_ptr, out_ptr, elem_bytes, ready),
            .ring => |*r| {
                try r.allGather(in_ptr, out_ptr, elem_bytes);
                if (ready) |sig| sig.fire();
            },
        }
    }

    /// Two-phase variable-length byte `allGather` with an allocation-free 1-byte readiness vote so a
    /// 1-rank oversize rejection, output OOM, or lazy wide-buffer setup failure aborts every peer
    /// cleanly with zero timeout while keeping the wire synchronized across all ranks.
    pub fn allGatherBytesWith(
        comptime Channel: type,
        ch: *Channel,
        world_size: u32,
        gpa: std.mem.Allocator,
        local: []const u8,
        max_peer_bytes: usize,
        voted_abort: ?*bool,
    ) !GatheredBytes {
        if (voted_abort) |va| va.* = false;
        const n_ranks: usize = @intCast(world_size);
        const local_oversize = local.len > max_peer_bytes;
        const my_len: u64 = if (local_oversize) std.math.maxInt(u64) else @intCast(local.len);
        var all_lens_u64: [MAX_PEERS]u64 = @splat(0);
        try ch.allGatherFixed(std.mem.asBytes(&my_len).ptr, std.mem.sliceAsBytes(all_lens_u64[0..n_ranks]).ptr, @sizeOf(u64));

        var offsets: [MAX_PEERS]usize = @splat(0);
        var lens: [MAX_PEERS]usize = @splat(0);
        var total: usize = 0;
        var max_len: usize = 0;
        var local_err: ?anyerror = if (local_oversize) error.JacclSendTooLarge else null;
        for (0..n_ranks) |r| {
            const raw_l = all_lens_u64[r];
            if (raw_l == std.math.maxInt(u64)) {
                if (local_err == null) local_err = error.JacclGatherAborted;
                continue;
            }
            const l = std.math.cast(usize, raw_l) orelse {
                if (local_err == null) local_err = error.JacclRecvTooLarge;
                continue;
            };
            if (l > max_peer_bytes) {
                if (local_err == null) local_err = error.JacclRecvTooLarge;
                continue;
            }
            offsets[r] = total;
            lens[r] = l;
            max_len = @max(max_len, l);
            total = std.math.add(usize, total, l) catch {
                if (local_err == null) local_err = error.JacclRecvTooLarge;
                continue;
            };
        }

        const data: []u8 = if (local_err == null and total > 0)
            gpa.alloc(u8, total) catch blk: {
                local_err = error.OutOfMemory;
                break :blk &.{};
            }
        else
            &.{};
        errdefer if (data.len > 0) gpa.free(data);

        // Include lazy wide transport preparation before the readiness vote so a 1-rank buffer/MR
        // allocation failure aborts every rank cleanly before entering `allGatherVar`.
        if (local_err == null and max_len > 0) {
            ch.prepareAllGatherVar(max_len) catch |e| {
                local_err = e;
            };
        }

        const my_ready = [1]u8{@intFromBool(local_err == null)};
        var all_ready: [MAX_PEERS]u8 = @splat(0);
        try ch.allGatherFixed(&my_ready, &all_ready, 1);
        for (all_ready[0..n_ranks]) |ok| {
            if (ok == 0) {
                if (voted_abort) |va| va.* = true;
                return local_err orelse error.JacclGatherAborted;
            }
        }

        if (total > 0) {
            try ch.allGatherVar(local, data, offsets[0..n_ranks], lens[0..n_ranks]);
        }
        return .{
            .data = data,
            .offsets = offsets,
            .lens = lens,
            .size = world_size,
        };
    }

    fn allGatherFixed(self: *JacclGroup, in_ptr: [*]const u8, out_ptr: [*]u8, elem_bytes: usize) !void {
        return self.allGather(in_ptr, out_ptr, elem_bytes);
    }

    fn prepareAllGatherVar(self: *JacclGroup, max_len: usize) !void {
        switch (self.backend) {
            .mesh => |*m| {
                if (m.wide_rdma_enabled and max_len >= WIDE_MIN_BYTES) try m.ensureWideBuffers();
            },
            .ring => {},
        }
    }

    fn allGatherVar(self: *JacclGroup, local: []const u8, data: []u8, offsets: []const usize, lens: []const usize) !void {
        switch (self.backend) {
            .mesh => |*m| try m.allGatherVar(local, data, offsets, lens),
            .ring => |*r| try r.allGatherVar(local, data, offsets, lens),
        }
    }

    /// Variable-length byte `allGather` across all ranks in the group, setting `voted_abort` when
    /// every rank aborted cleanly during the pre-transfer readiness vote (leaving the wire intact).
    pub fn allGatherBytesChecked(
        self: *JacclGroup,
        gpa: std.mem.Allocator,
        local: []const u8,
        max_peer_bytes: usize,
        voted_abort: *bool,
    ) !GatheredBytes {
        return allGatherBytesWith(JacclGroup, self, self.world_size, gpa, local, max_peer_bytes, voted_abort);
    }

    /// Variable-length byte `allGather` across all ranks in the group.
    pub fn allGatherBytes(self: *JacclGroup, gpa: std.mem.Allocator, local: []const u8, max_peer_bytes: usize) !GatheredBytes {
        return allGatherBytesWith(JacclGroup, self, self.world_size, gpa, local, max_peer_bytes, null);
    }

    /// Broadcasts `buf[0..bytes]` from `root` to every rank in place.
    /// Uses symmetric byte-wise zero-and-`allSum(.u8)` across all ranks so the wire schedule
    /// never depends on rank-local pointer alignment and works identically for every topology
    /// (`mesh` and `ring`, `world_size` 2..8, any byte count).
    pub fn broadcast(self: *JacclGroup, buf: [*]u8, bytes: usize, root: u32) !void {
        return broadcastVia(JacclGroup, self, self.rank, buf, bytes, root);
    }

    pub fn broadcastVia(comptime Group: type, grp: *Group, rank: u32, buf: [*]u8, bytes: usize, root: u32) !void {
        if (bytes == 0) return;
        if (rank != root) @memset(buf[0..bytes], 0);
        try grp.allSum(.u8, buf, buf, bytes);
    }
};
