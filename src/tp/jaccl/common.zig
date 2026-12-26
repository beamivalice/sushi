//! Shared constants, data types, telemetry/failure state, and wire-sizing helpers for JACCL RDMA.
const std = @import("std");

pub const c = @import("ibv_shim");

pub const MAX_PEERS: usize = 8;
pub const RING_MAX_CONNS: usize = 4;
pub const PIPELINE: usize = 2;
pub const RECV_POOL: usize = 4;
pub const NUM_BUFFERS: usize = 2;
pub const BUFFER_SIZES: usize = 8;
pub const FRAME_SIZE: usize = 4096;
pub const MAX_BUFFER_SIZE: usize = FRAME_SIZE << (BUFFER_SIZES - 1); // 524288
/// Threshold above which MeshGroup switches to the wide sliding-window + multi-threaded reduction path.
pub const WIDE_MIN_BYTES: usize = 1024 * 1024;
pub const WIDE_PIPELINE: usize = 2;
/// Default wide chunk (1920 KiB): 2-deep sliding window keeps 3.75 MiB inflight (< 4 MiB macOS TB5 RX cap)
/// while minimizing per-chunk handshakes and saturating 80 Gbps TB5 links.
pub const WIDE_DEFAULT_CHUNK_BYTES: usize = 1920 * 1024;
pub const WIDE_MAX_CHUNK_BYTES: usize = TB5_MAX_POSTED_RECV_BYTES - FRAME_SIZE;
/// Minimum per-shard bytes for `size > 2` fused RS+AG to fan out across `WidePool` helper threads.
/// Below this (fewer than ~3 full 1920 KiB chunks per shard), helper wakeups hurt more than NEON sum4 gains;
/// 2-rank collectives and unfused gathers always run single-threaded.
pub const WIDE_POOL_SHARD_MIN_BYTES: usize = 4 * 1024 * 1024;
/// Minimum slice size to fan out across `WidePool` helper threads (smaller slices run inline).
pub const WIDE_POOL_MIN_BYTES: usize = 256 * 1024;
/// Apple macOS TB5 `librdma` per-QP posted-recv byte ceiling (`MSV_WINDOW` stays strictly below 4 MiB).
pub const TB5_MAX_POSTED_RECV_BYTES: usize = 4 * 1024 * 1024;

pub const READY_BYTES: usize = 64;

comptime {
    std.debug.assert(WIDE_MAX_CHUNK_BYTES + 2 * READY_BYTES < TB5_MAX_POSTED_RECV_BYTES);
}

pub const MAX_SEND_WR: u32 = 32;
pub const MAX_RECV_WR: u32 = 32;
pub const SEND_WR: u64 = 1;
pub const RECV_WR: u64 = 2;
pub const MESH_RS_MIN_BYTES: usize = 256 * 1024;
pub const MESH_MULTI_WIRE_MIN_BYTES: usize = 512 * 1024;
/// Minimum payload for zero-spawn 2-rank multi-wire striping (strictly above 60 KiB fixed_sum bucket).
pub const TWO_RANK_MULTI_WIRE_MIN_BYTES: usize = 64 * 1024;
pub const STALL_CHECK_POLLS: u64 = 1024;
pub const STALL_QUERY_NS: i64 = 100 * std.time.ns_per_ms;
/// Idle gap after which the next RDMA post verifies QP state before touching `ibv_post_send`/`ibv_post_recv`,
/// preventing `tbt_post_send` SIGSEGV on QPs whose peer interface vanished while idle (zero overhead during active decode).
pub const PRE_POST_QP_CHECK_IDLE_NS: i64 = 50 * std.time.ns_per_ms;
/// Interval at which an idle static-TP leader polls QP and side-channel health so `/health` flips to 503 promptly.
pub const LEADER_IDLE_HEALTH_POLL_NS: u64 = 150 * std.time.ns_per_ms;
pub const DEFAULT_COLLECTIVE_TIMEOUT_NS: i64 = 30 * std.time.ns_per_s;
pub const DEFAULT_COORD_DEADLINE_MS: i64 = 1_200_000;
pub const DEFAULT_CONNECT_INITIAL_WAIT_MS: i64 = 20;
pub const DEFAULT_CONNECT_MAX_WAIT_MS: i64 = 1000;
/// Budget of a live mode switch's formation; a launch-time formation keeps `DEFAULT_COORD_DEADLINE_MS`.
pub const DEFAULT_FORMATION_DEADLINE_MS: i64 = 1900;
/// An idle wait polls this long before it sleeps, then doubles its sleep from the minimum to the cap.
pub const IDLE_SPIN_NS: i64 = 15 * std.time.ns_per_ms;
pub const IDLE_SLEEP_MIN_NS: u32 = 50 * std.time.ns_per_us;
pub const IDLE_SLEEP_MAX_NS: u32 = 2 * std.time.ns_per_ms;

pub fn resolvedCollectiveTimeoutNs() i64 {
    if (std.c.getenv("SUSHI_TP_COLLECTIVE_TIMEOUT_MS")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.fmt.parseInt(i64, s, 10)) |ms| {
            if (ms > 0) return ms *| std.time.ns_per_ms;
        } else |_| {}
    }
    return DEFAULT_COLLECTIVE_TIMEOUT_NS;
}

/// Returns the 64-byte-aligned wire length for `chunk_bytes` if non-zero and strictly below
/// macOS TB5's 4 MiB posted-recv limit (including two 64-byte ready-credit receives); else null.
pub fn wideChunkWireCap(chunk_bytes: usize) ?usize {
    if (chunk_bytes == 0 or chunk_bytes > TB5_MAX_POSTED_RECV_BYTES) return null;
    const wire = std.mem.alignForward(usize, chunk_bytes, 64);
    if (wire + 2 * READY_BYTES >= TB5_MAX_POSTED_RECV_BYTES) return null;
    return wire;
}

/// Safe sliding-window depth for `chunk_bytes` that stays strictly below macOS TB5's 4 MiB posted-recv limit.
pub fn widePipelineDepth(chunk_bytes: usize) usize {
    const wire = wideChunkWireCap(chunk_bytes) orelse return 1;
    if (chunk_bytes <= WIDE_MAX_CHUNK_BYTES and wire * WIDE_PIPELINE + 2 * READY_BYTES < TB5_MAX_POSTED_RECV_BYTES) {
        return WIDE_PIPELINE;
    }
    return 1;
}

pub const ArrivedRecv = struct {
    slot: u8,
    byte_len: u32,
};

pub fn validateWideArrived(arr: ArrivedRecv, expected_wire: usize) !u8 {
    if (arr.slot >= WIDE_PIPELINE or arr.byte_len != expected_wire) return error.JacclWcError;
    return arr.slot;
}

/// Exact 64-byte-aligned wire length for chunk `chunk_idx` of a `total_bytes` stream with `chunk_bytes` stride.
pub fn wideChunkWireBytes(chunk_idx: usize, total_bytes: usize, chunk_bytes: usize) usize {
    const off = chunk_idx * chunk_bytes;
    if (off >= total_bytes) return 0;
    const actual = @min(chunk_bytes, total_bytes - off);
    return std.mem.alignForward(usize, actual, 64);
}

pub const DType = enum {
    f32,
    bf16,
    f16,
    u32,
    u8,

    pub fn elemBytes(self: DType) usize {
        return switch (self) {
            .f32, .u32 => 4,
            .bf16, .f16 => 2,
            .u8 => 1,
        };
    }
};

/// Result of variable-length byte `allGatherBytes`: concatenated payload buffer + per-rank offsets/lengths.
pub const GatheredBytes = struct {
    data: []u8,
    offsets: [MAX_PEERS]usize = @splat(0),
    lens: [MAX_PEERS]usize = @splat(0),
    size: u32 = 1,

    pub fn slice(self: *const GatheredBytes, r: usize) []const u8 {
        return self.data[self.offsets[r]..][0..self.lens[r]];
    }

    pub fn deinit(self: *GatheredBytes, gpa: std.mem.Allocator) void {
        if (self.data.len > 0) gpa.free(self.data);
        self.* = .{ .data = &.{} };
    }
};

pub fn bufferSizeFromMessage(msg_bytes: usize) struct { sz: usize, bytes: usize } {
    var k: usize = BUFFER_SIZES - 1;
    while (k > 0) : (k -= 1) {
        const bytes = FRAME_SIZE << @intCast(k);
        if (msg_bytes >= bytes) return .{ .sz = k, .bytes = bytes };
    }
    return .{ .sz = 0, .bytes = FRAME_SIZE };
}

pub const WindowChunkPlan = struct {
    chunk_bytes: usize,
    elems_per_chunk: usize,
    total_chunks: usize,
};

pub fn windowChunkPlan(count: usize, elem_b: usize) WindowChunkPlan {
    const chunk_bytes = (bufferSizeFromMessage(count * elem_b).bytes / elem_b) * elem_b;
    const elems_per_chunk = chunk_bytes / elem_b;
    const total_chunks = if (count == 0) 0 else (count + elems_per_chunk - 1) / elems_per_chunk;
    return .{
        .chunk_bytes = chunk_bytes,
        .elems_per_chunk = elems_per_chunk,
        .total_chunks = total_chunks,
    };
}

pub fn twoRankWireBytes(byte_len: usize) usize {
    return std.mem.alignForward(usize, byte_len, 64);
}

pub fn ringWireBytes(payload_bytes: usize) usize {
    return if (payload_bytes > 0) @max(FRAME_SIZE, std.mem.alignForward(usize, payload_bytes, FRAME_SIZE)) else 0;
}

pub const RingStepTransfer = struct {
    s_len: usize,
    r_len: usize,
    s_xfer: usize,
    r_xfer: usize,
};

pub fn ringStepTransfer(
    send_off_elems: usize,
    recv_off_elems: usize,
    chunk_elems: usize,
    total_elems: usize,
    elem_b: usize,
    off_b: usize,
    step_bytes: usize,
) RingStepTransfer {
    const s_elems = if (send_off_elems < total_elems) @min(chunk_elems, total_elems - send_off_elems) else 0;
    const r_elems = if (recv_off_elems < total_elems) @min(chunk_elems, total_elems - recv_off_elems) else 0;
    const s_len = if (off_b < s_elems * elem_b) @min(step_bytes, s_elems * elem_b - off_b) else 0;
    const r_len = if (off_b < r_elems * elem_b) @min(step_bytes, r_elems * elem_b - off_b) else 0;
    return .{
        .s_len = s_len,
        .r_len = r_len,
        .s_xfer = ringWireBytes(s_len),
        .r_xfer = ringWireBytes(r_len),
    };
}

pub const FailureState = struct {
    failed: std.atomic.Value(bool) = .init(false),
    cancelled: std.atomic.Value(bool) = .init(false),
    timed_out: std.atomic.Value(bool) = .init(false),
    logged: std.atomic.Value(bool) = .init(false),

    pub fn isFailed(self: *const FailureState) bool {
        return self.failed.load(.acquire);
    }

    pub fn isCancelled(self: *const FailureState) bool {
        return self.cancelled.load(.acquire);
    }

    pub fn cancel(self: *FailureState) void {
        self.cancelled.store(true, .seq_cst);
    }

    pub fn markFailed(self: *FailureState) void {
        self.failed.store(true, .release);
    }

    pub fn markTimedOut(self: *FailureState) void {
        self.timed_out.store(true, .release);
        self.failed.store(true, .release);
    }

    /// Claims the one-shot first-failure diagnostic log slot for this failure epoch.
    pub fn claimFirstLog(self: *FailureState) bool {
        return self.logged.cmpxchgStrong(false, true, .acq_rel, .acquire) == null;
    }

    /// Drops a failure latched by an earlier group and keeps a pending cancel.
    pub fn clearFailure(self: *FailureState) void {
        self.failed.store(false, .release);
        self.timed_out.store(false, .release);
        self.logged.store(false, .release);
    }

    /// For a caller-owned state between groups: also drops the cancel latch.
    pub fn reset(self: *FailureState) void {
        self.clearFailure();
        self.cancelled.store(false, .seq_cst);
    }
};
