//! RDMA memory registration (`SharedBuffer`) and UC QP/CQ/polling transport (`Connection`).
const std = @import("std");
const log = @import("../../log.zig");
const root = @import("../jaccl.zig");
const common = @import("common.zig");
const c = common.c;
const MAX_PEERS = common.MAX_PEERS;
const PIPELINE = common.PIPELINE;
const RECV_POOL = common.RECV_POOL;
const MAX_BUFFER_SIZE = common.MAX_BUFFER_SIZE;
const WIDE_PIPELINE = common.WIDE_PIPELINE;
const MAX_SEND_WR = common.MAX_SEND_WR;
const MAX_RECV_WR = common.MAX_RECV_WR;
const SEND_WR = common.SEND_WR;
const RECV_WR = common.RECV_WR;
const STALL_CHECK_POLLS = common.STALL_CHECK_POLLS;
const STALL_QUERY_NS = common.STALL_QUERY_NS;
const PRE_POST_QP_CHECK_IDLE_NS = common.PRE_POST_QP_CHECK_IDLE_NS;
const DEFAULT_COLLECTIVE_TIMEOUT_NS = common.DEFAULT_COLLECTIVE_TIMEOUT_NS;
const IDLE_SPIN_NS = common.IDLE_SPIN_NS;
const IDLE_SLEEP_MIN_NS = common.IDLE_SLEEP_MIN_NS;
const IDLE_SLEEP_MAX_NS = common.IDLE_SLEEP_MAX_NS;
const FailureState = common.FailureState;
const ArrivedRecv = common.ArrivedRecv;

pub const WrKind = enum(u8) {
    send = @intCast(SEND_WR),
    recv = @intCast(RECV_WR),
    ready_recv = 3,
    ready_send = 4,
    _,
};

/// Typed 64-bit RDMA work-request ID, bit-identical to `(kind << 16) | (slot << 8) | peer`:
/// - `send`: `peer` = peer rank, `slot` = send pipeline buffer index, `kind = .send`
/// - `recv`: `peer` = recv pool slot, `slot = 0`, `kind = .recv`
/// - `ready_recv` / `ready_send`: `peer = 0`, `slot = 0`, `kind = .ready_recv` / `.ready_send`
pub const WrId = packed struct(u64) {
    peer: u8 = 0,
    slot: u8 = 0,
    kind: WrKind,
    _pad: u40 = 0,

    pub inline fn send(slot: usize, peer: usize) WrId {
        return .{ .peer = @intCast(peer), .slot = @intCast(slot), .kind = .send };
    }

    pub inline fn recv(recv_slot: usize) WrId {
        return .{ .peer = @intCast(recv_slot), .slot = 0, .kind = .recv };
    }

    pub inline fn readyRecv() WrId {
        return .{ .kind = .ready_recv };
    }

    pub inline fn readySend() WrId {
        return .{ .kind = .ready_send };
    }

    pub inline fn toU64(self: WrId) u64 {
        return @bitCast(self);
    }

    pub inline fn fromU64(raw: u64) WrId {
        return @bitCast(raw);
    }
};

comptime {
    std.debug.assert(@bitSizeOf(WrId) == 64 and @sizeOf(WrId) == @sizeOf(u64));
    std.debug.assert(WrId.send(1, 2).toU64() == ((SEND_WR << 16) | (1 << 8) | 2));
    std.debug.assert(WrId.recv(3).toU64() == ((RECV_WR << 16) | 3));
    std.debug.assert(WrId.readyRecv().toU64() == (@as(u64, 3) << 16));
    std.debug.assert(WrId.readySend().toU64() == (@as(u64, 4) << 16));
}

const MrSlot = struct {
    pd: *c.ibv_shim_pd,
    mr: ?*c.ibv_shim_mr,
    lkey: u32,
};

pub const SharedBuffer = struct {
    data: [*]u8,
    num_bytes: usize,
    mrs: [MAX_PEERS]MrSlot = undefined,
    mr_count: usize = 0,

    pub fn init(num_bytes: usize) !SharedBuffer {
        const ps_raw = c.sysconf(c._SC_PAGESIZE);
        const page_size: usize = if (ps_raw > 0) @intCast(ps_raw) else 16384;
        var raw: ?*anyopaque = null;
        if (std.c.posix_memalign(&raw, page_size, @max(num_bytes, 1)) != 0 or raw == null) {
            return error.OutOfMemory;
        }
        const ptr: [*]u8 = @ptrCast(raw.?);
        @memset(ptr[0..@max(num_bytes, 1)], 0);
        return .{ .data = ptr, .num_bytes = num_bytes };
    }

    pub fn deinit(self: *SharedBuffer) void {
        var refused = false;
        for (self.mrs[0..self.mr_count]) |slot| {
            const rc = c.ibv_shim_dereg_mr(slot.mr);
            root.noteRelease(rc);
            refused = refused or rc != 0;
        }
        // The device may still write into a region it did not release: those pages are kept, never reused.
        if (refused) _ = root.shared().pinned_bytes.fetchAdd(self.num_bytes, .monotonic) else std.c.free(self.data);
        self.* = undefined;
    }

    pub fn registerPd(self: *SharedBuffer, pd: *c.ibv_shim_pd) !void {
        for (self.mrs[0..self.mr_count]) |slot| {
            if (slot.pd == pd) return;
        }
        if (self.mr_count >= MAX_PEERS) return error.JacclTooManyPds;
        var info: c.ibv_shim_mr_info = undefined;
        const mr = c.ibv_shim_reg_mr(pd, self.data, self.num_bytes, &info) orelse return error.JacclRegMrFailed;
        self.mrs[self.mr_count] = .{ .pd = pd, .mr = mr, .lkey = info.lkey };
        self.mr_count += 1;
    }

    pub fn lkeyFor(self: *const SharedBuffer, pd: *const c.ibv_shim_pd) u32 {
        for (self.mrs[0..self.mr_count]) |slot| {
            if (slot.pd == pd) return slot.lkey;
        }
        unreachable;
    }
};

pub const Connection = struct {
    ready_received: usize = 0,
    next_ready_offset: usize = 0,
    ctx: ?*c.ibv_shim_context = null,
    pd: ?*c.ibv_shim_pd = null,
    cq: ?*c.ibv_shim_cq = null,
    qp: ?*c.ibv_shim_qp = null,
    src: c.ibv_shim_dest = std.mem.zeroes(c.ibv_shim_dest),
    has_src: bool = false,
    failure: ?*FailureState = null,
    timeout_ns: i64 = DEFAULT_COLLECTIVE_TIMEOUT_NS,
    allow_idle_wait: bool = false,
    peer_closed_fn: ?*const fn (ctx: *const anyopaque) bool = null,
    peer_closed_ctx: ?*const anyopaque = null,
    qp_in_error_fn: ?*const fn (ctx: *const anyopaque) bool = null,
    qp_in_error_ctx: ?*const anyopaque = null,
    last_ok_ns: i64 = 0,
    empty_polls: u64 = 0,
    stall_start_ns: i64 = 0,
    last_query_ns: i64 = 0,
    /// Current sleep of an idle wait; 0 while it still polls without sleeping.
    idle_sleep_ns: u32 = 0,
    recv_pool: [RECV_POOL]SharedBuffer = undefined,
    recv_pool_len: usize = 0,
    wide_recv_pool: [WIDE_PIPELINE]SharedBuffer = undefined,
    wide_recv_pool_len: usize = 0,
    wide_recv_buf_bytes: usize = 0,
    arrived: [RECV_POOL]ArrivedRecv = undefined,
    arrived_head: usize = 0,
    arrived_len: usize = 0,
    pending_sends: usize = 0,
    peer_rank: u32 = std.math.maxInt(u32),
    wire_idx: u16 = 0,

    pub fn openDeviceByName(name: []const u8) !Connection {
        if (c.ibv_shim_init() != 0) return error.JacclRdmaUnavailable;
        var num_devs: c_int = 0;
        const list = c.ibv_shim_get_device_list(&num_devs) orelse return error.JacclRdmaUnavailable;
        defer c.ibv_shim_free_device_list(list);

        var i: usize = 0;
        const n: usize = @intCast(@max(num_devs, 0));
        while (i < n) : (i += 1) {
            const dev = list[i] orelse continue;
            const dname_c = c.ibv_shim_get_device_name(dev) orelse continue;
            const dname = std.mem.span(dname_c);
            if (std.mem.eql(u8, dname, name)) {
                const ctx = c.ibv_shim_open_device(dev) orelse return error.JacclDeviceOpenFailed;
                return .{ .ctx = ctx };
            }
        }
        return error.JacclDeviceNotFound;
    }

    pub fn releaseQueue(self: *Connection) void {
        if (self.qp) |qp| {
            root.noteRelease(c.ibv_shim_destroy_qp(qp));
            self.qp = null;
        }
        if (self.cq) |cq| {
            root.noteRelease(c.ibv_shim_destroy_cq(cq));
            self.cq = null;
        }
        for (self.wide_recv_pool[0..self.wide_recv_pool_len]) |*b| b.deinit();
        self.wide_recv_pool_len = 0;
        self.wide_recv_buf_bytes = 0;
        for (self.recv_pool[0..self.recv_pool_len]) |*b| b.deinit();
        self.recv_pool_len = 0;
    }

    pub fn deinit(self: *Connection) void {
        self.releaseQueue();
        if (self.pd) |pd| root.noteRelease(c.ibv_shim_dealloc_pd(pd));
        if (self.ctx) |ctx| root.noteRelease(c.ibv_shim_close_device(ctx));
        self.* = .{};
    }

    pub fn allocPdCqQp(self: *Connection) !void {
        const ctx = self.ctx orelse return;
        self.pd = c.ibv_shim_alloc_pd(ctx) orelse return error.JacclAllocPdFailed;
        try self.allocCqQp();
    }

    pub fn allocCqQp(self: *Connection) !void {
        const ctx = self.ctx.?;
        self.cq = c.ibv_shim_create_cq(ctx, @intCast(MAX_SEND_WR + MAX_RECV_WR)) orelse return error.JacclCreateCqFailed;
        self.qp = c.ibv_shim_create_qp(ctx, self.pd.?, self.cq.?, MAX_SEND_WR, MAX_RECV_WR) orelse return error.JacclCreateQpFailed;
    }

    pub fn allocRecvPool(self: *Connection) !void {
        const pd = self.pd orelse return;
        if (self.recv_pool_len == RECV_POOL) return;
        for (self.recv_pool_len..RECV_POOL) |i| {
            self.recv_pool[i] = try SharedBuffer.init(MAX_BUFFER_SIZE);
            errdefer self.recv_pool[i].deinit();
            try self.recv_pool[i].registerPd(pd);
            self.recv_pool_len += 1;
        }
    }

    pub fn ensureWideRecvPool(self: *Connection, buf_bytes: usize) !void {
        const pd = self.pd orelse return;
        if (self.wide_recv_pool_len == WIDE_PIPELINE and self.wide_recv_buf_bytes >= buf_bytes) return;
        for (self.wide_recv_pool[0..self.wide_recv_pool_len]) |*b| b.deinit();
        self.wide_recv_pool_len = 0;
        self.wide_recv_buf_bytes = 0;
        errdefer {
            for (self.wide_recv_pool[0..self.wide_recv_pool_len]) |*b| b.deinit();
            self.wide_recv_pool_len = 0;
            self.wide_recv_buf_bytes = 0;
        }
        for (0..WIDE_PIPELINE) |i| {
            self.wide_recv_pool[i] = try SharedBuffer.init(buf_bytes);
            errdefer self.wide_recv_pool[i].deinit();
            try self.wide_recv_pool[i].registerPd(pd);
            self.wide_recv_pool_len += 1;
        }
        self.wide_recv_buf_bytes = buf_bytes;
    }

    pub fn releaseWideRecvPool(self: *Connection) void {
        for (self.wide_recv_pool[0..self.wide_recv_pool_len]) |*b| b.deinit();
        self.wide_recv_pool_len = 0;
        self.wide_recv_buf_bytes = 0;
    }

    pub fn qpInit(self: *Connection) !void {
        const qp = self.qp orelse return;
        if (c.ibv_shim_qp_init(qp, 1) != 0) return error.JacclQpInitFailed;
    }

    pub fn resetStall(self: *Connection) void {
        self.empty_polls = 0;
        self.stall_start_ns = 0;
        self.idle_sleep_ns = 0;
    }

    fn peerLabel(self: *const Connection) i64 {
        return if (self.peer_rank == std.math.maxInt(u32)) -1 else @intCast(self.peer_rank);
    }

    fn claimFirstLog(self: *const Connection) bool {
        if (self.failure) |f| return f.claimFirstLog();
        return true;
    }

    fn checkFailureState(self: *const Connection) !void {
        if (self.failure) |f| {
            if (f.isCancelled()) return error.JacclCancelled;
            if (f.isFailed()) return error.JacclPeerFailed;
        }
    }

    /// Live QP health probe (test hook takes precedence over `ibv_shim_qp_in_error`).
    pub fn isQpInError(self: *const Connection) bool {
        if (self.qp_in_error_fn) |f| return f(self.qp_in_error_ctx.?);
        if (self.qp) |qp| return c.ibv_shim_qp_in_error(qp) == 1;
        return false;
    }

    /// Verifies that the connection's QP has not entered error state.
    /// Does NOT refresh `last_ok_ns`, so idle health polling never masks a subsequent pre-post check.
    pub fn checkQpHealth(self: *Connection, context: []const u8) !void {
        try self.checkFailureState();
        if (self.isQpInError()) {
            if (self.claimFirstLog()) {
                log.err("[jaccl] QP entered error state ({s}): peer={d} wire={d} qpn={d} pending_sends={d} arrived_len={d}\n", .{
                    context, self.peerLabel(), self.wire_idx, self.src.qpn, self.pending_sends, self.arrived_len,
                });
            }
            if (self.failure) |f| f.markFailed();
            return error.JacclQpErrorState;
        }
    }

    /// Zero-hot-path-overhead pre-post QP guard: skipped while completions arrived within
    /// `PRE_POST_QP_CHECK_IDLE_NS`, and queries live QP state before posting after any idle gap
    /// so macOS `libthunderboltrdma.dylib tbt_post_send` is never called on a torn-down QP.
    pub fn ensureQpHealthyForPost(self: *Connection, context: []const u8) !void {
        if (self.qp == null and self.qp_in_error_fn == null) return;
        const now = nowNs();
        if (self.last_ok_ns == 0 or now - self.last_ok_ns >= PRE_POST_QP_CHECK_IDLE_NS) {
            try self.checkQpHealth(context);
            self.last_ok_ns = now;
        }
    }

    pub fn postRecvBytes(self: *Connection, slot: usize, byte_len: usize) !void {
        try self.checkFailureState();
        try self.ensureQpHealthyForPost("post_recv");
        self.resetStall();
        const buf = &self.recv_pool[slot];
        if (byte_len > buf.num_bytes) return error.JacclRecvTooLarge;
        const lkey = buf.lkeyFor(self.pd.?);
        const rc = c.ibv_shim_post_recv(self.qp.?, WrId.recv(slot).toU64(), @intFromPtr(buf.data), @intCast(byte_len), lkey);
        if (rc != 0) {
            const err_no = std.c._errno().*;
            if (self.claimFirstLog()) {
                log.err("[jaccl] post_recv failed: peer={d} wire={d} slot={d} bytes={d} rc={d} errno={d}\n", .{
                    self.peerLabel(), self.wire_idx, slot, byte_len, rc, err_no,
                });
            }
            if (self.failure) |f| f.markFailed();
            return error.JacclPostRecvFailed;
        }
    }

    pub fn postWideRecvBytes(self: *Connection, slot: usize, byte_len: usize) !void {
        try self.checkFailureState();
        try self.ensureQpHealthyForPost("post_wide_recv");
        self.resetStall();
        if (slot >= self.wide_recv_pool_len) return error.JacclRecvTooLarge;
        const buf = &self.wide_recv_pool[slot];
        if (byte_len > buf.num_bytes) return error.JacclRecvTooLarge;
        const lkey = buf.lkeyFor(self.pd.?);
        const rc = c.ibv_shim_post_recv(self.qp.?, WrId.recv(slot).toU64(), @intFromPtr(buf.data), @intCast(byte_len), lkey);
        if (rc != 0) {
            const err_no = std.c._errno().*;
            if (self.claimFirstLog()) {
                log.err("[jaccl] post_wide_recv failed: peer={d} wire={d} slot={d} bytes={d} rc={d} errno={d}\n", .{
                    self.peerLabel(), self.wire_idx, slot, byte_len, rc, err_no,
                });
            }
            if (self.failure) |f| f.markFailed();
            return error.JacclPostRecvFailed;
        }
    }

    pub fn openReady(name: []const u8) !Connection {
        var cn = try Connection.openDeviceByName(name);
        errdefer cn.deinit();
        try cn.allocPdCqQp();
        try cn.allocRecvPool();
        try cn.qpInit();
        return cn;
    }

    comptime {
        std.debug.assert(PIPELINE + 2 <= RECV_POOL and RECV_POOL <= 4);
    }

    pub const ready_bytes = common.READY_BYTES;
    pub const ready_recv_wr: u64 = @backingInt(WrKind.ready_recv);
    pub const ready_send_wr: u64 = @backingInt(WrKind.ready_send);

    pub fn nextReadyRecvOffset(offset: usize) usize {
        return offset ^ ready_bytes;
    }

    // FIFO on the UC queue: credit, up to PIPELINE payloads, next credit. The two credit receives and
    // the immutable credit send have disjoint regions in the last registered buffer.
    pub fn postReadyRecv(self: *Connection) !void {
        try self.checkFailureState();
        try self.ensureQpHealthyForPost("post_ready_recv");
        self.resetStall();
        const buf = &self.recv_pool[RECV_POOL - 1];
        const rc = c.ibv_shim_post_recv(self.qp.?, WrId.readyRecv().toU64(), @intFromPtr(buf.data + self.next_ready_offset), ready_bytes, buf.lkeyFor(self.pd.?));
        if (rc != 0) {
            const err_no = std.c._errno().*;
            if (self.claimFirstLog()) {
                log.err("[jaccl] post_ready_recv failed: peer={d} wire={d} rc={d} errno={d}\n", .{
                    self.peerLabel(), self.wire_idx, rc, err_no,
                });
            }
            if (self.failure) |f| f.markFailed();
            return error.JacclPostRecvFailed;
        }
        self.next_ready_offset = nextReadyRecvOffset(self.next_ready_offset);
    }

    pub fn announceReady(self: *Connection) !void {
        try self.checkFailureState();
        try self.postReadyRecv();
        try self.checkFailureState();
        try self.ensureQpHealthyForPost("announce_ready");
        const buf = &self.recv_pool[RECV_POOL - 1];
        const rc = c.ibv_shim_post_send(self.qp.?, WrId.readySend().toU64(), @intFromPtr(buf.data + 2 * ready_bytes), ready_bytes, buf.lkeyFor(self.pd.?));
        if (rc != 0) {
            const err_no = std.c._errno().*;
            if (self.claimFirstLog()) {
                log.err("[jaccl] announce_ready post_send failed: peer={d} wire={d} rc={d} errno={d}\n", .{
                    self.peerLabel(), self.wire_idx, rc, err_no,
                });
            }
            if (self.failure) |f| f.markFailed();
            return error.JacclPostSendFailed;
        }
    }

    pub fn awaitReady(self: *Connection, done: ?*[PIPELINE]usize) !void {
        if (self.ready_received == 0) self.resetStall();
        while (self.ready_received == 0) _ = try self.pollEvents(done);
        self.ready_received -= 1;
    }

    pub fn queryDest(self: *Connection) !c.ibv_shim_dest {
        const ctx = self.ctx orelse return std.mem.zeroes(c.ibv_shim_dest);
        const qp = self.qp orelse return std.mem.zeroes(c.ibv_shim_dest);
        if (!self.has_src) {
            if (c.ibv_shim_query_dest(ctx, qp, 1, 7, &self.src) != 0) return error.JacclQueryDestFailed;
            self.has_src = true;
        }
        return self.src;
    }

    pub fn qpRtrRts(self: *Connection, dst: *const c.ibv_shim_dest) !void {
        const qp = self.qp orelse return;
        if (!self.has_src) _ = try self.queryDest();
        if (c.ibv_shim_qp_rtr(qp, dst, 1, self.src.sgid_index) != 0) return error.JacclQpRtrFailed;
        if (c.ibv_shim_qp_rts(qp, self.src.psn) != 0) return error.JacclQpRtsFailed;
        self.last_ok_ns = nowNs();
    }

    pub fn postSendBytes(self: *Connection, buf: *const SharedBuffer, byte_len: usize, wr_id: u64) !void {
        try self.checkFailureState();
        try self.ensureQpHealthyForPost("post_send");
        self.resetStall();
        if (byte_len > buf.num_bytes) return error.JacclSendTooLarge;
        const lkey = buf.lkeyFor(self.pd.?);
        const rc = c.ibv_shim_post_send(self.qp.?, wr_id, @intFromPtr(buf.data), @intCast(byte_len), lkey);
        if (rc != 0) {
            const err_no = std.c._errno().*;
            if (self.claimFirstLog()) {
                log.err("[jaccl] post_send failed: peer={d} wire={d} bytes={d} wr_id=0x{x} rc={d} errno={d}\n", .{
                    self.peerLabel(), self.wire_idx, byte_len, wr_id, rc, err_no,
                });
            }
            if (self.failure) |f| f.markFailed();
            return error.JacclPostSendFailed;
        }
        self.pending_sends += 1;
    }

    pub fn postSend(self: *Connection, buf: *const SharedBuffer, wr_id: u64) !void {
        return self.postSendBytes(buf, buf.num_bytes, wr_id);
    }

    pub fn nowNs() i64 {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &ts);
        return @as(i64, @intCast(ts.sec)) * std.time.ns_per_s + @as(i64, @intCast(ts.nsec));
    }

    pub fn applyWc(self: *Connection, wc: c.ibv_shim_wc, send_buf_done: ?*[PIPELINE]usize) !void {
        if (wc.status != 0) {
            if (self.claimFirstLog()) {
                log.err("[jaccl] wc error: peer={d} wire={d} status={d} opcode={d} wr_id=0x{x} byte_len={d} qp_num={d} pending_sends={d} arrived_len={d}\n", .{
                    self.peerLabel(), self.wire_idx, wc.status, wc.opcode, wc.wr_id, wc.byte_len, wc.qp_num, self.pending_sends, self.arrived_len,
                });
            }
            if (self.failure) |f| f.markFailed();
            return error.JacclWcError;
        }
        const wr = WrId.fromU64(wc.wr_id);
        if (wr._pad != 0) return;
        switch (wr.kind) {
            .ready_recv => self.ready_received += 1,
            .ready_send => {},
            .send => {
                if (self.pending_sends == 0) return error.JacclUnexpectedSendWc;
                if (send_buf_done) |done| {
                    const b: usize = wr.slot;
                    if (b >= PIPELINE) return error.JacclUnexpectedSendWc;
                    self.pending_sends -= 1;
                    done[b] += 1;
                } else {
                    self.pending_sends -= 1;
                }
            },
            .recv => {
                if (self.arrived_len >= RECV_POOL) return error.JacclRecvQueueOverflow;
                const tail = (self.arrived_head + self.arrived_len) % RECV_POOL;
                self.arrived[tail] = .{
                    .slot = wr.peer,
                    .byte_len = wc.byte_len,
                };
                self.arrived_len += 1;
            },
            _ => {},
        }
    }

    pub fn pollEvents(self: *Connection, send_buf_done: ?*[PIPELINE]usize) !usize {
        try self.checkFailureState();
        if (self.cq) |cq| {
            var wcs: [64]c.ibv_shim_wc = undefined;
            const n_raw = c.ibv_shim_poll_cq(cq, @intCast(wcs.len), &wcs);
            if (n_raw > 0) {
                const n: usize = @intCast(n_raw);
                for (wcs[0..n]) |wc| try self.applyWc(wc, send_buf_done);
                self.last_ok_ns = nowNs();
                self.resetStall();
                return n;
            } else if (n_raw < 0) {
                const err_no = std.c._errno().*;
                if (self.claimFirstLog()) {
                    log.err("[jaccl] poll_cq failed: peer={d} wire={d} rc={d} errno={d}\n", .{
                        self.peerLabel(), self.wire_idx, n_raw, err_no,
                    });
                }
                if (self.failure) |f| f.markFailed();
                return error.JacclPollFailed;
            }
        }
        try self.stalled(self.cq != null);
        return 0;
    }

    pub fn drainPendingSends(self: *Connection) !void {
        self.resetStall();
        while (self.pending_sends > 0) {
            _ = try self.pollEvents(null);
        }
    }

    /// One empty poll of a wait: its deadline, the peer checks and the pause before the next poll.
    pub fn stalled(self: *Connection, has_cq: bool) !void {
        self.empty_polls += 1;
        const short_timeout = self.timeout_ns > 0 and self.timeout_ns < STALL_QUERY_NS;
        const idle_sleeping = self.allow_idle_wait and self.idle_sleep_ns != 0;
        const check_every: u64 = if (!has_cq or short_timeout or idle_sleeping) 1 else STALL_CHECK_POLLS;
        if (self.empty_polls == check_every or (self.empty_polls > check_every and (self.empty_polls & (check_every - 1)) == 0)) {
            const now = nowNs();
            if (self.stall_start_ns == 0) {
                self.stall_start_ns = now;
                self.last_query_ns = now;
            } else {
                if (!self.allow_idle_wait and self.timeout_ns > 0 and now - self.stall_start_ns >= self.timeout_ns) {
                    const elapsed_ms = @divTrunc(now - self.stall_start_ns, std.time.ns_per_ms);
                    const timeout_ms = @divTrunc(self.timeout_ns, std.time.ns_per_ms);
                    if (self.claimFirstLog()) {
                        log.err("[jaccl] collective timeout: peer={d} wire={d} elapsed_ms={d} timeout_ms={d} pending_sends={d} arrived_len={d} ready_received={d}\n", .{
                            self.peerLabel(), self.wire_idx, elapsed_ms, timeout_ms, self.pending_sends, self.arrived_len, self.ready_received,
                        });
                    }
                    if (self.failure) |f| f.markTimedOut();
                    return error.JacclCollectiveTimeout;
                }
                if (now - self.last_query_ns >= STALL_QUERY_NS) {
                    self.last_query_ns = now;
                    if (self.isQpInError()) {
                        const elapsed_ms = @divTrunc(now - self.stall_start_ns, std.time.ns_per_ms);
                        if (self.claimFirstLog()) {
                            log.err("[jaccl] QP entered error state: peer={d} wire={d} qpn={d} elapsed_ms={d} idle_wait={} pending_sends={d} arrived_len={d}\n", .{
                                self.peerLabel(), self.wire_idx, self.src.qpn, elapsed_ms, self.allow_idle_wait, self.pending_sends, self.arrived_len,
                            });
                        }
                        if (self.failure) |f| f.markFailed();
                        return error.JacclQpErrorState;
                    }
                    if (self.peer_closed_fn) |closed_fn| {
                        if (closed_fn(self.peer_closed_ctx.?)) {
                            const elapsed_ms = @divTrunc(now - self.stall_start_ns, std.time.ns_per_ms);
                            if (self.claimFirstLog()) {
                                log.err("[jaccl] TCP side-channel closed by peer: peer={d} wire={d} elapsed_ms={d} idle_wait={}\n", .{
                                    self.peerLabel(), self.wire_idx, elapsed_ms, self.allow_idle_wait,
                                });
                            }
                            if (self.failure) |f| f.markFailed();
                            return error.JacclTcpClosed;
                        }
                    }
                }
            }
            if (self.allow_idle_wait) {
                // The shim has no completion channel to block on: an idle follower sleeps between polls instead,
                // so a cancel or the leader's next message waits at most one sleep.
                if (now - self.stall_start_ns >= IDLE_SPIN_NS) {
                    self.idle_sleep_ns = if (self.idle_sleep_ns == 0) IDLE_SLEEP_MIN_NS else @min(self.idle_sleep_ns * 2, IDLE_SLEEP_MAX_NS);
                    var req: std.c.timespec = .{ .sec = 0, .nsec = self.idle_sleep_ns };
                    _ = std.c.nanosleep(&req, null);
                }
            } else if (!has_cq or self.empty_polls >= STALL_CHECK_POLLS * 256) {
                var req: std.c.timespec = .{ .sec = 0, .nsec = 50 * std.time.ns_per_us };
                _ = std.c.nanosleep(&req, null);
            }
        }
    }

    pub fn popArrived(self: *Connection) ?ArrivedRecv {
        if (self.arrived_len == 0) return null;
        const item = self.arrived[self.arrived_head];
        self.arrived_head = (self.arrived_head + 1) % RECV_POOL;
        self.arrived_len -= 1;
        return item;
    }
};
