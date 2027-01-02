//! Sushi cache transfer over the mlx-serve uc_ring_v1 protocol.
// The native adapter and loopback transport are adapted from mlx-serve.
// MIT License
//
// Copyright (c) 2026 David Dalcu
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

const std = @import("std");
const builtin = @import("builtin");
const io_util = @import("io_util.zig");
const transfer = @import("cache_transfer.zig");
const has_real_rdma = builtin.os.tag == .macos;
pub const protocol_id = "uc_ring_v1";
pub const prefix = "/v1/cache/rdma/";
pub fn nativeTransport() Transport {
    var transport = real_transport;
    if (comptime has_real_rdma) transport.qp_ring_bytes = msv_rdma_ring_bytes();
    return transport;
}
pub const CEndpoint = extern struct {
    gid: [16]u8 = @splat(0),
    qpn: u32 = 0,
    psn: u32 = 0,
    lid: u16 = 0,
    gid_index: u8 = 0,
    active_mtu: u8 = 0,
};

const CDev = opaque {};
const CQp = opaque {};

extern fn msv_rdma_ring_bytes() callconv(.c) usize;
extern fn msv_rdma_available() callconv(.c) c_int;
extern fn msv_rdma_list_devices(out: [*][64]u8, cap: usize) callconv(.c) c_int;
extern fn msv_rdma_dev_open(dev_name: [*:0]const u8, err_buf: ?[*]u8, err_cap: usize) callconv(.c) ?*CDev;
extern fn msv_rdma_dev_close(dev: *CDev) callconv(.c) void;
extern fn msv_rdma_qp_create(dev: *CDev, psn: u32, is_sender: c_int, local_out: *CEndpoint, err_buf: ?[*]u8, err_cap: usize) callconv(.c) ?*CQp;
extern fn msv_rdma_qp_connect(qp: *CQp, peer_gid: *const [16]u8, peer_qpn: u32, peer_psn: u32, peer_lid: u16, err_buf: ?[*]u8, err_cap: usize) callconv(.c) c_int;
extern fn msv_rdma_qp_destroy(qp: *CQp) callconv(.c) void;
extern fn msv_rdma_serve_offer(qp: *CQp, src_buf: *const anyopaque, len: u64, tid_16: *const [16]u8, stop_flag: *volatile c_int, timeout_ms: u64, err_buf: ?[*]u8, err_cap: usize) callconv(.c) c_int;
extern fn msv_rdma_pull_offer(qp: *CQp, dst_buf: *anyopaque, len: u64, tid_16: *const [16]u8, stop_flag: *volatile c_int, timeout_ms: u64, err_buf: ?[*]u8, err_cap: usize) callconv(.c) c_int;

// ── Pluggable Transport VTable (Real IBVerbs + Loopback test transport) ──────

pub const ServeStatus = enum(u8) { ok, cancelled, timeout, io_error };
pub const ReadStatus = enum(u8) { ok, timeout, io_error };

pub const Transport = struct {
    qp_ring_bytes: usize = 0,
    ctx: *anyopaque,
    available: *const fn (ctx: *anyopaque) callconv(.c) bool,
    list_devices: *const fn (ctx: *anyopaque, out_ptr: [*][64]u8, out_len: usize) callconv(.c) usize,
    dev_open: *const fn (ctx: *anyopaque, dev_name_ptr: [*]const u8, dev_name_len: usize, err_ptr: [*]u8, err_len: usize) callconv(.c) ?*anyopaque,
    dev_close: *const fn (ctx: *anyopaque, dev: *anyopaque) callconv(.c) void,
    qp_create: *const fn (ctx: *anyopaque, dev: *anyopaque, psn: u32, is_sender: bool, local_out: *CEndpoint, err_ptr: [*]u8, err_len: usize) callconv(.c) ?*anyopaque,
    qp_connect: *const fn (ctx: *anyopaque, qp: *anyopaque, peer_gid: *const [16]u8, peer_qpn: u32, peer_psn: u32, peer_lid: u16, err_ptr: [*]u8, err_len: usize) callconv(.c) bool,
    qp_destroy: *const fn (ctx: *anyopaque, qp: *anyopaque) callconv(.c) void,
    serve_offer: *const fn (ctx: *anyopaque, qp: *anyopaque, src_ptr: [*]const u8, src_len: usize, tid_16: *const [16]u8, stop_flag: *std.atomic.Value(c_int), timeout_ms: u64, err_ptr: [*]u8, err_len: usize) callconv(.c) ServeStatus,
    pull_offer: *const fn (ctx: *anyopaque, qp: *anyopaque, dst_ptr: [*]u8, dst_len: usize, tid_16: *const [16]u8, stop_flag: *std.atomic.Value(c_int), timeout_ms: u64, err_ptr: [*]u8, err_len: usize) callconv(.c) ReadStatus,
};

var real_transport_dummy: u8 = 0;

const real_transport: Transport = .{
    .ctx = &real_transport_dummy,
    .available = realAvailable,
    .list_devices = realListDevices,
    .dev_open = realDevOpen,
    .dev_close = realDevClose,
    .qp_create = realQpCreate,
    .qp_connect = realQpConnect,
    .qp_destroy = realQpDestroy,
    .serve_offer = realServeOffer,
    .pull_offer = realPullOffer,
};

fn reportNativeFailure(comptime operation: []const u8, err_buf: []const u8) void {
    const detail = std.mem.sliceTo(err_buf, 0);
    if (detail.len > 0) @import("log.zig").warn("[cache-rdma] " ++ operation ++ " failed: {s}\n", .{detail});
}

fn realAvailable(_: *anyopaque) callconv(.c) bool {
    if (comptime !has_real_rdma) return false;
    return msv_rdma_available() != 0;
}

fn realListDevices(_: *anyopaque, out_ptr: [*][64]u8, out_len: usize) callconv(.c) usize {
    if (comptime !has_real_rdma) return 0;
    if (out_len == 0) return 0;
    const n = msv_rdma_list_devices(out_ptr, out_len);
    return if (n > 0) @min(@as(usize, @intCast(n)), out_len) else 0;
}

fn realDevOpen(_: *anyopaque, dev_name_ptr: [*]const u8, dev_name_len: usize, err_ptr: [*]u8, err_len: usize) callconv(.c) ?*anyopaque {
    if (comptime !has_real_rdma) return null;
    const dev_name = dev_name_ptr[0..dev_name_len];
    const err_buf = err_ptr[0..err_len];
    var name_z: [64]u8 = undefined;
    if (dev_name.len == 0 or dev_name.len >= name_z.len) {
        _ = std.fmt.bufPrint(err_buf, "invalid rdma device name\x00", .{}) catch {};
        return null;
    }
    @memcpy(name_z[0..dev_name.len], dev_name);
    name_z[dev_name.len] = 0;
    const d = msv_rdma_dev_open(@ptrCast(&name_z), err_buf.ptr, err_buf.len) orelse {
        reportNativeFailure("open device", err_buf);
        return null;
    };
    return @ptrCast(d);
}

fn realDevClose(_: *anyopaque, dev: *anyopaque) callconv(.c) void {
    if (comptime !has_real_rdma) return;
    msv_rdma_dev_close(@ptrCast(@alignCast(dev)));
}

fn realQpCreate(_: *anyopaque, dev: *anyopaque, psn: u32, is_sender: bool, local_out: *CEndpoint, err_ptr: [*]u8, err_len: usize) callconv(.c) ?*anyopaque {
    if (comptime !has_real_rdma) return null;
    const err_buf = err_ptr[0..err_len];
    const q = msv_rdma_qp_create(
        @ptrCast(@alignCast(dev)),
        psn,
        if (is_sender) 1 else 0,
        local_out,
        err_buf.ptr,
        err_buf.len,
    ) orelse {
        reportNativeFailure("create QP", err_buf);
        return null;
    };
    return @ptrCast(q);
}

fn realQpConnect(_: *anyopaque, qp: *anyopaque, peer_gid: *const [16]u8, peer_qpn: u32, peer_psn: u32, peer_lid: u16, err_ptr: [*]u8, err_len: usize) callconv(.c) bool {
    if (comptime !has_real_rdma) return false;
    const err_buf = err_ptr[0..err_len];
    const rc = msv_rdma_qp_connect(@ptrCast(@alignCast(qp)), peer_gid, peer_qpn, peer_psn, peer_lid, err_buf.ptr, err_buf.len);
    if (rc != 0) reportNativeFailure("connect QP", err_buf);
    return rc == 0;
}

fn realQpDestroy(_: *anyopaque, qp: *anyopaque) callconv(.c) void {
    if (comptime !has_real_rdma) return;
    msv_rdma_qp_destroy(@ptrCast(@alignCast(qp)));
}

fn realServeOffer(
    _: *anyopaque,
    qp: *anyopaque,
    src_ptr: [*]const u8,
    src_len: usize,
    tid_16: *const [16]u8,
    stop_flag: *std.atomic.Value(c_int),
    timeout_ms: u64,
    err_ptr: [*]u8,
    err_len: usize,
) callconv(.c) ServeStatus {
    if (comptime !has_real_rdma) return .io_error;
    const err_buf = err_ptr[0..err_len];
    const rc = msv_rdma_serve_offer(
        @ptrCast(@alignCast(qp)),
        src_ptr,
        src_len,
        tid_16,
        @ptrCast(&stop_flag.raw),
        timeout_ms,
        err_buf.ptr,
        err_buf.len,
    );
    if (rc < 0 and !(rc == -1 and stop_flag.load(.acquire) != 0)) reportNativeFailure("serve offer", err_buf);
    return switch (rc) {
        0 => .ok,
        1 => .cancelled,
        -1 => .timeout,
        else => .io_error,
    };
}

fn realPullOffer(
    _: *anyopaque,
    qp: *anyopaque,
    dst_ptr: [*]u8,
    dst_len: usize,
    tid_16: *const [16]u8,
    stop_flag: *std.atomic.Value(c_int),
    timeout_ms: u64,
    err_ptr: [*]u8,
    err_len: usize,
) callconv(.c) ReadStatus {
    if (comptime !has_real_rdma) return .io_error;
    const err_buf = err_ptr[0..err_len];
    const rc = msv_rdma_pull_offer(
        @ptrCast(@alignCast(qp)),
        dst_ptr,
        dst_len,
        tid_16,
        @ptrCast(&stop_flag.raw),
        timeout_ms,
        err_buf.ptr,
        err_buf.len,
    );
    if (rc < 0 and !(rc == -1 and stop_flag.load(.acquire) != 0)) reportNativeFailure("pull offer", err_buf);
    return switch (rc) {
        0 => .ok,
        -1 => .timeout,
        else => .io_error,
    };
}

const Allocator = std.mem.Allocator;
const Response = transfer.Response;
const Request = transfer.Request;
const Service = transfer.Service;
const Stop = std.atomic.Value(c_int);
const Role = enum { sender, receiver };

fn nowMs(io: *const std.Io) callconv(.c) i64 {
    return std.Io.Clock.awake.now(io_util.local(io.*)).toMilliseconds();
}

const Link = struct {
    id: u64,
    peer: []const u8,
    device: []const u8,
    role: Role,
    dev: *anyopaque,
    qp: *anyopaque,
    local: CEndpoint,
    remote: ?CEndpoint = null,
    ring_lease: transfer.Lease,
    pulling_id: ?[16]u8 = null,
    stop: Stop = .init(0),
};

const ReleaseResult = enum { missing, released, quarantined };

const Offer = struct {
    id: [16]u8,
    text: [32]u8,
    link: ?*Link,
    envelope: Response,
    expires: i64,
    worker: ?std.Thread = null,
    joining: bool = false,
    quarantined: bool = false,
    stop: Stop = .init(0),
    result: ?ServeStatus = null,

    fn serve(o: *Offer, t: Transport, qp: *anyopaque, duration: u64) void {
        var detail: [256]u8 = @splat(0);
        o.result = t.serve_offer(t.ctx, qp, o.envelope.body.ptr, o.envelope.body.len, &o.id, &o.stop, duration, &detail, detail.len);
    }

    fn start(o: *Offer, m: *Manager, io: std.Io) !void {
        const left = o.expires - m.clock_fn(&io);
        if (left <= 0) return error.CacheMiss;
        o.stop.store(0, .release);
        o.result = null;
        o.worker = try std.Thread.spawn(.{}, serve, .{ o, m.transport, o.link.?.qp, @as(u64, @intCast(left)) });
    }
};

const Receipt = struct { id: [16]u8, session: [32]u8 };

pub const Manager = struct {
    allocator: Allocator,
    transport: Transport,
    clock_fn: *const fn (*const std.Io) callconv(.c) i64 = nowMs,
    distributed_active: ?*const fn (*anyopaque) callconv(.c) bool = null,
    mu: std.Io.Mutex = .init,
    changed: std.Io.Condition = .init,
    links: std.ArrayList(*Link) = .empty,
    offers: std.ArrayList(*Offer) = .empty,
    consumed: [256]?Receipt = @splat(null),
    consumed_next: u8 = 0,
    draining: usize = 0,
    exporting: usize = 0,
    pulling: usize = 0,
    receiving_peak: u64 = 0,
    next_link_id: u64 = 1,

    pub fn init(a: Allocator, transport: Transport) Manager {
        return .{ .allocator = a, .transport = transport };
    }

    pub fn isAvailable(m: *const Manager) bool {
        return m.transport.available(m.transport.ctx);
    }

    pub fn activeOfferCount(m: *Manager, io: std.Io) usize {
        m.mu.lockUncancelable(io);
        defer m.mu.unlock(io);
        return m.offers.items.len;
    }

    pub fn activeQpCount(m: *Manager, io: std.Io) usize {
        m.mu.lockUncancelable(io);
        defer m.mu.unlock(io);
        return m.links.items.len;
    }

    fn linkFor(m: *Manager, peer: []const u8, device: []const u8, role: Role) ?*Link {
        for (m.links.items) |l| if (l.role == role and std.mem.eql(u8, l.peer, peer) and std.mem.eql(u8, l.device, device)) return l;
        return null;
    }

    fn open(m: *Manager, svc: *const Service, io: std.Io, peer: []const u8, device: []const u8, role: Role) !*Link {
        if (m.links.items.len >= 32) return error.Busy;
        const t = m.transport;
        var detail: [256]u8 = @splat(0);
        const dev = t.dev_open(t.ctx, device.ptr, device.len, &detail, detail.len) orelse return error.Unavailable;
        errdefer t.dev_close(t.ctx, dev);
        var local: CEndpoint = .{};
        var random: [4]u8 = undefined;
        io.random(&random);
        const psn = std.mem.readInt(u32, &random, .little) & 0xffffff;
        const lease = if (t.qp_ring_bytes > 0) try svc.reserve(t.qp_ring_bytes) else transfer.Lease{};
        errdefer lease.release();
        const qp = t.qp_create(t.ctx, dev, psn, role == .sender, &local, &detail, detail.len) orelse return error.Unavailable;
        errdefer t.qp_destroy(t.ctx, qp);
        const l = try m.allocator.create(Link);
        errdefer m.allocator.destroy(l);
        const name = try m.allocator.dupe(u8, device);
        errdefer m.allocator.free(name);
        const peer_copy = try m.allocator.dupe(u8, peer);
        errdefer m.allocator.free(peer_copy);
        const id = m.next_link_id;
        m.next_link_id +%= 1;
        l.* = .{ .id = id, .peer = peer_copy, .ring_lease = lease, .device = name, .role = role, .dev = dev, .qp = qp, .local = local };
        try m.links.append(m.allocator, l);
        return l;
    }

    fn offerById(m: *Manager, id: [16]u8) ?*Offer {
        for (m.offers.items) |o| if (std.mem.eql(u8, &o.id, &id)) return o;
        return null;
    }

    fn linkById(m: *Manager, id: u64) ?*Link {
        for (m.links.items) |l| if (l.id == id) return l;
        return null;
    }

    // Worker never takes `m.mu`; release it across the blocking thread join while keeping `o`
    // pinned in `m.offers` with `joining = true` so neither `o` nor its link's QP can be freed.
    fn joinOfferLocked(m: *Manager, io: std.Io, id: [16]u8) ?*Offer {
        const o = while (true) {
            const cur = m.offerById(id) orelse return null;
            if (!cur.joining) break cur;
            m.changed.waitUncancelable(io, &m.mu);
        };
        const t = o.worker orelse return o;
        o.stop.store(1, .release);
        o.worker = null;
        o.joining = true;
        m.mu.unlock(io);
        t.join();
        m.mu.lockUncancelable(io);
        o.joining = false;
        m.changed.broadcast(io);
        return o;
    }

    fn close(m: *Manager, io: std.Io, target: *Link) void {
        const link_id = target.id;
        while (true) {
            const l = m.linkById(link_id) orelse return;
            std.debug.assert(l.pulling_id == null);
            var joined_any = false;
            for (m.offers.items) |o| {
                if (o.link == l and (o.worker != null or o.joining)) {
                    _ = m.joinOfferLocked(io, o.id);
                    joined_any = true;
                    break;
                }
            }
            if (joined_any) continue;
            for (m.offers.items) |o| if (o.link == l) {
                o.link = null;
            };
            const idx = std.mem.findScalar(*Link, m.links.items, l).?;
            _ = m.links.swapRemove(idx);
            m.transport.qp_destroy(m.transport.ctx, l.qp);
            m.transport.dev_close(m.transport.ctx, l.dev);
            l.ring_lease.release();
            m.allocator.free(l.device);
            m.allocator.free(l.peer);
            m.allocator.destroy(l);
            return;
        }
    }

    fn pinned(m: *Manager, l: *Link) ?*Offer {
        for (m.offers.items) |o| if (o.link == l) return o;
        return null;
    }

    fn releaseById(m: *Manager, io: std.Io, id: [16]u8, quarantine: bool) ReleaseResult {
        const o = m.joinOfferLocked(io, id) orelse return .missing;
        const maybe_link = o.link;
        const close_link = if (maybe_link) |l|
            quarantine or l.remote == null or (o.result != null and o.result.? != .ok)
        else
            false;
        o.link = null;
        if (quarantine) {
            o.quarantined = true;
            if (close_link) m.close(io, maybe_link.?);
            return .quarantined;
        }
        const idx = std.mem.findScalar(*Offer, m.offers.items, o).?;
        _ = m.offers.swapRemove(idx);
        o.envelope.deinit(m.allocator);
        m.allocator.destroy(o);
        if (close_link) m.close(io, maybe_link.?);
        return .released;
    }

    fn sweep(m: *Manager, io: std.Io) usize {
        const now = m.clock_fn(&io);
        var removed: usize = 0;
        var i: usize = 0;
        while (i < m.offers.items.len) {
            const o = m.offers.items[i];
            if (o.expires <= now and !o.joining) {
                if (m.releaseById(io, o.id, false) == .released) {
                    removed += 1;
                    i = 0;
                } else {
                    i += 1;
                }
            } else {
                i += 1;
            }
        }
        return removed;
    }

    pub fn sweepExpired(m: *Manager, io: std.Io) usize {
        m.mu.lockUncancelable(io);
        defer m.mu.unlock(io);
        return m.sweep(io);
    }

    const Drain = struct { status: []const u8 = "quiesced", qps_closed: usize, offers_cleared: usize };
    pub fn quiesce(m: *Manager, io: std.Io) Drain {
        m.mu.lockUncancelable(io);
        defer m.mu.unlock(io);
        m.draining += 1;
        defer m.draining -= 1;
        const result: Drain = .{ .qps_closed = m.links.items.len, .offers_cleared = m.offers.items.len };
        for (m.links.items) |l| l.stop.store(1, .release);
        for (m.offers.items) |o| o.stop.store(1, .release);
        while (m.exporting > 0 or m.pulling > 0 or m.receiving_peak > 0) m.changed.waitUncancelable(io, &m.mu);
        while (m.offers.items.len > 0) _ = m.releaseById(io, m.offers.items[0].id, false);
        while (m.links.items.len > 0) m.close(io, m.links.items[0]);
        m.consumed = @splat(null);
        m.consumed_next = 0;
        return result;
    }

    pub fn deinit(m: *Manager, io: std.Io) void {
        _ = m.quiesce(io);
        m.offers.deinit(m.allocator);
        m.links.deinit(m.allocator);
    }
};

fn bad(a: Allocator, status: u16, reason: []const u8) !Response {
    return transfer.json(a, status, .{ .@"error" = .{ .reason = reason, .message = reason } });
}

fn fail(a: Allocator, err: anyerror) !Response {
    return switch (err) {
        error.Malformed => bad(a, 400, "bad_request"),
        error.BadOffer => bad(a, 400, "bad_offer"),
        error.Busy => bad(a, 503, "rdma_busy"),
        error.Unavailable => bad(a, 503, "rdma_unavailable"),
        error.QpReset => bad(a, 409, "qp_reset"),
        error.VersionMismatch => bad(a, 409, "version_mismatch"),
        error.CacheMiss => bad(a, 404, "cache_miss"),
        error.Duplicate => bad(a, 409, "duplicate"),
        error.TimedOut => bad(a, 504, "rdma_timeout"),
        error.ReadFailed => bad(a, 500, "rdma_read_failed"),
        else => transfer.failure(a, err),
    };
}

fn ident(s: []const u8) bool {
    if (s.len == 0 or s.len >= 64) return false;
    for (s) |c| if (!std.ascii.isAlphanumeric(c) and std.mem.findScalar(u8, "_-.:", c) == null) return false;
    return true;
}

fn parse(comptime T: type, a: Allocator, body: []const u8) !std.json.Parsed(T) {
    return std.json.parseFromSlice(T, a, body, .{ .ignore_unknown_fields = true }) catch return error.Malformed;
}

fn endpointReply(a: Allocator, l: *Link) !Response {
    const hex = std.fmt.bytesToHex(l.local.gid, .lower);
    return transfer.json(a, 200, .{ .status = @as([]const u8, if (l.remote == null) "init" else "ready"), .rdma_dev = l.device, .gid = @as([]const u8, &hex), .qpn = l.local.qpn, .psn = l.local.psn });
}

fn parseGid(text: []const u8) ![16]u8 {
    var compact: [32]u8 = undefined;
    var n: usize = 0;
    for (text) |c| {
        if (c == ':') continue;
        if (n == compact.len) return error.Malformed;
        compact[n] = c;
        n += 1;
    }
    if (n != compact.len) return error.Malformed;
    var bytes: [16]u8 = undefined;
    _ = std.fmt.hexToBytes(&bytes, &compact) catch return error.Malformed;
    return bytes;
}

const OfferRequest = struct { session_key: []const u8, peer_id: []const u8, rdma_dev: []const u8, expires_ms: u64 = 35_000 };
fn handleOffer(m: *Manager, svc: *const Service, io: std.Io, a: Allocator, req: Request) !Response {
    const parsed = try parse(OfferRequest, a, req.body);
    defer parsed.deinit();
    const p = parsed.value;
    if (!ident(p.peer_id) or !ident(p.rdma_dev) or p.session_key.len == 0 or p.expires_ms == 0) return error.Malformed;
    const ttl = std.math.clamp(p.expires_ms, 1000, 300_000);
    {
        m.mu.lockUncancelable(io);
        defer m.mu.unlock(io);
        _ = m.sweep(io);
        if (m.draining != 0) return error.Unavailable;
        if (m.offers.items.len + m.exporting >= 32) return error.Busy;
        if (m.linkFor(p.peer_id, p.rdma_dev, .sender)) |l| if (m.pinned(l) != null) return error.Busy;
        m.exporting += 1;
    }
    defer {
        m.mu.lockUncancelable(io);
        m.exporting -= 1;
        m.changed.broadcast(io);
        m.mu.unlock(io);
    }
    var export_req = req;
    export_req.path = "/v1/cache/export";
    export_req.body = try std.json.Stringify.valueAlloc(a, .{ .session_key = p.session_key, .deadline_ms = ttl }, .{});
    defer a.free(export_req.body);
    var exp = try svc.handleHttpExport(m.allocator, export_req);
    var body_owned = true;
    defer if (body_owned) exp.deinit(m.allocator);
    if (exp.status != 200) {
        var res = exp;
        res.body = try a.dupe(u8, exp.body);
        return res;
    }
    m.mu.lockUncancelable(io);
    defer m.mu.unlock(io);
    if (m.draining != 0) return error.Unavailable;
    const existing = m.linkFor(p.peer_id, p.rdma_dev, .sender);
    const opened_new = existing == null;
    const l = existing orelse try m.open(svc, io, p.peer_id, p.rdma_dev, .sender);
    errdefer if (opened_new) m.close(io, l);
    if (m.pinned(l) != null) return error.Busy;
    try m.offers.ensureUnusedCapacity(m.allocator, 1);
    const o = try m.allocator.create(Offer);
    errdefer m.allocator.destroy(o);
    var id: [16]u8 = undefined;
    io.random(&id);
    o.* = .{ .link = l, .envelope = exp, .id = id, .text = std.fmt.bytesToHex(id, .lower), .expires = m.clock_fn(&io) +| @as(i64, @intCast(ttl)) };
    const hex = std.fmt.bytesToHex(l.local.gid, .lower);
    var res = try transfer.json(a, 200, .{
        .transfer_id = @as([]const u8, &o.text),
        .server_version = svc.version,
        .byte_len = exp.body.len,
        .import_peak = @max(exp.body.len, exp.import_peak orelse 0),
        .token_count = exp.token_count,
        .rdma_dev = p.rdma_dev,
        .qp_mode = @as([]const u8, if (l.remote != null) "persistent" else "accept"),
        .gid = @as([]const u8, &hex),
        .qpn = l.local.qpn,
        .psn = l.local.psn,
        .regions = .{.{ .addr = 0, .rkey = 0, .len = exp.body.len }},
        .expires_ms = ttl,
    });
    errdefer res.deinit(a);
    if (l.remote != null) try o.start(m, io);
    m.offers.appendAssumeCapacity(o);
    body_owned = false;
    return res;
}

const AcceptRequest = struct {
    peer_id: []const u8,
    rdma_dev: []const u8,
    reset: bool = false,
    transfer_id: ?[]const u8 = null,
    peer_gid: ?[]const u8 = null,
    peer_qpn: ?u32 = null,
    peer_psn: ?u32 = null,
    peer_lid: ?u16 = null,
};

fn handleAccept(m: *Manager, svc: *const Service, io: std.Io, a: Allocator, req: Request) !Response {
    const parsed = try parse(AcceptRequest, a, req.body);
    defer parsed.deinit();
    const p = parsed.value;
    if (!ident(p.peer_id) or !ident(p.rdma_dev)) return error.Malformed;
    m.mu.lockUncancelable(io);
    defer m.mu.unlock(io);
    _ = m.sweep(io);
    if (m.draining != 0) return error.Unavailable;
    if (p.reset and p.peer_gid == null and p.peer_qpn == null) {
        try svc.readyForExport();
        var offer_id: ?[16]u8 = null;
        if (m.linkFor(p.peer_id, p.rdma_dev, .sender)) |old| {
            if (m.pinned(old)) |o| offer_id = o.id;
            m.close(io, old);
        }
        if (m.draining != 0) return error.Unavailable;
        const l = m.linkFor(p.peer_id, p.rdma_dev, .sender) orelse m.open(svc, io, p.peer_id, p.rdma_dev, .sender) catch |err| {
            if (offer_id) |id| _ = m.releaseById(io, id, false);
            return err;
        };
        if (offer_id) |id| if (m.offerById(id)) |o| {
            if (!o.quarantined and o.link == null and m.pinned(l) == null) o.link = l;
        };
        return endpointReply(a, l);
    }
    const ep: CEndpoint = .{ .gid = try parseGid(p.peer_gid orelse return error.Malformed), .qpn = p.peer_qpn orelse return error.Malformed, .psn = (p.peer_psn orelse 7) & 0xffffff, .lid = p.peer_lid orelse 0 };
    const sender = !p.reset and p.transfer_id != null;
    if (sender) try svc.readyForExport() else try svc.ready();
    const l = blk: {
        if (sender) {
            const l = m.linkFor(p.peer_id, p.rdma_dev, .sender) orelse return error.QpReset;
            if (l.remote != null) return error.QpReset;
            const o = m.pinned(l) orelse return error.CacheMiss;
            if (!std.mem.eql(u8, &o.text, p.transfer_id.?)) return error.CacheMiss;
            break :blk l;
        }
        if (m.linkFor(p.peer_id, p.rdma_dev, .receiver)) |old| {
            if (old.pulling_id != null) return error.Busy;
            if (!p.reset and old.remote != null and std.meta.eql(old.remote.?, ep)) return endpointReply(a, old);
            m.close(io, old);
        }
        break :blk try m.open(svc, io, p.peer_id, p.rdma_dev, .receiver);
    };
    const pinned_id: ?[16]u8 = if (sender) m.pinned(l).?.id else null;
    var detail: [256]u8 = @splat(0);
    if (!m.transport.qp_connect(m.transport.ctx, l.qp, &ep.gid, ep.qpn, ep.psn, ep.lid, &detail, detail.len)) {
        m.close(io, l);
        if (pinned_id) |id| _ = m.releaseById(io, id, false);
        return error.Unavailable;
    }
    l.remote = ep;
    if (pinned_id) |id| if (m.offerById(id)) |o| o.start(m, io) catch |err| {
        m.close(io, l);
        _ = m.releaseById(io, id, false);
        return err;
    };
    return endpointReply(a, l);
}

const PullRequest = struct {
    transfer_id: []const u8,
    session_key: []const u8,
    peer_id: []const u8,
    rdma_dev: []const u8,
    deadline_ms: u64 = 30_000,
    offer: struct {
        transfer_id: []const u8,
        server_version: ?[]const u8 = null,
        byte_len: usize,
        import_peak: ?u64 = null,
        regions: []const struct { addr: u64, rkey: u32, len: u64 },
        gid: ?[]const u8 = null,
        qpn: ?u32 = null,
        psn: ?u32 = null,
    },
};

fn transferId(text: []const u8) [16]u8 {
    var raw: [16]u8 = undefined;
    if (text.len == 32) {
        if (std.fmt.hexToBytes(&raw, text)) |_| return raw else |_| {}
    }
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(text, &digest, .{});
    return digest[0..16].*;
}

fn handlePull(m: *Manager, svc: *const Service, io: std.Io, a: Allocator, req: Request) !Response {
    const parsed = try parse(PullRequest, a, req.body);
    defer parsed.deinit();
    const p = parsed.value;
    const offer = p.offer;
    if (!ident(p.peer_id) or !ident(p.rdma_dev) or p.session_key.len == 0 or p.transfer_id.len == 0 or p.transfer_id.len > 128 or p.deadline_ms == 0) return error.Malformed;
    if (!std.mem.eql(u8, p.transfer_id, offer.transfer_id)) return error.BadOffer;
    if (offer.server_version) |v| if (!std.mem.eql(u8, v, svc.version)) return error.VersionMismatch;
    if (offer.regions.len == 0 or offer.regions.len > 64 or offer.byte_len == 0 or offer.import_peak == 0) return error.BadOffer;
    var total: u64 = 0;
    for (offer.regions) |r| {
        if (r.len == 0) return error.BadOffer;
        total = std.math.add(u64, total, r.len) catch return error.BadOffer;
    }
    if (total != offer.byte_len) return error.BadOffer;
    const remote_gid = if (offer.gid) |g| try parseGid(g) else null;
    const peak = @max(offer.byte_len, offer.import_peak orelse 0);
    const id = transferId(p.transfer_id);
    var session: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(p.session_key, &session, .{});
    const started = m.clock_fn(&io);
    const timeout = @min(p.deadline_ms, 300_000);
    const deadline = started +| @as(i64, @intCast(timeout));
    const l = blk: {
        m.mu.lockUncancelable(io);
        defer m.mu.unlock(io);
        if (m.draining != 0) return error.Unavailable;
        const sum = std.math.add(u64, m.receiving_peak, peak) catch return bad(a, 400, "import_no_room");
        svc.admit(sum) catch |err| switch (err) {
            error.NoHeadroom, error.OutOfMemory, error.TooLarge, error.Overflow => return bad(a, 400, "import_no_room"),
            else => return err,
        };
        const l = m.linkFor(p.peer_id, p.rdma_dev, .receiver) orelse return error.QpReset;
        const ep = l.remote orelse return error.QpReset;
        if (offer.qpn) |qpn| if (qpn != ep.qpn) return error.QpReset;
        if (offer.psn) |psn| if (psn & 0xffffff != ep.psn) return error.QpReset;
        if (remote_gid) |g| if (!std.mem.eql(u8, &g, &ep.gid)) return error.QpReset;
        if (l.pulling_id != null) return error.Busy;
        for (m.links.items) |active| if (active.pulling_id) |other| {
            if (std.mem.eql(u8, &other, &id)) return error.Busy;
        };
        for (&m.consumed) |*prev| if (prev.*) |receipt| {
            if (std.mem.eql(u8, &receipt.id, &id)) {
                if (std.mem.eql(u8, &receipt.session, &session)) return error.Duplicate;
                return error.BadOffer;
            }
        };
        l.stop.store(0, .release);
        l.pulling_id = id;
        m.pulling += 1;
        m.receiving_peak = sum;
        break :blk l;
    };
    var broken = false;
    var committed = false;
    var held_peak: u64 = peak;
    defer {
        m.mu.lockUncancelable(io);
        l.pulling_id = null;
        m.pulling -= 1;
        if (committed) {
            m.consumed[m.consumed_next] = .{ .id = id, .session = session };
            m.consumed_next +%= 1;
        }
        m.receiving_peak -= held_peak;
        if (broken) m.close(io, l);
        m.changed.broadcast(io);
        m.mu.unlock(io);
    }
    const lease = svc.reserve(offer.byte_len) catch return bad(a, 400, "import_no_room");
    defer lease.release();
    {
        // `lease` now accounts for `offer.byte_len` inside `Service.budget`; drop the same bytes
        // from `receiving_peak` so concurrent pulls do not double-count them against headroom.
        m.mu.lockUncancelable(io);
        const leased_part = @min(held_peak, lease.bytes);
        m.receiving_peak -= leased_part;
        held_peak -= leased_part;
        m.mu.unlock(io);
    }
    const bytes = m.allocator.alloc(u8, offer.byte_len) catch return bad(a, 400, "import_no_room");
    defer m.allocator.free(bytes);
    var detail: [256]u8 = @splat(0);
    const remaining = deadline - m.clock_fn(&io);
    if (remaining <= 0) return error.TimedOut;
    switch (m.transport.pull_offer(m.transport.ctx, l.qp, bytes.ptr, bytes.len, &id, &l.stop, @intCast(remaining), &detail, detail.len)) {
        .ok => {},
        .timeout => {
            broken = true;
            return error.TimedOut;
        },
        .io_error => {
            broken = true;
            return error.ReadFailed;
        },
    }
    const received = m.clock_fn(&io);
    if (l.stop.load(.acquire) != 0) return error.Unavailable;
    if (received >= deadline) return error.TimedOut;
    var import_req = req;
    import_req.path = "/v1/cache/import";
    import_req.session_key = p.session_key;
    import_req.body = bytes;
    import_req.import_peak = peak;
    import_req.reserved_bytes = lease.bytes;
    import_req.deadline_ms = @intCast(deadline - received);
    var res = try svc.handleHttpImport(a, import_req);
    if (res.status != 200) return res;
    committed = true;
    const timed = transfer.json(a, 200, .{ .status = "imported", .bytes = bytes.len, .rdma_ms = received - started, .attach_ms = m.clock_fn(&io) - received }) catch return res;
    res.deinit(a);
    return timed;
}

const Route = enum { info, offer, accept, pull, delete, quiesce };
fn dispatch(m: *Manager, svc: *const Service, io: std.Io, a: Allocator, req: Request) !Response {
    if (svc.key == null) return bad(a, 404, "not_found");
    if (!svc.authorized(req)) return bad(a, 401, "unauthorized");
    var path_and_query = std.mem.splitScalar(u8, req.path, '?');
    const path = path_and_query.next().?;
    if (!std.mem.startsWith(u8, path, prefix)) return bad(a, 404, "not_found");
    const name = path[prefix.len..];
    const route: Route = if (std.mem.startsWith(u8, name, "offer/")) .delete else std.meta.stringToEnum(Route, name) orelse return bad(a, 404, "not_found");
    const method: []const u8 = switch (route) {
        .info => "GET",
        .delete => "DELETE",
        else => "POST",
    };
    if (!std.mem.eql(u8, req.method, method)) return bad(a, 405, "method_not_allowed");
    const distributed_active = if (m.distributed_active) |probe| probe(svc.ctx) else false;
    switch (route) {
        .info => {
            const available = m.isAvailable();
            var names: [16][64]u8 = @splat(@splat(0));
            var devices: [16][]const u8 = undefined;
            const count = if (available) @min(names.len, m.transport.list_devices(m.transport.ctx, &names, names.len)) else 0;
            for (names[0..count], 0..) |*n, i| devices[i] = std.mem.sliceTo(n, 0);
            return transfer.json(a, 200, .{ .available = available, .protocol = protocol_id, .distributed_active = distributed_active, .server_version = svc.version, .devices = devices[0..count] });
        },
        .quiesce => return transfer.json(a, 200, m.quiesce(io)),
        .delete => {
            if (!std.mem.startsWith(u8, name, "offer/")) return bad(a, 404, "not_found");
            var buffer: [128]u8 = undefined;
            const tid = percentDecodeSegment(&buffer, name["offer/".len..]) orelse return error.Malformed;
            if (tid.len == 0) return error.Malformed;
            var clean = false;
            var query = std.mem.splitScalar(u8, path_and_query.next() orelse "", '&');
            while (query.next()) |param| if (std.mem.startsWith(u8, param, "clean=")) {
                const v = param["clean=".len..];
                clean = std.mem.eql(u8, v, "1") or std.ascii.eqlIgnoreCase(v, "true");
                break;
            };
            m.mu.lockUncancelable(io);
            defer m.mu.unlock(io);
            _ = m.sweep(io);
            for (m.offers.items) |o| if (std.mem.eql(u8, tid, &o.text)) {
                const left = @max(0, o.expires - m.clock_fn(&io));
                return switch (m.releaseById(io, o.id, !clean)) {
                    .released => transfer.json(a, 200, .{ .status = "released" }),
                    .quarantined => transfer.json(a, 200, .{ .status = "quarantined", .remaining_ms = left }),
                    .missing => transfer.json(a, 200, .{ .status = "already_released" }),
                };
            };
            return transfer.json(a, 200, .{ .status = "already_released" });
        },
        else => {},
    }
    if (distributed_active) return bad(a, 503, "rdma_distributed_active");
    switch (route) {
        .offer => try svc.readyForExport(),
        .pull => try svc.ready(),
        .accept => {}, // handleAccept checks readyForExport (sender) vs ready (receiver)
        else => unreachable,
    }
    if (!m.isAvailable()) return error.Unavailable;
    return switch (route) {
        .offer => handleOffer(m, svc, io, a, req),
        .accept => handleAccept(m, svc, io, a, req),
        .pull => handlePull(m, svc, io, a, req),
        else => unreachable,
    };
}

pub fn handleRequest(m: *Manager, svc: *const Service, io: std.Io, a: Allocator, req: Request) !Response {
    return dispatch(m, svc, io, a, req) catch |err| fail(a, err);
}
fn percentDecodeSegment(out: []u8, raw: []const u8) ?[]const u8 {
    var i: usize = 0;
    var n: usize = 0;
    while (i < raw.len) {
        if (n >= out.len) return null;
        if (raw[i] == '%') {
            if (i + 2 >= raw.len) return null;
            const hi = std.fmt.charToDigit(raw[i + 1], 16) catch return null;
            const lo = std.fmt.charToDigit(raw[i + 2], 16) catch return null;
            out[n] = (hi << 4) | lo;
            n += 1;
            i += 3;
        } else {
            out[n] = raw[i];
            n += 1;
            i += 1;
        }
    }
    return out[0..n];
}

pub const LoopbackFabric = struct {
    const SLOT_IDLE: u32 = 0;
    const SLOT_ARMED: u32 = 1;
    const SLOT_COPYING: u32 = 2;
    const SLOT_DONE: u32 = 3;

    const FakeQp = struct {
        qpn: u32,
        psn: u32,
        gid: [16]u8,
        is_sender: bool,
        connected: bool = false,
        peer_qpn: u32 = 0,
        peer_psn: u32 = 0,
        peer_gid: [16]u8 = @splat(0),
        alive: bool = true,
        slot_state: std.atomic.Value(u32) = .init(SLOT_IDLE),
        armed_tid: [16]u8 = @splat(0),
        armed_ptr: ?[*]const u8 = null,
        armed_len: usize = 0,
    };
    const FakeDev = struct {
        gid: [16]u8,
    };

    allocator: std.mem.Allocator,
    next_qpn: u32 = 100,
    qps: std.ArrayList(*FakeQp) = .empty,
    devs: std.ArrayList(*FakeDev) = .empty,
    reads_completed: usize = 0,
    bytes_transferred: u64 = 0,
    inject_read_status: ReadStatus = .ok,

    pub fn init(allocator: std.mem.Allocator) LoopbackFabric {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *LoopbackFabric) void {
        for (self.qps.items) |q| self.allocator.destroy(q);
        for (self.devs.items) |d| self.allocator.destroy(d);
        self.qps.deinit(self.allocator);
        self.devs.deinit(self.allocator);
    }

    pub fn transport(self: *LoopbackFabric) Transport {
        return .{
            .ctx = self,
            .available = available,
            .list_devices = listDevices,
            .dev_open = devOpen,
            .dev_close = devClose,
            .qp_create = qpCreate,
            .qp_connect = qpConnect,
            .qp_destroy = qpDestroy,
            .serve_offer = serveOffer,
            .pull_offer = pullOffer,
        };
    }

    fn me(ctx: *anyopaque) *LoopbackFabric {
        return @ptrCast(@alignCast(ctx));
    }

    fn available(_: *anyopaque) callconv(.c) bool {
        return true;
    }

    fn listDevices(_: *anyopaque, out_ptr: [*][64]u8, out_len: usize) callconv(.c) usize {
        if (out_len == 0) return 0;
        const out = out_ptr[0..out_len];
        const name = "rdma_en2";
        @memset(&out[0], 0);
        @memcpy(out[0][0..name.len], name);
        return 1;
    }

    fn devOpen(ctx: *anyopaque, dev_name_ptr: [*]const u8, dev_name_len: usize, _: [*]u8, _: usize) callconv(.c) ?*anyopaque {
        const self = me(ctx);
        const dev_name = dev_name_ptr[0..dev_name_len];
        const d = self.allocator.create(FakeDev) catch return null;
        var gid: [16]u8 = @splat(0);
        gid[10] = 0xff;
        gid[11] = 0xff;
        gid[12] = 192;
        gid[13] = 0;
        gid[14] = 2;
        gid[15] = if (dev_name.len > 0) dev_name[dev_name.len - 1] else 1;
        d.* = .{ .gid = gid };
        self.devs.append(self.allocator, d) catch {
            self.allocator.destroy(d);
            return null;
        };
        return d;
    }

    fn devClose(_: *anyopaque, _: *anyopaque) callconv(.c) void {}

    fn qpCreate(ctx: *anyopaque, dev: *anyopaque, psn: u32, is_sender: bool, local_out: *CEndpoint, _: [*]u8, _: usize) callconv(.c) ?*anyopaque {
        const self = me(ctx);
        const d: *FakeDev = @ptrCast(@alignCast(dev));
        const q = self.allocator.create(FakeQp) catch return null;
        const qpn = self.next_qpn;
        self.next_qpn += 1;
        q.* = .{ .qpn = qpn, .psn = psn & 0x00ffffff, .gid = d.gid, .is_sender = is_sender };
        self.qps.append(self.allocator, q) catch {
            self.allocator.destroy(q);
            return null;
        };
        local_out.* = .{ .gid = d.gid, .qpn = qpn, .psn = q.psn, .lid = 1, .gid_index = 2, .active_mtu = 5 };
        return q;
    }

    fn qpConnect(_: *anyopaque, qp: *anyopaque, peer_gid: *const [16]u8, peer_qpn: u32, peer_psn: u32, _: u16, _: [*]u8, _: usize) callconv(.c) bool {
        const q: *FakeQp = @ptrCast(@alignCast(qp));
        if (!q.alive) return false;
        q.connected = true;
        q.peer_gid = peer_gid.*;
        q.peer_qpn = peer_qpn;
        q.peer_psn = peer_psn & 0x00ffffff;
        return true;
    }

    fn qpDestroy(_: *anyopaque, qp: *anyopaque) callconv(.c) void {
        const q: *FakeQp = @ptrCast(@alignCast(qp));
        q.alive = false;
        q.connected = false;
    }

    fn serveOffer(
        _: *anyopaque,
        qp: *anyopaque,
        src_ptr: [*]const u8,
        src_len: usize,
        tid_16: *const [16]u8,
        stop_flag: *std.atomic.Value(c_int),
        _: u64,
        err_ptr: [*]u8,
        err_len: usize,
    ) callconv(.c) ServeStatus {
        const err_buf = err_ptr[0..err_len];
        const q: *FakeQp = @ptrCast(@alignCast(qp));
        if (!q.alive or !q.connected or !q.is_sender) {
            _ = std.fmt.bufPrint(err_buf, "sender qp not connected\x00", .{}) catch {};
            return .io_error;
        }
        q.armed_tid = tid_16.*;
        q.armed_ptr = src_ptr;
        q.armed_len = src_len;
        q.slot_state.store(SLOT_ARMED, .release);

        while (true) {
            const st = q.slot_state.load(.acquire);
            if (st == SLOT_DONE) {
                q.armed_ptr = null;
                q.armed_len = 0;
                q.slot_state.store(SLOT_IDLE, .release);
                return .ok;
            }
            if (stop_flag.load(.acquire) != 0) {
                if (q.slot_state.cmpxchgStrong(SLOT_ARMED, SLOT_IDLE, .acq_rel, .acquire) == null) {
                    q.armed_ptr = null;
                    q.armed_len = 0;
                    return .cancelled;
                }
            }
            std.Thread.yield() catch {};
        }
    }

    fn pullOffer(
        ctx: *anyopaque,
        qp: *anyopaque,
        dst_ptr: [*]u8,
        dst_len: usize,
        tid_16: *const [16]u8,
        stop_flag: *std.atomic.Value(c_int),
        _: u64,
        err_ptr: [*]u8,
        err_len: usize,
    ) callconv(.c) ReadStatus {
        const self = me(ctx);
        const dst_buf = dst_ptr[0..dst_len];
        const err_buf = err_ptr[0..err_len];
        if (self.inject_read_status != .ok) return self.inject_read_status;
        const q: *FakeQp = @ptrCast(@alignCast(qp));
        if (!q.alive or !q.connected or q.is_sender) {
            _ = std.fmt.bufPrint(err_buf, "recv qp not connected\x00", .{}) catch {};
            return .io_error;
        }

        var peer: ?*FakeQp = null;
        for (self.qps.items) |cand| {
            if (cand.alive and cand.connected and cand.is_sender and
                cand.qpn == q.peer_qpn and cand.peer_qpn == q.qpn and
                cand.psn == q.peer_psn and cand.peer_psn == q.psn)
            {
                peer = cand;
                break;
            }
        }
        const src_qp = peer orelse {
            _ = std.fmt.bufPrint(err_buf, "peer sender qp not in RTS or PSN mismatch\x00", .{}) catch {};
            return .io_error;
        };

        var waited: usize = 0;
        while (waited < 40_000) : (waited += 1) {
            if (stop_flag.load(.acquire) != 0) return .timeout;
            if (src_qp.slot_state.cmpxchgStrong(SLOT_ARMED, SLOT_COPYING, .acq_rel, .acquire) == null) {
                if (!std.mem.eql(u8, &src_qp.armed_tid, tid_16) or src_qp.armed_len != dst_buf.len or src_qp.armed_ptr == null) {
                    src_qp.slot_state.store(SLOT_ARMED, .release);
                    _ = std.fmt.bufPrint(err_buf, "armed offer tid/len mismatch\x00", .{}) catch {};
                    return .io_error;
                }
                @memcpy(dst_buf, src_qp.armed_ptr.?[0..dst_buf.len]);
                src_qp.slot_state.store(SLOT_DONE, .release);
                self.reads_completed += 1;
                self.bytes_transferred += dst_buf.len;
                return .ok;
            }
            std.Thread.yield() catch {};
        }
        _ = std.fmt.bufPrint(err_buf, "timed out waiting for sender responder\x00", .{}) catch {};
        return .timeout;
    }
};
