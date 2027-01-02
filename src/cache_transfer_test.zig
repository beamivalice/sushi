const std = @import("std");
const transfer = @import("cache_transfer.zig");
const rdma = @import("cache_rdma.zig");
const expectError = @import("test_expect.zig").expectError;
const err_name = @import("err_name.zig");
const t = std.testing;
const a = t.allocator;

const identity: transfer.Identity = .{
    .pack_identity = @splat(0x41),
    .settings_key = @splat(0xfe),
    .ablation_key = @splat(0),
};
const bearer = "Bearer transfer-test-key";
fn hash(value: []const u8) [32]u8 {
    var result: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(value, &result, .{});
    return result;
}
const session = "session-42";
const payload = "\x00\xffsnapshot\x00";
const ids = [_]u32{ 1, 0x10203040, 0xffffffff };
const token_bytes = "\x01\x00\x00\x00\x40\x30\x20\x10\xff\xff\xff\xff";

const Cache = struct {
    pause_capture: ?*CapturePause = null,
    pause_attach: ?*CapturePause = null,
    readiness_error: ?anyerror = null,
    parked: ?*transfer.ParkedExportStore = null,
    current: transfer.Identity = identity,
    captured: transfer.Identity = identity,
    capacity: u64 = 8192,
    imported: usize = 0,
    exported: usize = 0,
    observed_peak: u64 = 0,
    reserved: u64 = 0,
    deadline: ?u64 = null,

    fn from(ctx: *anyopaque) *Cache {
        return @ptrCast(@alignCast(ctx));
    }

    fn identify(ctx: *anyopaque) anyerror!transfer.Identity {
        if (from(ctx).readiness_error) |err| return err;
        return from(ctx).current;
    }

    fn check(ctx: *anyopaque, peak: u64) anyerror!void {
        const self = from(ctx);
        self.observed_peak = peak;
        if (peak > self.capacity -| self.reserved) return error.NoHeadroom;
    }

    fn acquire(ctx: *anyopaque, bytes: u64) anyerror!void {
        const self = from(ctx);
        if (bytes > self.capacity - self.reserved) return error.NoHeadroom;
        self.reserved += bytes;
    }

    fn relinquish(ctx: *anyopaque, bytes: u64) callconv(.c) void {
        from(ctx).reserved -= bytes;
    }

    fn identifyCb(ctx: *anyopaque, out: *transfer.Identity) callconv(.c) err_name.CResult {
        out.* = identify(ctx) catch |err| return .fail(err);
        return .success();
    }
    fn identifyExportCb(ctx: *anyopaque, out: *transfer.Identity) callconv(.c) err_name.CResult {
        out.* = identifyExport(ctx) catch |err| return .fail(err);
        return .success();
    }
    fn checkCb(ctx: *anyopaque, peak: u64) callconv(.c) err_name.CResult {
        return .from(check(ctx, peak));
    }
    fn acquireCb(ctx: *anyopaque, bytes: u64) callconv(.c) err_name.CResult {
        return .from(acquire(ctx, bytes));
    }
    fn captureCb(ctx: *anyopaque, alloc: *const std.mem.Allocator, session_ptr: [*]const u8, session_len: usize, has_deadline: bool, deadline: u64, out: *transfer.Snapshot) callconv(.c) err_name.CResult {
        out.* = capture(ctx, alloc.*, session_ptr[0..session_len], if (has_deadline) deadline else null) catch |err| return .fail(err);
        return .success();
    }
    fn attachCb(ctx: *anyopaque, session_ptr: [*]const u8, session_len: usize, decoded: *const transfer.Decoded, has_deadline: bool, deadline: u64) callconv(.c) err_name.CResult {
        return .from(attach(ctx, session_ptr[0..session_len], decoded.*, if (has_deadline) deadline else null));
    }

    fn budget(self: *Cache) transfer.Budget {
        return .{ .ctx = self, .acquire = acquireCb, .relinquish = relinquish };
    }

    fn identifyExport(ctx: *anyopaque) anyerror!transfer.Identity {
        return identify(ctx) catch |err| if (err == error.IdentityPending)
            (if (from(ctx).parked) |p| p.exportIdentity(t.io) orelse error.IdentityPending else error.IdentityPending)
        else
            err;
    }

    fn capture(ctx: *anyopaque, alloc: std.mem.Allocator, session_key: []const u8, deadline: ?u64) anyerror!transfer.Snapshot {
        const self = from(ctx);
        if (self.readiness_error) |err| if (err == error.IdentityPending) {
            if (self.parked) |p| return p.load(t.io, alloc, session_key, self.budget());
        };
        if (self.pause_capture) |pause| {
            pause.started.set(t.io);
            pause.resume_capture.waitUncancelable(t.io);
        }
        if (!std.mem.eql(u8, session, session_key)) return error.NotFound;
        self.exported += 1;
        self.deadline = deadline;
        const lease = try self.budget().reserve(@sizeOf(@TypeOf(ids)) + payload.len);
        errdefer lease.release();
        const tokens = try alloc.dupe(u32, &ids);
        errdefer alloc.free(tokens);
        return .{ .identity = self.captured, .ids = tokens, .payload = try alloc.dupe(u8, payload), .import_peak = 4096, .lease = lease };
    }

    fn attach(ctx: *anyopaque, session_key: []const u8, decoded: transfer.Decoded, deadline: ?u64) anyerror!void {
        const self = from(ctx);
        if (self.pause_attach) |pause| {
            pause.started.set(t.io);
            pause.resume_capture.waitUncancelable(t.io);
        }
        try t.expectEqualStrings(session, session_key);
        try t.expectEqualSlices(u8, token_bytes, decoded.token_bytes);
        try t.expectEqualSlices(u8, payload, decoded.payload);
        try t.expectEqualDeep(self.current, decoded.identity);
        self.deadline = deadline;
        self.imported += 1;
    }

    fn service(self: *Cache) transfer.Service {
        return .{ .ctx = self, .key = transfer.TransferKey.init(hash("transfer-test-key"), null, null) catch unreachable, .version = "sushi-test", .identity = identifyCb, .export_identity = if (self.parked != null) identifyExportCb else null, .headroom = checkCb, .export_session = captureCb, .import_session = attachCb, .budget = self.budget() };
    }
};

const export_req: transfer.Request = .{
    .method = "POST",
    .path = "/v1/cache/export",
    .authorization = bearer,
    .body = "{\"session_key\":\"session-42\",\"deadline_ms\":1250}",
};

test "cache transfer key rejects credentials reused across serving and internal roles" {
    const digest = hash("same-key");
    for ([_]?[]const u8{ "same-key", "  same-key\r\n", null }, [_]?[32]u8{ null, null, digest }) |serving_key, internal_key| {
        if (transfer.TransferKey.init(digest, serving_key, internal_key)) |_| return error.ReusedCredentialAccepted else |_| {}
    }
    _ = try transfer.TransferKey.init(digest, "different-serving-key", hash("different-internal-key"));
    var cache: Cache = .{};
    const svc = cache.service();
    try t.expect(svc.authorizedHeader("bearer   transfer-test-key \t"));
    try t.expect(!svc.authorizedHeader("Bearer   "));
}

fn importReq(body: []const u8) transfer.Request {
    return .{ .method = "POST", .path = "/v1/cache/import", .authorization = bearer, .session_key = session, .deadline_ms = 500, .body = body, .import_peak = 4096 };
}

test "cache transfer HTTP relay forwards peak and deadline and authenticates both endpoints before cache access" {
    var src: Cache = .{};
    var dst: Cache = .{};
    const source = src.service();
    const destination = dst.service();
    for ([_]?[]const u8{ null, "Bearer serving-key", "Bearer internal-key", "transfer-test-key", "Bearer transfer-test-key-extra" }) |credential| {
        var req = export_req;
        req.authorization = credential;
        const denied_export = try source.handleHttpExport(a, req);
        defer denied_export.deinit(a);
        try t.expectEqual(@as(u16, 401), denied_export.status);
        var invalid = importReq("malformed");
        invalid.authorization = credential;
        const denied_import = try destination.handleHttpImport(a, invalid);
        defer denied_import.deinit(a);
        try t.expectEqual(@as(u16, 401), denied_import.status);
    }
    try t.expectEqual(@as(usize, 0), src.exported);
    const export_head = "POST /v1/cache/export HTTP/1.1\r\nAuthorization: " ++ bearer ++ "\r\nContent-Type: application/json\r\n\r\n";
    const snapshot = try source.handleHttpExport(a, try transfer.Request.fromHead(export_head, export_req.body));
    defer snapshot.deinit(a);
    try t.expectEqual(@as(u16, 200), snapshot.status);
    try t.expectEqual(@as(?u64, 4096), snapshot.import_peak);
    try t.expectEqual(@as(?u64, 1250), src.deadline);
    var header_buf: [256]u8 = undefined;
    const headers = try snapshot.extraHeaders(&header_buf);
    try t.expect(std.ascii.findIgnoreCase(headers, "x-cache-import-peak: 4096\r\n") != null);
    try t.expect(std.ascii.findIgnoreCase(headers, "x-cache-tokens: 3\r\n") != null);
    const import_head = try std.fmt.allocPrint(
        a,
        "POST /v1/cache/import HTTP/1.1\r\nAuthorization: {s}\r\nContent-Type: application/octet-stream\r\nx-session-key: {s}\r\nX-Cache-Deadline-Ms: 500\r\n{s}\r\n",
        .{ bearer, session, headers },
    );
    defer a.free(import_head);
    const attached = try destination.handleHttpImport(a, try transfer.Request.fromHead(import_head, snapshot.body));
    defer attached.deinit(a);
    try t.expectEqual(@as(u16, 200), attached.status);
    try t.expectEqual(@as(u64, 4096), dst.observed_peak);
    try t.expectEqual(@as(?u64, 500), dst.deadline);
    try t.expectEqual(@as(usize, 1), dst.imported);
}

test "cache envelope carries little-endian token IDs, opaque payload and a trailing SHA-256" {
    for (1..ids.len + 1) |count| {
        const blob = try transfer.encode(a, identity, ids[0..count], payload[0 .. count * 2]);
        defer a.free(blob);
        try t.expect(std.mem.startsWith(u8, blob, "SUSHICACHE01"));
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(blob[0 .. blob.len - 32], &digest, .{});
        try t.expectEqualSlices(u8, &digest, blob[blob.len - 32 ..]);
        const decoded = try transfer.decode(blob, identity);
        try t.expectEqualSlices(u8, token_bytes[0 .. count * 4], decoded.token_bytes);
        try t.expectEqualSlices(u8, payload[0 .. count * 2], decoded.payload);
        blob[blob.len - 33] ^= 1;
        try expectError(error.BadChecksum, transfer.decode(blob, identity));
    }
}

test "import rejects independently mismatched pack, settings and ablation, and refuses excess peak before attach" {
    const blob = try transfer.encode(a, identity, &ids, payload);
    defer a.free(blob);
    var dst: Cache = .{};
    const svc = dst.service();
    inline for (.{ "pack_identity", "settings_key", "ablation_key" }) |field| {
        dst.current = identity;
        @field(dst.current, field)[31] ^= 1;
        const denied = try svc.handleHttpImport(a, importReq(blob));
        defer denied.deinit(a);
        try t.expectEqual(@as(u16, 422), denied.status);
    }
    dst.current = identity;
    dst.capacity = 4095;
    const refused = try svc.handleHttpImport(a, importReq(blob));
    defer refused.deinit(a);
    try t.expectEqual(@as(u16, 413), refused.status);
    try t.expectEqual(@as(usize, 0), dst.imported);
}

test "valid envelope checksum cannot authorize a token count beyond the body" {
    const blob = try transfer.encode(a, identity, &ids, payload);
    defer a.free(blob);
    const count_offset = "SUSHICACHE01".len + 4 + 3 * 32;
    std.mem.writeInt(u32, blob[count_offset..][0..4], std.math.maxInt(u32), .little);
    blob[blob.len - 32 ..][0..32].* = hash(blob[0 .. blob.len - 32]);
    try expectError(error.InvalidEnvelope, transfer.decode(blob, identity));
}

test "export rejects snapshots from before a settings reload" {
    var cache: Cache = .{};
    cache.captured.settings_key[0] ^= 1;
    const reply = try cache.service().handleHttpExport(a, export_req);
    defer reply.deinit(a);
    try t.expectEqual(@as(u16, 422), reply.status);
    try t.expectEqual(@as(u64, 0), cache.reserved);
}

test "HTTP export holds the encoded bytes through the response lifetime and releases the captured snapshot" {
    var cache: Cache = .{};
    const svc = cache.service();
    {
        const reply = try svc.handleHttpExport(a, export_req);
        defer reply.deinit(a);
        try t.expectEqual(@as(u16, 200), reply.status);
        try t.expectEqual(@as(u64, reply.body.len), cache.reserved);
        // The captured payload fits, but constructing a second envelope does not.
        cache.capacity = cache.reserved + token_bytes.len + payload.len;
        const denied = try svc.handleHttpExport(a, export_req);
        defer denied.deinit(a);
        try t.expectEqual(@as(u16, 413), denied.status);
        try t.expectEqual(@as(u64, reply.body.len), cache.reserved);
    }
    try t.expectEqual(@as(u64, 0), cache.reserved);
}

test "relay distinguishes session miss, identity pending and unavailable node" {
    var cache: Cache = .{};
    const svc = cache.service();
    var req = export_req;
    req.body = "{\"session_key\":\"missing\"}";
    const miss = try svc.handleHttpExport(a, req);
    defer miss.deinit(a);
    try t.expectEqual(@as(u16, 404), miss.status);
    for ([_]anyerror{ error.IdentityPending, error.Follower, error.Draining }, [_]u16{ 409, 503, 503 }) |reason, status| {
        cache.readiness_error = reason;
        const unavailable = try svc.handleHttpExport(a, export_req);
        defer unavailable.deinit(a);
        try t.expectEqual(status, unavailable.status);
    }
    try t.expectEqual(@as(usize, 0), cache.exported);
}

test "props advertises individual HTTP and RDMA capabilities and loaded identities" {
    const Props = struct {
        server_version: []const u8,
        cache_transfer: struct { enabled: bool, http: bool, rdma: bool },
        pack_identity: []const u8,
        settings_key: []const u8,
    };
    var cache: Cache = .{};
    for ([_]bool{ true, false }) |rdma_available| {
        const body = try cache.service().renderPropsFragment(a, rdma_available);
        defer a.free(body);
        const props = try std.json.parseFromSlice(Props, a, body, .{ .ignore_unknown_fields = true });
        defer props.deinit();
        try t.expectEqualStrings("sushi-test", props.value.server_version);
        try t.expect(props.value.cache_transfer.enabled and props.value.cache_transfer.http);
        try t.expectEqual(rdma_available, props.value.cache_transfer.rdma);
        try t.expectEqualStrings(&std.fmt.bytesToHex(identity.pack_identity, .lower), props.value.pack_identity);
        try t.expectEqualStrings(&std.fmt.bytesToHex(identity.settings_key, .lower), props.value.settings_key);
    }
}

const Region = struct { addr: u64, rkey: u32, len: u64 };
const Offer = struct {
    transfer_id: []const u8,
    server_version: []const u8,
    byte_len: u64,
    import_peak: u64,
    token_count: usize,
    rdma_dev: []const u8,
    qp_mode: []const u8,
    gid: []const u8,
    qpn: u32,
    psn: u32,
    regions: []const Region,
    expires_ms: u64,
};
const Accept = struct { status: []const u8, gid: []const u8, qpn: u32, psn: u32 };
const offer_request = .{ .session_key = session, .peer_id = "destination", .rdma_dev = "rdma_en2", .expires_ms = @as(u64, 5000) };

fn api(mgr: *rdma.Manager, svc: *const transfer.Service, method: []const u8, path: []const u8, body: anytype) !transfer.Response {
    const bytes = try std.json.Stringify.valueAlloc(a, body, .{});
    defer a.free(bytes);
    return rdma.handleRequest(mgr, svc, t.io, a, .{ .method = method, .path = path, .authorization = bearer, .body = bytes });
}

fn readReply(comptime T: type, reply: transfer.Response) !std.json.Parsed(T) {
    try t.expectEqual(@as(u16, 200), reply.status);
    return std.json.parseFromSlice(T, a, reply.body, .{ .ignore_unknown_fields = true });
}

fn distributedActive(_: *anyopaque) callconv(.c) bool {
    return true;
}

test "RDMA routes authenticate before dispatch and only permit cleanup and discovery during distributed execution" {
    var fabric = rdma.LoopbackFabric.init(a);
    defer fabric.deinit();
    var mgr = rdma.Manager.init(a, fabric.transport());
    defer mgr.deinit(t.io);
    var cache: Cache = .{};
    const svc = cache.service();
    var disabled = svc;
    disabled.key = null;
    mgr.distributed_active = distributedActive;
    const routes = [_]struct { method: []const u8, path: []const u8, distributed_status: u16 }{
        .{ .method = "GET", .path = "/v1/cache/rdma/info", .distributed_status = 200 },
        .{ .method = "POST", .path = "/v1/cache/rdma/offer", .distributed_status = 503 },
        .{ .method = "POST", .path = "/v1/cache/rdma/accept", .distributed_status = 503 },
        .{ .method = "POST", .path = "/v1/cache/rdma/pull", .distributed_status = 503 },
        .{ .method = "DELETE", .path = "/v1/cache/rdma/offer/missing?clean=1", .distributed_status = 200 },
        .{ .method = "POST", .path = "/v1/cache/rdma/quiesce", .distributed_status = 200 },
    };
    for (routes) |route| {
        var req: transfer.Request = .{ .method = route.method, .path = route.path, .body = "{}" };
        const unauthorized = try rdma.handleRequest(&mgr, &svc, t.io, a, req);
        defer unauthorized.deinit(a);
        try t.expectEqual(@as(u16, 401), unauthorized.status);
        req.authorization = bearer;
        const unavailable = try rdma.handleRequest(&mgr, &disabled, t.io, a, req);
        defer unavailable.deinit(a);
        try t.expectEqual(@as(u16, 404), unavailable.status);
        const active = try rdma.handleRequest(&mgr, &svc, t.io, a, req);
        defer active.deinit(a);
        if (route.distributed_status == 503) {
            try expectReason(active, 503, "rdma_distributed_active");
        } else {
            try t.expectEqual(@as(u16, 200), active.status);
            if (std.mem.endsWith(u8, route.path, "/info")) {
                const info = try readReply(struct { distributed_active: bool }, active);
                defer info.deinit();
                try t.expect(info.value.distributed_active);
            }
        }
    }
    const no_export = try disabled.handleHttpExport(a, export_req);
    defer no_export.deinit(a);
    const no_import = try disabled.handleHttpImport(a, importReq(""));
    defer no_import.deinit(a);
    try t.expectEqual(@as(u16, 404), no_export.status);
    try t.expectEqual(@as(u16, 404), no_import.status);
}

fn connectOffer(sender: *rdma.Manager, source: *const transfer.Service, receiver: *rdma.Manager, dest: *const transfer.Service, offer: Offer) !void {
    const dst_reply = try api(receiver, dest, "POST", "/v1/cache/rdma/accept", .{
        .peer_id = "source",
        .rdma_dev = "rdma_en3",
        .peer_gid = offer.gid,
        .peer_qpn = offer.qpn,
        .peer_psn = offer.psn,
        .reset = true,
    });
    defer dst_reply.deinit(a);
    const dst_qp = try readReply(Accept, dst_reply);
    defer dst_qp.deinit();
    try t.expectEqualStrings("ready", dst_qp.value.status);
    const src_reply = try api(sender, source, "POST", "/v1/cache/rdma/accept", .{
        .transfer_id = offer.transfer_id,
        .peer_id = offer_request.peer_id,
        .rdma_dev = offer.rdma_dev,
        .peer_gid = dst_qp.value.gid,
        .peer_qpn = dst_qp.value.qpn,
        .peer_psn = dst_qp.value.psn,
    });
    defer src_reply.deinit(a);
    const src_qp = try readReply(Accept, src_reply);
    defer src_qp.deinit();
    try t.expectEqualStrings("ready", src_qp.value.status);
    try t.expectEqual(offer.qpn, src_qp.value.qpn);
    try t.expectEqual(offer.psn, src_qp.value.psn);
}

fn refuseReconnect(_: *anyopaque, _: *anyopaque, _: *const [16]u8, _: u32, _: u32, _: u16, _: [*]u8, _: usize) callconv(.c) bool {
    return false;
}

test "failed pulls retire the receiver and clean release retires its cancelled sender" {
    var fabric = rdma.LoopbackFabric.init(a);
    defer fabric.deinit();
    for ([_]rdma.ReadStatus{ .timeout, .io_error }, [_]u16{ 504, 500 }, [_][]const u8{ "rdma_timeout", "rdma_read_failed" }) |failure, status, reason| {
        var sender = rdma.Manager.init(a, fabric.transport());
        defer sender.deinit(t.io);
        var receiver = rdma.Manager.init(a, fabric.transport());
        defer receiver.deinit(t.io);
        var src: Cache = .{};
        var dst: Cache = .{};
        const source = src.service();
        const dest = dst.service();
        const reply = try api(&sender, &source, "POST", "/v1/cache/rdma/offer", offer_request);
        defer reply.deinit(a);
        const offer = try readReply(Offer, reply);
        defer offer.deinit();
        try connectOffer(&sender, &source, &receiver, &dest, offer.value);
        if (failure == .timeout) {
            const connected = try api(&receiver, &dest, "POST", "/v1/cache/rdma/accept", .{
                .peer_id = "source",
                .rdma_dev = "rdma_en3",
                .peer_gid = offer.value.gid,
                .peer_qpn = offer.value.qpn,
                .peer_psn = offer.value.psn,
            });
            defer connected.deinit(a);
            const peer = try readReply(Accept, connected);
            defer peer.deinit();
            // The verbs provider rejects transitions out of RTS. A replay must
            // report qp_reset before attempting that transition.
            sender.transport.qp_connect = refuseReconnect;
            const again = try api(&sender, &source, "POST", "/v1/cache/rdma/accept", .{
                .transfer_id = offer.value.transfer_id,
                .peer_id = offer_request.peer_id,
                .rdma_dev = offer.value.rdma_dev,
                .peer_gid = peer.value.gid,
                .peer_qpn = peer.value.qpn,
                .peer_psn = peer.value.psn,
            });
            defer again.deinit(a);
            try expectReason(again, 409, "qp_reset");
        }
        fabric.inject_read_status = failure;
        const failed = try pullOffer(&receiver, &dest, offer.value);
        defer failed.deinit(a);
        try expectReason(failed, status, reason);
        try t.expectEqual(@as(usize, 0), receiver.activeQpCount(t.io));
        try t.expectEqual(@as(usize, 0), dst.imported);
        try releaseOffer(&sender, &source, offer.value);
        try t.expectEqual(@as(usize, 0), sender.activeQpCount(t.io));
        try t.expectEqual(@as(u64, 0), src.reserved);
        try t.expectEqual(@as(u64, 0), dst.reserved);
    }
}

fn pullOffer(receiver: *rdma.Manager, dest: *const transfer.Service, offer: Offer) !transfer.Response {
    return api(receiver, dest, "POST", "/v1/cache/rdma/pull", .{
        .peer_id = "source",
        .rdma_dev = "rdma_en3",
        .session_key = session,
        .transfer_id = offer.transfer_id,
        .deadline_ms = 3000,
        .offer = offer,
    });
}

fn releaseOffer(sender: *rdma.Manager, source: *const transfer.Service, offer: Offer) !void {
    const delete_path = try std.fmt.allocPrint(a, "/v1/cache/rdma/offer/{s}?clean=1", .{offer.transfer_id});
    defer a.free(delete_path);
    const deleted = try api(sender, source, "DELETE", delete_path, .{});
    defer deleted.deinit(a);
    const status = try readReply(struct { status: []const u8 }, deleted);
    defer status.deinit();
    try t.expectEqualStrings("released", status.value.status);
}

test "router negotiates a cold QP, forwards an actual offer in pull, releases it and quiesces both ends" {
    var fabric = rdma.LoopbackFabric.init(a);
    defer fabric.deinit();
    var sender = rdma.Manager.init(a, fabric.transport());
    defer sender.deinit(t.io);
    var receiver = rdma.Manager.init(a, fabric.transport());
    defer receiver.deinit(t.io);
    var src: Cache = .{};
    var dst: Cache = .{};
    const source = src.service();
    const dest = dst.service();
    const info_reply = try api(&sender, &source, "GET", "/v1/cache/rdma/info", .{});
    defer info_reply.deinit(a);
    const info = try readReply(struct { available: bool, protocol: []const u8, devices: []const []const u8 }, info_reply);
    defer info.deinit();
    try t.expect(info.value.available);
    try t.expectEqualStrings("uc_ring_v1", info.value.protocol);
    try t.expectEqualStrings("rdma_en2", info.value.devices[0]);
    const offer_reply = try api(&sender, &source, "POST", "/v1/cache/rdma/offer", offer_request);
    defer offer_reply.deinit(a);
    const parsed = try readReply(Offer, offer_reply);
    defer parsed.deinit();
    const offer = parsed.value;
    try t.expectEqualStrings("accept", offer.qp_mode);
    try t.expectEqualStrings(source.version, offer.server_version);
    try t.expectEqualStrings(offer_request.rdma_dev, offer.rdma_dev);
    try t.expectEqual(offer_request.expires_ms, offer.expires_ms);
    try t.expectEqual(@as(usize, ids.len), offer.token_count);
    try t.expectEqual(@as(u64, 4096), offer.import_peak);
    try t.expectEqual(@as(usize, 1), offer.regions.len);
    try t.expectEqualDeep(Region{ .addr = 0, .rkey = 0, .len = offer.byte_len }, offer.regions[0]);
    try connectOffer(&sender, &source, &receiver, &dest, offer);
    const altered = [_]enum { version, region_length, qpn }{ .version, .region_length, .qpn };
    for (altered, [_]u16{ 409, 400, 409 }, [_][]const u8{ "version_mismatch", "bad_offer", "qp_reset" }) |field, status, reason| {
        var changed = offer;
        var region = offer.regions[0];
        switch (field) {
            .version => changed.server_version = "previous-version",
            .region_length => {
                region.len -= 1;
                changed.regions = (&region)[0..1];
            },
            .qpn => changed.qpn +%= 1,
        }
        const invalid = try pullOffer(&receiver, &dest, changed);
        defer invalid.deinit(a);
        try expectReason(invalid, status, reason);
    }
    try t.expectEqual(@as(usize, 0), fabric.reads_completed);
    dst.capacity = offer.import_peak - 1;
    const denied = try pullOffer(&receiver, &dest, offer);
    defer denied.deinit(a);
    try expectReason(denied, 400, "import_no_room");
    try t.expectEqual(@as(usize, 0), fabric.reads_completed);
    dst.capacity = offer.import_peak;
    const pull_reply = try pullOffer(&receiver, &dest, offer);
    defer pull_reply.deinit(a);
    const result = try readReply(struct { status: []const u8, bytes: u64, rdma_ms: f64, attach_ms: f64 }, pull_reply);
    defer result.deinit();
    try t.expectEqualStrings("imported", result.value.status);
    try t.expectEqual(offer.byte_len, result.value.bytes);
    try t.expectEqual(@as(usize, 1), dst.imported);
    const replay = try pullOffer(&receiver, &dest, offer);
    defer replay.deinit(a);
    try expectReason(replay, 409, "duplicate");
    try t.expectEqual(@as(usize, 1), fabric.reads_completed);
    try releaseOffer(&sender, &source, offer);
    try t.expectEqual(@as(u64, 0), src.reserved);
    try t.expectEqual(@as(usize, 0), sender.activeOfferCount(t.io));
    for ([_]*rdma.Manager{ &sender, &receiver }, [_]*const transfer.Service{ &source, &dest }) |mgr, svc| {
        const closed = try api(mgr, svc, "POST", "/v1/cache/rdma/quiesce", .{});
        defer closed.deinit(a);
        const stats = try readReply(struct { status: []const u8, qps_closed: usize, offers_cleared: usize }, closed);
        defer stats.deinit();
        try t.expectEqualStrings("quiesced", stats.value.status);
        try t.expectEqual(@as(usize, 1), stats.value.qps_closed);
        try t.expectEqual(@as(usize, 0), mgr.activeQpCount(t.io));
    }
}

test "cache_rdma: router heals a persistent sender after the receiver loses its QP" {
    var fabric = rdma.LoopbackFabric.init(a);
    defer fabric.deinit();
    var sender = rdma.Manager.init(a, fabric.transport());
    defer sender.deinit(t.io);
    var receiver = rdma.Manager.init(a, fabric.transport());
    defer receiver.deinit(t.io);
    var src: Cache = .{};
    var dst: Cache = .{};
    const source = src.service();
    const dest = dst.service();
    const cold_reply = try api(&sender, &source, "POST", "/v1/cache/rdma/offer", offer_request);
    defer cold_reply.deinit(a);
    const cold = try readReply(Offer, cold_reply);
    defer cold.deinit();
    try connectOffer(&sender, &source, &receiver, &dest, cold.value);
    const first = try pullOffer(&receiver, &dest, cold.value);
    defer first.deinit(a);
    try t.expectEqual(@as(u16, 200), first.status);
    try releaseOffer(&sender, &source, cold.value);

    const lost = try api(&receiver, &dest, "POST", "/v1/cache/rdma/quiesce", .{});
    defer lost.deinit(a);
    try t.expectEqual(@as(u16, 200), lost.status);
    const next = try api(&sender, &source, "POST", "/v1/cache/rdma/offer", offer_request);
    defer next.deinit(a);
    const warm = try readReply(Offer, next);
    defer warm.deinit();
    var offer = warm.value;
    try t.expectEqualStrings("persistent", offer.qp_mode);
    try t.expectEqual(cold.value.qpn, offer.qpn);
    try t.expectEqual(cold.value.psn, offer.psn);
    const stale = try pullOffer(&receiver, &dest, offer);
    defer stale.deinit(a);
    try expectReason(stale, 409, "qp_reset");
    try t.expectEqual(@as(usize, 1), fabric.reads_completed);

    const reset = try api(&sender, &source, "POST", "/v1/cache/rdma/accept", .{
        .peer_id = offer_request.peer_id,
        .rdma_dev = offer.rdma_dev,
        .reset = true,
    });
    defer reset.deinit(a);
    const fresh = try readReply(Accept, reset);
    defer fresh.deinit();
    try t.expectEqualStrings("init", fresh.value.status);
    try t.expect(fresh.value.qpn != offer.qpn);
    offer.gid = fresh.value.gid;
    offer.qpn = fresh.value.qpn;
    offer.psn = fresh.value.psn;
    offer.qp_mode = "accept";
    try connectOffer(&sender, &source, &receiver, &dest, offer);
    const recovered = try pullOffer(&receiver, &dest, offer);
    defer recovered.deinit(a);
    const result = try readReply(struct { status: []const u8, bytes: u64 }, recovered);
    defer result.deinit();
    try t.expectEqualStrings("imported", result.value.status);
    try t.expectEqual(offer.byte_len, result.value.bytes);
    try t.expectEqual(@as(usize, 2), dst.imported);
    try releaseOffer(&sender, &source, offer);
}

fn expectReason(reply: transfer.Response, status: u16, reason: []const u8) !void {
    try t.expectEqual(status, reply.status);
    const body = try std.json.parseFromSlice(struct { @"error": struct { reason: []const u8 } }, a, reply.body, .{ .ignore_unknown_fields = true });
    defer body.deinit();
    try t.expectEqualStrings(reason, body.value.@"error".reason);
}

const CapturePause = struct {
    started: std.Io.Event = .unset,
    resume_capture: std.Io.Event = .unset,
    status: u16 = 0,

    fn offer(self: *CapturePause, mgr: *rdma.Manager, svc: *const transfer.Service) void {
        const res = api(mgr, svc, "POST", "/v1/cache/rdma/offer", offer_request) catch return;
        defer res.deinit(a);
        self.status = res.status;
    }

    fn drain(mgr: *rdma.Manager) void {
        _ = mgr.quiesce(t.io);
    }
};

test "quiesce rejects new offers, accepts, pulls and late completion of an export" {
    var fabric = rdma.LoopbackFabric.init(a);
    defer fabric.deinit();
    var mgr = rdma.Manager.init(a, fabric.transport());
    defer mgr.deinit(t.io);
    var pause: CapturePause = .{};
    var blocked: Cache = .{ .pause_capture = &pause };
    const pending = blocked.service();
    {
        const worker = try std.Thread.spawn(.{}, CapturePause.offer, .{ &pause, &mgr, &pending });
        defer worker.join();
        errdefer pause.resume_capture.set(t.io);
        try pause.started.waitTimeout(t.io, .{ .duration = .{ .raw = .fromSeconds(3), .clock = .awake } });
        const draining = try std.Thread.spawn(.{}, CapturePause.drain, .{&mgr});
        defer draining.join();
        defer pause.resume_capture.set(t.io);
        const limit = std.Io.Clock.awake.now(t.io).toMilliseconds() + 3000;
        while (true) {
            mgr.mu.lockUncancelable(t.io);
            const started = mgr.draining != 0;
            mgr.mu.unlock(t.io);
            if (started) break;
            if (std.Io.Clock.awake.now(t.io).toMilliseconds() >= limit) return error.DrainDidNotStart;
            try std.Thread.yield();
        }

        var fresh: Cache = .{};
        const svc = fresh.service();
        const offer = try api(&mgr, &svc, "POST", "/v1/cache/rdma/offer", offer_request);
        defer offer.deinit(a);
        try expectReason(offer, 503, "rdma_unavailable");
        try t.expectEqual(@as(usize, 0), fresh.exported);
        const accept = try api(&mgr, &svc, "POST", "/v1/cache/rdma/accept", .{ .peer_id = "peer", .rdma_dev = "rdma_en3", .reset = true });
        defer accept.deinit(a);
        try expectReason(accept, 503, "rdma_unavailable");
        const pull = try api(&mgr, &svc, "POST", "/v1/cache/rdma/pull", .{
            .transfer_id = "active",
            .peer_id = "peer",
            .rdma_dev = "rdma_en3",
            .session_key = session,
            .offer = .{ .transfer_id = "active", .byte_len = 1, .regions = .{.{ .addr = 0, .rkey = 0, .len = 1 }} },
        });
        defer pull.deinit(a);
        try expectReason(pull, 503, "rdma_unavailable");
    }
    try t.expectEqual(@as(u16, 503), pause.status);
    try t.expectEqual(@as(u64, 0), blocked.reserved);
    try t.expectEqual(@as(usize, 0), mgr.activeOfferCount(t.io));
    try t.expectEqual(@as(usize, 0), mgr.activeQpCount(t.io));
}

var clock_ms: i64 = 0;
fn clock(_: *const std.Io) callconv(.c) i64 {
    return clock_ms;
}

test "uncertain transfer quarantines its offer until expiry and quiesce clears subsequent live offers" {
    var fabric = rdma.LoopbackFabric.init(a);
    defer fabric.deinit();
    var mgr = rdma.Manager.init(a, fabric.transport());
    defer mgr.deinit(t.io);
    clock_ms = 50000;
    mgr.clock_fn = clock;
    var cache: Cache = .{};
    const svc = cache.service();
    const reply = try api(&mgr, &svc, "POST", "/v1/cache/rdma/offer", offer_request);
    defer reply.deinit(a);
    const offer = try readReply(Offer, reply);
    defer offer.deinit();
    const path = try std.fmt.allocPrint(a, "/v1/cache/rdma/offer/{s}?clean=0", .{offer.value.transfer_id});
    defer a.free(path);
    const quarantined = try api(&mgr, &svc, "DELETE", path, .{});
    defer quarantined.deinit(a);
    const status = try readReply(struct { status: []const u8, remaining_ms: u64 }, quarantined);
    defer status.deinit();
    try t.expectEqualStrings("quarantined", status.value.status);
    try t.expectEqual(offer.value.byte_len, cache.reserved);
    try t.expectEqual(offer_request.expires_ms, status.value.remaining_ms);
    try t.expectEqual(@as(usize, 1), mgr.activeOfferCount(t.io));
    clock_ms += @intCast(offer.value.expires_ms + 1);
    _ = mgr.sweepExpired(t.io);
    try t.expectEqual(@as(u64, 0), cache.reserved);
    try t.expectEqual(@as(usize, 0), mgr.activeOfferCount(t.io));
    const active = try api(&mgr, &svc, "POST", "/v1/cache/rdma/offer", offer_request);
    defer active.deinit(a);
    try t.expectEqual(@as(u16, 200), active.status);
    const closed = try api(&mgr, &svc, "POST", "/v1/cache/rdma/quiesce", .{});
    defer closed.deinit(a);
    const stats = try readReply(struct { offers_cleared: usize }, closed);
    defer stats.deinit();
    try t.expectEqual(@as(usize, 1), stats.value.offers_cleared);
    try t.expectEqual(@as(u64, 0), cache.reserved);
    try t.expectEqual(@as(usize, 0), mgr.activeOfferCount(t.io));
}

test "HTTP import does not double-subtract pre-reserved body bytes from headroom" {
    const blob = try transfer.encode(a, identity, &ids, payload);
    defer a.free(blob);
    var dst: Cache = .{ .capacity = 4096 };
    const svc = dst.service();
    // Simulate server.zig reserving the body before handleHttpImport when total headroom == import_peak.
    const lease = try svc.reserve(blob.len);
    defer lease.release();
    var req = importReq(blob);
    req.reserved_bytes = lease.bytes;
    const reply = try svc.handleHttpImport(a, req);
    defer reply.deinit(a);
    try t.expectEqual(@as(u16, 200), reply.status);
    try t.expectEqual(@as(usize, 1), dst.imported);
}

test "RDMA handleAccept reset reopen failure releases pinned offer instead of orphaning it" {
    var fabric = rdma.LoopbackFabric.init(a);
    defer fabric.deinit();
    var transport = fabric.transport();
    const FailOpen = struct {
        var fail_dev_open: bool = false;
        var orig_dev_open: @TypeOf(transport.dev_open) = undefined;
        fn devOpen(ctx: *anyopaque, dev_ptr: [*]const u8, dev_len: usize, err_ptr: [*]u8, err_len: usize) callconv(.c) ?*anyopaque {
            if (fail_dev_open) return null;
            return orig_dev_open(ctx, dev_ptr, dev_len, err_ptr, err_len);
        }
    };
    FailOpen.fail_dev_open = false;
    FailOpen.orig_dev_open = transport.dev_open;
    transport.dev_open = FailOpen.devOpen;

    var mgr = rdma.Manager.init(a, transport);
    defer mgr.deinit(t.io);
    var cache: Cache = .{};
    const svc = cache.service();
    const offer_reply = try api(&mgr, &svc, "POST", "/v1/cache/rdma/offer", offer_request);
    defer offer_reply.deinit(a);
    try t.expectEqual(@as(u16, 200), offer_reply.status);
    try t.expectEqual(@as(usize, 1), mgr.activeOfferCount(t.io));
    try t.expect(cache.reserved > 0);

    FailOpen.fail_dev_open = true;
    const reset_reply = try api(&mgr, &svc, "POST", "/v1/cache/rdma/accept", .{
        .peer_id = "destination",
        .rdma_dev = "rdma_en2",
        .reset = true,
    });
    defer reset_reply.deinit(a);
    try t.expectEqual(@as(u16, 503), reset_reply.status);
    try t.expectEqual(@as(usize, 0), mgr.activeOfferCount(t.io));
    try t.expectEqual(@as(u64, 0), cache.reserved);
}

test "cache_rdma quiesce waits for active handlePull after reserve drops receiving_peak to zero" {
    var fabric = rdma.LoopbackFabric.init(a);
    defer fabric.deinit();

    const PullHook = struct {
        var orig_pull: @TypeOf(fabric.transport().pull_offer) = undefined;
        var orig_destroy: @TypeOf(fabric.transport().qp_destroy) = undefined;
        var pause_pull: bool = false;
        var entered_pull: std.Io.Event = .unset;
        var resume_pull: std.Io.Event = .unset;
        var destroyed_count: std.atomic.Value(usize) = .init(0);

        fn pull(
            ctx: *anyopaque,
            qp: *anyopaque,
            dst_ptr: [*]u8,
            dst_len: usize,
            tid_16: *const [16]u8,
            stop_flag: *std.atomic.Value(c_int),
            timeout_ms: u64,
            err_ptr: [*]u8,
            err_len: usize,
        ) callconv(.c) rdma.ReadStatus {
            if (pause_pull) {
                entered_pull.set(t.io);
                resume_pull.waitUncancelable(t.io);
            }
            return orig_pull(ctx, qp, dst_ptr, dst_len, tid_16, stop_flag, timeout_ms, err_ptr, err_len);
        }

        fn destroy(ctx: *anyopaque, qp: *anyopaque) callconv(.c) void {
            _ = destroyed_count.fetchAdd(1, .acq_rel);
            orig_destroy(ctx, qp);
        }
    };

    var recv_transport = fabric.transport();
    PullHook.orig_pull = recv_transport.pull_offer;
    PullHook.orig_destroy = recv_transport.qp_destroy;
    PullHook.pause_pull = false;
    PullHook.entered_pull = .unset;
    PullHook.resume_pull = .unset;
    PullHook.destroyed_count = .init(0);
    recv_transport.pull_offer = PullHook.pull;
    recv_transport.qp_destroy = PullHook.destroy;

    const PullWorker = struct {
        status: u16 = 0,
        fn run(self: *@This(), mgr: *rdma.Manager, svc: *const transfer.Service, offer: Offer) void {
            const res = pullOffer(mgr, svc, offer) catch return;
            defer res.deinit(a);
            self.status = res.status;
        }
    };
    const QuiesceWorker = struct {
        done: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This(), mgr: *rdma.Manager) void {
            _ = mgr.quiesce(t.io);
            self.done.store(true, .release);
        }
    };

    // Phase 1: Pause inside `pull_offer` after `svc.reserve` drops `receiving_peak` to 0
    // (offer.import_peak == offer.byte_len). Quiesce sets stop=1 and MUST block until handlePull finishes;
    // pull_offer then returns .timeout (broken=true) so handlePull closes the link cleanly without double-close.
    {
        var sender = rdma.Manager.init(a, fabric.transport());
        defer sender.deinit(t.io);
        var receiver = rdma.Manager.init(a, recv_transport);
        defer receiver.deinit(t.io);
        var src: Cache = .{};
        var dst: Cache = .{};
        const source = src.service();
        const dest = dst.service();

        const reply = try api(&sender, &source, "POST", "/v1/cache/rdma/offer", offer_request);
        defer reply.deinit(a);
        const parsed = try readReply(Offer, reply);
        defer parsed.deinit();
        try connectOffer(&sender, &source, &receiver, &dest, parsed.value);

        var offer = parsed.value;
        offer.import_peak = offer.byte_len;
        PullHook.pause_pull = true;
        PullHook.entered_pull = .unset;
        PullHook.resume_pull = .unset;
        PullHook.destroyed_count.store(0, .release);

        var pw: PullWorker = .{};
        var qw: QuiesceWorker = .{};
        {
            const pull_thr = try std.Thread.spawn(.{}, PullWorker.run, .{ &pw, &receiver, &dest, offer });
            defer pull_thr.join();
            errdefer PullHook.resume_pull.set(t.io);

            try PullHook.entered_pull.waitTimeout(t.io, .{ .duration = .{ .raw = .fromSeconds(3), .clock = .awake } });

            receiver.mu.lockUncancelable(t.io);
            const peak_during_pull = receiver.receiving_peak;
            const pulling_during_pull = receiver.pulling;
            receiver.mu.unlock(t.io);
            try t.expectEqual(@as(u64, 0), peak_during_pull);
            try t.expectEqual(@as(usize, 1), pulling_during_pull);

            const q_thr = try std.Thread.spawn(.{}, QuiesceWorker.run, .{ &qw, &receiver });
            defer q_thr.join();
            defer PullHook.resume_pull.set(t.io);

            const limit = std.Io.Clock.awake.now(t.io).toMilliseconds() + 3000;
            while (true) {
                receiver.mu.lockUncancelable(t.io);
                const draining = receiver.draining != 0;
                receiver.mu.unlock(t.io);
                if (draining) break;
                if (std.Io.Clock.awake.now(t.io).toMilliseconds() >= limit) return error.DrainDidNotStart;
                try std.Thread.yield();
            }
            for (0..32) |_| try std.Thread.yield();

            // Quiesce must still be waiting on `receiver.pulling > 0` and must not have destroyed the QP.
            try t.expect(!qw.done.load(.acquire));
            try t.expectEqual(@as(usize, 0), PullHook.destroyed_count.load(.acquire));
            try t.expectEqual(@as(usize, 1), receiver.activeQpCount(t.io));
        }

        try t.expect(qw.done.load(.acquire));
        try t.expectEqual(@as(u16, 504), pw.status);
        try t.expectEqual(@as(usize, 1), PullHook.destroyed_count.load(.acquire));
        try t.expectEqual(@as(usize, 0), receiver.activeQpCount(t.io));
        try t.expectEqual(@as(usize, 0), receiver.pulling);
        try t.expectEqual(@as(u64, 0), dst.reserved);
        try releaseOffer(&sender, &source, parsed.value);
    }

    // Phase 2: Pause inside `handleHttpImport` (`attach`) with `receiving_peak == 0`.
    // Quiesce MUST wait until attach + handlePull finish before closing the QP.
    {
        PullHook.pause_pull = false;
        PullHook.destroyed_count.store(0, .release);

        var sender = rdma.Manager.init(a, fabric.transport());
        defer sender.deinit(t.io);
        var receiver = rdma.Manager.init(a, recv_transport);
        defer receiver.deinit(t.io);
        var pause_attach: CapturePause = .{};
        var src: Cache = .{};
        var dst: Cache = .{ .pause_attach = &pause_attach };
        const source = src.service();
        const dest = dst.service();

        const reply = try api(&sender, &source, "POST", "/v1/cache/rdma/offer", offer_request);
        defer reply.deinit(a);
        const parsed = try readReply(Offer, reply);
        defer parsed.deinit();
        try connectOffer(&sender, &source, &receiver, &dest, parsed.value);

        var offer = parsed.value;
        offer.import_peak = offer.byte_len;

        var pw: PullWorker = .{};
        var qw: QuiesceWorker = .{};
        {
            const pull_thr = try std.Thread.spawn(.{}, PullWorker.run, .{ &pw, &receiver, &dest, offer });
            defer pull_thr.join();
            errdefer pause_attach.resume_capture.set(t.io);

            try pause_attach.started.waitTimeout(t.io, .{ .duration = .{ .raw = .fromSeconds(3), .clock = .awake } });

            receiver.mu.lockUncancelable(t.io);
            const peak_during_import = receiver.receiving_peak;
            const pulling_during_import = receiver.pulling;
            receiver.mu.unlock(t.io);
            try t.expectEqual(@as(u64, 0), peak_during_import);
            try t.expectEqual(@as(usize, 1), pulling_during_import);

            const q_thr = try std.Thread.spawn(.{}, QuiesceWorker.run, .{ &qw, &receiver });
            defer q_thr.join();
            defer pause_attach.resume_capture.set(t.io);

            const limit = std.Io.Clock.awake.now(t.io).toMilliseconds() + 3000;
            while (true) {
                receiver.mu.lockUncancelable(t.io);
                const draining = receiver.draining != 0;
                receiver.mu.unlock(t.io);
                if (draining) break;
                if (std.Io.Clock.awake.now(t.io).toMilliseconds() >= limit) return error.DrainDidNotStart;
                try std.Thread.yield();
            }
            for (0..32) |_| try std.Thread.yield();

            try t.expect(!qw.done.load(.acquire));
            try t.expectEqual(@as(usize, 0), PullHook.destroyed_count.load(.acquire));
            try t.expectEqual(@as(usize, 1), receiver.activeQpCount(t.io));
        }

        try t.expect(qw.done.load(.acquire));
        try t.expectEqual(@as(u16, 200), pw.status);
        try t.expectEqual(@as(usize, 1), dst.imported);
        try t.expectEqual(@as(usize, 1), PullHook.destroyed_count.load(.acquire));
        try t.expectEqual(@as(usize, 0), receiver.activeQpCount(t.io));
        try t.expectEqual(@as(usize, 0), receiver.pulling);
        try t.expectEqual(@as(u64, 0), dst.reserved);
        try releaseOffer(&sender, &source, parsed.value);
    }
}

test "ParkedExportStore serves HTTP export and RDMA offer while unloaded, fails closed on import and unlinks backing file" {
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];

    var sess_id = identity;
    sess_id.ablation_key = @splat(0x42);

    var store: transfer.ParkedExportStore = .{ .allocator = a };
    defer store.deinit(t.io);
    try expectError(error.BadRequest, store.beginPark(t.io, "relative/path", "default-model", identity));
    try store.beginPark(t.io, root, "default-model", identity);
    try t.expect(store.exportIdentity(t.io) == null);
    const ids2 = [_]u32{ 7, 8 };
    const payload2 = "second-parked-session";
    try store.put(t.io, hash(session), .{ .identity = sess_id, .ids = @constCast(&ids), .payload = @constCast(payload), .import_peak = 4096 });
    try t.expect(store.exportIdentity(t.io) == null);
    try store.put(t.io, hash("session-99"), .{ .identity = identity, .ids = @constCast(&ids2), .payload = @constCast(payload2), .import_peak = 8192 });
    store.publish(t.io);

    var src_cache: Cache = .{ .readiness_error = error.IdentityPending, .parked = &store };
    var src_svc = src_cache.service();
    src_svc.session_variants = true;

    const exp = try src_svc.handleHttpExport(a, export_req);
    defer exp.deinit(a);
    try t.expectEqual(@as(u16, 200), exp.status);
    try t.expectEqual(@as(usize, ids.len), exp.token_count);
    try t.expectEqual(@as(?u64, 4096), exp.import_peak);
    const decoded = try transfer.decode(exp.body, sess_id);
    try t.expectEqualSlices(u8, token_bytes, decoded.token_bytes);
    try t.expectEqualSlices(u8, payload, decoded.payload);

    const exp2 = try src_svc.handleHttpExport(a, .{ .authorization = bearer, .body = "{\"session_key\":\"session-99\",\"deadline_ms\":5000}" });
    defer exp2.deinit(a);
    try t.expectEqual(@as(u16, 200), exp2.status);
    try t.expectEqual(@as(?u64, 8192), exp2.import_peak);
    const decoded2 = try transfer.decode(exp2.body, identity);
    try t.expectEqualStrings(payload2, decoded2.payload);

    const miss = try src_svc.handleHttpExport(a, .{ .authorization = bearer, .body = "{\"session_key\":\"missing\",\"deadline_ms\":5000}" });
    defer miss.deinit(a);
    try t.expectEqual(@as(u16, 404), miss.status);

    const imp = try src_svc.handleHttpImport(a, importReq(exp.body));
    defer imp.deinit(a);
    try t.expectEqual(@as(u16, 409), imp.status);
    try t.expect(std.mem.indexOf(u8, imp.body, "identity_pending") != null);

    var fabric = rdma.LoopbackFabric.init(a);
    defer fabric.deinit();
    var sender = rdma.Manager.init(a, fabric.transport());
    defer sender.deinit(t.io);
    var receiver = rdma.Manager.init(a, fabric.transport());
    defer receiver.deinit(t.io);
    var dst_cache: Cache = .{ .current = sess_id };
    var dst_svc = dst_cache.service();
    dst_svc.session_variants = true;

    const offer_reply = try api(&sender, &src_svc, "POST", "/v1/cache/rdma/offer", offer_request);
    defer offer_reply.deinit(a);
    try t.expectEqual(@as(u16, 200), offer_reply.status);
    const parsed_offer = try readReply(Offer, offer_reply);
    defer parsed_offer.deinit();
    try t.expectEqual(@as(u64, 4096), parsed_offer.value.import_peak);
    try connectOffer(&sender, &src_svc, &receiver, &dst_svc, parsed_offer.value);
    const pull_reply = try pullOffer(&receiver, &dst_svc, parsed_offer.value);
    defer pull_reply.deinit(a);
    try t.expectEqual(@as(u16, 200), pull_reply.status);
    try t.expectEqual(@as(usize, 1), dst_cache.imported);
    try releaseOffer(&sender, &src_svc, parsed_offer.value);

    const reset_reply = try api(&sender, &src_svc, "POST", "/v1/cache/rdma/accept", .{ .peer_id = "peer-1", .rdma_dev = "rdma_en3", .reset = true });
    defer reset_reply.deinit(a);
    try t.expectEqual(@as(u16, 200), reset_reply.status);

    const accept_reply = try api(&sender, &src_svc, "POST", "/v1/cache/rdma/accept", .{
        .peer_id = "source",
        .rdma_dev = "rdma_en3",
        .peer_gid = "fe80:0000:0000:0000:0000:0000:0000:0001",
        .peer_qpn = @as(u32, 1),
        .peer_psn = @as(u32, 7),
    });
    defer accept_reply.deinit(a);
    try t.expectEqual(@as(u16, 409), accept_reply.status);

    const pull_unloaded = try pullOffer(&sender, &src_svc, parsed_offer.value);
    defer pull_unloaded.deinit(a);
    try t.expectEqual(@as(u16, 409), pull_unloaded.status);

    var it = tmp.dir.iterate();
    try t.expect((try it.next(t.io)) == null);

    store.clear(t.io);
    try t.expect(!store.published);
    const cleared = try src_svc.handleHttpExport(a, export_req);
    defer cleared.deinit(a);
    try t.expectEqual(@as(u16, 409), cleared.status);

    // Direct store invariants: empty publish, pre-publish load 409, cap enforcement, budget billing, clearIfModel.
    const BudgetCounter = struct {
        held: u64 = 0,
        peak: u64 = 0,
        fn acquire(ctx: *anyopaque, n: u64) callconv(.c) err_name.CResult {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.held += n;
            self.peak = @max(self.peak, self.held);
            return .success();
        }
        fn release(ctx: *anyopaque, n: u64) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.held -= n;
        }
    };
    var bc: BudgetCounter = .{};
    const c_budget: transfer.Budget = .{ .ctx = &bc, .acquire = BudgetCounter.acquire, .relinquish = BudgetCounter.release };

    store.max_bytes = 24;
    try store.beginPark(t.io, root, "model-a", identity);
    store.publish(t.io);
    try t.expect(!store.published);
    try t.expectEqual(@as(?transfer.Identity, null), store.exportIdentity(t.io));

    const cap_ids = [_]u32{ 1, 2 };
    const cap_payload = "0123456789abcdef"; // 8 + 16 = 24 bytes (fits cap)
    try store.put(t.io, hash(session), .{ .identity = identity, .ids = @constCast(&cap_ids), .payload = @constCast(cap_payload), .import_peak = 4096 });
    try expectError(error.NoHeadroom, store.put(t.io, hash("session-99"), .{ .identity = identity, .ids = @constCast(&cap_ids), .payload = @constCast("x"), .import_peak = 4096 }));
    try expectError(error.IdentityPending, store.load(t.io, a, session, c_budget));
    store.publish(t.io);
    {
        const loaded = try store.load(t.io, a, session, c_budget);
        defer {
            loaded.lease.release();
            a.free(loaded.ids);
            a.free(loaded.payload);
        }
        try t.expectEqual(@as(u64, 24), bc.held);
        try t.expectEqualStrings(cap_payload, loaded.payload);
    }
    try t.expectEqual(@as(u64, 0), bc.held);
    try t.expectEqual(@as(u64, 24), bc.peak);

    store.clearIfModel(t.io, "model-other");
    try t.expect(store.exportIdentity(t.io) != null);
    store.clearIfModel(t.io, "model-a");
    try t.expect(!store.published);
    try t.expectEqual(@as(?transfer.Identity, null), store.exportIdentity(t.io));
}

test "ParkedExportStore: ioAll chunks reads and writes >= 2 GiB on Darwin" {
    const len = (2 << 30) + 4096;
    const buf = try std.posix.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(buf);

    // Model positional I/O without faulting in the intervening pages.
    const Probe = struct {
        start: [*]u8,
        done: usize = 0,

        fn advance(self: *@This(), ptr: [*]const u8, n: usize, pos: std.c.off_t) isize {
            if (ptr != self.start + self.done or pos != 17 + self.done or n > 256 << 20) return 0;
            self.done += n;
            return @intCast(n);
        }

        fn write(self: *@This(), ptr: [*]const u8, n: usize, pos: std.c.off_t) isize {
            if (self.done == 0 and ptr[0] != 1) return 0;
            if (self.done + n == len and ptr[n - 1] != 2) return 0;
            return self.advance(ptr, n, pos);
        }

        fn read(self: *@This(), ptr: [*]u8, n: usize, pos: std.c.off_t) isize {
            if (self.done == 0) ptr[0] = 3;
            if (self.done + n == len) ptr[n - 1] = 4;
            return self.advance(ptr, n, pos);
        }
    };
    var probe = Probe{ .start = buf.ptr };
    buf[0] = 1;
    buf[len - 1] = 2;
    try t.expect(transfer.ParkedExportStore.ioAll(Probe.write, &probe, buf, 17));
    try t.expectEqual(len, probe.done);
    probe.done = 0;
    try t.expect(transfer.ParkedExportStore.ioAll(Probe.read, &probe, buf, 17));
    try t.expectEqual(len, probe.done);
    try t.expectEqual(3, buf[0]);
    try t.expectEqual(4, buf[len - 1]);
    probe.done = 0;
    buf[0] = 0;
    try t.expect(!transfer.ParkedExportStore.ioAll(Probe.read, &probe, buf[0..1], std.math.maxInt(u64)));
    try t.expectEqual(0, buf[0]);
}

test "cache_rdma: expired unaccepted offers release sender links and ring leases past 32 peers" {
    var fabric = rdma.LoopbackFabric.init(a);
    defer fabric.deinit();
    var transport = fabric.transport();
    transport.qp_ring_bytes = 4096;
    var cache: Cache = .{ .capacity = 1 << 20 };
    const svc = cache.service();
    var sender = rdma.Manager.init(a, transport);
    defer sender.deinit(t.io);
    clock_ms = 0;
    sender.clock_fn = clock;
    for (0..33) |i| {
        var name: [16]u8 = undefined;
        const reply = try api(&sender, &svc, "POST", "/v1/cache/rdma/offer", .{
            .peer_id = try std.fmt.bufPrint(&name, "peer-{d}", .{i}),
            .rdma_dev = offer_request.rdma_dev,
            .session_key = session,
            .expires_ms = offer_request.expires_ms,
        });
        defer reply.deinit(a);
        try t.expectEqual(@as(u16, 200), reply.status);
        try t.expect(cache.reserved >= transport.qp_ring_bytes);
        clock_ms += @intCast(offer_request.expires_ms + 1);
        try t.expectEqual(1, sender.sweepExpired(t.io));
    }
    try t.expectEqual(0, sender.activeQpCount(t.io));
    try t.expectEqual(0, cache.reserved);
}

test "cache_rdma: offer allocation failure closes a newly opened sender" {
    var fabric = rdma.LoopbackFabric.init(a);
    defer fabric.deinit();
    var transport = fabric.transport();
    transport.qp_ring_bytes = 4096;
    var cache: Cache = .{};
    const svc = cache.service();

    // Measure the last manager allocation (Offer) without pinning an allocation count.
    var counting = t.FailingAllocator.init(a, .{});
    {
        var sender = rdma.Manager.init(counting.allocator(), transport);
        defer sender.deinit(t.io);
        const reply = try api(&sender, &svc, "POST", "/v1/cache/rdma/offer", offer_request);
        defer reply.deinit(a);
        const offer = try readReply(Offer, reply);
        defer offer.deinit();
        try releaseOffer(&sender, &svc, offer.value);
        try t.expectEqual(0, sender.activeQpCount(t.io));
        try t.expectEqual(0, cache.reserved);
    }
    var failing = t.FailingAllocator.init(a, .{ .fail_index = counting.alloc_index - 1 });
    var sender = rdma.Manager.init(failing.allocator(), transport);
    defer sender.deinit(t.io);
    const reply = try api(&sender, &svc, "POST", "/v1/cache/rdma/offer", offer_request);
    defer reply.deinit(a);
    try t.expectEqual(@as(u16, 507), reply.status);
    try t.expectEqual(0, sender.activeQpCount(t.io));
    try t.expectEqual(0, cache.reserved);
}

test "cache_rdma: observers do not stall while quiesce or sweepExpired joins a blocked offer worker" {
    const Hook = struct {
        var entered: std.Io.Event = .unset;
        var resume_ev: std.Io.Event = .unset;

        fn serve(_: *anyopaque, _: *anyopaque, _: [*]const u8, _: usize, _: *const [16]u8, _: *std.atomic.Value(c_int), _: u64, _: [*]u8, _: usize) callconv(.c) rdma.ServeStatus {
            entered.set(t.io);
            resume_ev.waitUncancelable(t.io);
            return .cancelled;
        }
    };
    const Run = struct {
        fn check(use_sweep: bool) !void {
            var fabric = rdma.LoopbackFabric.init(a);
            defer fabric.deinit();
            var tr = fabric.transport();
            tr.serve_offer = Hook.serve;
            var src: Cache = .{};
            var dst: Cache = .{};
            const source = src.service();
            const dest = dst.service();
            var sender = rdma.Manager.init(a, tr);
            defer sender.deinit(t.io);
            var receiver = rdma.Manager.init(a, fabric.transport());
            defer receiver.deinit(t.io);
            clock_ms = 0;
            sender.clock_fn = clock;
            Hook.entered = .unset;
            Hook.resume_ev = .unset;

            const reply = try api(&sender, &source, "POST", "/v1/cache/rdma/offer", offer_request);
            defer reply.deinit(a);
            const parsed = try readReply(Offer, reply);
            defer parsed.deinit();
            try connectOffer(&sender, &source, &receiver, &dest, parsed.value);
            try Hook.entered.waitTimeout(t.io, .{ .duration = .{ .raw = .fromSeconds(3), .clock = .awake } });
            if (use_sweep) clock_ms = @intCast(offer_request.expires_ms + 1);

            const Op = struct {
                removed: usize = 0,
                sweep: bool,
                fn run(self: *@This(), mgr: *rdma.Manager) void {
                    if (self.sweep) {
                        self.removed = mgr.sweepExpired(t.io);
                    } else {
                        _ = mgr.quiesce(t.io);
                    }
                }
            };
            var op: Op = .{ .sweep = use_sweep };
            const th = try std.Thread.spawn(.{}, Op.run, .{ &op, &sender });
            var joined = false;
            defer if (!joined) th.join();
            defer Hook.resume_ev.set(t.io);

            const limit = std.Io.Clock.awake.now(t.io).toMilliseconds() + 3000;
            while (true) {
                sender.mu.lockUncancelable(t.io);
                const joining = sender.offers.items.len > 0 and sender.offers.items[0].joining;
                sender.mu.unlock(t.io);
                if (joining) break;
                if (std.Io.Clock.awake.now(t.io).toMilliseconds() >= limit) return error.JoinDidNotStart;
                try std.Thread.yield();
            }
            try t.expectEqual(@as(usize, 1), sender.activeOfferCount(t.io));
            try t.expectEqual(@as(usize, 1), sender.activeQpCount(t.io));
            Hook.resume_ev.set(t.io);
            th.join();
            joined = true;
            if (use_sweep) try t.expectEqual(@as(usize, 1), op.removed);
            try t.expectEqual(@as(usize, 0), sender.activeOfferCount(t.io));
            try t.expectEqual(@as(usize, 0), sender.activeQpCount(t.io));
        }
    };
    try Run.check(true);
    try Run.check(false);
}

test "cache_rdma: quarantine blocks reset reattach and concurrent delete reports already_released" {
    const Hook = struct {
        var entered: std.Io.Event = .unset;
        var resume_ev: std.Io.Event = .unset;

        fn serve(_: *anyopaque, _: *anyopaque, _: [*]const u8, _: usize, _: *const [16]u8, _: *std.atomic.Value(c_int), _: u64, _: [*]u8, _: usize) callconv(.c) rdma.ServeStatus {
            entered.set(t.io);
            resume_ev.waitUncancelable(t.io);
            return .cancelled;
        }
    };
    const DeleteOp = struct {
        path: []const u8,
        status: ?[]const u8 = null,
        err: ?anyerror = null,
        fn run(self: *@This(), mgr: *rdma.Manager, svc: *const transfer.Service) void {
            const resp = api(mgr, svc, "DELETE", self.path, .{}) catch |err| {
                self.err = err;
                return;
            };
            defer resp.deinit(a);
            const parsed = readReply(struct { status: []const u8 }, resp) catch |err| {
                self.err = err;
                return;
            };
            defer parsed.deinit();
            self.status = a.dupe(u8, parsed.value.status) catch |err| {
                self.err = err;
                return;
            };
        }
    };
    const ResetOp = struct {
        rdma_dev: []const u8,
        http_status: u16 = 0,
        err: ?anyerror = null,
        fn run(self: *@This(), mgr: *rdma.Manager, svc: *const transfer.Service) void {
            const resp = api(mgr, svc, "POST", "/v1/cache/rdma/accept", .{
                .peer_id = offer_request.peer_id,
                .rdma_dev = self.rdma_dev,
                .reset = true,
            }) catch |err| {
                self.err = err;
                return;
            };
            defer resp.deinit(a);
            self.http_status = resp.status;
        }
    };
    const Run = struct {
        fn setup(fabric: *rdma.LoopbackFabric, src: *Cache, dst: *Cache) !struct {
            sender: rdma.Manager,
            receiver: rdma.Manager,
            source: transfer.Service,
            dest: transfer.Service,
            reply: transfer.Response,
            offer: std.json.Parsed(Offer),
        } {
            var tr = fabric.transport();
            tr.serve_offer = Hook.serve;
            const source = src.service();
            const dest = dst.service();
            var sender = rdma.Manager.init(a, tr);
            errdefer sender.deinit(t.io);
            var receiver = rdma.Manager.init(a, fabric.transport());
            errdefer receiver.deinit(t.io);
            clock_ms = 0;
            sender.clock_fn = clock;
            Hook.entered = .unset;
            Hook.resume_ev = .unset;
            const reply = try api(&sender, &source, "POST", "/v1/cache/rdma/offer", offer_request);
            errdefer reply.deinit(a);
            const parsed = try readReply(Offer, reply);
            errdefer parsed.deinit();
            try connectOffer(&sender, &source, &receiver, &dest, parsed.value);
            try Hook.entered.waitTimeout(t.io, .{ .duration = .{ .raw = .fromSeconds(3), .clock = .awake } });
            return .{ .sender = sender, .receiver = receiver, .source = source, .dest = dest, .reply = reply, .offer = parsed };
        }
        fn waitJoining(mgr: *rdma.Manager) !void {
            const limit = std.Io.Clock.awake.now(t.io).toMilliseconds() + 3000;
            while (true) {
                mgr.mu.lockUncancelable(t.io);
                const joining = mgr.offers.items.len > 0 and mgr.offers.items[0].joining;
                mgr.mu.unlock(t.io);
                if (joining) return;
                if (std.Io.Clock.awake.now(t.io).toMilliseconds() >= limit) return error.JoinDidNotStart;
                try std.Thread.yield();
            }
        }
    };

    // Case 1: quarantine winning join must not be reattached by a concurrent reset accept.
    {
        var fabric = rdma.LoopbackFabric.init(a);
        defer fabric.deinit();
        var src: Cache = .{};
        var dst: Cache = .{};
        var s = try Run.setup(&fabric, &src, &dst);
        defer s.reply.deinit(a);
        defer s.offer.deinit();
        defer s.receiver.deinit(t.io);
        defer s.sender.deinit(t.io);
        const del_path = try std.fmt.allocPrint(a, "/v1/cache/rdma/offer/{s}?clean=0", .{s.offer.value.transfer_id});
        defer a.free(del_path);

        var del_op: DeleteOp = .{ .path = del_path };
        var reset_op: ResetOp = .{ .rdma_dev = s.offer.value.rdma_dev };
        const th1 = try std.Thread.spawn(.{}, DeleteOp.run, .{ &del_op, &s.sender, &s.source });
        var th1_joined = false;
        defer if (!th1_joined) th1.join();
        defer Hook.resume_ev.set(t.io);
        try Run.waitJoining(&s.sender);

        const th2 = try std.Thread.spawn(.{}, ResetOp.run, .{ &reset_op, &s.sender, &s.source });
        var th2_joined = false;
        defer if (!th2_joined) th2.join();
        try std.Io.sleep(t.io, .fromMilliseconds(30), .awake);
        Hook.resume_ev.set(t.io);
        th1.join();
        th1_joined = true;
        th2.join();
        th2_joined = true;
        defer if (del_op.status) |st| a.free(st);

        try t.expectEqual(@as(?anyerror, null), del_op.err);
        try t.expectEqual(@as(?anyerror, null), reset_op.err);
        try t.expectEqualStrings("quarantined", del_op.status.?);
        try t.expectEqual(@as(u16, 200), reset_op.http_status);
        s.sender.mu.lockUncancelable(t.io);
        try t.expectEqual(@as(usize, 1), s.sender.offers.items.len);
        try t.expect(s.sender.offers.items[0].quarantined);
        try t.expect(s.sender.offers.items[0].link == null);
        s.sender.mu.unlock(t.io);
        const next_offer = try api(&s.sender, &s.source, "POST", "/v1/cache/rdma/offer", offer_request);
        defer next_offer.deinit(a);
        try t.expectEqual(@as(u16, 200), next_offer.status);
    }

    // Case 2: concurrent clean=1 and clean=0 deletes report already_released to the loser.
    {
        var fabric = rdma.LoopbackFabric.init(a);
        defer fabric.deinit();
        var src: Cache = .{};
        var dst: Cache = .{};
        var s = try Run.setup(&fabric, &src, &dst);
        defer s.reply.deinit(a);
        defer s.offer.deinit();
        defer s.receiver.deinit(t.io);
        defer s.sender.deinit(t.io);
        const clean_path = try std.fmt.allocPrint(a, "/v1/cache/rdma/offer/{s}?clean=1", .{s.offer.value.transfer_id});
        defer a.free(clean_path);
        const quar_path = try std.fmt.allocPrint(a, "/v1/cache/rdma/offer/{s}?clean=0", .{s.offer.value.transfer_id});
        defer a.free(quar_path);

        var op1: DeleteOp = .{ .path = clean_path };
        var op2: DeleteOp = .{ .path = quar_path };
        const th1 = try std.Thread.spawn(.{}, DeleteOp.run, .{ &op1, &s.sender, &s.source });
        var th1_joined = false;
        defer if (!th1_joined) th1.join();
        defer Hook.resume_ev.set(t.io);
        try Run.waitJoining(&s.sender);

        const th2 = try std.Thread.spawn(.{}, DeleteOp.run, .{ &op2, &s.sender, &s.source });
        var th2_joined = false;
        defer if (!th2_joined) th2.join();
        try std.Io.sleep(t.io, .fromMilliseconds(30), .awake);
        Hook.resume_ev.set(t.io);
        th1.join();
        th1_joined = true;
        th2.join();
        th2_joined = true;
        defer if (op1.status) |st| a.free(st);
        defer if (op2.status) |st| a.free(st);

        try t.expectEqual(@as(?anyerror, null), op1.err);
        try t.expectEqual(@as(?anyerror, null), op2.err);
        try t.expectEqualStrings("released", op1.status.?);
        try t.expectEqualStrings("already_released", op2.status.?);
        try t.expectEqual(@as(usize, 0), s.sender.activeOfferCount(t.io));
    }
}
