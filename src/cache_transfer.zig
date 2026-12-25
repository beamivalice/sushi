//! Standalone cache transfer handlers. The caller supplies the dedicated transfer
//! credential and dispatches snapshot/attach callbacks to the inference thread.
const std = @import("std");
const http_head = @import("http_head.zig");
const err_name = @import("err_name.zig");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Identity = struct {
    pack_identity: [32]u8,
    settings_key: [32]u8,
    ablation_key: [32]u8 = @splat(0),
};

const magic = "SUSHICACHE01";
const version_offset = magic.len;
const pack_offset = version_offset + 4;
const settings_offset = pack_offset + 32;
const ablation_offset = settings_offset + 32;
const count_offset = ablation_offset + 32;
const ids_offset = count_offset + 4;
const digest_len = Sha256.digest_length;

fn digest(bytes: []const u8) [32]u8 {
    var out: [32]u8 = undefined;
    Sha256.hash(bytes, &out, .{});
    return out;
}

fn envelopeSize(tokens: usize, payload: usize) !usize {
    if (tokens > std.math.maxInt(u32)) return error.TooLarge;
    const token_bytes = try std.math.mul(usize, tokens, 4);
    return std.math.add(usize, try std.math.add(usize, ids_offset + digest_len, token_bytes), payload);
}

pub fn encode(a: Allocator, id: Identity, ids: []const u32, payload: []const u8) ![]u8 {
    const buf = try a.alloc(u8, try envelopeSize(ids.len, payload.len));
    const end = buf.len - digest_len;
    const payload_offset = end - payload.len;
    @memcpy(buf[0..magic.len], magic);
    std.mem.writeInt(u32, buf[version_offset..][0..4], 1, .little);
    buf[pack_offset..][0..32].* = id.pack_identity;
    buf[settings_offset..][0..32].* = id.settings_key;
    buf[ablation_offset..][0..32].* = id.ablation_key;
    std.mem.writeInt(u32, buf[count_offset..][0..4], @intCast(ids.len), .little);
    for (ids, 0..) |token, i| std.mem.writeInt(u32, buf[ids_offset + 4 * i ..][0..4], token, .little);
    @memcpy(buf[payload_offset..end], payload);
    buf[end..][0..digest_len].* = digest(buf[0..end]);
    return buf;
}

pub const Decoded = struct {
    identity: Identity,
    token_bytes: []const u8,
    payload: []const u8,

    pub fn token(self: Decoded, index: usize) u32 {
        return std.mem.readInt(u32, self.token_bytes[index * 4 ..][0..4], .little);
    }
};

pub fn decode(buf: []const u8, expected: Identity) !Decoded {
    return decodeWithVariant(buf, expected, false);
}

fn decodeWithVariant(buf: []const u8, expected: Identity, session_variants: bool) !Decoded {
    if (buf.len < ids_offset + digest_len or !std.mem.startsWith(u8, buf, magic) or
        std.mem.readInt(u32, buf[version_offset..][0..4], .little) != 1) return error.InvalidEnvelope;
    const end = buf.len - digest_len;
    if (!std.mem.eql(u8, &digest(buf[0..end]), buf[end..])) return error.BadChecksum;
    const actual: Identity = .{
        .pack_identity = buf[pack_offset..][0..32].*,
        .settings_key = buf[settings_offset..][0..32].*,
        .ablation_key = buf[ablation_offset..][0..32].*,
    };
    var want = expected;
    if (session_variants) want.ablation_key = actual.ablation_key;
    if (!std.meta.eql(want, actual)) return error.IdentityMismatch;
    const count = std.mem.readInt(u32, buf[count_offset..][0..4], .little);
    if (count > (end - ids_offset) / 4) return error.InvalidEnvelope;
    const payload_offset = ids_offset + @as(usize, count) * 4;
    return .{ .identity = actual, .token_bytes = buf[ids_offset..payload_offset], .payload = buf[payload_offset..end] };
}

pub const Request = struct {
    method: []const u8 = "POST",
    path: []const u8 = "",
    authorization: ?[]const u8 = null,
    session_key: ?[]const u8 = null,
    import_peak: ?u64 = null,
    deadline_ms: ?u64 = null,
    /// Bytes already reserved in `Service.budget` for `body` by the transport layer (HTTP/RDMA),
    /// so `handleHttpImport` does not double-subtract them from headroom.
    reserved_bytes: u64 = 0,
    body: []const u8 = "",

    /// Borrow the head already validated by the server's request reader.
    pub fn fromHead(head: []const u8, body: []const u8) !Request {
        const line = http_head.requestLine(head);
        return .{
            .method = line.method,
            .path = line.target,
            .authorization = try single(head, "Authorization"),
            .session_key = try single(head, "X-Session-Key"),
            .import_peak = try number(head, "X-Cache-Import-Peak"),
            .deadline_ms = try number(head, "X-Cache-Deadline-Ms"),
            .body = body,
        };
    }

    fn single(head: []const u8, name: []const u8) !?[]const u8 {
        var fields = http_head.fields(head, name);
        const first = fields.next();
        if (fields.next() != null) return error.BadRequest;
        return first;
    }

    fn number(head: []const u8, name: []const u8) !?u64 {
        const raw = try single(head, name) orelse return null;
        return http_head.digits(raw, 10) orelse error.BadRequest;
    }
};

pub const Response = struct {
    status: u16,
    body: []u8,
    content_type: []const u8 = "application/json",
    import_peak: ?u64 = null,
    token_count: usize = 0,
    lease: Lease = .{},

    pub fn deinit(self: Response, a: Allocator) void {
        a.free(self.body);
        self.lease.release();
    }

    pub fn extraHeaders(self: Response, buf: []u8) ![]const u8 {
        const peak = self.import_peak orelse return "";
        return std.fmt.bufPrint(buf, "X-Cache-Import-Peak: {d}\r\nX-Cache-Tokens: {d}\r\n", .{ peak, self.token_count });
    }
};

pub fn json(a: Allocator, status: u16, value: anytype) !Response {
    return .{ .status = status, .body = try std.json.Stringify.valueAlloc(a, value, .{}) };
}

pub fn failure(a: Allocator, err: anyerror) !Response {
    const info: struct { u16, []const u8 } = switch (err) {
        error.Unauthorized => .{ 401, "unauthorized" },
        error.MethodNotAllowed => .{ 405, "method_not_allowed" },
        error.BadRequest => .{ 400, "bad_request" },
        error.NotFound => .{ 404, "cache_miss" },
        error.TransferDisabled => .{ 404, "transfer_disabled" },
        error.IdentityPending => .{ 409, "identity_pending" },
        error.Duplicate => .{ 409, "duplicate" },
        error.CommitDeclined => .{ 409, "commit_declined" },
        error.UnsupportedModel => .{ 422, "unsupported_model" },
        error.IdentityMismatch => .{ 422, "identity_mismatch" },
        error.BadChecksum, error.InvalidEnvelope => .{ 400, "invalid_envelope" },
        error.NoHeadroom, error.TooLarge, error.Overflow => .{ 413, "memory_refused" },
        error.OutOfMemory => .{ 507, "no_memory" },
        error.Draining, error.Follower, error.Unavailable => .{ 503, "unavailable" },
        error.Timeout => .{ 408, "deadline_exceeded" },
        else => .{ 500, "internal_error" },
    };
    return json(a, info[0], .{ .@"error" = .{ .reason = info[1], .message = err_name.format(err) } });
}

/// Both slices transfer to the caller and must use the allocator passed to export_session.
pub const Snapshot = struct {
    identity: Identity,
    ids: []u32,
    payload: []u8,
    import_peak: u64,
    lease: Lease = .{},
};

const park_max_bytes: u64 = 4 << 30;

/// Unlinked-fd SSD archive of parked snapshots populated on default-model unload/evict.
/// Created `O_CREAT|O_EXCL|O_NOFOLLOW` (0600) and unlinked before writing so no other process
/// can open or tamper with it and the kernel reclaims it on exit/crash.
pub const ParkedExportStore = struct {
    mu: std.Io.Mutex = .init,
    allocator: Allocator,
    model_id: ?[]u8 = null,
    identity: ?Identity = null,
    fd: ?std.c.fd_t = null,
    published: bool = false,
    entries: std.AutoHashMapUnmanaged([32]u8, Entry) = .empty,
    total_bytes: u64 = 0,
    max_bytes: u64 = park_max_bytes,

    const Entry = struct { offset: u64, ids_len: usize, payload_len: usize, import_peak: u64, ablation_key: [32]u8 };

    pub fn deinit(self: *ParkedExportStore, io: std.Io) void {
        self.clear(io);
        self.entries.deinit(self.allocator);
    }

    pub fn clear(self: *ParkedExportStore, io: std.Io) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.clearLocked();
    }

    pub fn clearIfModel(self: *ParkedExportStore, io: std.Io, model_id: []const u8) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.model_id) |m| if (std.mem.eql(u8, m, model_id)) self.clearLocked();
    }

    pub fn publish(self: *ParkedExportStore, io: std.Io) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.fd != null and self.entries.count() > 0) self.published = true;
    }

    fn clearLocked(self: *ParkedExportStore) void {
        if (self.fd) |fd| _ = std.c.close(fd);
        self.fd = null;
        self.published = false;
        if (self.model_id) |m| self.allocator.free(m);
        self.model_id = null;
        self.entries.clearRetainingCapacity();
        self.identity = null;
        self.total_bytes = 0;
    }

    pub fn beginPark(self: *ParkedExportStore, io: std.Io, base_dir: []const u8, model_id: []const u8, id: Identity) !void {
        if (!std.fs.path.isAbsolute(base_dir)) return error.BadRequest;
        var segs = std.mem.tokenizeScalar(u8, base_dir, '/');
        while (segs.next()) |seg| if (std.mem.eql(u8, seg, "..")) return error.BadRequest;
        const root = std.mem.trimEnd(u8, base_dir, "/");

        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.clearLocked();
        for (0..8) |_| {
            var rnd: [16]u8 = undefined;
            io.random(&rnd);
            const path = try std.fmt.allocPrintSentinel(self.allocator, "{s}/sushi-park-{s}", .{ root, &std.fmt.bytesToHex(rnd, .lower) }, 0);
            defer self.allocator.free(path);
            const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(std.c.mode_t, 0o600));
            if (fd < 0) {
                if (std.posix.errno(fd) == .EXIST) continue;
                return error.Unavailable;
            }
            if (std.c.unlink(path.ptr) != 0) {
                _ = std.c.close(fd);
                return error.Unavailable;
            }
            self.model_id = self.allocator.dupe(u8, model_id) catch |err| {
                _ = std.c.close(fd);
                return err;
            };
            self.fd = fd;
            self.identity = id;
            return;
        }
        return error.Unavailable;
    }

    pub fn put(self: *ParkedExportStore, io: std.Io, session_tag: [32]u8, snap: Snapshot) !void {
        const id_bytes = std.mem.sliceAsBytes(snap.ids);
        const total = try std.math.add(usize, id_bytes.len, snap.payload.len);
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        const fd = self.fd orelse return error.IdentityPending;
        if (self.total_bytes +| total > self.max_bytes) return error.NoHeadroom;
        if (!ioAll(std.c.pwrite, fd, id_bytes, self.total_bytes) or !ioAll(std.c.pwrite, fd, snap.payload, self.total_bytes + id_bytes.len)) return error.Unavailable;
        try self.entries.put(self.allocator, session_tag, .{ .offset = self.total_bytes, .ids_len = snap.ids.len, .payload_len = snap.payload.len, .import_peak = snap.import_peak, .ablation_key = snap.identity.ablation_key });
        self.total_bytes += total;
    }

    pub fn exportIdentity(self: *ParkedExportStore, io: std.Io) ?Identity {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return if (self.published) self.identity else null;
    }

    pub fn load(self: *ParkedExportStore, io: std.Io, a: Allocator, session_key: []const u8, budget: Budget) !Snapshot {
        const opened = blk: {
            self.mu.lockUncancelable(io);
            defer self.mu.unlock(io);
            if (!self.published) return error.IdentityPending;
            const fd = self.fd orelse return error.IdentityPending;
            const entry = self.entries.get(digest(session_key)) orelse return error.NotFound;
            const dup_fd = std.c.fcntl(fd, std.c.F.DUPFD_CLOEXEC, @as(c_int, 0));
            if (dup_fd < 0) return error.Unavailable;
            break :blk .{ .fd = dup_fd, .entry = entry, .base_id = self.identity.? };
        };
        defer _ = std.c.close(opened.fd);

        const id_bytes = opened.entry.ids_len * @sizeOf(u32);
        const lease = try budget.reserve(id_bytes +| opened.entry.payload_len);
        errdefer lease.release();
        const ids = try a.alloc(u32, opened.entry.ids_len);
        errdefer a.free(ids);
        const payload = try a.alloc(u8, opened.entry.payload_len);
        errdefer a.free(payload);
        if (!ioAll(std.c.pread, opened.fd, std.mem.sliceAsBytes(ids), opened.entry.offset) or
            !ioAll(std.c.pread, opened.fd, payload, opened.entry.offset + id_bytes)) return error.InvalidEnvelope;
        var id = opened.base_id;
        id.ablation_key = opened.entry.ablation_key;
        return .{ .identity = id, .ids = ids, .payload = payload, .import_peak = opened.entry.import_peak, .lease = lease };
    }

    pub fn ioAll(comptime op: anytype, fd: anytype, buf: anytype, base: u64) bool {
        // Darwin rejects positional I/O lengths above INT_MAX.
        const max_io_chunk: usize = 256 << 20;
        var off: usize = 0;
        while (off < buf.len) {
            const pos = std.math.add(u64, base, off) catch return false;
            const offset = std.math.cast(std.c.off_t, pos) orelse return false;
            const n = op(fd, buf[off..].ptr, @min(buf.len - off, max_io_chunk), offset);
            if (n < 0) {
                if (std.posix.errno(n) == .INTR) continue;
                return false;
            }
            if (n == 0) return false;
            off += @intCast(n);
        }
        return true;
    }
};

/// In production these hooks charge the shared byte ledger before allocation.
pub const Budget = struct {
    ctx: *anyopaque,
    acquire: *const fn (*anyopaque, u64) callconv(.c) err_name.CResult,
    relinquish: *const fn (*anyopaque, u64) callconv(.c) void,

    pub fn reserve(self: Budget, bytes: u64) !Lease {
        try self.acquire(self.ctx, bytes).unwrap();
        return .{ .budget = self, .bytes = bytes };
    }
};

pub const Lease = struct {
    budget: ?Budget = null,
    bytes: u64 = 0,

    pub fn release(self: Lease) void {
        if (self.budget) |b| b.relinquish(b.ctx, self.bytes);
    }
};

/// The caller supplies the digest returned by the launch-time key file reader.
pub const TransferKey = struct {
    sha256: [32]u8,

    pub fn init(key_digest: [32]u8, serving_key: ?[]const u8, internal_digest: ?[32]u8) !TransferKey {
        if (serving_key) |key| {
            const trimmed = std.mem.trim(u8, key, " \t\r\n");
            if (trimmed.len > 0 and std.crypto.timing_safe.eql([32]u8, key_digest, digest(trimmed))) return error.KeyReused;
        }
        if (internal_digest) |hash| {
            if (std.crypto.timing_safe.eql([32]u8, key_digest, hash)) return error.KeyReused;
        }
        return .{ .sha256 = key_digest };
    }
};

pub const IdentityFn = *const fn (*anyopaque, *Identity) callconv(.c) err_name.CResult;
pub const HeadroomFn = *const fn (*anyopaque, u64) callconv(.c) err_name.CResult;
pub const ExportSessionFn = *const fn (*anyopaque, *const Allocator, [*]const u8, usize, bool, u64, *Snapshot) callconv(.c) err_name.CResult;
pub const ImportSessionFn = *const fn (*anyopaque, [*]const u8, usize, *const Decoded, bool, u64) callconv(.c) err_name.CResult;

pub const Service = struct {
    ctx: *anyopaque,
    version: []const u8,
    /// Attach validates the embedded profile descriptor against the local registry.
    session_variants: bool = false,
    key: ?TransferKey,
    budget: ?Budget = null,
    identity: IdentityFn,
    /// Optional export-specific identity hook; falls back to `identity` when null.
    export_identity: ?IdentityFn = null,
    headroom: HeadroomFn,
    export_session: ExportSessionFn,
    /// On the inference thread, recheck identity, reserve actual peak bytes and
    /// validate the architecture payload before publishing any cache entry.
    import_session: ImportSessionFn,

    fn callIdentity(id_fn: IdentityFn, ctx: *anyopaque) !Identity {
        var out: Identity = undefined;
        try id_fn(ctx, &out).unwrap();
        return out;
    }

    pub fn authorizedHeader(self: *const Service, authorization: ?[]const u8) bool {
        const header = authorization orelse return false;
        const key = self.key orelse return false;
        const prefix = "Bearer ";
        if (header.len <= prefix.len or !std.ascii.eqlIgnoreCase(header[0..prefix.len], prefix)) return false;
        const token = std.mem.trim(u8, header[prefix.len..], " \t\r\n");
        if (token.len == 0) return false;
        return std.crypto.timing_safe.eql([32]u8, key.sha256, digest(token));
    }

    pub fn authorized(self: *const Service, req: Request) bool {
        return self.authorizedHeader(req.authorization);
    }

    pub fn ready(self: *const Service) !void {
        _ = try callIdentity(self.identity, self.ctx);
    }

    pub fn readyForExport(self: *const Service) !void {
        _ = try callIdentity(self.export_identity orelse self.identity, self.ctx);
    }

    pub fn admit(self: *const Service, peak: u64) !void {
        try self.headroom(self.ctx, peak).unwrap();
    }

    pub fn reserve(self: *const Service, bytes: u64) !Lease {
        return if (self.budget) |b| try b.reserve(bytes) else .{};
    }

    pub fn renderPropsFragment(self: *const Service, a: Allocator, rdma: bool) ![]u8 {
        return self.renderPropsFor(a, rdma, callIdentity(self.identity, self.ctx) catch null);
    }

    pub fn renderPropsFor(self: *const Service, a: Allocator, rdma: bool, id: ?Identity) ![]u8 {
        const enabled = self.key != null;
        const pack = if (id) |i| std.fmt.bytesToHex(i.pack_identity, .lower) else null;
        const settings = if (id) |i| std.fmt.bytesToHex(i.settings_key, .lower) else null;
        return std.json.Stringify.valueAlloc(a, .{
            .server_version = self.version,
            .cache_transfer = .{ .enabled = enabled, .http = enabled, .rdma = enabled and rdma },
            .pack_identity = if (pack) |*v| @as([]const u8, v) else null,
            .settings_key = if (settings) |*v| @as([]const u8, v) else null,
        }, .{});
    }

    fn preflight(self: *const Service, req: Request, id_fn: IdentityFn) !Identity {
        if (self.key == null) return error.TransferDisabled;
        if (!self.authorized(req)) return error.Unauthorized;
        if (!std.mem.eql(u8, req.method, "POST")) return error.MethodNotAllowed;
        return callIdentity(id_fn, self.ctx);
    }

    pub fn handleHttpExport(self: *const Service, a: Allocator, req: Request) !Response {
        var id = self.preflight(req, self.export_identity orelse self.identity) catch |err| return failure(a, err);
        const Args = struct { session_key: []const u8, deadline_ms: ?u64 = null };
        const parsed = std.json.parseFromSlice(Args, a, req.body, .{ .ignore_unknown_fields = true }) catch |err|
            return failure(a, if (err == error.OutOfMemory) err else error.BadRequest);
        defer parsed.deinit();
        const args = parsed.value;
        if (args.session_key.len == 0 or args.deadline_ms == 0) return failure(a, error.BadRequest);
        var snap: Snapshot = undefined;
        self.export_session(
            self.ctx,
            &a,
            args.session_key.ptr,
            args.session_key.len,
            args.deadline_ms != null,
            args.deadline_ms orelse 0,
            &snap,
        ).unwrap() catch |err| return failure(a, err);
        defer snap.lease.release();
        defer a.free(snap.ids);
        defer a.free(snap.payload);
        if (self.session_variants) id.ablation_key = snap.identity.ablation_key;
        if (!std.meta.eql(id, snap.identity)) return failure(a, error.IdentityMismatch);
        const size = envelopeSize(snap.ids.len, snap.payload.len) catch |err| return failure(a, err);
        const lease = self.reserve(size) catch |err| return failure(a, err);
        const body = encode(a, id, snap.ids, snap.payload) catch |err| {
            lease.release();
            return failure(a, err);
        };
        return .{ .status = 200, .content_type = "application/octet-stream", .body = body, .token_count = snap.ids.len, .import_peak = @max(body.len, snap.import_peak), .lease = lease };
    }

    pub fn handleHttpImport(self: *const Service, a: Allocator, req: Request) !Response {
        const id = self.preflight(req, self.identity) catch |err| return failure(a, err);
        const session = req.session_key orelse return failure(a, error.BadRequest);
        if (session.len == 0 or req.deadline_ms == 0) return failure(a, error.BadRequest);
        const view = decodeWithVariant(req.body, id, self.session_variants) catch |err| return failure(a, err);
        const total_peak = @max(req.body.len, req.import_peak orelse 0);
        const extra_peak = total_peak -| req.reserved_bytes;
        if (extra_peak > 0) self.admit(extra_peak) catch |err| return failure(a, err);
        // Prepare the reply before committing an import, so an allocation
        // failure after attach cannot turn a successful import into a retry.
        const result = try json(a, 200, .{ .status = "imported", .bytes = req.body.len, .tokens = view.token_bytes.len / 4 });
        self.import_session(
            self.ctx,
            session.ptr,
            session.len,
            &view,
            req.deadline_ms != null,
            req.deadline_ms orelse 0,
        ).unwrap() catch |err| {
            result.deinit(a);
            return failure(a, err);
        };
        return result;
    }
};

comptime {
    err_name.assertNoRawErrors(Budget);
    err_name.assertNoRawErrors(Service);
    err_name.assertKnown(error{
        Unauthorized,
        MethodNotAllowed,
        BadRequest,
        NotFound,
        TransferDisabled,
        IdentityPending,
        Duplicate,
        CommitDeclined,
        UnsupportedModel,
        IdentityMismatch,
        BadChecksum,
        InvalidEnvelope,
        NoHeadroom,
        TooLarge,
        Overflow,
        OutOfMemory,
        Draining,
        Follower,
        Unavailable,
        Timeout,
    });
}
