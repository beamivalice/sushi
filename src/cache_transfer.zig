//! Standalone cache transfer handlers. The caller supplies the dedicated transfer
//! credential and dispatches snapshot/attach callbacks to the inference thread.
const std = @import("std");
const http_head = @import("http_head.zig");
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
    return json(a, info[0], .{ .@"error" = .{ .reason = info[1], .message = @errorName(err) } });
}

/// Both slices transfer to the caller and must use the allocator passed to export_session.
pub const Snapshot = struct {
    identity: Identity,
    ids: []u32,
    payload: []u8,
    import_peak: u64,
    lease: Lease = .{},
};

pub const ParkedCapture = struct {
    session_tag: [32]u8,
    snapshot: Snapshot,
};

const park_magic = "SUSHIPARK01";
const park_header_len = park_magic.len + 32 + 32 + 32 + 8 + 4;
const default_park_max_bytes: u64 = 4 * 1024 * 1024 * 1024;

/// SSD-backed export archive populated when the default model unloads so in-flight
/// or post-unload `/v1/cache/export` and `/v1/cache/rdma/offer` requests can still
/// transfer parked sessions instead of failing with `409 identity_pending`.
pub const ParkedExportStore = struct {
    mu: std.Io.Mutex = .init,
    allocator: Allocator,
    identity: ?Identity = null,
    dir_path: ?[]u8 = null,
    entries: std.AutoHashMapUnmanaged([32]u8, Entry) = .empty,
    total_bytes: u64 = 0,
    max_bytes: u64 = default_park_max_bytes,

    pub const Entry = struct {
        import_peak: u64,
        byte_len: u64,
        token_count: usize,
    };

    pub fn init(allocator: Allocator) ParkedExportStore {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *ParkedExportStore, io: std.Io) void {
        self.clear(io);
        self.entries.deinit(self.allocator);
    }

    pub fn clear(self: *ParkedExportStore, io: std.Io) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.clearLocked(io);
    }

    fn clearLocked(self: *ParkedExportStore, io: std.Io) void {
        if (self.dir_path) |dir| {
            deleteTreeAbs(io, dir);
            self.allocator.free(dir);
            self.dir_path = null;
        }
        self.entries.clearRetainingCapacity();
        self.identity = null;
        self.total_bytes = 0;
    }

    pub fn beginPark(self: *ParkedExportStore, io: std.Io, dir_path: []const u8, id: Identity) !void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.clearLocked(io);
        deleteTreeAbs(io, dir_path);
        try std.Io.Dir.createDirAbsolute(io, dir_path, .default_dir);
        if (std.fmt.allocPrintSentinel(self.allocator, "{s}", .{dir_path}, 0)) |zpath| {
            defer self.allocator.free(zpath);
            _ = std.c.chmod(zpath, 0o700);
        } else |_| {}
        errdefer deleteTreeAbs(io, dir_path);
        self.dir_path = try self.allocator.dupe(u8, dir_path);
        self.identity = id;
    }

    pub fn put(self: *ParkedExportStore, io: std.Io, session_tag: [32]u8, snap: Snapshot) !void {
        if (snap.ids.len > std.math.maxInt(u32)) return error.TooLarge;
        const ids_bytes = try std.math.mul(usize, snap.ids.len, 4);
        const total = try std.math.add(usize, try std.math.add(usize, park_header_len, ids_bytes), snap.payload.len);

        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        const dir_path = self.dir_path orelse return error.IdentityPending;
        if (self.total_bytes +| total > self.max_bytes) return error.NoHeadroom;

        var buf = try self.allocator.alloc(u8, total);
        defer self.allocator.free(buf);
        var pos: usize = 0;
        @memcpy(buf[pos..][0..park_magic.len], park_magic);
        pos += park_magic.len;
        @memcpy(buf[pos..][0..32], &snap.identity.pack_identity);
        pos += 32;
        @memcpy(buf[pos..][0..32], &snap.identity.settings_key);
        pos += 32;
        @memcpy(buf[pos..][0..32], &snap.identity.ablation_key);
        pos += 32;
        std.mem.writeInt(u64, buf[pos..][0..8], snap.import_peak, .little);
        pos += 8;
        std.mem.writeInt(u32, buf[pos..][0..4], @intCast(snap.ids.len), .little);
        pos += 4;
        for (snap.ids) |tok| {
            std.mem.writeInt(u32, buf[pos..][0..4], tok, .little);
            pos += 4;
        }
        @memcpy(buf[pos..][0..snap.payload.len], snap.payload);

        const hex = std.fmt.bytesToHex(session_tag, .lower);
        const file_name = try std.fmt.allocPrint(self.allocator, "{s}.sushipark", .{&hex});
        defer self.allocator.free(file_name);

        var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
        defer dir.close(io);
        try dir.writeFile(io, .{ .sub_path = file_name, .data = buf });
        if (std.fmt.allocPrintSentinel(self.allocator, "{s}/{s}", .{ dir_path, file_name }, 0)) |zpath| {
            defer self.allocator.free(zpath);
            _ = std.c.chmod(zpath, 0o600);
        } else |_| {}

        const prev_len = if (self.entries.get(session_tag)) |e| e.byte_len else 0;
        try self.entries.put(self.allocator, session_tag, .{
            .import_peak = snap.import_peak,
            .byte_len = total,
            .token_count = snap.ids.len,
        });
        self.total_bytes = self.total_bytes -| prev_len +| total;
    }

    pub fn exportIdentity(self: *ParkedExportStore, io: std.Io) ?Identity {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.entries.count() == 0) return null;
        return self.identity;
    }

    pub fn count(self: *ParkedExportStore, io: std.Io) usize {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.entries.count();
    }

    pub fn load(self: *ParkedExportStore, io: std.Io, a: Allocator, session_key: []const u8, budget: ?Budget) !Snapshot {
        const session_tag = digest(session_key);
        const opened = blk: {
            self.mu.lockUncancelable(io);
            defer self.mu.unlock(io);
            const dir_path = self.dir_path orelse return error.IdentityPending;
            if (self.identity == null or self.entries.count() == 0) return error.IdentityPending;
            const entry = self.entries.get(session_tag) orelse return error.NotFound;

            const hex = std.fmt.bytesToHex(session_tag, .lower);
            const abs_path = try std.fmt.allocPrint(a, "{s}/{s}.sushipark", .{ dir_path, &hex });
            defer a.free(abs_path);
            const f = std.Io.Dir.openFileAbsolute(io, abs_path, .{}) catch return error.NotFound;
            break :blk .{ .file = f, .byte_len = entry.byte_len };
        };
        defer opened.file.close(io);

        // Reserve budget and read after releasing `self.mu` so budget callbacks that inspect
        // `count()` cannot self-deadlock and concurrent transfers read from SSD in parallel.
        const lease = if (budget) |b| try b.reserve(opened.byte_len) else Lease{};
        errdefer lease.release();

        var rb: [8192]u8 = undefined;
        var rs = opened.file.reader(io, &rb);
        const limit = std.math.cast(usize, opened.byte_len) orelse return error.TooLarge;
        const raw = rs.interface.allocRemaining(a, .limited(limit +| 1)) catch return error.InvalidEnvelope;
        defer a.free(raw);
        if (raw.len < park_header_len or !std.mem.startsWith(u8, raw, park_magic)) return error.InvalidEnvelope;

        var pos: usize = park_magic.len;
        const id: Identity = .{
            .pack_identity = raw[pos..][0..32].*,
            .settings_key = raw[pos + 32 ..][0..32].*,
            .ablation_key = raw[pos + 64 ..][0..32].*,
        };
        pos += 96;
        const import_peak = std.mem.readInt(u64, raw[pos..][0..8], .little);
        pos += 8;
        const ids_len = std.mem.readInt(u32, raw[pos..][0..4], .little);
        pos += 4;
        const ids_bytes = try std.math.mul(usize, ids_len, 4);
        if (pos + ids_bytes > raw.len) return error.InvalidEnvelope;

        const ids = try a.alloc(u32, ids_len);
        errdefer a.free(ids);
        for (ids, 0..) |*tok, i| {
            tok.* = std.mem.readInt(u32, raw[pos + i * 4 ..][0..4], .little);
        }
        pos += ids_bytes;
        const payload = try a.dupe(u8, raw[pos..]);
        errdefer a.free(payload);

        return .{
            .identity = id,
            .ids = ids,
            .payload = payload,
            .import_peak = import_peak,
            .lease = lease,
        };
    }

    fn deleteTreeAbs(io: std.Io, dir_abs: []const u8) void {
        const parent = std.fs.path.dirname(dir_abs) orelse return;
        const name = std.fs.path.basename(dir_abs);
        var pd = std.Io.Dir.openDirAbsolute(io, parent, .{ .iterate = true }) catch return;
        defer pd.close(io);
        pd.deleteTree(io, name) catch {};
    }
};

/// In production these hooks charge the shared byte ledger before allocation.
pub const Budget = struct {
    ctx: *anyopaque,
    acquire: *const fn (*anyopaque, u64) anyerror!void,
    relinquish: *const fn (*anyopaque, u64) void,

    pub fn reserve(self: Budget, bytes: u64) !Lease {
        try self.acquire(self.ctx, bytes);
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

pub const Service = struct {
    ctx: *anyopaque,
    version: []const u8,
    /// Attach validates the embedded profile descriptor against the local registry.
    session_variants: bool = false,
    key: ?TransferKey,
    budget: ?Budget = null,
    /// Optional export-specific budget used when serving SSD-parked exports after model unload.
    export_budget: ?Budget = null,
    identity: *const fn (*anyopaque) anyerror!Identity,
    /// Optional export-specific identity hook; falls back to `identity` when null.
    export_identity: ?*const fn (*anyopaque) anyerror!Identity = null,
    headroom: *const fn (*anyopaque, u64) anyerror!void,
    export_session: *const fn (*anyopaque, Allocator, []const u8, ?u64) anyerror!Snapshot,
    /// On the inference thread, recheck identity, reserve actual peak bytes and
    /// validate the architecture payload before publishing any cache entry.
    import_session: *const fn (*anyopaque, []const u8, Decoded, ?u64) anyerror!void,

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
        _ = try self.identity(self.ctx);
    }

    pub fn readyForExport(self: *const Service) !void {
        const id_fn = self.export_identity orelse self.identity;
        _ = try id_fn(self.ctx);
    }

    pub fn admit(self: *const Service, peak: u64) !void {
        try self.headroom(self.ctx, peak);
    }

    pub fn reserve(self: *const Service, bytes: u64) !Lease {
        return if (self.budget) |b| try b.reserve(bytes) else .{};
    }

    pub fn reserveForExport(self: *const Service, bytes: u64) !Lease {
        return if (self.export_budget orelse self.budget) |b| try b.reserve(bytes) else .{};
    }

    pub fn renderPropsFragment(self: *const Service, a: Allocator, rdma: bool) ![]u8 {
        return self.renderPropsFor(a, rdma, self.identity(self.ctx) catch null);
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

    fn preflight(self: *const Service, req: Request) !Identity {
        if (self.key == null) return error.TransferDisabled;
        if (!self.authorized(req)) return error.Unauthorized;
        if (!std.mem.eql(u8, req.method, "POST")) return error.MethodNotAllowed;
        return self.identity(self.ctx);
    }

    fn exportPreflight(self: *const Service, req: Request) !Identity {
        if (self.key == null) return error.TransferDisabled;
        if (!self.authorized(req)) return error.Unauthorized;
        if (!std.mem.eql(u8, req.method, "POST")) return error.MethodNotAllowed;
        const id_fn = self.export_identity orelse self.identity;
        return id_fn(self.ctx);
    }

    pub fn handleHttpExport(self: *const Service, a: Allocator, req: Request) !Response {
        var id = self.exportPreflight(req) catch |err| return failure(a, err);
        const Args = struct { session_key: []const u8, deadline_ms: ?u64 = null };
        const parsed = std.json.parseFromSlice(Args, a, req.body, .{ .ignore_unknown_fields = true }) catch |err|
            return failure(a, if (err == error.OutOfMemory) err else error.BadRequest);
        defer parsed.deinit();
        const args = parsed.value;
        if (args.session_key.len == 0 or args.deadline_ms == 0) return failure(a, error.BadRequest);
        const snap = self.export_session(self.ctx, a, args.session_key, args.deadline_ms) catch |err| return failure(a, err);
        defer snap.lease.release();
        defer a.free(snap.ids);
        defer a.free(snap.payload);
        if (self.session_variants) id.ablation_key = snap.identity.ablation_key;
        if (!std.meta.eql(id, snap.identity)) return failure(a, error.IdentityMismatch);
        const size = envelopeSize(snap.ids.len, snap.payload.len) catch |err| return failure(a, err);
        const lease = self.reserveForExport(size) catch |err| return failure(a, err);
        const body = encode(a, id, snap.ids, snap.payload) catch |err| {
            lease.release();
            return failure(a, err);
        };
        return .{ .status = 200, .content_type = "application/octet-stream", .body = body, .token_count = snap.ids.len, .import_peak = @max(body.len, snap.import_peak), .lease = lease };
    }

    pub fn handleHttpImport(self: *const Service, a: Allocator, req: Request) !Response {
        const id = self.preflight(req) catch |err| return failure(a, err);
        const session = req.session_key orelse return failure(a, error.BadRequest);
        if (session.len == 0 or req.deadline_ms == 0) return failure(a, error.BadRequest);
        const view = decodeWithVariant(req.body, id, self.session_variants) catch |err| return failure(a, err);
        const total_peak = @max(req.body.len, req.import_peak orelse 0);
        const extra_peak = total_peak -| req.reserved_bytes;
        if (extra_peak > 0) self.admit(extra_peak) catch |err| return failure(a, err);
        // Prepare the reply before committing an import, so an allocation
        // failure after attach cannot turn a successful import into a retry.
        const result = try json(a, 200, .{ .status = "imported", .bytes = req.body.len, .tokens = view.token_bytes.len / 4 });
        self.import_session(self.ctx, session, view, req.deadline_ms) catch |err| {
            result.deinit(a);
            return failure(a, err);
        };
        return result;
    }
};
