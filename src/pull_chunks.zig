//! Parallel ranged download planning, chunk-completion bitmap persistence (`.partial.state`),
//! resume reconciliation (parallel <-> single-stream), and HTTP Range response classification.
//! MLX-free host-tier leaf (`src/tests_host_core.zig`).
const std = @import("std");
const json_text = @import("text/json_text.zig");
const expectError = @import("test_expect.zig").expectError;

/// Default minimum file size before parallel multi-connection downloads engage (16 MiB).
pub const default_parallel_min_bytes: u64 = 16 * 1024 * 1024;
/// Default target chunk size per ranged worker request (16 MiB).
pub const default_chunk_bytes: u64 = 16 * 1024 * 1024;
/// Upper bound on chunks per file so `.partial.state` bitmaps stay bounded (65536 chunks = 8 KiB bitmap).
pub const max_chunks: usize = 65536;
const state_version: u32 = 1;
const max_state_file_bytes: usize = 256 * 1024;

fn parseEnvU64(name: [*:0]const u8) ?u64 {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (s.len == 0) return null;
    for (s) |c| if (!std.ascii.isDigit(c)) return null;
    return std.fmt.parseInt(u64, s, 10) catch null;
}

/// Minimum file size for parallel ranged downloads: test-only `SUSHI_PULL_PARALLEL_MIN_BYTES` (>= 2), else 16 MiB.
pub fn parallelMinBytes() u64 {
    if (parseEnvU64("SUSHI_PULL_PARALLEL_MIN_BYTES")) |v| {
        if (v >= 2) return v;
    }
    return default_parallel_min_bytes;
}

/// Target chunk size for parallel ranged downloads: test-only `SUSHI_PULL_CHUNK_BYTES` (>= 1), else 16 MiB.
pub fn targetChunkBytes() u64 {
    if (parseEnvU64("SUSHI_PULL_CHUNK_BYTES")) |v| {
        if (v >= 1) return v;
    }
    return default_chunk_bytes;
}

pub const ChunkRange = struct {
    start: u64,
    end_inclusive: u64,
    len: u64,
};

pub const Plan = struct {
    file_size: u64,
    chunk_size: u64,
    num_chunks: usize,

    /// Computes a parallel chunk plan for `file_size` across `connections`, or null when single-stream
    /// should be used (`connections <= 1`, `file_size < min_bytes`, or fewer than 2 chunks).
    pub fn compute(file_size: u64, connections: u8, min_bytes: u64, target_chunk_bytes: u64) ?Plan {
        if (connections <= 1 or file_size < 2 or file_size < min_bytes) return null;
        const target = @max(@as(u64, 1), target_chunk_bytes);
        const even = std.math.divCeil(u64, file_size, connections) catch return null;
        var cs = @max(@as(u64, 1), @min(target, even));
        var chunks = std.math.divCeil(u64, file_size, cs) catch return null;
        if (chunks > max_chunks) {
            cs = std.math.divCeil(u64, file_size, max_chunks) catch return null;
            chunks = std.math.divCeil(u64, file_size, cs) catch return null;
        }
        if (chunks < 2 or chunks > max_chunks) return null;
        return .{
            .file_size = file_size,
            .chunk_size = cs,
            .num_chunks = @intCast(chunks),
        };
    }

    pub fn fromExisting(file_size: u64, chunk_size: u64) ?Plan {
        if (file_size == 0 or chunk_size == 0) return null;
        const chunks = std.math.divCeil(u64, file_size, chunk_size) catch return null;
        if (chunks == 0 or chunks > max_chunks) return null;
        return .{
            .file_size = file_size,
            .chunk_size = chunk_size,
            .num_chunks = @intCast(chunks),
        };
    }

    pub fn range(self: Plan, idx: usize) ChunkRange {
        std.debug.assert(idx < self.num_chunks);
        const start = @as(u64, idx) * self.chunk_size;
        const end_excl = @min(start +| self.chunk_size, self.file_size);
        return .{
            .start = start,
            .end_inclusive = end_excl - 1,
            .len = end_excl - start,
        };
    }
};

pub const ChunkState = struct {
    oid: []u8,
    size: u64,
    chunk_size: u64,
    num_chunks: usize,
    bitmap: []u8,

    pub fn init(allocator: std.mem.Allocator, oid: []const u8, size: u64, chunk_size: u64) !ChunkState {
        const p = Plan.fromExisting(size, chunk_size) orelse return error.InvalidPlan;
        const oid_copy = try allocator.dupe(u8, oid);
        errdefer allocator.free(oid_copy);
        const bm_len = (p.num_chunks + 7) / 8;
        const bitmap = try allocator.alloc(u8, bm_len);
        @memset(bitmap, 0);
        return .{
            .oid = oid_copy,
            .size = size,
            .chunk_size = chunk_size,
            .num_chunks = p.num_chunks,
            .bitmap = bitmap,
        };
    }

    pub fn deinit(self: *ChunkState, allocator: std.mem.Allocator) void {
        allocator.free(self.oid);
        allocator.free(self.bitmap);
        self.oid = &.{};
        self.bitmap = &.{};
        self.num_chunks = 0;
    }

    pub fn plan(self: *const ChunkState) Plan {
        return .{
            .file_size = self.size,
            .chunk_size = self.chunk_size,
            .num_chunks = self.num_chunks,
        };
    }

    pub fn isDone(self: *const ChunkState, idx: usize) bool {
        if (idx >= self.num_chunks) return false;
        return ((self.bitmap[idx / 8] >> @intCast(idx % 8)) & 1) != 0;
    }

    pub fn setDone(self: *ChunkState, idx: usize) void {
        if (idx >= self.num_chunks) return;
        self.bitmap[idx / 8] |= (@as(u8, 1) << @intCast(idx % 8));
    }

    pub fn clearDone(self: *ChunkState, idx: usize) void {
        if (idx >= self.num_chunks) return;
        self.bitmap[idx / 8] &= ~(@as(u8, 1) << @intCast(idx % 8));
    }

    pub fn matches(self: *const ChunkState, oid: []const u8, size: u64) bool {
        return self.oid.len > 0 and oid.len > 0 and self.size == size and std.mem.eql(u8, self.oid, oid);
    }

    /// Exact sum of bytes across all chunks marked complete.
    pub fn completedBytes(self: *const ChunkState) u64 {
        const p = self.plan();
        var total: u64 = 0;
        for (0..self.num_chunks) |i| {
            if (self.isDone(i)) total +|= p.range(i).len;
        }
        return total;
    }

    /// Length of the contiguous completed prefix starting from chunk 0.
    /// Used when switching from a parallel `.partial` back to single-stream (`connections == 1`).
    pub fn contiguousPrefixBytes(self: *const ChunkState) u64 {
        const p = self.plan();
        var total: u64 = 0;
        for (0..self.num_chunks) |i| {
            if (!self.isDone(i)) break;
            total +|= p.range(i).len;
        }
        return total;
    }

    /// Seeds completed chunks from a valid sequential prefix of `prefix_bytes` on disk
    /// (switching from single-stream `-C -` to parallel ranged mode without losing progress).
    pub fn seedSequentialPrefix(self: *ChunkState, prefix_bytes: u64) void {
        if (prefix_bytes == 0 or prefix_bytes > self.size) return;
        const p = self.plan();
        for (0..self.num_chunks) |i| {
            const r = p.range(i);
            if (r.start + r.len <= prefix_bytes) {
                self.setDone(i);
            } else {
                break;
            }
        }
    }

    /// Clears any chunk bit whose bytes extend past `partial_disk_size` (guards against truncated `.partial`).
    pub fn clampToPartialSize(self: *ChunkState, partial_disk_size: u64) void {
        const p = self.plan();
        for (0..self.num_chunks) |i| {
            if (!self.isDone(i)) continue;
            const r = p.range(i);
            if (r.start + r.len > partial_disk_size) self.clearDone(i);
        }
    }

    pub fn allDone(self: *const ChunkState) bool {
        for (0..self.num_chunks) |i| {
            if (!self.isDone(i)) return false;
        }
        return self.num_chunks > 0;
    }

    pub fn remainingCount(self: *const ChunkState) usize {
        var rem: usize = 0;
        for (0..self.num_chunks) |i| {
            if (!self.isDone(i)) rem += 1;
        }
        return rem;
    }

    pub fn toJson(self: *const ChunkState, allocator: std.mem.Allocator) ![]u8 {
        var out = std.Io.Writer.Allocating.init(allocator);
        errdefer out.deinit();
        const w = &out.writer;
        try w.print("{{\"version\":{d},\"oid\":{f},\"size\":{d},\"chunk_size\":{d},\"done\":\"", .{
            state_version,
            json_text.Str{ .s = self.oid },
            self.size,
            self.chunk_size,
        });
        const hex_chars = "0123456789abcdef";
        for (self.bitmap) |b| {
            try w.writeByte(hex_chars[b >> 4]);
            try w.writeByte(hex_chars[b & 0x0f]);
        }
        try w.writeAll("\"}\n");
        return out.toOwnedSlice();
    }

    pub fn parseJson(allocator: std.mem.Allocator, bytes: []const u8) !ChunkState {
        const Doc = struct {
            version: u32 = 0,
            oid: []const u8 = "",
            size: u64 = 0,
            chunk_size: u64 = 0,
            done: []const u8 = "",
        };
        const parsed = std.json.parseFromSlice(Doc, allocator, bytes, .{ .ignore_unknown_fields = true }) catch return error.InvalidState;
        defer parsed.deinit();
        const doc = parsed.value;
        if (doc.version != state_version) return error.InvalidState;
        if (doc.oid.len == 0 or doc.size == 0 or doc.chunk_size == 0) return error.InvalidState;
        const p = Plan.fromExisting(doc.size, doc.chunk_size) orelse return error.InvalidState;
        const bm_len = (p.num_chunks + 7) / 8;
        if (doc.done.len != bm_len * 2) return error.InvalidState;
        var state = try ChunkState.init(allocator, doc.oid, doc.size, doc.chunk_size);
        errdefer state.deinit(allocator);
        for (0..bm_len) |i| {
            const hi = hexNibble(doc.done[i * 2]) orelse return error.InvalidState;
            const lo = hexNibble(doc.done[i * 2 + 1]) orelse return error.InvalidState;
            state.bitmap[i] = (hi << 4) | lo;
        }
        // Reject corrupt trailing padding bits in the final bitmap byte.
        const rem_bits = p.num_chunks % 8;
        if (rem_bits != 0) {
            const unused_mask: u8 = ~((@as(u8, 1) << @intCast(rem_bits)) - 1);
            if ((state.bitmap[bm_len - 1] & unused_mask) != 0) return error.InvalidState;
        }
        return state;
    }

    pub fn saveAtomic(self: *const ChunkState, allocator: std.mem.Allocator, io: std.Io, partial_path: []const u8) !void {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
        const sp = try statePath(&path_buf, partial_path);
        const tp = try std.fmt.bufPrint(&tmp_buf, "{s}.tmp", .{sp});
        const data = try self.toJson(allocator);
        defer allocator.free(data);
        const cwd = std.Io.Dir.cwd();
        try cwd.writeFile(io, .{ .sub_path = tp, .data = data });
        errdefer cwd.deleteFile(io, tp) catch {};
        try std.Io.Dir.renameAbsolute(tp, sp, io);
    }

    pub const LoadResult = union(enum) {
        /// `<partial>.state` does not exist on disk (fresh download or legacy single-stream `.partial`).
        absent,
        /// `<partial>.state` exists and parsed into a valid `ChunkState`.
        present: ChunkState,
        /// `<partial>.state` exists (or could not be read) and is corrupt, truncated, or invalid.
        corrupt,
    };

    pub fn loadResult(allocator: std.mem.Allocator, io: std.Io, partial_path: []const u8) LoadResult {
        return loadResultInDir(allocator, io, std.Io.Dir.cwd(), partial_path);
    }

    pub fn loadResultInDir(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, partial_path: []const u8) LoadResult {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const sp = statePath(&path_buf, partial_path) catch return .corrupt;
        const raw = dir.readFileAlloc(io, sp, allocator, .limited(max_state_file_bytes)) catch |err| return switch (err) {
            error.FileNotFound => .absent,
            else => .corrupt,
        };
        defer allocator.free(raw);
        const st = parseJson(allocator, raw) catch return .corrupt;
        return .{ .present = st };
    }

    pub fn load(allocator: std.mem.Allocator, io: std.Io, partial_path: []const u8) ?ChunkState {
        return switch (loadResult(allocator, io, partial_path)) {
            .present => |st| st,
            .absent, .corrupt => null,
        };
    }

    pub fn loadInDir(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, partial_path: []const u8) ?ChunkState {
        return switch (loadResultInDir(allocator, io, dir, partial_path)) {
            .present => |st| st,
            .absent, .corrupt => null,
        };
    }
};

fn hexNibble(c: u8) ?u8 {
    return switch (c) {
        '0'...'9' => c - '0',
        'a'...'f' => c - 'a' + 10,
        'A'...'F' => c - 'A' + 10,
        else => null,
    };
}

pub fn statePath(buf: []u8, partial_path: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}.state", .{partial_path});
}

/// Removes `<partial>.state` and any leftover `<partial>.state.tmp`.
pub fn removeState(io: std.Io, partial_path: []const u8) void {
    const cwd = std.Io.Dir.cwd();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const sp = statePath(&path_buf, partial_path) catch return;
    cwd.deleteFile(io, sp) catch {};
    var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tp = std.fmt.bufPrint(&tmp_buf, "{s}.tmp", .{sp}) catch return;
    cwd.deleteFile(io, tp) catch {};
}

/// If `<partial>.state` exists under `dir`, returns its completed bytes clamped to `partial_disk_size` (or `0` when
/// `.state` is corrupt/mismatched so sparse `.partial` bytes are never miscounted as resumable progress).
/// Returns `null` only when `<partial>.state` is absent (a legacy or single-stream `.partial`).
pub fn completedBytesInDir(
    io: std.Io,
    dir: std.Io.Dir,
    partial_path: []const u8,
    oid: []const u8,
    expected_size: u64,
    partial_disk_size: u64,
) ?u64 {
    var st = switch (ChunkState.loadResultInDir(std.heap.page_allocator, io, dir, partial_path)) {
        .absent => return null,
        .corrupt => return 0,
        .present => |loaded| loaded,
    };
    defer st.deinit(std.heap.page_allocator);
    if (oid.len > 0 and !st.matches(oid, expected_size)) return 0;
    if (expected_size > 0 and (st.size != expected_size or partial_disk_size > expected_size)) return 0;
    st.clampToPartialSize(partial_disk_size);
    return st.completedBytes();
}

/// On-disk byte count for one directory entry in a partial pack folder: ignores tiny `.partial.{oid,state,state.tmp}`
/// sidecars and reports completed chunk bytes (instead of sparse stat size) for a parallel `.partial`.
pub fn packDirEntryBytes(io: std.Io, dir: std.Io.Dir, name: []const u8) u64 {
    if (std.mem.endsWith(u8, name, ".partial.oid") or
        std.mem.endsWith(u8, name, ".partial.state") or
        std.mem.endsWith(u8, name, ".partial.state.tmp")) return 0;
    const st = dir.statFile(io, name, .{}) catch return 0;
    if (std.mem.endsWith(u8, name, ".partial")) {
        if (completedBytesInDir(io, dir, name, "", 0, st.size)) |done| return done;
    }
    return st.size;
}

/// Parses an HTTP response header dump (which may include proxy CONNECT tunnel headers and 3xx redirect blocks)
/// and returns the final upstream HTTP status code (e.g. 200, 206, 416, 501), or null when none is present.
pub fn parseFinalHttpStatus(headers: []const u8) ?u16 {
    var last: ?u16 = null;
    var pos: usize = 0;
    while (pos < headers.len) {
        const line_end = std.mem.indexOfScalarPos(u8, headers, pos, '\n') orelse headers.len;
        const line = std.mem.trimEnd(u8, headers[pos..line_end], "\r");
        pos = if (line_end < headers.len) line_end + 1 else headers.len;
        if (!std.ascii.startsWithIgnoreCase(line, "HTTP/")) continue;
        const sp = std.mem.indexOfScalar(u8, line, ' ') orelse continue;
        const rest = std.mem.trimStart(u8, line[sp + 1 ..], " \t");
        if (rest.len < 3) continue;
        if (!std.ascii.isDigit(rest[0]) or !std.ascii.isDigit(rest[1]) or !std.ascii.isDigit(rest[2])) continue;
        if (rest.len > 3 and rest[3] != ' ' and rest[3] != '\t') continue;
        const code = std.fmt.parseInt(u16, rest[0..3], 10) catch continue;
        const reason = std.mem.trim(u8, rest[3..], " \t");
        // Ignore HTTPS proxy tunnel handshake lines so an upstream connection failure after CONNECT
        // is never misclassified as an upstream HTTP 200 OK Range refusal.
        if (code == 200 and (std.ascii.eqlIgnoreCase(reason, "Connection established") or
            std.ascii.eqlIgnoreCase(reason, "Tunnel established"))) continue;
        last = code;
    }
    return last;
}

pub const RangeOutcome = enum {
    /// Server honored Range with 206 Partial Content and delivered the exact expected byte count.
    partial_ok,
    /// Server ignored or rejected Range (200 OK, overflow past expected range, 416, or 501): fall back to single-stream.
    fallback_single,
    /// Transient transfer or server error (truncated 206, timeout, 5xx, 429): retry chunk up to 3 attempts.
    retryable,
    /// Non-retryable HTTP client/auth error (401, 403, 404, 410): fail fast without fallback.
    fatal,
};

pub fn classifyRangeOutcome(http_status: ?u16, curl_exit_zero: bool, overflowed: bool, exact_len: bool) RangeOutcome {
    if (overflowed) return .fallback_single;
    const code = http_status orelse return .retryable;
    if (code == 416 or code == 501) return .fallback_single;
    if (code == 200) {
        return if (curl_exit_zero) .fallback_single else .retryable;
    }
    if (code == 206) {
        return if (curl_exit_zero and exact_len) .partial_ok else .retryable;
    }
    if (code == 401 or code == 403 or code == 404 or code == 410) return .fatal;
    return .retryable;
}

const testing = std.testing;

test "pull_chunks: Plan returns null for single connection or small files, and splits large files evenly" {
    // connections == 1 or below threshold -> single-stream (null)
    try testing.expect(Plan.compute(100 * 1024 * 1024, 1, default_parallel_min_bytes, default_chunk_bytes) == null);
    try testing.expect(Plan.compute(16 * 1024 * 1024 - 1, 4, default_parallel_min_bytes, default_chunk_bytes) == null);
    try testing.expect(Plan.compute(1, 2, 1, 1) == null);

    // 20 MiB with 4 connections and 16 MiB target chunk -> 4 chunks of 5 MiB (all workers busy)
    const p20 = Plan.compute(20 * 1024 * 1024, 4, default_parallel_min_bytes, default_chunk_bytes).?;
    try testing.expectEqual(@as(u64, 5 * 1024 * 1024), p20.chunk_size);
    try testing.expectEqual(@as(usize, 4), p20.num_chunks);
    try testing.expectEqual(ChunkRange{ .start = 0, .end_inclusive = 5 * 1024 * 1024 - 1, .len = 5 * 1024 * 1024 }, p20.range(0));
    try testing.expectEqual(ChunkRange{ .start = 15 * 1024 * 1024, .end_inclusive = 20 * 1024 * 1024 - 1, .len = 5 * 1024 * 1024 }, p20.range(3));

    // 50 MiB with 2 connections and 16 MiB target chunk -> 4 chunks (16, 16, 16, 2 MiB)
    const p50 = Plan.compute(50 * 1024 * 1024, 2, default_parallel_min_bytes, default_chunk_bytes).?;
    try testing.expectEqual(@as(u64, 16 * 1024 * 1024), p50.chunk_size);
    try testing.expectEqual(@as(usize, 4), p50.num_chunks);
    try testing.expectEqual(@as(u64, 2 * 1024 * 1024), p50.range(3).len);

    // Tiny test override: 4096 bytes with 2 connections, min=1024, chunk=1024 -> 4 chunks of 1024
    const ptiny = Plan.compute(4096, 2, 1024, 1024).?;
    try testing.expectEqual(@as(usize, 4), ptiny.num_chunks);
    try testing.expectEqual(@as(u64, 1024), ptiny.chunk_size);

    // Huge chunk count clamps safely to max_chunks
    const phuge = Plan.compute(100_000_000, 4, 1024, 1).?;
    try testing.expect(phuge.num_chunks <= max_chunks);
    try testing.expect(phuge.num_chunks >= 2);
}

test "pull_chunks: ChunkState bitmap round-trips through JSON and atomic disk save, rejecting corrupt state" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(testing.io, &pbuf)];
    const partial = try std.fmt.allocPrint(testing.allocator, "{s}/shard.safetensors.partial", .{dir});
    defer testing.allocator.free(partial);

    // 10 bytes, chunk_size 3 -> 4 chunks: [0..3), [3..6), [6..9), [9..10)
    var st = try ChunkState.init(testing.allocator, "sha256abc", 10, 3);
    defer st.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 4), st.num_chunks);
    try testing.expectEqual(@as(u64, 0), st.completedBytes());
    try testing.expectEqual(@as(u64, 0), st.contiguousPrefixBytes());

    st.setDone(0);
    st.setDone(3); // out-of-order last chunk (len 1)
    try testing.expectEqual(@as(u64, 4), st.completedBytes());
    try testing.expectEqual(@as(u64, 3), st.contiguousPrefixBytes());
    try testing.expect(!st.allDone());
    try testing.expectEqual(@as(usize, 2), st.remainingCount());

    try st.saveAtomic(testing.allocator, testing.io, partial);
    var loaded = ChunkState.load(testing.allocator, testing.io, partial) orelse return error.MissingState;
    defer loaded.deinit(testing.allocator);
    try testing.expect(loaded.matches("sha256abc", 10));
    try testing.expect(!loaded.matches("other", 10));
    try testing.expect(!loaded.matches("sha256abc", 11));
    try testing.expect(loaded.isDone(0) and !loaded.isDone(1) and !loaded.isDone(2) and loaded.isDone(3));
    try testing.expectEqual(@as(u64, 4), loaded.completedBytes());

    // External truncation of .partial clears chunks beyond disk size
    loaded.clampToPartialSize(6);
    try testing.expect(loaded.isDone(0) and !loaded.isDone(3));
    try testing.expectEqual(@as(u64, 3), loaded.completedBytes());

    // Single-stream prefix seeding into parallel state
    var seeded = try ChunkState.init(testing.allocator, "sha256abc", 10, 3);
    defer seeded.deinit(testing.allocator);
    seeded.seedSequentialPrefix(7); // covers chunks 0 (0..3) and 1 (3..6), not chunk 2 (6..9)
    try testing.expect(seeded.isDone(0) and seeded.isDone(1) and !seeded.isDone(2) and !seeded.isDone(3));
    try testing.expectEqual(@as(u64, 6), seeded.completedBytes());
    try testing.expectEqual(@as(u64, 6), seeded.contiguousPrefixBytes());

    // Corrupt / wrong version / wrong bitmap length / stray unused padding bits rejected
    try expectError(error.InvalidState, ChunkState.parseJson(testing.allocator, "{\"version\":2,\"oid\":\"a\",\"size\":10,\"chunk_size\":3,\"done\":\"01\"}"));
    try expectError(error.InvalidState, ChunkState.parseJson(testing.allocator, "{\"version\":1,\"oid\":\"a\",\"size\":10,\"chunk_size\":3,\"done\":\"0102\"}"));
    try expectError(error.InvalidState, ChunkState.parseJson(testing.allocator, "{\"version\":1,\"oid\":\"a\",\"size\":10,\"chunk_size\":3,\"done\":\"f0\"}"));
    try expectError(error.InvalidState, ChunkState.parseJson(testing.allocator, "{\"version\":1,\"oid\":\"\",\"size\":10,\"chunk_size\":3,\"done\":\"01\"}"));

    // loadResult distinguishes .present, .corrupt, and .absent; completedBytesInDir returns 0 (not null) on corrupt/mismatched/oversized .state.
    try testing.expectEqual(@as(?u64, 4), completedBytesInDir(testing.io, tmp.dir, "shard.safetensors.partial", "sha256abc", 10, 10));
    try testing.expectEqual(@as(?u64, 0), completedBytesInDir(testing.io, tmp.dir, "shard.safetensors.partial", "sha256abc", 10, 12));
    try testing.expectEqual(@as(?u64, 0), completedBytesInDir(testing.io, tmp.dir, "shard.safetensors.partial", "other-oid", 10, 10));
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "shard.safetensors.partial.state", .data = "{\"version\":1,\"oid\":\"sha256abc\"" });
    try testing.expect(ChunkState.loadResult(testing.allocator, testing.io, partial) == .corrupt);
    try testing.expectEqual(@as(?u64, 0), completedBytesInDir(testing.io, tmp.dir, "shard.safetensors.partial", "sha256abc", 10, 10));

    removeState(testing.io, partial);
    try testing.expect(ChunkState.loadResult(testing.allocator, testing.io, partial) == .absent);
    try testing.expect(ChunkState.load(testing.allocator, testing.io, partial) == null);
    try testing.expectEqual(@as(?u64, null), completedBytesInDir(testing.io, tmp.dir, "shard.safetensors.partial", "sha256abc", 10, 10));
}

test "pull_chunks: parseFinalHttpStatus follows redirect chains, ignores proxy CONNECT tunnels, and classifyRangeOutcome distinguishes 206, fallback, retryable, fatal" {
    const redir_206 =
        "HTTP/1.1 302 Found\r\nLocation: https://cdn.example/blob\r\n\r\n" ++
        "HTTP/2 206 \r\nContent-Range: bytes 0-1023/4096\r\n\r\n";
    try testing.expectEqual(@as(?u16, 206), parseFinalHttpStatus(redir_206));

    const redir_200 =
        "HTTP/1.1 307 Temporary Redirect\r\nLocation: https://cdn.example/blob\r\n\r\n" ++
        "HTTP/1.1 200 OK\r\nContent-Length: 4096\r\n\r\n";
    try testing.expectEqual(@as(?u16, 200), parseFinalHttpStatus(redir_200));

    // HTTPS proxy CONNECT tunnel followed by upstream failure must NOT look like upstream 200 OK.
    const proxy_only = "HTTP/1.1 200 Connection established\r\n\r\n";
    try testing.expectEqual(@as(?u16, null), parseFinalHttpStatus(proxy_only));
    try testing.expectEqual(@as(?u16, null), parseFinalHttpStatus("HTTP/1.0 200 Tunnel established\r\n\r\n"));
    const proxy_then_206 =
        "HTTP/1.1 200 Connection established\r\n\r\n" ++
        "HTTP/2 206 \r\nContent-Range: bytes 0-1023/4096\r\n\r\n";
    try testing.expectEqual(@as(?u16, 206), parseFinalHttpStatus(proxy_then_206));
    const proxy_then_200 =
        "HTTP/1.1 200 Connection established\r\n\r\n" ++
        "HTTP/1.1 200 OK\r\nContent-Length: 4096\r\n\r\n";
    try testing.expectEqual(@as(?u16, 200), parseFinalHttpStatus(proxy_then_200));

    try testing.expectEqual(@as(?u16, 416), parseFinalHttpStatus("HTTP/1.1 416 Range Not Satisfiable\r\n\r\n"));
    try testing.expectEqual(@as(?u16, null), parseFinalHttpStatus(""));

    try testing.expectEqual(RangeOutcome.partial_ok, classifyRangeOutcome(206, true, false, true));
    try testing.expectEqual(RangeOutcome.retryable, classifyRangeOutcome(206, true, false, false));
    try testing.expectEqual(RangeOutcome.retryable, classifyRangeOutcome(206, false, false, true));
    try testing.expectEqual(RangeOutcome.fallback_single, classifyRangeOutcome(200, true, false, false));
    // Non-overflowed 200 with curl failure (e.g. proxy tunnel / aborted stream) retries instead of wiping progress.
    try testing.expectEqual(RangeOutcome.retryable, classifyRangeOutcome(200, false, false, false));
    try testing.expectEqual(RangeOutcome.fallback_single, classifyRangeOutcome(200, false, true, false));
    try testing.expectEqual(RangeOutcome.fallback_single, classifyRangeOutcome(206, false, true, false));
    try testing.expectEqual(RangeOutcome.fallback_single, classifyRangeOutcome(416, false, false, false));
    try testing.expectEqual(RangeOutcome.fallback_single, classifyRangeOutcome(501, false, false, false));
    try testing.expectEqual(RangeOutcome.fatal, classifyRangeOutcome(404, false, false, false));
    try testing.expectEqual(RangeOutcome.fatal, classifyRangeOutcome(401, false, false, false));
    try testing.expectEqual(RangeOutcome.retryable, classifyRangeOutcome(503, false, false, false));
    try testing.expectEqual(RangeOutcome.retryable, classifyRangeOutcome(null, false, false, false));
}
