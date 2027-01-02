//! What `sushi pull` knows about a Hugging Face repo and the folder it fills: the endpoint, the tree listing with
//! content ids, the manifest a finished pull leaves, and the decision to skip a file. A file is kept only when
//! its content id matches, never by size alone. Links no MLX.
const std = @import("std");
const json_text = @import("text/json_text.zig");
const pull_chunks = @import("pull_chunks.zig");
const expectError = @import("test_expect.zig").expectError;

pub const default_endpoint = "https://huggingface.co";

/// macOS curl 8.14.1 with --retry can return zero even for a truncated
/// HTTP 200. Run separate processes so that each transfer keeps its exit
/// status and each response starts with clean metadata.
pub const CurlRetry = struct {
    remaining: u8 = 3,

    fn transient(code: u8, status: ?u16) bool {
        if (status) |http| switch (http) {
            408, 429, 500, 502, 503, 504, 522, 524 => return true,
            400...407, 409...428, 430...499 => return false,
            else => {},
        };
        return code == 28; // CURLE_OPERATION_TIMEDOUT
    }

    pub fn again(self: *CurlRetry, io: std.Io, code: u8, status: ?u16, stop: ?*const std.atomic.Value(bool)) bool {
        if (self.remaining == 0 or !transient(code, status)) return false;
        self.remaining -= 1;
        for (0..20) |_| {
            if (stop) |flag| if (flag.load(.monotonic)) return false;
            std.Io.sleep(io, .fromMilliseconds(100), .real) catch return false;
        }
        return if (stop) |flag| !flag.load(.monotonic) else true;
    }
};

test "HF curl retries only transient failures and respects cancellation" {
    for ([_]u16{ 408, 429, 500, 502, 503, 504, 522, 524 }) |st| try std.testing.expect(CurlRetry.transient(0, st));
    for ([_]u16{ 401, 403, 404, 501, 505 }) |st| try std.testing.expect(!CurlRetry.transient(22, st));
    try std.testing.expect(!CurlRetry.transient(18, 200));
    try std.testing.expect(!CurlRetry.transient(1, 302));
    try std.testing.expect(CurlRetry.transient(28, null));
    try std.testing.expect(CurlRetry.transient(28, 200));
    try std.testing.expect(CurlRetry.transient(28, 503));
    try std.testing.expect(!CurlRetry.transient(28, 404));
    var retry = CurlRetry{};
    const stop = std.atomic.Value(bool).init(true);
    try std.testing.expect(!retry.again(std.testing.io, 28, null, &stop));
    retry.remaining = 0;
    try std.testing.expect(!retry.again(std.testing.io, 0, 503, null));
}

/// Name of the record a finished pull writes into the pack folder (`pack_state` is its one reader).
pub const manifest_name = ".sushi-pull.json";

/// Current record version: v1 rows carry a content id, v2 weights rows also a `Seal`.
const record_version = 2;

/// Test-only (tests/test_pull_integrity.sh): replaces https://huggingface.co so a stub repo is served offline.
pub fn endpoint() []const u8 {
    const v = if (std.c.getenv("SUSHI_HF_ENDPOINT")) |e| std.mem.span(e) else return default_endpoint;
    const trimmed = std.mem.trimEnd(u8, v, "/");
    return if (trimmed.len == 0) default_endpoint else trimmed;
}

/// Percent-encodes a URL path while preserving `/`, keeping RFC 3986 unreserved bytes literal.
pub fn writeEncodedPath(w: *std.Io.Writer, path: []const u8) std.Io.Writer.Error!void {
    const hex = "0123456789ABCDEF";
    for (path) |c| {
        if (std.ascii.isAlphanumeric(c) or c == '-' or c == '.' or c == '_' or c == '~' or c == '/') {
            try w.writeByte(c);
        } else {
            try w.writeAll(&.{ '%', hex[c >> 4], hex[c & 0x0f] });
        }
    }
}

pub fn encodePath(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    var out = std.Io.Writer.Allocating.init(allocator);
    errdefer out.deinit();
    try writeEncodedPath(&out.writer, path);
    return out.toOwnedSlice();
}

/// `base` + a formatted path, percent-encoding every `{s}` argument (preserving `/`).
pub fn hfUrl(allocator: std.mem.Allocator, base: []const u8, comptime tail_fmt: []const u8, args: anytype) ![]u8 {
    var out = std.Io.Writer.Allocating.init(allocator);
    errdefer out.deinit();
    try out.writer.writeAll(base);
    comptime var pos: usize = 0;
    comptime var arg_idx: usize = 0;
    inline while (comptime std.mem.indexOfPos(u8, tail_fmt, pos, "{s}")) |idx| {
        if (comptime std.mem.indexOfScalar(u8, tail_fmt[pos..idx], '{') != null)
            @compileError("hfUrl only supports {s} placeholders");
        try out.writer.writeAll(tail_fmt[pos..idx]);
        const s: []const u8 = args[arg_idx];
        try writeEncodedPath(&out.writer, s);
        pos = idx + 3;
        arg_idx += 1;
    }
    if (comptime std.mem.indexOfScalar(u8, tail_fmt[pos..], '{') != null)
        @compileError("hfUrl only supports {s} placeholders");
    if (arg_idx != args.len) @compileError("hfUrl arg count does not match {s} placeholders");
    try out.writer.writeAll(tail_fmt[pos..]);
    return out.toOwnedSlice();
}

fn relHasNext(raw_val: []const u8) bool {
    const val = std.mem.trim(u8, raw_val, " \t");
    const quoted = val.len >= 2 and val[0] == '"' and val[val.len - 1] == '"';
    const inner = if (quoted) val[1 .. val.len - 1] else val;
    var found = false;
    var i: usize = 0;
    while (i < inner.len) {
        var tok: [5]u8 = undefined;
        var tok_len: usize = 0;
        while (i < inner.len) {
            var ch = inner[i];
            i += 1;
            if (quoted) {
                if (ch == '\\') {
                    if (i >= inner.len) return false;
                    ch = inner[i];
                    i += 1;
                } else if (ch == '"') {
                    return false;
                }
            }
            if (ch == ' ' or ch == '\t') break;
            if (tok_len < tok.len) tok[tok_len] = ch;
            tok_len += 1;
        }
        if (tok_len == 4 and std.ascii.eqlIgnoreCase(tok[0..4], "next")) found = true;
    }
    return found;
}

/// Parses an HTTP response header dump (which may include redirect blocks separated by HTTP/ status lines)
/// and returns the `rel="next"` URL from the final response block's `Link` header(s), or null.
pub fn parseNextLink(headers: []const u8) ?[]const u8 {
    var block_start: usize = 0;
    var pos: usize = 0;
    while (pos < headers.len) {
        const line_end = std.mem.indexOfScalarPos(u8, headers, pos, '\n') orelse headers.len;
        const line = std.mem.trimEnd(u8, headers[pos..line_end], "\r");
        if (std.ascii.startsWithIgnoreCase(line, "HTTP/")) block_start = pos;
        pos = if (line_end < headers.len) line_end + 1 else headers.len;
    }

    var lines = std.mem.splitScalar(u8, headers[block_start..], '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (!std.ascii.startsWithIgnoreCase(line, "link:")) continue;
        var rest = line["link:".len..];
        while (std.mem.indexOfScalar(u8, rest, '<')) |lt| {
            const after_lt = rest[lt + 1 ..];
            const gt = std.mem.indexOfScalar(u8, after_lt, '>') orelse break;
            const url = std.mem.trim(u8, after_lt[0..gt], " \t");
            rest = after_lt[gt + 1 ..];

            var in_quotes = false;
            var escaped = false;
            var entry_end: usize = rest.len;
            for (rest, 0..) |ch, idx| {
                if (escaped) {
                    escaped = false;
                    continue;
                }
                if (in_quotes and ch == '\\') {
                    escaped = true;
                    continue;
                }
                if (ch == '"') {
                    in_quotes = !in_quotes;
                } else if (ch == ',' and !in_quotes) {
                    entry_end = idx;
                    break;
                }
            }
            const params = rest[0..entry_end];
            rest = if (entry_end < rest.len) rest[entry_end + 1 ..] else "";

            var p_start: usize = 0;
            var p_in_quotes = false;
            var p_escaped = false;
            var p_idx: usize = 0;
            while (p_idx <= params.len) : (p_idx += 1) {
                if (p_idx < params.len) {
                    const ch = params[p_idx];
                    if (p_escaped) {
                        p_escaped = false;
                        continue;
                    }
                    if (p_in_quotes and ch == '\\') {
                        p_escaped = true;
                        continue;
                    }
                    if (ch == '"') {
                        p_in_quotes = !p_in_quotes;
                        continue;
                    }
                    if (ch != ';' or p_in_quotes) continue;
                }
                const raw_param = params[p_start..p_idx];
                p_start = p_idx + 1;
                const param = std.mem.trim(u8, raw_param, " \t");
                const eq = std.mem.indexOfScalar(u8, param, '=') orelse continue;
                const key = std.mem.trim(u8, param[0..eq], " \t");
                if (!std.ascii.eqlIgnoreCase(key, "rel")) continue;
                if (relHasNext(param[eq + 1 ..]) and url.len > 0) return url;
            }
        }
    }
    return null;
}

/// Resolves a `Link: rel="next"` URL against `base`, refusing cross-origin links so auth headers never leak.
pub fn resolveNextLink(allocator: std.mem.Allocator, base: []const u8, next_raw: []const u8) error{ UnsafeNextLink, OutOfMemory }![]u8 {
    const trimmed_base = std.mem.trimEnd(u8, base, "/");
    if (next_raw.len == 0) return error.UnsafeNextLink;
    if (next_raw[0] == '/' and (next_raw.len == 1 or next_raw[1] != '/')) {
        return std.fmt.allocPrint(allocator, "{s}{s}", .{ trimmed_base, next_raw });
    }
    if (std.mem.startsWith(u8, next_raw, trimmed_base) and
        (next_raw.len == trimmed_base.len or next_raw[trimmed_base.len] == '/' or next_raw[trimmed_base.len] == '?'))
    {
        return allocator.dupe(u8, next_raw);
    }
    return error.UnsafeNextLink;
}

/// A weights file's identity to `stat`, taken right after its content check passed. A later stat that differs says
/// the file was replaced or edited since, and the folder is no longer the one the pull verified.
pub const Seal = struct {
    inode: u64,
    mtime_ns: i64,

    pub fn of(st: std.Io.File.Stat) Seal {
        return .{ .inode = st.inode, .mtime_ns = std.math.cast(i64, st.mtime.nanoseconds) orelse std.math.maxInt(i64) };
    }
};

pub const SealCheck = enum { holds, missing, differs };

/// Whether `f.path` under `dir` still has the stat `f.seal` recorded and `f.size` bytes.
pub fn sealCheck(io: std.Io, dir: std.Io.Dir, f: RepoFile) SealCheck {
    const seal = f.seal orelse return .holds;
    if (!safeRelative(f.path)) return .differs;
    const st = dir.statFile(io, f.path, .{}) catch return .missing;
    return if (st.kind == .file and st.size == f.size and std.meta.eql(Seal.of(st), seal)) .holds else .differs;
}

/// Small text files a user may edit by hand, matched on the base name: a record never seals them, so an edit never
/// refuses a load. Every other file a record lists (weights, the n-gram table, any binary sidecar) is sealed.
const hand_edited_names = [_][]const u8{ "config.json", "generation_config.json", "special_tokens_map.json" };
const hand_edited_shapes = [_]struct { prefix: []const u8, suffix: []const u8 }{
    .{ .prefix = "tokenizer", .suffix = ".json" },
    .{ .prefix = "chat_template", .suffix = "" },
    .{ .prefix = "", .suffix = ".jinja" },
    .{ .prefix = "", .suffix = ".md" },
    .{ .prefix = "", .suffix = ".txt" },
};

/// Whether a pull seals `path` once it verified it.
pub fn sealsPath(path: []const u8) bool {
    const base = std.fs.path.basename(path);
    for (hand_edited_names) |n| if (std.mem.eql(u8, base, n)) return false;
    for (hand_edited_shapes) |shape| {
        if (std.mem.startsWith(u8, base, shape.prefix) and std.mem.endsWith(u8, base, shape.suffix)) return false;
    }
    return true;
}

pub const weights_index_name = "model.safetensors.index.json";

/// The distinct files the pack's weights index names, owned by `arena`; `error.NoIndex` when there is none.
pub fn indexedFiles(arena: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) error{ NoIndex, InvalidIndex, OutOfMemory }![]const []const u8 {
    const raw = dir.readFileAlloc(io, weights_index_name, arena, .limited(64 * 1024 * 1024)) catch |err| blk: {
        if (err == error.FileNotFound) {
            break :blk dir.readFileAlloc(io, "consolidated.safetensors.index.json", arena, .limited(64 * 1024 * 1024)) catch |err2| return switch (err2) {
                error.FileNotFound => error.NoIndex,
                error.OutOfMemory => error.OutOfMemory,
                else => error.InvalidIndex,
            };
        }
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.InvalidIndex,
        };
    };
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena, raw, .{}) catch return error.InvalidIndex;
    if (doc != .object) return error.InvalidIndex;
    const map = doc.object.get("weight_map") orelse return error.InvalidIndex;
    if (map != .object) return error.InvalidIndex;
    var seen: std.StringArrayHashMapUnmanaged(void) = .empty;
    for (map.object.values()) |v| {
        if (v != .string or !safeRelative(v.string)) return error.InvalidIndex;
        try seen.put(arena, v.string, {});
    }
    if (seen.count() == 0) return error.InvalidIndex;
    return seen.keys();
}

/// One file of a repo or of a manifest. `oid` is the sha256 for an LFS file and the git blob sha1 for a small one;
/// empty when the listing carried none. `seal` is set on a weights row of a finished pull.
pub const RepoFile = struct {
    path: []u8,
    size: u64,
    oid: []u8 = &.{},
    lfs: bool = false,
    seal: ?Seal = null,

    /// A copy of this row whose `path` and `oid` are owned by `allocator` (free them as `freeRepoFiles` does).
    pub fn dupe(self: RepoFile, allocator: std.mem.Allocator) !RepoFile {
        const path = try allocator.dupe(u8, self.path);
        errdefer allocator.free(path);
        return .{ .path = path, .size = self.size, .oid = try allocator.dupe(u8, self.oid), .lfs = self.lfs, .seal = self.seal };
    }
};

pub fn freeRepoFiles(allocator: std.mem.Allocator, files: []RepoFile) void {
    for (files) |f| {
        allocator.free(f.path);
        allocator.free(f.oid);
    }
    allocator.free(files);
}

/// A deep copy of `files` — every row's `path` and `oid` too — owned by `allocator`, so a caller may read it after the
/// arena the listing came from is freed (a catalog refresh frees it).
pub fn dupeListing(allocator: std.mem.Allocator, files: []const RepoFile) ![]RepoFile {
    const out = try allocator.alloc(RepoFile, files.len);
    var done: usize = 0;
    errdefer {
        for (out[0..done]) |f| {
            allocator.free(f.path);
            allocator.free(f.oid);
        }
        allocator.free(out);
    }
    for (files, out) |f, *copy| {
        copy.* = try f.dupe(allocator);
        done += 1;
    }
    return out;
}

/// Parse the HF `/api/models/<repo>/tree/main?recursive=true` JSON array.
/// LFS entries report the real artifact size and sha256 under `lfs`.
pub fn parseTreeJson(allocator: std.mem.Allocator, json: []const u8) ![]RepoFile {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, json, .{}) catch return error.InvalidTree;
    defer parsed.deinit();
    if (parsed.value != .array) return error.InvalidTree;

    var files = std.ArrayList(RepoFile).empty;
    errdefer {
        for (files.items) |f| {
            allocator.free(f.path);
            allocator.free(f.oid);
        }
        files.deinit(allocator);
    }
    for (parsed.value.array.items) |item| {
        if (item != .object) continue;
        const obj = item.object;
        const t = obj.get("type") orelse continue;
        if (t != .string or !std.mem.eql(u8, t.string, "file")) continue;
        const p = obj.get("path") orelse continue;
        if (p != .string) continue;
        var size: u64 = 0;
        var have_lfs_size = false;
        var oid: []const u8 = "";
        var lfs = false;
        if (obj.get("lfs")) |l| {
            if (l == .object) {
                if (l.object.get("size")) |s| {
                    if (s == .integer and s.integer >= 0) {
                        size = @intCast(s.integer);
                        have_lfs_size = true;
                    }
                }
                if (l.object.get("oid")) |o| if (o == .string) {
                    oid = o.string;
                    lfs = true;
                };
            }
        }
        if (!lfs) {
            if (obj.get("oid")) |o| if (o == .string) {
                oid = o.string;
            };
        }
        if (!have_lfs_size and size == 0) {
            if (obj.get("size")) |s| {
                if (s == .integer and s.integer > 0) size = @intCast(s.integer);
            }
        }
        const path = try allocator.dupe(u8, p.string);
        errdefer allocator.free(path);
        try files.ensureUnusedCapacity(allocator, 1);
        files.appendAssumeCapacity(.{ .path = path, .size = size, .oid = try allocator.dupe(u8, oid), .lfs = lfs });
    }
    return files.toOwnedSlice(allocator);
}

pub const Manifest = struct {
    repo: []const u8 = "",
    commit: []const u8 = "",
    files: []const RepoFile = &.{},

    /// The old row for `path` under `dir_path`: the row spelled the same, else the row naming the same file on disk
    /// (a repo may rename a file in case only, and a case-insensitive volume holds one file for both spellings).
    pub fn find(self: Manifest, io: std.Io, dir_path: []const u8, path: []const u8) ?RepoFile {
        for (self.files) |f| if (std.mem.eql(u8, f.path, path)) return f;
        if (!safeRelative(path)) return null;
        var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{}) catch return null;
        defer dir.close(io);
        const want = dir.statFile(io, path, .{}) catch return null;
        for (self.files) |f| {
            if (!safeRelative(f.path)) continue;
            const other = dir.statFile(io, f.path, .{}) catch continue;
            if (other.inode == want.inode) return f;
        }
        return null;
    }
};

pub fn manifestJson(allocator: std.mem.Allocator, m: Manifest) ![]u8 {
    var out = std.Io.Writer.Allocating.init(allocator);
    errdefer out.deinit();
    const w = &out.writer;
    try w.print("{{\"version\":{d},\"repo\":{f},\"commit\":{f},\"files\":[", .{ record_version, json_text.Str{ .s = m.repo }, json_text.Str{ .s = m.commit } });
    for (m.files, 0..) |f, i| {
        try w.print("{s}\n{{\"path\":{f},\"size\":{d},\"{s}\":{f}", .{ if (i == 0) "" else ",", json_text.Str{ .s = f.path }, f.size, if (f.lfs) "sha256" else "git_oid", json_text.Str{ .s = f.oid } });
        if (f.seal) |seal| try w.print(",\"inode\":{d},\"mtime_ns\":{d}", .{ seal.inode, seal.mtime_ns });
        try w.writeAll("}");
    }
    try w.writeAll("\n]}\n");
    return out.toOwnedSlice();
}

/// A manifest read back (v1 rows carry no seal); everything is owned by `arena`.
pub fn parseManifest(arena: std.mem.Allocator, bytes: []const u8) !Manifest {
    const Row = struct { path: []const u8, size: u64 = 0, sha256: ?[]const u8 = null, git_oid: ?[]const u8 = null, inode: ?u64 = null, mtime_ns: ?i64 = null };
    const Doc = struct { version: u32 = 0, repo: []const u8 = "", commit: []const u8 = "", files: []const Row = &.{} };
    const doc = std.json.parseFromSliceLeaky(Doc, arena, bytes, .{ .ignore_unknown_fields = true }) catch return error.InvalidManifest;
    if (doc.version != 1 and doc.version != record_version) return error.InvalidManifest;
    const files = try arena.alloc(RepoFile, doc.files.len);
    for (doc.files, files) |r, *f| {
        if ((r.inode == null) != (r.mtime_ns == null)) return error.InvalidManifest;
        f.* = .{
            .path = @constCast(r.path),
            .size = r.size,
            .oid = @constCast(r.sha256 orelse r.git_oid orelse ""),
            .lfs = r.sha256 != null,
            .seal = if (r.inode) |ino| .{ .inode = ino, .mtime_ns = r.mtime_ns.? } else null,
        };
    }
    return .{ .repo = doc.repo, .commit = doc.commit, .files = files };
}

/// What a folder holds of the pull's record: none, one this sushi reads, or a file it cannot read (a torn or foreign
/// file, or a version it does not know).
pub const Record = union(enum) { absent, present: Manifest, unreadable };

pub fn readRecord(arena: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) Record {
    const raw = dir.readFileAlloc(io, manifest_name, arena, .limited(64 * 1024 * 1024)) catch |err| return switch (err) {
        error.FileNotFound => .absent,
        else => .unreadable,
    };
    return if (parseManifest(arena, raw)) |m| .{ .present = m } else |_| .unreadable;
}

/// The manifest in `dir_path`, or null when there is none or it cannot be read.
pub fn readManifest(arena: std.mem.Allocator, io: std.Io, dir_path: []const u8) ?Manifest {
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{}) catch return null;
    defer dir.close(io);
    return switch (readRecord(arena, io, dir)) {
        .present => |m| m,
        .absent, .unreadable => null,
    };
}

/// Written beside its final name and renamed, so a crash never leaves half a manifest.
pub fn writeManifest(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8, m: Manifest) !void {
    const bytes = try manifestJson(allocator, m);
    defer allocator.free(bytes);
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
    defer dir.close(io);
    try dir.writeFile(io, .{ .sub_path = manifest_name ++ ".tmp", .data = bytes });
    try dir.rename(manifest_name ++ ".tmp", dir, manifest_name, io);
}

pub fn removeManifest(io: std.Io, dir_path: []const u8) void {
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{}) catch return;
    defer dir.close(io);
    dir.deleteFile(io, manifest_name) catch {};
}

pub const FileEvent = @import("download_progress.zig").FileEvent;

/// What a pull reports beside its lines, for a caller that draws progress (the web page's Available list).
pub const PullEvent = union(enum) {
    /// The files and bytes the pack downloads, and how many of those bytes are on disk already (`bytesPresent`),
    /// before anything is written.
    listed: struct { files: usize, bytes: u64, present: u64 },
    /// Hashing the files already on disk.
    checking,
    /// File `index` (from 1) starts; `skip` when it is already complete.
    file: FileEvent,
    /// A curl child process started, still unreaped (tracks up to 16 concurrent range workers safely).
    child_add: std.posix.pid_t,
    /// That curl child exited (still unreaped) and is about to be reaped by `wait`.
    child_remove: std.posix.pid_t,
    /// Live aggregate downloaded bytes for the file currently in flight (parallel ranged mode),
    /// or `null` to clear the live override and reset file resume offset after fallback deletes `.partial`.
    file_progress: ?u64,
    /// The file is down; its checksum is being checked.
    verifying,
};

/// The listed bytes a download need not fetch: files on disk at their listed size, and the partials of the others.
pub fn bytesPresent(io: std.Io, dir_path: []const u8, files: []const RepoFile) u64 {
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{}) catch return 0;
    defer dir.close(io);
    var total: u64 = 0;
    for (files) |f| {
        if (!safeRelative(f.path)) continue;
        const whole = if (dir.statFile(io, f.path, .{})) |st| st.kind == .file and st.size == f.size else |_| false;
        if (whole) {
            total +|= f.size;
            continue;
        }
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const partial = std.fmt.bufPrint(&buf, "{s}.partial", .{f.path}) catch continue;
        const st = dir.statFile(io, partial, .{}) catch continue;
        if (st.kind != .file or st.size > f.size) continue;
        if (partialKeyed(dir, io, partial, f)) {
            const done = pull_chunks.completedBytesInDir(io, dir, partial, f.oid, f.size, st.size) orelse @min(st.size, f.size);
            total +|= @min(done, f.size);
        }
    }
    return total;
}

/// A `.partial` resumes only for the remote file it was started for: `<file>.partial.oid` holds "<oid> <size>".
/// A partial with no key, or another one, is from a pull before keys or of another revision.
pub fn keyMatches(sidecar: []const u8, f: RepoFile) bool {
    if (f.oid.len == 0) return false;
    var buf: [128]u8 = undefined;
    const want = std.fmt.bufPrint(&buf, "{s} {d}", .{ f.oid, f.size }) catch return false;
    return std.mem.eql(u8, std.mem.trim(u8, sidecar, " \r\n"), want);
}

fn partialKeyed(dir: std.Io.Dir, io: std.Io, partial: []const u8, f: RepoFile) bool {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const key_path = std.fmt.bufPrint(&path_buf, "{s}.oid", .{partial}) catch return false;
    var buf: [128]u8 = undefined;
    const got = dir.readFile(io, key_path, &buf) catch return false;
    return keyMatches(got, f);
}

/// Before curl resumes `partial`: keeps it when it is keyed to `f`, else deletes it, and records `f`'s key.
/// An oid-less row has no key to resume under, so its partial is always discarded. True when one was.
pub fn claimPartial(io: std.Io, partial: []const u8, f: RepoFile) !bool {
    const cwd = std.Io.Dir.cwd();
    if (f.oid.len == 0) {
        const had = if (cwd.access(io, partial, .{})) |_| true else |_| false;
        dropPartial(io, partial);
        return had;
    }
    const kept = partialKeyed(cwd, io, partial, f);
    const discarded = if (kept) false else if (cwd.access(io, partial, .{})) |_| true else |_| false;
    if (!kept) {
        cwd.deleteFile(io, partial) catch {};
        pull_chunks.removeState(io, partial);
    }
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const key_path = try std.fmt.bufPrint(&path_buf, "{s}.oid", .{partial});
    var buf: [128]u8 = undefined;
    try cwd.writeFile(io, .{ .sub_path = key_path, .data = try std.fmt.bufPrint(&buf, "{s} {d}\n", .{ f.oid, f.size }) });
    return discarded;
}

/// Removes `partial`, its `.oid` key, and any parallel chunk `.state` sidecar.
pub fn dropPartial(io: std.Io, partial: []const u8) void {
    const cwd = std.Io.Dir.cwd();
    cwd.deleteFile(io, partial) catch {};
    pull_chunks.removeState(io, partial);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const key_path = std.fmt.bufPrint(&path_buf, "{s}.oid", .{partial}) catch return;
    cwd.deleteFile(io, key_path) catch {};
}

pub const Action = enum { skip, download, hash };

/// What to do with one wanted file. `old` is the previous manifest's row for it (null: no manifest, or not named),
/// `disk_size` the size on disk (null: absent). `hash` means the bytes on disk must be checked against `f.oid`.
pub fn decide(f: RepoFile, old: ?RepoFile, have_manifest: bool, disk_size: ?u64) Action {
    const have = disk_size orelse return .download;
    if (f.size == 0 or have != f.size) return .download;
    if (f.oid.len == 0) return .skip;
    if (have_manifest) if (old) |o| {
        return if (o.size == f.size and o.lfs == f.lfs and std.mem.eql(u8, o.oid, f.oid)) .skip else .download;
    };
    return .hash;
}

/// A manifest path is removable only when it stays inside the pack folder.
pub fn safeRelative(path: []const u8) bool {
    if (path.len == 0 or path[0] == '/') return false;
    if (std.mem.indexOfAny(u8, path, "\\\x00") != null) return false;
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |part| {
        if (part.len == 0 or std.mem.eql(u8, part, "..") or std.mem.eql(u8, part, ".")) return false;
    }
    return true;
}

/// Content id of the file at `abs_path` in the form the listing uses: sha256 (lfs) or git blob sha1, as hex.
pub fn digestFile(io: std.Io, abs_path: []const u8, lfs: bool, out: *[64]u8) ![]const u8 {
    const file = try std.Io.Dir.openFileAbsolute(io, abs_path, .{});
    defer file.close(io);
    const size = (try file.stat(io)).size;
    var rbuf: [4096]u8 = undefined;
    var reader = file.reader(io, &rbuf);
    const chunk = try std.heap.page_allocator.alloc(u8, 1 << 20);
    defer std.heap.page_allocator.free(chunk);
    if (lfs) {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        while (true) {
            const n = try reader.interface.readSliceShort(chunk);
            if (n == 0) break;
            h.update(chunk[0..n]);
        }
        out.* = std.fmt.bytesToHex(h.finalResult(), .lower);
        return out[0..64];
    }
    var h = std.crypto.hash.Sha1.init(.{});
    var head: [32]u8 = undefined;
    h.update(std.fmt.bufPrint(&head, "blob {d}\x00", .{size}) catch unreachable);
    while (true) {
        const n = try reader.interface.readSliceShort(chunk);
        if (n == 0) break;
        h.update(chunk[0..n]);
    }
    const hex = std.fmt.bytesToHex(h.finalResult(), .lower);
    @memcpy(out[0..40], &hex);
    return out[0..40];
}

pub fn digestMatches(io: std.Io, abs_path: []const u8, f: RepoFile) bool {
    var buf: [64]u8 = undefined;
    const got = digestFile(io, abs_path, f.lfs, &buf) catch return false;
    return std.ascii.eqlIgnoreCase(got, f.oid);
}

const HashJob = struct {
    io: std.Io,
    dir_path: []const u8,
    files: []const RepoFile,
    match: []bool,
    stop: ?*const std.atomic.Value(bool),
    next: std.atomic.Value(usize) = .init(0),

    fn run(self: *HashJob) void {
        while (true) {
            if (self.stop) |s| if (s.load(.monotonic)) return;
            const i = self.next.fetchAdd(1, .monotonic);
            if (i >= self.files.len) return;
            if (!safeRelative(self.files[i].path)) continue;
            var path_buf: [std.fs.max_path_bytes]u8 = undefined;
            const path = std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ self.dir_path, self.files[i].path }) catch continue;
            self.match[i] = digestMatches(self.io, path, self.files[i]);
        }
    }
};

/// Hashes the files in parallel; `match[i]` is whether `files[i]` on disk has its listed content id. Once `stop` is
/// set no further file starts (the rest read as not matching).
pub fn hashMatches(io: std.Io, dir_path: []const u8, files: []const RepoFile, match: []bool, stop: ?*const std.atomic.Value(bool)) void {
    @memset(match, false);
    var job = HashJob{ .io = io, .dir_path = dir_path, .files = files, .match = match, .stop = stop };
    var threads: [7]std.Thread = undefined;
    var spawned: usize = 0;
    const want = @min(threads.len, files.len -| 1);
    while (spawned < want) : (spawned += 1) {
        threads[spawned] = std.Thread.spawn(.{}, HashJob.run, .{&job}) catch break;
    }
    job.run();
    for (threads[0..spawned]) |t| t.join();
}

/// Whether a listed path is the same file as `path`: one folder is one device, so the inode is the identity a
/// case-insensitive volume folds (or a hard link shares) under two spellings.
fn listedSameFile(dir: std.Io.Dir, io: std.Io, path: []const u8, listing: []const RepoFile) bool {
    if (!safeRelative(path)) return false;
    const st = dir.statFile(io, path, .{}) catch return false;
    for (listing) |f| {
        if (!safeRelative(f.path)) continue;
        const other = dir.statFile(io, f.path, .{}) catch continue;
        if (other.inode == st.inode) return true;
    }
    return false;
}

/// Deletes the files the previous manifest named that the repo no longer lists and the folder does not hold under a
/// listed spelling; nothing else in the folder.
pub fn removeDropped(io: std.Io, dir_path: []const u8, old: Manifest, listing: []const RepoFile) usize {
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{}) catch return 0;
    defer dir.close(io);
    var removed: usize = 0;
    for (old.files) |o| {
        if (!safeRelative(o.path)) continue;
        const listed = for (listing) |f| {
            if (std.mem.eql(u8, f.path, o.path)) break true;
        } else false;
        if (listed or listedSameFile(dir, io, o.path, listing)) continue;
        dir.deleteFile(io, o.path) catch continue;
        removed += 1;
    }
    return removed;
}

const testing = std.testing;

test "hf pull: hfUrl joins the base and the formatted path" {
    const u = try hfUrl(testing.allocator, "http://127.0.0.1:1", "/{s}/resolve/main/{s}", .{ "o/r", "a.json" });
    defer testing.allocator.free(u);
    try testing.expectEqualStrings("http://127.0.0.1:1/o/r/resolve/main/a.json", u);
}

test "hf pull: encodePath and hfUrl percent-encode special and non-ASCII bytes while keeping slashes and unreserved chars" {
    const clean = try encodePath(testing.allocator, "dir/A-Z_a-z.0~9.safetensors");
    defer testing.allocator.free(clean);
    try testing.expectEqualStrings("dir/A-Z_a-z.0~9.safetensors", clean);

    const tricky = try encodePath(testing.allocator, "docs/eval #1 [v2]{a}?x=%20\"'\\!\n\xC3\xA9");
    defer testing.allocator.free(tricky);
    try testing.expectEqualStrings("docs/eval%20%231%20%5Bv2%5D%7Ba%7D%3Fx%3D%2520%22%27%5C%21%0A%C3%A9", tricky);

    const u = try hfUrl(testing.allocator, "http://127.0.0.1:1", "/{s}/resolve/main/{s}", .{ "org/repo #1", "docs/eval #1 [v2]{a}.txt" });
    defer testing.allocator.free(u);
    try testing.expectEqualStrings("http://127.0.0.1:1/org/repo%20%231/resolve/main/docs/eval%20%231%20%5Bv2%5D%7Ba%7D.txt", u);

    const q = try hfUrl(testing.allocator, "http://127.0.0.1:1", "/api/models/{s}/tree/main?recursive=true", .{"org/my repo"});
    defer testing.allocator.free(q);
    try testing.expectEqualStrings("http://127.0.0.1:1/api/models/org/my%20repo/tree/main?recursive=true", q);
}

test "hf pull: the tree listing yields the sha256 of an LFS file and the blob id of a small one" {
    const files = try parseTreeJson(testing.allocator,
        \\[{"type":"directory","path":"mtp","size":0},
        \\ {"type":"file","path":"config.json","size":1234,"oid":"aa11"},
        \\ {"type":"file","path":"m.safetensors","size":135,"oid":"ptr","lfs":{"size":5300000000,"oid":"bb22"}},
        \\ {"type":"file","path":"bare","size":5}]
    );
    defer freeRepoFiles(testing.allocator, files);
    try testing.expectEqual(@as(usize, 3), files.len);
    try testing.expectEqualStrings("aa11", files[0].oid);
    try testing.expect(!files[0].lfs);
    try testing.expectEqual(@as(u64, 5_300_000_000), files[1].size);
    try testing.expectEqualStrings("bb22", files[1].oid);
    try testing.expect(files[1].lfs);
    try testing.expectEqualStrings("", files[2].oid);
}

test "hf pull: a manifest survives a round trip" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var files = [_]RepoFile{
        .{ .path = @constCast("config.json"), .size = 12, .oid = @constCast("aa11"), .lfs = false },
        .{ .path = @constCast("d/m \"1\".safetensors"), .size = 99, .oid = @constCast("bb22"), .lfs = true },
    };
    const text = try manifestJson(testing.allocator, .{ .repo = "beamster/X", .commit = "c0ffee", .files = &files });
    defer testing.allocator.free(text);
    const back = try parseManifest(arena.allocator(), text);
    try testing.expectEqualStrings("beamster/X", back.repo);
    try testing.expectEqualStrings("c0ffee", back.commit);
    try testing.expectEqual(@as(usize, 2), back.files.len);
    try testing.expectEqualStrings("d/m \"1\".safetensors", back.files[1].path);
    try testing.expect(back.files[1].lfs and !back.files[0].lfs);
    try testing.expectEqualStrings("aa11", back.files[0].oid);
    try expectError(error.InvalidManifest, parseManifest(arena.allocator(), "{\"version\":3}"));
    try expectError(error.InvalidManifest, parseManifest(arena.allocator(), "nope"));
}

test "hf pull: a record keeps the seal of a weights row and none on a small file" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var files = [_]RepoFile{
        .{ .path = @constCast("config.json"), .size = 12, .oid = @constCast("aa11") },
        .{ .path = @constCast("m.safetensors"), .size = 99, .oid = @constCast("bb22"), .lfs = true, .seal = .{ .inode = 77, .mtime_ns = 1_700_000_000_123_456_789 } },
    };
    const text = try manifestJson(testing.allocator, .{ .repo = "beamster/X", .files = &files });
    defer testing.allocator.free(text);
    const back = try parseManifest(arena.allocator(), text);
    try testing.expect(back.files[0].seal == null);
    try testing.expectEqual(@as(u64, 77), back.files[1].seal.?.inode);
    try testing.expectEqual(@as(i64, 1_700_000_000_123_456_789), back.files[1].seal.?.mtime_ns);
}

test "hf pull: every listed file is sealed except the small text files a user edits by hand" {
    for ([_][]const u8{ "model.safetensors", "mtp/weights.safetensors", "ngram_table.bin", "model.safetensors.index.json", "tokenizer.model", "preprocessor_config.json" }) |p|
        try testing.expect(sealsPath(p));
    for ([_][]const u8{ "config.json", "mtp/config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "tokenizer_extra.json", "special_tokens_map.json", "chat_template.jinja", "chat_template.json", "x.jinja", "NOTES.md", "a.txt" }) |p|
        try testing.expect(!sealsPath(p));
}

test "hf pull: a seal holds until the file is replaced, edited in size or removed" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "m.safetensors", .data = "12345" });
    var f: RepoFile = .{ .path = @constCast("m.safetensors"), .size = 5 };
    try testing.expectEqual(SealCheck.holds, sealCheck(testing.io, tmp.dir, f)); // nothing sealed
    f.seal = Seal.of(try tmp.dir.statFile(testing.io, f.path, .{}));
    try testing.expectEqual(SealCheck.holds, sealCheck(testing.io, tmp.dir, f));
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "m.safetensors", .data = "1234567" });
    try testing.expectEqual(SealCheck.differs, sealCheck(testing.io, tmp.dir, f));
    try tmp.dir.deleteFile(testing.io, "m.safetensors");
    try testing.expectEqual(SealCheck.missing, sealCheck(testing.io, tmp.dir, f));
    f.path = @constCast("../escape");
    try testing.expectEqual(SealCheck.differs, sealCheck(testing.io, tmp.dir, f));
}

test "hf pull: the weights index names each shard once" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try expectError(error.NoIndex, indexedFiles(arena.allocator(), testing.io, tmp.dir));
    try tmp.dir.writeFile(testing.io, .{ .sub_path = weights_index_name, .data = "{\"weight_map\":{\"a\":\"s1.safetensors\",\"b\":\"s2.safetensors\",\"c\":\"s1.safetensors\"}}" });
    const names = try indexedFiles(arena.allocator(), testing.io, tmp.dir);
    try testing.expectEqual(@as(usize, 2), names.len);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = weights_index_name, .data = "{\"weight_map\":{\"a\":3}}" });
    try expectError(error.InvalidIndex, indexedFiles(arena.allocator(), testing.io, tmp.dir));
}

test "hf pull: a file is skipped only when its content id matches" {
    const listed: RepoFile = .{ .path = @constCast("a"), .size = 10, .oid = @constCast("new"), .lfs = true };
    const same: RepoFile = .{ .path = @constCast("a"), .size = 10, .oid = @constCast("new"), .lfs = true };
    const changed: RepoFile = .{ .path = @constCast("a"), .size = 10, .oid = @constCast("old"), .lfs = true };
    try testing.expectEqual(Action.skip, decide(listed, same, true, 10));
    // Same size, other content: the bug a size-only skip had.
    try testing.expectEqual(Action.download, decide(listed, changed, true, 10));
    try testing.expectEqual(Action.download, decide(listed, same, true, 9));
    try testing.expectEqual(Action.download, decide(listed, same, true, null));
    try testing.expectEqual(Action.hash, decide(listed, null, false, 10));
    try testing.expectEqual(Action.hash, decide(listed, null, true, 10));
    const no_oid: RepoFile = .{ .path = @constCast("a"), .size = 10 };
    try testing.expectEqual(Action.skip, decide(no_oid, null, false, 10));
}

test "hf pull: digests are the listing's sha256 and git blob sha1" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "f", .data = "hello\n" });
    var p: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(testing.io, &p);
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/f", .{p[0..n]});
    defer testing.allocator.free(path);
    try testing.expect(digestMatches(testing.io, path, .{ .path = @constCast("f"), .size = 6, .oid = @constCast("5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"), .lfs = true }));
    try testing.expect(digestMatches(testing.io, path, .{ .path = @constCast("f"), .size = 6, .oid = @constCast("ce013625030ba8dba906f756967f9e9ca394464a"), .lfs = false }));
    try testing.expect(!digestMatches(testing.io, path, .{ .path = @constCast("f"), .size = 6, .oid = @constCast("ce013625030ba8dba906f756967f9e9ca394464b"), .lfs = false }));
    const files = [_]RepoFile{
        .{ .path = @constCast("f"), .size = 6, .oid = @constCast("ce013625030ba8dba906f756967f9e9ca394464a") },
        .{ .path = @constCast("f"), .size = 6, .oid = @constCast("0000") },
        .{ .path = @constCast("missing"), .size = 6, .oid = @constCast("0000") },
    };
    var match: [3]bool = undefined;
    hashMatches(testing.io, p[0..n], &files, &match, null);
    try testing.expectEqualSlices(bool, &.{ true, false, false }, &match);
    const stopped = std.atomic.Value(bool).init(true);
    hashMatches(testing.io, p[0..n], &files, &match, &stopped);
    try testing.expectEqualSlices(bool, &.{ false, false, false }, &match);
}

test "hf pull: the bytes present are whole files at their listed size and the partials of the rest" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "whole", .data = "12345" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "old", .data = "123" }); // an older revision beside its partial
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "old.partial", .data = "12" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "old.partial.oid", .data = "abc 9\n" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "legacy.partial", .data = "1234" }); // unkeyed: will not resume
    var p: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(testing.io, &p);
    const files = [_]RepoFile{
        .{ .path = @constCast("whole"), .size = 5 },
        .{ .path = @constCast("old"), .size = 9, .oid = @constCast("abc") },
        .{ .path = @constCast("legacy"), .size = 9, .oid = @constCast("def") },
        .{ .path = @constCast("missing"), .size = 7 },
    };
    try testing.expectEqual(@as(u64, 7), bytesPresent(testing.io, p[0..n], &files));
}

test "hf pull: a duped listing owns its paths and content ids after the source arena is freed" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "m.partial", .data = "12" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "m.partial.oid", .data = "abc 9\n" });
    var p: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(testing.io, &p);

    // The catalog's arena goes with its next refresh; the pre-check reads its own copy of every row.
    var src_buf: [64 * 1024]u8 = undefined;
    var src = std.heap.FixedBufferAllocator.init(&src_buf);
    const files = try parseTreeJson(src.allocator(),
        \\[{"type":"file","path":"m","size":9,"oid":"abc"},
        \\ {"type":"file","path":"bare","size":5}]
    );
    const listing = try dupeListing(testing.allocator, files);
    defer freeRepoFiles(testing.allocator, listing);
    // Scribble over the source the listing came from: a row that still borrows it reads the scribble, not its path or oid.
    @memset(&src_buf, 0xAA);
    try testing.expectEqualStrings("m", listing[0].path);
    try testing.expectEqualStrings("abc", listing[0].oid);
    try testing.expectEqualStrings("bare", listing[1].path);
    try testing.expectEqualStrings("", listing[1].oid);
    // The partial is keyed to the row's own content id: it counts only while that copy is alive.
    try testing.expectEqual(@as(u64, 2), bytesPresent(testing.io, p[0..n], listing));
}

test "hf pull: a partial resumes only under the key of its own remote file" {
    const f: RepoFile = .{ .path = @constCast("m"), .size = 4096, .oid = @constCast("abc") };
    try testing.expect(keyMatches("abc 4096\n", f));
    try testing.expect(!keyMatches("abd 4096\n", f));
    try testing.expect(!keyMatches("abc 4095\n", f));
    try testing.expect(!keyMatches("", f));
    try testing.expect(!keyMatches("abc 4096", .{ .path = f.path, .size = 4096 }));
}

test "hf pull: claiming a partial discards an unkeyed or foreign one and keeps its own" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var p: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(testing.io, &p);
    const partial = try std.fmt.allocPrint(testing.allocator, "{s}/m.partial", .{p[0..n]});
    defer testing.allocator.free(partial);
    const f: RepoFile = .{ .path = @constCast("m"), .size = 4, .oid = @constCast("abc") };
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "m.partial", .data = "xx" });
    _ = try claimPartial(testing.io, partial, f);
    try expectError(error.FileNotFound, tmp.dir.statFile(testing.io, "m.partial", .{}));
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "m.partial", .data = "xx" });
    _ = try claimPartial(testing.io, partial, f);
    _ = try tmp.dir.statFile(testing.io, "m.partial", .{});
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "m.partial.oid", .data = "other 4\n" });
    _ = try claimPartial(testing.io, partial, f);
    try expectError(error.FileNotFound, tmp.dir.statFile(testing.io, "m.partial", .{}));
    dropPartial(testing.io, partial);
    try expectError(error.FileNotFound, tmp.dir.statFile(testing.io, "m.partial.oid", .{}));
}

test "hf pull: revision change discards both .partial and .partial.state, and bytesPresent reads chunk state" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var p: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(testing.io, &p);
    const partial = try std.fmt.allocPrint(testing.allocator, "{s}/m.partial", .{p[0..n]});
    defer testing.allocator.free(partial);

    // Sparse .partial of size 10 (only chunk 3 of len 1 at offset 9..10 completed, not 10 bytes!)
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "m.partial", .data = "0123456789" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "m.partial.oid", .data = "rev1 10\n" });
    var st = try pull_chunks.ChunkState.init(testing.allocator, "rev1", 10, 3);
    defer st.deinit(testing.allocator);
    st.setDone(3); // only last 1-byte chunk completed
    try st.saveAtomic(testing.allocator, testing.io, partial);

    const f_rev1 = [_]RepoFile{.{ .path = @constCast("m"), .size = 10, .oid = @constCast("rev1") }};
    try testing.expectEqual(@as(u64, 1), bytesPresent(testing.io, p[0..n], &f_rev1));

    // Corrupt .partial.state must report 0 present bytes (never sparse stat.size = 10).
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "m.partial.state", .data = "{corrupt" });
    try testing.expectEqual(@as(u64, 0), bytesPresent(testing.io, p[0..n], &f_rev1));

    // Revision change (oid changes) must discard both .partial and .partial.state
    const f_rev2: RepoFile = .{ .path = @constCast("m"), .size = 10, .oid = @constCast("rev2") };
    try testing.expect(try claimPartial(testing.io, partial, f_rev2));
    try expectError(error.FileNotFound, tmp.dir.statFile(testing.io, "m.partial", .{}));
    try expectError(error.FileNotFound, tmp.dir.statFile(testing.io, "m.partial.state", .{}));
}

test "hf pull: a stale partial is not resumed for a listing entry with no content id" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(dir);
    // Bytes of another revision under the final name of this pull's file, and a listing row with no id to check them.
    try tmp.dir.writeFile(io, .{ .sub_path = "m.partial", .data = "xx" });
    const f: RepoFile = .{ .path = @constCast("m"), .size = 4 };
    const partial = try std.fmt.allocPrint(testing.allocator, "{s}/m.partial", .{dir});
    defer testing.allocator.free(partial);
    // A partial resumes only under its `.partial.oid` key, and with no id there is no key: it must start from zero.
    const discarded = try claimPartial(io, partial, f);
    _ = tmp.dir.statFile(io, "m.partial", .{}) catch {
        try testing.expect(discarded);
        return;
    };
    std.debug.print("an unkeyed partial survives for an oid-less row, and curl resumes onto it unverified\n", .{});
    return error.StalePartialKept;
}

test "hf pull: only files the old manifest named and the repo dropped are removed" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for ([_][]const u8{ "kept", "dropped", "mine.txt", "outside" }) |n| try tmp.dir.writeFile(testing.io, .{ .sub_path = n, .data = "x" });
    var p: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(testing.io, &p);
    const old: Manifest = .{ .files = &.{
        .{ .path = @constCast("kept"), .size = 1 },
        .{ .path = @constCast("dropped"), .size = 1 },
        .{ .path = @constCast("../outside"), .size = 1 },
    } };
    const listing = [_]RepoFile{.{ .path = @constCast("kept"), .size = 1 }};
    try testing.expectEqual(@as(usize, 1), removeDropped(testing.io, p[0..n], old, &listing));
    try expectError(error.FileNotFound, tmp.dir.statFile(testing.io, "dropped", .{}));
    _ = try tmp.dir.statFile(testing.io, "kept", .{});
    _ = try tmp.dir.statFile(testing.io, "mine.txt", .{});
    try testing.expect(!safeRelative("/etc/passwd") and !safeRelative("a/../b") and safeRelative("mtp/x.safetensors"));
}

test "hf pull: a repo that renamed a file in case only keeps it" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var p: [std.fs.max_path_bytes]u8 = undefined;
    const dir = p[0..try tmp.dir.realPath(io, &p)];
    try tmp.dir.writeFile(io, .{ .sub_path = "Shard.safetensors", .data = "12345" });
    tmp.dir.access(io, "shard.safetensors", .{}) catch return error.SkipZigTest;
    const old: Manifest = .{ .files = &.{.{ .path = @constCast("shard.safetensors"), .size = 5 }} };
    const listing = [_]RepoFile{.{ .path = @constCast("Shard.safetensors"), .size = 5 }};
    try testing.expectEqual(@as(usize, 0), removeDropped(io, dir, old, &listing));
    _ = tmp.dir.statFile(io, "Shard.safetensors", .{}) catch return error.ListedFileDeleted;
}

test "hf pull: a repo that renamed a file in case only finds the old row" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var p: [std.fs.max_path_bytes]u8 = undefined;
    const dir = p[0..try tmp.dir.realPath(io, &p)];
    try tmp.dir.writeFile(io, .{ .sub_path = "Shard.safetensors", .data = "12345" });
    tmp.dir.access(io, "shard.safetensors", .{}) catch return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const old = try parseManifest(arena.allocator(), "{\"version\":1,\"repo\":\"o/r\",\"commit\":\"c\",\"files\":[{\"path\":\"shard.safetensors\",\"size\":5,\"sha256\":\"aa\"}]}");
    const row = old.find(io, dir, "Shard.safetensors") orelse return error.OldRowNotFound;
    try testing.expectEqualStrings("shard.safetensors", row.path);
    const listed: RepoFile = .{ .path = @constCast("Shard.safetensors"), .size = 5, .oid = @constCast("aa"), .lfs = true };
    try testing.expectEqual(Action.skip, decide(listed, row, true, 5));
}

test "hf pull: on a volume that tells two spellings apart only the dropped one is removed" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "Shard.safetensors", .data = "12345" });
    if (tmp.dir.access(io, "shard.safetensors", .{})) |_| return error.SkipZigTest else |_| {}
    try tmp.dir.writeFile(io, .{ .sub_path = "shard.safetensors", .data = "abcde" });
    var p: [std.fs.max_path_bytes]u8 = undefined;
    const dir = p[0..try tmp.dir.realPath(io, &p)];
    const old: Manifest = .{ .files = &.{.{ .path = @constCast("shard.safetensors"), .size = 5 }} };
    const listing = [_]RepoFile{.{ .path = @constCast("Shard.safetensors"), .size = 5 }};
    try testing.expectEqual(@as(usize, 1), removeDropped(io, dir, old, &listing));
    try expectError(error.FileNotFound, tmp.dir.statFile(io, "shard.safetensors", .{}));
    _ = tmp.dir.statFile(io, "Shard.safetensors", .{}) catch return error.ListedFileDeleted;
}

test "M-62: parseNextLink extracts rel=next from the final HTTP response block and resolveNextLink guards origin" {
    const a = testing.allocator;
    try testing.expectEqualStrings(
        "https://huggingface.co/api/models/o/r/tree/main?recursive=true&cursor=abc",
        parseNextLink("HTTP/1.1 200 OK\r\nLink: <https://huggingface.co/api/models/o/r/tree/main?recursive=true&cursor=abc>; rel=\"next\"\r\n\r\n").?,
    );
    // Multiple comma-separated links (prev before next) and unquoted rel=next.
    try testing.expectEqualStrings(
        "https://huggingface.co/api/models/o/r/tree/main?cursor=p3",
        parseNextLink("HTTP/2 200\r\nlink: <https://huggingface.co/p1>; rel=\"prev\", <https://huggingface.co/api/models/o/r/tree/main?cursor=p3>; rel=next\r\n\r\n").?,
    );
    // Redirect chain: ignore Link from an earlier redirect response if the final block has none.
    try testing.expect(parseNextLink("HTTP/1.1 302 Found\r\nLink: <https://huggingface.co/stale>; rel=\"next\"\r\n\r\nHTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n") == null);
    try testing.expect(parseNextLink("HTTP/1.1 200 OK\r\nLink: <https://huggingface.co/p1>; rel=\"prev\"\r\n\r\n") == null);

    const same = try resolveNextLink(a, "https://huggingface.co", "https://huggingface.co/api/models/o/r/tree/main?cursor=2");
    defer a.free(same);
    try testing.expectEqualStrings("https://huggingface.co/api/models/o/r/tree/main?cursor=2", same);

    const rel = try resolveNextLink(a, "http://127.0.0.1:9999/", "/api/models/o/r/tree/main?cursor=2");
    defer a.free(rel);
    try testing.expectEqualStrings("http://127.0.0.1:9999/api/models/o/r/tree/main?cursor=2", rel);

    try expectError(error.UnsafeNextLink, resolveNextLink(a, "https://huggingface.co", "https://evil.example/api/models/o/r/tree/main"));
    try expectError(error.UnsafeNextLink, resolveNextLink(a, "https://huggingface.co", "//evil.example/steal"));
    try expectError(error.UnsafeNextLink, resolveNextLink(a, "https://huggingface.co", "https://huggingface.co.evil.example/x"));
}

test "hf pull: bytesPresent and hashMatches refuse path traversal outside dir_path and saturate sums" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pack");
    try tmp.dir.writeFile(io, .{ .sub_path = "outside.txt", .data = "hello\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "outside.txt.partial", .data = "hi" });
    try tmp.dir.writeFile(io, .{ .sub_path = "outside.txt.partial.oid", .data = "abc 6\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/inside.txt", .data = "1234" });

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    const pack_dir = try std.fmt.allocPrint(testing.allocator, "{s}/pack", .{root});
    defer testing.allocator.free(pack_dir);
    const abs_outside = try std.fmt.allocPrint(testing.allocator, "{s}/outside.txt", .{root});
    defer testing.allocator.free(abs_outside);

    const files = [_]RepoFile{
        .{ .path = @constCast("../outside.txt"), .size = 6, .oid = @constCast("ce013625030ba8dba906f756967f9e9ca394464a") },
        .{ .path = abs_outside, .size = 6, .oid = @constCast("ce013625030ba8dba906f756967f9e9ca394464a") },
        .{ .path = @constCast("inside.txt"), .size = 4, .oid = @constCast("abc") },
    };
    // Only the confined `inside.txt` counts; `../outside.txt` and absolute path are ignored.
    try testing.expectEqual(@as(u64, 4), bytesPresent(io, pack_dir, &files));

    var match = [_]bool{ true, true, true };
    hashMatches(io, pack_dir, &files, &match, null);
    try testing.expectEqualSlices(bool, &.{ false, false, false }, &match);
}

test "hf pull: indexedFiles rejects unsafe paths and empty weight_map" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(testing.io, .{ .sub_path = weights_index_name, .data = "{\"weight_map\":{\"a\":\"../outside.safetensors\"}}" });
    try expectError(error.InvalidIndex, indexedFiles(arena.allocator(), testing.io, tmp.dir));

    try tmp.dir.writeFile(testing.io, .{ .sub_path = weights_index_name, .data = "{\"weight_map\":{\"a\":\"/abs/shard.safetensors\"}}" });
    try expectError(error.InvalidIndex, indexedFiles(arena.allocator(), testing.io, tmp.dir));

    try tmp.dir.writeFile(testing.io, .{ .sub_path = weights_index_name, .data = "{\"weight_map\":{\"a\":\"sub\\\\shard.safetensors\"}}" });
    try expectError(error.InvalidIndex, indexedFiles(arena.allocator(), testing.io, tmp.dir));

    try tmp.dir.writeFile(testing.io, .{ .sub_path = weights_index_name, .data = "{\"weight_map\":{}}" });
    try expectError(error.InvalidIndex, indexedFiles(arena.allocator(), testing.io, tmp.dir));
}

test "hf pull: parseTreeJson preserves 0-byte LFS size instead of pointer size" {
    const files = try parseTreeJson(testing.allocator,
        \\[{"type":"file","path":"empty.bin","size":128,"oid":"ptr123","lfs":{"size":0,"oid":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"}}]
    );
    defer freeRepoFiles(testing.allocator, files);
    try testing.expectEqual(@as(usize, 1), files.len);
    try testing.expectEqual(@as(u64, 0), files[0].size);
    try testing.expect(files[0].lfs);
    try testing.expectEqualStrings("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", files[0].oid);
}

test "hf pull: parseNextLink respects quoted semicolons and backslash-escaped quotes" {
    // Quoted semicolon containing fake rel=next must not trigger false match.
    const quoted_semi =
        "HTTP/1.1 200 OK\r\n" ++
        "Link: <https://huggingface.co/fake>; title=\"foo;rel=next;bar\"; rel=\"prev\", " ++
        "<https://huggingface.co/real-next>; rel=\"next\"\r\n\r\n";
    try testing.expectEqualStrings("https://huggingface.co/real-next", parseNextLink(quoted_semi).?);

    // Escaped quote inside parameter value must not invert quote state before comma or semicolon.
    const escaped_quote =
        "HTTP/1.1 200 OK\r\n" ++
        "Link: <https://huggingface.co/p1>; title=\"12\\\" model, v2\"; rel=\"prev\", " ++
        "<https://huggingface.co/p2>; rel=\"next\"\r\n\r\n";
    try testing.expectEqualStrings("https://huggingface.co/p2", parseNextLink(escaped_quote).?);

    // Escaped quote followed by fake ;rel=next inside quotes.
    const escaped_semi =
        "HTTP/1.1 200 OK\r\n" ++
        "Link: <https://huggingface.co/fake>; title=\"12\\\";rel=next\"; rel=\"prev\"\r\n\r\n";
    try testing.expect(parseNextLink(escaped_semi) == null);

    // Escaped backslash immediately before closing quote closes the quoted string properly.
    const escaped_backslash =
        "HTTP/1.1 200 OK\r\n" ++
        "Link: <https://huggingface.co/p1>; title=\"dir\\\\\"; rel=\"prev\", " ++
        "<https://huggingface.co/p3>; rel=\"next\"\r\n\r\n";
    try testing.expectEqualStrings("https://huggingface.co/p3", parseNextLink(escaped_backslash).?);

    // Escaped character inside quoted rel value and unclosed/malformed rel value.
    try testing.expectEqualStrings(
        "https://huggingface.co/p4",
        parseNextLink("HTTP/1.1 200 OK\r\nLink: <https://huggingface.co/p4>; rel=\"prev \\next\"\r\n\r\n").?,
    );
    try testing.expect(parseNextLink("HTTP/1.1 200 OK\r\nLink: <https://huggingface.co/p5>; rel=\"next\\\"\r\n\r\n") == null);
}

test "hf pull: bytesPresent credits 0 for oversized single-stream or parallel .partial files" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    const par_path = try std.fmt.allocPrint(testing.allocator, "{s}/par.safetensors.partial", .{dir});
    defer testing.allocator.free(par_path);

    // Oversized parallel .partial (12 bytes on disk vs expected 10 bytes) with valid chunk state.
    try tmp.dir.writeFile(io, .{ .sub_path = "par.safetensors.partial", .data = "0123456789ab" });
    try tmp.dir.writeFile(io, .{ .sub_path = "par.safetensors.partial.oid", .data = "rev1 10\n" });
    var st = try pull_chunks.ChunkState.init(testing.allocator, "rev1", 10, 4);
    defer st.deinit(testing.allocator);
    st.setDone(0);
    try st.saveAtomic(testing.allocator, io, par_path);

    // Oversized single-stream .partial (12 bytes on disk vs expected 10 bytes).
    try tmp.dir.writeFile(io, .{ .sub_path = "seq.safetensors.partial", .data = "0123456789ab" });
    try tmp.dir.writeFile(io, .{ .sub_path = "seq.safetensors.partial.oid", .data = "rev2 10\n" });

    const files = [_]RepoFile{
        .{ .path = @constCast("par.safetensors"), .size = 10, .oid = @constCast("rev1") },
        .{ .path = @constCast("seq.safetensors"), .size = 10, .oid = @constCast("rev2") },
    };
    try testing.expectEqual(@as(u64, 0), bytesPresent(io, dir, &files));
}

test "hf pull: safeRelative refuses backslash and NUL bytes" {
    try testing.expect(!safeRelative("a\\b.safetensors"));
    try testing.expect(!safeRelative("..\\outside.safetensors"));
    try testing.expect(!safeRelative("a\x00b.safetensors"));
    try testing.expect(!safeRelative(""));
    try testing.expect(!safeRelative("/abs"));
    try testing.expect(!safeRelative("./a"));
    try testing.expect(safeRelative("mtp/weights.safetensors"));
}
