//! Shared workspace confinement and safe file I/O primitives (std-only, host tier).
//!
//! Unifies path confinement, secret/dotfile filtering, non-blocking regular-file opens (FIFO &
//! symlink guards), atomic writes, bounded reads, exact text edits, directory listing, and
//! confined file search across `repl_tools`, `mcp/native_worker`, and `mcp/stdio`.
const std = @import("std");
const posix = std.posix;

// ── Secret & Policy Confinement ─────────────────────────────────────────

/// Returns true when a single path component may hold credentials or keys.
/// Always refused under every `Policy`, even when `allow_dotfiles = true`.
pub fn isSecretName(name: []const u8) bool {
    for ([_][]const u8{ ".ssh", ".aws", ".gnupg" }) |n| if (std.ascii.eqlIgnoreCase(name, n)) return true;
    for ([_][]const u8{ ".env", "id_", "credentials" }) |p| if (std.ascii.startsWithIgnoreCase(name, p)) return true;
    for ([_][]const u8{ ".pem", ".key", ".p12", ".pfx" }) |x| if (std.ascii.endsWithIgnoreCase(name, x)) return true;
    return std.ascii.findIgnoreCase(name, ".keychain") != null;
}

/// Parameterizes workspace confinement across surfaces (strict REPL vs coding-agent workspace).
pub const Policy = struct {
    /// Permit non-secret dot-prefixed entries such as `.github/` and `.gitignore`.
    /// Credential names matching `isSecretName` are ALWAYS refused regardless of this flag.
    allow_dotfiles: bool = false,
    /// Permit an empty or whitespace-only `user_path` to resolve to `root` itself.
    allow_empty_path: bool = false,
    /// Permit `confineWriteTarget` to accept paths whose parent directories do not exist yet.
    allow_missing_parents: bool = false,
    /// Permit `confineWriteTarget` to follow an existing live symlink whose resolved target
    /// stays inside `root` (and passes component checks). Dangling, looping, escaping, and
    /// secret-pointing symlinks are ALWAYS refused.
    follow_in_root_write_symlink: bool = false,
};

/// Strict REPL / MCP-chat policy: hides dotfiles, allows empty path (`""` -> root), requires
/// existing parent directories for writes, and resolves live in-root symlinks on write.
pub const repl_policy: Policy = .{
    .allow_dotfiles = false,
    .allow_empty_path = true,
    .allow_missing_parents = false,
    .follow_in_root_write_symlink = true,
};

/// Coding-agent policy (`native_worker`): permits non-secret dotfiles (`.github/`, `.gitignore`),
/// rejects empty paths, permits new nested parent directories, and forbids writing through any
/// symlink (even internal).
pub const coding_policy: Policy = .{
    .allow_dotfiles = true,
    .allow_empty_path = false,
    .allow_missing_parents = true,
    .follow_in_root_write_symlink = false,
};

pub const Refusal = enum {
    outside,
    hidden,
    secret,
    missing,
    missing_parent,
    not_a_file,
    symlink_write,
};

pub const Confined = union(enum) {
    ok: []u8,
    refused: Refusal,
};

/// Returns `path` relative to `root` (empty slice when equal), or `null` when `path` is outside `root`.
pub fn withinRoot(root: []const u8, path: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, path, root)) return "";
    if (root.len == 1 and root[0] == '/' and path.len > 0 and path[0] == '/') return path[1..];
    if (path.len > root.len and std.mem.startsWith(u8, path, root) and path[root.len] == '/') {
        return path[root.len + 1 ..];
    }
    return null;
}

/// Validates every `/`-separated component of `rel` under `policy`.
/// Always rejects NUL bytes, `..`, and `isSecretName`; rejects dot-prefixed entries unless `policy.allow_dotfiles`.
pub fn componentRefusal(policy: Policy, rel: []const u8) ?Refusal {
    if (std.mem.indexOfScalar(u8, rel, 0) != null) return .outside;
    var it = std.mem.tokenizeScalar(u8, rel, '/');
    while (it.next()) |c| {
        if (std.mem.eql(u8, c, ".")) continue;
        if (std.mem.eql(u8, c, "..")) return .outside;
        if (isSecretName(c)) return .secret;
        if (!policy.allow_dotfiles and c[0] == '.') return .hidden;
    }
    return null;
}

/// Resolves an existing entry strictly inside `root` (itself a realpath), validating components
/// both as typed and after symlink resolution.
pub fn confinePath(
    allocator: std.mem.Allocator,
    io: std.Io,
    root: []const u8,
    user_path: []const u8,
    policy: Policy,
) error{OutOfMemory}!Confined {
    const trimmed = std.mem.trim(u8, user_path, " \t\r\n");
    if (std.mem.indexOfScalar(u8, trimmed, 0) != null) return .{ .refused = .outside };
    if (trimmed.len == 0 and !policy.allow_empty_path) return .{ .refused = .outside };
    const rel = if (std.fs.path.isAbsolute(trimmed))
        withinRoot(root, trimmed) orelse return .{ .refused = .outside }
    else
        trimmed;
    if (componentRefusal(policy, rel)) |reason| return .{ .refused = reason };

    const joined = try std.fs.path.join(allocator, &.{ root, rel });
    defer allocator.free(joined);
    const real_z = std.Io.Dir.realPathFileAbsoluteAlloc(io, joined, allocator) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ .refused = .missing },
    };
    defer allocator.free(real_z);

    const real_rel = withinRoot(root, real_z) orelse return .{ .refused = .outside };
    if (componentRefusal(policy, real_rel)) |reason| return .{ .refused = reason };
    return .{ .ok = try allocator.dupe(u8, real_z) };
}

/// Resolves a write target when the final component may not exist yet, requiring its parent folder
/// to already exist inside `root` and refusing any symlink (dangling, looping, or live) at `base`.
pub fn confineNewPath(
    allocator: std.mem.Allocator,
    io: std.Io,
    root: []const u8,
    user_path: []const u8,
    policy: Policy,
) error{OutOfMemory}!Confined {
    var strict = policy;
    strict.allow_missing_parents = false;
    strict.follow_in_root_write_symlink = false;
    return confineWriteTarget(allocator, io, root, user_path, strict);
}

/// Resolves a write target strictly inside `root` according to `policy`.
/// - When `policy.follow_in_root_write_symlink` is true (REPL policy): follows an existing
///   in-root symlink via `confinePath`, otherwise falls back to `confineNewPath` (blocking
///   dangling/looping symlinks).
/// - Otherwise (coding policy): walks components from `root` one by one so brand-new nested
///   subdirectories are permitted (when `policy.allow_missing_parents`) while rejecting ALL
///   final-component symlinks (live or dangling), directories, escapes, and secrets.
pub fn confineWriteTarget(
    allocator: std.mem.Allocator,
    io: std.Io,
    root: []const u8,
    user_path: []const u8,
    policy: Policy,
) error{OutOfMemory}!Confined {
    const trimmed = std.mem.trim(u8, user_path, " \t\r\n");
    if (std.mem.indexOfScalar(u8, trimmed, 0) != null) return .{ .refused = .outside };
    if (trimmed.len == 0) return .{ .refused = .not_a_file };
    const rel = if (std.fs.path.isAbsolute(trimmed))
        withinRoot(root, trimmed) orelse return .{ .refused = .outside }
    else
        trimmed;
    if (rel.len == 0 or rel[rel.len - 1] == '/') return .{ .refused = .not_a_file };
    if (componentRefusal(policy, rel)) |reason| return .{ .refused = reason };

    var comps: std.ArrayList([]const u8) = .empty;
    defer comps.deinit(allocator);
    var last_raw_comp: ?[]const u8 = null;
    var it = std.mem.tokenizeScalar(u8, rel, '/');
    while (it.next()) |c| {
        last_raw_comp = c;
        if (std.mem.eql(u8, c, ".")) continue;
        try comps.append(allocator, c);
    }
    if (comps.items.len == 0 or std.mem.eql(u8, last_raw_comp.?, ".")) return .{ .refused = .not_a_file };

    if (policy.follow_in_root_write_symlink) {
        switch (try confinePath(allocator, io, root, user_path, policy)) {
            .ok => |real| return .{ .ok = real },
            .refused => |reason| if (reason != .missing) return .{ .refused = reason },
        }
    }

    // Nullable ownership: every manual `free` clears the slot first so `defer` never double-frees on OOM.
    var cur: ?[]u8 = try allocator.dupe(u8, root);
    defer if (cur) |p| allocator.free(p);

    for (comps.items, 0..) |comp, idx| {
        const is_last = (idx + 1 == comps.items.len);
        const dir = std.Io.Dir.openDirAbsolute(io, cur.?, .{}) catch {
            return .{ .refused = .outside };
        };
        defer dir.close(io);

        var next: ?[]u8 = try std.fs.path.join(allocator, &.{ cur.?, comp });
        defer if (next) |p| allocator.free(p);

        if (dir.statFile(io, comp, .{ .follow_symlinks = false })) |st| {
            if (st.kind == .sym_link) {
                if (is_last) return .{ .refused = .symlink_write };
                // Intermediate symlink: must resolve to an existing permitted directory inside `root`.
                const resolved = std.Io.Dir.realPathFileAbsoluteAlloc(io, next.?, allocator) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return .{ .refused = .symlink_write },
                };
                defer allocator.free(resolved);
                const res_rel = withinRoot(root, resolved) orelse return .{ .refused = .outside };
                if (componentRefusal(policy, res_rel)) |reason| return .{ .refused = reason };
                var sub_d = std.Io.Dir.openDirAbsolute(io, resolved, .{}) catch {
                    return .{ .refused = .not_a_file };
                };
                sub_d.close(io);
                const dup = try allocator.dupe(u8, resolved);
                allocator.free(cur.?);
                cur = dup;
            } else if (st.kind == .directory) {
                if (is_last) return .{ .refused = .not_a_file };
                allocator.free(cur.?);
                cur = next;
                next = null;
            } else {
                if (!is_last) return .{ .refused = .not_a_file };
                allocator.free(cur.?);
                cur = null;
                const out = next.?;
                next = null;
                return .{ .ok = out };
            }
        } else |err| switch (err) {
            error.FileNotFound => {
                if (!is_last and !policy.allow_missing_parents) return .{ .refused = .missing_parent };
                // Remaining components do not exist yet and already passed `componentRefusal`.
                allocator.free(cur.?);
                cur = next;
                next = null;
                for (comps.items[idx + 1 ..]) |rem_comp| {
                    const extended = try std.fs.path.join(allocator, &.{ cur.?, rem_comp });
                    allocator.free(cur.?);
                    cur = extended;
                }
                const out = cur.?;
                cur = null;
                return .{ .ok = out };
            },
            else => return .{ .refused = .outside },
        }
    }
    const out = cur.?;
    cur = null;
    return .{ .ok = out };
}

// ── Safe Regular-File Open, Read & Atomic Write ─────────────────────────

/// `openat(2)` flags for regular-file reads: `O_NONBLOCK` stops a writer-less FIFO from hanging
/// `open(2)`, `O_NOFOLLOW` stops final-component symlink swaps, `O_NOCTTY` avoids acquiring a
/// controlling terminal on device nodes, and `O_CLOEXEC` keeps the fd out of child processes.
const regular_open_flags: posix.O = .{
    .ACCMODE = .RDONLY,
    .NONBLOCK = true,
    .NOFOLLOW = true,
    .NOCTTY = true,
    .CLOEXEC = true,
};

fn finishRegularFile(io: std.Io, fd: posix.fd_t) !std.Io.File {
    errdefer _ = std.c.close(fd);
    const f: std.Io.File = .{ .handle = fd, .flags = .{ .nonblocking = true } };
    const st = try f.stat(io);
    if (st.kind == .directory) return error.IsDir;
    if (st.kind != .file) return error.NotRegularFile;
    const cur_fl = std.c.fcntl(fd, std.c.F.GETFL, @as(c_int, 0));
    if (cur_fl >= 0) {
        const nonblock: c_int = @bitCast(posix.O{ .NONBLOCK = true });
        _ = std.c.fcntl(fd, std.c.F.SETFL, cur_fl & ~nonblock);
    }
    return .{ .handle = fd, .flags = .{ .nonblocking = false } };
}

/// Opens an absolute path as a regular file without ever blocking on FIFOs or following a
/// final-component symlink. Returns `error.IsDir` for directories and `error.NotRegularFile`
/// for FIFOs, devices, sockets, etc.
pub fn openRegularFile(io: std.Io, abs_path: []const u8) !std.Io.File {
    const fd = try posix.openat(posix.AT.FDCWD, abs_path, regular_open_flags, 0);
    return finishRegularFile(io, fd);
}

/// Like `openRegularFile`, relative to an already-open directory handle.
pub fn openRegularFileAt(io: std.Io, dir: std.Io.Dir, sub_path: []const u8) !std.Io.File {
    const fd = try posix.openat(dir.handle, sub_path, regular_open_flags, 0);
    return finishRegularFile(io, fd);
}

fn readFileAlloc(allocator: std.mem.Allocator, io: std.Io, file: std.Io.File, max_bytes: usize) ![]u8 {
    defer file.close(io);
    var rbuf: [8192]u8 = undefined;
    var r = file.reader(io, &rbuf);
    return r.interface.allocRemaining(allocator, .limited(max_bytes));
}

/// Opens `abs_path` safely via `openRegularFile` and reads up to `max_bytes` into an owned buffer.
pub fn readRegularFileAlloc(allocator: std.mem.Allocator, io: std.Io, abs_path: []const u8, max_bytes: usize) ![]u8 {
    return readFileAlloc(allocator, io, try openRegularFile(io, abs_path), max_bytes);
}

/// Opens `sub_path` relative to `dir` via `openRegularFileAt` and reads up to `max_bytes`.
pub fn readRegularFileAtAlloc(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, sub_path: []const u8, max_bytes: usize) ![]u8 {
    return readFileAlloc(allocator, io, try openRegularFileAt(io, dir, sub_path), max_bytes);
}

fn ensureParentDirsAbsolute(io: std.Io, abs_dir: []const u8) void {
    if (abs_dir.len <= 1 or abs_dir[0] != '/') return;
    var i: usize = 1;
    while (i <= abs_dir.len) : (i += 1) {
        if (i == abs_dir.len or abs_dir[i] == '/') {
            const sub = abs_dir[0..i];
            if (sub.len > 1) {
                std.Io.Dir.createDirAbsolute(io, sub, .default_dir) catch {};
            }
        }
    }
}

pub const WriteOptions = struct {
    /// Create missing parent directories beneath the confined target before writing.
    create_parents: bool = false,
    /// Preserve the existing file's POSIX permission bits (`mode & 0o7777`) when replacing.
    preserve_permissions: bool = true,
};

/// Atomically writes `bytes` to `real_target` via a same-directory temporary file and rename,
/// leaving any existing file untouched on failure.
pub fn writeFileAtomic(io: std.Io, real_target: []const u8, bytes: []const u8, opts: WriteOptions) !void {
    const parent = std.fs.path.dirname(real_target) orelse return error.InvalidTarget;
    const base = std.fs.path.basename(real_target);
    if (base.len == 0 or std.mem.eql(u8, base, ".") or std.mem.eql(u8, base, "..")) return error.InvalidTarget;
    if (opts.create_parents) ensureParentDirsAbsolute(io, parent);
    var dir = try std.Io.Dir.openDirAbsolute(io, parent, .{});
    defer dir.close(io);
    const old: ?std.Io.File.Stat = dir.statFile(io, base, .{ .follow_symlinks = false }) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    if (old) |st| {
        if (st.kind == .directory) return error.IsDir;
        if (st.kind != .file) return error.NotRegularFile;
    }
    var staged = try dir.createFileAtomic(io, base, .{ .replace = true });
    defer staged.deinit(io);
    if (opts.preserve_permissions) {
        if (old) |st| staged.file.setPermissions(io, .fromMode(st.permissions.toMode() & 0o7777)) catch {};
    }
    var wbuf: [8192]u8 = undefined;
    var fw = staged.file.writer(io, &wbuf);
    fw.interface.writeAll(bytes) catch |err| return fw.err orelse err;
    fw.interface.flush() catch |err| return fw.err orelse err;
    try staged.replace(io);
}

// ── UTF-8, Binary Sniff, Text Edits & Line Windows ──────────────────────

/// Returns the largest index `<= @min(slice.len, max_len)` that does not split a multi-byte UTF-8 codepoint.
pub fn utf8Floor(slice: []const u8, max_len: usize) usize {
    const cut = @min(slice.len, max_len);
    if (cut == 0) return 0;
    var start = cut - 1;
    var cont: usize = 0;
    while (start > 0 and cont < 3 and (slice[start] & 0xC0) == 0x80) : (cont += 1) {
        start -= 1;
    }
    const lead = slice[start];
    if (lead < 0x80) {
        return if (start == cut - 1) cut else start + 1;
    }
    const seq_len = std.unicode.utf8ByteSequenceLength(lead) catch return start;
    if (cut - start >= seq_len) return start + seq_len;
    return start;
}

/// Truncates `s` to at most `max_bytes` without splitting a multi-byte UTF-8 codepoint.
pub fn truncateUtf8(s: []const u8, max_bytes: usize) []const u8 {
    if (s.len <= max_bytes) return s;
    return s[0..utf8Floor(s, max_bytes)];
}

/// Advances past any leading UTF-8 continuation bytes so a tail slice starts on a valid codepoint boundary.
pub fn trimLeadingUtf8Continuation(s: []const u8) []const u8 {
    var start: usize = 0;
    while (start < s.len and (s[start] & 0xC0) == 0x80) : (start += 1) {}
    return s[start..];
}

/// Trims any incomplete trailing multi-byte UTF-8 sequence from `s`.
pub fn trimTrailingIncompleteUtf8(s: []const u8) []const u8 {
    return s[0..utf8Floor(s, s.len)];
}

/// Returns true when a NUL byte appears within the first `sniff_len` bytes of `bytes`.
pub fn looksBinary(bytes: []const u8, sniff_len: usize) bool {
    return std.mem.indexOfScalar(u8, bytes[0..@min(bytes.len, sniff_len)], 0) != null;
}

/// Counts non-overlapping occurrences of `needle` in `hay`.
pub fn countMatches(hay: []const u8, needle: []const u8) usize {
    if (needle.len == 0) return 0;
    var n: usize = 0;
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, hay, i, needle)) |at| {
        n += 1;
        i = at + needle.len;
    }
    return n;
}

/// Replaces either the first occurrence or every non-overlapping occurrence of `needle` in `hay`.
pub fn replaceMatches(allocator: std.mem.Allocator, hay: []const u8, needle: []const u8, with: []const u8, all: bool) ![]u8 {
    if (needle.len == 0) return allocator.dupe(u8, hay);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const want: usize = if (all) std.math.maxInt(usize) else 1;
    var i: usize = 0;
    var done: usize = 0;
    while (done < want) : (done += 1) {
        const at = std.mem.indexOfPos(u8, hay, i, needle) orelse break;
        try out.appendSlice(allocator, hay[i..at]);
        try out.appendSlice(allocator, with);
        i = at + needle.len;
    }
    try out.appendSlice(allocator, hay[i..]);
    return out.toOwnedSlice(allocator);
}

pub const TextEditOutcome = union(enum) {
    ok: struct {
        bytes: []u8,
        replaced: usize,
    },
    not_found,
    ambiguous: usize,
};

/// Applies a unique-or-replace-all exact string edit to `existing`.
pub fn applyTextEdit(
    allocator: std.mem.Allocator,
    existing: []const u8,
    old_string: []const u8,
    new_string: []const u8,
    replace_all: bool,
) !TextEditOutcome {
    const matches = countMatches(existing, old_string);
    if (matches == 0) return .not_found;
    if (matches > 1 and !replace_all) return .{ .ambiguous = matches };
    const edited = try replaceMatches(allocator, existing, old_string, new_string, replace_all);
    return .{ .ok = .{ .bytes = edited, .replaced = matches } };
}

/// Formats a 1-based line-numbered window `[start_line..end_line]` of `data`, bounded by
/// `max_lines` and `max_output_bytes`.
pub fn formatLineWindow(
    allocator: std.mem.Allocator,
    data: []const u8,
    start_line: usize,
    end_line_opt: ?usize,
    max_lines: usize,
    max_output_bytes: usize,
) ![]u8 {
    if (data.len == 0) {
        return allocator.dupe(u8, "[empty file: 0 lines]");
    }
    var lines: std.ArrayList([]const u8) = .empty;
    defer lines.deinit(allocator);
    var pos: usize = 0;
    while (pos < data.len) {
        if (std.mem.indexOfScalarPos(u8, data, pos, '\n')) |nl| {
            const raw_line = data[pos..nl];
            const clean = if (raw_line.len > 0 and raw_line[raw_line.len - 1] == '\r') raw_line[0 .. raw_line.len - 1] else raw_line;
            try lines.append(allocator, clean);
            pos = nl + 1;
        } else {
            const raw_line = data[pos..];
            const clean = if (raw_line.len > 0 and raw_line[raw_line.len - 1] == '\r') raw_line[0 .. raw_line.len - 1] else raw_line;
            try lines.append(allocator, clean);
            break;
        }
    }

    const total_lines = lines.items.len;
    const start = @max(start_line, 1);
    if (start > total_lines) {
        return std.fmt.allocPrint(allocator, "[start_line {d} exceeds file length ({d} lines)]", .{ start, total_lines });
    }

    const cap_end = if (max_lines == 0) start - 1 else @min(total_lines, start +| (max_lines - 1));
    const target_end = if (end_line_opt) |el| @min(cap_end, el) else cap_end;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var shown_end: usize = start - 1;
    var byte_truncated = false;
    var line_no: usize = start;
    while (line_no <= target_end) : (line_no += 1) {
        const line_text = lines.items[line_no - 1];
        var prefix_buf: [32]u8 = undefined;
        const prefix = std.fmt.bufPrint(&prefix_buf, "{d}: ", .{line_no}) catch unreachable;
        const needed = prefix.len + line_text.len + 1;
        if (out.items.len + needed > max_output_bytes) {
            if (out.items.len == 0) {
                const avail = max_output_bytes -| (prefix.len + 1);
                try out.appendSlice(allocator, prefix);
                try out.appendSlice(allocator, truncateUtf8(line_text, avail));
                try out.append(allocator, '\n');
                shown_end = line_no;
            }
            byte_truncated = true;
            break;
        }
        try out.appendSlice(allocator, prefix);
        try out.appendSlice(allocator, line_text);
        try out.append(allocator, '\n');
        shown_end = line_no;
    }

    if (start > 1 or shown_end < total_lines or byte_truncated) {
        try out.print(
            allocator,
            "[showing lines {d}-{d} of {d}; pass start_line/end_line for more]",
            .{ start, shown_end, total_lines },
        );
    }
    return out.toOwnedSlice(allocator);
}

// ── Directory Listing & Confined Search ─────────────────────────────────

pub const ListResult = struct {
    entries: [][]u8,
    hidden_count: usize,

    pub fn deinit(self: ListResult, allocator: std.mem.Allocator) void {
        for (self.entries) |n| allocator.free(n);
        allocator.free(self.entries);
    }
};

/// Lists entries inside an already-confined directory `real_dir`, filtering secret names (always)
/// and dotfiles (unless `policy.allow_dotfiles`), sorted lexicographically with `/` for dirs and `@` for symlinks.
pub fn listDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    real_dir: []const u8,
    policy: Policy,
    max_entries: usize,
) !ListResult {
    var dir = try std.Io.Dir.openDirAbsolute(io, real_dir, .{ .iterate = true });
    defer dir.close(io);
    var names = std.ArrayList([]u8).empty;
    errdefer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }
    var hidden: usize = 0;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        const is_hidden_dot = entry.name.len == 0 or (!policy.allow_dotfiles and entry.name[0] == '.');
        if (is_hidden_dot or isSecretName(entry.name)) {
            hidden += 1;
            continue;
        }
        if (names.items.len == max_entries) break;
        const suffix: []const u8 = switch (entry.kind) {
            .directory => "/",
            .sym_link => "@",
            else => "",
        };
        try names.ensureUnusedCapacity(allocator, 1);
        names.appendAssumeCapacity(try std.mem.concat(allocator, u8, &.{ entry.name, suffix }));
    }
    std.mem.sort([]u8, names.items, {}, struct {
        fn lt(_: void, x: []u8, y: []u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);
    return .{
        .entries = try names.toOwnedSlice(allocator),
        .hidden_count = hidden,
    };
}

/// Checks whether `path` has extension `ext` (`".zig"` or `"zig"`, ASCII case-insensitive).
/// An empty `ext` matches all paths.
pub fn extensionMatches(ext: []const u8, path: []const u8) bool {
    const want = if (ext.len > 0 and ext[0] == '.') ext[1..] else ext;
    if (want.len == 0) return true;
    const have = std.fs.path.extension(path);
    const have_bare = if (have.len > 0 and have[0] == '.') have[1..] else have;
    return std.ascii.eqlIgnoreCase(have_bare, want);
}

pub const SearchOptions = struct {
    policy: Policy = repl_policy,
    skip_dirs: []const []const u8 = &.{},
    extension: []const u8 = "",
    max_matches: usize = 100,
    max_files: usize = 5000,
    max_file_bytes: usize = 1024 * 1024,
    max_depth: ?usize = null,
    max_output_bytes: ?usize = null,
    max_line_bytes: usize = 200,
    binary_sniff_bytes: usize = 8192,
    trim_matched_line: bool = false,
};

pub const SearchResult = struct {
    output: []u8,
    matches: usize,
    truncated: bool,
};

/// Scans `data` line by line with `matcher.matches(line)` and appends `<rel_path>:<line_no>: <shown>\n`
/// to `out`. Returns `true` when the match or output byte cap is reached.
pub fn scanLines(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    rel_path: []const u8,
    data: []const u8,
    opts: SearchOptions,
    matcher: anytype,
    matches: *usize,
) !bool {
    if (opts.max_matches == 0) return true;
    var pos: usize = 0;
    var line_no: usize = 0;
    while (pos < data.len) {
        const nl = std.mem.indexOfScalarPos(u8, data, pos, '\n');
        const end = nl orelse data.len;
        const raw = data[pos..end];
        const line = if (raw.len > 0 and raw[raw.len - 1] == '\r') raw[0 .. raw.len - 1] else raw;
        line_no += 1;
        pos = if (nl) |n| n + 1 else data.len;
        if (!try matcher.matches(line)) continue;

        const base_line = if (opts.trim_matched_line) std.mem.trim(u8, line, " \t") else line;
        const shown = if (base_line.len > opts.max_line_bytes)
            base_line[0..utf8Floor(base_line, opts.max_line_bytes)]
        else
            base_line;
        if (opts.max_output_bytes) |cap| {
            const needed = rel_path.len + 24 + shown.len + 1;
            if (out.items.len + needed > cap) return true;
        }
        try out.print(allocator, "{s}:{d}: {s}\n", .{ rel_path, line_no, shown });
        matches.* += 1;
        if (matches.* >= opts.max_matches) return true;
    }
    return false;
}

fn dirInList(list: []const []const u8, name: []const u8) bool {
    for (list) |d| if (std.mem.eql(u8, name, d)) return true;
    return false;
}

/// Walks an already-confined directory `real_dir` (with `rel_prefix = withinRoot(root, real_dir)`),
/// skipping symlinks, FIFOs, binary files, secret names, dotfiles (when `!opts.policy.allow_dotfiles`),
/// and `opts.skip_dirs`, scanning every matching regular file via `matcher.matches(line)`.
pub fn searchDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    real_dir: []const u8,
    rel_prefix: []const u8,
    opts: SearchOptions,
    matcher: anytype,
) !SearchResult {
    var dir = try std.Io.Dir.openDirAbsolute(io, real_dir, .{ .iterate = true });
    defer dir.close(io);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var matches: usize = 0;
    var truncated = false;
    var files_scanned: usize = 0;

    var walker = try dir.walkSelectively(allocator);
    defer {
        while (walker.stack.items.len > 1) walker.leave(io);
        walker.deinit();
    }
    walk: while (true) {
        const entry_opt = walker.next(io) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => continue :walk,
        };
        const entry = entry_opt orelse break :walk;
        if (entry.basename.len == 0) continue;
        if ((!opts.policy.allow_dotfiles and entry.basename[0] == '.') or isSecretName(entry.basename)) continue;

        switch (entry.kind) {
            .directory => {
                if (dirInList(opts.skip_dirs, entry.basename)) continue;
                if (opts.max_depth) |md| if (entry.depth() >= md) continue;
                walker.enter(io, entry) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => {},
                };
                continue;
            },
            .file => {},
            // Symlinks and special entries are never followed or opened during walks.
            else => continue,
        }
        if (!extensionMatches(opts.extension, entry.basename)) continue;
        files_scanned += 1;
        if (files_scanned > opts.max_files) {
            truncated = true;
            break :walk;
        }
        const data = readRegularFileAtAlloc(allocator, io, entry.dir, entry.basename, opts.max_file_bytes) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => continue,
        };
        defer allocator.free(data);
        if (looksBinary(data, opts.binary_sniff_bytes)) continue;

        var rel_buf: std.ArrayList(u8) = .empty;
        defer rel_buf.deinit(allocator);
        if (rel_prefix.len > 0) {
            try rel_buf.print(allocator, "{s}/{s}", .{ rel_prefix, entry.path });
        } else {
            try rel_buf.appendSlice(allocator, entry.path);
        }
        if (try scanLines(allocator, &out, rel_buf.items, data, opts, matcher, &matches)) {
            truncated = true;
            break :walk;
        }
    }
    return .{
        .output = try out.toOwnedSlice(allocator),
        .matches = matches,
        .truncated = truncated,
    };
}

// ── Unit Tests ──────────────────────────────────────────────────────────

const testing = std.testing;
extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;

test "workspace_fs: allow_dotfiles=false vs true, secret names, .. traversal, and NUL rejection" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj/.github/workflows");
    try tmp.dir.createDirPath(io, "proj/.ssh");
    try tmp.dir.createDirPath(io, "proj/sub");
    try tmp.dir.createDirPath(io, "outside");
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/readme.md", .data = "ok\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/.github/workflows/ci.yml", .data = "name: ci\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/.gitignore", .data = ".zig-cache/\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/.env", .data = "TOKEN=1\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/.ssh/id_rsa", .data = "SECRET\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/server.key", .data = "KEY\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/escape.txt", .data = "nope\n" });

    const root = try tmp.dir.realPathFileAlloc(io, "proj", a);
    defer a.free(root);
    const outside_abs = try std.fmt.allocPrint(a, "{s}/../outside/escape.txt", .{root});
    defer a.free(outside_abs);

    // allow_dotfiles=false (repl_policy): blocks .github/ and .gitignore, permits empty path.
    switch (try confinePath(a, io, root, ".github/workflows/ci.yml", repl_policy)) {
        .refused => |r| try testing.expectEqual(Refusal.hidden, r),
        .ok => |p| {
            a.free(p);
            return error.TestUnexpectedResult;
        },
    }
    switch (try confinePath(a, io, root, ".gitignore", repl_policy)) {
        .refused => |r| try testing.expectEqual(Refusal.hidden, r),
        .ok => |p| {
            a.free(p);
            return error.TestUnexpectedResult;
        },
    }
    switch (try confinePath(a, io, root, "", repl_policy)) {
        .ok => |p| {
            defer a.free(p);
            try testing.expectEqualStrings(root, p);
        },
        .refused => return error.TestUnexpectedResult,
    }

    // allow_dotfiles=true (coding_policy): permits .github/ and .gitignore, refuses empty path & secrets.
    for ([_][]const u8{ ".github/workflows/ci.yml", ".gitignore", "readme.md" }) |good| {
        switch (try confinePath(a, io, root, good, coding_policy)) {
            .ok => |p| a.free(p),
            .refused => return error.TestUnexpectedResult,
        }
    }
    switch (try confinePath(a, io, root, "", coding_policy)) {
        .refused => |r| try testing.expectEqual(Refusal.outside, r),
        .ok => |p| {
            a.free(p);
            return error.TestUnexpectedResult;
        },
    }

    // Both policies always block secrets, `..` traversal, NUL bytes, and outside absolute paths.
    for ([_]Policy{ repl_policy, coding_policy }) |pol| {
        for ([_][]const u8{ ".env", ".ssh/id_rsa", "server.key" }) |sec| {
            switch (try confinePath(a, io, root, sec, pol)) {
                .refused => |r| try testing.expectEqual(Refusal.secret, r),
                .ok => |p| {
                    a.free(p);
                    return error.TestUnexpectedResult;
                },
            }
        }
        for ([_][]const u8{ "../outside/escape.txt", "sub/../../outside/escape.txt", outside_abs, "/etc/passwd", "readme.md\x00.txt" }) |bad| {
            switch (try confinePath(a, io, root, bad, pol)) {
                .refused => |r| try testing.expectEqual(Refusal.outside, r),
                .ok => |p| {
                    a.free(p);
                    return error.TestUnexpectedResult;
                },
            }
        }
    }
}

test "workspace_fs: symlink escape, dangling symlink, loop, and write-target policy enforcement" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj/sub");
    try tmp.dir.createDirPath(io, "outside");
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/notes.txt", .data = "hi\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/.env", .data = "K=V\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/secret.txt", .data = "out\n" });

    try tmp.dir.symLink(io, "../outside/secret.txt", "proj/esc_file", .{});
    try tmp.dir.symLink(io, "../outside", "proj/esc_dir", .{});
    try tmp.dir.symLink(io, "../outside/new.txt", "proj/dangling_out", .{});
    try tmp.dir.symLink(io, "loop_link", "proj/loop_link", .{});
    try tmp.dir.symLink(io, ".env", "proj/secret_alias", .{});
    try tmp.dir.symLink(io, "notes.txt", "proj/in_link.txt", .{});

    const root = try tmp.dir.realPathFileAlloc(io, "proj", a);
    defer a.free(root);

    // Escaping, dangling, looping, and secret-pointing symlinks are refused for BOTH read and write under BOTH policies.
    for ([_]Policy{ repl_policy, coding_policy }) |pol| {
        for ([_][]const u8{ "esc_file", "esc_dir/secret.txt", "dangling_out", "loop_link", "secret_alias" }) |bad| {
            switch (try confinePath(a, io, root, bad, pol)) {
                .refused => {},
                .ok => |p| {
                    a.free(p);
                    return error.TestUnexpectedResult;
                },
            }
            switch (try confineWriteTarget(a, io, root, bad, pol)) {
                .refused => {},
                .ok => |p| {
                    a.free(p);
                    return error.TestUnexpectedResult;
                },
            }
        }
    }

    // Internal live symlink: allowed for write under repl_policy, refused under coding_policy.
    switch (try confineWriteTarget(a, io, root, "in_link.txt", repl_policy)) {
        .ok => |p| {
            defer a.free(p);
            try testing.expect(std.mem.endsWith(u8, p, "/notes.txt"));
        },
        .refused => return error.TestUnexpectedResult,
    }
    switch (try confineWriteTarget(a, io, root, "in_link.txt", coding_policy)) {
        .refused => |r| try testing.expectEqual(Refusal.symlink_write, r),
        .ok => |p| {
            a.free(p);
            return error.TestUnexpectedResult;
        },
    }

    // New nested subdirectory write: refused under repl_policy (missing_parent), allowed under coding_policy.
    switch (try confineWriteTarget(a, io, root, "brand_new/file.txt", repl_policy)) {
        .refused => |r| try testing.expectEqual(Refusal.missing_parent, r),
        .ok => |p| {
            a.free(p);
            return error.TestUnexpectedResult;
        },
    }
    switch (try confineWriteTarget(a, io, root, "brand_new/file.txt", coding_policy)) {
        .ok => |p| {
            defer a.free(p);
            try testing.expect(std.mem.endsWith(u8, p, "/brand_new/file.txt"));
        },
        .refused => return error.TestUnexpectedResult,
    }

    // OOM safety: zero leaks or double-frees across every allocation point in `confineWriteTarget`.
    var fail_index: usize = 0;
    while (fail_index < 24) : (fail_index += 1) {
        var failing = testing.FailingAllocator.init(a, .{ .fail_index = fail_index });
        const fa = failing.allocator();
        const res = confineWriteTarget(fa, io, root, "newdir/sub/newfile.txt", coding_policy) catch |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            try testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
            continue;
        };
        switch (res) {
            .ok => |p| fa.free(p),
            .refused => return error.TestUnexpectedResult,
        }
        try testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
    }
}

test "workspace_fs: FIFO refusal without blocking and directory error distinction" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "sub");
    try tmp.dir.writeFile(io, .{ .sub_path = "ok.txt", .data = "needle here\n" });

    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const fifo_path = try std.fs.path.join(a, &.{ root, "pipe" });
    defer a.free(fifo_path);
    const fifo_z = try a.dupeSentinel(u8, fifo_path, 0);
    defer a.free(fifo_z);
    try testing.expectEqual(@as(c_int, 0), mkfifo(fifo_z.ptr, 0o600));

    // Direct open and bounded read immediately refuse the FIFO with NotRegularFile.
    try testing.expectError(error.NotRegularFile, openRegularFile(io, fifo_path));
    try testing.expectError(error.NotRegularFile, openRegularFileAt(io, tmp.dir, "pipe"));
    try testing.expectError(error.NotRegularFile, readRegularFileAlloc(a, io, fifo_path, 1024));

    // Directories are distinguished with IsDir.
    const sub_path = try std.fs.path.join(a, &.{ root, "sub" });
    defer a.free(sub_path);
    try testing.expectError(error.IsDir, openRegularFile(io, sub_path));

    // searchDir skips the FIFO without blocking and finds matches in regular files.
    const Literal = struct {
        pat: []const u8,
        pub fn matches(self: @This(), line: []const u8) !bool {
            return std.mem.indexOf(u8, line, self.pat) != null;
        }
    };
    const res = try searchDir(a, io, root, "", .{ .policy = coding_policy }, Literal{ .pat = "needle" });
    defer a.free(res.output);
    try testing.expectEqual(@as(usize, 1), res.matches);
    try testing.expectEqualStrings("ok.txt:1: needle here\n", res.output);
}

test "workspace_fs: atomic writes preserve permissions, create parents when asked, and edit/list helpers work" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);

    // 1. Atomic write with create_parents creates nested path.
    const nested = try std.fs.path.join(a, &.{ root, "a", "b", "script.sh" });
    defer a.free(nested);
    try writeFileAtomic(io, nested, "#!/bin/sh\necho one\n", .{ .create_parents = true, .preserve_permissions = true });
    try tmp.dir.setFilePermissions(io, "a/b/script.sh", .fromMode(0o751), .{});

    // 2. Atomic replace preserves mode 0o751.
    try writeFileAtomic(io, nested, "#!/bin/sh\necho two\n", .{ .create_parents = false, .preserve_permissions = true });
    const st = try tmp.dir.statFile(io, "a/b/script.sh", .{});
    try testing.expectEqual(@as(posix.mode_t, 0o751), st.permissions.toMode() & 0o7777);
    const body = try readRegularFileAlloc(a, io, nested, 1024);
    defer a.free(body);
    try testing.expectEqualStrings("#!/bin/sh\necho two\n", body);

    // 3. applyTextEdit handles not_found, ambiguous, unique, and replace_all.
    try testing.expectEqual(TextEditOutcome.not_found, try applyTextEdit(a, "alpha beta", "gamma", "delta", false));
    try testing.expectEqual(TextEditOutcome{ .ambiguous = 2 }, try applyTextEdit(a, "x y x", "x", "z", false));
    switch (try applyTextEdit(a, "x y x", "x", "z", true)) {
        .ok => |ok| {
            defer a.free(ok.bytes);
            try testing.expectEqual(@as(usize, 2), ok.replaced);
            try testing.expectEqualStrings("z y z", ok.bytes);
        },
        else => return error.TestUnexpectedResult,
    }

    // 4. listDir respects allow_dotfiles while always hiding secrets.
    try tmp.dir.writeFile(io, .{ .sub_path = ".gitignore", .data = "out/\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = ".env", .data = "SECRET=1\n" });
    const hidden_list = try listDir(a, io, root, repl_policy, 100);
    defer hidden_list.deinit(a);
    try testing.expectEqual(@as(usize, 2), hidden_list.hidden_count);
    try testing.expectEqual(@as(usize, 1), hidden_list.entries.len);
    try testing.expectEqualStrings("a/", hidden_list.entries[0]);

    const coding_list = try listDir(a, io, root, coding_policy, 100);
    defer coding_list.deinit(a);
    try testing.expectEqual(@as(usize, 1), coding_list.hidden_count); // .env still hidden!
    try testing.expectEqual(@as(usize, 2), coding_list.entries.len);
    try testing.expectEqualStrings(".gitignore", coding_list.entries[0]);
    try testing.expectEqualStrings("a/", coding_list.entries[1]);
}

test "workspace_fs: adversarial confinement, atomic symlink/non-regular guards, text edges, and OOM unwind" {
    const a = testing.allocator;
    const io = testing.io;

    // 1. withinRoot prefix boundaries and single-byte root guard.
    try testing.expectEqualStrings("", withinRoot("/tmp/root", "/tmp/root").?);
    try testing.expectEqualStrings("a/b", withinRoot("/tmp/root", "/tmp/root/a/b").?);
    try testing.expect(withinRoot("/tmp/root", "/tmp/root2") == null);
    try testing.expect(withinRoot("/tmp/root", "/tmp/root2/a") == null);
    try testing.expectEqualStrings("etc/passwd", withinRoot("/", "/etc/passwd").?);
    try testing.expect(withinRoot("a", "/etc/passwd") == null);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj/sub");
    try tmp.dir.createDirPath(io, "proj/.github");
    try tmp.dir.createDirPath(io, "proj/.ssh");
    try tmp.dir.createDirPath(io, "outside");
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/notes.txt", .data = "orig\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/victim.txt", .data = "untouched\n" });
    try tmp.dir.symLink(io, "../outside/victim.txt", "proj/sym_victim", .{});
    try tmp.dir.symLink(io, "../outside", "proj/mid_esc", .{});
    try tmp.dir.symLink(io, ".ssh", "proj/mid_sec", .{});
    try tmp.dir.symLink(io, ".github", "proj/mid_dot", .{});
    try tmp.dir.symLink(io, "sub", "proj/mid_in", .{});
    try tmp.dir.symLink(io, "notes.txt", "proj/in_link.txt", .{});
    try tmp.dir.symLink(io, ".", "proj/loop_dir", .{});

    const root = try tmp.dir.realPathFileAlloc(io, "proj", a);
    defer a.free(root);

    // 2. Trailing `/.` is refused even for missing parents or existing regular files, and NUL is `.outside`.
    for ([_]Policy{ repl_policy, coding_policy }) |pol| {
        for ([_][]const u8{ "newdir/.", "notes.txt/.", "sub/./." }) |bad| {
            switch (try confineWriteTarget(a, io, root, bad, pol)) {
                .refused => |r| try testing.expectEqual(Refusal.not_a_file, r),
                .ok => |p| {
                    a.free(p);
                    return error.TestUnexpectedResult;
                },
            }
        }
        switch (try confineWriteTarget(a, io, root, "bad\x00name", pol)) {
            .refused => |r| try testing.expectEqual(Refusal.outside, r),
            .ok => |p| {
                a.free(p);
                return error.TestUnexpectedResult;
            },
        }
        // Intermediate escaping and secret symlinks are refused for writes.
        switch (try confineWriteTarget(a, io, root, "mid_esc/new.txt", pol)) {
            .refused => |r| try testing.expectEqual(Refusal.outside, r),
            .ok => |p| {
                a.free(p);
                return error.TestUnexpectedResult;
            },
        }
        switch (try confineWriteTarget(a, io, root, "mid_sec/new.txt", pol)) {
            .refused => |r| try testing.expectEqual(Refusal.secret, r),
            .ok => |p| {
                a.free(p);
                return error.TestUnexpectedResult;
            },
        }
    }
    // Intermediate dotdir symlink respects allow_dotfiles.
    switch (try confineWriteTarget(a, io, root, "mid_dot/ci.yml", repl_policy)) {
        .refused => |r| try testing.expectEqual(Refusal.hidden, r),
        .ok => |p| {
            a.free(p);
            return error.TestUnexpectedResult;
        },
    }
    switch (try confineWriteTarget(a, io, root, "mid_dot/ci.yml", coding_policy)) {
        .ok => |p| {
            defer a.free(p);
            try testing.expect(std.mem.endsWith(u8, p, "/.github/ci.yml"));
        },
        .refused => return error.TestUnexpectedResult,
    }
    // Combined policy (follow_in_root_write_symlink + allow_missing_parents) honors both flags.
    const hybrid: Policy = .{
        .allow_dotfiles = true,
        .allow_empty_path = false,
        .allow_missing_parents = true,
        .follow_in_root_write_symlink = true,
    };
    switch (try confineWriteTarget(a, io, root, "in_link.txt", hybrid)) {
        .ok => |p| {
            defer a.free(p);
            try testing.expect(std.mem.endsWith(u8, p, "/notes.txt"));
        },
        .refused => return error.TestUnexpectedResult,
    }
    switch (try confineWriteTarget(a, io, root, "brand/new/file.txt", hybrid)) {
        .ok => |p| {
            defer a.free(p);
            try testing.expect(std.mem.endsWith(u8, p, "/brand/new/file.txt"));
        },
        .refused => return error.TestUnexpectedResult,
    }

    // 3. writeFileAtomic refuses symlink, directory, FIFO, and `..` without touching targets or leaking temps.
    const fifo_path = try std.fs.path.join(a, &.{ root, "pipe" });
    defer a.free(fifo_path);
    const fifo_z = try a.dupeSentinel(u8, fifo_path, 0);
    defer a.free(fifo_z);
    try testing.expectEqual(@as(c_int, 0), mkfifo(fifo_z.ptr, 0o600));

    const before_list = try listDir(a, io, root, coding_policy, 100);
    defer before_list.deinit(a);

    const sym_victim = try std.fs.path.join(a, &.{ root, "sym_victim" });
    defer a.free(sym_victim);
    const sub_dir = try std.fs.path.join(a, &.{ root, "sub" });
    defer a.free(sub_dir);
    const dotdot_target = try std.fs.path.join(a, &.{ root, ".." });
    defer a.free(dotdot_target);

    try testing.expectError(error.NotRegularFile, writeFileAtomic(io, sym_victim, "pwned", .{}));
    try testing.expectError(error.NotRegularFile, writeFileAtomic(io, sym_victim, "pwned", .{ .preserve_permissions = false }));
    try testing.expectError(error.IsDir, writeFileAtomic(io, sub_dir, "pwned", .{}));
    try testing.expectError(error.NotRegularFile, writeFileAtomic(io, fifo_path, "pwned", .{}));
    try testing.expectError(error.InvalidTarget, writeFileAtomic(io, dotdot_target, "pwned", .{}));

    const victim_abs = try tmp.dir.realPathFileAlloc(io, "outside/victim.txt", a);
    defer a.free(victim_abs);
    const victim_data = try readRegularFileAlloc(a, io, victim_abs, 1024);
    defer a.free(victim_data);
    try testing.expectEqualStrings("untouched\n", victim_data);
    const after_list = try listDir(a, io, root, coding_policy, 100);
    defer after_list.deinit(a);
    try testing.expectEqual(before_list.entries.len, after_list.entries.len);

    // 4. Text/edit/window edge cases: empty needle, start_line=0, max_lines=0/maxInt, UTF-8 truncation.
    const empty_rep = try replaceMatches(a, "abc", "", "X", true);
    defer a.free(empty_rep);
    try testing.expectEqualStrings("abc", empty_rep);
    try testing.expectEqual(TextEditOutcome.not_found, try applyTextEdit(a, "abc", "", "X", true));

    const win_zero = try formatLineWindow(a, "l1\nl2\n", 0, null, 0, 1024);
    defer a.free(win_zero);
    try testing.expect(std.mem.indexOf(u8, win_zero, "showing lines 1-0 of 2") != null);
    const win_max = try formatLineWindow(a, "l1\nl2\n", 0, null, std.math.maxInt(usize), 1024);
    defer a.free(win_max);
    try testing.expectEqualStrings("1: l1\n2: l2\n", win_max);
    try testing.expectEqualStrings("é", truncateUtf8("éé", 3));
    try testing.expectEqualStrings("abc", trimTrailingIncompleteUtf8("abc\xE2\x82"));

    // 5. searchDir skips symlink loops and enforces max_matches=0 cleanly.
    const Literal = struct {
        pat: []const u8,
        pub fn matches(self: @This(), line: []const u8) !bool {
            return std.mem.indexOf(u8, line, self.pat) != null;
        }
    };
    const loop_res = try searchDir(a, io, root, "", .{ .policy = coding_policy }, Literal{ .pat = "orig" });
    defer a.free(loop_res.output);
    try testing.expectEqual(@as(usize, 1), loop_res.matches);
    const zero_cap = try searchDir(a, io, root, "", .{ .policy = coding_policy, .max_matches = 0 }, Literal{ .pat = "orig" });
    defer a.free(zero_cap.output);
    try testing.expectEqual(@as(usize, 0), zero_cap.matches);
    try testing.expect(zero_cap.truncated);

    // 6. OOM unwind safety in listDir, searchDir, and applyTextEdit (zero leaks).
    var fi: usize = 0;
    while (fi < 24) : (fi += 1) {
        var failing = testing.FailingAllocator.init(a, .{ .fail_index = fi });
        const fa = failing.allocator();
        if (listDir(fa, io, root, coding_policy, 100)) |res| {
            res.deinit(fa);
        } else |err| try testing.expectEqual(error.OutOfMemory, err);
        try testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
    }
    fi = 0;
    while (fi < 24) : (fi += 1) {
        var failing = testing.FailingAllocator.init(a, .{ .fail_index = fi });
        const fa = failing.allocator();
        if (searchDir(fa, io, root, "proj", .{ .policy = coding_policy }, Literal{ .pat = "orig" })) |res| {
            fa.free(res.output);
        } else |err| try testing.expectEqual(error.OutOfMemory, err);
        try testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
    }
    fi = 0;
    while (fi < 16) : (fi += 1) {
        var failing = testing.FailingAllocator.init(a, .{ .fail_index = fi });
        const fa = failing.allocator();
        if (applyTextEdit(fa, "a b a c a", "a", "longer_replacement", true)) |out| {
            switch (out) {
                .ok => |ok| fa.free(ok.bytes),
                else => return error.TestUnexpectedResult,
            }
        } else |err| try testing.expectEqual(error.OutOfMemory, err);
        try testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
    }
}
