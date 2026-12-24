//! Categorized per-worker action + thinking observability log for `sushi mcp`
//! (shared by built-in `sushi` native workers and `omp` / `pi` RPC workers).
//!
//! Dual storage (Pure Zig, MLX-free, thread-safe, zero leaks):
//! - Bounded in-memory ring buffer (`MAX_LOG_ENTRIES = 512`) protected by `std.Io.Mutex`,
//!   plus lifetime per-category counters (`counts[6]`) that keep counting across evictions.
//! - Best-effort durable append-only JSONL file on disk (`<log_dir>/<safe_name>-<wid>-<ts_ms>.jsonl`,
//!   where `<log_dir>` is `$SUSHI_WORKER_LOG_DIR` if set, else `$HOME/.sushi/logs/workers`).
//!   Memory ring stores `text` up to 8 KiB (UTF-8 safe); disk JSONL stores full detail up to 64 KiB.
const std = @import("std");
const build_options = @import("build_options");
const posix = std.posix;
const io_util = @import("../io_util.zig");
const json_text = @import("../text/json_text.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const MAX_LOG_ENTRIES: usize = 512;
pub const DEFAULT_QUERY_LIMIT: usize = 200;
pub const MAX_SUMMARY_BYTES: usize = 240;
pub const MAX_MEM_TEXT_BYTES: usize = 8 * 1024;
pub const MAX_DISK_TEXT_BYTES: usize = 64 * 1024;
pub const MAX_LIVE_STREAM_BYTES: usize = 16 * 1024;
pub const MAX_THINKING_PREVIEW_BYTES: usize = 200;
pub const MAX_KIND_BYTES: usize = 64;
pub const MAX_TOOL_BYTES: usize = 128;
pub const MAX_MODEL_BYTES: usize = 128;
pub const KIND_COMPACTION: []const u8 = "compaction";

/// Structured metadata attached to `kind = "compaction"` worker log entries.
pub const CompactionMeta = struct {
    before_tokens: u64,
    after_tokens: u64,
    model_used: []const u8,
    fallback: bool = false,
};

pub const LogCategory = enum(u8) {
    lifecycle = 0,
    thinking = 1,
    assistant = 2,
    tool = 3,
    board = 4,
    usage = 5,

    pub const COUNT: usize = 6;

    pub fn name(self: LogCategory) []const u8 {
        return switch (self) {
            .lifecycle => "lifecycle",
            .thinking => "thinking",
            .assistant => "assistant",
            .tool => "tool",
            .board => "board",
            .usage => "usage",
        };
    }

    pub fn parse(s: []const u8) ?LogCategory {
        if (std.mem.eql(u8, s, "lifecycle")) return .lifecycle;
        if (std.mem.eql(u8, s, "thinking")) return .thinking;
        if (std.mem.eql(u8, s, "assistant")) return .assistant;
        if (std.mem.eql(u8, s, "tool")) return .tool;
        if (std.mem.eql(u8, s, "board")) return .board;
        if (std.mem.eql(u8, s, "usage")) return .usage;
        return null;
    }
};

/// Parses an optional category query/tool parameter (`null`, `""`, or `"all"` -> `null`).
pub fn parseCategoryFilter(raw_opt: ?[]const u8) error{InvalidCategory}!?LogCategory {
    const raw = raw_opt orelse return null;
    if (raw.len == 0 or std.mem.eql(u8, raw, "all")) return null;
    return LogCategory.parse(raw) orelse error.InvalidCategory;
}

/// Truncates `s` to at most `max_bytes` without splitting a multi-byte UTF-8 codepoint.
pub fn truncateUtf8(s: []const u8, max_bytes: usize) []const u8 {
    if (s.len <= max_bytes) return trimTrailingIncompleteUtf8(s);
    var end = max_bytes;
    while (end > 0 and (s[end] & 0xC0) == 0x80) : (end -= 1) {}
    return trimTrailingIncompleteUtf8(s[0..end]);
}

/// Returns at most the last `max_bytes` of `s`, advancing past any leading UTF-8 continuation bytes
/// so the returned slice always begins and ends on valid codepoint boundaries.
pub fn tailUtf8(s: []const u8, max_bytes: usize) []const u8 {
    const raw = if (s.len > max_bytes) s[s.len - max_bytes ..] else s;
    var start: usize = 0;
    while (start < raw.len and (raw[start] & 0xC0) == 0x80) : (start += 1) {}
    return trimTrailingIncompleteUtf8(raw[start..]);
}

fn trimTrailingIncompleteUtf8(s: []const u8) []const u8 {
    if (s.len == 0) return s;
    var i = s.len;
    var cont: usize = 0;
    while (i > 0 and cont < 3 and (s[i - 1] & 0xC0) == 0x80) : (cont += 1) {
        i -= 1;
    }
    if (i == 0) return s[0..0];
    const lead_idx = i - 1;
    const lead = s[lead_idx];
    const expected: usize = if (lead < 0x80)
        1
    else if ((lead & 0xE0) == 0xC0)
        2
    else if ((lead & 0xF0) == 0xE0)
        3
    else if ((lead & 0xF8) == 0xF0)
        4
    else
        return s[0..lead_idx];
    return if (s.len - lead_idx < expected) s[0..lead_idx] else s;
}

/// Produces a single-line whitespace-collapsed UTF-8-safe summary preview (`<= max_bytes`).
pub fn makeCompactSummary(allocator: std.mem.Allocator, raw: []const u8, max_bytes: usize) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    // Scan at most `max_bytes * 4` input bytes so huge payloads stay O(max_bytes).
    const scan_cap = @min(raw.len, max_bytes * 4 + 64);
    const slice = raw[0..scan_cap];
    var in_ws = true;
    for (slice) |b| {
        if (b == ' ' or b == '\t' or b == '\r' or b == '\n') {
            if (!in_ws and out.items.len < max_bytes) {
                try out.append(allocator, ' ');
                in_ws = true;
            }
        } else {
            if (out.items.len >= max_bytes) break;
            try out.append(allocator, b);
            in_ws = false;
        }
    }
    while (out.items.len > 0 and out.items[out.items.len - 1] == ' ') {
        _ = out.pop();
    }
    const clean = truncateUtf8(out.items, max_bytes);
    out.shrinkRetainingCapacity(clean.len);
    return out.toOwnedSlice(allocator);
}

/// Returns the first non-empty trimmed line of `raw`, truncated UTF-8 safely to `<= max_bytes`.
pub fn firstLinePreview(raw: []const u8, max_bytes: usize) []const u8 {
    var it = std.mem.splitScalar(u8, raw, '\n');
    while (it.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len > 0) return truncateUtf8(trimmed, max_bytes);
    }
    return "";
}

/// Builds a compact sanitized summary preview of tool arguments JSON (`<= MAX_SUMMARY_BYTES`).
pub fn formatToolArgsSummary(allocator: std.mem.Allocator, tool_name: []const u8, args_json: []const u8) ![]u8 {
    const trimmed = std.mem.trim(u8, args_json, " \t\r\n");
    if (trimmed.len == 0) return allocator.dupe(u8, "");

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{}) catch {
        return makeCompactSummary(allocator, trimmed, MAX_SUMMARY_BYTES);
    };
    defer parsed.deinit();

    if (parsed.value == .object) {
        const obj = parsed.value.object;
        if (std.mem.eql(u8, tool_name, "bash")) {
            if (obj.get("command")) |cv| if (cv == .string) {
                return makeCompactSummary(allocator, cv.string, MAX_SUMMARY_BYTES);
            };
        } else if (std.mem.eql(u8, tool_name, "read_file") or std.mem.eql(u8, tool_name, "read")) {
            if (obj.get("path")) |pv| if (pv == .string) {
                const start_opt: ?i64 = if (obj.get("start_line")) |v| (if (v == .integer) v.integer else null) else null;
                const end_opt: ?i64 = if (obj.get("end_line")) |v| (if (v == .integer) v.integer else null) else null;
                if (start_opt != null or end_opt != null) {
                    const tmp = try std.fmt.allocPrint(allocator, "{s}:{d}-{d}", .{
                        pv.string,
                        start_opt orelse 1,
                        end_opt orelse 0,
                    });
                    defer allocator.free(tmp);
                    return makeCompactSummary(allocator, tmp, MAX_SUMMARY_BYTES);
                }
                return makeCompactSummary(allocator, pv.string, MAX_SUMMARY_BYTES);
            };
        } else if (std.mem.eql(u8, tool_name, "edit_file") or std.mem.eql(u8, tool_name, "edit")) {
            if (obj.get("path")) |pv| if (pv == .string) {
                return makeCompactSummary(allocator, pv.string, MAX_SUMMARY_BYTES);
            };
        } else if (std.mem.eql(u8, tool_name, "board_post")) {
            if (obj.get("text")) |tv| if (tv == .string) {
                return makeCompactSummary(allocator, tv.string, MAX_SUMMARY_BYTES);
            };
        } else if (std.mem.eql(u8, tool_name, "board_read")) {
            const since_v: i64 = if (obj.get("since")) |v| (if (v == .integer) v.integer else 0) else 0;
            const limit_v: i64 = if (obj.get("limit")) |v| (if (v == .integer) v.integer else 20) else 20;
            return std.fmt.allocPrint(allocator, "since={d} limit={d}", .{ since_v, limit_v });
        } else {
            // Generic `omp`/`pi` tool preview: prefer `command`, `path`, `file_path`, `pattern`, `query`.
            for ([_][]const u8{ "command", "path", "file_path", "pattern", "query", "text" }) |k| {
                if (obj.get(k)) |v| if (v == .string and v.string.len > 0) {
                    return makeCompactSummary(allocator, v.string, MAX_SUMMARY_BYTES);
                };
            }
        }
    }
    return makeCompactSummary(allocator, trimmed, MAX_SUMMARY_BYTES);
}

pub const AppendInput = struct {
    turn: u64 = 0,
    category: LogCategory,
    kind: []const u8,
    tool: ?[]const u8 = null,
    is_error: ?bool = null,
    duration_ms: ?i64 = null,
    summary: ?[]const u8 = null,
    text: ?[]const u8 = null,
    compaction: ?CompactionMeta = null,
};

pub const LiveSnapshot = struct {
    state: []const u8,
    turns: u64 = 0,
    tool_calls: u64 = 0,
    prompt_tokens: u64 = 0,
    completion_tokens: u64 = 0,
    cached_tokens: u64 = 0,
    thinking_text: []const u8 = "",
    thinking_chars: usize = 0,
    assistant_text: []const u8 = "",
    streaming_chars: usize = 0,
    active_tool: ?[]const u8 = null,
    active_tool_args: ?[]const u8 = null,
};

const OwnedCompactionMeta = struct {
    before_tokens: u64,
    after_tokens: u64,
    model_used: []u8,
    fallback: bool,

    fn asMeta(self: OwnedCompactionMeta) CompactionMeta {
        return .{
            .before_tokens = self.before_tokens,
            .after_tokens = self.after_tokens,
            .model_used = self.model_used,
            .fallback = self.fallback,
        };
    }

    fn deinit(self: OwnedCompactionMeta, allocator: std.mem.Allocator) void {
        allocator.free(self.model_used);
    }
};

const LogEntry = struct {
    seq: u64,
    ts_ms: i64,
    turn: u64,
    category: LogCategory,
    kind: []u8,
    tool: ?[]u8 = null,
    is_error: ?bool = null,
    duration_ms: ?i64 = null,
    summary: ?[]u8 = null,
    text: ?[]u8 = null,
    compaction: ?OwnedCompactionMeta = null,

    fn deinit(self: LogEntry, allocator: std.mem.Allocator) void {
        allocator.free(self.kind);
        if (self.tool) |t| allocator.free(t);
        if (self.summary) |s| allocator.free(s);
        if (self.text) |t| allocator.free(t);
        if (self.compaction) |c| c.deinit(allocator);
    }
};

fn writeEntryJson(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    seq: u64,
    ts_ms: i64,
    turn: u64,
    category: LogCategory,
    kind: []const u8,
    tool: ?[]const u8,
    is_error: ?bool,
    duration_ms: ?i64,
    summary: ?[]const u8,
    text: ?[]const u8,
    compaction: ?CompactionMeta,
) !void {
    try out.print(
        allocator,
        "{{\"seq\":{d},\"ts_ms\":{d},\"turn\":{d},\"category\":{f},\"kind\":{f}",
        .{
            seq,
            ts_ms,
            turn,
            json_text.Str{ .s = category.name() },
            json_text.Str{ .s = kind },
        },
    );
    if (tool) |t| if (t.len > 0) {
        try out.print(allocator, ",\"tool\":{f}", .{json_text.Str{ .s = t }});
    };
    if (is_error) |ie| {
        try out.print(allocator, ",\"is_error\":{s}", .{if (ie) "true" else "false"});
    }
    if (duration_ms) |d| {
        try out.print(allocator, ",\"duration_ms\":{d}", .{d});
    }
    if (compaction) |cm| {
        try out.print(
            allocator,
            ",\"before_tokens\":{d},\"after_tokens\":{d},\"model_used\":{f},\"elapsed_ms\":{d},\"fallback\":{s}",
            .{
                cm.before_tokens,
                cm.after_tokens,
                json_text.Str{ .s = cm.model_used },
                duration_ms orelse 0,
                if (cm.fallback) "true" else "false",
            },
        );
    }
    if (summary) |s| if (s.len > 0) {
        try out.print(allocator, ",\"summary\":{f}", .{json_text.Str{ .s = s }});
    };
    if (text) |t| if (t.len > 0) {
        try out.print(allocator, ",\"text\":{f}", .{json_text.Str{ .s = t }});
    };
    try out.append(allocator, '}');
}

fn sanitizeFilenameComponent(buf: []u8, raw: []const u8) []const u8 {
    var len: usize = 0;
    for (raw) |c| {
        if (len >= buf.len) break;
        if (std.ascii.isAlphanumeric(c) or c == '-' or c == '_') {
            buf[len] = c;
        } else {
            buf[len] = '_';
        }
        len += 1;
    }
    if (len == 0) {
        const fb = "worker";
        const take = @min(buf.len, fb.len);
        @memcpy(buf[0..take], fb[0..take]);
        return buf[0..take];
    }
    return buf[0..len];
}

fn ensureDirRecursive(io: std.Io, dir_path: []const u8) bool {
    if (dir_path.len == 0) return false;
    if (dir_path[0] == '/') {
        var i: usize = 1;
        while (i <= dir_path.len) : (i += 1) {
            if (i == dir_path.len or dir_path[i] == '/') {
                const sub = dir_path[0..i];
                if (sub.len > 1) {
                    std.Io.Dir.createDirAbsolute(io, sub, .default_dir) catch {};
                }
            }
        }
        var d = std.Io.Dir.openDirAbsolute(io, dir_path, .{}) catch return false;
        d.close(io);
        return true;
    }
    io_util.makeDirPath(io, dir_path) catch return false;
    return true;
}

/// Resolves the target log directory: explicit override / `$SUSHI_WORKER_LOG_DIR` takes precedence,
/// else `<home>/.sushi/logs/workers` (skipped in unit tests unless an explicit dir is supplied).
pub fn resolveLogDir(
    allocator: std.mem.Allocator,
    override_dir: ?[]const u8,
    env_dir: ?[]const u8,
    home_dir: ?[]const u8,
    allow_home_fallback: bool,
) !?[]u8 {
    if (override_dir) |d| {
        const trimmed = std.mem.trim(u8, d, " \t\r\n");
        if (trimmed.len > 0) return try allocator.dupe(u8, trimmed);
    }
    if (env_dir) |d| {
        const trimmed = std.mem.trim(u8, d, " \t\r\n");
        if (trimmed.len > 0) return try allocator.dupe(u8, trimmed);
    }
    if (allow_home_fallback) {
        if (home_dir) |h| {
            const trimmed = std.mem.trim(u8, h, " \t\r\n");
            if (trimmed.len > 0) {
                return try std.fs.path.join(allocator, &.{ trimmed, ".sushi", "logs", "workers" });
            }
        }
    }
    return null;
}

fn writeAllFdBestEffort(fd: posix.fd_t, data: []const u8) void {
    var off: usize = 0;
    while (off < data.len) {
        const n = std.c.write(fd, data[off..].ptr, data.len - off);
        if (n < 0) {
            if (posix.errno(n) == .INTR) continue;
            return;
        }
        if (n == 0) return;
        off += @intCast(n);
    }
}

var file_collision_seq: std.atomic.Value(u64) = .init(0);

/// Thread-safe per-worker categorized log with O(1) bounded in-memory ring + best-effort JSONL persistence.
/// Lock order: `WorkerLog.mu` is always a strict leaf lock (never acquires any other mutex while held).
pub const WorkerLog = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    next_seq: u64 = 0,
    counts: [LogCategory.COUNT]u64 = @splat(0),
    compaction_count: u64 = 0,
    entries: std.ArrayList(LogEntry) = .empty,
    ring_start: usize = 0,
    file: ?std.Io.File = null,
    log_path: ?[]u8 = null,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, worker_id: []const u8, worker_name: []const u8) WorkerLog {
        return initInDir(allocator, io, worker_id, worker_name, null);
    }

    pub fn initInDir(
        allocator: std.mem.Allocator,
        io: std.Io,
        worker_id: []const u8,
        worker_name: []const u8,
        dir_override: ?[]const u8,
    ) WorkerLog {
        var self: WorkerLog = .{
            .allocator = allocator,
            .io = io,
        };
        const env_dir: ?[]const u8 = if (std.c.getenv("SUSHI_WORKER_LOG_DIR")) |p| std.mem.span(p) else null;
        const home_dir: ?[]const u8 = if (std.c.getenv("HOME")) |p| std.mem.span(p) else null;
        // Avoid polluting `~/.sushi/logs/workers` during unit tests unless `$SUSHI_WORKER_LOG_DIR` or `dir_override` is set.
        const log_dir_opt = resolveLogDir(allocator, dir_override, env_dir, home_dir, !build_options.test_seams) catch null;
        defer if (log_dir_opt) |d| allocator.free(d);

        if (log_dir_opt) |log_dir| {
            self.openDiskFileBestEffort(log_dir, worker_id, worker_name);
        }
        return self;
    }

    fn openDiskFileBestEffort(self: *WorkerLog, log_dir: []const u8, worker_id: []const u8, worker_name: []const u8) void {
        if (!ensureDirRecursive(self.io, log_dir)) return;

        var name_buf: [48]u8 = undefined;
        var wid_buf: [48]u8 = undefined;
        const safe_name = sanitizeFilenameComponent(&name_buf, worker_name);
        const safe_wid = sanitizeFilenameComponent(&wid_buf, worker_id);
        const ts_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();

        var attempt: usize = 0;
        while (attempt < 4) : (attempt += 1) {
            const fname = if (attempt == 0)
                std.fmt.allocPrint(self.allocator, "{s}-{s}-{d}.jsonl", .{ safe_name, safe_wid, ts_ms }) catch return
            else blk: {
                const uniq = file_collision_seq.fetchAdd(1, .monotonic) + 1;
                break :blk std.fmt.allocPrint(self.allocator, "{s}-{s}-{d}-{d}.jsonl", .{ safe_name, safe_wid, ts_ms, uniq }) catch return;
            };
            defer self.allocator.free(fname);

            const full_path = std.fs.path.join(self.allocator, &.{ log_dir, fname }) catch return;

            const open_res = if (std.fs.path.isAbsolute(full_path))
                std.Io.Dir.createFileAbsolute(self.io, full_path, .{ .exclusive = true, .truncate = true })
            else
                std.Io.Dir.cwd().createFile(self.io, full_path, .{ .exclusive = true, .truncate = true });

            if (open_res) |f| {
                _ = std.c.fcntl(f.handle, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
                self.file = f;
                self.log_path = full_path;
                return;
            } else |err| {
                self.allocator.free(full_path);
                if (err == error.PathAlreadyExists) continue;
                return;
            }
        }
    }

    pub fn deinit(self: *WorkerLog) void {
        const a = self.allocator;
        if (self.file) |f| {
            f.close(self.io);
            self.file = null;
        }
        if (self.log_path) |p| {
            a.free(p);
            self.log_path = null;
        }
        for (self.entries.items) |e| e.deinit(a);
        self.entries.deinit(a);
    }

    /// Immutable after `init`; safe to read without locking.
    pub fn logPath(self: *const WorkerLog) ?[]const u8 {
        return self.log_path;
    }

    pub fn append(self: *WorkerLog, input: AppendInput) void {
        const a = self.allocator;
        const ts_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();

        const kind_slice = truncateUtf8(input.kind, MAX_KIND_BYTES);
        const tool_slice: ?[]const u8 = if (input.tool) |t| (if (t.len > 0) truncateUtf8(t, MAX_TOOL_BYTES) else null) else null;
        const summary_slice: ?[]const u8 = if (input.summary) |s| (if (s.len > 0) truncateUtf8(s, MAX_SUMMARY_BYTES) else null) else null;
        const mem_text_slice: ?[]const u8 = if (input.text) |t| (if (t.len > 0) truncateUtf8(t, MAX_MEM_TEXT_BYTES) else null) else null;
        const disk_text_slice: ?[]const u8 = if (input.text) |t| (if (t.len > 0) truncateUtf8(t, MAX_DISK_TEXT_BYTES) else null) else null;
        const compact_slice: ?CompactionMeta = if (input.compaction) |cm| .{
            .before_tokens = cm.before_tokens,
            .after_tokens = cm.after_tokens,
            .model_used = truncateUtf8(cm.model_used, MAX_MODEL_BYTES),
            .fallback = cm.fallback,
        } else null;

        // Allocate owned ring copies outside the lock so lock hold time stays tiny.
        // Because `append` returns `void`, use an explicit `committed` guard instead of `errdefer`.
        const kind_owned = a.dupe(u8, kind_slice) catch return;
        var tool_owned: ?[]u8 = null;
        var summary_owned: ?[]u8 = null;
        var text_owned: ?[]u8 = null;
        var compact_owned: ?OwnedCompactionMeta = null;
        var committed = false;
        defer if (!committed) {
            a.free(kind_owned);
            if (tool_owned) |t| a.free(t);
            if (summary_owned) |s| a.free(s);
            if (text_owned) |t| a.free(t);
            if (compact_owned) |c| c.deinit(a);
        };
        if (tool_slice) |t| tool_owned = a.dupe(u8, t) catch return;
        if (summary_slice) |s| summary_owned = a.dupe(u8, s) catch return;
        if (mem_text_slice) |t| text_owned = a.dupe(u8, t) catch return;
        if (compact_slice) |cm| {
            const m_owned = a.dupe(u8, cm.model_used) catch return;
            compact_owned = .{
                .before_tokens = cm.before_tokens,
                .after_tokens = cm.after_tokens,
                .model_used = m_owned,
                .fallback = cm.fallback,
            };
        }

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        if (self.entries.items.len < MAX_LOG_ENTRIES) {
            self.entries.ensureUnusedCapacity(a, 1) catch return;
        }

        self.next_seq += 1;
        const seq = self.next_seq;
        self.counts[@backingInt(input.category)] += 1;
        if (std.mem.eql(u8, kind_slice, KIND_COMPACTION)) {
            self.compaction_count += 1;
        }

        const entry: LogEntry = .{
            .seq = seq,
            .ts_ms = ts_ms,
            .turn = input.turn,
            .category = input.category,
            .kind = kind_owned,
            .tool = tool_owned,
            .is_error = input.is_error,
            .duration_ms = input.duration_ms,
            .summary = summary_owned,
            .text = text_owned,
            .compaction = compact_owned,
        };

        if (self.entries.items.len < MAX_LOG_ENTRIES) {
            self.entries.appendAssumeCapacity(entry);
        } else {
            self.entries.items[self.ring_start].deinit(a);
            self.entries.items[self.ring_start] = entry;
            self.ring_start = (self.ring_start + 1) % MAX_LOG_ENTRIES;
        }
        committed = true;

        // Write full-detail JSONL line (up to 64 KiB text) to disk under `self.mu` so lines stay seq-ordered.
        if (self.file) |f| {
            var line_buf: std.ArrayList(u8) = .empty;
            defer line_buf.deinit(a);
            if (writeEntryJson(
                a,
                &line_buf,
                seq,
                ts_ms,
                input.turn,
                input.category,
                kind_slice,
                tool_slice,
                input.is_error,
                input.duration_ms,
                summary_slice,
                disk_text_slice,
                compact_slice,
            )) {
                if (line_buf.append(a, '\n')) {
                    writeAllFdBestEffort(f.handle, line_buf.items);
                } else |_| {}
            } else |_| {}
        }
    }

    /// Emits a structured `compaction` log event recording token reduction, target model,
    /// elapsed duration, and whether deterministic fallback truncation was used.
    pub fn appendCompaction(
        self: *WorkerLog,
        turn: u64,
        meta: CompactionMeta,
        elapsed_ms: i64,
        detail_text: ?[]const u8,
    ) void {
        var sum_buf: [MAX_SUMMARY_BYTES]u8 = undefined;
        const dur = @max(@as(i64, 0), elapsed_ms);
        const model_label = if (meta.model_used.len > 0) truncateUtf8(meta.model_used, 64) else "fallback";
        const sum = if (meta.fallback)
            std.fmt.bufPrint(&sum_buf, "compacted {d} -> {d} tokens (fallback, model={s}, {d}ms)", .{
                meta.before_tokens,
                meta.after_tokens,
                model_label,
                dur,
            }) catch "compacted (fallback)"
        else
            std.fmt.bufPrint(&sum_buf, "compacted {d} -> {d} tokens via {s} ({d}ms)", .{
                meta.before_tokens,
                meta.after_tokens,
                model_label,
                dur,
            }) catch "compacted";
        self.append(.{
            .turn = turn,
            .category = .lifecycle,
            .kind = KIND_COMPACTION,
            .duration_ms = dur,
            .summary = sum,
            .text = detail_text,
            .compaction = meta,
        });
    }

    pub fn queryJsonWithLive(
        self: *WorkerLog,
        allocator: std.mem.Allocator,
        worker_id: []const u8,
        worker_name: []const u8,
        category_filter: ?LogCategory,
        since_seq: u64,
        limit_raw: usize,
        live_opt: ?LiveSnapshot,
    ) ![]u8 {
        const limit = @max(@as(usize, 1), @min(limit_raw, MAX_LOG_ENTRIES));
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        try out.print(allocator, "{{\"worker_id\":{f},\"name\":{f}", .{
            json_text.Str{ .s = worker_id },
            json_text.Str{ .s = worker_name },
        });
        if (live_opt) |lv| {
            try out.print(allocator, ",\"state\":{f},\"turns\":{d},\"tool_calls\":{d}", .{
                json_text.Str{ .s = lv.state },
                lv.turns,
                lv.tool_calls,
            });
            if (lv.prompt_tokens > 0 or lv.completion_tokens > 0) {
                try out.print(allocator, ",\"prompt_tokens\":{d},\"completion_tokens\":{d},\"cached_tokens\":{d}", .{
                    lv.prompt_tokens,
                    lv.completion_tokens,
                    lv.cached_tokens,
                });
            }
        }
        if (self.log_path) |p| {
            // Expose only the basename: never leak the absolute `$HOME/.sushi/logs/...` path to clients.
            try out.print(allocator, ",\"log_path\":{f}", .{json_text.Str{ .s = std.fs.path.basename(p) }});
        }
        try out.print(
            allocator,
            ",\"head\":{d},\"counts\":{{\"lifecycle\":{d},\"thinking\":{d},\"assistant\":{d},\"tool\":{d},\"board\":{d},\"usage\":{d},\"compaction\":{d}}}",
            .{
                self.next_seq,
                self.counts[@backingInt(LogCategory.lifecycle)],
                self.counts[@backingInt(LogCategory.thinking)],
                self.counts[@backingInt(LogCategory.assistant)],
                self.counts[@backingInt(LogCategory.tool)],
                self.counts[@backingInt(LogCategory.board)],
                self.counts[@backingInt(LogCategory.usage)],
                self.compaction_count,
            },
        );
        if (live_opt) |lv| {
            const live_think = tailUtf8(lv.thinking_text, MAX_LIVE_STREAM_BYTES);
            const live_asst = tailUtf8(lv.assistant_text, MAX_LIVE_STREAM_BYTES);
            try out.print(
                allocator,
                ",\"live\":{{\"turn\":{d},\"thinking_text\":{f},\"thinking_chars\":{d},\"assistant_text\":{f},\"streaming_chars\":{d}",
                .{
                    lv.turns,
                    json_text.Str{ .s = live_think },
                    lv.thinking_chars,
                    json_text.Str{ .s = live_asst },
                    lv.streaming_chars,
                },
            );
            if (lv.active_tool) |at| if (at.len > 0) {
                try out.print(allocator, ",\"active_tool\":{f}", .{json_text.Str{ .s = at }});
                if (lv.active_tool_args) |ata| if (ata.len > 0) {
                    try out.print(allocator, ",\"active_tool_args\":{f}", .{json_text.Str{ .s = truncateUtf8(ata, MAX_SUMMARY_BYTES) }});
                };
            };
            try out.append(allocator, '}');
        }
        try out.appendSlice(allocator, ",\"entries\":[");

        const total = self.entries.items.len;
        var emitted: usize = 0;
        var i: usize = 0;
        while (i < total and emitted < limit) : (i += 1) {
            const idx = (self.ring_start + i) % total;
            const e = self.entries.items[idx];
            if (e.seq <= since_seq) continue;
            if (category_filter) |cf| if (e.category != cf) continue;
            if (emitted > 0) try out.append(allocator, ',');
            try writeEntryJson(
                allocator,
                &out,
                e.seq,
                e.ts_ms,
                e.turn,
                e.category,
                e.kind,
                e.tool,
                e.is_error,
                e.duration_ms,
                e.summary,
                e.text,
                if (e.compaction) |c| c.asMeta() else null,
            );
            emitted += 1;
        }
        try out.appendSlice(allocator, "]}");
        return out.toOwnedSlice(allocator);
    }
};

// ── Test Helper: Scoped `$SUSHI_WORKER_LOG_DIR` Override ────────────────

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

pub const EnvLogDirGuard = struct {
    allocator: std.mem.Allocator,
    prev: ?[]u8,

    pub fn set(allocator: std.mem.Allocator, dir: []const u8) !EnvLogDirGuard {
        const prev: ?[]u8 = if (std.c.getenv("SUSHI_WORKER_LOG_DIR")) |p| try allocator.dupe(u8, std.mem.span(p)) else null;
        errdefer if (prev) |o| allocator.free(o);
        const dir_z = try allocator.dupeSentinel(u8, dir, 0);
        defer allocator.free(dir_z);
        if (setenv("SUSHI_WORKER_LOG_DIR", dir_z.ptr, 1) != 0) return error.SetEnvFailed;
        return .{ .allocator = allocator, .prev = prev };
    }

    pub fn restore(self: *EnvLogDirGuard) void {
        if (self.prev) |old| {
            if (self.allocator.dupeSentinel(u8, old, 0)) |old_z| {
                _ = setenv("SUSHI_WORKER_LOG_DIR", old_z.ptr, 1);
                self.allocator.free(old_z);
            } else |_| {}
            self.allocator.free(old);
            self.prev = null;
        } else {
            _ = unsetenv("SUSHI_WORKER_LOG_DIR");
        }
    }
};

// ── Host Unit Tests ─────────────────────────────────────────────────────

test "worker_log: category parsing, UTF-8 safe truncation/tail, and log dir resolution" {
    const a = std.testing.allocator;

    try std.testing.expectEqual(@as(?LogCategory, null), try parseCategoryFilter(null));
    try std.testing.expectEqual(@as(?LogCategory, null), try parseCategoryFilter(""));
    try std.testing.expectEqual(@as(?LogCategory, null), try parseCategoryFilter("all"));
    try std.testing.expectEqual(@as(?LogCategory, .thinking), try parseCategoryFilter("thinking"));
    try std.testing.expectEqual(@as(?LogCategory, .tool), try parseCategoryFilter("tool"));
    try std.testing.expectEqual(@as(?LogCategory, .board), try parseCategoryFilter("board"));
    try std.testing.expectEqual(@as(?LogCategory, .lifecycle), try parseCategoryFilter("lifecycle"));
    try std.testing.expectEqual(@as(?LogCategory, .assistant), try parseCategoryFilter("assistant"));
    try std.testing.expectEqual(@as(?LogCategory, .usage), try parseCategoryFilter("usage"));
    try expectError(error.InvalidCategory, parseCategoryFilter("bogus"));

    // Multi-byte UTF-8: 4-byte emoji (🚀 = F0 9F 9A 80) straddling boundary.
    const utf8_sample = "ab\xF0\x9F\x9A\x80cd";
    const t4 = truncateUtf8(utf8_sample, 4);
    try std.testing.expectEqualStrings("ab", t4);
    try std.testing.expect(std.unicode.utf8ValidateSlice(t4));

    const tail4 = tailUtf8(utf8_sample, 4);
    try std.testing.expectEqualStrings("cd", tail4);
    try std.testing.expect(std.unicode.utf8ValidateSlice(tail4));

    const summary = try makeCompactSummary(a, "  hello \n\t  world\r\nfoo  ", 12);
    defer a.free(summary);
    try std.testing.expectEqualStrings("hello world", summary);

    const d_env = (try resolveLogDir(a, null, "/tmp/custom-logs", "/Users/alice", true)).?;
    defer a.free(d_env);
    try std.testing.expectEqualStrings("/tmp/custom-logs", d_env);

    const d_home = (try resolveLogDir(a, null, null, "/Users/alice", true)).?;
    defer a.free(d_home);
    try std.testing.expectEqualStrings("/Users/alice/.sushi/logs/workers", d_home);

    const d_none = try resolveLogDir(a, null, null, "/Users/alice", false);
    try std.testing.expect(d_none == null);
}

test "worker_log: ring eviction, category filtering, lifetime counts, and JSONL disk persistence via SUSHI_WORKER_LOG_DIR" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const log_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(log_dir);

    // Exercise `$SUSHI_WORKER_LOG_DIR` discovery (save & restore previous env value).
    var env_guard = try EnvLogDirGuard.set(a, log_dir);
    defer env_guard.restore();

    var wl = WorkerLog.init(a, io, "w7", "rev-sushi-641");
    defer wl.deinit();

    const path = wl.logPath() orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.startsWith(u8, path, log_dir));
    try std.testing.expect(std.mem.indexOf(u8, path, "rev-sushi-641-w7-") != null);
    try std.testing.expect(std.mem.endsWith(u8, path, ".jsonl"));

    // Emit 12 KiB thinking entry -> ring must cap text at 8 KiB while disk JSONL stores full 12 KiB!
    const big_think = try a.alloc(u8, 12 * 1024);
    defer a.free(big_think);
    @memset(big_think, 'T');

    wl.append(.{
        .turn = 1,
        .category = .thinking,
        .kind = "thinking",
        .summary = "deep thought",
        .text = big_think,
    });

    // Overflow the 512-entry ring with 520 tool entries to verify eviction + lifetime counts!
    for (0..520) |i| {
        var sbuf: [64]u8 = undefined;
        const sum = std.fmt.bufPrint(&sbuf, "cmd-{d}", .{i}) catch unreachable;
        wl.append(.{
            .turn = 2,
            .category = .tool,
            .kind = "tool_end",
            .tool = "bash",
            .is_error = (i == 519),
            .duration_ms = @intCast(i),
            .summary = sum,
            .text = sum,
        });
    }
    wl.append(.{
        .turn = 2,
        .category = .usage,
        .kind = "usage",
        .duration_ms = 42,
        .summary = "ptok=100 ctok=20 cached=80 (80.0%) finish=stop",
    });

    // Query all: head == 522, counts preserve lifetime totals (thinking=1 even though evicted from ring!).
    const all_json = try wl.queryJsonWithLive(a, "w7", "rev-sushi-641", null, 0, 512, .{
        .state = "running",
        .turns = 2,
        .tool_calls = 520,
        .prompt_tokens = 100,
        .completion_tokens = 20,
        .cached_tokens = 80,
        .thinking_text = "live-thought",
        .thinking_chars = 12,
        .assistant_text = "live-asst",
        .streaming_chars = 9,
        .active_tool = "bash",
        .active_tool_args = "git status",
    });
    defer a.free(all_json);

    var parsed = try std.json.parseFromSlice(std.json.Value, a, all_json, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expectEqualStrings("w7", obj.get("worker_id").?.string);
    try std.testing.expectEqualStrings("rev-sushi-641", obj.get("name").?.string);
    try std.testing.expectEqualStrings("running", obj.get("state").?.string);
    try std.testing.expectEqual(@as(i64, 522), obj.get("head").?.integer);
    try std.testing.expectEqualStrings(std.fs.path.basename(path), obj.get("log_path").?.string);

    const counts = obj.get("counts").?.object;
    try std.testing.expectEqual(@as(i64, 1), counts.get("thinking").?.integer);
    try std.testing.expectEqual(@as(i64, 520), counts.get("tool").?.integer);
    try std.testing.expectEqual(@as(i64, 1), counts.get("usage").?.integer);
    try std.testing.expectEqual(@as(i64, 0), counts.get("compaction").?.integer);

    const live = obj.get("live").?.object;
    try std.testing.expectEqualStrings("live-thought", live.get("thinking_text").?.string);
    try std.testing.expectEqualStrings("live-asst", live.get("assistant_text").?.string);
    try std.testing.expectEqualStrings("bash", live.get("active_tool").?.string);
    try std.testing.expectEqualStrings("git status", live.get("active_tool_args").?.string);

    const entries = obj.get("entries").?.array.items;
    try std.testing.expectEqual(@as(usize, MAX_LOG_ENTRIES), entries.len);
    // Oldest retained entry should be seq = 522 - 512 + 1 = 11.
    try std.testing.expectEqual(@as(i64, 11), entries[0].object.get("seq").?.integer);
    try std.testing.expectEqual(@as(i64, 522), entries[entries.len - 1].object.get("seq").?.integer);

    // Filter by category=usage and since=520.
    const usage_json = try wl.queryJsonWithLive(a, "w7", "rev-sushi-641", .usage, 520, 10, null);
    defer a.free(usage_json);
    var parsed_u = try std.json.parseFromSlice(std.json.Value, a, usage_json, .{});
    defer parsed_u.deinit();
    const u_entries = parsed_u.value.object.get("entries").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), u_entries.len);
    try std.testing.expectEqualStrings("usage", u_entries[0].object.get("category").?.string);

    // Disk JSONL must contain all 522 lines AND line 1 must preserve the full 12 KiB thinking text!
    const disk_bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(2 * 1024 * 1024));
    defer a.free(disk_bytes);
    var line_it = std.mem.splitScalar(u8, std.mem.trimEnd(u8, disk_bytes, "\n"), '\n');
    const first_line = line_it.next() orelse return error.TestUnexpectedResult;
    var p_line1 = try std.json.parseFromSlice(std.json.Value, a, first_line, .{});
    defer p_line1.deinit();
    try std.testing.expectEqual(@as(i64, 1), p_line1.value.object.get("seq").?.integer);
    try std.testing.expectEqual(@as(usize, 12 * 1024), p_line1.value.object.get("text").?.string.len);

    var line_count: usize = 1;
    while (line_it.next() != null) line_count += 1;
    try std.testing.expectEqual(@as(usize, 522), line_count);
}

test "worker_log: append leaks zero memory on allocation failures" {
    const io = std.testing.io;
    var succeeded = false;
    for (0..10) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_idx });
        var wl = WorkerLog{ .allocator = fa.allocator(), .io = io };
        defer wl.deinit();
        wl.append(.{
            .turn = 1,
            .category = .tool,
            .kind = "tool_start",
            .tool = "bash",
            .summary = "git status",
            .text = "full command payload",
        });
        if (fa.has_induced_failure) {
            try std.testing.expectEqual(@as(u64, 0), wl.next_seq);
            try std.testing.expectEqual(@as(usize, 0), wl.entries.items.len);
        } else {
            try std.testing.expectEqual(@as(u64, 1), wl.next_seq);
            try std.testing.expectEqual(@as(usize, 1), wl.entries.items.len);
            succeeded = true;
            break;
        }
    }
    try std.testing.expect(succeeded);
}

test "worker_log: compaction event serializes before/after tokens, model, elapsed_ms, fallback and leaks zero memory on OOM" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var wl = WorkerLog{ .allocator = a, .io = io };
    defer wl.deinit();

    wl.appendCompaction(5, .{
        .before_tokens = 118_000,
        .after_tokens = 24_500,
        .model_used = "fast-mini-4bpw",
        .fallback = false,
    }, 842, "summarized 12 earlier messages");
    wl.appendCompaction(6, .{
        .before_tokens = 120_000,
        .after_tokens = 61_200,
        .model_used = "primary-model",
        .fallback = true,
    }, 30_000, "timeout fallback truncation");

    const json = try wl.queryJsonWithLive(a, "w9", "amber-fox-1", .lifecycle, 0, 10, null);
    defer a.free(json);

    var parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    const counts = parsed.value.object.get("counts").?.object;
    try std.testing.expectEqual(@as(i64, 2), counts.get("lifecycle").?.integer);
    try std.testing.expectEqual(@as(i64, 2), counts.get("compaction").?.integer);
    const entries = parsed.value.object.get("entries").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), entries.len);

    const e0 = entries[0].object;
    try std.testing.expectEqualStrings("compaction", e0.get("kind").?.string);
    try std.testing.expectEqual(@as(i64, 118_000), e0.get("before_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 24_500), e0.get("after_tokens").?.integer);
    try std.testing.expectEqualStrings("fast-mini-4bpw", e0.get("model_used").?.string);
    try std.testing.expectEqual(@as(i64, 842), e0.get("elapsed_ms").?.integer);
    try std.testing.expectEqual(false, e0.get("fallback").?.bool);
    try std.testing.expect(std.mem.indexOf(u8, e0.get("summary").?.string, "118000 -> 24500") != null);

    const e1 = entries[1].object;
    try std.testing.expectEqualStrings("compaction", e1.get("kind").?.string);
    try std.testing.expectEqual(true, e1.get("fallback").?.bool);
    try std.testing.expectEqual(@as(i64, 30_000), e1.get("elapsed_ms").?.integer);

    // OOM safety when duplicating `compaction.model_used`.
    var succeeded = false;
    for (0..12) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        var fwl = WorkerLog{ .allocator = fa.allocator(), .io = io };
        defer fwl.deinit();
        fwl.appendCompaction(1, .{
            .before_tokens = 1000,
            .after_tokens = 200,
            .model_used = "fast-model",
            .fallback = false,
        }, 12, "detail");
        if (!fa.has_induced_failure) {
            try std.testing.expectEqual(@as(u64, 1), fwl.next_seq);
            succeeded = true;
            break;
        }
    }
    try std.testing.expect(succeeded);
}
