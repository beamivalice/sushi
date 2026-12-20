//! Session recordings of routed-expert usage: what `--record-expert-usage <name|path>` counts while a model
//! prompts, and the two files a session leaves beside it:
//!   <prefix>.usage.json   the ranking recording: one row of pick counts per routed layer, in the exact
//!                         shape of a pack's `expert_usage.json`, so `--drop-expert` ranks from it and a
//!                         `--expert-usage-ranking` load makes every streamed layer keep its most-used
//!                         experts resident, the way the pack's KLD-tuned list does today.
//!   <prefix>.detail.json  the data to compute the all-round experts for a given maximum, e.g. the per-layer
//!                         expert count `--memory-budget-gb` keeps warm: per layer the pick counts, the
//!                         summed router weights per expert, the experts ranked most-used first, and
//!                         `coverage`, the share of that layer's routed picks the first i ranked experts held.
//!
//! One naming rule serves recording and reading (`locate`): a value with no `/` names a recording under
//! `~/.sushi/expert-usage/`; a directory (existing, or a name ending in `/`) holds `expert_usage_session`; any
//! other path is the prefix; a `.usage.json` or `.detail.json` suffix names its own session's prefix.
//! `--expert-usage-allround <pct>` loads beside the ranking: each pool's warm team becomes the fewest
//! most-used experts holding `pct` of its recorded picks plus its rest the heaviest recorded router weights,
//! read back through `readTeamValues`.
//!
//! A recording accumulates across reloads: at load the recorder re-reads the named recording and keeps counting
//! onto it. A recording it cannot read whole (another model's shape, a corrupt file) is never overwritten: the
//! load runs without recording. Two live recorders never share a recording, and a reader takes a file of at
//! most `max_file_bytes`.
const std = @import("std");
const expert_usage = @import("expert_usage.zig");
const io_util = @import("io_util.zig");
const json_text = @import("text/json_text.zig");
const log = @import("log.zig");
const test_expect = @import("test_expect.zig");

/// The file name a directory value records under.
pub const default_base = "expert_usage_session";
/// Where named recordings live: `--record-expert-usage coding` and `--expert-usage-ranking coding`
/// meet at `~/.sushi/expert-usage/coding.usage.json`.
pub const named_dir = ".sushi/expert-usage";
pub const usage_suffix = ".usage.json";
pub const detail_suffix = ".detail.json";

/// Routed picks a recorder counts before it rewrites its files, so a crash keeps most of the session.
pub const flush_every_picks: u64 = 1 << 20;
/// The largest recording a reader takes, the cap `expert_usage.json` is read under.
pub const max_file_bytes: usize = 16 * 1024 * 1024;

pub const Error = error{
    ExpertUsageRecordPath,
    /// Another live recorder already writes this recording.
    ExpertUsageRecordBusy,
    OutOfMemory,
};

/// Live recorders, so a shutdown path that never reaches `Engine.deinit` still writes the session.
/// Lock order: `recorders_mutex`, then a recorder's `io_mutex`, then its `mutex`.
var recorders_head: ?*Recorder = null;
var recorders_mutex: std.Io.Mutex = .init;

/// Names the temp file of one write, unique per process and write.
var tmp_serial: std.atomic.Value(u32) = .init(0);

/// Writes every live session recording where it stands. Called when a serve loop ends and by each
/// `Engine.deinit`; safe from any thread: `deinit` unlinks under the same lock, so no recorder is freed mid-walk.
pub fn flushAll() void {
    const io = std.Io.Threaded.global_single_threaded.io();
    recorders_mutex.lockUncancelable(io);
    defer recorders_mutex.unlock(io);
    var it = recorders_head;
    while (it) |rec| : (it = rec.next) _ = rec.writeNow();
}

pub const Paths = struct {
    allocator: std.mem.Allocator,
    /// Absolute, the two files live beside it.
    usage_path: [:0]u8,
    detail_path: [:0]u8,

    pub fn deinit(self: *Paths) void {
        self.allocator.free(self.usage_path);
        self.allocator.free(self.detail_path);
    }
};

fn resolveDir(io: std.Io, allocator: std.mem.Allocator, sub: []const u8) Error![:0]u8 {
    return std.Io.Dir.cwd().realPathFileAlloc(io, sub, allocator) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.ExpertUsageRecordPath,
    };
}

/// The whole bytes of an absolute file, up to `cap`: a larger one is `error.StreamTooLong`.
fn readCapped(io: std.Io, allocator: std.mem.Allocator, absolute_path: []const u8, cap: usize) ![]u8 {
    var file = try std.Io.Dir.openFileAbsolute(io, absolute_path, .{});
    defer file.close(io);
    var buf: [8192]u8 = undefined;
    var reader = file.reader(io, &buf);
    return reader.interface.allocRemaining(allocator, .limited(cap));
}

fn stripRecordingSuffix(value: []const u8) []const u8 {
    inline for (.{ usage_suffix, detail_suffix }) |suffix| {
        if (std.mem.endsWith(u8, value, suffix)) return value[0 .. value.len - suffix.len];
    }
    return value;
}

/// The two files of the recording `value` names. A bare name (no `/`, not `.` or `..`) is under
/// `~/.sushi/expert-usage`; an existing directory, or a value ending in `/`, takes `default_base`; anything else is
/// the files' prefix, its directory resolved from the cwd. `create` makes the directory of a bare name or a
/// trailing-`/` value; a recording's directory must exist either way, so a flush hours later cannot fail on it.
fn locate(allocator: std.mem.Allocator, value: []const u8, create: bool) Error!Paths {
    const io = std.Io.Threaded.global_single_threaded.io();
    const prefix = stripRecordingSuffix(value);
    if (prefix.len == 0) return error.ExpertUsageRecordPath;
    var dir: [:0]u8 = undefined;
    var base: []const u8 = undefined;
    if (std.mem.indexOfScalar(u8, prefix, '/') == null and !std.mem.eql(u8, prefix, ".") and !std.mem.eql(u8, prefix, "..")) {
        const home = io_util.requireHomeDir() catch |err| {
            log.warn("[expert-usage] '{s}' is a recording name but $HOME is unset ({s})\n", .{ prefix, @errorName(err) });
            return error.ExpertUsageRecordPath;
        };
        dir = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ home, named_dir }, 0);
        errdefer allocator.free(dir);
        if (create) io_util.makeDirPath(io, dir) catch |err| {
            log.warn("[expert-usage] cannot create '{s}' ({s})\n", .{ dir, @errorName(err) });
            return error.ExpertUsageRecordPath;
        };
        base = prefix;
    } else {
        var dir_sub: []const u8 = undefined;
        if (std.mem.endsWith(u8, prefix, "/")) {
            dir_sub = std.mem.trimEnd(u8, prefix, "/");
            if (dir_sub.len == 0) dir_sub = "/";
            if (create) io_util.makeDirPath(io, dir_sub) catch |err| {
                log.warn("[expert-usage] cannot create '{s}' ({s})\n", .{ prefix, @errorName(err) });
                return error.ExpertUsageRecordPath;
            };
            base = default_base;
        } else if (std.Io.Dir.cwd().openDir(io, prefix, .{})) |opened| {
            opened.close(io);
            dir_sub = prefix;
            base = default_base;
        } else |_| {
            dir_sub = std.fs.path.dirname(prefix) orelse ".";
            base = std.fs.path.basename(prefix);
        }
        dir = resolveDir(io, allocator, dir_sub) catch |err| {
            if (err != error.OutOfMemory) log.warn("[expert-usage] '{s}' is neither a directory nor a file prefix in one\n", .{dir_sub});
            return err;
        };
    }
    defer allocator.free(dir);
    const usage_path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}{s}", .{ dir, base, usage_suffix }, 0);
    errdefer allocator.free(usage_path);
    const detail_path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}{s}", .{ dir, base, detail_suffix }, 0);
    return .{ .allocator = allocator, .usage_path = usage_path, .detail_path = detail_path };
}

/// Where `--record-expert-usage <value>` records, its directory made when the value asks for it.
pub fn resolve(allocator: std.mem.Allocator, value: []const u8) Error!Paths {
    return locate(allocator, value, true);
}

fn allocRows(comptime T: type, allocator: std.mem.Allocator, rows: usize, cols: usize) ![][]T {
    const out = try allocator.alloc([]T, rows);
    var made: usize = 0;
    errdefer {
        for (out[0..made]) |row| allocator.free(row);
        allocator.free(out);
    }
    while (made < rows) : (made += 1) {
        out[made] = try allocator.alloc(T, cols);
        @memset(out[made], 0);
    }
    return out;
}

fn freeRows(comptime T: type, allocator: std.mem.Allocator, rows: [][]T) void {
    for (rows) |row| allocator.free(row);
    allocator.free(rows);
}

/// One prompting session's expert use. `counts` and `weight_sums` are `[routed layer][expert id]`, the
/// pack's own expert order, the numbering `expert_usage.json` uses.
pub const Recorder = struct {
    allocator: std.mem.Allocator,
    paths: Paths,
    top_k: u32,
    experts: usize,
    counts: [][]u64,
    weight_sums: [][]f64,
    /// Routed rows counted per layer (picks / top_k).
    visits: []u64,
    source: []u8,
    /// Guards the counters, `pending` and `flusher`.
    mutex: std.Io.Mutex = .init,
    /// Serializes snapshot-and-write, so a newer snapshot is never overwritten by an older one.
    io_mutex: std.Io.Mutex = .init,
    /// Picks counted since the files were last written.
    pending: u64 = 0,
    /// Picks between two background writes; tests lower it.
    flush_every: u64 = flush_every_picks,
    /// The background writer of a due flush, so the inference thread never waits on disk.
    flusher: ?std.Thread = null,
    flusher_done: std.atomic.Value(bool) = .init(true),
    /// The live-recorder list (`flushAll`); owned by `recorders_mutex`.
    next: ?*Recorder = null,

    /// Takes `paths` on success; on failure they stay the caller's. Continues the recording already at `paths`
    /// when it fits `layers` x `experts`, and refuses (leaving it untouched) one that does not or that it cannot read.
    pub fn create(allocator: std.mem.Allocator, paths: Paths, layers: usize, experts: usize, top_k: u32, model_dir: []const u8) !*Recorder {
        const self = try allocator.create(Recorder);
        errdefer allocator.destroy(self);
        const counts = try allocRows(u64, allocator, layers, experts);
        errdefer freeRows(u64, allocator, counts);
        const weight_sums = try allocRows(f64, allocator, layers, experts);
        errdefer freeRows(f64, allocator, weight_sums);
        const visits = try allocator.alloc(u64, layers);
        errdefer allocator.free(visits);
        @memset(visits, 0);
        const source = try std.fmt.allocPrint(allocator, "sushi session at {s}", .{model_dir});
        errdefer allocator.free(source);
        self.* = .{
            .allocator = allocator,
            .paths = paths,
            .top_k = top_k,
            .experts = experts,
            .counts = counts,
            .weight_sums = weight_sums,
            .visits = visits,
            .source = source,
        };
        const io = std.Io.Threaded.global_single_threaded.io();
        recorders_mutex.lockUncancelable(io);
        defer recorders_mutex.unlock(io);
        var it = recorders_head;
        while (it) |live| : (it = live.next) {
            if (std.mem.eql(u8, live.paths.usage_path, paths.usage_path)) return error.ExpertUsageRecordBusy;
        }
        try self.seed();
        self.next = recorders_head;
        recorders_head = self;
        return self;
    }

    /// Unlinks the recorder, waits for a background write, and frees it. No `note` may run on another thread.
    pub fn deinit(self: *Recorder) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        recorders_mutex.lockUncancelable(io);
        var link: *?*Recorder = &recorders_head;
        while (link.*) |r| : (link = &r.next) {
            if (r == self) {
                link.* = self.next;
                break;
            }
        }
        recorders_mutex.unlock(io);
        if (self.flusher) |t| t.join();
        const a = self.allocator;
        freeRows(u64, a, self.counts);
        freeRows(f64, a, self.weight_sums);
        a.free(self.visits);
        a.free(self.source);
        var paths = self.paths;
        paths.deinit();
        a.destroy(self);
    }

    /// The picks one layer of one forward resolved on the host: every top-k id of every row, in row
    /// order; `weights` holds the router's weight of each pick beside it, when read.
    pub fn note(self: *Recorder, layer: usize, picks: []const u16, weights: ?[]const f32) void {
        self.noteIds(u16, layer, picks, weights);
    }

    /// `note` for ids a kernel left as `i32`; a negative id is skipped like any out-of-range one.
    pub fn noteI32(self: *Recorder, layer: usize, picks: []const i32, weights: ?[]const f32) void {
        self.noteIds(i32, layer, picks, weights);
    }

    fn noteIds(self: *Recorder, comptime T: type, layer: usize, picks: []const T, weights: ?[]const f32) void {
        if (layer >= self.counts.len) return;
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const row = self.counts[layer];
        const wrow = self.weight_sums[layer];
        const w: ?[]const f32 = if (weights) |ws| (if (ws.len == picks.len) ws else null) else null;
        var counted: u64 = 0;
        for (picks, 0..) |pick, i| {
            const e = std.math.cast(usize, pick) orelse continue;
            if (e >= row.len) continue;
            row[e] +|= 1;
            counted += 1;
            if (w) |ws| if (std.math.isFinite(ws[i]) and ws[i] > 0) {
                wrow[e] += ws[i];
            };
        }
        if (self.top_k != 0) self.visits[layer] +|= counted / self.top_k;
        self.pending +|= counted;
        if (self.pending >= self.flush_every) self.kickFlusherLocked();
    }

    /// Starts a background write of both files unless one is still running; the notes go on, and a write
    /// that cannot start waits for the next threshold. Needs `mutex`.
    fn kickFlusherLocked(self: *Recorder) void {
        if (self.flusher) |t| {
            if (!self.flusher_done.load(.acquire)) return;
            t.join();
            self.flusher = null;
        }
        self.pending = 0;
        self.flusher_done.store(false, .release);
        self.flusher = std.Thread.spawn(.{}, flushMain, .{self}) catch {
            self.flusher_done.store(true, .release);
            return;
        };
    }

    fn flushMain(self: *Recorder) void {
        _ = self.writeNow();
        self.flusher_done.store(true, .release);
    }

    /// Writes both files now; false when either could not be written.
    pub fn flush(self: *Recorder) bool {
        return self.writeNow();
    }

    fn writeNow(self: *Recorder) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.io_mutex.lockUncancelable(io);
        defer self.io_mutex.unlock(io);
        var snap = self.snapshot() catch |err| {
            log.warn("[expert-usage] session recording could not be copied: {s}\n", .{@errorName(err)});
            return false;
        };
        defer snap.deinit();
        const usage = snap.renderUsage() catch |err| {
            log.warn("[expert-usage] session ranking could not be rendered: {s}\n", .{@errorName(err)});
            return false;
        };
        defer self.allocator.free(usage);
        const detail = snap.renderDetail() catch |err| {
            log.warn("[expert-usage] session detail could not be rendered: {s}\n", .{@errorName(err)});
            return false;
        };
        defer self.allocator.free(detail);
        const usage_ok = writeAtomic(io, self.allocator, self.paths.usage_path, usage);
        const detail_ok = writeAtomic(io, self.allocator, self.paths.detail_path, detail);
        return usage_ok and detail_ok;
    }

    fn snapshot(self: *Recorder) !Snapshot {
        const counts = try allocRows(u64, self.allocator, self.counts.len, self.experts);
        errdefer freeRows(u64, self.allocator, counts);
        const weights = try allocRows(f64, self.allocator, self.counts.len, self.experts);
        errdefer freeRows(f64, self.allocator, weights);
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        for (counts, self.counts) |dst, src| @memcpy(dst, src);
        for (weights, self.weight_sums) |dst, src| @memcpy(dst, src);
        var tokens: u64 = 0;
        for (self.visits) |v| tokens = @max(tokens, v);
        return .{ .allocator = self.allocator, .top_k = self.top_k, .source = self.source, .tokens = tokens, .counts = counts, .weights = weights };
    }

    /// Continues an earlier recording: adds the counts of the session file and the weight sums of its detail file.
    /// Nothing is added unless the files read whole and fit this model; a missing detail file continues the counts
    /// alone, and a missing usage file starts the recording.
    fn seed(self: *Recorder) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const raw = readCapped(io, self.allocator, self.paths.usage_path, max_file_bytes) catch |err| switch (err) {
            error.FileNotFound => return,
            else => return err,
        };
        defer self.allocator.free(raw);
        var usage = try expert_usage.parse(self.allocator, raw, self.counts.len, self.experts);
        defer usage.deinit();
        const weights: ?[][]f64 = blk: {
            const detail = readCapped(io, self.allocator, self.paths.detail_path, max_file_bytes) catch |err| switch (err) {
                error.FileNotFound => {
                    log.warn("[expert-usage] no detail file beside '{s}': its router weight sums start from zero\n", .{self.paths.usage_path});
                    break :blk null;
                },
                else => return err,
            };
            defer self.allocator.free(detail);
            break :blk try parseDetailWeights(self.allocator, detail, self.counts.len, self.experts, false);
        };
        defer if (weights) |rows| freeRows(f64, self.allocator, rows);
        for (self.counts, usage.counts, self.visits) |*row, seeded, *v| {
            var sum: u64 = 0;
            for (row.*, seeded) |*c, s| {
                c.* +|= s;
                sum +|= s;
            }
            // `visits` counts routed rows (tokens), as `note` does: picks over top_k, not picks.
            if (self.top_k != 0) v.* +|= sum / self.top_k;
        }
        if (weights) |rows| for (self.weight_sums, rows) |dst, src| {
            for (dst, src) |*d, s| d.* += s;
        };
    }
};

/// A consistent copy of a recorder's tallies, rendered and written without holding the recorder's `mutex`.
const Snapshot = struct {
    allocator: std.mem.Allocator,
    top_k: u32,
    /// The recorder's own; the recorder outlives every write of it.
    source: []const u8,
    /// Routed rows the session counted, the most-visited layer's row count: one per token of the session,
    /// as a pack's `expert_usage.json` reports `tokens`.
    tokens: u64,
    counts: [][]u64,
    weights: [][]f64,

    fn deinit(self: *Snapshot) void {
        freeRows(u64, self.allocator, self.counts);
        freeRows(f64, self.allocator, self.weights);
    }

    fn writeHead(self: *const Snapshot, w: *std.Io.Writer) !void {
        try w.print("{{\"version\":1,\"source\":{f},\"tokens\":{d},\"top_k\":{d},\"layers\":[", .{ json_text.Str{ .s = self.source }, self.tokens, self.top_k });
    }

    /// The ranking recording: an `expert_usage.json` a drop or a ranked load reads as its own list.
    fn renderUsage(self: *const Snapshot) ![]u8 {
        var out: std.Io.Writer.Allocating = .init(self.allocator);
        errdefer out.deinit();
        const w = &out.writer;
        try self.writeHead(w);
        for (self.counts, 0..) |row, li| {
            if (li != 0) try w.writeByte(',');
            try w.writeByte('[');
            for (row, 0..) |c, e| {
                if (e != 0) try w.writeByte(',');
                try w.print("{d}", .{c});
            }
            try w.writeByte(']');
        }
        try w.writeAll("]}\n");
        return out.toOwnedSlice();
    }

    /// The detailed recording: counts, weight sums, the most-used-first rank and the coverage curve per
    /// routed layer, everything a budget needs to name the all-round experts without the model running.
    fn renderDetail(self: *const Snapshot) ![]u8 {
        var out: std.Io.Writer.Allocating = .init(self.allocator);
        errdefer out.deinit();
        const w = &out.writer;
        try self.writeHead(w);
        for (self.counts, self.weights, 0..) |row, wrow, li| {
            if (li != 0) try w.writeByte(',');
            const order = try rankMostUsed(self.allocator, row);
            defer self.allocator.free(order);
            // u128: counts seeded from a file may sum past u64.
            var total: u128 = 0;
            for (row) |c| total += c;
            const total_f: f64 = @floatFromInt(total);
            try w.writeAll("{\"counts\":[");
            for (row, 0..) |c, e| {
                if (e != 0) try w.writeByte(',');
                try w.print("{d}", .{c});
            }
            try w.writeAll("],\"weights\":[");
            for (wrow, 0..) |s, e| {
                if (e != 0) try w.writeByte(',');
                try w.print("{d:.6}", .{if (std.math.isFinite(s)) s else 0});
            }
            try w.writeAll("],\"ranked\":[");
            for (order, 0..) |e, i| {
                if (i != 0) try w.writeByte(',');
                try w.print("{d}", .{e});
            }
            try w.writeAll("],\"coverage\":[");
            var seen: u128 = 0;
            for (order, 0..) |e, i| {
                seen += row[e];
                if (i != 0) try w.writeByte(',');
                const share: f64 = if (total == 0) 0 else @as(f64, @floatFromInt(seen)) / total_f;
                try w.print("{d:.6}", .{share});
            }
            try w.writeAll("]}");
        }
        try w.writeAll("]}\n");
        return out.toOwnedSlice();
    }
};

/// Expert ids most used first, ties by id: the prefix of length n a budget keeps resident.
pub fn rankMostUsed(allocator: std.mem.Allocator, counts: []const u64) ![]u16 {
    const order = try allocator.alloc(u16, counts.len);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    const By = struct {
        counts: []const u64,
        fn less(ctx: @This(), a: u16, b: u16) bool {
            return if (ctx.counts[a] != ctx.counts[b]) ctx.counts[a] > ctx.counts[b] else a < b;
        }
    };
    std.mem.sort(u16, order, By{ .counts = counts }, By.less);
    return order;
}

/// The usage recording named or pathed by `value` (see `locate`) as counts to rank a load from: the session's
/// `.usage.json`, else its `.detail.json`, else the file `value` itself when it is an `expert_usage.json`; null
/// when none is there or fits the model. Reading one never consumes it.
pub fn readRanking(allocator: std.mem.Allocator, value: []const u8, layers: usize, experts: usize) ?expert_usage.Usage {
    const io = std.Io.Threaded.global_single_threaded.io();
    var paths = locate(allocator, value, false) catch return null;
    defer paths.deinit();
    for ([_][]const u8{ paths.usage_path, paths.detail_path }) |path| {
        if (usageAt(io, allocator, path, layers, experts)) |u| return u;
    }
    if (std.mem.indexOfScalar(u8, value, '/') == null) return null;
    const abs = resolveFile(io, allocator, value) orelse return null;
    defer allocator.free(abs);
    return usageAt(io, allocator, abs, layers, experts);
}

fn resolveFile(io: std.Io, allocator: std.mem.Allocator, path: []const u8) ?[:0]u8 {
    return std.Io.Dir.cwd().realPathFileAlloc(io, path, allocator) catch null;
}

fn usageAt(io: std.Io, allocator: std.mem.Allocator, path: []const u8, layers: usize, experts: usize) ?expert_usage.Usage {
    const raw = readCapped(io, allocator, path, max_file_bytes) catch return null;
    defer allocator.free(raw);
    if (expert_usage.parse(allocator, raw, layers, experts)) |u| return u else |_| {}
    return parseDetailCounts(allocator, raw, layers, experts) catch null;
}

fn parseJson(allocator: std.mem.Allocator, raw: []const u8) !std.json.Parsed(std.json.Value) {
    return std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.ExpertUsageMalformed,
    };
}

/// A recording's JSON root: an object of `version` 1 with a `layers` array of `layers` rows.
fn recordingRows(parsed: std.json.Value, layers: usize) ![]const std.json.Value {
    if (parsed != .object) return error.ExpertUsageMalformed;
    const version = parsed.object.get("version") orelse return error.ExpertUsageMalformed;
    if (version != .integer or version.integer != 1) return error.ExpertUsageVersion;
    const rows = parsed.object.get("layers") orelse return error.ExpertUsageMalformed;
    if (rows != .array) return error.ExpertUsageMalformed;
    if (rows.array.items.len != layers) return error.ExpertUsageShape;
    return rows.array.items;
}

/// A JSON number as a finite, non-negative f64: integers (`0`, `1`) and floats alike.
fn weightValue(v: std.json.Value) ?f64 {
    const x: f64 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        .number_string => |s| std.fmt.parseFloat(f64, s) catch return null,
        else => return null,
    };
    return if (std.math.isFinite(x) and x >= 0) x else null;
}

/// The counts row of a `.detail.json` recording (its `layers` are objects carrying `counts`), so a
/// ranking load can take either file of a session.
fn parseDetailCounts(allocator: std.mem.Allocator, raw: []const u8, layers: usize, experts: usize) !expert_usage.Usage {
    const parsed = try parseJson(allocator, raw);
    defer parsed.deinit();
    if (parsed.value != .object) return error.ExpertUsageMalformed;
    const rows = try recordingRows(parsed.value, layers);
    const source = try allocator.dupe(u8, if (parsed.value.object.get("source")) |s| (if (s == .string) s.string else "") else "");
    errdefer allocator.free(source);
    const counts = try allocRows(u64, allocator, layers, experts);
    errdefer freeRows(u64, allocator, counts);
    for (counts, rows) |dst, row| {
        if (row != .object) return error.ExpertUsageMalformed;
        const cs = row.object.get("counts") orelse return error.ExpertUsageMalformed;
        if (cs != .array) return error.ExpertUsageMalformed;
        if (cs.array.items.len != experts) return error.ExpertUsageShape;
        for (cs.array.items, dst) |v, *c| {
            if (v != .integer or v.integer < 0) return error.ExpertUsageMalformed;
            c.* = @intCast(v.integer);
        }
    }
    return .{ .allocator = allocator, .source = source, .counts = counts };
}

/// Where a recording's detail file sits (`locate`'s second path); null when it cannot be named.
fn detailPathFor(allocator: std.mem.Allocator, value: []const u8) ?Paths {
    return locate(allocator, value, false) catch null;
}

/// The recording's per-expert summed router weights from its `.detail.json` — the quality signal
/// `--expert-usage-allround` forms the warm team from: an expert's sum is the routing mass the
/// recorded session gave it. null when the detail file is missing, does not fit the model, or
/// carries only zeros (a recording of a bare `.usage.json` has no weights).
pub fn readTeamValues(allocator: std.mem.Allocator, value: []const u8, layers: usize, experts: usize) ?[][]f64 {
    var paths = detailPathFor(allocator, value) orelse return null;
    defer paths.deinit();
    const io = std.Io.Threaded.global_single_threaded.io();
    const raw = readCapped(io, allocator, paths.detail_path, max_file_bytes) catch return null;
    defer allocator.free(raw);
    return parseDetailWeights(allocator, raw, layers, experts, true) catch null;
}

/// The `weights` rows of a `.detail.json` recording, `[layer][expert id]`; errors on a wrong shape, a non-finite or
/// negative sum and, with `require_any`, when no expert ever held weight, so a caller that forms a team falls back to
/// the plain ranking rather than build one on sums that are all zero.
fn parseDetailWeights(allocator: std.mem.Allocator, raw: []const u8, layers: usize, experts: usize, require_any: bool) ![][]f64 {
    const parsed = try parseJson(allocator, raw);
    defer parsed.deinit();
    const rows = try recordingRows(parsed.value, layers);
    const sums = try allocRows(f64, allocator, layers, experts);
    errdefer freeRows(f64, allocator, sums);
    var any = false;
    for (sums, rows) |dst, row| {
        if (row != .object) return error.ExpertUsageMalformed;
        const ws = row.object.get("weights") orelse return error.ExpertUsageMalformed;
        if (ws != .array) return error.ExpertUsageMalformed;
        if (ws.array.items.len != experts) return error.ExpertUsageShape;
        for (ws.array.items, dst) |v, *s| {
            s.* = weightValue(v) orelse return error.ExpertUsageMalformed;
            if (s.* > 0) any = true;
        }
    }
    if (require_any and !any) return error.ExpertUsageMalformed;
    return sums;
}

/// Writes `bytes` to `absolute_path`, replacing it atomically through a temp file of its own beside it; false
/// (with a warning) when any step failed.
fn writeAtomic(io: std.Io, allocator: std.mem.Allocator, absolute_path: [:0]const u8, bytes: []const u8) bool {
    const serial = tmp_serial.fetchAdd(1, .monotonic);
    const tmp = std.fmt.allocPrintSentinel(allocator, "{s}.{d}.{d}.tmp", .{ absolute_path, std.c.getpid(), serial }, 0) catch return false;
    defer allocator.free(tmp);
    var file = std.Io.Dir.createFileAbsolute(io, tmp, .{ .truncate = true }) catch {
        log.warn("[expert-usage] cannot open '{s}' for writing\n", .{tmp});
        return false;
    };
    file.writeStreamingAll(io, bytes) catch {
        file.close(io);
        log.warn("[expert-usage] cannot write '{s}'\n", .{tmp});
        std.Io.Dir.deleteFileAbsolute(io, tmp) catch {};
        return false;
    };
    file.close(io);
    std.Io.Dir.renameAbsolute(tmp, absolute_path, io) catch |err| {
        log.warn("[expert-usage] cannot move '{s}' into place: {s}\n", .{ absolute_path, @errorName(err) });
        std.Io.Dir.deleteFileAbsolute(io, tmp) catch {};
        return false;
    };
    return true;
}

// ---- tests ----------------------------------------------------------------

const testing = std.testing;

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

/// `$HOME` pointed at `home` for a test; `restore` puts the previous value back (or unsets it).
const HomeGuard = struct {
    saved: ?[:0]u8,

    fn set(home: [:0]const u8) !HomeGuard {
        const saved: ?[:0]u8 = if (std.c.getenv("HOME")) |h| try testing.allocator.dupeSentinel(u8, std.mem.span(h), 0) else null;
        errdefer if (saved) |s| testing.allocator.free(s);
        try testing.expectEqual(@as(c_int, 0), setenv("HOME", home, 1));
        return .{ .saved = saved };
    }

    fn restore(self: HomeGuard) void {
        if (self.saved) |s| {
            _ = setenv("HOME", s, 1);
            testing.allocator.free(s);
        } else _ = unsetenv("HOME");
    }
};

fn tmpRoot(tmp: *testing.TmpDir) ![:0]u8 {
    return tmp.dir.realPathFileAlloc(testing.io, ".", testing.allocator);
}

fn createIn(prefix: []const u8, layers: usize, experts: usize, top_k: u32) !*Recorder {
    var paths = try resolve(testing.allocator, prefix);
    errdefer paths.deinit();
    return Recorder.create(testing.allocator, paths, layers, experts, top_k, "unit");
}

test "expert usage record: resolve names the two files a prefix records, and a directory holds" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer testing.allocator.free(root);

    const session_prefix = try std.fmt.allocPrint(testing.allocator, "{s}/session", .{root});
    defer testing.allocator.free(session_prefix);
    var paths = try resolve(testing.allocator, session_prefix);
    defer paths.deinit();
    const want_usage = try std.fmt.allocPrint(testing.allocator, "{s}/session{s}", .{ root, usage_suffix });
    defer testing.allocator.free(want_usage);
    try testing.expectEqualStrings(want_usage, paths.usage_path);

    const subdir = try std.fmt.allocPrint(testing.allocator, "{s}/rec/", .{root});
    defer testing.allocator.free(subdir);
    var sub = try resolve(testing.allocator, subdir);
    defer sub.deinit();
    const want_sub = try std.fmt.allocPrint(testing.allocator, "{s}/rec/{s}{s}", .{ root, default_base, usage_suffix });
    defer testing.allocator.free(want_sub);
    try testing.expectEqualStrings(want_sub, sub.usage_path);

    // A session's own file names resolve to the same prefix, so a flag value can be either file.
    const suffixed = try std.fmt.allocPrint(testing.allocator, "{s}/session{s}", .{ root, detail_suffix });
    defer testing.allocator.free(suffixed);
    var again = try resolve(testing.allocator, suffixed);
    defer again.deinit();
    try testing.expectEqualStrings(paths.usage_path, again.usage_path);
    try testing.expectEqualStrings(paths.detail_path, again.detail_path);
}

test "expert usage record: a recording's directory must exist, and dots are directories, not names" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer testing.allocator.free(root);
    const missing = try std.fmt.allocPrint(testing.allocator, "{s}/no/such/dir/session", .{root});
    defer testing.allocator.free(missing);
    try test_expect.expectError(error.ExpertUsageRecordPath, resolve(testing.allocator, missing));
    try test_expect.expectError(error.ExpertUsageRecordPath, resolve(testing.allocator, ""));
    // `.` and `..` are never a recording name: they take the directory branch, whose file name is `default_base`.
    var dot = try resolve(testing.allocator, ".");
    defer dot.deinit();
    try testing.expect(std.mem.endsWith(u8, dot.usage_path, "/" ++ default_base ++ usage_suffix));
    var dotdot = try resolve(testing.allocator, "..");
    defer dotdot.deinit();
    try testing.expect(std.mem.endsWith(u8, dotdot.usage_path, "/" ++ default_base ++ usage_suffix));
}

test "expert usage record: a session counts picks, ranks most used first, writes both files and continues on reload" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer testing.allocator.free(root);
    const prefix = try std.fmt.allocPrint(testing.allocator, "{s}/session", .{root});
    defer testing.allocator.free(prefix);
    var rec = try createIn(prefix, 1, 4, 2);
    rec.note(0, &.{ 3, 1, 3, 3 }, &.{ 0.5, 0.5, 0.5, 0.5 });
    rec.note(0, &.{ 0, 1 }, null);
    // A layer the model does not route is passed over; a pick outside the row is skipped, its weight with it,
    // and it is no routed row either.
    rec.note(1, &.{0}, null);
    rec.note(0, &.{ 7, 7 }, &.{ 1, 1 });
    rec.note(0, &.{ 0, 7 }, &.{ 1, 1 });
    try testing.expect(rec.flush());
    rec.deinit();

    const raw = try tmp.dir.readFileAlloc(testing.io, "session" ++ usage_suffix, testing.allocator, .limited(1 << 20));
    defer testing.allocator.free(raw);
    try testing.expectEqualStrings("{\"version\":1,\"source\":\"sushi session at unit\",\"tokens\":3,\"top_k\":2,\"layers\":[[2,2,0,3]]}\n", raw);
    var usage = try expert_usage.parse(testing.allocator, raw, 1, 4);
    defer usage.deinit();
    // The recorded file is a drop list as written: `rank` (least used first) puts expert 2 first.
    const order = try expert_usage.rank(testing.allocator, usage.counts[0]);
    defer testing.allocator.free(order);
    try testing.expectEqual(@as(u16, 2), order[0]);

    const det = try tmp.dir.readFileAlloc(testing.io, "session" ++ detail_suffix, testing.allocator, .limited(1 << 20));
    defer testing.allocator.free(det);
    try testing.expect(std.mem.indexOf(u8, det, "\"ranked\":[3,0,1,2]") != null);
    try testing.expect(std.mem.indexOf(u8, det, "\"coverage\":[0.428571,0.714286,1.000000,1.000000]") != null);
    try testing.expect(std.mem.indexOf(u8, det, "\"weights\":[1.000000,0.500000,0.000000,1.500000]") != null);

    // A reload continues the session: the counts and weight sums of the files are seeded before more picks land.
    var rec2 = try createIn(prefix, 1, 4, 2);
    defer rec2.deinit();
    try testing.expectEqual(@as(u64, 3), rec2.counts[0][3]);
    try testing.expectApproxEqAbs(@as(f64, 1.5), rec2.weight_sums[0][3], 1e-6);
    rec2.note(0, &.{2}, null);
    try testing.expectEqual(@as(u64, 1), rec2.counts[0][2]);
    try testing.expectApproxEqAbs(@as(f64, 1.5), rec2.weight_sums[0][3], 1e-6);
}

test "expert usage record: a recording it cannot continue whole is refused and left untouched" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer testing.allocator.free(root);
    const prefix = try std.fmt.allocPrint(testing.allocator, "{s}/other", .{root});
    defer testing.allocator.free(prefix);
    var rec = try createIn(prefix, 2, 4, 2);
    rec.note(0, &.{ 1, 2 }, &.{ 1, 1 });
    try testing.expect(rec.flush());
    const before = try tmp.dir.readFileAlloc(testing.io, "other" ++ usage_suffix, testing.allocator, .limited(1 << 20));
    defer testing.allocator.free(before);

    // A live recorder owns its recording: a second load of any model finds it busy.
    try test_expect.expectError(error.ExpertUsageRecordBusy, createIn(prefix, 2, 4, 2));
    rec.deinit();

    // Another model's shape never overwrites it, in layers or in experts.
    try test_expect.expectError(error.ExpertUsageShape, createIn(prefix, 3, 4, 2));
    try test_expect.expectError(error.ExpertUsageShape, createIn(prefix, 2, 8, 2));
    // Nor does a file that does not parse, or one of another version.
    for ([_][]const u8{ "not json", "{\"version\":2,\"layers\":[[0,0,0,0],[0,0,0,0]]}" }) |bad| {
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "other" ++ usage_suffix, .data = bad });
        const err = createIn(prefix, 2, 4, 2);
        try testing.expect(std.meta.isError(err));
        const kept = try tmp.dir.readFileAlloc(testing.io, "other" ++ usage_suffix, testing.allocator, .limited(1 << 20));
        defer testing.allocator.free(kept);
        try testing.expectEqualStrings(bad, kept);
    }
    // Counts that cannot be continued from the detail file (wrong shape) refuse as well.
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "other" ++ usage_suffix, .data = before });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "other" ++ detail_suffix, .data = "{\"version\":1,\"layers\":[{\"weights\":[1]}]}" });
    try test_expect.expectError(error.ExpertUsageShape, createIn(prefix, 2, 4, 2));
}

test "expert usage record: a recording continued without its detail file keeps its counts" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer testing.allocator.free(root);
    const prefix = try std.fmt.allocPrint(testing.allocator, "{s}/counts", .{root});
    defer testing.allocator.free(prefix);
    // Three experts at the widest count a file can hold: their sum passes u64 and saturates instead of panicking.
    const widest = std.math.maxInt(i64);
    const body = try std.fmt.allocPrint(testing.allocator, "{{\"version\":1,\"layers\":[[{d},{d},{d},0]]}}", .{ widest, widest, widest });
    defer testing.allocator.free(body);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "counts" ++ usage_suffix, .data = body });
    var rec = try createIn(prefix, 1, 4, 2);
    defer rec.deinit();
    try testing.expectEqual(@as(u64, widest), rec.counts[0][0]);
    try testing.expectEqual(@as(f64, 0), rec.weight_sums[0][0]);
    rec.note(0, &.{ 0, 3 }, null);
    try testing.expectEqual(@as(u64, widest) + 1, rec.counts[0][0]);
    try testing.expectEqual(@as(u64, 1), rec.counts[0][3]);
    // Its rendering still holds: coverage sums past u64 in u128.
    var snap = try rec.snapshot();
    defer snap.deinit();
    const detail = try snap.renderDetail();
    defer testing.allocator.free(detail);
    try testing.expect(std.mem.indexOf(u8, detail, "\"coverage\":[") != null);
}

test "expert usage record: a bare name records under ~/.sushi/expert-usage and ranks back by name" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer testing.allocator.free(root);
    const home = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/home", .{root}, 0);
    defer testing.allocator.free(home);
    try io_util.makeDirPath(testing.io, home);
    const guard = try HomeGuard.set(home);
    defer guard.restore();

    var paths = try resolve(testing.allocator, "coding");
    defer paths.deinit();
    const want = try std.fmt.allocPrint(testing.allocator, "{s}/home/{s}/coding{s}", .{ root, named_dir, usage_suffix });
    defer testing.allocator.free(want);
    try testing.expectEqualStrings(want, paths.usage_path);

    // A session records onto the name, and the name ranks a later load: twice over, never consumed.
    var rec = try createIn("coding", 1, 4, 2);
    rec.note(0, &.{ 3, 3, 0 }, null);
    try testing.expect(rec.flush());
    rec.deinit();
    var u_first = readRanking(testing.allocator, "coding", 1, 4) orelse return error.TestUnexpectedResult;
    u_first.deinit();
    var u_again = readRanking(testing.allocator, "coding", 1, 4) orelse return error.TestUnexpectedResult;
    u_again.deinit();
    // The detail file ranks too, and a reload of the recording continues it.
    const detail_path = try std.fmt.allocPrint(testing.allocator, "{s}/home/{s}/coding{s}", .{ root, named_dir, detail_suffix });
    defer testing.allocator.free(detail_path);
    var d = readRanking(testing.allocator, detail_path, 1, 4) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u64, 2), d.counts[0][3]);
    d.deinit();
    var rec2 = try createIn("coding", 1, 4, 2);
    defer rec2.deinit();
    try testing.expectEqual(@as(u64, 2), rec2.counts[0][3]);
    rec2.note(0, &.{3}, null);
    try testing.expectEqual(@as(u64, 3), rec2.counts[0][3]);
    // Reading never creates a name's directory.
    try testing.expect(readRanking(testing.allocator, "unrecorded", 1, 4) == null);
}

test "expert usage record: rankMostUsed puts the top n first for every budget" {
    const counts = [_]u64{ 5, 9, 9, 1, 0 };
    const order = try rankMostUsed(testing.allocator, &counts);
    defer testing.allocator.free(order);
    try testing.expectEqualSlices(u16, &[_]u16{ 1, 2, 0, 3, 4 }, order);
}

test "expert usage record: readRanking takes a session by prefix, directory or file, or a pack list, and nulls what does not fit" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer testing.allocator.free(root);
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/expert_usage.json", .{root});
    defer testing.allocator.free(path);
    const file = "{\"version\":1,\"source\":\"unit\",\"layers\":[[0,1,2,3],[3,2,1,0]]}";
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "expert_usage.json", .data = file });
    var u = readRanking(testing.allocator, path, 2, 4) orelse return error.TestUnexpectedResult;
    defer u.deinit();
    try testing.expectEqual(@as(u64, 3), u.counts[0][3]);
    try testing.expect(readRanking(testing.allocator, path, 3, 4) == null);
    try testing.expect(readRanking(testing.allocator, path, 2, 5) == null);
    const missing = try std.fmt.allocPrint(testing.allocator, "{s}/none.json", .{root});
    defer testing.allocator.free(missing);
    try testing.expect(readRanking(testing.allocator, missing, 2, 4) == null);

    // Whatever value records a session reads it back: a prefix, a trailing-slash directory (made), the directory again.
    inline for (.{ .{ "{s}/coding", true }, .{ "{s}/run/", true }, .{ "{s}/run", false } }) |case| {
        const value = try std.fmt.allocPrint(testing.allocator, case[0], .{root});
        defer testing.allocator.free(value);
        if (case[1]) {
            var rec = try createIn(value, 1, 4, 2);
            rec.note(0, &.{ 2, 2 }, &.{ 1, 1 });
            try testing.expect(rec.flush());
            rec.deinit();
        }
        var back = readRanking(testing.allocator, value, 1, 4) orelse return error.TestUnexpectedResult;
        defer back.deinit();
        try testing.expectEqual(@as(u64, 2), back.counts[0][2]);
        const team = readTeamValues(testing.allocator, value, 1, 4) orelse return error.TestUnexpectedResult;
        defer freeRows(f64, testing.allocator, team);
        try testing.expectApproxEqAbs(@as(f64, 2), team[0][2], 1e-6);
    }
}

test "expert usage record: readTeamValues reads the weights beside a recording, and nulls what cannot rank a team" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer testing.allocator.free(root);
    const usage_path = try std.fmt.allocPrint(testing.allocator, "{s}/coding.usage.json", .{root});
    defer testing.allocator.free(usage_path);
    // Whole-number sums are valid JSON weights as well.
    const good = "{\"version\":1,\"source\":\"unit\",\"layers\":[{\"counts\":[5,1],\"weights\":[5,2.500000],\"ranked\":[0,1],\"coverage\":[0.833333,1.000000]}]}";
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "coding.detail.json", .data = good });
    // The sibling of a `.usage.json` path is its `.detail.json`, and a `.detail.json` path is itself.
    const v = readTeamValues(testing.allocator, usage_path, 1, 2) orelse return error.TestUnexpectedResult;
    defer freeRows(f64, testing.allocator, v);
    try testing.expectEqual(@as(usize, 1), v.len);
    try testing.expectEqual(@as(f64, 5.0), v[0][0]);
    try testing.expectApproxEqAbs(@as(f64, 2.5), v[0][1], 0.000001);
    const detail_path = try std.fmt.allocPrint(testing.allocator, "{s}/coding.detail.json", .{root});
    defer testing.allocator.free(detail_path);
    const v2 = readTeamValues(testing.allocator, detail_path, 1, 2) orelse return error.TestUnexpectedResult;
    defer freeRows(f64, testing.allocator, v2);
    // A wrong shape or model reads as none.
    try testing.expect(readTeamValues(testing.allocator, usage_path, 2, 2) == null);
    try testing.expect(readTeamValues(testing.allocator, usage_path, 1, 4) == null);
    // So does everything a weight must not be: only zeros, negative, a string, not finite, another version.
    const bad = [_][]const u8{
        "{\"version\":1,\"layers\":[{\"weights\":[0,0.000000]}]}",
        "{\"version\":1,\"layers\":[{\"weights\":[-1,2]}]}",
        "{\"version\":1,\"layers\":[{\"weights\":[\"1\",2]}]}",
        "{\"version\":1,\"layers\":[{\"weights\":[1e999,2]}]}",
        "{\"version\":2,\"layers\":[{\"weights\":[1,2]}]}",
        "{\"layers\":[{\"weights\":[1,2]}]}",
        "{\"version\":1,\"layers\":[{\"weights\":[1,2,3]}]}",
        "[1,2]",
        "",
    };
    for (bad) |body| {
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "coding.detail.json", .data = body });
        try testing.expect(readTeamValues(testing.allocator, usage_path, 1, 2) == null);
    }
}

test "expert usage record: a ranking read takes counts from a detail file and refuses version and range errors" {
    const good = "{\"version\":1,\"layers\":[{\"counts\":[3,4]}]}";
    var ok = try parseDetailCounts(testing.allocator, good, 1, 2);
    ok.deinit();
    for ([_][]const u8{
        "{\"version\":2,\"layers\":[{\"counts\":[3,4]}]}",
        "{\"layers\":[{\"counts\":[3,4]}]}",
        "{\"version\":1,\"layers\":[{\"counts\":[-3,4]}]}",
        "{\"version\":1,\"layers\":[{\"counts\":[3.5,4]}]}",
        "{\"version\":1,\"layers\":[{\"counts\":[3]}]}",
        "{\"version\":1,\"layers\":[{\"counts\":[18446744073709551615,4]}]}",
    }) |bad| try testing.expect(std.meta.isError(parseDetailCounts(testing.allocator, bad, 1, 2)));
}

test "expert usage record: a file past the size cap is not read" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer testing.allocator.free(root);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "big.json", .data = "0123456789" });
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/big.json", .{root});
    defer testing.allocator.free(path);
    const whole = try readCapped(testing.io, testing.allocator, path, 10);
    testing.allocator.free(whole);
    try test_expect.expectError(error.StreamTooLong, readCapped(testing.io, testing.allocator, path, 9));
}

test "expert usage record: the source line is escaped whatever the model path holds" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer testing.allocator.free(root);
    const prefix = try std.fmt.allocPrint(testing.allocator, "{s}/esc", .{root});
    defer testing.allocator.free(prefix);
    var paths = try resolve(testing.allocator, prefix);
    var rec = Recorder.create(testing.allocator, paths, 1, 2, 1, "dir\twith\r\"quotes\"\\and\x01control") catch |err| {
        paths.deinit();
        return err;
    };
    defer rec.deinit();
    var snap = try rec.snapshot();
    defer snap.deinit();
    const usage = try snap.renderUsage();
    defer testing.allocator.free(usage);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, usage, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("sushi session at dir\twith\r\"quotes\"\\and\x01control", parsed.value.object.get("source").?.string);
}

test "expert usage record: notes count in-range ids only and add finite weights only" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer testing.allocator.free(root);
    const prefix = try std.fmt.allocPrint(testing.allocator, "{s}/notes", .{root});
    defer testing.allocator.free(prefix);
    var rec = try createIn(prefix, 1, 4, 2);
    defer rec.deinit();
    const inf = std.math.inf(f32);
    rec.noteI32(0, &.{ 1, -1, 9, 2 }, &.{ 0.5, 1, 1, inf });
    try testing.expectEqualSlices(u64, &.{ 0, 1, 1, 0 }, rec.counts[0]);
    try testing.expectEqualSlices(f64, &.{ 0, 0.5, 0, 0 }, rec.weight_sums[0]);
    // 2 in-range ids of top_k 2: one routed row.
    try testing.expectEqual(@as(u64, 1), rec.visits[0]);
}

test "expert usage record: a due flush writes in the background and unload waits for it" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer testing.allocator.free(root);
    const prefix = try std.fmt.allocPrint(testing.allocator, "{s}/bg", .{root});
    defer testing.allocator.free(prefix);
    var rec = try createIn(prefix, 1, 4, 2);
    rec.flush_every = 4;
    rec.note(0, &.{ 0, 1 }, null);
    try test_expect.expectError(error.FileNotFound, tmp.dir.openFile(testing.io, "bg" ++ usage_suffix, .{}));
    rec.note(0, &.{ 2, 3 }, null);
    // Past the threshold a writer started; `deinit` joins it, so the file is there without a `flush`.
    rec.deinit();
    const raw = try tmp.dir.readFileAlloc(testing.io, "bg" ++ usage_suffix, testing.allocator, .limited(1 << 20));
    defer testing.allocator.free(raw);
    var usage = try expert_usage.parse(testing.allocator, raw, 1, 4);
    usage.deinit();
}

test "expert usage record: flushAll and unload of a recorder race without touching a freed one" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer testing.allocator.free(root);
    const Walker = struct {
        stop: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) flushAll();
        }
    };
    var walker: Walker = .{};
    const thread = try std.Thread.spawn(.{}, Walker.run, .{&walker});
    for (0..48) |i| {
        const prefix = try std.fmt.allocPrint(testing.allocator, "{s}/race{d}", .{ root, i % 4 });
        defer testing.allocator.free(prefix);
        var rec = try createIn(prefix, 1, 4, 2);
        rec.note(0, &.{ 1, 2 }, null);
        rec.deinit();
    }
    walker.stop.store(true, .release);
    thread.join();
}

fn createAndFree(allocator: std.mem.Allocator, prefix: []const u8) !void {
    var paths = try resolve(allocator, prefix);
    errdefer paths.deinit();
    const rec = try Recorder.create(allocator, paths, 2, 4, 2, "unit");
    rec.deinit();
}

test "expert usage record: an allocation failure at any step of a load frees what it took" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer testing.allocator.free(root);
    const prefix = try std.fmt.allocPrint(testing.allocator, "{s}/oom", .{root});
    defer testing.allocator.free(prefix);
    try testing.checkAllAllocationFailures(testing.allocator, createAndFree, .{prefix});
}
