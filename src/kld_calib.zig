//! The files of a layer-major calibration capture (`sushi kld capture --layer-major`'s `calib/`), whatever the arch:
//! append-only row files truncated back to the committed windows on a resume, the trunk sums (`sum x x^T` per linear
//! input, f32) folded per layer into `trunk-LL.<windows>.safetensors` off the inference thread, and the run's ledger
//! (`layer-major.json` binds the run, `windows.jsonl` commits a window once every file of its batch is synced).
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const io_util = @import("io_util.zig");
const mlx = @import("tensor.zig");
const fixture = @import("kld_fixture.zig");
const util = @import("kld_capture_util.zig");
const expectError = @import("test_expect.zig").expectError;
const Sha256 = std.crypto.hash.sha2.Sha256;

// ── row files ────────────────────────────────────────────────────────────────────────────────────

pub fn openAppend(dir: []const u8, name: []const u8) !std.c.fd_t {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&buf, "{s}/{s}", .{ dir, name }, 0);
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .APPEND = true, .NOFOLLOW = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.CalibCaptureOpenFailed;
    return fd;
}

pub fn writeAll(fd: std.c.fd_t, bytes: []const u8) !void {
    var done: usize = 0;
    while (done < bytes.len) {
        const got = std.c.write(fd, bytes[done..].ptr, bytes.len - done);
        if (got < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.CalibCaptureWriteFailed;
        }
        if (got == 0) return error.CalibCaptureWriteFailed;
        done += @intCast(got);
    }
}

fn isFullFsyncUnsupported(err: c_int) bool {
    const is_notsup = if (comptime @hasField(std.c.E, "NOTSUP")) err == @backingInt(std.c.E.NOTSUP) else false;
    return is_notsup or
        err == @backingInt(std.c.E.OPNOTSUPP) or
        err == @backingInt(std.c.E.INVAL) or
        err == @backingInt(std.c.E.NOTTY);
}

fn syncFd(fd: std.c.fd_t) bool {
    if (comptime !build_options.test_seams and @hasDecl(std.c.F, "FULLFSYNC")) {
        while (true) {
            if (std.c.fcntl(fd, std.c.F.FULLFSYNC) == 0) return true;
            const err = std.c._errno().*;
            if (err == @backingInt(std.c.E.INTR)) continue;
            // Fall back to fsync only when the volume/descriptor does not support F_FULLFSYNC;
            // surface genuine I/O or bad-fd errors directly instead of letting fsync mask them.
            if (!isFullFsyncUnsupported(err)) return false;
            break;
        }
    }
    while (true) {
        if (std.c.fsync(fd) == 0) return true;
        if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
        return false;
    }
}

pub fn fullSync(fd: std.c.fd_t) !void {
    if (!syncFd(fd)) return error.CalibCaptureWriteFailed;
}

pub fn fullSyncLog(fd: std.c.fd_t) !void {
    if (!syncFd(fd)) return error.LayerMajorSyncFailed;
}

pub fn fullSyncPath(path: []const u8) !void {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const z = std.fmt.bufPrintSentinel(&buf, "{s}", .{path}, 0) catch return error.LayerMajorSyncFailed;
    const fd = std.c.open(z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.LayerMajorSyncFailed;
    defer _ = std.c.close(fd);
    try fullSyncLog(fd);
}

/// A file shorter than `bytes` lost committed rows; longer is an interrupted batch's tail.
pub fn truncateFd(fd: std.c.fd_t, bytes: u64) !void {
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0 or st.size < 0 or @as(u64, @intCast(st.size)) < bytes) return error.CalibCaptureRowsMissing;
    if (bytes > std.math.maxInt(std.c.off_t) or std.c.ftruncate(fd, @intCast(bytes)) != 0) return error.CalibCaptureOpenFailed;
}

/// The array's bytes on the host, contiguous (the caller frees).
pub fn hostBytes(a: std.mem.Allocator, s: mlx.mlx_stream, x: mlx.mlx_array) ![]u8 {
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, x, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const n = mlx.mlx_array_size(c) * mlx.mlx_array_itemsize(c);
    const data: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(c) orelse return error.TensorArrayDataNull);
    return a.dupe(u8, data[0..n]);
}

/// Name, size and mtime of every `model*.safetensors` shard: a source changed under a run changes this.
pub fn sourceStatSha(a: std.mem.Allocator, io: std.Io, dir_path: []const u8) ![64]u8 {
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |n| a.free(n);
        names.deinit(a);
    }
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.startsWith(u8, entry.name, "model") or !std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        try names.ensureUnusedCapacity(a, 1);
        names.appendAssumeCapacity(try a.dupe(u8, entry.name));
    }
    std.mem.sortUnstable([]u8, names.items, {}, struct {
        fn less(_: void, x: []u8, y: []u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.less);
    if (names.items.len == 0) return error.CalibSourceHasNoShards;
    var hash = Sha256.init(.{});
    for (names.items) |name| {
        const stat = try dir.statFile(io, name, .{});
        const stamp = try std.fmt.allocPrint(a, "{s}:{d}:{d}\n", .{ name, stat.size, stat.mtime.nanoseconds });
        defer a.free(stamp);
        hash.update(stamp);
    }
    return std.fmt.bytesToHex(hash.finalResult(), .lower);
}

// ── trunk sums ───────────────────────────────────────────────────────────────────────────────────

/// One summed input: `name` (`layers.L.<input>` or `head_in`), its `[in, in]` f32 total and the rows it adds.
pub const Entry = struct {
    name: []u8,
    shape: []usize,
    data: []f32,
    rows: u64,

    pub fn deinit(self: *Entry, a: std.mem.Allocator) void {
        a.free(self.name);
        a.free(self.shape);
        a.free(self.data);
    }
};

/// A layer's sums over windows `[from, to)`, to be added to the running total of `[0, from)`. `layer` null: the head.
pub const Job = struct { layer: ?usize, from: usize, to: usize, entries: []Entry };

pub fn sumsPath(a: std.mem.Allocator, dir: []const u8, layer: ?usize, windows: usize, tmp: bool) ![]u8 {
    const suffix = if (tmp) ".tmp.safetensors" else ".safetensors";
    if (layer) |l| return std.fmt.allocPrint(a, "{s}/trunk-{d:0>2}.{d:0>6}{s}", .{ dir, l, windows, suffix });
    return std.fmt.allocPrint(a, "{s}/trunk-head.{d:0>6}{s}", .{ dir, windows, suffix });
}

/// Add a little-endian f32 blob into `data`, 8 lanes at a time. The same f32 add per element in the
/// same order, so the sum is bit-exact with the scalar `readInt` loop.
pub fn addLeF32(data: []f32, raw: []const u8) void {
    std.debug.assert(raw.len >= data.len * 4);
    var i: usize = 0;
    if (builtin.cpu.arch.endian() == .little) {
        while (i + 8 <= data.len) : (i += 8) {
            const words: @Vector(8, u32) = @bitCast(raw[i * 4 ..][0..32].*);
            const add: @Vector(8, f32) = @bitCast(words);
            const cur: @Vector(8, f32) = data[i..][0..8].*;
            data[i..][0..8].* = cur + add;
        }
    }
    while (i < data.len) : (i += 1) {
        data[i] += @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
    }
}

/// Adds the previous file's sums into the job's, writes the new file whole and renames it into place.
pub fn foldJob(a: std.mem.Allocator, dir: []const u8, job: Job) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    if (job.from > 0) {
        const prev_path = try sumsPath(a, dir, job.layer, job.from, false);
        defer a.free(prev_path);
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, prev_path, a, .limited(32 << 30));
        defer a.free(raw);
        if (raw.len < 8) return error.CalibSumsCorrupt;
        const hlen = std.mem.readInt(u64, raw[0..8], .little);
        if (hlen > raw.len - 8) return error.CalibSumsCorrupt;
        const parsed = try std.json.parseFromSlice(std.json.Value, a, raw[8 .. 8 + hlen], .{});
        defer parsed.deinit();
        const body = raw[8 + hlen ..];
        for (job.entries) |*e| {
            const span = try tensorSpan(parsed.value, e.name, body.len);
            if (span[1] - span[0] != e.data.len * 4) return error.CalibSumsCorrupt;
            addLeF32(e.data, body[span[0]..][0 .. e.data.len * 4]);
            var key_buf: [160]u8 = undefined;
            const rows = try tensorSpan(parsed.value, try std.fmt.bufPrint(&key_buf, "{s}.rows", .{e.name}), body.len);
            if (rows[1] - rows[0] != 8) return error.CalibSumsCorrupt;
            e.rows += std.mem.readInt(u64, body[rows[0]..][0..8], .little);
        }
    }
    var header: std.Io.Writer.Allocating = .init(a);
    defer header.deinit();
    const w = &header.writer;
    try w.print("{{\"__metadata__\":{{\"windows\":\"{d}\",\"producer\":\"sushi kld capture --layer-major\"}}", .{job.to});
    var offset: u64 = 0;
    for (job.entries) |e| {
        try w.print(",\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{e.name});
        for (e.shape, 0..) |d, i| try w.print("{s}{d}", .{ if (i == 0) "" else ",", d });
        try w.print("],\"data_offsets\":[{d},{d}]}}", .{ offset, offset + e.data.len * 4 });
        offset += e.data.len * 4;
    }
    for (job.entries) |e| {
        try w.print(",\"{s}.rows\":{{\"dtype\":\"I64\",\"shape\":[1],\"data_offsets\":[{d},{d}]}}", .{ e.name, offset, offset + 8 });
        offset += 8;
    }
    try w.writeAll("}");
    while (header.written().len % 8 != 0) try w.writeByte(' ');

    const tmp = try sumsPath(a, dir, job.layer, job.to, true);
    defer a.free(tmp);
    const final = try sumsPath(a, dir, job.layer, job.to, false);
    defer a.free(final);
    const tmp_z = try std.fmt.allocPrintSentinel(a, "{s}", .{tmp}, 0);
    defer a.free(tmp_z);
    const fd = std.c.open(tmp_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.CalibCaptureOpenFailed;
    const cwd = std.Io.Dir.cwd();
    errdefer cwd.deleteFile(io, tmp) catch {};
    {
        defer _ = std.c.close(fd);
        var len: [8]u8 = undefined;
        std.mem.writeInt(u64, &len, header.written().len, .little);
        try writeAll(fd, &len);
        try writeAll(fd, header.written());
        for (job.entries) |e| try writeAll(fd, std.mem.sliceAsBytes(e.data));
        for (job.entries) |e| try writeAll(fd, std.mem.asBytes(&e.rows));
        try fullSync(fd);
    }
    try cwd.rename(tmp, cwd, final, io);
}

/// Where tensor `name` sits in a safetensors body of `body_len` bytes, by its header `header`.
pub fn tensorSpan(header: std.json.Value, name: []const u8, body_len: usize) ![2]usize {
    if (header != .object) return error.CalibSumsCorrupt;
    const t = header.object.get(name) orelse return error.CalibSumsCorrupt;
    if (t != .object) return error.CalibSumsCorrupt;
    const off = t.object.get("data_offsets") orelse return error.CalibSumsCorrupt;
    if (off != .array or off.array.items.len != 2 or off.array.items[0] != .integer or off.array.items[1] != .integer) return error.CalibSumsCorrupt;
    const lo = std.math.cast(usize, off.array.items[0].integer) orelse return error.CalibSumsCorrupt;
    const hi = std.math.cast(usize, off.array.items[1].integer) orelse return error.CalibSumsCorrupt;
    if (lo > hi or hi > body_len) return error.CalibSumsCorrupt;
    return .{ lo, hi };
}

/// Folds at most two layers' sums at a time off the inference thread; MLX stays on the caller.
pub const Folder = struct {
    a: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    mu: std.Io.Mutex = .init,
    work: std.Io.Condition = .init,
    idle: std.Io.Condition = .init,
    queue: [2]Job = undefined,
    head: usize = 0,
    count: usize = 0,
    busy: bool = false,
    stopping: bool = false,
    failure: ?anyerror = null,
    thread: ?std.Thread = null,

    pub fn start(self: *Folder) !void {
        self.thread = try std.Thread.spawn(.{}, loop, .{self});
    }

    pub fn stop(self: *Folder) void {
        self.mu.lockUncancelable(self.io);
        self.stopping = true;
        self.work.broadcast(self.io);
        self.idle.broadcast(self.io);
        self.mu.unlock(self.io);
        if (self.thread) |t| t.join();
        self.thread = null;
        while (self.count > 0) {
            const job = self.queue[self.head];
            self.head = (self.head + 1) % self.queue.len;
            self.count -= 1;
            for (job.entries) |*e| e.deinit(self.a);
            self.a.free(job.entries);
        }
    }

    /// Takes the job's entries; waits while at most two jobs (in-flight + queued) are held.
    pub fn submit(self: *Folder, job: Job) !void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        while (self.failure == null and !self.stopping and self.count + @intFromBool(self.busy) >= self.queue.len) {
            self.idle.waitUncancelable(self.io, &self.mu);
        }
        if (self.failure) |e| {
            for (job.entries) |*x| @constCast(x).deinit(self.a);
            self.a.free(job.entries);
            return e;
        }
        if (self.stopping) {
            for (job.entries) |*x| @constCast(x).deinit(self.a);
            self.a.free(job.entries);
            return error.FolderStopped;
        }
        const tail = (self.head + self.count) % self.queue.len;
        self.queue[tail] = job;
        self.count += 1;
        self.work.signal(self.io);
    }

    /// Returns once every submitted job has been written.
    pub fn drain(self: *Folder) !void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        while (self.failure == null and (self.busy or self.count > 0)) self.idle.waitUncancelable(self.io, &self.mu);
        if (self.failure) |e| return e;
    }

    fn loop(self: *Folder) void {
        while (true) {
            self.mu.lockUncancelable(self.io);
            while (!self.stopping and (self.count == 0 or self.failure != null)) self.work.waitUncancelable(self.io, &self.mu);
            if (self.stopping) {
                self.mu.unlock(self.io);
                return;
            }
            const job = self.queue[self.head];
            self.head = (self.head + 1) % self.queue.len;
            self.count -= 1;
            self.busy = true;
            self.mu.unlock(self.io);
            const result = foldJob(self.a, self.dir, job);
            for (job.entries) |*e| e.deinit(self.a);
            self.a.free(job.entries);
            self.mu.lockUncancelable(self.io);
            self.busy = false;
            if (result) |_| {} else |err| if (self.failure == null) {
                self.failure = err;
            }
            self.idle.broadcast(self.io);
            self.mu.unlock(self.io);
        }
    }
};

/// The finished running totals become `trunk-LL.safetensors` and `trunk-head.safetensors`.
pub fn finalizeSums(a: std.mem.Allocator, io: std.Io, calib: []const u8, layers: usize, windows: usize) !void {
    const cwd = std.Io.Dir.cwd();
    for (0..layers + 1) |k| {
        const layer: ?usize = if (k == layers) null else k;
        const from = try sumsPath(a, calib, layer, windows, false);
        defer a.free(from);
        const to = if (layer) |l| try std.fmt.allocPrint(a, "{s}/trunk-{d:0>2}.safetensors", .{ calib, l }) else try std.fmt.allocPrint(a, "{s}/trunk-head.safetensors", .{calib});
        defer a.free(to);
        cwd.rename(from, cwd, to, io) catch |err| {
            if (err != error.FileNotFound) return err;
            // A previous finalization may have renamed this total before staging was published.
            if ((try cwd.statFile(io, to, .{ .follow_symlinks = false })).kind != .file) return error.CalibSumsCorrupt;
        };
    }
}

// ── the ledger ───────────────────────────────────────────────────────────────────────────────────

/// One line of `windows.jsonl`, written only after the window's rows, routes, sums and logits reached the device.
pub const WindowRecord = struct {
    window: usize,
    id: []const u8,
    dir: []const u8,
    tokens: usize,
    token_offset: u64,
    chosen: u32,
    nll_bits: u64,
    entropy_bits: ?u64 = null,
    logits_dtype: []const u8,
    ids_sha256: []const u8,
    logits_sha256: []const u8,
};

/// `<out>.partial`: the manifest that binds the run, the committed windows and the token ids beside them.
pub const Ledger = struct {
    a: std.mem.Allocator,
    io: std.Io,
    staging: []const u8,
    calib: []const u8,
    arena: std.heap.ArenaAllocator,
    log_fd: std.c.fd_t = -1,
    tokens_fd: std.c.fd_t = -1,
    records: []WindowRecord = &.{},
    committed_tokens: u64 = 0,
    total_windows: ?usize = null,

    const pending = "pending-batch.json";
    const Pending = struct { start: usize, count: usize };

    /// Creates the staging directory bound to `expected`, or reopens one bound to it; another run's is refused.
    pub fn open(a: std.mem.Allocator, io: std.Io, staging: []const u8, calib: []const u8, expected: []const u8) !Ledger {
        var self: Ledger = .{ .a = a, .io = io, .staging = staging, .calib = calib, .arena = .init(a) };
        errdefer self.close();
        const cwd = std.Io.Dir.cwd();
        const manifest = try std.fmt.allocPrint(a, "{s}/layer-major.json", .{staging});
        defer a.free(manifest);
        if (cwd.access(io, staging, .{})) |_| {
            const stored = cwd.readFileAlloc(io, manifest, a, .limited(1 << 20)) catch |err| return if (err == error.FileNotFound) error.CalibStagingUnknown else err;
            defer a.free(stored);
            if (!std.mem.eql(u8, stored, expected)) {
                @import("log.zig").err("[kld] layer-major: {s} belongs to another run.\nstored:\n{s}\nthis run:\n{s}\n", .{ staging, stored, expected });
                return error.CalibResumeMismatch;
            }
        } else |err| {
            if (err != error.FileNotFound) return err;
            try cwd.createDir(io, staging, .default_dir);
            const tmp = try std.fmt.allocPrint(a, "{s}.tmp", .{manifest});
            defer a.free(tmp);
            try cwd.writeFile(io, .{ .sub_path = tmp, .data = expected });
            errdefer cwd.deleteFile(io, tmp) catch {};
            try fullSyncPath(tmp);
            try cwd.rename(tmp, cwd, manifest, io);
        }
        try io_util.makeDirPath(io, calib);
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const log_path = try std.fmt.bufPrintSentinel(&buf, "{s}/windows.jsonl", .{staging}, 0);
        self.log_fd = std.c.open(log_path.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .APPEND = true, .NOFOLLOW = true }, @as(std.c.mode_t, 0o644));
        if (self.log_fd < 0) return error.CalibLogUnreadable;
        const arena = self.arena.allocator();
        var body = try cwd.readFileAlloc(io, log_path, arena, .limited(1 << 30));
        // Grams and imatrix have no intermediate generation inside a batch.
        var dir = try cwd.openDir(io, staging, .{});
        defer dir.close(io);
        if (dir.readFileAlloc(io, pending, arena, .limited(128))) |raw| {
            const batch = std.json.parseFromSliceLeaky(Pending, arena, raw, .{}) catch return error.CalibLogCorrupt;
            const start = batch.start;
            if (start > body.len or (start != 0 and body[start - 1] != '\n')) return error.CalibLogCorrupt;
            if (std.mem.countScalar(u8, body[start..], '\n') < batch.count) {
                try truncateFd(self.log_fd, start);
                body = body[0..start];
            }
            try fullSyncLog(self.log_fd);
            try dir.deleteFile(io, pending);
        } else |err| if (err != error.FileNotFound) return err;
        // A line without its newline was being written when the run died; it commits nothing.
        const whole = if (std.mem.lastIndexOfScalar(u8, body, '\n')) |e| e + 1 else 0;
        if (whole != body.len and std.c.ftruncate(self.log_fd, @intCast(whole)) != 0) return error.CalibLogUnreadable;
        var lines: std.ArrayList(WindowRecord) = .empty;
        var it = std.mem.splitScalar(u8, body[0..whole], '\n');
        while (it.next()) |line| {
            if (line.len == 0) continue;
            try lines.append(arena, std.json.parseFromSliceLeaky(WindowRecord, arena, line, .{}) catch return error.CalibLogCorrupt);
        }
        self.records = lines.items;
        self.tokens_fd = try openAppend(calib, "tokens.bin");
        return self;
    }

    pub fn close(self: *Ledger) void {
        if (self.log_fd >= 0) _ = std.c.close(self.log_fd);
        if (self.tokens_fd >= 0) _ = std.c.close(self.tokens_fd);
        self.log_fd = -1;
        self.tokens_fd = -1;
        self.arena.deinit();
    }

    /// Every committed window must still be the same input and logits row, and `tokens.bin` must hold its ids.
    pub fn verify(self: *Ledger, prompts: []const fixture.Prompt, inputs: []const []u32) !void {
        var offset: u64 = 0;
        for (self.records, 0..) |r, i| {
            if (r.window != i or i >= prompts.len or !std.mem.eql(u8, r.id, prompts[i].id) or r.tokens != inputs[i].len or r.token_offset != offset) return error.CalibWindowChanged;
            const ids_sha = util.shaHex(std.mem.sliceAsBytes(inputs[i]));
            const path = try std.fmt.allocPrint(self.a, "{s}/{s}/logits.f32", .{ self.staging, r.dir });
            defer self.a.free(path);
            const logits = std.Io.Dir.cwd().readFileAlloc(self.io, path, self.a, .limited(64 << 20)) catch |err|
                return if (err == error.OutOfMemory) err else error.CalibWindowChanged;
            defer self.a.free(logits);
            const logits_sha = util.shaHex(logits);
            if (!std.mem.eql(u8, r.ids_sha256, &ids_sha) or !std.mem.eql(u8, r.logits_sha256, &logits_sha)) return error.CalibWindowChanged;
            offset += r.tokens;
        }
        self.total_windows = prompts.len;
        self.committed_tokens = offset;
        if (self.records.len == 0) return;
        const bytes = try self.a.alloc(u8, @intCast(offset * 4));
        defer self.a.free(bytes);
        const path = try std.fmt.allocPrint(self.a, "{s}/tokens.bin", .{self.calib});
        defer self.a.free(path);
        var file = try std.Io.Dir.cwd().openFile(self.io, path, .{});
        defer file.close(self.io);
        if (file.readPositionalAll(self.io, bytes, 0) catch 0 != bytes.len) return error.CalibWindowChanged;
        var at: usize = 0;
        for (self.records, 0..) |r, i| {
            if (!std.mem.eql(u8, bytes[at * 4 ..][0 .. r.tokens * 4], std.mem.sliceAsBytes(inputs[i]))) return error.CalibWindowChanged;
            at += r.tokens;
        }
    }

    /// `tokens.bin` back to the committed windows: an interrupted batch's ids go.
    pub fn truncateTokens(self: *Ledger) !void {
        try truncateFd(self.tokens_fd, self.committed_tokens * 4);
    }

    /// Commits windows whose every file is synced: their ids into `tokens.bin`, then one line each.
    pub fn commit(self: *Ledger, inputs: []const []u32, lines: []const WindowRecord) !void {
        for (inputs) |ids| try writeAll(self.tokens_fd, std.mem.sliceAsBytes(ids));
        try fullSync(self.tokens_fd);
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const marker = try std.fmt.bufPrint(&buf, "{s}/" ++ pending, .{self.staging});
        if (lines.len > 1) {
            var st: std.c.Stat = undefined;
            if (std.c.fstat(self.log_fd, &st) != 0 or st.size < 0) return error.CalibLogUnreadable;
            try util.json(self.a, self.io, self.staging, pending, Pending{ .start = @intCast(st.size), .count = lines.len });
            try fullSyncPath(marker);
        }
        for (lines) |r| {
            const line = try std.json.Stringify.valueAlloc(self.a, r, .{ .emit_null_optional_fields = false });
            defer self.a.free(line);
            try util.appendLine(self.log_fd, line);
            self.committed_tokens += r.tokens;
        }
        try fullSyncLog(self.log_fd);
        if (lines.len > 1) try std.Io.Dir.cwd().deleteFile(self.io, marker);
    }

    /// Removes the run's recoverable leftovers except those of the first `keep` windows: imatrix states in the staging
    /// directory, trunk sums in `calib/`.
    pub fn dropStale(self: *Ledger, keep: usize) void {
        const cwd = std.Io.Dir.cwd();
        var keep_state: [64]u8 = undefined;
        const keep_name = std.fmt.bufPrint(&keep_state, "imatrix-{d}.safetensors", .{keep}) catch return;
        var keep_suffix: [32]u8 = undefined;
        const keep_sums = std.fmt.bufPrint(&keep_suffix, ".{d:0>6}.safetensors", .{keep}) catch return;
        if (cwd.openDir(self.io, self.staging, .{ .iterate = true })) |opened| {
            var dir = opened;
            defer dir.close(self.io);
            var it = dir.iterate();
            while (it.next(self.io) catch null) |entry| {
                if (std.mem.startsWith(u8, entry.name, "imatrix-") and !std.mem.eql(u8, entry.name, keep_name)) dir.deleteFile(self.io, entry.name) catch {};
            }
        } else |_| {}
        if (cwd.openDir(self.io, self.calib, .{ .iterate = true })) |opened| {
            var dir = opened;
            defer dir.close(self.io);
            var it = dir.iterate();
            while (it.next(self.io) catch null) |entry| {
                if (!std.mem.startsWith(u8, entry.name, "trunk-")) continue;
                const dot = std.mem.indexOfScalar(u8, entry.name, '.') orelse continue;
                const suffix = entry.name[dot..];
                if (std.mem.eql(u8, suffix, keep_sums)) continue;
                if (self.total_windows == keep and std.mem.eql(u8, suffix, ".safetensors")) continue;
                dir.deleteFile(self.io, entry.name) catch {};
            }
        } else |_| {}
    }
};

test "addLeF32: the 8-lane LE fold is bit-exact against the scalar readInt add over edge lengths" {
    const t = std.testing;
    const a = t.allocator;
    const lens = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127 };
    var prng = std.Random.DefaultPrng.init(0x3f0d_11a7);
    const rnd = prng.random();
    for (lens) |n| {
        const want = try a.alloc(f32, n);
        defer a.free(want);
        const got = try a.alloc(f32, n);
        defer a.free(got);
        const raw = try a.alloc(u8, n * 4);
        defer a.free(raw);
        for (0..4) |kind| {
            for (want, got) |*w, *g| {
                const v: f32 = @bitCast(rnd.int(u32));
                w.* = switch (kind) {
                    0 => v,
                    1 => 0.0,
                    2 => 1.25,
                    else => std.math.nan(f32),
                };
                g.* = w.*;
            }
            for (raw) |*b| b.* = @truncate(rnd.int(u32));
            for (want, 0..) |*w, i| w.* += @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            addLeF32(got, raw);
            // Bit-exact, NaN payloads included: the same f32 add per element, same order.
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
        }
    }
    // The adversarial values through the vector path (8 lanes, so the block loop runs).
    const vals = [_]u32{ 0x7fc0_0000, 0xffc0_0000, 0x7f80_0000, 0xff80_0000, 0x8000_0000, 0x0000_0001, 0x7f7f_ffff, 0x0080_0000 };
    var want: [8]f32 = undefined;
    var got: [8]f32 = undefined;
    var raw: [32]u8 = undefined;
    for (vals, 0..) |bits, i| {
        std.mem.writeInt(u32, raw[i * 4 ..][0..4], bits, .little);
        want[i] = @bitCast(bits);
        got[i] = @bitCast(bits);
    }
    for (&want, 0..) |*w, i| w.* += @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
    addLeF32(&got, &raw);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&want), std.mem.sliceAsBytes(&got));
}

test "Folder: preserves strict FIFO order across dependent same-layer jobs and rejects corrupt hlen overflow" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    // 1. Corrupt safetensors header length near maxInt(u64) must return CalibSumsCorrupt, never overflow 8 + hlen.
    {
        const bad_path = try sumsPath(a, dir, 0, 1, false);
        defer a.free(bad_path);
        var bad_bytes: [24]u8 = @splat(0);
        std.mem.writeInt(u64, bad_bytes[0..8], std.math.maxInt(u64) - 4, .little);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = bad_path, .data = &bad_bytes });

        var d = [_]f32{1.0};
        var sh = [_]usize{1};
        var entries = [_]Entry{.{
            .name = @constCast("layers.0.in"),
            .shape = &sh,
            .data = &d,
            .rows = 1,
        }};
        try expectError(error.CalibSumsCorrupt, foldJob(a, dir, .{
            .layer = 0,
            .from = 1,
            .to = 2,
            .entries = &entries,
        }));
        std.Io.Dir.cwd().deleteFile(io, bad_path) catch {};
    }

    // 2. Dependent same-layer chain (0->1, 1->2, ..., 23->24) saturates both Folder slots repeatedly:
    // any out-of-order execution tries to read a not-yet-written trunk-00.<from>.safetensors and fails.
    var folder = Folder{ .a = a, .io = io, .dir = dir };
    try folder.start();
    defer folder.stop();

    const steps: usize = 24;
    for (0..steps) |step| {
        const entries = try a.alloc(Entry, 1);
        var submitted = false;
        errdefer if (!submitted) a.free(entries);
        const name = try a.dupe(u8, "layers.0.in");
        errdefer if (!submitted) a.free(name);
        const shape = try a.dupe(usize, &.{ 1, 1 });
        errdefer if (!submitted) a.free(shape);
        const data = try a.dupe(f32, &.{1.0});
        entries[0] = .{ .name = name, .shape = shape, .data = data, .rows = 1 };
        submitted = true;
        try folder.submit(.{ .layer = 0, .from = step, .to = step + 1, .entries = entries });
    }
    try folder.drain();

    // Verify final accumulated sum == steps and rows == steps.
    const final_path = try sumsPath(a, dir, 0, steps, false);
    defer a.free(final_path);
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, final_path, a, .limited(1 << 20));
    defer a.free(raw);
    const hlen = std.mem.readInt(u64, raw[0..8], .little);
    const body = raw[8 + hlen ..];
    const sum_bits = std.mem.readInt(u32, body[0..4], .little);
    const sum_f32: f32 = @bitCast(sum_bits);
    const rows = std.mem.readInt(u64, body[4..12], .little);
    try t.expectEqual(@as(f32, @floatFromInt(steps)), sum_f32);
    try t.expectEqual(@as(u64, steps), rows);
}

test "kld_layer_major: restoredEntropy preserves exact entropy_mean, propagates OOM, and rejects non-finite/negative values" {
    const lm = @import("kld_layer_major.zig");
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);

    const logits = [_]f32{ -0.5, 2.0, 0.25, 1.5, -1.25, 0.75, 0.0, 1.0 };
    const chosen: u32 = 1;
    var writer = try fixture.PromptWriter.begin(a, io, root, 0, "w0");
    defer writer.deinit();
    try writer.appendRow(&logits, chosen);
    const written = try writer.finish("t", "t", &.{ 1, 2, 3 }, &.{chosen});
    defer written.deinit(a);
    try t.expect(written.entropy_mean > 0);

    var scratch: [logits.len]f32 = undefined;
    // Direct entropy_bits round-trip via WindowRecord JSON.
    const rec_with = WindowRecord{
        .window = 0,
        .id = written.id,
        .dir = written.dir,
        .tokens = 3,
        .token_offset = 0,
        .chosen = chosen,
        .nll_bits = @bitCast(written.strict_nll_mean),
        .entropy_bits = @bitCast(written.entropy_mean),
        .logits_dtype = "float32",
        .ids_sha256 = "",
        .logits_sha256 = "",
    };
    const json_with = try std.json.Stringify.valueAlloc(a, rec_with, .{ .emit_null_optional_fields = false });
    defer a.free(json_with);
    const parsed_with = try std.json.parseFromSlice(WindowRecord, a, json_with, .{});
    defer parsed_with.deinit();
    const restored = try lm.restoredPromptRecord(a, io, root, parsed_with.value, &scratch, error.CalibLogCorrupt, error.CalibWindowChanged);
    defer restored.deinit(a);
    try t.expectEqual(@as(u64, @bitCast(written.entropy_mean)), @as(u64, @bitCast(restored.entropy_mean)));

    // Legacy fallback (entropy_bits == null) recovers exact entropy from logits.f32 and propagates OutOfMemory
    // both on path allocation (fail_index = 0) and on readFileAlloc (fail_index = 1).
    const ent_legacy = try lm.restoredEntropy(a, io, root, written.dir, chosen, null, &scratch, error.CalibLogCorrupt, error.CalibWindowChanged);
    try t.expectEqual(@as(u64, @bitCast(written.entropy_mean)), @as(u64, @bitCast(ent_legacy)));
    for ([_]usize{ 0, 1 }) |fail_idx| {
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        try expectError(error.OutOfMemory, lm.restoredEntropy(failing.allocator(), io, root, written.dir, chosen, null, &scratch, error.CalibLogCorrupt, error.CalibWindowChanged));
    }

    // Rejects negative/non-finite entropy_bits.
    try expectError(error.CalibLogCorrupt, lm.restoredEntropy(a, io, root, written.dir, chosen, @bitCast(@as(f64, -0.5)), &scratch, error.CalibLogCorrupt, error.CalibWindowChanged));
    try expectError(error.CalibLogCorrupt, lm.restoredEntropy(a, io, root, written.dir, chosen, @bitCast(std.math.nan(f64)), &scratch, error.CalibLogCorrupt, error.CalibWindowChanged));
    try expectError(error.CalibLogCorrupt, lm.restoredEntropy(a, io, root, written.dir, chosen, @bitCast(std.math.inf(f64)), &scratch, error.CalibLogCorrupt, error.CalibWindowChanged));

    // fullSync, fullSyncPath, and syncWindowFixtureFiles succeed on valid files and reject invalid fds/paths.
    try lm.syncWindowFixtureFiles(a, root, written.dir);
    const missing_path = try std.fmt.allocPrint(a, "{s}/does-not-exist", .{root});
    defer a.free(missing_path);
    try expectError(error.LayerMajorSyncFailed, fullSyncPath(missing_path));
    try expectError(error.CalibCaptureWriteFailed, fullSync(-1));
    try expectError(error.LayerMajorSyncFailed, fullSyncLog(-1));
    try t.expect(isFullFsyncUnsupported(@backingInt(std.c.E.OPNOTSUPP)));
    try t.expect(isFullFsyncUnsupported(@backingInt(std.c.E.INVAL)));
    try t.expect(isFullFsyncUnsupported(@backingInt(std.c.E.NOTTY)));
    try t.expect(!isFullFsyncUnsupported(@backingInt(std.c.E.IO)));
    try t.expect(!isFullFsyncUnsupported(@backingInt(std.c.E.BADF)));
}

test "capture audit: resume interrupted Gram finalization without losing totals" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var ledger: Ledger = .{ .a = a, .io = io, .staging = dir, .calib = dir, .arena = .init(a) };
    defer ledger.close();
    ledger.total_windows = 2;
    try tmp.dir.writeFile(io, .{ .sub_path = "trunk-head.safetensors", .data = "stale" });
    ledger.dropStale(1);
    try expectError(error.FileNotFound, tmp.dir.access(io, "trunk-head.safetensors", .{}));
    const names = [_][]const u8{ "trunk-00", "trunk-01", "trunk-head" };
    for (0..names.len + 1) |renamed| {
        inline for (names, 0..) |name, i| {
            const path = if (i < renamed) name ++ ".safetensors" else name ++ ".000002.safetensors";
            try tmp.dir.writeFile(io, .{ .sub_path = path, .data = name });
        }
        try tmp.dir.writeFile(io, .{ .sub_path = "trunk-00.000001.safetensors", .data = "old" });
        ledger.dropStale(2);
        try expectError(error.FileNotFound, tmp.dir.access(io, "trunk-00.000001.safetensors", .{}));
        try finalizeSums(a, io, dir, 2, 2);
        inline for (names) |name| {
            const data = try tmp.dir.readFileAlloc(io, name ++ ".safetensors", a, .limited(32));
            defer a.free(data);
            try t.expectEqualStrings(name, data);
            try expectError(error.FileNotFound, tmp.dir.access(io, name ++ ".000002.safetensors", .{}));
            if (renamed < names.len) try tmp.dir.deleteFile(io, name ++ ".safetensors");
        }
    }
    try tmp.dir.deleteFile(io, "trunk-head.safetensors");
    try expectError(error.FileNotFound, finalizeSums(a, io, dir, 2, 2));
}

test "capture audit: interrupted multi-window commit restores previous batch" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "layer-major.json", .data = "{}" });
    const line = "{\"window\":0,\"id\":\"a\",\"dir\":\"a\",\"tokens\":1,\"token_offset\":0,\"chosen\":1,\"nll_bits\":0,\"logits_dtype\":\"float32\",\"ids_sha256\":\"\",\"logits_sha256\":\"\"}\n";
    try tmp.dir.writeFile(io, .{ .sub_path = "windows.jsonl", .data = line ++ line ++ "{" });
    try util.json(a, io, dir, Ledger.pending, Ledger.Pending{ .start = line.len, .count = 2 });
    var ledger = try Ledger.open(a, io, dir, dir, "{}");
    defer ledger.close();
    try t.expectEqual(1, ledger.records.len);
    try t.expectEqual(line.len, (try tmp.dir.statFile(io, "windows.jsonl", .{})).size);
    var ids = [_]u32{1};
    const rec = ledger.records[0];
    try ledger.commit(&.{ &ids, &ids }, &.{ rec, rec });
    try expectError(error.FileNotFound, tmp.dir.access(io, Ledger.pending, .{}));
    // The last newline reached disk before the marker could be removed.
    try util.json(a, io, dir, Ledger.pending, Ledger.Pending{ .start = line.len, .count = 2 });
    var complete = try Ledger.open(a, io, dir, dir, "{}");
    defer complete.close();
    try t.expectEqual(3, complete.records.len);
}
