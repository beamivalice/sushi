//! `head_capture` plan reader, train/val split, deterministic same-length batching.
//! Owned exclusively by Slice 1 (`tune-core-io-dp-optim`).
const std = @import("std");
const expectError = @import("../core/test_expect.zig").expectError;
const pack = @import("../core/pack.zig");
const types = @import("tune_types.zig");

pub const WindowMeta = struct {
    id: []u8,
    tokens: usize,
    token_offset: usize,
};

pub const Plan = struct {
    allocator: std.mem.Allocator,
    plan_dir: []u8,
    windows: []WindowMeta,
    hidden_dim: usize,
    digest: [32]u8,

    io: std.Io,
    tokens_file: std.Io.File,
    head: std.Io.File,

    pub fn open(a: std.mem.Allocator, io: std.Io, plan_dir: []const u8) !Plan {
        return openWithDim(a, io, plan_dir, null);
    }

    pub fn openWithDim(a: std.mem.Allocator, io: std.Io, plan_dir: []const u8, expected_hidden_dim: ?usize) !Plan {
        const dir = try std.Io.Dir.cwd().openDir(io, plan_dir, .{});
        defer dir.close(io);
        const raw = dir.readFileAlloc(io, "windows.jsonl", a, .limited(256 << 20)) catch |err| switch (err) {
            error.FileNotFound => try dir.readFileAlloc(io, "calib/windows.jsonl", a, .limited(256 << 20)),
            else => return err,
        };
        defer a.free(raw);
        var windows: std.ArrayList(WindowMeta) = .empty;
        errdefer {
            for (windows.items) |w| a.free(w.id);
            windows.deinit(a);
        }
        var lines = std.mem.splitScalar(u8, raw, '\n');
        var total: usize = 0;

        while (lines.next()) |line| {
            if (std.mem.trim(u8, line, " \r\t").len == 0) continue;
            const parsed = std.json.parseFromSlice(std.json.Value, a, line, .{}) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidWindow;
            defer parsed.deinit();
            const row = parsed.value;
            if (row != .object) return error.InvalidWindow;
            const count = row.object.get("tokens") orelse return error.InvalidWindow;
            const legacy = row.object.get("id");
            const offset = row.object.get(if (legacy != null) "token_offset" else "offset") orelse return error.InvalidWindow;
            if (count != .integer or count.integer <= 0 or offset != .integer or offset.integer != total) return error.InvalidWindow;
            const length: usize = @intCast(count.integer);
            try windows.ensureUnusedCapacity(a, 1);
            const id = if (legacy) |v| blk: {
                if (v != .string or v.string.len == 0) return error.InvalidWindow;
                break :blk try a.dupe(u8, v.string);
            } else blk: {
                const prompt = row.object.get("prompt_index") orelse return error.InvalidWindow;
                if (prompt != .integer or prompt.integer < 0) return error.InvalidWindow;
                break :blk try std.fmt.allocPrint(a, "{d}", .{prompt.integer});
            };
            windows.appendAssumeCapacity(.{ .id = id, .tokens = length, .token_offset = total });
            total = try std.math.add(usize, total, length);
        }
        const meta = try readMeta(a, io, dir);
        if (meta.committed_windows) |cw| {
            if (cw == 0 or cw > windows.items.len) return error.InvalidWindow;
            for (windows.items[cw..]) |w| a.free(w.id);
            windows.shrinkRetainingCapacity(cw);
            total = 0;
            for (windows.items) |w| total = try std.math.add(usize, total, w.tokens);
        }
        if (meta.committed_tokens) |ct| {
            if (ct == 0 or total != ct) return error.InvalidWindow;
        }
        if (total == 0) return error.InvalidWindow;
        const tokens = try dir.openFile(io, "calib/tokens.bin", .{});
        errdefer tokens.close(io);
        const head = try dir.openFile(io, "calib/head-in.bf16", .{});
        errdefer head.close(io);
        const nbytes = try std.math.mul(usize, total, 4);
        if ((try tokens.stat(io)).size < nbytes) return error.FileTooShort;
        const size = (try head.stat(io)).size;
        const layout = meta.hidden_dim;
        if (layout != null and expected_hidden_dim != null and layout != expected_hidden_dim) return error.TuneHiddenDimMismatch;
        const hidden = layout orelse expected_hidden_dim orelse blk: {
            if (size % (total * 2) != 0) return error.InvalidLayout;
            break :blk size / (total * 2);
        };
        if (hidden == 0 or hidden > size / (total * 2)) return error.InvalidLayout;
        var sha = std.crypto.hash.sha2.Sha256.init(.{});
        var buf: [65536]u8 = undefined;
        var pos: usize = 0;
        while (pos < nbytes) {
            const part = buf[0..@min(buf.len, nbytes - pos)];
            try pack.readAllChunked(tokens, io, part, pos, buf.len);
            sha.update(part);
            pos += part.len;
        }
        // Capture identity covers only committed rows, followed by little-endian int64 lengths.
        for (windows.items) |w| sha.update(std.mem.asBytes(&w.tokens));
        const path = try a.dupe(u8, plan_dir);
        errdefer a.free(path);
        return .{ .allocator = a, .io = io, .tokens_file = tokens, .head = head, .windows = try windows.toOwnedSlice(a), .plan_dir = path, .hidden_dim = hidden, .digest = sha.finalResult() };
    }

    const CaptureMeta = struct {
        hidden_dim: ?usize = null,
        committed_windows: ?usize = null,
        committed_tokens: ?usize = null,
    };

    fn readMeta(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !CaptureMeta {
        const Layout = struct {
            hidden: ?usize = null,
            hidden_dim: ?usize = null,
            hidden_size: ?usize = null,
            dim: ?usize = null,
            shape: ?struct { dim: ?usize = null } = null,
        };
        const CalibMeta = struct {
            hidden: ?usize = null,
            hidden_dim: ?usize = null,
            hidden_size: ?usize = null,
            dim: ?usize = null,
            shape: ?struct { dim: ?usize = null } = null,
            windows: ?usize = null,
            tokens: ?usize = null,
        };
        var out: CaptureMeta = .{};
        for ([_][]const u8{ "calib/layout.json", "layout.json" }) |name| {
            const raw = dir.readFileAlloc(io, name, a, .limited(16 << 20)) catch |err| switch (err) {
                error.FileNotFound => continue,
                else => return err,
            };
            defer a.free(raw);
            const parsed = try std.json.parseFromSlice(Layout, a, raw, .{ .ignore_unknown_fields = true });
            defer parsed.deinit();
            const l = parsed.value;
            const dim = l.hidden orelse l.hidden_dim orelse l.hidden_size orelse l.dim orelse if (l.shape) |shape| shape.dim else null;
            if (dim) |d| {
                if (out.hidden_dim == null) out.hidden_dim = d;
            }
        }
        if (dir.readFileAlloc(io, "calib/calib_meta.json", a, .limited(16 << 20))) |raw| {
            defer a.free(raw);
            const parsed = try std.json.parseFromSlice(CalibMeta, a, raw, .{ .ignore_unknown_fields = true });
            defer parsed.deinit();
            const m = parsed.value;
            const dim = m.hidden orelse m.hidden_dim orelse m.hidden_size orelse m.dim orelse if (m.shape) |shape| shape.dim else null;
            if (dim) |d| {
                if (out.hidden_dim == null) out.hidden_dim = d;
            }
            out.committed_windows = m.windows;
            out.committed_tokens = m.tokens;
        } else |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        }
        return out;
    }

    pub fn deinit(self: *Plan) void {
        self.head.close(self.io);
        self.tokens_file.close(self.io);
        for (self.windows) |w| self.allocator.free(w.id);
        self.allocator.free(self.windows);
        self.allocator.free(self.plan_dir);
    }

    pub fn split(self: *const Plan, a: std.mem.Allocator, val_windows: usize) !struct { train: []usize, val: []usize } {
        if (val_windows == 0 or val_windows >= self.windows.len) return error.InvalidSplit;
        const train = try a.alloc(usize, self.windows.len - val_windows);
        errdefer a.free(train);
        const val = try a.alloc(usize, val_windows);
        for (train, 0..) |*x, i| x.* = i;
        for (val, train.len..) |*x, i| x.* = i;
        return .{ .train = train, .val = val };
    }

    fn shorter(self: *const Plan, x: usize, y: usize) bool {
        const tx = self.windows[x].tokens;
        const ty = self.windows[y].tokens;
        return if (tx != ty) tx < ty else x < y;
    }

    pub fn batches(self: *const Plan, a: std.mem.Allocator, indices: []const usize, batch_tokens: usize, seed: u64) ![][]usize {
        for (indices) |i| if (i >= self.windows.len) return error.InvalidBatch;
        const order = try a.dupe(usize, indices);
        defer a.free(order);
        std.mem.sortUnstable(usize, order, self, shorter);
        var rng = std.Random.DefaultPrng.init(seed);
        var out: std.ArrayList([]usize) = .empty;
        errdefer {
            for (out.items) |b| a.free(b);
            out.deinit(a);
        }
        var start: usize = 0;
        while (start < order.len) {
            const len = self.windows[order[start]].tokens;
            var end = start + 1;
            while (end < order.len and self.windows[order[end]].tokens == len) end += 1;
            rng.random().shuffle(usize, order[start..end]);
            const per = @max(1, batch_tokens / len);
            while (start < end) {
                const next = start + @min(end - start, per);
                try out.ensureUnusedCapacity(a, 1);
                out.appendAssumeCapacity(try a.dupe(usize, order[start..next]));
                start = next;
            }
        }
        rng.random().shuffle([]usize, out.items);
        return out.toOwnedSlice(a);
    }

    pub fn loadBatch(self: *const Plan, a: std.mem.Allocator, window_indices: []const usize) !types.OwnedBatch {
        var ids: []u32 = &.{};
        errdefer if (ids.len > 0) a.free(ids);
        var rows: []u16 = &.{};
        errdefer if (rows.len > 0) a.free(rows);
        const view = try self.loadBatchInto(a, window_indices, &ids, &rows);
        return .{ .tokens_owned = ids, .top_owned = rows, .view = view };
    }

    /// Loads a batch into caller-owned reusable buffers (growing only when capacity is exceeded).
    /// Thread-safe: uses positional reads (`pread`) on immutable file descriptors.
    pub fn loadBatchInto(
        self: *const Plan,
        a: std.mem.Allocator,
        window_indices: []const usize,
        tokens_buf: *[]u32,
        top_buf: *[]u16,
    ) !types.BatchView {
        if (window_indices.len == 0 or window_indices[0] >= self.windows.len) return error.InvalidBatch;
        const len = self.windows[window_indices[0]].tokens;
        for (window_indices) |i| if (i >= self.windows.len or self.windows[i].tokens != len) return error.InvalidBatch;
        const count = try std.math.mul(usize, len, window_indices.len);
        const top_len = try std.math.mul(usize, count, self.hidden_dim);
        if (tokens_buf.len < count) {
            const next = try a.alloc(u32, count);
            if (tokens_buf.len > 0) a.free(tokens_buf.*);
            tokens_buf.* = next;
        }
        if (top_buf.len < top_len) {
            const next = try a.alloc(u16, top_len);
            if (top_buf.len > 0) a.free(top_buf.*);
            top_buf.* = next;
        }
        const ids = tokens_buf.*[0..count];
        const rows = top_buf.*[0..top_len];
        for (window_indices, 0..) |i, j| {
            const off = self.windows[i].token_offset;
            try pack.readAllChunked(self.tokens_file, self.io, std.mem.sliceAsBytes(ids[j * len ..][0..len]), off * 4, pack.read_chunk);
            const width = len * self.hidden_dim;
            try pack.readAllChunked(self.head, self.io, std.mem.sliceAsBytes(rows[j * width ..][0..width]), off * self.hidden_dim * 2, pack.read_chunk);
        }
        return .{ .tokens = ids, .teacher_top_bf16 = rows, .seq_len = len, .batch_size = window_indices.len, .hidden_dim = self.hidden_dim };
    }

    pub fn loadBatchRagged(self: *const Plan, a: std.mem.Allocator, window_indices: []const usize) !types.OwnedBatch {
        var ids: []u32 = &.{};
        errdefer if (ids.len > 0) a.free(ids);
        var rows: []u16 = &.{};
        errdefer if (rows.len > 0) a.free(rows);
        var lens: []usize = &.{};
        errdefer if (lens.len > 0) a.free(lens);
        const view = try self.loadBatchIntoRagged(a, window_indices, &ids, &rows, &lens);
        return .{ .tokens_owned = ids, .top_owned = rows, .win_lens_owned = lens, .view = view };
    }

    /// Loads variable-length windows contiguously (zero padding) into reusable buffers.
    pub fn loadBatchIntoRagged(
        self: *const Plan,
        a: std.mem.Allocator,
        window_indices: []const usize,
        tokens_buf: *[]u32,
        top_buf: *[]u16,
        win_lens_buf: *[]usize,
    ) !types.BatchView {
        if (window_indices.len == 0) return error.InvalidBatch;
        var count: usize = 0;
        var max_len: usize = 0;
        var uniform = true;
        const first_len = if (window_indices[0] < self.windows.len) self.windows[window_indices[0]].tokens else return error.InvalidBatch;
        for (window_indices) |i| {
            if (i >= self.windows.len) return error.InvalidBatch;
            const wl = self.windows[i].tokens;
            if (wl == 0) return error.InvalidBatch;
            if (wl != first_len) uniform = false;
            if (wl > max_len) max_len = wl;
            count = try std.math.add(usize, count, wl);
        }
        const top_len = try std.math.mul(usize, count, self.hidden_dim);
        if (tokens_buf.len < count) {
            const next = try a.alloc(u32, count);
            if (tokens_buf.len > 0) a.free(tokens_buf.*);
            tokens_buf.* = next;
        }
        if (top_buf.len < top_len) {
            const next = try a.alloc(u16, top_len);
            if (top_buf.len > 0) a.free(top_buf.*);
            top_buf.* = next;
        }
        if (win_lens_buf.len < window_indices.len) {
            const next = try a.alloc(usize, window_indices.len);
            if (win_lens_buf.len > 0) a.free(win_lens_buf.*);
            win_lens_buf.* = next;
        }
        const ids = tokens_buf.*[0..count];
        const rows = top_buf.*[0..top_len];
        const lens = win_lens_buf.*[0..window_indices.len];
        var tok_off: usize = 0;
        for (window_indices, 0..) |i, j| {
            const wl = self.windows[i].tokens;
            lens[j] = wl;
            const off = self.windows[i].token_offset;
            try pack.readAllChunked(self.tokens_file, self.io, std.mem.sliceAsBytes(ids[tok_off..][0..wl]), off * 4, pack.read_chunk);
            const width = wl * self.hidden_dim;
            try pack.readAllChunked(self.head, self.io, std.mem.sliceAsBytes(rows[tok_off * self.hidden_dim ..][0..width]), off * self.hidden_dim * 2, pack.read_chunk);
            tok_off += wl;
        }
        return .{
            .tokens = ids,
            .teacher_top_bf16 = rows,
            .seq_len = if (uniform) first_len else max_len,
            .batch_size = window_indices.len,
            .hidden_dim = self.hidden_dim,
            .win_lens = if (uniform) &.{} else lens,
        };
    }

    pub fn planRef(self: *const Plan) types.PlanRef {
        return .{
            .ptr = self,
            .loadBatch = loadBatchErased,
            .loadBatchRagged = loadBatchRaggedErased,
            .windowCount = windowCountErased,
            .windowTokens = windowTokensErased,
        };
    }

    fn loadBatchRaggedErased(ptr: *const anyopaque, a: std.mem.Allocator, window_indices: []const usize) anyerror!types.OwnedBatch {
        const self: *const Plan = @ptrCast(@alignCast(ptr));
        return self.loadBatchRagged(a, window_indices);
    }

    fn loadBatchErased(ptr: *const anyopaque, a: std.mem.Allocator, window_indices: []const usize) anyerror!types.OwnedBatch {
        const self: *const Plan = @ptrCast(@alignCast(ptr));
        return self.loadBatch(a, window_indices);
    }

    fn windowCountErased(ptr: *const anyopaque) usize {
        const self: *const Plan = @ptrCast(@alignCast(ptr));
        return self.windows.len;
    }

    fn windowTokensErased(ptr: *const anyopaque, idx: usize) usize {
        const self: *const Plan = @ptrCast(@alignCast(ptr));
        return self.windows[idx].tokens;
    }
};

test "tune_host: plan committed digest, held-out tail, seeded length buckets and positional reads" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(path);
    try tmp.dir.createDir(t.io, "calib", .default_dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "windows.jsonl", .data =
        \\{"id":"a","tokens":2,"token_offset":0}
        \\{"id":"b","tokens":1,"token_offset":2}
        \\{"id":"c","tokens":2,"token_offset":3}
    });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/tokens.bin", .data = std.mem.sliceAsBytes(&[_]u32{ 1, 2, 3, 4, 5, 6 }) });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/head-in.bf16", .data = std.mem.sliceAsBytes(&[_]u16{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }) });
    var p = try Plan.open(a, t.io, path);
    defer p.deinit();
    try t.expectEqualStrings("7b275239562a2cef74746a8ba3dfa3ec0ffc8c623a57716cbf98a905e9ce27d4", &std.fmt.bytesToHex(p.digest, .lower));
    const s = try p.split(a, 1);
    defer a.free(s.train);
    defer a.free(s.val);
    try t.expectEqualSlices(usize, &.{ 0, 1 }, s.train);
    try t.expectEqualSlices(usize, &.{2}, s.val);
    try expectError(error.InvalidSplit, p.split(a, 0));
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const b = try p.batches(arena.allocator(), &.{ 0, 1, 2 }, 4, 42);
    const again = try p.batches(arena.allocator(), &.{ 0, 1, 2 }, 4, 42);
    try t.expectEqual(2, b.len);
    for (b, again) |x, y| {
        try t.expectEqualSlices(usize, x, y);
        for (x) |i| try t.expectEqual(p.windows[x[0]].tokens, p.windows[i].tokens);
    }
    const ref = p.planRef();
    var batch = try ref.loadBatch(ref.ptr, a, &.{ 2, 0 });
    defer batch.deinit(a);
    try t.expectEqualSlices(u32, &.{ 4, 5, 1, 2 }, batch.view.tokens);
    try t.expectEqualSlices(u16, &.{ 7, 8, 9, 10, 1, 2, 3, 4 }, batch.view.teacher_top_bf16);
    try expectError(error.InvalidBatch, p.loadBatch(a, &.{ 0, 1 }));
    const extra = try tmp.dir.openFile(t.io, "calib/head-in.bf16", .{ .mode = .read_write });
    defer extra.close(t.io);
    try extra.writePositionalAll(t.io, "tail", 20);
    var committed = try Plan.openWithDim(a, t.io, path, 2);
    defer committed.deinit();
    try t.expectEqual(2, committed.hidden_dim);
    try expectError(error.InvalidLayout, Plan.openWithDim(a, t.io, path, 3));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/layout.json", .data = "{\"hidden\":3}" });
    try expectError(error.InvalidLayout, Plan.open(a, t.io, path));
    for ([_][]const u8{ "[]", "{\"id\":\"a\",\"tokens\":\"2\",\"token_offset\":0}", "{\"id\":\"a\",\"tokens\":2,\"token_offset\":false}", "{\"id\":0,\"tokens\":2,\"token_offset\":0}", "{\"id\":\"a\",\"tokens\":2,\"token_offset\":1}" }) |bad| {
        try tmp.dir.writeFile(t.io, .{ .sub_path = "windows.jsonl", .data = bad });
        try expectError(error.InvalidWindow, Plan.open(a, t.io, path));
    }
}

test "tune_host: Mistral 5 calibration windows and dim ignore uncommitted rows" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(path);
    try tmp.dir.createDir(t.io, "calib", .default_dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/calib_meta.json", .data = "{\"shape\":{\"dim\":2}}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/tokens.bin", .data = std.mem.sliceAsBytes(&[_]u32{ 1, 2, 3 }) });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/head-in.bf16", .data = std.mem.sliceAsBytes(&[_]u16{ 1, 2, 3, 4, 5, 6 }) });
    for ([_][]const u8{ "calib/windows.jsonl", "windows.jsonl" }) |name| {
        try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data =
            \\{"prompt_index":7,"tokens":1,"offset":0}
            \\{"prompt_index":9,"tokens":1,"offset":1}
        });
        defer tmp.dir.deleteFile(t.io, name) catch {};
        var plan = try Plan.open(a, t.io, path);
        defer plan.deinit();
        try t.expectEqual(2, plan.hidden_dim);
        try t.expectEqualStrings("9", plan.windows[1].id);
        var batch = try plan.loadBatch(a, &.{1});
        defer batch.deinit(a);
        try t.expectEqualSlices(u32, &.{2}, batch.view.tokens);
        try t.expectEqualSlices(u16, &.{ 3, 4 }, batch.view.teacher_top_bf16);
        try expectError(error.TuneHiddenDimMismatch, Plan.openWithDim(a, t.io, path, 3));
    }
}

test "tune_host: Flash 422B plan dim=5120 and loadBatchInto buffer reuse" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(path);
    try tmp.dir.createDir(t.io, "calib", .default_dir);
    const dim: usize = 5120;
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/calib_meta.json", .data = "{\"shape\":{\"dim\":5120}}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/windows.jsonl", .data =
        \\{"prompt_index":0,"tokens":2,"offset":0}
        \\{"prompt_index":1,"tokens":2,"offset":2}
    });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/tokens.bin", .data = std.mem.sliceAsBytes(&[_]u32{ 101, 102, 201, 202 }) });
    const head_rows = try a.alloc(u16, 4 * dim);
    defer a.free(head_rows);
    for (head_rows, 0..) |*v, idx| v.* = @truncate(idx);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/head-in.bf16", .data = std.mem.sliceAsBytes(head_rows) });

    var plan = try Plan.openWithDim(a, t.io, path, dim);
    defer plan.deinit();
    try t.expectEqual(dim, plan.hidden_dim);
    if (Plan.openWithDim(a, t.io, path, 4096)) |_| return error.TestExpectedError else |err| try t.expectEqual(error.TuneHiddenDimMismatch, err);

    var tok_buf: []u32 = &.{};
    defer if (tok_buf.len > 0) a.free(tok_buf);
    var top_buf: []u16 = &.{};
    defer if (top_buf.len > 0) a.free(top_buf);

    const v0 = try plan.loadBatchInto(a, &.{ 0, 1 }, &tok_buf, &top_buf);
    try t.expectEqual(@as(usize, 2), v0.batch_size);
    try t.expectEqual(dim, v0.hidden_dim);
    try t.expectEqualSlices(u32, &.{ 101, 102, 201, 202 }, v0.tokens);
    try t.expectEqual(head_rows[3 * dim + 7], v0.teacher_top_bf16[3 * dim + 7]);

    const tok_ptr = tok_buf.ptr;
    const top_ptr = top_buf.ptr;
    const v1 = try plan.loadBatchInto(a, &.{1}, &tok_buf, &top_buf);
    // Smaller batch reuses existing buffers without reallocation.
    try t.expectEqual(tok_ptr, tok_buf.ptr);
    try t.expectEqual(top_ptr, top_buf.ptr);
    try t.expectEqualSlices(u32, &.{ 201, 202 }, v1.tokens);
    try t.expectEqual(head_rows[2 * dim + 5], v1.teacher_top_bf16[5]);
}

test "tune_host: Plan enforces calib_meta.json committed windows and tokens boundary" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(path);
    try tmp.dir.createDir(t.io, "calib", .default_dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/windows.jsonl", .data =
        \\{"prompt_index":0,"tokens":2,"offset":0}
        \\{"prompt_index":1,"tokens":1,"offset":2}
        \\{"prompt_index":2,"tokens":2,"offset":3}
    });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/tokens.bin", .data = std.mem.sliceAsBytes(&[_]u32{ 10, 11, 20, 30, 31 }) });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/head-in.bf16", .data = std.mem.sliceAsBytes(&[_]u16{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }) });
    // Committed prefix is 2 windows / 3 tokens; trailing uncommitted 3rd window must be ignored.
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/calib_meta.json", .data = "{\"shape\":{\"dim\":2},\"windows\":2,\"tokens\":3}" });
    var plan = try Plan.open(a, t.io, path);
    defer plan.deinit();
    try t.expectEqual(@as(usize, 2), plan.windows.len);
    try t.expectEqual(@as(usize, 2), plan.windows[0].tokens);
    try t.expectEqual(@as(usize, 1), plan.windows[1].tokens);
    // Inconsistent committed token count must be rejected.
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/calib_meta.json", .data = "{\"shape\":{\"dim\":2},\"windows\":2,\"tokens\":4}" });
    try expectError(error.InvalidWindow, Plan.open(a, t.io, path));
    // Committed window count exceeding windows.jsonl must be rejected.
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/calib_meta.json", .data = "{\"shape\":{\"dim\":2},\"windows\":4,\"tokens\":5}" });
    try expectError(error.InvalidWindow, Plan.open(a, t.io, path));
}

test "tune_host: Plan parses real DeepSeek layout.json with string tokens field" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(path);
    try tmp.dir.createDir(t.io, "calib", .default_dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "windows.jsonl", .data =
        \\{"id":"w0","tokens":2,"token_offset":0}
        \\{"id":"w1","tokens":1,"token_offset":2}
    });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/tokens.bin", .data = std.mem.sliceAsBytes(&[_]u32{ 10, 11, 20 }) });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/head-in.bf16", .data = std.mem.sliceAsBytes(&[_]u16{ 1, 2, 3, 4, 5, 6 }) });
    // Real DeepSeek layout.json has string "tokens" description (see src/dsv41/kld_capture.zig).
    try tmp.dir.writeFile(t.io, .{
        .sub_path = "calib/layout.json",
        .data = "{\"schema\":\"sushi-dsv41-calibration-v1\",\"layers\":2,\"hidden\":2,\"experts\":4,\"top_k\":2,\"tokens\":\"tokens.u32\"}",
    });
    var plan = try Plan.open(a, t.io, path);
    defer plan.deinit();
    try t.expectEqual(@as(usize, 2), plan.hidden_dim);
    try t.expectEqual(@as(usize, 2), plan.windows.len);
    try t.expectEqual(@as(usize, 2), plan.windows[0].tokens);
    try t.expectEqual(@as(usize, 1), plan.windows[1].tokens);
}
