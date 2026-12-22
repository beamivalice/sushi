const std = @import("std");
const io_util = @import("tensor_host").io_util;
const source = @import("../core/source.zig");
const pack = @import("../core/pack.zig");
const shard = @import("../core/shard.zig");
const expectError = @import("../core/test_expect.zig").expectError;

/// The engine's `NgramHash.vocab`/`offsets` are `[MAX_HEADS]i64`; a plan never exceeds them.
pub const max_ngram_heads: usize = 32;

pub const Spec = struct {
    layers: usize,
    experts: usize,
    ngram_vocab_base: u64 = 4000,
    ngram_heads: usize = 16,
    ngram_divisor: u64 = 128,
};

fn isPrime(v: u64) bool {
    if (v < 2) return false;
    var d: u64 = 2;
    while (d * d <= v) : (d += 1) if (v % d == 0) return false;
    return true;
}

fn nextPrime(after: u64) u64 {
    var p = after + 1;
    while (!isPrime(p)) p += 1;
    return p;
}

pub const NgramPlan = struct {
    vocab: [max_ngram_heads]i64 = @splat(0),
    offsets: [max_ngram_heads]i64 = @splat(0),
    len: usize = 0,
    vocab_base: u64 = 0,
    total_rows: u64 = 0,

    pub fn vocabSlice(self: *const NgramPlan) []const i64 {
        return self.vocab[0..self.len];
    }

    pub fn offsetsSlice(self: *const NgramPlan) []const i64 {
        return self.offsets[0..self.len];
    }
};

pub fn ngramPlan(spec: Spec) !NgramPlan {
    if (spec.ngram_heads == 0 or spec.ngram_heads > max_ngram_heads) return error.SliceConfigInvalid;
    if (spec.ngram_vocab_base < 2 or spec.ngram_vocab_base > std.math.maxInt(i64) or spec.ngram_divisor == 0) {
        return error.SliceConfigInvalid;
    }
    var plan = NgramPlan{ .len = spec.ngram_heads, .vocab_base = spec.ngram_vocab_base };
    var total: u64 = 0;
    var p = spec.ngram_vocab_base - 1;
    for (0..spec.ngram_heads) |i| {
        p = nextPrime(p);
        plan.vocab[i] = std.math.cast(i64, p) orelse return error.SliceConfigInvalid;
        plan.offsets[i] = std.math.cast(i64, total) orelse return error.SliceConfigInvalid;
        total = std.math.add(u64, total, p) catch return error.SliceConfigInvalid;
    }
    const blocks = std.math.divCeil(u64, total, spec.ngram_divisor) catch return error.SliceConfigInvalid;
    plan.total_rows = std.math.mul(u64, blocks, spec.ngram_divisor) catch return error.SliceConfigInvalid;
    return plan;
}

fn configU64(text: std.json.ObjectMap, key: []const u8) !?u64 {
    const v = text.get(key) orelse return null;
    if (v != .integer or v.integer < 0) return error.SliceConfigInvalid;
    return @intCast(v.integer);
}

/// A value the config must hold as an object; the caller reads `.object` off the returned value.
fn isJsonObject(v: std.json.Value) bool {
    return v == .object;
}

/// The source's `ngram_heads_offsets` length, when the config does not spell the geometry out.
fn sourceNgramHeads(src: *const source.SafetensorsSource) !?usize {
    var found: ?usize = null;
    var it = src.tensors.iterator();
    while (it.next()) |e| {
        if (!std.mem.endsWith(u8, e.key_ptr.*, "ngram_heads_offsets")) continue;
        const loc = e.value_ptr.*;
        if (!std.mem.eql(u8, loc.dtype, "I64") or loc.shape.len != 1) return error.SliceNgramShapeMismatch;
        if (found) |f| {
            if (f != loc.shape[0]) return error.SliceNgramShapeMismatch;
        }
        found = loc.shape[0];
    }
    return found;
}

/// The geometry the source checkpoint actually holds: its config wins over the caller's defaults, except
/// `ngram_vocab_base` is clamped to the caller's cap so shrinking large checkpoints still applies.
fn effectiveSpec(spec: Spec, text: std.json.ObjectMap, src: *const source.SafetensorsSource) !Spec {
    var out = spec;
    const ngram_size = try configU64(text, "ngram_size");
    const heads_per_ngram = try configU64(text, "heads_per_ngram");
    if (ngram_size != null or heads_per_ngram != null) {
        const size = ngram_size orelse return error.SliceConfigInvalid;
        const per = heads_per_ngram orelse return error.SliceConfigInvalid;
        if (size < 2 or per == 0) return error.SliceConfigInvalid;
        const heads = std.math.mul(u64, size - 1, per) catch return error.SliceConfigInvalid;
        out.ngram_heads = std.math.cast(usize, heads) orelse return error.SliceConfigInvalid;
    } else if (try sourceNgramHeads(src)) |heads| {
        out.ngram_heads = heads;
    }
    if (try configU64(text, "make_ngram_vocab_size_divisible_by")) |d| {
        if (d == 0) return error.SliceConfigInvalid;
        out.ngram_divisor = d;
    }
    if (try configU64(text, "ngram_vocab_size_base")) |b| {
        if (b < 2 or b > std.math.maxInt(i64)) return error.SliceConfigInvalid;
        out.ngram_vocab_base = @min(out.ngram_vocab_base, b);
    }
    return out;
}

const ngram_marker = ".ple.ple_embedding.ngram_embedding.shard_";

fn ngramShardIndex(key: []const u8) !?usize {
    const at = std.mem.indexOf(u8, key, ngram_marker) orelse return null;
    const suffix = ".weight";
    if (!std.mem.endsWith(u8, key, suffix)) return error.SliceNgramShapeMismatch;
    const digits = key[at + ngram_marker.len .. key.len - suffix.len];
    if (digits.len == 0) return error.SliceNgramShapeMismatch;
    return std.fmt.parseInt(usize, digits, 10) catch error.SliceNgramShapeMismatch;
}

const NgramShard = struct {
    key: []const u8,
    prefix: []const u8,
    index: usize,
    rows: usize,
    dim: usize,
};

/// The PLE layer a `ngram_embedding.shard_*` key belongs to (`model.language_model.layers.L.ple...`).
fn ngramLayer(prefix: []const u8) !usize {
    const marker = "model.language_model.layers.";
    if (!std.mem.startsWith(u8, prefix, marker)) return error.SliceNgramShapeMismatch;
    const rest = prefix[marker.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return error.SliceNgramShapeMismatch;
    return std.fmt.parseInt(usize, rest[0..dot], 10) catch error.SliceNgramShapeMismatch;
}

/// Every `ngram_embedding.shard_*` tensor of a kept PLE layer, in shard order, with the geometry the engine's
/// reader requires: contiguous shards of equal BF16 `[rows, dim]` rows of one table.
fn collectNgramShards(allocator: std.mem.Allocator, src: *const source.SafetensorsSource, layers: usize) ![]NgramShard {
    var shards = std.ArrayList(NgramShard).empty;
    errdefer shards.deinit(allocator);
    var it = src.tensors.iterator();
    while (it.next()) |e| {
        if (!keepKey(e.key_ptr.*, layers)) continue;
        const index = (try ngramShardIndex(e.key_ptr.*)) orelse continue;
        const at = std.mem.indexOf(u8, e.key_ptr.*, ngram_marker).?;
        const prefix = e.key_ptr.*[0 .. at + ngram_marker.len];
        if (try ngramLayer(prefix) >= layers) continue;
        const loc = e.value_ptr.*;
        if (!std.mem.eql(u8, loc.dtype, "BF16") or loc.shape.len != 2) return error.SliceNgramShapeMismatch;
        const rows = loc.shape[0];
        const dim = loc.shape[1];
        if (rows == 0 or dim == 0) return error.SliceNgramShapeMismatch;
        const row_bytes = std.math.mul(u64, @intCast(dim), 2) catch return error.SliceNgramShapeMismatch;
        const expected_bytes = std.math.mul(u64, @intCast(rows), row_bytes) catch return error.SliceNgramShapeMismatch;
        if (loc.end < loc.start or loc.end - loc.start != expected_bytes) return error.SliceNgramShapeMismatch;
        _ = std.math.cast(usize, row_bytes) orelse return error.SliceNgramShapeMismatch;
        try shards.append(allocator, .{
            .key = e.key_ptr.*,
            .prefix = prefix,
            .index = index,
            .rows = rows,
            .dim = dim,
        });
    }
    std.mem.sortUnstable(NgramShard, shards.items, {}, struct {
        fn lt(_: void, a: NgramShard, b: NgramShard) bool {
            return a.index < b.index;
        }
    }.lt);
    var bytes_total: u64 = 0;
    for (shards.items, 0..) |s, i| {
        if (s.index != i or s.rows == 0 or s.dim == 0) return error.SliceNgramShapeMismatch;
        if (s.rows != shards.items[0].rows or s.dim != shards.items[0].dim) return error.SliceNgramShapeMismatch;
        if (!std.mem.eql(u8, s.prefix, shards.items[0].prefix)) return error.SliceNgramShapeMismatch;
        const row_bytes = std.math.mul(u64, @intCast(s.dim), 2) catch return error.SliceNgramShapeMismatch;
        const shard_bytes = std.math.mul(u64, @intCast(s.rows), row_bytes) catch return error.SliceNgramShapeMismatch;
        bytes_total = std.math.add(u64, bytes_total, shard_bytes) catch return error.SliceNgramShapeMismatch;
    }
    return shards.toOwnedSlice(allocator);
}

const NgramLayout = struct { rows: usize, count: usize };

/// The output shard layout: the source's own shards when the plan keeps every row, else an even split, else one shard.
fn ngramLayout(plan: NgramPlan, shards: []const NgramShard) !NgramLayout {
    var source_rows: u64 = 0;
    for (shards) |s| source_rows = std.math.add(u64, source_rows, @intCast(s.rows)) catch return error.SliceNgramShapeMismatch;
    if (source_rows < plan.total_rows) return error.SliceNgramShapeMismatch;
    if (plan.total_rows == source_rows) return .{ .rows = shards[0].rows, .count = shards.len };
    if (plan.total_rows % shards.len == 0) {
        const rows = std.math.cast(usize, plan.total_rows / shards.len) orelse return error.SliceNgramShapeMismatch;
        return .{ .rows = rows, .count = shards.len };
    }
    const rows = std.math.cast(usize, plan.total_rows) orelse return error.SliceNgramShapeMismatch;
    return .{ .rows = rows, .count = 1 };
}

/// Reads the source's n-gram rows in order, crossing shard boundaries as it goes.
const NgramCursor = struct {
    src: *const source.SafetensorsSource,
    shards: []const NgramShard,
    shard: usize = 0,
    row: usize = 0,

    fn read(self: *NgramCursor, dst: []u8, rows: usize, row_bytes: usize) !void {
        var done: usize = 0;
        while (done < rows) {
            while (self.shard < self.shards.len and self.row == self.shards[self.shard].rows) {
                self.shard += 1;
                self.row = 0;
            }
            if (self.shard == self.shards.len) return error.SliceNgramShapeMismatch;
            const take = @min(rows - done, self.shards[self.shard].rows - self.row);
            const loc = self.src.tensors.get(self.shards[self.shard].key).?;
            const rel_offset = std.math.mul(u64, @intCast(self.row), @intCast(row_bytes)) catch return error.SliceNgramShapeMismatch;
            try self.src.readRange(loc, rel_offset, dst[done * row_bytes ..][0 .. take * row_bytes]);
            self.row += take;
            done += take;
        }
    }
};

/// Streams one output n-gram shard: the header declares exactly `rows * dim * 2` payload bytes, and the rows are
/// written chunk by chunk so a table larger than RAM never lands in the builder.
fn writeNgramShardFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    out: std.Io.Dir,
    file_name: []const u8,
    key: []const u8,
    rows: usize,
    dim: usize,
    cursor: *NgramCursor,
    chunk_rows: usize,
    buf: []u8,
) !void {
    const row_bytes = std.math.mul(usize, dim, 2) catch return error.SliceNgramShapeMismatch;
    const payload_bytes = std.math.mul(u64, @intCast(rows), @intCast(row_bytes)) catch return error.SliceNgramShapeMismatch;
    var head = std.ArrayList(u8).empty;
    defer head.deinit(allocator);
    try head.appendSlice(allocator, "{\"__metadata__\":{\"format\":\"pt\"}");
    try head.print(allocator, ",{f}:{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}", .{ std.json.fmt(key, .{}), rows, dim, payload_bytes });
    try head.append(allocator, '}');
    while (head.items.len % 8 != 0) try head.append(allocator, ' ');
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, head.items.len, .little);

    var tmp_buf: [160]u8 = undefined;
    const tmp_name = try std.fmt.bufPrint(&tmp_buf, ".{s}.tmp", .{file_name});
    var file = try out.createFile(io, tmp_name, .{});
    errdefer out.deleteFile(io, tmp_name) catch {};
    {
        defer file.close(io);
        try file.writeStreamingAll(io, &len_buf);
        try file.writeStreamingAll(io, head.items);
        var done: usize = 0;
        while (done < rows) {
            const take = @min(rows - done, chunk_rows);
            try cursor.read(buf[0 .. take * row_bytes], take, row_bytes);
            try pack.writeAllChunked(file, io, buf[0 .. take * row_bytes]);
            done += take;
        }
        try shard.fullSync(file.handle);
    }
    try out.rename(tmp_name, out, file_name, io);
    try shard.fullSyncDir(out);
}

/// Writes the plan's n-gram table from the source's shards, keeping the source's shard layout when it fits.
/// Returns the number of output n-gram shards written.
fn writeNgramShards(
    allocator: std.mem.Allocator,
    io: std.Io,
    out: std.Io.Dir,
    src: *const source.SafetensorsSource,
    shards: []const NgramShard,
    plan: NgramPlan,
    layout: NgramLayout,
    shard_no: *usize,
    entries: *std.ArrayList(pack.IndexEntry),
) !usize {
    const dim = shards[0].dim;
    const row_bytes = std.math.mul(usize, dim, 2) catch return error.SliceNgramShapeMismatch;
    const prefix = shards[0].prefix;
    const chunk_rows = @max(@as(usize, 1), (64 << 20) / row_bytes);
    const buf_bytes = std.math.mul(usize, @min(layout.rows, chunk_rows), row_bytes) catch return error.SliceNgramShapeMismatch;
    const buf = try allocator.alloc(u8, buf_bytes);
    defer allocator.free(buf);
    var cursor = NgramCursor{ .src = src, .shards = shards };
    var remaining = plan.total_rows;
    var out_idx: usize = 0;
    while (remaining > 0) : (out_idx += 1) {
        const rows: usize = @intCast(@min(remaining, @as(u64, layout.rows)));
        const key = try std.fmt.allocPrint(allocator, "{s}{d}.weight", .{ prefix, out_idx });
        defer allocator.free(key);
        var file_buf: [64]u8 = undefined;
        const file = try std.fmt.bufPrint(&file_buf, "model-{d:0>5}.safetensors", .{shard_no.*});
        try writeNgramShardFile(allocator, io, out, file, key, rows, dim, &cursor, chunk_rows, buf);
        try entries.ensureUnusedCapacity(allocator, 1);
        const owned_key = try allocator.dupe(u8, key);
        const owned_file = allocator.dupe(u8, file) catch |err| {
            allocator.free(owned_key);
            return err;
        };
        entries.appendAssumeCapacity(.{ .tensor = owned_key, .file = owned_file });
        shard_no.* += 1;
        remaining -= @as(u64, rows);
    }
    return out_idx;
}

fn flushShard(
    allocator: std.mem.Allocator,
    io: std.Io,
    builder: *pack.ShardBuilder,
    names: *std.ArrayList([]u8),
    shard_no: *usize,
    entries: *std.ArrayList(pack.IndexEntry),
    out: std.Io.Dir,
) !void {
    var file_buf: [64]u8 = undefined;
    const file = try std.fmt.bufPrint(&file_buf, "model-{d:0>5}.safetensors", .{shard_no.*});
    try builder.flush(io, out, file, &.{.{ "format", "pt" }});
    try entries.ensureUnusedCapacity(allocator, names.items.len);
    while (names.pop()) |n| {
        const owned_file = allocator.dupe(u8, file) catch |err| {
            allocator.free(n);
            return err;
        };
        entries.appendAssumeCapacity(.{ .tensor = n, .file = owned_file });
    }
    shard_no.* += 1;
}

fn keepKey(key: []const u8, layers: usize) bool {
    if (std.mem.startsWith(u8, key, "mtp.") or std.mem.startsWith(u8, key, "model.visual.")) return false;
    const marker = "model.language_model.layers.";
    if (!std.mem.startsWith(u8, key, marker)) return true;
    const rest = key[marker.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    const idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch return false;
    return idx < layers;
}

pub fn sliceQwen(allocator: std.mem.Allocator, io: std.Io, src_dir: std.Io.Dir, src: *const source.SafetensorsSource, out: std.Io.Dir, spec: Spec) !void {
    const cfg_raw = try src_dir.readFileAlloc(io, "config.json", allocator, .limited(16 << 20));
    defer allocator.free(cfg_raw);
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var parsed = std.json.parseFromSlice(std.json.Value, a, cfg_raw, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.SliceConfigInvalid,
    };
    defer parsed.deinit();
    if (!isJsonObject(parsed.value)) return error.SliceConfigInvalid;
    var root = parsed.value.object;
    const text_config = root.get("text_config");
    if (text_config) |tc| if (!isJsonObject(tc)) return error.SliceConfigInvalid;
    var text = if (text_config) |tc| tc.object else root;
    const plan = try ngramPlan(try effectiveSpec(spec, text, src));

    // Validate all config mutations upfront so invalid configs never leave partial shards/index in `out`.
    const layers_i64 = std.math.cast(i64, spec.layers) orelse return error.SliceConfigInvalid;
    const experts_i64 = std.math.cast(i64, spec.experts) orelse return error.SliceConfigInvalid;
    const vocab_base_i64 = std.math.cast(i64, plan.vocab_base) orelse return error.SliceConfigInvalid;
    const layer_types = text.get("layer_types") orelse return error.SliceConfigInvalid;
    if (layer_types != .array or layer_types.array.items.len < spec.layers) return error.SliceConfigInvalid;
    var kinds = std.json.Array.init(a);
    try kinds.appendSlice(layer_types.array.items[0..spec.layers]);
    var ple_ids: ?std.json.Array = null;
    if (text.get("ple_layer_ids")) |ple| {
        if (ple != .array) return error.SliceConfigInvalid;
        var ids = std.json.Array.init(a);
        for (ple.array.items) |id| {
            if (id != .integer) return error.SliceConfigInvalid;
            if (id.integer >= 1 and id.integer <= layers_i64) try ids.append(id);
        }
        ple_ids = ids;
    }

    const ngram_shards = try collectNgramShards(allocator, src, spec.layers);
    defer allocator.free(ngram_shards);
    const ngram_layout: ?NgramLayout = if (ngram_shards.len > 0) try ngramLayout(plan, ngram_shards) else null;
    if (ngram_layout) |layout| {
        _ = std.math.cast(i64, layout.count) orelse return error.SliceConfigInvalid;
    }

    var keys = std.ArrayList([]const u8).empty;
    defer keys.deinit(allocator);
    var it = src.tensors.keyIterator();
    while (it.next()) |k| if (keepKey(k.*, spec.layers)) try keys.append(allocator, k.*);
    std.mem.sortUnstable([]const u8, keys.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);

    var builder = pack.ShardBuilder.init(allocator);
    defer builder.deinit();
    var names = std.ArrayList([]u8).empty;
    defer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }
    var entries = std.ArrayList(pack.IndexEntry).empty;
    defer {
        for (entries.items) |e| {
            allocator.free(e.tensor);
            allocator.free(e.file);
        }
        entries.deinit(allocator);
    }
    var shard_no: usize = 0;

    const n_out_shards: usize = if (ngram_layout) |layout|
        try writeNgramShards(allocator, io, out, src, ngram_shards, plan, layout, &shard_no, &entries)
    else
        0;

    for (keys.items) |key| {
        if (try ngramShardIndex(key) != null) continue;
        const loc = src.tensors.get(key).?;
        if (loc.end < loc.start) return error.SliceShapeMismatch;
        var shape = try allocator.dupe(usize, loc.shape);
        defer allocator.free(shape);
        var nbytes: usize = std.math.cast(usize, loc.end - loc.start) orelse return error.SliceShapeMismatch;
        var override: ?[]u8 = null;
        defer if (override) |o| allocator.free(o);
        if (std.mem.indexOf(u8, key, ".mlp.experts.") != null or std.mem.endsWith(u8, key, ".mlp.gate.weight")) {
            if (shape.len < 2 or shape[0] == 0 or shape[0] < spec.experts or nbytes % shape[0] != 0) return error.SliceShapeMismatch;
            const per = nbytes / shape[0];
            shape[0] = spec.experts;
            nbytes = per * spec.experts;
        } else if (std.mem.endsWith(u8, key, "ngram_heads_offsets") or std.mem.endsWith(u8, key, "ngram_heads_vocab_sizes")) {
            const values = if (std.mem.endsWith(u8, key, "offsets")) plan.offsetsSlice() else plan.vocabSlice();
            if (!std.mem.eql(u8, loc.dtype, "I64") or shape.len != 1 or shape[0] != plan.len) return error.SliceNgramShapeMismatch;
            override = try allocator.dupe(u8, std.mem.sliceAsBytes(values));
            nbytes = override.?.len;
        }
        const raw = try allocator.alloc(u8, nbytes);
        defer allocator.free(raw);
        if (override) |o| @memcpy(raw, o) else try src.readRange(loc, 0, raw);
        try builder.add(key, loc.dtype, shape, raw);
        try names.ensureUnusedCapacity(allocator, 1);
        names.appendAssumeCapacity(try allocator.dupe(u8, key));
        if (builder.size() >= (1 << 30)) try flushShard(allocator, io, &builder, &names, &shard_no, &entries, out);
    }
    if (builder.count != 0) try flushShard(allocator, io, &builder, &names, &shard_no, &entries, out);

    var owned = std.ArrayList(pack.IndexEntry).empty;
    defer owned.deinit(allocator);
    try owned.appendSlice(allocator, entries.items);
    const index = try pack.buildIndex(allocator, owned.items, 0);
    defer allocator.free(index);
    try shard.writeAtomicSynced(io, out, "model.safetensors.index.json", index);

    try text.put(a, "num_hidden_layers", .{ .integer = layers_i64 });
    try text.put(a, "num_experts", .{ .integer = experts_i64 });
    try text.put(a, "mtp_num_hidden_layers", .{ .integer = 0 });
    try text.put(a, "ngram_vocab_size_base", .{ .integer = vocab_base_i64 });
    try text.put(a, "layer_types", .{ .array = kinds });
    if (ple_ids) |ids| try text.put(a, "ple_layer_ids", .{ .array = ids });
    if (n_out_shards > 0 and text.get("split_ngram_parts") != null) {
        const parts_i64 = std.math.cast(i64, n_out_shards) orelse return error.SliceConfigInvalid;
        try text.put(a, "split_ngram_parts", .{ .integer = parts_i64 });
    }
    _ = text.orderedRemove("mtp");
    if (text_config != null) {
        try root.put(a, "text_config", .{ .object = text });
        try root.put(a, "language_model_only", .{ .bool = true });
    } else {
        root = text;
    }
    const cfg_out = try std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = root }, .{ .whitespace = .indent_2 });
    defer allocator.free(cfg_out);
    try shard.writeAtomicSynced(io, out, "config.json", cfg_out);
    _ = try pack.copySidecars(allocator, io, src_dir, out);
}

fn envText(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    const text = std.mem.span(raw);
    return if (text.len == 0) null else text;
}

fn envCount(name: [*:0]const u8, default: usize) usize {
    const text = envText(name) orelse return default;
    return std.fmt.parseInt(usize, text, 10) catch default;
}

test "slice (real Qwen checkpoint, SUSHI_ENCODER_REAL_MODEL=1, SUSHI_MODELS_DIR and ENCODER_SLICE_OUT): writes a layers-by-experts slice for conversion runs" {
    const t = std.testing;
    const io = t.io;
    if (envText("SUSHI_ENCODER_REAL_MODEL") == null) return error.SkipZigTest;
    const out_path = envText("ENCODER_SLICE_OUT") orelse return error.SkipZigTest;
    const models = envText("SUSHI_MODELS_DIR") orelse return error.SkipZigTest;
    if (!std.fs.path.isAbsolute(models) or !std.fs.path.isAbsolute(out_path)) return error.SkipZigTest;
    const layers = envCount("ENCODER_SLICE_LAYERS", 3);
    const experts = envCount("ENCODER_SLICE_EXPERTS", 64);

    const src_path = try std.fmt.allocPrint(t.allocator, "{s}/Qwen/Qwen3.8-Flash-Next", .{models});
    defer t.allocator.free(src_path);
    var real = std.Io.Dir.cwd().openDir(io, src_path, .{ .iterate = true }) catch return error.SkipZigTest;
    defer real.close(io);
    var real_src = try source.SafetensorsSource.open(t.allocator, io, real);
    defer real_src.deinit();
    const cwd = std.Io.Dir.cwd();
    try io_util.makeDirPath(io, out_path);
    var out = try cwd.openDir(io, out_path, .{ .iterate = true });
    defer out.close(io);
    try sliceQwen(t.allocator, io, real, &real_src, out, .{ .layers = layers, .experts = experts });

    var made = try source.SafetensorsSource.open(t.allocator, io, out);
    defer made.deinit();
    var key: [128]u8 = undefined;
    const gate_up = made.tensors.get(try std.fmt.bufPrint(&key, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{layers - 1})).?;
    try t.expectEqual(experts, gate_up.shape[0]);
    try t.expect(!made.tensors.contains(try std.fmt.bufPrint(&key, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{layers})));
}

const TestTensor = struct { name: []const u8, dtype: []const u8, shape: []const usize };

fn writeTestSource(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, cfg: []const u8, specs: []const TestTensor) !void {
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });
    var b = pack.ShardBuilder.init(allocator);
    defer b.deinit();
    for (specs, 0..) |spec, i| {
        var n: usize = 1;
        for (spec.shape) |d| n *= d;
        const elem: usize = if (std.mem.eql(u8, spec.dtype, "BF16")) 2 else 8;
        const bytes = try allocator.alloc(u8, n * elem);
        defer allocator.free(bytes);
        for (0..n) |j| {
            const v: u64 = @intCast(i * 1000 + j);
            if (elem == 2) {
                std.mem.writeInt(u16, bytes[j * 2 ..][0..2], @as(u16, @truncate(v)), .little);
            } else {
                std.mem.writeInt(u64, bytes[j * 8 ..][0..8], v, .little);
            }
        }
        try b.add(spec.name, spec.dtype, spec.shape, bytes);
    }
    try b.flush(io, dir, "model.safetensors", &.{});
}

const tiny_ngram_cfg =
    \\{"model_type":"qwen4_exp","text_config":{"model_type":"qwen4_exp_text","num_hidden_layers":4,"num_experts":2,"hidden_size":64,"moe_intermediate_size":64,"layer_types":["full_attention","linear_attention","full_attention","linear_attention"],"ple_layer_ids":[1,2,5],"ngram_size":3,"heads_per_ngram":2,"ngram_vocab_size_base":8,"make_ngram_vocab_size_divisible_by":4}}
;

const ngram_key0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
const ngram_key1 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight";

fn tinyNgramSpecs(shape: *const [2]usize) [7]TestTensor {
    return .{
        .{ .name = ngram_key0, .dtype = "BF16", .shape = shape },
        .{ .name = ngram_key1, .dtype = "BF16", .shape = shape },
        .{ .name = "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", .dtype = "I64", .shape = &.{4} },
        .{ .name = "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", .dtype = "I64", .shape = &.{4} },
        .{ .name = "model.language_model.layers.0.mlp.gate.weight", .dtype = "BF16", .shape = &.{ 2, 64 } },
        .{ .name = "model.language_model.layers.0.mlp.experts.gate_up_proj", .dtype = "BF16", .shape = &.{ 2, 128, 64 } },
        .{ .name = "model.language_model.layers.1.mlp.experts.gate_up_proj", .dtype = "BF16", .shape = &.{ 2, 128, 64 } },
    };
}

test "slice: the source config's n-gram geometry drives the plan and multi-shard tables are kept" {
    const t = std.testing;
    const io = t.io;
    const plan = try ngramPlan(.{ .layers = 2, .experts = 2, .ngram_heads = 4, .ngram_vocab_base = 8, .ngram_divisor = 4 });
    try t.expectEqual(@as(usize, 4), plan.len);
    try t.expectEqual(@as(u64, 60), plan.total_rows);
    try t.expectEqualSlices(i64, &.{ 11, 13, 17, 19 }, plan.vocabSlice());
    try t.expectEqualSlices(i64, &.{ 0, 11, 24, 41 }, plan.offsetsSlice());

    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    const specs = tinyNgramSpecs(&.{ 32, 8 });
    try writeTestSource(t.allocator, io, src_dir.dir, tiny_ngram_cfg, &specs);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();
    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();
    try sliceQwen(t.allocator, io, src_dir.dir, &src, out_dir.dir, .{ .layers = 2, .experts = 2 });

    var made = try source.SafetensorsSource.open(t.allocator, io, out_dir.dir);
    defer made.deinit();
    const loc0 = made.tensors.get(ngram_key0).?;
    const loc1 = made.tensors.get(ngram_key1).?;
    try t.expectEqualSlices(usize, &.{ 30, 8 }, loc0.shape);
    try t.expectEqualSlices(usize, &.{ 30, 8 }, loc1.shape);
    const got = try t.allocator.alloc(u8, loc0.end - loc0.start);
    defer t.allocator.free(got);
    try made.readRange(loc0, 0, got);
    const want = try t.allocator.alloc(u8, 30 * 8 * 2);
    defer t.allocator.free(want);
    try src.readRange(src.tensors.get(ngram_key0).?, 0, want);
    try t.expectEqualSlices(u8, want, got);

    // shard_1 crosses the source boundary: source shard_0 rows 30..32 then source shard_1 rows 0..28.
    const got1 = try t.allocator.alloc(u8, loc1.end - loc1.start);
    defer t.allocator.free(got1);
    try made.readRange(loc1, 0, got1);
    const want1 = try t.allocator.alloc(u8, 30 * 8 * 2);
    defer t.allocator.free(want1);
    try src.readRange(src.tensors.get(ngram_key0).?, 30 * 8 * 2, want1[0 .. 2 * 8 * 2]);
    try src.readRange(src.tensors.get(ngram_key1).?, 0, want1[2 * 8 * 2 ..]);
    try t.expectEqualSlices(u8, want1, got1);

    const off = made.tensors.get("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets").?;
    try t.expectEqualSlices(usize, &.{4}, off.shape);
    const off_raw = try t.allocator.alloc(u8, off.end - off.start);
    defer t.allocator.free(off_raw);
    try made.readRange(off, 0, off_raw);
    var off_vals: [4]i64 = undefined;
    for (&off_vals, 0..) |*v, i| v.* = std.mem.readInt(i64, off_raw[i * 8 ..][0..8], .little);
    try t.expectEqualSlices(i64, &.{ 0, 11, 24, 41 }, &off_vals);

    const cfg_raw = try out_dir.dir.readFileAlloc(io, "config.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(cfg_raw);
    const cfg = try std.json.parseFromSlice(std.json.Value, t.allocator, cfg_raw, .{});
    defer cfg.deinit();
    const text = cfg.value.object.get("text_config").?.object;
    try t.expectEqual(@as(i64, 2), text.get("num_hidden_layers").?.integer);
    try t.expectEqual(@as(i64, 8), text.get("ngram_vocab_size_base").?.integer);
    try t.expectEqual(@as(usize, 2), text.get("layer_types").?.array.items.len);
    const ple = text.get("ple_layer_ids").?.array.items;
    try t.expectEqual(@as(usize, 2), ple.len);
    try t.expectEqual(@as(i64, 1), ple[0].integer);
    try t.expectEqual(@as(i64, 2), ple[1].integer);
}

test "slice: ple_layer_ids are filtered to the kept layers and layer_types are validated" {
    const t = std.testing;
    const io = t.io;
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    const specs = tinyNgramSpecs(&.{ 32, 8 });
    try writeTestSource(t.allocator, io, src_dir.dir, tiny_ngram_cfg, &specs);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();

    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();
    try sliceQwen(t.allocator, io, src_dir.dir, &src, out_dir.dir, .{ .layers = 2, .experts = 2 });
    const cfg_raw = try out_dir.dir.readFileAlloc(io, "config.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(cfg_raw);
    const cfg = try std.json.parseFromSlice(std.json.Value, t.allocator, cfg_raw, .{});
    defer cfg.deinit();
    const text = cfg.value.object.get("text_config").?.object;
    try t.expectEqual(@as(usize, 2), text.get("ple_layer_ids").?.array.items.len);

    // `[3]` sliced to two layers leaves no PLE layer.
    const only_three = try std.mem.replaceOwned(u8, t.allocator, tiny_ngram_cfg, "\"ple_layer_ids\":[1,2,5]", "\"ple_layer_ids\":[3]");
    defer t.allocator.free(only_three);
    var src3_dir = t.tmpDir(.{});
    defer src3_dir.cleanup();
    try writeTestSource(t.allocator, io, src3_dir.dir, only_three, &specs);
    var src3 = try source.SafetensorsSource.open(t.allocator, io, src3_dir.dir);
    defer src3.deinit();
    var out3_dir = t.tmpDir(.{});
    defer out3_dir.cleanup();
    try sliceQwen(t.allocator, io, src3_dir.dir, &src3, out3_dir.dir, .{ .layers = 2, .experts = 2 });
    const cfg3_raw = try out3_dir.dir.readFileAlloc(io, "config.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(cfg3_raw);
    const cfg3 = try std.json.parseFromSlice(std.json.Value, t.allocator, cfg3_raw, .{});
    defer cfg3.deinit();
    try t.expectEqual(@as(usize, 0), cfg3.value.object.get("text_config").?.object.get("ple_layer_ids").?.array.items.len);

    // A layer_types list shorter than the slice is refused.
    const short_types = try std.mem.replaceOwned(u8, t.allocator, tiny_ngram_cfg, "\"layer_types\":[\"full_attention\",\"linear_attention\",\"full_attention\",\"linear_attention\"]", "\"layer_types\":[\"full_attention\",\"linear_attention\"]");
    defer t.allocator.free(short_types);
    var src2_dir = t.tmpDir(.{});
    defer src2_dir.cleanup();
    try writeTestSource(t.allocator, io, src2_dir.dir, short_types, &specs);
    var src2 = try source.SafetensorsSource.open(t.allocator, io, src2_dir.dir);
    defer src2.deinit();
    var out2_dir = t.tmpDir(.{ .iterate = true });
    defer out2_dir.cleanup();
    try expectError(error.SliceConfigInvalid, sliceQwen(t.allocator, io, src2_dir.dir, &src2, out2_dir.dir, .{ .layers = 3, .experts = 2 }));
    var out2_it = out2_dir.dir.iterate();
    try t.expect((try out2_it.next(io)) == null);

    // A config without layer_types is refused without leaving partial files behind.
    const no_types = try std.mem.replaceOwned(u8, t.allocator, tiny_ngram_cfg, "\"layer_types\":[\"full_attention\",\"linear_attention\",\"full_attention\",\"linear_attention\"],", "");
    defer t.allocator.free(no_types);
    var src4_dir = t.tmpDir(.{});
    defer src4_dir.cleanup();
    try writeTestSource(t.allocator, io, src4_dir.dir, no_types, &specs);
    var src4 = try source.SafetensorsSource.open(t.allocator, io, src4_dir.dir);
    defer src4.deinit();
    var out4_dir = t.tmpDir(.{ .iterate = true });
    defer out4_dir.cleanup();
    try expectError(error.SliceConfigInvalid, sliceQwen(t.allocator, io, src4_dir.dir, &src4, out4_dir.dir, .{ .layers = 2, .experts = 2 }));
    var out4_it = out4_dir.dir.iterate();
    try t.expect((try out4_it.next(io)) == null);
}

test "slice: a source n-gram table shorter than the plan is refused cleanly" {
    const t = std.testing;
    const io = t.io;
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    // The plan needs 60 rows (four heads, base 8, divisor 4); the source holds 16 + 16.
    const specs = tinyNgramSpecs(&.{ 16, 8 });
    try writeTestSource(t.allocator, io, src_dir.dir, tiny_ngram_cfg, &specs);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();
    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();
    try expectError(error.SliceNgramShapeMismatch, sliceQwen(t.allocator, io, src_dir.dir, &src, out_dir.dir, .{ .layers = 2, .experts = 2 }));
}

test "slice: ngramPlan refuses geometry the engine cannot hold" {
    try expectError(error.SliceConfigInvalid, ngramPlan(.{ .layers = 1, .experts = 1, .ngram_heads = 0 }));
    try expectError(error.SliceConfigInvalid, ngramPlan(.{ .layers = 1, .experts = 1, .ngram_heads = max_ngram_heads + 1 }));
    try expectError(error.SliceConfigInvalid, ngramPlan(.{ .layers = 1, .experts = 1, .ngram_vocab_base = 1 }));
    try expectError(error.SliceConfigInvalid, ngramPlan(.{ .layers = 1, .experts = 1, .ngram_divisor = 0 }));
}

test "slice: a zero-width n-gram shard is refused cleanly" {
    const t = std.testing;
    const io = t.io;
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    const specs = tinyNgramSpecs(&.{ 64, 0 });
    try writeTestSource(t.allocator, io, src_dir.dir, tiny_ngram_cfg, &specs);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();
    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();
    try expectError(error.SliceNgramShapeMismatch, sliceQwen(t.allocator, io, src_dir.dir, &src, out_dir.dir, .{ .layers = 2, .experts = 2 }));
}

test "slice: an n-gram table on a dropped PLE layer is not written" {
    const t = std.testing;
    const io = t.io;
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    const specs = tinyNgramSpecs(&.{ 32, 8 });
    try writeTestSource(t.allocator, io, src_dir.dir, tiny_ngram_cfg, &specs);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();
    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();
    // The table lives on layer 1; a one-layer slice drops it instead of copying the whole table.
    try sliceQwen(t.allocator, io, src_dir.dir, &src, out_dir.dir, .{ .layers = 1, .experts = 2 });
    var made = try source.SafetensorsSource.open(t.allocator, io, out_dir.dir);
    defer made.deinit();
    try t.expect(!made.tensors.contains(ngram_key0));
    try t.expect(!made.tensors.contains(ngram_key1));
}

test "slice: an odd-width n-gram shard declares exactly its payload bytes" {
    const t = std.testing;
    const io = t.io;
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    const specs = tinyNgramSpecs(&.{ 32, 5 });
    try writeTestSource(t.allocator, io, src_dir.dir, tiny_ngram_cfg, &specs);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();
    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();
    try sliceQwen(t.allocator, io, src_dir.dir, &src, out_dir.dir, .{ .layers = 2, .experts = 2 });
    var made = try source.SafetensorsSource.open(t.allocator, io, out_dir.dir);
    defer made.deinit();
    const loc = made.tensors.get(ngram_key0).?;
    try t.expectEqualSlices(usize, &.{ 30, 5 }, loc.shape);
    try t.expectEqual(@as(u64, 30 * 5 * 2), loc.end - loc.start);
    const got = try t.allocator.alloc(u8, loc.end - loc.start);
    defer t.allocator.free(got);
    try made.readRange(loc, 0, got);
    const want = try t.allocator.alloc(u8, 30 * 5 * 2);
    defer t.allocator.free(want);
    try src.readRange(src.tensors.get(ngram_key0).?, 0, want);
    try t.expectEqualSlices(u8, want, got);
}

test "slice: a larger source ngram_vocab_size_base is clamped to spec.ngram_vocab_base" {
    const t = std.testing;
    const io = t.io;
    const large_base_cfg = try std.mem.replaceOwned(u8, t.allocator, tiny_ngram_cfg, "\"ngram_vocab_size_base\":8", "\"ngram_vocab_size_base\":20000000");
    defer t.allocator.free(large_base_cfg);
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    const specs = tinyNgramSpecs(&.{ 32, 8 });
    try writeTestSource(t.allocator, io, src_dir.dir, large_base_cfg, &specs);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();
    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();
    try sliceQwen(t.allocator, io, src_dir.dir, &src, out_dir.dir, .{ .layers = 2, .experts = 2, .ngram_vocab_base = 8 });

    var made = try source.SafetensorsSource.open(t.allocator, io, out_dir.dir);
    defer made.deinit();
    try t.expectEqualSlices(usize, &.{ 30, 8 }, made.tensors.get(ngram_key0).?.shape);
    try t.expectEqualSlices(usize, &.{ 30, 8 }, made.tensors.get(ngram_key1).?.shape);

    const cfg_raw = try out_dir.dir.readFileAlloc(io, "config.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(cfg_raw);
    const cfg = try std.json.parseFromSlice(std.json.Value, t.allocator, cfg_raw, .{});
    defer cfg.deinit();
    const text = cfg.value.object.get("text_config").?.object;
    try t.expectEqual(@as(i64, 8), text.get("ngram_vocab_size_base").?.integer);

    // An invalid source ngram_vocab_size_base (< 2) is refused before writing anything.
    const bad_base_cfg = try std.mem.replaceOwned(u8, t.allocator, tiny_ngram_cfg, "\"ngram_vocab_size_base\":8", "\"ngram_vocab_size_base\":1");
    defer t.allocator.free(bad_base_cfg);
    var bad_src_dir = t.tmpDir(.{});
    defer bad_src_dir.cleanup();
    try writeTestSource(t.allocator, io, bad_src_dir.dir, bad_base_cfg, &specs);
    var bad_src = try source.SafetensorsSource.open(t.allocator, io, bad_src_dir.dir);
    defer bad_src.deinit();
    var bad_out_dir = t.tmpDir(.{ .iterate = true });
    defer bad_out_dir.cleanup();
    try expectError(error.SliceConfigInvalid, sliceQwen(t.allocator, io, bad_src_dir.dir, &bad_src, bad_out_dir.dir, .{ .layers = 2, .experts = 2 }));
    var bad_it = bad_out_dir.dir.iterate();
    try t.expect((try bad_it.next(io)) == null);
}

test "slice: flat config without text_config persists mutations and drops mtp" {
    const t = std.testing;
    const io = t.io;
    const flat_cfg =
        \\{"model_type":"qwen4_exp_text","num_hidden_layers":4,"num_experts":2,"hidden_size":64,"moe_intermediate_size":64,"layer_types":["full_attention","linear_attention","full_attention","linear_attention"],"ple_layer_ids":[1,2,5],"ngram_size":3,"heads_per_ngram":2,"ngram_vocab_size_base":8,"make_ngram_vocab_size_divisible_by":4,"split_ngram_parts":2,"mtp":{"num_hidden_layers":1},"mtp_num_hidden_layers":1}
    ;
    const mtp_ngram = "mtp.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight";
    const specs = [_]TestTensor{
        .{ .name = ngram_key0, .dtype = "BF16", .shape = &.{ 32, 8 } },
        .{ .name = ngram_key1, .dtype = "BF16", .shape = &.{ 32, 8 } },
        .{ .name = "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", .dtype = "I64", .shape = &.{4} },
        .{ .name = "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", .dtype = "I64", .shape = &.{4} },
        .{ .name = "model.language_model.layers.0.mlp.gate.weight", .dtype = "BF16", .shape = &.{ 2, 64 } },
        .{ .name = "model.language_model.layers.0.mlp.experts.gate_up_proj", .dtype = "BF16", .shape = &.{ 2, 128, 64 } },
        .{ .name = "model.language_model.layers.1.mlp.experts.gate_up_proj", .dtype = "BF16", .shape = &.{ 2, 128, 64 } },
        .{ .name = mtp_ngram, .dtype = "BF16", .shape = &.{ 4, 8 } },
    };
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try writeTestSource(t.allocator, io, src_dir.dir, flat_cfg, &specs);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();
    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();
    try sliceQwen(t.allocator, io, src_dir.dir, &src, out_dir.dir, .{ .layers = 2, .experts = 1 });

    var made = try source.SafetensorsSource.open(t.allocator, io, out_dir.dir);
    defer made.deinit();
    try t.expect(!made.tensors.contains(mtp_ngram));
    try t.expectEqualSlices(usize, &.{ 30, 8 }, made.tensors.get(ngram_key0).?.shape);
    try t.expectEqualSlices(usize, &.{ 30, 8 }, made.tensors.get(ngram_key1).?.shape);

    const cfg_raw = try out_dir.dir.readFileAlloc(io, "config.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(cfg_raw);
    const cfg = try std.json.parseFromSlice(std.json.Value, t.allocator, cfg_raw, .{});
    defer cfg.deinit();
    const root = cfg.value.object;
    try t.expect(root.get("text_config") == null);
    try t.expect(root.get("language_model_only") == null);
    try t.expect(root.get("mtp") == null);
    try t.expectEqual(@as(i64, 2), root.get("num_hidden_layers").?.integer);
    try t.expectEqual(@as(i64, 1), root.get("num_experts").?.integer);
    try t.expectEqual(@as(i64, 0), root.get("mtp_num_hidden_layers").?.integer);
    try t.expectEqual(@as(i64, 8), root.get("ngram_vocab_size_base").?.integer);
    try t.expectEqual(@as(i64, 2), root.get("split_ngram_parts").?.integer);
    try t.expectEqual(@as(usize, 2), root.get("layer_types").?.array.items.len);
    try t.expectEqual(@as(usize, 2), root.get("ple_layer_ids").?.array.items.len);
}

test "slice: split_ngram_parts updates when multi-shard n-gram table collapses to one shard" {
    const t = std.testing;
    const io = t.io;
    // One head at base 8 with divisor 1 gives 11 rows; two source shards of 8 rows collapse to 1 shard.
    const collapse_cfg =
        \\{"model_type":"qwen4_exp","text_config":{"model_type":"qwen4_exp_text","num_hidden_layers":4,"num_experts":2,"hidden_size":64,"moe_intermediate_size":64,"layer_types":["full_attention","linear_attention","full_attention","linear_attention"],"ple_layer_ids":[1,2],"ngram_size":2,"heads_per_ngram":1,"ngram_vocab_size_base":8,"make_ngram_vocab_size_divisible_by":1,"split_ngram_parts":2}}
    ;
    const specs = [_]TestTensor{
        .{ .name = ngram_key0, .dtype = "BF16", .shape = &.{ 8, 8 } },
        .{ .name = ngram_key1, .dtype = "BF16", .shape = &.{ 8, 8 } },
        .{ .name = "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", .dtype = "I64", .shape = &.{1} },
        .{ .name = "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", .dtype = "I64", .shape = &.{1} },
        .{ .name = "model.language_model.layers.0.mlp.gate.weight", .dtype = "BF16", .shape = &.{ 2, 64 } },
        .{ .name = "model.language_model.layers.0.mlp.experts.gate_up_proj", .dtype = "BF16", .shape = &.{ 2, 128, 64 } },
        .{ .name = "model.language_model.layers.1.mlp.experts.gate_up_proj", .dtype = "BF16", .shape = &.{ 2, 128, 64 } },
    };
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try writeTestSource(t.allocator, io, src_dir.dir, collapse_cfg, &specs);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();
    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();
    try sliceQwen(t.allocator, io, src_dir.dir, &src, out_dir.dir, .{ .layers = 2, .experts = 2 });

    var made = try source.SafetensorsSource.open(t.allocator, io, out_dir.dir);
    defer made.deinit();
    const loc0 = made.tensors.get(ngram_key0).?;
    try t.expectEqualSlices(usize, &.{ 11, 8 }, loc0.shape);
    try t.expect(!made.tensors.contains(ngram_key1));

    const cfg_raw = try out_dir.dir.readFileAlloc(io, "config.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(cfg_raw);
    const cfg = try std.json.parseFromSlice(std.json.Value, t.allocator, cfg_raw, .{});
    defer cfg.deinit();
    const text = cfg.value.object.get("text_config").?.object;
    try t.expectEqual(@as(i64, 1), text.get("split_ngram_parts").?.integer);
}
