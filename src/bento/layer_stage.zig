const std = @import("std");
const api = @import("sushi_exl3");
const format = api.format;
const pack = @import("pack.zig");
const shard = @import("shard.zig");
const source = @import("source.zig");
const expectError = @import("test_expect.zig").expectError;

const trunk_prefix = "language_model.model.layers.";

pub const PackTensor = struct { file: usize, at: u64, len: u64, dtype: []u8, shape: []usize };

pub const PackMap = struct {
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    files: [][]u8,
    map: std.StringHashMap(PackTensor),

    pub fn scan(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !PackMap {
        var files = std.ArrayList([]u8).empty;
        errdefer {
            for (files.items) |f| allocator.free(f);
            files.deinit(allocator);
        }
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .file or entry.name[0] == '.' or !std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
            try files.ensureUnusedCapacity(allocator, 1);
            files.appendAssumeCapacity(try allocator.dupe(u8, entry.name));
        }
        var self = PackMap{ .allocator = allocator, .dir = dir, .files = try files.toOwnedSlice(allocator), .map = std.StringHashMap(PackTensor).init(allocator) };
        errdefer self.deinit();
        for (self.files, 0..) |name, fi| {
            var f = try dir.openFile(io, name, .{});
            defer f.close(io);
            var len_buf: [8]u8 = undefined;
            if (try f.readPositionalAll(io, &len_buf, 0) != 8) return error.TruncatedSafetensors;
            const header_len = std.mem.readInt(u64, &len_buf, .little);
            const file_size = (try f.stat(io)).size;
            if (file_size < 8 or header_len > file_size - 8) return error.TruncatedSafetensors;
            const header = try allocator.alloc(u8, header_len);
            defer allocator.free(header);
            if (try f.readPositionalAll(io, header, 8) != header_len) return error.TruncatedSafetensors;
            const parsed = try std.json.parseFromSlice(std.json.Value, allocator, header, .{});
            defer parsed.deinit();
            if (parsed.value != .object) return error.BadSafetensorsHeader;
            var jt = parsed.value.object.iterator();
            while (jt.next()) |e| {
                if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
                if (e.value_ptr.* != .object) return error.BadSafetensorsHeader;
                const obj = e.value_ptr.*.object;
                const offs_v = obj.get("data_offsets") orelse return error.BadSafetensorsHeader;
                const shape_v = obj.get("shape") orelse return error.BadSafetensorsHeader;
                const dtype_v = obj.get("dtype") orelse return error.BadSafetensorsHeader;
                if (offs_v != .array or offs_v.array.items.len != 2 or shape_v != .array or dtype_v != .string) return error.BadSafetensorsHeader;
                const offs = offs_v.array.items;
                const shape = try allocator.alloc(usize, shape_v.array.items.len);
                errdefer allocator.free(shape);
                for (shape_v.array.items, shape) |d, *o| {
                    if (d != .integer or d.integer < 0) return error.BadSafetensorsHeader;
                    o.* = std.math.cast(usize, d.integer) orelse return error.BadSafetensorsHeader;
                }
                const dtype = try allocator.dupe(u8, dtype_v.string);
                errdefer allocator.free(dtype);
                if (offs[0] != .integer or offs[1] != .integer) return error.BadSafetensorsHeader;
                const start = std.math.cast(u64, offs[0].integer) orelse return error.BadSafetensorsHeader;
                const end = std.math.cast(u64, offs[1].integer) orelse return error.BadSafetensorsHeader;
                if (end < start) return error.BadSafetensorsHeader;
                const data_at = std.math.add(u64, 8, header_len) catch return error.BadSafetensorsHeader;
                const at = std.math.add(u64, data_at, start) catch return error.BadSafetensorsHeader;
                const len = end - start;
                if (at > file_size or len > file_size - at) return error.TruncatedSafetensors;
                const entry = PackTensor{ .file = fi, .at = at, .len = len, .dtype = dtype, .shape = shape };
                try self.map.ensureUnusedCapacity(1);
                const slot = self.map.getOrPutAssumeCapacity(e.key_ptr.*);
                if (slot.found_existing) {
                    const keep_new = isRerounded(name);
                    const lose = if (keep_new) slot.value_ptr.* else entry;
                    allocator.free(lose.dtype);
                    allocator.free(lose.shape);
                    if (keep_new) slot.value_ptr.* = entry;
                    continue;
                }
                slot.key_ptr.* = allocator.dupe(u8, e.key_ptr.*) catch |err| {
                    _ = self.map.remove(e.key_ptr.*);
                    return err;
                };
                slot.value_ptr.* = entry;
            }
        }
        return self;
    }

    pub fn deinit(self: *PackMap) void {
        var it = self.map.iterator();
        while (it.next()) |e| {
            self.allocator.free(e.key_ptr.*);
            self.allocator.free(e.value_ptr.dtype);
            self.allocator.free(e.value_ptr.shape);
        }
        self.map.deinit();
        for (self.files) |f| self.allocator.free(f);
        self.allocator.free(self.files);
    }

    pub fn bytes(self: *const PackMap, allocator: std.mem.Allocator, io: std.Io, name: []const u8) ![]u8 {
        const t = self.map.get(name) orelse return error.TensorMissing;
        const out = try allocator.alloc(u8, @intCast(t.len));
        errdefer allocator.free(out);
        try self.read(io, t, out);
        return out;
    }

    const read_chunk_bytes: usize = 256 << 20;

    fn read(self: *const PackMap, io: std.Io, t: PackTensor, dst: []u8) !void {
        return readChunked(self, io, t, dst, read_chunk_bytes);
    }

    fn readChunked(self: *const PackMap, io: std.Io, t: PackTensor, dst: []u8, chunk: usize) !void {
        var f = try self.dir.openFile(io, self.files[t.file], .{});
        defer f.close(io);
        pack.readAllChunked(f, io, dst, t.at, chunk) catch |err| return if (err == error.FileTooShort) error.TruncatedSafetensors else err;
    }

    fn sortedNames(self: *const PackMap, allocator: std.mem.Allocator) ![][]const u8 {
        var names = std.ArrayList([]const u8).empty;
        errdefer names.deinit(allocator);
        var it = self.map.keyIterator();
        while (it.next()) |k| try names.append(allocator, k.*);
        std.mem.sortUnstable([]const u8, names.items, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);
        return names.toOwnedSlice(allocator);
    }
};

/// A shard of re-rounded trunk linears: its tensors replace the same names in the trunk shards they came from.
pub fn isRerounded(file_name: []const u8) bool {
    return std.mem.startsWith(u8, file_name, "trunk-");
}

fn isLayerTensor(name: []const u8) bool {
    return std.mem.startsWith(u8, name, trunk_prefix);
}

fn isNgramShardTensor(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".ple.ple_embedding.ngram_embedding.shard_") != null;
}

fn layerOf(name: []const u8) ?u32 {
    if (!isLayerTensor(name)) return null;
    const rest = name[trunk_prefix.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    return std.fmt.parseInt(u32, rest[0..dot], 10) catch null;
}

pub fn writeGlobals(allocator: std.mem.Allocator, io: std.Io, map: *const PackMap, root: std.Io.Dir) !void {
    const names = try map.sortedNames(allocator);
    defer allocator.free(names);
    var b = pack.ShardBuilder.init(allocator);
    defer b.deinit();
    for (names) |name| {
        if (isLayerTensor(name) or isNgramShardTensor(name) or std.mem.startsWith(u8, name, "language_model.mtp.") or std.mem.startsWith(u8, name, "vision_tower.")) continue;
        const t = map.map.get(name).?;
        const raw = try allocator.alloc(u8, @intCast(t.len));
        defer allocator.free(raw);
        try map.read(io, t, raw);
        try b.add(name, t.dtype, t.shape, raw);
    }
    try b.flush(io, root, "globals.safetensors", &.{.{ "format", "mlx" }});
}

pub fn writePlaceholderExperts(allocator: std.mem.Allocator, io: std.Io, root: std.Io.Dir, geom: anytype, rate: format.Rate, dec: format.Decode) !void {
    const projs = [3][2]usize{ .{ geom.hidden, geom.inter }, .{ geom.hidden, geom.inter }, .{ geom.inter, geom.hidden } };
    var banks: [3]shard.Bank = undefined;
    var made: usize = 0;
    defer for (banks[0..made]) |bk| {
        allocator.free(bk.trellis);
        allocator.free(bk.suh);
        allocator.free(bk.svh);
    };
    while (made < 3) : (made += 1) {
        const in = projs[made][0];
        const out = projs[made][1];
        const trellis = try allocator.alloc(u16, geom.experts * (in / 16) * (out / 16) * rate.n);
        errdefer allocator.free(trellis);
        @memset(trellis, 0);
        const suh = try allocator.alloc(u16, geom.experts * in);
        errdefer allocator.free(suh);
        @memset(suh, format.f32ToF16Bits(1.0));
        const svh = try allocator.alloc(u16, geom.experts * out);
        @memset(svh, format.f32ToF16Bits(1.0));
        banks[made] = .{ .experts = geom.experts, .in_features = in, .out_features = out, .trellis = trellis, .suh = suh, .svh = svh };
    }
    var quant_buf: [shard.max_quant_json_len]u8 = undefined;
    root.deleteFile(io, "layer-0.safetensors") catch {};
    _ = try shard.writeLayer(allocator, io, root, shard.trunk_prefix, 0, .{ .gate = banks[0], .up = banks[1], .down = banks[2], .rate = rate, .dec = dec }, &quant_buf);
}

fn renamePrefix(allocator: std.mem.Allocator, name: []const u8, from: u32, to_ple_of: ?u32) ![]u8 {
    _ = to_ple_of;
    var from_buf: [96]u8 = undefined;
    const from_text = try std.fmt.bufPrint(&from_buf, "{s}{d}.", .{ trunk_prefix, from });
    return std.fmt.allocPrint(allocator, "{s}0.{s}", .{ trunk_prefix, name[from_text.len..] });
}

pub const Kind = enum { linear, full };

pub const Stage = struct {
    layer: u32,
    kind: Kind,
    ple_layer: u32,
    experts: Experts,
    source_config: []const u8,
    source_dir_abs: []const u8,
    root_abs: []const u8,
    pack_abs: []const u8,
    trunk_bits: u32,
    trunk_group: u32,
    overrides: []const pack.Override,
    /// The pack's n-gram table, linked into the staged layer; null when the pack has none.
    ngram: ?pack.NgramSpec,
    eq: pack.ExpertQuantSpec,
    /// This layer's trunk linears staged from memory in place of the pack's.
    linears: []const Linear = &.{},

    /// `source_bf16`: the layer's routed experts as the source holds them, BF16 and unquantized, so the staged layer
    /// is the BF16 model's; `perm` is the pack's router order (stored row i is source expert `perm[i]`).
    pub const Experts = union(enum) { shard: []const u8, placeholder, source_bf16: SourceBf16 };
    pub const SourceBf16 = struct { src: *const source.SafetensorsSource, perm: ?[]const u32 = null };
};

/// A trunk linear by its served base name: a dense `.weight` alone, or affine with `.scales` and `.biases`.
pub const Linear = struct {
    base: []const u8,
    weight: Part,
    scales: ?Part = null,
    biases: ?Part = null,

    pub const Part = struct { dtype: []const u8, shape: [2]usize, bytes: []const u8 };
};

fn isReplaced(linears: []const Linear, name: []const u8) bool {
    const dot = std.mem.lastIndexOfScalar(u8, name, '.') orelse return false;
    for (linears) |l| if (std.mem.eql(u8, l.base, name[0..dot])) return true;
    return false;
}

fn patchedSourceConfig(allocator: std.mem.Allocator, stage: Stage) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, stage.source_config, .{});
    var root = parsed.object;
    const has_text_cfg = if (root.get("text_config")) |tc| tc == .object else false;
    var text = if (has_text_cfg) root.get("text_config").?.object else root;
    try text.put(a, "num_hidden_layers", .{ .integer = 1 });
    var kinds = std.json.Array.init(a);
    try kinds.append(.{ .string = if (stage.kind == .full) "full_attention" else "linear_attention" });
    try text.put(a, "layer_types", .{ .array = kinds });
    try text.put(a, "full_attention_interval", .{ .integer = if (stage.kind == .full) 1 else 1000 });
    var ple = std.json.Array.init(a);
    if (stage.ngram != null) try ple.append(.{ .integer = 1 });
    try text.put(a, "ple_layer_ids", .{ .array = ple });
    try text.put(a, "mtp_num_hidden_layers", .{ .integer = 0 });
    _ = text.orderedRemove("mtp");
    if (has_text_cfg) {
        try root.put(a, "text_config", .{ .object = text });
        try root.put(a, "language_model_only", .{ .bool = true });
        return std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = root }, .{});
    }
    return std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = text }, .{});
}

/// The source's fused `gate_up_proj` [E, 2I, H] (gate rows first) and `down_proj` [E, H, I] of `layer`, written as
/// the served layer 0's dense `switch_mlp` gate, up and down weights in `experts.safetensors`.
fn writeSourceExperts(allocator: std.mem.Allocator, io: std.Io, src: *const source.SafetensorsSource, perm: ?[]const u32, layer: u32, dir: std.Io.Dir, names_out: *std.ArrayList([]u8)) !void {
    var key_buf: [128]u8 = undefined;
    const gu = src.tensors.get(try std.fmt.bufPrint(&key_buf, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{layer})) orelse return error.SourceExpertsMissing;
    const dn = src.tensors.get(try std.fmt.bufPrint(&key_buf, "model.language_model.layers.{d}.mlp.experts.down_proj", .{layer})) orelse return error.SourceExpertsMissing;
    if (!std.mem.eql(u8, gu.dtype, "BF16") or !std.mem.eql(u8, dn.dtype, "BF16") or gu.shape.len != 3 or dn.shape.len != 3) return error.SourceExpertsMissing;
    const e = gu.shape[0];
    const inter = gu.shape[1] / 2;
    const hidden = gu.shape[2];
    if (gu.shape[1] != 2 * inter or dn.shape[0] != e or dn.shape[1] != hidden or dn.shape[2] != inter) return error.SourceExpertsMissing;
    if (perm) |p| {
        if (p.len != e) return error.SourceExpertsMissing;
        for (p) |from| if (from >= e) return error.SourceExpertsMissing;
    }
    const half = inter * hidden * 2;
    const parts = [_]struct { name: []const u8, shape: [3]usize }{
        .{ .name = "gate_proj", .shape = .{ e, inter, hidden } },
        .{ .name = "up_proj", .shape = .{ e, inter, hidden } },
        .{ .name = "down_proj", .shape = .{ e, hidden, inter } },
    };
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(allocator);
    try header.append(allocator, '{');
    for (parts, 0..) |part, i| {
        if (i != 0) try header.append(allocator, ',');
        try header.print(allocator, "\"{s}.layers.0.mlp.switch_mlp.{s}.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ shard.trunk_prefix, part.name, part.shape[0], part.shape[1], part.shape[2], i * e * half, (i + 1) * e * half });
    }
    try header.append(allocator, '}');
    while (header.items.len % 8 != 0) try header.append(allocator, ' ');
    var f = try dir.createFile(io, "experts.safetensors", .{});
    defer f.close(io);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, header.items.len, .little);
    try f.writePositionalAll(io, &len, 0);
    try f.writePositionalAll(io, header.items, 8);
    const data_at = 8 + header.items.len;
    const buf = try allocator.alloc(u8, half);
    defer allocator.free(buf);
    for (0..e) |x| {
        const from: usize = if (perm) |p| p[x] else x;
        for (0..2) |which| {
            try src.readRange(gu, (2 * from + which) * half, buf);
            try f.writePositionalAll(io, buf, data_at + (which * e + x) * half);
        }
        try src.readRange(dn, from * half, buf);
        try f.writePositionalAll(io, buf, data_at + (2 * e + x) * half);
    }
    for (parts) |part| {
        const name = try std.fmt.allocPrint(allocator, "{s}.layers.0.mlp.switch_mlp.{s}.weight", .{ shard.trunk_prefix, part.name });
        errdefer allocator.free(name);
        try names_out.append(allocator, name);
    }
}

fn copyRenamedShard(allocator: std.mem.Allocator, io: std.Io, src_dir: std.Io.Dir, src_name: []const u8, dst_dir: std.Io.Dir, dst_name: []const u8, layer: u32, names_out: *std.ArrayList([]u8)) !void {
    var f = try src_dir.openFile(io, src_name, .{});
    defer f.close(io);
    var len_buf: [8]u8 = undefined;
    if (try f.readPositionalAll(io, &len_buf, 0) != 8) return error.TruncatedSafetensors;
    const header_len = std.mem.readInt(u64, &len_buf, .little);
    const header = try allocator.alloc(u8, header_len);
    defer allocator.free(header);
    if (try f.readPositionalAll(io, header, 8) != header_len) return error.TruncatedSafetensors;
    var from_buf: [96]u8 = undefined;
    const from_text = try std.fmt.bufPrint(&from_buf, ".layers.{d}.", .{layer});
    const replaced = try std.mem.replaceOwned(u8, allocator, header, from_text, ".layers.0.");
    defer allocator.free(replaced);
    var padded = std.ArrayList(u8).empty;
    defer padded.deinit(allocator);
    try padded.appendSlice(allocator, std.mem.trimEnd(u8, replaced, " "));
    while (padded.items.len % 8 != 0) try padded.append(allocator, ' ');
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, padded.items, .{});
    defer parsed.deinit();
    var it = parsed.value.object.iterator();
    while (it.next()) |e| {
        if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
        try names_out.ensureUnusedCapacity(allocator, 1);
        names_out.appendAssumeCapacity(try allocator.dupe(u8, e.key_ptr.*));
    }
    const stat = try f.stat(io);
    var tmp_buf: [96]u8 = undefined;
    const tmp = try std.fmt.bufPrint(&tmp_buf, ".{s}.tmp", .{dst_name});
    var out = try dst_dir.createFile(io, tmp, .{});
    {
        defer out.close(io);
        std.mem.writeInt(u64, &len_buf, padded.items.len, .little);
        try out.writeStreamingAll(io, &len_buf);
        try out.writeStreamingAll(io, padded.items);
        const chunk = try allocator.alloc(u8, 16 << 20);
        defer allocator.free(chunk);
        var at: u64 = 8 + header_len;
        while (at < stat.size) {
            const want: usize = @intCast(@min(chunk.len, stat.size - at));
            if (try f.readPositionalAll(io, chunk[0..want], at) != want) return error.TruncatedSafetensors;
            try out.writeStreamingAll(io, chunk[0..want]);
            at += want;
        }
    }
    try dst_dir.rename(tmp, dst_dir, dst_name, io);
}

fn link(io: std.Io, dir: std.Io.Dir, target_abs: []const u8, name: []const u8) !void {
    dir.deleteFile(io, name) catch {};
    try dir.symLink(io, target_abs, name, .{});
}

/// One index row, its two copies freed if either copy or the append fails.
fn appendIndexEntry(allocator: std.mem.Allocator, index: *std.ArrayList(pack.IndexEntry), tensor: []const u8, file: []const u8) !void {
    try index.ensureUnusedCapacity(allocator, 1);
    const t = try allocator.dupe(u8, tensor);
    errdefer allocator.free(t);
    index.appendAssumeCapacity(.{ .tensor = t, .file = try allocator.dupe(u8, file) });
}

pub fn stageLayer(allocator: std.mem.Allocator, io: std.Io, map: *const PackMap, root: std.Io.Dir, stage_name: []const u8, stage: Stage) !void {
    const cwd = std.Io.Dir.cwd();
    root.deleteTree(io, stage_name) catch {};
    try root.createDirPath(io, stage_name);
    var dir = try root.openDir(io, stage_name, .{ .iterate = true });
    defer dir.close(io);

    var index = std.ArrayList(pack.IndexEntry).empty;
    defer {
        for (index.items) |e| {
            allocator.free(e.tensor);
            allocator.free(e.file);
        }
        index.deinit(allocator);
    }
    const names = try map.sortedNames(allocator);
    defer allocator.free(names);

    switch (stage.experts) {
        .source_bf16 => |sb| {
            var gb = pack.ShardBuilder.init(allocator);
            defer gb.deinit();
            const emb_loc = sb.src.tensors.get("model.language_model.embed_tokens.weight") orelse return error.SourceExpertsMissing;
            const hidden: usize = if (emb_loc.shape.len >= 2) emb_loc.shape[1] else return error.SourceExpertsMissing;
            const zero_row = try allocator.alloc(u8, hidden * 2);
            defer allocator.free(zero_row);
            @memset(zero_row, 0);
            for (names) |name| {
                if (isLayerTensor(name) or isNgramShardTensor(name) or std.mem.startsWith(u8, name, "language_model.mtp.") or std.mem.startsWith(u8, name, "vision_tower.")) continue;
                if (std.mem.endsWith(u8, name, ".scales") or std.mem.endsWith(u8, name, ".biases")) continue;
                if (std.mem.endsWith(u8, name, "embed_tokens.weight") or std.mem.endsWith(u8, name, "lm_head.weight")) {
                    try gb.add(name, "BF16", &.{ 1, hidden }, zero_row);
                    try appendIndexEntry(allocator, &index, name, "globals.safetensors");
                    continue;
                }
                const t = map.map.get(name).?;
                if (std.mem.eql(u8, t.dtype, "U32")) {
                    if (std.mem.startsWith(u8, name, "language_model.model.")) {
                        var src_key_buf: [256]u8 = undefined;
                        const src_key = try std.fmt.bufPrint(&src_key_buf, "model.language_model.{s}", .{name["language_model.model.".len..]});
                        if (sb.src.tensors.get(src_key)) |loc| {
                            const raw = try allocator.alloc(u8, loc.end - loc.start);
                            defer allocator.free(raw);
                            try sb.src.readRange(loc, 0, raw);
                            try gb.add(name, loc.dtype, loc.shape, raw);
                            try appendIndexEntry(allocator, &index, name, "globals.safetensors");
                        }
                    }
                    continue;
                }
                const raw = try allocator.alloc(u8, @intCast(t.len));
                defer allocator.free(raw);
                try map.read(io, t, raw);
                try gb.add(name, t.dtype, t.shape, raw);
                try appendIndexEntry(allocator, &index, name, "globals.safetensors");
            }
            try gb.flush(io, dir, "globals.safetensors", &.{.{ "format", "mlx" }});
        },
        else => {
            for (names) |name| {
                if (isLayerTensor(name) or isNgramShardTensor(name) or std.mem.startsWith(u8, name, "language_model.mtp.") or std.mem.startsWith(u8, name, "vision_tower.")) continue;
                try appendIndexEntry(allocator, &index, name, "globals.safetensors");
            }
            var globals_path_buf: [std.fs.max_path_bytes]u8 = undefined;
            const globals_path = try std.fmt.bufPrint(&globals_path_buf, "{s}/globals.safetensors", .{stage.root_abs});
            try link(io, dir, globals_path, "globals.safetensors");
        },
    }

    var b = pack.ShardBuilder.init(allocator);
    defer b.deinit();
    var renamed = std.ArrayList(pack.Override).empty;
    defer {
        for (renamed.items) |o| allocator.free(o.base);
        renamed.deinit(allocator);
    }
    var layer_names = std.ArrayList([]u8).empty;
    defer {
        for (layer_names.items) |n| allocator.free(n);
        layer_names.deinit(allocator);
    }
    for (names) |name| {
        const li = layerOf(name) orelse continue;
        if (isNgramShardTensor(name) or std.mem.indexOf(u8, name, ".mlp.switch_mlp.") != null) continue;
        const is_own = li == stage.layer;
        const is_ple = li == stage.ple_layer and std.mem.indexOf(u8, name, ".ple.") != null and stage.layer != stage.ple_layer;
        if (!is_own and !is_ple) continue;
        if (is_own and isReplaced(stage.linears, name)) continue;
        const t = map.map.get(name).?;
        const raw = try allocator.alloc(u8, @intCast(t.len));
        defer allocator.free(raw);
        try map.read(io, t, raw);
        const new_name = try renamePrefix(allocator, name, li, null);
        defer allocator.free(new_name);
        try b.add(new_name, t.dtype, t.shape, raw);
        try layer_names.ensureUnusedCapacity(allocator, 1);
        layer_names.appendAssumeCapacity(try allocator.dupe(u8, new_name));
    }
    for (stage.linears) |l| {
        for ([_]?Linear.Part{ l.weight, l.scales, l.biases }, [_][]const u8{ "weight", "scales", "biases" }) |part, suffix| {
            const p = part orelse continue;
            var full_buf: [240]u8 = undefined;
            const new_name = try renamePrefix(allocator, try std.fmt.bufPrint(&full_buf, "{s}.{s}", .{ l.base, suffix }), stage.layer, null);
            defer allocator.free(new_name);
            try b.add(new_name, p.dtype, &p.shape, p.bytes);
            const kept = try allocator.dupe(u8, new_name);
            errdefer allocator.free(kept);
            try layer_names.append(allocator, kept);
        }
    }
    try b.flush(io, dir, "trunk.safetensors", &.{.{ "format", "mlx" }});
    for (layer_names.items) |n| try appendIndexEntry(allocator, &index, n, "trunk.safetensors");
    for (stage.overrides) |o| {
        if (std.mem.startsWith(u8, o.base, trunk_prefix)) {
            const rest = o.base[trunk_prefix.len..];
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
            const li = std.fmt.parseInt(u32, rest[0..dot], 10) catch continue;
            const keep = li == stage.layer or (li == stage.ple_layer and std.mem.startsWith(u8, rest[dot + 1 ..], "ple.") and stage.layer != stage.ple_layer);
            if (!keep) continue;
            const base = try std.fmt.allocPrint(allocator, "{s}0.{s}", .{ trunk_prefix, rest[dot + 1 ..] });
            errdefer allocator.free(base);
            try renamed.append(allocator, .{ .base = base, .bits = o.bits, .group = o.group });
        } else {
            const base = try allocator.dupe(u8, o.base);
            errdefer allocator.free(base);
            try renamed.append(allocator, .{ .base = base, .bits = o.bits, .group = o.group });
        }
    }

    var expert_names = std.ArrayList([]u8).empty;
    defer {
        for (expert_names.items) |n| allocator.free(n);
        expert_names.deinit(allocator);
    }
    switch (stage.experts) {
        .shard => |file| try copyRenamedShard(allocator, io, map.dir, file, dir, "experts.safetensors", stage.layer, &expert_names),
        .placeholder => {
            var root_map_dir = try cwd.openDir(io, stage.root_abs, .{});
            defer root_map_dir.close(io);
            try copyRenamedShard(allocator, io, root_map_dir, "layer-0.safetensors", dir, "experts.safetensors", 0, &expert_names);
        },
        .source_bf16 => |sb| try writeSourceExperts(allocator, io, sb.src, sb.perm, stage.layer, dir, &expert_names),
    }
    for (expert_names.items) |n| try appendIndexEntry(allocator, &index, n, "experts.safetensors");

    if (stage.ngram) |ng| if (ng.in_safetensors) {
        const linked = try allocator.alloc(bool, map.files.len);
        defer allocator.free(linked);
        @memset(linked, false);
        for (names) |name| {
            if (!isNgramShardTensor(name)) continue;
            const t = map.map.get(name).?;
            const fname = map.files[t.file];
            if (!linked[t.file]) {
                linked[t.file] = true;
                var ng_buf: [std.fs.max_path_bytes]u8 = undefined;
                try link(io, dir, try std.fmt.bufPrint(&ng_buf, "{s}/{s}", .{ stage.pack_abs, fname }), fname);
            }
            try appendIndexEntry(allocator, &index, name, fname);
        }
    };

    const index_json = try pack.buildIndex(allocator, index.items, 0);
    defer allocator.free(index_json);
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index_json });

    const patched = try patchedSourceConfig(allocator, stage);
    defer allocator.free(patched);
    const is_bf16_stage = stage.experts == .source_bf16;
    const config = try pack.buildConfig(
        allocator,
        patched,
        if (is_bf16_stage) 0 else stage.trunk_bits,
        stage.trunk_group,
        if (is_bf16_stage) &.{} else renamed.items,
        stage.ngram,
        if (is_bf16_stage) null else stage.eq,
    );
    defer allocator.free(config);
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = config });

    if (stage.ngram) |ng| if (!ng.in_safetensors) {
        var ng_buf: [std.fs.max_path_bytes]u8 = undefined;
        try link(io, dir, try std.fmt.bufPrint(&ng_buf, "{s}/ngram_table.bin", .{stage.pack_abs}), "ngram_table.bin");
    };
    var src_dir = try cwd.openDir(io, stage.source_dir_abs, .{ .iterate = true });
    defer src_dir.close(io);
    var has_root_tokenizer = false;
    var has_root_template = false;
    var sit = src_dir.iterate();
    while (try sit.next(io)) |entry| {
        if ((entry.kind != .file and entry.kind != .sym_link) or entry.name[0] == '.' or std.mem.endsWith(u8, entry.name, ".safetensors") or std.mem.endsWith(u8, entry.name, ".json") and (std.mem.eql(u8, entry.name, "config.json") or std.mem.eql(u8, entry.name, "model.safetensors.index.json"))) continue;
        if (!(std.mem.endsWith(u8, entry.name, ".json") or std.mem.endsWith(u8, entry.name, ".txt") or std.mem.endsWith(u8, entry.name, ".jinja"))) continue;
        if (std.mem.eql(u8, entry.name, "tokenizer.json")) has_root_tokenizer = true;
        if (std.mem.eql(u8, entry.name, "chat_template.jinja")) has_root_template = true;
        var tb: [std.fs.max_path_bytes]u8 = undefined;
        try link(io, dir, try std.fmt.bufPrint(&tb, "{s}/{s}", .{ stage.source_dir_abs, entry.name }), entry.name);
    }
    for ([_]struct { present: bool, compat: []const u8, dest: []const u8 }{
        .{ .present = has_root_tokenizer, .compat = "tokenizer-compat/tokenizer.json", .dest = "tokenizer.json" },
        .{ .present = has_root_template, .compat = "tokenizer-compat/chat_template.jinja", .dest = "chat_template.jinja" },
    }) |f| {
        if (!f.present) {
            if (src_dir.statFile(io, f.compat, .{})) |_| {
                var tb: [std.fs.max_path_bytes]u8 = undefined;
                try link(io, dir, try std.fmt.bufPrint(&tb, "{s}/{s}", .{ stage.source_dir_abs, f.compat }), f.dest);
            } else |err| switch (err) {
                error.FileNotFound, error.NotDir => {},
                else => return err,
            }
        }
    }
}

const driver = @import("driver.zig");
const st = @import("safetensors.zig");

const StageFixture = struct {
    work: std.testing.TmpDir,
    model: []u8,
    out: []u8,
    cfg: []u8,

    fn init(allocator: std.mem.Allocator) !StageFixture {
        const io = std.testing.io;
        var work = std.testing.tmpDir(.{});
        errdefer work.cleanup();
        try work.dir.createDirPath(io, "src");
        var src_dir = try work.dir.openDir(io, "src", .{});
        defer src_dir.close(io);
        try driver.writeTinySource(allocator, io, src_dir);
        const model = try driver.tmpPath(allocator, &work, "src");
        errdefer allocator.free(model);
        const out = try driver.tmpPath(allocator, &work, "pack");
        errdefer allocator.free(out);
        _ = try driver.run(allocator, io, driver.tinyOptions(model, out, false), null, null);
        const cfg = try src_dir.readFileAlloc(io, "config.json", allocator, .limited(1 << 20));
        return .{ .work = work, .model = model, .out = out, .cfg = cfg };
    }

    fn deinit(self: *StageFixture, allocator: std.mem.Allocator) void {
        allocator.free(self.model);
        allocator.free(self.out);
        allocator.free(self.cfg);
        self.work.cleanup();
    }
};

fn fixtureStage(fx: *const StageFixture, layer: u32, kind: Kind, experts: Stage.Experts, root_abs: []const u8) Stage {
    return .{
        .layer = layer,
        .kind = kind,
        .ple_layer = 1,
        .experts = experts,
        .source_config = fx.cfg,
        .source_dir_abs = fx.model,
        .root_abs = root_abs,
        .pack_abs = fx.out,
        .trunk_bits = 8,
        .trunk_group = 64,
        .overrides = &.{},
        .ngram = .{ .bits = 16, .group = 0 },
        .eq = .{ .k_text = "2", .codebook = "spec1", .window = .w12, .table = "spec1-w15", .digest = "37f72431" },
    };
}

test "layer_stage: a pack shard whose header is not an object is refused" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const write = struct {
        fn call(dir: std.Io.Dir, io_: std.Io, header: []const u8) !void {
            var bytes: [8 + 256]u8 = undefined;
            std.mem.writeInt(u64, bytes[0..8], header.len, .little);
            @memcpy(bytes[8 .. 8 + header.len], header);
            try dir.writeFile(io_, .{ .sub_path = "model.safetensors", .data = bytes[0 .. 8 + header.len] });
        }
    }.call;
    try write(tmp.dir, io, "[]");
    try expectError(error.BadSafetensorsHeader, PackMap.scan(t.allocator, io, tmp.dir));
    try write(tmp.dir, io, "{\"a\":1}");
    try expectError(error.BadSafetensorsHeader, PackMap.scan(t.allocator, io, tmp.dir));
    try write(tmp.dir, io, "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1]}}");
    try expectError(error.BadSafetensorsHeader, PackMap.scan(t.allocator, io, tmp.dir));
    try write(tmp.dir, io, "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[8,0]}}");
    try expectError(error.BadSafetensorsHeader, PackMap.scan(t.allocator, io, tmp.dir));
}

test "layer_stage: a pack shard with a negative shape dim or data offset is refused" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const write = struct {
        fn call(dir: std.Io.Dir, io_: std.Io, header: []const u8) !void {
            var bytes: [8 + 256]u8 = undefined;
            std.mem.writeInt(u64, bytes[0..8], header.len, .little);
            @memcpy(bytes[8 .. 8 + header.len], header);
            try dir.writeFile(io_, .{ .sub_path = "model.safetensors", .data = bytes[0 .. 8 + header.len] });
        }
    }.call;
    try write(tmp.dir, io, "{\"a\":{\"dtype\":\"BF16\",\"shape\":[-1],\"data_offsets\":[0,2]}}");
    try expectError(error.BadSafetensorsHeader, PackMap.scan(t.allocator, io, tmp.dir));
    try write(tmp.dir, io, "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[-1,-1]}}");
    try expectError(error.BadSafetensorsHeader, PackMap.scan(t.allocator, io, tmp.dir));
    try write(tmp.dir, io, "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,-1]}}");
    try expectError(error.BadSafetensorsHeader, PackMap.scan(t.allocator, io, tmp.dir));
    // An offset beyond i64 range parses as `.number_string` rather than `.integer` and is refused as a bad header.
    try write(tmp.dir, io, "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[18446744073709551615,18446744073709551615]}}");
    try expectError(error.BadSafetensorsHeader, PackMap.scan(t.allocator, io, tmp.dir));
    // A maximum-i64 offset exceeds file_size and names a truncated shard.
    try write(tmp.dir, io, "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[9223372036854775807,9223372036854775807]}}");
    try expectError(error.TruncatedSafetensors, PackMap.scan(t.allocator, io, tmp.dir));
    // Offsets that run past the shard's bytes name a truncated shard.
    try write(tmp.dir, io, "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}");
    try expectError(error.TruncatedSafetensors, PackMap.scan(t.allocator, io, tmp.dir));
}

test "layer_stage: a pack shard whose header length runs past the file is refused without unbounded allocation" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // Claim an impossibly large header (1 TiB and maxInt(u64)) in an 8-byte shard:
    // PackMap.scan must reject it against file_size before attempting to allocate.
    for ([_]u64{ @as(u64, 1) << 40, std.math.maxInt(u64) }) |huge_len| {
        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, huge_len, .little);
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &len_buf });
        try expectError(error.TruncatedSafetensors, PackMap.scan(t.allocator, io, tmp.dir));
    }
}

test "layer_stage: one layer of a pack becomes a one-layer model whose names, index and config say so" {
    try @import("metal_ctx.zig").requireGpu();
    const t = std.testing;
    const io = t.io;
    var fx = try StageFixture.init(t.allocator);
    defer fx.deinit(t.allocator);
    var pack_dir = try std.Io.Dir.cwd().openDir(io, fx.out, .{ .iterate = true });
    defer pack_dir.close(io);
    var map = try PackMap.scan(t.allocator, io, pack_dir);
    defer map.deinit();

    try pack_dir.createDirPath(io, ".stage-root");
    var root = try pack_dir.openDir(io, ".stage-root", .{ .iterate = true });
    defer root.close(io);
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_abs = root_buf[0..try root.realPath(io, &root_buf)];
    try writeGlobals(t.allocator, io, &map, root);
    try writePlaceholderExperts(t.allocator, io, root, .{ .experts = @as(usize, 2), .hidden = @as(usize, 128), .inter = @as(usize, 128) }, .{ .n = 32 }, .{ .codebook = .spec1, .window = .w12, .table = @import("sushi_exl3").codebook_tables.indexOf("spec1-w15") });

    try stageLayer(t.allocator, io, &map, root, "real", fixtureStage(&fx, 1, .full, .{ .shard = "layer-1.safetensors" }, root_abs));
    var stage = try root.openDir(io, "real", .{ .iterate = true });
    defer stage.close(io);
    const cfg_raw = try stage.readFileAlloc(io, "config.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(cfg_raw);
    const cfg = try std.json.parseFromSlice(std.json.Value, t.allocator, cfg_raw, .{});
    defer cfg.deinit();
    const text = cfg.value.object.get("text_config").?.object;
    try t.expectEqual(@as(i64, 1), text.get("num_hidden_layers").?.integer);
    try t.expectEqual(@as(i64, 1), text.get("full_attention_interval").?.integer);
    try t.expectEqualStrings("full_attention", text.get("layer_types").?.array.items[0].string);
    try t.expectEqual(@as(i64, 1), text.get("ple_layer_ids").?.array.items[0].integer);
    try t.expectEqual(@as(i64, 0), text.get("mtp_num_hidden_layers").?.integer);
    try t.expect(cfg.value.object.get("expert_quant") != null);
    // The staged layer states the pack's own n-gram table, here an unquantized one.
    const ngram = cfg.value.object.get("ngram_table").?.object;
    try t.expectEqual(@as(i64, 16), ngram.get("bits").?.integer);
    try t.expectEqual(@as(i64, 0), ngram.get("group_size").?.integer);

    const idx_raw = try stage.readFileAlloc(io, "model.safetensors.index.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(idx_raw);
    const idx = try std.json.parseFromSlice(std.json.Value, t.allocator, idx_raw, .{});
    defer idx.deinit();
    const wm = idx.value.object.get("weight_map").?.object;
    try t.expectEqualStrings("experts.safetensors", wm.get("language_model.model.layers.0.mlp.switch_mlp.up_proj.trellis").?.string);
    try t.expectEqualStrings("globals.safetensors", wm.get("language_model.lm_head.weight").?.string);
    try t.expect(wm.get("language_model.model.layers.1.mlp.switch_mlp.up_proj.trellis") == null);

    const real_raw = try pack_dir.readFileAlloc(io, "layer-1.safetensors", t.allocator, .limited(1 << 24));
    defer t.allocator.free(real_raw);
    const real_al = try t.allocator.alignedAlloc(u8, .of(u16), real_raw.len);
    defer t.allocator.free(real_al);
    @memcpy(real_al, real_raw);
    var original = try st.parse(t.allocator, real_al);
    defer original.deinit(t.allocator);
    const moved_raw = try stage.readFileAlloc(io, "experts.safetensors", t.allocator, .limited(1 << 24));
    defer t.allocator.free(moved_raw);
    const moved_al = try t.allocator.alignedAlloc(u8, .of(u16), moved_raw.len);
    defer t.allocator.free(moved_al);
    @memcpy(moved_al, moved_raw);
    var moved = try st.parse(t.allocator, moved_al);
    defer moved.deinit(t.allocator);
    for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| {
        for ([_][]const u8{ "trellis", "suh", "svh" }) |part| {
            var a: [160]u8 = undefined;
            var b: [160]u8 = undefined;
            const was = original.tensors.get(try std.fmt.bufPrint(&a, "language_model.model.layers.1.mlp.switch_mlp.{s}.{s}", .{ proj, part })).?;
            const now = moved.tensors.get(try std.fmt.bufPrint(&b, "language_model.model.layers.0.mlp.switch_mlp.{s}.{s}", .{ proj, part })).?;
            try t.expectEqualSlices(u8, was.bytes, now.bytes);
        }
    }
    try t.expectEqualStrings("stq", moved.metadata.get("format").?);

    var link_buf: [std.fs.max_path_bytes]u8 = undefined;
    for ([_][]const u8{ "globals.safetensors", "ngram_table.bin", "tokenizer.json" }) |name| {
        const n = try stage.readLink(io, name, &link_buf);
        try t.expect(std.fs.path.isAbsolute(link_buf[0..n]));
    }

    try stageLayer(t.allocator, io, &map, root, "capture", fixtureStage(&fx, 0, .linear, .placeholder, root_abs));
    var cap = try root.openDir(io, "capture", .{ .iterate = true });
    defer cap.close(io);
    const cap_cfg = try cap.readFileAlloc(io, "config.json", t.allocator, .limited(1 << 20));
    defer t.allocator.free(cap_cfg);
    const cc = try std.json.parseFromSlice(std.json.Value, t.allocator, cap_cfg, .{});
    defer cc.deinit();
    try t.expectEqual(@as(i64, 1000), cc.value.object.get("text_config").?.object.get("full_attention_interval").?.integer);
    try cap.access(io, "trunk.safetensors", .{});
}

test "layer_stage: the BF16 stage's routed experts are the source's, in the pack's router order" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    try work.dir.createDirPath(io, "src");
    var src_dir = try work.dir.openDir(io, "src", .{ .iterate = true });
    defer src_dir.close(io);
    try driver.writeTinySource(t.allocator, io, src_dir);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir);
    defer src.deinit();
    var names = std.ArrayList([]u8).empty;
    defer {
        for (names.items) |n| t.allocator.free(n);
        names.deinit(t.allocator);
    }
    const perm = [_]u32{ 1, 0 };
    try writeSourceExperts(t.allocator, io, &src, &perm, 1, work.dir, &names);

    const raw = try work.dir.readFileAlloc(io, "experts.safetensors", t.allocator, .limited(1 << 24));
    defer t.allocator.free(raw);
    const al = try t.allocator.alignedAlloc(u8, .of(u16), raw.len);
    defer t.allocator.free(al);
    @memcpy(al, raw);
    var staged = try st.parse(t.allocator, al);
    defer staged.deinit(t.allocator);
    const gu = src.tensors.get("model.language_model.layers.1.mlp.experts.gate_up_proj").?;
    const dn = src.tensors.get("model.language_model.layers.1.mlp.experts.down_proj").?;
    const half = 128 * 128 * 2;
    const want = try t.allocator.alloc(u8, half);
    defer t.allocator.free(want);
    for (perm, 0..) |from, x| {
        for ([_][]const u8{ "gate_proj", "up_proj" }, 0..) |proj, which| {
            var key: [96]u8 = undefined;
            const got = staged.tensors.get(try std.fmt.bufPrint(&key, "language_model.model.layers.0.mlp.switch_mlp.{s}.weight", .{proj})).?;
            try src.readRange(gu, (2 * from + which) * half, want);
            try t.expectEqualSlices(u8, want, got.bytes[x * half ..][0..half]);
        }
        const got = staged.tensors.get("language_model.model.layers.0.mlp.switch_mlp.down_proj.weight").?;
        try src.readRange(dn, from * half, want);
        try t.expectEqualSlices(u8, want, got.bytes[x * half ..][0..half]);
    }
}

test "layer_stage: PackMap.readChunked stitches multi-chunk reads and rejects truncation" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var payload: [37]u8 = undefined;
    for (&payload, 0..) |*b, i| b.* = @truncate(i * 13 + 7);
    try tmp.dir.writeFile(io, .{ .sub_path = "a.safetensors", .data = &payload });
    var files = [_][]u8{@constCast("a.safetensors")};
    const pm: PackMap = .{
        .allocator = t.allocator,
        .dir = tmp.dir,
        .files = &files,
        .map = std.StringHashMap(PackTensor).init(t.allocator),
    };
    var got: [25]u8 = undefined;
    try pm.readChunked(io, .{ .file = 0, .at = 5, .len = got.len, .dtype = &.{}, .shape = &.{} }, &got, 7);
    try t.expectEqualSlices(u8, payload[5..30], &got);
    var too_long: [40]u8 = undefined;
    try expectError(error.TruncatedSafetensors, pm.readChunked(io, .{ .file = 0, .at = 5, .len = too_long.len, .dtype = &.{}, .shape = &.{} }, &too_long, 7));
}
