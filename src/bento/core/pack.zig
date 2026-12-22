const std = @import("std");
const source = @import("source.zig");
const shard_mod = @import("shard.zig");
const io_util = @import("tensor_host").io_util;
const exl3 = @import("sushi_trellis");
const expectError = @import("test_expect.zig").expectError;

pub const Error = error{ UnknownSourceTensor, TrunkShapeUnsupported } || std.mem.Allocator.Error;

/// Opens `out_dir` for a fresh or resumed conversion:
/// - Fresh (`!resuming`): creates `out_dir` if missing and refuses non-empty directories (`error.OutputNotEmpty`).
/// - Resumed (`resuming`): never creates a missing directory; refuses missing or empty directories
///   (`error.ResumeNothingToResume`) and finished packs carrying `config.json` (`error.ResumePackComplete`).
pub fn openOutputDir(io: std.Io, out_dir: []const u8, resuming: bool) !std.Io.Dir {
    const cwd = std.Io.Dir.cwd();
    if (!resuming) {
        try io_util.makeDirPath(io, out_dir);
        var out = try cwd.openDir(io, out_dir, .{ .iterate = true });
        errdefer out.close(io);
        var it = out.iterate();
        if (try it.next(io) != null) return error.OutputNotEmpty;
        return out;
    }
    var out = cwd.openDir(io, out_dir, .{ .iterate = true }) catch |err|
        return if (err == error.FileNotFound) error.ResumeNothingToResume else err;
    errdefer out.close(io);
    if (out.statFile(io, "config.json", .{})) |_| return error.ResumePackComplete else |_| {}
    var it = out.iterate();
    if (try it.next(io) == null) return error.ResumeNothingToResume;
    return out;
}

/// True when `dir` holds at least one published (non-hidden) `.safetensors` shard written by a prior run.
pub fn hasPublishedShard(io: std.Io, dir: std.Io.Dir) !bool {
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (entry.name.len == 0 or entry.name[0] == '.') continue;
        if (std.mem.endsWith(u8, entry.name, ".safetensors")) return true;
    }
    return false;
}

pub const flush_bytes: usize = 2 << 30;
const write_chunk: usize = 1 << 30;

pub fn writeAllChunked(file: std.Io.File, io: std.Io, bytes: []const u8) !void {
    var at: usize = 0;
    while (at < bytes.len) : (at += write_chunk) try file.writeStreamingAll(io, bytes[at..][0..@min(write_chunk, bytes.len - at)]);
}

/// Fills `dst` from `file` at `offset`, `chunk` bytes per read: macOS refuses one read of 2 GiB or more (EINVAL).
pub fn readAllChunked(file: std.Io.File, io: std.Io, dst: []u8, offset: u64, chunk: usize) !void {
    var at: usize = 0;
    while (at < dst.len) : (at += chunk) {
        const part = dst[at..][0..@min(chunk, dst.len - at)];
        if (try file.readPositionalAll(io, part, offset + at) != part.len) return error.FileTooShort;
    }
}

pub const read_chunk: usize = 1 << 30;

pub const ShardBuilder = struct {
    allocator: std.mem.Allocator,
    header: std.ArrayList(u8) = .empty,
    payload: std.ArrayList(u8) = .empty,
    count: usize = 0,

    pub fn init(allocator: std.mem.Allocator) ShardBuilder {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *ShardBuilder) void {
        self.header.deinit(self.allocator);
        self.payload.deinit(self.allocator);
    }

    pub fn add(self: *ShardBuilder, name: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8) !void {
        while (self.payload.items.len % 8 != 0) try self.payload.append(self.allocator, 0);
        const start = self.payload.items.len;
        try self.payload.appendSlice(self.allocator, bytes);
        try self.header.print(self.allocator, ",{f}:{{\"dtype\":\"{s}\",\"shape\":[", .{ std.json.fmt(name, .{}), dtype });
        for (shape, 0..) |d, i| try self.header.print(self.allocator, "{s}{d}", .{ if (i == 0) "" else ",", d });
        try self.header.print(self.allocator, "],\"data_offsets\":[{d},{d}]}}", .{ start, start + bytes.len });
        self.count += 1;
    }

    pub fn size(self: *const ShardBuilder) usize {
        return self.payload.items.len;
    }

    pub fn flush(self: *ShardBuilder, io: std.Io, dir: std.Io.Dir, file_name: []const u8, metadata: []const [2][]const u8) !void {
        var head = std.ArrayList(u8).empty;
        defer head.deinit(self.allocator);
        try head.appendSlice(self.allocator, "{\"__metadata__\":{");
        for (metadata, 0..) |pair, i| {
            try head.print(self.allocator, "{s}{f}:{f}", .{ if (i == 0) "" else ",", std.json.fmt(pair[0], .{}), std.json.fmt(pair[1], .{}) });
        }
        try head.append(self.allocator, '}');
        try head.appendSlice(self.allocator, self.header.items);
        try head.append(self.allocator, '}');
        while (head.items.len % 8 != 0) try head.append(self.allocator, ' ');
        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, head.items.len, .little);

        var tmp_buf: [160]u8 = undefined;
        const tmp_name = try std.fmt.bufPrint(&tmp_buf, ".{s}.tmp", .{file_name});
        var file = try dir.createFile(io, tmp_name, .{});
        errdefer dir.deleteFile(io, tmp_name) catch {};
        {
            defer file.close(io);
            if (comptime @import("builtin").os.tag == .macos) {
                if (self.payload.items.len >= 64 << 20) {
                    _ = std.c.fcntl(file.handle, std.c.F.NOCACHE, @as(c_int, 1));
                }
            }
            try file.writeStreamingAll(io, &len_buf);
            try file.writeStreamingAll(io, head.items);
            try writeAllChunked(file, io, self.payload.items);
            try shard_mod.fullSync(file.handle);
        }
        try dir.rename(tmp_name, dir, file_name, io);
        try shard_mod.fullSyncDir(dir);
        self.header.clearRetainingCapacity();
        self.payload.clearRetainingCapacity();
        self.count = 0;
    }
};

pub const IndexEntry = struct { tensor: []u8, file: []u8 };
pub const Override = struct { base: []u8, bits: u32, group: u32 };

pub const Trunk = struct {
    allocator: std.mem.Allocator,
    index: std.ArrayList(IndexEntry) = .empty,
    overrides: std.ArrayList(Override) = .empty,
    shard_files: usize = 0,

    pub fn deinit(self: *Trunk) void {
        for (self.index.items) |e| {
            self.allocator.free(e.tensor);
            self.allocator.free(e.file);
        }
        self.index.deinit(self.allocator);
        for (self.overrides.items) |o| self.allocator.free(o.base);
        self.overrides.deinit(self.allocator);
    }
};

pub const ngram_marker = ".ple.ple_embedding.ngram_embedding.shard_";

pub fn qwenIsExpertOrNgram(key: []const u8) bool {
    return std.mem.indexOf(u8, key, ".mlp.experts.") != null or std.mem.indexOf(u8, key, ngram_marker) != null;
}

pub fn qwenServedName(buf: []u8, key: []const u8) ![]const u8 {
    const map = [_][2][]const u8{
        .{ "model.language_model.", "language_model.model." },
        .{ "mtp.", "language_model.mtp." },
        .{ "lm_head.", "language_model.lm_head." },
        .{ "model.visual.", "vision_tower." },
    };
    for (map) |m| {
        if (std.mem.startsWith(u8, key, m[0])) return std.fmt.bufPrint(buf, "{s}{s}", .{ m[1], key[m[0].len..] });
    }
    return error.UnknownSourceTensor;
}

pub fn bf16FromF32(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    // Preserve NaNs (quiet sNaNs and prevent qNaN carry wraparound into +-0.0).
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

const Bf16Words = @Vector(8, u32);
const Bf16Halves = @Vector(8, u16);
const Bf16Shift = @Vector(8, u5);

/// `bf16FromF32` over a whole slice, eight elements per vector: the identical integer expression on
/// `@Vector(8, u32)` lanes and the same `@truncate`, so every input (NaN, Inf, subnormals, ties) narrows to
/// the same bits.
pub fn bf16FromF32Slice(src: []const f32, out: []u16) void {
    std.debug.assert(out.len >= src.len);
    const bias: Bf16Words = @splat(0x7fff);
    const one: Bf16Words = @splat(1);
    const shift: Bf16Shift = @splat(16);
    const abs_mask: Bf16Words = @splat(0x7FFF_FFFF);
    const inf_bits: Bf16Words = @splat(0x7F80_0000);
    const qnan_bit: Bf16Words = @splat(0x0040);
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const bits: Bf16Words = @bitCast(src[i..][0..8].*);
        const is_nan = (bits & abs_mask) > inf_bits;
        const nan_out = (bits >> shift) | qnan_bit;
        const rounded = (bits +% bias +% ((bits >> shift) & one)) >> shift;
        const narrow: Bf16Halves = @truncate(@select(u32, is_nan, nan_out, rounded));
        out[i..][0..8].* = narrow;
    }
    while (i < src.len) : (i += 1) out[i] = bf16FromF32(src[i]);
}

pub const NgramSpec = struct { bits: u32 = 4, group: u32 = 32, in_safetensors: bool = false };
pub const NgramResult = struct { rows: u64, dim: usize, shards: usize };

/// Clones (APFS copy-on-write) or copies `src_name` into `dst_name` through a hidden temp file,
/// syncing the copy and the parent directory before publishing: a power loss never leaves a
/// partial shard under the published name that `--resume` would mistake for complete.
pub fn cloneOrCopyShard(io: std.Io, src_dir: std.Io.Dir, src_name: []const u8, out_dir: std.Io.Dir, dst_name: []const u8) !void {
    var tmp_buf: [256]u8 = undefined;
    const tmp_name = try std.fmt.bufPrint(&tmp_buf, ".{s}.tmp", .{dst_name});
    out_dir.deleteFile(io, tmp_name) catch {};
    errdefer out_dir.deleteFile(io, tmp_name) catch {};
    var cloned = false;
    if (@import("builtin").os.tag == .macos) {
        var sp: [std.fs.max_path_bytes]u8 = undefined;
        var dp: [std.fs.max_path_bytes]u8 = undefined;
        const sl = try src_dir.realPath(io, &sp);
        const dl = try out_dir.realPath(io, &dp);
        var sf: [std.fs.max_path_bytes]u8 = undefined;
        var df: [std.fs.max_path_bytes]u8 = undefined;
        const src_z = try std.fmt.bufPrintSentinel(&sf, "{s}/{s}", .{ sp[0..sl], src_name }, 0);
        const dst_z = try std.fmt.bufPrintSentinel(&df, "{s}/{s}", .{ dp[0..dl], tmp_name }, 0);
        const clonefile = struct {
            extern "c" fn clonefile(src: [*:0]const u8, dst: [*:0]const u8, flags: u32) c_int;
        }.clonefile;
        cloned = clonefile(src_z.ptr, dst_z.ptr, 0) == 0;
    }
    if (!cloned) {
        try src_dir.copyFile(src_name, out_dir, tmp_name, io, .{});
        var f = try out_dir.openFile(io, tmp_name, .{});
        defer f.close(io);
        try shard_mod.fullSync(f.handle);
    }
    try out_dir.rename(tmp_name, out_dir, dst_name, io);
    try shard_mod.fullSyncDir(out_dir);
}

pub const ExpertQuantSpec = struct {
    format: []const u8 = "stq",
    k_text: []const u8,
    codebook: []const u8,
    window: exl3.format.Window,
    /// The named constant table a table codebook decodes with, and its pinned digest.
    table: ?[]const u8 = null,
    digest: ?[]const u8 = null,
    provenance: []const [2][]const u8 = &.{},
};

/// The `expert_quant` stamp of a pack decoding with `dec` whose widest bank is `k_text`.
pub fn expertQuant(dec: exl3.format.Decode, k_text: []const u8, provenance: []const [2][]const u8) ExpertQuantSpec {
    const table = if (dec.table) |i| &exl3.codebook_tables.tables[i] else null;
    return .{
        .format = shard_mod.formatName(dec.codebook),
        .k_text = k_text,
        .codebook = @tagName(dec.codebook),
        .window = dec.window,
        .table = if (table) |tb| tb.name else null,
        .digest = if (table) |tb| tb.digest else null,
        .provenance = provenance,
    };
}

pub fn buildConfig(
    allocator: std.mem.Allocator,
    source_config: []const u8,
    trunk_bits: u32,
    trunk_group: u32,
    overrides: []const Override,
    ngram: ?NgramSpec,
    /// Null for routed experts kept dense (BF16): the config then names no expert quantization.
    eq_opt: ?ExpertQuantSpec,
) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, source_config, .{}) catch return error.UnknownSourceFormat;
    if (parsed != .object) return error.UnknownSourceFormat;
    var root = parsed.object;

    if (trunk_bits > 0) {
        var quant = std.json.ObjectMap.empty;
        try quant.put(a, "group_size", .{ .integer = trunk_group });
        try quant.put(a, "bits", .{ .integer = trunk_bits });
        try quant.put(a, "mode", .{ .string = "affine" });
        for (overrides) |o| {
            var entry = std.json.ObjectMap.empty;
            try entry.put(a, "bits", .{ .integer = o.bits });
            try entry.put(a, "group_size", .{ .integer = o.group });
            try entry.put(a, "mode", .{ .string = "affine" });
            try quant.put(a, try a.dupe(u8, o.base), .{ .object = entry });
        }
        try root.put(a, "quantization", .{ .object = quant });
        try root.put(a, "quantization_config", .{ .object = quant });
    } else {
        _ = root.orderedRemove("quantization");
        _ = root.orderedRemove("quantization_config");
    }

    if (ngram) |n| if (!n.in_safetensors) {
        var table = std.json.ObjectMap.empty;
        try table.put(a, "file", .{ .string = "ngram_table.bin" });
        try table.put(a, "bits", .{ .integer = n.bits });
        try table.put(a, "group_size", .{ .integer = n.group });
        try root.put(a, "ngram_table", .{ .object = table });
    };

    const eq = eq_opt orelse return std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = root }, .{ .whitespace = .indent_2 });
    var expert = std.json.ObjectMap.empty;
    try expert.put(a, "format", .{ .string = eq.format });
    try expert.put(a, "k", .{ .number_string = eq.k_text });
    try expert.put(a, "codebook", .{ .string = eq.codebook });
    try expert.put(a, "window", eq.window.jsonValue());
    if (eq.table) |name| try expert.put(a, "codebook_table", .{ .string = name });
    if (eq.digest) |d| try expert.put(a, "codebook_digest", .{ .string = d });
    try expert.put(a, "out_scales", .{ .string = "svh" });
    for (eq.provenance) |pair| try expert.put(a, pair[0], .{ .string = pair[1] });
    try root.put(a, "expert_quant", .{ .object = expert });

    return std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = root }, .{ .whitespace = .indent_2 });
}

/// An index entry naming `file` for every tensor of the safetensors file at `path`; returns the data bytes they span.
pub fn appendShardEntries(allocator: std.mem.Allocator, path: [:0]const u8, file: []const u8, entries: *std.ArrayList(IndexEntry)) !u64 {
    return appendEntries(allocator, path, file, entries, .tensors);
}

/// The `__pad__.` gap tensors of a pair-major shard, in data order; `appendShardEntries` leaves them out.
pub fn appendPadEntries(allocator: std.mem.Allocator, path: [:0]const u8, file: []const u8, entries: *std.ArrayList(IndexEntry)) !void {
    _ = try appendEntries(allocator, path, file, entries, .pads);
}

fn appendEntries(allocator: std.mem.Allocator, path: [:0]const u8, file: []const u8, entries: *std.ArrayList(IndexEntry), which: enum { tensors, pads }) !u64 {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.PackShardMissing;
    defer _ = std.c.close(fd);
    var len_buf: [8]u8 = undefined;
    try source.preadAll(fd, &len_buf, 0);
    const len = std.mem.readInt(u64, &len_buf, .little);
    if (len > 128 << 20) return error.BadSafetensorsHeader;
    const header = try allocator.alloc(u8, len);
    defer allocator.free(header);
    try source.preadAll(fd, header, 8);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, header, .{}) catch return error.BadSafetensorsHeader;
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadSafetensorsHeader;
    var total: u64 = 0;
    var it = parsed.value.object.iterator();
    while (it.next()) |t| {
        if (std.mem.eql(u8, t.key_ptr.*, "__metadata__")) continue;
        if (std.mem.startsWith(u8, t.key_ptr.*, "__pad__.") != (which == .pads)) continue;
        const v = t.value_ptr.*;
        if (v != .object) return error.BadSafetensorsHeader;
        const offs = v.object.get("data_offsets") orelse return error.BadSafetensorsHeader;
        if (offs != .array or offs.array.items.len != 2 or offs.array.items[0] != .integer or offs.array.items[1] != .integer) return error.BadSafetensorsHeader;
        const lo = std.math.cast(u64, offs.array.items[0].integer) orelse return error.BadSafetensorsHeader;
        const hi = std.math.cast(u64, offs.array.items[1].integer) orelse return error.BadSafetensorsHeader;
        if (hi < lo) return error.BadSafetensorsHeader;
        total += hi - lo;
        const tensor = try allocator.dupe(u8, t.key_ptr.*);
        errdefer allocator.free(tensor);
        const owner = try allocator.dupe(u8, file);
        errdefer allocator.free(owner);
        try entries.append(allocator, .{ .tensor = tensor, .file = owner });
    }
    return total;
}

pub fn buildIndex(allocator: std.mem.Allocator, entries: []const IndexEntry, total_size: u64) ![]u8 {
    const order = try allocator.alloc(usize, entries.len);
    defer allocator.free(order);
    for (order, 0..) |*o, i| o.* = i;
    std.mem.sortUnstable(usize, order, entries, struct {
        fn lt(e: []const IndexEntry, a: usize, b: usize) bool {
            return std.mem.lessThan(u8, e[a].tensor, e[b].tensor);
        }
    }.lt);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator, "{{\"metadata\":{{\"total_size\":{d}}},\"weight_map\":{{", .{total_size});
    for (order, 0..) |idx, i| {
        try out.print(allocator, "{s}{f}:{f}", .{ if (i == 0) "" else ",", std.json.fmt(entries[idx].tensor, .{}), std.json.fmt(entries[idx].file, .{}) });
    }
    try out.appendSlice(allocator, "}}");
    return out.toOwnedSlice(allocator);
}

fn sidecarWanted(name: []const u8, kind: std.Io.File.Kind) bool {
    if ((kind != .file and kind != .sym_link) or name.len == 0 or name[0] == '.') return false;
    const skip_suffix = [_][]const u8{ ".safetensors", ".bin", ".pt", ".pth", ".gguf", ".orig-262k" };
    for (skip_suffix) |suf| if (std.mem.endsWith(u8, name, suf)) return false;
    if (std.mem.eql(u8, name, "config.json") or std.mem.eql(u8, name, "model.safetensors.index.json")) return false;
    return true;
}

pub fn copySidecars(allocator: std.mem.Allocator, io: std.Io, src_dir: std.Io.Dir, out_dir: std.Io.Dir) !usize {
    var names = std.ArrayList([]u8).empty;
    defer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }
    var has_root_tokenizer = false;
    var has_root_template = false;
    var it = src_dir.iterate();
    while (try it.next(io)) |entry| {
        if (sidecarWanted(entry.name, entry.kind)) {
            if (std.mem.eql(u8, entry.name, "tokenizer.json")) has_root_tokenizer = true;
            if (std.mem.eql(u8, entry.name, "chat_template.jinja")) has_root_template = true;
            try names.ensureUnusedCapacity(allocator, 1);
            names.appendAssumeCapacity(try allocator.dupe(u8, entry.name));
        }
    }
    for (names.items) |n| try src_dir.copyFile(n, out_dir, n, io, .{});
    var copied = names.items.len;
    for ([_]struct { present: bool, compat: []const u8, dest: []const u8 }{
        .{ .present = has_root_tokenizer, .compat = "tokenizer-compat/tokenizer.json", .dest = "tokenizer.json" },
        .{ .present = has_root_template, .compat = "tokenizer-compat/chat_template.jinja", .dest = "chat_template.jinja" },
    }) |f| {
        if (!f.present) {
            if (src_dir.copyFile(f.compat, out_dir, f.dest, io, .{})) |_| {
                copied += 1;
            } else |err| switch (err) {
                error.FileNotFound, error.NotDir => {},
                else => return err,
            }
        }
    }
    return copied;
}

pub const fixture = struct {
    const hidden = 128;

    fn bf16Bytes(allocator: std.mem.Allocator, rows: usize, cols: usize, seed: u64) ![]u8 {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        const out = try allocator.alloc(u8, rows * cols * 2);
        for (0..rows * cols) |i| {
            const v: u16 = @truncate(@as(u32, @bitCast(r.floatNorm(f32) * 0.05)) >> 16);
            std.mem.writeInt(u16, out[i * 2 ..][0..2], v, .little);
        }
        return out;
    }

    pub const Spec = struct { name: []const u8, dtype: []const u8, shape: []const usize };

    pub fn write(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, specs: []const Spec) !void {
        var b = ShardBuilder.init(allocator);
        defer b.deinit();
        for (specs, 0..) |spec, i| {
            var n: usize = 1;
            for (spec.shape) |d| n *= d;
            const bytes = if (std.mem.eql(u8, spec.dtype, "BF16")) try bf16Bytes(allocator, n, 1, 100 + i) else blk: {
                const buf = try allocator.alloc(u8, n * 4);
                @memset(buf, 0);
                break :blk buf;
            };
            defer allocator.free(bytes);
            try b.add(spec.name, spec.dtype, spec.shape, bytes);
        }
        try b.flush(io, dir, "model.safetensors", &.{});
    }
};

test "pack: config gains the quantization block, the n-gram table and the expert_quant stamp; the index sorts" {
    const t = std.testing;
    const io = t.io;
    const src_cfg =
        \\{"model_type":"qwen4_exp","text_config":{"hidden_size":2560,"num_experts":512},"tie_word_embeddings":false}
    ;
    var overrides = [_]Override{.{ .base = @constCast("language_model.lm_head"), .bits = 8, .group = 128 }};
    const prov = [_][2][]const u8{ .{ "quantizer", "ldlq-rotated" }, .{ "calib_tokens", "65536" } };
    const out = try buildConfig(t.allocator, src_cfg, 8, 64, &overrides, .{}, .{ .k_text = "2.5", .codebook = "spec1", .window = .w15, .table = "spec1-w15", .digest = "37f72431", .provenance = &prov });
    defer t.allocator.free(out);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, out, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try t.expectEqualStrings("qwen4_exp", root.get("model_type").?.string);
    const q = root.get("quantization").?.object;
    try t.expectEqual(@as(i64, 8), q.get("bits").?.integer);
    try t.expectEqual(@as(i64, 64), q.get("group_size").?.integer);
    try t.expectEqual(@as(i64, 128), q.get("language_model.lm_head").?.object.get("group_size").?.integer);
    try t.expect(root.get("quantization_config") != null);
    try t.expectEqualStrings("ngram_table.bin", root.get("ngram_table").?.object.get("file").?.string);
    const eq = root.get("expert_quant").?.object;
    try t.expectEqualStrings("stq", eq.get("format").?.string);
    try t.expectEqual(@as(f64, 2.5), eq.get("k").?.float);
    try t.expectEqual(@as(i64, 15), eq.get("window").?.integer);
    try t.expectEqualStrings("65536", eq.get("calib_tokens").?.string);

    const entries = [_]IndexEntry{
        .{ .tensor = @constCast("b.weight"), .file = @constCast("model-trunk-00000.safetensors") },
        .{ .tensor = @constCast("a.weight"), .file = @constCast("layer-0.safetensors") },
    };
    const index = try buildIndex(t.allocator, &entries, 1234);
    defer t.allocator.free(index);
    try t.expect(std.mem.indexOf(u8, index, "\"a.weight\"").? < std.mem.indexOf(u8, index, "\"b.weight\"").?);
    const ip = try std.json.parseFromSlice(std.json.Value, t.allocator, index, .{});
    defer ip.deinit();
    try t.expectEqual(@as(i64, 1234), ip.value.object.get("metadata").?.object.get("total_size").?.integer);

    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    for ([_][]const u8{ "tokenizer.json", "chat_template.jinja", "config.json", "model-00001.safetensors", "pytorch_model.bin", ".gitattributes" }) |n| {
        try src_dir.dir.writeFile(io, .{ .sub_path = n, .data = "x" });
    }
    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();
    try t.expectEqual(@as(usize, 2), try copySidecars(t.allocator, io, src_dir.dir, out_dir.dir));
    try out_dir.dir.access(io, "tokenizer.json", .{});
    try expectError(error.FileNotFound, out_dir.dir.access(io, "config.json", .{}));
}

test "pack: a table codebook's stamp names its table and digest, and the engine's config parser takes it" {
    const t = std.testing;
    const dec = exl3.format.Decode{ .codebook = .spec1, .window = .w15, .table = exl3.codebook_tables.indexOf("spec1-w15") };
    const out = try buildConfig(t.allocator, "{\"model_type\":\"qwen4_exp\"}", 8, 64, &.{}, null, expertQuant(dec, "3", &.{}));
    defer t.allocator.free(out);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, out, .{});
    defer parsed.deinit();
    const eq = parsed.value.object.get("expert_quant").?.object;
    try t.expectEqualStrings("stq", eq.get("format").?.string);
    try t.expectEqualStrings("spec1-w15", eq.get("codebook_table").?.string);
    try t.expectEqualStrings("37f72431", eq.get("codebook_digest").?.string);
    const spec = try exl3.parseExpertQuant(parsed.value.object);
    try t.expectEqual(@as(u32, 48), spec.rate.n);
    try t.expectEqual(dec.table, spec.table);
    const p1 = expertQuant(.{ .codebook = .pair1, .window = .w16, .table = exl3.codebook_tables.indexOf("pair1-w16-v1") }, "2", &.{});
    try t.expectEqualStrings("stq", p1.format);
    try t.expectEqualStrings("pair1-w16-v1", p1.table.?);
    try t.expectEqualStrings("c089b4eb", p1.digest.?);
}

fn modelsRoot(buf: []u8, name: []const u8) error{SkipZigTest}![]const u8 {
    const root = std.c.getenv("SUSHI_MODELS_DIR") orelse return error.SkipZigTest;
    const text = std.mem.span(root);
    if (text.len == 0 or !std.fs.path.isAbsolute(text)) return error.SkipZigTest;
    return std.fmt.bufPrint(buf, "{s}/{s}", .{ text, name }) catch error.SkipZigTest;
}

test "pack: the trunk plan names every tensor of a served Qwen pack and quantizes the same ones" {
    const t = std.testing;
    const io = t.io;
    var src_buf: [std.fs.max_path_bytes]u8 = undefined;
    var served_buf: [std.fs.max_path_bytes]u8 = undefined;
    const src_path = try modelsRoot(&src_buf, "Qwen/Qwen3.8-Flash-Next");
    const served_path = try modelsRoot(&served_buf, "Qwen3.8-Flash-Next-Sushi-2.6bpw");
    var src_dir = std.Io.Dir.cwd().openDir(io, src_path, .{ .iterate = true }) catch return error.SkipZigTest;
    defer src_dir.close(io);
    var served_dir = std.Io.Dir.cwd().openDir(io, served_path, .{}) catch return error.SkipZigTest;
    defer served_dir.close(io);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir);
    defer src.deinit();
    const raw = try served_dir.readFileAlloc(io, "model.safetensors.index.json", t.allocator, .limited(64 << 20));
    defer t.allocator.free(raw);
    const index = try std.json.parseFromSlice(std.json.Value, t.allocator, raw, .{});
    defer index.deinit();
    const wm = index.value.object.get("weight_map").?.object;

    var planned: usize = 0;
    var it = src.tensors.iterator();
    while (it.next()) |e| {
        const key = e.key_ptr.*;
        if (qwenIsExpertOrNgram(key)) continue;
        var nb: [256]u8 = undefined;
        const served = try qwenServedName(&nb, key);
        const action = source.trunkSpecForTensor(.qwen4_exp, key, e.value_ptr.dtype, e.value_ptr.shape, 8, 64);
        planned += 1;
        switch (action) {
            .retain_source, .retain_plus_one, .retain_conv_last, .retain_channels_last => try t.expect(wm.contains(served)),
            .affine => {
                const base = served[0 .. served.len - ".weight".len];
                var sb: [272]u8 = undefined;
                try t.expect(wm.contains(try std.fmt.bufPrint(&sb, "{s}.scales", .{base})));
                try t.expect(wm.contains(try std.fmt.bufPrint(&sb, "{s}.biases", .{base})));
                try t.expect(wm.contains(served));
            },
        }
    }
    try t.expect(planned > 1000);
    var extra: usize = 0;
    var wit = wm.iterator();
    while (wit.next()) |e| {
        const name = e.key_ptr.*;
        if (std.mem.indexOf(u8, name, ".switch_mlp.") != null or std.mem.endsWith(u8, name, ".weight_scale")) continue;
        if (std.mem.endsWith(u8, name, ".scales") or std.mem.endsWith(u8, name, ".biases")) continue;
        extra += 1;
    }
    try t.expectEqual(planned, extra);
}

test "pack: a shard of more than 2 GiB is written whole" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var b = ShardBuilder.init(t.allocator);
    defer b.deinit();
    const big = try std.heap.page_allocator.alloc(u8, (2 << 30) + 4096);
    defer std.heap.page_allocator.free(big);
    big[big.len - 1] = 7;
    try b.add("big", "U8", &.{big.len}, big);
    const payload = b.size();
    try b.flush(io, tmp.dir, "big.safetensors", &.{});
    var f = try tmp.dir.openFile(io, "big.safetensors", .{});
    defer f.close(io);
    const stat = try f.stat(io);
    try t.expect(stat.size > payload);
    var tail: [1]u8 = undefined;
    try t.expectEqual(@as(usize, 1), try f.readPositionalAll(io, &tail, stat.size - 1));
    try t.expectEqual(@as(u8, 7), tail[0]);
}

test "pack: a file read in chunks gives the bytes of one read, and a short file is refused" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var data: [1000]u8 = undefined;
    for (&data, 0..) |*b, i| b.* = @truncate(i *% 31);
    try tmp.dir.writeFile(io, .{ .sub_path = "f.bin", .data = &data });
    var file = try tmp.dir.openFile(io, "f.bin", .{});
    defer file.close(io);
    var got: [990]u8 = undefined;
    try readAllChunked(file, io, &got, 10, 7);
    try t.expectEqualSlices(u8, data[10..], &got);
    var long: [995]u8 = undefined;
    try expectError(error.FileTooShort, readAllChunked(file, io, &long, 10, 7));
}

test "pack: a config states an unquantized n-gram table as 16 bits, group 0" {
    const t = std.testing;
    const out = try buildConfig(t.allocator, "{\"model_type\":\"qwen4_exp\"}", 8, 64, &.{}, .{ .bits = 16, .group = 0 }, .{ .k_text = "5", .codebook = "spec1", .window = .w15, .table = "spec1-w15", .digest = "37f72431" });
    defer t.allocator.free(out);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, out, .{});
    defer parsed.deinit();
    const ngram = parsed.value.object.get("ngram_table").?.object;
    try t.expectEqual(@as(i64, 16), ngram.get("bits").?.integer);
    try t.expectEqual(@as(i64, 0), ngram.get("group_size").?.integer);
}

test "pack: openOutputDir refuses --resume on missing or empty dir without creating it, and hasPublishedShard ignores hidden temps" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const missing = try std.fmt.allocPrint(t.allocator, "{s}/missing", .{root});
    defer t.allocator.free(missing);
    try expectError(error.ResumeNothingToResume, openOutputDir(io, missing, true));
    try expectError(error.FileNotFound, tmp.dir.access(io, "missing", .{}));

    try tmp.dir.createDirPath(io, "empty");
    const empty_p = try std.fmt.allocPrint(t.allocator, "{s}/empty", .{root});
    defer t.allocator.free(empty_p);
    try expectError(error.ResumeNothingToResume, openOutputDir(io, empty_p, true));

    // Fresh open succeeds on empty dir; non-empty dir refuses with OutputNotEmpty.
    var fresh = try openOutputDir(io, empty_p, false);
    defer fresh.close(io);
    try fresh.writeFile(io, .{ .sub_path = ".layer-0.safetensors.tmp", .data = "tmp" });
    try expectError(error.OutputNotEmpty, openOutputDir(io, empty_p, false));

    // Hidden temp shard does not count as a published shard.
    var resumed = try openOutputDir(io, empty_p, true);
    defer resumed.close(io);
    try t.expect(!try hasPublishedShard(io, resumed));
    try resumed.writeFile(io, .{ .sub_path = "model-layer-00.safetensors", .data = "shard" });
    try t.expect(try hasPublishedShard(io, resumed));

    // Completed pack with config.json returns ResumePackComplete.
    try resumed.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
    try expectError(error.ResumePackComplete, openOutputDir(io, empty_p, true));
}

test "pack: copySidecars promotes tokenizer-compat/tokenizer.json when root tokenizer.json is absent" {
    const t = std.testing;
    const io = t.io;
    var src = t.tmpDir(.{ .iterate = true });
    defer src.cleanup();
    var out = t.tmpDir(.{ .iterate = true });
    defer out.cleanup();

    try src.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"bos\":\"a\"}" });
    try src.dir.createDirPath(io, "tokenizer-compat");
    try src.dir.writeFile(io, .{ .sub_path = "tokenizer-compat/tokenizer.json", .data = "{\"compat\":true}" });

    try t.expectEqual(@as(usize, 2), try copySidecars(t.allocator, io, src.dir, out.dir));
    const got = try out.dir.readFileAlloc(io, "tokenizer.json", t.allocator, .limited(1024));
    defer t.allocator.free(got);
    try t.expectEqualStrings("{\"compat\":true}", got);

    // When root tokenizer.json exists, it wins over tokenizer-compat/tokenizer.json.
    var out2 = t.tmpDir(.{ .iterate = true });
    defer out2.cleanup();
    try src.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"root\":true}" });
    try t.expectEqual(@as(usize, 2), try copySidecars(t.allocator, io, src.dir, out2.dir));
    const got2 = try out2.dir.readFileAlloc(io, "tokenizer.json", t.allocator, .limited(1024));
    defer t.allocator.free(got2);
    try t.expectEqualStrings("{\"root\":true}", got2);
}

test "pack: cloneOrCopyShard stages through temp file so failures preserve existing destination" {
    const t = std.testing;
    const io = t.io;
    var src = t.tmpDir(.{ .iterate = true });
    defer src.cleanup();
    var out = t.tmpDir(.{ .iterate = true });
    defer out.cleanup();

    try out.dir.writeFile(io, .{ .sub_path = "ngram-00000.safetensors", .data = "OLD_CONTENT" });
    // Missing source must fail without deleting the existing destination or leaving a temp file.
    try expectError(error.FileNotFound, cloneOrCopyShard(io, src.dir, "missing.safetensors", out.dir, "ngram-00000.safetensors"));
    const preserved = try out.dir.readFileAlloc(io, "ngram-00000.safetensors", t.allocator, .limited(1024));
    defer t.allocator.free(preserved);
    try t.expectEqualStrings("OLD_CONTENT", preserved);
    try expectError(error.FileNotFound, out.dir.access(io, ".ngram-00000.safetensors.tmp", .{}));

    // Present source atomically replaces destination and leaves no temp file.
    try src.dir.writeFile(io, .{ .sub_path = "src.safetensors", .data = "NEW_CONTENT" });
    try cloneOrCopyShard(io, src.dir, "src.safetensors", out.dir, "ngram-00000.safetensors");
    const replaced = try out.dir.readFileAlloc(io, "ngram-00000.safetensors", t.allocator, .limited(1024));
    defer t.allocator.free(replaced);
    try t.expectEqualStrings("NEW_CONTENT", replaced);
    try expectError(error.FileNotFound, out.dir.access(io, ".ngram-00000.safetensors.tmp", .{}));

    // A failed publish (a directory blocks the rename) removes the staged temp file.
    try out.dir.createDirPath(io, "blocked.safetensors");
    try expectError(error.IsDir, cloneOrCopyShard(io, src.dir, "src.safetensors", out.dir, "blocked.safetensors"));
    try expectError(error.FileNotFound, out.dir.access(io, ".blocked.safetensors.tmp", .{}));
}

test "pack: a shard write that fails removes its temp file" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var b = ShardBuilder.init(t.allocator);
    defer b.deinit();
    try b.add("x", "BF16", &.{1}, &.{ 0, 0 });

    // A file-size limit makes the first write fail after the temp file exists.
    const saved = try std.posix.getrlimit(.FSIZE);
    defer std.posix.setrlimit(.FSIZE, saved) catch {};
    const ignore = std.posix.Sigaction{ .handler = .{ .handler = std.posix.SIG.IGN }, .mask = std.posix.sigemptyset(), .flags = 0 };
    var saved_act: std.posix.Sigaction = undefined;
    std.posix.sigaction(std.posix.SIG.XFSZ, &ignore, &saved_act);
    defer std.posix.sigaction(std.posix.SIG.XFSZ, &saved_act, null);
    try std.posix.setrlimit(.FSIZE, .{ .cur = 4, .max = saved.max });

    try expectError(error.FileTooBig, b.flush(io, tmp.dir, "model.safetensors", &.{}));
    try expectError(error.FileNotFound, tmp.dir.access(io, ".model.safetensors.tmp", .{}));
}

test "pack: the eight-lane bf16 narrowing equals bf16FromF32 for every input" {
    const t = std.testing;
    const lens = [_]usize{
        0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1024, 4096,
    };
    var prng = std.Random.DefaultPrng.init(81);
    const r = prng.random();
    for (lens) |n| {
        const src = try t.allocator.alloc(f32, n);
        defer t.allocator.free(src);
        const want = try t.allocator.alloc(u16, n);
        defer t.allocator.free(want);
        const got = try t.allocator.alloc(u16, n);
        defer t.allocator.free(got);
        for (src) |*v| v.* = r.floatNorm(f32);
        for (src, 0..) |v, i| want[i] = bf16FromF32(v);
        bf16FromF32Slice(src, got);
        try t.expectEqualSlices(u16, want, got);
    }
}

test "pack: the eight-lane bf16 narrowing keeps every NaN, Inf, subnormal and tie" {
    const t = std.testing;
    const specials = [_]u32{
        0x0000_0000, 0x8000_0000, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0xFFC0_0000,
        0x0000_0001, 0x807F_FFFF, 0x7F7F_FFFF, 0xFF7F_FFFF, 0x3F80_0000, 0xBF80_0000,
        0x0080_0000, 0x8080_0000, 0x7FFF_FFFF, 0x3F80_8000, 0x3F80_7FFF, 0x7F7F_8000,
        0x7F7F_FFFF, 0x0000_8000, 0x0000_7FFF, 0xFFFF_8000, 0xFFFF_FFFF,
    };
    const n = specials.len * 8;
    const src = try t.allocator.alloc(f32, n);
    defer t.allocator.free(src);
    const want = try t.allocator.alloc(u16, n);
    defer t.allocator.free(want);
    const got = try t.allocator.alloc(u16, n);
    defer t.allocator.free(got);
    for (0..n) |i| src[i] = @bitCast(specials[i % specials.len]);
    for (src, 0..) |v, i| want[i] = bf16FromF32(v);
    bf16FromF32Slice(src, got);
    try t.expectEqualSlices(u16, want, got);

    // Every tie: the low half exactly 0x8000 must round to the even neighbour.
    const ties = try t.allocator.alloc(f32, 1 << 12);
    defer t.allocator.free(ties);
    const tie_want = try t.allocator.alloc(u16, ties.len);
    defer t.allocator.free(tie_want);
    const tie_got = try t.allocator.alloc(u16, ties.len);
    defer t.allocator.free(tie_got);
    for (ties, 0..) |*v, i| v.* = @bitCast(@as(u32, @intCast(i)) << 16 | 0x8000);
    for (ties, 0..) |v, i| tie_want[i] = bf16FromF32(v);
    bf16FromF32Slice(ties, tie_got);
    try t.expectEqualSlices(u16, tie_want, tie_got);
}

test "pack: bf16FromF32 and bf16FromF32Slice preserve all NaNs, Infs, zeros, and RNE finite values" {
    // Universal 2^32 correctness proved in proof/pair1/Pair1SWAR.lean (bf16FromF32Safe_correct, bf16FromF32_exact_non_nan).
    const t = std.testing;
    // Regression witnesses for qNaN wraparound (-> +-0.0) and sNaN -> +-Inf, plus boundary Infs/zeros/ties.
    const nan_cases = [_]struct { in_bits: u32, want: u16 }{
        .{ .in_bits = 0xFFFF_FFFF, .want = 0xFFFF }, // negative qNaN (previously 0x0000 = +0.0)
        .{ .in_bits = 0x7FFF_FFFF, .want = 0x7FFF }, // positive qNaN (previously 0x8000 = -0.0)
        .{ .in_bits = 0x7F80_0001, .want = 0x7FC0 }, // positive sNaN (previously 0x7F80 = +Inf)
        .{ .in_bits = 0xFF80_0001, .want = 0xFFC0 }, // negative sNaN (previously 0xFF80 = -Inf)
        .{ .in_bits = 0x7F80_7FFF, .want = 0x7FC0 }, // positive sNaN upper boundary
        .{ .in_bits = 0xFF80_7FFF, .want = 0xFFC0 }, // negative sNaN upper boundary
    };
    const non_nan_cases = [_]struct { in_bits: u32, want: u16 }{
        .{ .in_bits = 0x0000_0000, .want = 0x0000 }, // +0.0
        .{ .in_bits = 0x8000_0000, .want = 0x8000 }, // -0.0
        .{ .in_bits = 0x7F80_0000, .want = 0x7F80 }, // +Inf
        .{ .in_bits = 0xFF80_0000, .want = 0xFF80 }, // -Inf
        .{ .in_bits = 0x7F7F_FFFF, .want = 0x7F80 }, // max finite f32 rounds to +Inf
        .{ .in_bits = 0x3F80_8000, .want = 0x3F80 }, // tie-to-even -> even
        .{ .in_bits = 0x3F81_8000, .want = 0x3F82 }, // tie-to-even -> even
        .{ .in_bits = 0x0000_8001, .want = 0x0001 }, // subnormal above half
    };

    var all_in: [nan_cases.len + non_nan_cases.len]f32 = undefined;
    var all_want: [nan_cases.len + non_nan_cases.len]u16 = undefined;
    var all_got: [nan_cases.len + non_nan_cases.len]u16 = undefined;
    for (nan_cases, 0..) |c, i| {
        const f: f32 = @bitCast(c.in_bits);
        const got = bf16FromF32(f);
        try t.expectEqual(c.want, got);
        try t.expect((got & 0x7FFF) > 0x7F80 and (got & 0x0040) != 0);
        all_in[i] = f;
        all_want[i] = c.want;
    }
    for (non_nan_cases, 0..) |c, i| {
        const f: f32 = @bitCast(c.in_bits);
        try t.expectEqual(c.want, bf16FromF32(f));
        all_in[nan_cases.len + i] = f;
        all_want[nan_cases.len + i] = c.want;
    }
    bf16FromF32Slice(&all_in, &all_got);
    try t.expectEqualSlices(u16, &all_want, &all_got);
}

test "pair1 window 16+18 manifest roundtrips through the engine" {
    const t = std.testing;
    const dec = exl3.format.Decode{ .codebook = .pair1, .window = .w16_18, .table = exl3.codebook_tables.indexOf("pair1-w16-v1") };
    const out = try buildConfig(t.allocator, "{}", 8, 64, &.{}, null, expertQuant(dec, "4", &.{}));
    defer t.allocator.free(out);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, out, .{});
    defer parsed.deinit();
    const spec = try exl3.parseExpertQuant(parsed.value.object);
    try t.expectEqual(dec.window, spec.window);
    try t.expectEqual(dec.table, spec.table);
}
