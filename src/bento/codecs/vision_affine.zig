//! `bento vision`: a Step-5-Preview pack's vision tower rewritten as affine 8
//! (`docs/step5-arch.md`).
//! The tower's matrices (`visionAffine`) become affine triples at the tower's group (`visionGroup`); a matrix no
//! group fits stays BF16 and `vision_quant.bf16_kept` names it; the tower's other tensors are kept as stored. Every
//! vision tensor moves into `model-vision.safetensors`. A shard that held one is written again without it (its
//! metadata and other tensors' bytes as they were); every other file is cloned copy-on-write. The index points the
//! tower at the new shard and `config.json` gains `vision_quant`. The source pack is never written.
const std = @import("std");
const io_util = @import("tensor_host").io_util;
const host = @import("tensor_host");
const source = @import("../core/source.zig");
const affine = @import("affine.zig");
const pack = @import("../core/pack.zig");
const shard = @import("../core/shard.zig");
const trunk_from = @import("../core/trunk_from.zig");
const types = @import("types.zig");
const expectError = @import("../core/test_expect.zig").expectError;

const has_step5 = !@hasDecl(host, "has_step5") or host.has_step5;

pub const vision_file = types.vision_affine.vision_file;
pub const bits: u32 = 8;

pub const Options = types.vision_affine.Options;
pub const Summary = types.vision_affine.Summary;

extern "c" fn clonefile(src: [*:0]const u8, dst: [*:0]const u8, flags: u32) c_int;

/// A source shard's header and tensors in data order.
const Shard = struct {
    header: trunk_from.Header,
    fd: std.c.fd_t,

    fn open(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, root: []const u8, name: []const u8) !Shard {
        var header = try trunk_from.readHeader(a, io, dir, name);
        errdefer header.parsed.deinit();
        const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ root, name }, 0);
        defer a.free(path);
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.SourceOpenFailed;
        return .{ .header = header, .fd = fd };
    }

    fn close(self: *Shard) void {
        _ = std.c.close(self.fd);
        self.header.parsed.deinit();
    }

    fn entry(self: *const Shard, name: []const u8) !Entry {
        const v = self.header.root.get(name) orelse return error.IndexedTensorMissing;
        return Entry.of(name, v);
    }

    fn read(self: *const Shard, a: std.mem.Allocator, e: Entry) ![]align(2) u8 {
        const bytes = try a.alignedAlloc(u8, .of(u16), e.end - e.start);
        errdefer a.free(bytes);
        try source.preadAll(self.fd, bytes, 8 + self.header.len + e.start);
        return bytes;
    }
};

const Entry = struct {
    name: []const u8,
    dtype: []const u8,
    shape: [max_dims]usize = undefined,
    rank: usize,
    start: u64,
    end: u64,

    const max_dims = 8;

    fn of(name: []const u8, v: std.json.Value) !Entry {
        if (v != .object) return error.BadSafetensorsHeader;
        const dt = v.object.get("dtype") orelse return error.BadSafetensorsHeader;
        const sh = v.object.get("shape") orelse return error.BadSafetensorsHeader;
        const offs = v.object.get("data_offsets") orelse return error.BadSafetensorsHeader;
        if (dt != .string or sh != .array or offs != .array or offs.array.items.len != 2 or sh.array.items.len > max_dims) return error.BadSafetensorsHeader;
        var e: Entry = .{ .name = name, .dtype = dt.string, .rank = sh.array.items.len, .start = try offset(offs.array.items[0]), .end = try offset(offs.array.items[1]) };
        if (e.end < e.start) return error.BadSafetensorsHeader;
        for (sh.array.items, e.shape[0..e.rank]) |d, *o| o.* = try offset(d);
        return e;
    }

    fn offset(x: std.json.Value) !u64 {
        if (x != .integer) return error.BadSafetensorsHeader;
        return std.math.cast(u64, x.integer) orelse error.BadSafetensorsHeader;
    }

    fn dims(self: *const Entry) []const usize {
        return self.shape[0..self.rank];
    }

    fn elems(self: *const Entry) ?u64 {
        var n: u64 = 1;
        for (self.dims()) |d| n = std.math.mul(u64, n, d) catch return null;
        return n;
    }

    fn lessThan(_: void, x: Entry, y: Entry) bool {
        return x.start < y.start;
    }
};

fn isStep5Vision(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "vision_model.") or std.mem.startsWith(u8, name, "vit_large_projector.");
}

const TowerKind = union(enum) {
    step5: if (has_step5) host.step5_config.VisionConfig else void,

    fn isVisionName(self: TowerKind, name: []const u8) bool {
        return switch (self) {
            .step5 => isStep5Vision(name),
        };
    }

    fn affineMatrix(self: TowerKind, name: []const u8) ?[2]u64 {
        return switch (self) {
            .step5 => |v| if (comptime has_step5) host.step5_census.visionAffine(v, name) else unreachable,
        };
    }

    fn isKeptMatrix(self: TowerKind, name: []const u8) bool {
        return switch (self) {
            .step5 => |v| if (comptime has_step5) host.step5_census.visionKept(v, name) else unreachable,
        };
    }

    fn keptInter(self: TowerKind) u32 {
        return switch (self) {
            .step5 => |v| if (comptime has_step5) v.mlp_inter else unreachable,
        };
    }
};

pub fn run(a: std.mem.Allocator, io: std.Io, opts: Options) !Summary {
    const cwd = std.Io.Dir.cwd();
    var src = try cwd.openDir(io, opts.model_dir, .{ .iterate = true });
    defer src.close(io);
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const src_root = root_buf[0..try src.realPath(io, &root_buf)];

    const config_raw = try src.readFileAlloc(io, "config.json", a, .limited(16 << 20));
    defer a.free(config_raw);
    const arch = try source.identifyConfigJson(a, config_raw);
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    const config = std.json.parseFromSliceLeaky(std.json.Value, ar, config_raw, .{}) catch return error.SourceConfigInvalid;
    if (config != .object) return error.SourceConfigInvalid;
    var tower: TowerKind = undefined;
    var group: u32 = 0;
    if (arch == .step5_vl) {
        if (comptime !has_step5) return error.ArchitectureNotConvertible;
        const cfg = try host.step5_config.parseSlice(a, config_raw);
        const v = cfg.vision_config orelse return error.Step5NoVisionTower;
        if (v.quant != null) return error.VisionAlreadyAffine;
        group = host.step5_config.visionGroup(v.width) orelse return error.VisionGroupUnsupported;
        tower = .{ .step5 = v };
    } else {
        return error.ArchitectureNotConvertible;
    }
    if (src.statFile(io, vision_file, .{})) |_| return error.VisionShardExists else |_| {}

    const index_raw = src.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 << 20)) catch |err|
        return if (err == error.FileNotFound) error.IndexMissing else err;
    defer a.free(index_raw);
    const index = std.json.parseFromSliceLeaky(std.json.Value, ar, index_raw, .{}) catch return error.BadSafetensorsIndex;
    if (index != .object) return error.BadSafetensorsIndex;
    const wm_val = index.object.getPtr("weight_map") orelse return error.BadSafetensorsIndex;
    if (wm_val.* != .object) return error.BadSafetensorsIndex;
    const wm = &wm_val.object;

    // The tower's names in order, each with the shard the index names for it, and those shards.
    const Owned = struct { name: []const u8, file: []const u8 };
    var names = std.ArrayList(Owned).empty;
    defer names.deinit(a);
    var owners: std.StringArrayHashMapUnmanaged(void) = .empty;
    defer owners.deinit(a);
    {
        var it = wm.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.* != .string) return error.BadSafetensorsIndex;
            if (!tower.isVisionName(e.key_ptr.*)) continue;
            try names.append(a, .{ .name = e.key_ptr.*, .file = e.value_ptr.string });
            try owners.put(a, e.value_ptr.string, {});
        }
    }
    if (names.items.len == 0) return error.Step5NoVisionTower;
    std.mem.sortUnstable(Owned, names.items, {}, struct {
        fn lt(_: void, x: Owned, y: Owned) bool {
            return std.mem.lessThan(u8, x.name, y.name);
        }
    }.lt);

    try io_util.makeDirPath(io, opts.out_dir);
    var out = try cwd.openDir(io, opts.out_dir, .{ .iterate = true });
    defer out.close(io);
    {
        var it = out.iterate();
        if (try it.next(io) != null) return error.OutputNotEmpty;
    }

    var shards = std.StringHashMap(Shard).init(a);
    defer {
        var it = shards.valueIterator();
        while (it.next()) |s| s.close();
        shards.deinit();
    }
    for (owners.keys()) |name| {
        var sh = try Shard.open(a, io, src, src_root, name);
        errdefer sh.close();
        try shards.put(name, sh);
    }

    var summary = Summary{ .group = group };
    var removed: u64 = 0;
    // Each shard that held a vision tensor, written again without it.
    for (owners.keys()) |file| {
        const sh = shards.getPtr(file).?;
        var kept = std.ArrayList(Entry).empty;
        defer kept.deinit(a);
        var metadata = std.ArrayList([2][]const u8).empty;
        defer metadata.deinit(a);
        var it = sh.header.root.iterator();
        while (it.next()) |e| {
            if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) {
                if (e.value_ptr.* != .object) return error.BadSafetensorsHeader;
                var mit = e.value_ptr.object.iterator();
                while (mit.next()) |m| {
                    if (m.value_ptr.* != .string) return error.BadSafetensorsHeader;
                    try metadata.append(a, .{ m.key_ptr.*, m.value_ptr.string });
                }
                continue;
            }
            const en = try Entry.of(e.key_ptr.*, e.value_ptr.*);
            const owner = wm.get(e.key_ptr.*) orelse std.json.Value{ .null = {} };
            if (tower.isVisionName(e.key_ptr.*) and owner == .string and std.mem.eql(u8, owner.string, file)) {
                removed += en.end - en.start;
                continue;
            }
            try kept.append(a, en);
        }
        if (kept.items.len == 0) continue;
        std.mem.sortUnstable(Entry, kept.items, {}, Entry.lessThan);
        var b = pack.ShardBuilder.init(a);
        defer b.deinit();
        for (kept.items) |*en| {
            const bytes = try sh.read(a, en.*);
            defer a.free(bytes);
            try b.add(en.name, en.dtype, en.dims(), bytes);
        }
        try b.flush(io, out, file, metadata.items);
        summary.rewritten += 1;
    }

    // The tower: its matrices as affine triples, the rest as stored.
    var b = pack.ShardBuilder.init(a);
    defer b.deinit();
    var bf16_kept = std.json.Array.init(ar);
    var reason_buf: [96]u8 = undefined;
    const reason = try std.fmt.bufPrint(&reason_buf, "input width {d} divides by no affine group (32, 64, 128)", .{tower.keptInter()});
    for (names.items) |owned| {
        const name = owned.name;
        const sh = shards.getPtr(owned.file).?;
        const en = try sh.entry(name);
        const bytes = try sh.read(a, en);
        defer a.free(bytes);
        summary.bytes_before += bytes.len;
        const matrix = tower.affineMatrix(name) orelse {
            if (tower.isKeptMatrix(name)) {
                if (!std.mem.eql(u8, en.dtype, "BF16")) return error.VisionMatrixShape;
                var k = std.json.ObjectMap.empty;
                try k.put(ar, "tensor", .{ .string = name });
                try k.put(ar, "reason", .{ .string = reason });
                try bf16_kept.append(.{ .object = k });
                summary.kept += 1;
                summary.kept_bytes += bytes.len;
            }
            try b.add(name, en.dtype, en.dims(), bytes);
            summary.stored += 1;
            continue;
        };
        const expected_elems = std.math.mul(u64, matrix[0], matrix[1]) catch return error.VisionMatrixShape;
        const expected_bytes = std.math.mul(u64, expected_elems, 2) catch return error.VisionMatrixShape;
        const got_elems = en.elems() orelse return error.VisionMatrixShape;
        if (!std.mem.eql(u8, en.dtype, "BF16") or en.rank != 2 or got_elems != expected_elems or en.shape[0] != matrix[0] or bytes.len != expected_bytes) {
            std.log.err("{s}: {s} {d} values (rank {d}, {d} bytes), the tower's matrix is BF16 [{d}, {d}]", .{ name, en.dtype, got_elems, en.rank, bytes.len, matrix[0], matrix[1] });
            return error.VisionMatrixShape;
        }
        const out_rows: usize = @intCast(matrix[0]);
        const in: usize = @intCast(matrix[1]);
        var t = try affine.quantizeAffineBf16(a, std.mem.bytesAsSlice(u16, bytes), out_rows, in, bits, group);
        defer t.deinit(a);
        const base = if (std.mem.endsWith(u8, name, ".weight")) name[0 .. name.len - ".weight".len] else name;
        var nb: [2][160]u8 = undefined;
        try b.add(name, "U32", &.{ out_rows, t.w_cols }, std.mem.sliceAsBytes(t.weight));
        try b.add(try std.fmt.bufPrint(&nb[0], "{s}.scales", .{base}), "BF16", &.{ out_rows, t.s_cols }, std.mem.sliceAsBytes(t.scales));
        try b.add(try std.fmt.bufPrint(&nb[1], "{s}.biases", .{base}), "BF16", &.{ out_rows, t.s_cols }, std.mem.sliceAsBytes(t.biases));
        summary.quantized += 1;
    }
    var group_buf: [8]u8 = undefined;
    var bits_buf: [8]u8 = undefined;
    var metadata = std.ArrayList([2][]const u8).empty;
    defer metadata.deinit(a);
    try metadata.appendSlice(a, &.{
        .{ "format", "affine" },
        .{ "bits", try std.fmt.bufPrint(&bits_buf, "{d}", .{bits}) },
        .{ "group_size", try std.fmt.bufPrint(&group_buf, "{d}", .{group}) },
        .{ "encoder", opts.version },
    });
    if (revisionOf(config.object)) |rev| try metadata.append(a, .{ "pack_revision", rev });

    // The index: the tower's names at the new shard, with each triple's grids.
    var entries = std.ArrayList(pack.IndexEntry).empty;
    defer {
        for (entries.items) |e| {
            a.free(e.tensor);
            a.free(e.file);
        }
        entries.deinit(a);
    }
    try b.flush(io, out, vision_file, metadata.items);
    const vision_path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ opts.out_dir, vision_file }, 0);
    defer a.free(vision_path);
    summary.bytes_after = try pack.appendShardEntries(a, vision_path, vision_file, &entries);
    for (names.items) |owned| _ = wm.orderedRemove(owned.name);
    for (entries.items) |e| try wm.put(ar, e.tensor, .{ .string = vision_file });
    const meta = index.object.getPtr("metadata") orelse return error.BadSafetensorsIndex;
    if (meta.* != .object) return error.BadSafetensorsIndex;
    const total = meta.object.get("total_size") orelse return error.BadSafetensorsIndex;
    if (total != .integer or total.integer < removed) return error.BadSafetensorsIndex;
    try meta.object.put(ar, "total_size", .{ .integer = total.integer - @as(i64, @intCast(removed)) + @as(i64, @intCast(summary.bytes_after)) });

    // Every other file of the pack, cloned.
    {
        var it = src.iterate();
        while (try it.next(io)) |e| {
            if (e.name[0] == '.' or std.mem.eql(u8, e.name, "config.json") or
                std.mem.eql(u8, e.name, "model.safetensors.index.json") or owners.contains(e.name)) continue;
            const from = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ src_root, e.name }, 0);
            defer a.free(from);
            const to = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ opts.out_dir, e.name }, 0);
            defer a.free(to);
            // A clone needs --out on the pack's volume: a copy of the pack is not made in its place.
            if (clonefile(from.ptr, to.ptr, 0) != 0) {
                std.log.err("cannot clone {s} into {s}: --out must be on the pack's volume", .{ from, opts.out_dir });
                return error.CloneFailed;
            }
            summary.cloned += 1;
        }
    }

    const index_body = try std.json.Stringify.valueAlloc(a, index, .{});
    defer a.free(index_body);
    try shard.writeAtomicSynced(io, out, "model.safetensors.index.json", index_body);

    var q = std.json.ObjectMap.empty;
    try q.put(ar, "format", .{ .string = "affine" });
    try q.put(ar, "bits", .{ .integer = bits });
    try q.put(ar, "group_size", .{ .integer = group });
    try q.put(ar, "bf16_kept", .{ .array = bf16_kept });
    try q.put(ar, "encoder", .{ .string = opts.version });
    var root = config.object;
    try root.put(ar, "vision_quant", .{ .object = q });
    const config_body = try std.json.Stringify.valueAlloc(a, std.json.Value{ .object = root }, .{ .whitespace = .indent_2 });
    defer a.free(config_body);
    // The config is written last: a folder without one is an unfinished pass.
    try shard.writeAtomicSynced(io, out, "config.json", config_body);
    return summary;
}

fn revisionOf(root: std.json.ObjectMap) ?[]const u8 {
    const rev = root.get("pack_revision") orelse return null;
    if (rev != .object) return null;
    const id = rev.object.get("id") orelse return null;
    return if (id == .string) id.string else null;
}

const testing = std.testing;
const st = @import("../core/safetensors.zig");

fn sha(io: std.Io, dir: std.Io.Dir, name: []const u8) ![32]u8 {
    const raw = try dir.readFileAlloc(io, name, testing.allocator, .limited(1 << 30));
    defer testing.allocator.free(raw);
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(raw, &out, .{});
    return out;
}

/// A whole shard, its header parsed.
const Whole = struct {
    raw: []align(4) u8,
    file: st.File,

    fn open(io: std.Io, dir: std.Io.Dir, name: []const u8) !Whole {
        const a = testing.allocator;
        const bytes = try dir.readFileAlloc(io, name, a, .limited(1 << 30));
        defer a.free(bytes);
        const raw = try a.alignedAlloc(u8, .of(u32), bytes.len);
        errdefer a.free(raw);
        @memcpy(raw, bytes);
        return .{ .raw = raw, .file = try st.parse(a, raw) };
    }

    fn close(self: *Whole) void {
        self.file.deinit(testing.allocator);
        testing.allocator.free(self.raw);
    }
};

fn bf16(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

test "step5 vision affine8: tower moves into model-vision as affine-8 triples validated by step5_config and step5_census (STEP5_BF16_TINY)" {
    if (comptime !has_step5) return;
    const src_env = std.c.getenv("STEP5_BF16_TINY") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const out_dir = try std.fmt.allocPrint(a, "{s}/step5-va8", .{root});
    defer a.free(out_dir);

    const summary = try run(a, io, .{ .model_dir = std.mem.span(src_env), .out_dir = out_dir, .version = "test" });
    var out = try std.Io.Dir.cwd().openDir(io, out_dir, .{ .iterate = true });
    defer out.close(io);
    const config_raw = try out.readFileAlloc(io, "config.json", a, .limited(1 << 20));
    defer a.free(config_raw);
    const cfg = try host.step5_config.parseSlice(a, config_raw);
    const v = cfg.vision_config.?;
    try testing.expectEqual(@as(?host.step5_config.VisionQuant, .{ .bits = 8, .group = 64 }), v.quant);
    // Tiny vision: 2 blocks * 4 linears + 2 downsamplers + 1 projector = 11 affine-8 matrices; 0 kept BF16 matrices.
    try testing.expectEqual(@as(usize, 11), summary.quantized);
    try testing.expectEqual(@as(usize, 0), summary.kept);
    try testing.expect(summary.bytes_after < summary.bytes_before);

    // Every tensor in `model-vision.safetensors` is admitted by `step5_census.roleOf` under the stamped config.
    var vis_w = try Whole.open(io, out, vision_file);
    defer vis_w.close();
    var vit = vis_w.file.tensors.keyIterator();
    while (vit.next()) |name| {
        const e = try host.step5_census.roleOf(&cfg, name.*);
        try testing.expect(e.role == .vision or e.role == .projector);
    }
    try testing.expect(vis_w.file.tensors.get("vision_model.transformer.resblocks.0.attn.in_proj_weight.scales") != null);
    try testing.expect(vis_w.file.tensors.get("vision_model.vit_downsampler1.scales") != null);
    try testing.expect(vis_w.file.tensors.get("vit_large_projector.scales") != null);
    try testing.expect(vis_w.file.tensors.get("vision_model.conv1.scales") == null);

    // Repeat run is refused as `VisionAlreadyAffine`.
    const again = try std.fmt.allocPrint(a, "{s}/again", .{root});
    defer a.free(again);
    try expectError(error.VisionAlreadyAffine, run(a, io, .{ .model_dir = out_dir, .out_dir = again, .version = "test" }));
}

test "step5 vision affine8: vision-only shard produces no orphan empty shard and preserves clean index" {
    if (comptime !has_step5) return;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try a.dupe(u8, path_buf[0..try tmp.dir.realPath(io, &path_buf)]);
    defer a.free(root);
    const src_dir = try std.fmt.allocPrint(a, "{s}/src", .{root});
    defer a.free(src_dir);
    const out_dir = try std.fmt.allocPrint(a, "{s}/out", .{root});
    defer a.free(out_dir);
    try tmp.dir.createDirPath(io, "src");
    var sd = try tmp.dir.openDir(io, "src", .{});
    defer sd.close(io);

    // Minimal valid Step-5 config with a 1-block vision tower (width=64 -> group=64).
    const cfg_json =
        \\{
        \\  "model_type": "step5_vl",
        \\  "image_token_id": 200,
        \\  "text_config": {
        \\    "model_type": "step5",
        \\    "hidden_size": 128,
        \\    "intermediate_size": 256,
        \\    "num_hidden_layers": 1,
        \\    "vocab_size": 256,
        \\    "rms_norm_eps": 1e-5,
        \\    "max_position_embeddings": 1024,
        \\    "rope_theta": 10000.0,
        \\    "eos_token_id": [1, 2],
        \\    "num_attention_heads": 4,
        \\    "num_attention_groups": 2,
        \\    "head_dim": 32,
        \\    "layer_types": ["sliding_attention"],
        \\    "sliding_window": 8,
        \\    "use_moe": false
        \\  },
        \\  "vision_config": {
        \\    "model_type": "perception_encoder",
        \\    "image_size": 28,
        \\    "patch_size": 14,
        \\    "width": 64,
        \\    "layers": 1,
        \\    "heads": 2,
        \\    "mlp_ratio": 2.0
        \\  }
        \\}
    ;
    try sd.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    // Shard 1: text-only shard (cloned untouched).
    var text_b = pack.ShardBuilder.init(a);
    defer text_b.deinit();
    const norm_f32: [128]f32 = @splat(0.0);
    try text_b.add("model.norm.weight", "F32", &.{128}, std.mem.sliceAsBytes(&norm_f32));
    try text_b.flush(io, sd, "model-text-00001.safetensors", &.{});

    // Shard 2: vision-only shard (all tensors move to model-vision.safetensors -> zero kept tensors!).
    var vit_b = pack.ShardBuilder.init(a);
    defer vit_b.deinit();
    var prng = std.Random.DefaultPrng.init(0x51a8_0001);
    const conv1 = try a.alloc(u16, 64 * 3 * 14 * 14);
    defer a.free(conv1);
    @memset(conv1, 0x3c00);
    const in_proj = try a.alloc(u16, 192 * 64);
    defer a.free(in_proj);
    for (in_proj) |*v| v.* = @truncate(@as(u32, @bitCast(prng.random().floatNorm(f32) * 0.25)) >> 16);
    const ln1: [64]u16 = @splat(0x3f80);
    const proj = try a.alloc(u16, 128 * 256);
    defer a.free(proj);
    for (proj) |*v| v.* = @truncate(@as(u32, @bitCast(prng.random().floatNorm(f32) * 0.25)) >> 16);
    try vit_b.add("vision_model.conv1.weight", "BF16", &.{ 64, 3, 14, 14 }, std.mem.sliceAsBytes(conv1));
    try vit_b.add("vision_model.transformer.resblocks.0.attn.in_proj_weight", "BF16", &.{ 192, 64 }, std.mem.sliceAsBytes(in_proj));
    try vit_b.add("vision_model.transformer.resblocks.0.ln_1.weight", "BF16", &.{64}, std.mem.sliceAsBytes(&ln1));
    try vit_b.add("vit_large_projector.weight", "BF16", &.{ 128, 256 }, std.mem.sliceAsBytes(proj));
    try vit_b.flush(io, sd, "model-vit-00001.safetensors", &.{});

    const total_src: u64 = 128 * 4 + (conv1.len + in_proj.len + ln1.len + proj.len) * 2;
    const idx_json = try std.fmt.allocPrint(a,
        \\{{
        \\  "metadata": {{"total_size": {d}}},
        \\  "weight_map": {{
        \\    "model.norm.weight": "model-text-00001.safetensors",
        \\    "vision_model.conv1.weight": "model-vit-00001.safetensors",
        \\    "vision_model.transformer.resblocks.0.attn.in_proj_weight": "model-vit-00001.safetensors",
        \\    "vision_model.transformer.resblocks.0.ln_1.weight": "model-vit-00001.safetensors",
        \\    "vit_large_projector.weight": "model-vit-00001.safetensors"
        \\  }}
        \\}}
    , .{total_src});
    defer a.free(idx_json);
    try sd.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx_json });

    const summary = try run(a, io, .{ .model_dir = src_dir, .out_dir = out_dir, .version = "test" });
    try testing.expectEqual(@as(usize, 0), summary.rewritten);
    try testing.expectEqual(@as(usize, 1), summary.cloned);
    try testing.expectEqual(@as(usize, 2), summary.quantized);
    try testing.expectEqual(@as(usize, 2), summary.stored);

    var out = try std.Io.Dir.cwd().openDir(io, out_dir, .{ .iterate = true });
    defer out.close(io);
    // Vision-only shard must NOT exist as an orphan 0-tensor shard on disk.
    try expectError(error.FileNotFound, out.statFile(io, "model-vit-00001.safetensors", .{}));
    _ = try out.statFile(io, "model-text-00001.safetensors", .{});
    _ = try out.statFile(io, vision_file, .{});

    // Index references only model-text-00001.safetensors and model-vision.safetensors, with exact total_size.
    const out_idx_raw = try out.readFileAlloc(io, "model.safetensors.index.json", a, .limited(1 << 20));
    defer a.free(out_idx_raw);
    const out_idx = try std.json.parseFromSlice(std.json.Value, a, out_idx_raw, .{});
    defer out_idx.deinit();
    const wm = out_idx.value.object.get("weight_map").?.object;
    try testing.expectEqual(@as(usize, 1 + 2 * 3 + 2), wm.count());
    var wit = wm.iterator();
    var files = std.StringHashMap(Whole).init(a);
    defer {
        var fit = files.valueIterator();
        while (fit.next()) |f| f.close();
        files.deinit();
    }
    var sum_bytes: u64 = 0;
    while (wit.next()) |e| {
        const fname = e.value_ptr.string;
        try testing.expect(!std.mem.eql(u8, fname, "model-vit-00001.safetensors"));
        const g = try files.getOrPut(fname);
        if (!g.found_existing) g.value_ptr.* = try Whole.open(io, out, fname);
        sum_bytes += g.value_ptr.file.tensors.get(e.key_ptr.*).?.bytes.len;
    }
    try testing.expectEqual(@as(i64, @intCast(sum_bytes)), out_idx.value.object.get("metadata").?.object.get("total_size").?.integer);
}

test "vision_affine: Entry.elems detects u64 overflow without panicking" {
    const t = std.testing;
    var overflow_entry = Entry{ .name = "w", .dtype = "BF16", .rank = 2, .start = 0, .end = 0 };
    overflow_entry.shape[0] = std.math.maxInt(usize);
    overflow_entry.shape[1] = 2;
    try t.expect(overflow_entry.elems() == null);

    var ok_entry = Entry{ .name = "w", .dtype = "BF16", .rank = 2, .start = 0, .end = 16 };
    ok_entry.shape[0] = 2;
    ok_entry.shape[1] = 4;
    try t.expectEqual(@as(?u64, 8), ok_entry.elems());
}
