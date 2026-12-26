//! Consolidated text and vision checkpoint. Only the inference thread publishes Cooler handles.
const std = @import("std");
const st = @import("../safetensors.zig");
const expert_io = @import("../expert_io_types.zig");
const api = @import("../tensor/api.zig");
const mw = @import("../model_weights.zig");
const schema = @import("mistral5_weights.zig");
const types = @import("mistral5_types.zig");
const codec_slice = @import("../tp/codec_slice.zig");
const Config = @import("mistral5_config.zig").Config;

pub const SliceSpec = union(enum) {
    none,
    /// Axis-0 contiguous slice [lo..hi) (or axis-1 of [1, N] fast6 scales).
    rows: struct { lo: usize, hi: usize },
    /// Axis-1 (column) slice [lo..hi) of a 2D [N, full_cols] matrix.
    cols: struct { lo: usize, hi: usize },
    /// K-axis slice of a FAST6-G1 [N, wordsForK(full_k)] weight matrix over groups [g_lo..g_hi).
    cols_fast6_g1: struct { full_k: usize, g_lo: usize, g_hi: usize },
};

pub fn slicedShape(full_shape: []const c_int, slice: SliceSpec, out_buf: *[8]c_int) ![]const c_int {
    if (slice == .none) return full_shape;
    if (full_shape.len == 0 or full_shape.len > 8) return error.InvalidWeightShape;
    @memcpy(out_buf[0..full_shape.len], full_shape);
    switch (slice) {
        .none => {},
        .rows => |r| {
            if (r.lo >= r.hi) return error.InvalidWeightShape;
            // FAST6-G1 scales have shape [1, N]; row-slicing the projection slices N along axis 1.
            const axis: usize = if (full_shape.len == 2 and full_shape[0] == 1) 1 else 0;
            if (r.hi > @as(usize, @intCast(full_shape[axis]))) return error.InvalidWeightShape;
            out_buf[axis] = @intCast(r.hi - r.lo);
        },
        .cols => |c| {
            if (full_shape.len != 2 or c.lo >= c.hi or c.hi > @as(usize, @intCast(full_shape[1])))
                return error.InvalidWeightShape;
            out_buf[1] = @intCast(c.hi - c.lo);
        },
        .cols_fast6_g1 => |g| {
            if (full_shape.len != 2 or g.full_k == 0 or g.full_k % 128 != 0 or g.g_lo >= g.g_hi or g.g_hi > g.full_k / 128)
                return error.InvalidWeightShape;
            const local_k: c_int = @intCast((g.g_hi - g.g_lo) * 128);
            out_buf[1] = schema.fast6Words(local_k);
        },
    }
    return out_buf[0..full_shape.len];
}

fn slicePieceRows(part: Piece, full_shape: []const c_int, lo: usize, hi: usize) !Piece {
    const elem = part.entry.wire_dtype.itemSize();
    const is_1_by_n = full_shape.len == 2 and full_shape[0] == 1;
    const total_rows: usize = @intCast(if (is_1_by_n) full_shape[1] else full_shape[0]);
    if (lo >= hi or hi > total_rows) return error.InvalidWeightShape;
    var row_stride_elems: usize = 1;
    if (!is_1_by_n) {
        for (full_shape[1..]) |d| row_stride_elems = std.math.mul(usize, row_stride_elems, @intCast(d)) catch return error.InvalidWeightShape;
    }
    const row_bytes = std.math.mul(usize, row_stride_elems, elem) catch return error.InvalidWeightShape;
    const byte_off = std.math.mul(usize, lo, row_bytes) catch return error.InvalidWeightShape;
    const byte_len = std.math.mul(usize, hi - lo, row_bytes) catch return error.InvalidWeightShape;
    if (byte_off + byte_len > part.entry.nbytes) return error.InvalidWeightShape;
    var out = part;
    out.offset += byte_off;
    out.entry.nbytes = byte_len;
    return out;
}
const mxfp8 = @import("sushi_mxfp8");
const Allocator = std.mem.Allocator;
pub const ReadOp = expert_io.ReadOp;
pub const index_name = "consolidated.safetensors.index.json";

pub fn isVisionKey(name: []const u8) bool {
    inline for (.{ "vision_encoder.", "patch_merger.", "vision_language_adapter.", "pre_mm_projector_norm." }) |prefix|
        if (std.mem.startsWith(u8, name, prefix)) return true;
    return false;
}

pub fn isTrunkExpertKey(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "layers.") and std.mem.indexOf(u8, name, ".experts.") != null;
}

const Piece = struct {
    fd: std.c.fd_t,
    offset: u64,
    entry: st.HeaderEntry,
    padding: usize = 0,
    fn read(self: Piece, dst: []u8) ReadOp {
        std.debug.assert(dst.len == self.entry.nbytes);
        return .{ .fd = self.fd, .offset = self.offset, .dst = dst };
    }
};

fn checkedBytes(shape: []const c_int, elem_bytes: usize) !usize {
    var total: usize = elem_bytes;
    for (shape) |dim| {
        if (dim <= 0) return error.InvalidWeightShape;
        total = std.math.mul(usize, total, @intCast(dim)) catch return error.InvalidWeightShape;
    }
    return total;
}

pub fn outputBytes(shape: []const c_int, kind: schema.Kind) !usize {
    const elem: usize = switch (kind) {
        .bf16, .f16, .u16 => 2,
        .f32, .widen, .i32, .u32 => 4,
        else => 1,
    };
    return checkedBytes(shape, elem);
}

pub const Source = struct {
    io: std.Io,
    arena: std.heap.ArenaAllocator,
    files: std.ArrayList(std.Io.File) = .empty,
    shard_names: std.AutoHashMapUnmanaged(std.c.fd_t, []const u8) = .empty,
    entries: std.StringHashMapUnmanaged(Piece) = .empty,
    has_vision: bool = false,

    pub fn open(io: std.Io, allocator: Allocator, dir: std.Io.Dir) !Source {
        var self = Source{ .io = io, .arena = .init(allocator) };
        errdefer self.deinit();
        const a = self.arena.allocator();
        const raw = try dir.readFileAlloc(io, index_name, a, .limited(64 << 20));
        const root = try std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{});
        if (root != .object) return error.InvalidSafetensorsIndex;
        const map = root.object.get("weight_map") orelse return error.InvalidSafetensorsIndex;
        if (map != .object or map.object.count() == 0) return error.InvalidSafetensorsIndex;
        var shards: std.StringHashMapUnmanaged(void) = .empty;
        for (map.object.values()) |value| {
            if (value != .string or !std.mem.endsWith(u8, value.string, ".safetensors") or
                std.mem.indexOfAny(u8, value.string, "/\\\x00") != null) return error.InvalidShardName;
            try shards.put(a, value.string, {});
        }
        try self.files.ensureTotalCapacity(a, shards.count());
        var it = shards.keyIterator();
        var seen: usize = 0;
        while (it.next()) |path| {
            const file = try dir.openFile(io, path.*, .{});
            self.files.appendAssumeCapacity(file);
            try self.shard_names.put(a, file.handle, path.*);
            const header = try st.readHeaderFile(io, a, file);
            for (header.entries) |entry| {
                const assigned = map.object.get(entry.key) orelse return error.UnindexedWeight;
                if (!std.mem.eql(u8, assigned.string, path.*)) return error.WrongShard;
                const data_off = std.math.add(u64, header.data_start, entry.offset) catch return error.TruncatedWeight;
                const data_end = std.math.add(u64, data_off, entry.nbytes) catch return error.TruncatedWeight;
                if (header.file_size > 0 and data_end > header.file_size) return error.TruncatedWeight;
                const gop = try self.entries.getOrPut(a, entry.key);
                if (gop.found_existing) return error.DuplicateWeight;
                gop.value_ptr.* = .{ .fd = file.handle, .offset = data_off, .entry = entry };
                seen += 1;
                if (isVisionKey(entry.key)) self.has_vision = true;
            }
        }
        if (seen != map.object.count()) {
            if (!@import("build_options").test_seams) @import("../log.zig").err("[mistral5] MissingWeight: seen={d} != index={d}\n", .{ seen, map.object.count() });
            return error.MissingWeight;
        }
        return self;
    }
    pub fn deinit(self: *Source) void {
        for (self.files.items) |f| f.close(self.io);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn piece(self: *const Source, name: []const u8, shape: []const c_int, kind: schema.Kind) !Piece {
        const part = self.entries.get(name) orelse {
            if (!@import("build_options").test_seams) @import("../log.zig").err("[mistral5] MissingWeight in Source.piece: {s}\n", .{name});
            return error.MissingWeight;
        };
        if (!std.mem.eql(c_int, shape, part.entry.shape)) return error.InvalidWeightShape;
        const dt = part.entry.wire_dtype;
        const valid = switch (kind) {
            .bf16 => dt == .bf16,
            .widen => dt == .bf16 or dt == .f32,
            .i8 => dt == .i8,
            .i32 => dt == .i32,
            .f16 => dt == .f16,
            .u32 => dt == .u32,
            .u16 => dt == .u16,
            .u8 => dt == .u8,
            .f32 => dt == .f32,
            .experts => dt == .u8 or dt == .f8_e8m0,
            .fp8 => dt == .bf16 or dt == .f8_e4m3,
            .scale => dt == .f32 or dt == .f8_e8m0 or dt == .u8,
        };
        if (!valid) return error.InvalidWeightDtype;
        const wire_bytes = try checkedBytes(shape, dt.itemSize());
        if (part.entry.nbytes != wire_bytes) return error.InvalidWeightShape;
        return part;
    }

    pub fn pair1Count(self: *const Source, p: []const u8) !usize {
        var buf: [192]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, "{s}experts.pair1_meta", .{p});
        const part = self.entries.get(key) orelse return error.MissingWeight;
        _ = try schema.Pair1Meta.length(part.entry.shape);
        const groups: usize = @intCast(part.entry.shape[0]);
        const prefix = key[0 .. key.len - "pair1_meta".len];
        var count: usize = 0;
        var keys = self.entries.keyIterator();
        while (keys.next()) |name| {
            if (std.mem.startsWith(u8, name.*, prefix)) count += 1;
        }
        const columns = @import("../pair1_slots.zig").columns;
        if (count != 1 + groups * columns.len) return error.UnknownWeight;
        for (0..groups) |g| {
            for (columns) |column| {
                const field = try std.fmt.bufPrint(&buf, "{s}experts.g{d}.{s}", .{ p, g, column });
                if (!self.entries.contains(field)) return error.UnknownWeight;
            }
        }
        return count;
    }

    pub fn stack(self: *Source, prefix: []const u8, suffix: []const u8, shape: *const [3]c_int) ![]const Piece {
        if (shape[0] <= 0) return error.InvalidWeightShape;
        return self.stackRange(prefix, suffix, shape, 0, @intCast(shape[0]));
    }

    pub fn stackRange(self: *Source, prefix: []const u8, suffix: []const u8, shape: *const [3]c_int, lo: usize, hi: usize) ![]const Piece {
        if (shape[0] <= 0 or lo >= hi or hi > @as(usize, @intCast(shape[0]))) return error.InvalidWeightShape;
        const parts = try self.arena.allocator().alloc(Piece, hi - lo);
        var buf: [192]u8 = undefined;
        for (parts, 0..) |*part, i| {
            const key = try std.fmt.bufPrint(&buf, "{s}experts.{d}.{s}", .{ prefix, lo + i, suffix });
            part.* = try self.piece(key, shape[1..], .experts);
        }
        return parts;
    }
};

pub fn enqueue(parts: []const Piece, dst: []u8, ops: []ReadOp) void {
    var pos: usize = 0;
    for (parts, ops) |part, *op| {
        const end = pos + part.entry.nbytes;
        op.* = part.read(dst[pos..end]);
        pos = end + part.padding;
        if (part.padding != 0) @memset(dst[end..pos], if (std.mem.endsWith(u8, part.entry.key, ".weight_scale")) 127 else 0);
    }
    std.debug.assert(pos == dst.len);
}
pub fn readBatch(allocator: Allocator, ops: []const ReadOp) !void {
    var pool = expert_io.IoPool.init(allocator, expert_io.IoPool.default_workers);
    defer pool.deinit();
    try pool.readBatch(ops);
}

const Output = struct {
    name: []const u8,
    shape: []const c_int,
    full_shape: []const c_int = &.{},
    kind: schema.Kind,
    slice: SliceSpec = .none,
    parts: []const Piece = &.{},
    initial: []const u8 = &.{},
    size: usize,
    slot: mw.WeightArena.Slot = undefined,

    fn bytes(self: Output, arena: *const mw.WeightArena) []u8 {
        return arena.sliceBytes(self.slot, self.size);
    }
};

pub const Plan = struct {
    src: *Source,
    outputs: std.ArrayList(Output) = .empty,
    consumed: usize = 0,
    checks: std.ArrayList(ScaleCheck) = .empty,
    skip_trunk_experts: bool = false,

    pub fn skipTrunkExperts(self: *const Plan) bool {
        return self.skip_trunk_experts;
    }

    pub fn fusedFast6G1(self: *Plan, p: []const u8, out_name: []const u8, names: []const []const u8, rows: []const c_int, k: c_int) !schema.DenseLin {
        return self.fusedFast6G1Sliced(p, out_name, names, rows, null, k);
    }

    pub fn fusedFast6G1Sliced(
        self: *Plan,
        p: []const u8,
        out_name: []const u8,
        names: []const []const u8,
        full_rows: []const c_int,
        row_ranges: ?[]const [2]usize,
        k: c_int,
    ) !schema.DenseLin {
        const a = self.src.arena.allocator();
        if (names.len != full_rows.len or k <= 0 or @rem(k, 128) != 0) return error.InvalidGeometry;
        if (row_ranges) |rr| if (rr.len != names.len) return error.InvalidGeometry;
        var local_rows_buf: [8]c_int = undefined;
        if (names.len > local_rows_buf.len) return error.InvalidGeometry;
        for (full_rows, 0..) |fn_r, idx| {
            local_rows_buf[idx] = if (row_ranges) |rr| @intCast(rr[idx][1] - rr[idx][0]) else fn_r;
        }
        const total = try schema.projectionRows(local_rows_buf[0..names.len]);
        const words = schema.fast6Words(k);
        inline for (.{ ".weight", ".scales" }, .{ schema.Kind.i32, schema.Kind.f32 }) |suffix, kind| {
            const parts = try a.alloc(Piece, names.len);
            for (names, full_rows, parts, 0..) |name, n, *part, idx| {
                const key = try std.mem.concat(a, u8, &.{ p, name, suffix });
                const fshape: [2]c_int = if (kind == .i32) .{ n, words } else .{ 1, n };
                var piece = try self.src.piece(key, &fshape, kind);
                if (row_ranges) |rr| {
                    piece = try slicePieceRows(piece, &fshape, rr[idx][0], rr[idx][1]);
                }
                part.* = piece;
            }
            const shape = try a.dupe(c_int, if (kind == .i32) &.{ total, words } else &.{ 1, total });
            try self.outputs.append(a, .{ .name = try std.mem.concat(a, u8, &.{ p, out_name, suffix }), .shape = shape, .parts = parts, .kind = kind, .size = try checkedBytes(shape, 4) });
        }
        self.consumed += 2 * names.len;
        return .{ .mode = .fast6_g1, .weight = api.none };
    }

    pub fn conv(self: *Plan, p: []const u8, rows: [3]c_int, k: c_int) !api.Arr {
        return self.convSliced(p, rows, null, k);
    }

    pub fn convSliced(self: *Plan, p: []const u8, full_rows: [3]c_int, row_ranges: ?[3][2]usize, k: c_int) !api.Arr {
        const a = self.src.arena.allocator();
        const parts = try a.alloc(Piece, 3);
        var local_rows: [3]c_int = full_rows;
        for (schema.convNames, full_rows, parts, 0..) |name, n, *part, idx| {
            const fshape = [2]c_int{ n, k };
            var piece = try self.src.piece(try std.mem.concat(a, u8, &.{ p, name }), &fshape, .bf16);
            if (row_ranges) |rr| {
                piece = try slicePieceRows(piece, &fshape, rr[idx][0], rr[idx][1]);
                local_rows[idx] = @intCast(rr[idx][1] - rr[idx][0]);
            }
            part.* = piece;
        }
        const shape = try a.dupe(c_int, &.{ try schema.convRows(local_rows), k });
        try self.outputs.append(a, .{ .name = try std.mem.concat(a, u8, &.{ p, "attention.conv" }), .shape = shape, .kind = .bf16, .parts = parts, .size = try checkedBytes(shape, 2) });
        self.consumed += 3;
        return api.none;
    }

    pub fn hasField(self: *const Plan, p: []const u8, suffix: []const u8) bool {
        var buf: [192]u8 = undefined;
        const key = std.fmt.bufPrint(&buf, "{s}experts.{s}", .{ p, suffix }) catch return false;
        return self.src.entries.get(key) != null;
    }

    pub fn pair1Meta(self: *Plan, p: []const u8) !schema.Pair1Meta {
        const a = self.src.arena.allocator();
        const key = try std.mem.concat(a, u8, &.{ p, "experts.pair1_meta" });
        const part = self.src.entries.get(key) orelse return error.MissingWeight;
        const shape = part.entry.shape;
        const len = try schema.Pair1Meta.length(shape);
        _ = try self.get(p, "experts.pair1_meta", shape, .u32);
        const meta = try a.alloc(u32, len);
        try readExact(part.fd, std.mem.sliceAsBytes(meta), part.offset);
        return .{ .words = meta, .stride = @intCast(shape[1]) };
    }

    pub fn bank(self: *Plan, p: []const u8, m: @import("mistral5_config.zig").MoeConfig) !@import("mistral5_lossless_kernels.zig").RaggedBank {
        try planBankRange(self, p, m, 0, m.num_experts);
        return undefined;
    }

    pub fn bankRange(self: *Plan, p: []const u8, m: @import("mistral5_config.zig").MoeConfig, e_lo: usize, e_hi: usize) !@import("mistral5_lossless_kernels.zig").RaggedBank {
        try planBankRange(self, p, m, e_lo, e_hi);
        return undefined;
    }

    pub fn get(self: *Plan, prefix: []const u8, suffix: []const u8, shape: []const c_int, kind: schema.Kind) !api.Arr {
        return self.getSliced(prefix, suffix, shape, kind, .none);
    }

    pub fn getSliced(self: *Plan, prefix: []const u8, suffix: []const u8, full_shape: []const c_int, kind: schema.Kind, slice: SliceSpec) !api.Arr {
        const a = self.src.arena.allocator();
        const name = try std.mem.concat(a, u8, &.{ prefix, suffix });
        var out_shape_buf: [8]c_int = undefined;
        const out_shape = try slicedShape(full_shape, slice, &out_shape_buf);
        var consumed_delta: usize = 0;
        const parts = if (kind == .experts) blk: {
            if (full_shape.len != 3 or !std.mem.startsWith(u8, suffix, "experts.")) return error.InvalidWeightShape;
            const total_e: usize = @intCast(full_shape[0]);
            consumed_delta = total_e;
            switch (slice) {
                .none => break :blk try self.src.stack(prefix, suffix["experts.".len..], full_shape[0..3]),
                .rows => |r| break :blk try self.src.stackRange(prefix, suffix["experts.".len..], full_shape[0..3], r.lo, r.hi),
                else => return error.InvalidWeightShape,
            }
        } else blk: {
            const single = try a.alloc(Piece, 1);
            var piece = try self.src.piece(name, full_shape, kind);
            if (slice == .rows) {
                piece = try slicePieceRows(piece, full_shape, slice.rows.lo, slice.rows.hi);
            }
            single[0] = piece;
            consumed_delta = 1;
            break :blk single;
        };
        const stored_slice: SliceSpec = if (slice == .rows) .none else slice;
        const size = try outputBytes(out_shape, kind);
        const out = Output{
            .name = name,
            .shape = try a.dupe(c_int, out_shape),
            .full_shape = if (stored_slice != .none) try a.dupe(c_int, full_shape) else &.{},
            .kind = kind,
            .slice = stored_slice,
            .parts = parts,
            .size = size,
        };
        if (kind == .fp8) {
            // linear() schedules a scale immediately before its matching projection.
            const prev = self.outputs.getLastOrNull() orelse return error.MissingScale;
            if (!std.mem.endsWith(u8, name, "weight")) return error.MissingScale;
            const base = name[0 .. name.len - "weight".len];
            if (prev.kind != .scale or !std.mem.startsWith(u8, prev.name, base) or
                !std.mem.eql(u8, prev.name[base.len..], "qscale_weight") or prev.size * 32 != size)
                return error.MissingScale;
        }
        try self.outputs.append(a, out);
        self.consumed += consumed_delta;
        return api.none;
    }

    pub fn init(src: *Source, config: *const Config, load_vision: bool) !Plan {
        return initWithOptions(src, config, load_vision, false);
    }

    pub fn initWithOptions(src: *Source, config: *const Config, load_vision: bool, skip_trunk_experts: bool) !Plan {
        return initWithShard(src, config, load_vision, skip_trunk_experts, try types.ShardInfo.fromConfig(config, 0, 1));
    }

    pub fn initWithShard(src: *Source, config: *const Config, load_vision: bool, skip_trunk_experts: bool, shard: types.ShardInfo) !Plan {
        var self = Plan{ .src = src, .skip_trunk_experts = skip_trunk_experts };
        const a = src.arena.allocator();
        const eff_vision = load_vision and !shard.isFollower();
        _ = try schema.describeWithShard(a, config, &self, src.has_vision and !shard.isFollower(), shard);
        if (eff_vision and config.vision != null) {
            try schema.describeVision(config, &self);
        } else {
            var keys = src.entries.keyIterator();
            while (keys.next()) |key| {
                if (isVisionKey(key.*)) self.consumed += 1;
            }
        }
        if (skip_trunk_experts and @import("mistral5_bill.zig").isPair1(config)) {
            for (config.layerSlice()) |layer| {
                if (layer.ffn != .moe) continue;
                var buf: [32]u8 = undefined;
                self.consumed += try src.pair1Count(try std.fmt.bufPrint(&buf, "layers.{d}.", .{layer.mixer_sublayer}));
            }
        } else if (skip_trunk_experts) {
            var keys = src.entries.keyIterator();
            while (keys.next()) |key| {
                if (isTrunkExpertKey(key.*)) self.consumed += 1;
            }
        }
        if (config.mtp == null or shard.isFollower()) {
            var keys = src.entries.keyIterator();
            while (keys.next()) |key| {
                if (std.mem.startsWith(u8, key.*, "mtp_")) self.consumed += 1;
            }
        }
        if (self.consumed != src.entries.count()) return error.UnknownWeight;
        return self;
    }

    pub fn residentBytes(self: *const Plan) !u64 {
        const sizes = try self.src.arena.allocator().alloc(u64, self.outputs.items.len);
        for (self.outputs.items, sizes) |out, *size| size.* = out.size;
        return mw.WeightArena.plannedMappedBytes(sizes);
    }

    fn convert(self: *const Plan, arena: *const mw.WeightArena, allocator: Allocator) !void {
        var needs_convert = false;
        for (self.outputs.items) |out| {
            if (out.slice != .none) continue;
            if (out.kind == .scale or (out.kind == .fp8 and out.parts[0].entry.wire_dtype == .bf16)) {
                needs_convert = true;
                break;
            }
        }
        if (!needs_convert) return;
        const scratch = try allocator.alloc(u32, 1 << 18);
        defer allocator.free(scratch);
        for (self.outputs.items, 0..) |out, i| {
            if (out.slice != .none) continue;
            if (out.kind == .scale) try readScales(out.parts[0], out.bytes(arena), scratch);
            if (out.kind == .fp8 and out.parts[0].entry.wire_dtype == .bf16)
                try readBf16(out.parts[0], out.bytes(arena), self.outputs.items[i - 1].bytes(arena), std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(scratch)));
        }
    }

    fn fillSliced(self: *const Plan, arena: *const mw.WeightArena, allocator: Allocator) !void {
        var has_sliced = false;
        for (self.outputs.items) |out| {
            if (out.slice != .none) {
                has_sliced = true;
                break;
            }
        }
        if (!has_sliced) return;

        // Share ONE IoPool across all sliced reads (avoids per-strip pthread spawn/join churn).
        // Direct `.cols` tensors emit a SINGLE strided `ReadOp` (`outer = n_rows`) so `IoPool`
        // coalesces rows into 2 MiB aligned `F_NOCACHE` bounces (zero 16 KiB read amplification).
        var pool = expert_io.IoPool.init(allocator, expert_io.IoPool.default_workers);
        defer pool.deinit();

        var raw_ops: std.ArrayList(ReadOp) = .empty;
        defer raw_ops.deinit(allocator);
        var scale_checks: std.ArrayList([]const u8) = .empty;
        defer scale_checks.deinit(allocator);

        // Pass 1: queue coalesced strided `.cols` reads and execute bounded 1 MiB strip reads
        // for `.cols_fast6_g1` and `f32 -> e8m0` scale conversions.
        for (self.outputs.items) |out| {
            if (out.slice == .none) continue;
            const part = out.parts[0];
            const dst = out.bytes(arena);
            switch (out.slice) {
                .none, .rows => unreachable,
                .cols_fast6_g1 => |g| {
                    const n_rows: usize = @intCast(out.full_shape[0]);
                    try readSlicedFast6G1(&pool, allocator, part, dst, n_rows, g.full_k, g.g_lo, g.g_hi);
                },
                .cols => |c| {
                    const n_rows: usize = @intCast(out.full_shape[0]);
                    const full_cols: usize = @intCast(out.full_shape[1]);
                    if (out.kind == .scale and part.entry.wire_dtype == .f32) {
                        try readSlicedF32Scales(&pool, allocator, part, dst, n_rows, full_cols, c.lo, c.hi);
                    } else if (out.kind == .fp8 and part.entry.wire_dtype == .bf16) {
                        // Deferred to Pass 2 so matching scale slot `i - 1` is guaranteed populated first.
                    } else {
                        if (n_rows == 0 or c.lo >= c.hi or c.hi > full_cols) return error.InvalidWeightShape;
                        const elem_bytes = part.entry.wire_dtype.itemSize();
                        const full_row_bytes = std.math.mul(usize, full_cols, elem_bytes) catch return error.InvalidWeightShape;
                        const local_row_bytes = std.math.mul(usize, c.hi - c.lo, elem_bytes) catch return error.InvalidWeightShape;
                        const col_off_bytes = std.math.mul(usize, c.lo, elem_bytes) catch return error.InvalidWeightShape;
                        const expected_dst = std.math.mul(usize, n_rows, local_row_bytes) catch return error.InvalidWeightShape;
                        if (dst.len != expected_dst) return error.InvalidWeightShape;
                        const start_off = std.math.add(u64, part.offset, @as(u64, col_off_bytes)) catch return error.InvalidWeightShape;
                        try raw_ops.append(allocator, .{
                            .fd = part.fd,
                            .offset = start_off,
                            .dst = dst,
                            .outer = n_rows,
                            .run_bytes = @intCast(full_row_bytes),
                            .piece_bytes = local_row_bytes,
                        });
                        if (out.kind == .scale) try scale_checks.append(allocator, dst);
                    }
                },
            }
        }

        if (raw_ops.items.len > 0) try pool.readBatch(raw_ops.items);
        for (scale_checks.items) |sc| {
            for (sc) |e| if (e == 0 or e == 255) return error.InvalidScale;
        }

        // Pass 2: convert BF16 -> MXFP8 for `.cols` FP8 projections using bounded 1 MiB strip reads.
        for (self.outputs.items, 0..) |out, i| {
            if (out.slice != .cols) continue;
            const part = out.parts[0];
            if (!(out.kind == .fp8 and part.entry.wire_dtype == .bf16)) continue;
            const c = out.slice.cols;
            const n_rows: usize = @intCast(out.full_shape[0]);
            const full_cols: usize = @intCast(out.full_shape[1]);
            const scales = self.outputs.items[i - 1].bytes(arena);
            try readSlicedBf16ToFp8(&pool, allocator, part, out.bytes(arena), scales, n_rows, full_cols, c.lo, c.hi);
        }
    }

    pub fn fill(self: *Plan, allocator: Allocator, arena: *mw.WeightArena) !void {
        for (self.outputs.items) |*out| out.slot = try arena.reserve(out.size);
        try arena.allocateRegions();
        for (self.src.files.items) |file| expert_io.applyReadHints(file.handle, .{ .readahead_off = false });
        try self.convert(arena, allocator);
        try self.fillSliced(arena, allocator);
        var total_ops: usize = 0;
        for (self.outputs.items) |out| {
            if (out.slice != .none or out.kind == .scale or (out.kind == .fp8 and out.parts[0].entry.wire_dtype == .bf16)) continue;
            total_ops += out.parts.len;
        }
        const ops = try allocator.alloc(ReadOp, total_ops);
        defer allocator.free(ops);
        var count: usize = 0;
        for (self.outputs.items) |out| {
            if (out.slice != .none or out.kind == .scale or (out.kind == .fp8 and out.parts[0].entry.wire_dtype == .bf16)) continue;
            const dst = out.bytes(arena);
            if (out.parts.len == 0) {
                if (out.initial.len != 0) @memcpy(dst, out.initial) else @memset(dst, 0);
                continue;
            }
            if (out.kind == .widen and out.parts[0].entry.wire_dtype == .bf16) {
                enqueue(out.parts, dst[0 .. dst.len / 2], ops[count..][0..1]);
            } else enqueue(out.parts, dst, ops[count..][0..out.parts.len]);
            count += out.parts.len;
        }
        if (count > 0) try readBatch(allocator, ops[0..count]);
        for (self.outputs.items) |out| {
            if (out.slice == .none and out.kind == .widen and out.parts[0].entry.wire_dtype == .bf16) widen(out.bytes(arena));
        }
        for (self.checks.items) |check| try check.validate(self.outputs.items, arena);
    }

    pub fn load(self: *Plan, allocator: Allocator) !mw.Weights {
        var arena = mw.WeightArena.init(allocator);
        defer arena.deinit();
        try self.fill(allocator, &arena);
        try arena.commitToEngine();
        var weights = mw.Weights.init(allocator);
        errdefer weights.deinit();
        for (self.outputs.items) |out| {
            const key = try allocator.dupe(u8, out.name);
            errdefer allocator.free(key);
            const arr = try arena.wrapSlot(out.slot, out.size, out.shape, out.kind.dtype());
            errdefer api.free(arr.array);
            try weights.map.putNoClobber(key, arr.array);
        }
        return weights;
    }
};

fn readSlicedFast6G1(
    pool: *expert_io.IoPool,
    allocator: Allocator,
    part: Piece,
    dst: []u8,
    n_rows: usize,
    full_k: usize,
    g_lo: usize,
    g_hi: usize,
) !void {
    if (n_rows == 0 or full_k == 0 or full_k % 128 != 0 or g_lo >= g_hi or g_hi > full_k / 128)
        return error.InvalidWeightShape;
    const local_g = g_hi - g_lo;
    const src_words = codec_slice.fast6WordsForK(full_k);
    const dst_words = codec_slice.fast6WordsForK(local_g * 128);
    const src_row_bytes = std.math.mul(usize, src_words, 4) catch return error.InvalidWeightShape;
    const dst_row_bytes = std.math.mul(usize, dst_words, 4) catch return error.InvalidWeightShape;
    const expected_dst = std.math.mul(usize, n_rows, dst_row_bytes) catch return error.InvalidWeightShape;
    if (dst.len != expected_dst or @intFromPtr(dst.ptr) % @alignOf(u32) != 0) return error.InvalidWeightShape;

    // Bounded 1 MiB contiguous source-row strip reads eliminate 2x-per-row F_NOCACHE 16 KiB
    // read amplification while slicing blocks + zero-padded metadata tail directly into `dst`.
    const chunk_rows = @max(@as(usize, 1), @min(n_rows, (1 << 20) / @max(src_row_bytes, 1)));
    const scratch = try allocator.alloc(u32, chunk_rows * src_words);
    defer allocator.free(scratch);
    const dst_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, dst));

    var r0: usize = 0;
    while (r0 < n_rows) {
        const take = @min(chunk_rows, n_rows - r0);
        const src_off = std.math.add(u64, part.offset, @as(u64, r0) * @as(u64, src_row_bytes)) catch return error.InvalidWeightShape;
        const src_strip = scratch[0 .. take * src_words];
        try pool.readOne(part.fd, std.mem.sliceAsBytes(src_strip), src_off);
        const dst_strip = dst_u32[r0 * dst_words ..][0 .. take * dst_words];
        _ = try codec_slice.sliceColFast6G1(dst_strip, src_strip, take, full_k, g_lo, g_hi);
        r0 += take;
    }
}

fn readSlicedF32Scales(pool: *expert_io.IoPool, allocator: Allocator, part: Piece, dst: []u8, n_rows: usize, full_cols: usize, col_lo: usize, col_hi: usize) !void {
    if (n_rows == 0 or col_lo >= col_hi or col_hi > full_cols) return error.InvalidWeightShape;
    const local_cols = col_hi - col_lo;
    const expected_dst = std.math.mul(usize, n_rows, local_cols) catch return error.InvalidWeightShape;
    if (dst.len != expected_dst) return error.InvalidWeightShape;
    const local_row_bytes = std.math.mul(usize, local_cols, 4) catch return error.InvalidWeightShape;
    const full_row_bytes = std.math.mul(usize, full_cols, 4) catch return error.InvalidWeightShape;
    const col_off_bytes = std.math.mul(usize, col_lo, 4) catch return error.InvalidWeightShape;
    const chunk_rows = @max(@as(usize, 1), @min(n_rows, (1 << 20) / @max(local_row_bytes, 1)));
    const scratch = try allocator.alloc(f32, chunk_rows * local_cols);
    defer allocator.free(scratch);
    const scratch_bytes = std.mem.sliceAsBytes(scratch);

    var r0: usize = 0;
    while (r0 < n_rows) {
        const take = @min(chunk_rows, n_rows - r0);
        const row_off = std.math.add(u64, part.offset, @as(u64, r0) * @as(u64, full_row_bytes) + @as(u64, col_off_bytes)) catch return error.InvalidWeightShape;
        try pool.readBatch(&.{.{
            .fd = part.fd,
            .offset = row_off,
            .dst = scratch_bytes[0 .. take * local_row_bytes],
            .outer = take,
            .run_bytes = @intCast(full_row_bytes),
            .piece_bytes = local_row_bytes,
        }});
        for (0..take) |k| {
            const r = r0 + k;
            const row_f32 = scratch[k * local_cols ..][0..local_cols];
            for (0..local_cols) |j| {
                dst[r * local_cols + j] = try mxfp8.exponent(row_f32[j]);
            }
        }
        r0 += take;
    }
}

fn readSlicedBf16ToFp8(pool: *expert_io.IoPool, allocator: Allocator, part: Piece, dst: []u8, scales: []const u8, n_rows: usize, full_cols: usize, col_lo: usize, col_hi: usize) !void {
    if (n_rows == 0 or col_lo >= col_hi or col_hi > full_cols) return error.InvalidWeightShape;
    const local_cols = col_hi - col_lo;
    if (local_cols % 32 != 0) return error.InvalidWeightShape;
    const row_scales = local_cols / 32;
    const expected_dst = std.math.mul(usize, n_rows, local_cols) catch return error.InvalidWeightShape;
    const expected_scales = std.math.mul(usize, n_rows, row_scales) catch return error.InvalidWeightShape;
    if (dst.len != expected_dst or scales.len != expected_scales) return error.InvalidWeightShape;
    const local_row_bytes = std.math.mul(usize, local_cols, 2) catch return error.InvalidWeightShape;
    const full_row_bytes = std.math.mul(usize, full_cols, 2) catch return error.InvalidWeightShape;
    const col_off_bytes = std.math.mul(usize, col_lo, 2) catch return error.InvalidWeightShape;
    const chunk_rows = @max(@as(usize, 1), @min(n_rows, (1 << 20) / @max(local_row_bytes, 1)));
    const scratch = try allocator.alloc(u16, chunk_rows * local_cols);
    defer allocator.free(scratch);
    const scratch_bytes = std.mem.sliceAsBytes(scratch);

    var r0: usize = 0;
    while (r0 < n_rows) {
        const take = @min(chunk_rows, n_rows - r0);
        const row_off = std.math.add(u64, part.offset, @as(u64, r0) * @as(u64, full_row_bytes) + @as(u64, col_off_bytes)) catch return error.InvalidWeightShape;
        try pool.readBatch(&.{.{
            .fd = part.fd,
            .offset = row_off,
            .dst = scratch_bytes[0 .. take * local_row_bytes],
            .outer = take,
            .run_bytes = @intCast(full_row_bytes),
            .piece_bytes = local_row_bytes,
        }});
        for (0..take) |k| {
            const r = r0 + k;
            const row_bf = scratch[k * local_cols ..][0..local_cols];
            const row_sc = scales[r * row_scales ..][0..row_scales];
            try mxfp8.quantize(row_bf, row_sc, dst[r * local_cols ..][0..local_cols]);
        }
        r0 += take;
    }
}

const readExact = @import("../io_util.zig").readExact;
fn readScales(part: Piece, dst: []u8, scratch: []u32) !void {
    if (part.entry.wire_dtype != .f32) {
        try readExact(part.fd, dst, part.offset);
        for (dst) |e| if (e == 0 or e == 255) return error.InvalidScale;
        return;
    }
    var pos: usize = 0;
    while (pos < dst.len) {
        const chunk = scratch[0..@min(scratch.len, dst.len - pos)];
        try readExact(part.fd, std.mem.sliceAsBytes(chunk), part.offset + 4 * pos);
        for (chunk, 0..) |bits, i| dst[pos + i] = try mxfp8.exponent(@bitCast(bits));
        pos += chunk.len;
    }
}
fn readBf16(part: Piece, dst: []u8, scales: []const u8, scratch: []u16) !void {
    if (dst.len % 32 != 0 or scratch.len % 32 != 0) return error.InvalidWeightShape;
    var pos: usize = 0;
    while (pos < dst.len) {
        const chunk = scratch[0..@min(scratch.len, dst.len - pos)];
        try readExact(part.fd, std.mem.sliceAsBytes(chunk), part.offset + 2 * pos);
        try mxfp8.quantize(chunk, scales[pos / 32 ..][0 .. chunk.len / 32], dst[pos..][0..chunk.len]);
        pos += chunk.len;
    }
}

fn widen(bytes: []u8) void {
    // Expand backwards so the source and destination share one arena slot.
    const src = std.mem.bytesAsSlice(u16, bytes);
    const dst = std.mem.bytesAsSlice(u32, bytes);
    var i = dst.len;
    while (i > 0) {
        i -= 1;
        dst[i] = @as(u32, src[i]) << 16;
    }
}

const Payload = struct {
    parts: std.ArrayList(Piece) = .empty,
    bytes: usize = 0,

    fn append(self: *Payload, a: Allocator, part: Piece, padding: usize) !void {
        var item = part;
        item.padding = padding;
        try self.parts.append(a, item);
        self.bytes += part.entry.nbytes + padding;
    }
};

const ScaleCheck = struct {
    codes: usize,
    indices: usize,
    start: usize,
    first: usize,
    count: usize,
    rows: usize,
    cols: usize,
    frame: bool,

    fn validate(self: ScaleCheck, outputs: []const Output, arena: *const mw.WeightArena) !void {
        const data = outputs[self.codes].bytes(arena)[self.start..];
        const idx = std.mem.bytesAsSlice(u32, outputs[self.indices].bytes(arena))[self.first..][0..self.count];
        const stride = if (self.frame) std.mem.alignForward(usize, self.cols, 4) else self.cols;
        // Scan 32 codes at a time. Only escape lanes need a row/column lookup.
        const bytes = (self.rows * stride + 3) / 4;
        var pos: usize = 0;
        var found: usize = 0;
        while (pos < bytes) : (pos += 8) {
            const word = if (bytes - pos >= 8) std.mem.readInt(u64, data[pos..][0..8], .little) else std.mem.readVarInt(u64, data[pos..bytes], .little);
            var mask = word & (word >> 1) & 0x5555555555555555;
            while (mask != 0) : (mask &= mask - 1) {
                const j = pos * 4 + @ctz(mask) / 2;
                const col = j % stride;
                if (col >= self.cols or j >= self.rows * stride) continue;
                if (found == idx.len or idx[found] != (j / stride) * self.cols + col) return error.InvalidScale;
                found += 1;
            }
        }
        if (found != idx.len) return error.InvalidScale;
    }
};

const BankPlan = struct {
    plan: *Plan,
    a: Allocator,
    prefix: []const u8,
    fd: std.c.fd_t,
    cursor: u64 = 0,

    fn take(self: *BankPlan, key: []const u8, dt: st.WireDtype, shape: []const c_int) !Piece {
        const part = self.plan.src.entries.get(key) orelse {
            if (!@import("build_options").test_seams) @import("../log.zig").err("[mistral5] MissingWeight in BankPlan.take: {s}\n", .{key});
            return error.MissingWeight;
        };
        if (part.entry.wire_dtype != dt) return error.InvalidWeightDtype;
        if (!std.mem.eql(c_int, part.entry.shape, shape)) return error.InvalidWeightShape;
        if (part.fd != self.fd or part.entry.offset != self.cursor) return error.InvalidExpertOffset;
        self.cursor += part.entry.nbytes;
        self.plan.consumed += 1;
        return part;
    }

    fn add(self: *BankPlan, name: []const u8, kind: schema.Kind, shape: []const c_int, data: []const u8, parts: []const Piece) !usize {
        const i = self.plan.outputs.items.len;
        const size = try checkedBytes(shape, if (kind == .u32) 4 else 1);
        const dims = try self.a.dupe(c_int, shape);
        try self.plan.outputs.append(self.a, .{
            .name = try std.mem.concat(self.a, u8, &.{ self.prefix, name }),
            .kind = kind,
            .shape = dims,
            .size = size,
            .initial = data,
            .parts = parts,
        });
        return i;
    }

    fn vector(self: *BankPlan, name: []const u8, values: []const u32) !void {
        _ = try self.add(name, .u32, &.{@intCast(values.len)}, std.mem.sliceAsBytes(values), &.{});
    }

    fn stream(self: *BankPlan, name: []const u8, payload: Payload, kind: schema.Kind) !usize {
        const elems = if (kind == .u32) payload.bytes / 4 else payload.bytes;
        return self.add(name, kind, &.{@intCast(@max(1, elems))}, &.{}, if (elems == 0) &.{} else payload.parts.items);
    }
};

const Projection = struct {
    weights: Payload = .{},
    raw: Payload = .{},
    codes: Payload = .{},
    bases: Payload = .{},
    indices: Payload = .{},
    values: Payload = .{},
    modes: []u8,
    lut: []u8,
    w_off: []u32,
    s_off: []u32,
    row_off: []u32,
    esc_off: []u32,
    checks: std.ArrayList(ScaleCheck) = .empty,

    fn init(a: Allocator, e: usize) !Projection {
        const lut = try a.alloc(u8, e * 4);
        @memset(lut, 0);
        return .{ .modes = try a.alloc(u8, e), .lut = lut, .w_off = try a.alloc(u32, e), .s_off = try a.alloc(u32, e), .row_off = try a.alloc(u32, e), .esc_off = try a.alloc(u32, e + 1) };
    }

    fn expert(self: *Projection, b: *BankPlan, local_id: usize, disk_id: usize, which: usize, n: usize, k: usize) !void {
        var buf: [192]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, "{s}{d}.w{d}.weight", .{ b.prefix, disk_id, which });
        const weight = try b.take(key, .u8, &.{ @intCast(n), @intCast(k / 2) });
        self.w_off[local_id] = @intCast(@divExact(self.weights.bytes, 16));
        const empty = n == 0 or k == 0;
        const neutral = if (empty) @max(n, k) else 0;
        try self.weights.append(b.a, weight, neutral * 16);
        const s = try std.mem.concat(b.a, u8, &.{ key, "_scale" });
        const mode = try b.take(try std.mem.concat(b.a, u8, &.{ s, ".mode" }), .u8, &.{1});
        try readExact(mode.fd, self.modes[local_id..][0..1], mode.offset);
        const cols = k / 32;
        const shape = [2]c_int{ @intCast(n), @intCast(cols) };
        self.row_off[local_id] = @intCast(self.bases.bytes);
        self.esc_off[local_id] = @intCast(self.values.bytes);
        if (self.modes[local_id] == 0) {
            self.s_off[local_id] = @intCast(self.raw.bytes);
            try self.raw.append(b.a, try b.take(s, .u8, &shape), neutral);
            return;
        }
        if (empty or self.modes[local_id] > 2) return error.InvalidScale;
        const frame = self.modes[local_id] == 2;
        self.s_off[local_id] = @intCast(self.codes.bytes);
        if (frame) {
            try self.bases.append(b.a, try b.take(try std.mem.concat(b.a, u8, &.{ s, ".row_base" }), .u8, &.{shape[0]}), 0);
        } else {
            const lut = try b.take(try std.mem.concat(b.a, u8, &.{ s, ".lut" }), .u8, &.{4});
            try readExact(lut.fd, self.lut[local_id * 4 ..][0..4], lut.offset);
        }
        const codes = try b.take(try std.mem.concat(b.a, u8, &.{ s, ".codes" }), .u8, if (frame) &.{ shape[0], @intCast((cols + 3) / 4) } else &.{@intCast((n * cols + 3) / 4)});
        const idx_key = try std.mem.concat(b.a, u8, &.{ s, ".esc_idx" });
        const idx = b.plan.src.entries.get(idx_key) orelse {
            if (!@import("build_options").test_seams) @import("../log.zig").err("[mistral5] MissingWeight in Projection.expert: {s}\n", .{idx_key});
            return error.MissingWeight;
        };
        const count = idx.entry.nbytes / 4;
        if (count > n * cols) return error.InvalidScale;
        const esc_shape = [1]c_int{@intCast(count)};
        try self.checks.append(b.a, .{ .codes = undefined, .indices = undefined, .start = self.codes.bytes, .first = self.values.bytes, .count = count, .rows = n, .cols = cols, .frame = frame });
        try self.codes.append(b.a, codes, 0);
        try self.indices.append(b.a, try b.take(idx_key, .u32, &esc_shape), 0);
        try self.values.append(b.a, try b.take(try std.mem.concat(b.a, u8, &.{ s, ".esc_val" }), .u8, &esc_shape), 0);
    }

    fn finish(self: *Projection, b: *BankPlan, comptime num: []const u8, l: usize) !void {
        const w = "w" ++ num;
        const s = "ws" ++ num;
        const e: c_int = @intCast(self.modes.len);
        self.esc_off[self.modes.len] = @intCast(self.values.bytes);
        _ = try b.add(w ++ "_data", .u8, &.{ @intCast(@divExact(self.weights.bytes, l / 2)), @intCast(l / 2) }, &.{}, self.weights.parts.items);
        try b.vector(w ++ "_offs16", self.w_off);
        try b.vector(s ++ "_offs", self.s_off);
        _ = try b.add(s ++ ".scale_mode", .u8, &.{e}, self.modes, &.{});
        _ = try b.add(s ++ ".lut", .u8, &.{ e, 4 }, self.lut, &.{});
        try b.vector(s ++ ".row_off", self.row_off);
        try b.vector(s ++ ".esc_off", self.esc_off);
        _ = try b.stream(s ++ ".raw", self.raw, .u8);
        _ = try b.stream(s ++ ".row_base", self.bases, .u8);
        const codes = try b.stream(s ++ ".codes", self.codes, .u8);
        const indices = try b.stream(s ++ ".esc_idx", self.indices, .u32);
        _ = try b.stream(s ++ ".esc_val", self.values, .u8);
        for (self.checks.items) |*check| {
            check.codes = codes;
            check.indices = indices;
        }
        try b.plan.checks.appendSlice(b.a, self.checks.items);
    }
};

fn skipExpertProj(b: *BankPlan, disk_id: usize, which: usize, n: usize, k: usize) !void {
    var buf: [192]u8 = undefined;
    const key = try std.fmt.bufPrint(&buf, "{s}{d}.w{d}.weight", .{ b.prefix, disk_id, which });
    _ = try b.take(key, .u8, &.{ @intCast(n), @intCast(k / 2) });
    const s = try std.mem.concat(b.a, u8, &.{ key, "_scale" });
    _ = try b.take(try std.mem.concat(b.a, u8, &.{ s, ".mode" }), .u8, &.{1});
    const cols = k / 32;
    const shape = [2]c_int{ @intCast(n), @intCast(cols) };
    if (b.plan.src.entries.contains(s)) {
        _ = try b.take(s, .u8, &shape);
        return;
    }
    const row_key = try std.mem.concat(b.a, u8, &.{ s, ".row_base" });
    const lut_key = try std.mem.concat(b.a, u8, &.{ s, ".lut" });
    const frame = b.plan.src.entries.contains(row_key);
    if (frame) {
        _ = try b.take(row_key, .u8, &.{shape[0]});
    } else if (b.plan.src.entries.contains(lut_key)) {
        _ = try b.take(lut_key, .u8, &.{4});
    } else return error.MissingWeight;
    _ = try b.take(try std.mem.concat(b.a, u8, &.{ s, ".codes" }), .u8, if (frame) &.{ shape[0], @intCast((cols + 3) / 4) } else &.{@intCast((n * cols + 3) / 4)});
    const idx_key = try std.mem.concat(b.a, u8, &.{ s, ".esc_idx" });
    const idx = b.plan.src.entries.get(idx_key) orelse return error.MissingWeight;
    const count = idx.entry.nbytes / 4;
    if (count > n * cols) return error.InvalidScale;
    const esc_shape = [1]c_int{@intCast(count)};
    _ = try b.take(idx_key, .u32, &esc_shape);
    _ = try b.take(try std.mem.concat(b.a, u8, &.{ s, ".esc_val" }), .u8, &esc_shape);
}

fn planBankRange(plan: *Plan, p: []const u8, m: @import("mistral5_config.zig").MoeConfig, e_lo: usize, e_hi: usize) !void {
    const a = plan.src.arena.allocator();
    const e: usize = m.num_experts;
    const l: usize = m.latent_dim;
    if (e == 0 or e > 512 or e_lo >= e_hi or e_hi > e or l == 0 or l > 2048 or l % 32 != 0 or m.top_k > 16) return error.InvalidGeometry;
    const local_e = e_hi - e_lo;
    const prefix = try std.mem.concat(a, u8, &.{ p, "experts." });
    const h_key = try std.mem.concat(a, u8, &.{ prefix, "expert_h" });
    const h_part = try plan.src.piece(h_key, &.{@intCast(e)}, .u32);
    const heights = try a.alloc(u32, e);
    try readExact(h_part.fd, std.mem.sliceAsBytes(heights), h_part.offset);
    var b = BankPlan{ .plan = plan, .a = a, .prefix = prefix, .fd = h_part.fd, .cursor = h_part.entry.offset };
    _ = try b.take(h_key, .u32, &.{@intCast(e)});
    const off = try b.take(try std.mem.concat(a, u8, &.{ prefix, "offsets" }), .u64, &.{@intCast(e + 1)});
    const offsets = try a.alloc(u64, e + 1);
    try readExact(off.fd, std.mem.sliceAsBytes(offsets), off.offset);
    var one = try Projection.init(a, local_e);
    var two = try Projection.init(a, local_e);
    const local_heights = try a.alloc(u32, local_e);
    b.cursor = 0;
    for (heights, 0..) |h, id| {
        if (h > 7168 or h > m.expert_hidden_dim or h % 32 != 0) return error.InvalidWeightShape;
        if (b.cursor != offsets[id]) return error.InvalidExpertOffset;
        if (id >= e_lo and id < e_hi) {
            const local_id = id - e_lo;
            try one.expert(&b, local_id, id, 1, h, l);
            try two.expert(&b, local_id, id, 2, l, h);
            local_heights[local_id] = @max(32, h);
        } else {
            try skipExpertProj(&b, id, 1, h, l);
            try skipExpertProj(&b, id, 2, l, h);
        }
    }
    if (b.cursor != offsets[e] or b.cursor != h_part.entry.offset) return error.InvalidExpertOffset;
    try b.vector("expert_h", local_heights);
    try one.finish(&b, "1", l);
    try two.finish(&b, "2", l);
}

test "mistral5_store: strided fillSliced matches legacy full-tensor slicing bit-for-bit across BF16, FAST6-G1, FAST8, and MXFP8" {
    const t = std.testing;
    const alloc = t.allocator;
    var tmp_dir = t.tmpDir(.{});
    defer tmp_dir.cleanup();

    var prng = std.Random.DefaultPrng.init(0x57A1_DED0);
    const rng = prng.random();

    // Build a synthetic binary file containing:
    //  1) BF16 [5, 16] matrix -> col slice [6..14)
    //  2) FAST6-G1 [4, wordsForK(1536)] u32 matrix -> K-slice groups [6..12) (odd % 4 == 2!)
    //  3) F32 scales [4, 4] -> col slice [2..4) converted to E8M0
    //  4) BF16 weights [4, 128] -> col slice [64..128) quantized to MXFP8 using (3)
    const bf_rows: usize = 5;
    const bf_cols: usize = 16;
    var bf_full: [bf_rows * bf_cols]u16 = undefined;
    for (&bf_full, 0..) |*v, i| v.* = @intCast(0x3C00 + i);

    const f6_rows: usize = 4;
    const f6_full_k: usize = 1536;
    const f6_src_words = codec_slice.fast6WordsForK(f6_full_k);
    const f6_dst_words = codec_slice.fast6WordsForK(768);
    const f6_full = try alloc.alloc(u32, f6_rows * f6_src_words);
    defer alloc.free(f6_full);
    for (f6_full) |*w| w.* = rng.int(u32);

    const fp_rows: usize = 4;
    const fp_full_cols: usize = 128;
    const fp_full_sc: usize = fp_full_cols / 32; // 4
    var sc_f32_full: [fp_rows * fp_full_sc]f32 = undefined;
    for (&sc_f32_full, 0..) |*v, i| v.* = @bitCast(@as(u32, @intCast(120 + (i % 16))) << 23);
    var fp_bf_full: [fp_rows * fp_full_cols]u16 = undefined;
    for (&fp_bf_full, 0..) |*v, i| {
        const val: f32 = (@as(f32, @floatFromInt(i % 17)) - 8.0) * 0.1;
        v.* = @truncate(@as(u32, @bitCast(val)) >> 16);
    }

    const f = try tmp_dir.dir.createFile(t.io, "sliced_fixture.bin", .{ .read = true });
    defer f.close(t.io);
    var file_buf: std.ArrayList(u8) = .empty;
    defer file_buf.deinit(alloc);

    const off_bf: u64 = file_buf.items.len;
    try file_buf.appendSlice(alloc, std.mem.sliceAsBytes(&bf_full));
    const off_f6: u64 = file_buf.items.len;
    try file_buf.appendSlice(alloc, std.mem.sliceAsBytes(f6_full));
    const off_sc: u64 = file_buf.items.len;
    try file_buf.appendSlice(alloc, std.mem.sliceAsBytes(&sc_f32_full));
    const off_fp: u64 = file_buf.items.len;
    try file_buf.appendSlice(alloc, std.mem.sliceAsBytes(&fp_bf_full));
    try f.writePositionalAll(t.io, file_buf.items, 0);

    var src = Source{ .io = t.io, .arena = .init(alloc) };
    defer src.deinit();
    const a = src.arena.allocator();
    var plan = Plan{ .src = &src };

    const makePiece = struct {
        fn call(al: Allocator, fd: std.c.fd_t, off: u64, nbytes: usize, dt: st.WireDtype, shape: []const c_int) !Piece {
            return .{
                .fd = fd,
                .offset = off,
                .entry = .{ .key = "t", .shape = try al.dupe(c_int, shape), .wire_dtype = dt, .dtype = dt.toTensor(), .offset = 0, .nbytes = nbytes },
            };
        }
    }.call;

    const p_bf = try a.alloc(Piece, 1);
    p_bf[0] = try makePiece(a, f.handle, off_bf, std.mem.sliceAsBytes(&bf_full).len, .bf16, &.{ bf_rows, bf_cols });
    try plan.outputs.append(a, .{
        .name = "bf",
        .shape = &.{ bf_rows, 8 },
        .full_shape = &.{ bf_rows, bf_cols },
        .kind = .bf16,
        .slice = .{ .cols = .{ .lo = 6, .hi = 14 } },
        .parts = p_bf,
        .size = bf_rows * 8 * 2,
    });

    const p_f6 = try a.alloc(Piece, 1);
    p_f6[0] = try makePiece(a, f.handle, off_f6, std.mem.sliceAsBytes(f6_full).len, .i32, &.{ f6_rows, @intCast(f6_src_words) });
    try plan.outputs.append(a, .{
        .name = "f6",
        .shape = &.{ f6_rows, @intCast(f6_dst_words) },
        .full_shape = &.{ f6_rows, @intCast(f6_src_words) },
        .kind = .i32,
        .slice = .{ .cols_fast6_g1 = .{ .full_k = f6_full_k, .g_lo = 6, .g_hi = 12 } },
        .parts = p_f6,
        .size = f6_rows * f6_dst_words * 4,
    });

    const p_sc = try a.alloc(Piece, 1);
    p_sc[0] = try makePiece(a, f.handle, off_sc, std.mem.sliceAsBytes(&sc_f32_full).len, .f32, &.{ fp_rows, fp_full_sc });
    try plan.outputs.append(a, .{
        .name = "fp.qscale_weight",
        .shape = &.{ fp_rows, 2 },
        .full_shape = &.{ fp_rows, fp_full_sc },
        .kind = .scale,
        .slice = .{ .cols = .{ .lo = 2, .hi = 4 } },
        .parts = p_sc,
        .size = fp_rows * 2,
    });

    const p_fp = try a.alloc(Piece, 1);
    p_fp[0] = try makePiece(a, f.handle, off_fp, std.mem.sliceAsBytes(&fp_bf_full).len, .bf16, &.{ fp_rows, fp_full_cols });
    try plan.outputs.append(a, .{
        .name = "fp.weight",
        .shape = &.{ fp_rows, 64 },
        .full_shape = &.{ fp_rows, fp_full_cols },
        .kind = .fp8,
        .slice = .{ .cols = .{ .lo = 64, .hi = 128 } },
        .parts = p_fp,
        .size = fp_rows * 64,
    });

    var arena = mw.WeightArena.init(alloc);
    defer arena.deinit();
    for (plan.outputs.items) |*out| out.slot = try arena.reserve(out.size);
    try arena.allocateRegions();
    try plan.fillSliced(&arena, alloc);

    // 1. Verify BF16 matches legacy sliceColContig bit-for-bit.
    var exp_bf: [bf_rows * 8]u16 = undefined;
    try codec_slice.sliceColContig(std.mem.sliceAsBytes(&exp_bf), std.mem.sliceAsBytes(&bf_full), 2, bf_rows, bf_cols, 6, 14);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&exp_bf), plan.outputs.items[0].bytes(&arena));

    // 2. Verify FAST6-G1 matches legacy sliceColFast6G1 bit-for-bit (including zeroed tail metadata!).
    const exp_f6 = try alloc.alloc(u32, f6_rows * f6_dst_words);
    defer alloc.free(exp_f6);
    _ = try codec_slice.sliceColFast6G1(exp_f6, f6_full, f6_rows, f6_full_k, 6, 12);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(exp_f6), plan.outputs.items[1].bytes(&arena));

    // 3. Verify f32 -> E8M0 scale slice matches legacy loop bit-for-bit.
    var exp_sc: [fp_rows * 2]u8 = undefined;
    for (0..fp_rows) |r| {
        for (0..2) |j| exp_sc[r * 2 + j] = try mxfp8.exponent(sc_f32_full[r * fp_full_sc + 2 + j]);
    }
    try t.expectEqualSlices(u8, &exp_sc, plan.outputs.items[2].bytes(&arena));

    // 4. Verify BF16 -> MXFP8 quantized slice matches legacy loop bit-for-bit.
    var exp_fp: [fp_rows * 64]u8 = undefined;
    for (0..fp_rows) |r| {
        try mxfp8.quantize(fp_bf_full[r * fp_full_cols + 64 ..][0..64], exp_sc[r * 2 ..][0..2], exp_fp[r * 64 ..][0..64]);
    }
    try t.expectEqualSlices(u8, &exp_fp, plan.outputs.items[3].bytes(&arena));

    // 5. Verify raw e8m0 scale slice rejects invalid 0/255 scale bytes.
    var bad_sc = [_]u8{ 127, 127, 0, 127, 127, 127, 127, 127 };
    const off_bad_sc: u64 = file_buf.items.len;
    try file_buf.appendSlice(alloc, &bad_sc);
    try f.writePositionalAll(t.io, file_buf.items, 0);

    var bad_plan = Plan{ .src = &src };
    const p_bad_sc = try a.alloc(Piece, 1);
    p_bad_sc[0] = try makePiece(a, f.handle, off_bad_sc, bad_sc.len, .f8_e8m0, &.{ 2, 4 });
    try bad_plan.outputs.append(a, .{
        .name = "bad.qscale_weight",
        .shape = &.{ 2, 2 },
        .full_shape = &.{ 2, 4 },
        .kind = .scale,
        .slice = .{ .cols = .{ .lo = 2, .hi = 4 } },
        .parts = p_bad_sc,
        .size = 4,
    });
    var bad_arena = mw.WeightArena.init(alloc);
    defer bad_arena.deinit();
    bad_plan.outputs.items[0].slot = try bad_arena.reserve(4);
    try bad_arena.allocateRegions();
    try @import("../test_expect.zig").expectError(error.InvalidScale, bad_plan.fillSliced(&bad_arena, alloc));
}

test "mistral5 TP2 Plan.initWithShard and ModelWeights.initWithShard account for all tensors on rank 0 and rank 1" {
    const t = std.testing;
    const fixtures = @import("mistral5_fixtures.zig");
    const cfg = @import("mistral5_config.zig");

    const Headers = struct {
        src: *Source,
        pub fn skipTrunkExperts(_: *const @This()) bool {
            return true;
        }
        pub fn get(self: *@This(), p: []const u8, name: []const u8, shape: []const c_int, kind: schema.Kind) !api.Arr {
            const a = self.src.arena.allocator();
            const wire: st.WireDtype = switch (kind) {
                .bf16 => .bf16,
                .i32 => .i32,
                .f16 => .f16,
                .i8 => .i8,
                .fp8 => .f8_e4m3,
                .scale => .f8_e8m0,
                .widen, .f32 => .f32,
                .u32 => .u32,
                .u16 => .u16,
                .u8, .experts => .u8,
            };
            if (kind == .experts) {
                const count: usize = @intCast(shape[0]);
                const tail = name["experts.".len..];
                var elem_bytes: usize = wire.itemSize();
                for (shape[1..]) |n| elem_bytes *= @intCast(n);
                for (0..count) |id| {
                    const key = try std.fmt.allocPrint(a, "{s}experts.{d}.{s}", .{ p, id, tail });
                    try self.src.entries.put(a, key, .{
                        .fd = -1,
                        .offset = 0,
                        .entry = .{ .key = key, .shape = try a.dupe(c_int, shape[1..]), .wire_dtype = wire, .dtype = kind.dtype(), .offset = 0, .nbytes = elem_bytes },
                    });
                }
                return api.none;
            }
            const key = try std.mem.concat(a, u8, &.{ p, name });
            var nbytes: usize = wire.itemSize();
            for (shape) |n| nbytes *= @intCast(n);
            try self.src.entries.put(a, key, .{
                .fd = -1,
                .offset = 0,
                .entry = .{ .key = key, .shape = try a.dupe(c_int, shape), .wire_dtype = wire, .dtype = kind.dtype(), .offset = 0, .nbytes = nbytes },
            });
            return api.none;
        }
    };

    for ([_]struct { fp8: bool, pack: ?cfg.PackConfig }{
        .{ .fp8 = false, .pack = null },
        .{ .fp8 = true, .pack = null },
        .{ .fp8 = false, .pack = .{ .trunk_codec = .fast8, .expert_format = .mxfp4 } },
        .{ .fp8 = false, .pack = .{ .trunk_codec = .fast6_g1, .expert_format = .mxfp4 } },
    }) |case| {
        var src = Source{ .io = t.io, .arena = .init(t.allocator) };
        defer src.deinit();
        const a = src.arena.allocator();
        var c = try cfg.Config.parseParamsJson(a, fixtures.config);
        c.fp8_trunk = case.fp8;
        c.pack = case.pack;
        if (case.pack != null) c.mtp = null;
        var headers = Headers{ .src = &src };
        var dummy = try schema.describe(a, &c, &headers, true);
        dummy.deinit(a);
        try schema.describeVision(&c, &headers);
        src.has_vision = true;

        for ([_]u32{ 0, 1 }) |rk| {
            const shard = try types.ShardInfo.fromConfig(&c, rk, 2);
            const plan = try Plan.initWithShard(&src, &c, true, true, shard);
            try t.expectEqual(src.entries.count(), plan.consumed);

            var weights = mw.Weights.init(a);
            for (plan.outputs.items) |out| {
                const tens = try a.create(api.core_mod.Tensor);
                tens.* = .{ .store = undefined, .offset = 0, .dtype = out.kind.dtype(), .ndim = @intCast(out.shape.len), .shape = undefined, .strides = undefined };
                @memcpy(tens.shape[0..out.shape.len], out.shape);
                try weights.map.putNoClobber(out.name, api.core_mod.handle(tens));
            }
            var bound = try schema.ModelWeights.initWithShard(a, &c, &weights, !shard.isFollower(), true, shard);
            defer bound.deinit(a);

            if (rk == 0) {
                try t.expectEqual(c.mtp != null, bound.mtp != null);
                try t.expect(bound.has_vision);
                if (bound.mtp) |mt| {
                    try t.expectEqual(@as(c_int, 4096), api.getShape(mt.attention.wo.weight)[1]);
                    try t.expectEqual(@as(c_int, 4096), api.getShape(mt.moe.shared_experts.w1.weight)[0]);
                }
            } else {
                try t.expect(bound.mtp == null);
                try t.expect(!bound.has_vision);
            }

            const gdp_wo = bound.blocks[0].attention.gdp.wo;
            const expected_gdp_k: c_int = if (case.pack != null and case.pack.?.trunk_codec == .fast6_g1)
                schema.fast6Words(768)
            else
                768;
            try t.expectEqual(expected_gdp_k, api.getShape(gdp_wo.weight)[1]);
            try t.expectEqual(@as(c_int, 768), api.getShape(bound.blocks[0].attention.gdp.o_norm)[0]);
            try t.expectEqual(@as(c_int, 12), api.getShape(bound.blocks[0].attention.gdp.A_log)[0]);
            try t.expectEqual(@as(c_int, 6144), api.getShape(bound.blocks[0].ffn.dense.w1.weight)[0]);
        }
    }
}

test "mistral5 TP2 resident dense experts halve expert load bytes and account for all tensors" {
    const t = std.testing;
    const fixtures = @import("mistral5_fixtures.zig");
    const cfg = @import("mistral5_config.zig");

    const Headers = struct {
        src: *Source,
        pub fn skipTrunkExperts(_: *const @This()) bool {
            return false;
        }
        pub fn get(self: *@This(), p: []const u8, name: []const u8, shape: []const c_int, kind: schema.Kind) !api.Arr {
            const a = self.src.arena.allocator();
            const wire: st.WireDtype = switch (kind) {
                .bf16 => .bf16,
                .i32 => .i32,
                .f16 => .f16,
                .i8 => .i8,
                .fp8 => .f8_e4m3,
                .scale => .f8_e8m0,
                .widen, .f32 => .f32,
                .u32 => .u32,
                .u16 => .u16,
                .u8, .experts => .u8,
            };
            if (kind == .experts) {
                const count: usize = @intCast(shape[0]);
                const tail = name["experts.".len..];
                var elem_bytes: usize = wire.itemSize();
                for (shape[1..]) |n| elem_bytes *= @intCast(n);
                for (0..count) |id| {
                    const key = try std.fmt.allocPrint(a, "{s}experts.{d}.{s}", .{ p, id, tail });
                    try self.src.entries.put(a, key, .{
                        .fd = -1,
                        .offset = 0,
                        .entry = .{ .key = key, .shape = try a.dupe(c_int, shape[1..]), .wire_dtype = wire, .dtype = kind.dtype(), .offset = 0, .nbytes = elem_bytes },
                    });
                }
                return api.none;
            }
            const key = try std.mem.concat(a, u8, &.{ p, name });
            var nbytes: usize = wire.itemSize();
            for (shape) |n| nbytes *= @intCast(n);
            try self.src.entries.put(a, key, .{
                .fd = -1,
                .offset = 0,
                .entry = .{ .key = key, .shape = try a.dupe(c_int, shape), .wire_dtype = wire, .dtype = kind.dtype(), .offset = 0, .nbytes = nbytes },
            });
            return api.none;
        }
    };

    var src = Source{ .io = t.io, .arena = .init(t.allocator) };
    defer src.deinit();
    const a = src.arena.allocator();
    var c = try cfg.Config.parseParamsJson(a, fixtures.config);
    c.mtp = null;
    var headers = Headers{ .src = &src };
    var dummy = try schema.describe(a, &c, &headers, false);
    dummy.deinit(a);

    const tp1_shard = try types.ShardInfo.fromConfig(&c, 0, 1);
    const tp1_plan = try Plan.initWithShard(&src, &c, false, false, tp1_shard);
    const tp2_r0 = try Plan.initWithShard(&src, &c, false, false, try types.ShardInfo.fromConfig(&c, 0, 2));
    const tp2_r1 = try Plan.initWithShard(&src, &c, false, false, try types.ShardInfo.fromConfig(&c, 1, 2));

    try t.expectEqual(src.entries.count(), tp1_plan.consumed);
    try t.expectEqual(src.entries.count(), tp2_r0.consumed);
    try t.expectEqual(src.entries.count(), tp2_r1.consumed);
    var b_tp1: u64 = 0;
    for (tp1_plan.outputs.items) |o| b_tp1 += o.size;
    var b_r0: u64 = 0;
    for (tp2_r0.outputs.items) |o| b_r0 += o.size;
    var b_r1: u64 = 0;
    for (tp2_r1.outputs.items) |o| b_r1 += o.size;
    try t.expectEqual(b_r0, b_r1);
    try t.expect(b_r0 * 100 < b_tp1 * 60);
    try t.expect(b_r0 * 100 > b_tp1 * 45);
}
