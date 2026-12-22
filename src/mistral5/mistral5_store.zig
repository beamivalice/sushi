//! Consolidated text and vision checkpoint. Only the inference thread publishes Cooler handles.
const std = @import("std");
const st = @import("../safetensors.zig");
const expert_io = @import("../expert_io_types.zig");
const api = @import("../tensor/api.zig");
const mw = @import("../model_weights.zig");
const schema = @import("mistral5_weights.zig");
const tp_m5 = @import("mistral5_tp.zig");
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
        return initWithShard(src, config, load_vision, skip_trunk_experts, try tp_m5.ShardInfo.fromConfig(config, 0, 1));
    }

    pub fn initWithShard(src: *Source, config: *const Config, load_vision: bool, skip_trunk_experts: bool, shard: tp_m5.ShardInfo) !Plan {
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
        for (self.outputs.items, 0..) |out, i| {
            if (out.slice == .none) continue;
            const part = out.parts[0];
            const dst = out.bytes(arena);
            const tmp = try allocator.alignedAlloc(u8, .@"4", part.entry.nbytes);
            defer allocator.free(tmp);
            try readExact(part.fd, tmp, part.offset);
            switch (out.slice) {
                .none, .rows => unreachable,
                .cols_fast6_g1 => |g| {
                    const n_rows: usize = @intCast(out.full_shape[0]);
                    try tp_m5.sliceColFast6G1(
                        std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(dst))),
                        std.mem.bytesAsSlice(u32, tmp),
                        n_rows,
                        g.full_k,
                        g.g_lo,
                        g.g_hi,
                    );
                },
                .cols => |c| {
                    const n_rows: usize = @intCast(out.full_shape[0]);
                    const full_cols: usize = @intCast(out.full_shape[1]);
                    const local_cols = c.hi - c.lo;
                    if (out.kind == .scale) {
                        if (part.entry.wire_dtype == .f32) {
                            const f32_src = std.mem.bytesAsSlice(f32, tmp);
                            for (0..n_rows) |r| {
                                for (0..local_cols) |j| {
                                    dst[r * local_cols + j] = try mxfp8.exponent(f32_src[r * full_cols + c.lo + j]);
                                }
                            }
                        } else {
                            try tp_m5.sliceColContig(dst, tmp, 1, n_rows, full_cols, c.lo, c.hi);
                            for (dst) |e| if (e == 0 or e == 255) return error.InvalidScale;
                        }
                    } else if (out.kind == .fp8 and part.entry.wire_dtype == .bf16) {
                        const bf_src = std.mem.bytesAsSlice(u16, tmp);
                        const scales = self.outputs.items[i - 1].bytes(arena);
                        const row_scales = local_cols / 32;
                        for (0..n_rows) |r| {
                            const row_bf = bf_src[r * full_cols + c.lo ..][0..local_cols];
                            const row_sc = scales[r * row_scales ..][0..row_scales];
                            try mxfp8.quantize(row_bf, row_sc, dst[r * local_cols ..][0..local_cols]);
                        }
                    } else {
                        try tp_m5.sliceColContig(dst, tmp, part.entry.wire_dtype.itemSize(), n_rows, full_cols, c.lo, c.hi);
                    }
                },
            }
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
