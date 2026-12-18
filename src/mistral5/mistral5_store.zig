//! Consolidated text and vision checkpoint. Only the inference thread publishes Cooler handles.
const std = @import("std");
const st = @import("../safetensors.zig");
const expert_io = @import("../expert_io.zig");
const api = @import("../tensor/api.zig");
const mw = @import("../model_weights.zig");
const schema = @import("mistral5_weights.zig");
const Config = @import("mistral5_config.zig").Config;
const Allocator = std.mem.Allocator;
pub const ReadOp = expert_io.ReadOp;
pub const index_name = "consolidated.safetensors.index.json";

pub fn isVisionKey(name: []const u8) bool {
    inline for (.{ "vision_encoder.", "patch_merger.", "vision_language_adapter.", "pre_mm_projector_norm." }) |prefix|
        if (std.mem.startsWith(u8, name, prefix)) return true;
    return false;
}

const Piece = struct {
    fd: std.c.fd_t,
    offset: u64,
    entry: st.HeaderEntry,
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

pub const Source = struct {
    io: std.Io,
    arena: std.heap.ArenaAllocator,
    files: std.ArrayList(std.Io.File) = .empty,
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
        if (seen != map.object.count()) return error.MissingWeight;
        return self;
    }
    pub fn deinit(self: *Source) void {
        for (self.files.items) |f| f.close(self.io);
        self.arena.deinit();
        self.* = undefined;
    }

    fn piece(self: *const Source, name: []const u8, shape: []const c_int, kind: schema.Kind) !Piece {
        const part = self.entries.get(name) orelse return error.MissingWeight;
        if (!std.mem.eql(c_int, shape, part.entry.shape)) return error.InvalidWeightShape;
        const dt = part.entry.wire_dtype;
        const valid = switch (kind) {
            .bf16 => dt == .bf16,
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

    pub fn stack(self: *Source, prefix: []const u8, suffix: []const u8, shape: *const [3]c_int) ![]const Piece {
        if (shape[0] <= 0) return error.InvalidWeightShape;
        const parts = try self.arena.allocator().alloc(Piece, @intCast(shape[0]));
        var buf: [192]u8 = undefined;
        for (parts, 0..) |*part, id| {
            const key = try std.fmt.bufPrint(&buf, "{s}experts.{d}.{s}", .{ prefix, id, suffix });
            part.* = try self.piece(key, shape[1..], .experts);
        }
        return parts;
    }
};

pub fn enqueue(parts: []const Piece, dst: []u8, ops: []ReadOp) void {
    const stride = @divExact(dst.len, parts.len);
    for (parts, ops, 0..) |part, *op, id| op.* = part.read(dst[id * stride ..][0..stride]);
}
pub fn readBatch(allocator: Allocator, ops: []const ReadOp) !void {
    var pool = expert_io.IoPool.init(allocator, expert_io.IoPool.default_workers);
    defer pool.deinit();
    try pool.readBatch(ops);
}

const Output = struct {
    name: []const u8,
    shape: []const c_int,
    kind: schema.Kind,
    parts: []const Piece,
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

    pub fn get(self: *Plan, prefix: []const u8, suffix: []const u8, shape: []const c_int, kind: schema.Kind) !api.Arr {
        const a = self.src.arena.allocator();
        const name = try std.mem.concat(a, u8, &.{ prefix, suffix });
        const parts = if (kind == .experts) blk: {
            if (shape.len != 3 or !std.mem.startsWith(u8, suffix, "experts.")) return error.InvalidWeightShape;
            break :blk try self.src.stack(prefix, suffix["experts.".len..], shape[0..3]);
        } else blk: {
            const single = try a.alloc(Piece, 1);
            single[0] = try self.src.piece(name, shape, kind);
            break :blk single;
        };
        const elem: usize = switch (kind) {
            .bf16 => 2,
            .f32 => 4,
            else => 1,
        };
        const size = try checkedBytes(shape, elem);
        const out = Output{ .name = name, .shape = try a.dupe(c_int, shape), .kind = kind, .parts = parts, .size = size };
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
        self.consumed += parts.len;
        return api.none;
    }

    pub fn init(src: *Source, config: *const Config, load_vision: bool) !Plan {
        var self = Plan{ .src = src };
        const a = src.arena.allocator();
        _ = try schema.describe(a, config, &self, src.has_vision);
        if (load_vision and config.vision != null) {
            try schema.describeVision(config, &self);
        } else {
            var keys = src.entries.keyIterator();
            while (keys.next()) |key| {
                if (isVisionKey(key.*)) self.consumed += 1;
            }
        }
        if (config.mtp == null) {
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
            if (out.kind == .scale or (out.kind == .fp8 and out.parts[0].entry.wire_dtype == .bf16)) {
                needs_convert = true;
                break;
            }
        }
        if (!needs_convert) return;
        const scratch = try allocator.alloc(u32, 1 << 18);
        defer allocator.free(scratch);
        for (self.outputs.items, 0..) |out, i| {
            if (out.kind == .scale) try readScales(out.parts[0], out.bytes(arena), scratch);
            if (out.kind == .fp8 and out.parts[0].entry.wire_dtype == .bf16)
                try readBf16(out.parts[0], out.bytes(arena), self.outputs.items[i - 1].bytes(arena), std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(scratch)));
        }
    }

    pub fn load(self: *Plan, allocator: Allocator) !mw.Weights {
        var arena = mw.WeightArena.init(allocator);
        defer arena.deinit();
        for (self.outputs.items) |*out| out.slot = try arena.reserve(out.size);
        try arena.allocateRegions();
        for (self.src.files.items) |file| expert_io.applyReadHints(file.handle, .{ .readahead_off = false });
        try self.convert(&arena, allocator);
        var total_ops: usize = 0;
        for (self.outputs.items) |out| {
            if (out.kind == .scale or (out.kind == .fp8 and out.parts[0].entry.wire_dtype == .bf16)) continue;
            total_ops += out.parts.len;
        }
        const ops = try allocator.alloc(ReadOp, total_ops);
        defer allocator.free(ops);
        var count: usize = 0;
        for (self.outputs.items) |out| {
            if (out.kind == .scale or (out.kind == .fp8 and out.parts[0].entry.wire_dtype == .bf16)) continue;
            enqueue(out.parts, out.bytes(&arena), ops[count..][0..out.parts.len]);
            count += out.parts.len;
        }
        if (count > 0) try readBatch(allocator, ops[0..count]);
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
        for (chunk, 0..) |bits, i| dst[pos + i] = try exponent(@bitCast(bits));
        pos += chunk.len;
    }
}
fn readBf16(part: Piece, dst: []u8, scales: []const u8, scratch: []u16) !void {
    if (dst.len % 32 != 0 or scratch.len % 32 != 0) return error.InvalidWeightShape;
    var pos: usize = 0;
    while (pos < dst.len) {
        const chunk = scratch[0..@min(scratch.len, dst.len - pos)];
        try readExact(part.fd, std.mem.sliceAsBytes(chunk), part.offset + 2 * pos);
        try quantize(chunk, scales[pos / 32 ..][0 .. chunk.len / 32], dst[pos..][0..chunk.len]);
        pos += chunk.len;
    }
}

pub fn exponent(value: f32) !u8 {
    const bits: u32 = @bitCast(value);
    const e: u8 = @truncate(bits >> 23);
    if (bits & 0x807fffff != 0 or e == 0 or e == 255) return error.InvalidScale;
    return e;
}

/// BF16 and E8M0 share the same exponent bias. Normalize subnormals and shift
/// the significand directly to round once to nearest-even, including across
/// the E4M3 normal boundary.
pub fn quantize(input: []const u16, scales: []const u8, codes: []u8) !void {
    if (input.len != codes.len or input.len != scales.len * 32) return error.InvalidWeightShape;
    for (scales, 0..) |s, i| {
        if (s == 0 or s == 255) return error.InvalidScale;
        for (input[i * 32 ..][0..32], codes[i * 32 ..][0..32]) |bits, *code| {
            const sign: u8 = @intCast((bits >> 8) & 128);
            const mag: u16 = bits & 0x7fff;
            if (mag == 0) {
                code.* = sign;
                continue;
            }
            const e: i16 = @intCast((mag >> 7) & 255);
            if (e == 255) return error.InvalidWeight;
            var power: i16 = undefined;
            var mant: u16 = undefined;
            if (e == 0) {
                const m7: u8 = @truncate(mag & 127);
                const lz: u4 = @clz(m7);
                power = 1 - @as(i16, lz) - @as(i16, s);
                mant = @as(u16, m7) << lz;
            } else {
                power = e - @as(i16, s);
                mant = (mag & 127) | 128;
            }
            const shift: u4 = @intCast(std.math.clamp(-power - 2, 4, 9));
            const half = @as(u16, 1) << (shift - 1);
            const rounded = (mant + half - 1 + ((mant >> shift) & 1)) >> shift;
            const base: u16 = @intCast(@max(power + 6, 0) * 8);
            code.* = sign | @as(u8, @intCast(@min(126, base + rounded)));
        }
    }
}

pub fn dequantize(codes: []const u8, scales: []const u8, output: []u16) !void {
    if (codes.len != output.len or codes.len != scales.len * 32) return error.InvalidWeightShape;
    for (codes, output, 0..) |code, *out, i| {
        const s = scales[i / 32];
        if (s == 0 or s == 255) return error.InvalidScale;
        const mag = code & 127;
        if (mag == 127) return error.InvalidWeight;
        const value: f32 = if (mag < 8) @as(f32, @floatFromInt(mag)) / 512 else @bitCast((@as(u32, mag) + 960) << 20);
        const scale: f32 = @bitCast(@as(u32, s) << 23);
        const bits: u32 = @bitCast(value * scale);
        out.* = (@as(u16, code & 128) << 8) | @as(u16, @intCast((bits + 0x7fff + ((bits >> 16) & 1)) >> 16));
    }
}
