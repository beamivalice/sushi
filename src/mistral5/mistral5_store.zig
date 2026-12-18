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

/// A trunk layer's routed-expert tensor: MXFP4 (`layers.S.experts.*`) or STQ (`layers.S.mlp.switch_mlp.*` and the
/// page padding of its shard).
pub fn isTrunkExpertKey(name: []const u8) bool {
    if (std.mem.startsWith(u8, name, @import("sushi_exl3").group_layout.pad_prefix)) return true;
    return std.mem.startsWith(u8, name, "layers.") and
        (std.mem.indexOf(u8, name, ".experts.") != null or std.mem.indexOf(u8, name, ".mlp.switch_mlp.") != null);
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
        if (seen != map.object.count()) {
            if (!@import("builtin").is_test) @import("../log.zig").err("[mistral5] MissingWeight: seen={d} != index={d}\n", .{ seen, map.object.count() });
            return error.MissingWeight;
        }
        return self;
    }
    pub fn deinit(self: *Source) void {
        for (self.files.items) |f| f.close(self.io);
        self.arena.deinit();
        self.* = undefined;
    }

    fn piece(self: *const Source, name: []const u8, shape: []const c_int, kind: schema.Kind) !Piece {
        const part = self.entries.get(name) orelse {
            if (!@import("builtin").is_test) @import("../log.zig").err("[mistral5] MissingWeight in Source.piece: {s}\n", .{name});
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
            .u8 => dt == .u8,
            .f32 => dt == .f32,
            .experts => dt == .u8 or dt == .f8_e8m0,
            .fp8 => dt == .bf16 or dt == .f8_e4m3,
            .scale => dt == .f32 or dt == .f8_e8m0 or dt == .u8,
            .trellis => dt == .u16,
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
    kind: schema.Kind,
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
        const a = self.src.arena.allocator();
        if (names.len != rows.len or k <= 0 or @rem(k, 128) != 0) return error.InvalidGeometry;
        const total = try schema.projectionRows(rows);
        const words = schema.fast6Words(k);
        inline for (.{ ".weight", ".scales" }, .{ schema.Kind.i32, schema.Kind.f32 }) |suffix, kind| {
            const parts = try a.alloc(Piece, names.len);
            for (names, rows, parts) |name, n, *part| {
                const key = try std.mem.concat(a, u8, &.{ p, name, suffix });
                part.* = try self.src.piece(key, if (kind == .i32) &.{ n, words } else &.{ 1, n }, kind);
            }
            const shape = try a.dupe(c_int, if (kind == .i32) &.{ total, words } else &.{ 1, total });
            try self.outputs.append(a, .{ .name = try std.mem.concat(a, u8, &.{ p, out_name, suffix }), .shape = shape, .parts = parts, .kind = kind, .size = try checkedBytes(shape, 4) });
        }
        self.consumed += 2 * names.len;
        return .{ .mode = .fast6_g1, .weight = api.none };
    }

    pub fn conv(self: *Plan, p: []const u8, rows: [3]c_int, k: c_int) !api.Arr {
        const a = self.src.arena.allocator();
        const parts = try a.alloc(Piece, 3);
        for (schema.convNames, rows, parts) |name, n, *part|
            part.* = try self.src.piece(try std.mem.concat(a, u8, &.{ p, name }), &.{ n, k }, .bf16);
        const shape = try a.dupe(c_int, &.{ try schema.convRows(rows), k });
        try self.outputs.append(a, .{ .name = try std.mem.concat(a, u8, &.{ p, "attention.conv" }), .shape = shape, .kind = .bf16, .parts = parts, .size = try checkedBytes(shape, 2) });
        self.consumed += 3;
        return api.none;
    }

    pub fn bank(self: *Plan, p: []const u8, m: @import("mistral5_config.zig").MoeConfig) !@import("mistral5_lossless_kernels.zig").RaggedBank {
        try planBank(self, p, m);
        return undefined;
    }

    pub fn get(self: *Plan, prefix: []const u8, suffix: []const u8, shape: []const c_int, kind: schema.Kind) !api.Arr {
        const a = self.src.arena.allocator();
        const name = try std.mem.concat(a, u8, &.{ prefix, suffix });
        const parts = if (kind == .experts) blk: {
            if (shape.len != 3 or !std.mem.startsWith(u8, suffix, "experts.")) return error.InvalidWeightShape;
            break :blk try self.src.stack(prefix, suffix["experts.".len..], shape[0..3]);
        } else if (kind == .trellis) blk: {
            // Stored pair-major `[E, OT/2, IT, 2, n]`; `fill` moves the tiles into the pack order `[E, IT, OT, n]`.
            if (shape.len != 4 or @rem(shape[2], 2) != 0) return error.InvalidWeightShape;
            const single = try a.alloc(Piece, 1);
            single[0] = try self.src.piece(try std.mem.concat(a, u8, &.{ name, "_pm" }), &.{ shape[0], @divExact(shape[2], 2), shape[1], 2, shape[3] }, kind);
            break :blk single;
        } else blk: {
            const single = try a.alloc(Piece, 1);
            single[0] = try self.src.piece(name, shape, kind);
            break :blk single;
        };
        const elem: usize = switch (kind) {
            .bf16, .f16, .trellis => 2,
            .f32, .widen, .i32, .u32 => 4,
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
        return initWithOptions(src, config, load_vision, false);
    }

    pub fn initWithOptions(src: *Source, config: *const Config, load_vision: bool, skip_trunk_experts: bool) !Plan {
        var self = Plan{ .src = src, .skip_trunk_experts = skip_trunk_experts };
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
        if (!skip_trunk_experts) {
            // A pair-major shard's page padding holds no weight.
            var keys = src.entries.keyIterator();
            while (keys.next()) |key| {
                if (std.mem.startsWith(u8, key.*, @import("sushi_exl3").group_layout.pad_prefix)) self.consumed += 1;
            }
        }
        if (skip_trunk_experts) {
            var keys = src.entries.keyIterator();
            while (keys.next()) |key| {
                if (isTrunkExpertKey(key.*)) self.consumed += 1;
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

    pub fn fill(self: *Plan, allocator: Allocator, arena: *mw.WeightArena) !void {
        for (self.outputs.items) |*out| out.slot = try arena.reserve(out.size);
        try arena.allocateRegions();
        for (self.src.files.items) |file| expert_io.applyReadHints(file.handle, .{ .readahead_off = false });
        try self.convert(arena, allocator);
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
        var tiles: []u16 = &.{};
        defer allocator.free(tiles);
        for (self.outputs.items) |out| {
            if (out.kind == .widen and out.parts[0].entry.wire_dtype == .bf16) widen(out.bytes(arena));
            if (out.kind == .trellis) try packOrder(allocator, out, arena, &tiles);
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

/// A trellis read pair-major (`[E, OT/2, IT, 2, n]`) rewritten in place, expert by expert, into the pack order
/// `[E, IT, OT, n]` the indexed STQ kernels read. `scratch` holds one expert and grows as needed.
fn packOrder(allocator: Allocator, out: Output, arena: *const mw.WeightArena, scratch: *[]u16) !void {
    const it: usize = @intCast(out.shape[1]);
    const ot: usize = @intCast(out.shape[2]);
    const n: usize = @intCast(out.shape[3]);
    const per = it * ot * n;
    if (scratch.len < per) scratch.* = try allocator.realloc(scratch.*, per);
    const words: []u16 = @alignCast(std.mem.bytesAsSlice(u16, out.bytes(arena)));
    var e: usize = 0;
    while (e * per < words.len) : (e += 1) {
        const expert = words[e * per ..][0..per];
        @memcpy(scratch.*[0..per], expert);
        @import("sushi_exl3").group_layout.tileMajorInverse(u16, expert, scratch.*[0..per], it, ot, n);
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
            if (!@import("builtin").is_test) @import("../log.zig").err("[mistral5] MissingWeight in BankPlan.take: {s}\n", .{key});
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

    fn expert(self: *Projection, b: *BankPlan, id: usize, which: usize, n: usize, k: usize) !void {
        var buf: [192]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, "{s}{d}.w{d}.weight", .{ b.prefix, id, which });
        const weight = try b.take(key, .u8, &.{ @intCast(n), @intCast(k / 2) });
        self.w_off[id] = @intCast(@divExact(self.weights.bytes, 16));
        const empty = n == 0 or k == 0;
        const neutral = if (empty) @max(n, k) else 0;
        try self.weights.append(b.a, weight, neutral * 16);
        const s = try std.mem.concat(b.a, u8, &.{ key, "_scale" });
        const mode = try b.take(try std.mem.concat(b.a, u8, &.{ s, ".mode" }), .u8, &.{1});
        try readExact(mode.fd, self.modes[id..][0..1], mode.offset);
        const cols = k / 32;
        const shape = [2]c_int{ @intCast(n), @intCast(cols) };
        self.row_off[id] = @intCast(self.bases.bytes);
        self.esc_off[id] = @intCast(self.values.bytes);
        if (self.modes[id] == 0) {
            self.s_off[id] = @intCast(self.raw.bytes);
            try self.raw.append(b.a, try b.take(s, .u8, &shape), neutral);
            return;
        }
        if (empty or self.modes[id] > 2) return error.InvalidScale;
        const frame = self.modes[id] == 2;
        self.s_off[id] = @intCast(self.codes.bytes);
        if (frame) {
            try self.bases.append(b.a, try b.take(try std.mem.concat(b.a, u8, &.{ s, ".row_base" }), .u8, &.{shape[0]}), 0);
        } else {
            const lut = try b.take(try std.mem.concat(b.a, u8, &.{ s, ".lut" }), .u8, &.{4});
            try readExact(lut.fd, self.lut[id * 4 ..][0..4], lut.offset);
        }
        const codes = try b.take(try std.mem.concat(b.a, u8, &.{ s, ".codes" }), .u8, if (frame) &.{ shape[0], @intCast((cols + 3) / 4) } else &.{@intCast((n * cols + 3) / 4)});
        const idx_key = try std.mem.concat(b.a, u8, &.{ s, ".esc_idx" });
        const idx = b.plan.src.entries.get(idx_key) orelse {
            if (!@import("builtin").is_test) @import("../log.zig").err("[mistral5] MissingWeight in Projection.expert: {s}\n", .{idx_key});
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

fn planBank(plan: *Plan, p: []const u8, m: @import("mistral5_config.zig").MoeConfig) !void {
    const a = plan.src.arena.allocator();
    const e: usize = m.num_experts;
    const l: usize = m.latent_dim;
    if (e == 0 or e > 512 or l == 0 or l > 2048 or l % 32 != 0 or m.top_k > 16) return error.InvalidGeometry;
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
    var one = try Projection.init(a, e);
    var two = try Projection.init(a, e);
    b.cursor = 0;
    for (heights, 0..) |*h, id| {
        if (h.* > 7168 or h.* > m.expert_hidden_dim or h.* % 32 != 0) return error.InvalidWeightShape;
        if (b.cursor != offsets[id]) return error.InvalidExpertOffset;
        try one.expert(&b, id, 1, h.*, l);
        try two.expert(&b, id, 2, l, h.*);
        h.* = @max(32, h.*);
    }
    if (b.cursor != offsets[e] or b.cursor != h_part.entry.offset) return error.InvalidExpertOffset;
    try b.vector("expert_h", heights);
    try one.finish(&b, "1", l);
    try two.finish(&b, "2", l);
}
