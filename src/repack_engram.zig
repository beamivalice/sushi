//! `sushi repack <pack> --engram`: packs raw MXFP8 or BF16 Engram shards into `<pack>/engram_table.bin`
//! (or `--out <file>`), verifies every row via uncached readback SHA-256 before atomic rename, and cleans
//! up `model.safetensors.index.json`, pure-Engram shards, `config.json`, and pull seals. Links no MLX.
const std = @import("std");
const builtin = @import("builtin");
const repack = @import("repack.zig");
const stamp = @import("repack_stamp.zig");
const codec = @import("engram_codec.zig");
const engram_header = @import("engram_header.zig");
const expert_io = @import("expert_io.zig");
const uncached_read = @import("uncached_read.zig");
const disk_placement = @import("disk_placement.zig");
const hf_pull = @import("hf_pull.zig");
const FolderId = @import("folder_identity.zig").FolderId;
const log = @import("log.zig");

const Sha = std.crypto.hash.sha2.Sha256;
const spare_bytes: u64 = 1 << 30;
const batch_blocks: usize = 512;
const batch_rows: usize = batch_blocks * codec.block_rows;

pub const Options = struct {
    out_path: ?[]const u8 = null,
    keep_shards: bool = false,
    workers: usize = 8,
    /// Test seams.
    free_bytes: ?u64 = null,
    count_self: bool = false,
    corrupt_tmp: bool = false,
};

pub const Outcome = enum {
    built,
    already_compressed,
};

pub const Summary = struct {
    outcome: Outcome,
    tables: usize = 0,
    raw_bytes: u64 = 0,
    out_bytes: u64 = 0,
    dropped_shards: usize = 0,
};

const TensorLoc = struct {
    shard: []const u8,
    offset: u64,
    nbytes: u64,
    rows: u64,
    cols: u32,
};

const SourceTable = struct {
    weight_name: []const u8,
    scale_name: ?[]const u8,
    w: TensorLoc,
    s: ?TensorLoc,
    rows: u64,
    head_dim: u32,
    sdim: u32,
    w_row: u32,
};

const ShardInfo = struct {
    name: []const u8,
    link: bool,
    size: u64,
    data_start: u64,
    tensors: []ShardTensor,
};

const ShardTensor = struct {
    key: []const u8,
    dtype: []const u8,
    shape: [2]u64,
    ndim: usize,
    start: u64,
    end: u64,
};

fn isEngramWeightKey(key: []const u8) ?struct { scale_key_prefix: ?[]const u8, bf16_only: bool } {
    const mxfp8_suf = ".engram.embed.weight";
    if (std.mem.endsWith(u8, key, mxfp8_suf)) {
        return .{ .scale_key_prefix = key[0 .. key.len - "weight".len], .bf16_only = false };
    }
    const bf16_suf = ".engram_layer.multi_head_embedding.embedding.weight";
    if (std.mem.endsWith(u8, key, bf16_suf)) {
        return .{ .scale_key_prefix = null, .bf16_only = true };
    }
    return null;
}

fn readShardInfo(a: std.mem.Allocator, dir: []const u8, name: []const u8) !ShardInfo {
    const path = try repack.pathZ(a, dir, name);
    var st: std.c.Stat = undefined;
    if (repack.lstat(path.ptr, &st) != 0) return error.FileNotFound;
    const is_link = std.c.S.ISLNK(st.mode);

    const fd = try repack.openFd(path, false);
    defer _ = std.c.close(fd);
    const fsize = try repack.fileSize(fd);
    const hdr = try expert_io.SafetensorsHeader.read(a, fd);
    if (hdr.parsed.value != .object) return error.InvalidSafetensorsHeader;
    const obj = hdr.parsed.value.object;

    var list: std.ArrayList(ShardTensor) = .empty;
    for (obj.keys(), obj.values()) |k, v| {
        if (std.mem.eql(u8, k, "__metadata__")) continue;
        if (v != .object) return error.InvalidSafetensorsHeader;
        const dt = v.object.get("dtype") orelse return error.InvalidSafetensorsHeader;
        const sh = v.object.get("shape") orelse return error.InvalidSafetensorsHeader;
        const offs = v.object.get("data_offsets") orelse return error.InvalidSafetensorsHeader;
        if (dt != .string or sh != .array or offs != .array or offs.array.items.len != 2)
            return error.InvalidSafetensorsHeader;
        const lo = offs.array.items[0];
        const hi = offs.array.items[1];
        if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer)
            return error.InvalidSafetensorsHeader;
        const start: u64 = @intCast(lo.integer);
        const end: u64 = @intCast(hi.integer);
        if ((std.math.add(u64, hdr.data_start, end) catch return error.InvalidSafetensorsHeader) > fsize)
            return error.InvalidSafetensorsHeader;

        var shape2: [2]u64 = .{ 0, 0 };
        for (sh.array.items, 0..) |d, i| {
            if (d != .integer or d.integer < 0) return error.InvalidSafetensorsHeader;
            if (i < 2) shape2[i] = @intCast(d.integer);
        }
        try list.ensureUnusedCapacity(a, 1);
        const key_copy = try a.dupe(u8, k);
        const dt_copy = try a.dupe(u8, dt.string);
        list.appendAssumeCapacity(.{
            .key = key_copy,
            .dtype = dt_copy,
            .shape = shape2,
            .ndim = sh.array.items.len,
            .start = start,
            .end = end,
        });
    }
    return .{
        .name = try a.dupe(u8, name),
        .link = is_link,
        .size = fsize,
        .data_start = hdr.data_start,
        .tensors = list.items,
    };
}

fn streamMinBits(mode: codec.StreamMode, lens: *const [256]u8, count: u32) u32 {
    if (count == 0) return 0;
    return switch (mode) {
        .const_byte => 0,
        .raw => count * 8,
        .huff12 => blk: {
            var m: u8 = codec.max_code_bits;
            for (lens) |l| if (l > 0 and l < m) {
                m = l;
            };
            break :blk count * @as(u32, m);
        },
    };
}

fn floorMinRowBytes(meta: *const codec.Meta) u16 {
    const raw_row = meta.rawRowBytes();
    var bits0: u32 = 0;
    var bits1: u32 = 0;
    if (meta.sdim > 0) {
        bits0 = streamMinBits(meta.mode0, &meta.code_lens_0, meta.w_row);
        bits1 = if (meta.scale_uniform_flag)
            1 + streamMinBits(meta.mode1, &meta.code_lens_1, 1)
        else
            streamMinBits(meta.mode1, &meta.code_lens_1, meta.sdim);
    } else {
        bits0 = streamMinBits(meta.mode0, &meta.code_lens_0, meta.head_dim);
        bits1 = streamMinBits(meta.mode1, &meta.code_lens_1, meta.head_dim);
    }
    const min_bytes: u32 = @min(raw_row, (bits0 + bits1 + 7) / 8);
    return @intCast(min_bytes);
}

fn discoverSourceTables(
    a: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    index_opt: ?std.json.ObjectMap,
    report: *stamp.Report,
) !struct { tables: []SourceTable, shards: []ShardInfo } {
    var shard_names: std.ArrayList([]const u8) = .empty;
    if (index_opt) |idx| {
        const wm = idx.get("weight_map") orelse return error.InvalidSafetensorsIndex;
        if (wm != .object) return error.InvalidSafetensorsIndex;
        for (wm.object.values()) |v| {
            if (v != .string or v.string.len == 0) return error.InvalidSafetensorsIndex;
            var seen = false;
            for (shard_names.items) |s| seen = seen or std.mem.eql(u8, s, v.string);
            if (!seen) try shard_names.append(a, v.string);
        }
    } else {
        var d = std.Io.Dir.openDirAbsolute(io, dir, .{ .iterate = true }) catch return error.RepackNotAPack;
        defer d.close(io);
        var it = d.iterate();
        while (try it.next(io)) |e| {
            if (!std.mem.endsWith(u8, e.name, ".safetensors")) continue;
            try shard_names.ensureUnusedCapacity(a, 1);
            const name_copy = try a.dupe(u8, e.name);
            shard_names.appendAssumeCapacity(name_copy);
        }
    }
    std.mem.sort([]const u8, shard_names.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);

    var shards: std.ArrayList(ShardInfo) = .empty;
    for (shard_names.items) |sname| {
        const info = readShardInfo(a, dir, sname) catch |err| switch (err) {
            error.FileNotFound => if (index_opt != null) return error.RepackShardMissing else continue,
            else => return err,
        };
        try shards.append(a, info);
    }

    const Lookup = struct {
        fn find(all: []const ShardInfo, wm_opt: ?std.json.ObjectMap, key: []const u8) ?struct { shard: ShardInfo, t: ShardTensor } {
            var want_shard: ?[]const u8 = null;
            if (wm_opt) |wm| {
                const sv = wm.get(key) orelse return null;
                if (sv != .string) return null;
                want_shard = sv.string;
            }
            for (all) |sh| {
                if (want_shard) |ws| if (!std.mem.eql(u8, sh.name, ws)) continue;
                for (sh.tensors) |t| if (std.mem.eql(u8, t.key, key)) return .{ .shard = sh, .t = t };
            }
            return null;
        }
    };

    const wm_opt: ?std.json.ObjectMap = if (index_opt) |idx| blk: {
        const wmv = idx.get("weight_map") orelse return error.InvalidSafetensorsIndex;
        if (wmv != .object) return error.InvalidSafetensorsIndex;
        break :blk wmv.object;
    } else null;
    var tables: std.ArrayList(SourceTable) = .empty;
    for (shards.items) |sh| {
        for (sh.tensors) |t| {
            const match = isEngramWeightKey(t.key) orelse continue;
            const owner = Lookup.find(shards.items, wm_opt, t.key) orelse continue;
            if (!std.mem.eql(u8, owner.shard.name, sh.name)) continue;
            if (t.ndim != 2 or t.shape[0] == 0 or t.shape[1] == 0 or t.shape[1] > std.math.maxInt(u32))
                return error.EngramTableGeometry;

            const rows = t.shape[0];
            const head_dim: u32 = @intCast(t.shape[1]);
            if (!match.bf16_only and std.mem.eql(u8, t.dtype, "F8_E4M3")) {
                if (head_dim % 32 != 0) {
                    report.say("{s} ({s}): MXFP8 head_dim {d} is not a multiple of 32", .{ t.key, sh.name, head_dim });
                    return error.EngramTableGeometry;
                }
                const sdim = head_dim / 32;
                const raw_row = std.math.add(u32, head_dim, sdim) catch return error.EngramTableGeometry;
                if (raw_row > std.math.maxInt(u16)) {
                    report.say("{s} ({s}): row byte width {d} exceeds 65535", .{ t.key, sh.name, raw_row });
                    return error.EngramTableGeometry;
                }
                const scale_key = try std.fmt.allocPrint(a, "{s}scale", .{match.scale_key_prefix.?});
                const found_s = Lookup.find(shards.items, wm_opt, scale_key) orelse {
                    report.say("{s}: missing companion scale tensor {s}", .{ t.key, scale_key });
                    return error.EngramTableMissing;
                };
                if (!std.mem.eql(u8, found_s.t.dtype, "F8_E8M0") or found_s.t.ndim != 2)
                    return error.EngramTableHeader;
                if (found_s.t.shape[0] != rows or found_s.t.shape[1] != sdim)
                    return error.EngramTableGeometry;
                const w_bytes = std.math.mul(u64, rows, head_dim) catch return error.EngramTableSize;
                const s_bytes = std.math.mul(u64, rows, sdim) catch return error.EngramTableSize;
                if (t.end - t.start != w_bytes or found_s.t.end - found_s.t.start != s_bytes)
                    return error.EngramTableSize;
                try tables.append(a, .{
                    .weight_name = t.key,
                    .scale_name = scale_key,
                    .w = .{ .shard = sh.name, .offset = sh.data_start + t.start, .nbytes = w_bytes, .rows = rows, .cols = head_dim },
                    .s = .{ .shard = found_s.shard.name, .offset = found_s.shard.data_start + found_s.t.start, .nbytes = s_bytes, .rows = rows, .cols = sdim },
                    .rows = rows,
                    .head_dim = head_dim,
                    .sdim = sdim,
                    .w_row = head_dim,
                });
            } else if (match.bf16_only and std.mem.eql(u8, t.dtype, "BF16")) {
                const w_row = std.math.mul(u32, head_dim, 2) catch return error.EngramTableGeometry;
                if (w_row > std.math.maxInt(u16)) {
                    report.say("{s} ({s}): BF16 row byte width {d} exceeds 65535", .{ t.key, sh.name, w_row });
                    return error.EngramTableGeometry;
                }
                const w_bytes = std.math.mul(u64, rows, w_row) catch return error.EngramTableSize;
                if (t.end - t.start != w_bytes) return error.EngramTableSize;
                try tables.append(a, .{
                    .weight_name = t.key,
                    .scale_name = null,
                    .w = .{ .shard = sh.name, .offset = sh.data_start + t.start, .nbytes = w_bytes, .rows = rows, .cols = head_dim },
                    .s = null,
                    .rows = rows,
                    .head_dim = head_dim,
                    .sdim = 0,
                    .w_row = w_row,
                });
            } else {
                report.say("{s} ({s}): unexpected Engram dtype {s}", .{ t.key, sh.name, t.dtype });
                return error.EngramTableHeader;
            }
        }
    }

    std.mem.sort(SourceTable, tables.items, {}, struct {
        fn lt(_: void, x: SourceTable, y: SourceTable) bool {
            return std.mem.lessThan(u8, x.weight_name, y.weight_name);
        }
    }.lt);
    return .{ .tables = tables.items, .shards = shards.items };
}

const HistogramCtx = struct {
    w_fd: std.c.fd_t,
    s_fd: std.c.fd_t,
    table: SourceTable,
    num_batches: usize,
    w_digests: [][Sha.digest_length]u8,
    s_digests: [][Sha.digest_length]u8,
    next: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),
    err: anyerror = error.RepackIoFailed,

    const WorkerOut = struct {
        freq0: [256]u64 = @splat(0),
        freq1: [256]u64 = @splat(0),
        uniform_rows: u64 = 0,
    };

    fn run(self: *HistogramCtx, out: *WorkerOut) void {
        const wl: usize = self.table.w_row;
        const sl: usize = self.table.sdim;
        const w_buf = std.heap.page_allocator.alloc(u8, batch_rows * wl) catch {
            self.latch(error.OutOfMemory);
            return;
        };
        defer std.heap.page_allocator.free(w_buf);
        var empty_s: [0]u8 = .{};
        const s_buf: []u8 = if (sl > 0) (std.heap.page_allocator.alloc(u8, batch_rows * sl) catch {
            self.latch(error.OutOfMemory);
            return;
        }) else empty_s[0..];
        defer if (sl > 0) std.heap.page_allocator.free(s_buf);

        while (!self.failed.load(.acquire)) {
            const bi = self.next.fetchAdd(1, .monotonic);
            if (bi >= self.num_batches) return;
            const r0: u64 = @as(u64, bi) * batch_rows;
            const nrows: usize = @intCast(@min(@as(u64, batch_rows), self.table.rows - r0));
            const wb = w_buf[0 .. nrows * wl];
            expert_io.readExact(self.w_fd, wb, self.table.w.offset + r0 * wl) catch |e| {
                self.latch(e);
                return;
            };
            Sha.hash(wb, &self.w_digests[bi], .{});

            if (sl > 0) {
                const sb = s_buf[0 .. nrows * sl];
                expert_io.readExact(self.s_fd, sb, self.table.s.?.offset + r0 * sl) catch |e| {
                    self.latch(e);
                    return;
                };
                Sha.hash(sb, &self.s_digests[bi], .{});
                for (wb) |b| out.freq0[b] += 1;
                for (sb) |b| out.freq1[b] += 1;
                if (sl > 1) {
                    for (0..nrows) |r| {
                        const sr = sb[r * sl ..][0..sl];
                        if (std.mem.allEqual(u8, sr, sr[0])) out.uniform_rows += 1;
                    }
                }
            } else {
                const hd: usize = self.table.head_dim;
                for (0..nrows) |r| {
                    const row = wb[r * wl ..][0..wl];
                    for (0..hd) |c| {
                        out.freq1[row[2 * c]] += 1;
                        out.freq0[row[2 * c + 1]] += 1;
                    }
                }
            }
        }
    }

    fn latch(self: *HistogramCtx, e: anyerror) void {
        if (self.failed.cmpxchgStrong(false, true, .acq_rel, .acquire) == null) self.err = e;
    }
};

const VerifyCtx = struct {
    fd: std.c.fd_t,
    entry: engram_header.TableEntry,
    decoder: *const codec.RowDecoder,
    num_batches: usize,
    w_digests: []const [Sha.digest_length]u8,
    s_digests: []const [Sha.digest_length]u8,
    next: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),
    err: anyerror = error.RepackVerifyFailed,

    fn run(self: *VerifyCtx) void {
        const meta = &self.entry.meta;
        const wl: usize = meta.w_row;
        const sl: usize = meta.sdim;
        const le: usize = meta.len_elem_bytes;

        const w_out = std.heap.page_allocator.alloc(u8, batch_rows * wl) catch {
            self.latch(error.OutOfMemory);
            return;
        };
        defer std.heap.page_allocator.free(w_out);
        var empty_so: [0]u8 = .{};
        const s_out: []u8 = if (sl > 0) (std.heap.page_allocator.alloc(u8, batch_rows * sl) catch {
            self.latch(error.OutOfMemory);
            return;
        }) else empty_so[0..];
        defer if (sl > 0) std.heap.page_allocator.free(s_out);
        const lens_buf = std.heap.page_allocator.alloc(u8, batch_rows * le) catch {
            self.latch(error.OutOfMemory);
            return;
        };
        defer std.heap.page_allocator.free(lens_buf);
        const blocks_buf = std.heap.page_allocator.alloc(u8, (batch_blocks + 1) * 8) catch {
            self.latch(error.OutOfMemory);
            return;
        };
        defer std.heap.page_allocator.free(blocks_buf);
        const comp_buf = std.heap.page_allocator.alloc(u8, batch_rows * (wl + sl)) catch {
            self.latch(error.OutOfMemory);
            return;
        };
        defer std.heap.page_allocator.free(comp_buf);
        const scratch = std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_max), uncached_read.scratch_bytes) catch {
            self.latch(error.OutOfMemory);
            return;
        };
        defer std.heap.page_allocator.free(scratch);

        while (!self.failed.load(.acquire)) {
            const bi = self.next.fetchAdd(1, .monotonic);
            if (bi >= self.num_batches) return;
            const r0: u64 = @as(u64, bi) * batch_rows;
            const nrows: usize = @intCast(@min(@as(u64, batch_rows), meta.rows - r0));
            const b0: u64 = r0 / codec.block_rows;
            const nblocks: usize = (nrows + codec.block_rows - 1) / codec.block_rows;

            const b_slice = blocks_buf[0 .. (nblocks + 1) * 8];
            uncached_read.read(self.fd, b_slice, self.entry.blocks_off + b0 * 8, scratch) catch |e| {
                self.latch(e);
                return;
            };
            const l_slice = lens_buf[0 .. nrows * le];
            uncached_read.read(self.fd, l_slice, self.entry.lens_off + r0 * le, scratch) catch |e| {
                self.latch(e);
                return;
            };

            const data_lo = std.mem.readInt(u64, b_slice[0..8], .little);
            const data_hi = std.mem.readInt(u64, b_slice[nblocks * 8 ..][0..8], .little);
            if (data_hi < data_lo or data_hi > meta.payload_bytes or data_hi - data_lo > comp_buf.len) {
                self.latch(error.RepackVerifyFailed);
                return;
            }
            const c_len: usize = @intCast(data_hi - data_lo);
            const c_slice = comp_buf[0..c_len];
            if (c_len > 0) {
                uncached_read.read(self.fd, c_slice, self.entry.data_off + data_lo, scratch) catch |e| {
                    self.latch(e);
                    return;
                };
            }

            var cursor: u64 = data_lo;
            for (0..nrows) |ri| {
                if ((ri % codec.block_rows) == 0) {
                    const blk_off = std.mem.readInt(u64, b_slice[(ri / codec.block_rows) * 8 ..][0..8], .little);
                    if (blk_off != cursor) {
                        self.latch(error.RepackVerifyFailed);
                        return;
                    }
                }
                const delta: u32 = if (le == 1) l_slice[ri] else std.mem.readInt(u16, l_slice[ri * 2 ..][0..2], .little);
                const rlen: usize = @as(usize, meta.min_row_bytes) + delta;
                const rel: usize = @intCast(cursor - data_lo);
                if (rel + rlen > c_slice.len) {
                    self.latch(error.RepackVerifyFailed);
                    return;
                }
                const w_dst = w_out[ri * wl ..][0..wl];
                const s_dst: ?[]u8 = if (sl > 0) s_out[ri * sl ..][0..sl] else null;
                if (!self.decoder.decodeRow(c_slice[rel..][0..rlen], w_dst, s_dst)) {
                    self.latch(error.RepackVerifyFailed);
                    return;
                }
                cursor += rlen;
            }
            if (cursor != data_hi) {
                self.latch(error.RepackVerifyFailed);
                return;
            }

            var got_w: [Sha.digest_length]u8 = undefined;
            Sha.hash(w_out[0 .. nrows * wl], &got_w, .{});
            if (!std.mem.eql(u8, &got_w, &self.w_digests[bi])) {
                self.latch(error.RepackVerifyFailed);
                return;
            }
            if (sl > 0) {
                var got_s: [Sha.digest_length]u8 = undefined;
                Sha.hash(s_out[0 .. nrows * sl], &got_s, .{});
                if (!std.mem.eql(u8, &got_s, &self.s_digests[bi])) {
                    self.latch(error.RepackVerifyFailed);
                    return;
                }
            }
        }
    }

    fn latch(self: *VerifyCtx, e: anyerror) void {
        if (self.failed.cmpxchgStrong(false, true, .acq_rel, .acquire) == null) self.err = e;
    }
};

const BuiltTablePlan = struct {
    weight_name: []const u8,
    meta: codec.Meta,
    meta_rel: u64,
    blocks_rel: u64,
    blocks_bytes: u64,
    lens_rel: u64,
    lens_bytes: u64,
    data_rel: u64,
    data_bytes: u64,
    pad_rel: u64 = 0,
    pad_bytes: u64 = 0,
    w_digests: [][Sha.digest_length]u8,
    s_digests: [][Sha.digest_length]u8,
    num_batches: usize,
};

fn buildHeaderBytes(
    a: std.mem.Allocator,
    plans: []const BuiltTablePlan,
    pack_rev: ?[]const u8,
    data_start: u64,
) ![]u8 {
    var json: std.ArrayList(u8) = .empty;
    try json.appendSlice(a, "{\"__metadata__\":{\"format\":");
    try repack.appendJsonString(a, &json, engram_header.format_name);
    try json.appendSlice(a, ",\"codec\":");
    try repack.appendJsonString(a, &json, engram_header.codec_name);
    if (pack_rev) |rev| {
        try json.appendSlice(a, ",\"pack_revision\":");
        try repack.appendJsonString(a, &json, rev);
    }
    try json.append(a, '}');

    for (plans, 0..) |p, pi| {
        const lens_dtype = if (p.meta.len_elem_bytes == 1) "U8" else "U16";
        const nblocks = codec.Meta.blockCount(p.meta.rows) + 1;
        const entries = [_]struct { suf: []const u8, dt: []const u8, len: u64, lo: u64, hi: u64 }{
            .{ .suf = ".meta", .dt = "U8", .len = codec.meta_bytes, .lo = p.meta_rel, .hi = p.meta_rel + codec.meta_bytes },
            .{ .suf = ".blocks", .dt = "U64", .len = nblocks, .lo = p.blocks_rel, .hi = p.blocks_rel + p.blocks_bytes },
            .{ .suf = ".lens", .dt = lens_dtype, .len = p.meta.rows, .lo = p.lens_rel, .hi = p.lens_rel + p.lens_bytes },
            .{ .suf = ".data", .dt = "U8", .len = p.data_bytes, .lo = p.data_rel, .hi = p.data_rel + p.data_bytes },
        };
        for (entries) |e| {
            try json.append(a, ',');
            const full_key = try std.fmt.allocPrint(a, "{s}{s}", .{ p.weight_name, e.suf });
            try repack.appendJsonString(a, &json, full_key);
            try json.print(a, ":{{\"dtype\":\"{s}\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ e.dt, e.len, e.lo, e.hi });
        }
        if (p.pad_bytes > 0) {
            try json.print(a, ",\"__pad__.{d}\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{
                pi,
                p.pad_bytes,
                p.pad_rel,
                p.pad_rel + p.pad_bytes,
            });
        }
    }
    try json.append(a, '}');
    if (8 + json.items.len > data_start) return error.RepackIoFailed;
    const pad_to: usize = @intCast(data_start - 8);
    while (json.items.len < pad_to) try json.append(a, ' ');

    const head = try a.alloc(u8, @intCast(data_start));
    std.mem.writeInt(u64, head[0..8], json.items.len, .little);
    @memcpy(head[8..], json.items);
    return head;
}

fn isPackedByNames(packed_weights: []const []const u8, key: []const u8) bool {
    for (packed_weights) |wn| {
        if (std.mem.eql(u8, wn, key)) return true;
        if (isEngramWeightKey(wn)) |m| if (m.scale_key_prefix) |pre| {
            if (std.mem.startsWith(u8, key, pre) and std.mem.eql(u8, key[pre.len..], "scale")) return true;
        };
    }
    return false;
}

fn readPackedWeightNames(a: std.mem.Allocator, dir: []const u8) ![]const []const u8 {
    const path = try repack.pathZ(a, dir, engram_header.file_name);
    const fd = try repack.openFd(path, false);
    defer _ = std.c.close(fd);
    const hdr = try expert_io.SafetensorsHeader.read(a, fd);
    if (hdr.parsed.value != .object) return error.EngramTableHeader;
    var names: std.ArrayList([]const u8) = .empty;
    for (hdr.parsed.value.object.keys()) |k| {
        if (!std.mem.endsWith(u8, k, ".meta")) continue;
        const base = k[0 .. k.len - ".meta".len];
        try names.ensureUnusedCapacity(a, 1);
        const dup = try a.dupe(u8, base);
        names.appendAssumeCapacity(dup);
    }
    return names.items;
}

fn rewriteIndexWithoutPacked(
    a: std.mem.Allocator,
    index: std.json.ObjectMap,
    packed_weights: []const []const u8,
    drop_shards: []const []const u8,
) !struct { bytes: []u8, changed: bool } {
    var out: std.ArrayList(u8) = .empty;
    var changed = false;
    try out.appendSlice(a, "{\n");
    var first = true;
    for (index.keys(), index.values()) |key, value| {
        if (!first) try out.appendSlice(a, ",\n");
        first = false;
        try out.append(a, ' ');
        try repack.appendJsonString(a, &out, key);
        try out.appendSlice(a, ": ");
        if (!std.mem.eql(u8, key, "weight_map") or value != .object) {
            try out.appendSlice(a, try std.json.Stringify.valueAlloc(a, value, .{}));
            continue;
        }
        try out.appendSlice(a, "{\n");
        var n: usize = 0;
        for (value.object.keys(), value.object.values()) |k, v| {
            if (v != .string) return error.InvalidSafetensorsIndex;
            var on_dropped = false;
            for (drop_shards) |ds| on_dropped = on_dropped or std.mem.eql(u8, ds, v.string);
            if (isPackedByNames(packed_weights, k) or (on_dropped and std.mem.startsWith(u8, k, "__pad__."))) {
                changed = true;
                continue;
            }
            if (n > 0) try out.appendSlice(a, ",\n");
            n += 1;
            try out.appendSlice(a, "  ");
            try repack.appendJsonString(a, &out, k);
            try out.appendSlice(a, ": ");
            try repack.appendJsonString(a, &out, v.string);
        }
        try out.appendSlice(a, "\n }");
    }
    try out.appendSlice(a, "\n}\n");
    return .{ .bytes = out.items, .changed = changed };
}

/// `weight_map` value `v` names shard `name`, ignoring a leading `./` and ASCII case (APFS is case-insensitive).
fn sameShard(v: []const u8, name: []const u8) bool {
    const p = if (std.mem.startsWith(u8, v, "./")) v[2..] else v;
    return std.ascii.eqlIgnoreCase(p, name);
}

/// Whether `weight_map` serves `key` from a shard other than `shard`, or serves its STQ replacement
/// (`<base>.trellis` for `<base>.weight` / `<base>.scale`) from anywhere.
fn servedElsewhere(a: std.mem.Allocator, wm_opt: ?std.json.ObjectMap, key: []const u8, shard: []const u8) bool {
    const wm = wm_opt orelse return false;
    if (wm.get(key)) |v| return v == .string and !sameShard(v.string, shard);
    for ([_][]const u8{ ".weight", ".scale" }) |suffix| {
        if (!std.mem.endsWith(u8, key, suffix)) continue;
        const trellis = std.fmt.allocPrint(a, "{s}.trellis", .{key[0 .. key.len - suffix.len]}) catch return false;
        if (wm.get(trellis)) |v| return v == .string;
    }
    return false;
}

fn finalizeInPackCleanup(
    a: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    cfg_raw_opt: ?[]const u8,
    pack_rev: ?[]const u8,
    rev_unstamped: []const []const u8,
    count_self: bool,
) !usize {
    const packed_weights = try readPackedWeightNames(a, dir);
    var index_opt: ?std.json.ObjectMap = null;
    if (repack.readSmall(io, a, dir, "model.safetensors.index.json")) |idx_raw| {
        const idx = std.json.parseFromSliceLeaky(std.json.Value, a, idx_raw, .{}) catch return error.InvalidSafetensorsIndex;
        if (idx != .object) return error.InvalidSafetensorsIndex;
        index_opt = idx.object;
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }

    var candidates: std.ArrayList([]const u8) = .empty;
    {
        var d = try std.Io.Dir.openDirAbsolute(io, dir, .{ .iterate = true });
        defer d.close(io);
        var it = d.iterate();
        while (try it.next(io)) |e| {
            if (!std.mem.endsWith(u8, e.name, ".safetensors")) continue;
            const sh = readShardInfo(a, dir, e.name) catch continue;
            // Once the index stops naming this shard nothing opens it, so a non-packed tensor here is dead when the
            // index serves that key from another shard or lists its STQ replacement: DeepSeek-V4.1 Engram shards carry
            // duplicate `q_weight`/`k_weight` and FP8 `wkv.{weight,scale}` sources beside the trunk's `wkv.trellis`.
            // Any other tensor keeps the shard, so a file the index never described is never deleted.
            const wm_opt: ?std.json.ObjectMap = if (index_opt) |idx| switch (idx.get("weight_map") orelse .null) {
                .object => |o| o,
                else => null,
            } else null;
            var holds_packed = false;
            var used_by_other = false;
            for (sh.tensors) |t| {
                if (std.mem.startsWith(u8, t.key, "__pad__.")) continue;
                if (isPackedByNames(packed_weights, t.key)) {
                    holds_packed = true;
                } else if (!servedElsewhere(a, wm_opt, t.key, sh.name)) {
                    used_by_other = true;
                }
            }
            if (!holds_packed) continue;
            if (!used_by_other) if (wm_opt) |wm| {
                for (wm.keys(), wm.values()) |k, v| {
                    if (v == .string and sameShard(v.string, sh.name) and
                        !std.mem.startsWith(u8, k, "__pad__.") and !isPackedByNames(packed_weights, k))
                    {
                        used_by_other = true;
                        break;
                    }
                }
            };
            if (!used_by_other) {
                const sp = try repack.pathZ(a, dir, sh.name);
                if (!repack.inUse(sp, count_self)) {
                    try candidates.ensureUnusedCapacity(a, 1);
                    candidates.appendAssumeCapacity(sh.name);
                }
            }
        }
    }

    if (index_opt) |idx| {
        const rw = try rewriteIndexWithoutPacked(a, idx, packed_weights, candidates.items);
        if (rw.changed) try repack.replaceFile(a, dir, "model.safetensors.index.json", rw.bytes);
    }

    var dropped_names: std.ArrayList([]const u8) = .empty;
    for (candidates.items) |sname| {
        const sp = try repack.pathZ(a, dir, sname);
        if (!repack.inUse(sp, count_self) and std.c.unlink(sp.ptr) == 0) {
            try dropped_names.append(a, sname);
        }
    }
    if (dropped_names.items.len > 0) try repack.syncDir(a, dir);

    if (cfg_raw_opt) |cfg_raw| if (pack_rev) |rev_id| if (rev_unstamped.len > 0) {
        var kept: std.ArrayList([]const u8) = .empty;
        var pruned = false;
        for (rev_unstamped) |u_name| {
            if (std.mem.eql(u8, u_name, engram_header.file_name)) {
                try kept.append(a, u_name);
                continue;
            }
            const up = try repack.pathZ(a, dir, u_name);
            var st: std.c.Stat = undefined;
            if (repack.lstat(up.ptr, &st) != 0) {
                pruned = true;
            } else {
                try kept.append(a, u_name);
            }
        }
        if (pruned) {
            const updated_cfg = try stamp.stampedConfig(a, cfg_raw, rev_id, kept.items);
            try repack.replaceFile(a, dir, "config.json", updated_cfg);
        }
    };

    try hf_pull.resealAfterEngramRepack(gpa, io, dir, engram_header.file_name, dropped_names.items);
    return dropped_names.items.len;
}

fn setReadahead(fd: std.c.fd_t, on: bool) void {
    _ = std.c.fcntl(fd, std.c.F.RDAHEAD, @as(c_int, if (on) 1 else 0));
}

fn setNoCache(fd: std.c.fd_t) void {
    if (builtin.os.tag == .macos) _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
}

pub fn packEngram(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    opts: Options,
    report: *stamp.Report,
) !Summary {
    report.* = .{};
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const default_dest = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, engram_header.file_name });
    const dest_path = opts.out_path orelse default_dest;
    const out_dir = std.fs.path.dirname(dest_path) orelse ".";
    const in_pack_dest = std.mem.eql(u8, std.fs.path.basename(dest_path), engram_header.file_name) and blk: {
        if (std.mem.eql(u8, dest_path, default_dest)) break :blk true;
        const pack_id = FolderId.of(io, dir) catch break :blk false;
        const out_id = FolderId.of(io, out_dir) catch break :blk false;
        break :blk pack_id.eql(&out_id);
    };

    // Check optional config.json (`pack_revision`) and optional `model.safetensors.index.json`.
    var cfg_raw_opt: ?[]u8 = null;
    var pack_rev: ?[]const u8 = null;
    var rev_unstamped: []const []const u8 = &.{};
    if (repack.readSmall(io, a, dir, "config.json")) |cfg_raw| {
        cfg_raw_opt = cfg_raw;
        const cfg = std.json.parseFromSliceLeaky(std.json.Value, a, cfg_raw, .{}) catch return error.InvalidConfig;
        if (cfg != .object) return error.InvalidConfig;
        if (cfg.object.get("pack_revision")) |pr| {
            if (pr != .object) return error.InvalidConfig;
            if (pr.object.get("id")) |idv| {
                if (idv != .string or idv.string.len == 0) return error.InvalidConfig;
                pack_rev = idv.string;
            }
            if (pr.object.get("unstamped")) |unv| {
                if (unv != .array) return error.InvalidConfig;
                const list = try a.alloc([]const u8, unv.array.items.len);
                for (unv.array.items, list) |item, *slot| {
                    if (item != .string) return error.InvalidConfig;
                    slot.* = item.string;
                }
                rev_unstamped = list;
            }
        }
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }

    var index_opt: ?std.json.ObjectMap = null;
    if (repack.readSmall(io, a, dir, "model.safetensors.index.json")) |idx_raw| {
        const idx = std.json.parseFromSliceLeaky(std.json.Value, a, idx_raw, .{}) catch return error.InvalidSafetensorsIndex;
        if (idx != .object) return error.InvalidSafetensorsIndex;
        index_opt = idx.object;
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }

    const disc = try discoverSourceTables(a, io, dir, index_opt, report);
    if (disc.tables.len == 0) {
        if (in_pack_dest) {
            var d = std.Io.Dir.openDirAbsolute(io, dir, .{}) catch return error.RepackNotAPack;
            defer d.close(io);
            if (engram_header.validateFile(io, a, d, engram_header.file_name)) |ntables| {
                const dropped = if (!opts.keep_shards)
                    try finalizeInPackCleanup(a, gpa, io, dir, cfg_raw_opt, pack_rev, rev_unstamped, opts.count_self)
                else
                    0;
                return .{ .outcome = .already_compressed, .tables = ntables, .dropped_shards = dropped };
            } else |_| {}
        }
        if (cfg_raw_opt == null and index_opt == null and disc.shards.len == 0) return error.RepackNotAPack;
        return error.EngramTableMissing;
    }

    if (in_pack_dest and opts.keep_shards) {
        var d = std.Io.Dir.openDirAbsolute(io, dir, .{}) catch return error.RepackNotAPack;
        defer d.close(io);
        if (engram_header.validateFile(io, a, d, engram_header.file_name)) |ntables| {
            if (ntables == disc.tables.len) return .{ .outcome = .already_compressed, .tables = ntables };
        } else |_| {}
    }

    var total_raw: u64 = 0;
    for (disc.tables) |t| total_raw +|= t.w.nbytes +| (if (t.s) |s| s.nbytes else 0);

    const free = opts.free_bytes orelse (disk_placement.volumeSpaceNear(out_dir) orelse return error.RepackNoSpace).free;
    // Conservative pre-write space bound: raw bytes + 2% index slack + 1 GiB spare.
    const needed = total_raw +| (total_raw / 50) +| spare_bytes;
    if (free < needed) return error.RepackNoSpace;

    const lock = try repack.Lock.acquire(gpa, io, dir);
    defer lock.release(gpa);

    for (disc.shards) |sh| {
        const sp = try repack.pathZ(a, dir, sh.name);
        if (repack.inUse(sp, opts.count_self)) return error.RepackPackInUse;
    }
    const final_z = try std.fmt.allocPrintSentinel(a, "{s}", .{dest_path}, 0);
    if (repack.inUse(final_z, opts.count_self)) return error.RepackPackInUse;
    const tmp_z = try std.fmt.allocPrintSentinel(a, "{s}{s}", .{ dest_path, repack.tmp_suffix }, 0);
    repack.unlinkQuiet(tmp_z);
    errdefer repack.unlinkQuiet(tmp_z);

    const cpus = std.Thread.getCpuCount() catch 4;
    const n_workers = @max(@as(usize, 1), @min(opts.workers, @min(cpus, 16)));

    const data_start: u64 = std.mem.alignForward(u64, 4096 + disc.tables.len * 2048, repack.page);
    var plans = try a.alloc(BuiltTablePlan, disc.tables.len);
    var cursor: u64 = 0;

    {
        const dst_fd = try repack.openFd(tmp_z, true);
        defer _ = std.c.close(dst_fd);
        _ = std.c.fchmod(dst_fd, 0o644);
        setNoCache(dst_fd);

        for (disc.tables, 0..) |t, ti| {
            const t_start = std.Io.Timestamp.now(io, .awake);
            const w_path = try repack.pathZ(a, dir, t.w.shard);
            const w_fd = try repack.openFd(w_path, false);
            defer _ = std.c.close(w_fd);
            setReadahead(w_fd, true);

            var s_fd: std.c.fd_t = -1;
            if (t.s) |sloc| {
                if (std.mem.eql(u8, sloc.shard, t.w.shard)) {
                    s_fd = w_fd;
                } else {
                    const s_path = try repack.pathZ(a, dir, sloc.shard);
                    s_fd = try repack.openFd(s_path, false);
                    setReadahead(s_fd, true);
                }
            }
            defer if (s_fd >= 0 and s_fd != w_fd) {
                _ = std.c.close(s_fd);
            };

            const num_batches: usize = @intCast(((t.rows - 1) / batch_rows) + 1);
            const w_digests = try a.alloc([Sha.digest_length]u8, num_batches);
            const s_digests = try a.alloc([Sha.digest_length]u8, if (t.sdim > 0) num_batches else 0);

            // Pass 1: Parallel histogram + per-batch source SHA-256 digests.
            var hctx: HistogramCtx = .{
                .w_fd = w_fd,
                .s_fd = s_fd,
                .table = t,
                .num_batches = num_batches,
                .w_digests = w_digests,
                .s_digests = s_digests,
            };
            const w_outs = try a.alloc(HistogramCtx.WorkerOut, n_workers);
            @memset(w_outs, .{});
            var threads: [16]?std.Thread = @splat(null);
            const spawn_n = @min(n_workers, num_batches);
            for (1..spawn_n) |wi| {
                threads[wi] = std.Thread.spawn(.{}, HistogramCtx.run, .{ &hctx, &w_outs[wi] }) catch null;
            }
            hctx.run(&w_outs[0]);
            for (1..spawn_n) |wi| {
                if (threads[wi]) |th| th.join() else hctx.run(&w_outs[wi]);
            }
            if (hctx.failed.load(.acquire)) return hctx.err;

            var freq0: [256]u64 = @splat(0);
            var freq1: [256]u64 = @splat(0);
            var uniform_rows: u64 = 0;
            for (w_outs[0..spawn_n]) |wo| {
                uniform_rows +|= wo.uniform_rows;
                for (0..256) |bi| {
                    freq0[bi] +|= wo.freq0[bi];
                    freq1[bi] +|= wo.freq1[bi];
                }
            }

            var encoder = try codec.RowEncoder.fromHistograms(&freq0, &freq1, t.rows, t.head_dim, t.sdim, t.w_row, uniform_rows);
            encoder.meta.min_row_bytes = floorMinRowBytes(&encoder.meta);
            encoder.meta.len_elem_bytes = if (encoder.meta.rawRowBytes() - encoder.meta.min_row_bytes <= 255) 1 else 2;
            var meta = encoder.meta;

            const nblocks_total = codec.Meta.blockCount(t.rows);
            const meta_rel = cursor;
            const blocks_rel = meta_rel + codec.meta_bytes;
            const blocks_bytes = (nblocks_total + 1) * 8;
            const lens_rel = blocks_rel + blocks_bytes;
            const lens_bytes = t.rows * meta.len_elem_bytes;
            const data_rel = lens_rel + lens_bytes;

            // Pass 2: Streaming batch-parallel row encoding directly to `dst_fd`.
            const raw_row: usize = meta.rawRowBytes();
            const batch_w = try gpa.alloc(u8, batch_rows * t.w_row);
            defer gpa.free(batch_w);
            var empty_bs: [0]u8 = .{};
            const batch_s: []u8 = if (t.sdim > 0) try gpa.alloc(u8, batch_rows * t.sdim) else empty_bs[0..];
            defer if (t.sdim > 0) gpa.free(batch_s);
            const batch_comp = try gpa.alloc(u8, batch_rows * raw_row);
            defer gpa.free(batch_comp);
            const batch_row_lens = try gpa.alloc(u16, batch_rows);
            defer gpa.free(batch_row_lens);
            const batch_lens_wire = try gpa.alloc(u8, batch_rows * meta.len_elem_bytes);
            defer gpa.free(batch_lens_wire);
            const batch_blocks_wire = try gpa.alloc(u8, (batch_blocks + 1) * 8);
            defer gpa.free(batch_blocks_wire);
            const compact_buf = try gpa.alloc(u8, batch_rows * raw_row);
            defer gpa.free(compact_buf);

            var payload_cursor: u64 = 0;
            for (0..num_batches) |bi| {
                const r0: u64 = @as(u64, bi) * batch_rows;
                const nrows: usize = @intCast(@min(@as(u64, batch_rows), t.rows - r0));
                try expert_io.readExact(w_fd, batch_w[0 .. nrows * t.w_row], t.w.offset + r0 * t.w_row);
                if (t.sdim > 0) {
                    try expert_io.readExact(s_fd, batch_s[0 .. nrows * t.sdim], t.s.?.offset + r0 * t.sdim);
                }

                const EncTask = struct {
                    enc: *const codec.RowEncoder,
                    bw: []const u8,
                    bs: []const u8,
                    wl: usize,
                    sl: usize,
                    raw_stride: usize,
                    nrows: usize,
                    comp_slots: []u8,
                    out_lens: []u16,
                    next_row: std.atomic.Value(usize) = .init(0),

                    fn worker(ctx: *@This()) void {
                        while (true) {
                            const base = ctx.next_row.fetchAdd(codec.block_rows, .monotonic);
                            if (base >= ctx.nrows) return;
                            const hi = @min(ctx.nrows, base + codec.block_rows);
                            for (base..hi) |ri| {
                                const w_sl = ctx.bw[ri * ctx.wl ..][0..ctx.wl];
                                const s_sl = if (ctx.sl > 0) ctx.bs[ri * ctx.sl ..][0..ctx.sl] else &[_]u8{};
                                const dst_sl = ctx.comp_slots[ri * ctx.raw_stride ..][0..ctx.raw_stride];
                                const encoded = ctx.enc.encodeRow(w_sl, s_sl, dst_sl);
                                ctx.out_lens[ri] = @intCast(encoded.len);
                            }
                        }
                    }
                };

                var etask: EncTask = .{
                    .enc = &encoder,
                    .bw = batch_w,
                    .bs = batch_s,
                    .wl = t.w_row,
                    .sl = t.sdim,
                    .raw_stride = raw_row,
                    .nrows = nrows,
                    .comp_slots = batch_comp,
                    .out_lens = batch_row_lens,
                };
                const e_workers = @min(n_workers, (nrows + codec.block_rows - 1) / codec.block_rows);
                var ethreads: [16]?std.Thread = @splat(null);
                for (1..e_workers) |wi| {
                    ethreads[wi] = std.Thread.spawn(.{}, EncTask.worker, .{&etask}) catch null;
                }
                etask.worker();
                for (1..e_workers) |wi| {
                    if (ethreads[wi]) |th| th.join();
                }

                const nblocks_in_batch = (nrows + codec.block_rows - 1) / codec.block_rows;
                var compact_len: usize = 0;
                for (0..nrows) |ri| {
                    if ((ri % codec.block_rows) == 0) {
                        const blk_idx = ri / codec.block_rows;
                        std.mem.writeInt(u64, batch_blocks_wire[blk_idx * 8 ..][0..8], payload_cursor + compact_len, .little);
                    }
                    const rlen = batch_row_lens[ri];
                    const delta: u16 = rlen - meta.min_row_bytes;
                    if (meta.len_elem_bytes == 1) {
                        batch_lens_wire[ri] = @intCast(delta);
                    } else {
                        std.mem.writeInt(u16, batch_lens_wire[ri * 2 ..][0..2], delta, .little);
                    }
                    @memcpy(compact_buf[compact_len..][0..rlen], batch_comp[ri * raw_row ..][0..rlen]);
                    compact_len += rlen;
                }

                const b0: u64 = r0 / codec.block_rows;
                try repack.writeExact(dst_fd, batch_blocks_wire[0 .. nblocks_in_batch * 8], data_start + blocks_rel + b0 * 8);
                try repack.writeExact(dst_fd, batch_lens_wire[0 .. nrows * meta.len_elem_bytes], data_start + lens_rel + r0 * meta.len_elem_bytes);
                if (compact_len > 0) {
                    try repack.writeExact(dst_fd, compact_buf[0..compact_len], data_start + data_rel + payload_cursor);
                }
                payload_cursor += compact_len;
            }

            // Sentinel final block offset (`blocks[nblocks_total] = payload_cursor`).
            var sentinel_buf: [8]u8 = undefined;
            std.mem.writeInt(u64, &sentinel_buf, payload_cursor, .little);
            try repack.writeExact(dst_fd, &sentinel_buf, data_start + blocks_rel + nblocks_total * 8);

            meta.payload_bytes = payload_cursor;
            var meta_wire: [codec.meta_bytes]u8 = undefined;
            meta.encode(&meta_wire);
            try repack.writeExact(dst_fd, &meta_wire, data_start + meta_rel);

            const end_rel = data_rel + payload_cursor;
            const aligned_end = if (ti + 1 < disc.tables.len) std.mem.alignForward(u64, end_rel, 8) else end_rel;
            const pad_bytes = aligned_end - end_rel;
            if (pad_bytes > 0) {
                var zeros: [8]u8 = @splat(0);
                try repack.writeExact(dst_fd, zeros[0..@intCast(pad_bytes)], data_start + end_rel);
            }

            plans[ti] = .{
                .weight_name = t.weight_name,
                .meta = meta,
                .meta_rel = meta_rel,
                .blocks_rel = blocks_rel,
                .blocks_bytes = blocks_bytes,
                .lens_rel = lens_rel,
                .lens_bytes = lens_bytes,
                .data_rel = data_rel,
                .data_bytes = payload_cursor,
                .pad_rel = end_rel,
                .pad_bytes = pad_bytes,
                .w_digests = w_digests,
                .s_digests = s_digests,
                .num_batches = num_batches,
            };
            cursor = aligned_end;

            const secs = @as(f64, @floatFromInt(t_start.untilNow(io, .awake).nanoseconds)) / std.time.ns_per_s;
            const table_disk = codec.meta_bytes + blocks_bytes + lens_bytes + payload_cursor;
            log.info("[repack] engram {s}: {d:.2} GB -> {d:.2} GB ({d:.1}% saved) in {d:.1} s\n", .{
                t.weight_name,
                @as(f64, @floatFromInt(meta.raw_bytes)) / 1e9,
                @as(f64, @floatFromInt(table_disk)) / 1e9,
                (1.0 - @as(f64, @floatFromInt(table_disk)) / @as(f64, @floatFromInt(@max(meta.raw_bytes, 1)))) * 100.0,
                secs,
            });
        }

        const head = try buildHeaderBytes(a, plans, pack_rev, data_start);
        try repack.writeExact(dst_fd, head, 0);

        if (opts.corrupt_tmp and cursor > 0) {
            var flip: [1]u8 = undefined;
            const target_off = data_start + plans[0].data_rel + plans[0].data_bytes / 2;
            try expert_io.readExact(dst_fd, &flip, target_off);
            flip[0] ^= 0xff;
            try repack.writeExact(dst_fd, &flip, target_off);
        }
        try repack.fullSync(dst_fd);
    }

    // Pass 3: Re-open `.repack-tmp` uncached, validate header, and decompress every row against source SHA-256 digests.
    const expected_file_size = data_start + cursor;
    {
        const chk_fd = try repack.openFd(tmp_z, false);
        defer _ = std.c.close(chk_fd);
        setNoCache(chk_fd);
        setReadahead(chk_fd, false);
        if (try repack.fileSize(chk_fd) != expected_file_size) {
            report.say("engram_table.bin size mismatch after write; source shards untouched", .{});
            return error.RepackVerifyFailed;
        }

        for (plans) |p| {
            const entry = engram_header.locateTableFd(a, chk_fd, expected_file_size, p.weight_name) catch {
                report.say("engram_table.bin ({s}) failed header readback; source shards untouched", .{p.weight_name});
                return error.RepackVerifyFailed;
            };
            if (entry.meta.rows != p.meta.rows or entry.data_len != p.data_bytes) {
                report.say("engram_table.bin ({s}) geometry mismatch on readback; source shards untouched", .{p.weight_name});
                return error.RepackVerifyFailed;
            }
            const decoder = codec.RowDecoder.init(entry.meta) catch return error.RepackVerifyFailed;
            var vctx: VerifyCtx = .{
                .fd = chk_fd,
                .entry = entry,
                .decoder = &decoder,
                .num_batches = p.num_batches,
                .w_digests = p.w_digests,
                .s_digests = p.s_digests,
            };
            const v_workers = @min(n_workers, p.num_batches);
            var vthreads: [16]?std.Thread = @splat(null);
            for (1..v_workers) |wi| {
                vthreads[wi] = std.Thread.spawn(.{}, VerifyCtx.run, .{&vctx}) catch null;
            }
            vctx.run();
            for (1..v_workers) |wi| {
                if (vthreads[wi]) |th| th.join() else vctx.run();
            }
            if (vctx.failed.load(.acquire)) {
                report.say("engram_table.bin ({s}) failed SHA-256 verification; source shards untouched", .{p.weight_name});
                return vctx.err;
            }
        }
    }

    if (repack.inUse(final_z, opts.count_self)) return error.RepackPackInUse;
    if (std.c.rename(tmp_z.ptr, final_z.ptr) != 0) return error.RepackIoFailed;
    try repack.syncDir(a, out_dir);

    const dropped_shards: usize = if (in_pack_dest and !opts.keep_shards)
        try finalizeInPackCleanup(a, gpa, io, dir, cfg_raw_opt, pack_rev, rev_unstamped, opts.count_self)
    else
        0;

    return .{
        .outcome = .built,
        .tables = disc.tables.len,
        .raw_bytes = total_raw,
        .out_bytes = expected_file_size,
        .dropped_shards = dropped_shards,
    };
}
