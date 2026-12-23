const kd = @import("../kv_disk_client.zig");
const kd_fs = kd.fs_test;
const disk_placement = @import("../disk_placement_client.zig");
const kd_fixtures = @import("../kv_disk_cache_fixtures_test.zig");
const write_stats = @import("../disk_write_stats.zig");
const log = @import("../log.zig");
const std = @import("std");
const test_note = @import("../test_note.zig");
const mlx = @import("../tensor.zig");
const kv_quant = @import("../kv_quant.zig");
const trunk_mod = @import("../trunk.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const model = @import("../model.zig");
const expectError = @import("../test_expect.zig").expectError;
const KVCache = trunk_mod.KVCache;
const testing = std.testing;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const DiskTier = kd.DiskTier;
const ChunkDonor = DiskTier.ChunkDonor;
const MetaPair = DiskTier.MetaPair;
const NamedTensor = DiskTier.NamedTensor;
const QsaHistoryResult = DiskTier.QsaHistoryResult;
const IndexEntry = kd.IndexEntry;
const PersistOutcome = kd.PersistOutcome;
const buildHybridEntries = kd_fixtures.buildHybridEntries;
const cacheValueAt = kd_fixtures.cacheValueAt;
const chunkShareTokens = kd_fixtures.chunkShareTokens;
const fillCache = kd_fixtures.fillCache;
const freeHybridEntries = kd_fixtures.freeHybridEntries;
const makeArange = kd_fixtures.makeArange;
const ssmArrVal = kd_fixtures.ssmArrVal;
const tmpRoot = kd_fixtures.tmpRoot;

/// A test tensor of `shape` filled with `v` (f32). Owned by the caller.
fn filledArray(shape: []const c_int, v: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    const scalar = try mlx.newFloat(v);
    defer _ = mlx.mlx_array_free(scalar);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_full(&out, shape.ptr, shape.len, scalar, .float32, s));
    return out;
}

fn stAuxPooledBytes(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !struct { aux: u64, pooled: u64 } {
    const raw = kd_fs.testRead(io, path, 4 * 1024 * 1024) orelse return error.TestUnexpectedResult;
    defer allocator.free(raw);
    if (raw.len < 8) return error.TestUnexpectedResult;
    const hdr_len = std.mem.readInt(u64, raw[0..8], .little);
    if (8 + hdr_len > raw.len) return error.TestUnexpectedResult;
    const hdr = raw[8 .. 8 + hdr_len];
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, hdr, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.TestUnexpectedResult;
    var aux: u64 = 0;
    var pooled: u64 = 0;
    var it = parsed.value.object.iterator();
    while (it.next()) |e| {
        if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
        if (e.value_ptr.* != .object) continue;
        const o = e.value_ptr.*.object;
        const dtype = if (o.get("dtype")) |d| d.string else continue;
        const shape_v = o.get("shape") orelse continue;
        if (shape_v != .array) continue;
        var el: u64 = 1;
        for (shape_v.array.items) |x| {
            if (x != .integer) continue;
            el *= @intCast(x.integer);
        }
        const b: u64 = el * switch (dtype[0]) {
            'F' => if (dtype.len > 1 and dtype[1] == '3') @as(u64, 4) else 2,
            'B' => 2,
            'U', 'I' => if (dtype.len > 1 and dtype[1] == '8') @as(u64, 1) else 4,
            else => 1,
        };
        if (std.mem.indexOf(u8, e.key_ptr.*, ".aux") != null) aux += b;
        if (std.mem.indexOf(u8, e.key_ptr.*, ".pooled") != null) pooled += b;
    }
    return .{ .aux = aux, .pooled = pooled };
}

fn testFingerprintPayloadChange(indexed: bool, mtime_only: bool) !void {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
    const files: []const []const u8 = if (indexed) &.{ "trunk.safetensors", "experts.safetensors", "ngram_table.bin" } else &.{ "model.safetensors", "ngram_table.bin" };
    if (indexed) try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"a\":\"trunk.safetensors\",\"b\":\"experts.safetensors\",\"c\":\"trunk.safetensors\"}}" });
    for (files) |name| try tmp.dir.writeFile(io, .{ .sub_path = name, .data = "old" });
    for (files) |name| {
        const before = try disk_placement.modelFingerprint(testing.allocator, io, base);
        defer testing.allocator.free(before);
        const unchanged = try disk_placement.modelFingerprint(testing.allocator, io, base);
        defer testing.allocator.free(unchanged);
        try testing.expectEqualStrings(before, unchanged);
        const f = try tmp.dir.openFile(io, name, .{ .mode = .read_write });
        defer f.close(io);
        const st = try f.stat(io);
        if (mtime_only) {
            try f.setTimestamps(io, .{ .modify_timestamp = .{ .new = .{ .nanoseconds = st.mtime.nanoseconds + 2_000_000_000 } } });
        } else {
            try tmp.dir.writeFile(io, .{ .sub_path = name, .data = "replacement" });
            try f.setTimestamps(io, .{ .modify_timestamp = .{ .new = st.mtime } });
        }
        const changed = try disk_placement.modelFingerprint(testing.allocator, io, base);
        defer testing.allocator.free(changed);
        try testing.expect(!std.mem.eql(u8, before, changed));
    }
}

pub fn qsaHistoryRowsOf(cp: *const trunk_mod.SSMCheckpoint) c_int {
    var r: c_int = 0;
    for (cp.layers) |*l| {
        if (l.qsa_rows > r) r = l.qsa_rows;
        if (!qwen4_qsa_state.snapshotHasQsaHistory(l)) continue;
        if (l.aux_state.ctx != null) {
            const sh = mlx.getShape(l.aux_state);
            if (sh.len >= 2 and sh[1] > r) r = sh[1];
        }
    }
    return r;
}

pub fn newestQsaCheckpoint(cps: []const trunk_mod.SSMCheckpoint) ?*const trunk_mod.SSMCheckpoint {
    var i = cps.len;
    while (i > 0) {
        i -= 1;
        if (qwen4_qsa_state.checkpointHasQsaPooled(&cps[i])) return &cps[i];
    }
    for (cps) |*cp| {
        if (qwen4_qsa_state.checkpointHasQsaHistory(cp)) return null;
    }
    i = cps.len;
    while (i > 0) {
        i -= 1;
        if (qwen4_qsa_state.checkpointHasLoopExtraKv(&cps[i])) return &cps[i];
    }
    return null;
}

pub fn writeQsaHistoryFile(
    self: *DiskTier,
    dir_rel: []const u8,
    cp: *const trunk_mod.SSMCheckpoint,
    s: mlx.mlx_stream,
) !u64 {
    const w = try writeQsaHistory(self, dir_rel, cp, s, .{});
    self.allocator.free(w.segs);
    return w.bytes;
}

/// The pooled banks grow, a block per `ratio` rows; extra-pass loop QSA K/V grows one row per token;
/// the raw leftovers do not grow.
fn qsaGrowth(key: []const u8, ratio: u32) ?DiskTier.Growth {
    if (std.mem.endsWith(u8, key, ".pooled")) return .{ .axis = 1, .div = ratio };
    if (std.mem.endsWith(u8, key, ".xk") or std.mem.endsWith(u8, key, ".xv") or
        std.mem.endsWith(u8, key, ".xks") or std.mem.endsWith(u8, key, ".xkb") or
        std.mem.endsWith(u8, key, ".xvs") or std.mem.endsWith(u8, key, ".xvb"))
    {
        return .{ .axis = 1, .div = 1 };
    }
    return null;
}

const QsaWrite = struct { bytes: u64 = 0, segs: []kd.SideSeg = &.{}, inherited: u32 = 0, written: u64 = 0 };

/// `qsa.safetensors` and its whole segments (`DiskTier.writeSegments`): a segment the entry or its donor holds
/// byte for byte is kept or linked.
fn writeQsaHistory(self: *DiskTier, dir_rel: []const u8, cp: *const trunk_mod.SSMCheckpoint, s: mlx.mlx_stream, prev: DiskTier.SegPrev) !QsaWrite {
    const owned_wide = mlx.engine.widePhase();
    defer owned_wide.end();
    var list = std.ArrayList(NamedTensor).empty;
    defer self.freeNamed(&list);
    var meta = std.ArrayList(MetaPair).empty;
    defer meta.deinit(self.allocator);
    var ratio_buf: [16]u8 = undefined;
    var rows_buf: [16]u8 = undefined;
    var hist_ratio: ?u32 = null;
    var loop_ratio: ?u32 = null;
    const rows = DiskTier.qsaHistoryRowsOf(cp);
    if (rows > 0) {
        const rs = try std.fmt.bufPrint(&rows_buf, "{d}\x00", .{rows});
        try meta.append(self.allocator, .{ .key = "qsa_rows", .value = rs[0 .. rs.len - 1] });
    }
    for (cp.layers, 0..) |l, li| {
        const has_hist = qwen4_qsa_state.snapshotHasQsaHistory(&l);
        const has_loop_kv = qwen4_qsa_state.snapshotHasLoopExtraKv(&l);
        if (!has_hist and !has_loop_kv) continue;
        if (has_hist) {
            const names = .{ "aux", "pooled" };
            const arrs = .{ l.aux_state, l.qsa_pooled };
            inline for (names, arrs) |name, arr| {
                if (arr.ctx != null) {
                    const key = try std.fmt.allocPrint(self.allocator, "l{d}." ++ name, .{li});
                    errdefer self.allocator.free(key);
                    var owned = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(owned);
                    try mlx.check(mlx.mlx_array_set(&owned, arr));
                    try list.append(self.allocator, .{ .key = key, .arr = owned });
                }
            }
        }
        if (has_loop_kv and !disk_placement.shared().test_ssm_write_qsa_aux) {
            var xkv = try qwen4_qsa_state.splitExtraKvForDisk(self.allocator, l.conv_state, l.ssm_state, s);
            errdefer xkv.deinit();
            const xnames = .{ "xk", "xv", "xks", "xkb", "xvs", "xvb" };
            const xptrs = .{ &xkv.k, &xkv.v, &xkv.ks, &xkv.kb, &xkv.vs, &xkv.vb };
            inline for (xnames, xptrs) |name, arr_ptr| {
                if (arr_ptr.ctx != null) {
                    const key = try std.fmt.allocPrint(self.allocator, "l{d}." ++ name, .{li});
                    errdefer self.allocator.free(key);
                    try list.append(self.allocator, .{ .key = key, .arr = arr_ptr.* });
                    arr_ptr.* = .{ .ctx = null };
                }
            }
        }
        if (has_hist and hist_ratio == null and l.qsa_ratio > 0) {
            hist_ratio = @intCast(l.qsa_ratio);
        } else if (has_loop_kv and loop_ratio == null and l.qsa_ratio > 0) {
            loop_ratio = @intCast(l.qsa_ratio);
        }
    }
    if (list.items.len == 0) return .{};
    const ratio: u32 = hist_ratio orelse loop_ratio orelse 1;
    {
        const rs = try std.fmt.bufPrint(&ratio_buf, "{d}\x00", .{ratio});
        try meta.append(self.allocator, .{ .key = "qsa_ratio", .value = rs[0 .. rs.len - 1] });
    }
    // A pooled row covers `ratio` tokens from position 0; extra-pass K/V covers 1 token per row.
    for (list.items) |*t| if (qsaGrowth(t.key, ratio)) |g| {
        t.rows = .{ .axis = @intCast(g.axis), .per_row = g.div };
    };
    const seg = try self.writeSegments(dir_rel, 'q', &list, @intCast(DiskTier.qsaHistoryRowsOf(cp)), @import("../kv_disk_types.zig").wrapGrowth(qsaGrowth), ratio, prev, .qsa, s);
    errdefer {
        if (seg.segs.len > prev.own.len) self.deleteSegFiles(dir_rel, 'q', prev.own.len, seg.segs.len);
        self.allocator.free(seg.segs);
    }
    const path = try std.fmt.allocPrint(self.allocator, "{s}/qsa.safetensors", .{dir_rel});
    const bytes = try self.saveNamed(path, list.items, meta.items, .qsa, s);
    return .{ .bytes = bytes, .segs = seg.segs, .inherited = seg.inherited, .written = seg.written + bytes };
}

fn sliceAxis1(src: mlx.mlx_array, end_row: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(src);
    var st: [8]c_int = @splat(0);
    var sp: [8]c_int = @splat(0);
    var sd: [8]c_int = @splat(1);
    for (sh, 0..) |d, i| sp[i] = d;
    sp[1] = end_row;
    var view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_slice(&view, src, &st, sh.len, &sp, sh.len, &sd, sh.len, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, view, false, s));
    return out;
}

/// One integer `qsa.safetensors` header field, refused when it parses below `min`: a non-positive
/// ratio divides by zero in `joinSegments`/`qsaGrowth`, and a negative row count wraps in `@intCast`.
fn qsaMetaInt(meta: ?[]const u8, min: c_int) !?c_int {
    const s = meta orelse return null;
    const v = std.fmt.parseInt(c_int, s, 10) catch return error.DiskCacheCorruptSsm;
    if (v < min) return error.DiskCacheCorruptSsm;
    return v;
}

pub fn loadQsaHistoryFile(self: *DiskTier, id: u64, n_layers: usize) !trunk_mod.SSMCheckpoint {
    const rd = self.reading();
    defer rd.end();
    const cpu = rd.s;
    defer mlx.engine.trim();
    const path = try std.fmt.allocPrint(self.allocator, "{s}/e{d}/qsa.safetensors", .{ self.root, id });
    defer self.allocator.free(path);
    if (self.fs.size(path) == null) return error.DiskCacheNoCheckpoint;
    var loaded = try self.fs.loadTensors(path, cpu);
    defer loaded.deinit();
    var entry_max_rows: u32 = 0;
    for (self.entries.items) |*e| {
        if (e.id != id) continue;
        entry_max_rows = e.qsa_history_rows;
        if (e.qsa_segs.len == 0) break;
        const ratio: u32 = @intCast((try qsaMetaInt(loaded.getMeta("qsa_ratio"), 1)) orelse 4);
        const joined = self.joinSegments(&loaded, id, 'q', e.qsa_segs.len, @import("../kv_disk_types.zig").wrapGrowth(qsaGrowth), ratio, cpu) orelse return error.DiskCacheQsaHistoryGap;
        loaded.deinit();
        loaded = joined;
        break;
    }

    const layers = try self.allocator.alloc(trunk_mod.SSMCacheEntrySnapshot, n_layers);
    for (layers) |*l| l.* = .{
        .conv_state = mlx.mlx_array_new(),
        .ssm_state = mlx.mlx_array_new(),
        .initialized = false,
    };
    var cp: trunk_mod.SSMCheckpoint = .{ .pos = 0, .layers = layers };
    errdefer cp.deinit(self.allocator);
    const ExtraKvLoaded = struct {
        xk: mlx.mlx_array = mlx.mlx_array_new(),
        xv: mlx.mlx_array = mlx.mlx_array_new(),
        xks: mlx.mlx_array = mlx.mlx_array_new(),
        xkb: mlx.mlx_array = mlx.mlx_array_new(),
        xvs: mlx.mlx_array = mlx.mlx_array_new(),
        xvb: mlx.mlx_array = mlx.mlx_array_new(),
    };
    const extra_kv = try self.allocator.alloc(ExtraKvLoaded, n_layers);
    defer {
        for (extra_kv) |ek| {
            inline for (.{ ek.xk, ek.xv, ek.xks, ek.xkb, ek.xvs, ek.xvb }) |arr| {
                if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
            }
        }
        self.allocator.free(extra_kv);
    }
    @memset(extra_kv, .{});

    var key_buf: [32]u8 = undefined;
    for (layers, extra_kv, 0..) |*l, *ek, li| {
        const akey = try std.fmt.bufPrint(&key_buf, "l{d}.aux", .{li});
        if (loaded.take(akey)) |aux| l.aux_state = aux;
        const pkey = try std.fmt.bufPrint(&key_buf, "l{d}.pooled", .{li});
        if (loaded.take(pkey)) |pooled| l.qsa_pooled = pooled;
        inline for (.{ "xk", "xv", "xks", "xkb", "xvs", "xvb" }, .{ &ek.xk, &ek.xv, &ek.xks, &ek.xkb, &ek.xvs, &ek.xvb }) |suffix, dst_ptr| {
            const xkey = try std.fmt.bufPrint(&key_buf, "l{d}." ++ suffix, .{li});
            if (loaded.take(xkey)) |arr| dst_ptr.* = arr;
        }
    }
    if (try qsaMetaInt(loaded.getMeta("qsa_ratio"), 1)) |ratio| {
        for (layers) |*l| l.qsa_ratio = ratio;
    }
    if (try qsaMetaInt(loaded.getMeta("qsa_rows"), 0)) |rows| {
        for (layers) |*l| l.qsa_rows = rows;
        cp.pos = @intCast(rows);
    } else {
        cp.pos = @intCast(DiskTier.qsaHistoryRowsOf(&cp));
    }
    {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        var count: usize = 0;
        for (layers, extra_kv) |*l, ek| {
            inline for (.{ l.aux_state, l.qsa_pooled, ek.xk, ek.xv, ek.xks, ek.xkb, ek.xvs, ek.xvb }) |arr| {
                if (arr.ctx != null) {
                    _ = mlx.mlx_vector_array_append_value(vec, arr);
                    count += 1;
                }
            }
        }
        if (count > 0) try mlx.check(mlx.mlx_eval(vec));
    }
    if (cp.pos == 0) cp.pos = @intCast(DiskTier.qsaHistoryRowsOf(&cp));
    const file_pos: c_int = std.math.cast(c_int, cp.pos) orelse return error.DiskCacheCorruptSsm;
    const max_rows: c_int = std.math.cast(c_int, entry_max_rows) orelse return error.DiskCacheCorruptSsm;
    if (entry_max_rows > 0 and cp.pos > entry_max_rows) cp.pos = entry_max_rows;
    // A v7 file holds the WHOLE raw history, and a mid-block checkpoint's leftover is
    // interior to it: the ring truncation belongs to the live entry the restore seeds,
    // not to the file it slices that ring out of. When entry metadata clamps a longer file
    // (e.g. donor-inherited or pre-fix), slice/drop `aux_state` against its original ring
    // anchor (`orig_rows - held`) and trim `qsa_pooled` BEFORE lowering `l.qsa_rows`.
    {
        const sliced_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(sliced_vec);
        var sliced_count: usize = 0;
        for (layers, extra_kv) |*l, *ek| {
            const orig_rows: c_int = if (l.qsa_rows > 0) l.qsa_rows else file_pos;
            if (entry_max_rows > 0 and orig_rows > max_rows) {
                if (l.aux_state.ctx != null) {
                    const sh = mlx.getShape(l.aux_state);
                    if (sh.len >= 2 and sh[1] > 0 and sh[1] <= orig_rows) {
                        const orig_ring_start = orig_rows - sh[1];
                        if (max_rows > orig_ring_start) {
                            const keep_aux = max_rows - orig_ring_start;
                            const sliced = try sliceAxis1(l.aux_state, keep_aux, cpu);
                            _ = mlx.mlx_array_free(l.aux_state);
                            l.aux_state = sliced;
                            _ = mlx.mlx_vector_array_append_value(sliced_vec, l.aux_state);
                            sliced_count += 1;
                        } else {
                            _ = mlx.mlx_array_free(l.aux_state);
                            l.aux_state = mlx.mlx_array_new();
                        }
                    } else {
                        _ = mlx.mlx_array_free(l.aux_state);
                        l.aux_state = mlx.mlx_array_new();
                    }
                }
                if (l.qsa_pooled.ctx != null) {
                    const sh = mlx.getShape(l.qsa_pooled);
                    const ratio: c_int = @max(l.qsa_ratio, 1);
                    const max_blocks: c_int = @divTrunc(max_rows, ratio);
                    if (sh.len >= 2 and sh[1] > max_blocks) {
                        if (max_blocks > 0) {
                            const sliced = try sliceAxis1(l.qsa_pooled, max_blocks, cpu);
                            _ = mlx.mlx_array_free(l.qsa_pooled);
                            l.qsa_pooled = sliced;
                            _ = mlx.mlx_vector_array_append_value(sliced_vec, l.qsa_pooled);
                            sliced_count += 1;
                        } else {
                            _ = mlx.mlx_array_free(l.qsa_pooled);
                            l.qsa_pooled = mlx.mlx_array_new();
                        }
                    }
                }
                inline for (.{ &ek.xk, &ek.xv, &ek.xks, &ek.xkb, &ek.xvs, &ek.xvb }) |arr_ptr| {
                    if (arr_ptr.ctx != null) {
                        const sh = mlx.getShape(arr_ptr.*);
                        if (sh.len >= 2 and sh[1] > max_rows) {
                            if (max_rows > 0) {
                                const sliced = try sliceAxis1(arr_ptr.*, max_rows, cpu);
                                _ = mlx.mlx_array_free(arr_ptr.*);
                                arr_ptr.* = sliced;
                                _ = mlx.mlx_vector_array_append_value(sliced_vec, arr_ptr.*);
                                sliced_count += 1;
                            } else {
                                _ = mlx.mlx_array_free(arr_ptr.*);
                                arr_ptr.* = mlx.mlx_array_new();
                            }
                        }
                    }
                }
                l.qsa_rows = max_rows;
            } else if (l.qsa_rows == 0) {
                l.qsa_rows = @intCast(cp.pos);
            }
        }
        if (sliced_count > 0) try mlx.check(mlx.mlx_eval(sliced_vec));
    }
    for (layers, extra_kv) |*l, ek| {
        const any_extra = ek.xk.ctx != null or ek.xv.ctx != null or
            ek.xks.ctx != null or ek.xkb.ctx != null or ek.xvs.ctx != null or ek.xvb.ctx != null;
        if (!any_extra) continue;
        if (ek.xk.ctx == null or ek.xv.ctx == null) return error.DiskCacheCorruptSsm;
        const packed_kv = try qwen4_qsa_state.packExtraKvFromDisk(
            self.allocator,
            ek.xk,
            ek.xv,
            if (ek.xks.ctx != null) ek.xks else null,
            if (ek.xkb.ctx != null) ek.xkb else null,
            if (ek.xvs.ctx != null) ek.xvs else null,
            if (ek.xvb.ctx != null) ek.xvb else null,
            cpu,
        );
        l.conv_state = packed_kv.k;
        l.ssm_state = packed_kv.v;
    }
    if (!qwen4_qsa_state.checkpointHasQsaHistory(&cp) and !qwen4_qsa_state.checkpointHasLoopExtraKv(&cp)) return error.DiskCacheNoCheckpoint;
    return cp;
}

pub fn persistQsaHistory(
    self: *DiskTier,
    dir_rel: []const u8,
    cps_opt: ?[]const trunk_mod.SSMCheckpoint,
    inherited: bool,
    inherited_rows: u32,
    held_bytes: u64,
    held_has_pooled: bool,
    prefix_rows: u32,
    s: mlx.mlx_stream,
    prev: DiskTier.SegPrev,
) !QsaHistoryResult {
    // Apply the identical shared-prefix row clamp to BOTH the owned-file arm and the
    // inherited/borrowed arm: rows past `prefix_rows` cannot stand for a diverged continuation.
    const clamped_rows = @min(inherited_rows, prefix_rows);
    // No new checkpoint leaves the existing QSA file, and its bill, intact within `clamped_rows`.
    const kept: QsaHistoryResult = .{
        .inherited = inherited,
        .rows = clamped_rows,
        .bytes = if (inherited) 0 else held_bytes,
        .has_pooled = held_has_pooled,
        .segs = try self.allocator.dupe(kd.SideSeg, prev.own),
        .segs_inherited = prev.own_inherited,
    };
    const cps = cps_opt orelse return kept;
    const src = DiskTier.newestQsaCheckpoint(cps) orelse return kept;
    const src_has_pooled = qwen4_qsa_state.checkpointHasQsaPooled(src);
    // Block bank-less `qsa.safetensors` writes whenever the model requires a QSA bank or the
    // entry already holds one; non-QSA looped models (`!qsa_history_required and !held_has_pooled`)
    // freely extend and update forked heirs with loop-only extra K/V.
    if (!src_has_pooled and (self.qsa_history_required or held_has_pooled)) return kept;
    const rows: u32 = @intCast(DiskTier.qsaHistoryRowsOf(src));
    if (rows == 0) return kept;
    // An owned/inherited bank already covering the newcomer within `prefix_rows` stays unless we
    // are upgrading a previously pooled-less file with a pooled QSA bank.
    const can_keep_held = !src_has_pooled or held_has_pooled;
    if (can_keep_held and !inherited and held_bytes > 0 and rows <= clamped_rows) return kept;
    if (can_keep_held and inherited and rows <= clamped_rows) return kept;
    self.allocator.free(kept.segs);
    if (inherited) {
        const qpath = try std.fmt.allocPrint(self.allocator, "{s}/qsa.safetensors", .{dir_rel});
        defer self.allocator.free(qpath);
        if (self.writer) |w| w.fence(qpath);
        self.fs.deleteFile(qpath);
    }
    const w = try writeQsaHistory(self, dir_rel, src, s, prev);
    return .{
        .bytes = w.bytes,
        .rows = if (w.bytes > 0) rows else 0,
        .inherited = false,
        .has_pooled = w.bytes > 0 and src_has_pooled,
        .written = w.written,
        .segs = w.segs,
        .segs_inherited = w.inherited,
    };
}

pub fn linkInheritedQsa(self: *DiskTier, d: ChunkDonor, id: u64) bool {
    const donor = &self.entries.items[d.idx];
    if (donor.qsa_history_bytes == 0 or donor.qsa_history_rows == 0) return false;
    const old_abs = std.fmt.allocPrint(self.allocator, "{s}/e{d}/qsa.safetensors", .{ self.root, d.id }) catch return false;
    defer self.allocator.free(old_abs);
    if (!self.chunkLanded(old_abs, donor.qsa_history_bytes)) return false;
    const new_abs = std.fmt.allocPrint(self.allocator, "{s}/e{d}/qsa.safetensors", .{ self.root, id }) catch return false;
    defer self.allocator.free(new_abs);
    self.fs.hardLink(old_abs, new_abs) catch |err| {
        log.warn("  [disk-cache] chunk share: link e{d}/qsa -> e{d} failed: {s} — writing the history instead\n", .{ d.id, id, @errorName(err) });
        return false;
    };
    // The history is the donor's segments and its tail together.
    for (0..donor.qsa_segs.len) |j| {
        if (self.linkSegFile(d.id, id, 'q', @intCast(j))) continue;
        self.fs.deleteFile(new_abs);
        if (j > 0) {
            if (std.fmt.allocPrint(self.allocator, "{s}/e{d}", .{ self.root, id })) |dir_abs| {
                defer self.allocator.free(dir_abs);
                self.deleteSegFiles(dir_abs, 'q', 0, j);
            } else |_| {}
        }
        return false;
    }
    log.info("  [disk-cache] chunk share: e{d} inherits qsa history from e{d} by hard link\n", .{ id, d.id });
    return true;
}

test "DiskTier: hybrid entry round-trips SSM checkpoints (Phase 3)" {
    // GatedDeltaNet + a conv-only layer (null ssm_state) + plain
    // attention (uninitialized) in one entry: the null-state layer shapes
    // (same SSMCacheEntrySnapshot contract).
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-hybrid", 0, 128);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32); // >= MIN_PERSIST_TOKENS
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Two checkpoints at 128 / 256 with distinguishable state (base 100/500
    // vs 200/600), captured through the real production capture path.
    var src128 = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src128);
    var src256 = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src256);
    // Layer 2 at 256 also carries qwen4_exp aux state: a QSA key history +
    // pooled block keys, and layer 1 the PLE token history.
    const aux_shape = [_]c_int{ 1, 256, 4 };
    const pooled_shape = [_]c_int{ 1, 64, 4 };
    src256[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src256[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src256[2].qsa_ratio = 4;
    src256[1].ple_prev = .{ 42, 43, 0, 0, 0, 0, 0, 0 };
    src256[1].ple_prev_valid = true;
    var cps = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src128, 128, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src256, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src256, s);

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());

    // Fresh tier (restart): both checkpoint positions survive the scan.
    tier.deinit();
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-hybrid", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    try testing.expectEqual(@as(?u32, 256), tier2.highestSsmPosAtOrBelow(0, 300));
    try testing.expectEqual(@as(?u32, 128), tier2.highestSsmPosAtOrBelow(0, 200));
    try testing.expectEqual(@as(?u32, null), tier2.highestSsmPosAtOrBelow(0, 100));

    // Restore at 256 into a fresh KVCache + ssm_entries.
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    const restored = try tier2.restoreIntoHybrid(&cache2, &dst, 0, 256, s);
    try testing.expectEqual(@as(u32, 256), restored);
    try testing.expectEqual(@as(usize, 256), cache2.step);

    // Layer 0: conv (base 200) + ssm (base 600) — a KEY SWAP would flip these.
    try testing.expect(dst[0].initialized);
    try testing.expectEqual(@as(f32, 200.0), ssmArrVal(dst[0].conv_state, 0, s));
    try testing.expectEqual(@as(f32, 200.0 + 23.0), ssmArrVal(dst[0].conv_state, 23, s));
    try testing.expectEqual(@as(f32, 600.0), ssmArrVal(dst[0].ssm_state, 0, s));
    try testing.expectEqual(@as(f32, 600.0 + 31.0), ssmArrVal(dst[0].ssm_state, 31, s));
    // Layer 1: conv only — conv present (base 10200), ssm stays null.
    try testing.expect(dst[1].initialized);
    try testing.expectEqual(@as(f32, 10_200.0), ssmArrVal(dst[1].conv_state, 0, s));
    try testing.expect(dst[1].ssm_state.ctx == null);
    // Layer 2: uninitialized plain-attention layer — both null, but the
    // qwen4_exp aux state round-trips (key history 700.., pooled 800..).
    try testing.expect(!dst[2].initialized);
    try testing.expect(dst[2].conv_state.ctx == null);
    try testing.expect(dst[2].ssm_state.ctx == null);
    try testing.expect(dst[2].aux_state.ctx == null);
    try testing.expectEqual(@as(c_int, 256), dst[2].qsa_hist_rows);
    try testing.expectEqual(@as(f32, 800.0 + 11.0), ssmArrVal(dst[2].qsa_pooled, 11, s));
    try testing.expectEqual(@as(c_int, 4), dst[2].qsa_ratio);
    try testing.expect(dst[1].ple_prev_valid and dst[1].ple_prev[0] == 42 and dst[1].ple_prev[1] == 43);
    try testing.expect(!dst[0].ple_prev_valid and dst[0].aux_state.ctx == null);

    // KV rewound to 256 in lockstep, values byte-exact against the original.
    for (cache2.entries) |*ce| {
        try testing.expect(ce.initialized);
        try testing.expectEqual(@as(usize, 256), ce.offset);
    }
    try testing.expectEqual(
        try cacheValueAt(&cache, 1, 200, 3, s),
        try cacheValueAt(&cache2, 1, 200, 3, s),
    );

    // Restore at the lower checkpoint installs THAT position's state.
    var cache3 = try KVCache.init(testing.allocator, 3);
    defer cache3.deinit();
    var dst2: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst2);
    const restored128 = try tier2.restoreIntoHybrid(&cache3, &dst2, 0, 128, s);
    try testing.expectEqual(@as(u32, 128), restored128);
    try testing.expectEqual(@as(usize, 128), cache3.step);
    try testing.expectEqual(@as(f32, 100.0), ssmArrVal(dst2[0].conv_state, 0, s));
    try testing.expectEqual(@as(f32, 500.0), ssmArrVal(dst2[0].ssm_state, 0, s));

    // A position that was never checkpointed is rejected, not silently served.
    try expectError(error.DiskCacheNoCheckpoint, tier2.restoreIntoHybrid(&cache3, &dst2, 0, 200, s));
}

test "DiskTier: QSA history bytes are O(rows), not O(checkpoints x rows)" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-once", 0, 128);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const aux_shape = [_]c_int{ 1, 256, 8 };
    const pooled_shape = [_]c_int{ 1, 64, 8 };
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 128, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src, s);

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    const s128 = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/s0000128.safetensors", .{ tier.root, tier.entries.items[0].id });
    defer testing.allocator.free(s128);
    const s256 = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/s0000256.safetensors", .{ tier.root, tier.entries.items[0].id });
    defer testing.allocator.free(s256);
    const qsa_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, tier.entries.items[0].id });
    defer testing.allocator.free(qsa_path);
    const a128 = try stAuxPooledBytes(testing.allocator, io, s128);
    const a256 = try stAuxPooledBytes(testing.allocator, io, s256);
    try testing.expectEqual(@as(u64, 0), a128.aux + a128.pooled);
    try testing.expectEqual(@as(u64, 0), a256.aux + a256.pooled);
    const hq = try stAuxPooledBytes(testing.allocator, io, qsa_path);
    const one: u64 = 64 * 8 * 4;
    try testing.expectEqual(one, hq.aux + hq.pooled);

    tier.deinit();
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-qsa-once", 0, 128);
    defer tier2.deinit();
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectEqual(@as(u32, 128), try tier2.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
    try testing.expectEqual(@as(c_int, 128), dst[2].qsa_hist_rows);
    try testing.expectEqual(@as(c_int, 32), mlx.getShape(dst[2].qsa_pooled)[1]);
}

test "DiskTier: a shorter pooled bank never replaces the longer one an entry's checkpoints need" {
    // An image turn persists only the text before its media: a short prefix of an existing entry.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-keep", 0, 128);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 2048, 8, 0.0, .float32);
    var tokens: [2048]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const aux_shape = [_]c_int{ 1, 256, 8 };
    var long = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&long);
    long[2].aux_state = makeArange(s, &aux_shape, 700.0);
    long[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, 500, 8 }, 800.0);
    long[2].qsa_ratio = 4;
    var cps = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &long, 1024, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &long, 2000, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &long, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
    try testing.expectEqual(@as(u32, 2000), tier.entries.items[0].qsa_history_rows);

    // The image turn: 600 text tokens, a checkpoint at 512, a bank of 512 rows.
    var short = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&short);
    short[2].aux_state = makeArange(s, &aux_shape, 700.0);
    short[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, 128, 8 }, 800.0);
    short[2].qsa_ratio = 4;
    var cps2 = [_]trunk_mod.SSMCheckpoint{try trunk_mod.captureSsmCheckpoint(testing.allocator, &short, 512, s)};
    defer for (&cps2) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps2, &short, s);
    _ = try tier.appendCommit(cache.entries, 600, cache.config, tokens[0..600], false, &cps2, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(@as(usize, 3), tier.entries.items[0].ssm_positions.len);
    try testing.expectEqual(@as(u32, 2000), tier.entries.items[0].qsa_history_rows);

    tier.deinit();
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-qsa-keep", 0, 128);
    defer tier2.deinit();
    for ([_]u32{ 1024, 2000 }) |pos| {
        var cache2 = try KVCache.init(testing.allocator, 3);
        defer cache2.deinit();
        var dst: [3]SSMCacheEntry = .{
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        };
        defer freeHybridEntries(&dst);
        try testing.expectEqual(pos, try tier2.restoreIntoHybrid(&cache2, &dst, 0, pos, s));
        try testing.expectEqual(@as(c_int, @intCast(pos)), dst[2].qsa_hist_rows);
        try testing.expectEqual(@as(f32, 800.0), ssmArrVal(dst[2].qsa_pooled, 0, s));
    }
}

test "DiskTier: a mid-block checkpoint restore overlays the pooled bank onto its own leftover" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-mid", 0, 128);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const aux_shape = [_]c_int{ 1, 256, 8 };
    const pooled_shape = [_]c_int{ 1, 64, 8 };
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    // 46 is not a multiple of the ratio, so this checkpoint carries a 2-row leftover — the
    // shape `SSM_SNAPSHOT_BACKOFF` puts the always-on snapshot at.
    var cps = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 46, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    tier.deinit();
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-qsa-mid", 0, 128);
    defer tier2.deinit();
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectEqual(@as(u32, 46), try tier2.restoreIntoHybrid(&cache2, &dst, 0, 46, s));
    try testing.expect(qwen4_qsa_state.entriesHaveQsaHistory(&dst));
    try testing.expectEqual(@as(c_int, 46), dst[2].qsa_hist_rows);
    // Pooled blocks 0..46/4 come from the history file; the leftover is the checkpoint's own.
    try testing.expect(dst[2].qsa_pooled.ctx != null);
    try testing.expectEqual(@as(c_int, 11), mlx.getShape(dst[2].qsa_pooled)[1]);
    try testing.expectEqual(@as(f32, 800.0), ssmArrVal(dst[2].qsa_pooled, 0, s));
    try testing.expectEqual(@as(f32, 880.0), ssmArrVal(dst[2].qsa_pooled, 80, s));
    try testing.expectEqual(@as(c_int, 2), mlx.getShape(dst[2].aux_state)[1]);
    try testing.expectEqual(@as(f32, 1052.0), ssmArrVal(dst[2].aux_state, 0, s));
}

test "DiskTier: a GDN-layer aux window is persisted in the checkpoint file" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ple-aux", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var src = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src);
    const ple_shape = [_]c_int{ 1, 3, 8 };
    src[0].aux_state = makeArange(s, &ple_shape, 900.0);
    var cps = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 128, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try testing.expect(cps[0].layers[0].aux_state.ctx != null);
    try testing.expect(!qwen4_qsa_state.checkpointHasQsaHistory(&cps[0]));

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
    const sp = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/s0000128.safetensors", .{ tier.root, tier.entries.items[0].id });
    defer testing.allocator.free(sp);
    const fam = try stAuxPooledBytes(testing.allocator, io, sp);
    try testing.expectEqual(@as(u64, 3 * 8 * 4), fam.aux);

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectEqual(@as(u32, 128), try tier.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
    try testing.expectEqual(@as(f32, 900.0), ssmArrVal(dst[0].aux_state, 0, s));
    try testing.expectEqual(@as(f32, 900.0 + 23.0), ssmArrVal(dst[0].aux_state, 23, s));
}

test "DiskTier: a pre-v7 interior restore overlays QSA history from the latest s* file" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-prev7", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var src128 = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src128);
    var src256 = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src256);
    const aux_shape = [_]c_int{ 1, 256, 8 };
    const pooled_shape = [_]c_int{ 1, 64, 8 };
    src256[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src256[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src256[2].qsa_ratio = 4;
    var cps = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src128, 128, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src256, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src256, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    const id = tier.entries.items[0].id;
    var latest = try tier.loadSsmFile(id, 256, 3);
    defer latest.deinit(testing.allocator);
    var qsa = try tier.loadQsaHistoryFile(id, 3);
    defer qsa.deinit(testing.allocator);
    for (latest.layers, qsa.layers) |*l, q| {
        if (q.aux_state.ctx != null) {
            if (l.aux_state.ctx != null) _ = mlx.mlx_array_free(l.aux_state);
            l.aux_state = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&l.aux_state, q.aux_state));
        }
        if (q.qsa_pooled.ctx != null) {
            if (l.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(l.qsa_pooled);
            l.qsa_pooled = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&l.qsa_pooled, q.qsa_pooled));
        }
        l.qsa_ratio = q.qsa_ratio;
    }
    const dir_rel = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ tier.root, id });
    defer testing.allocator.free(dir_rel);
    var interior = try trunk_mod.captureSsmCheckpoint(testing.allocator, &src128, 128, s);
    defer interior.deinit(testing.allocator);
    _ = try tier.writeSsmFile(dir_rel, &interior, s);
    disk_placement.shared().test_ssm_write_qsa_aux = true;
    defer disk_placement.shared().test_ssm_write_qsa_aux = false;
    _ = try tier.writeSsmFile(dir_rel, &latest, s);
    const qsa_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, id });
    defer testing.allocator.free(qsa_path);
    kd_fs.testDelete(io, qsa_path);
    tier.entries.items[0].qsa_history_bytes = 0;
    tier.entries.items[0].qsa_history_rows = 0;
    tier.entries.items[0].inherited_qsa = false;
    try tier.writeMeta(tier.entries.items[0]);

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectEqual(@as(u32, 128), try tier.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
    try testing.expect(qwen4_qsa_state.entriesHaveQsaHistory(&dst));
    try testing.expectEqual(@as(c_int, 128), dst[2].qsa_hist_rows);
}

test "DiskTier: a pre-v7 interior restore misses when the latest s* file is gone" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-prev7-miss", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var src128 = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src128);
    var src256 = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src256);
    const aux_shape = [_]c_int{ 1, 256, 8 };
    const pooled_shape = [_]c_int{ 1, 64, 8 };
    src256[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src256[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src256[2].qsa_ratio = 4;
    var cps = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src128, 128, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src256, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src256, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    const id = tier.entries.items[0].id;
    var latest = try tier.loadSsmFile(id, 256, 3);
    defer latest.deinit(testing.allocator);
    var qsa = try tier.loadQsaHistoryFile(id, 3);
    defer qsa.deinit(testing.allocator);
    for (latest.layers, qsa.layers) |*l, q| {
        if (q.aux_state.ctx != null) {
            if (l.aux_state.ctx != null) _ = mlx.mlx_array_free(l.aux_state);
            l.aux_state = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&l.aux_state, q.aux_state));
        }
        if (q.qsa_pooled.ctx != null) {
            if (l.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(l.qsa_pooled);
            l.qsa_pooled = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&l.qsa_pooled, q.qsa_pooled));
        }
        l.qsa_ratio = q.qsa_ratio;
    }
    const dir_rel = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ tier.root, id });
    defer testing.allocator.free(dir_rel);
    var interior = try trunk_mod.captureSsmCheckpoint(testing.allocator, &src128, 128, s);
    defer interior.deinit(testing.allocator);
    _ = try tier.writeSsmFile(dir_rel, &interior, s);
    disk_placement.shared().test_ssm_write_qsa_aux = true;
    defer disk_placement.shared().test_ssm_write_qsa_aux = false;
    _ = try tier.writeSsmFile(dir_rel, &latest, s);
    const qsa_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, id });
    defer testing.allocator.free(qsa_path);
    kd_fs.testDelete(io, qsa_path);
    const latest_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/s0000256.safetensors", .{ tier.root, id });
    defer testing.allocator.free(latest_path);
    kd_fs.testDelete(io, latest_path);
    tier.entries.items[0].qsa_history_bytes = 0;
    tier.entries.items[0].qsa_history_rows = 0;
    tier.entries.items[0].inherited_qsa = false;
    try tier.writeMeta(tier.entries.items[0]);

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try expectError(error.DiskCacheQsaHistoryGap, tier.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
    try testing.expectEqual(@as(usize, 0), cache2.step);
    try testing.expect(dst[2].aux_state.ctx == null);
}

test "DiskTier: a v7 entry with missing or short qsa.safetensors misses before KV/SSM adopt" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const aux_shape = [_]c_int{ 1, 256, 8 };
    const pooled_shape = [_]c_int{ 1, 64, 8 };
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 128, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src, s);

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-gap", 0, 128);
        defer tier.deinit();
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        const id = tier.entries.items[0].id;
        const qsa_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, id });
        defer testing.allocator.free(qsa_path);
        kd_fs.testDelete(io, qsa_path);

        var cache2 = try KVCache.init(testing.allocator, 3);
        defer cache2.deinit();
        var dst: [3]SSMCacheEntry = .{
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        };
        defer freeHybridEntries(&dst);
        try expectError(error.DiskCacheQsaHistoryGap, tier.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
        try testing.expectEqual(@as(usize, 0), cache2.step);
        try testing.expect(dst[2].aux_state.ctx == null);
    }

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-short", 0, 128);
        defer tier.deinit();
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        const id = tier.entries.items[0].id;
        var src64 = buildHybridEntries(s, 200.0, 600.0);
        defer freeHybridEntries(&src64);
        const aux64 = [_]c_int{ 1, 64, 8 };
        const pooled64 = [_]c_int{ 1, 16, 8 };
        src64[2].aux_state = makeArange(s, &aux64, 700.0);
        src64[2].qsa_pooled = makeArange(s, &pooled64, 800.0);
        src64[2].qsa_ratio = 4;
        var cps64 = [_]trunk_mod.SSMCheckpoint{
            try trunk_mod.captureSsmCheckpoint(testing.allocator, &src64, 64, s),
        };
        defer for (&cps64) |*cp| cp.deinit(testing.allocator);
        try qwen4_qsa_state.attachQsaHistoryToLatest(&cps64, &src64, s);
        const dir_rel = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ tier.root, id });
        defer testing.allocator.free(dir_rel);
        _ = try tier.writeQsaHistoryFile(dir_rel, &cps64[0], s);

        var cache2 = try KVCache.init(testing.allocator, 3);
        defer cache2.deinit();
        var dst: [3]SSMCacheEntry = .{
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        };
        defer freeHybridEntries(&dst);
        try expectError(error.DiskCacheQsaHistoryGap, tier.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
        try testing.expectEqual(@as(usize, 0), cache2.step);
        try testing.expect(dst[2].aux_state.ctx == null);
    }

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-wt", 0, 128);
        defer tier.deinit();
        var wt_cps = [_]trunk_mod.SSMCheckpoint{
            try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 128, s),
            try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
        };
        defer for (&wt_cps) |*cp| cp.deinit(testing.allocator);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &wt_cps, s);
        try testing.expectEqual(@as(u32, 0), tier.entries.items[0].qsa_history_rows);

        var cache2 = try KVCache.init(testing.allocator, 3);
        defer cache2.deinit();
        var dst: [3]SSMCacheEntry = .{
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        };
        defer freeHybridEntries(&dst);
        try expectError(error.DiskCacheQsaHistoryGap, tier.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
        try testing.expectEqual(@as(usize, 0), cache2.step);
        try testing.expect(dst[2].aux_state.ctx == null);
    }
}

test "DiskTier: a history tensor shorter than cp_pos is a miss, not a short hit" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-short-tensor", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const aux_shape = [_]c_int{ 1, 8, 8 };
    const pooled_shape = [_]c_int{ 1, 2, 8 };
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 16, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 64, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try testing.expectEqual(@as(c_int, 16), cps[0].layers[2].qsa_rows);
    try testing.expectEqual(@as(c_int, 64), cps[1].layers[2].qsa_rows);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src, s);
    try testing.expect(cps[1].layers[2].aux_state.ctx == null);
    try testing.expectEqual(@as(c_int, 64), cps[1].layers[2].qsa_rows);

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try expectError(error.DiskCacheQsaHistoryGap, tier.restoreIntoHybrid(&cache2, &dst, 0, 16, s));
    try testing.expectEqual(@as(usize, 0), cache2.step);
    try testing.expect(dst[2].aux_state.ctx == null);
}

test "DiskTier: a QSA overlay error resets the half-built restore" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-ovl", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const aux_shape = [_]c_int{ 1, 256, 8 };
    const pooled_shape = [_]c_int{ 1, 64, 8 };
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    disk_placement.shared().test_qsa_overlay_mismatch = true;
    defer disk_placement.shared().test_qsa_overlay_mismatch = false;
    try expectError(error.SsmCheckpointLayerMismatch, tier.restoreIntoHybrid(&cache2, &dst, 0, 256, s));
    try testing.expectEqual(@as(usize, 0), cache2.step);
}

test "DiskTier chunk share: a prefix-diverging entry hard-links qsa.safetensors" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-share", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520);

    const aux_shape = [_]c_int{ 1, 256, 8 };
    const pooled_shape = [_]c_int{ 1, 64, 8 };
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src, s);

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, &cps, s);
    const donor_id = tier.entries.items[0].id;
    try testing.expect(tier.entries.items[0].qsa_history_bytes > 0);
    try testing.expectEqual(@as(u32, 256), tier.entries.items[0].qsa_history_rows);

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, &cps, s);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    const heir = &tier.entries.items[1];
    try testing.expect(heir.inherited_qsa);
    try testing.expectEqual(@as(u8, 8), DiskTier.metaVersionFor(heir.*));

    var pbuf: [1024]u8 = undefined;
    const dp = try std.fmt.bufPrint(&pbuf, "{s}/fp-qsa-share/e{d}/qsa.safetensors", .{ base, donor_id });
    const dstat = kd_fs.testStat(io, dp).?;
    var hbuf: [1024]u8 = undefined;
    const hp = try std.fmt.bufPrint(&hbuf, "{s}/fp-qsa-share/e{d}/qsa.safetensors", .{ base, heir.id });
    const hstat = kd_fs.testStat(io, hp).?;
    try testing.expectEqual(dstat.inode, hstat.inode);
    try testing.expectEqual(@as(u64, 2), @as(u64, @intCast(hstat.nlink)));

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    const m = tier.bestMatch(&toks.b, false, kv_quant.KVQuantConfig.dense, .{}).?;
    try testing.expectEqual(@as(u32, 256), try tier.restoreIntoHybrid(&cache2, &dst, m.idx, 256, s));
    try testing.expect(dst[2].aux_state.ctx == null);
    try testing.expectEqual(@as(c_int, 256), dst[2].qsa_hist_rows);
}

test "DiskTier: an inherited QSA history is dropped on extend past the common prefix" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-ext", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520);

    var donor_src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&donor_src);
    const donor_aux = [_]c_int{ 1, 600, 8 };
    const donor_pooled = [_]c_int{ 1, 150, 8 };
    donor_src[2].aux_state = makeArange(s, &donor_aux, 700.0);
    donor_src[2].qsa_pooled = makeArange(s, &donor_pooled, 800.0);
    donor_src[2].qsa_ratio = 4;
    var donor_cps = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &donor_src, 600, s),
    };
    defer for (&donor_cps) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&donor_cps, &donor_src, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, &donor_cps, s);

    var heir_src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&heir_src);
    const heir_aux1 = [_]c_int{ 1, 256, 8 };
    const heir_pooled1 = [_]c_int{ 1, 64, 8 };
    heir_src[2].aux_state = makeArange(s, &heir_aux1, 700.0);
    heir_src[2].qsa_pooled = makeArange(s, &heir_pooled1, 800.0);
    heir_src[2].qsa_ratio = 4;
    var heir_cps1 = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &heir_src, 256, s),
    };
    defer for (&heir_cps1) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&heir_cps1, &heir_src, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, &heir_cps1, s);
    try testing.expect(tier.entries.items[1].inherited_qsa);

    var heir_src2 = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&heir_src2);
    const heir_aux2 = [_]c_int{ 1, 560, 8 };
    const heir_pooled2 = [_]c_int{ 1, 140, 8 };
    heir_src2[2].aux_state = makeArange(s, &heir_aux2, 900.0);
    heir_src2[2].qsa_pooled = makeArange(s, &heir_pooled2, 1000.0);
    heir_src2[2].qsa_ratio = 4;
    var heir_cps2 = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &heir_src2, 256, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &heir_src2, 560, s),
    };
    defer for (&heir_cps2) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&heir_cps2, &heir_src2, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, &heir_cps2, s);

    const heir = &tier.entries.items[1];
    try testing.expect(!heir.inherited_qsa);
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    const m = tier.bestMatch(&toks.b, false, kv_quant.KVQuantConfig.dense, .{}).?;
    try testing.expectEqual(@as(u32, 560), try tier.restoreIntoHybrid(&cache2, &dst, m.idx, 560, s));
    try testing.expect(dst[2].aux_state.ctx == null);
    try testing.expectEqual(@as(c_int, 560), dst[2].qsa_hist_rows);
}

test "modelFingerprint: the f32 and the --qwen-gdn 16 GDN layouts each get their own SSD namespace" {
    try test_note.needArchs(&.{"dsv41"});
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    try tmp.dir.createDirPath(io, "m");
    try tmp.dir.writeFile(io, .{ .sub_path = "m/config.json", .data = "{}" });
    const dir = try std.fmt.allocPrint(testing.allocator, "{s}/m", .{base});
    defer testing.allocator.free(dir);

    const wide = model.ModelConfig{ .linear_num_value_heads = 48 };
    var narrow = wide;
    narrow.gdn_state_f32 = false;
    const dsv = model.ModelConfig{ .model_type = "deepseek_v41" };
    const dense_qwen = model.ModelConfig{ .model_type = "qwen4_exp", .linear_num_value_heads = 0 };
    const other = model.ModelConfig{ .model_type = "not_a_served_arch" };

    const today = try disk_placement.modelFingerprint(testing.allocator, io, dir);
    defer testing.allocator.free(today);
    // Entries written before the gate became f32 sit under `today`'s value and are never restored.
    const fp_narrow = try disk_placement.modelFingerprintWithLayout(testing.allocator, io, dir, narrow.cacheLayoutNamespace());
    defer testing.allocator.free(fp_narrow);
    try testing.expect(!std.mem.eql(u8, today, fp_narrow));
    const fp_f32 = try disk_placement.modelFingerprintWithLayout(testing.allocator, io, dir, wide.cacheLayoutNamespace());
    defer testing.allocator.free(fp_f32);
    try testing.expect(!std.mem.eql(u8, today, fp_f32));
    try testing.expect(!std.mem.eql(u8, fp_narrow, fp_f32));
    // DeepSeek-V4.1 uses its own arch layout namespace, distinct from both `today` and GDN namespaces.
    const fp_dsv = try disk_placement.modelFingerprintWithLayout(testing.allocator, io, dir, dsv.cacheLayoutNamespace());
    defer testing.allocator.free(fp_dsv);
    try testing.expect(!std.mem.eql(u8, today, fp_dsv));
    try testing.expect(!std.mem.eql(u8, fp_narrow, fp_dsv));
    try testing.expect(!std.mem.eql(u8, fp_f32, fp_dsv));
    // Non-GDN architectures without an arch-specific namespace keep the historical namespace.
    for ([_]*const model.ModelConfig{ &dense_qwen, &other }) |c| {
        const fp = try disk_placement.modelFingerprintWithLayout(testing.allocator, io, dir, c.cacheLayoutNamespace());
        defer testing.allocator.free(fp);
        try testing.expectEqualStrings(today, fp);
    }
}

test "DiskTier: the qwen4 MTP head's QSA half round-trips exactly; a head-less sidecar declines the head only" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-head", 0, 128);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 600, 8, 9.5, .float32);

    var aux_src: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    defer {
        _ = mlx.mlx_array_free(aux_src.conv_state);
        _ = mlx.mlx_array_free(aux_src.ssm_state);
        qwen4_qsa_state.ssmFreeQsaState(&aux_src);
    }
    aux_src.aux_state = try filledArray(&[_]c_int{ 1, 600, 8 }, 4.25, s);
    aux_src.qsa_pooled = try filledArray(&[_]c_int{ 1, 150, 8 }, -1.75, s);
    aux_src.qsa_ratio = 4;
    var head_snap = trunk_mod.ssmSnapshot(&aux_src, s);
    defer trunk_mod.ssmSnapshotDeinit(&head_snap);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        null,
        .{
            .entries = mtp.entries,
            .step = mtp.step,
            .config = mtp.config,
            .base_pos = 0,
            .head_aux = &head_snap,
            .head_pos_base = 1,
        },
        s,
    );

    tier.deinit();
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-head", 0, 128);
    defer tier2.deinit();
    const m = tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, .{}).?;
    var loaded = tier2.loadSpecSnap(m.idx, 1, kv_quant.KVQuantConfig.dense) orelse
        return error.TestExpectedSpecSnap;
    defer loaded.snap.deinit();
    try testing.expectEqual(@as(usize, 600), loaded.snap.step);
    var back = loaded.head_aux orelse return error.TestExpectedHeadSnap;
    defer trunk_mod.ssmSnapshotDeinit(&back);
    try testing.expectEqual(@as(c_int, 1), loaded.head_pos_base);
    try testing.expectEqual(@as(c_int, 4), back.qsa_ratio);
    try testing.expectEqual(@as(c_int, 600), mlx.getShape(back.aux_state)[1]);
    try testing.expectEqual(@as(c_int, 150), mlx.getShape(back.qsa_pooled)[1]);
    try testing.expectEqual(@as(f32, 4.25), ssmArrVal(back.aux_state, 0, s));
    try testing.expectEqual(@as(f32, -1.75), ssmArrVal(back.qsa_pooled, 0, s));

    // Second entry, MTP history but no head: KV half loads, head half absent (a pre-v5 sidecar).
    var tokens_b: [600]u32 = undefined;
    for (&tokens_b, 0..) |*t, i| t.* = @intCast(i + 700_000);
    _ = try tier2.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens_b,
        false,
        null,
        .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 },
        s,
    );
    const mb = tier2.bestMatch(&tokens_b, false, kv_quant.KVQuantConfig.dense, .{}).?;
    var kv_only = tier2.loadSpecSnap(mb.idx, 1, kv_quant.KVQuantConfig.dense) orelse
        return error.TestExpectedSpecSnap;
    defer kv_only.snap.deinit();
    try testing.expectEqual(@as(usize, 600), kv_only.snap.step);
    try testing.expect(kv_only.head_aux == null);
}

test "DiskTier: a head snap with no raw-history tensor drops the head half and arms no MLX latch" {
    try mlx.requireGpu();
    // Bar: a pooled-only head (qsa_rows > 0, empty `aux_state`) writes no `h.aux` and leaves the latch clear.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-noraw", 0, 128);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 600, 8, 9.5, .float32);

    var aux_src: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    defer {
        _ = mlx.mlx_array_free(aux_src.conv_state);
        _ = mlx.mlx_array_free(aux_src.ssm_state);
        qwen4_qsa_state.ssmFreeQsaState(&aux_src);
    }
    aux_src.qsa_pooled = try filledArray(&[_]c_int{ 1, 150, 8 }, -1.75, s);
    aux_src.qsa_ratio = 4;
    aux_src.qsa_hist_rows = 600;
    var head_snap = trunk_mod.ssmSnapshot(&aux_src, s);
    defer trunk_mod.ssmSnapshotDeinit(&head_snap);
    try testing.expect(head_snap.aux_state.ctx == null);
    try testing.expectEqual(@as(c_int, 600), head_snap.qsa_rows);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 31);
    try testing.expect(!mlx.errorPending());
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        null,
        .{
            .entries = mtp.entries,
            .step = mtp.step,
            .config = mtp.config,
            .base_pos = 0,
            .head_aux = &head_snap,
            .head_pos_base = 1,
        },
        s,
    );
    try testing.expect(!mlx.errorPending());

    // A pooled bank without its raw history is not restorable: KV half only, head declined.
    tier.deinit();
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-noraw", 0, 128);
    defer tier2.deinit();
    const m = tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, .{}).?;
    var loaded = tier2.loadSpecSnap(m.idx, 1, kv_quant.KVQuantConfig.dense) orelse
        return error.TestExpectedSpecSnap;
    defer loaded.snap.deinit();
    try testing.expectEqual(@as(usize, 600), loaded.snap.step);
    try testing.expect(loaded.head_aux == null);
}

test "DiskTier: a raise anywhere in appendCommit frees its owned results exactly once" {
    // Bar: the fault sweep reaches the QSA history write; a double free aborts under the testing allocator.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-exits", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const aux_shape = [_]c_int{ 1, 256, 8 };
    const pooled_shape = [_]c_int{ 1, 64, 8 };
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 128, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src, s);

    var k: u64 = 1;
    while (true) : (k += 1) {
        mlx.fault.arm(k);
        const r = tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        mlx.fault.disarm();
        if (!mlx.fault.didFire()) {
            _ = try r;
            break;
        }
        try expectError(error.TensorError, r);
        tier.invalidateAll();
    }
    try testing.expect(k > 1);
}

test "DiskTier: MTP head QSA half round-trips a ring plus logical rows" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-head-ring", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 64, 8, 9.5, .float32);

    var aux_src: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    defer {
        _ = mlx.mlx_array_free(aux_src.conv_state);
        _ = mlx.mlx_array_free(aux_src.ssm_state);
        qwen4_qsa_state.ssmFreeQsaState(&aux_src);
    }
    aux_src.aux_state = try filledArray(&[_]c_int{ 1, trunk_mod.QSA_RING_ROWS, 8 }, 4.25, s);
    aux_src.qsa_pooled = try filledArray(&[_]c_int{ 1, 16, 8 }, -1.75, s);
    aux_src.qsa_ratio = 4;
    aux_src.qsa_hist_rows = 64;
    var head_snap = trunk_mod.ssmSnapshot(&aux_src, s);
    defer trunk_mod.ssmSnapshotDeinit(&head_snap);
    try testing.expectEqual(@as(c_int, 64), head_snap.qsa_rows);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        null,
        .{
            .entries = mtp.entries,
            .step = mtp.step,
            .config = mtp.config,
            .base_pos = 0,
            .head_aux = &head_snap,
            .head_pos_base = 1,
        },
        s,
    );

    const m = tier.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, .{}).?;
    var loaded = tier.loadSpecSnap(m.idx, 1, kv_quant.KVQuantConfig.dense) orelse
        return error.TestExpectedSpecSnap;
    defer loaded.snap.deinit();
    var back = loaded.head_aux orelse return error.TestExpectedHeadSnap;
    defer trunk_mod.ssmSnapshotDeinit(&back);
    try testing.expectEqual(@as(c_int, 64), back.qsa_rows);
    try testing.expectEqual(trunk_mod.QSA_RING_ROWS, mlx.getShape(back.aux_state)[1]);
    try testing.expectEqual(@as(c_int, 16), mlx.getShape(back.qsa_pooled)[1]);
}

test "DiskTier: v8 persists the head's checkpoint leftovers; a sidecar without them loads blind" {
    // The ring on disk is 32 rows and a warm clamp lands a whole generated tail below it, so
    // the leftovers the trunk's checkpoints marked have to survive the round trip — including
    // the meta.json parse a restart reads them back through.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-head-marks", 0, 128);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 64, 8, 9.5, .float32);

    var aux_src: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    defer {
        _ = mlx.mlx_array_free(aux_src.conv_state);
        _ = mlx.mlx_array_free(aux_src.ssm_state);
        qwen4_qsa_state.ssmFreeQsaState(&aux_src);
    }
    aux_src.aux_state = try filledArray(&[_]c_int{ 1, trunk_mod.QSA_RING_ROWS, 8 }, 4.25, s);
    aux_src.qsa_pooled = try filledArray(&[_]c_int{ 1, 16, 8 }, -1.75, s);
    aux_src.qsa_ratio = 4;
    aux_src.qsa_hist_rows = 64;
    var head_snap = trunk_mod.ssmSnapshot(&aux_src, s);
    defer trunk_mod.ssmSnapshotDeinit(&head_snap);

    // Two trunk checkpoint positions, both mid-block.
    var marks: qwen4_qsa_state.QsaHeadMarkSet = .{};
    defer marks.deinit();
    marks.put(26, try filledArray(&[_]c_int{ 1, 2, 8 }, 7.5, s));
    marks.put(46, try filledArray(&[_]c_int{ 1, 2, 8 }, -3.25, s));

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        null,
        .{
            .entries = mtp.entries,
            .step = mtp.step,
            .config = mtp.config,
            .base_pos = 0,
            .head_aux = &head_snap,
            .head_pos_base = 1,
            .head_marks = marks.slice(),
        },
        s,
    );

    // A restart: the positions come back through meta.json, the rows through the sidecar.
    tier.deinit();
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-head-marks", 0, 128);
    defer tier2.deinit();
    const m = tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, .{}).?;
    try testing.expectEqual(@as(u8, 8), DiskTier.metaVersionFor(tier2.entries.items[m.idx]));
    var loaded = tier2.loadSpecSnap(m.idx, 1, kv_quant.KVQuantConfig.dense) orelse
        return error.TestExpectedSpecSnap;
    defer loaded.snap.deinit();
    var back = loaded.head_aux orelse return error.TestExpectedHeadSnap;
    defer trunk_mod.ssmSnapshotDeinit(&back);
    var back_marks = loaded.head_marks;
    defer back_marks.deinit();
    try testing.expectEqual(@as(usize, 2), back_marks.len);
    const lv26 = back_marks.find(26) orelse return error.TestExpectedHeadMark;
    const lv46 = back_marks.find(46) orelse return error.TestExpectedHeadMark;
    try testing.expectEqual(@as(c_int, 2), mlx.getShape(lv26)[1]);
    try testing.expectEqual(@as(f32, 7.5), ssmArrVal(lv26, 0, s));
    try testing.expectEqual(@as(f32, -3.25), ssmArrVal(lv46, 0, s));

    // A v5..v7 sidecar carries none: the head still restores, and clamps as it does today.
    var tokens_b: [600]u32 = undefined;
    for (&tokens_b, 0..) |*t, i| t.* = @intCast(i + 700_000);
    _ = try tier2.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens_b,
        false,
        null,
        .{
            .entries = mtp.entries,
            .step = mtp.step,
            .config = mtp.config,
            .base_pos = 0,
            .head_aux = &head_snap,
            .head_pos_base = 1,
        },
        s,
    );
    const mb = tier2.bestMatch(&tokens_b, false, kv_quant.KVQuantConfig.dense, .{}).?;
    try testing.expectEqual(@as(u8, 5), DiskTier.metaVersionFor(tier2.entries.items[mb.idx]));
    var no_marks = tier2.loadSpecSnap(mb.idx, 1, kv_quant.KVQuantConfig.dense) orelse
        return error.TestExpectedSpecSnap;
    defer no_marks.snap.deinit();
    var nb = no_marks.head_aux orelse return error.TestExpectedHeadSnap;
    defer trunk_mod.ssmSnapshotDeinit(&nb);
    try testing.expectEqual(@as(usize, 0), no_marks.head_marks.len);
}

test "DiskTier: an SSM checkpoint STAGES through the writer — no filesystem write on the inference thread" {
    // The checkpoint file is staged through the writer, before the meta.json that indexes it,
    // and the staged bytes are a real safetensors image (a fresh tier reads them back with
    // their `__metadata__`).
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32); // >= MIN_PERSIST_TOKENS
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // A checkpoint with every optional part qwen4_exp carries.
    var src128 = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src128);
    const aux_shape = [_]c_int{ 1, 128, 4 };
    const pooled_shape = [_]c_int{ 1, 32, 4 };
    src128[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src128[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src128[2].qsa_ratio = 4;
    src128[1].ple_prev = .{ 42, 43, 0, 0, 0, 0, 0, 0 };
    src128[1].ple_prev_valid = true;
    var cps = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src128, 128, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src128, s);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssd-cpstage", 0, 128);
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    tier.enableBackgroundWriter();
    try testing.expect(tier.writer != null);
    tier.writer.?.setPaused(true);
    defer if (tier.writer) |w| w.setPaused(false);

    try testing.expectEqual(
        PersistOutcome.persisted,
        try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s),
    );
    try testing.expectEqual(@as(usize, 1), tier.entries.items[0].ssm_positions.len);
    try testing.expectEqual(@as(u32, 128), tier.entries.items[0].ssm_positions[0]);

    // Bar 1: the checkpoint file is not on disk; the commit returned without writing it.
    try testing.expect(kd_fs.testStatAt(io, base, "fp-ssd-cpstage/e1/s0000128.safetensors") == null);
    try testing.expectEqual(@as(u64, 0), tier.writer.?.filesWritten());
    try testing.expect(tier.entries.items[0].ssm_bytes[0] > 0);

    // Bar 2: staged before meta.json.
    var paths = std.ArrayList([]const u8).empty;
    defer {
        for (paths.items) |pp| testing.allocator.free(pp);
        paths.deinit(testing.allocator);
    }
    try tier.writer.?.stagedPaths(&paths, testing.allocator);
    const cp_at = for (paths.items, 0..) |pp, i| {
        if (std.mem.endsWith(u8, pp, "/s0000128.safetensors")) break i;
    } else return error.CheckpointNotStaged;
    const meta_at = for (paths.items, 0..) |pp, i| {
        if (std.mem.endsWith(u8, pp, "/meta.json")) break i;
    } else return error.MetaNotStaged;
    try testing.expect(cp_at < meta_at);

    tier.writer.?.setPaused(false);
    tier.drainWriter();
    const st = kd_fs.testStatAt(io, base, "fp-ssd-cpstage/e1/s0000128.safetensors") orelse return error.TestUnexpectedResult;
    try testing.expectEqual(tier.entries.items[0].ssm_bytes[0], st.size);

    // Bar 3: a fresh tier reads the hand-rolled image back, `__metadata__` included.
    tier.deinit();
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-ssd-cpstage", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectEqual(@as(u32, 128), try tier2.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
    try testing.expectEqual(@as(f32, 100.0), ssmArrVal(dst[0].conv_state, 0, s));
    try testing.expectEqual(@as(f32, 500.0), ssmArrVal(dst[0].ssm_state, 0, s));
    try testing.expect(dst[2].aux_state.ctx == null);
    try testing.expectEqual(@as(c_int, 128), dst[2].qsa_hist_rows);
    try testing.expectEqual(@as(f32, 800.0 + 11.0), ssmArrVal(dst[2].qsa_pooled, 11, s));
    try testing.expectEqual(@as(c_int, 4), dst[2].qsa_ratio);
    try testing.expect(dst[1].ple_prev_valid and dst[1].ple_prev[0] == 42 and dst[1].ple_prev[1] == 43);
    try testing.expectEqual(
        try cacheValueAt(&cache, 0, 127, 3, s),
        try cacheValueAt(&cache2, 0, 127, 3, s),
    );
}

test "DiskTier: a v7 full-aux QSA file serves a mid-block leftover inside a RING_ROWS ring; v>8 is refused" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-v8", 0, 128);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const hd: c_int = 8;
    const aux_shape = [_]c_int{ 1, 256, hd };
    const pooled_shape = [_]c_int{ 1, 64, hd };
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 46, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    // A v7 entry: its snaps carry recurrent state and `qsa_rows` only, and the whole raw
    // indexer history — every checkpoint's leftover included — is the entry-level file.
    for (&cps) |*cp| for (cp.layers) |*l| {
        if (l.aux_state.ctx == null) continue;
        _ = mlx.mlx_array_free(l.aux_state);
        l.aux_state = .{ .ctx = null };
    };
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
    const id = tier.entries.items[0].id;
    const dir_rel = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ tier.root, id });
    defer testing.allocator.free(dir_rel);
    const full_layers = try testing.allocator.alloc(trunk_mod.SSMCacheEntrySnapshot, 3);
    for (full_layers) |*l| l.* = .{
        .conv_state = mlx.mlx_array_new(),
        .ssm_state = mlx.mlx_array_new(),
        .initialized = false,
    };
    full_layers[2].aux_state = makeArange(s, &aux_shape, 700.0);
    full_layers[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    full_layers[2].qsa_ratio = 4;
    full_layers[2].qsa_rows = 256;
    var full_cp: trunk_mod.SSMCheckpoint = .{ .pos = 256, .layers = full_layers };
    defer full_cp.deinit(testing.allocator);
    _ = try tier.writeQsaHistoryFile(dir_rel, &full_cp, s);

    // The file keeps every row it was written with; the ring truncation is the live entry's.
    var loaded = try tier.loadQsaHistoryFile(id, 3);
    defer loaded.deinit(testing.allocator);
    try testing.expectEqual(@as(c_int, 256), loaded.layers[2].qsa_rows);
    try testing.expectEqual(@as(c_int, 256), mlx.getShape(loaded.layers[2].aux_state)[1]);

    tier.deinit();
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-qsa-v8", 0, 128);
    defer tier2.deinit();
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectEqual(@as(u32, 46), try tier2.restoreIntoHybrid(&cache2, &dst, 0, 46, s));
    try testing.expectEqual(@as(c_int, 46), dst[2].qsa_hist_rows);
    try testing.expectEqual(@as(c_int, 11), mlx.getShape(dst[2].qsa_pooled)[1]);
    try testing.expectEqual(@as(f32, 800.0), ssmArrVal(dst[2].qsa_pooled, 0, s));
    // A restore at 46 (ratio 4) seeds exactly the 2 leftover rows 44 and 45, which are the checkpoint's
    // own leftover — source rows 44 and 45.
    const leftover = mlx.getShape(dst[2].aux_state)[1];
    try testing.expectEqual(@as(c_int, 2), leftover);
    try testing.expectEqual(@as(f32, 1052.0), ssmArrVal(dst[2].aux_state, 0, s));
    try testing.expectEqual(@as(f32, 1060.0), ssmArrVal(dst[2].aux_state, hd, s));

    try kd_fs.testMkdirAt(io, base, "fp-qsa-v8/e9");
    try kd_fs.testWriteAt(io, base, "fp-qsa-v8/e9/meta.json", "{\"v\":9,\"kv_len\":1,\"tokens\":0,\"has_tools\":false,\"scheme\":\"off\",\"bits\":0,\"group_size\":0,\"chunk_tokens\":128,\"inherited_chunks\":0,\"bytes\":0,\"chunk_bytes\":[],\"ssm\":[]}");
    try testing.expect(tier2.loadEntry(9) == null);
}

test "fingerprint indexed shards and ngram size" {
    try testFingerprintPayloadChange(true, false);
}

test "fingerprint indexed shards and ngram mtime" {
    try testFingerprintPayloadChange(true, true);
}

test "fingerprint single shard and ngram size" {
    try testFingerprintPayloadChange(false, false);
}

test "fingerprint single shard and ngram mtime" {
    try testFingerprintPayloadChange(false, true);
}

test "upstream bugfix: DiskTier: in-place commits keep an entry's bytes equal to the files it owns" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-bill", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 900, 8, 0.0, .float32);
    var tokens: [900]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    const aux_shape = [_]c_int{ 1, 600, 8 };
    const pooled_shape = [_]c_int{ 1, 150, 8 };
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 128, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 384, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 600, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src, s);
    // A fifth checkpoint with no QSA history: the append adds a file and leaves qsa.safetensors alone.
    var more = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 64, s),
    };
    defer for (&more) |*cp| cp.deinit(testing.allocator);

    const Owned = struct {
        // Every file in a non-sharing entry's dir is its own; meta.json is the manifest, never billed.
        fn bytes(t: *DiskTier, e: *const IndexEntry) !u64 {
            const dir = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ t.root, e.id });
            defer testing.allocator.free(dir);
            const names = try kd_fs.testList(t.io, dir);
            defer kd_fs.Fs.freeEntries(testing.allocator, names);
            var sum: u64 = 0;
            for (names) |n| {
                if (n.is_dir or std.mem.eql(u8, n.name, "meta.json")) continue;
                const p = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ dir, n.name });
                defer testing.allocator.free(p);
                sum += kd_fs.testSize(t.io, p) orelse return error.TestUnexpectedResult;
            }
            return sum;
        }
    };

    // Turn 1: 600 tokens land with four checkpoints and a QSA history file.
    _ = try tier.appendCommit(cache.entries, 600, cache.config, tokens[0..600], false, &cps, s);
    try testing.expect(tier.entries.items[0].qsa_history_bytes > 0);
    try testing.expectEqual(try Owned.bytes(&tier, &tier.entries.items[0]), tier.entries.items[0].bytes);

    // Turn 2: same tokens, an MTP snap and one more checkpoint -> the ssm/spec-only append.
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 590, 8, 9.5, .float32);
    _ = try tier.appendCommitWithSpec(cache.entries, 600, cache.config, tokens[0..600], false, &more, .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 }, s);
    try testing.expect(tier.entries.items[0].spec_bytes > 0);
    try testing.expectEqual(@as(usize, 5), tier.entries.items[0].ssm_positions.len);
    try testing.expectEqual(try Owned.bytes(&tier, &tier.entries.items[0]), tier.entries.items[0].bytes);
    try testing.expectEqual(tier.entries.items[0].bytes, tier.total_bytes);

    // Turn 3: the conversation grows to 900 tokens, again with no checkpoints -> extend in place.
    _ = try tier.appendCommit(cache.entries, 900, cache.config, &tokens, false, null, s);
    const e = &tier.entries.items[0];
    try testing.expectEqual(@as(u32, 900), e.kv_len);
    try testing.expect(e.qsa_history_bytes > 0);
    try testing.expectEqual(try Owned.bytes(&tier, e), e.bytes);
    try testing.expectEqual(e.bytes, tier.total_bytes);
}

test "DiskTier: an extended QSA history writes only its new segments and the tail, and loads whole after a restart" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-segs", 0, 128);
    tier.seg_span = 128;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 800, 8, 0.0, .float32);
    var tokens: [800]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var first_qsa: u64 = 0;
    for ([_]c_int{ 600, 800 }, 0..) |rows, turn| {
        var src = buildHybridEntries(s, 200.0, 600.0);
        defer freeHybridEntries(&src);
        src[2].aux_state = makeArange(s, &[_]c_int{ 1, 2, 8 }, 700.0);
        src[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, @divTrunc(rows, 4), 8 }, 800.0);
        src[2].qsa_ratio = 4;
        var cps = [_]trunk_mod.SSMCheckpoint{try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, @intCast(rows), s)};
        defer for (&cps) |*cp| cp.deinit(testing.allocator);
        try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src, s);
        _ = try tier.appendCommit(cache.entries, @intCast(rows), cache.config, tokens[0..@intCast(rows)], false, &cps, s);
        if (turn == 0) first_qsa = tier.stats.snapshot().written[@backingInt(write_stats.Kind.qsa)];
    }
    const e = &tier.entries.items[0];
    try testing.expectEqual(@as(usize, 6), e.qsa_segs.len);
    const wrote = tier.stats.snapshot().written[@backingInt(write_stats.Kind.qsa)] - first_qsa;
    try testing.expectEqual(e.qsa_segs[4].bytes + e.qsa_segs[5].bytes + e.qsa_history_bytes, wrote);
    const id = e.id;
    tier.deinit();
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-qsa-segs", 0, 128);
    defer tier2.deinit();
    var hist = try tier2.loadQsaHistoryFile(id, 3);
    defer hist.deinit(testing.allocator);
    try testing.expectEqual(@as(c_int, 200), mlx.getShape(hist.layers[2].qsa_pooled)[1]);
    const want = makeArange(s, &[_]c_int{ 1, 200, 8 }, 800.0);
    defer _ = mlx.mlx_array_free(want);
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, want, hist.layers[2].qsa_pooled, false, s));
    var ok: bool = false;
    try mlx.check(mlx.mlx_array_item_bool(&ok, eq));
    try testing.expect(ok);
}

/// Block bytes the content-addressed layer has stored for `kind`.
fn storedData(tier: *DiskTier, kind: write_stats.Kind) u64 {
    return tier.fs.vfs.stats(kind).data_bytes;
}

/// Commits a 3-layer hybrid entry of `rows` tokens (a multiple of 4: no leftover) whose layer 2 holds a pooled bank of one
/// row per 4 tokens, the same numbers at every length.
fn commitPooled(tier: *DiskTier, cache: *const KVCache, tokens: []const u32, rows: c_int, s: mlx.mlx_stream) !void {
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &[_]c_int{ 1, 2, 8 }, 700.0);
    src[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, @divTrunc(rows, 4), 8 }, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]trunk_mod.SSMCheckpoint{try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, @intCast(rows), s)};
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src, s);
    _ = try tier.appendCommit(cache.entries, @intCast(rows), cache.config, tokens[0..@intCast(rows)], false, &cps, s);
}

test "DiskTier row groups: a QSA history rewritten with more rows stores only the groups from the old partial one, a segment cut from its tail too" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    for ([_]bool{ false, true }) |writer| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-groups", 0, 128);
        defer tier.deinit();
        tier.seg_span = 512;
        if (writer) tier.enableBackgroundWriter();
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try fillCache(&cache, s, 3, 1700, 8, 0.0, .float32);
        var tokens: [1700]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
        const row_bytes: u64 = 8 * 4;

        try commitPooled(&tier, &cache, &tokens, 1300, s);
        tier.drainWriter();
        var before = storedData(&tier, .qsa);
        // 1300 -> 1400 tokens, both past two segments: the old tail held tokens [1024, 1280) whole.
        try commitPooled(&tier, &cache, &tokens, 1400, s);
        tier.drainWriter();
        var e = &tier.entries.items[0];
        try testing.expectEqual(@as(usize, 2), e.qsa_segs.len);
        try testing.expectEqual(e.qsa_history_bytes - 64 * row_bytes, storedData(&tier, .qsa) - before);

        before = storedData(&tier, .qsa);
        // 1400 -> 1700: segment 2 is tokens [1024, 1536), of which the old tail held [1024, 1280) whole; its header is
        // the other segments' (equal shapes).
        try commitPooled(&tier, &cache, &tokens, 1700, s);
        tier.drainWriter();
        e = &tier.entries.items[0];
        try testing.expectEqual(@as(usize, 3), e.qsa_segs.len);
        try testing.expectEqual((128 - 64) * row_bytes + e.qsa_history_bytes, storedData(&tier, .qsa) - before);
        try testing.expectEqual(@as(u64, 0), tier.writeErrors());

        var hist = try tier.loadQsaHistoryFile(e.id, 3);
        defer hist.deinit(testing.allocator);
        const want = makeArange(s, &[_]c_int{ 1, 425, 8 }, 800.0);
        defer _ = mlx.mlx_array_free(want);
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, want, hist.layers[2].qsa_pooled, false, s));
        var same = false;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try testing.expect(same);
    }
}

test "DiskTier row groups: the MTP head's pooled bank and history rewritten with more rows store only the groups from the old partial one" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-head-groups", 0, 128);
    defer tier.deinit();
    tier.enableBackgroundWriter();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 800, 8, 0.0, .float32);
    var tokens: [800]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 600, 8, 9.5, .float32);

    var before: u64 = 0;
    for ([_]c_int{ 600, 800 }) |rows| {
        if (rows == 800) try fillCache(&mtp, s, 1, 200, 8, 9.5 + 600 * 8, .float32);
        var head: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
        defer {
            _ = mlx.mlx_array_free(head.conv_state);
            _ = mlx.mlx_array_free(head.ssm_state);
            qwen4_qsa_state.ssmFreeQsaState(&head);
        }
        head.aux_state = try filledArray(&[_]c_int{ 1, trunk_mod.QSA_RING_ROWS, 8 }, 4.25, s);
        head.qsa_pooled = makeArange(s, &[_]c_int{ 1, @divTrunc(rows, 4), 8 }, -5000.0);
        head.qsa_ratio = 4;
        head.qsa_hist_rows = rows;
        var snap = trunk_mod.ssmSnapshot(&head, s);
        defer trunk_mod.ssmSnapshotDeinit(&snap);
        before = storedData(&tier, .spec);
        _ = try tier.appendCommitWithSpec(cache.entries, @intCast(rows), cache.config, tokens[0..@intCast(rows)], false, null, .{
            .entries = mtp.entries,
            .step = mtp.step,
            .config = mtp.config,
            .base_pos = 0,
            .head_aux = &snap,
            .head_pos_base = 0,
        }, s);
        tier.drainWriter();
    }
    const e = &tier.entries.items[0];
    try testing.expectEqual(@as(u32, 800), e.spec_mtp.?.step);
    // The old sidecar held the head's KV positions [0, 512), its pooled rows [0, 128) and its ring whole.
    const kv_rows: u64 = 512 * 2 * 8 * 4;
    const pooled_rows: u64 = 128 * 8 * 4;
    const ring: u64 = @as(u64, @intCast(trunk_mod.QSA_RING_ROWS)) * 8 * 4;
    try testing.expectEqual(e.spec_bytes - kv_rows - pooled_rows - ring, storedData(&tier, .spec) - before);
    try testing.expectEqual(@as(u64, 0), tier.writeErrors());
}

test "DiskTier: a diverging entry keeps the donor's QSA history segments as links and loads them after the donor goes" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-heir", 0, 128);
    defer tier.deinit();
    tier.seg_span = 128;
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520);
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &[_]c_int{ 1, 2, 8 }, 700.0);
    src[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, 150, 8 }, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]trunk_mod.SSMCheckpoint{try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 600, s)};
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, &cps, s);
    const before = tier.stats.snapshot().written[@backingInt(write_stats.Kind.qsa)];
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, &cps, s);
    const heir = &tier.entries.items[1];
    try testing.expectEqual(@as(usize, 4), heir.qsa_segs.len);
    try testing.expectEqual(@as(u32, 4), heir.qsa_segs_inherited);
    try testing.expectEqual(heir.qsa_history_bytes, tier.stats.snapshot().written[@backingInt(write_stats.Kind.qsa)] - before);
    const id = heir.id;
    tier.entries.items[0].last_used = heir.last_used + 1;
    tier.invalidateNewest();
    var hist = try tier.loadQsaHistoryFile(id, 3);
    defer hist.deinit(testing.allocator);
    try testing.expectEqual(@as(c_int, 150), mlx.getShape(hist.layers[2].qsa_pooled)[1]);
}

test "DiskTier: the persisted line counts every byte a commit writes but the manifest and token record" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-wline", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 1024, 8, 0.0, .float32);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 1000, 8, 9.5, .float32);
    var tokens: [1024]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &[_]c_int{ 1, 256, 8 }, 700.0);
    src[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, 256, 8 }, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]trunk_mod.SSMCheckpoint{try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 1024, s)};
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src, s);
    const spec: kd.SpecCommit = .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 };
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &tokens, false, &cps, spec, s);
    const snap = tier.stats.snapshot();
    try testing.expect(snap.written[@backingInt(write_stats.Kind.qsa)] > 0 and snap.written[@backingInt(write_stats.Kind.spec)] > 0);
    try testing.expectEqual(snap.totalWritten() - snap.written[@backingInt(write_stats.Kind.meta)], tier.last_persist_bytes);
}

test "DiskTier write counters: a QSA history rewritten for a longer checkpoint counts its full bytes again, beside the checkpoint files" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-wqsa", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 2048, 8, 0.0, .float32);
    var tokens: [2048]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const aux_shape = [_]c_int{ 1, 256, 8 };
    var short = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&short);
    short[2].aux_state = makeArange(s, &aux_shape, 700.0);
    short[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, 256, 8 }, 800.0);
    short[2].qsa_ratio = 4;
    var first = [_]trunk_mod.SSMCheckpoint{try trunk_mod.captureSsmCheckpoint(testing.allocator, &short, 1024, s)};
    defer for (&first) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&first, &short, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &first, s);
    const qsa_one = tier.entries.items[0].qsa_history_bytes;
    try testing.expect(qsa_one > 0);
    try testing.expectEqual(qsa_one, tier.stats.snapshot().written[@backingInt(write_stats.Kind.qsa)]);

    var long = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&long);
    long[2].aux_state = makeArange(s, &aux_shape, 700.0);
    long[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, 500, 8 }, 800.0);
    long[2].qsa_ratio = 4;
    var second = [_]trunk_mod.SSMCheckpoint{try trunk_mod.captureSsmCheckpoint(testing.allocator, &long, 2000, s)};
    defer for (&second) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&second, &long, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &second, s);
    const e = &tier.entries.items[0];
    try testing.expectEqual(@as(u32, 2000), e.qsa_history_rows);
    try testing.expect(e.qsa_history_bytes > qsa_one);
    const snap = tier.stats.snapshot();
    try testing.expectEqual(qsa_one + e.qsa_history_bytes, snap.written[@backingInt(write_stats.Kind.qsa)]);
    var points: u64 = 0;
    for (e.ssm_bytes) |b| points += b;
    try testing.expectEqual(points, snap.written[@backingInt(write_stats.Kind.ssm)]);
    try testing.expectEqual(@as(u64, 0), snap.failed);
}

test "M-07: cutEntryTo followed by diverged continuation preserves exact QSA row count and content parity" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-m07-cut-diverge", 0, 128);
    var tier_open = true;
    defer if (tier_open) tier.deinit();

    // Branch A: 600 tokens, checkpoints at 256 and 560, QSA pooled bank of 560 rows (140 blocks at ratio 4).
    var cache_a = try KVCache.init(testing.allocator, 3);
    defer cache_a.deinit();
    try fillCache(&cache_a, s, 3, 600, 8, 0.0, .float32);
    var tokens_a: [600]u32 = undefined;
    for (&tokens_a, 0..) |*t, i| t.* = @intCast(i + 7);

    var src_a256 = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src_a256);
    var src_a560 = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src_a560);
    const aux_a_shape = [_]c_int{ 1, 256, 8 };
    const pooled_a_shape = [_]c_int{ 1, 140, 8 };
    src_a560[2].aux_state = makeArange(s, &aux_a_shape, 700.0);
    src_a560[2].qsa_pooled = makeArange(s, &pooled_a_shape, 800.0);
    src_a560[2].qsa_ratio = 4;
    var cps_a = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src_a256, 256, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src_a560, 560, s),
    };
    defer for (&cps_a) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps_a, &src_a560, s);
    // Attach the 256-row trailing .aux ring [304..560) directly onto the persisted checkpoint
    // (captureSsmCheckpoint strips leftover to 0 at multiple-of-4 pos=560) so we prove cutEntryTo drops it.
    cps_a[1].layers[2].aux_state = makeArange(s, &aux_a_shape, 700.0);

    _ = try tier.appendCommit(cache_a.entries, cache_a.step, cache_a.config, &tokens_a, false, &cps_a, s);
    try testing.expectEqual(@as(u32, 560), tier.entries.items[0].qsa_history_rows);
    {
        const qpath = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, tier.entries.items[0].id });
        defer testing.allocator.free(qpath);
        const hq_before = try stAuxPooledBytes(testing.allocator, io, qpath);
        try testing.expectEqual(@as(u64, 256 * 8 * 4), hq_before.aux);
    }

    // Cut entry to 256: stale QSA rows past 256 must NOT survive on disk or in metadata.
    tier.cutEntryTo(0, 256);
    try testing.expectEqual(@as(u32, 256), tier.entries.items[0].kv_len);
    try testing.expectEqual(@as(u32, 256), tier.entries.items[0].qsa_history_rows);
    {
        const qpath = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, tier.entries.items[0].id });
        defer testing.allocator.free(qpath);
        const hq = try stAuxPooledBytes(testing.allocator, io, qpath);
        // 256 / 4 = 64 pooled blocks * 8 dim * 4B f32: zero stale rows past 256 remain on disk!
        try testing.expectEqual(@as(u64, 64 * 8 * 4), hq.pooled);
        // Old .aux held logical [304..560); cutting to 256 <= 304 MUST drop .aux instead of mislabeling [304..560) as [0..256)!
        try testing.expectEqual(@as(u64, 0), hq.aux);
        var loaded_qsa = try loadQsaHistoryFile(&tier, tier.entries.items[0].id, 3);
        defer loaded_qsa.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 256), loaded_qsa.pos);
        try testing.expect(loaded_qsa.layers[2].aux_state.ctx == null);
    }

    // Also prove both arms of persistQsaHistory clamp stale `inherited_rows` to `prefix_rows`:
    // an owned bank claiming 560 rows with `prefix_rows = 256` MUST rewrite when given 512 rows!
    {
        var probe_src = buildHybridEntries(s, 300.0, 700.0);
        defer freeHybridEntries(&probe_src);
        const pooled_512 = [_]c_int{ 1, 128, 8 };
        probe_src[2].aux_state = makeArange(s, &aux_a_shape, 700.0);
        probe_src[2].qsa_pooled = makeArange(s, &pooled_512, 9500.0);
        probe_src[2].qsa_ratio = 4;
        var probe_cps = [_]trunk_mod.SSMCheckpoint{
            try trunk_mod.captureSsmCheckpoint(testing.allocator, &probe_src, 512, s),
        };
        defer for (&probe_cps) |*cp| cp.deinit(testing.allocator);
        try qwen4_qsa_state.attachQsaHistoryToLatest(&probe_cps, &probe_src, s);
        const probe_dir = try std.fmt.allocPrint(testing.allocator, "{s}/e99", .{tier.root});
        defer testing.allocator.free(probe_dir);
        try tier.fs.mkdirp(probe_dir);
        for ([_]bool{ false, true }) |is_inh| {
            const res = try persistQsaHistory(&tier, probe_dir, &probe_cps, is_inh, 560, 4096, true, 256, s, .{ .id = 99 });
            defer testing.allocator.free(res.segs);
            try testing.expect(!res.inherited);
            try testing.expectEqual(@as(u32, 512), res.rows);
            try testing.expect(res.written > 0);
        }
        tier.fs.deleteTree(probe_dir);
    }

    // Branch B: diverges after 256 (`tokens_b[0..256] == tokens_a[0..256]`, `tokens_b[256..600]` distinct),
    // committing checkpoints at 256 and 512 (512 < 560 triggers the owned-file `rows <= inherited_rows` bug!).
    var cache_b = try KVCache.init(testing.allocator, 3);
    defer cache_b.deinit();
    try fillCache(&cache_b, s, 3, 600, 8, 1000.0, .float32);
    var tokens_b: [600]u32 = undefined;
    @memcpy(tokens_b[0..256], tokens_a[0..256]);
    for (tokens_b[256..], 256..) |*t, i| t.* = @intCast(50_000 + i);

    var src_b512 = buildHybridEntries(s, 300.0, 700.0);
    defer freeHybridEntries(&src_b512);
    const pooled_b_shape = [_]c_int{ 1, 128, 8 }; // 512 / 4 = 128 blocks
    src_b512[2].aux_state = makeArange(s, &aux_a_shape, 700.0);
    // Distinct branch B pooled values (`9000.0 + idx`) so stale branch A rows (`800.0 + idx`) fail loudly!
    src_b512[2].qsa_pooled = makeArange(s, &pooled_b_shape, 9000.0);
    src_b512[2].qsa_ratio = 4;
    var cps_b = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src_a256, 256, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src_b512, 512, s),
    };
    defer for (&cps_b) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps_b, &src_b512, s);

    _ = try tier.appendCommit(cache_b.entries, cache_b.step, cache_b.config, &tokens_b, false, &cps_b, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(@as(u32, 512), tier.entries.items[0].qsa_history_rows);

    // Reload from disk after restart and verify exact QSA row count and branch B pooled content parity!
    tier.deinit();
    tier_open = false;
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-m07-cut-diverge", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    try testing.expectEqual(@as(u32, 512), tier2.entries.items[0].qsa_history_rows);

    var cache_out = try KVCache.init(testing.allocator, 3);
    defer cache_out.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectEqual(@as(u32, 512), try tier2.restoreIntoHybrid(&cache_out, &dst, 0, 512, s));
    try testing.expectEqual(@as(c_int, 512), dst[2].qsa_hist_rows);
    // Block 64 (first pooled block past the 256 cut, element offset 64*8 = 512) must hold branch B's value, never stale branch A's!
    try testing.expectEqual(@as(f32, 9000.0 + 64.0 * 8.0), ssmArrVal(dst[2].qsa_pooled, 64 * 8, s));
    try testing.expectEqual(@as(f32, 9000.0 + 127.0 * 8.0), ssmArrVal(dst[2].qsa_pooled, 127 * 8, s));
}

test "M-07: segmented QSA history trims across segment boundary on cutEntryTo and diverges cleanly" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-m07-seg-cut", 0, 128);
    var tier_open = true;
    defer if (tier_open) tier.deinit();
    tier.seg_span = 256;

    // Branch A: 600 tokens, checkpoints at 384 and 560, seg_span=256 -> q00000 [0..256), q00001 [256..512), qsa [512..560).
    var cache_a = try KVCache.init(testing.allocator, 3);
    defer cache_a.deinit();
    try fillCache(&cache_a, s, 3, 600, 8, 0.0, .float32);
    var tokens_a: [600]u32 = undefined;
    for (&tokens_a, 0..) |*t, i| t.* = @intCast(i + 11);

    var src_a384 = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src_a384);
    var src_a560 = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src_a560);
    const aux_shape = [_]c_int{ 1, 256, 8 };
    src_a560[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src_a560[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, 140, 8 }, 800.0);
    src_a560[2].qsa_ratio = 4;
    var cps_a = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src_a384, 384, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src_a560, 560, s),
    };
    defer for (&cps_a) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps_a, &src_a560, s);
    cps_a[1].layers[2].aux_state = makeArange(s, &aux_shape, 700.0); // logical [304..560)

    _ = try tier.appendCommit(cache_a.entries, cache_a.step, cache_a.config, &tokens_a, false, &cps_a, s);
    try testing.expectEqual(@as(usize, 2), tier.entries.items[0].qsa_segs.len);
    try testing.expectEqual(@as(u32, 560), tier.entries.items[0].qsa_history_rows);
    {
        const qpath = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, tier.entries.items[0].id });
        defer testing.allocator.free(qpath);
        const hq_before = try stAuxPooledBytes(testing.allocator, io, qpath);
        try testing.expectEqual(@as(u64, 256 * 8 * 4), hq_before.aux);
    }

    // Cut to 384: keeps q00000 [0..256), slices q00001 [256..384) into qsa.safetensors, slices .aux [304..384), drops q00001!
    tier.cutEntryTo(0, 384);
    try testing.expectEqual(@as(usize, 1), tier.entries.items[0].qsa_segs.len);
    try testing.expectEqual(@as(u32, 384), tier.entries.items[0].qsa_history_rows);
    {
        var loaded_mid = try loadQsaHistoryFile(&tier, tier.entries.items[0].id, 3);
        defer loaded_mid.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 384), loaded_mid.pos);
        // .aux anchored at 560 - 256 = 304: cutting to 384 keeps exact 80 rows [304..384).
        try testing.expect(loaded_mid.layers[2].aux_state.ctx != null);
        try testing.expectEqual(@as(c_int, 80), mlx.getShape(loaded_mid.layers[2].aux_state)[1]);
        try testing.expectEqual(@as(f32, 700.0 + 79.0 * 8.0), ssmArrVal(loaded_mid.layers[2].aux_state, 79 * 8, s));
    }

    // Restore immediately at 384: exact prefix blocks [0..96) from branch A survive intact!
    {
        var c_mid = try KVCache.init(testing.allocator, 3);
        defer c_mid.deinit();
        var dst_mid: [3]SSMCacheEntry = .{
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        };
        defer freeHybridEntries(&dst_mid);
        try testing.expectEqual(@as(u32, 384), try tier.restoreIntoHybrid(&c_mid, &dst_mid, 0, 384, s));
        try testing.expectEqual(@as(c_int, 384), dst_mid[2].qsa_hist_rows);
        try testing.expectEqual(@as(f32, 800.0 + 95.0 * 8.0), ssmArrVal(dst_mid[2].qsa_pooled, 95 * 8, s));
    }

    // Diverge after 384 with branch B (512 rows < original 560): exact branch B parity after restart!
    var cache_b = try KVCache.init(testing.allocator, 3);
    defer cache_b.deinit();
    try fillCache(&cache_b, s, 3, 600, 8, 2000.0, .float32);
    var tokens_b: [600]u32 = undefined;
    @memcpy(tokens_b[0..384], tokens_a[0..384]);
    for (tokens_b[384..], 384..) |*t, i| t.* = @intCast(60_000 + i);

    var src_b512 = buildHybridEntries(s, 300.0, 700.0);
    defer freeHybridEntries(&src_b512);
    src_b512[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src_b512[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, 128, 8 }, 9000.0);
    src_b512[2].qsa_ratio = 4;
    var cps_b = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src_a384, 384, s),
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src_b512, 512, s),
    };
    defer for (&cps_b) |*cp| cp.deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps_b, &src_b512, s);

    _ = try tier.appendCommit(cache_b.entries, cache_b.step, cache_b.config, &tokens_b, false, &cps_b, s);
    tier.deinit();
    tier_open = false;

    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-m07-seg-cut", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(u32, 512), tier2.entries.items[0].qsa_history_rows);
    var c_out = try KVCache.init(testing.allocator, 3);
    defer c_out.deinit();
    var dst_out: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst_out);
    try testing.expectEqual(@as(u32, 512), try tier2.restoreIntoHybrid(&c_out, &dst_out, 0, 512, s));
    try testing.expectEqual(@as(c_int, 512), dst_out[2].qsa_hist_rows);
    try testing.expectEqual(@as(f32, 9000.0 + 96.0 * 8.0), ssmArrVal(dst_out[2].qsa_pooled, 96 * 8, s));
    try testing.expectEqual(@as(f32, 9000.0 + 127.0 * 8.0), ssmArrVal(dst_out[2].qsa_pooled, 127 * 8, s));
}

test "M-07: cutEntryTo and loadQsaHistoryFile anchor .aux at old_qsa_rows (omit stale tail, slice overlap, retain .pooled)" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 23);

    var src256 = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src256);
    var src560 = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src560);
    src560[2].aux_state = makeArange(s, &[_]c_int{ 1, 256, 8 }, 700.0); // logical [304..560)
    src560[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, 140, 8 }, 800.0); // logical [0..560)
    src560[2].qsa_ratio = 4;

    // Case 1: seg_span = 256, qsa_rows = 560, .aux = [304..560); cut to 532 > 304 -> exact 228 rows [304..532).
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-m07-aux-532", 0, 128);
        defer tier.deinit();
        tier.seg_span = 256;
        var cps = [_]trunk_mod.SSMCheckpoint{
            try trunk_mod.captureSsmCheckpoint(testing.allocator, &src256, 256, s),
            try trunk_mod.captureSsmCheckpoint(testing.allocator, &src560, 560, s),
        };
        defer for (&cps) |*cp| cp.deinit(testing.allocator);
        try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src560, s);
        cps[1].layers[2].aux_state = makeArange(s, &[_]c_int{ 1, 256, 8 }, 700.0); // logical [304..560)
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        try testing.expectEqual(@as(usize, 2), tier.entries.items[0].qsa_segs.len);
        {
            const qpath = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, tier.entries.items[0].id });
            defer testing.allocator.free(qpath);
            const hq_before = try stAuxPooledBytes(testing.allocator, io, qpath);
            try testing.expectEqual(@as(u64, 256 * 8 * 4), hq_before.aux);
        }

        tier.cutEntryTo(0, 532);
        try testing.expectEqual(@as(usize, 2), tier.entries.items[0].qsa_segs.len);
        try testing.expectEqual(@as(u32, 532), tier.entries.items[0].qsa_history_rows);

        var loaded = try loadQsaHistoryFile(&tier, tier.entries.items[0].id, 3);
        defer loaded.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 532), loaded.pos);
        try testing.expectEqual(@as(c_int, 532), loaded.layers[2].qsa_rows);
        try testing.expectEqual(@as(c_int, 133), mlx.getShape(loaded.layers[2].qsa_pooled)[1]);
        try testing.expect(loaded.layers[2].aux_state.ctx != null);
        try testing.expectEqual(@as(c_int, 228), mlx.getShape(loaded.layers[2].aux_state)[1]);
        // Physical row 227 is logical row 531 (304 + 227): exact value match!
        try testing.expectEqual(@as(f32, 700.0 + 227.0 * 8.0), ssmArrVal(loaded.layers[2].aux_state, 227 * 8, s));
        // Mid-block leftover at pos = 531 (531 % 4 == 3) reads logical [528, 529, 530].
        const left = try qwen4_qsa_state.qsaLeftoverAt(loaded.layers[2].aux_state, loaded.layers[2].qsa_rows, 531, 4, s);
        defer if (left.ctx != null) {
            _ = mlx.mlx_array_free(left);
        };
        try testing.expect(left.ctx != null);
        try testing.expectEqual(@as(c_int, 3), mlx.getShape(left)[1]);
        try testing.expectEqual(@as(f32, 700.0 + (528.0 - 304.0) * 8.0), ssmArrVal(left, 0, s));
        try testing.expectEqual(@as(f32, 700.0 + (530.0 - 304.0) * 8.0), ssmArrVal(left, 2 * 8, s));
    }

    // Case 2: non-multiple-of-4 checkpoint (qsa_rows = 562, .aux = [1, 2, 8] = [560, 561]);
    // cutting to 256 omits .aux while preserving the valid 64-block .pooled bank.
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-m07-aux-562", 0, 128);
        defer tier.deinit();
        var src562 = buildHybridEntries(s, 200.0, 600.0);
        defer freeHybridEntries(&src562);
        src562[2].aux_state = makeArange(s, &[_]c_int{ 1, 2, 8 }, 777.0); // logical [560, 561]
        src562[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, 140, 8 }, 800.0);
        src562[2].qsa_hist_rows = 562;
        src562[2].qsa_ratio = 4;
        var cps = [_]trunk_mod.SSMCheckpoint{
            try trunk_mod.captureSsmCheckpoint(testing.allocator, &src256, 256, s),
            try trunk_mod.captureSsmCheckpoint(testing.allocator, &src562, 562, s),
        };
        defer for (&cps) |*cp| cp.deinit(testing.allocator);
        try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src562, s);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        try testing.expectEqual(@as(u32, 562), tier.entries.items[0].qsa_history_rows);
        const qpath = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, tier.entries.items[0].id });
        defer testing.allocator.free(qpath);
        const hq_before = try stAuxPooledBytes(testing.allocator, io, qpath);
        try testing.expectEqual(@as(u64, 2 * 8 * 4), hq_before.aux);

        tier.cutEntryTo(0, 256);
        try testing.expectEqual(@as(u32, 256), tier.entries.items[0].qsa_history_rows);
        const hq = try stAuxPooledBytes(testing.allocator, io, qpath);
        try testing.expectEqual(@as(u64, 0), hq.aux);
        try testing.expectEqual(@as(u64, 64 * 8 * 4), hq.pooled);
        var loaded = try loadQsaHistoryFile(&tier, tier.entries.items[0].id, 3);
        defer loaded.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 256), loaded.pos);
        try testing.expect(loaded.layers[2].aux_state.ctx == null);
        try testing.expectEqual(@as(c_int, 64), mlx.getShape(loaded.layers[2].qsa_pooled)[1]);
        try testing.expectEqual(@as(f32, 800.0 + 63.0 * 8.0), ssmArrVal(loaded.layers[2].qsa_pooled, 63 * 8, s));
        // Mid-block query at pos = 255 fails closed (null) instead of returning stale tail rows!
        const left = try qwen4_qsa_state.qsaLeftoverAt(loaded.layers[2].aux_state, loaded.layers[2].qsa_rows, 255, 4, s);
        try testing.expect(left.ctx == null);
    }

    // Case 3: loadQsaHistoryFile clamp when on-disk file has orig_rows (560) > entry.qsa_history_rows
    // (e.g. donor-inherited file clamped to shared prefix or pre-fix file clamped on loadEntry).
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-m07-load-clamp", 0, 128);
        defer tier.deinit();
        var cps = [_]trunk_mod.SSMCheckpoint{
            try trunk_mod.captureSsmCheckpoint(testing.allocator, &src256, 256, s),
            try trunk_mod.captureSsmCheckpoint(testing.allocator, &src560, 560, s),
        };
        defer for (&cps) |*cp| cp.deinit(testing.allocator);
        try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src560, s);
        cps[1].layers[2].aux_state = makeArange(s, &[_]c_int{ 1, 256, 8 }, 700.0); // logical [304..560)
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        const id = tier.entries.items[0].id;
        {
            const qpath = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, id });
            defer testing.allocator.free(qpath);
            const hq_before = try stAuxPooledBytes(testing.allocator, io, qpath);
            try testing.expectEqual(@as(u64, 256 * 8 * 4), hq_before.aux);
        }

        // Clamp to 256 <= old_ring_start (304): .aux must be dropped, .pooled trimmed to 64 blocks.
        tier.entries.items[0].qsa_history_rows = 256;
        {
            var loaded = try loadQsaHistoryFile(&tier, id, 3);
            defer loaded.deinit(testing.allocator);
            try testing.expectEqual(@as(usize, 256), loaded.pos);
            try testing.expectEqual(@as(c_int, 256), loaded.layers[2].qsa_rows);
            try testing.expect(loaded.layers[2].aux_state.ctx == null);
            try testing.expectEqual(@as(c_int, 64), mlx.getShape(loaded.layers[2].qsa_pooled)[1]);
        }

        // Clamp to 532 > old_ring_start (304): .aux sliced to 228 rows [304..532), .pooled trimmed to 133 blocks.
        tier.entries.items[0].qsa_history_rows = 532;
        {
            var loaded = try loadQsaHistoryFile(&tier, id, 3);
            defer loaded.deinit(testing.allocator);
            try testing.expectEqual(@as(usize, 532), loaded.pos);
            try testing.expectEqual(@as(c_int, 532), loaded.layers[2].qsa_rows);
            try testing.expect(loaded.layers[2].aux_state.ctx != null);
            try testing.expectEqual(@as(c_int, 228), mlx.getShape(loaded.layers[2].aux_state)[1]);
            try testing.expectEqual(@as(f32, 700.0 + 227.0 * 8.0), ssmArrVal(loaded.layers[2].aux_state, 227 * 8, s));
            try testing.expectEqual(@as(c_int, 133), mlx.getShape(loaded.layers[2].qsa_pooled)[1]);
        }
    }
}

test "qsa.safetensors metadata: loadQsaHistoryFile rejects corrupt qsa_ratio and qsa_rows (including segmented path)" {
    // 1. Direct `qsaMetaInt` boundary checks: non-positive ratio, > c_int max, negative rows, non-numeric.
    try testing.expectEqual(@as(?c_int, null), try qsaMetaInt(null, 1));
    try testing.expectEqual(@as(?c_int, 4), try qsaMetaInt("4", 1));
    try testing.expectEqual(@as(?c_int, 0), try qsaMetaInt("0", 0));
    try testing.expectEqual(@as(?c_int, 16), try qsaMetaInt("16", 0));
    try expectError(error.DiskCacheCorruptSsm, qsaMetaInt("0", 1));
    try expectError(error.DiskCacheCorruptSsm, qsaMetaInt("-4", 1));
    try expectError(error.DiskCacheCorruptSsm, qsaMetaInt("2147483648", 1));
    try expectError(error.DiskCacheCorruptSsm, qsaMetaInt("-1", 0));
    try expectError(error.DiskCacheCorruptSsm, qsaMetaInt("x", 0));

    // 2. End-to-end `loadQsaHistoryFile` on both segmented and unsegmented entries.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-meta-corrupt", 0, 128);
    defer tier.deinit();

    const pooled = try filledArray(&[_]c_int{ 1, 4, 8 }, 1.0, s);
    defer _ = mlx.mlx_array_free(pooled);
    const key = try testing.allocator.dupe(u8, "l2.pooled");
    defer testing.allocator.free(key);
    var tensors = [_]NamedTensor{.{ .key = key, .arr = pooled }};

    // Segmented path (`e.qsa_segs.len > 0` with `q00000.safetensors` removed): corrupt `qsa_ratio`
    // (including `> maxInt(c_int)`) must return `DiskCacheCorruptSsm` before `joinSegments` runs
    // (which would return `DiskCacheQsaHistoryGap` on the missing segment).
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 31);
    var src = buildHybridEntries(s, 100.0, 200.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &[_]c_int{ 1, 256, 8 }, 300.0);
    src[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, 140, 8 }, 400.0);
    src[2].qsa_ratio = 4;
    var cps = [_]trunk_mod.SSMCheckpoint{
        try trunk_mod.captureSsmCheckpoint(testing.allocator, &src, 560, s),
    };
    defer cps[0].deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &src, s);
    tier.seg_span = 256;
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
    try testing.expect(tier.entries.items[0].qsa_segs.len > 0);
    const seg_id = tier.entries.items[0].id;
    const seg0_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/q00000.safetensors", .{ tier.root, seg_id });
    defer testing.allocator.free(seg0_path);
    tier.fs.deleteFile(seg0_path);

    const seg_corrupt = [_][2]MetaPair{
        .{ .{ .key = "qsa_ratio", .value = "0" }, .{ .key = "qsa_rows", .value = "560" } },
        .{ .{ .key = "qsa_ratio", .value = "-4" }, .{ .key = "qsa_rows", .value = "560" } },
        .{ .{ .key = "qsa_ratio", .value = "2147483648" }, .{ .key = "qsa_rows", .value = "560" } },
        .{ .{ .key = "qsa_ratio", .value = "x" }, .{ .key = "qsa_rows", .value = "560" } },
    };
    for (seg_corrupt) |meta| {
        const qpath = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, seg_id });
        _ = try tier.saveSync(qpath, &tensors, &meta, .qsa, s);
        try expectError(error.DiskCacheCorruptSsm, loadQsaHistoryFile(&tier, seg_id, 3));
    }
    // Control: valid ratio reaches `joinSegments` and fails with `DiskCacheQsaHistoryGap` on the missing segment.
    {
        const qpath = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, seg_id });
        const valid_meta = [_]MetaPair{ .{ .key = "qsa_ratio", .value = "4" }, .{ .key = "qsa_rows", .value = "560" } };
        _ = try tier.saveSync(qpath, &tensors, &valid_meta, .qsa, s);
        try expectError(error.DiskCacheQsaHistoryGap, loadQsaHistoryFile(&tier, seg_id, 3));
    }

    // Unsegmented path (`id = 99`, absent from `tier.entries`): rejects corrupt `qsa_ratio` and `qsa_rows`.
    const dir99 = try std.fmt.allocPrint(testing.allocator, "{s}/e99", .{tier.root});
    defer testing.allocator.free(dir99);
    try tier.fs.mkdirp(dir99);
    const unseg_corrupt = [_][2]MetaPair{
        .{ .{ .key = "qsa_ratio", .value = "0" }, .{ .key = "qsa_rows", .value = "16" } },
        .{ .{ .key = "qsa_ratio", .value = "-4" }, .{ .key = "qsa_rows", .value = "16" } },
        .{ .{ .key = "qsa_ratio", .value = "2147483648" }, .{ .key = "qsa_rows", .value = "16" } },
        .{ .{ .key = "qsa_ratio", .value = "4" }, .{ .key = "qsa_rows", .value = "-1" } },
        .{ .{ .key = "qsa_ratio", .value = "4" }, .{ .key = "qsa_rows", .value = "x" } },
    };
    for (unseg_corrupt) |meta| {
        const qpath = try std.fmt.allocPrint(testing.allocator, "{s}/e99/qsa.safetensors", .{tier.root});
        _ = try tier.saveSync(qpath, &tensors, &meta, .qsa, s);
        try expectError(error.DiskCacheCorruptSsm, loadQsaHistoryFile(&tier, 99, 3));
    }
    // Control: valid metadata loads cleanly.
    {
        const qpath = try std.fmt.allocPrint(testing.allocator, "{s}/e99/qsa.safetensors", .{tier.root});
        const valid_meta = [_]MetaPair{ .{ .key = "qsa_ratio", .value = "4" }, .{ .key = "qsa_rows", .value = "16" } };
        _ = try tier.saveSync(qpath, &tensors, &valid_meta, .qsa, s);
        var loaded = try loadQsaHistoryFile(&tier, 99, 3);
        defer loaded.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 16), loaded.pos);
        try testing.expectEqual(@as(c_int, 4), loaded.layers[2].qsa_ratio);
    }
}

fn expectSlicePrefixEq(want_full: mlx.mlx_array, got: mlx.mlx_array, pos: c_int, s: mlx.mlx_stream) !void {
    const gsh = mlx.getShape(got);
    var want = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want);
    try mlx.check(mlx.mlx_slice(&want, want_full, &.{ 0, 0, 0, 0 }, 4, &.{ 1, gsh[1], pos, gsh[3] }, 4, &.{ 1, 1, 1, 1 }, 4, s));
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, want, got, false, s));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    try testing.expect(same);
}

fn expectExtraKvExact(
    want_le: *const qwen4_qsa_state.LoopLayerExtra,
    got_le: *const qwen4_qsa_state.LoopLayerExtra,
    pass_idx: usize,
    pos: usize,
    kv_cfg: kv_quant.KVQuantConfig,
    s: mlx.mlx_stream,
) !void {
    const ge = &got_le.extra_kv.?.entries[pass_idx];
    const we = &want_le.extra_kv.?.entries[pass_idx];
    try testing.expectEqual(pos, ge.offset);
    const pos_ci: c_int = @intCast(pos);
    try expectSlicePrefixEq(we.keys.array, ge.keys.array, pos_ci, s);
    try expectSlicePrefixEq(we.values.array, ge.values.array, pos_ci, s);
    if (kv_cfg.scheme != .off) {
        try expectSlicePrefixEq(we.keys_scales.array, ge.keys_scales.array, pos_ci, s);
        try expectSlicePrefixEq(we.values_scales.array, ge.values_scales.array, pos_ci, s);
        if (kv_cfg.hasBiases()) {
            try expectSlicePrefixEq(we.keys_biases.array, ge.keys_biases.array, pos_ci, s);
            try expectSlicePrefixEq(we.values_biases.array, ge.values_biases.array, pos_ci, s);
        }
    }
}

fn fillLoopExtraQsaFixture(
    live: *[3]SSMCacheEntry,
    kv_cfg: kv_quant.KVQuantConfig,
    extra_n: usize,
    total_len: usize,
    seed_scale: f32,
    s: mlx.mlx_stream,
) !*qwen4_qsa_state.LoopLayerExtra {
    live[2].qsa_ratio = 4;
    const le = try qwen4_qsa_state.ensureLoopLayerExtra(&live[2], testing.allocator, extra_n, kv_cfg);
    le.extra_kv.?.bound(total_len);
    for (0..le.extra_kv.?.entries.len) |ei| {
        const pass_off: f32 = seed_scale * @as(f32, @floatFromInt(ei + 1));
        const k_f32 = makeArange(s, &[_]c_int{ 1, 2, @intCast(total_len), 64 }, pass_off);
        defer _ = mlx.mlx_array_free(k_f32);
        var k_full = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_full);
        try mlx.check(mlx.mlx_astype(&k_full, k_f32, .bfloat16, s));
        const v_f32 = makeArange(s, &[_]c_int{ 1, 2, @intCast(total_len), 64 }, pass_off * 100.0);
        defer _ = mlx.mlx_array_free(v_f32);
        var v_full = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_full);
        try mlx.check(mlx.mlx_astype(&v_full, v_f32, .bfloat16, s));
        var vw = try le.extra_kv.?.update(@intCast(ei), k_full, v_full, s, 0);
        vw.deinit();
    }
    live[2].aux_state = try filledArray(&[_]c_int{ 1, 4, 8 }, 3.0, s);
    live[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, @divTrunc(@as(c_int, @intCast(total_len)), 4), 8 }, 800.0);
    live[2].qsa_hist_rows = @intCast(total_len);
    for (le.extra_ssm, 0..) |*xs, ei| {
        xs.qsa_ratio = 4;
        xs.qsa_hist_rows = @intCast(total_len);
        xs.aux_state = try filledArray(&[_]c_int{ 1, 4, 8 }, 33.0 + @as(f32, @floatFromInt(ei)), s);
        xs.qsa_pooled = makeArange(s, &[_]c_int{ 1, @divTrunc(@as(c_int, @intCast(total_len)), 4), 8 }, 900.0 + @as(f32, @floatFromInt(ei * 10)));
    }
    return le;
}

test "DiskTier: loop extra-pass QSA KV is stored once in segmented qsa files (O(1) per s* point, O(N) on SSD) for BF16 and KV8" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const ssm_cache = @import("../ssm_cache.zig");

    for ([_]kv_quant.KVQuantConfig{
        .engine_default,
        .{ .scheme = .off, .bits = 8, .group_size = 64 },
        .{ .scheme = .affine, .bits = 8, .group_size = 64 },
    }) |kv_cfg| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-loop-qsa-o1", 0, 128);
        defer tier.deinit();
        tier.seg_span = 256;
        tier.ssd_first = true;
        tier.ssm_max_per_entry = kd.SSM_DISK_MAX_PER_ENTRY;
        tier.armTestSpace(256 << 30, 1 << 40);

        const total_len: usize = 1024;
        var cache = try KVCache.initWithConfig(testing.allocator, 3, kv_cfg);
        defer cache.deinit();
        try fillCache(&cache, s, 3, total_len, 64, 0.0, .bfloat16);
        var tokens: [total_len]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 17);

        // Build live SSM entries: layer 0 = linear GDN, layer 1 = conv-only, layer 2 = loop core QSA (E=1 extra pass).
        var live = buildHybridEntries(s, 100.0, 500.0);
        defer {
            qwen4_qsa_state.ssmFreeQsaState(&live[2]);
            freeHybridEntries(&live);
        }
        const le = try fillLoopExtraQsaFixture(&live, kv_cfg, 1, total_len, 1.0, s);

        // Capture checkpoints at seg_span (256), non-seg_span-multiple (384), 512, and newest (768), then commit [0..768).
        var cps1 = [_]trunk_mod.SSMCheckpoint{
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 256, s, &qwen4_qsa_state.ssm_hooks),
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 384, s, &qwen4_qsa_state.ssm_hooks),
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 512, s, &qwen4_qsa_state.ssm_hooks),
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 768, s, &qwen4_qsa_state.ssm_hooks),
        };
        defer for (&cps1) |*cp| cp.deinit(testing.allocator);
        for (&cps1) |*cp| try qwen4_qsa_state.attachLoopExtraToCheckpoint(cp, &live, s);
        // Normalize `aux_state` to null on grid-aligned interior checkpoints like prefill does.
        for (cps1[0..3]) |*cp| {
            if (cp.layers[2].aux_state.ctx != null) {
                _ = mlx.mlx_array_free(cp.layers[2].aux_state);
                cp.layers[2].aux_state = .{ .ctx = null };
            }
        }
        try qwen4_qsa_state.attachQsaHistoryToLatest(&cps1, &live, s);

        _ = try tier.appendCommit(cache.entries, 768, cache.config, tokens[0..768], false, &cps1, s);
        const e = &tier.entries.items[0];
        try testing.expectEqual(@as(usize, 4), e.ssm_bytes.len);
        // Every s<pos>.safetensors must stay O(1) — equal size across 256, 384, 512, 768.
        try testing.expectEqual(e.ssm_bytes[0], e.ssm_bytes[1]);
        try testing.expectEqual(e.ssm_bytes[1], e.ssm_bytes[2]);
        try testing.expectEqual(e.ssm_bytes[2], e.ssm_bytes[3]);
        try testing.expect(e.qsa_segs.len >= 2);

        // Verify exact extra-pass K/V (plus KV8 scales/biases) at interior 256, non-seg_span 384, and newest 768.
        for ([_]u32{ 256, 384, 768 }) |pos| {
            var rcache = try KVCache.initWithConfig(testing.allocator, 3, kv_cfg);
            defer rcache.deinit();
            var rdst: [3]SSMCacheEntry = .{
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            };
            defer {
                qwen4_qsa_state.ssmFreeQsaState(&rdst[2]);
                freeHybridEntries(&rdst);
            }
            try testing.expectEqual(pos, try tier.restoreIntoHybrid(&rcache, &rdst, 0, pos, s));
            const dst_le = try qwen4_qsa_state.ensureLoopLayerExtra(&rdst[2], testing.allocator, 1, kv_cfg);
            try qwen4_qsa_state.unpackPendingLoopExtra(&rdst[2], s);
            try expectExtraKvExact(le, dst_le, 0, pos, kv_cfg, s);
        }

        // Multi-commit append/resume: extend [0..768) -> [0..1024), adding segments and restoring at 1024.
        var cps2 = [_]trunk_mod.SSMCheckpoint{
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 1024, s, &qwen4_qsa_state.ssm_hooks),
        };
        defer cps2[0].deinit(testing.allocator);
        try qwen4_qsa_state.attachLoopExtraToCheckpoint(&cps2[0], &live, s);
        try qwen4_qsa_state.attachQsaHistoryToLatest(&cps2, &live, s);
        _ = try tier.appendCommit(cache.entries, 1024, cache.config, &tokens, false, &cps2, s);
        try testing.expect(tier.entries.items[0].qsa_segs.len >= 3);
        try testing.expect(tier.entries.items[0].ssm_bytes[4] <= tier.entries.items[0].ssm_bytes[0] + 64);
        {
            var rcache1024 = try KVCache.initWithConfig(testing.allocator, 3, kv_cfg);
            defer rcache1024.deinit();
            var rdst1024: [3]SSMCacheEntry = .{
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            };
            defer {
                qwen4_qsa_state.ssmFreeQsaState(&rdst1024[2]);
                freeHybridEntries(&rdst1024);
            }
            try testing.expectEqual(@as(u32, 1024), try tier.restoreIntoHybrid(&rcache1024, &rdst1024, 0, 1024, s));
            const dst_le1024 = try qwen4_qsa_state.ensureLoopLayerExtra(&rdst1024[2], testing.allocator, 1, kv_cfg);
            try qwen4_qsa_state.unpackPendingLoopExtra(&rdst1024[2], s);
            try expectExtraKvExact(le, dst_le1024, 0, 1024, kv_cfg, s);
        }

        // Held-point cap: a tight held_cap above O(1) point size (well below full extra_kv size) must still hold without HeldPointOverCap.
        tier.enableBackgroundWriter();
        tier.hold_stride = 128;
        const hold_cap = tier.entries.items[0].ssm_bytes[0] + 4096;
        tier.held_cap = hold_cap;
        tier.held_cap_for_test = hold_cap;
        var cp_hold = try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 700, s, &qwen4_qsa_state.ssm_hooks);
        defer cp_hold.deinit(testing.allocator);
        try qwen4_qsa_state.attachLoopExtraToCheckpoint(&cp_hold, &live, s);
        const dir_rel = try std.fmt.allocPrint(testing.allocator, "fp-loop-qsa-o1/e{d}", .{tier.entries.items[0].id});
        defer testing.allocator.free(dir_rel);
        try testing.expect((try tier.holdPoint(tier.entries.items[0].id, dir_rel, &cp_hold, s)) <= hold_cap);
    }
}

test "DiskTier: loop extra-pass QSA KV edge cases (E=2 clamped donor, bank-less clobber guard, partial corruption, legacy point fallback)" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const ssm_cache = @import("../ssm_cache.zig");
    const kv_cfg: kv_quant.KVQuantConfig = .{ .scheme = .affine, .bits = 8, .group_size = 64 };

    // (a) + (b) + (c): E=2 (--loop-depth 3) + KV8 clamped donor-inherited qsa.safetensors, bank-less overwrite guard, and partial xk/xv/xks corruption.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-loop-qsa-edge", 0, 128);
        defer tier.deinit();
        tier.seg_span = 256;
        tier.ssd_first = true;
        tier.ssm_max_per_entry = kd.SSM_DISK_MAX_PER_ENTRY;
        tier.armTestSpace(256 << 30, 1 << 40);

        const total_len: usize = 768;
        var cache = try KVCache.initWithConfig(testing.allocator, 3, kv_cfg);
        defer cache.deinit();
        try fillCache(&cache, s, 3, total_len, 64, 0.0, .bfloat16);
        var donor_tokens: [total_len]u32 = undefined;
        for (&donor_tokens, 0..) |*t, i| t.* = @intCast(i + 101);
        var heir_tokens: [600]u32 = undefined;
        @memcpy(heir_tokens[0..512], donor_tokens[0..512]);
        for (heir_tokens[512..], 0..) |*t, i| t.* = @intCast(i + 9001);

        var live = buildHybridEntries(s, 100.0, 500.0);
        defer {
            qwen4_qsa_state.ssmFreeQsaState(&live[2]);
            freeHybridEntries(&live);
        }
        const le = try fillLoopExtraQsaFixture(&live, kv_cfg, 2, total_len, 1.0, s);

        // Commit donor [0..768) with E=2 extra passes and checkpoints at 256 and 768.
        var donor_cps = [_]trunk_mod.SSMCheckpoint{
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 256, s, &qwen4_qsa_state.ssm_hooks),
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 768, s, &qwen4_qsa_state.ssm_hooks),
        };
        defer for (&donor_cps) |*cp| cp.deinit(testing.allocator);
        for (&donor_cps) |*cp| try qwen4_qsa_state.attachLoopExtraToCheckpoint(cp, &live, s);
        if (donor_cps[0].layers[2].aux_state.ctx != null) {
            _ = mlx.mlx_array_free(donor_cps[0].layers[2].aux_state);
            donor_cps[0].layers[2].aux_state = .{ .ctx = null };
        }
        try qwen4_qsa_state.attachQsaHistoryToLatest(&donor_cps, &live, s);
        _ = try tier.appendCommit(cache.entries, 768, cache.config, &donor_tokens, false, &donor_cps, s);

        // (a) Heir shares [0..512) prefix with donor, then diverges: links donor's 768-row qsa.safetensors clamped at 512 (`entry_max_rows < orig_rows`).
        var heir_cps = [_]trunk_mod.SSMCheckpoint{
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 320, s, &qwen4_qsa_state.ssm_hooks),
        };
        defer heir_cps[0].deinit(testing.allocator);
        try qwen4_qsa_state.attachLoopExtraToCheckpoint(&heir_cps[0], &live, s);
        if (heir_cps[0].layers[2].aux_state.ctx != null) {
            _ = mlx.mlx_array_free(heir_cps[0].layers[2].aux_state);
            heir_cps[0].layers[2].aux_state = .{ .ctx = null };
        }
        // Attach a smaller 320-row bank (`<= clamped_rows 512`) so `persistQsaHistory` keeps donor's 768-row file inherited & clamped at 512.
        try qwen4_qsa_state.attachQsaHistoryToLatest(&heir_cps, &live, s);
        heir_cps[0].layers[2].qsa_rows = 320;
        _ = try tier.appendCommit(cache.entries, 600, cache.config, &heir_tokens, false, &heir_cps, s);
        const heir_idx = tier.entries.items.len - 1;
        const heir_id = tier.entries.items[heir_idx].id;
        try testing.expect(tier.entries.items[heir_idx].inherited_qsa);
        try testing.expectEqual(@as(u32, 512), tier.entries.items[heir_idx].qsa_history_rows);

        // Restore heir at 320 with KV8 E=2: both pass 0 and pass 1 must match exact live prefixes (fails without contiguous copy in `packExtraKvFromDisk`).
        {
            var hcache = try KVCache.initWithConfig(testing.allocator, 3, kv_cfg);
            defer hcache.deinit();
            var hdst: [3]SSMCacheEntry = .{
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            };
            defer {
                qwen4_qsa_state.ssmFreeQsaState(&hdst[2]);
                freeHybridEntries(&hdst);
            }
            try testing.expectEqual(@as(u32, 320), try tier.restoreIntoHybrid(&hcache, &hdst, heir_idx, 320, s));
            const got_le = try qwen4_qsa_state.ensureLoopLayerExtra(&hdst[2], testing.allocator, 2, kv_cfg);
            try qwen4_qsa_state.unpackPendingLoopExtra(&hdst[2], s);
            try expectExtraKvExact(le, got_le, 0, 320, kv_cfg, s);
            try expectExtraKvExact(le, got_le, 1, 320, kv_cfg, s);
        }

        // (b) Extending an entry with a bank-less checkpoint whose rows advance past `clamped_rows`
        // (e.g. `filterCpsUpTo` strips newest pooled checkpoint, leaving loop_extra only) must NOT clobber `qsa.safetensors`.
        var heir_ext_tokens: [768]u32 = undefined;
        @memcpy(heir_ext_tokens[0..600], &heir_tokens);
        for (heir_ext_tokens[600..], 0..) |*t, i| t.* = @intCast(i + 12000);
        var cps_bankless = [_]trunk_mod.SSMCheckpoint{
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 640, s, &qwen4_qsa_state.ssm_hooks),
        };
        defer cps_bankless[0].deinit(testing.allocator);
        try qwen4_qsa_state.attachLoopExtraToCheckpoint(&cps_bankless[0], &live, s);
        cps_bankless[0].layers[2].qsa_rows = 640;
        if (cps_bankless[0].layers[2].aux_state.ctx != null) {
            _ = mlx.mlx_array_free(cps_bankless[0].layers[2].aux_state);
            cps_bankless[0].layers[2].aux_state = .{ .ctx = null };
        }
        qwen4_qsa_state.dropQsaHistory(&cps_bankless[0]);
        // Extend heir from 600 (qsa_history_rows=512) -> 768 with `cps_bankless` (640 > 512): `qsa.safetensors` must still keep `l2.pooled`!
        _ = try tier.appendCommit(cache.entries, 768, cache.config, &heir_ext_tokens, false, &cps_bankless, s);
        {
            var qchk = try loadQsaHistoryFile(&tier, heir_id, 3);
            defer qchk.deinit(testing.allocator);
            try testing.expect(qchk.layers[2].qsa_pooled.ctx != null);
        }

        // Also `newestQsaCheckpoint` must ignore bank-less tail when an earlier pooled checkpoint exists,
        // and reject a pooled-less list when QSA indexing history (`aux_state`) is present.
        {
            var cp_pooled = try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 256, s, &qwen4_qsa_state.ssm_hooks);
            var cp_pooled_moved = false;
            defer if (!cp_pooled_moved) cp_pooled.deinit(testing.allocator);
            try qwen4_qsa_state.attachLoopExtraToCheckpoint(&cp_pooled, &live, s);
            var mix = [_]trunk_mod.SSMCheckpoint{ cp_pooled, cps_bankless[0] };
            cp_pooled_moved = true;
            defer mix[0].deinit(testing.allocator);
            try qwen4_qsa_state.attachQsaHistoryToLatest(mix[0..1], &live, s);
            try testing.expectEqual(@as(usize, 256), newestQsaCheckpoint(&mix).?.pos);

            var cp_aux_only = try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 767, s, &qwen4_qsa_state.ssm_hooks);
            defer cp_aux_only.deinit(testing.allocator);
            try qwen4_qsa_state.attachLoopExtraToCheckpoint(&cp_aux_only, &live, s);
            qwen4_qsa_state.dropQsaHistory(&cp_aux_only);
            const aux_only_slice = [_]trunk_mod.SSMCheckpoint{cp_aux_only};
            try testing.expect(newestQsaCheckpoint(&aux_only_slice) == null);
        }

        // (c) Partial `.xk`/`.xv`/`.xks` sets and missing KV8 scales on uint32 `.xk`/`.xv` must fail with `DiskCacheCorruptSsm`.
        {
            const cid: u64 = 77;
            const dir77 = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ tier.root, cid });
            defer testing.allocator.free(dir77);
            try tier.fs.mkdirp(dir77);
            const meta77 = [_]MetaPair{ .{ .key = "qsa_ratio", .value = "4" }, .{ .key = "qsa_rows", .value = "16" } };

            const pooled = try filledArray(&[_]c_int{ 1, 4, 8 }, 1.0, s);
            defer _ = mlx.mlx_array_free(pooled);
            const bf = try filledArray(&[_]c_int{ 1, 16, 2, 64 }, 1.0, s);
            defer _ = mlx.mlx_array_free(bf);
            const sb_bf = try filledArray(&[_]c_int{ 1, 16, 2, 1 }, 1.0, s);
            defer _ = mlx.mlx_array_free(sb_bf);
            var u32_eval = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(u32_eval);
            try mlx.check(mlx.mlx_zeros(&u32_eval, &[_]c_int{ 1, 16, 2, 16 }, 4, .uint32, s));
            try mlx.check(mlx.mlx_array_eval(u32_eval));

            const k_pooled = try testing.allocator.dupe(u8, "l2.pooled");
            defer testing.allocator.free(k_pooled);
            const k_xk = try testing.allocator.dupe(u8, "l2.xk");
            defer testing.allocator.free(k_xk);
            const k_xv = try testing.allocator.dupe(u8, "l2.xv");
            defer testing.allocator.free(k_xv);
            const k_xks = try testing.allocator.dupe(u8, "l2.xks");
            defer testing.allocator.free(k_xks);

            var miss_xv = [_]NamedTensor{ .{ .key = k_pooled, .arr = pooled }, .{ .key = k_xk, .arr = bf } };
            var only_xks = [_]NamedTensor{ .{ .key = k_pooled, .arr = pooled }, .{ .key = k_xks, .arr = sb_bf } };
            var u32_no_scales = [_]NamedTensor{ .{ .key = k_pooled, .arr = pooled }, .{ .key = k_xk, .arr = u32_eval }, .{ .key = k_xv, .arr = u32_eval } };
            var partial_sb = [_]NamedTensor{ .{ .key = k_pooled, .arr = pooled }, .{ .key = k_xk, .arr = u32_eval }, .{ .key = k_xv, .arr = u32_eval }, .{ .key = k_xks, .arr = sb_bf } };
            for ([_][]NamedTensor{ &miss_xv, &only_xks, &u32_no_scales, &partial_sb }) |tensors| {
                const qpath77 = try std.fmt.allocPrint(testing.allocator, "{s}/qsa.safetensors", .{dir77});
                _ = try tier.saveSync(qpath77, tensors, &meta77, .qsa, s);
                try expectError(error.DiskCacheCorruptSsm, loadQsaHistoryFile(&tier, cid, 3));
            }
        }
    }

    // (d) Legacy point-embedded fallback: `s<pos>` embeds loop extra K/V while `qsa.safetensors` has only `pooled`/`aux`.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-loop-qsa-legacy", 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.ssm_max_per_entry = kd.SSM_DISK_MAX_PER_ENTRY;
        tier.armTestSpace(256 << 30, 1 << 40);

        const total_len: usize = 512;
        var cache = try KVCache.initWithConfig(testing.allocator, 3, kv_cfg);
        defer cache.deinit();
        try fillCache(&cache, s, 3, total_len, 64, 0.0, .bfloat16);
        var tokens: [total_len]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 55);

        var live = buildHybridEntries(s, 100.0, 500.0);
        defer {
            qwen4_qsa_state.ssmFreeQsaState(&live[2]);
            freeHybridEntries(&live);
        }
        const le = try fillLoopExtraQsaFixture(&live, kv_cfg, 1, total_len, 2.0, s);

        var cps = [_]trunk_mod.SSMCheckpoint{
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 256, s, &qwen4_qsa_state.ssm_hooks),
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 512, s, &qwen4_qsa_state.ssm_hooks),
        };
        defer for (&cps) |*cp| cp.deinit(testing.allocator);
        for (&cps) |*cp| try qwen4_qsa_state.attachLoopExtraToCheckpoint(cp, &live, s);
        if (cps[0].layers[2].aux_state.ctx != null) {
            _ = mlx.mlx_array_free(cps[0].layers[2].aux_state);
            cps[0].layers[2].aux_state = .{ .ctx = null };
        }
        // Legacy fixture: keep `cps[0]`'s packed extra-pass K/V intact for `test_ssm_write_qsa_aux = true`
        // while attaching the pooled QSA bank onto `cps[1]` only.
        try qwen4_qsa_state.attachQsaHistoryToLatest(cps[1..], &live, s);

        disk_placement.shared().test_ssm_write_qsa_aux = true;
        defer disk_placement.shared().test_ssm_write_qsa_aux = false;
        _ = try tier.appendCommit(cache.entries, 512, cache.config, &tokens, false, &cps, s);
        disk_placement.shared().test_ssm_write_qsa_aux = false;

        // Legacy `qsa.safetensors` must contain `l2.pooled` without `l2.xk`.
        const lid = tier.entries.items[0].id;
        const qpath = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, lid });
        defer testing.allocator.free(qpath);
        const rd = tier.reading();
        defer rd.end();
        var loaded = try tier.fs.loadTensors(qpath, rd.s);
        defer loaded.deinit();
        try testing.expect(loaded.get("l2.pooled") != null);
        try testing.expect(loaded.get("l2.xk") == null);

        var lcache = try KVCache.initWithConfig(testing.allocator, 3, kv_cfg);
        defer lcache.deinit();
        var ldst: [3]SSMCacheEntry = .{
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        };
        defer {
            qwen4_qsa_state.ssmFreeQsaState(&ldst[2]);
            freeHybridEntries(&ldst);
        }
        try testing.expectEqual(@as(u32, 256), try tier.restoreIntoHybrid(&lcache, &ldst, 0, 256, s));
        const got_le = try qwen4_qsa_state.ensureLoopLayerExtra(&ldst[2], testing.allocator, 1, kv_cfg);
        try qwen4_qsa_state.unpackPendingLoopExtra(&ldst[2], s);
        try expectExtraKvExact(le, got_le, 0, 256, kv_cfg, s);
    }
}

fn fillLoopExtraNonQsaFixture(
    live: *[3]SSMCacheEntry,
    kv_cfg: kv_quant.KVQuantConfig,
    extra_n: usize,
    total_len: usize,
    seed_scale: f32,
    s: mlx.mlx_stream,
) !*qwen4_qsa_state.LoopLayerExtra {
    live[2].qsa_ratio = 4;
    const le = try qwen4_qsa_state.ensureLoopLayerExtra(&live[2], testing.allocator, extra_n, kv_cfg);
    le.extra_kv.?.bound(total_len);
    for (0..le.extra_kv.?.entries.len) |ei| {
        const pass_off: f32 = seed_scale * @as(f32, @floatFromInt(ei + 1));
        const k_f32 = makeArange(s, &[_]c_int{ 1, 2, @intCast(total_len), 64 }, pass_off);
        defer _ = mlx.mlx_array_free(k_f32);
        var k_full = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_full);
        try mlx.check(mlx.mlx_astype(&k_full, k_f32, .bfloat16, s));
        const v_f32 = makeArange(s, &[_]c_int{ 1, 2, @intCast(total_len), 64 }, pass_off * 100.0);
        defer _ = mlx.mlx_array_free(v_f32);
        var v_full = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_full);
        try mlx.check(mlx.mlx_astype(&v_full, v_f32, .bfloat16, s));
        var vw = try le.extra_kv.?.update(@intCast(ei), k_full, v_full, s, 0);
        vw.deinit();
    }
    return le;
}

test "DiskTier: loop extra-pass QSA persistence guards (non-QSA multi-commit + heir, QSA bank-less new entry block, stripped appendSsmOnly)" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const ssm_cache = @import("../ssm_cache.zig");
    const kv_cfg: kv_quant.KVQuantConfig = .{ .scheme = .affine, .bits = 8, .group_size = 64 };

    // (a) Non-QSA looped model (`qsa_pooled == null`, `qsa_history_required == false`):
    // multi-commit extension, manifest restart, and diverged heir must all extend `qsa.safetensors` and restore cleanly.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-loop-nonqsa", 0, 128);
        var tier_closed = false;
        defer if (!tier_closed) tier.deinit();
        tier.seg_span = 256;
        tier.ssd_first = true;
        tier.ssm_max_per_entry = kd.SSM_DISK_MAX_PER_ENTRY;
        tier.armTestSpace(256 << 30, 1 << 40);

        const total_len: usize = 1024;
        var cache = try KVCache.initWithConfig(testing.allocator, 3, kv_cfg);
        defer cache.deinit();
        try fillCache(&cache, s, 3, total_len, 64, 0.0, .bfloat16);
        var tokens: [total_len]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 201);

        var live = buildHybridEntries(s, 100.0, 500.0);
        defer {
            qwen4_qsa_state.ssmFreeQsaState(&live[2]);
            freeHybridEntries(&live);
        }
        const le = try fillLoopExtraNonQsaFixture(&live, kv_cfg, 1, total_len, 1.0, s);

        // Turn 1: [0..512) with loop-only checkpoints at 256 and 512 (no `qsa_pooled`, no `aux_state`).
        var cps1 = [_]trunk_mod.SSMCheckpoint{
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 256, s, &qwen4_qsa_state.ssm_hooks),
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 512, s, &qwen4_qsa_state.ssm_hooks),
        };
        defer for (&cps1) |*cp| cp.deinit(testing.allocator);
        for (&cps1) |*cp| try qwen4_qsa_state.attachLoopExtraToCheckpoint(cp, &live, s);
        _ = try tier.appendCommit(cache.entries, 512, cache.config, tokens[0..512], false, &cps1, s);
        try testing.expect(tier.entries.items[0].qsa_history_bytes > 0);
        try testing.expectEqual(@as(u32, 512), tier.entries.items[0].qsa_history_rows);
        try testing.expect(!tier.entries.items[0].qsa_has_pooled);

        // Turn 2: extend [0..512) -> [0..768) with loop-only checkpoint at 768 (must NOT freeze at 512!).
        var cps2 = [_]trunk_mod.SSMCheckpoint{
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 768, s, &qwen4_qsa_state.ssm_hooks),
        };
        defer cps2[0].deinit(testing.allocator);
        try qwen4_qsa_state.attachLoopExtraToCheckpoint(&cps2[0], &live, s);
        _ = try tier.appendCommit(cache.entries, 768, cache.config, tokens[0..768], false, &cps2, s);
        try testing.expectEqual(@as(u32, 768), tier.entries.items[0].qsa_history_rows);
        try testing.expect(!tier.entries.items[0].qsa_has_pooled);
        try testing.expect(tier.entries.items[0].qsa_segs.len >= 2);
        {
            var rcache = try KVCache.initWithConfig(testing.allocator, 3, kv_cfg);
            defer rcache.deinit();
            var rdst: [3]SSMCacheEntry = .{
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            };
            defer {
                qwen4_qsa_state.ssmFreeQsaState(&rdst[2]);
                freeHybridEntries(&rdst);
            }
            try testing.expectEqual(@as(u32, 768), try tier.restoreIntoHybrid(&rcache, &rdst, 0, 768, s));
            const got_le = try qwen4_qsa_state.ensureLoopLayerExtra(&rdst[2], testing.allocator, 1, kv_cfg);
            try qwen4_qsa_state.unpackPendingLoopExtra(&rdst[2], s);
            try expectExtraKvExact(le, got_le, 0, 768, kv_cfg, s);
        }

        // Restart tier: `qsa_has_pooled == false` must survive manifest reload so extension and forked heirs still work.
        tier.deinit();
        tier_closed = true;
        var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-loop-nonqsa", 0, 128);
        defer tier2.deinit();
        tier2.seg_span = 256;
        tier2.ssd_first = true;
        tier2.ssm_max_per_entry = kd.SSM_DISK_MAX_PER_ENTRY;
        tier2.armTestSpace(256 << 30, 1 << 40);
        try testing.expectEqual(@as(usize, 1), tier2.entries.items.len);
        try testing.expect(!tier2.entries.items[0].qsa_has_pooled);

        // Extend after restart [0..768) -> [0..1024).
        var cps3 = [_]trunk_mod.SSMCheckpoint{
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 1024, s, &qwen4_qsa_state.ssm_hooks),
        };
        defer cps3[0].deinit(testing.allocator);
        try qwen4_qsa_state.attachLoopExtraToCheckpoint(&cps3[0], &live, s);
        _ = try tier2.appendCommit(cache.entries, 1024, cache.config, &tokens, false, &cps3, s);
        try testing.expectEqual(@as(u32, 1024), tier2.entries.items[0].qsa_history_rows);
        try testing.expect(!tier2.entries.items[0].qsa_has_pooled);

        // Forked heir sharing [0..512) and diverging to 768 with distinct extra-pass K/V (`seed_scale = 3.0`).
        var heir_tokens: [768]u32 = undefined;
        @memcpy(heir_tokens[0..512], tokens[0..512]);
        for (heir_tokens[512..], 0..) |*t, i| t.* = @intCast(i + 20_000);
        var live_heir = buildHybridEntries(s, 300.0, 700.0);
        defer {
            qwen4_qsa_state.ssmFreeQsaState(&live_heir[2]);
            freeHybridEntries(&live_heir);
        }
        const le_heir = try fillLoopExtraNonQsaFixture(&live_heir, kv_cfg, 1, 768, 3.0, s);
        var heir_cps = [_]trunk_mod.SSMCheckpoint{
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live_heir, 768, s, &qwen4_qsa_state.ssm_hooks),
        };
        defer heir_cps[0].deinit(testing.allocator);
        try qwen4_qsa_state.attachLoopExtraToCheckpoint(&heir_cps[0], &live_heir, s);
        _ = try tier2.appendCommit(cache.entries, 768, cache.config, &heir_tokens, false, &heir_cps, s);
        const heir_idx = tier2.entries.items.len - 1;
        try testing.expect(!tier2.entries.items[heir_idx].inherited_qsa);
        try testing.expect(!tier2.entries.items[heir_idx].qsa_has_pooled);
        try testing.expectEqual(@as(u32, 768), tier2.entries.items[heir_idx].qsa_history_rows);
        {
            var hcache = try KVCache.initWithConfig(testing.allocator, 3, kv_cfg);
            defer hcache.deinit();
            var hdst: [3]SSMCacheEntry = .{
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            };
            defer {
                qwen4_qsa_state.ssmFreeQsaState(&hdst[2]);
                freeHybridEntries(&hdst);
            }
            try testing.expectEqual(@as(u32, 768), try tier2.restoreIntoHybrid(&hcache, &hdst, heir_idx, 768, s));
            const got_le = try qwen4_qsa_state.ensureLoopLayerExtra(&hdst[2], testing.allocator, 1, kv_cfg);
            try qwen4_qsa_state.unpackPendingLoopExtra(&hdst[2], s);
            try expectExtraKvExact(le_heir, got_le, 0, 768, kv_cfg, s);
        }
    }

    // (b) QSA looped model (`qsa_history_required == true`): bank-less new entry must NOT write a pooled-less
    // `qsa.safetensors`, and a subsequent pooled commit at the same prefix must heal the entry cleanly.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-loop-qsa-req", 0, 128);
        defer tier.deinit();
        tier.qsa_history_required = true;
        tier.seg_span = 256;
        tier.ssd_first = true;
        tier.ssm_max_per_entry = kd.SSM_DISK_MAX_PER_ENTRY;
        tier.armTestSpace(256 << 30, 1 << 40);

        const total_len: usize = 512;
        var cache = try KVCache.initWithConfig(testing.allocator, 3, kv_cfg);
        defer cache.deinit();
        try fillCache(&cache, s, 3, total_len, 64, 0.0, .bfloat16);
        var tokens: [total_len]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 301);

        var live = buildHybridEntries(s, 100.0, 500.0);
        defer {
            qwen4_qsa_state.ssmFreeQsaState(&live[2]);
            freeHybridEntries(&live);
        }
        const le = try fillLoopExtraQsaFixture(&live, kv_cfg, 1, total_len, 1.0, s);

        // Bank-less grid-aligned checkpoint (`aux_state == null`, `qsa_pooled == null`, loop extra KV present).
        var cps_bankless = [_]trunk_mod.SSMCheckpoint{
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 512, s, &qwen4_qsa_state.ssm_hooks),
        };
        defer cps_bankless[0].deinit(testing.allocator);
        try qwen4_qsa_state.attachLoopExtraToCheckpoint(&cps_bankless[0], &live, s);
        if (cps_bankless[0].layers[2].aux_state.ctx != null) {
            _ = mlx.mlx_array_free(cps_bankless[0].layers[2].aux_state);
            cps_bankless[0].layers[2].aux_state = .{ .ctx = null };
        }
        _ = try tier.appendCommit(cache.entries, 512, cache.config, &tokens, false, &cps_bankless, s);
        const eid = tier.entries.items[0].id;
        try testing.expectEqual(@as(u64, 0), tier.entries.items[0].qsa_history_bytes);
        try testing.expectEqual(@as(u32, 0), tier.entries.items[0].qsa_history_rows);
        try testing.expect(!tier.entries.items[0].qsa_has_pooled);
        const qpath = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, eid });
        defer testing.allocator.free(qpath);
        try testing.expect(tier.fs.size(qpath) == null);

        // Subsequent commit on the same prefix WITH `qsa_pooled` attached must NOT be superseded; it heals `qsa.safetensors`.
        var cps_pooled = [_]trunk_mod.SSMCheckpoint{
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 512, s, &qwen4_qsa_state.ssm_hooks),
        };
        defer cps_pooled[0].deinit(testing.allocator);
        try qwen4_qsa_state.attachLoopExtraToCheckpoint(&cps_pooled[0], &live, s);
        if (cps_pooled[0].layers[2].aux_state.ctx != null) {
            _ = mlx.mlx_array_free(cps_pooled[0].layers[2].aux_state);
            cps_pooled[0].layers[2].aux_state = .{ .ctx = null };
        }
        try qwen4_qsa_state.attachQsaHistoryToLatest(&cps_pooled, &live, s);
        _ = try tier.appendCommit(cache.entries, 512, cache.config, &tokens, false, &cps_pooled, s);
        try testing.expect(tier.entries.items[0].qsa_history_bytes > 0);
        try testing.expectEqual(@as(u32, 512), tier.entries.items[0].qsa_history_rows);
        try testing.expect(tier.entries.items[0].qsa_has_pooled);
        try testing.expect(tier.fs.size(qpath) != null);
        {
            var rcache = try KVCache.initWithConfig(testing.allocator, 3, kv_cfg);
            defer rcache.deinit();
            var rdst: [3]SSMCacheEntry = .{
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            };
            defer {
                qwen4_qsa_state.ssmFreeQsaState(&rdst[2]);
                freeHybridEntries(&rdst);
            }
            try testing.expectEqual(@as(u32, 512), try tier.restoreIntoHybrid(&rcache, &rdst, 0, 512, s));
            try testing.expect(rdst[2].qsa_pooled.ctx != null);
            const got_le = try qwen4_qsa_state.ensureLoopLayerExtra(&rdst[2], testing.allocator, 1, kv_cfg);
            try qwen4_qsa_state.unpackPendingLoopExtra(&rdst[2], s);
            try expectExtraKvExact(le, got_le, 0, 512, kv_cfg, s);
        }
    }

    // (c) Budget truncation (`fit < kv_target`) setting `qsa_pooled_stripped = true` and routing into
    // `appendSsmOnly`: even with `qsa_history_required == false` on a `qsa_history_bytes == 0` entry,
    // `qsa_pooled_stripped` must forward into `appendSsmOnly` and block a bank-less `qsa.safetensors` write.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-loop-strip-ssmonly", 0, 128);
        defer tier.deinit();
        tier.seg_span = 256;
        tier.ssm_max_per_entry = kd.SSM_DISK_MAX_PER_ENTRY;

        const total_len: usize = 1024;
        var cache = try KVCache.initWithConfig(testing.allocator, 3, kv_cfg);
        defer cache.deinit();
        try fillCache(&cache, s, 3, total_len, 64, 0.0, .bfloat16);
        var tokens: [total_len]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 401);

        var live = buildHybridEntries(s, 100.0, 500.0);
        defer {
            qwen4_qsa_state.ssmFreeQsaState(&live[2]);
            freeHybridEntries(&live);
        }
        _ = try fillLoopExtraQsaFixture(&live, kv_cfg, 1, total_len, 1.0, s);

        // Seed entry at kv_len = 512 with no SSM checkpoints and no `qsa.safetensors`.
        _ = try tier.appendCommit(cache.entries, 512, cache.config, tokens[0..512], false, null, s);
        try testing.expectEqual(@as(usize, 1), tier.entries.items.len);
        try testing.expectEqual(@as(u64, 0), tier.entries.items[0].qsa_history_bytes);

        // Prepare [cp@512 (loop-extra only, grid-aligned, no aux/pooled), cp@1024 (loop-extra + pooled)].
        var cps_trunc = [_]trunk_mod.SSMCheckpoint{
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 512, s, &qwen4_qsa_state.ssm_hooks),
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 1024, s, &qwen4_qsa_state.ssm_hooks),
        };
        defer for (&cps_trunc) |*cp| cp.deinit(testing.allocator);
        for (&cps_trunc) |*cp| try qwen4_qsa_state.attachLoopExtraToCheckpoint(cp, &live, s);
        if (cps_trunc[0].layers[2].aux_state.ctx != null) {
            _ = mlx.mlx_array_free(cps_trunc[0].layers[2].aux_state);
            cps_trunc[0].layers[2].aux_state = .{ .ctx = null };
        }
        try qwen4_qsa_state.attachQsaHistoryToLatest(&cps_trunc, &live, s);

        // Cap `max_bytes` strictly between 512-token record and 1024-token record so `fit = 512 < 1024`
        // sets `qsa_pooled_stripped = true` and routes directly into `appendSsmOnly` for entry 0.
        const need_512 = tier.entryBytesAt(cache.entries, 512, &cps_trunc, &.{}, 0);
        const need_1024_top = tier.entryBytesAt(cache.entries, 1024, cps_trunc[1..2], &.{}, 0);
        try testing.expect(need_512 < need_1024_top);
        tier.max_bytes = need_512 + (need_1024_top - need_512) / 2;

        _ = try tier.appendCommit(cache.entries, 1024, cache.config, &tokens, false, &cps_trunc, s);
        try testing.expectEqual(@as(usize, 1), tier.entries.items.len);
        // `appendSsmOnly` persisted checkpoint 512 while honoring `qsa_pooled_stripped` (no bank-less `qsa.safetensors`).
        try testing.expect(std.mem.indexOfScalar(u32, tier.entries.items[0].ssm_positions, 512) != null);
        try testing.expectEqual(@as(u64, 0), tier.entries.items[0].qsa_history_bytes);
        try testing.expectEqual(@as(u32, 0), tier.entries.items[0].qsa_history_rows);
        try testing.expect(!tier.entries.items[0].qsa_has_pooled);
    }
}

test "deephunt: QSA ratio=8 and ratio=2 with trailing non-QSA layer survive segmented write and restore" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const ssm_cache = @import("../ssm_cache.zig");

    for ([_]c_int{ 8, 2 }) |ratio| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-ratio-tail", 0, 128);
        var tier_closed = false;
        defer if (!tier_closed) tier.deinit();
        tier.seg_span = 256;

        const total_len: usize = 768;
        var cache = try KVCache.init(testing.allocator, 4);
        defer cache.deinit();
        try fillCache(&cache, s, 4, total_len, 8, 0.0, .float32);
        var tokens: [total_len]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 501);

        // 4 layers: layers 0, 1, 3 are non-QSA (default qsa_ratio=4); layer 2 is QSA with `ratio` (8 or 2).
        var base3 = buildHybridEntries(s, 100.0, 500.0);
        defer freeHybridEntries(&base3);
        var live: [4]SSMCacheEntry = .{
            base3[0],
            base3[1],
            base3[2],
            .{ .conv_state = makeArange(s, &[_]c_int{ 1, 4, 6 }, 300.0), .ssm_state = makeArange(s, &[_]c_int{ 1, 2, 4, 4 }, 700.0), .initialized = true, .qsa_ratio = 4 },
        };
        // Avoid double-free of base3[0..3]: transfer ownership to `live` and clean up `live[3]` + `live[2]` QSA.
        base3 = .{
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
        };
        defer {
            for (&live) |*e| {
                if (e.conv_state.ctx != null) _ = mlx.mlx_array_free(e.conv_state);
                if (e.ssm_state.ctx != null) _ = mlx.mlx_array_free(e.ssm_state);
                qwen4_qsa_state.ssmFreeQsaState(e);
            }
        }
        const n_blocks: c_int = @divTrunc(@as(c_int, @intCast(total_len)), ratio);
        live[2].aux_state = makeArange(s, &[_]c_int{ 1, 32, 8 }, 700.0);
        live[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, n_blocks, 8 }, 800.0);
        live[2].qsa_ratio = ratio;
        live[2].qsa_hist_rows = @intCast(total_len);

        var cps = [_]trunk_mod.SSMCheckpoint{
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 256, s, &qwen4_qsa_state.ssm_hooks),
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 512, s, &qwen4_qsa_state.ssm_hooks),
            try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 768, s, &qwen4_qsa_state.ssm_hooks),
        };
        defer for (&cps) |*cp| cp.deinit(testing.allocator);
        try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &live, s);

        _ = try tier.appendCommit(cache.entries, total_len, cache.config, &tokens, false, &cps, s);
        // With 768 rows and seg_span=256, 2 whole segments (q00000, q00001) must be written for both ratio=8 and ratio=2.
        try testing.expectEqual(@as(usize, 2), tier.entries.items[0].qsa_segs.len);
        const eid = tier.entries.items[0].id;
        // Verify segment 0 holds exactly 256 / ratio pooled blocks.
        {
            const q0_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/q00000.safetensors", .{ tier.root, eid });
            defer testing.allocator.free(q0_path);
            const rd = tier.reading();
            defer rd.end();
            var loaded = try tier.fs.loadTensors(q0_path, rd.s);
            defer loaded.deinit();
            const seg0 = loaded.get("l2.pooled") orelse return error.TestUnexpectedResult;
            try testing.expectEqual(@divTrunc(@as(c_int, 256), ratio), mlx.getShape(seg0)[1]);
        }

        tier.deinit();
        tier_closed = true;
        var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-qsa-ratio-tail", 0, 128);
        defer tier2.deinit();
        tier2.seg_span = 256;

        for ([_]u32{ 256, 512, 768 }) |pos| {
            var rcache = try KVCache.init(testing.allocator, 4);
            defer rcache.deinit();
            var rdst: [4]SSMCacheEntry = @splat(.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false });
            defer for (&rdst) |*e| {
                if (e.conv_state.ctx != null) _ = mlx.mlx_array_free(e.conv_state);
                if (e.ssm_state.ctx != null) _ = mlx.mlx_array_free(e.ssm_state);
                qwen4_qsa_state.ssmFreeQsaState(e);
            };
            try testing.expectEqual(pos, try tier2.restoreIntoHybrid(&rcache, &rdst, 0, pos, s));
            try testing.expectEqual(@as(c_int, @intCast(pos)), rdst[2].qsa_hist_rows);
            try testing.expectEqual(@divTrunc(@as(c_int, @intCast(pos)), ratio), mlx.getShape(rdst[2].qsa_pooled)[1]);
        }
    }
}

test "deephunt: cutEntryTo preserves looped QSA and non-QSA extra-pass KV across restart and restore" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const ssm_cache = @import("../ssm_cache.zig");
    const kv_cfgs = [_]kv_quant.KVQuantConfig{
        .dense,
        .{ .scheme = .affine, .bits = 8, .group_size = 64 },
    };

    for (kv_cfgs) |kv_cfg| {
        for ([_]bool{ true, false }) |with_qsa_pooled| {
            var tmp = std.testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();
            var buf: [512]u8 = undefined;
            const base = try tmpRoot(&tmp, io, &buf);
            var tier = try DiskTier.init(testing.allocator, io, base, "fp-loop-cut", 0, 128);
            var tier_closed = false;
            defer if (!tier_closed) tier.deinit();
            tier.seg_span = 256;
            tier.ssm_max_per_entry = kd.SSM_DISK_MAX_PER_ENTRY;

            const total_len: usize = 768;
            var cache = try KVCache.initWithConfig(testing.allocator, 3, kv_cfg);
            defer cache.deinit();
            try fillCache(&cache, s, 3, total_len, 64, 0.0, .bfloat16);
            var tokens: [total_len]u32 = undefined;
            for (&tokens, 0..) |*t, i| t.* = @intCast(i + 701);

            var live = buildHybridEntries(s, 100.0, 500.0);
            defer {
                qwen4_qsa_state.ssmFreeQsaState(&live[2]);
                freeHybridEntries(&live);
            }
            const le = if (with_qsa_pooled)
                try fillLoopExtraQsaFixture(&live, kv_cfg, 2, total_len, 1.0, s)
            else
                try fillLoopExtraNonQsaFixture(&live, kv_cfg, 2, total_len, 1.0, s);

            var cps = [_]trunk_mod.SSMCheckpoint{
                try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 256, s, &qwen4_qsa_state.ssm_hooks),
                try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 768, s, &qwen4_qsa_state.ssm_hooks),
            };
            defer for (&cps) |*cp| cp.deinit(testing.allocator);
            for (&cps) |*cp| try qwen4_qsa_state.attachLoopExtraToCheckpoint(cp, &live, s);
            if (cps[0].layers[2].aux_state.ctx != null) {
                _ = mlx.mlx_array_free(cps[0].layers[2].aux_state);
                cps[0].layers[2].aux_state = .{ .ctx = null };
            }
            if (with_qsa_pooled) try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &live, s);

            _ = try tier.appendCommit(cache.entries, total_len, cache.config, &tokens, false, &cps, s);
            try testing.expectEqual(@as(usize, 1), tier.entries.items.len);
            try testing.expectEqual(@as(u32, 768), tier.entries.items[0].qsa_history_rows);

            // Cut entry 0 down to checkpoint 256 (simulating budget pressure via `cutEntryTo`).
            tier.cutEntryTo(0, 256);
            try testing.expectEqual(@as(u32, 256), tier.entries.items[0].kv_len);
            try testing.expectEqual(@as(u32, 256), tier.entries.items[0].qsa_history_rows);
            try testing.expect(tier.entries.items[0].qsa_history_bytes > 0);
            try testing.expectEqual(with_qsa_pooled, tier.entries.items[0].qsa_has_pooled);

            tier.deinit();
            tier_closed = true;
            var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-loop-cut", 0, 128);
            defer tier2.deinit();
            tier2.seg_span = 256;

            var rcache = try KVCache.initWithConfig(testing.allocator, 3, kv_cfg);
            defer rcache.deinit();
            var rdst: [3]SSMCacheEntry = .{
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
                .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            };
            defer {
                qwen4_qsa_state.ssmFreeQsaState(&rdst[2]);
                freeHybridEntries(&rdst);
            }
            try testing.expectEqual(@as(u32, 256), try tier2.restoreIntoHybrid(&rcache, &rdst, 0, 256, s));
            const got_le = try qwen4_qsa_state.ensureLoopLayerExtra(&rdst[2], testing.allocator, 2, kv_cfg);
            try qwen4_qsa_state.unpackPendingLoopExtra(&rdst[2], s);
            try expectExtraKvExact(le, got_le, 0, 256, kv_cfg, s);
            try expectExtraKvExact(le, got_le, 1, 256, kv_cfg, s);
            if (with_qsa_pooled) {
                try testing.expect(rdst[2].qsa_pooled.ctx != null);
                try testing.expectEqual(@as(c_int, 64), mlx.getShape(rdst[2].qsa_pooled)[1]);
                try testing.expectEqual(@as(c_int, 64), mlx.getShape(got_le.extra_ssm[0].qsa_pooled)[1]);
                try testing.expectEqual(@as(c_int, 64), mlx.getShape(got_le.extra_ssm[1].qsa_pooled)[1]);
            }
        }
    }
}

test "deephunt: QSA off-grid checkpoint just past seg_span (258 with seg_span=256, ratio=4) never writes 0-row pooled tail" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const ssm_cache = @import("../ssm_cache.zig");

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-offgrid-seg", 0, 128);
    var tier_closed = false;
    defer if (!tier_closed) tier.deinit();
    tier.seg_span = 256;

    const total_len: usize = 512;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, total_len, 8, 0.0, .float32);
    var tokens: [total_len]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 801);

    var live = buildHybridEntries(s, 100.0, 500.0);
    defer {
        qwen4_qsa_state.ssmFreeQsaState(&live[2]);
        freeHybridEntries(&live);
    }
    // 258 rows -> 64 pooled blocks (exact 256/4) + 2 leftover raw rows.
    live[2].aux_state = makeArange(s, &[_]c_int{ 1, 32, 8 }, 700.0);
    live[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, 64, 8 }, 800.0);
    live[2].qsa_ratio = 4;
    live[2].qsa_hist_rows = 258;

    var cps = [_]trunk_mod.SSMCheckpoint{
        try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 258, s, &qwen4_qsa_state.ssm_hooks),
    };
    defer cps[0].deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &live, s);

    _ = try tier.appendCommit(cache.entries, total_len, cache.config, &tokens, false, &cps, s);
    const eid = tier.entries.items[0].id;
    const qpath = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, eid });
    defer testing.allocator.free(qpath);
    {
        const rd = tier.reading();
        defer rd.end();
        var loaded = try tier.fs.loadTensors(qpath, rd.s);
        defer loaded.deinit();
        if (loaded.get("l2.pooled")) |p| {
            // Tail `qsa.safetensors` must never hold a 0-row `.pooled` tensor!
            try testing.expect(mlx.getShape(p)[1] > 0);
        }
    }

    tier.deinit();
    tier_closed = true;
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-qsa-offgrid-seg", 0, 128);
    defer tier2.deinit();
    tier2.seg_span = 256;
    var rcache = try KVCache.init(testing.allocator, 3);
    defer rcache.deinit();
    var rdst: [3]SSMCacheEntry = @splat(.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false });
    defer freeHybridEntries(&rdst);
    try testing.expectEqual(@as(u32, 258), try tier2.restoreIntoHybrid(&rcache, &rdst, 0, 258, s));
    try testing.expectEqual(@as(c_int, 258), rdst[2].qsa_hist_rows);
    try testing.expectEqual(@as(c_int, 64), mlx.getShape(rdst[2].qsa_pooled)[1]);
}

test "deephunt: linkInheritedQsa cleans up already-linked segment files when a later segment fails" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const ssm_cache = @import("../ssm_cache.zig");

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-link-qsa-cleanup", 0, 128);
    defer tier.deinit();
    tier.seg_span = 256;

    const total_len: usize = 768;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, total_len, 8, 0.0, .float32);
    var tokens: [total_len]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 901);

    var live = buildHybridEntries(s, 100.0, 500.0);
    defer {
        qwen4_qsa_state.ssmFreeQsaState(&live[2]);
        freeHybridEntries(&live);
    }
    live[2].aux_state = makeArange(s, &[_]c_int{ 1, 32, 8 }, 700.0);
    live[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, 192, 8 }, 800.0);
    live[2].qsa_ratio = 4;
    live[2].qsa_hist_rows = 768;

    var cps = [_]trunk_mod.SSMCheckpoint{
        try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, 768, s, &qwen4_qsa_state.ssm_hooks),
    };
    defer cps[0].deinit(testing.allocator);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &live, s);
    _ = try tier.appendCommit(cache.entries, total_len, cache.config, &tokens, false, &cps, s);
    const donor_id = tier.entries.items[0].id;
    try testing.expectEqual(@as(usize, 2), tier.entries.items[0].qsa_segs.len);

    // Delete donor's q00001.safetensors so segment 0 links and segment 1 fails.
    const dseg1 = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/q00001.safetensors", .{ tier.root, donor_id });
    defer testing.allocator.free(dseg1);
    tier.fs.deleteFile(dseg1);

    const heir_id: u64 = donor_id + 1;
    const heir_dir = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ tier.root, heir_id });
    defer testing.allocator.free(heir_dir);
    try tier.fs.mkdirp(heir_dir);

    const ok = linkInheritedQsa(&tier, .{ .idx = 0, .id = donor_id, .chunks = 1, .shared = 512 }, heir_id);
    try testing.expect(!ok);

    // Neither qsa.safetensors nor already-linked q00000.safetensors may remain in heir's directory.
    const hqsa = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, heir_id });
    defer testing.allocator.free(hqsa);
    const hseg0 = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/q00000.safetensors", .{ tier.root, heir_id });
    defer testing.allocator.free(hseg0);
    try testing.expect(tier.fs.size(hqsa) == null);
    try testing.expect(tier.fs.size(hseg0) == null);

    // Inverted range `from > to` in `deleteSegFiles` must be a safe no-op, never panic.
    tier.deleteSegFiles(heir_dir, 'q', 3, 1);
}

test "deephunt: QSA ratio=8 survives when preceded by non-QSA loop extra-KV layer with default ratio=4" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const ssm_cache = @import("../ssm_cache.zig");

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-loop-ratio-order", 0, 128);
    defer tier.deinit();
    tier.seg_span = 256;

    const total_len: usize = 512;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, total_len, 8, 0.0, .float32);
    var tokens: [total_len]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 1201);

    // Layer 0: non-QSA looped attention layer (default qsa_ratio=4). Layer 2: QSA layer with qsa_ratio=8.
    var live: [3]SSMCacheEntry = .{
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4 },
        .{ .conv_state = makeArange(s, &[_]c_int{ 1, 4, 6 }, 100.0), .ssm_state = makeArange(s, &[_]c_int{ 1, 2, 4, 4 }, 500.0), .initialized = true, .qsa_ratio = 4 },
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 8 },
    };
    defer {
        qwen4_qsa_state.ssmFreeQsaState(&live[0]);
        qwen4_qsa_state.ssmFreeQsaState(&live[2]);
        freeHybridEntries(&live);
    }
    const le0 = try qwen4_qsa_state.ensureLoopLayerExtra(&live[0], testing.allocator, 2, .dense);
    le0.extra_kv.?.bound(total_len);
    for (0..le0.extra_kv.?.entries.len) |ei| {
        const k_f32 = makeArange(s, &[_]c_int{ 1, 2, @intCast(total_len), 64 }, @floatFromInt(ei + 1));
        defer _ = mlx.mlx_array_free(k_f32);
        var k_full = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_full);
        try mlx.check(mlx.mlx_astype(&k_full, k_f32, .bfloat16, s));
        const v_f32 = makeArange(s, &[_]c_int{ 1, 2, @intCast(total_len), 64 }, @as(f32, @floatFromInt(ei + 1)) * 100.0);
        defer _ = mlx.mlx_array_free(v_f32);
        var v_full = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_full);
        try mlx.check(mlx.mlx_astype(&v_full, v_f32, .bfloat16, s));
        var vw = try le0.extra_kv.?.update(@intCast(ei), k_full, v_full, s, 0);
        vw.deinit();
    }
    live[2].aux_state = makeArange(s, &[_]c_int{ 1, 32, 8 }, 700.0);
    live[2].qsa_pooled = makeArange(s, &[_]c_int{ 1, 64, 8 }, 800.0);
    live[2].qsa_ratio = 8;
    live[2].qsa_hist_rows = @intCast(total_len);

    var cps = [_]trunk_mod.SSMCheckpoint{
        try ssm_cache.captureSsmCheckpointWith(testing.allocator, &live, total_len, s, &qwen4_qsa_state.ssm_hooks),
    };
    defer cps[0].deinit(testing.allocator);
    try qwen4_qsa_state.attachLoopExtraToCheckpoint(&cps[0], &live, s);
    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps, &live, s);

    _ = try tier.appendCommit(cache.entries, total_len, cache.config, &tokens, false, &cps, s);
    try testing.expectEqual(@as(usize, 1), tier.entries.items[0].qsa_segs.len);
    const eid = tier.entries.items[0].id;
    const q0_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/q00000.safetensors", .{ tier.root, eid });
    defer testing.allocator.free(q0_path);
    {
        const rd = tier.reading();
        defer rd.end();
        var loaded = try tier.fs.loadTensors(q0_path, rd.s);
        defer loaded.deinit();
        const seg0 = loaded.get("l2.pooled") orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(c_int, 32), mlx.getShape(seg0)[1]);
    }
    const qpath = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, eid });
    defer testing.allocator.free(qpath);
    {
        const rd = tier.reading();
        defer rd.end();
        var loaded = try tier.fs.loadTensors(qpath, rd.s);
        defer loaded.deinit();
        try testing.expectEqualStrings("8", loaded.getMeta("qsa_ratio") orelse return error.TestUnexpectedResult);
    }
}
