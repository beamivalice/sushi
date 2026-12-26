const std = @import("std");
const mlx = @import("tensor.zig");
const st = @import("safetensors.zig");
const kv_cache = @import("kv_cache.zig");
const ssm_cache = @import("ssm_cache.zig");
const trunk = struct {
    pub const KVCache = kv_cache.KVCache;
    pub const KVCacheEntry = kv_cache.KVCacheEntry;
    pub const SSMCacheEntry = ssm_cache.SSMCacheEntry;
};
const log = @import("log.zig");
const tape = @import("restore_tape.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;

const KVCache = trunk.KVCache;
const SSMCacheEntry = trunk.SSMCacheEntry;

pub const RestoreDumpMeta = struct {
    kind: []const u8,
    pos: usize,
    cp: usize = 0,
    bank_from: usize = 0,
    source: []const u8 = "own",
    entry_idx: usize = 0,
    entry_count: usize = 0,
    mtp_base: ?usize = null,
};

const kv_cells = @import("kv_cache_io_cells.zig");
pub const SharedState = kv_cells.RestoreDumpSharedState;
pub const state_cell = kv_cells.restore_dump_state_cell;
pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub fn dumpRestoreDir() ?[]const u8 {
    const st_cell = shared();
    if (st_cell.dump_restore_override) |d| {
        if (d.len == 0 or d[0] == '0') return null;
        return d;
    }
    if (!st_cell.dump_dir_read) {
        st_cell.dump_dir_cached = dumpRestoreDirFromEnv(std.c.getenv("SUSHI_DUMP_RESTORE"));
        st_cell.dump_dir_read = true;
    }
    return st_cell.dump_dir_cached;
}

pub fn dumpRestoreDirFromEnv(raw: ?[*:0]const u8) ?[]const u8 {
    const v = raw orelse return null;
    if (v[0] == 0 or v[0] == '0') return null;
    return std.mem.span(v);
}

pub fn dumpRestoreIfEnabled(
    cache: *KVCache,
    ssm: ?[]SSMCacheEntry,
    s: mlx.mlx_stream,
    meta: RestoreDumpMeta,
) ?u64 {
    const dir = dumpRestoreDir() orelse return null;
    const n = shared().dump_seq.fetchAdd(1, .monotonic) + 1;
    // A failed save raises inside mlx and our handler latches it; a diagnostic
    // must never turn into the request's TensorFailure, so drop what it set.
    const had_error = mlx.errorPending();
    dumpRestore(dir, n, cache, ssm, s, meta) catch |err| {
        log.warn("  [hot-cache] restore dump failed: {s}\n", .{@errorName(err)});
    };
    mlx.dropLatchedErrorUnless(had_error);
    return n;
}

fn dumpRestore(
    dir: []const u8,
    n: u64,
    cache: *KVCache,
    ssm: ?[]SSMCacheEntry,
    s: mlx.mlx_stream,
    meta: RestoreDumpMeta,
) !void {
    var dir_z_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_z = zfmt(&dir_z_buf, "{s}", .{dir}) catch return error.NameTooLong;
    _ = std.c.mkdir(dir_z.ptr, @as(std.c.mode_t, 0o755));
    const gpa = std.heap.page_allocator;
    const stem = try std.fmt.allocPrint(gpa, "{s}/{s}-{d}-pos{d}", .{ dir, meta.kind, n, meta.pos });
    defer gpa.free(stem);
    const st_path = try std.fmt.allocPrint(gpa, "{s}.safetensors", .{stem});
    defer gpa.free(st_path);
    const json_path = try std.fmt.allocPrint(gpa, "{s}.json", .{stem});
    defer gpa.free(json_path);

    const scope = if (mlx.engine.isStream(s)) mlx.engine.enter(s) else null;
    defer if (scope) |sc| sc.end();
    var map = st.Loaded.init(gpa);
    defer map.deinit();
    var key_buf: [96]u8 = undefined;

    try putInt(&map, "pos", @intCast(meta.pos));
    if (ssm) |entries| {
        for (entries, 0..) |*e, i| {
            try putArr(&map, try std.fmt.bufPrint(&key_buf, "layers.{d}.conv_state", .{i}), e.conv_state);
            try putArr(&map, try std.fmt.bufPrint(&key_buf, "layers.{d}.ssm_state", .{i}), e.ssm_state);
            try putArr(&map, try std.fmt.bufPrint(&key_buf, "layers.{d}.aux_state", .{i}), e.aux_state);
            try putPooled(&map, try std.fmt.bufPrint(&key_buf, "layers.{d}.qsa_pooled", .{i}), e, s);
            try putPlePrev(&map, try std.fmt.bufPrint(&key_buf, "layers.{d}.ple_prev", .{i}), e);
            const hist: c_int = if (e.qsa_hist_rows > 0) e.qsa_hist_rows else 0;
            const key_rows = e.aux_ext.keyRows();
            const held: c_int = if (e.aux_state.ctx != null and mlx.getShape(e.aux_state).len >= 2)
                mlx.getShape(e.aux_state)[1]
            else
                key_rows;
            const ring_start: c_int = if (held > 0 and hist >= held) hist - held else 0;
            try putInt(&map, try std.fmt.bufPrint(&key_buf, "layers.{d}.qsa_rows", .{i}), hist);
            try putInt(&map, try std.fmt.bufPrint(&key_buf, "layers.{d}.qsa_key_rows", .{i}), key_rows);
            try putInt(&map, try std.fmt.bufPrint(&key_buf, "layers.{d}.qsa_hist_rows", .{i}), hist);
            try putInt(&map, try std.fmt.bufPrint(&key_buf, "layers.{d}.qsa_ratio", .{i}), e.qsa_ratio);
            try putInt(&map, try std.fmt.bufPrint(&key_buf, "layers.{d}.ring_start", .{i}), ring_start);
            try putInt(&map, try std.fmt.bufPrint(&key_buf, "layers.{d}.initialized", .{i}), if (e.initialized) 1 else 0);
            try putInt(&map, try std.fmt.bufPrint(&key_buf, "layers.{d}.ple_prev_valid", .{i}), if (e.ple_prev_valid) 1 else 0);
        }
    }
    for (cache.entries, 0..) |*entry, i| {
        if (!entry.initialized) continue;
        var view = cache.denseView(@intCast(i), s) catch continue;
        defer view.deinit();
        try putKvTail(&map, try std.fmt.bufPrint(&key_buf, "kv.{d}.k_tail", .{i}), view.kArr(), s);
        try putKvTail(&map, try std.fmt.bufPrint(&key_buf, "kv.{d}.v_tail", .{i}), view.vArr(), s);
    }

    _ = try map.writeFile(std.Io.Threaded.global_single_threaded.io(), st_path, s);

    const mtp_txt: []const u8 = if (meta.mtp_base) |b|
        try std.fmt.allocPrint(gpa, "{d}", .{b})
    else
        try gpa.dupe(u8, "null");
    defer gpa.free(mtp_txt);
    const json = try std.fmt.allocPrint(
        gpa,
        "{{\"kind\":\"{s}\",\"pos\":{d},\"cp\":{d},\"bank_from\":{d},\"source\":\"{s}\",\"entry\":{d},\"entry_count\":{d},\"mtp_base\":{s}}}\n",
        .{ meta.kind, meta.pos, meta.cp, meta.bank_from, meta.source, meta.entry_idx, meta.entry_count, mtp_txt },
    );
    defer gpa.free(json);
    var json_z_buf: [std.fs.max_path_bytes]u8 = undefined;
    const json_z = zfmt(&json_z_buf, "{s}", .{json_path}) catch return error.NameTooLong;
    const jf = std.c.fopen(json_z.ptr, "w") orelse return error.FileNotFound;
    defer _ = std.c.fclose(jf);
    if (std.c.fwrite(json.ptr, 1, json.len, jf) != json.len) return error.WriteFailed;
}

fn zfmt(buf: []u8, comptime fmt: []const u8, args: anytype) ![:0]u8 {
    const n = try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args);
    buf[n.len] = 0;
    return buf[0..n.len :0];
}

fn putInt(map: *st.Loaded, key: []const u8, v: c_int) !void {
    const arr = try mlx.newInt(v);
    errdefer _ = mlx.mlx_array_free(arr);
    try map.put(key, arr);
}

fn putArr(map: *st.Loaded, key: []const u8, arr: mlx.mlx_array) !void {
    if (arr.ctx == null or mlx.mlx_array_size(arr) == 0) return;
    try map.putRetained(key, arr);
}

fn putPlePrev(map: *st.Loaded, key: []const u8, e: *const SSMCacheEntry) !void {
    const shape = [_]c_int{@intCast(e.ple_prev.len)};
    const arr = try mlx.newData(@ptrCast(&e.ple_prev), &shape, .uint32);
    errdefer _ = mlx.mlx_array_free(arr);
    try map.put(key, arr);
}

fn putPooled(map: *st.Loaded, key: []const u8, e: *const SSMCacheEntry, s: mlx.mlx_stream) !void {
    if (e.qsa_pooled.ctx == null) return;
    const ratio = @max(e.qsa_ratio, 1);
    const hist: c_int = if (e.qsa_hist_rows > 0) e.qsa_hist_rows else 0;
    const need = @divTrunc(hist, ratio);
    const ps = mlx.getShape(e.qsa_pooled);
    if (ps.len < 2) {
        try putArr(map, key, e.qsa_pooled);
        return;
    }
    const keep = if (need > 0 and need < ps[1]) need else ps[1];
    if (keep <= 0) return;
    if (keep == ps[1]) {
        try putArr(map, key, e.qsa_pooled);
        return;
    }
    var sliced = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sliced);
    const start = [_]c_int{ 0, 0, 0 };
    const stop = [_]c_int{ ps[0], keep, ps[2] };
    const strides = [_]c_int{ 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&sliced, e.qsa_pooled, &start, 3, &stop, 3, &strides, 3, s));
    try map.put(key, sliced);
}

fn putKvTail(map: *st.Loaded, key: []const u8, arr: mlx.mlx_array, s: mlx.mlx_stream) !void {
    if (arr.ctx == null or mlx.mlx_array_size(arr) == 0) return;
    const sh = mlx.getShape(arr);
    if (sh.len != 4) {
        try putArr(map, key, arr);
        return;
    }
    const t = sh[2];
    if (t <= 0) return;
    const n: c_int = @min(64, t);
    var tail = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(tail);
    const start = [_]c_int{ 0, 0, t - n, 0 };
    const stop = [_]c_int{ sh[0], sh[1], t, sh[3] };
    const strides = [_]c_int{ 1, 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&tail, arr, &start, 4, &stop, 4, &strides, 4, s));
    try map.put(key, tail);
}

// ── restore tape ─────────────────────────────────────────────────────────

fn feedInt(h: *Sha256, v: anytype) void {
    h.update(&std.mem.toBytes(std.mem.nativeToLittle(i64, @as(i64, @intCast(v)))));
}

/// The array's dtype, shape and row-major bytes; an absent array adds a marker so presence is part of the digest.
pub fn feedArray(h: *Sha256, arr: mlx.mlx_array, s: mlx.mlx_stream) !void {
    if (arr.ctx == null) return h.update("nil");
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, arr, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    feedInt(h, @intFromEnum(mlx.mlx_array_dtype(c)));
    const shape = mlx.getShape(c);
    feedInt(h, shape.len);
    for (shape) |d| feedInt(h, d);
    const n = @as(usize, mlx.mlx_array_size(c)) * mlx.mlx_array_itemsize(c);
    if (n == 0) return;
    const p = mlx.mlx_array_data_uint8(c) orelse return error.NoArrayData;
    h.update(p[0..n]);
}

/// `feedArray` of the first `rows` entries along `axis` (all of them when the array holds fewer).
pub fn feedRows(h: *Sha256, arr: mlx.mlx_array, axis: usize, rows: usize, s: mlx.mlx_stream) !void {
    if (arr.ctx == null) return h.update("nil");
    const shape = mlx.getShape(arr);
    if (axis >= shape.len or shape.len > 8 or rows >= @as(usize, @intCast(shape[axis]))) return feedArray(h, arr, s);
    const start: [8]c_int = @splat(0);
    var stop: [8]c_int = undefined;
    const strides: [8]c_int = @splat(1);
    @memcpy(stop[0..shape.len], shape);
    stop[axis] = @intCast(rows);
    var cut = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cut);
    try mlx.check(mlx.mlx_slice(&cut, arr, &start, shape.len, &stop, shape.len, &strides, shape.len, s));
    try feedArray(h, cut, s);
}

/// One KV layer over the rows `[0, matched)` of the prompt; `matched` counts from absolute position 0, so a ringed
/// layer's first `base` rows are absent from its storage.
fn feedKvEntry(h: *Sha256, e: *const trunk.KVCacheEntry, matched: usize, s: mlx.mlx_stream) !void {
    if (!e.initialized) return h.update("uninit");
    feedInt(h, e.offset);
    feedInt(h, e.base);
    // The storage buffers, not the views: a restore fills the buffers and a view exists only after the next append.
    const rows = @min(matched -| e.base, e.offset);
    inline for (.{ e.keys.array, e.values.array, e.keys_scales.array, e.keys_biases.array, e.values_scales.array, e.values_biases.array }) |a| {
        try feedRows(h, a, 2, rows, s);
    }
}

pub fn kvLayerHex(cache: *const KVCache, layer: usize, matched: usize, s: mlx.mlx_stream) !tape.Hex {
    var h = Sha256.init(.{});
    try feedKvEntry(&h, &cache.entries[layer], matched, s);
    return tape.hex(h.finalResult());
}

pub fn kvWholeHex(cache: *const KVCache, matched: usize, s: mlx.mlx_stream) !tape.Hex {
    var h = Sha256.init(.{});
    feedInt(&h, cache.step);
    for (cache.entries) |*e| try feedKvEntry(&h, e, matched, s);
    return tape.hex(h.finalResult());
}

/// One SSM entry: the recurrent pair, the aux state, the pooled bank to its logical rows, and the PLE tail.
pub fn feedSsmEntry(h: *Sha256, e: *const SSMCacheEntry, s: mlx.mlx_stream) !void {
    feedInt(h, @intFromBool(e.initialized));
    try feedArray(h, e.conv_state, s);
    try feedArray(h, e.ssm_state, s);
    try feedArray(h, e.aux_state, s);
    const ratio = @max(e.qsa_ratio, 1);
    const hist: c_int = @max(e.qsa_hist_rows, 0);
    feedInt(h, hist);
    feedInt(h, ratio);
    try feedRows(h, e.qsa_pooled, 1, @intCast(@divTrunc(hist, ratio)), s);
    feedInt(h, @intFromBool(e.ple_prev_valid));
    h.update(std.mem.sliceAsBytes(e.ple_prev[0..]));
}

pub fn ssmLayerHex(e: *const SSMCacheEntry, s: mlx.mlx_stream) !tape.Hex {
    var h = Sha256.init(.{});
    try feedSsmEntry(&h, e, s);
    return tape.hex(h.finalResult());
}

test "dumpRestoreDirFromEnv: absent or 0 is off" {
    try std.testing.expect(dumpRestoreDirFromEnv(null) == null);
    try std.testing.expect(dumpRestoreDirFromEnv("0") == null);
    try std.testing.expect(dumpRestoreDirFromEnv("") == null);
    const on = dumpRestoreDirFromEnv("/tmp/restore-dump");
    try std.testing.expect(on != null);
    try std.testing.expectEqualStrings("/tmp/restore-dump", on.?);
}

test "restore_dump state lives in single kv_cache_io shared cell" {
    try std.testing.expectEqual(kv_cells.restore_dump_state_cell.get(), shared());
    const prev = shared().dump_restore_override;
    defer shared().dump_restore_override = prev;
    shared().dump_restore_override = "/tmp/cell-override-check";
    try std.testing.expectEqualStrings("/tmp/cell-override-check", dumpRestoreDir().?);
    shared().dump_restore_override = "0";
    try std.testing.expect(dumpRestoreDir() == null);
}

test "tape digest: a layer's hash is stable, per layer, and moves with the rows and the stored length" {
    const Helper = struct {
        fn fill(cache: *KVCache, s: mlx.mlx_stream, n_layers: u32, tokens: u32) !void {
            var written: u32 = 0;
            while (written < tokens) {
                const step: u32 = @min(64, tokens - written);
                cache.bound(@max(cache.end_tokens, written + step));
                var li: u32 = 0;
                while (li < n_layers) : (li += 1) {
                    var flat = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(flat);
                    const count: f64 = @floatFromInt(step * 8);
                    const base: f64 = @floatFromInt(written * 8 + li * 1_000_000);
                    try mlx.check(mlx.mlx_arange(&flat, base, base + count, 1.0, .float32, s));
                    var k = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(k);
                    const shape = [_]c_int{ 1, 1, @intCast(step), 8 };
                    try mlx.check(mlx.mlx_reshape(&k, flat, &shape, 4, s));
                    var view = try cache.update(li, k, k, s, 0);
                    view.deinit();
                }
                written += step;
            }
        }
    };
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var short = try KVCache.init(std.testing.allocator, 3);
    defer short.deinit();
    var long = try KVCache.init(std.testing.allocator, 3);
    defer long.deinit();
    try Helper.fill(&short, s, 3, 8);
    try Helper.fill(&long, s, 3, 12);
    var layer_hex: [3]tape.Hex = undefined;
    for (&layer_hex, 0..) |*slot, i| {
        slot.* = try kvLayerHex(&short, i, 8, s);
        try std.testing.expect(!std.mem.eql(u8, slot, &(try kvLayerHex(&long, i, 8, s))));
    }
    try std.testing.expect(!std.mem.eql(u8, &layer_hex[0], &layer_hex[1]));
    try std.testing.expect(!std.mem.eql(u8, &layer_hex[0], &(try kvLayerHex(&short, 0, 7, s))));
    var again = try KVCache.init(std.testing.allocator, 3);
    defer again.deinit();
    try Helper.fill(&again, s, 3, 8);
    for (layer_hex, 0..) |want, i| try std.testing.expectEqualSlices(u8, &want, &(try kvLayerHex(&again, i, 8, s)));
    // A restore fills the storage buffers and leaves the views empty until the next append.
    for (again.entries) |*e| {
        inline for (.{ &e.key_view, &e.value_view, &e.key_scales_view, &e.key_biases_view, &e.value_scales_view, &e.value_biases_view }) |v| {
            _ = mlx.mlx_array_free(v.*);
            v.* = mlx.mlx_array_new();
        }
    }
    for (layer_hex, 0..) |want, i| try std.testing.expectEqualSlices(u8, &want, &(try kvLayerHex(&again, i, 8, s)));
}
