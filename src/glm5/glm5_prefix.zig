//! GLM prefix-cache state. A restore point P is a multiple of 4 (an IndexPool boundary), so the
//! state there is the KDA conv and recurrence of every linear layer, captured as an
//! `SSMCheckpoint`, plus latent rows [0,P) and pooled rows [0,P/4): a prefix of the entry's
//! `MlaRows`, which serve every checkpoint of the entry.
const std = @import("std");
const mlx = @import("../mlx.zig");
const mlx_pages = @import("../mlx_pages.zig");
const forward = @import("glm5_forward.zig");
const restore_dump = @import("../restore_dump.zig");
const trunk_mod = @import("../trunk.zig");
const Arr = mlx.mlx_array;
const KVQuantConfig = @import("../kv_quant.zig").KVQuantConfig;
const nil = Arr{ .ctx = null };
const KVCache = trunk_mod.KVCache;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const SSMCheckpoint = trunk_mod.SSMCheckpoint;
const io_util = @import("../io_util.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const log = @import("../log.zig");
const ssmCheckpointBytes = trunk_mod.ssmCheckpointBytes;
const pc = @import("../prefix_cache.zig");
const prefix_arch = @import("../arch/prefix.zig");
const flags = @import("glm5_flags.zig");
const rounds = @import("glm5_generate.zig");
const expectError = @import("../test_expect.zig").expectError;

/// The live request a lookup restores into.
pub const State = *forward.Request;

pub fn reset(request: State) void {
    request.reset();
}

/// The request as a restore tape digests it: the KDA pair of every layer and the MLA rows below `processed`.
pub fn stateDigest(request: State, h: *std.crypto.hash.sha2.Sha256, s: mlx.mlx_stream) !void {
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, request.offset)));
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, request.latent_bits)));
    for (request.layers) |*layer| {
        const a = &layer.attention;
        h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, a.processed)));
        try restore_dump.feedArray(h, layer.recurrent.conv_state, s);
        try restore_dump.feedArray(h, layer.recurrent.ssm_state, s);
        for ([_]Arr{ a.latent.array, a.latent_scales.array, a.latent_biases.array }) |rows| try restore_dump.feedRows(h, rows, 0, a.processed, s);
        try restore_dump.feedRows(h, a.pooled.array, 0, a.processed / pool_size, s);
        for ([_]Arr{ a.tail_keys, a.tail_gates, a.pool_tail }) |tail| try restore_dump.feedArray(h, tail, s);
    }
}

pub const pool_size: usize = 4;

pub fn captureRequest(allocator: std.mem.Allocator, request: *forward.Request, pos: usize, s: mlx.mlx_stream) !SSMCheckpoint {
    if (request.offset != pos) return error.GlmCachePositionMismatch;
    return captureKda(allocator, request, s);
}

pub fn restorableAt(pos: usize) bool {
    return pos % pool_size == 0;
}

pub fn requestCheckpointStride() usize {
    return rounds.glm_checkpoint_stride;
}

pub fn requestCaptureStride() usize {
    return rounds.glm_capture_stride;
}

pub fn requestCaptureBackoff(cap: u32, offset: usize, prompt_len: usize) usize {
    return rounds.glmCaptureSchedule(rounds.glm_capture_stride, cap, offset, prompt_len).backoff;
}

pub const requestChunkEnd = rounds.glmChunkEnd;

/// KDA states one entry or one prefill holds in memory: each is 141 MiB of FP32 state. The SSD tier keeps
/// every restore point beyond it.
pub const checkpoint_cap: u32 = 8;

/// KDA states an SSD-only prefill holds in RAM at once: the checkpoint just taken and the one before it,
/// whose write may still be landing. Older ones are on SSD and their RAM copy is released.
pub const checkpoint_ram_held: u32 = 2;

/// KDA checkpoints the RAM tier's hot entry keeps (the newest) when an SSD tier holds the rest.
pub const checkpoint_hot_kept: u32 = pc.CHECKPOINT_HOT_KEPT;

pub fn checkpointMax(global: u32) u32 {
    return if (global == 0) checkpoint_cap else @min(global, checkpoint_cap);
}

/// MLA rows a commit copies: a restore resumes from a checkpoint, so the rows past the newest one are
/// never read.
pub fn commitRows(cps: []const trunk_mod.SSMCheckpoint, offset: usize) usize {
    var newest: usize = 0;
    for (cps) |cp| newest = @max(newest, cp.pos);
    return @min(newest, offset / pool_size * pool_size);
}

/// What one captured token costs: the bytes `MlaRows.capture` copies per row, rounded up.
pub fn rowBytesOf(request: *const forward.Request) u64 {
    var per_row: u64 = 0;
    var per_pool: u64 = 0;
    for (request.layers) |*layer| {
        const st = &layer.attention;
        if (st.processed == 0) continue;
        for ([_]Arr{ st.latent.array, st.latent_scales.array, st.latent_biases.array, st.pooled.array }, [_]*u64{ &per_row, &per_row, &per_row, &per_pool }) |a, acc| {
            if (a.ctx == null or mlx.mlx_array_size(a) == 0) continue;
            acc.* += @as(u64, mlx.mlx_array_size(a)) * mlx.mlx_array_itemsize(a) / @as(u64, @intCast(mlx.getShape(a)[0]));
        }
    }
    return per_row + (per_pool + pool_size - 1) / pool_size;
}

/// `cps` without those past `len`, whose KDA state nothing can restore; the rest are freed.
pub fn keepThrough(allocator: std.mem.Allocator, cps: []trunk_mod.SSMCheckpoint, len: usize) []trunk_mod.SSMCheckpoint {
    var kept: usize = 0;
    while (kept < cps.len and cps[kept].pos <= len) kept += 1;
    if (kept == cps.len) return cps;
    const shrunk = allocator.dupe(trunk_mod.SSMCheckpoint, cps[0..kept]) catch return cps;
    for (cps[kept..]) |*cp| cp.deinit(allocator);
    allocator.free(cps);
    return shrunk;
}

/// The request's KDA state at its current offset, as owned copies (MLA slots stay empty).
pub fn captureKda(allocator: std.mem.Allocator, request: *const forward.Request, s: mlx.mlx_stream) !trunk_mod.SSMCheckpoint {
    if (request.failed) return error.GlmRequestNeedsReset;
    if (request.offset % pool_size != 0) return error.GlmCheckpointOffPool;
    const layers = try allocator.alloc(trunk_mod.SSMCacheEntrySnapshot, request.layers.len);
    var built: usize = 0;
    errdefer {
        for (layers[0..built]) |*l| trunk_mod.ssmSnapshotDeinit(l);
        allocator.free(layers);
    }
    const evals = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(evals);
    for (request.layers, layers) |*src, *out| {
        out.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = src.recurrent.initialized };
        built += 1;
        if (!src.recurrent.initialized) continue;
        for ([_]Arr{ src.recurrent.conv_state, src.recurrent.ssm_state }, [_]*Arr{ &out.conv_state, &out.ssm_state }) |live, dst| {
            const copy = try bitsOwnedCopy(live, s);
            _ = mlx.mlx_array_free(dst.*);
            dst.* = copy;
            try mlx.check(mlx.mlx_vector_array_append_value(evals, copy));
        }
    }
    try mlx.check(mlx.mlx_eval(evals));
    return .{ .pos = request.offset, .layers = layers };
}

/// Installs a checkpoint's KDA state; its arrays are shared, never written.
pub fn restoreKda(request: *forward.Request, cp: *const trunk_mod.SSMCheckpoint, s: mlx.mlx_stream) !void {
    if (cp.layers.len != request.layers.len) return error.SsmCheckpointLayerMismatch;
    for (request.layers, cp.layers) |*dst, *src| try trunk_mod.ssmRestore(&dst.recurrent, src, s);
}

/// The request as it stood at `cp.pos`; a failure leaves it reset.
pub fn restore(request: *forward.Request, rows: *const MlaRows, cp: *const trunk_mod.SSMCheckpoint, s: mlx.mlx_stream) !void {
    try rows.restore(request, cp.pos);
    errdefer request.reset();
    try restoreKda(request, cp, s);
}

/// MLA rows [0, len) of every layer: latent (BF16, or kv8/kv6 codes with scales and biases) and
/// pooled index keys, plus empty IndexPool tails of the right width.
pub const MlaRows = struct {
    allocator: std.mem.Allocator,
    layers: []Layer,
    len: usize,
    latent_bits: u8,

    pub const Layer = struct {
        latent: Arr = nil,
        scales: Arr = nil,
        biases: Arr = nil,
        pooled: Arr = nil,
        tail_keys: Arr = nil,
        tail_gates: Arr = nil,

        fn arrays(self: *Layer) [6]*Arr {
            return .{ &self.latent, &self.scales, &self.biases, &self.pooled, &self.tail_keys, &self.tail_gates };
        }
    };

    /// Owned copies of the request's first `len` rows (`len` <= offset, a multiple of 4): a
    /// shared slice would keep the request's whole reservation alive and bill only `len`.
    pub fn capture(allocator: std.mem.Allocator, request: *const forward.Request, len: usize, s: mlx.mlx_stream) !MlaRows {
        if (request.failed) return error.GlmRequestNeedsReset;
        if (len % pool_size != 0 or len > request.offset or len == 0) return error.GlmCheckpointOffPool;
        var out = try empty(allocator, request.layers.len, len, request.latent_bits);
        errdefer out.deinit();
        const evals = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(evals);
        for (request.layers, out.layers) |*src, *dst| {
            const st = &src.attention;
            if (st.processed == 0) continue;
            if (st.processed != request.offset or st.tail_keys.ctx == null or st.tail_gates.ctx == null) return error.InvalidGlmAttentionShape;
            const sources = [_]Arr{ st.latent.array, st.latent_scales.array, st.latent_biases.array, st.pooled.array };
            const rows = [_]usize{ len, len, len, len / pool_size };
            for (sources, rows, dst.arrays()[0..4]) |source, n, field| {
                if (source.ctx == null or n == 0) continue;
                field.* = try rowsOwned(source, 0, n, s);
                try mlx.check(mlx.mlx_vector_array_append_value(evals, field.*));
            }
            for ([_]Arr{ st.tail_keys, st.tail_gates }, dst.arrays()[4..6]) |source, field| field.* = try rowsOwned(source, 0, 0, s);
        }
        try mlx.check(mlx.mlx_eval(evals));
        return out;
    }

    /// Rows [0, len) of the request's own buffers, shared rather than copied, for the SSD flush.
    /// The share keeps the request's whole reservation alive and makes a later write to it copy,
    /// so it lives from the commit to the flush after the response, while the request is done.
    pub fn shareLive(allocator: std.mem.Allocator, request: *const forward.Request, len: usize, s: mlx.mlx_stream) !MlaRows {
        if (request.failed) return error.GlmRequestNeedsReset;
        if (len % pool_size != 0 or len > request.offset or len == 0) return error.GlmCheckpointOffPool;
        var out = try empty(allocator, request.layers.len, len, request.latent_bits);
        errdefer out.deinit();
        for (request.layers, out.layers) |*src, *dst| {
            const st = &src.attention;
            if (st.processed == 0) continue;
            if (st.processed != request.offset) return error.InvalidGlmAttentionShape;
            const sources = [_]Arr{ st.latent.array, st.latent_scales.array, st.latent_biases.array, st.pooled.array };
            const rows = [_]usize{ len, len, len, len / pool_size };
            for (sources, rows, dst.arrays()[0..4]) |source, n, field| {
                if (source.ctx == null or n == 0) continue;
                field.* = try rowsView(source, 0, n, s);
            }
        }
        return out;
    }

    fn empty(allocator: std.mem.Allocator, count: usize, len: usize, bits: u8) !MlaRows {
        const layers = try allocator.alloc(Layer, count);
        @memset(layers, .{});
        return .{ .allocator = allocator, .layers = layers, .len = len, .latent_bits = bits };
    }

    pub fn deinit(self: *MlaRows) void {
        self.releaseHandles();
        self.allocator.free(self.layers);
        self.layers = &.{};
    }

    /// Drops every handle, keeping the layer table: the move half of a checkout.
    pub fn releaseHandles(self: *MlaRows) void {
        for (self.layers) |*layer| for (layer.arrays()) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
            a.* = nil;
        };
    }

    /// A second owner of the same buffers.
    pub fn share(self: *const MlaRows) !MlaRows {
        var out = try empty(self.allocator, self.layers.len, self.len, self.latent_bits);
        errdefer out.deinit();
        for (self.layers, out.layers) |*src, *dst| {
            var from = src.*;
            for (from.arrays(), dst.arrays()) |a, b| if (a.ctx != null) {
                b.* = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(b, a.*));
            };
        }
        return out;
    }

    pub fn bytes(self: *const MlaRows) u64 {
        var total: u64 = 0;
        for (self.layers) |*layer| {
            var l = layer.*;
            for (l.arrays()) |a| if (a.ctx != null) {
                total += @as(u64, mlx.mlx_array_size(a.*)) * mlx.mlx_array_itemsize(a.*);
            };
        }
        return total;
    }

    /// What one retained token costs; a trimmed copy holds exactly `len * rowBytes()`.
    pub fn rowBytes(self: *const MlaRows) u64 {
        return if (self.len == 0) 0 else self.bytes() / self.len;
    }

    /// Owned copies of the first `len` rows (a multiple of 4).
    pub fn trimmedCopy(self: *const MlaRows, len: usize, s: mlx.mlx_stream) !MlaRows {
        if (len % pool_size != 0 or len > self.len or len == 0) return error.GlmCheckpointOffPool;
        var out = try empty(self.allocator, self.layers.len, len, self.latent_bits);
        errdefer out.deinit();
        const evals = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(evals);
        for (self.layers, out.layers) |*src, *dst| {
            var from = src.*;
            const rows = [_]usize{ len, len, len, len / pool_size, 0, 0 };
            for (from.arrays(), dst.arrays(), rows) |a, b, n| if (a.ctx != null) {
                b.* = try rowsOwned(a.*, 0, n, s);
                try mlx.check(mlx.mlx_vector_array_append_value(evals, b.*));
            };
        }
        try mlx.check(mlx.mlx_eval(evals));
        return out;
    }

    /// Binds rows [0, pos) into a reset request's MLA layers; the first append copies them.
    pub fn restore(self: *const MlaRows, request: *forward.Request, pos: usize) !void {
        if (pos % pool_size != 0 or pos > self.len or pos == 0 or request.layers.len != self.layers.len) return error.GlmCheckpointOffPool;
        request.reset();
        try request.setLatentBits(self.latent_bits);
        errdefer request.reset();
        for (self.layers, request.layers) |*src, *dst| {
            if (src.latent.ctx == null) continue;
            var from = src.*;
            const st = &dst.attention;
            const rows = [_]*mlx_pages.InPlace{ &st.latent, &st.latent_scales, &st.latent_biases, &st.pooled };
            const tails = [_]*Arr{ &st.tail_keys, &st.tail_gates };
            for (from.arrays()[0..4], rows) |a, b| if (a.ctx != null) {
                var shared = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(shared);
                try mlx.check(mlx.mlx_array_set(&shared, a.*));
                b.* = mlx_pages.InPlace.adopt(shared, .paged);
            };
            for (from.arrays()[4..6], tails) |a, b| if (a.ctx != null) {
                b.* = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(b, a.*));
            };
            st.processed = pos;
        }
        request.offset = pos;
    }
};

/// The SSD tier keeps MLA rows as a dense pseudo-cache of two entries per layer: entry 2i holds
/// the latent (BF16, or kv8/kv6 codes) as keys and the pooled keys, one pool per four rows, as values;
/// entry 2i+1 holds the quantized scales and biases. Its quant key keeps the latent widths apart.
pub fn diskQuant(bits: u8) KVQuantConfig {
    return if (bits == 0) KVQuantConfig.dense else .{ .scheme = .off, .bits = bits, .group_size = 64 };
}

/// Views of `rows` in the disk layout; free with `freeDiskEntries`.
pub fn diskEntries(allocator: std.mem.Allocator, rows: *const MlaRows) ![]trunk_mod.KVCacheEntry {
    const out = try allocator.alloc(trunk_mod.KVCacheEntry, rows.layers.len * 2);
    for (out) |*e| e.* = trunk_mod.newEmptyKVEntry();
    errdefer freeDiskEntries(allocator, out);
    for (rows.layers, 0..) |*layer, i| {
        if (layer.latent.ctx == null) continue;
        const pair = [_][2]Arr{ .{ layer.latent, layer.pooled }, .{ layer.scales, layer.biases } };
        for (pair, out[2 * i ..][0..2]) |arrays, *e| {
            if (arrays[0].ctx == null) continue;
            try asTokenRows(&e.keys, arrays[0], rows.len);
            try asTokenRows(&e.values, arrays[1], rows.len);
            e.offset = rows.len;
            e.initialized = true;
        }
    }
    return out;
}

pub fn freeDiskEntries(allocator: std.mem.Allocator, entries: []trunk_mod.KVCacheEntry) void {
    for (entries) |*e| trunk_mod.resetKVEntry(e);
    allocator.free(entries);
}

/// Takes the rows a disk restore filled into `cache` (the `diskEntries` layout).
pub fn rowsFromDisk(allocator: std.mem.Allocator, cache: *trunk_mod.KVCache, bits: u8) !MlaRows {
    const len = cache.step;
    if (len % pool_size != 0 or len == 0 or cache.entries.len % 2 != 0) return error.GlmCheckpointOffPool;
    var out = try MlaRows.empty(allocator, cache.entries.len / 2, len, bits);
    errdefer out.deinit();
    const s = mlx.gpuStream();
    for (out.layers, 0..) |*layer, i| {
        const main = &cache.entries[2 * i];
        if (!main.initialized) continue;
        const width: c_int = mlx.getShape(main.values.array)[3] * @as(c_int, pool_size);
        layer.latent = try restoredRows(main.keys.array, len, &.{ @intCast(len), mlx.getShape(main.keys.array)[3] }, s);
        layer.pooled = try restoredRows(main.values.array, len, &.{ @intCast(len / pool_size), width }, s);
        const quant = &cache.entries[2 * i + 1];
        if (quant.initialized) {
            layer.scales = try restoredRows(quant.keys.array, len, &.{ @intCast(len), mlx.getShape(quant.keys.array)[3] }, s);
            layer.biases = try restoredRows(quant.values.array, len, &.{ @intCast(len), mlx.getShape(quant.values.array)[3] }, s);
        }
        for ([_]*Arr{ &layer.tail_keys, &layer.tail_gates }) |tail| {
            tail.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(tail, &[_]c_int{ 0, width }, 2, mlx.mlx_array_dtype(layer.pooled), s));
        }
    }
    return out;
}

fn asTokenRows(dst: *mlx_pages.InPlace, src: Arr, len: usize) !void {
    const n: usize = @intCast(mlx.mlx_array_size(src));
    const rows = try reshaped(src, &.{ 1, 1, @intCast(len), @intCast(n / len) }, mlx.gpuStream());
    dst.deinit();
    dst.* = mlx_pages.InPlace.adopt(rows, .paged);
}

/// The first `len` rows of a restored `[1, 1, rows, w]` buffer as `shape`: an SSD restore holds its rows on MLX's page
/// grid (`DiskTier.restoredRows`), past `len`.
fn restoredRows(src: Arr, len: usize, shape: []const c_int, s: mlx.mlx_stream) !Arr {
    const sh = mlx.getShape(src);
    if (sh[2] == len) return reshaped(src, shape, s);
    var head = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(head);
    try mlx.check(mlx.mlx_slice(&head, src, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ sh[0], sh[1], @intCast(len), sh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
    const out = try reshaped(head, shape, s);
    defer _ = mlx.mlx_array_free(out);
    // An owned copy: a view would keep the restore's whole buffer alive.
    return @import("../mlx_util.zig").materializedOwnedCopy(s, out);
}

fn reshaped(src: Arr, shape: []const c_int, s: mlx.mlx_stream) !Arr {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, src, shape.ptr, shape.len, s));
    return out;
}

/// An owned copy that keeps every bit: adding a float zero turns -0.0 into +0.0, and a restored
/// state carries that into the next chunk.
fn bitsOwnedCopy(x: Arr, s: mlx.mlx_stream) !Arr {
    const dtype = mlx.mlx_array_dtype(x);
    const raw_dtype: mlx.mlx_dtype = switch (dtype) {
        .bfloat16, .float16 => .uint16,
        .float32 => .uint32,
        else => dtype,
    };
    var raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(raw);
    try mlx.check(mlx.mlx_view(&raw, x, raw_dtype, s));
    const copy = try trunk_mod.materializedOwnedCopy(s, raw);
    if (raw_dtype == dtype) return copy;
    defer _ = mlx.mlx_array_free(copy);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_view(&out, copy, dtype, s));
    return out;
}

/// An owned copy of rows [from, to) on axis 0.
fn rowsOwned(x: Arr, from: usize, to: usize, s: mlx.mlx_stream) !Arr {
    const sliced = try rowsView(x, from, to, s);
    defer _ = mlx.mlx_array_free(sliced);
    return bitsOwnedCopy(sliced, s);
}

/// Rows [from, to) on axis 0, a view of `x`'s buffer.
fn rowsView(x: Arr, from: usize, to: usize, s: mlx.mlx_stream) !Arr {
    const sh = mlx.getShape(x);
    var sliced = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sliced);
    var start: [4]c_int = @splat(0);
    var stop: [4]c_int = @splat(0);
    const strides: [4]c_int = @splat(1);
    @memcpy(stop[0..sh.len], sh);
    start[0] = @intCast(from);
    stop[0] = @intCast(to);
    try mlx.check(mlx.mlx_slice(&sliced, x, &start, sh.len, &stop, sh.len, &strides, sh.len, s));
    return sliced;
}

/// The per-entry rows the cache holds for a GLM entry.
pub const Rows = MlaRows;

fn tierRows(rows: ?MlaRows) ?prefix_arch.Rows {
    return if (rows) |r| prefix_arch.Rows.ofName("glm5", r) else null;
}

/// A `(position, bytes)` checkpoint pair, priced with the bytes of every checkpoint at or below it.
const PricedPair = struct {
    pos: usize,
    cum: u64,
    at: usize,

    fn before(_: void, a: PricedPair, b: PricedPair) bool {
        if (a.pos != b.pos) return a.pos < b.pos;
        return a.at < b.at;
    }
};

/// The MLA rows (a checkpoint position) a GLM commit keeps, chosen before anything is copied.
/// `budget` 0 keeps every row. A RAM tier keeps the rows, its checkpoints and the window within
/// `budget`, as `commitImpl`'s trim does, shedding checkpoints to fit; the SSD tier (`disk`)
/// keeps every checkpoint at or below the rows, so it prices all of them.
pub fn glmCommitLenFor(
    policy: trunk_mod.ThinPolicy,
    budget: u64,
    disk: bool,
    newest: usize,
    row_bytes: u64,
    window_bytes: u64,
    positions: []const usize,
    cp_bytes: []const u64,
) ?usize {
    if (newest == 0) return null;
    if (budget == 0) return newest;
    if (!disk) {
        var cps_total: u64 = 0;
        for (cp_bytes) |b| cps_total += b;
        if (@as(u64, newest) * row_bytes + cps_total + window_bytes <= budget) return newest;
        return pc.HotPrefixCache.trimLenForBudgetPure(budget -| window_bytes, newest, row_bytes, positions, cp_bytes, policy, null);
    }
    var sum_le_newest: u64 = 0;
    var sum_lt_newest: u64 = 0;
    var sorted = true;
    for (positions, cp_bytes, 0..) |q, b, idx| {
        if (idx > 0 and q < positions[idx - 1]) sorted = false;
        if (q <= newest) {
            sum_le_newest += b;
            if (q < newest) sum_lt_newest += b;
        }
    }
    if (@as(u64, newest) * row_bytes + window_bytes + sum_le_newest <= budget) return newest;
    if (sorted) {
        var running = sum_lt_newest;
        var k = positions.len;
        while (k > 0 and positions[k - 1] >= newest) k -= 1;
        while (k > 0) {
            const p = positions[k - 1];
            if (@as(u64, p) * row_bytes + running <= budget) return p;
            while (k > 0 and positions[k - 1] == p) {
                k -= 1;
                running -= cp_bytes[k];
            }
        }
        return null;
    }
    // Unsorted: one sort of `(pos, bytes)` pairs prices every distinct position once, then a linear walk over the
    // original indices answers exactly what the O(K^2) rescan did: the first (highest) original index under `newest`
    // whose position and every checkpoint at or below it fit. Only checkpoints under `newest` can matter, so the rest
    // never enter the buffers.
    var pair_buf: [pc.HotPrefixCache.SHED_SIM_MAX]PricedPair = undefined;
    var cum_at: [pc.HotPrefixCache.SHED_SIM_MAX]u64 = undefined;
    if (positions.len > pair_buf.len) {
        // Too many checkpoints for the stack buffers (`glmLenFor` never passes this many, but this is `pub`): the exact
        // O(K^2) scan, no buffers.
        var k = positions.len;
        while (k > 0) {
            k -= 1;
            const p = positions[k];
            if (p >= newest) continue;
            var cum: u64 = 0;
            for (positions, cp_bytes) |q, b| {
                if (q <= p) cum += b;
            }
            if (@as(u64, p) * row_bytes + cum <= budget) return p;
        }
        return null;
    }
    var n: usize = 0;
    for (positions, cp_bytes, 0..) |q, b, idx| {
        if (q >= newest) continue;
        pair_buf[n] = .{ .pos = q, .cum = b, .at = idx };
        n += 1;
    }
    std.sort.pdq(PricedPair, pair_buf[0..n], {}, PricedPair.before);
    // `cum_at` becomes the bytes of every checkpoint at or below `pos`: one ascending pass over the equal positions.
    var running: u64 = 0;
    var i: usize = 0;
    while (i < n) {
        var j = i;
        while (j < n and pair_buf[j].pos == pair_buf[i].pos) : (j += 1) running += pair_buf[j].cum;
        while (i < j) : (i += 1) cum_at[pair_buf[i].at] = running;
    }
    var k = positions.len;
    while (k > 0) {
        k -= 1;
        if (positions[k] < newest and @as(u64, positions[k]) * row_bytes + cum_at[k] <= budget) return positions[k];
    }
    return null;
}

/// The rows a GLM commit copies into the RAM tier (`glmCommitLenFor` at its budget); null with
/// RAM retention off or nothing that fits.
pub fn glmCommitLen(self: *const pc.HotPrefixCache, cps: []const SSMCheckpoint, offset: usize, row_bytes: u64, window_bytes: u64) ?usize {
    if (!self.ram_enabled) return null;
    return glmLenFor(self, cps, offset, self.max_kv_bytes, false, row_bytes, window_bytes);
}

/// The rows a GLM commit hands the SSD tier: through the newest checkpoint whose rows, every
/// checkpoint at or below and the window fit the tier's byte budget. The flush reads them from
/// the request's own buffers, piece by piece.
pub fn glmDiskLen(self: *const pc.HotPrefixCache, cps: []const SSMCheckpoint, offset: usize, row_bytes: u64, window_bytes: u64) ?usize {
    const d = if (self.disk) |*dd| dd else return null;
    return glmLenFor(self, cps, offset, d.max_bytes, true, row_bytes, window_bytes);
}

pub fn glmLenFor(self: *const pc.HotPrefixCache, cps: []const SSMCheckpoint, offset: usize, budget: u64, disk: bool, row_bytes: u64, window_bytes: u64) ?usize {
    if (cps.len > pc.HotPrefixCache.SHED_SIM_MAX) return null;
    var pos_buf: [pc.HotPrefixCache.SHED_SIM_MAX]usize = undefined;
    var byte_buf: [pc.HotPrefixCache.SHED_SIM_MAX]u64 = undefined;
    for (cps, 0..) |*cp, i| {
        pos_buf[i] = cp.pos;
        // A released state is on the SSD tier already, and counts against its budget.
        byte_buf[i] = if (cp.isReleased()) cp.released_bytes else ssmCheckpointBytes(cp);
    }
    const newest = commitRows(cps, offset);
    // Beside an SSD tier the hot entry keeps only its newest checkpoints, so only those are priced.
    if (!disk and budget > 0 and newest > 0 and self.capturesLiveForDisk()) {
        var kept: u64 = 0;
        for (byte_buf[cps.len -| checkpoint_hot_kept..cps.len]) |b| kept += b;
        if (@as(u64, newest) * row_bytes + kept + window_bytes <= budget) return newest;
    }
    return glmCommitLenFor(self.cp_thin, budget, disk, newest, row_bytes, window_bytes, pos_buf[0..cps.len], byte_buf[0..cps.len]);
}

/// A GLM request restores its KDA state from the entry's checkpoints and its MLA rows from `Entry.rows`.
pub fn lookupAndRestoreGlm(
    self: *pc.HotPrefixCache,
    target_cache: *KVCache,
    target_moe_seq_offset: *usize,
    request: *forward.Request,
    s: mlx.mlx_stream,
    prompt_ids: []const u32,
    has_tools: bool,
    vision_key: u64,
    media_start: ?usize,
    media_chain: []const pc.MediaSpan,
    dflash_target: ?pc.DflashTarget,
    slot_id: ?usize,
    skip: bool,
) !pc.LookupResult {
    return self.lookupImpl(target_cache, target_moe_seq_offset, prefix_arch.recurrent("glm5", request), s, prompt_ids, has_tools, vision_key, media_start, media_chain, dflash_target, null, slot_id, skip, &.{}, .whole);
}

/// GLM's SSD arm: the entry whose highest persisted KDA checkpoint under the match beats the RAM
/// match restores its MLA rows and that checkpoint into buffers the request then owns.
pub fn restoreDisk(
    self: *pc.HotPrefixCache,
    d: *kv_disk_cache.DiskTier,
    request: *forward.Request,
    target_cache: *KVCache,
    ram_eff: usize,
    prompt_ids: []const u32,
    has_tools: bool,
    media_limits: kv_disk_cache.MediaLimits,
    dflash_target: ?pc.DflashTarget,
    s: mlx.mlx_stream,
) ?pc.LookupResult {
    const bits = flags.latentBits(target_cache.config) orelse return null;
    const quant = diskQuant(bits);
    const hm = d.bestHybridMatch(prompt_ids, has_tools, quant, @intCast(prompt_ids.len), media_limits) orelse return null;
    if (@as(usize, hm.cp) < ram_eff + kv_disk_cache.MIN_DISK_ADVANTAGE_TOKENS) return null;
    const sw = io_util.Stopwatch.init(d.io);
    var pseudo = KVCache.initWithConfig(self.allocator, @intCast(request.layers.len * 2), quant) catch return null;
    defer pseudo.deinit();
    const kda = self.allocator.alloc(SSMCacheEntry, request.layers.len) catch return null;
    for (kda) |*k| k.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
    defer {
        pc.HotPrefixCache.resetSsmEntries(kda);
        for (kda) |*k| {
            _ = mlx.mlx_array_free(k.conv_state);
            _ = mlx.mlx_array_free(k.ssm_state);
        }
        self.allocator.free(kda);
    }
    const refusals = mlx.memoryRefusals();
    const restored = d.restoreIntoKda(&pseudo, kda, hm.idx, hm.cp, s) catch |err| {
        log.warn("  [disk-cache] GLM restore failed: {s} — falling back to RAM/cold path\n", .{@errorName(err)});
        pc.HotPrefixCache.poisonUnreadable(d, hm.idx, err, refusals);
        return null;
    };
    var rows = rowsFromDisk(self.allocator, &pseudo, bits) catch return null;
    defer rows.deinit();
    rows.restore(request, restored) catch |err| {
        log.warn("  [disk-cache] GLM restore failed: {s} — falling back to RAM/cold path\n", .{@errorName(err)});
        request.reset();
        return null;
    };
    for (request.layers, kda) |*layer, *k| {
        std.mem.swap(mlx.mlx_array, &layer.recurrent.conv_state, &k.conv_state);
        std.mem.swap(mlx.mlx_array, &layer.recurrent.ssm_state, &k.ssm_state);
        layer.recurrent.initialized = k.initialized;
    }
    target_cache.truncate(0, s) catch {};
    target_cache.step = restored;
    self.last_restored_disk_id = d.entries.items[hm.idx].id;
    log.info("  [disk-cache] restored {d}/{d} tokens from SSD in {d}ms (glm kda@{d})\n", .{ restored, prompt_ids.len, sw.read() / std.time.ns_per_ms, hm.cp });
    return .{
        .matched = restored,
        .full_match = false,
        .dflash_base = pc.HotPrefixCache.diskRestoreSpec(d, hm.idx, dflash_target, restored, s, .dflash),
        .slot_owned = true,
    };
}

/// Installs the entry's MLA rows and KDA state at the highest checkpoint under `restore_cap`; 0 when none serves.
pub fn restoreEntry(self: *pc.HotPrefixCache, request: State, e: *pc.Entry, restore_cap: usize, prompt_ids: []const u32) !usize {
    _ = prompt_ids;
    if (comptime !prefix_arch.has("glm5")) unreachable;
    const rows = if (e.rows) |*r| r.asName("glm5") else return 0;
    const cps = e.ssm_checkpoints orelse return 0;
    const cp = pc.HotPrefixCache.highestCheckpointAtOrBelow(cps, @min(restore_cap, rows.len)) orelse return 0;
    try restore(request, rows, cp, self.arraysStream());
    return cp.pos;
}

/// A GLM commit: `cps` are its KDA checkpoints and `rows` the MLA rows below them, for both
/// tiers; ownership of both transfers to the cache on every outcome.
pub fn commitGlm(
    self: *pc.HotPrefixCache,
    source_cache: *const KVCache,
    tokens: []const u32,
    has_tools: bool,
    vision_key: u64,
    cache_key: u64,
    media_start: ?usize,
    cps: []SSMCheckpoint,
    rows: MlaRows,
    dflash: ?pc.DflashCommit,
    prompt_len: usize,
) !pc.CommitStatus {
    return self.commitImpl(source_cache, tokens, has_tools, vision_key, cache_key, media_start, cps, dflash, null, prompt_len, .{}, .{ .ram = tierRows(rows) });
}

/// `commitGlm` with each tier's own rows: `ram_rows` within the RAM budget (`glmCommitLen`),
/// `disk_rows` through the newest checkpoint the SSD tier keeps (`glmDiskLen`). Either may be
/// null; `cps` cover the longer.
pub fn commitGlmTiers(
    self: *pc.HotPrefixCache,
    source_cache: *const KVCache,
    tokens: []const u32,
    has_tools: bool,
    vision_key: u64,
    cache_key: u64,
    media_start: ?usize,
    cps: []SSMCheckpoint,
    ram_rows: ?MlaRows,
    disk_rows: ?MlaRows,
    dflash: ?pc.DflashCommit,
    prompt_len: usize,
) !pc.CommitStatus {
    return self.commitImpl(source_cache, tokens, has_tools, vision_key, cache_key, media_start, cps, dflash, null, prompt_len, .{}, .{ .ram = tierRows(ram_rows), .disk = tierRows(disk_rows) });
}

/// Flush the most recent commit to the SSD tier. Called by the scheduler
/// AFTER `markFinished` (the client already has its response) — the
/// chunk-append is bounded (partial tail + new chunks) but synchronous on
/// the inference thread. Snapshot arrays are refcount-shared with the RAM
/// entry, so slicing them here reads the same buffers the commit captured.
/// A GLM entry goes to disk as its MLA rows in the dense disk layout beside its KDA checkpoints.
/// `whole` writes every piece now, writer or not (`DiskTier.appendCommitWhole`).
pub fn persistGlm(d: *kv_disk_cache.DiskTier, rows: *const MlaRows, tokens: []const u32, has_tools: bool, media: pc.MediaStamp, cps: ?[]SSMCheckpoint, dflash: ?kv_disk_cache.SpecCommit, whole: bool, s: mlx.mlx_stream) !kv_disk_cache.PersistOutcome {
    const entries = try diskEntries(d.allocator, rows);
    defer freeDiskEntries(d.allocator, entries);
    const quant = diskQuant(rows.latent_bits);
    return d.appendCommitWith(.{
        .kv_entries = entries,
        .step = rows.len,
        .config = quant,
        .tokens = tokens,
        .has_tools = has_tools,
        .ssm_checkpoints = cps,
        .dflash_snap = dflash,
        .vision_key = media.key,
        .media_start = media.start,
    }, s, .{ .whole = whole });
}

pub const persistRows = persistGlm;

/// GLM's prefill write-through: the rows through `request.offset` and the checkpoints so far go to the SSD tier
/// as the prefill produces them, and every checkpoint but the newest leaves RAM. `entry_id` follows the entry
/// across calls. Best effort: a failure leaves the checkpoints for the commit after the response.
pub fn writeThroughGlm(
    self: *pc.HotPrefixCache,
    entry_id: *?u64,
    request: *const forward.Request,
    prompt: []const u32,
    has_tools: bool,
    media: pc.MediaStamp,
    cps: []SSMCheckpoint,
    s: mlx.mlx_stream,
) void {
    const d = if (self.disk) |*dd| dd else return;
    const len = prompt.len / pool_size * pool_size;
    // Below the tier's floor nothing is written yet, so no state may be freed.
    if (cps.len == 0 or len < kv_disk_cache.MIN_PERSIST_TOKENS) return;
    defer d.settleCheckpoints(entry_id.*, cps);
    var rows = MlaRows.shareLive(self.allocator, request, len, s) catch |err| {
        log.warn("  [disk-cache] GLM prefill write-through rows not shared: {s}\n", .{@errorName(err)});
        return;
    };
    defer rows.deinit();
    _ = persistGlm(d, &rows, prompt[0..len], has_tools, media, cps, null, false, s) catch |err| {
        log.warn("  [disk-cache] GLM prefill write-through failed: {s}\n", .{@errorName(err)});
        return;
    };
    if (d.last_store_id) |id| entry_id.* = id;
}

const testing = std.testing;
const model_weights = @import("../model_weights.zig");

fn testIds(tokens: []const u32) Arr {
    return mlx.mlx_array_new_data(tokens.ptr, &[_]c_int{ 1, @intCast(tokens.len) }, 2, .uint32);
}

pub fn servedRequest(bits: u8) !forward.Request {
    var req = try forward.Request.init(testing.allocator, 4);
    errdefer req.deinit();
    req.dense_prefill = true;
    req.prefill_async = true;
    try req.setLatentBits(bits);
    return req;
}

/// Forwards `tokens` in `chunks`-long pieces from the request's offset; returns the last logits.
pub fn prefill(net: *const forward.Model, req: *forward.Request, tokens: []const u32, chunks: []const usize) !Arr {
    var at: usize = 0;
    var last: Arr = nil;
    errdefer if (last.ctx != null) {
        _ = mlx.mlx_array_free(last);
    };
    for (chunks) |n| {
        const ids = testIds(tokens[at .. at + n]);
        defer _ = mlx.mlx_array_free(ids);
        if (last.ctx != null) _ = mlx.mlx_array_free(last);
        last = try net.forwardLast(req, ids, true);
        at += n;
    }
    return last;
}

/// Every row a forward can read: latent and pooled rows below `processed`, tails, KDA state.
pub fn expectSameLogicalState(a: *forward.Request, b: *forward.Request) !void {
    const s = mlx.gpuStream();
    try testing.expectEqual(a.offset, b.offset);
    for (a.layers, b.layers) |*x, *y| {
        try testing.expectEqual(x.recurrent.initialized, y.recurrent.initialized);
        if (x.recurrent.initialized) {
            try forward.expectArrayBits(x.recurrent.conv_state, y.recurrent.conv_state);
            try forward.expectArrayBits(x.recurrent.ssm_state, y.recurrent.ssm_state);
        }
        const p = x.attention.processed;
        try testing.expectEqual(p, y.attention.processed);
        if (p == 0) continue;
        const pairs = [_][2]Arr{
            .{ x.attention.latent.array, y.attention.latent.array },
            .{ x.attention.latent_scales.array, y.attention.latent_scales.array },
            .{ x.attention.latent_biases.array, y.attention.latent_biases.array },
            .{ x.attention.pooled.array, y.attention.pooled.array },
        };
        for (pairs, [_]usize{ p, p, p, p / pool_size }) |pair, rows| {
            try testing.expectEqual(pair[0].ctx == null, pair[1].ctx == null);
            if (pair[0].ctx == null or rows == 0) continue;
            const l = try rowsOwned(pair[0], 0, rows, s);
            defer _ = mlx.mlx_array_free(l);
            const r = try rowsOwned(pair[1], 0, rows, s);
            defer _ = mlx.mlx_array_free(r);
            try forward.expectArrayBits(l, r);
        }
        try forward.expectArrayBits(x.attention.tail_keys, y.attention.tail_keys);
        try forward.expectArrayBits(x.attention.tail_gates, y.attention.tail_gates);
    }
}

test "GLM prefix restore at a chunk-aligned checkpoint continues exactly like a cold prefill, BF16 and kv8" {
    try mlx.requireGpu();
    var weights = model_weights.Weights.init(testing.allocator);
    defer weights.deinit();
    const cfg = try forward.nonzeroDecodeFixture(&weights);
    var net = try forward.Model.load(testing.allocator, cfg, &weights, mlx.gpuStream());
    defer net.deinit();
    // The committed turn and the next one share 18 tokens; the stale rows past the checkpoint differ.
    const first = [_]u32{ 1, 2, 3, 0, 2, 2, 1, 3, 0, 1, 1, 2, 3, 3, 0, 2, 1, 3, 0, 0 };
    const next = [_]u32{ 1, 2, 3, 0, 2, 2, 1, 3, 0, 1, 1, 2, 3, 3, 0, 2, 1, 3, 2, 1, 3, 1, 0, 2 };
    for ([_]u8{ 0, 8, 6 }) |bits| {
        var turn = try servedRequest(bits);
        defer turn.deinit();
        _ = mlx.mlx_array_free(try prefill(&net, &turn, &first, &.{8}));
        var cp8 = try captureKda(testing.allocator, &turn, mlx.gpuStream());
        defer cp8.deinit(testing.allocator);
        _ = mlx.mlx_array_free(try prefill(&net, &turn, first[8..], &.{ 8, 4 }));
        var rows = try MlaRows.capture(testing.allocator, &turn, 20, mlx.gpuStream());
        defer rows.deinit();
        turn.reset();

        var cold = try servedRequest(bits);
        defer cold.deinit();
        const want = try prefill(&net, &cold, &next, &.{ 8, 8, 8 });
        defer _ = mlx.mlx_array_free(want);

        var warm = try servedRequest(bits);
        defer warm.deinit();
        try restore(&warm, &rows, &cp8, mlx.gpuStream());
        try testing.expectEqual(@as(usize, 8), warm.offset);
        const got = try prefill(&net, &warm, next[8..], &.{ 8, 8 });
        defer _ = mlx.mlx_array_free(got);
        try forward.expectArrayBits(want, got);
        try expectSameLogicalState(&cold, &warm);
    }
}

test "GLM prefix rows bill exactly their rows and trim to a pool boundary" {
    try mlx.requireGpu();
    var weights = model_weights.Weights.init(testing.allocator);
    defer weights.deinit();
    const cfg = try forward.nonzeroDecodeFixture(&weights);
    var net = try forward.Model.load(testing.allocator, cfg, &weights, mlx.gpuStream());
    defer net.deinit();
    const tokens = [_]u32{ 1, 2, 3, 0, 2, 2, 1, 3, 0, 1, 1, 2, 3, 3, 0, 2, 1, 3, 0 };
    for ([_]u8{ 0, 8, 6 }) |bits| {
        var req = try servedRequest(bits);
        defer req.deinit();
        _ = mlx.mlx_array_free(try prefill(&net, &req, &tokens, &.{ 16, 3 }));
        try expectError(error.GlmCheckpointOffPool, captureKda(testing.allocator, &req, mlx.gpuStream()));
        try expectError(error.GlmCheckpointOffPool, MlaRows.capture(testing.allocator, &req, 18, mlx.gpuStream()));
        var rows = try MlaRows.capture(testing.allocator, &req, 16, mlx.gpuStream());
        defer rows.deinit();
        const latent = @import("glm5_latent.zig").rowBytes(cfg.mla_kv_lora_rank, bits);
        const pooled = cfg.indexer_head_dim * 2 / pool_size;
        try testing.expectEqual(@as(u64, latent + pooled), rows.rowBytes());
        try testing.expectEqual(rows.rowBytes(), rowBytesOf(&req));
        try testing.expectEqual(16 * rows.rowBytes(), rows.bytes());
        var short = try rows.trimmedCopy(8, mlx.gpuStream());
        defer short.deinit();
        try testing.expectEqual(8 * rows.rowBytes(), short.bytes());
        try expectError(error.GlmCheckpointOffPool, rows.trimmedCopy(6, mlx.gpuStream()));
        var twin = try rows.share();
        defer twin.deinit();
        twin.releaseHandles();
        try testing.expectEqual(@as(u64, 0), twin.bytes());
        try testing.expectEqual(16 * rows.rowBytes(), rows.bytes());
        var kda = try captureKdaAt(&net, bits, tokens[0..12]);
        defer kda.deinit(testing.allocator);
        var target = try servedRequest(bits);
        defer target.deinit();
        try expectError(error.GlmCheckpointOffPool, rows.restore(&target, 18));
        try expectError(error.GlmCheckpointOffPool, restore(&target, &short, &kda, mlx.gpuStream()));
        try restore(&target, &rows, &kda, mlx.gpuStream());
        try testing.expectEqual(@as(usize, 12), target.offset);
    }
}

test "GLM live rows for the SSD flush share the request's buffers and outlive its reset" {
    try mlx.requireGpu();
    var weights = model_weights.Weights.init(testing.allocator);
    defer weights.deinit();
    const cfg = try forward.nonzeroDecodeFixture(&weights);
    var net = try forward.Model.load(testing.allocator, cfg, &weights, mlx.gpuStream());
    defer net.deinit();
    const s = mlx.gpuStream();
    const tokens = [_]u32{ 1, 2, 3, 0, 2, 2, 1, 3, 0, 1, 1, 2, 3, 3, 0, 2, 1, 3, 0 };
    for ([_]u8{ 0, 8, 6 }) |bits| {
        var req = try servedRequest(bits);
        defer req.deinit();
        _ = mlx.mlx_array_free(try prefill(&net, &req, &tokens, &.{ 16, 3 }));
        try expectError(error.GlmCheckpointOffPool, MlaRows.shareLive(testing.allocator, &req, 18, s));
        var want = try MlaRows.capture(testing.allocator, &req, 16, s);
        defer want.deinit();
        try mlx.check(mlx.mlx_synchronize(s));
        var before: usize = 0;
        _ = mlx.mlx_get_active_memory(&before);
        var live = try MlaRows.shareLive(testing.allocator, &req, 16, s);
        defer live.deinit();
        for (live.layers) |*layer| for (layer.arrays()[0..4]) |a| if (a.ctx != null) {
            try mlx.check(mlx.mlx_array_eval(a.*));
        };
        // Views of buffers that already existed: nothing was copied.
        var after: usize = 0;
        _ = mlx.mlx_get_active_memory(&after);
        try testing.expectEqual(before, after);
        req.reset();
        try testing.expectEqual(want.bytes(), live.bytes());
        for (want.layers, live.layers) |*a, *b| {
            var x = a.*;
            var y = b.*;
            for (x.arrays()[0..4], y.arrays()[0..4]) |p, q| {
                try testing.expectEqual(p.ctx == null, q.ctx == null);
                if (p.ctx != null) try forward.expectArrayBits(p.*, q.*);
            }
        }
    }
}

test "a commit sheds the checkpoints above the rows it keeps" {
    try mlx.requireGpu();
    var weights = model_weights.Weights.init(testing.allocator);
    defer weights.deinit();
    const cfg = try forward.nonzeroDecodeFixture(&weights);
    var net = try forward.Model.load(testing.allocator, cfg, &weights, mlx.gpuStream());
    defer net.deinit();
    const tokens = [_]u32{ 1, 2, 3, 0, 2, 2, 1, 3, 0, 1, 1, 2, 3, 3, 0, 2, 1, 3, 0 };
    const cps = try testing.allocator.alloc(trunk_mod.SSMCheckpoint, 2);
    cps[0] = try captureKdaAt(&net, 8, tokens[0..8]);
    cps[1] = try captureKdaAt(&net, 8, tokens[0..16]);
    const kept = keepThrough(testing.allocator, cps, 12);
    defer {
        for (kept) |*cp| cp.deinit(testing.allocator);
        testing.allocator.free(kept);
    }
    try testing.expectEqual(@as(usize, 1), kept.len);
    try testing.expectEqual(@as(usize, 8), kept[0].pos);
}

fn captureKdaAt(net: *const forward.Model, bits: u8, tokens: []const u32) !trunk_mod.SSMCheckpoint {
    var req = try servedRequest(bits);
    defer req.deinit();
    _ = mlx.mlx_array_free(try prefill(net, &req, tokens, &.{tokens.len}));
    return captureKda(testing.allocator, &req, mlx.gpuStream());
}

test "GLM prefix checkpoints keep signed zeros of the KDA state" {
    var req = try forward.Request.init(testing.allocator, 1);
    defer req.deinit();
    const s = mlx.gpuStream();
    const conv = [_]u16{ 0x8000, 0x3f80, 0x8000, 0x0000 };
    const state = [_]u32{ 0x80000000, 0x3f800000, 0x00000000, 0x80000000 };
    try mlx.check(mlx.mlx_array_set(&req.layers[0].recurrent.conv_state, mlx.mlx_array_new_data(&conv, &[_]c_int{ 1, 1, 4 }, 3, .bfloat16)));
    try mlx.check(mlx.mlx_array_set(&req.layers[0].recurrent.ssm_state, mlx.mlx_array_new_data(&state, &[_]c_int{ 1, 1, 2, 2 }, 4, .float32)));
    req.layers[0].recurrent.initialized = true;
    req.offset = 4;
    var cp = try captureKda(testing.allocator, &req, s);
    defer cp.deinit(testing.allocator);
    try mlx.check(mlx.mlx_array_eval(cp.layers[0].ssm_state));
    try testing.expectEqualSlices(u32, &state, @ptrCast(mlx.mlx_array_data_float32(cp.layers[0].ssm_state).?[0..4]));
    var raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(raw);
    try mlx.check(mlx.mlx_view(&raw, cp.layers[0].conv_state, .uint16, s));
    try mlx.check(mlx.mlx_array_eval(raw));
    try testing.expectEqualSlices(u16, &conv, mlx.mlx_array_data_uint16(raw).?[0..4]);
}

test "a commit copies MLA rows only through its newest checkpoint" {
    const cp = struct {
        fn at(pos: usize) trunk_mod.SSMCheckpoint {
            return .{ .pos = pos, .layers = &.{} };
        }
    }.at;
    try testing.expectEqual(@as(usize, 0), commitRows(&.{}, 1 << 20));
    try testing.expectEqual(@as(usize, 32), commitRows(&.{cp(32)}, (1 << 20) + 3));
    try testing.expectEqual(@as(usize, 8192), commitRows(&.{ cp(2048), cp(8192), cp(4096) }, 9000));
    // A prefill cancelled below its newest checkpoint cannot copy rows it never forwarded.
    try testing.expectEqual(@as(usize, 100), commitRows(&.{cp(128)}, 103));
}

test "S5 glmCommitLenFor(disk=true): unsorted checkpoint lists past the stack buffers fall back to the exact scan" {
    // Reference: the first (highest) original index under `newest` whose position and every checkpoint at or below it fit.
    const ref = struct {
        fn run(budget: u64, newest: usize, row_bytes: u64, window_bytes: u64, positions: []const usize, cp_bytes: []const u64) ?usize {
            var total_le: u64 = 0;
            for (positions, cp_bytes) |q, b| {
                if (q <= newest) total_le += b;
            }
            if (@as(u64, newest) * row_bytes + window_bytes + total_le <= budget) return newest;
            var k = positions.len;
            while (k > 0) {
                k -= 1;
                if (positions[k] >= newest) continue;
                var cum: u64 = 0;
                for (positions, cp_bytes) |q, b| {
                    if (q <= positions[k]) cum += b;
                }
                if (@as(u64, positions[k]) * row_bytes + cum <= budget) return positions[k];
            }
            return null;
        }
    }.run;

    const row_bytes: u64 = 16;
    const lens = [_]usize{ pc.HotPrefixCache.SHED_SIM_MAX, pc.HotPrefixCache.SHED_SIM_MAX + 1, 200, 1000 };
    inline for (lens) |n| {
        var pos: [n]usize = undefined;
        var bytes: [n]u64 = undefined;
        // A stride-coprime permutation of the positions, with some duplicates, so the list is unsorted.
        for (0..n) |i| {
            pos[i] = (((i * 7919) % n) / 2 + 1) * 64;
            bytes[i] = 512 + @as(u64, i % 13) * 101;
        }
        const newest: usize = (n / 2 + 4) * 64;
        for ([_]u64{ 1, 20_000, 200_000, 1_000_000, 3_000_000, 10_000_000 }) |budget| {
            try testing.expectEqual(
                ref(budget, newest, row_bytes, 4096, &pos, &bytes),
                glmCommitLenFor(.min_span, budget, true, newest, row_bytes, 4096, &pos, &bytes),
            );
        }
    }
}

test "the request-grid hooks answer the generator's grid, and a slot without a request restores anywhere" {
    try std.testing.expect(prefix_arch.restorableCheckpoint(null, 7));
    try std.testing.expect(restorableAt(8) and !restorableAt(9));
    try std.testing.expectEqual(rounds.glm_checkpoint_stride, requestCheckpointStride());
    try std.testing.expectEqual(rounds.glmCaptureSchedule(rounds.glm_capture_stride, 16, 256, 5000).backoff, requestCaptureBackoff(16, 256, 5000));
    try std.testing.expectEqual(rounds.glmChunkEnd(0, 5000, 2048, 2048, 0, true), requestChunkEnd(0, 5000, 2048, 2048, 0, true));
}

test "S5 glmCommitLenFor(disk=true): O(K) running sum matches O(K^2) price reference across equal positions, bounds, and unsorted inputs" {
    const refDisk = struct {
        fn run(budget: u64, newest: usize, row_bytes: u64, window_bytes: u64, positions: []const usize, cp_bytes: []const u64) ?usize {
            if (newest == 0) return null;
            if (budget == 0) return newest;
            const price = struct {
                fn at(p: usize, rb: u64, win: u64, pos: []const usize, bytes: []const u64) u64 {
                    var total: u64 = @as(u64, p) * rb + win;
                    for (pos, bytes) |q, b| {
                        if (q <= p) total += b;
                    }
                    return total;
                }
            }.at;
            if (price(newest, row_bytes, window_bytes, positions, cp_bytes) <= budget) return newest;
            var k = positions.len;
            while (k > 0) {
                k -= 1;
                if (positions[k] < newest and price(positions[k], row_bytes, 0, positions, cp_bytes) <= budget) return positions[k];
            }
            return null;
        }
    }.run;

    const eq_pos = [_]usize{ 100, 200, 200, 200, 300, 300, 500 };
    const eq_bytes = [_]u64{ 1000, 2000, 3000, 4000, 5000, 6000, 7000 };
    const unsorted_pos = [_]usize{ 300, 100, 200, 200 };
    const unsorted_bytes = [_]u64{ 3000, 1000, 2000, 2500 };
    const cases = [_]struct { pos: []const usize, bytes: []const u64 }{
        .{ .pos = &.{}, .bytes = &.{} },
        .{ .pos = &.{128}, .bytes = &.{4096} },
        .{ .pos = &eq_pos, .bytes = &eq_bytes },
        .{ .pos = &unsorted_pos, .bytes = &unsorted_bytes },
    };
    const row_bytes: u64 = 16;
    for (cases) |c| {
        for ([_]usize{ 0, 50, 100, 200, 300, 500, 600 }) |newest| {
            for ([_]u64{ 0, 5000 }) |win| {
                for ([_]u64{ 0, 1, 2599, 2600, 10_000, 13_199, 13_200, 25_000, 40_000, 1_000_000 }) |budget| {
                    try testing.expectEqual(
                        refDisk(budget, newest, row_bytes, win, c.pos, c.bytes),
                        glmCommitLenFor(.min_span, budget, true, newest, row_bytes, win, c.pos, c.bytes),
                    );
                }
            }
        }
    }

    var wide_pos: [192]usize = undefined;
    var wide_bytes: [192]u64 = undefined;
    for (0..192) |i| {
        wide_pos[i] = (i + 1) * 512;
        wide_bytes[i] = 1024 + @as(u64, i) * 37;
    }
    for ([_]u64{ 1, 50_000, 500_000, 1_500_000, 5_000_000 }) |budget| {
        try testing.expectEqual(
            refDisk(budget, wide_pos[191], row_bytes, 4096, &wide_pos, &wide_bytes),
            glmCommitLenFor(.min_span, budget, true, wide_pos[191], row_bytes, 4096, &wide_pos, &wide_bytes),
        );
    }
}
