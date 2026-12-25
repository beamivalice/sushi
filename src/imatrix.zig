//! Per-input-channel activation statistics ("imatrix") captured while the engine
//! serves a checkpoint with expert streaming, in the exact contract
//! sashimi writes and reads.
//!
//! Per layer the file carries three entries, whatever the architecture:
//!   <experts>.gate_up_proj        [E * hidden], expert e at [e*hidden, (e+1)*hidden)
//!   <experts>.down_proj           [E * inter]
//!   <experts>.gate_up_proj.rows   [E] tokens routed to each expert
//! The values are sum(x^2) over the rows routed to the expert divided by the
//! LAYER's token count, so a busy expert keeps its larger vote.
//!
//! `<experts>` is the SOURCE checkpoint's own name for the layer's expert
//! block, which is per-arch (`Naming`): one checkpoint stores the routed
//! experts as a fused pair of tensors under
//! `model.language_model.layers.{L}.mlp.experts.{gate_up_proj,down_proj}`,
//! another one tensor per expert under
//! `model.layers.{L}.mlp.experts.{E}.{gate,up,down}_proj.weight`. Both are keyed
//! here by the layer's `…mlp.experts.` prefix and the flat per-layer layout
//! above; a converter slices expert e out of it. gate and up share one statistic
//! because they read the same MLP input row.
//!
//! A dense linear the forward reports (`observeLinear`: an o_proj or the
//! lm_head) is keyed by its source weight name, e.g.
//! `model.layers.{L}.self_attn.o_proj.weight` [in] = sum(x^2) over the rows it
//! read divided by that row count, beside `<name>.rows` [1].
//!
//! Opt-in through `SUSHI_IMATRIX_OUT=<abs>.safetensors`; absent or empty = off,
//! and nothing is allocated.

const std = @import("std");
const kernel_cells = @import("kernel_cells.zig");
const unit_split = @import("unit_split.zig");
const trunk_kld_abi = @import("trunk_kld_abi.zig");
const mlx = @import("tensor.zig");
const safetensors = @import("safetensors.zig");
const log = @import("log.zig");
const arch_meta = @import("arch/meta.zig");
const arch_vtable = @import("arch/vtable.zig");
const expectError = @import("test_expect.zig").expectError;

fn writeAll(fd: std.c.fd_t, bytes: []const u8) !void {
    var done: usize = 0;
    while (done < bytes.len) {
        const got = std.c.write(fd, bytes[done..].ptr, bytes.len - done);
        if (got < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.CalibCaptureWriteFailed;
        }
        if (got == 0) return error.CalibCaptureWriteFailed;
        done += @intCast(got);
    }
}

fn hostBytes(a: std.mem.Allocator, s: mlx.mlx_stream, x: mlx.mlx_array) ![]u8 {
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, x, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const n = mlx.mlx_array_size(c) * mlx.mlx_array_itemsize(c);
    const data: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(c) orelse return error.TensorArrayDataNull);
    return a.dupe(u8, data[0..n]);
}

pub const ENV_VAR = "SUSHI_IMATRIX_OUT";

const decode_lanes = 8;
const DecodeFloats = @Vector(decode_lanes, f32);

/// Little-endian f32 blob decode: one 32-byte load and `@bitCast` to eight lanes, so the load combine is not
/// blocked by a per-element `readInt`. On a little-endian host the bytes are identical for every u32.
fn decodeF32Le(slice: []const u8, vals: []f32) void {
    std.debug.assert(slice.len >= vals.len * 4);
    if (comptime @import("builtin").cpu.arch.endian() != .little) {
        for (vals, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, slice[i * 4 ..][0..4], .little));
        return;
    }
    var i: usize = 0;
    while (i + decode_lanes <= vals.len) : (i += decode_lanes) {
        const bytes: @Vector(decode_lanes * 4, u8) = slice[i * 4 ..][0 .. decode_lanes * 4].*;
        vals[i..][0..decode_lanes].* = @as(DecodeFloats, @bitCast(bytes));
    }
    while (i < vals.len) : (i += 1) vals[i] = @bitCast(std.mem.readInt(u32, slice[i * 4 ..][0..4], .little));
}

/// The bytes `elems` values of `width` bytes occupy. A state file whose span overflows is corrupt, not merely large.
fn bytesOf(elems: usize, width: usize) !usize {
    return std.math.mul(usize, elems, width) catch error.ImatrixStateCorrupt;
}

const imatrix_types = @import("imatrix_types.zig");
pub const Naming = imatrix_types.Naming;

fn imatrixNamingFor(model_type: []const u8) ?Naming {
    const tag = arch_meta.ofModelType(model_type) orelse return null;
    const vt = arch_vtable.getOpt(tag) orelse return null;
    return vt.offline.imatrix_naming;
}

pub const SharedState = kernel_cells.ImatrixState;
pub const state_cell = kernel_cells.imatrix_state_cell;
pub inline fn shared() *SharedState {
    return state_cell.get();
}

/// Absolute output path from the environment, or null when capture is off.
pub fn envPath() ?[]const u8 {
    const raw = std.c.getenv(ENV_VAR) orelse return null;
    const s = std.mem.sliceTo(raw, 0);
    return if (s.len == 0) null else s;
}

const Layer = struct {
    gu: mlx.mlx_array = .{ .ctx = null },
    down: mlx.mlx_array = .{ .ctx = null },
    rows: mlx.mlx_array = .{ .ctx = null },
    tokens: u64 = 0,

    fn deinit(self: *Layer) void {
        if (self.gu.ctx != null) _ = mlx.mlx_array_free(self.gu);
        if (self.down.ctx != null) _ = mlx.mlx_array_free(self.down);
        if (self.rows.ctx != null) _ = mlx.mlx_array_free(self.rows);
        self.* = .{};
    }
};

/// A dense linear whose input rows the forward reports.
pub const Linear = union(enum) {
    o_proj: usize,
    lm_head,
};

const Dense = struct {
    acc: mlx.mlx_array = .{ .ctx = null },
    rows: u64 = 0,

    fn deinit(self: *Dense) void {
        if (self.acc.ctx != null) _ = mlx.mlx_array_free(self.acc);
        self.* = .{};
    }
};

pub const CapturedRows = struct {
    x: mlx.mlx_array,
    ids: []i32,
    topk: usize,
};

const RowTap = struct {
    layer: usize,
    x: std.ArrayList(mlx.mlx_array) = .empty,
    ids: std.ArrayList(i32) = .empty,
    topk: usize = 0,

    fn clear(self: *RowTap, allocator: std.mem.Allocator) void {
        for (self.x.items) |a| _ = mlx.mlx_array_free(a);
        self.x.clearAndFree(allocator);
        self.ids.clearAndFree(allocator);
        self.topk = 0;
    }
};

pub const Collector = struct {
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
    path: []u8,
    experts: c_int,
    naming: Naming,
    /// arange [1, E] int32 — the comparand every one-hot count broadcasts against.
    axis: mlx.mlx_array,
    layers: []Layer,
    o_proj: []Dense,
    lm_head: Dense = .{},
    rows_tap: ?RowTap = null,

    pub fn init(allocator: std.mem.Allocator, s: mlx.mlx_stream, path: []const u8, num_layers: usize, experts: c_int, naming: Naming) !*Collector {
        if (experts <= 0 or num_layers == 0) return error.ImatrixBadGeometry;
        const self = try allocator.create(Collector);
        errdefer allocator.destroy(self);
        const owned = try allocator.dupe(u8, path);
        errdefer allocator.free(owned);
        const layers = try allocator.alloc(Layer, num_layers);
        errdefer allocator.free(layers);
        for (layers) |*l| l.* = .{};
        const o_proj = try allocator.alloc(Dense, num_layers);
        errdefer allocator.free(o_proj);
        for (o_proj) |*d| d.* = .{};
        var axis = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(axis);
        try mlx.check(mlx.mlx_arange(&axis, 0, @floatFromInt(experts), 1, .int32, s));
        var axis_2d = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(axis_2d);
        try mlx.check(mlx.mlx_reshape(&axis_2d, axis, &[_]c_int{ 1, experts }, 2, s));
        _ = mlx.mlx_array_free(axis);
        self.* = .{
            .allocator = allocator,
            .s = s,
            .path = owned,
            .experts = experts,
            .naming = naming,
            .axis = axis_2d,
            .layers = layers,
            .o_proj = o_proj,
        };
        return self;
    }

    /// `init` from the environment; null when capture is off or the model type
    /// has no expert-naming contract.
    pub fn forModel(allocator: std.mem.Allocator, s: mlx.mlx_stream, model_type: []const u8, num_layers: usize, experts: c_int) !?*Collector {
        const path = envPath() orelse (if (shared().rows_request != null) "" else return null);
        const naming = imatrixNamingFor(model_type) orelse {
            log.warn("[imatrix] no expert naming contract for model_type {s}: capture off\n", .{model_type});
            return null;
        };
        const self = try init(allocator, s, path, num_layers, experts, naming);
        if (shared().rows_request) |layer| self.armRows(layer);
        log.info("[imatrix] expert activation capture armed: {s} ({s}, {d} layers, {d} experts)\n", .{ path, model_type, num_layers, experts });
        return self;
    }

    pub fn armRows(self: *Collector, layer: usize) void {
        if (self.rows_tap) |*tap| tap.clear(self.allocator);
        self.rows_tap = .{ .layer = layer };
    }

    pub fn takeRows(self: *Collector) !CapturedRows {
        const tap = &(self.rows_tap orelse return error.ImatrixNoRows);
        if (tap.x.items.len == 0) return error.ImatrixNoRows;
        const parts = mlx.mlx_vector_array_new_data(tap.x.items.ptr, tap.x.items.len);
        defer _ = mlx.mlx_vector_array_free(parts);
        var joined = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(joined);
        try mlx.check(mlx.mlx_concatenate_axis(&joined, parts, 0, self.s));
        try mlx.check(mlx.mlx_array_eval(joined));
        const ids = try tap.ids.toOwnedSlice(self.allocator);
        const topk = tap.topk;
        tap.clear(self.allocator);
        return .{ .x = joined, .ids = ids, .topk = topk };
    }

    /// `takeRows` of forwards that ran out of order: `order[i]` is the capture (one per forward) that goes i-th.
    pub fn takeRowsInOrder(self: *Collector, order: []const usize) !CapturedRows {
        const tap = &(self.rows_tap orelse return error.ImatrixNoRows);
        const n = tap.x.items.len;
        if (order.len != n) return error.ImatrixBadShape;
        const starts = try self.allocator.alloc(usize, n + 1);
        defer self.allocator.free(starts);
        starts[0] = 0;
        for (tap.x.items, 0..) |a, i| starts[i + 1] = starts[i] + @as(usize, @intCast(mlx.getShape(a)[0])) * tap.topk;
        if (starts[n] != tap.ids.items.len) return error.ImatrixBadShape;
        const xs = try self.allocator.alloc(mlx.mlx_array, n);
        defer self.allocator.free(xs);
        const ids = try self.allocator.alloc(i32, tap.ids.items.len);
        errdefer self.allocator.free(ids);
        var at: usize = 0;
        for (order, xs) |o, *x| {
            if (o >= n) return error.ImatrixBadShape;
            x.* = tap.x.items[o];
            const part = tap.ids.items[starts[o]..starts[o + 1]];
            @memcpy(ids[at..][0..part.len], part);
            at += part.len;
        }
        const parts = mlx.mlx_vector_array_new_data(xs.ptr, n);
        defer _ = mlx.mlx_vector_array_free(parts);
        var joined = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(joined);
        try mlx.check(mlx.mlx_concatenate_axis(&joined, parts, 0, self.s));
        try mlx.check(mlx.mlx_array_eval(joined));
        const topk = tap.topk;
        tap.clear(self.allocator);
        return .{ .x = joined, .ids = ids, .topk = topk };
    }

    fn keepRows(self: *Collector, tap: *RowTap, x_rows: mlx.mlx_array, ids: mlx.mlx_array) !void {
        const is = mlx.getShape(ids);
        const k: usize = @intCast(is[1]);
        if (tap.topk != 0 and tap.topk != k) return error.ImatrixBadShape;
        var x32 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(x32);
        try mlx.check(mlx.mlx_astype(&x32, x_rows, .float32, self.s));
        try mlx.check(mlx.mlx_array_eval(x32));
        var i32s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(i32s);
        try mlx.check(mlx.mlx_astype(&i32s, ids, .int32, self.s));
        try mlx.check(mlx.mlx_array_eval(i32s));
        const host = mlx.mlx_array_data_int32(i32s) orelse return error.ImatrixBadShape;
        const count: usize = @as(usize, @intCast(is[0])) * k;
        try tap.ids.appendSlice(self.allocator, host[0..count]);
        errdefer tap.ids.shrinkRetainingCapacity(tap.ids.items.len - count);
        try tap.x.append(self.allocator, x32);
        tap.topk = k;
    }

    pub fn deinit(self: *Collector) void {
        if (self.rows_tap) |*tap| tap.clear(self.allocator);
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
        for (self.o_proj) |*d| d.deinit();
        self.allocator.free(self.o_proj);
        self.lm_head.deinit();
        _ = mlx.mlx_array_free(self.axis);
        self.allocator.free(self.path);
        self.allocator.destroy(self);
    }

    /// `counts[r, e]` = how many of row r's top-k slots picked expert e. One
    /// [rows, E] compare per slot rather than one [rows, k, E] tensor: k is small
    /// and the 3-D form costs k times the transient at prefill widths.
    fn counts(self: *Collector, ids: mlx.mlx_array, rows: c_int, k: c_int) !mlx.mlx_array {
        var acc = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(acc);
        try mlx.check(mlx.mlx_zeros(&acc, &[_]c_int{ rows, self.experts }, 2, .float32, self.s));
        var j: c_int = 0;
        while (j < k) : (j += 1) {
            var col = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(col);
            try mlx.check(mlx.mlx_slice(&col, ids, &[_]c_int{ 0, j }, 2, &[_]c_int{ rows, j + 1 }, 2, &[_]c_int{ 1, 1 }, 2, self.s));
            var eq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(eq);
            try mlx.check(mlx.mlx_equal(&eq, col, self.axis, self.s));
            var hot = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(hot);
            try mlx.check(mlx.mlx_astype(&hot, eq, .float32, self.s));
            var sum = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(sum);
            try mlx.check(mlx.mlx_add(&sum, acc, hot, self.s));
            _ = mlx.mlx_array_free(acc);
            acc = sum;
        }
        return acc;
    }

    /// `acc[e, c] += sum over rows routed to e of values[r, c]^2`, as one
    /// [E, rows] x [rows, C] matmul against the one-hot count matrix.
    fn addOuter(self: *Collector, acc: *mlx.mlx_array, cnt: mlx.mlx_array, values: mlx.mlx_array) !void {
        var v32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v32);
        try mlx.check(mlx.mlx_astype(&v32, values, .float32, self.s));
        var sq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sq);
        try mlx.check(mlx.mlx_square(&sq, v32, self.s));
        var cnt_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cnt_t);
        try mlx.check(mlx.mlx_transpose(&cnt_t, cnt, self.s));
        var prod = mlx.mlx_array_new();
        mlx.check(mlx.mlx_matmul(&prod, cnt_t, sq, self.s)) catch |e| {
            _ = mlx.mlx_array_free(prod);
            return e;
        };
        try self.fold(acc, prod);
    }

    /// Fold `term` (ownership taken) into `acc` and evaluate: the accumulator is
    /// outside the forward's own graph, so without the eval every chunk's inputs
    /// would stay pinned by an ever-growing add chain.
    fn fold(self: *Collector, acc: *mlx.mlx_array, term: mlx.mlx_array) !void {
        if (acc.ctx == null) {
            acc.* = term;
        } else {
            var sum = mlx.mlx_array_new();
            mlx.check(mlx.mlx_add(&sum, acc.*, term, self.s)) catch |e| {
                _ = mlx.mlx_array_free(sum);
                _ = mlx.mlx_array_free(term);
                return e;
            };
            _ = mlx.mlx_array_free(term);
            _ = mlx.mlx_array_free(acc.*);
            acc.* = sum;
        }
        try mlx.check(mlx.mlx_array_eval(acc.*));
    }

    /// The MLP input rows behind one MoE layer's chunk. `x_rows` is [rows, hidden],
    /// `ids` the [rows, top_k] GLOBAL expert ids (never remapped slab slots).
    pub fn observeGateUp(self: *Collector, layer: usize, x_rows: mlx.mlx_array, ids: mlx.mlx_array) !void {
        if (layer >= self.layers.len) return error.ImatrixLayerOutOfRange;
        const xs = mlx.getShape(x_rows);
        const is = mlx.getShape(ids);
        if (xs.len != 2 or is.len != 2 or is[0] != xs[0] or xs[0] <= 0 or is[1] <= 0) return error.ImatrixBadShape;
        if (self.rows_tap) |*tap| if (tap.layer == layer) try self.keepRows(tap, x_rows, ids);
        const cnt = try self.counts(ids, is[0], is[1]);
        defer _ = mlx.mlx_array_free(cnt);
        const slot = &self.layers[layer];
        try self.addOuter(&slot.gu, cnt, x_rows);
        var routed = mlx.mlx_array_new();
        mlx.check(mlx.mlx_sum_axis(&routed, cnt, 0, false, self.s)) catch |e| {
            _ = mlx.mlx_array_free(routed);
            return e;
        };
        try self.fold(&slot.rows, routed);
        slot.tokens += @intCast(xs[0]);
    }

    /// The SwiGLU activation rows feeding down. `act_rows` is [n, inter] and `ids`
    /// the [n, 1] global expert id of each of those rows, in the SAME row order.
    pub fn observeDown(self: *Collector, layer: usize, act_rows: mlx.mlx_array, ids: mlx.mlx_array) !void {
        if (layer >= self.layers.len) return error.ImatrixLayerOutOfRange;
        const as = mlx.getShape(act_rows);
        const is = mlx.getShape(ids);
        if (as.len != 2 or is.len != 2 or is[0] != as[0] or is[1] != 1 or as[0] <= 0) return error.ImatrixBadShape;
        const cnt = try self.counts(ids, is[0], 1);
        defer _ = mlx.mlx_array_free(cnt);
        try self.addOuter(&self.layers[layer].down, cnt, act_rows);
    }

    /// A dense linear's input `x` ([..., in], any leading shape): its per-channel
    /// sum of squares over every row.
    pub fn observeLinear(self: *Collector, which: Linear, x: mlx.mlx_array) !void {
        const slot = switch (which) {
            .o_proj => |layer| if (layer < self.o_proj.len) &self.o_proj[layer] else return error.ImatrixLayerOutOfRange,
            .lm_head => &self.lm_head,
        };
        const xs = mlx.getShape(x);
        if (xs.len == 0 or xs[xs.len - 1] <= 0) return error.ImatrixBadShape;
        const channels = xs[xs.len - 1];
        const rows = mlx.mlx_array_size(x) / @as(usize, @intCast(channels));
        if (rows == 0) return;
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, x, &[_]c_int{ @intCast(rows), channels }, 2, self.s));
        var v32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v32);
        try mlx.check(mlx.mlx_astype(&v32, flat, .float32, self.s));
        var sq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sq);
        try mlx.check(mlx.mlx_square(&sq, v32, self.s));
        var sum = mlx.mlx_array_new();
        mlx.check(mlx.mlx_sum_axis(&sum, sq, 0, false, self.s)) catch |e| {
            _ = mlx.mlx_array_free(sum);
            return e;
        };
        try self.fold(&slot.acc, sum);
        slot.rows += rows;
    }

    const TensorEntry = struct {
        name: []u8,
        dtype: []const u8,
        shape: [2]usize,
        ndim: usize,
        bytes: []u8,

        fn deinit(self: *TensorEntry, allocator: std.mem.Allocator) void {
            allocator.free(self.name);
            allocator.free(self.bytes);
        }
    };

    fn appendArrayEntry(self: *Collector, entries: *std.ArrayList(TensorEntry), name: []const u8, dtype: []const u8, arr: mlx.mlx_array) !void {
        const shape_raw = mlx.getShape(arr);
        if (shape_raw.len == 0 or shape_raw.len > 2) return error.ImatrixBadShape;
        var shape: [2]usize = .{ 0, 0 };
        for (shape_raw, 0..) |d, i| {
            if (d < 0) return error.ImatrixBadShape;
            shape[i] = @intCast(d);
        }
        const owned_name = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(owned_name);
        const bytes = try hostBytes(self.allocator, self.s, arr);
        errdefer self.allocator.free(bytes);
        try entries.ensureUnusedCapacity(self.allocator, 1);
        entries.appendAssumeCapacity(.{
            .name = owned_name,
            .dtype = dtype,
            .shape = shape,
            .ndim = shape_raw.len,
            .bytes = bytes,
        });
    }

    fn writeSafetensors(allocator: std.mem.Allocator, path: []const u8, entries: []const TensorEntry, meta: []const [2][]const u8) !void {
        var header: std.Io.Writer.Allocating = .init(allocator);
        defer header.deinit();
        const w = &header.writer;
        try w.writeByte('{');
        var first = true;
        if (meta.len > 0) {
            try w.writeAll("\"__metadata__\":{");
            for (meta, 0..) |kv, i| {
                if (i > 0) try w.writeByte(',');
                try w.print("{f}:{f}", .{ std.json.fmt(kv[0], .{}), std.json.fmt(kv[1], .{}) });
            }
            try w.writeByte('}');
            first = false;
        }
        var offset: u64 = 0;
        for (entries) |e| {
            if (!first) try w.writeByte(',');
            first = false;
            try w.print("{f}:{{\"dtype\":\"{s}\",\"shape\":[", .{ std.json.fmt(e.name, .{}), e.dtype });
            for (e.shape[0..e.ndim], 0..) |d, i| {
                if (i > 0) try w.writeByte(',');
                try w.print("{d}", .{d});
            }
            const end = offset + e.bytes.len;
            try w.print("],\"data_offsets\":[{d},{d}]}}", .{ offset, end });
            offset = end;
        }
        try w.writeByte('}');
        while (header.written().len % 8 != 0) try w.writeByte(' ');

        const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{path}, 0);
        defer allocator.free(path_z);
        const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) return error.ImatrixWriteFailed;
        defer _ = std.c.close(fd);
        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, header.written().len, .little);
        try writeAll(fd, &len_buf);
        try writeAll(fd, header.written());
        for (entries) |e| try writeAll(fd, e.bytes);
    }

    const ParsedTensor = struct {
        dtype: []const u8,
        shape: [2]c_int,
        ndim: usize,
        lo: usize,
        hi: usize,
    };

    fn parseTensor(root: std.json.ObjectMap, name: []const u8, body_len: usize) !ParsedTensor {
        const tv = root.get(name) orelse return error.ImatrixStateCorrupt;
        if (tv != .object) return error.ImatrixStateCorrupt;
        const dv = tv.object.get("dtype") orelse return error.ImatrixStateCorrupt;
        const sv = tv.object.get("shape") orelse return error.ImatrixStateCorrupt;
        const ov = tv.object.get("data_offsets") orelse return error.ImatrixStateCorrupt;
        if (dv != .string or sv != .array or ov != .array or ov.array.items.len != 2) return error.ImatrixStateCorrupt;
        if (sv.array.items.len == 0 or sv.array.items.len > 2) return error.ImatrixStateCorrupt;
        var shape: [2]c_int = .{ 0, 0 };
        for (sv.array.items, 0..) |d, i| {
            if (d != .integer) return error.ImatrixStateCorrupt;
            shape[i] = std.math.cast(c_int, d.integer) orelse return error.ImatrixStateCorrupt;
            if (shape[i] < 0) return error.ImatrixStateCorrupt;
        }
        if (ov.array.items[0] != .integer or ov.array.items[1] != .integer) return error.ImatrixStateCorrupt;
        const lo = std.math.cast(usize, ov.array.items[0].integer) orelse return error.ImatrixStateCorrupt;
        const hi = std.math.cast(usize, ov.array.items[1].integer) orelse return error.ImatrixStateCorrupt;
        if (lo > hi or hi > body_len) return error.ImatrixStateCorrupt;
        return .{ .dtype = dv.string, .shape = shape, .ndim = sv.array.items.len, .lo = lo, .hi = hi };
    }

    /// `name` = sum / rows beside `name.rows`; nothing for a linear that never ran.
    fn putDense(self: *Collector, entries: *std.ArrayList(TensorEntry), name: []const u8, d: *const Dense) !usize {
        if (d.rows == 0 or d.acc.ctx == null) return 0;
        var key_buf: [192]u8 = undefined;
        const denom = try mlx.newFloat(@floatFromInt(d.rows));
        defer _ = mlx.mlx_array_free(denom);
        var mean = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mean);
        try mlx.check(mlx.mlx_divide(&mean, d.acc, denom, self.s));
        try self.appendArrayEntry(entries, name, "F32", mean);
        const count: f32 = @floatFromInt(d.rows);
        const rows_name = try self.allocator.dupe(u8, try std.fmt.bufPrint(&key_buf, "{s}.rows", .{name}));
        errdefer self.allocator.free(rows_name);
        const rows_bytes = try self.allocator.dupe(u8, std.mem.asBytes(&count));
        errdefer self.allocator.free(rows_bytes);
        try entries.ensureUnusedCapacity(self.allocator, 1);
        entries.appendAssumeCapacity(.{
            .name = rows_name,
            .dtype = "F32",
            .shape = .{ 1, 0 },
            .ndim = 1,
            .bytes = rows_bytes,
        });
        return 2;
    }

    fn scaledFlat(self: *Collector, acc: mlx.mlx_array, denom: mlx.mlx_array) !mlx.mlx_array {
        var scaled = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scaled);
        try mlx.check(mlx.mlx_divide(&scaled, acc, denom, self.s));
        const shape = mlx.getShape(scaled);
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, scaled, &[_]c_int{shape[0] * shape[1]}, 1, self.s));
        try mlx.check(mlx.mlx_array_eval(flat));
        return flat;
    }

    /// The raw accumulators of every expert layer (no normalization), so a capture that resumes continues the sums.
    /// `path` must end in `.safetensors`: MLX appends the suffix otherwise.
    pub fn saveState(self: *Collector, path: []const u8) !void {
        var entries: std.ArrayList(TensorEntry) = .empty;
        defer {
            for (entries.items) |*e| e.deinit(self.allocator);
            entries.deinit(self.allocator);
        }
        const tokens = try self.allocator.alloc(u32, self.layers.len);
        defer self.allocator.free(tokens);
        var key_buf: [64]u8 = undefined;
        for (self.layers, tokens, 0..) |*slot, *t, li| {
            t.* = @intCast(slot.tokens);
            if (slot.tokens == 0) continue;
            inline for (.{ .{ "gu", &slot.gu }, .{ "down", &slot.down }, .{ "rows", &slot.rows } }) |entry| {
                const key = try std.fmt.bufPrint(&key_buf, "{s}.{d}", .{ entry[0], li });
                try self.appendArrayEntry(&entries, key, "F32", entry[1].*);
            }
        }
        {
            const tok_name = try self.allocator.dupe(u8, "tokens");
            errdefer self.allocator.free(tok_name);
            const tok_bytes = try self.allocator.dupe(u8, std.mem.sliceAsBytes(tokens));
            errdefer self.allocator.free(tok_bytes);
            try entries.ensureUnusedCapacity(self.allocator, 1);
            entries.appendAssumeCapacity(.{
                .name = tok_name,
                .dtype = "U32",
                .shape = .{ tokens.len, 0 },
                .ndim = 1,
                .bytes = tok_bytes,
            });
        }
        try writeSafetensors(self.allocator, path, entries.items, &.{});
    }

    /// Replaces every accumulator with the ones `saveState` wrote; a file for other geometry is refused.
    pub fn loadState(self: *Collector, path: []const u8) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, self.allocator, .limited(16 << 30));
        defer self.allocator.free(raw);
        if (raw.len < 8) return error.ImatrixStateCorrupt;
        const hlen = std.mem.readInt(u64, raw[0..8], .little);
        if (hlen > raw.len - 8) return error.ImatrixStateCorrupt;
        const parsed = std.json.parseFromSlice(std.json.Value, self.allocator, raw[8 .. 8 + hlen], .{}) catch return error.ImatrixStateCorrupt;
        defer parsed.deinit();
        if (parsed.value != .object) return error.ImatrixStateCorrupt;
        const body = raw[8 + hlen ..];

        const tok_meta = try parseTensor(parsed.value.object, "tokens", body.len);
        if (!std.mem.eql(u8, tok_meta.dtype, "U32") or tok_meta.ndim != 1) return error.ImatrixStateCorrupt;
        if (@as(usize, @intCast(tok_meta.shape[0])) != self.layers.len) return error.ImatrixStateGeometry;
        if (tok_meta.hi - tok_meta.lo != try bytesOf(self.layers.len, @sizeOf(u32))) return error.ImatrixStateCorrupt;
        const tok_bytes = body[tok_meta.lo..tok_meta.hi];

        var key_buf: [64]u8 = undefined;
        for (self.layers, 0..) |*slot, li| {
            slot.deinit();
            slot.tokens = std.mem.readInt(u32, tok_bytes[li * 4 ..][0..4], .little);
            if (slot.tokens == 0) continue;
            inline for (.{ .{ "gu", &slot.gu }, .{ "down", &slot.down }, .{ "rows", &slot.rows } }) |entry| {
                const key = try std.fmt.bufPrint(&key_buf, "{s}.{d}", .{ entry[0], li });
                const tm = try parseTensor(parsed.value.object, key, body.len);
                if (!std.mem.eql(u8, tm.dtype, "F32")) return error.ImatrixStateCorrupt;
                if (tm.shape[0] != self.experts) return error.ImatrixStateGeometry;
                var elems: usize = 1;
                for (tm.shape[0..tm.ndim]) |d| elems = try std.math.mul(usize, elems, @intCast(d));
                if (tm.hi - tm.lo != try bytesOf(elems, @sizeOf(f32))) return error.ImatrixStateCorrupt;
                const vals = try self.allocator.alloc(f32, elems);
                defer self.allocator.free(vals);
                const slice = body[tm.lo..tm.hi];
                decodeF32Le(slice, vals);
                entry[1].* = try mlx.newData(vals.ptr, tm.shape[0..tm.ndim], .float32);
            }
        }
    }

    /// Write the safetensors file. Returns its byte count.
    pub fn flush(self: *Collector) !u64 {
        if (comptime unit_split.call_trunk_kld_extern) return trunk_kld_abi.callHashed("imatrix_Collector_flush", @TypeOf(flushImpl), .{self});
        return self.flushImpl();
    }

    pub fn flushImpl(self: *Collector) anyerror!u64 {
        if (self.path.len == 0) return 0;
        var entries: std.ArrayList(TensorEntry) = .empty;
        defer {
            for (entries.items) |*e| e.deinit(self.allocator);
            entries.deinit(self.allocator);
        }
        var key_buf: [192]u8 = undefined;
        var count: usize = 0;
        for (self.layers, 0..) |*slot, li| {
            if (slot.tokens == 0 or slot.gu.ctx == null or slot.down.ctx == null) continue;
            const denom = try mlx.newFloat(@floatFromInt(slot.tokens));
            defer _ = mlx.mlx_array_free(denom);
            const gu = try self.scaledFlat(slot.gu, denom);
            defer _ = mlx.mlx_array_free(gu);
            const down = try self.scaledFlat(slot.down, denom);
            defer _ = mlx.mlx_array_free(down);
            const prefix = self.naming.layer_prefix;
            const gu_key = try std.fmt.bufPrint(&key_buf, "{s}{d}{s}gate_up_proj", .{ prefix, li, self.naming.experts_infix });
            try self.appendArrayEntry(&entries, gu_key, "F32", gu);
            const rows_key = try std.fmt.bufPrint(&key_buf, "{s}{d}{s}gate_up_proj.rows", .{ prefix, li, self.naming.experts_infix });
            try self.appendArrayEntry(&entries, rows_key, "F32", slot.rows);
            const down_key = try std.fmt.bufPrint(&key_buf, "{s}{d}{s}down_proj", .{ prefix, li, self.naming.experts_infix });
            try self.appendArrayEntry(&entries, down_key, "F32", down);
            count += 3;
        }
        var name_buf: [192]u8 = undefined;
        for (self.o_proj, 0..) |*d, li| {
            const name = try std.fmt.bufPrint(&name_buf, "{s}{d}.self_attn.o_proj.weight", .{ self.naming.layer_prefix, li });
            count += try self.putDense(&entries, name, d);
        }
        count += try self.putDense(&entries, "lm_head.weight", &self.lm_head);
        if (count == 0) return error.ImatrixNothingCaptured;

        const meta = [_][2][]const u8{
            .{ "keys", "SOURCE checkpoint weight names" },
            .{ "values", "experts: sum(x^2)/layer tokens, per expert concatenated; dense linears: sum(x^2)/rows" },
            .{ "producer", "sushi " ++ ENV_VAR },
        };
        try writeSafetensors(self.allocator, self.path, entries.items, &meta);
        const io = std.Io.Threaded.global_single_threaded.io();
        const stat = std.Io.Dir.cwd().statFile(io, self.path, .{}) catch |e| {
            log.warn("[imatrix] wrote {s}: size unavailable ({s})\n", .{ self.path, @errorName(e) });
            return 0;
        };
        log.info("[imatrix] wrote {s}: {d} entries, {d} bytes\n", .{ self.path, count, stat.size });
        return stat.size;
    }
};

// ── tests ──

const testing = std.testing;
const fused = Naming{ .layer_prefix = "model.language_model.layers." };
const per_expert = Naming{ .layer_prefix = "model.layers." };
const FUSED_PREFIX = fused.layer_prefix;

fn f32At(arr: mlx.mlx_array, i: usize) !f32 {
    try mlx.check(mlx.mlx_array_eval(arr));
    const p = mlx.mlx_array_data_float32(arr) orelse return error.Unreadable;
    return p[i];
}

test "imatrix accumulates routed sums, rows and token counts by expert" {
    const s = mlx.gpuStream();
    const alloc = testing.allocator;
    const E: c_int = 3;
    const H: c_int = 2;
    const I: c_int = 2;

    const col = try Collector.init(alloc, s, "/dev/null", 2, E, fused);
    defer col.deinit();

    // rows 0,1; top-2 routing: row0 -> {0,2}, row1 -> {2,2} (a duplicate slot counts twice).
    const x = [_]f32{ 1, 2, 3, 4 };
    const xa = mlx.mlx_array_new_data(&x, &[_]c_int{ 2, H }, 2, .float32);
    defer _ = mlx.mlx_array_free(xa);
    const ids = [_]i32{ 0, 2, 2, 2 };
    const ida = mlx.mlx_array_new_data(&ids, &[_]c_int{ 2, 2 }, 2, .int32);
    defer _ = mlx.mlx_array_free(ida);
    try col.observeGateUp(1, xa, ida);

    const gu = col.layers[1].gu;
    // expert 0: row0 only -> 1, 4;  expert 1: none;  expert 2: row0 + 2*row1 -> 1+18, 4+32
    try testing.expectEqual(@as(f32, 1), try f32At(gu, 0));
    try testing.expectEqual(@as(f32, 4), try f32At(gu, 1));
    try testing.expectEqual(@as(f32, 0), try f32At(gu, 2));
    try testing.expectEqual(@as(f32, 0), try f32At(gu, 3));
    try testing.expectEqual(@as(f32, 19), try f32At(gu, 4));
    try testing.expectEqual(@as(f32, 36), try f32At(gu, 5));

    const rows = col.layers[1].rows;
    try testing.expectEqual(@as(f32, 1), try f32At(rows, 0));
    try testing.expectEqual(@as(f32, 0), try f32At(rows, 1));
    try testing.expectEqual(@as(f32, 3), try f32At(rows, 2));
    try testing.expectEqual(@as(u64, 2), col.layers[1].tokens);

    // The activation rows carry one id each, in row order.
    const act = [_]f32{ 1, 1, 2, 2, 3, 3, 4, 4 };
    const acta = mlx.mlx_array_new_data(&act, &[_]c_int{ 4, I }, 2, .float32);
    defer _ = mlx.mlx_array_free(acta);
    const aids = [_]i32{ 0, 2, 2, 2 };
    const aida = mlx.mlx_array_new_data(&aids, &[_]c_int{ 4, 1 }, 2, .int32);
    defer _ = mlx.mlx_array_free(aida);
    try col.observeDown(1, acta, aida);

    const dn = col.layers[1].down;
    try testing.expectEqual(@as(f32, 1), try f32At(dn, 0));
    try testing.expectEqual(@as(f32, 0), try f32At(dn, 2));
    try testing.expectEqual(@as(f32, 4 + 9 + 16), try f32At(dn, 4));

    // A second chunk adds on top and keeps counting tokens.
    try col.observeGateUp(1, xa, ida);
    try testing.expectEqual(@as(f32, 2), try f32At(col.layers[1].gu, 0));
    try testing.expectEqual(@as(f32, 6), try f32At(col.layers[1].rows, 2));
    try testing.expectEqual(@as(u64, 4), col.layers[1].tokens);

    // An untouched layer stays empty.
    try testing.expect(col.layers[0].gu.ctx == null);
    try testing.expectEqual(@as(u64, 0), col.layers[0].tokens);
}

test "imatrix writes the converter's keys, shapes and layer-normalized values" {
    const s = mlx.gpuStream();
    const alloc = testing.allocator;
    const E: c_int = 3;

    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const out = try std.fs.path.join(alloc, &.{ dir, "imatrix.safetensors" });
    defer alloc.free(out);

    const col = try Collector.init(alloc, s, out, 2, E, fused);
    defer col.deinit();

    const x = [_]f32{ 1, 2, 3, 4 };
    const xa = mlx.mlx_array_new_data(&x, &[_]c_int{ 2, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(xa);
    const ids = [_]i32{ 0, 2, 2, 2 };
    const ida = mlx.mlx_array_new_data(&ids, &[_]c_int{ 2, 2 }, 2, .int32);
    defer _ = mlx.mlx_array_free(ida);
    try col.observeGateUp(1, xa, ida);
    const act = [_]f32{ 1, 1, 2, 2, 3, 3, 4, 4 };
    const acta = mlx.mlx_array_new_data(&act, &[_]c_int{ 4, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(acta);
    const aids = [_]i32{ 0, 2, 2, 2 };
    const aida = mlx.mlx_array_new_data(&aids, &[_]c_int{ 4, 1 }, 2, .int32);
    defer _ = mlx.mlx_array_free(aida);
    try col.observeDown(1, acta, aida);

    const bytes = try col.flush();
    try testing.expect(bytes > 0);

    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    var loaded = try safetensors.loadFile(alloc, io, out, cpu);
    defer loaded.deinit();

    const gu = loaded.get(FUSED_PREFIX ++ "1.mlp.experts.gate_up_proj") orelse return error.TestExpectedEqual;
    try testing.expectEqualSlices(c_int, &[_]c_int{6}, mlx.getShape(gu));
    // 2 tokens in the layer: sum(x^2) per expert channel divided by that count.
    try testing.expectEqual(@as(f32, 0.5), try f32At(gu, 0));
    try testing.expectEqual(@as(f32, 9.5), try f32At(gu, 4));

    const dn = loaded.get(FUSED_PREFIX ++ "1.mlp.experts.down_proj") orelse return error.TestExpectedEqual;
    try testing.expectEqualSlices(c_int, &[_]c_int{6}, mlx.getShape(dn));
    try testing.expectEqual(@as(f32, 14.5), try f32At(dn, 4));

    const rows = loaded.get(FUSED_PREFIX ++ "1.mlp.experts.gate_up_proj.rows") orelse return error.TestExpectedEqual;
    try testing.expectEqualSlices(c_int, &[_]c_int{3}, mlx.getShape(rows));
    try testing.expectEqual(@as(f32, 1), try f32At(rows, 0));
    try testing.expectEqual(@as(f32, 3), try f32At(rows, 2));

    // A layer that never routed contributes no entries.
    try testing.expect(loaded.get(FUSED_PREFIX ++ "0.mlp.experts.gate_up_proj") == null);
}

test "imatrix capture is off without the environment variable" {
    try testing.expect(envPath() == null);
    if (imatrixNamingFor("qwen4_exp") == null) return error.SkipZigTest;
    const alloc = testing.allocator;
    try testing.expect(try Collector.forModel(alloc, mlx.gpuStream(), "qwen4_exp", 4, 8) == null);
}

test "a bare layer prefix keys the same per-layer layout by the checkpoint's own expert names" {
    const s = mlx.gpuStream();
    const alloc = testing.allocator;
    const E: c_int = 3;
    const hidden: c_int = 2;
    const inter: c_int = 4;

    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const out = try std.fs.path.join(alloc, &.{ dir, "flat.safetensors" });
    defer alloc.free(out);

    const col = try Collector.init(alloc, s, out, 3, E, per_expert);
    defer col.deinit();

    const x = [_]f32{ 1, 2, 3, 4 };
    const xa = mlx.mlx_array_new_data(&x, &[_]c_int{ 2, hidden }, 2, .float32);
    defer _ = mlx.mlx_array_free(xa);
    const ids = [_]i32{ 0, 2, 2, 2 };
    const ida = mlx.mlx_array_new_data(&ids, &[_]c_int{ 2, 2 }, 2, .int32);
    defer _ = mlx.mlx_array_free(ida);
    try col.observeGateUp(2, xa, ida);
    const act = [_]f32{ 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4 };
    const acta = mlx.mlx_array_new_data(&act, &[_]c_int{ 4, inter }, 2, .float32);
    defer _ = mlx.mlx_array_free(acta);
    const aida = mlx.mlx_array_new_data(&ids, &[_]c_int{ 4, 1 }, 2, .int32);
    defer _ = mlx.mlx_array_free(aida);
    try col.observeDown(2, acta, aida);
    try testing.expect(try col.flush() > 0);

    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    var loaded = try safetensors.loadFile(alloc, io, out, cpu);
    defer loaded.deinit();

    const gu = loaded.get("model.layers.2.mlp.experts.gate_up_proj") orelse return error.TestExpectedEqual;
    try testing.expectEqualSlices(c_int, &[_]c_int{E * hidden}, mlx.getShape(gu));
    try testing.expectEqual(@as(f32, 0.5), try f32At(gu, 0));
    const dn = loaded.get("model.layers.2.mlp.experts.down_proj") orelse return error.TestExpectedEqual;
    try testing.expectEqualSlices(c_int, &[_]c_int{E * inter}, mlx.getShape(dn));
    try testing.expectEqual(@as(f32, 14.5), try f32At(dn, 2 * inter));
    const rows = loaded.get("model.layers.2.mlp.experts.gate_up_proj.rows") orelse return error.TestExpectedEqual;
    try testing.expectEqualSlices(c_int, &[_]c_int{E}, mlx.getShape(rows));
    try testing.expectEqual(@as(f32, 3), try f32At(rows, 2));

    // The fused prefix is NOT what a flat-prefix file is keyed by.
    try testing.expect(loaded.get(FUSED_PREFIX ++ "2.mlp.experts.gate_up_proj") == null);
}

test "imatrix records a dense linear's input rows under its source weight name" {
    const s = mlx.gpuStream();
    const alloc = testing.allocator;

    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const out = try std.fs.path.join(alloc, &.{ dir, "trunk.safetensors" });
    defer alloc.free(out);

    const col = try Collector.init(alloc, s, out, 3, 4, per_expert);
    defer col.deinit();

    // o_proj of layer 1 sees [batch 1, 2 rows, 2 channels] twice; lm_head one [1, 3, 2].
    const x = [_]f32{ 1, 2, 3, 4 };
    const xa = mlx.mlx_array_new_data(&x, &[_]c_int{ 1, 2, 2 }, 3, .float32);
    defer _ = mlx.mlx_array_free(xa);
    try col.observeLinear(.{ .o_proj = 1 }, xa);
    try col.observeLinear(.{ .o_proj = 1 }, xa);
    const h = [_]f32{ 1, 0, 2, 0, 3, 6 };
    const ha = mlx.mlx_array_new_data(&h, &[_]c_int{ 1, 3, 2 }, 3, .float32);
    defer _ = mlx.mlx_array_free(ha);
    try col.observeLinear(.lm_head, ha);
    try expectError(error.ImatrixLayerOutOfRange, col.observeLinear(.{ .o_proj = 3 }, xa));
    try testing.expect(try col.flush() > 0);

    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    var loaded = try safetensors.loadFile(alloc, io, out, cpu);
    defer loaded.deinit();

    const Want = struct { key: []const u8, vals: []const f32 };
    for ([_]Want{
        // (1+9)*2 / 4 rows, (4+16)*2 / 4 rows
        .{ .key = "model.layers.1.self_attn.o_proj.weight", .vals = &.{ 5, 10 } },
        .{ .key = "model.layers.1.self_attn.o_proj.weight.rows", .vals = &.{4} },
        .{ .key = "lm_head.weight", .vals = &.{ 14.0 / 3.0, 12 } },
        .{ .key = "lm_head.weight.rows", .vals = &.{3} },
    }) |want| {
        const arr = loaded.get(want.key) orelse return error.TestExpectedEqual;
        try testing.expectEqualSlices(c_int, &[_]c_int{@intCast(want.vals.len)}, mlx.getShape(arr));
        for (want.vals, 0..) |v, i| try testing.expectApproxEqRel(v, try f32At(arr, i), 1e-6);
    }
    // A layer whose o_proj never ran, and the expert blocks nobody routed, write nothing.
    try testing.expect(loaded.get("model.layers.0.self_attn.o_proj.weight") == null);
    try testing.expect(loaded.get("model.layers.1.mlp.experts.gate_up_proj") == null);
}

test "imatrix keeps the armed layer's MLP input rows and routing ids for the encoder" {
    const s = mlx.gpuStream();
    const alloc = testing.allocator;
    const col = try Collector.init(alloc, s, "/dev/null", 3, 4, fused);
    defer col.deinit();
    try expectError(error.ImatrixNoRows, col.takeRows());
    col.armRows(1);

    const x0 = [_]f32{ 1, 2, 3, 4 };
    const x1 = [_]f32{ 5, 6 };
    const x_other = [_]f32{ 9, 9 };
    const ids0 = [_]i32{ 0, 3, 2, 1 };
    const ids1 = [_]i32{ 1, 2 };
    const a0 = mlx.mlx_array_new_data(&x0, &[_]c_int{ 2, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(a0);
    const a1 = mlx.mlx_array_new_data(&x1, &[_]c_int{ 1, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(a1);
    const ao = mlx.mlx_array_new_data(&x_other, &[_]c_int{ 1, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(ao);
    const ia0 = mlx.mlx_array_new_data(&ids0, &[_]c_int{ 2, 2 }, 2, .int32);
    defer _ = mlx.mlx_array_free(ia0);
    const ia1 = mlx.mlx_array_new_data(&ids1, &[_]c_int{ 1, 2 }, 2, .int32);
    defer _ = mlx.mlx_array_free(ia1);
    try col.observeGateUp(1, a0, ia0);
    try col.observeGateUp(0, ao, ia1);
    try col.observeGateUp(1, a1, ia1);

    const got = try col.takeRows();
    defer _ = mlx.mlx_array_free(got.x);
    defer alloc.free(got.ids);
    try testing.expectEqual(@as(usize, 2), got.topk);
    try testing.expectEqualSlices(i32, &.{ 0, 3, 2, 1, 1, 2 }, got.ids);
    try testing.expectEqualSlices(c_int, &.{ 3, 2 }, mlx.getShape(got.x));
    try mlx.check(mlx.mlx_array_eval(got.x));
    const data = mlx.mlx_array_data_float32(got.x).?;
    try testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4, 5, 6 }, data[0..6]);
    try expectError(error.ImatrixNoRows, col.takeRows());
}

test "rows captured out of order come back in the order asked, ids with their rows" {
    const s = mlx.gpuStream();
    const alloc = testing.allocator;
    const col = try Collector.init(alloc, s, "/dev/null", 1, 4, fused);
    defer col.deinit();
    col.armRows(0);
    const x0 = [_]f32{ 1, 2, 3, 4 };
    const x1 = [_]f32{ 5, 6 };
    const ids0 = [_]i32{ 0, 3, 2, 1 };
    const ids1 = [_]i32{ 1, 2 };
    const a0 = mlx.mlx_array_new_data(&x0, &[_]c_int{ 2, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(a0);
    const a1 = mlx.mlx_array_new_data(&x1, &[_]c_int{ 1, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(a1);
    const ia0 = mlx.mlx_array_new_data(&ids0, &[_]c_int{ 2, 2 }, 2, .int32);
    defer _ = mlx.mlx_array_free(ia0);
    const ia1 = mlx.mlx_array_new_data(&ids1, &[_]c_int{ 1, 2 }, 2, .int32);
    defer _ = mlx.mlx_array_free(ia1);
    try col.observeGateUp(0, a1, ia1);
    try col.observeGateUp(0, a0, ia0);
    try expectError(error.ImatrixBadShape, col.takeRowsInOrder(&.{0}));

    const got = try col.takeRowsInOrder(&.{ 1, 0 });
    defer _ = mlx.mlx_array_free(got.x);
    defer alloc.free(got.ids);
    try testing.expectEqualSlices(i32, &.{ 0, 3, 2, 1, 1, 2 }, got.ids);
    const data = mlx.mlx_array_data_float32(got.x).?;
    try testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4, 5, 6 }, data[0..6]);
}

test "an encoder request arms the rows tap without the environment variable, and only for a known architecture" {
    const alloc = testing.allocator;
    defer shared().rows_request = null;
    shared().rows_request = 2;
    if (imatrixNamingFor("qwen4_exp") == null) return error.SkipZigTest;
    const col = (try Collector.forModel(alloc, mlx.gpuStream(), "qwen4_exp", 3, 4)) orelse return error.TestExpectedCollector;
    defer col.deinit();
    try testing.expectEqual(@as(usize, 2), col.rows_tap.?.layer);
    try testing.expectEqual(@as(usize, 0), col.path.len);
    try testing.expect((try Collector.forModel(alloc, mlx.gpuStream(), "not_a_served_arch", 3, 4)) == null);
}

test "a collector armed only for rows has no file to flush" {
    const alloc = testing.allocator;
    const col = try Collector.init(alloc, mlx.gpuStream(), "", 1, 2, fused);
    defer col.deinit();
    const x = [_]f32{ 1, 2 };
    const ids = [_]i32{ 0, 1 };
    const xa = mlx.mlx_array_new_data(&x, &[_]c_int{ 1, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(xa);
    const ia = mlx.mlx_array_new_data(&ids, &[_]c_int{ 1, 2 }, 2, .int32);
    defer _ = mlx.mlx_array_free(ia);
    try col.observeGateUp(0, xa, ia);
    try testing.expectEqual(@as(u64, 0), try col.flush());
}

test "imatrix: the eight-lane LE f32 decode equals readInt for every length" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(121);
    const r = prng.random();
    const lens = [_]usize{
        0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1024, 4096,
    };
    for (lens) |n| {
        const slice = try t.allocator.alloc(u8, n * 4);
        defer t.allocator.free(slice);
        const want = try t.allocator.alloc(f32, n);
        defer t.allocator.free(want);
        const got = try t.allocator.alloc(f32, n);
        defer t.allocator.free(got);
        for (slice) |*v| v.* = r.int(u8);
        for (want, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, slice[i * 4 ..][0..4], .little));
        decodeF32Le(slice, got);
        for (want, got) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
        // An unaligned start: the 32-byte loads must not assume the slice is 4-byte aligned.
        const off = try t.allocator.alloc(u8, n * 4 + 1);
        defer t.allocator.free(off);
        @memcpy(off[1..], slice);
        @memset(got, 0);
        decodeF32Le(off[1..], got);
        for (want, got) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "imatrix: a state tensor's byte span is a checked multiply" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), try bytesOf(0, @sizeOf(f32)));
    try t.expectEqual(@as(usize, 12), try bytesOf(3, @sizeOf(f32)));
    try t.expectEqual(@as(usize, 8), try bytesOf(2, @sizeOf(u32)));
    // A header whose shape multiplies out past the address space is a corrupt state file, not a huge one.
    try expectError(error.ImatrixStateCorrupt, bytesOf(std.math.maxInt(usize) / 2, @sizeOf(f32)));
    try expectError(error.ImatrixStateCorrupt, bytesOf(std.math.maxInt(usize), @sizeOf(u32)));
}

test "imatrix: the eight-lane LE f32 decode keeps NaN, Inf, subnormals and signed zeros" {
    const t = std.testing;
    const specials = [_]u32{
        0x0000_0000, 0x8000_0000, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0xFFC0_0000,
        0x0000_0001, 0x807F_FFFF, 0x7F7F_FFFF, 0xFF7F_FFFF, 0x3F80_0000, 0xBF80_0000,
        0x0080_0000, 0x8080_0000, 0x7FFF_FFFF, 0xFFFF_FFFF,
    };
    const n = specials.len * 8;
    const slice = try t.allocator.alloc(u8, n * 4);
    defer t.allocator.free(slice);
    const want = try t.allocator.alloc(f32, n);
    defer t.allocator.free(want);
    const got = try t.allocator.alloc(f32, n);
    defer t.allocator.free(got);
    for (0..n) |i| std.mem.writeInt(u32, slice[i * 4 ..][0..4], specials[i % specials.len], .little);
    for (want, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, slice[i * 4 ..][0..4], .little));
    decodeF32Le(slice, got);
    for (want, got) |x, y| {
        if (std.math.isNan(x) and std.math.isNan(y)) continue;
        try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "imatrix: saveState to a missing parent returns ImatrixWriteFailed without double-free" {
    const t = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    const bad_path = try std.fs.path.join(t.allocator, &.{ dir, "no_such_parent", "state.safetensors" });
    defer t.allocator.free(bad_path);

    var layers = [_]Layer{.{}};
    var col = Collector{
        .allocator = t.allocator,
        .s = .{ .ctx = null },
        .path = &.{},
        .experts = 2,
        .naming = fused,
        .axis = .{ .ctx = null },
        .layers = &layers,
        .o_proj = &.{},
    };
    try expectError(error.ImatrixWriteFailed, col.saveState(bad_path));
}
