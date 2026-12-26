//! MLX-free `expert_io` client facade for non-`expert_io_tp` compile units.
//! Keeps pure page/span/header helpers inline and dispatches I/O pools, page slabs,
//! hinted opens, and pin retries through `expert_io_tp_call.zig`.
const std = @import("std");
const cells = @import("expert_io_tp_cells.zig");
const io_util = @import("io_util.zig");
const wired_pin = @import("wired_pin.zig");
const safetensors = @import("safetensors.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const call_mod = @import("expert_io_tp_call.zig");
const split = @import("unit_split.zig");

pub const align_bytes: usize = std.heap.page_size_max;
pub const SharedState = cells.ExpertIoSharedState;
pub const state_cell = cells.expert_io_state_cell;
pub const readExact = io_util.readExact;
pub const Strided = @import("sushi_trellis").pack.Strided;

pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub fn pageSize() usize {
    return std.heap.pageSize();
}

pub fn checkedRoundUp(n: u64, unit: u64) error{Overflow}!u64 {
    std.debug.assert(unit > 0);
    const rem = n % unit;
    if (rem == 0) return n;
    return std.math.add(u64, n, unit - rem);
}

pub fn checkedPageRoundUp(n: u64) error{Overflow}!u64 {
    return checkedRoundUp(n, @intCast(pageSize()));
}

pub fn pageRoundUp(n: u64) u64 {
    return checkedPageRoundUp(n) catch std.math.maxInt(u64);
}

pub fn pageRoundDown(n: u64) u64 {
    const p: u64 = @intCast(pageSize());
    return n / p * p;
}

pub const ReadHints = struct {
    nocache: bool = true,
    readahead_off: bool = true,
};

pub fn applyReadHints(fd: std.c.fd_t, hints: ReadHints) void {
    call_mod.call("eio_applyReadHints", .{ fd, hints.nocache, hints.readahead_off });
}

pub fn openHinted(path: [:0]const u8, hints: ReadHints) !std.c.fd_t {
    return call_mod.call("eio_openHinted", .{ path, hints.nocache, hints.readahead_off });
}

pub fn openFailureLine(buf: []u8, path: [:0]const u8, e: std.posix.E) []const u8 {
    return call_mod.call("eio_openFailureLine", .{ buf, path, e });
}

pub fn retryUnpinned() void {
    call_mod.call("eio_retryUnpinned", .{});
}

pub fn processDiskBytesRead() u64 {
    return call_mod.call("eio_processDiskBytesRead", .{});
}

pub const TileShape = struct { it: u32, ot: u32, n: u32 };

pub const FillSpan = struct {
    file: u16,
    offset: u64,
    len: u64,
    dst: [*]u8,
    tile: ?TileShape = null,
    strided: ?Strided = null,
};

pub const FillStats = struct {
    bytes_read: u64 = 0,
    bytes_issued: u64 = 0,
    bytes_bounced: u64 = 0,
    /// Tile bytes `layout.tileMajor` moved on the CPU while landing them.
    bytes_reshuffled: u64 = 0,
    reads_direct: u64 = 0,
    reads_issued: u64 = 0,
    pread_ns: u64 = 0,
    max_worker_bytes: u64 = 0,
    min_worker_bytes: u64 = 0,

    /// Combines two `FillStats` snapshots (e.g., serving pool + prefetch pool).
    /// Iterates every field at comptime so newly added `u64` counters are summed automatically
    /// and any non-`u64` field fails compilation until explicitly handled.
    pub fn add(self: FillStats, other: FillStats) FillStats {
        var out: FillStats = .{};
        const sinfo = @typeInfo(FillStats).@"struct";
        inline for (sinfo.field_names, sinfo.field_types) |name, FType| {
            comptime {
                if (FType != u64) @compileError("FillStats.add: unhandled field type for " ++ name);
            }
            if (comptime std.mem.eql(u8, name, "max_worker_bytes")) {
                out.max_worker_bytes = @max(self.max_worker_bytes, other.max_worker_bytes);
            } else if (comptime std.mem.eql(u8, name, "min_worker_bytes")) {
                const self_active = self.max_worker_bytes > 0 or self.min_worker_bytes > 0;
                const other_active = other.max_worker_bytes > 0 or other.min_worker_bytes > 0;
                out.min_worker_bytes = if (self_active and other_active)
                    @min(self.min_worker_bytes, other.min_worker_bytes)
                else if (self_active)
                    self.min_worker_bytes
                else
                    other.min_worker_bytes;
            } else {
                @field(out, name) = @field(self, name) + @field(other, name);
            }
        }
        return out;
    }

    pub fn addInPlace(self: *FillStats, other: FillStats) void {
        self.* = self.add(other);
    }

    /// Saturating counter delta (`self -| prev`) across every additive counter field;
    /// worker extrema are preserved from `self`.
    pub fn sub(self: FillStats, prev: FillStats) FillStats {
        var out: FillStats = .{};
        const sinfo = @typeInfo(FillStats).@"struct";
        inline for (sinfo.field_names, sinfo.field_types) |name, FType| {
            comptime {
                if (FType != u64) @compileError("FillStats.sub: unhandled field type for " ++ name);
            }
            if (comptime std.mem.eql(u8, name, "max_worker_bytes") or std.mem.eql(u8, name, "min_worker_bytes")) {
                @field(out, name) = @field(self, name);
            } else {
                @field(out, name) = @field(self, name) -| @field(prev, name);
            }
        }
        return out;
    }
};

pub const SlabState = enum {
    free,
    filling,
    ready,
    leased,
    readers_complete,
    reclaimable,
};

pub const Lease = struct {
    epoch: u64,
    id: u64,
};

/// Layout-verified mirror of `expert_io.PageSlab` (checked via `assertIdenticalLayout`).
pub const PageSlab = struct {
    allocator: std.mem.Allocator,
    bytes: []align(align_bytes) u8,
    owns_mapping: bool = true,
    pin_state: wired_pin.PinState = .none,
    last_retry_gen: u64 = 0,
    state: SlabState = .free,
    epoch: u64 = 0,
    next_id: u64 = 1,
    live: std.ArrayList(u64) = .empty,
    mu: std.Io.Mutex = .init,
    cv: std.Io.Condition = .init,

    pub fn create(allocator: std.mem.Allocator, len: usize) !*PageSlab {
        const raw = try call_mod.call("eio_pageSlabCreate", .{ allocator, len });
        return @ptrCast(@alignCast(raw));
    }

    pub fn destroy(self: *PageSlab) void {
        call_mod.call("eio_pageSlabDestroy", .{@as(*anyopaque, @ptrCast(self))});
    }
};

pub const Dtype = enum { bf16, f16, u8, u16, u32, f32, f8e4m3, other };

pub fn dtypeFromWire(w: safetensors.WireDtype) Dtype {
    return switch (w) {
        .bf16 => .bf16,
        .f16 => .f16,
        .u16 => .u16,
        .u8, .i8, .f8_e8m0 => .u8,
        .u32 => .u32,
        .f32 => .f32,
        .f8_e4m3 => .f8e4m3,
        else => .other,
    };
}

pub const TensorRegion = struct {
    data_offset: u64,
    tensor_offset: u64,
    tensor_bytes: u64,
    shape: [5]u64,
    rank: u8,
    dtype: Dtype,
};

pub fn tensorRegionFromEntry(shard: *const catalog_mod.ShardMeta, entry: *const catalog_mod.TensorEntry) !TensorRegion {
    if (entry.ndim < 2 or entry.ndim > 5) return error.InvalidSafetensorsTensor;
    var dims: [5]u64 = .{ 0, 0, 0, 0, 0 };
    for (0..entry.ndim) |i| {
        if (entry.shape[i] == 0) return error.InvalidSafetensorsTensor;
        dims[i] = entry.shape[i];
    }
    return .{
        .data_offset = shard.data_start,
        .tensor_offset = entry.rel_offset,
        .tensor_bytes = entry.nbytes,
        .shape = dims,
        .rank = entry.ndim,
        .dtype = dtypeFromWire(entry.wire_dtype),
    };
}

pub const SafetensorsHeader = struct {
    parsed: std.json.Parsed(std.json.Value),
    data_start: u64,

    pub fn read(allocator: std.mem.Allocator, fd: std.c.fd_t) !SafetensorsHeader {
        var out: SafetensorsHeader = undefined;
        try call_mod.call("eio_safetensorsHeaderRead", .{ allocator, fd, @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn deinit(self: *SafetensorsHeader) void {
        self.parsed.deinit();
    }
};

pub fn metadataString(header: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const meta = header.get("__metadata__") orelse return null;
    if (meta != .object) return null;
    const v = meta.object.get(key) orelse return null;
    return if (v == .string) v.string else "";
}

pub const ReadValidate = enum(u8) {
    none = 0,
    fp8_codes,
    fp8_scales,
};

pub const BatchRead = if (split.call_expert_io_tp_extern) BatchReadClient else @import("module_root").expert_io_tp_backend.expert_io.BatchRead;
pub const BatchReadClient = struct {
    fd: std.c.fd_t,
    offset: u64,
    dst: []u8,
    validate: ReadValidate = .none,
    outer: usize = 1,
    run_bytes: u64 = 0,
    piece_bytes: usize = 0,
};
pub const ReadOp = BatchRead;

/// Layout-verified mirror of `expert_io.IoPool` (checked via `assertIdenticalLayout`).
pub const IoPool = if (split.call_expert_io_tp_extern) IoPoolClient else @import("module_root").expert_io_tp_backend.expert_io.IoPool;
pub const IoPoolClient = struct {
    pub const default_chunk: usize = 16 << 20;
    pub const strided_bounce_bytes: usize = 2 << 20;
    pub const default_workers: usize = 8;
    pub const max_workers: usize = 8;

    next: std.atomic.Value(usize) align(std.atomic.cache_line) = .init(0),

    mu: std.Io.Mutex align(std.atomic.cache_line) = .init,
    cv: std.Io.Condition = .init,
    allocator: std.mem.Allocator,
    max_threads: usize,
    chunk_bytes: usize,
    threads: [max_workers - 1]std.Thread = undefined,
    spawned: usize = 0,
    quit: bool = false,

    generation: u64 = 0,
    active_helpers: usize = 0,
    done_helpers: usize = 0,
    items: []const BatchReadClient = &.{},
    bounce_pool: []u8 = &.{},
    bounce_stride: usize = 0,
    failed: std.atomic.Value(bool) = .init(false),
    err: anyerror = error.FillReadFailed,

    chunks: std.ArrayList(BatchReadClient) = .empty,
    scratch: []align(align_bytes) u8 = &.{},

    pub fn init(allocator: std.mem.Allocator, workers_in: usize) IoPoolClient {
        return initWithChunk(allocator, workers_in, default_chunk);
    }

    pub fn initWithChunk(allocator: std.mem.Allocator, workers_in: usize, chunk_bytes: usize) IoPoolClient {
        var out: IoPoolClient = undefined;
        call_mod.call("eio_ioPoolInit", .{ allocator, workers_in, chunk_bytes, @as(*anyopaque, @ptrCast(&out)) });
        return out;
    }

    pub fn deinit(self: *IoPoolClient) void {
        call_mod.call("eio_ioPoolDeinit", .{@as(*anyopaque, @ptrCast(self))});
    }

    pub fn readBatch(self: *IoPoolClient, reads: []const BatchReadClient) !void {
        if (reads.len == 0) return;
        return call_mod.call("eio_ioPoolReadBatch", .{ @as(*anyopaque, @ptrCast(self)), @as(*const anyopaque, @ptrCast(reads.ptr)), reads.len });
    }

    pub fn readOne(self: *IoPoolClient, fd: std.c.fd_t, dst: []u8, offset: u64) !void {
        return call_mod.call("eio_ioPoolReadOne", .{ @as(*anyopaque, @ptrCast(self)), fd, dst, offset });
    }
};

test "fillStats: FillStats.add exhaustively sums every counter field and merges worker extrema" {
    const t = std.testing;
    const sinfo = @typeInfo(FillStats).@"struct";
    var a: FillStats = .{};
    var b: FillStats = .{};
    inline for (sinfo.field_names, 0..) |name, idx| {
        @field(a, name) = 100 * (idx + 1) + 7;
        @field(b, name) = 1000 * (idx + 1) + 13;
    }
    a.max_worker_bytes = 4096;
    a.min_worker_bytes = 1024;
    b.max_worker_bytes = 8192;
    b.min_worker_bytes = 512;

    const sum = a.add(b);
    var in_place = a;
    in_place.addInPlace(b);
    try t.expectEqual(sum, in_place);

    inline for (sinfo.field_names) |name| {
        if (comptime std.mem.eql(u8, name, "max_worker_bytes")) {
            try t.expectEqual(@as(u64, 8192), @field(sum, name));
        } else if (comptime std.mem.eql(u8, name, "min_worker_bytes")) {
            try t.expectEqual(@as(u64, 512), @field(sum, name));
        } else {
            try t.expectEqual(@field(a, name) + @field(b, name), @field(sum, name));
        }
    }

    // Adding an empty pool must preserve active min_worker_bytes instead of crushing it to 0.
    const empty: FillStats = .{};
    try t.expectEqual(a, a.add(empty));
    try t.expectEqual(b, empty.add(b));

    // Saturating delta restores `b`'s counter contributions while preserving `sum`'s extrema.
    const delta = sum.sub(a);
    inline for (sinfo.field_names) |name| {
        if (comptime std.mem.eql(u8, name, "max_worker_bytes") or std.mem.eql(u8, name, "min_worker_bytes")) {
            try t.expectEqual(@field(sum, name), @field(delta, name));
        } else {
            try t.expectEqual(@field(b, name), @field(delta, name));
        }
    }
    // Underflow saturates at zero.
    const under = a.sub(sum);
    try t.expectEqual(@as(u64, 0), under.bytes_read);
    try t.expectEqual(@as(u64, 0), under.reads_issued);
    try t.expectEqual(@as(u64, 0), under.pread_ns);
}
