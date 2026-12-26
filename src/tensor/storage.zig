//! Cooler tensor buffer, mapped/slab storage, and core tensor/store types.
//!
//! Strictly acyclic leaf under `src/tensor/`: never imports `core.zig`, `route.zig`, `ops.zig`,
//! `kernel.zig`, `matmul.zig`, `stock.zig`, `pool.zig`, `arena.zig`, `pass.zig`, or architecture folders.

const std = @import("std");
const build_options = @import("build_options");
const metal = @import("../metal.zig");
const timeline = @import("../timeline_trace.zig");
const types = @import("types.zig");
const plan_trace = @import("plan/plan_trace.zig");
const pool_class = @import("pool_class.zig");

pub const max_dims = 8;
pub const Dtype = types.Dtype;
pub const phases = 6;
pub const page_bytes = pool_class.page_bytes;

/// Words of the counter page (`counterPage`): the first `counter_words` are counters, the rest a counted launch's
/// scratch.
pub const counter_page_words = 8192;
pub const counter_words = 256;

pub const Error = metal.Error || error{
    OutOfMemory,
    TensorError,
    NotEvaluated,
    NotRowContiguous,
    TensorShape,
    TensorDtype,
    TensorUnsupported,
    TensorNull,
    PoolOverBudget,
    ReadsFillingSlab,
    EnvUnparsed,
    DryReadback,
    DryHostWrite,
    DryStore,
    PlanNeedsLease,
    PlanEscape,
    PoolClosed,
    WideFull,
};

/// Sink for recording the human-readable restriction behind a refused operation.
pub const Refusal = struct {
    why: *?[]const u8,

    pub fn refusing(self: Refusal, text: []const u8, e: Error) Error {
        self.why.* = text;
        return e;
    }
};

/// A shape built a piece at a time: past `max_dims` axes a piece is `TensorShape`, never a write past the buffer.
pub const Dims = struct {
    buf: [max_dims]c_int = undefined,
    len: usize = 0,

    pub fn of(dims: []const c_int) Error!Dims {
        var d: Dims = .{};
        try d.appendSlice(dims);
        return d;
    }

    pub fn append(self: *Dims, d: c_int) Error!void {
        if (self.len == max_dims) return error.TensorShape;
        self.buf[self.len] = d;
        self.len += 1;
    }

    pub fn appendSlice(self: *Dims, ds: []const c_int) Error!void {
        if (ds.len > max_dims - self.len) return error.TensorShape;
        @memcpy(self.buf[self.len..][0..ds.len], ds);
        self.len += ds.len;
    }

    pub fn slice(self: *const Dims) []const c_int {
        return self.buf[0..self.len];
    }
};

pub fn itemSize(d: Dtype) usize {
    return switch (d) {
        .bool_, .uint8, .int8 => 1,
        .uint16, .int16, .float16, .bfloat16 => 2,
        .uint32, .int32, .float32 => 4,
        .uint64, .int64, .float64, .complex64 => 8,
    };
}

/// Opaque handle to an arena owner (`arena.Arena`) so `Store.Origin.arena` stays strictly acyclic with `arena.zig`.
pub const ArenaHandle = opaque {};

/// Borrowed slice of the shared wide arena's `metal.Buffer` at byte offset `at`, avoiding a duplicate
/// `MTLBuffer` (which macOS IOGPU double-charges against `iogpu.wired_limit_mb`).
pub const TailBorrow = struct {
    buffer: metal.Buffer,
    at: usize,
    owner: *ArenaHandle,
};

pub const Range = struct { ptr: usize, len: usize };

/// Gives back a mapping the engine wrapped. Called once, on the inference thread.
pub const MappedRelease = *const fn (?*anyopaque) callconv(.c) void;

/// Monotonic Metal pass sequence number (distinct from `RdmaSeq` at compile time).
pub const PassSeq = enum(u64) {
    none = 0,
    _,

    pub inline fn from(v: u64) PassSeq {
        return @fromBackingInt(@intCast(v));
    }

    pub inline fn raw(self: PassSeq) u64 {
        return @backingInt(self);
    }

    pub inline fn isNone(self: PassSeq) bool {
        return self == .none;
    }

    pub inline fn isSome(self: PassSeq) bool {
        return self != .none;
    }

    pub inline fn lt(self: PassSeq, other: PassSeq) bool {
        return self.raw() < other.raw();
    }

    pub inline fn le(self: PassSeq, other: PassSeq) bool {
        return self.raw() <= other.raw();
    }

    pub inline fn gt(self: PassSeq, other: PassSeq) bool {
        return self.raw() > other.raw();
    }

    pub inline fn ge(self: PassSeq, other: PassSeq) bool {
        return self.raw() >= other.raw();
    }

    pub inline fn max(self: PassSeq, other: PassSeq) PassSeq {
        return from(@max(self.raw(), other.raw()));
    }

    pub inline fn min(self: PassSeq, other: PassSeq) PassSeq {
        return from(@min(self.raw(), other.raw()));
    }

    pub inline fn next(self: PassSeq) PassSeq {
        return from(self.raw() + 1);
    }

    pub inline fn prev(self: PassSeq) PassSeq {
        return from(self.raw() - 1);
    }

    pub inline fn prevSat(self: PassSeq) PassSeq {
        return from(self.raw() -| 1);
    }
};

/// Monotonic RDMA collective sequence number (distinct from `PassSeq` at compile time).
pub const RdmaSeq = enum(u64) {
    none = 0,
    _,

    pub inline fn from(v: u64) RdmaSeq {
        return @fromBackingInt(@intCast(v));
    }

    pub inline fn raw(self: RdmaSeq) u64 {
        return @backingInt(self);
    }

    pub inline fn isNone(self: RdmaSeq) bool {
        return self == .none;
    }

    pub inline fn isSome(self: RdmaSeq) bool {
        return self != .none;
    }

    pub inline fn lt(self: RdmaSeq, other: RdmaSeq) bool {
        return self.raw() < other.raw();
    }

    pub inline fn le(self: RdmaSeq, other: RdmaSeq) bool {
        return self.raw() <= other.raw();
    }

    pub inline fn gt(self: RdmaSeq, other: RdmaSeq) bool {
        return self.raw() > other.raw();
    }

    pub inline fn ge(self: RdmaSeq, other: RdmaSeq) bool {
        return self.raw() >= other.raw();
    }

    pub inline fn max(self: RdmaSeq, other: RdmaSeq) RdmaSeq {
        return from(@max(self.raw(), other.raw()));
    }
};

/// A shared page-aligned mapping wrapped ONCE as a single `metal.Buffer`, backing many sub-allocated
/// weight tensors (`wrapMappedSlice` / `moveToMappedSlice`) without per-tensor `MTLBuffer` creation.
/// Created with `refs = 1` for the builder; each sub-allocated `Store` retains one reference until
/// its last GPU pass finishes and `freeAlias` calls `releaseMappedSlab`.
pub const MappedSlab = struct {
    buffer: metal.Buffer,
    ptr: [*]u8,
    len: usize,
    payload: ?*anyopaque,
    release_fn: MappedRelease,
    refs: std.atomic.Value(usize) = .init(1),
    gen: u32 = 0,
    last_seq: PassSeq = .none,
    /// `registerGuardSlab` could not insert into `guard_live_slabs` (OOM): the guard treats the slab as
    /// live without a registry entry so its last release is not mistaken for a double free.
    guard_reg_oom: bool = false,
};

/// Queue-local watermarks on storage that may outlive a TP group. The engine thread owns
/// both the queue switch and these marks. Metal pass sequences have a separate lifetime.
var rdma_generation: u64 = 1;

pub fn changeRdmaQueue() void {
    rdma_generation = std.math.add(u64, rdma_generation, 1) catch @panic("RDMA queue generation exhausted");
}

pub fn RdmaFences(comptime Marks: type) type {
    return struct {
        queue: u64 = 0,
        marks: Marks = .{},

        pub fn get(self: *const @This()) Marks {
            return if (self.queue == rdma_generation) self.marks else .{};
        }

        pub fn update(self: *@This()) *Marks {
            if (self.queue != rdma_generation) self.* = .{ .queue = rdma_generation };
            return &self.marks;
        }
    };
}

pub const StoreFences = RdmaFences(struct {
    write_seq: RdmaSeq = .none,
    read_seq: RdmaSeq = .none,

    pub fn last(marks: @This()) RdmaSeq {
        return marks.write_seq.max(marks.read_seq);
    }
});

/// Backing ownership mode for a `.mapped` store (mutually exclusive by construction).
pub const MappedBacking = union(enum) {
    /// Standalone `metal.Buffer` wrapping host pages directly; accounted in `mapped_bytes`.
    standalone,
    /// Sub-allocation inside a shared `MappedSlab`; `buffer` is released when the slab's last ref dies.
    slab: *MappedSlab,
    /// Borrowed slice of the shared wide arena's `metal.Buffer` over its tail past `Layout.keep`
    /// (zero duplicate `MTLBuffer`); decrements the arena's borrow count on destruction without releasing `buffer`.
    arena_tail: *ArenaHandle,
    /// Standalone aliased `metal.Buffer` (`wrapMappedAliased` outside the arena tail); payload is
    /// `buffer.allocatedSize()` tracked in `aliased_mapped_bytes` instead of `mapped_bytes`.
    aliased: u64,
};

/// The bytes a tensor's data lives in. A view shares its base's store.
pub const Store = struct {
    buffer: metal.Buffer,
    /// Where the data starts in `buffer`, and the host address of that byte.
    at: usize,
    ptr: [*]u8,
    len: usize,
    refs: u32 = 1,
    /// The last pass that binds it. The host touches the bytes only once that pass has run.
    seq: PassSeq = .none,
    /// Pass sequence watermark tracking membership in `Scheduler.pass_binds` (preserved across
    /// `ar.spare` store-struct reuse so recycled arena `*Store` pointers are never appended twice).
    bind_seq: PassSeq = .none,
    origin: Origin,
    /// The recording that asked for it (`Recording.gen`, 0 for none) and its ask there.
    plan_gen: u32 = 0,
    plan_ref: plan_trace.Ref = 0,
    /// The recording one of whose dispatches wrote it: a host read of it then reads that execution's GPU work (D10).
    wrote_gen: u32 = 0,
    /// A dry recording's dispatch wrote it, dropped: its bytes are not the ones its tensors say, so no real dispatch or
    /// host read takes it again until it is freed (the counter page, which every launch leaves zero, aside).
    dry_written: bool = false,
    /// An arena store: the pass and the highest level of its last dispatches (`markOf`), which the next tenant of its
    /// bytes goes above; its index in `Arena.live`; and whether its execution ended with it alive (`escaped`): its
    /// bytes are another execution's from then, and a bind or a host read of it is refused.
    level_seq: PassSeq = .none,
    level_hi: u32 = 0,
    lev_seq: PassSeq = .none,
    lev_read: u32 = 0,
    lev_write: u32 = 0,
    lev_whole: u32 = 0,
    live_at: u32 = 0,
    escaped: bool = false,
    /// Every byte is zero: the buffer is new from the device and nothing has written it (`takeZero`).
    known_zero: bool = false,
    /// True ONLY for streaming `PageSlab` mappings whose bytes may be asynchronously overwritten by `fill_marks`.
    /// Immutable static model weights leave this `false` so `Scheduler.bindBuffer` skips `pass_mapped` tracking.
    fillable: bool = false,
    /// Set once `refs` reaches 0; checked under `SUSHI_MEM_GUARD>=1` to catch double-free without underflowing `refs`.
    guard_freed: bool = false,
    /// Set under `SUSHI_MEM_GUARD=2` when trailing 64-byte redzone canary is stamped at `ptr[len..len+64)`.
    guard_redzone: bool = false,
    /// Set under `SUSHI_MEM_GUARD=2` when retired pool buffer head/tail windows are scribbled with WAF poison.
    guard_poisoned: bool = false,
    /// Monotonic generation tag bumped on allocation / reuse for `SUSHI_TIMELINE_MEM` and `SUSHI_MEM_GUARD`.
    gen: u32 = 0,
    /// Highest RDMA sequence reading from or writing into this store.
    rdma: StoreFences = .{},

    pub const Origin = union(enum) {
        /// An ask of a dry recording: no buffer. A host ask keeps a host scratch of its bytes, which its filler writes
        /// (D8); it lives only while recording and is no arena or pool memory.
        dry: ?[]u8,
        /// A buffer of the pool, by size class.
        pool: u16,
        /// Memory its maker mapped and the engine wrapped (`wrapMapped`): `release(payload)` gives it back. `owned`: a
        /// state owner's buffer (`wrapOwned`), written in place while it is sole; else its maker's (a weight), never.
        mapped: struct {
            payload: ?*anyopaque,
            release: MappedRelease,
            owned: bool = false,
            backing: MappedBacking = .standalone,
        },
        /// A buffer the engine holds for the process (`counterPage`): never released, never written in place.
        held,
        /// A place in an arena's D97 region (`beginNarrow` / `beginNarrowOn` / `beginWide`): scratch from the scratch
        /// region (`len` bytes starting at `at`, given back to first-fit gaps on drop) or host-filled from the host
        /// ring's replica, owned by `owner` (either the shared wide arena or a per-model `NarrowArena`).
        arena: struct { owner: *ArenaHandle, at: u64, len: u64, host: bool },
    };
};

pub const Stores = std.AutoHashMapUnmanaged(*Store, void);

pub const Tensor = struct {
    store: *Store,
    /// Bytes from the store's start to element 0.
    offset: usize,
    dtype: Dtype,
    ndim: u8,
    shape: [max_dims]c_int,
    /// In elements, as MLX reports strides.
    strides: [max_dims]usize,
    /// A slice update not yet written: `ops.settle` writes it before the bytes are first used.
    pending: ?*Pending = null,
    /// False once released: the box waits for its next tensor, and a second release of the same handle is refused.
    live: bool = true,
    /// Cached result of `computeRowContiguous()`, maintained at construction and every shape/stride mutation.
    row_contiguous: bool = true,
    /// Monotonic generation tag bumped on each `BoxPool.box()` checkout so freed handles cannot be silently aliased.
    gen: u32 = 0,

    pub fn dims(t: *const Tensor) []const c_int {
        return t.shape[0..t.ndim];
    }

    pub fn size(t: *const Tensor) usize {
        var n: usize = 1;
        for (t.dims()) |d| n *= @intCast(d);
        return n;
    }

    pub fn nbytes(t: *const Tensor) usize {
        return t.size() * itemSize(t.dtype);
    }

    /// The bytes from the first element `t` reads to the end of the last, whatever its strides skip between them.
    pub fn reach(t: *const Tensor) usize {
        var last: usize = 0;
        for (t.dims(), t.strides[0..t.ndim]) |n, stride| {
            if (n == 0) return 0;
            last += (@as(usize, @intCast(n)) - 1) * stride;
        }
        return (last + 1) * itemSize(t.dtype);
    }

    /// Whether an axis reads one element many times, as a broadcast does.
    pub fn repeats(t: *const Tensor) bool {
        for (t.dims(), t.strides[0..t.ndim]) |n, stride| if (n > 1 and stride == 0) return true;
        return false;
    }

    pub fn computeRowContiguous(t: *const Tensor) bool {
        var want: usize = 1;
        var axis: usize = t.ndim;
        while (axis > 0) {
            axis -= 1;
            if (t.shape[axis] != 1 and t.strides[axis] != want) return false;
            want *= @intCast(t.shape[axis]);
        }
        return true;
    }

    pub fn refreshRowContiguous(t: *Tensor) void {
        t.row_contiguous = t.computeRowContiguous();
    }

    pub inline fn rowContiguous(t: *const Tensor) bool {
        std.debug.assert(t.row_contiguous == t.computeRowContiguous());
        return t.row_contiguous;
    }

    pub fn setShape(t: *Tensor, shape: []const c_int) Error!void {
        if (shape.len > max_dims) return error.TensorShape;
        t.ndim = @intCast(shape.len);
        var stride: usize = 1;
        var axis = shape.len;
        while (axis > 0) {
            axis -= 1;
            if (shape[axis] < 0) return error.TensorShape;
            t.shape[axis] = shape[axis];
            t.strides[axis] = stride;
            stride = std.math.mul(usize, stride, @intCast(shape[axis])) catch return error.TensorShape;
        }
        t.row_contiguous = true;
    }
};

/// `update` to be written over `start..stop` of the tensor that holds this.
pub const Pending = struct {
    update: *Tensor,
    start: [max_dims]c_int,
    stop: [max_dims]c_int,
};

pub const Stats = struct {
    dispatches: u64 = 0,
    barriers: u64 = 0,
    /// Dispatches encoded a second time by the double switch (`kernelDoubled`), not counted in `dispatches`.
    doubled: u64 = 0,
    /// Time the inference thread spent waiting for the GPU, and committing passes.
    wait_ns: u64 = 0,
    commit_ns: u64 = 0,
    submits: u64 = 0,
    waits: u64 = 0,
    /// Bytes of pool buffers Metal has allocated for the engine, in use or free; those free; and what the tensors
    /// in use asked for.
    pool_bytes: u64 = 0,
    pool_free: u64 = 0,
    pool_asked: u64 = 0,
    /// Free buffers released to keep the pool inside its budget.
    pool_evictions: u64 = 0,
    /// Fresh Metal buffer allocations (`dev.alloc`) caused by pool free-list misses.
    pool_misses: u64 = 0,
    /// Total pool buffer checkouts (both free-list reuses and fresh allocations).
    pool_allocs: u64 = 0,
    /// Explicit pool trim passes (`trim` / `trimFreeAbove`).
    pool_trims: u64 = 0,
    /// Bytes `ops.zeros` wrote: a buffer new from the device is zeros already and takes none.
    zero_fill_bytes: u64 = 0,
    /// Passes handed over early: a burst's first because the GPU had none of ours to run, the rest behind it.
    kicks: u64 = 0,
    /// Passes handed over because they freed `pass_freed_cap` bytes they still bind.
    freed_kicks: u64 = 0,
    /// Passes handed over at the planned narrow dispatch bound or the wide limit of 512 dispatches.
    bound_kicks: u64 = 0,
    /// The most dispatches one pass held, and the most passes committed and unfinished at once.
    longest_pass: u64 = 0,
    most_flying: u64 = 0,
    /// Passes a caller handed over by `submit`, outside the kicks and the waits.
    handovers: u64 = 0,
    /// GPU time of our command buffers, and the time between one ending and the next beginning when that is under
    /// `gap_limit_s`: the GPU had none of ours to run. Buffers whose times Metal had not set yet are counted apart.
    gpu_busy_ns: u64 = 0,
    gpu_gap_ns: u64 = 0,
    gpu_untimed: u64 = 0,
    /// The pauses by length: under 20 us, under 100 us, under 1 ms, longer; how many and their time.
    gpu_gap_count: [4]u64 = @splat(0),
    gpu_gap_sum: [4]u64 = @splat(0),
    /// The pauses by the phase of the pass that ended them.
    gpu_gap_phase: [phases]u64 = @splat(0),
    /// Bytes of the mappings the engine wraps as buffers of its own (`wrapMapped`).
    mapped_bytes: u64 = 0,
    /// Bytes of live `wrapMappedAliased` buffers as Metal counts them (`MTLBuffer.allocatedSize`), over pages already
    /// accounted for by another Metal buffer (such as the static arena's mapped tail).
    aliased_mapped_bytes: u64 = 0,
    /// Slice updates written into the base's bytes, and those that had to copy the base first.
    updates_in_place: u64 = 0,
    updates_copied: u64 = 0,
    /// Tensors asked of the pool since the engine began, and their bytes (`freshFor`): a recording holds each one.
    asks: u64 = 0,
    ask_bytes: u64 = 0,
    /// Asks made while the pool was closed and no wide phase open, and their bytes: refused, or served by a census.
    closed_asks: u64 = 0,
    closed_ask_bytes: u64 = 0,
    /// Executions on the arena, the places they asked for, and those placed over bytes a dispatch of the open pass
    /// still binds: each takes that dispatch's level as its floor (`markNow`).
    executions: u64 = 0,
    arena_asks: u64 = 0,
    arena_floors: u64 = 0,
    /// Wide executions (D97), the places they asked for, and their scratch's highest top.
    wide_executions: u64 = 0,
    wide_asks: u64 = 0,
    wide_high: u64 = 0,
    /// The last wide execution's own highest top.
    wide_last_high: u64 = 0,
};

pub const gpa = if (build_options.test_seams) test_host_alloc.allocator() else std.heap.c_allocator;

pub const test_host_alloc = struct {
    /// TEST-ONLY: fail host allocations on the calling thread to exercise OOM fallback paths without racing MLX's completion thread.
    pub threadlocal var fail_alloc: bool = false;

    pub fn allocator() std.mem.Allocator {
        return .{ .ptr = undefined, .vtable = &vtable };
    }

    const vtable: std.mem.Allocator.VTable = .{
        .alloc = alloc,
        .resize = resize,
        .remap = remap,
        .free = free,
    };

    fn alloc(_: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        if (fail_alloc) return null;
        return std.heap.c_allocator.rawAlloc(len, alignment, ret_addr);
    }

    fn resize(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        if (fail_alloc and new_len > memory.len) return false;
        return std.heap.c_allocator.rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remap(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        if (fail_alloc and new_len > memory.len) return null;
        return std.heap.c_allocator.rawRemap(memory, alignment, new_len, ret_addr);
    }

    fn free(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        std.heap.c_allocator.rawFree(memory, alignment, ret_addr);
    }
};

// ── Dry scratch backing ──

/// The address of a dry ask with no bytes, which nothing may read.
pub const dry_ptr: [*]u8 = @ptrFromInt(page_bytes);

var dry_store_pool: std.ArrayList(*Store) = .empty;

pub fn dryStorePoolLen() usize {
    return dry_store_pool.items.len;
}

pub fn deinitDryStorePool() void {
    for (dry_store_pool.items) |s| gpa.destroy(s);
    dry_store_pool.deinit(gpa);
    dry_store_pool = .empty;
}

pub fn freeDryStore(store: *Store) void {
    if (store.origin.dry) |b| freeDryScratch(b);
    gpa.destroy(store);
}

pub fn recycleDryStore(store: *Store) void {
    if (store.origin.dry) |b| freeDryScratch(b);
    dry_store_pool.append(gpa, store) catch gpa.destroy(store);
}

/// A dry host ask this large takes whole pages, which the system hands out zeroed and backs only as they are touched:
/// a state reserved for a long context is written by no host in a dry recording, and zeroing it each probe was most of
/// a plan build's time.
const dry_paged_min: usize = 64 << 10;

pub fn dryScratch(len: usize) Error![]u8 {
    if (len >= dry_paged_min) {
        const page_sz = std.heap.pageSize();
        if (len > std.math.maxInt(usize) - (page_sz - 1)) return error.OutOfMemory;
        const aligned_len = std.mem.alignForward(usize, len, page_sz);
        const mapped = std.posix.mmap(null, aligned_len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch return error.OutOfMemory;
        return mapped[0..len];
    }
    const b = gpa.alloc(u8, len) catch return error.OutOfMemory;
    @memset(b, 0);
    return b;
}

pub fn freeDryScratch(b: []u8) void {
    if (b.len >= dry_paged_min) {
        std.posix.munmap(@alignCast(b.ptr[0..std.mem.alignForward(usize, b.len, std.heap.pageSize())]));
    } else gpa.free(b);
}

pub fn dryStore(len: usize, for_host: bool) Error!*Store {
    const store = dry_store_pool.pop() orelse (gpa.create(Store) catch return error.OutOfMemory);
    errdefer dry_store_pool.append(gpa, store) catch gpa.destroy(store);
    // Zeros until its filler writes it, so a read before the fill gives the same bytes every run.
    const scratch: ?[]u8 = if (for_host) try dryScratch(len) else null;
    store.* = .{ .buffer = .{ .raw = null }, .at = 0, .ptr = if (scratch) |b| b.ptr else dry_ptr, .len = len, .origin = .{ .dry = scratch } };
    return store;
}

// ── Tensor box pool & counter page ──

pub const BoxPool = struct {
    boxes: std.ArrayList(*Tensor) = .empty,
    /// The counter page (`counterPage`), made at its first ask.
    counters: ?*Tensor = null,
    live_count: u64 = 0,
    live_arrays_atomic: std.atomic.Value(u64) = .init(0),

    pub fn liveArrays(self: *const BoxPool) u64 {
        return self.live_arrays_atomic.load(.monotonic);
    }

    pub fn box(self: *BoxPool) Error!*Tensor {
        const t = self.boxes.pop() orelse blk: {
            const fresh = gpa.create(Tensor) catch return error.OutOfMemory;
            fresh.gen = 0;
            break :blk fresh;
        };
        t.pending = null;
        t.live = true;
        t.gen +%= 1;
        if (t.gen == 0) t.gen = 1;
        self.live_count += 1;
        self.live_arrays_atomic.store(self.live_count, .monotonic);
        return t;
    }

    /// The box of a tensor that is gone, kept for the next one.
    pub fn unbox(self: *BoxPool, t: *Tensor) void {
        t.live = false;
        self.live_count -|= 1;
        self.live_arrays_atomic.store(self.live_count, .monotonic);
        self.boxes.append(gpa, t) catch gpa.destroy(t);
    }

    /// Another tensor on `base`'s bytes, to be given its own shape, strides and offset.
    pub fn share(self: *BoxPool, base: *const Tensor) Error!*Tensor {
        const t = try self.box();
        const gen = t.gen;
        t.* = base.*;
        t.gen = gen;
        t.live = true;
        t.pending = null;
        t.store.refs += 1;
        return t;
    }

    /// A handle on the engine's counter page, u32 [counter_page_words], zero when Metal makes it and held for the process.
    /// Only a counted launch binds it (`kernel.launchCounted`), and each leaves the counters zero when it ends.
    pub fn counterPage(self: *BoxPool, dev: *const metal.Device) Error!*Tensor {
        if (self.counters == null) {
            const t = try self.box();
            errdefer self.unbox(t);
            try t.setShape(&.{counter_page_words});
            t.dtype = .uint32;
            t.offset = 0;
            const buffer = try dev.alloc(counter_page_words * 4);
            errdefer buffer.release();
            const store = gpa.create(Store) catch return error.OutOfMemory;
            store.* = .{ .buffer = buffer, .at = 0, .ptr = buffer.bytes().ptr, .len = counter_page_words * 4, .origin = .held };
            t.store = store;
            self.counters = t;
        }
        return self.share(self.counters.?);
    }
};

pub fn newPending(update: *Tensor, start: []const c_int, stop: []const c_int) Error!*Pending {
    const p = gpa.create(Pending) catch return error.OutOfMemory;
    p.* = .{ .update = update, .start = @splat(0), .stop = @splat(0) };
    @memcpy(p.start[0..start.len], start);
    @memcpy(p.stop[0..stop.len], stop);
    return p;
}

// ── Mapped & slab storage, alias retirement, and cross-thread counters ──

pub const MappedCounters = struct {
    mapped_total: std.atomic.Value(u64) = .init(0),
    aliased_mapped_total: std.atomic.Value(u64) = .init(0),
    mapped_retired_bytes: std.atomic.Value(u64) = .init(0),

    /// `Stats.mapped_bytes`, readable off the inference thread.
    pub fn mappedTotal(self: *const MappedCounters) u64 {
        return self.mapped_total.load(.monotonic);
    }

    /// `Stats.aliased_mapped_bytes`, readable off the inference thread.
    pub fn aliasedMappedTotal(self: *const MappedCounters) u64 {
        return self.aliased_mapped_total.load(.monotonic);
    }

    /// Retired mapped alias bytes awaiting GPU pass completion (`s.mapped.retired`).
    pub fn mappedRetired(self: *const MappedCounters) u64 {
        return self.mapped_retired_bytes.load(.monotonic);
    }

    pub fn addRetired(self: *MappedCounters, bytes: u64) void {
        _ = self.mapped_retired_bytes.fetchAdd(bytes, .monotonic);
    }

    pub fn subRetired(self: *MappedCounters, bytes: u64) void {
        var cur = self.mapped_retired_bytes.load(.monotonic);
        while (true) {
            const next = cur -| bytes;
            cur = self.mapped_retired_bytes.cmpxchgWeak(cur, next, .monotonic, .monotonic) orelse return;
        }
    }
};

var guard_slab_mu: std.c.pthread_mutex_t = .{};
var guard_live_slabs: std.AutoHashMapUnmanaged(usize, u32) = .empty;
var guard_slab_gen: std.atomic.Value(u32) = .init(1);
/// Live slabs whose registry insert failed (`MappedSlab.guard_reg_oom`); guarded by `guard_slab_mu`.
/// Zero keeps `guardDetachMappedSlab` from ever dereferencing an unregistered (bogus) pointer.
var guard_oom_slabs: usize = 0;

fn nextSlabGen() u32 {
    const g = guard_slab_gen.fetchAdd(1, .monotonic);
    return if (g == 0) 1 else g;
}

pub fn registerGuardSlab(slab: *MappedSlab, pc: usize) void {
    const guard_on = timeline.memGuardEnabled();
    const trace_on = timeline.memTraceEnabled();
    if (guard_on or trace_on) {
        @branchHint(.unlikely);
        slab.gen = nextSlabGen();
        if (guard_on) {
            _ = std.c.pthread_mutex_lock(&guard_slab_mu);
            defer _ = std.c.pthread_mutex_unlock(&guard_slab_mu);
            slab.guard_reg_oom = false;
            guard_live_slabs.put(gpa, @intFromPtr(slab), slab.gen) catch {
                slab.guard_reg_oom = true;
                guard_oom_slabs += 1;
            };
        }
        if (trace_on) {
            timeline.recordMemLife(.{
                .op = "alloc",
                .id = @intFromPtr(slab),
                .gen = slab.gen,
                .ptr = @intFromPtr(slab.ptr),
                .bytes = slab.len,
                .tag = "mapped_slab",
                .pc = pc,
            });
        }
    }
}

pub const GuardSlabDetach = enum { abort, keep, freed };

/// Atomically checks `SUSHI_MEM_GUARD=1` invariants (`guard_live_slabs` presence + generation match +
/// non-zero refcount), decrements `slab.refs` via CAS, checks `gpu_async_uaf`, and removes `slab` from
/// `guard_live_slabs` iff this thread won the `1 -> 0` last-reference transition.
/// Eliminates TOCTOU races between multi-ref releases and never holds `guard_slab_mu` while logging faults.
pub fn guardDetachMappedSlab(slab: *MappedSlab, sched_done: ?PassSeq, pc: usize) GuardSlabDetach {
    const key = @intFromPtr(slab);
    const Fault = struct {
        reason: []const u8,
        gen: u32 = 0,
        ptr: u64 = 0,
        len: u64 = 0,
        last_seq: PassSeq = .none,
    };
    var fault: ?Fault = null;
    var res: GuardSlabDetach = .keep;
    {
        _ = std.c.pthread_mutex_lock(&guard_slab_mu);
        defer _ = std.c.pthread_mutex_unlock(&guard_slab_mu);
        const registered = guard_live_slabs.get(key);
        const oom_live = registered == null and guard_oom_slabs > 0 and slab.guard_reg_oom;
        if (registered != null or oom_live) {
            if (registered != null and registered.? != slab.gen) {
                fault = .{ .reason = "double_free", .gen = slab.gen, .ptr = @intFromPtr(slab.ptr), .len = slab.len, .last_seq = slab.last_seq };
                res = .abort;
            } else {
                var cur = slab.refs.load(.acquire);
                while (true) {
                    if (cur == 0) {
                        fault = .{ .reason = "double_free", .gen = slab.gen, .ptr = @intFromPtr(slab.ptr), .len = slab.len, .last_seq = slab.last_seq };
                        res = .abort;
                        break;
                    }
                    if (slab.refs.cmpxchgWeak(cur, cur - 1, .acq_rel, .acquire)) |actual| {
                        cur = actual;
                        continue;
                    }
                    if (cur == 1) {
                        if (sched_done) |done| {
                            if (slab.last_seq.gt(done)) {
                                fault = .{ .reason = "gpu_async_uaf", .gen = slab.gen, .ptr = @intFromPtr(slab.ptr), .len = slab.len, .last_seq = slab.last_seq };
                            }
                        }
                        if (oom_live) {
                            // Clear so a stale alias of this freed slab is not re-admitted while other OOM slabs live.
                            slab.guard_reg_oom = false;
                            guard_oom_slabs -= 1;
                        } else _ = guard_live_slabs.remove(key);
                        res = .freed;
                    } else {
                        res = .keep;
                    }
                    break;
                }
            }
        } else {
            fault = .{ .reason = "double_free" };
            res = .abort;
        }
    }
    if (fault) |f| {
        timeline.recordGuardFault(f.reason, "mapped_slab", key, f.gen, f.ptr, f.len, pc, if (sched_done) |d| d.raw() else 0, f.last_seq.raw());
    }
    return res;
}

/// Checks `SUSHI_MEM_GUARD=1` invariants and decrements `slab.refs` when guard is enabled.
/// Returns `false` if a double-free was caught (caller must abort release without dereferencing `slab`).
pub fn checkGuardSlabRelease(slab: *MappedSlab, sched_done: ?PassSeq, pc: usize) bool {
    if (timeline.memGuardEnabled()) {
        @branchHint(.unlikely);
        return guardDetachMappedSlab(slab, sched_done, pc) != .abort;
    }
    return true;
}

pub fn checkGuardSlabLive(slab: *const MappedSlab, pc: usize) bool {
    if (timeline.memGuardEnabled()) {
        @branchHint(.unlikely);
        const key = @intFromPtr(slab);
        const live_gen: ?u32 = blk: {
            _ = std.c.pthread_mutex_lock(&guard_slab_mu);
            defer _ = std.c.pthread_mutex_unlock(&guard_slab_mu);
            const registered = guard_live_slabs.get(key);
            if (registered == null and guard_oom_slabs > 0 and slab.guard_reg_oom) break :blk slab.gen;
            break :blk registered;
        };
        if (live_gen == null or live_gen.? != slab.gen) {
            timeline.recordGuardFault("use_after_free", "mapped_slab", key, slab.gen, @intFromPtr(slab.ptr), slab.len, pc, 0, slab.last_seq.raw());
            return false;
        }
    }
    return true;
}

pub const MappedStorage = struct {
    /// Mapped stores dropped while a pass that binds them had not run: released at the next sync.
    retired: std.ArrayList(*Store) = .empty,

    pub fn wrapMappedInner(
        boxes: *BoxPool,
        counters: *MappedCounters,
        stats: *Stats,
        ptr: [*]u8,
        dtype: Dtype,
        shape: []const c_int,
        payload: ?*anyopaque,
        release_fn: MappedRelease,
        aliased: bool,
        fillable: bool,
        tail_borrow_hooks: anytype,
    ) Error!*Tensor {
        const t = try boxes.box();
        errdefer boxes.unbox(t);
        try t.setShape(shape);
        t.dtype = dtype;
        t.offset = 0;
        const nbytes = std.math.mul(usize, t.size(), itemSize(dtype)) catch return error.TensorShape;
        const len = @max(nbytes, 1);
        const store = gpa.create(Store) catch return error.OutOfMemory;
        errdefer gpa.destroy(store);
        if (aliased) {
            if (tail_borrow_hooks.borrow(ptr, len)) |borrowed| {
                store.* = .{
                    .buffer = borrowed.buffer,
                    .at = borrowed.at,
                    .ptr = ptr,
                    .len = len,
                    .fillable = fillable,
                    .origin = .{ .mapped = .{
                        .payload = payload,
                        .release = release_fn,
                        .backing = .{ .arena_tail = borrowed.owner },
                    } },
                };
                t.store = store;
                return t;
            }
        }
        const buffer = try (try metal.device()).wrap(ptr, len);
        const backing: MappedBacking = if (aliased) .{ .aliased = @as(u64, @intCast(buffer.allocatedSize())) } else .standalone;
        store.* = .{ .buffer = buffer, .at = 0, .ptr = ptr, .len = len, .fillable = fillable, .origin = .{ .mapped = .{
            .payload = payload,
            .release = release_fn,
            .backing = backing,
        } } };
        t.store = store;
        switch (backing) {
            .aliased => |aliased_bytes| {
                stats.aliased_mapped_bytes += aliased_bytes;
                counters.aliased_mapped_total.store(stats.aliased_mapped_bytes, .monotonic);
            },
            .standalone => {
                stats.mapped_bytes += len;
                counters.mapped_total.store(stats.mapped_bytes, .monotonic);
            },
            .slab, .arena_tail => unreachable,
        }
        if (timeline.memTraceEnabled()) {
            @branchHint(.unlikely);
            store.gen = nextSlabGen();
            timeline.recordMemLife(.{
                .op = "alloc",
                .id = @intFromPtr(store),
                .gen = store.gen,
                .ptr = @intFromPtr(ptr),
                .bytes = len,
                .tag = "mapped_slab",
                .pc = @returnAddress(),
            });
        }
        return t;
    }

    pub const PendingUnmap = struct {
        release: MappedRelease,
        payload: ?*anyopaque,
        buf_raw: metal.id = null,
        guard_id: u64 = 0,
        guard_gen: u32 = 0,
        guard_ptr: u64 = 0,
        guard_bytes: u64 = 0,
        sched_done: u64 = 0,
        last_use_seq: u64 = 0,
        emit_unmap: bool = false,

        /// Runs strictly AFTER `metal.commitResident()`: verifies no residency-set unmap race
        /// under `SUSHI_MEM_GUARD=2`, emits `mem.life` `op="unmap"` in physical post-commit order,
        /// and invokes the host unmap callback.
        pub fn invoke(self: PendingUnmap, pc: usize) void {
            if (timeline.memGuardDeepEnabled()) {
                @branchHint(.unlikely);
                _ = checkResidencyBeforeUnmap(
                    self.buf_raw,
                    self.guard_id,
                    self.guard_gen,
                    self.guard_ptr,
                    self.guard_bytes,
                    "mapped_slab",
                    pc,
                );
            }
            if (self.emit_unmap and (timeline.memTraceEnabled() or timeline.memGuardDeepEnabled())) {
                @branchHint(.unlikely);
                timeline.recordMemLifeDeep(.{
                    .op = "unmap",
                    .id = self.guard_id,
                    .gen = self.guard_gen,
                    .ptr = self.guard_ptr,
                    .bytes = self.guard_bytes,
                    .tag = "mapped_slab",
                    .pc = pc,
                    .sched_done_seq = self.sched_done,
                    .last_use_seq = self.last_use_seq,
                });
            }
            self.release(self.payload);
        }
    };

    /// Verifies under `SUSHI_MEM_GUARD=2` that `buf_raw` is neither still registered in a Metal
    /// residency set nor awaiting `commitResident()` when host pages are about to be unmapped.
    /// Returns `true` when safe, `false` when a `residency_unmap_race` was detected and recorded.
    pub fn checkResidencyBeforeUnmap(
        buf_raw: metal.id,
        id_val: u64,
        gen: u32,
        ptr: u64,
        bytes: u64,
        tag: []const u8,
        pc: usize,
    ) bool {
        if (!timeline.memGuardDeepEnabled()) return true;
        if (buf_raw != null and metal.isBufferResidentOrUncommitted(buf_raw)) {
            timeline.recordGuardFaultDetail(.{
                .reason = "residency_unmap_race",
                .tag = tag,
                .id = id_val,
                .gen = gen,
                .ptr = ptr,
                .bytes = bytes,
                .pc = pc,
            });
            return false;
        }
        return true;
    }

    pub const DetachedAlias = struct {
        unmap: ?PendingUnmap = null,
        released_buffer: bool = false,
    };

    pub fn createMappedSlab(
        counters: *MappedCounters,
        stats: *Stats,
        ptr: [*]u8,
        len: usize,
        payload: ?*anyopaque,
        release_fn: MappedRelease,
    ) Error!*MappedSlab {
        if (len == 0) return error.TensorShape;
        const buffer = try (try metal.device()).wrap(ptr, len);
        const slab = gpa.create(MappedSlab) catch {
            buffer.release();
            metal.commitResident();
            return error.OutOfMemory;
        };
        slab.* = .{
            .buffer = buffer,
            .ptr = ptr,
            .len = len,
            .payload = payload,
            .release_fn = release_fn,
        };
        stats.mapped_bytes += len;
        counters.mapped_total.store(stats.mapped_bytes, .monotonic);
        registerGuardSlab(slab, @returnAddress());
        return slab;
    }

    /// Decrements `slab`'s refcount; when the last reference dies, releases its `metal.Buffer`, subtracts
    /// `mapped_bytes`, destroys `slab`, and returns the deferred unmap callback to invoke AFTER `metal.commitResident()`.
    fn detachMappedSlab(slab: *MappedSlab, counters: *MappedCounters, stats_opt: ?*Stats, sched_done: ?PassSeq, pc: usize) ?PendingUnmap {
        if (timeline.memGuardEnabled()) {
            @branchHint(.unlikely);
            switch (guardDetachMappedSlab(slab, sched_done, pc)) {
                .abort, .keep => return null,
                .freed => {},
            }
        } else {
            if (slab.refs.fetchSub(1, .acq_rel) != 1) return null;
        }
        const buf_raw = slab.buffer.raw;
        const slab_id = @intFromPtr(slab);
        const slab_gen = slab.gen;
        const slab_ptr = @intFromPtr(slab.ptr);
        const slab_len = slab.len;
        const slab_seq = slab.last_seq;
        slab.buffer.release();
        if (stats_opt) |stats| {
            stats.mapped_bytes -= slab.len;
            counters.mapped_total.store(stats.mapped_bytes, .monotonic);
        }
        const pending: PendingUnmap = .{
            .release = slab.release_fn,
            .payload = slab.payload,
            .buf_raw = buf_raw,
            .guard_id = slab_id,
            .guard_gen = slab_gen,
            .guard_ptr = slab_ptr,
            .guard_bytes = slab_len,
            .sched_done = if (sched_done) |d| d.raw() else 0,
            .last_use_seq = slab_seq.raw(),
            .emit_unmap = true,
        };
        gpa.destroy(slab);
        return pending;
    }

    /// Drops one reference on `slab`; when the last reference dies (after every GPU pass binding any tensor
    /// in `slab` has completed), releases its single `metal.Buffer`, commits residency removal so
    /// `IOGPUMetalResidencySet` drops its strong ref before host pages unmap, and invokes `release_fn`.
    pub fn releaseMappedSlab(slab: *MappedSlab, counters: *MappedCounters, stats_opt: ?*Stats) void {
        releaseMappedSlabWithSeq(slab, counters, stats_opt, null);
    }

    pub fn releaseMappedSlabWithSeq(slab: *MappedSlab, counters: *MappedCounters, stats_opt: ?*Stats, sched_done: ?PassSeq) void {
        const pending = detachMappedSlab(slab, counters, stats_opt, sched_done, @returnAddress()) orelse return;
        metal.commitResident();
        pending.invoke(@returnAddress());
    }

    /// A tensor over `[offset .. offset + nbytes]` inside an existing `MappedSlab`: shares `slab`'s single
    /// `metal.Buffer` via `Store.at = offset` (`Tensor.offset == 0`) and retains one slab ref until freed.
    pub fn wrapMappedSlice(
        boxes: *BoxPool,
        slab: *MappedSlab,
        offset: usize,
        dtype: Dtype,
        shape: []const c_int,
    ) Error!*Tensor {
        _ = checkGuardSlabLive(slab, @returnAddress());
        const t = try boxes.box();
        errdefer boxes.unbox(t);
        try t.setShape(shape);
        t.dtype = dtype;
        t.offset = 0;
        const nbytes = std.math.mul(usize, t.size(), itemSize(dtype)) catch return error.TensorShape;
        const len = @max(nbytes, 1);
        const end = std.math.add(usize, offset, len) catch return error.TensorShape;
        if (end > slab.len) return error.TensorShape;
        const store = gpa.create(Store) catch return error.OutOfMemory;
        _ = slab.refs.fetchAdd(1, .monotonic);
        store.* = .{
            .buffer = slab.buffer,
            .at = offset,
            .ptr = slab.ptr + offset,
            .len = len,
            .origin = .{ .mapped = .{ .payload = slab.payload, .release = slab.release_fn, .backing = .{ .slab = slab } } },
        };
        t.store = store;
        return t;
    }

    pub fn moveToMappedInner(
        t: *Tensor,
        counters: *MappedCounters,
        stats: *Stats,
        refusal: Refusal,
        ptr: [*]u8,
        len: usize,
        payload: ?*anyopaque,
        release_fn: MappedRelease,
        already_synced: bool,
        hooks: anytype,
    ) Error!void {
        if (!t.live) return refusal.refusing("a move into a mapping of a released tensor", error.TensorUnsupported);
        const store = t.store;
        if (store.origin != .pool) return refusal.refusing("a move into a mapping of a tensor not in the pool", error.TensorUnsupported);
        if (t.pending != null)
            return refusal.refusing("a move into a mapping of a tensor with a write pending", error.TensorUnsupported);
        if (len < store.len) return refusal.refusing("a move into a mapping smaller than the tensor's store", error.TensorUnsupported);
        if (!already_synced or store.seq.gt(hooks.done())) try hooks.sync();
        @memcpy(ptr[0..store.len], store.ptr[0..store.len]);
        const buffer = try (try metal.device()).wrap(ptr, len);
        const old = gpa.create(Store) catch {
            buffer.release();
            metal.commitResident();
            return error.OutOfMemory;
        };
        old.* = store.*;
        old.refs = 1;
        old.guard_freed = false;
        hooks.untrackPeak(store);
        const old_pool_bytes = pool_class.classBytes(old.origin.pool);
        const trace_on = timeline.memTraceEnabled();
        var new_mapped_gen: u32 = 0;
        if (trace_on) {
            @branchHint(.unlikely);
            new_mapped_gen = nextSlabGen();
            const pc = @returnAddress();
            const done_seq = hooks.done().raw();
            timeline.recordMemLife(.{
                .op = "free",
                .id = @intFromPtr(store),
                .gen = store.gen,
                .ptr = @intFromPtr(store.ptr),
                .bytes = old_pool_bytes,
                .tag = "pool",
                .pc = pc,
                .sched_done_seq = done_seq,
                .last_use_seq = store.seq.raw(),
            });
            // Preserve `old.gen = store.gen` so `hooks.dropStore(old)` verifies `old`'s
            // trailing redzone against the exact generation that stamped it.
            if (old.gen == 0) old.gen = nextSlabGen();
            timeline.recordMemLife(.{
                .op = "alloc",
                .id = @intFromPtr(old),
                .gen = old.gen,
                .ptr = @intFromPtr(old.ptr),
                .bytes = old_pool_bytes,
                .tag = "pool",
                .pc = pc,
                .sched_done_seq = done_seq,
                .last_use_seq = 0,
            });
            timeline.recordMemLife(.{
                .op = "alloc",
                .id = @intFromPtr(store),
                .gen = new_mapped_gen,
                .ptr = @intFromPtr(ptr),
                .bytes = len,
                .tag = "mapped_slab",
                .pc = pc,
            });
        }
        store.* = .{ .buffer = buffer, .at = 0, .ptr = ptr, .len = len, .refs = store.refs, .gen = new_mapped_gen, .origin = .{ .mapped = .{ .payload = payload, .release = release_fn } } };
        stats.mapped_bytes += len;
        counters.mapped_total.store(stats.mapped_bytes, .monotonic);
        hooks.dropStore(old);
    }

    pub fn moveToMappedSlice(
        t: *Tensor,
        refusal: Refusal,
        slab: *MappedSlab,
        offset: usize,
        already_synced: bool,
        hooks: anytype,
    ) Error!void {
        if (!t.live) return refusal.refusing("a move into a mapping of a released tensor", error.TensorUnsupported);
        const store = t.store;
        if (store.origin != .pool) return refusal.refusing("a move into a mapping of a tensor not in the pool", error.TensorUnsupported);
        if (t.pending != null)
            return refusal.refusing("a move into a mapping of a tensor with a write pending", error.TensorUnsupported);
        const end = std.math.add(usize, offset, store.len) catch
            return refusal.refusing("a move into a mapping smaller than the tensor's store", error.TensorUnsupported);
        if (end > slab.len) return refusal.refusing("a move into a mapping smaller than the tensor's store", error.TensorUnsupported);
        _ = checkGuardSlabLive(slab, @returnAddress());
        if (!already_synced or store.seq.gt(hooks.done())) try hooks.sync();
        const dst = slab.ptr + offset;
        @memcpy(dst[0..store.len], store.ptr[0..store.len]);
        const old = gpa.create(Store) catch return error.OutOfMemory;
        old.* = store.*;
        old.refs = 1;
        old.guard_freed = false;
        hooks.untrackPeak(store);
        if (timeline.memTraceEnabled()) {
            @branchHint(.unlikely);
            const pc = @returnAddress();
            const done_seq = hooks.done().raw();
            const old_pool_bytes = pool_class.classBytes(old.origin.pool);
            timeline.recordMemLife(.{
                .op = "free",
                .id = @intFromPtr(store),
                .gen = store.gen,
                .ptr = @intFromPtr(store.ptr),
                .bytes = old_pool_bytes,
                .tag = "pool",
                .pc = pc,
                .sched_done_seq = done_seq,
                .last_use_seq = store.seq.raw(),
            });
            // Preserve `old.gen = store.gen` so `hooks.dropStore(old)` verifies `old`'s
            // trailing redzone against the exact generation that stamped it.
            if (old.gen == 0) old.gen = nextSlabGen();
            timeline.recordMemLife(.{
                .op = "alloc",
                .id = @intFromPtr(old),
                .gen = old.gen,
                .ptr = @intFromPtr(old.ptr),
                .bytes = old_pool_bytes,
                .tag = "pool",
                .pc = pc,
                .sched_done_seq = done_seq,
                .last_use_seq = 0,
            });
        }
        _ = slab.refs.fetchAdd(1, .monotonic);
        store.* = .{
            .buffer = slab.buffer,
            .at = offset,
            .ptr = dst,
            .len = store.len,
            .refs = store.refs,
            .origin = .{ .mapped = .{ .payload = slab.payload, .release = slab.release_fn, .backing = .{ .slab = slab } } },
        };
        hooks.dropStore(old);
    }

    /// Phase 1 of releasing a mapped store: detaches its writer entry and `metal.Buffer` (or slab ref / tail borrow),
    /// updates mapped byte counters, and destroys `store`, returning any host unmap callback so callers can batch
    /// `metal.commitResident()` strictly before unmapping `NoCopy` host pages.
    pub fn detachAlias(
        counters: *MappedCounters,
        stats: *Stats,
        store: *Store,
        hooks: anytype,
    ) DetachedAlias {
        const sched_done: ?PassSeq = if (@hasDecl(@TypeOf(hooks), "schedDone")) hooks.schedDone() else null;
        hooks.removeWriter(store);
        var out: DetachedAlias = .{};
        switch (store.origin) {
            .pool, .held, .dry, .arena => unreachable,
            .mapped => |m| switch (m.backing) {
                .slab => |slab| {
                    slab.last_seq = slab.last_seq.max(store.seq);
                    if (detachMappedSlab(slab, counters, stats, sched_done, @returnAddress())) |pending| {
                        out.unmap = pending;
                        out.released_buffer = true;
                    }
                },
                .arena_tail => |owner| {
                    hooks.releaseTailBorrow(owner);
                    out.unmap = .{ .release = m.release, .payload = m.payload };
                },
                .standalone, .aliased => {
                    if (timeline.memGuardEnabled()) {
                        @branchHint(.unlikely);
                        if (sched_done) |done| {
                            if (store.seq.gt(done)) {
                                timeline.recordGuardFault("gpu_async_uaf", "mapped_slab", @intFromPtr(store), store.gen, @intFromPtr(store.ptr), store.len, @returnAddress(), done.raw(), store.seq.raw());
                            }
                        }
                    }
                    const buf_raw = store.buffer.raw;
                    const store_id = @intFromPtr(store);
                    const store_gen = store.gen;
                    const store_ptr = @intFromPtr(store.ptr);
                    const store_len = store.len;
                    const store_seq = store.seq;
                    store.buffer.release();
                    switch (m.backing) {
                        .aliased => |aliased_bytes| {
                            stats.aliased_mapped_bytes -= aliased_bytes;
                            counters.aliased_mapped_total.store(stats.aliased_mapped_bytes, .monotonic);
                        },
                        .standalone => {
                            stats.mapped_bytes -= store.len;
                            counters.mapped_total.store(stats.mapped_bytes, .monotonic);
                        },
                        .slab, .arena_tail => unreachable,
                    }
                    out.unmap = .{
                        .release = m.release,
                        .payload = m.payload,
                        .buf_raw = buf_raw,
                        .guard_id = store_id,
                        .guard_gen = store_gen,
                        .guard_ptr = store_ptr,
                        .guard_bytes = store_len,
                        .sched_done = if (sched_done) |d| d.raw() else 0,
                        .last_use_seq = store_seq.raw(),
                        .emit_unmap = true,
                    };
                    out.released_buffer = true;
                },
            },
        }
        gpa.destroy(store);
        return out;
    }

    /// The end of a store over memory the pool does not own, once no pass binds it.
    /// Commits residency removal before invoking the host unmap callback so `IOGPUMetalResidencySet`
    /// never retains a `NoCopy` `MTLBuffer` past `munmap` / `free`.
    pub fn freeAlias(
        counters: *MappedCounters,
        stats: *Stats,
        store: *Store,
        hooks: anytype,
    ) void {
        const detached = detachAlias(counters, stats, store, hooks);
        if (detached.released_buffer) metal.commitResident();
        if (detached.unmap) |u| u.invoke(@returnAddress());
    }

    /// A pass on our queue when it keeps mappings resident (`metal.Device.touch`); nothing otherwise.
    pub fn touch(stats: *const Stats, has_tail_borrows: bool) void {
        // With nothing wrapped there is no residency to keep, only a release since the last pass to tell the driver of.
        if (stats.mapped_bytes == 0 and stats.aliased_mapped_bytes == 0 and !has_tail_borrows) return metal.commitResident();
        (metal.device() catch return).touch();
    }

    /// Like `touch`, waiting for Metal to finish wiring the committed residency sets before returning.
    pub fn touchSync(stats: *const Stats, has_tail_borrows: bool) void {
        if (stats.mapped_bytes == 0 and stats.aliased_mapped_bytes == 0 and !has_tail_borrows) return metal.commitResident();
        (metal.device() catch return).touchSync();
    }
};

/// Whether no one else reads `store`'s bytes, so that a write into them changes nothing another holder sees.
pub fn sole(store: *const Store) Error!bool {
    return soleWith(store, 0);
}

/// Like `sole`, allowing `extra_refs` caller-owned alias handles (e.g. a live view slicing its own backing buffer).
pub fn soleWith(store: *const Store, extra_refs: u32) Error!bool {
    if (store.refs != 1 + extra_refs) return false;
    switch (store.origin) {
        .pool, .dry, .arena => return true,
        // A wrapped mapping is its maker's (a weight), never written in place, but a state owner's own.
        .mapped => |mp| return mp.owned,
        .held => return false,
    }
}
