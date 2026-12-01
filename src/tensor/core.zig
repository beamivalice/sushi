//! Tensors of our own on our own Metal queue: the handles `mlx.zig` routes here in place of MLX arrays.
//!
//! Eager: an op encodes its dispatch into the open pass at once and returns a tensor over the output buffer. A view
//! (reshape, slice, transpose) is arithmetic on the host and encodes nothing. `submit` hands the pass to the GPU,
//! `sync` waits for everything submitted; a host read of a tensor's bytes syncs first.
//!
//! One thread drives the engine, the inference thread, as it does MLX.

const std = @import("std");
const builtin = @import("builtin");
const metal = @import("../metal.zig");
const metal_mlx = @import("../metal_mlx.zig");
const io_util = @import("../io_util.zig");
const mlx = @import("../mlx.zig");
const fill_marks = @import("../fill_marks.zig");
const plan = @import("plan/plan_api.zig");
const matmul = @import("matmul.zig");

pub const max_dims = 8;
pub const Dtype = mlx.mlx_dtype;

pub const Error = metal.Error || error{ OutOfMemory, MlxError, NotEvaluated, NotRowContiguous, TensorShape, TensorDtype, TensorUnsupported, TensorNull, MlxAtRest, PoolOverBudget, ReadsFillingSlab, EnvUnparsed, DryReadback, DryHostWrite, DryStore, PlanNeedsLease, PlanEscape, PoolClosed, WideFull };

/// The restriction behind the last `TensorUnsupported` or `TensorDtype` an op returned through `refusing`; the route
/// that reports the refusal names it once and clears it.
pub var refused_why: ?[]const u8 = null;

/// `e` for a call the port refuses, with the restriction it enforces: a string that outlives the call.
pub fn refusing(why: []const u8, e: Error) Error {
    refused_why = why;
    return e;
}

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

/// Resolves an axis index in `[-ndim, ndim)` to `[0, ndim)`, refusing out-of-range axes with `TensorShape`.
pub fn resolveAxis(axis_in: c_int, ndim: u8) Error!usize {
    const n: c_int = @intCast(ndim);
    const ax = if (axis_in < 0) axis_in + n else axis_in;
    if (ax < 0 or ax >= n) return error.TensorShape;
    return @intCast(ax);
}

/// Resolves an insertion axis index in `[-(ndim + 1), ndim]` to `[0, ndim]`, refusing out-of-range axes with `TensorShape`.
pub fn resolveInsertAxis(axis_in: c_int, ndim: u8) Error!usize {
    const n: c_int = @intCast(ndim);
    const ax = if (axis_in < 0) axis_in + n + 1 else axis_in;
    if (ax < 0 or ax > n) return error.TensorShape;
    return @intCast(ax);
}

pub fn itemSize(d: Dtype) usize {
    return switch (d) {
        .bool_, .uint8, .int8 => 1,
        .uint16, .int16, .float16, .bfloat16 => 2,
        .uint32, .int32, .float32 => 4,
        .uint64, .int64, .float64, .complex64 => 8,
    };
}

/// The bytes a tensor's data lives in. A view shares its base's store.
pub const Store = struct {
    buffer: metal.Buffer,
    /// Where the data starts in `buffer`, and the host address of that byte.
    at: usize,
    ptr: [*]u8,
    len: usize,
    refs: u32 = 1,
    /// Active MLX arrays holding this store via `lend`, decremented on `twinGone`.
    lent: std.atomic.Value(u32) = .init(0),
    /// The last pass that binds it. The host touches the bytes only once that pass has run.
    seq: u64 = 0,
    origin: Origin,
    /// The recording that asked for it (`Recording.gen`, 0 for none) and its ask there.
    plan_gen: u32 = 0,
    plan_ref: plan.Ref = 0,
    /// The recording one of whose dispatches wrote it: a host read of it then reads that execution's GPU work (D10).
    wrote_gen: u32 = 0,
    /// A dry recording's dispatch wrote it, dropped: its bytes are not the ones its tensors say, so no real dispatch or
    /// host read takes it again until it is freed (the counter page, which every launch leaves zero, aside).
    dry_written: bool = false,
    /// An arena store: the pass and the highest level of its last dispatches (`markOf`), which the next tenant of its
    /// bytes goes above; its index in `Arena.live`; and whether its execution ended with it alive (`escaped`): its
    /// bytes are another execution's from then, and a bind or a host read of it is refused.
    level_seq: u64 = 0,
    level_hi: u32 = 0,
    lev_seq: u64 = 0,
    lev_read: u32 = 0,
    lev_write: u32 = 0,
    lev_whole: u32 = 0,
    live_at: u32 = 0,
    escaped: bool = false,
    /// Every byte is zero: the buffer is new from the device and nothing has written it (`takeZero`).
    known_zero: bool = false,
    /// Highest RDMA sequence reading from or writing into this store.
    rdma_write_seq: u64 = 0,
    rdma_read_seq: u64 = 0,

    const Origin = union(enum) {
        /// An ask of a dry recording: no buffer. A host ask keeps a host scratch of its bytes, which its filler writes
        /// (D8); it lives only while recording and is no arena or pool memory.
        dry: ?[]u8,
        /// A buffer of the pool, by size class.
        pool: u16,
        /// The memory of an MLX array, which this handle keeps alive.
        mlx: mlx.mlx_array,
        /// Memory its maker mapped and the engine wrapped (`wrapMapped`): `release(payload)` gives it back. `owned`: a
        /// state owner's buffer (`wrapOwned`), written in place while it is sole; else its maker's (a weight), never.
        /// When `slab` is non-null, `buffer` is owned by `slab` and released when the slab's last store dies.
        /// When `aliased_metal` is non-null (`wrapMappedAliased`), the pages are already owned and counted under
        /// another Metal buffer (e.g., the static arena's mapped tail); `aliased_metal` holds `buffer.allocatedSize()`
        /// so `aliasedMappedTotal()` tracks Metal's duplicate allocation without adding it to `mapped_bytes`.
        mapped: struct { payload: ?*anyopaque, release: MappedRelease, owned: bool = false, slab: ?*MappedSlab = null, aliased_metal: ?u64 = null },
        /// A buffer the engine holds for the process (`counterPage`): never released, never written in place.
        held,
        /// A place in an arena's D97 region (`beginNarrow` / `beginNarrowOn` / `beginWide`): scratch from the scratch
        /// region (`len` bytes starting at `at`, given back to first-fit gaps on drop) or host-filled from the host
        /// ring's replica, owned by `owner` (either the shared wide arena or a per-model `NarrowArena`).
        arena: struct { owner: *Arena, at: u64, len: u64, host: bool },
    };
};

/// What the engine refused last for a fill in flight: the bytes a dispatch of the pass binds, the range the fill is
/// writing, and how many dispatches the dropped pass held. For the refusal's message.
pub var refused_fill: struct { read: usize = 0, read_len: usize = 0, fill: usize = 0, fill_len: usize = 0, dispatches: u64 = 0 } = .{};

/// What the pool refused last for its budget: the buffer wanted, what Metal held for the pool, what the tensors in use
/// asked for, and the limit on the first of those. For the refusal's message.
pub var refused_budget: struct { wanted: u64 = 0, held: u64 = 0, asked: u64 = 0, limit: u64 = 0 } = .{};
/// Buffers the pool refused since the process began: a caller that handles a failure reads whether memory was its cause.
pub var pool_refusals: u64 = 0;

const Range = struct { ptr: usize, len: usize };

/// Gives back a mapping the engine wrapped. Called once, on the inference thread.
pub const MappedRelease = *const fn (?*anyopaque) callconv(.c) void;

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
};

pub const Tensor = struct {
    store: *Store,
    /// Bytes from the store's start to element 0.
    offset: usize,
    dtype: Dtype,
    ndim: u8,
    shape: [max_dims]c_int,
    /// In elements, as MLX reports strides.
    strides: [max_dims]usize,
    /// An MLX array over the same bytes, made when an MLX op first takes this tensor (`lend`).
    twin: mlx.mlx_array = .{},
    /// A slice update not yet written: `ops.settle` writes it before the bytes are first used.
    pending: ?*Pending = null,
    /// False once released: the box waits for its next tensor, and a second release of the same handle is refused.
    live: bool = true,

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

    pub fn rowContiguous(t: *const Tensor) bool {
        var want: usize = 1;
        var axis: usize = t.ndim;
        while (axis > 0) {
            axis -= 1;
            if (t.shape[axis] != 1 and t.strides[axis] != want) return false;
            want *= @intCast(t.shape[axis]);
        }
        return true;
    }
};

/// `update` to be written over `start..stop` of the tensor that holds this.
pub const Pending = struct {
    update: *Tensor,
    start: [max_dims]c_int,
    stop: [max_dims]c_int,
};

const pool_class = @import("pool_class.zig");
const page_bytes = pool_class.page_bytes;
const classes = pool_class.classes;

const Stores = std.AutoHashMapUnmanaged(*Store, void);

/// A submitted pass: its command buffer, the fence it reaches when it has run, and its number.
const Flying = struct { cmd: metal.Committed, fence: metal.Fence, seq: u64, phase: u8 = 0, kernels: Kernels = .{} };

/// What the host is building, set by the model: a pause is charged to the phase of the pass that ends it.
pub var phase: u8 = 0;
pub const phases = 6;
const Finished = struct { cmd: metal.Committed, phase: u8, kernels: Kernels };

/// The kernels a pass dispatched, by name, and the bytes they bind to read and to write (each store once a dispatch);
/// filled only while the kernel profile is on.
const Kernels = struct {
    n: u32 = 0,
    named: u8 = 0,
    names: [8][]const u8 = undefined,
    read: u64 = 0,
    write: u64 = 0,
    /// The return addresses above the op's first dispatch: the code that made it.
    site: [site_frames]usize = undefined,
    site_n: u8 = 0,

    fn add(k: *Kernels, name: []const u8) void {
        if (k.named < k.names.len) {
            k.names[k.named] = name;
            k.named += 1;
        }
        k.n += 1;
    }
};

const State = struct {
    dev: *const metal.Device,
    pass: ?metal.Pass = null,
    /// Submitted and not yet waited on, oldest first.
    flying: std.ArrayList(Flying) = .empty,
    /// The pass being encoded; a submit moves it on.
    seq: u64 = 1,
    /// Every pass up to this one has run.
    done: u64 = 0,
    free: [classes]std.ArrayList(*Store) = @splat(.empty),
    boxes: std.ArrayList(*Tensor) = .empty,
    /// MLX-backed stores dropped while a pass that binds them had not run: released at the next sync.
    retired: std.ArrayList(*Store) = .empty,
    /// The stores the dispatch being encoded reads and writes, which give its level (`dispatchLevel`).
    next_in: Stores = .empty,
    next_out: Stores = .empty,
    /// Every store the open pass reads or writes, and those it writes. No buffer of ours is hazard-tracked, so a
    /// pass waits for the fence of each earlier pass, not yet run, that wrote a store it binds (MLX's rule).
    pass_binds: Stores = .empty,
    pass_writes: Stores = .empty,
    /// The byte ranges the open pass binds of mappings the engine wraps: a slab's views share its one store, and a
    /// host fill of one part of it must not refuse a pass that reads another (`refuseFillingReads`).
    pass_mapped: std.ArrayList(Range) = .empty,
    writers: std.AutoHashMapUnmanaged(*Store, Flying) = .empty,
    /// The most `pool_bytes` may be (`budget`); null before the first budget.
    pool_limit: ?u64 = null,
    /// Whether an ask outside a wide phase may reach the pool (`closePool`), and how many wide phases are open.
    pool_gate: PoolGate = .open,
    wide: u32 = 0,
    /// Dispatches in the open pass, and how many an early hand-over waits for (`pass`).
    pass_dispatches: u32 = 0,
    kick_after: u32 = kick_first,
    /// Pool bytes freed while the open pass still binds them (`pass_freed_cap`).
    pass_freed: u64 = 0,
    /// A pass was handed over early since the host last waited: the ones after it follow without the GPU being idle.
    burst: bool = false,
    /// When the GPU ended the last command buffer whose times were read; 0 after one that had none.
    gpu_last_end: f64 = 0,
    /// `Stats.gpu_busy_ns` and `gpu_gap_ns` at the last `takeGpuTime`.
    gpu_taken: [2]u64 = .{ 0, 0 },
    /// Command buffers that have run and whose GPU times are still to read, oldest first: Metal sets them a moment
    /// after the event a wait returns on.
    untimed: std.ArrayList(Finished) = .empty,
    pass_kernels: Kernels = .{},
    stats: Stats = .{},
    /// The open pass's dispatches, held until its hand-over encodes them by level (`metal.Recorder`). A dispatch's level
    /// is one past the levels in this pass of the writes it reads and, for a write, of the reads and writes before it
    /// (a disjoint write, of the reads and the whole writes): independent work runs beside, whatever order it was made in.
    rec: metal.Recorder = .{},
    /// The highest level of a dispatch in the open pass: with its number, the engine's mark (`markNow`).
    pass_level_hi: u32 = 0,
    /// The counter page (`counterPage`), made at its first ask.
    counters: ?*Tensor = null,
    /// Zero-host-drain RDMA overlap watermarks.
    gpu_waited_rdma: u64 = 0,
    rdma_seq_submitted: u64 = 0,
    pass_wait_rdma: u64 = 0,
    pass_rdma_ops: u32 = 0,
    rdma_pending_src_seq: u64 = 0,
    rdma_pending_src_rdma_seq: u64 = 0,
};

pub var rdma_cb_stride: u32 = 1;
pub var use_input_coherent: bool = false;

pub const RdmaSync = struct {
    gpu_done_buf: metal.Buffer,
    rdma_done_buf: metal.Buffer,
    gpu_done_ptr: *std.atomic.Value(u32),
    rdma_done_ptr: *std.atomic.Value(u32),
    fence_wait: metal.Pipeline,
    input_coherent: metal.Pipeline,
    fence_update: metal.Pipeline,
    wait_fn: *const fn (ctx: *anyopaque, seq: u64) Error!void,
    ctx: *anyopaque,
};

var rdma_sync: ?RdmaSync = null;

pub fn setRdmaSync(cfg: ?RdmaSync) void {
    rdma_sync = cfg;
    if (state) |*s| {
        s.gpu_waited_rdma = 0;
        s.rdma_seq_submitted = 0;
        s.pass_wait_rdma = 0;
        s.rdma_pending_src_seq = 0;
        s.rdma_pending_src_rdma_seq = 0;
    }
    if (arena) |*ar| {
        ar.ring_rdma_seq = @splat(0);
        ar.scratch_rdma_seq = 0;
    }
}

fn rdmaDoneCached() u64 {
    return if (rdma_sync) |rs| @as(u64, rs.rdma_done_ptr.load(.acquire)) else std.math.maxInt(u64);
}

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
    /// Bytes `ops.zeros` wrote: a buffer new from the device is zeros already and takes none.
    zero_fill_bytes: u64 = 0,
    /// Passes handed over early: a burst's first because the GPU had none of ours to run, the rest behind it.
    kicks: u64 = 0,
    /// Passes handed over because they had freed `pass_freed_cap` bytes they still bind, or, in an execution on the
    /// arena, because they held `execution_pass_bounds.dispatches`.
    freed_kicks: u64 = 0,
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
    /// MLX arrays read by an op of ours.
    imports: u64 = 0,
    /// Tensors handed to MLX as arrays over their own bytes.
    lends: u64 = 0,
    /// The lends of a tensor over a wrapped mapping: MLX makes a second buffer over pages a buffer of ours wires.
    mapped_lends: u64 = 0,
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

const gpa = if (builtin.is_test) test_host_alloc.allocator() else std.heap.c_allocator;

const test_host_alloc = struct {
    /// TEST-ONLY: fail host allocations on the calling thread to exercise OOM fallback paths without racing MLX's completion thread.
    threadlocal var fail_alloc: bool = false;

    fn allocator() std.mem.Allocator {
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
var state: ?State = null;

fn st() Error!*State {
    if (state == null) {
        double_env = doubleSwitch(std.c.getenv("SUSHI_ENGINE_KERNEL_DOUBLE")) catch |e| {
            std.log.err("SUSHI_ENGINE_KERNEL_DOUBLE takes text from a kernel's pipeline name (letters, digits, _; not a number), or 0 or off", .{});
            return e;
        };
        state = .{ .dev = try metal.device() };
    }
    return &state.?;
}

pub fn stats() Stats {
    return if (state) |s| s.stats else .{};
}

/// GPU busy and idle-between-passes time, in ns, since the last take: what the forwards between two calls took.
fn takeGpuTime(s: *State) [2]u64 {
    const now = [2]u64{ s.stats.gpu_busy_ns, s.stats.gpu_gap_ns };
    defer s.gpu_taken = now;
    return .{ now[0] - s.gpu_taken[0], now[1] - s.gpu_taken[1] };
}

pub fn gpuTimeTaken() [2]u64 {
    return if (state) |*s| takeGpuTime(s) else .{ 0, 0 };
}

/// `Stats.pool_bytes` and `pool_free` for a thread that is not the inference thread (`stats` is a plain read of
/// state it writes): stored where they change, a relaxed store each, so a launch takes no lock for them.
var pool_total = std.atomic.Value(u64).init(0);
var pool_unused = std.atomic.Value(u64).init(0);

pub fn poolTotal() u64 {
    return pool_total.load(.monotonic);
}

pub fn poolFree() u64 {
    return pool_unused.load(.monotonic);
}

var mapped_total: std.atomic.Value(u64) = .init(0);
var aliased_mapped_total: std.atomic.Value(u64) = .init(0);

/// `Stats.mapped_bytes`, readable off the inference thread.
pub fn mappedTotal() u64 {
    return mapped_total.load(.monotonic);
}

/// `Stats.aliased_mapped_bytes`, readable off the inference thread.
pub fn aliasedMappedTotal() u64 {
    return aliased_mapped_total.load(.monotonic);
}

/// A pass on our queue when it keeps mappings resident (`metal.Device.touch`); nothing otherwise.
pub fn touch() void {
    const s = &(state orelse return);
    // With nothing wrapped there is no residency to keep, only a release since the last pass to tell the driver of.
    if (s.stats.mapped_bytes == 0 and s.stats.aliased_mapped_bytes == 0) return metal.commitResident();
    (metal.device() catch return).touch();
}

/// Like `touch`, waiting for Metal to finish wiring the committed residency sets before returning.
pub fn touchSync() void {
    const s = &(state orelse return);
    if (s.stats.mapped_bytes == 0 and s.stats.aliased_mapped_bytes == 0) return metal.commitResident();
    (metal.device() catch return).touchSync();
}

/// Which high-water of the pool's bytes in use: the one the process's peak reading resets, or a forward phase's.
pub const Peak = enum { process, phase };
var pool_peaks: [2]std.atomic.Value(u64) = .{ .init(0), .init(0) };
var held_peaks: [2]std.atomic.Value(u64) = .{ .init(0), .init(0) };

pub fn poolPeak(which: Peak) u64 {
    return pool_peaks[@backingInt(which)].load(.monotonic);
}

/// The high-water of what the pool holds, its free buffers included: what Metal counts against the device.
pub fn poolHeldPeak(which: Peak) u64 {
    return held_peaks[@backingInt(which)].load(.monotonic);
}

/// Both high-waters start again from now: in use, and held.
pub fn resetPoolPeak(which: Peak) void {
    pool_peaks[@backingInt(which)].store(poolTotal() - poolFree(), .monotonic);
    if (which == .process) {
        peak_set.clearRetainingCapacity();
        peak_set_in_use = poolTotal() - poolFree();
    }
    held_peaks[@backingInt(which)].store(poolTotal(), .monotonic);
}

fn publishPool(s: *const State) void {
    pool_total.store(s.stats.pool_bytes, .monotonic);
    pool_unused.store(s.stats.pool_free, .monotonic);
    const in_use = s.stats.pool_bytes - s.stats.pool_free;
    for (&pool_peaks) |*peak| if (in_use > peak.load(.monotonic)) peak.store(in_use, .monotonic);
    for (&held_peaks) |*peak| if (s.stats.pool_bytes > peak.load(.monotonic)) peak.store(s.stats.pool_bytes, .monotonic);
}

// ── Kernel profile ──

/// Tests set this; otherwise `SUSHI_ENGINE_KERNEL_PROF` decides, read once.
pub var kernel_prof_hook: ?bool = null;
var kernel_prof_env: ?bool = null;

/// With the profile on, every op's pass is handed over on its own when the next op's begins, without a wait, so
/// the GPU stays fed and the time from the end of the buffer before to the end of the op's is the op's. Timing
/// changes; values do not.
pub fn kernelProfOn() bool {
    return kernel_prof_hook orelse io_util.diagEnvOnCached(&kernel_prof_env, "SUSHI_ENGINE_KERNEL_PROF");
}

pub const KernelStat = struct {
    name: []const u8,
    dispatches: u64,
    total_ns: u64,
    max_ns: u64,
    read_bytes: u64 = 0,
    write_bytes: u64 = 0,
    site: [site_frames]usize = undefined,
    site_n: u8 = 0,
};

const site_frames = 40;

/// A profile row is the names of an op's kernels and the code that made it: one kernel at two sites is two rows, and
/// one site's ops of every size are one.
const key_sep = 0;

/// Pipeline handle to the name it was made by.
var pipeline_names: std.AutoHashMapUnmanaged(usize, []const u8) = .empty;
var profile: std.StringHashMapUnmanaged(KernelStat) = .empty;
var profile_view: std.ArrayList(KernelStat) = .empty;

fn pipelineName(raw: metal.id) []const u8 {
    return pipeline_names.get(@intFromPtr(raw)) orelse "(unnamed)";
}

/// One entry per distinct name and site; a pass of several dispatches is one entry named by all of them, joined by " + ".
fn noteKernels(k: Kernels, ns: u64) void {
    var buf: [1024 + 1 + 8]u8 = undefined;
    var len: usize = 0;
    for (k.names[0..k.named], 0..) |name, i| {
        const sep = if (i > 0) " + " else "";
        if (len + sep.len + name.len > 1024) break;
        @memcpy(buf[len..][0..sep.len], sep);
        len += sep.len;
        @memcpy(buf[len..][0..name.len], name);
        len += name.len;
    }
    const name_len = len;
    buf[len] = key_sep;
    len += 1;
    const site_hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(k.site[0..k.site_n]));
    @memcpy(buf[len..][0..8], std.mem.asBytes(&site_hash));
    len += 8;
    const key = buf[0..len];
    if (profile.getPtr(key)) |e| {
        e.dispatches += k.n;
        e.total_ns += ns;
        e.max_ns = @max(e.max_ns, ns);
        e.read_bytes += k.read;
        e.write_bytes += k.write;
        return;
    }
    const owned = gpa.dupe(u8, key) catch return;
    profile.put(gpa, owned, .{ .name = owned[0..name_len], .dispatches = k.n, .total_ns = ns, .max_ns = ns, .read_bytes = k.read, .write_bytes = k.write, .site = k.site, .site_n = k.site_n }) catch gpa.free(owned);
}

/// Reads the times of every finished command buffer, waiting a moment for the ones Metal has not timed yet.
fn flushSpans(s: *State) void {
    const nap: std.c.timespec = .{ .sec = 0, .nsec = 50 * std.time.ns_per_us };
    var tries: u32 = 0;
    while (true) {
        readGpuSpans(s, 0);
        if (s.untimed.items.len == 0 or tries >= 2000) return;
        tries += 1;
        _ = std.c.nanosleep(&nap, null);
    }
}

/// The kernels dispatched since the last reset, longest total GPU time first. Valid until the next call; the
/// caller has synced.
pub fn kernelProfile() []const KernelStat {
    if (state) |*s| flushSpans(s);
    profile_view.clearRetainingCapacity();
    var it = profile.valueIterator();
    while (it.next()) |e| profile_view.append(gpa, e.*) catch break;
    std.mem.sort(KernelStat, profile_view.items, {}, struct {
        fn longer(_: void, a: KernelStat, b: KernelStat) bool {
            return a.total_ns > b.total_ns;
        }
    }.longer);
    return profile_view.items;
}

pub fn resetKernelProfile() void {
    if (state) |*s| flushSpans(s);
    var it = profile.keyIterator();
    while (it.next()) |k| gpa.free(k.*);
    profile.clearRetainingCapacity();
}

/// Kernels a profile lists by name before it sums the rest as one line: every kernel where the switch reads `all`.
fn profileTop(raw: ?[*:0]const u8) usize {
    const v = raw orelse return 40;
    return if (std.mem.eql(u8, std.mem.span(v), "all")) std.math.maxInt(usize) else 40;
}

test "a kernel profile names its top 40 kernels, and every kernel where the switch reads all" {
    try std.testing.expectEqual(@as(usize, 40), profileTop(null));
    try std.testing.expectEqual(@as(usize, 40), profileTop("1"));
    try std.testing.expectEqual(@as(usize, std.math.maxInt(usize)), profileTop("all"));
}

/// The executable's own address of a return address (the load's slide taken off), which `atos -i -o <binary>` reads
/// back to its function, inlined callers and lines.
fn fileAddress(addr: usize) usize {
    return if (comptime builtin.os.tag.isDarwin()) addr -% std.c._dyld_get_image_vmaddr_slide(0) else addr;
}

/// Debug lines for the profile, `per` forwards to the totals; nothing while the switch is off.
pub fn logKernelProfile(per: f64) void {
    if (!kernelProfOn()) return;
    const top = profileTop(std.c.getenv("SUSHI_ENGINE_KERNEL_PROF"));
    var other: KernelStat = .{ .name = "", .dispatches = 0, .total_ns = 0, .max_ns = 0 };
    var more: usize = 0;
    for (kernelProfile(), 0..) |k, i| {
        if (i >= top) {
            other.dispatches += k.dispatches;
            other.total_ns += k.total_ns;
            other.read_bytes += k.read_bytes;
            other.write_bytes += k.write_bytes;
            more += 1;
            continue;
        }
        logKernelLine(k.name, k, per);
    }
    if (more > 0) {
        var buf: [48]u8 = undefined;
        logKernelLine(std.fmt.bufPrint(&buf, "(other, {d} kernels)", .{more}) catch "(other)", other, per);
    }
}

fn logKernelLine(name: []const u8, k: KernelStat, per: f64) void {
    const log = @import("../log.zig");
    const n: f64 = @floatFromInt(k.dispatches);
    const ns: f64 = @floatFromInt(k.total_ns);
    const r: f64 = @floatFromInt(k.read_bytes);
    const w: f64 = @floatFromInt(k.write_bytes);
    var site: [site_frames * 19]u8 = undefined;
    var sw = std.Io.Writer.fixed(&site);
    for (k.site[0..k.site_n]) |addr| sw.print(" 0x{x}", .{fileAddress(addr)}) catch break;
    log.debug("[engine-prof] {s}: {d:.1} dispatches, {d:.3} ms total, {d:.2} us each, reads {d:.0} B, writes {d:.0} B a forward; at{s}\n", .{ name, n / per, ns / 1e6 / per, ns / 1e3 / @max(n, 1), r / per, w / per, sw.buffered() });
}

// ── Handles ──

var stream_tag: u8 align(16) = 0;

/// The stream that names the engine: an op given it, or given a tensor of ours, runs here.
pub fn stream() mlx.mlx_stream {
    return .{ .ctx = @ptrFromInt(@intFromPtr(&stream_tag) | 1) };
}

pub fn isStream(s: mlx.mlx_stream) bool {
    return @intFromPtr(s.ctx) == @intFromPtr(&stream_tag) | 1;
}

/// MLX's handles are heap pointers, even; ours carry the low bit.
pub fn isOurs(a: mlx.mlx_array) bool {
    return @intFromPtr(a.ctx) & 1 != 0;
}

/// Where the memory `a`, a tensor of ours, lies in begins: its store's first byte, whatever view `a` is of it.
pub fn storePointer(a: mlx.mlx_array) [*]const u8 {
    return of(a).store.ptr;
}

/// The store under `a` as a key, one a buffer: `storePointer` is its bytes, which every dry store shares (`dry_ptr`).
pub fn storeKey(a: mlx.mlx_array) usize {
    return @intFromPtr(of(a).store);
}

/// Whether `a`, a tensor of ours, lies over a mapping the engine wrapped (`wrapMapped`).
pub fn isMapped(a: mlx.mlx_array) bool {
    return of(a).store.origin == .mapped;
}

pub fn handle(t: *Tensor) mlx.mlx_array {
    return .{ .ctx = @ptrFromInt(@intFromPtr(t) | 1) };
}

pub fn of(a: mlx.mlx_array) *Tensor {
    std.debug.assert(isOurs(a));
    return @ptrFromInt(@intFromPtr(a.ctx) & ~@as(usize, 1));
}

// ── Stores and tensors ──

const classOf = pool_class.classOf;
/// What a tensor of `len` bytes takes from the pool: its size class.
pub const poolBytes = pool_class.poolBytes;
const classBytes = pool_class.classBytes;

/// TEST-ONLY, `mlx.fault` for the engine's allocations: `arm(k)` makes the pool refuse its k-th buffer from here with
/// `PoolOverBudget`, so a test walks every error path of a forward without patching it. Compiled only under test.
pub const fault = struct {
    var remaining: u64 = 0; // 0 = disarmed
    var every: bool = false;
    var asked: u64 = 0;

    pub fn arm(k: u64) void {
        remaining = k;
        every = false;
        sites.target = null;
        sites.armed();
    }
    /// Refuses every ask until `disarm`, as a pool with nothing left does: a site that goes on without its buffer
    /// meets the refusal again at the next one.
    pub fn armEvery() void {
        remaining = 0;
        every = true;
        sites.target = null;
        sites.armed();
    }
    pub fn disarm() void {
        remaining = 0;
        every = false;
        sites.disarmed();
    }
    /// Refuses the buffer of the n-th ask at `p.site`, whatever order the asks come in.
    pub fn armAt(p: mlx.FaultSites.SitePoint) void {
        remaining = 0;
        every = false;
        sites.armAt(p);
    }
    pub fn armed() bool {
        return remaining != 0 or every or sites.target != null;
    }
    /// Buffers the pool was asked for since the process began: the difference over a request is its sweep's length.
    pub fn count() u64 {
        return asked;
    }
    /// Recording for a sweep by site (`mlx.sweepPoints`).
    pub var sites: mlx.FaultSites = .{};
    fn hit() bool {
        asked += 1;
        switch (sites.take()) {
            .noted, .pass => return false,
            .fail => return true,
            .count => {},
        }
        if (every) return true;
        if (remaining == 0) return false;
        remaining -= 1;
        return remaining == 0;
    }
};

/// TEST-ONLY: with `byte` set, the pool writes it over every buffer it hands out (a reused one once the passes that
/// bound it have run), and `free` writes it over the free ones, so a kernel that reads bytes nothing wrote shows as a
/// changed result. Compiled only under test.
pub const poison = struct {
    pub var byte: ?u8 = null;
    /// Reused buffers handed out as they were: the open pass's predecessors still bound them.
    pub var skipped: u64 = 0;

    /// Writes `b` over every free buffer, every pass having run. The bytes written.
    pub fn free(b: u8) usize {
        const s = &(state orelse return 0);
        syncState(s) catch return 0;
        takeBack();
        var n: usize = 0;
        for (&s.free, 0..) |*list, class| for (list.items) |store| {
            @memset(store.ptr[0..classBytes(class)], b);
            n += classBytes(class);
        };
        return n;
    }

    fn handOut(s: *State, store: *Store, bytes: usize) Error!void {
        const b = byte orelse return;
        if (store.seq > s.done and store.seq < s.seq) try waitFor(s, store.seq);
        const rseq = @max(store.rdma_read_seq, store.rdma_write_seq);
        if (rseq > 0) if (rdma_sync) |rs| try rs.wait_fn(rs.ctx, rseq);
        if (store.seq <= s.done) @memset(store.ptr[0..bytes], b) else skipped += 1;
    }
};

/// A store of at least `len` bytes from the pool, never one the open pass binds. `for_host` asks for one no
/// submitted pass still binds either, since the host is about to write it. A new buffer stays inside the budget:
/// free buffers go to make room, and with none left the op is refused.
// ── Pool peak trace ──

/// Tests set this; otherwise `SUSHI_ENGINE_POOL_PEAK_TRACE` decides, read once.
pub var peak_trace_hook: ?bool = null;
var peak_trace_env: ?bool = null;
fn peakTraceOn() bool {
    return peak_trace_hook orelse io_util.diagEnvOnCached(&peak_trace_env, "SUSHI_ENGINE_POOL_PEAK_TRACE");
}

/// A pool ask in use: its bytes and its caller's return addresses, innermost first, past the pool's own frames.
pub const PeakAsk = struct { len: usize, at: [8]usize };
var peak_live: std.AutoHashMapUnmanaged(usize, PeakAsk) = .empty;
var peak_set: std.ArrayList(PeakAsk) = .empty;
var peak_set_in_use: u64 = 0;

/// The asks in use when the pool was fullest since the process peak's last reset.
pub fn peakTrace() []const PeakAsk {
    return peak_set.items;
}

noinline fn tracePoolAsk(store: *const Store, in_use: u64) void {
    var ask: PeakAsk = .{ .len = store.len, .at = @splat(0) };
    var addrs: [ask.at.len + 2]usize = undefined;
    const all = std.debug.captureCurrentStackTrace(.{}, &addrs).return_addresses;
    // This frame and `poolStore`'s.
    if (all.len > 2) for (all[2..], 0..) |r, i| {
        ask.at[i] = r;
    };
    peak_live.put(gpa, @intFromPtr(store), ask) catch return;
    if (in_use <= peak_set_in_use) return;
    peak_set_in_use = in_use;
    peak_set.clearRetainingCapacity();
    var it = peak_live.valueIterator();
    while (it.next()) |v| peak_set.append(gpa, v.*) catch return;
}

/// Debug lines for the trace: the asks in use at the pool's fullest, by call site, largest first; nothing while the
/// switch is off.
pub fn logPoolPeakTrace() void {
    if (!peakTraceOn()) return;
    const log = @import("../log.zig");
    var sites: std.AutoArrayHashMapUnmanaged([8]usize, struct { bytes: u64, n: u64 }) = .empty;
    defer sites.deinit(gpa);
    var total: u64 = 0;
    for (peak_set.items) |ask| {
        const g = sites.getOrPut(gpa, ask.at) catch return;
        if (!g.found_existing) g.value_ptr.* = .{ .bytes = 0, .n = 0 };
        g.value_ptr.bytes += ask.len;
        g.value_ptr.n += 1;
        total += ask.len;
    }
    const Order = struct {
        v: []const @TypeOf(sites.values()[0]),
        pub fn lessThan(o: @This(), a: usize, b: usize) bool {
            return o.v[a].bytes > o.v[b].bytes;
        }
    };
    sites.sort(Order{ .v = sites.values() });
    log.debug("[engine-peak] {d} MB asked by {d} tensors at the pool's fullest ({d} MB in use), {d} call sites\n", .{ total >> 20, peak_set.items.len, peak_set_in_use >> 20, sites.count() });
    for (sites.keys(), sites.values()) |at, v| {
        log.debug("[engine-peak] {d} KB in {d} tensors from:\n", .{ v.bytes >> 10, v.n });
        var addrs = at;
        const n = std.mem.indexOfScalar(usize, &addrs, 0) orelse addrs.len;
        std.debug.dumpStackTrace(&.{ .return_addresses = addrs[0..n], .skipped = .unknown });
    }
}

fn poolStore(len: usize, for_host: bool) Error!*Store {
    const s = try st();
    takeBack();
    if (comptime builtin.is_test) if (fault.hit()) {
        pool_refusals += 1;
        return error.PoolOverBudget;
    };
    const class = classOf(len);
    if (class >= classes) return error.TensorShape;
    const bytes = classBytes(class);
    const list = &s.free[class];
    var at = list.items.len;
    while (at > 0) {
        at -= 1;
        const store = list.items[at];
        const rseq = @max(store.rdma_read_seq, store.rdma_write_seq);
        if (for_host and store.seq > s.done) continue;
        if (for_host and rseq > 0 and rseq > rdmaDoneCached()) continue;
        // A buffer the open pass already binds would make its next dispatch wait for the ones before it.
        if (store.seq == s.seq and s.pass != null) continue;
        if (comptime builtin.is_test) try poison.handOut(s, store, bytes);
        _ = list.swapRemove(at);
        if (!for_host and rseq > s.gpu_waited_rdma and rseq > rdmaDoneCached()) {
            s.pass_wait_rdma = @max(s.pass_wait_rdma, rseq);
        }
        store.refs = 1;
        store.len = len;
        store.known_zero = false;
        store.rdma_read_seq = 0;
        store.rdma_write_seq = 0;
        s.stats.pool_free -= bytes;
        s.stats.pool_asked += len;
        if (peakTraceOn()) tracePoolAsk(store, s.stats.pool_bytes - s.stats.pool_free);
        publishPool(s);
        return store;
    }
    if (s.pool_limit) |limit| {
        // A buffer larger than the cap fits under no trim: an empty pool would otherwise let it through.
        if (bytes > limit or !try trimTo(s, limit - bytes)) {
            refused_budget = .{ .wanted = bytes, .held = s.stats.pool_bytes, .asked = s.stats.pool_asked, .limit = limit };
            pool_refusals += 1;
            return error.PoolOverBudget;
        }
    }
    const buffer = try s.dev.alloc(bytes);
    errdefer buffer.release();
    const store = gpa.create(Store) catch return error.OutOfMemory;
    store.* = .{ .buffer = buffer, .at = 0, .ptr = buffer.bytes().ptr, .len = len, .origin = .{ .pool = @intCast(class) }, .known_zero = true };
    if (comptime builtin.is_test) if (poison.byte) |b| {
        @memset(store.ptr[0..bytes], b);
        store.known_zero = false;
    };
    s.stats.pool_bytes += bytes;
    s.stats.pool_asked += len;
    if (peakTraceOn()) tracePoolAsk(store, s.stats.pool_bytes - s.stats.pool_free);
    publishPool(s);
    return store;
}

/// Releases free buffers until the pool holds at most `bytes`, waiting for the passes that still bind some when
/// the idle ones are not enough, the open one too where no dispatch is between its binds. False when the buffers in
/// use hold more, or those a dispatch being bound still pins.
fn trimTo(s: *State, bytes: u64) Error!bool {
    if (s.stats.pool_bytes <= bytes) return true;
    if (evict(s, bytes)) return true;
    // Only the passes that free enough: the ones after them keep the GPU busy while the host goes on.
    try waitFor(s, try pendingFrees(s, bytes) orelse s.seq - 1);
    if (evict(s, bytes)) return true;
    if (s.pass == null or s.next_in.count() != 0 or s.next_out.count() != 0) return false;
    try waitFor(s, s.seq);
    return evict(s, bytes);
}

/// The committed pass whose end lets `evict` bring the pool to `bytes`, from the free buffers passes still bind.
fn pendingFrees(s: *State, bytes: u64) Error!?u64 {
    var pending: std.ArrayList([2]u64) = .empty;
    defer pending.deinit(gpa);
    for (s.free, 0..) |list, class| for (list.items) |store| {
        if (store.seq > s.done and store.seq < s.seq) pending.append(gpa, .{ store.seq, classBytes(class) }) catch return error.OutOfMemory;
    };
    return passFreeing(pending.items, s.stats.pool_bytes, bytes);
}

/// Of free buffers `pending` (the last pass that binds each, its bytes), the oldest pass after whose end releasing
/// them brings `held` to `bytes`; null when all of them do not.
fn passFreeing(pending: [][2]u64, held: u64, bytes: u64) ?u64 {
    std.mem.sort([2]u64, pending, {}, struct {
        fn lt(_: void, a: [2]u64, b: [2]u64) bool {
            return a[0] < b[0];
        }
    }.lt);
    var left = held;
    for (pending) |p| {
        left -|= p[1];
        if (left <= bytes) return p[0];
    }
    return null;
}

/// The largest first; a buffer a pass has yet to run over stays.
fn evict(s: *State, bytes: u64) bool {
    var class: usize = classes;
    while (s.stats.pool_bytes > bytes and class > 0) {
        class -= 1;
        const list = &s.free[class];
        var at = list.items.len;
        while (at > 0 and s.stats.pool_bytes > bytes) {
            at -= 1;
            const store = list.items[at];
            if (store.seq > s.done) continue;
            const rseq = @max(store.rdma_read_seq, store.rdma_write_seq);
            if (rseq > 0 and rseq > rdmaDoneCached()) continue;
            _ = list.swapRemove(at);
            _ = s.writers.remove(store);
            store.buffer.release();
            gpa.destroy(store);
            s.stats.pool_bytes -= classBytes(class);
            s.stats.pool_free -= classBytes(class);
            s.stats.pool_evictions += 1;
        }
    }
    metal.commitResident();
    publishPool(s);
    return s.stats.pool_bytes <= bytes;
}

/// Past a load's seal its narrow phases run on the arena it planned (docs/bill_redesign.md, part 9): an ask of the
/// pool outside a wide phase is one the plan missed. `.refuse` fails it by name; `.census` counts it and serves it, a
/// diagnostic that lists what a plan still leaves on the pool.
pub const PoolGate = enum { open, census, refuse };

pub fn closePool(gate: PoolGate) Error!void {
    (try st()).pool_gate = gate;
}

/// The gate in force; `.open` before the engine begins, when there is no pool to gate.
pub fn poolGate() PoolGate {
    return if (state) |s| s.pool_gate else .open;
}

/// `closePool` from a model's turn (`route.turnToModel`): a closed gate begins the engine, so no ask made after passes
/// it; an engine with no device has no pool to gate.
pub fn gatePool(gate: PoolGate) void {
    if (state == null and gate == .open) return;
    const s = st() catch return;
    s.pool_gate = gate;
}

/// A phase that asks the pool past the seal by design (a prefill, an encode, a capture or restore until each is
/// planned): its asks pass the gate until `end`. Before the engine begins there is no gate to pass.
pub const Wide = struct {
    counted: bool,

    pub fn end(w: Wide) void {
        if (w.counted) state.?.wide -= 1;
    }
};

pub fn widePhase() Wide {
    const s = &(state orelse return .{ .counted = false });
    s.wide += 1;
    return .{ .counted = true };
}

fn gateAsk(len: usize) Error!void {
    const s = &(state orelse return);
    if (s.pool_gate == .open or s.wide > 0) return;
    s.stats.closed_asks += 1;
    s.stats.closed_ask_bytes += len;
    if (s.pool_gate == .refuse) return error.PoolClosed;
}

/// The pool's cap in force: the in-use bytes when the budget went in plus the budget; null with none.
pub fn poolLimit() ?u64 {
    return if (state) |s| s.pool_limit else null;
}

/// Releases every free buffer no pass still binds; the budget stays as it was.
pub fn trim() void {
    const s = &(state orelse return);
    takeBack();
    const limit = s.pool_limit;
    _ = evict(s, 0);
    s.pool_limit = limit;
}

/// From here Metal holds at most `bytes` for the pool beyond the buffers of the tensors in use, free buffers and the
/// size rounding of what is made from here included: a forward's cap, installed as it begins. Free buffers past it
/// go now. The base is what those tensors hold, not what they ask: a long request's state rounds up by hundreds of MB,
/// which no forward's bill names.
pub fn budget(bytes: u64) Error!void {
    const s = &(state orelse return);
    takeBack();
    s.pool_limit = (s.stats.pool_bytes - s.stats.pool_free) +| bytes;
    _ = try trimTo(s, s.pool_limit.?);
}

/// The cap rises by the buffers that tensors of these `lens` bytes take from the pool. For what is made between
/// forwards and outlives them (a restore point's copies): a forward's cap covers a forward's scratch, and the next
/// forward's cap starts from what is in use then.
pub fn room(lens: []const usize) void {
    const s = &(state orelse return);
    const limit = s.pool_limit orelse return;
    var bytes: u64 = 0;
    for (lens) |len| {
        if (len > 0) {
            const class = classOf(len);
            if (class < classes) bytes += classBytes(class);
        }
    }
    s.pool_limit = limit +| bytes;
}

/// The cap as `uncapped` found it, and the pool buffers in use then.
pub const Uncapped = struct { limit: ?u64 = null, in_use: u64 = 0 };

/// For what is built between forwards and outlives them when its sizes are not known ahead (state read back from
/// disk): no cap from here until `capped`.
pub fn uncapped() Uncapped {
    const s = &(state orelse return .{});
    takeBack();
    const was: Uncapped = .{ .limit = s.pool_limit, .in_use = s.stats.pool_bytes - s.stats.pool_free };
    s.pool_limit = null;
    return was;
}

/// The cap `uncapped` lifted, raised by the buffers that came into use since; free buffers past it go.
pub fn capped(was: Uncapped) void {
    const s = &(state orelse return);
    const limit = was.limit orelse return;
    takeBack();
    s.pool_limit = limit +| ((s.stats.pool_bytes - s.stats.pool_free) -| was.in_use);
    _ = evict(s, s.pool_limit.?);
}

fn dropStore(store: *Store) void {
    store.refs -= 1;
    if (store.refs > 0) return;
    const s = &state.?;
    if (recordingOn()) noteDeath(store);
    switch (store.origin) {
        .dry => |scratch| {
            if (scratch) |b| freeDryScratch(b);
            gpa.destroy(store);
        },
        .pool => |class| {
            if (peakTraceOn()) _ = peak_live.remove(@intFromPtr(store));
            s.stats.pool_asked -= store.len;
            if (s.free[class].append(gpa, store)) |_| {
                s.stats.pool_free += classBytes(class);
                if (store.seq == s.seq and s.pass != null) s.pass_freed += classBytes(class);
                if (free_cap) |cap| if (s.stats.pool_free > cap) {
                    _ = evict(s, s.stats.pool_bytes - (s.stats.pool_free - cap));
                };
            } else |_| {
                // No room to keep it: it goes once the passes that bind it have run.
                if (store.seq > s.done) waitFor(s, store.seq) catch {};
                const rseq = @max(store.rdma_read_seq, store.rdma_write_seq);
                if (rseq > 0) if (rdma_sync) |rs| rs.wait_fn(rs.ctx, rseq) catch {};
                _ = s.writers.remove(store);
                store.buffer.release();
                s.stats.pool_bytes -= classBytes(class);
                gpa.destroy(store);
            }
            publishPool(s);
        },
        .held => {},
        .arena => |a| dropArenaStore(store, a.owner, a.at, a.len, a.host),
        // The buffer aliases pages someone else keeps: the last pass that binds it runs before they may go.
        .mlx, .mapped => if (store.seq > s.done or (store.rdma_read_seq > 0 and rdma_sync != null and store.rdma_read_seq > rdmaDoneCached())) {
            s.retired.append(gpa, store) catch {
                waitFor(s, store.seq) catch {};
                if (store.rdma_read_seq > 0) if (rdma_sync) |rs| rs.wait_fn(rs.ctx, store.rdma_read_seq) catch {};
                freeAlias(s, store);
            };
        } else freeAlias(s, store),
    }
}

/// The end of a store over memory the pool does not own, once no pass binds it.
fn freeAlias(s: *State, store: *Store) void {
    _ = s.writers.remove(store);
    switch (store.origin) {
        .pool, .held, .dry, .arena => unreachable,
        .mlx => |kept| _ = mlx.mlx_array_free(kept),
        .mapped => |m| {
            if (m.slab) |slab| {
                releaseMappedSlab(slab);
            } else {
                store.buffer.release();
                if (m.aliased_metal) |aliased_bytes| {
                    s.stats.aliased_mapped_bytes -= aliased_bytes;
                    aliased_mapped_total.store(s.stats.aliased_mapped_bytes, .monotonic);
                } else {
                    s.stats.mapped_bytes -= store.len;
                    mapped_total.store(s.stats.mapped_bytes, .monotonic);
                }
                m.release(m.payload);
            }
        },
    }
    gpa.destroy(store);
}

// ── Tensors lent to MLX ──

/// Stores whose MLX array has gone. MLX may drop an array from a Metal completion thread, so the list has a lock
/// and the inference thread takes the stores back.
var returned_lock: std.atomic.Value(bool) = .init(false);
var returned_count: std.atomic.Value(usize) = .init(0);
var returned: std.ArrayList(*Store) = .empty;

fn lockReturned() void {
    while (returned_lock.cmpxchgWeak(false, true, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
}

fn twinGone(payload: ?*anyopaque) callconv(.c) void {
    const store: *Store = @ptrCast(@alignCast(payload.?));
    lockReturned();
    defer returned_lock.store(false, .release);
    returned.append(gpa, store) catch @panic("engine: out of memory returning a lent store");
    _ = returned_count.fetchAdd(1, .release);
    // Decrement `store.lent` AFTER publishing to `returned`/`returned_count` under the lock so a subsequent
    // `store.lent.load(.acquire) == 0` followed by `takeBack()` is guaranteed to drain this return before mutating `store`.
    _ = store.lent.fetchSub(1, .release);
}

fn takeBack() void {
    if (returned_count.load(.acquire) == 0) return;
    var mine: std.ArrayList(*Store) = .empty;
    {
        lockReturned();
        defer returned_lock.store(false, .release);
        std.mem.swap(std.ArrayList(*Store), &mine, &returned);
        returned_count.store(0, .release);
    }
    defer mine.deinit(gpa);
    for (mine.items) |store| dropStore(store);
}

/// `t` as an MLX array over the same bytes, for an op on MLX's queue: ours is waited on first. The array is `t`'s
/// and goes with it; MLX holds the bytes until its last reference to the array goes. `t` is row-contiguous at
/// offset 0. A wrapped mapping keeps no such array (`lendsOnce`): the one returned is the caller's to free once MLX
/// has taken it.
pub fn lend(t: *Tensor) Error!mlx.mlx_array {
    if (t.twin.ctx != null) return t.twin;
    // A lent store dies on MLX's thread, at a time no recording can order.
    if (plan.session.mode != .off) return refusing("a tensor lent to MLX inside a recording", error.TensorUnsupported);
    if (t.store.escaped) return refusing("an arena store its execution left alive, lent to MLX", error.PlanEscape);
    if (t.store.origin == .arena) return refusing("an arena store lent to MLX: its bytes are an execution's", error.TensorUnsupported);
    if (mlx.engine.mlx_at_rest.on.load(.monotonic)) return error.MlxAtRest;
    if (t.offset != 0 or !t.rowContiguous() or t.pending != null) return error.NotRowContiguous;
    const s = try st();
    if (t.store.seq > s.done) try waitFor(s, t.store.seq);
    if (t.store.origin == .mlx and sameLayout(t, t.store.origin.mlx)) {
        var twin = mlx.raw.mlx_array_new();
        errdefer _ = mlx.raw.mlx_array_free(twin);
        try mlx.check(mlx.raw.mlx_array_set(&twin, t.store.origin.mlx));
        t.twin = twin;
        return twin;
    }
    t.store.refs += 1;
    _ = t.store.lent.fetchAdd(1, .monotonic);
    const arr = mlx.raw.mlx_array_new_data_managed_payload(t.store.ptr, &t.shape, t.ndim, t.dtype, t.store, twinGone);
    if (arr.ctx == null) {
        _ = t.store.lent.fetchSub(1, .monotonic);
        t.store.refs -= 1;
        return error.MlxError;
    }
    s.stats.lends += 1;
    if (t.store.origin == .mapped) {
        s.stats.mapped_lends += 1;
        return arr;
    }
    t.twin = arr;
    return arr;
}

/// Whether a lend of `t` is made for one call and freed after it. MLX bills and wires every buffer it wraps for as
/// long as it holds it: a twin kept with a weight would stand, billed and wired twice, until the unload.
pub fn lendsOnce(t: *const Tensor) bool {
    if (!t.live or t.store.origin != .mapped or t.twin.ctx != null) return false;
    // `route.lendOf` adopts a pool copy for sliced or non-contiguous views, so the resulting lend owns `t.twin`.
    if (t.offset != 0 or !t.rowContiguous()) return false;
    if (t.pending != null) {
        const mp = t.store.origin.mapped;
        if (!mp.owned or t.repeats() or t.store.refs != 1) return false;
    }
    return true;
}

/// Whether `t` reads the whole of the MLX array `a` as `a` itself does.
fn sameLayout(t: *const Tensor, a: mlx.mlx_array) bool {
    if (t.dtype != mlx.mlx_array_dtype(a) or !std.mem.eql(c_int, t.dims(), mlx.getShape(a))) return false;
    const strides = mlx.mlx_array_strides(a);
    for (0..t.ndim) |axis| if (t.strides[axis] != strides[axis]) return false;
    return true;
}

fn box() Error!*Tensor {
    const s = try st();
    const t = s.boxes.pop() orelse (gpa.create(Tensor) catch return error.OutOfMemory);
    t.twin = .{};
    t.pending = null;
    t.live = true;
    return t;
}

/// The box of a tensor that is gone, kept for the next one.
fn unbox(t: *Tensor) void {
    t.live = false;
    state.?.boxes.append(gpa, t) catch gpa.destroy(t);
}

/// Releases of a tensor already released, since the process began: each was a defect in a caller's error path.
pub var double_releases: u64 = 0;

fn setShape(t: *Tensor, shape: []const c_int) Error!void {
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
}

/// A row-contiguous tensor over a pool buffer whose bytes are whatever the buffer last held.
pub fn fresh(dtype: Dtype, shape: []const c_int) Error!*Tensor {
    const t = try freshFor(dtype, shape, false);
    t.store.known_zero = false;
    return t;
}

/// `fresh` for a launch's output (`kernel.launchWith`), as against its scratch: the tensor `into` named when one is
/// armed, else a new ask. An elementwise op asks `fresh`: it is as often an input's copy or a cast inside another op.
/// The ask an `into` takes is state-owned: the packer places none, so its levels are the owner store's.
pub fn freshOut(dtype: Dtype, shape: []const c_int) Error!*Tensor {
    const dst = into_next orelse {
        const t = try freshFor(dtype, shape, false);
        t.store.known_zero = false;
        return t;
    };
    into_next = null;
    if (dst.dtype != dtype or !std.mem.eql(c_int, dst.dims(), shape) or !dst.rowContiguous() or dst.pending != null or dst.offset != 0)
        return refusing("an op's output unlike the tensor `into` named for it", error.TensorShape);
    const t = try share(dst);
    errdefer release(t);
    if (recordingOn()) _ = plan.session.recorder.?.ask(@max(t.nbytes(), 1), false, true) catch return error.OutOfMemory;
    into_taken = dst.store;
    return t;
}

var into_next: ?*Tensor = null;
var into_taken: ?*const Store = null;

/// The tensor the next op's output is (`plan.into`): a state owner's, which the op writes and the forward holds nothing
/// of after. `taken` with the op's result checks the op wrote there; `end` disarms it, on every path.
pub fn into(dst: *Tensor) Error!Into {
    if (into_next != null) return refusing("an `into` while another is armed", error.TensorUnsupported);
    into_next = dst;
    into_taken = null;
    return .{};
}

/// The store an armed `into` names: a launch that reads it is refused (`kernel.launchWith`).
pub fn intoArmed() ?*const Store {
    return if (into_next) |t| t.store else null;
}

pub const Into = struct {
    /// `result` must be the named tensor's bytes, its output asked through `freshOut`; an op whose output still comes
    /// from `fresh` wrote somewhere else, refused by name.
    pub fn taken(_: Into, result: *const Tensor) Error!void {
        if (into_next != null) return refusing("an `into` that no op's output took", error.TensorUnsupported);
        if (into_taken != result.store) return refusing("an op's result that is not the tensor `into` named", error.TensorUnsupported);
    }

    pub fn end(_: Into) void {
        into_next = null;
        into_taken = null;
    }
};

fn freshFor(dtype: Dtype, shape: []const c_int, for_host: bool) Error!*Tensor {
    const t = try box();
    errdefer unbox(t);
    try setShape(t, shape);
    t.dtype = dtype;
    t.offset = 0;
    const nbytes = std.math.mul(usize, t.size(), itemSize(dtype)) catch return error.TensorShape;
    const len = @max(nbytes, 1);
    if (plan.arenaActive()) {
        t.store = try arenaStore(len, for_host);
    } else if (dryOn()) {
        t.store = try dryStore(len, for_host);
    } else {
        try gateAsk(len);
        t.store = try poolStore(len, for_host);
        const s = &state.?;
        s.stats.asks += 1;
        s.stats.ask_bytes += len;
    }
    t.store.plan_gen = 0;
    t.store.wrote_gen = 0;
    t.store.dry_written = false;
    if (recordingOn()) {
        errdefer dropStore(t.store);
        t.store.plan_ref = plan.session.recorder.?.ask(len, for_host, false) catch return error.OutOfMemory;
        t.store.plan_gen = recording.gen;
    }
    return t;
}

// ── Recording (docs/bill_redesign.md#recorder) ──

const Recording = struct {
    gen: u32 = 0,
    /// Host reads of bytes the execution's dispatches wrote, and those of them a classified site made (`hostResult`).
    readbacks: u32 = 0,
    results: u32 = 0,
    fill: Fill = .zeros,
    /// The made-up bytes of a dry recording's classified readbacks, freed at its end.
    made_up: std.ArrayList([]u8) = .empty,

    fn deinit(r: *Recording) void {
        for (r.made_up.items) |b| gpa.free(b);
        r.made_up.deinit(gpa);
    }
};
var recording: Recording = .{};
var recording_gens: u32 = 0;

fn recordingOn() bool {
    return plan.session.mode == .real or plan.session.mode == .dry;
}

/// Dry mode (`plan.Mode.dry`): every host decision runs and no GPU work does.
pub fn dryOn() bool {
    return plan.session.mode == .dry;
}

/// A dry pass that makes the pipelines its dispatches name, as a real launch would, and still drops every dispatch:
/// a warm read off recorded plans, with no forward run.
pub var dry_makes: bool = false;

/// Whether a kernel's pipeline is neither looked up nor made here: a dry recording that is not making its own.
pub fn dryNoPipeline() bool {
    return dryOn() and !dry_makes;
}

/// A dry recording's pipeline: none is looked up or made; a group may hold Metal's most threads.
pub const dry_pipeline: metal.Pipeline = .{ .raw = null, .max_threads = 1024 };
/// A dry pass's dispatches go nowhere: each is dropped as it is made.
var dry_rec: metal.Recorder = .{};
/// The address of a dry ask with no bytes, which nothing may read.
const dry_ptr: [*]u8 = @ptrFromInt(page_bytes);

/// A dry host ask this large takes whole pages, which the system hands out zeroed and backs only as they are touched:
/// a state reserved for a long context is written by no host in a dry recording, and zeroing it each probe was most of
/// a plan build's time.
const dry_paged_min: usize = 64 << 10;

fn dryScratch(len: usize) Error![]u8 {
    if (len >= dry_paged_min) return std.heap.page_allocator.alloc(u8, len) catch error.OutOfMemory;
    const b = gpa.alloc(u8, len) catch return error.OutOfMemory;
    @memset(b, 0);
    return b;
}

fn freeDryScratch(b: []u8) void {
    if (b.len >= dry_paged_min) std.heap.page_allocator.free(b) else gpa.free(b);
}

/// Whether `t`'s bytes are a dry ask's, zeros until a host writes them (`dryStore`).
pub fn dryFresh(t: *const Tensor) bool {
    return t.store.origin == .dry;
}

/// Whether `t`, an ask nothing has written yet, is zeros already (a buffer new from the device). Asked once, by the
/// fill it saves: whatever writes the store next, it is known zero no longer.
pub fn takeZero(t: *const Tensor) bool {
    defer t.store.known_zero = false;
    return t.store.known_zero;
}

/// `n` bytes a zero fill wrote (`Stats.zero_fill_bytes`).
pub fn noteZeroFill(n: usize) void {
    if (state) |*s| s.stats.zero_fill_bytes += n;
}

fn dryStore(len: usize, for_host: bool) Error!*Store {
    const store = gpa.create(Store) catch return error.OutOfMemory;
    errdefer gpa.destroy(store);
    // Zeros until its filler writes it, so a read before the fill gives the same bytes every run.
    const scratch: ?[]u8 = if (for_host) try dryScratch(len) else null;
    store.* = .{ .buffer = .{ .raw = null }, .at = 0, .ptr = if (scratch) |b| b.ptr else dry_ptr, .len = len, .origin = .{ .dry = scratch } };
    return store;
}

/// The return addresses of the last dry host read refused (`DryReadback`): the site a classification is owed.
pub var refused_readback: [8]usize = @splat(0);

/// `t`'s bytes for a host read (`route.data`, `route.item`). In a recording, a read of bytes the execution's own
/// dispatches wrote is a readback (D10): a real one reads them, a dry one has none and is refused by name; a read of
/// bytes the host filled, or of state from before the recording, is a plain read.
pub fn readBytes(t: *const Tensor) Error![]u8 {
    if (!recordingOn()) return hostRead(t);
    if (t.store.wrote_gen == recording.gen) {
        recording.readbacks += 1;
        if (!dryOn()) return hostRead(t);
        refused_readback = @splat(0);
        _ = std.debug.captureCurrentStackTrace(.{}, &refused_readback);
        return refusing("a host read of bytes the dry execution's GPU work writes", error.DryReadback);
    }
    if (!dryOn()) return hostRead(t);
    if (!t.rowContiguous()) return error.NotRowContiguous;
    if (t.store.origin == .dry and t.store.origin.dry == null) return refusing("a host read of a dry tensor no host filled", error.DryReadback);
    return (t.store.ptr + t.offset)[0..t.nbytes()];
}

/// Readbacks the running recording has made (D10), and those a classified site made.
pub fn recordingReadbacks() struct { all: u32, results: u32 } {
    return .{ .all = recording.readbacks, .results = recording.results };
}

/// A readback that steers no shape (`plan.hostResult`): `t`'s bytes, and in a dry recording made-up ones under its
/// fill, zeros or the words 1, 2, 3, ... (each taken mod `below` when the site's values index something), so a dry
/// recording under each fill holds the classification: two traces that differ prove the bytes steer a shape.
pub fn hostResult(t: *const Tensor, below: ?u32) Error![]u8 {
    if (!dryOn() or t.store.wrote_gen != recording.gen) {
        if (recordingOn() and t.store.wrote_gen == recording.gen) recording.results += 1;
        return readBytes(t);
    }
    if (!t.rowContiguous()) return error.NotRowContiguous;
    recording.readbacks += 1;
    recording.results += 1;
    const b = gpa.alloc(u8, t.nbytes()) catch return error.OutOfMemory;
    recording.made_up.append(gpa, b) catch {
        gpa.free(b);
        return error.OutOfMemory;
    };
    @memset(b, 0);
    if (recording.fill == .ramp) for (std.mem.bytesAsSlice(u32, b[0 .. b.len / 4 * 4]), 0..) |*w, i| {
        const v: u32 = @intCast((i + 1) & 0xffff_ffff);
        w.* = if (below) |m| v % m else v;
    };
    return b;
}

/// The store's last reference went: notify the active recording if this ask belonged to it.
fn noteDeath(store: *const Store) void {
    if (store.plan_gen == recording.gen) plan.session.recorder.?.free(store.plan_ref);
}

/// Marks stores written by the dispatch just encoded so dry/real readback checks recognize GPU writes.
fn noteDispatch(s: *State) void {
    var it = s.next_out.keyIterator();
    while (it.next()) |k| k.*.wrote_gen = recording.gen;
}

/// The made-up bytes a dry recording's classified readbacks read (`hostResult`): zeros, or a ramp of distinct words.
pub const Fill = enum { zeros, ramp };

/// How a recording runs: real, on the pool and the GPU (`plan.Mode.real`), or dry, no GPU work, its choices the
/// driver's and its classified readbacks under `fill` (`plan.Mode.dry`).
pub const How = union(enum) {
    real,
    dry: struct { driver: *plan.Driver, fill: Fill = .zeros },
};

/// From here to `endRecording` every ask, death and dispatch is `recorder`'s.
pub fn beginRecording(how: How, recorder: *plan.Recorder) Error!void {
    if (suspended_depth > 0) return refusing("a recording while an execution is suspended", error.TensorUnsupported);
    if (plan.session.mode != .off) return refusing("a recording inside an execution", error.TensorUnsupported);
    if (into_next != null) return refusing("a recording begun with an `into` armed", error.TensorUnsupported);
    const s = try st();
    recording_gens += 1;
    recording = .{ .gen = recording_gens };
    switch (how) {
        .real => plan.session = .{ .mode = .real, .recorder = recorder },
        .dry => |d| {
            // A dry recording starts with nothing of a real pass open or in flight.
            try syncState(s);
            recording.fill = d.fill;
            plan.session = .{ .mode = .dry, .recorder = recorder, .driver = d.driver };
        },
    }
}

/// The recording's end.
pub fn endRecording() Error!void {
    if (dryOn()) {
        clearHazards(&state.?);
        dry_rec.clear();
    }
    plan.session = .{};
    into_next = null;
    into_taken = null;
    recording.deinit();
    recording = .{};
}

// ── The arena (docs/bill_redesign.md#arena) ──

/// The host ring's replicas: narrow executions bump persistently within the active replica and flip to the next
/// replica on overflow (wide executions flip per execution), so host writes wait only when wrapping onto a replica
/// whose prior GPU/RDMA work is still in flight.
pub const ring_replicas = 2;
comptime {
    std.debug.assert(ring_replicas <= 8);
}

/// The engine's one arena, `[host ring x replicas | scratch]`, made at a load's end and shared by every planned model:
/// executions never overlap.
const Arena = struct {
    buffer: metal.Buffer,
    base: [*]u8,
    layout: plan.region.Layout,
    /// Per replica of the host ring, the last pass of the execution that filled it last.
    ring_seq: [ring_replicas]u64 = @splat(0),
    /// Per replica of the host ring, the highest RDMA sequence submitted during the execution that filled it last.
    ring_rdma_seq: [ring_replicas]u64 = @splat(0),
    /// Highest unwaited RDMA source sequence from a previous execution's scratch before `region.fit` reset.
    scratch_rdma_seq: u64 = 0,
    /// Active host-ring replica and persistent bump cursor across narrow executions.
    host_replica: u32 = 0,
    host_top: u64 = 0,
    /// Completed or started arena executions.
    executions: u64 = 0,
    /// The arena stores alive now, each at its `live_at`: one alive when its execution ends escaped.
    live: std.ArrayList(*Store) = .empty,
    /// Escaped stores not yet dropped: the arena may not go under them.
    escaped: u32 = 0,
    spare: std.ArrayList(*Store) = .empty,
    /// The planned loads that hold it (`arenaFor`): it goes with the last one's `arenaRelease`.
    holders: u32 = 0,
    /// Non-null when `layout.keep != null`: `base` is an `mmap` mapping of `mapped.len` bytes wrapped via `dev.wrap`.
    mapped: ?[]align(std.heap.page_size_max) u8 = null,
    /// True while a borrower (e.g. `expert_stream.Engine`) has aliased slabs over the tail past `layout.keep`.
    tail_bound: bool = false,
    /// True while the tail past `layout.keep` is leased from its borrower for GPU use.
    tail_leased: bool = false,
    /// Highest pass sequence that bound bytes reaching into `[h * replicas + keep ..)`: waited before returning lease.
    tail_end_seq: u64 = 0,
};

/// A per-model narrow arena (`[narrow_host_ring x ring_replicas | narrow_scratch]`) with its own Metal buffer,
/// live-store list, host-ring replica fence tracking, and execution counter. Isolates hosted narrow executions
/// while another model is suspended mid-wide or mid-narrow.
pub const NarrowArena = Arena;

var arena: ?Arena = null;
var wide_arena_bytes: u64 = 0;
var narrow_arena_bytes: u64 = 0;
var arena_total = std.atomic.Value(u64).init(0);
var wide_arena_total = std.atomic.Value(u64).init(0);
var narrow_arena_total = std.atomic.Value(u64).init(0);

fn publishArenaTotals() void {
    wide_arena_total.store(wide_arena_bytes, .monotonic);
    narrow_arena_total.store(narrow_arena_bytes, .monotonic);
    arena_total.store(wide_arena_bytes + narrow_arena_bytes, .monotonic);
}

/// Exact Metal bytes held across the shared wide arena and all live per-model narrow arenas, readable off the
/// inference thread.
pub fn arenaTotal() u64 {
    return arena_total.load(.monotonic);
}

/// Exact Metal bytes held by the shared wide arena alone, readable off the inference thread.
pub fn wideArenaTotal() u64 {
    return wide_arena_total.load(.monotonic);
}

/// Exact Metal bytes summed across all live per-model narrow arenas, readable off the inference thread.
pub fn narrowArenaTotal() u64 {
    return narrow_arena_total.load(.monotonic);
}

/// The shared wide arena's layout; null before the first planned load.
pub fn arenaLayout() ?plan.region.Layout {
    return if (arena) |ar| ar.layout else null;
}

/// Exact Metal bytes held by `na`.
pub fn narrowArenaBytes(na: *const NarrowArena) u64 {
    return na.buffer.allocatedSize();
}

/// Layout of `na`.
pub fn narrowArenaLayout(na: *const NarrowArena) plan.region.Layout {
    return na.layout;
}

/// Allocates a dedicated per-model narrow arena (`[narrow_host_ring x ring_replicas | narrow_scratch]`).
pub fn narrowArenaCreate(layout: plan.region.Layout) Error!*NarrowArena {
    const s = try st();
    if (suspended_depth > 0) return refusing("a narrow arena made while an execution is suspended", error.TensorUnsupported);
    if (plan.session.mode != .off) return refusing("a narrow arena made inside a recording or an execution", error.TensorUnsupported);
    if (layout.replicas != ring_replicas) return refusing("a narrow arena of another number of ring replicas than the engine's", error.TensorUnsupported);
    if (layout.keep != null) return refusing("a per-model narrow arena does not support a mapped tail lease", error.TensorUnsupported);
    const na = gpa.create(NarrowArena) catch return error.OutOfMemory;
    errdefer gpa.destroy(na);
    const buffer = try s.dev.allocArena(layout.arenaBytes());
    na.* = .{ .buffer = buffer, .base = buffer.bytes().ptr, .layout = layout, .holders = 1 };
    narrow_arena_bytes += buffer.allocatedSize();
    publishArenaTotals();
    return na;
}

/// Destroys a per-model narrow arena once none of its stores is alive, returning its exact bytes from `arenaTotal()`.
pub fn narrowArenaDestroy(na: *NarrowArena) Error!void {
    const s = try st();
    if (suspended_depth > 0) return refusing("a narrow arena dropped while an execution is suspended", error.TensorUnsupported);
    if (active_arena == na) return refusing("a narrow arena dropped inside its execution", error.TensorUnsupported);
    if (na.live.items.len > 0 or na.escaped > 0) return refusing("a narrow arena dropped while a store of it is alive", error.TensorUnsupported);
    syncState(s) catch {};
    if (comptime builtin.is_test) arena_check.purge(na);
    const bytes = na.buffer.allocatedSize();
    na.buffer.release();
    metal.commitResident();
    for (na.spare.items) |store| gpa.destroy(store);
    na.spare.deinit(gpa);
    na.live.deinit(gpa);
    gpa.destroy(na);
    narrow_arena_bytes -= bytes;
    publishArenaTotals();
}

/// Makes the arena `layout` asks for, at a planned load's end, which holds it until its `arenaRelease`; or keeps the one
/// held where it holds each part at least as large: a second model takes the larger of each. Remade only between
/// executions, the new buffer made before the old goes, so a refusal leaves the arena held as it was.
pub fn arenaFor(layout: plan.region.Layout) Error!void {
    const s = try st();
    if (suspended_depth > 0) return refusing("an arena made while an execution is suspended", error.TensorUnsupported);
    if (plan.session.mode != .off) return refusing("an arena made inside a recording or an execution", error.TensorUnsupported);
    if (layout.replicas != ring_replicas) return refusing("an arena of another number of ring replicas than the engine's", error.TensorUnsupported);
    var want = layout;
    var holders: u32 = 1;
    if (arena) |*ar| {
        if (ar.layout.alignment != layout.alignment or ar.layout.guard != layout.guard)
            return refusing("an arena of another alignment, lease, or guard than the one held", error.TensorUnsupported);
        if (ar.layout.keep != layout.keep) {
            // An unaliased second model that fits inside an already-mounted tail-aliased wide arena shares it
            // without reallocating; `arena_host.shared_tail_owner` guards the tail lease around its wide forwards.
            if (layout.keep == null and ar.layout.keep != null and layout.g <= ar.layout.g and layout.h <= ar.layout.h) {
                ar.holders += 1;
                return;
            }
            return refusing("an arena of another alignment, lease, or guard than the one held", error.TensorUnsupported);
        }
        if (layout.g <= ar.layout.g and layout.h <= ar.layout.h) {
            ar.holders += 1;
            return;
        }
        try arenaDroppable(ar);
        want.g = @max(want.g, ar.layout.g);
        want.h = @max(want.h, ar.layout.h);
        holders += ar.holders;
    }
    const buffer, const mapped_slice = try allocArenaBuffer(s, want);
    errdefer {
        buffer.release();
        metal.commitResident();
        if (mapped_slice) |m| std.posix.munmap(m);
    }
    if (arena != null) arenaDrop(s);
    arena = .{ .buffer = buffer, .base = buffer.bytes().ptr, .mapped = mapped_slice, .layout = want, .holders = holders };
    wide_arena_bytes = buffer.allocatedSize();
    publishArenaTotals();
}

fn allocArenaBuffer(s: *State, want: plan.region.Layout) Error!struct { metal.Buffer, ?[]align(std.heap.page_size_max) u8 } {
    const keep = want.keep orelse return .{ try s.dev.allocArena(want.arenaBytes()), null };
    const page: u64 = @max(std.heap.pageSize(), std.heap.page_size_max);
    const tail_off = want.h * want.replicas + keep;
    if (keep > want.g or tail_off % page != 0)
        return refusing("an arena whose tail is not page-aligned inside the scratch region", error.TensorUnsupported);
    const mapped_len = std.mem.alignForward(usize, @max(want.arenaBytes(), 1), page);
    const mapped = std.posix.mmap(null, mapped_len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch return error.OutOfMemory;
    errdefer std.posix.munmap(mapped);
    const aligned: []align(std.heap.page_size_max) u8 = @alignCast(mapped);
    const buffer = try s.dev.wrap(aligned.ptr, aligned.len);
    return .{ buffer, aligned };
}

/// A planned load lets go of the arena: it goes with the last holder, when none of its stores is alive.
pub fn arenaRelease() Error!void {
    if (suspended_depth > 0) return refusing("the arena released while an execution is suspended", error.TensorUnsupported);
    const s = &(state orelse return);
    const ar = &(arena orelse return);
    if (ar.holders > 1) {
        ar.holders -= 1;
        return;
    }
    try arenaDroppable(ar);
    arenaDrop(s);
}

fn arenaDroppable(ar: *const Arena) Error!void {
    if (suspended_depth > 0) return refusing("the arena dropped while an execution is suspended", error.TensorUnsupported);
    if (plan.arenaActive() and active_arena == ar) return refusing("the arena dropped inside an execution", error.TensorUnsupported);
    if (ar.tail_bound) return refusing("the arena dropped while its tail is bound by a borrower", error.TensorUnsupported);
    if (ar.tail_leased) return refusing("the arena dropped while its tail lease is held", error.TensorUnsupported);
    if (ar.live.items.len > 0 or ar.escaped > 0) return refusing("the arena dropped while a store of it is alive", error.TensorUnsupported);
}

fn arenaDrop(s: *State) void {
    const ar = &arena.?;
    // The passes that bind it run before it goes; a pass that failed still ran.
    syncState(s) catch {};
    if (comptime builtin.is_test) arena_check.purge(ar);
    ar.buffer.release();
    metal.commitResident();
    if (ar.mapped) |m| std.posix.munmap(m);
    for (ar.spare.items) |store| gpa.destroy(store);
    ar.spare.deinit(gpa);
    ar.live.deinit(gpa);
    arena = null;
    wide_arena_bytes = 0;
    publishArenaTotals();
}

/// The page-aligned tail past `Layout.keep` in a mapped arena, ready to alias as `PageSlab`s; null without a kept tail.
pub fn arenaTail() ?[]align(std.heap.page_size_max) u8 {
    const ar = &(arena orelse return null);
    const keep = ar.layout.keep orelse return null;
    const mapped = ar.mapped orelse return null;
    const tail_off: usize = @intCast(ar.layout.h * ar.layout.replicas + keep);
    return @alignCast(mapped[tail_off..]);
}

/// Claims exclusive ownership of the mapped arena tail for aliasing (`expert_stream.installAliasedLayers`).
/// Prevents another borrower from double-aliasing the same bytes and blocks `arenaFor`/`arenaRelease` from
/// unmapping the backing memory until `arenaUnbindTail()` is called.
pub fn arenaBindTail() Error![]align(std.heap.page_size_max) u8 {
    if (suspended_depth > 0) return refusing("arena tail bound while an execution is suspended", error.TensorUnsupported);
    const ar = &(arena orelse return refusing("no arena held to bind its tail", error.TensorUnsupported));
    if (ar.tail_bound) return refusing("the arena tail is already bound by another borrower", error.TensorUnsupported);
    const tail = arenaTail() orelse return refusing("the arena has no mapped tail to bind", error.TensorUnsupported);
    ar.tail_bound = true;
    return tail;
}

/// Releases the borrower's claim on the mapped arena tail after all aliased slabs have been destroyed.
pub fn arenaUnbindTail() void {
    std.debug.assert(suspended_depth == 0);
    const ar = &(arena orelse return);
    ar.tail_bound = false;
    if (!ar.tail_leased) ar.layout.keep = null;
}

/// True while the tail past `Layout.keep` is leased from its borrower for GPU use.
pub fn arenaLeaseHeld() bool {
    const ar = &(arena orelse return false);
    return ar.tail_leased;
}

/// Leases the arena's tail past `Layout.keep` to the GPU after its borrower drains its aliased slabs.
pub fn arenaTakeLease() Error!void {
    if (suspended_depth > 0) return refusing("a tail lease taken while an execution is suspended", error.TensorUnsupported);
    const ar = &(arena orelse return refusing("a tail lease without an arena", error.TensorUnsupported));
    if (ar.layout.keep == null or ar.mapped == null)
        return refusing("a tail lease on an arena without Layout.keep", error.TensorUnsupported);
    if (plan.arenaActive())
        return refusing("a tail lease taken inside an execution", error.TensorUnsupported);
    if (ar.tail_leased) return;
    if (arenaTail()) |tail| {
        if (fill_marks.live.load(.acquire) != 0 and fill_marks.snapshot().met(@intFromPtr(tail.ptr), tail.len) != null)
            return error.ReadsFillingSlab;
    }
    ar.tail_leased = true;
}

/// Waits for any pass touching the arena's tail to complete and returns the tail lease to the borrower.
pub fn arenaReturnLease() Error!void {
    if (suspended_depth > 0) return refusing("a tail lease returned while an execution is suspended", error.TensorUnsupported);
    const s = try st();
    const ar = &(arena orelse return);
    if (!ar.tail_leased) return;
    if (plan.arenaActive())
        return refusing("a tail lease returned inside an execution", error.TensorUnsupported);
    const tail_off = ar.layout.h * ar.layout.replicas + (ar.layout.keep orelse ar.layout.g);
    for (ar.live.items) |store| {
        if (store.at + store.len > tail_off)
            return refusing("a tail lease returned while a store in the tail is alive", error.TensorUnsupported);
    }
    if (s.pass != null and ar.tail_end_seq >= s.seq) try submit();
    if (ar.tail_end_seq > s.done) waitFor(s, ar.tail_end_seq) catch |e| {
        if (ar.tail_end_seq <= s.done) ar.tail_leased = false;
        return e;
    };
    ar.tail_leased = false;
}

/// The engine's mark: the open pass and the highest level of its dispatches so far; with no pass open, the next pass
/// at level 0, which orders nothing.
fn markNow(s: *const State) u64 {
    return (s.seq << 32) | (if (s.pass != null) s.pass_level_hi else 0);
}

/// The mark of an arena store's last dispatches: the next tenant of its bytes goes above them.
fn markOf(store: *const Store) u64 {
    return (store.level_seq << 32) | store.level_hi;
}

fn noteArenaLevel(store: *Store, seq: u64, lev: u32) void {
    if (store.level_seq == seq) {
        store.level_hi = @max(store.level_hi, lev);
    } else {
        store.level_seq = seq;
        store.level_hi = lev;
    }
}

// ── D97 Everywhere region (used uniformly for both narrow and wide executions) ──

/// An execution's placement in the arena: scratch from the scratch region by address-ordered first fit, and
/// host-filled asks sequentially in the host ring's replica. A reused place goes above prior dispatches on it.
const Region = struct {
    fit: plan.region.Fit = .{},
    /// Host bytes asked by this execution since its start or last `evalPoint` (enforces single-execution `WideFull`).
    host_asked: u64 = 0,
    begin: u64 = 0,
    /// Bitmask of host-ring replicas written during this execution (`1 << replica`); 0 means zero host asks.
    host_replicas_used: u8 = 0,
};
var region: Region = .{};
/// Secondary region scratchpad swapped into `region` while an outer execution is suspended so hosted narrow
/// executions keep a completely disjoint `Fit.gaps` buffer with zero steady-state heap allocation.
var hosted_region: Region = .{};
/// The arena serving the currently active narrow or wide execution (either `&arena.?` or a per-model `NarrowArena`).
var active_arena: ?*Arena = null;
/// The suspended execution's arena (used to reject re-entering it while suspended).
var suspended_arena: ?*Arena = null;
var suspended_depth: u32 = 0;

pub const WideRefusal = struct { asked: u64, room: u64, host: bool };

/// The first ask the open or last region execution was refused (`WideFull`): what it wanted and the room available.
pub var refused_wide: ?WideRefusal = null;

/// Saved execution context held on the caller's stack while a hosted narrow execution runs on another `NarrowArena`.
pub const SavedExecution = struct {
    session: plan.Session,
    region: Region,
    into_next: ?*Tensor,
    into_taken: ?*const Store,
    refused_wide: ?WideRefusal,
    refused_why: ?[]const u8,
    active_arena: *Arena,
    phase: u8,
    wide_phase: u32,
    exact_f32: bool,
};

/// True while a Metal compute pass is currently open on the engine queue.
pub fn hasOpenPass() bool {
    const s = &(state orelse return false);
    return s.pass != null;
}

/// True while an outer execution context is suspended via `suspendExecution()`.
pub fn isSuspended() bool {
    return suspended_depth > 0;
}

/// TEST-ONLY: resets leaked suspension state so a failing test does not poison subsequent tests.
pub fn resetSuspendedForTest() void {
    if (comptime !builtin.is_test) return;
    if (suspended_depth == 0) return;
    suspended_depth = 0;
    suspended_arena = null;
    active_arena = null;
    plan.session = .{};
    into_next = null;
    into_taken = null;
    region.fit.gaps.clearRetainingCapacity();
    hosted_region.fit.gaps.clearRetainingCapacity();
    if (state) |*s| s.wide = 0;
    _ = matmul.swapExactF32(false);
}

/// True when `suspendExecution()` preconditions hold (active narrow/wide execution, no open pass, no armed `into`,
/// no nested suspension).
pub fn canSuspendExecution() bool {
    if (suspended_depth != 0) return false;
    if (plan.session.mode != .narrow and plan.session.mode != .wide) return false;
    if (active_arena == null) return false;
    if (into_next != null or into_taken != null) return false;
    const s = &(state orelse return false);
    if (s.pass != null or s.next_in.count() != 0 or s.next_out.count() != 0) return false;
    return true;
}

/// Suspends the active narrow or wide execution on the inference thread so another model's narrow execution can run
/// on its own `NarrowArena`. Enforces the suspension contract: active `.narrow`/`.wide` mode, no open Metal pass,
/// no armed `into`, and no nested suspension. Leaves `active_arena.live` untouched on the suspended arena.
pub fn suspendExecution() Error!SavedExecution {
    if (suspended_depth != 0) return refusing("nested execution suspension", error.TensorUnsupported);
    if (plan.session.mode != .narrow and plan.session.mode != .wide)
        return refusing("suspendExecution outside a narrow or wide execution", error.TensorUnsupported);
    const ar = active_arena orelse return refusing("suspendExecution without an active arena", error.TensorUnsupported);
    if (into_next != null or into_taken != null)
        return refusing("suspendExecution with an armed `into`", error.TensorUnsupported);
    const s = try st();
    if (s.pass != null or s.next_in.count() != 0 or s.next_out.count() != 0)
        return refusing("suspendExecution with an open Metal compute pass", error.TensorUnsupported);

    const saved: SavedExecution = .{
        .session = plan.session,
        .region = region,
        .into_next = into_next,
        .into_taken = into_taken,
        .refused_wide = refused_wide,
        .refused_why = refused_why,
        .active_arena = ar,
        .phase = phase,
        .wide_phase = s.wide,
        .exact_f32 = matmul.swapExactF32(false),
    };
    region = hosted_region;
    hosted_region = .{};
    plan.session = .{};
    into_next = null;
    into_taken = null;
    refused_wide = null;
    refused_why = null;
    suspended_arena = ar;
    active_arena = null;
    suspended_depth = 1;
    s.wide = 0;
    return saved;
}

/// Resumes a suspended execution context once hosted work has finished and closed any Metal pass.
pub fn resumeExecution(saved: SavedExecution) void {
    const s = &state.?;
    std.debug.assert(suspended_depth == 1);
    std.debug.assert(s.pass == null);
    std.debug.assert(s.next_in.count() == 0 and s.next_out.count() == 0);
    std.debug.assert(plan.session.mode == .off);
    std.debug.assert(into_next == null and into_taken == null);
    std.debug.assert(active_arena == null);
    std.debug.assert(suspended_arena == saved.active_arena);

    hosted_region = region;
    region = saved.region;
    plan.session = saved.session;
    into_next = saved.into_next;
    into_taken = saved.into_taken;
    refused_wide = saved.refused_wide;
    refused_why = saved.refused_why;
    active_arena = saved.active_arena;
    phase = saved.phase;
    s.wide = saved.wide_phase;
    _ = matmul.swapExactF32(saved.exact_f32);
    suspended_arena = null;
    suspended_depth = 0;
}

/// Begins a planned narrow execution (decode, verify, draft, joined, sample) on the shared D97 arena region.
/// Refused while another execution is suspended (use `beginNarrowOn` with a dedicated `NarrowArena`).
pub fn beginNarrow() Error!void {
    return beginRegion(.narrow, null);
}

/// Begins a planned narrow execution on a dedicated per-model `NarrowArena`.
/// Safe while another execution is suspended provided `target != suspended_arena`.
pub fn beginNarrowOn(target: *NarrowArena) Error!void {
    return beginRegion(.narrow, target);
}

/// Ends a planned narrow execution; refuses with `PlanEscape` if any store of it remains alive.
pub fn endNarrow() Error!void {
    return endRegion();
}

/// Aborts a planned narrow execution; any live stores become escaped.
pub fn abortNarrow() void {
    abortRegion();
}

/// Begins a planned wide execution (prefill chunk, vision encode) on the shared D97 arena region.
/// Always refused while another execution is suspended.
pub fn beginWide() Error!void {
    return beginRegion(.wide, null);
}

/// Ends a planned wide execution; refuses with `PlanEscape` if any store of it remains alive.
pub fn endWide() Error!void {
    return endRegion();
}

/// Aborts a planned wide execution; any live stores become escaped.
pub fn abortWide() void {
    abortRegion();
}

fn beginRegion(mode: plan.Mode, target: ?*NarrowArena) Error!void {
    std.debug.assert(mode == .narrow or mode == .wide);
    if (plan.session.mode != .off) return refusing("an execution begun inside a recording or another execution", error.TensorUnsupported);
    if (into_next != null) return refusing("an execution begun with an `into` armed", error.TensorUnsupported);
    if (suspended_depth > 0) {
        if (mode == .wide) return refusing("a wide execution while another execution is suspended", error.TensorUnsupported);
        const na = target orelse return refusing("a narrow execution without a dedicated NarrowArena while suspended", error.TensorUnsupported);
        if (na == suspended_arena) return refusing("re-entering the suspended arena", error.TensorUnsupported);
    }
    const s = try st();
    const ar: *Arena = if (target) |na| na else &(arena orelse return refusing("an execution with no arena made", error.TensorUnsupported));
    region.fit.gaps.clearRetainingCapacity();
    region.fit.top = 0;
    region.fit.top_mark = 0;
    region.fit.top_mark_lo = 0;
    region.fit.top_mark_hi = 0;
    region.fit.cold_lo = std.math.maxInt(u64);
    region.fit.recycle_lo = 0;
    region.fit.untouch_lo = std.math.maxInt(u64);
    region.fit.high = 0;
    region.host_asked = 0;
    region.begin = markNow(s);
    region.host_replicas_used = 0;
    ar.executions += 1;
    if (ar.scratch_rdma_seq > s.gpu_waited_rdma) {
        s.pass_wait_rdma = @max(s.pass_wait_rdma, ar.scratch_rdma_seq);
    }
    if (s.rdma_pending_src_rdma_seq > s.gpu_waited_rdma) {
        s.pass_wait_rdma = @max(s.pass_wait_rdma, s.rdma_pending_src_rdma_seq);
    }
    if (ar.escaped == 0 and ar.host_top > 0) {
        if (mode == .wide) {
            ar.host_replica = (ar.host_replica + 1) % ar.layout.replicas;
            ar.host_top = 0;
        } else if (ar.ring_seq[ar.host_replica] <= s.done and (ar.ring_rdma_seq[ar.host_replica] == 0 or rdma_sync == null or ar.ring_rdma_seq[ar.host_replica] <= rdmaDoneCached())) {
            ar.host_top = 0;
        }
    }
    refused_wide = null;
    active_arena = ar;
    plan.session = .{ .mode = mode };
    if (mode == .narrow) s.stats.executions += 1 else s.stats.wide_executions += 1;
}

fn endRegion() Error!void {
    const ar = active_arena.?;
    const alive = ar.live.items.len;
    leaveRegion(ar);
    if (alive > 0) return refusing("an execution ended with a store of it still alive", error.PlanEscape);
}

fn abortRegion() void {
    const ar = active_arena orelse return;
    leaveRegion(ar);
}

fn leaveRegion(ar: *Arena) void {
    const s = &state.?;
    const was_wide = plan.session.mode == .wide;
    if (comptime builtin.is_test) arena_check.ended(s, ar);
    if (was_wide) {
        const high = region.fit.high;
        s.stats.wide_high = @max(s.stats.wide_high, high);
        s.stats.wide_last_high = high;
    }
    if (region.host_replicas_used != 0) {
        const end_seq = if (s.pass != null) s.seq else s.seq - 1;
        for (0..ar.layout.replicas) |rep| {
            if ((region.host_replicas_used & (@as(u8, 1) << @intCast(rep))) != 0) {
                ar.ring_seq[rep] = @max(ar.ring_seq[rep], end_seq);
                ar.ring_rdma_seq[rep] = @max(ar.ring_rdma_seq[rep], s.rdma_seq_submitted);
            }
        }
    }
    if (s.rdma_pending_src_rdma_seq > s.gpu_waited_rdma) {
        ar.scratch_rdma_seq = @max(ar.scratch_rdma_seq, s.rdma_pending_src_rdma_seq);
    }
    for (ar.live.items) |store| store.escaped = true;
    ar.escaped += @intCast(ar.live.items.len);
    ar.live.clearRetainingCapacity();
    active_arena = null;
    plan.session = .{};
    into_next = null;
    into_taken = null;
}

fn arenaStore(len: usize, for_host: bool) Error!*Store {
    const s = &state.?;
    const ar = active_arena.?;
    const aligned = std.mem.alignForward(u64, @max(len, 1), ar.layout.alignment);
    const place_len = if (for_host) aligned else aligned + (if (comptime builtin.is_test) ar.layout.guard else 0);
    var at: u64 = undefined;
    var after: u64 = region.begin;
    var gap_mark: u64 = 0;
    if (for_host) {
        if (region.host_asked + place_len > ar.layout.h) {
            if (refused_wide == null) refused_wide = .{ .asked = region.host_asked + place_len, .room = ar.layout.h, .host = true };
            return refusing("an execution's host asks past the region the load holds", error.WideFull);
        }
        if (ar.host_top + place_len > ar.layout.h) {
            const cur_rep = ar.host_replica;
            if ((region.host_replicas_used & (@as(u8, 1) << @intCast(cur_rep))) != 0) {
                ar.ring_seq[cur_rep] = @max(ar.ring_seq[cur_rep], if (s.pass != null) s.seq else s.seq - 1);
                ar.ring_rdma_seq[cur_rep] = @max(ar.ring_rdma_seq[cur_rep], s.rdma_seq_submitted);
            }
            const next_rep: u32 = (cur_rep + 1) % ar.layout.replicas;
            const next_base = next_rep * ar.layout.h;
            var next_top: u64 = 0;
            for (ar.live.items) |live_store| switch (live_store.origin) {
                .arena => |a| if (a.host and a.at >= next_base and a.at < next_base + ar.layout.h) {
                    next_top = @max(next_top, a.at - next_base + a.len);
                },
                else => {},
            };
            if (next_top + place_len > ar.layout.h) {
                if (refused_wide == null) refused_wide = .{ .asked = next_top + place_len, .room = ar.layout.h, .host = true };
                return refusing("an execution's host asks past the region the load holds", error.WideFull);
            }
            const seq = ar.ring_seq[next_rep];
            if (seq > s.done) try waitFor(s, seq);
            const rseq = ar.ring_rdma_seq[next_rep];
            if (rseq > 0) if (rdma_sync) |rs| try rs.wait_fn(rs.ctx, rseq);
            ar.host_replica = next_rep;
            ar.host_top = next_top;
        } else if (ar.host_top == 0 and (region.host_replicas_used & (@as(u8, 1) << @intCast(ar.host_replica))) == 0) {
            const seq = ar.ring_seq[ar.host_replica];
            if (seq > s.done) try waitFor(s, seq);
            const rseq = ar.ring_rdma_seq[ar.host_replica];
            if (rseq > 0) if (rdma_sync) |rs| try rs.wait_fn(rs.ctx, rseq);
        }
        at = ar.host_replica * ar.layout.h + ar.host_top;
    } else {
        const cap = if (ar.tail_leased) ar.layout.g else (ar.layout.keep orelse ar.layout.g);
        const band_limit = std.mem.alignBackward(u64, cap / 8, ar.layout.alignment);
        const small_limit = @min(@as(u64, 4 << 20), band_limit);
        const prev_high = region.fit.high;
        const prev_top_mark = region.fit.top_mark;
        const prev_top_mark_lo = region.fit.top_mark_lo;
        const prev_top_mark_hi = region.fit.top_mark_hi;
        const prev_cold_lo = region.fit.cold_lo;
        const prev_recycle_lo = region.fit.recycle_lo;
        const prev_untouch_lo = region.fit.untouch_lo;
        const got = if (plan.session.mode == .narrow)
            (region.fit.takePreferColdBand(gpa, place_len, (s.seq << 32) | 1, cap, small_limit, band_limit) catch return error.OutOfMemory)
        else
            region.fit.take(place_len);
        if (got.at + place_len > cap) {
            region.fit.give(gpa, got.at, got.at + place_len, got.mark) catch {};
            region.fit.high = prev_high;
            region.fit.top_mark = prev_top_mark;
            region.fit.top_mark_lo = prev_top_mark_lo;
            region.fit.top_mark_hi = prev_top_mark_hi;
            region.fit.cold_lo = prev_cold_lo;
            region.fit.recycle_lo = prev_recycle_lo;
            region.fit.untouch_lo = prev_untouch_lo;
            if (!ar.tail_leased and ar.layout.keep != null and got.at + place_len <= ar.layout.g)
                return refusing("an execution's scratch past Layout.keep without the tail lease", error.PlanNeedsLease);
            if (refused_wide == null) refused_wide = .{ .asked = got.at + place_len, .room = cap, .host = false };
            return refusing("an execution's scratch past the region the load holds", error.WideFull);
        }
        at = ar.layout.h * ar.layout.replicas + got.at;
        gap_mark = got.mark;
        after = @max(after, got.mark);
    }
    errdefer if (!for_host) {
        region.fit.give(gpa, at - ar.layout.h * ar.layout.replicas, at - ar.layout.h * ar.layout.replicas + place_len, after) catch {};
    };
    try ar.live.ensureUnusedCapacity(gpa, 1);
    const store = ar.spare.pop() orelse (gpa.create(Store) catch return error.OutOfMemory);
    errdefer ar.spare.append(gpa, store) catch gpa.destroy(store);
    store.* = .{ .buffer = ar.buffer, .at = at, .ptr = ar.base + at, .len = len, .origin = .{ .arena = .{ .owner = ar, .at = at, .len = place_len, .host = for_host } } };
    const floor: u32 = @truncate(after);
    if (after >> 32 == s.seq and floor > 0) {
        store.lev_seq = s.seq;
        store.lev_read = floor;
        store.lev_write = floor;
        store.lev_whole = floor;
        s.stats.arena_floors += 1;
    }
    if (!for_host) {
        if (ar.scratch_rdma_seq > s.gpu_waited_rdma) {
            s.pass_wait_rdma = @max(s.pass_wait_rdma, ar.scratch_rdma_seq);
        }
        if (gap_mark > 0 and (gap_mark >> 32) <= s.rdma_pending_src_seq and s.rdma_pending_src_rdma_seq > s.gpu_waited_rdma) {
            s.pass_wait_rdma = @max(s.pass_wait_rdma, s.rdma_pending_src_rdma_seq);
        }
    }
    if (comptime builtin.is_test) if (!for_host) try arena_check.handOut(s, ar, store, place_len, after);
    if (for_host) {
        ar.host_top += place_len;
        region.host_asked += place_len;
        region.host_replicas_used |= @as(u8, 1) << @intCast(ar.host_replica);
    }
    store.live_at = @intCast(ar.live.items.len);
    ar.live.appendAssumeCapacity(store);
    if (plan.session.mode == .narrow) s.stats.arena_asks += 1 else s.stats.wide_asks += 1;
    return store;
}

/// TEST-ONLY, the arena's `poison`: with `byte` set, a place is handed out over `byte` once every pass before it has run,
/// and its guard (`Layout.guard`) holds a canary. A canary found changed when its bytes are next handed out,
/// or when its execution ends, counts in `hits`: a kernel wrote past its output. Compiled only under test.
pub const arena_check = struct {
    pub var byte: ?u8 = null;
    pub var hits: u64 = 0;
    /// Places handed out unpoisoned: a tenant before them is still in the open pass, which an op may be encoding.
    pub var skipped: u64 = 0;
    const canary: u8 = 0xA5;
    /// A guard's bytes in `ar`, and its store while that is alive.
    const Guard = struct { ar: *const Arena, lo: u64, hi: u64, store: ?*const Store };
    var guards: std.ArrayList(Guard) = .empty;

    fn handOut(s: *State, ar: *Arena, store: *const Store, place_bytes: u64, after: u64) Error!void {
        const b = byte orelse return;
        const lo = store.at;
        const hi = lo + place_bytes;
        // An op may ask for scratch with its pass open: only passes already handed over are waited for, never that one,
        // so a place whose last tenant ran in the open pass goes unpoisoned. A mark at level 0 names no dispatch at all.
        const ran = after >> 32 < s.seq or @as(u32, @truncate(after)) == 0;
        if (ran and s.flying.items.len > 0) try waitFor(s, s.seq - 1);
        const pending_rdma = @max(s.rdma_pending_src_rdma_seq, ar.scratch_rdma_seq);
        if (ran and pending_rdma > 0) if (rdma_sync) |rs| try rs.wait_fn(rs.ctx, pending_rdma);
        var i: usize = 0;
        while (i < guards.items.len) {
            const g = guards.items[i];
            if (g.ar == ar and g.store == null and g.lo < hi and lo < g.hi) {
                if (ran) check(ar, g);
                _ = guards.swapRemove(i);
            } else i += 1;
        }
        if (!ran) {
            skipped += 1;
            return;
        }
        @memset(ar.base[lo..][0..store.len], b);
        @memset(ar.base[lo + store.len .. hi], canary);
        guards.append(gpa, .{ .ar = ar, .lo = lo + store.len, .hi = hi, .store = store }) catch return error.OutOfMemory;
    }

    fn check(ar: *const Arena, g: Guard) void {
        for (ar.base[g.lo..g.hi]) |c| if (c != canary) {
            hits += 1;
            return;
        };
    }

    fn died(store: *const Store) void {
        for (guards.items) |*g| if (g.store == store) {
            g.store = null;
        };
    }

    fn purge(ar: *const Arena) void {
        var i: usize = 0;
        while (i < guards.items.len) {
            if (guards.items[i].ar == ar) {
                _ = guards.swapRemove(i);
            } else i += 1;
        }
    }

    fn ended(s: *State, ar: *const Arena) void {
        if (byte == null) {
            purge(ar);
            return;
        }
        syncState(s) catch {};
        var i: usize = 0;
        while (i < guards.items.len) {
            const g = guards.items[i];
            if (g.ar == ar) {
                check(ar, g);
                _ = guards.swapRemove(i);
            } else i += 1;
        }
    }
};

fn dropArenaStore(store: *Store, ar: *Arena, at: u64, len: u64, host: bool) void {
    if (comptime builtin.is_test) if (!host) arena_check.died(store);
    if (store.escaped) {
        ar.escaped -= 1;
    } else {
        std.debug.assert(active_arena == ar);
        if (!host) region.fit.give(gpa, at - ar.layout.h * ar.layout.replicas, at - ar.layout.h * ar.layout.replicas + len, markOf(store)) catch {};
        const last = ar.live.pop().?;
        if (last != store) {
            ar.live.items[store.live_at] = last;
            last.live_at = store.live_at;
        }
    }
    ar.spare.append(gpa, store) catch {
        const s = &state.?;
        if (store.seq > s.done) waitFor(s, store.seq) catch {};
        _ = s.writers.remove(store);
        gpa.destroy(store);
    };
}

/// `fresh` over a buffer no pass has yet to run over: the host may write it at once.
pub fn freshHost(dtype: Dtype, shape: []const c_int) Error!*Tensor {
    const t = try freshFor(dtype, shape, true);
    t.store.known_zero = false;
    return t;
}

/// MLX's `array(value, dtype)` for a float dtype: the value through float, rounded to the dtype on the host.
pub fn scalar(value: f64, dtype: Dtype) Error!*Tensor {
    const f: f32 = @floatCast(value);
    return switch (dtype) {
        .float32 => fromHost(std.mem.asBytes(&f), dtype, &.{}),
        .float16 => fromHost(std.mem.asBytes(&@as(f16, @floatCast(f))), dtype, &.{}),
        .bfloat16 => blk: {
            const bits: u32 = @bitCast(f);
            const rounded: u16 = if (std.math.isNan(f)) 0x7FC0 else @intCast((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
            break :blk fromHost(std.mem.asBytes(&rounded), dtype, &.{});
        },
        else => refusing("a host scalar of a dtype that is not float", error.TensorDtype),
    };
}

/// Words of the counter page (`counterPage`): the first `counter_words` are counters, the rest a counted launch's
/// scratch.
pub const counter_page_words = 8192;
pub const counter_words = 256;

/// A handle on the engine's counter page, u32 [counter_page_words], zero when Metal makes it and held for the process.
/// Only a counted launch binds it (`kernel.launchCounted`), and each leaves the counters zero when it ends.
pub fn counterPage() Error!*Tensor {
    const s = try st();
    if (s.counters == null) {
        const t = try box();
        errdefer unbox(t);
        try setShape(t, &.{counter_page_words});
        t.dtype = .uint32;
        t.offset = 0;
        const buffer = try s.dev.alloc(counter_page_words * 4);
        errdefer buffer.release();
        const store = gpa.create(Store) catch return error.OutOfMemory;
        store.* = .{ .buffer = buffer, .at = 0, .ptr = buffer.bytes().ptr, .len = counter_page_words * 4, .origin = .held };
        t.store = store;
        s.counters = t;
    }
    return share(s.counters.?);
}

/// A tensor holding a copy of `bytes`.
pub fn fromHost(bytes: []const u8, dtype: Dtype, shape: []const c_int) Error!*Tensor {
    const t = try freshFor(dtype, shape, true);
    errdefer release(t);
    t.store.known_zero = false;
    if (t.nbytes() != bytes.len) return error.TensorShape;
    @memcpy(t.store.ptr[0..bytes.len], bytes);
    return t;
}

/// A tensor over `ptr`, page-aligned memory its maker mapped and filled: no copy, and the pages are wired once, under
/// a buffer of ours. `release(payload)` runs once the tensor is released and the last pass that binds it has run.
pub fn wrapMapped(ptr: [*]u8, dtype: Dtype, shape: []const c_int, payload: ?*anyopaque, release_fn: MappedRelease) Error!*Tensor {
    return wrapMappedInner(ptr, dtype, shape, payload, release_fn, false);
}

/// Like `wrapMapped`, for pages already owned and accounted for under another Metal buffer (such as the static arena's
/// mapped tail). Records the duplicate `MTLBuffer.allocatedSize()` in `aliasedMappedTotal()` instead of `mapped_bytes`
/// so `gpu_mem.activeBytes()`, `gpu_mem.peakBytes()`, and `static_bill.Before.pipelinesSince()` do not double-count.
pub fn wrapMappedAliased(ptr: [*]u8, dtype: Dtype, shape: []const c_int, payload: ?*anyopaque, release_fn: MappedRelease) Error!*Tensor {
    return wrapMappedInner(ptr, dtype, shape, payload, release_fn, true);
}

fn wrapMappedInner(ptr: [*]u8, dtype: Dtype, shape: []const c_int, payload: ?*anyopaque, release_fn: MappedRelease, aliased: bool) Error!*Tensor {
    const s = try st();
    const t = try box();
    errdefer unbox(t);
    try setShape(t, shape);
    t.dtype = dtype;
    t.offset = 0;
    const nbytes = std.math.mul(usize, t.size(), itemSize(dtype)) catch return error.TensorShape;
    const len = @max(nbytes, 1);
    const store = gpa.create(Store) catch return error.OutOfMemory;
    errdefer gpa.destroy(store);
    const buffer = try (try metal.device()).wrap(ptr, len);
    const aliased_metal: ?u64 = if (aliased) @as(u64, @intCast(buffer.allocatedSize())) else null;
    store.* = .{ .buffer = buffer, .at = 0, .ptr = ptr, .len = len, .origin = .{ .mapped = .{
        .payload = payload,
        .release = release_fn,
        .aliased_metal = aliased_metal,
    } } };
    t.store = store;
    if (aliased_metal) |aliased_bytes| {
        s.stats.aliased_mapped_bytes += aliased_bytes;
        aliased_mapped_total.store(s.stats.aliased_mapped_bytes, .monotonic);
    } else {
        s.stats.mapped_bytes += len;
        mapped_total.store(s.stats.mapped_bytes, .monotonic);
    }
    return t;
}

/// `wrapMapped` for a state owner's buffer (a request's `Media`): written in place by an op while it is sole, as the
/// pool's are.
pub fn wrapOwned(ptr: [*]u8, dtype: Dtype, shape: []const c_int, payload: ?*anyopaque, release_fn: MappedRelease) Error!*Tensor {
    const t = try wrapMapped(ptr, dtype, shape, payload, release_fn);
    t.store.origin.mapped.owned = true;
    return t;
}

/// Wraps a page-aligned mapping (`ptr[0..len]`) ONCE as a shared `MappedSlab` holding one `metal.Buffer`.
/// Caller owns the initial ref (`refs = 1`) and releases it with `releaseMappedSlab` once sub-allocations are done.
pub fn createMappedSlab(ptr: [*]u8, len: usize, payload: ?*anyopaque, release_fn: MappedRelease) Error!*MappedSlab {
    if (len == 0) return error.TensorShape;
    const s = try st();
    const buffer = try (try metal.device()).wrap(ptr, len);
    const slab = gpa.create(MappedSlab) catch {
        buffer.release();
        return error.OutOfMemory;
    };
    slab.* = .{
        .buffer = buffer,
        .ptr = ptr,
        .len = len,
        .payload = payload,
        .release_fn = release_fn,
    };
    s.stats.mapped_bytes += len;
    mapped_total.store(s.stats.mapped_bytes, .monotonic);
    return slab;
}

/// Drops one reference on `slab`; when the last reference dies (after every GPU pass binding any tensor
/// in `slab` has completed), releases its single `metal.Buffer`, subtracts `mapped_bytes`, and invokes `release_fn`.
pub fn releaseMappedSlab(slab: *MappedSlab) void {
    if (slab.refs.fetchSub(1, .acq_rel) != 1) return;
    slab.buffer.release();
    if (state) |*s| {
        s.stats.mapped_bytes -= slab.len;
        mapped_total.store(s.stats.mapped_bytes, .monotonic);
    }
    const payload = slab.payload;
    const release_fn = slab.release_fn;
    gpa.destroy(slab);
    release_fn(payload);
}

/// A tensor over `[offset .. offset + nbytes]` inside an existing `MappedSlab`: shares `slab`'s single
/// `metal.Buffer` via `Store.at = offset` (`Tensor.offset == 0`) and retains one slab ref until freed.
pub fn wrapMappedSlice(slab: *MappedSlab, offset: usize, dtype: Dtype, shape: []const c_int) Error!*Tensor {
    _ = try st();
    const t = try box();
    errdefer unbox(t);
    try setShape(t, shape);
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
        .origin = .{ .mapped = .{ .payload = slab.payload, .release = slab.release_fn, .slab = slab } },
    };
    t.store = store;
    return t;
}

/// Moves the pool buffer under `t` into the mapping at `ptr` (`len` bytes, at least the store's), which the engine
/// wraps as `wrapMapped` would: every tensor on the store reads the mapping from here on, and the pool takes its buffer
/// back. For a weight a load built with an op, which would otherwise sit in the pool under every forward's cap.
pub fn moveToMapped(t: *Tensor, ptr: [*]u8, len: usize, payload: ?*anyopaque, release_fn: MappedRelease) Error!void {
    return moveToMappedInner(t, ptr, len, payload, release_fn, false);
}

/// Like `moveToMapped`, assuming the caller already called `core.sync()` after all GPU ops producing `t`.
pub fn moveToMappedSynced(t: *Tensor, ptr: [*]u8, len: usize, payload: ?*anyopaque, release_fn: MappedRelease) Error!void {
    return moveToMappedInner(t, ptr, len, payload, release_fn, true);
}

fn moveToMappedInner(t: *Tensor, ptr: [*]u8, len: usize, payload: ?*anyopaque, release_fn: MappedRelease, already_synced: bool) Error!void {
    const s = try st();
    if (!t.live) return refusing("a move into a mapping of a released tensor", error.TensorUnsupported);
    const store = t.store;
    if (store.origin != .pool) return refusing("a move into a mapping of a tensor not in the pool", error.TensorUnsupported);
    if (t.twin.ctx != null or store.lent.load(.acquire) != 0 or t.pending != null) return refusing("a move into a mapping of a tensor lent to MLX or with a write pending", error.TensorUnsupported);
    // Pairs with `twinGone`'s release store of `returned_count` before `store.lent.fetchSub(1, .release)`:
    // once `store.lent == 0` is observed, `takeBack()` is guaranteed to drain any already-queued return of `store`.
    takeBack();
    if (len < store.len) return refusing("a move into a mapping smaller than the tensor's store", error.TensorUnsupported);
    if (!already_synced or store.seq > s.done) try syncState(s);
    @memcpy(ptr[0..store.len], store.ptr[0..store.len]);
    const buffer = try (try metal.device()).wrap(ptr, len);
    const old = gpa.create(Store) catch {
        buffer.release();
        return error.OutOfMemory;
    };
    old.* = store.*;
    old.refs = 1;
    old.lent = .init(0);
    if (peakTraceOn()) _ = peak_live.remove(@intFromPtr(store));
    store.* = .{ .buffer = buffer, .at = 0, .ptr = ptr, .len = len, .refs = store.refs, .origin = .{ .mapped = .{ .payload = payload, .release = release_fn } } };
    s.stats.mapped_bytes += len;
    mapped_total.store(s.stats.mapped_bytes, .monotonic);
    dropStore(old);
}

/// Like `moveToMapped`, moving `t`'s pool store into `[offset .. offset + store.len]` of `slab`
/// (sharing `slab`'s single `metal.Buffer`). When `already_synced` is true, skips redundant `syncState`
/// unless `t.store` still has in-flight or open-pass GPU work (`store.seq > s.done`).
pub fn moveToMappedSlice(t: *Tensor, slab: *MappedSlab, offset: usize, already_synced: bool) Error!void {
    const s = try st();
    if (!t.live) return refusing("a move into a mapping of a released tensor", error.TensorUnsupported);
    const store = t.store;
    if (store.origin != .pool) return refusing("a move into a mapping of a tensor not in the pool", error.TensorUnsupported);
    if (t.twin.ctx != null or store.lent.load(.acquire) != 0 or t.pending != null) return refusing("a move into a mapping of a tensor lent to MLX or with a write pending", error.TensorUnsupported);
    // Pairs with `twinGone`'s release store of `returned_count` before `store.lent.fetchSub(1, .release)`:
    // once `store.lent == 0` is observed, `takeBack()` is guaranteed to drain any already-queued return of `store`.
    takeBack();
    const end = std.math.add(usize, offset, store.len) catch return refusing("a move into a mapping smaller than the tensor's store", error.TensorUnsupported);
    if (end > slab.len) return refusing("a move into a mapping smaller than the tensor's store", error.TensorUnsupported);
    if (!already_synced or store.seq > s.done) try syncState(s);
    const dst = slab.ptr + offset;
    @memcpy(dst[0..store.len], store.ptr[0..store.len]);
    const old = gpa.create(Store) catch return error.OutOfMemory;
    old.* = store.*;
    old.refs = 1;
    old.lent = .init(0);
    if (peakTraceOn()) _ = peak_live.remove(@intFromPtr(store));
    _ = slab.refs.fetchAdd(1, .monotonic);
    store.* = .{
        .buffer = slab.buffer,
        .at = offset,
        .ptr = dst,
        .len = store.len,
        .refs = store.refs,
        .origin = .{ .mapped = .{ .payload = slab.payload, .release = slab.release_fn, .slab = slab } },
    };
    dropStore(old);
}

/// Another tensor on `base`'s bytes, to be given its own shape, strides and offset.
pub fn share(base: *const Tensor) Error!*Tensor {
    const t = try box();
    t.* = base.*;
    t.twin = .{};
    t.pending = null;
    t.store.refs += 1;
    return t;
}

pub fn release(t: *Tensor) void {
    // A box holds one tensor at a time: released again before it is reused, it would sit in the free list twice and
    // give two owners one tensor, and its store would go back to the pool while in use.
    if (!t.live) {
        double_releases += 1;
        return mlx.latchError("[engine] release: a tensor released twice");
    }
    if (t.twin.ctx != null) _ = mlx.mlx_array_free(t.twin);
    if (t.pending) |p| freePending(p);
    dropStore(t.store);
    unbox(t);
}

// ── MLX memory the engine reads ──

/// A tensor over the memory of an MLX array, evaluated here if it was not; no copy. A pass of ours binds MLX's own
/// Metal buffer, so the memory is wired once. A strided view keeps its strides. The store keeps the array, and
/// with it the buffer, until every pass that binds it has run.
pub fn import(a: mlx.mlx_array) Error!*Tensor {
    // At rest MLX is asked nothing: an array of its own that reaches an op of ours is a model on MLX's work outside
    // its turn, refused by name.
    if (mlx.engine.mlx_at_rest.on.load(.monotonic)) return error.MlxAtRest;
    // An array of no elements has no memory to share: its shape and dtype are all of it.
    const dims = mlx.getShape(a);
    for (dims) |d| if (d == 0) return fresh(mlx.mlx_array_dtype(a), dims);
    if (dryOn()) return refusing("an MLX array met by a dry recording: MLX's work is never dry", error.TensorUnsupported);
    if (plan.session.mode == .narrow) return refusing("an MLX array met by a narrow execution on the arena: MLX's memory is no part of the plan", error.TensorUnsupported);
    const s = try st();
    var available = false;
    try mlx.check(mlx._mlx_array_is_available(&available, a));
    if (!available) try mlx.check(mlx.rawArrayEval(a));
    const ptr: [*]u8 = @constCast(mlx.mlx_array_data_uint8(a) orelse return error.NotEvaluated);
    var raw: ?*anyopaque = null;
    var at: usize = 0;
    try mlx.check(mlx._mlx_array_metal_buffer(&raw, &at, a));
    const dtype = mlx.mlx_array_dtype(a);
    const t = try box();
    errdefer unbox(t);
    try setShape(t, dims);
    const strides = mlx.mlx_array_strides(a);
    for (0..t.ndim) |axis| t.strides[axis] = strides[axis];
    t.dtype = dtype;
    t.offset = 0;
    var kept = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&kept, a));
    errdefer _ = mlx.mlx_array_free(kept);
    const raw_buf = raw orelse return error.NotEvaluated;
    const store = gpa.create(Store) catch return error.OutOfMemory;
    store.* = .{ .buffer = .{ .raw = raw_buf }, .at = at, .ptr = ptr, .len = metal_mlx.span(a) * itemSize(dtype), .origin = .{ .mlx = kept } };
    t.store = store;
    s.stats.imports += 1;
    return t;
}

/// `a` as a tensor the caller releases: ours with one more reference, or an import of an MLX array.
pub fn take(a: mlx.mlx_array) Error!*Tensor {
    // An empty handle is what a maker that failed gave its caller: the op that takes it says so.
    if (a.ctx == null) return error.TensorNull;
    if (isOurs(a)) return share(try ready(a));
    return import(a);
}

/// The tensor behind `a` with its bytes final: a slice update still pending is written first.
pub fn ready(a: mlx.mlx_array) Error!*Tensor {
    const t = of(a);
    // Its box waits for the next tensor, and its store may already be another's.
    if (!t.live) return refusing("a tensor used after its release", error.TensorUnsupported);
    if (t.pending != null) try @import("ops.zig").settle(t);
    return t;
}

/// `t` now owns `from`'s bytes and layout; `from` is gone.
pub fn adopt(t: *Tensor, from: *Tensor) void {
    if (t.twin.ctx != null) {
        _ = mlx.mlx_array_free(t.twin);
        t.twin = .{};
    }
    dropStore(t.store);
    t.store = from.store;
    t.offset = from.offset;
    t.strides = from.strides;
    unbox(from);
}

/// Whether no one else reads `store`'s bytes, so that a write into them changes nothing another holder sees. For
/// bytes MLX made this is MLX's own rule for writing in place: the kept handle is the array's and the buffer's only
/// holder, a command buffer of MLX's still in flight counted.
pub fn sole(store: *const Store) Error!bool {
    if (store.refs != 1) return false;
    switch (store.origin) {
        .pool, .dry, .arena => return true,
        .mlx => |kept| {
            var only = false;
            try mlx.check(mlx._mlx_array_is_donatable(&only, kept));
            return only;
        },
        // A wrapped mapping is its maker's (a weight), never written in place, but a state owner's own.
        .mapped => |mp| return mp.owned,
        .held => return false,
    }
}

pub fn countUpdate(in_place: bool) void {
    const s = &state.?.stats;
    if (in_place) s.updates_in_place += 1 else s.updates_copied += 1;
}

pub fn newPending(update: *Tensor, start: []const c_int, stop: []const c_int) Error!*Pending {
    const p = gpa.create(Pending) catch return error.OutOfMemory;
    p.* = .{ .update = update, .start = @splat(0), .stop = @splat(0) };
    @memcpy(p.start[0..start.len], start);
    @memcpy(p.stop[0..stop.len], stop);
    return p;
}

pub fn freePending(p: *Pending) void {
    release(p.update);
    gpa.destroy(p);
}

// ── Passes ──

/// The first early hand-over of a burst comes after this many dispatches; each one after takes twice as many.
const kick_first = 4;

/// Bytes the open pass may free yet still bind before it is handed over: the pool cannot hand them out again until
/// then, so a pass grown by the kicks' doubling held every buffer it freed. MLX commits a command buffer by bytes too.
pub const pass_freed_cap: u64 = 64 * 1024 * 1024;

/// An execution's passes on the arena (docs/bill_redesign.md#arena): at most `dispatches` in one, since the pool's
/// `pass_freed_cap` no longer cuts them and a pass the kicks' doubling grew would hold every reuse of the arena under a
/// floor; and at most `passes` committed and unfinished, so Metal's memory for command buffers is bounded. Tests set them.
pub var execution_pass_bounds: struct { dispatches: u32 = 512, passes: u32 = 16 } = .{};

/// The most free bytes the pool keeps, MLX's cache limit beside it (`gpu_mem`): past it a freed buffer's size class is
/// released at once, as MLX's cache releases past its own; null keeps every free buffer.
pub var free_cap: ?u64 = null;

/// The open pass, begun now if none is. Work encoded while the GPU has none of ours to run is handed over early,
/// in steps that double, so the GPU starts on a draft or a layer while the host still builds the rest of it. The
/// steps after the first do not wait for the GPU to run dry: a pass handed over behind one that has not started
/// starts as that one ends, where one handed to an idle GPU waits Metal's start latency again. The steps start over
/// at the host's next wait. Never between a dispatch's binds and the dispatch.
pub fn pass() Error!metal.Pass {
    const s = try st();
    if (dryOn()) return .{ .pool = null, .cmd = null, .encoder = null, .rec = &dry_rec };
    if (s.pass) |open| {
        if (kernelProfOn() and s.pass_dispatches > 0 and s.next_in.count() == 0 and s.next_out.count() == 0) {
            s.pass = null;
            try commitPass(s, open);
        } else if (s.pass_dispatches >= s.kick_after and s.next_in.count() == 0 and s.next_out.count() == 0 and (s.burst or gpuIdle(s))) {
            s.pass = null;
            try commitPass(s, open);
            s.kick_after *|= 2;
            s.burst = true;
            s.stats.kicks += 1;
        } else if (s.pass_freed >= pass_freed_cap and s.next_in.count() == 0 and s.next_out.count() == 0) {
            // What it freed goes back to the pool once handed over: a later pass may take it.
            s.pass = null;
            try commitPass(s, open);
            s.stats.freed_kicks += 1;
        } else if (plan.session.mode == .narrow and s.pass_dispatches >= execution_pass_bounds.dispatches and s.next_in.count() == 0 and s.next_out.count() == 0) {
            s.pass = null;
            try commitPass(s, open);
            s.stats.bound_kicks += 1;
        }
    }
    if (s.pass == null) {
        if (s.flying.items.len >= 254) {
            try waitFor(s, s.flying.items[s.flying.items.len - 254].seq);
        }
        s.pass = s.dev.beginConcurrent(&s.rec);
    }
    return s.pass.?;
}

/// Whether every pass handed to the GPU has run.
fn gpuIdle(s: *State) bool {
    return s.flying.items.len == 0 or s.flying.items[s.flying.items.len - 1].cmd.ended();
}

/// Binds the bytes of `t`, which the dispatch being encoded reads, at `index` of the open pass.
pub fn bind(p: metal.Pass, t: *const Tensor, index: usize) void {
    const s = &state.?;
    const g = s.next_in.getOrPut(gpa, t.store) catch @panic("engine: out of memory tracking a pass");
    if (dryOn()) return;
    if (!g.found_existing and kernelProfOn()) s.pass_kernels.read += t.reach();
    bindBuffer(s, p, t, index);
}

fn appendPassMapped(s: *State, ptr: usize, len: usize) void {
    const range: Range = .{ .ptr = ptr, .len = len };
    const n = s.pass_mapped.items.len;
    if (n == 0 or !std.meta.eql(s.pass_mapped.items[n - 1], range))
        s.pass_mapped.append(gpa, range) catch @panic("engine: out of memory tracking a pass");
}

fn bindBuffer(s: *State, p: metal.Pass, t: *const Tensor, index: usize) void {
    if (t.store.origin == .dry or t.store.dry_written) @panic("engine: a real dispatch binds a store a dry recording made or wrote: reset the state it ran on");
    if (t.store.escaped) @panic("engine: a dispatch binds an arena store its execution left alive: its bytes are another execution's");
    if (t.store.rdma_write_seq > s.gpu_waited_rdma) {
        s.pass_wait_rdma = @max(s.pass_wait_rdma, t.store.rdma_write_seq);
    }
    t.store.seq = s.seq;
    s.pass_binds.put(gpa, t.store, {}) catch @panic("engine: out of memory tracking a pass");
    if (t.store.origin == .mapped) {
        appendPassMapped(s, @intFromPtr(t.store.ptr) + t.offset, t.reach());
    } else if (t.store.origin == .arena) {
        const ar = t.store.origin.arena.owner;
        if (ar.layout.keep) |keep| {
            const tail_off = ar.layout.h * ar.layout.replicas + keep;
            const start = t.store.at + t.offset;
            const end = start + t.reach();
            if (end > tail_off) {
                ar.tail_end_seq = @max(ar.tail_end_seq, s.seq);
                if (ar.mapped != null) appendPassMapped(s, @intFromPtr(t.store.ptr) + t.offset, t.reach());
            }
        }
    }
    p.buffer(t.store.buffer, t.store.at + t.offset, index);
}

/// `bind` for bytes the dispatch being encoded writes.
pub fn bindOut(p: metal.Pass, t: *const Tensor, index: usize) void {
    const s = &state.?;
    s.next_in.put(gpa, t.store, {}) catch @panic("engine: out of memory tracking a pass");
    if (dryOn()) return s.next_out.put(gpa, t.store, {}) catch @panic("engine: out of memory tracking a pass");
    bindBuffer(s, p, t, index);
    bindOutTail(s, t);
}

/// `bindOut` for a write that misses every element the dispatches before it write to `t`: it waits for their reads,
/// not their writes, and is not a read itself, so writes to disjoint rows of one plane run together. A reader of `t`
/// after waits for them all.
pub fn bindOutDisjoint(p: metal.Pass, t: *const Tensor, index: usize) void {
    const s = &state.?;
    if (dryOn()) return s.next_out.put(gpa, t.store, {}) catch @panic("engine: out of memory tracking a pass");
    bindBuffer(s, p, t, index);
    bindOutTail(s, t);
}

fn bindOutTail(s: *State, t: *const Tensor) void {
    const g = s.next_out.getOrPut(gpa, t.store) catch @panic("engine: out of memory tracking a pass");
    if (!g.found_existing and kernelProfOn()) s.pass_kernels.write += t.reach();
    s.pass_writes.put(gpa, t.store, {}) catch @panic("engine: out of memory tracking a pass");
}

fn beforeDispatch() void {
    const s = &state.?;
    if (dryOn()) {
        noteDispatch(s);
        var it = s.next_out.keyIterator();
        while (it.next()) |k| if (k.*.origin != .dry and (s.counters == null or k.* != s.counters.?.store)) {
            k.*.dry_written = true;
        };
        s.next_in.clearRetainingCapacity();
        s.next_out.clearRetainingCapacity();
        dry_rec.clear();
        return;
    }
    s.stats.dispatches += 1;
    s.pass_dispatches += 1;
    if (kernelProfOn()) {
        if (s.pass_kernels.n == 0) {
            const trace = std.debug.captureCurrentStackTrace(.{}, &s.pass_kernels.site);
            s.pass_kernels.site_n = @intCast(trace.return_addresses.len);
        }
        s.pass_kernels.add(pipelineName(metal.bound_pipeline));
    }
    if (recordingOn()) noteDispatch(s);
    s.rec.next_level = 2 * dispatchLevel(s);
    s.next_in.clearRetainingCapacity();
    s.next_out.clearRetainingCapacity();
}

fn levOf(store: *const Store, s: *const State) struct { read: u32, write: u32, whole: u32 } {
    if (store.lev_seq != s.seq) return .{ .read = 0, .write = 0, .whole = 0 };
    return .{ .read = store.lev_read, .write = store.lev_write, .whole = store.lev_whole };
}

fn levSet(store: *Store, s: *const State, lev: u32) void {
    if (store.lev_seq != s.seq) {
        store.lev_seq = s.seq;
        store.lev_read = 0;
        store.lev_write = 0;
        store.lev_whole = 0;
    }
    store.lev_read = @max(store.lev_read, lev);
}

fn levSetWrite(store: *Store, s: *const State, lev: u32, whole: bool) void {
    if (store.lev_seq != s.seq) {
        store.lev_seq = s.seq;
        store.lev_read = 0;
        store.lev_write = 0;
        store.lev_whole = 0;
    }
    store.lev_write = if (whole) lev else @max(store.lev_write, lev);
    if (whole) {
        store.lev_whole = lev;
        store.lev_read = 0;
    }
}

/// The level in the open pass of the dispatch whose stores were just bound (`State.rec`), noted for its stores.
fn dispatchLevel(s: *State) u32 {
    var lev: u32 = 0;
    var it = s.next_in.keyIterator();
    while (it.next()) |k| lev = @max(lev, levOf(k.*, s).write);
    it = s.next_out.keyIterator();
    while (it.next()) |k| {
        const l = levOf(k.*, s);
        const after = if (s.next_in.contains(k.*)) l.write else l.whole;
        lev = @max(lev, @max(after, l.read));
    }
    lev += 1;
    s.pass_level_hi = @max(s.pass_level_hi, lev);
    it = s.next_in.keyIterator();
    while (it.next()) |k| {
        if (k.*.origin == .arena) noteArenaLevel(k.*, s.seq, lev);
        if (s.next_out.contains(k.*)) continue;
        levSet(k.*, s, lev);
    }
    it = s.next_out.keyIterator();
    while (it.next()) |k| {
        if (k.*.origin == .arena) noteArenaLevel(k.*, s.seq, lev);
        levSetWrite(k.*, s, lev, s.next_in.contains(k.*));
    }
    return lev;
}

/// Records the dispatch whose buffers were just bound, at its level in the pass.
pub fn dispatch(p: metal.Pass, grid: metal.Size, group: metal.Size) void {
    beforeDispatch();
    if (dryOn()) return;
    p.dispatch(grid, group);
    if (kernelDoubled()) {
        doubledLevel();
        p.dispatch(grid, group);
    }
}

/// A doubled dispatch runs after its first run and before the next level.
fn doubledLevel() void {
    const s = &state.?;
    s.rec.next_level += 1;
}

/// `dispatch` with `grid` in threadgroups.
pub fn dispatchGroups(p: metal.Pass, grid: metal.Size, group: metal.Size) void {
    beforeDispatch();
    if (dryOn()) return;
    p.dispatchGroups(grid, group);
    if (kernelDoubled()) {
        doubledLevel();
        p.dispatchGroups(grid, group);
    }
}

/// Tests set this; otherwise `SUSHI_ENGINE_KERNEL_DOUBLE` decides, read when the engine starts.
pub var kernel_double_hook: ?[]const u8 = null;
var double_env: ?[]const u8 = null;

/// The double switch's text: unset, empty, `0` or `off` is off; otherwise a piece of a pipeline name. A bare number
/// is refused, since it would match every name holding that digit rather than switch the doubling on or off.
fn doubleSwitch(raw: ?[*:0]const u8) error{EnvUnparsed}!?[]const u8 {
    const v = std.mem.span(raw orelse return null);
    if (v.len == 0 or std.mem.eql(u8, v, "0") or std.mem.eql(u8, v, "off")) return null;
    var digits = true;
    for (v) |c| {
        if (!std.ascii.isAlphanumeric(c) and c != '_') return error.EnvUnparsed;
        digits = digits and std.ascii.isDigit(c);
    }
    return if (digits) error.EnvUnparsed else v;
}

/// Whether the dispatch just encoded runs again behind a barrier: its pipeline name holds the switch's text. A
/// forward then pays that kernel twice, so the forward meter's difference is what the kernel costs inside the forward,
/// overlap and all. Its outputs are written twice from the same inputs; a kernel that reads what it writes is off.
fn kernelDoubled() bool {
    const sub = kernel_double_hook orelse double_env orelse return false;
    if (std.mem.indexOf(u8, pipelineName(metal.bound_pipeline), sub) == null) return false;
    state.?.stats.doubled += 1;
    return true;
}

/// Pipelines made since the process began, the time they took, and those made after `sealed`: a model sets it once
/// its load has run every forward a request can, so a later pipeline is a stall inside a request.
pub var pipelines: u64 = 0;
pub var pipeline_ns: u64 = 0;
pub var pipelines_late: u64 = 0;
/// Pipelines a launch took from those a manifest made ahead: no compile, so neither counted above nor late.
pub var pipelines_preloaded: u64 = 0;
pub var sealed: bool = false;
/// Where the inference thread is, for the late line: a caller's own words for the step that may make a pipeline.
pub var late_where: []const u8 = "outside a forward";

/// The pipeline `pipeline`, named `name`, was made since `t0`.
pub fn madePipeline(name: []const u8, t0: u64, pipeline: metal.Pipeline) void {
    const ns = nowNs() - t0;
    nameOf(name, pipeline);
    pipelines += 1;
    pipeline_ns += ns;
    const log = @import("../log.zig");
    if (!sealed) return log.debug("[engine] compiled {s}\n", .{name});
    pipelines_late += 1;
    if (comptime builtin.is_test) noteLate(name);
    log.warn("[engine] compiled inside a request ({d} ms, {s}): {s}\n", .{ ns / std.time.ns_per_ms, late_where, name });
}

/// Tests: a pipeline made after the seal fails the test that made it, by name (`route.leftByTest`), unless the test
/// said it means to make one (`allowLate`, with why) or a live load skipped its warm (`warm_skipped`), so its
/// requests make every pipeline. A served miss is a stall in a request; production warns.
/// Guarded by `late_mu` (pthread mutex: no `Io` needed) because server tests touch these across inference and test
/// threads.
pub const LateUnallowed = struct {
    count: u64,
    first_buf: [96]u8,
    first_len: usize,

    pub fn first(self: *const LateUnallowed) []const u8 {
        return self.first_buf[0..self.first_len];
    }
};

var late_mu: std.c.pthread_mutex_t = .{};
var late_allowed: ?[]const u8 = null;
/// The live loads of a test that sealed with no warm (`ModelConfig.test_skip_warm`), each until it unloads.
var warm_skipped: usize = 0;
var late_unallowed: u64 = 0;
var late_first_buf: [96]u8 = undefined;
var late_first_len: usize = 0;

/// The test that calls this compiles after the seal on purpose, for `why`; the allowance ends with the test.
pub fn allowLate(why: []const u8) void {
    if (comptime !builtin.is_test) return;
    _ = std.c.pthread_mutex_lock(&late_mu);
    defer _ = std.c.pthread_mutex_unlock(&late_mu);
    late_allowed = why;
}

pub fn warmSkipped() void {
    if (comptime !builtin.is_test) return;
    _ = std.c.pthread_mutex_lock(&late_mu);
    defer _ = std.c.pthread_mutex_unlock(&late_mu);
    warm_skipped += 1;
}

pub fn warmSkippedEnd() void {
    if (comptime !builtin.is_test) return;
    _ = std.c.pthread_mutex_lock(&late_mu);
    defer _ = std.c.pthread_mutex_unlock(&late_mu);
    std.debug.assert(warm_skipped > 0);
    warm_skipped -= 1;
}

pub fn warmSkippedLoads() usize {
    if (comptime !builtin.is_test) return 0;
    _ = std.c.pthread_mutex_lock(&late_mu);
    defer _ = std.c.pthread_mutex_unlock(&late_mu);
    return warm_skipped;
}

/// Resets `warm_skipped` down to `kept` if a test leaked warm-skipped loads; returns the leaked count (0 if none).
pub fn takeLeakedWarmSkipped(kept: usize) usize {
    if (comptime !builtin.is_test) return 0;
    _ = std.c.pthread_mutex_lock(&late_mu);
    defer _ = std.c.pthread_mutex_unlock(&late_mu);
    if (warm_skipped <= kept) return 0;
    const leaked = warm_skipped - kept;
    warm_skipped = kept;
    return leaked;
}

/// Tests only: sets `warm_skipped` to an exact value while holding `late_mu` (for restoring unit-test state).
pub fn setWarmSkippedForTest(n: usize) void {
    if (comptime !builtin.is_test) return;
    _ = std.c.pthread_mutex_lock(&late_mu);
    defer _ = std.c.pthread_mutex_unlock(&late_mu);
    warm_skipped = n;
}

/// A pipeline named `name` was made after the seal, in a test process.
pub fn noteLate(name: []const u8) void {
    if (comptime !builtin.is_test) return;
    _ = std.c.pthread_mutex_lock(&late_mu);
    defer _ = std.c.pthread_mutex_unlock(&late_mu);
    late_names.addLocked(name);
    if (late_allowed != null or warm_skipped > 0) return;
    if (late_unallowed == 0) {
        late_first_len = @min(name.len, late_first_buf.len);
        @memcpy(late_first_buf[0..late_first_len], name[0..late_first_len]);
    }
    late_unallowed += 1;
}

/// The late pipelines the test did not allow: an owned copy of their count and first name; the count and the
/// allowance reset atomically under `late_mu`.
pub fn takeLateUnallowed() ?LateUnallowed {
    if (comptime !builtin.is_test) return null;
    _ = std.c.pthread_mutex_lock(&late_mu);
    defer _ = std.c.pthread_mutex_unlock(&late_mu);
    defer late_unallowed = 0;
    defer late_allowed = null;
    if (late_unallowed == 0) return null;
    var out: LateUnallowed = .{ .count = late_unallowed, .first_buf = undefined, .first_len = late_first_len };
    @memcpy(out.first_buf[0..late_first_len], late_first_buf[0..late_first_len]);
    return out;
}

/// The first late pipelines' names in a test process, for a test that finds one to say which.
pub const late_names = struct {
    var buf: [16384]u8 = undefined;
    var len: usize = 0;

    fn addLocked(name: []const u8) void {
        const line = name[0..@min(name.len, 120)];
        if (len + line.len + 1 > buf.len) return;
        @memcpy(buf[len..][0..line.len], line);
        buf[len + line.len] = '\n';
        len += line.len + 1;
    }

    pub const Snapshot = struct {
        buf: [16384]u8,
        len: usize,

        pub fn slice(self: *const Snapshot) []const u8 {
            return self.buf[0..self.len];
        }

        pub fn format(self: Snapshot, w: *std.Io.Writer) std.Io.Writer.Error!void {
            try w.writeAll(self.buf[0..self.len]);
        }
    };

    /// Copies up to `out.len` bytes of the recorded late pipeline names into `out` while holding `late_mu`.
    pub fn copy(out: []u8) []const u8 {
        if (comptime !builtin.is_test) return "";
        _ = std.c.pthread_mutex_lock(&late_mu);
        defer _ = std.c.pthread_mutex_unlock(&late_mu);
        const n = @min(len, out.len);
        @memcpy(out[0..n], buf[0..n]);
        return out[0..n];
    }

    /// An owned value copy of the recorded late pipeline names snapshotted while holding `late_mu`.
    pub fn snapshot() Snapshot {
        var out: Snapshot = .{ .buf = undefined, .len = 0 };
        out.len = copy(&out.buf).len;
        return out;
    }

    pub fn clear() void {
        if (comptime !builtin.is_test) return;
        _ = std.c.pthread_mutex_lock(&late_mu);
        defer _ = std.c.pthread_mutex_unlock(&late_mu);
        len = 0;
    }
};

fn nameOf(name: []const u8, pipeline: metal.Pipeline) void {
    if (gpa.dupe(u8, name)) |owned| pipeline_names.put(gpa, @intFromPtr(pipeline.raw), owned) catch gpa.free(owned) else |_| {}
}

/// `pipeline`, which a manifest made ahead, is first used as `name`.
pub fn preloadedPipeline(name: []const u8, pipeline: metal.Pipeline) void {
    nameOf(name, pipeline);
    pipelines_preloaded += 1;
}

pub fn nowNs() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
}

fn discardOpenPass(s: *State, open: metal.Pass) void {
    open.discard();
    clearHazards(s);
    // The pass never runs, so nothing it bound waits for it: left at this pass, a freed buffer could not leave the pool
    // until a later pass ran, and a request whose first buffer needs that room would be refused for good.
    var binds = s.pass_binds.keyIterator();
    while (binds.next()) |store| if (store.*.seq == s.seq) {
        store.*.seq = s.seq -| 1;
    };
    clearPassBinds(s);
    s.pass_kernels = .{};
    s.pass_dispatches = 0;
    s.pass_level_hi = 0;
    s.pass_freed = 0;
    s.pass_wait_rdma = 0;
    s.pass_rdma_ops = 0;
}

/// Ends the open pass's encoding rules and hands it to the GPU: it waits for the passes that wrote what it binds
/// and marks what it writes.
fn commitPass(s: *State, open: metal.Pass) Error!void {
    return commitPassWithSignal(s, open, null, 0);
}

fn flushRdmaWait(s: *State, open_pass: *metal.Pass) bool {
    var waited_rdma = false;
    if (s.pass_wait_rdma > s.gpu_waited_rdma) {
        if (rdma_sync) |rs| {
            open_pass.ensureEncoder();
            const saved_rec = open_pass.rec;
            open_pass.rec = null;
            open_pass.pipeline(rs.fence_wait);
            open_pass.buffer(rs.rdma_done_buf, 0, 0);
            open_pass.constant(@as(u32, @truncate(s.pass_wait_rdma)), 1);
            open_pass.dispatch(.{ .x = 1 }, .{ .x = 1 });
            open_pass.memoryBarrier();
            open_pass.rec = saved_rec;
            waited_rdma = true;
        }
        s.gpu_waited_rdma = s.pass_wait_rdma;
        if (s.gpu_waited_rdma >= s.rdma_pending_src_rdma_seq) s.rdma_pending_src_rdma_seq = 0;
    }
    s.pass_wait_rdma = 0;
    return waited_rdma;
}

fn encodeRdmaSignal(open_pass: *metal.Pass, rdma_src: ?*const Tensor, rdma_sig: u64, need_barrier: bool) void {
    const rs = rdma_sync orelse return;
    if (rdma_sig == 0) return;
    open_pass.ensureEncoder();
    if (need_barrier) open_pass.memoryBarrier();
    if (use_input_coherent) {
        if (rdma_src) |src| {
            const byte_start = src.store.at + src.offset;
            const word_start = byte_start & ~@as(usize, 3);
            const byte_end = byte_start + src.nbytes();
            const words: u32 = if (byte_end > word_start) @intCast((byte_end - word_start + 3) / 4) else 0;
            if (words > 0) {
                open_pass.pipeline(rs.input_coherent);
                open_pass.buffer(src.store.buffer, word_start, 0);
                open_pass.constant(words, 1);
                open_pass.dispatch(.{ .x = words }, .{ .x = @min(@as(usize, words), 1024) });
                open_pass.memoryBarrier();
            }
        }
    }
    open_pass.pipeline(rs.fence_update);
    open_pass.buffer(rs.gpu_done_buf, 0, 0);
    open_pass.constant(@as(u32, @truncate(rdma_sig)), 1);
    open_pass.dispatch(.{ .x = 1 }, .{ .x = 1 });
}

fn flushPassForRdma(s: *State, open: metal.Pass, rdma_src: *const Tensor, rdma_sig: u64) Error!metal.Pass {
    if (s.pass_rdma_ops == 0 and fill_marks.live.load(.acquire) != 0) try refuseFillingReads(s, open);
    var open_pass = open;
    const waited_rdma = flushRdmaWait(s, &open_pass);
    const had_work = s.rec.cmds.items.len > 0 or waited_rdma;
    s.stats.barriers += open_pass.replay();
    const saved_rec = open_pass.rec;
    open_pass.rec = null;
    encodeRdmaSignal(&open_pass, rdma_src, rdma_sig, had_work);
    open_pass.memoryBarrier();
    open_pass.rec = saved_rec;
    s.pass_rdma_ops += 1;
    return open_pass;
}

fn commitPassWithSignal(s: *State, open: metal.Pass, rdma_src: ?*const Tensor, rdma_sig: u64) Error!void {
    if (s.pass_rdma_ops == 0 and fill_marks.live.load(.acquire) != 0) try refuseFillingReads(s, open);
    errdefer discardOpenPass(s, open);
    // At most `passes` committed and unfinished once this one is: the open pass is not one of them, so no wait commits it.
    // Keep flying command buffers strictly below `newCommandQueueWithMaxCommandBufferCount: 256` across all modes.
    const max_flying_cb: usize = 254;
    const pass_cap = @min(if (rdma_sync != null) @max(execution_pass_bounds.passes, max_flying_cb) else execution_pass_bounds.passes, max_flying_cb);
    if (s.flying.items.len >= max_flying_cb) {
        try waitFor(s, s.flying.items[s.flying.items.len - max_flying_cb].seq);
    } else if (plan.session.mode == .narrow and s.flying.items.len >= pass_cap) {
        try waitFor(s, s.flying.items[s.flying.items.len - pass_cap].seq);
    }
    const fence = try s.dev.fence();
    errdefer fence.release();
    s.writers.ensureUnusedCapacity(gpa, s.pass_writes.count()) catch return error.OutOfMemory;
    s.flying.ensureUnusedCapacity(gpa, 1) catch return error.OutOfMemory;
    var open_pass = open;
    const waited_rdma = flushRdmaWait(s, &open_pass);
    const had_work = s.rec.cmds.items.len > 0 or waited_rdma;
    s.stats.barriers += open_pass.replay();
    open_pass.rec = null;
    encodeRdmaSignal(&open_pass, rdma_src, rdma_sig, had_work);
    clearHazards(s);
    // Each pass also waits for the one before it, so passes finish in the order of their numbers and the event's
    // value says that every pass up to it has run.
    var waited: [16]metal.Fence = undefined;
    var n_waited: usize = 0;
    if (s.flying.items.len > 0) {
        waited[0] = s.flying.items[s.flying.items.len - 1].fence;
        open_pass.waitFence(waited[0]);
        n_waited = 1;
    }
    var binds = s.pass_binds.keyIterator();
    while (binds.next()) |store| {
        const writer = s.writers.get(store.*) orelse continue;
        if (writer.seq <= s.done) continue;
        var seen = false;
        for (waited[0..n_waited]) |w| seen = seen or w.raw == writer.fence.raw;
        if (seen) continue;
        open_pass.waitFence(writer.fence);
        if (n_waited < waited.len) {
            waited[n_waited] = writer.fence;
            n_waited += 1;
        }
    }
    const t0 = nowNs();
    const flying: Flying = .{ .cmd = undefined, .fence = fence, .seq = s.seq };
    const kernels = s.pass_kernels;
    s.pass_kernels = .{};
    var writes = s.pass_writes.keyIterator();
    while (writes.next()) |store| s.writers.putAssumeCapacity(store.*, flying);
    open_pass.updateFence(fence);
    clearPassBinds(s);
    s.flying.appendAssumeCapacity(.{ .cmd = open_pass.commit(), .fence = fence, .seq = s.seq, .phase = phase, .kernels = kernels });
    s.stats.commit_ns += nowNs() - t0;
    s.stats.longest_pass = @max(s.stats.longest_pass, s.pass_dispatches);
    s.seq += 1;
    s.pass_dispatches = 0;
    s.pass_level_hi = 0;
    s.pass_freed = 0;
    s.pass_rdma_ops = 0;
    s.stats.submits += 1;
    s.stats.most_flying = @max(s.stats.most_flying, s.flying.items.len);
}

/// The most dispatches one pass held and the most passes in flight at once since the last take; both start again.
pub fn takePassHighs() struct { longest: u64, flying: u64 } {
    const s = &(state orelse return .{ .longest = 0, .flying = 0 });
    defer {
        s.stats.longest_pass = 0;
        s.stats.most_flying = 0;
    }
    return .{ .longest = s.stats.longest_pass, .flying = s.stats.most_flying };
}

/// A pass that binds bytes a host fill is still writing is dropped unrun: the GPU would read them half written.
fn refuseFillingReads(s: *State, open: metal.Pass) Error!void {
    const marks = fill_marks.snapshot();
    var binds = s.pass_binds.keyIterator();
    const read: Range, const mark: [2]usize = blk: {
        for (s.pass_mapped.items) |range| if (marks.met(range.ptr, range.len)) |m| break :blk .{ range, m };
        // An import is of one MLX array, so its store is the range it reads; a pool buffer is never a host fill's.
        while (binds.next()) |store| if (store.*.origin == .mlx) {
            const range: Range = .{ .ptr = @intFromPtr(store.*.ptr), .len = store.*.len };
            if (marks.met(range.ptr, range.len)) |m| break :blk .{ range, m };
        };
        return;
    };
    refused_fill = .{ .read = read.ptr, .read_len = read.len, .fill = mark[0], .fill_len = mark[1] - mark[0], .dispatches = s.pass_dispatches };
    discardOpenPass(s, open);
    return error.ReadsFillingSlab;
}

fn clearPassBinds(s: *State) void {
    s.pass_binds.clearRetainingCapacity();
    s.pass_writes.clearRetainingCapacity();
    s.pass_mapped.clearRetainingCapacity();
}

fn clearHazards(s: *State) void {
    s.next_in.clearRetainingCapacity();
    s.next_out.clearRetainingCapacity();
}

/// Hands the open pass to the GPU without waiting for it.
pub fn submit() Error!void {
    const s = try st();
    const open = s.pass orelse return;
    s.pass = null;
    try commitPass(s, open);
    s.stats.handovers += 1;
}

/// Hands the open pass to the GPU signaling `gpu_done_buf` at `rdma_seq` after making `src` coherent,
/// and records RDMA read/write watermarks so subsequent GPU passes and host reads synchronize without draining the host thread.
pub fn submitForRdma(src: *const Tensor, dst: *Tensor, rdma_seq: u64) Error!void {
    const s = try st();
    const rs = rdma_sync orelse return submit();
    _ = rs;
    if (s.pass == null) _ = try pass();
    const open = s.pass.?;
    s.pass = null;
    const src_gpu_seq = if (src.store.seq == s.seq or s.pass_binds.contains(src.store)) s.seq else src.store.seq;
    if (rdma_cb_stride > 1 and s.pass_rdma_ops + 1 < rdma_cb_stride and s.pass_dispatches < execution_pass_bounds.dispatches and s.pass_freed < pass_freed_cap) {
        s.pass = try flushPassForRdma(s, open, src, rdma_seq);
    } else {
        try commitPassWithSignal(s, open, src, rdma_seq);
    }
    src.store.rdma_read_seq = @max(src.store.rdma_read_seq, rdma_seq);
    dst.store.rdma_write_seq = @max(dst.store.rdma_write_seq, rdma_seq);
    s.rdma_seq_submitted = @max(s.rdma_seq_submitted, rdma_seq);
    s.rdma_pending_src_seq = @max(s.rdma_pending_src_seq, src_gpu_seq);
    s.rdma_pending_src_rdma_seq = @max(s.rdma_pending_src_rdma_seq, rdma_seq);
    s.stats.handovers += 1;
}

/// Dispatches encoded into the open pass and not yet handed to the GPU.
pub fn openDispatches() u32 {
    const s = &(state orelse return 0);
    return if (s.pass != null) s.pass_dispatches else 0;
}

/// Submits the open pass and waits until the GPU has run everything submitted.
pub fn sync() Error!void {
    return syncState(try st());
}

/// The forward evaluated an array: a recording marks the wait, and an arena execution waits for every pass submitted
/// and gives back its host ring's bytes past the highest host ask still alive (`plan_region`).
pub fn evalPoint() Error!void {
    if (recordingOn()) plan.session.recorder.?.wait() catch return error.OutOfMemory;
    if (!plan.arenaActive()) return;
    try syncState(try st());
    const ar = active_arena.?;
    const base = ar.host_replica * ar.layout.h;
    var cur_top: u64 = 0;
    var live_host_bytes: u64 = 0;
    var live_reps: u8 = 0;
    for (ar.live.items) |store| switch (store.origin) {
        .arena => |a| if (a.host) {
            live_host_bytes += a.len;
            if (ar.layout.h > 0) live_reps |= @as(u8, 1) << @intCast(a.at / ar.layout.h);
            if (a.at >= base and a.at < base + ar.layout.h) {
                cur_top = @max(cur_top, a.at - base + a.len);
            }
        },
        else => {},
    };
    ar.host_top = cur_top;
    region.host_asked = live_host_bytes;
    region.host_replicas_used = live_reps;
}

/// A store over an MLX array that waits for a pass of ours is freed now, its passes waited on. MLX's allocator goes to
/// rest after this, where the free of its array would be a call into MLX outside its turn.
pub fn settleMlxAliases() void {
    const s = &(state orelse return);
    for (s.retired.items) |store| {
        if (store.origin == .mlx) break;
    } else return;
    syncState(s) catch {};
}

/// Ends the open pass and waits for everything submitted; nothing when the engine never ran. A thread that ends
/// with an encoder still open trips a Metal assertion as its autorelease pool drains.
pub fn close() void {
    const s = &(state orelse return);
    syncState(s) catch {};
    metal.commitResident();
    readGpuSpans(s, 0);
}

/// No pass is open and none is running.
pub fn idle() bool {
    const s = &(state orelse return true);
    return s.pass == null and s.flying.items.len == 0;
}

/// A longer pause is the host between forwards (sampling, a request's end), not a pass the GPU waited for.
const gap_limit_s: f64 = 0.05;

/// Reads the times of the finished command buffers in order, stopping at one Metal has not timed yet unless more
/// than `backlog` wait behind it.
fn readGpuSpans(s: *State, backlog: usize) void {
    var n: usize = 0;
    for (s.untimed.items) |done| {
        const span = done.cmd.gpuSpan();
        if ((span[0] <= 0 or span[1] < span[0]) and s.untimed.items.len - n <= backlog) break;
        // An op's time starts where the buffer before it ended: a buffer begun early waits there for its fence.
        const from = @max(span[0], s.gpu_last_end);
        noteGpuSpan(s, span, done.phase);
        if (done.kernels.n > 0 and span[0] > 0 and span[1] >= span[0]) noteKernels(done.kernels, if (span[1] > from) @intFromFloat((span[1] - from) * 1e9) else 0);
        done.cmd.release();
        n += 1;
    }
    s.untimed.replaceRangeAssumeCapacity(0, n, &.{});
}

fn noteGpuSpan(s: *State, span: [2]f64, before: u8) void {
    if (span[0] <= 0 or span[1] < span[0]) {
        s.stats.gpu_untimed += 1;
        s.gpu_last_end = 0;
        return;
    }
    const from = @max(span[0], s.gpu_last_end);
    if (span[1] > from) s.stats.gpu_busy_ns += @intFromFloat((span[1] - from) * 1e9);
    if (s.gpu_last_end > 0 and span[0] > s.gpu_last_end and span[0] - s.gpu_last_end < gap_limit_s) {
        const gap: u64 = @intFromFloat((span[0] - s.gpu_last_end) * 1e9);
        s.stats.gpu_gap_ns += gap;
        const bin: usize = if (gap < 20_000) 0 else if (gap < 100_000) 1 else if (gap < 1_000_000) 2 else 3;
        s.stats.gpu_gap_count[bin] += 1;
        s.stats.gpu_gap_sum[bin] += gap;
        s.stats.gpu_gap_phase[@min(before, phases - 1)] += gap;
    }
    s.gpu_last_end = @max(s.gpu_last_end, span[1]);
}

fn syncState(s: *State) Error!void {
    try waitFor(s, s.seq);
    if (s.rdma_seq_submitted > 0) if (rdma_sync) |rs| try rs.wait_fn(rs.ctx, s.rdma_seq_submitted);
}

/// Waits until pass `upto` and every pass before it have run; the open pass is submitted first when it is one of
/// them. Later passes keep running. Even if committing the open pass fails (e.g. OOM or `ReadsFillingSlab`, which
/// discards the open pass), every already-committed pass up to `upto` is still waited on so callers releasing a
/// buffer on an OOM fallback never free memory still bound by live GPU passes.
fn waitFor(s: *State, upto_in: u64) Error!void {
    var commit_err: ?Error = null;
    if (s.pass) |open| {
        if (upto_in >= s.seq) {
            s.pass = null;
            commitPass(s, open) catch |e| {
                commit_err = e;
            };
        }
    }
    const upto = @min(upto_in, s.seq - 1);
    if (upto <= s.done) {
        if (commit_err) |e| return e;
        return;
    }
    s.stats.waits += 1;
    s.kick_after = kick_first;
    s.burst = false;
    var failed: ?Error = null;
    const t0 = nowNs();
    // Oldest first: the passes behind one that failed may never run, and it is found before they are waited for.
    for (s.flying.items) |f| {
        if (f.seq > upto) break;
        f.cmd.waitDone();
        if (f.cmd.failed()) {
            failed = error.MetalCommand;
            break;
        }
    }
    // A failed pass ends the rest for the caller, not for the GPU: the passes behind it run on, and each still binds
    // its buffers until it ends.
    if (failed != null) {
        if (rdma_sync) |rs| if (s.rdma_seq_submitted > 0) {
            rs.gpu_done_ptr.store(@truncate(s.rdma_seq_submitted), .release);
            rs.rdma_done_ptr.store(@truncate(s.rdma_seq_submitted), .release);
        };
        for (s.flying.items) |f| f.cmd.waitDone();
        if (rdma_sync) |rs| if (s.rdma_seq_submitted > 0) {
            rs.wait_fn(rs.ctx, s.rdma_seq_submitted) catch {};
        };
    }
    // A pass that failed may have stopped a counted launch part way: its counters start again from zero.
    if (failed != null) if (s.counters) |c| @memset(c.store.ptr[0 .. counter_words * 4], 0);
    s.stats.wait_ns += nowNs() - t0;
    s.done = if (failed == null) upto else s.seq - 1;
    // Passes end in the order of their numbers: the ones behind that have ended too are done.
    if (failed == null) for (s.flying.items) |f| {
        if (f.seq <= s.done) continue;
        if (!f.cmd.ended()) break;
        s.done = f.seq;
    };
    var kept: usize = 0;
    for (s.flying.items) |f| {
        if (f.seq > s.done) {
            s.flying.items[kept] = f;
            kept += 1;
            continue;
        }
        if (failed == null and f.cmd.failed()) failed = error.MetalCommand;
        s.untimed.append(gpa, .{ .cmd = f.cmd, .phase = f.phase, .kernels = f.kernels }) catch {
            s.stats.gpu_untimed += 1;
            s.gpu_last_end = 0;
            f.cmd.release();
        };
        f.fence.release();
    }
    s.flying.shrinkRetainingCapacity(kept);
    readGpuSpans(s, 64);
    if (kept == 0) s.writers.clearRetainingCapacity();
    kept = 0;
    for (s.retired.items) |store| {
        if (store.seq > s.done) {
            s.retired.items[kept] = store;
            kept += 1;
        } else {
            if (store.rdma_read_seq > 0) if (rdma_sync) |rs| rs.wait_fn(rs.ctx, store.rdma_read_seq) catch {};
            freeAlias(s, store);
        }
    }
    s.retired.shrinkRetainingCapacity(kept);
    metal.commitResident();
    takeBack();
    if (commit_err) |e| return e;
    if (failed) |e| return e;
}

/// Whether every pass that binds `t`'s bytes has run.
pub fn settled(t: *const Tensor) bool {
    return t.store.seq <= state.?.done;
}

/// `fresh` for a tensor the host fills: its buffer is one no submitted pass still binds.
pub fn freshForHost(dtype: Dtype, shape: []const c_int) Error!*Tensor {
    return freshFor(dtype, shape, true);
}

fn waitRdmaForStore(s: *State, store: *const Store) Error!void {
    const rseq = @max(store.rdma_write_seq, store.rdma_read_seq);
    if (rseq == 0) return;
    const rs = rdma_sync orelse return;
    // When rdma_cb_stride > 1, flushPassForRdma may hold an uncommitted GPU->RDMA fence update in s.pass.
    // Hand it over before blocking on the RDMA worker so wait_fn can observe completion.
    if (s.pass) |open| {
        s.pass = null;
        try commitPass(s, open);
        s.stats.handovers += 1;
    }
    try rs.wait_fn(rs.ctx, rseq);
}

/// `t`'s bytes for the host to read once the pass that last wrote them has run: a queued pass that only reads them
/// may still be running. Row-contiguous tensors only. A host write takes `hostBytes`.
pub fn hostRead(t: *const Tensor) Error![]u8 {
    // In a dry recording this is a wait (`mlx_array_eval`) and reads nothing.
    if (!dryOn() and (t.store.origin == .dry or t.store.dry_written)) return refusing("a host read of a store a dry recording made or wrote: reset the state it ran on", error.DryStore);
    if (t.store.escaped) return refusing("a host read of an arena store its execution left alive", error.PlanEscape);
    if (!t.rowContiguous()) return error.NotRowContiguous;
    const s = try st();
    if (t.store.seq > s.done) {
        if (s.pass != null and s.pass_writes.contains(t.store)) {
            try waitFor(s, s.seq);
        } else if (s.writers.get(t.store)) |w| {
            if (w.seq > s.done) try waitFor(s, w.seq);
        }
    }
    try waitRdmaForStore(s, t.store);
    return (t.store.ptr + t.offset)[0..t.nbytes()];
}

/// Waits only until the submitted pass that last wrote `t` finishes on the GPU, leaving later submitted passes
/// in flight and skipping `evalPoint`.
pub fn waitWritten(t: *const Tensor) Error!void {
    const s = try st();
    if (t.store.seq > s.done) {
        if (s.pass != null and s.pass_writes.contains(t.store)) {
            try waitFor(s, s.seq);
        } else if (s.writers.get(t.store)) |w| {
            if (w.seq > s.done) try waitFor(s, w.seq);
        }
    }
    try waitRdmaForStore(s, t.store);
}

/// `t`'s bytes on the host once every pass that binds them has run, for the host to write. Row-contiguous tensors only.
pub fn hostBytes(t: *const Tensor) Error![]u8 {
    if (!t.rowContiguous()) return error.NotRowContiguous;
    if (dryOn()) {
        if (t.store.origin != .dry or t.store.origin.dry == null) return refusing("a host write in a dry recording into a tensor that is no host ask", error.DryHostWrite);
        return (t.store.ptr + t.offset)[0..t.nbytes()];
    }
    // The host writes only what it filled: arena scratch is reused under the GPU's own order, which no host write follows.
    if (t.store.origin == .arena and !t.store.origin.arena.host) return refusing("a host write into an arena execution's scratch", error.TensorUnsupported);
    if (t.store.escaped) return refusing("a host write into an arena store its execution left alive", error.PlanEscape);
    const s = try st();
    if (t.store.seq > s.done) try waitFor(s, t.store.seq);
    t.store.known_zero = false;
    try waitRdmaForStore(s, t.store);
    return (t.store.ptr + t.offset)[0..t.nbytes()];
}

test "zeros over a buffer new from the device writes nothing, and one over a reused buffer fills it" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const ops = @import("ops.zig");
    try sync();
    // A size class the pool holds no free buffer of once trimmed: the first ask is the device's.
    trim();
    const shape = [_]c_int{ 3, 1 << 20 };
    const bytes: usize = 3 << 20;
    const filled0 = stats().zero_fill_bytes;
    {
        const fresh_zeros = try ops.zeros(&shape, .uint8);
        defer release(fresh_zeros);
        try t.expectEqual(filled0, stats().zero_fill_bytes);
        try t.expect(std.mem.allEqual(u8, try hostBytes(fresh_zeros), 0));
        // What its holder writes goes back to the pool with the buffer.
        @memset(try hostBytes(fresh_zeros), 0xa5);
    }
    const reused = try ops.zeros(&shape, .uint8);
    defer release(reused);
    try t.expectEqual(filled0 + bytes, stats().zero_fill_bytes);
    try t.expect(std.mem.allEqual(u8, try hostBytes(reused), 0));
    // A plain ask of a new buffer that its holder wrote is not zeros to the next `zeros` either.
    trim();
    {
        const plain = try freshForHost(.uint8, &shape);
        defer release(plain);
        @memset(try hostBytes(plain), 0x5a);
    }
    const after_plain = try ops.zeros(&shape, .uint8);
    defer release(after_plain);
    try t.expect(std.mem.allEqual(u8, try hostBytes(after_plain), 0));
    // `fresh` and `ops.reserve` clear `known_zero` defensively so callers cannot misuse `takeZero` on them.
    trim();
    {
        const f = try fresh(.uint8, &.{ 4, 1 << 20 });
        defer release(f);
        try t.expect(!f.store.known_zero);
        const r = try ops.reserve(&.{ 6, 1 << 20 }, .uint8);
        defer release(r);
        try t.expect(!r.store.known_zero);
    }
    // With poison on, a new buffer is poisoned, so it is filled like any other.
    poison.byte = 0x7f;
    defer poison.byte = null;
    release(try ops.zeros(&.{ 5, 1 << 20 }, .uint8));
    trim();
    const filled1 = stats().zero_fill_bytes;
    const poisoned = try ops.zeros(&.{ 5, 1 << 20 }, .uint8);
    defer release(poisoned);
    try t.expectEqual(filled1 + (5 << 20), stats().zero_fill_bytes);
    try t.expect(std.mem.allEqual(u8, try hostBytes(poisoned), 0));
}

test "a long open pass holds no more than it uses plus the bytes it may free before it is handed over" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const ops = @import("ops.zig");
    try sync();
    trim();
    // 8 MB a step, each step's input freed after it: in use stays at two steps while the pass grows.
    const rows = 2048;
    var x = try fresh(.float32, &.{ rows, 1024 });
    @memset(try hostBytes(x), 0);
    const held0 = stats().pool_bytes;
    var step: usize = 0;
    while (step < 400) : (step += 1) {
        const y = try ops.unary(.negative, x);
        release(x);
        x = y;
    }
    defer release(x);
    const in_use = stats().pool_bytes - stats().pool_free;
    try t.expect(stats().pool_bytes - held0 <= in_use + pass_freed_cap + 2 * 8 * 1024 * 1024);
}

test "a pass encodes its dispatches by dependency level: two chains made one after the other run side by side, one barrier between their two levels" {
    _ = metal.device() catch return error.SkipZigTest;
    const ops = @import("ops.zig");
    try sync();
    var x = [2]*Tensor{ try fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4}), try fromHost(std.mem.sliceAsBytes(&[_]f32{ 5, 6, 7, 8 }), .float32, &.{4}) };
    const b0 = stats().barriers;
    // Made A1 A2 B1 B2 in one pass (the first kick comes after 4); encoded A1 B1 | A2 B2, where made order gave 2.
    for (0..2) |c| for (0..2) |_| {
        const y = try ops.binary(.add, x[c], x[c]);
        release(x[c]);
        x[c] = y;
    };
    try sync();
    try std.testing.expectEqual(@as(u64, 1), stats().barriers - b0);
    var got: [2][4]f32 = undefined;
    for (x, &got) |t, *g| {
        g.* = std.mem.bytesAsSlice(f32, try hostRead(t))[0..4].*;
        release(t);
    }
    try std.testing.expectEqualSlices(f32, &.{ 4, 8, 12, 16, 20, 24, 28, 32 }, &@as([8]f32, @bitCast(got)));
}

test "the double switch is off at 0, off or empty, names a kernel by its text, and refuses a number or other characters" {
    for ([_]?[*:0]const u8{ null, "", "0", "off" }) |v| try std.testing.expectEqual(@as(?[]const u8, null), try doubleSwitch(v));
    try std.testing.expectEqualStrings("exl3_k4_gemm", (try doubleSwitch("exl3_k4_gemm")).?);
    try std.testing.expectEqualStrings("k4", (try doubleSwitch("k4")).?);
    for ([_][*:0]const u8{ "1", "00", "gemm,rms", "rms ", "gemm*" }) |v| try std.testing.expectError(error.EnvUnparsed, doubleSwitch(v));
}

test "a trim waits for the oldest pass whose end frees enough, not for every pass in flight" {
    const t = std.testing;
    // Free buffers as (the last pass that binds each, its bytes), in no order.
    var pending = [_][2]u64{ .{ 7, 200 }, .{ 3, 50 }, .{ 5, 100 }, .{ 3, 25 } };
    try t.expectEqual(@as(?u64, 3), passFreeing(&pending, 1000, 925));
    try t.expectEqual(@as(?u64, 5), passFreeing(&pending, 1000, 850));
    try t.expectEqual(@as(?u64, 7), passFreeing(&pending, 1000, 625));
    try t.expectEqual(@as(?u64, null), passFreeing(&pending, 1000, 600));
    try t.expectEqual(@as(?u64, null), passFreeing(pending[0..0], 1000, 900));
}

test "the pool keeps no more free bytes than its free cap, as MLX's cache keeps no more than its limit" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    try sync();
    trim();
    const was = free_cap;
    defer free_cap = was;
    free_cap = 32 * 1024 * 1024;
    // Buffers of eleven size classes, each freed once no pass binds it: none is asked for again.
    var mb: usize = 1;
    while (mb <= 1024) : (mb *= 2) {
        const a = try fresh(.uint8, &.{@intCast(mb * 1024 * 1024 / 4 * 3)});
        release(a);
        try t.expect(stats().pool_free <= free_cap.?);
    }
}

test "a fresh tensor comes from the pool and goes back to it" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const a = try fresh(.float32, &.{ 3, 5 });
    try t.expectEqual(@as(usize, 15), a.size());
    try t.expectEqual(@as(usize, 60), a.nbytes());
    try t.expectEqualSlices(usize, &.{ 5, 1 }, a.strides[0..2]);
    try t.expect(a.rowContiguous());
    const first = a.store;
    const pooled = stats().pool_bytes;
    release(a);
    const b = try fresh(.uint8, &.{100});
    defer release(b);
    try t.expectEqual(first, b.store);
    try t.expectEqual(pooled, stats().pool_bytes);
}

test "a tensor used after its release is refused by name, before its box or store is reused" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const a = try fresh(.uint8, &.{100});
    const h = handle(a);
    release(a);
    try t.expectError(error.TensorUnsupported, take(h));
    try t.expectError(error.TensorUnsupported, ready(h));
    refused_why = null;
}

test "a second release of a tensor is refused by name: its box and its store are given back once" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const a = try fresh(.uint8, &.{100});
    release(a);
    const free_bytes = poolFree();
    const refused = double_releases;
    release(a);
    try t.expectEqual(refused + 1, double_releases);
    try t.expect(mlx.takeErrorIf("released twice"));
    try t.expectEqual(free_bytes, poolFree());
    const b = try fresh(.uint8, &.{100});
    defer release(b);
    const c = try fresh(.uint8, &.{100});
    defer release(c);
    try t.expect(b != c and b.store != c.store);
}

test "the pool's held high-water counts the free buffers it keeps, which the in-use one does not" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const mb = 1 << 20;
    try sync();
    resetPoolPeak(.process);
    try t.expectEqual(poolTotal(), poolHeldPeak(.process));
    const a = try fresh(.uint8, &.{9 * mb + 5});
    release(a);
    // `a` is free but kept: what Metal holds stays at its fullest after the in-use bytes fell back.
    const held = poolTotal();
    const b = try fresh(.uint8, &.{17 * mb + 5});
    release(b);
    try t.expect(poolHeldPeak(.process) >= held + 17 * mb);
    try t.expect(poolHeldPeak(.process) > poolPeak(.process));
    resetPoolPeak(.process);
    try t.expectEqual(poolTotal(), poolHeldPeak(.process));
}

test "the pool's high-waters keep what was in use at its fullest, each from its own reset" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const mb = 1 << 20;
    try sync();
    resetPoolPeak(.process);
    resetPoolPeak(.phase);
    const in_use = poolTotal() - poolFree();
    try t.expectEqual(in_use, poolPeak(.process));
    const a = try fresh(.uint8, &.{9 * mb + 5});
    const full = poolTotal() - poolFree();
    try t.expect(full >= in_use + 9 * mb);
    release(a);
    try t.expectEqual(full, poolPeak(.process));
    resetPoolPeak(.phase);
    try t.expectEqual(in_use, poolPeak(.phase));
    const b = try fresh(.uint8, &.{3 * mb + 5});
    const part = poolTotal() - poolFree();
    release(b);
    try t.expectEqual(part, poolPeak(.phase));
    try t.expectEqual(full, poolPeak(.process));
}

test "the pool peak trace keeps the tensors in use at the pool's fullest, each with its caller, from the last reset" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const mb = 1 << 20;
    peak_trace_hook = true;
    defer peak_trace_hook = null;
    try sync();
    resetPoolPeak(.process);
    const a = try fresh(.uint8, &.{5 * mb});
    const b = try fresh(.uint8, &.{7 * mb});
    release(b);
    const c = try fresh(.uint8, &.{mb});
    release(c);
    release(a);
    // The fullest was a and b together; c came after b went.
    var sum: u64 = 0;
    for (peakTrace()) |ask| {
        try t.expect(ask.at[0] != 0);
        sum += ask.len;
    }
    try t.expectEqual(@as(usize, 2), peakTrace().len);
    try t.expectEqual(@as(u64, 12 * mb), sum);
    resetPoolPeak(.process);
    try t.expectEqual(@as(usize, 0), peakTrace().len);
}

test "the pool's byte mirrors follow every allocation, return and release, and an emptied pool reads zero" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const mb = 1 << 20;
    try sync();
    trim();
    try t.expectEqual(stats().pool_bytes, poolTotal());
    try t.expectEqual(stats().pool_free, poolFree());
    const in_use = poolTotal() - poolFree();
    const a = try fresh(.uint8, &.{3 * mb + 5});
    const b = try fresh(.uint8, &.{9 * mb + 5});
    try t.expectEqual(stats().pool_bytes, poolTotal());
    try t.expect(poolTotal() - poolFree() >= in_use + 12 * mb);
    release(a);
    release(b);
    try sync();
    try t.expectEqual(stats().pool_free, poolFree());
    try t.expect(poolFree() >= 12 * mb);
    trim();
    try t.expectEqual(@as(u64, 0), poolFree());
    try t.expectEqual(stats().pool_bytes, poolTotal());
    try t.expectEqual(in_use, poolTotal());
}

test "a pool buffer is whole pages and under a sixteenth larger than what was asked" {
    const t = std.testing;
    var len: usize = 1;
    var last: usize = 0;
    while (len < 1 << 34) : (len += len / 7 + 4097) {
        const bytes = classBytes(classOf(len));
        try t.expect(bytes >= len and bytes >= last);
        try t.expectEqual(@as(usize, 0), bytes % page_bytes);
        try t.expect(bytes - len < page_bytes or (bytes - len) * 16 < len);
        // The class of its own size: a returned buffer is found again.
        try t.expectEqual(classOf(len), classOf(bytes));
        last = bytes;
    }
    try t.expectEqual(@as(usize, page_bytes), classBytes(classOf(1)));
    try t.expectEqual(@as(usize, 17 * page_bytes), classBytes(classOf(16 * page_bytes + 1)));
}

test "under a budget the pool gives its free buffers up for a new one, and refuses what does not fit" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const s = try st();
    const was = s.pool_limit;
    defer s.pool_limit = was;
    const mb = 1 << 20;
    // Nothing free to start with, so the free lists hold only what this test returns.
    try sync();
    try budget(0);
    s.pool_limit = null;
    const kept = try fresh(.uint8, &.{3 * mb + 5});
    defer release(kept);
    const a = try fresh(.uint8, &.{5 * mb + 5});
    const b = try fresh(.uint8, &.{7 * mb + 5});
    release(a);
    release(b);
    try sync();
    // The budget counts from the buffers of the tensors in use; the free buffers past it go, the largest first.
    const in_use = stats().pool_bytes - stats().pool_free;
    try budget(6 * mb);
    const held = stats();
    try t.expect(held.pool_bytes <= in_use + 6 * mb);
    try t.expectEqual(@as(usize, 0), s.free[classOf(7 * mb + 5)].items.len);
    try t.expectEqual(@as(usize, 1), s.free[classOf(5 * mb + 5)].items.len);
    // A new size inside the budget takes the room of the free buffer.
    const c = try fresh(.uint8, &.{4 * mb + 5});
    try t.expectEqual(@as(usize, 0), s.free[classOf(5 * mb + 5)].items.len);
    try t.expect(stats().pool_bytes <= in_use + 6 * mb);
    // One past it is refused, and the pool is as it was.
    const before = stats().pool_bytes;
    try t.expectError(error.PoolOverBudget, fresh(.uint8, &.{9 * mb}));
    try t.expectEqual(before, stats().pool_bytes);
    release(c);
}

test "a budget bounds what is made after it, never the size rounding of the tensors in use before it" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const s = try st();
    const was = s.pool_limit;
    defer s.pool_limit = was;
    const mb = 1 << 20;
    try sync();
    trim();
    // A tensor one byte past a size class holds its whole next class: 4 MB more than it asks at 64 MB.
    const held = try fresh(.uint8, &.{64 * mb + 1});
    defer release(held);
    try t.expect(classBytes(classOf(64 * mb + 1)) - (64 * mb + 1) > 3 * mb);
    const want = classBytes(classOf(8 * mb));
    try budget(want);
    const made = try fresh(.uint8, &.{8 * mb});
    release(made);
}

test "under a budget the pool hands the open pass over for the free buffers it binds, rather than refuse" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const ops = @import("ops.zig");
    const s = try st();
    const was = s.pool_limit;
    defer s.pool_limit = was;
    try sync();
    trim();
    const mb = 1 << 20;
    const x = try fresh(.float32, &.{ 2048, 1024 });
    @memset(try hostBytes(x), 0);
    // The open pass binds x, so its buffer, freed, cannot go until that pass is handed over.
    const y = try ops.unary(.negative, x);
    defer release(y);
    release(x);
    try t.expect(s.pass != null);
    const want = classBytes(classOf(7 * mb));
    s.pool_limit = s.stats.pool_bytes - classBytes(classOf(8 * mb)) + want;
    const z = try fresh(.uint8, &.{7 * mb});
    release(z);
    try t.expect(s.stats.pool_bytes <= s.pool_limit.?);
}

test "what is built with the cap lifted stays, and the cap comes back raised by it" {
    const t = std.testing;
    const s = try st();
    const was = s.pool_limit;
    defer s.pool_limit = was;
    const mb = 1 << 20;
    try sync();
    try budget(0);
    try t.expectError(error.PoolOverBudget, fresh(.uint8, &.{3 * mb}));
    const lifted = uncapped();
    const kept = try fresh(.uint8, &.{3 * mb});
    defer release(kept);
    const scratch = try fresh(.uint8, &.{5 * mb});
    release(scratch);
    try sync();
    capped(lifted);
    // The cap is the old one and what stayed: the scratch's buffer went, and nothing more fits.
    try t.expectEqual(lifted.limit.? + classBytes(classOf(3 * mb)), s.pool_limit.?);
    try t.expectEqual(@as(usize, 0), s.free[classOf(5 * mb)].items.len);
    try t.expectError(error.PoolOverBudget, fresh(.uint8, &.{3 * mb}));
}

test "GPU time is the union of the command buffers' spans, and a short pause between two is idle time" {
    const t = std.testing;
    var s: State = .{ .dev = undefined };
    noteGpuSpan(&s, .{ 1.000, 1.002 }, 0);
    noteGpuSpan(&s, .{ 1.003, 1.004 }, 2);
    // A buffer that began before the last one ended adds only what runs past it.
    noteGpuSpan(&s, .{ 1.0035, 1.005 }, 0);
    try t.expectEqual(@as(u64, 4_000_000), (s.stats.gpu_busy_ns + 500) / 1000 * 1000);
    try t.expectEqual(@as(u64, 1_000_000), (s.stats.gpu_gap_ns + 500) / 1000 * 1000);
    try t.expectEqual(s.stats.gpu_gap_ns, s.stats.gpu_gap_phase[2]);
    // The host between forwards is not the GPU waiting for a pass.
    noteGpuSpan(&s, .{ 2.000, 2.001 }, 0);
    try t.expectEqual(@as(u64, 1_000_000), (s.stats.gpu_gap_ns + 500) / 1000 * 1000);
    // A buffer Metal has not timed yet says nothing, and neither does the pause after it.
    noteGpuSpan(&s, .{ 0, 0 }, 0);
    noteGpuSpan(&s, .{ 2.002, 2.003 }, 0);
    try t.expectEqual(@as(u64, 1), s.stats.gpu_untimed);
    try t.expectEqual(@as(u64, 1_000_000), (s.stats.gpu_gap_ns + 500) / 1000 * 1000);
    try t.expectEqual(@as(u64, 6_000_000), (s.stats.gpu_busy_ns + 500) / 1000 * 1000);
}

test "GPU time taken is what ran since the last take" {
    const t = std.testing;
    var s: State = .{ .dev = undefined };
    noteGpuSpan(&s, .{ 1.000, 1.002 }, 0);
    noteGpuSpan(&s, .{ 1.003, 1.004 }, 0);
    const first = takeGpuTime(&s);
    try t.expectEqual(@as(u64, 3_000_000), (first[0] + 500) / 1000 * 1000);
    try t.expectEqual(@as(u64, 1_000_000), (first[1] + 500) / 1000 * 1000);
    try t.expectEqual([2]u64{ 0, 0 }, takeGpuTime(&s));
    noteGpuSpan(&s, .{ 1.006, 1.007 }, 0);
    const second = takeGpuTime(&s);
    try t.expectEqual(@as(u64, 1_000_000), (second[0] + 500) / 1000 * 1000);
    try t.expectEqual(@as(u64, 2_000_000), (second[1] + 500) / 1000 * 1000);
}

test "a tensor handle carries the tag MLX's handles never have" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const a = try fresh(.int32, &.{4});
    defer release(a);
    const h = handle(a);
    try t.expect(isOurs(h));
    try t.expectEqual(a, of(h));
    const real = mlx.mlx_array_new_float(1);
    defer _ = mlx.mlx_array_free(real);
    try t.expect(!isOurs(real));
    try t.expect(!isOurs(mlx.mlx_array_new()));
    try t.expect(isStream(stream()));
}

test "host bytes copied in are the tensor's bytes, and a view shares them" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const data = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const a = try fromHost(std.mem.sliceAsBytes(&data), .float32, &.{ 2, 3 });
    defer release(a);
    const v = try share(a);
    defer release(v);
    try t.expectEqual(@as(u32, 2), a.store.refs);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&data), try hostBytes(v));
    try t.expectError(error.TensorShape, fromHost(std.mem.sliceAsBytes(&data), .float32, &.{ 2, 2 }));
}

fn mlxFloats(vals: []const f32) mlx.mlx_array {
    return mlx.raw.mlx_array_new_data(vals.ptr, &[_]c_int{@intCast(vals.len)}, 1, .float32);
}

test "an MLX array imports fresh each time, and its store can still be written in place" {
    const t = std.testing;
    try mlx.requireGpu();
    const a = mlxFloats(&.{ 1, 2, 3, 4 });
    const before = stats();
    const x = try import(a);
    defer release(x);
    const y = try import(a);
    try t.expect(x.store != y.store);
    try t.expectEqual(before.imports + 2, stats().imports);
    // Only x's store holds the array now: MLX's own rule lets a write go into it.
    release(y);
    _ = mlx.raw.mlx_array_free(a);
    try t.expect(try sole(x.store));
}

/// A test recording: its recorder and, dry, its driver.
const TestRecording = struct {
    recorder: plan.Recorder,
    driver: plan.Driver,

    fn begin(self: *TestRecording, dry: ?Fill) !void {
        self.recorder = plan.Recorder.begin(std.testing.allocator);
        self.driver = .{ .gpa = std.testing.allocator };
        try beginRecording(if (dry) |f| .{ .dry = .{ .driver = &self.driver, .fill = f } } else .real, &self.recorder);
    }

    fn deinit(self: *TestRecording) void {
        self.driver.deinit();
        self.recorder.deinit();
    }
};

/// A forward in small: an op's output read back, then a scratch sized by the bytes read when `steer`.
fn readThenAsk(steer: bool) !void {
    const ops = @import("ops.zig");
    const ones = [_]f32{ 1, 1, 1, 1 };
    const a = try fromHost(std.mem.sliceAsBytes(&ones), .float32, &.{4});
    defer release(a);
    const sum = try ops.binary(.add, a, a);
    defer release(sum);
    const ids = try ops.astype(sum, .uint32);
    defer release(ids);
    const got = std.mem.bytesAsSlice(u32, try hostResult(ids, 8));
    const scratch = try fresh(.float32, &.{@intCast(if (steer) 1 + got[0] else 4)});
    release(scratch);
}

test "a dry recording refuses a host read of its own GPU work by name, and answers a classified one under its fill" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    const ones = [_]f32{ 1, 1, 1 };
    for ([_]Fill{ .zeros, .ramp }) |fill| {
        var r: TestRecording = undefined;
        try r.begin(fill);
        defer r.deinit();
        defer endRecording() catch {};
        const a = try fromHost(std.mem.sliceAsBytes(&ones), .float32, &.{3});
        defer release(a);
        // Bytes the host filled read as they were filled.
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&ones), try readBytes(a));
        const b = try ops.binary(.add, a, a);
        defer release(b);
        try t.expectError(error.DryReadback, readBytes(b));
        const got = std.mem.bytesAsSlice(u32, try hostResult(b, 2));
        try t.expectEqualSlices(u32, if (fill == .zeros) &.{ 0, 0, 0 } else &.{ 1, 0, 1 }, @alignCast(got));
        try t.expectEqual(@as(u32, 2), recordingReadbacks().all);
        try t.expectEqual(@as(u32, 1), recordingReadbacks().results);
        try t.expectError(error.DryHostWrite, hostBytes(b));
    }
}

test "two fills of a dry recording give one trace where a classified readback steers nothing, and part where it steers a size" {
    const t = std.testing;
    try mlx.requireGpu();
    for ([_]bool{ false, true }) |steer| {
        var under: [2]TestRecording = undefined;
        for (&under, [_]Fill{ .zeros, .ramp }) |*r, fill| {
            try r.begin(fill);
            defer endRecording() catch {};
            try readThenAsk(steer);
        }
        defer for (&under) |*r| r.deinit();
        const d = plan.trace_mod.firstDifference(under[0].recorder.view(), under[1].recorder.view());
        const want: ?plan.trace_mod.Difference = if (steer) .{ .what = .asks, .at = 3 } else null;
        try t.expectEqual(want, d);
    }
}

test "a store a dry recording made, or wrote over, is refused by name where the host reads it after" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    const ones = [_]f32{ 1, 2, 3, 4 };
    const nine = [_]f32{9};
    const one = try fromHost(std.mem.sliceAsBytes(&nine), .float32, &.{1});
    defer release(one);
    // A write pending from before the recording, on a store it alone holds: settled dry, it writes over that store.
    const owed = blk: {
        const a = try fromHost(std.mem.sliceAsBytes(&ones), .float32, &.{4});
        defer release(a);
        break :blk try ops.sliceUpdate(a, one, &.{0}, &.{1});
    };
    defer release(owed);
    var r: TestRecording = undefined;
    try r.begin(.zeros);
    defer r.deinit();
    const made = blk: {
        defer endRecording() catch {};
        try ops.settle(owed);
        break :blk try ops.binary(.add, owed, owed);
    };
    defer release(made);
    try t.expectError(error.DryStore, hostRead(made));
    try t.expectError(error.DryStore, hostRead(owed));
    // A store it only read stays the host's to read.
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&nine), try hostRead(one));
}

/// `run` recorded dry and sized with first-fit.
fn planOfTest(run: anytype) !plan.region.Need {
    return planOfTestWith(run, 0);
}

fn planOfTestWith(run: anytype, guard: u64) !plan.region.Need {
    var r: TestRecording = undefined;
    try r.begin(.zeros);
    defer r.deinit();
    {
        defer endRecording() catch {};
        try run.go();
    }
    var tr = try r.recorder.end();
    defer tr.deinit();
    return plan.region.needWithGuard(std.testing.allocator, &tr, 256, guard);
}

fn arenaOfTest(need: plan.region.Need) !void {
    try arenaFor(.{ .g = need.scratch, .h = need.host });
}

/// A forward in small, read out into `out`: `2a^2 + a` of the ramp `a`, with a scratch that dies before a later one is
/// made, so its plan puts both on one place; `keep` leaves the result alive past the forward.
const SmallForward = struct {
    n: c_int,
    out: []f32,
    kept: ?*?*Tensor = null,

    fn go(self: SmallForward) !void {
        const ops = @import("ops.zig");
        var ramp: [64]f32 = undefined;
        for (&ramp, 0..) |*v, i| v.* = @floatFromInt(i);
        const n: usize = @intCast(self.n);
        const a = try fromHost(std.mem.sliceAsBytes(ramp[0..n]), .float32, &.{self.n});
        defer release(a);
        const b = try ops.binary(.add, a, a);
        const c = blk: {
            defer release(b);
            break :blk try ops.binary(.multiply, b, a);
        };
        const d = blk: {
            defer release(c);
            break :blk try ops.binary(.add, c, a);
        };
        const got = std.mem.bytesAsSlice(f32, try hostResult(d, null));
        for (self.out[0..n], got) |*o, v| o.* = v;
        if (self.kept) |k| k.* = d else release(d);
    }
};

test "arena: an execution gives the bytes of the pool and asks the pool for nothing" {
    const t = std.testing;
    try mlx.requireGpu();
    var out: [2][8]f32 = undefined;
    const need = try planOfTest(SmallForward{ .n = 8, .out = &out[0] });
    try arenaOfTest(need);
    defer arenaRelease() catch {};
    try (SmallForward{ .n = 8, .out = &out[0] }).go();
    try sync();
    const before = stats();
    try beginNarrow();
    try (SmallForward{ .n = 8, .out = &out[1] }).go();
    try endNarrow();
    try t.expectEqualSlices(f32, &out[0], &out[1]);
    try t.expectEqual(before.asks, stats().asks);
    try t.expectEqual(before.pool_bytes, stats().pool_bytes);
    try t.expect(stats().arena_asks > before.arena_asks);
    // What the engine counts for the arena is what Metal holds for it: its layout, rounded to the device's pages.
    try t.expectEqual(arena.?.buffer.allocatedSize(), arenaTotal());
    const laid = arena.?.layout.arenaBytes();
    try t.expect(arenaTotal() >= laid and arenaTotal() < laid + 16384);
}

/// Two products of one input where the second lands on the bytes of a scratch the first's reader still reads in the
/// open pass: the pool runs the second beside the first, the arena after that reader.
const Reuse = struct {
    out: []f32,

    fn go(self: Reuse) !void {
        const ops = @import("ops.zig");
        const vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
        const x = try fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{8});
        defer release(x);
        const a = try ops.binary(.add, x, x);
        const c = blk: {
            defer release(a);
            break :blk try ops.binary(.multiply, a, a);
        };
        defer release(c);
        const b = try ops.binary(.multiply, x, x);
        defer release(b);
        const d = try ops.binary(.add, c, b);
        defer release(d);
        const got = std.mem.bytesAsSlice(f32, try hostResult(d, null));
        for (self.out, got) |*o, v| o.* = v;
    }
};

test "arena: a place whose last tenant is still read in the open pass is written only after that read" {
    const t = std.testing;
    try mlx.requireGpu();
    var out: [2][8]f32 = undefined;
    const need = try planOfTest(Reuse{ .out = &out[0] });
    try arenaOfTest(need);
    defer arenaRelease() catch {};
    var barriers: [2]u64 = undefined;
    for (&barriers, 0..) |*b, arm| {
        try sync();
        const before = stats();
        if (arm == 1) try beginNarrow();
        try (Reuse{ .out = &out[arm] }).go();
        if (arm == 1) try endNarrow();
        b.* = stats().barriers - before.barriers;
        if (arm == 1) try t.expectEqual(before.arena_floors + 1, stats().arena_floors);
    }
    try t.expectEqualSlices(f32, &out[0], &out[1]);
    // On the pool x*x runs beside x+x; on its bytes it waits for (x+x)^2, one level more.
    try t.expectEqual(barriers[0] + 1, barriers[1]);
}

/// A host-filled ask and the GPU work on it, nothing read back: the execution's last pass may still be open at its end.
const HostWrite = struct {
    at: *usize,

    fn go(self: HostWrite) !void {
        const ops = @import("ops.zig");
        const vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
        const x = try fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{8});
        defer release(x);
        self.at.* = x.store.at;
        const y = try ops.binary(.add, x, x);
        release(y);
    }
};

test "arena: a host-filled ask writes its replica of the ring once the execution two before has run, and waits for nothing else" {
    const t = std.testing;
    try mlx.requireGpu();
    var at: [3]usize = undefined;
    const need = try planOfTest(HostWrite{ .at = &at[0] });
    try arenaOfTest(need);
    defer arenaRelease() catch {};
    try sync();
    var waits: [3]u64 = undefined;
    for (&at, &waits) |*a, *w| {
        const before = stats().waits;
        try beginNarrow();
        try (HostWrite{ .at = a }).go();
        try endNarrow();
        w.* = stats().waits - before;
    }
    try t.expectEqual(at[0], at[2]);
    try t.expect(at[0] != at[1]);
    // The second fills the other replica; the third the first's, whose GPU work it waits for once.
    try t.expectEqualSlices(u64, &.{ 0, 0, 1 }, &waits);
}

test "arena: an ask past the narrow region is refused with WideFull, and nothing is allocated for it" {
    const t = std.testing;
    try mlx.requireGpu();
    try arenaFor(.{ .g = 8 << 10, .h = 4 << 10 });
    defer arenaRelease() catch {};
    const before = stats();
    try beginNarrow();
    const a = try fresh(.uint8, &.{6 << 10});
    try t.expectError(error.WideFull, fresh(.uint8, &.{4 << 10}));
    try t.expectEqual(@as(u64, 8 << 10), refused_wide.?.room);
    try t.expect(!refused_wide.?.host);
    release(a);
    try endNarrow();
    try t.expectEqual(before.asks, stats().asks);
    try t.expectEqual(before.pool_bytes, stats().pool_bytes);
}

test "arena: a store alive when its narrow execution ends escapes, and a read of it after is refused by name" {
    const t = std.testing;
    try mlx.requireGpu();
    var out: [8]f32 = undefined;
    const need = try planOfTest(SmallForward{ .n = 8, .out = &out });
    try arenaOfTest(need);
    defer arenaRelease() catch {};
    var kept: ?*Tensor = null;
    try beginNarrow();
    try (SmallForward{ .n = 8, .out = &out, .kept = &kept }).go();
    try t.expectError(error.PlanEscape, endNarrow());
    try t.expectError(error.PlanEscape, hostRead(kept.?));
    try t.expectError(error.PlanEscape, lend(kept.?));
    // A write owed from it to a tensor outside the execution is refused, never bound.
    const ops = @import("ops.zig");
    const zeros: [8]f32 = @splat(0);
    const owner = try fromHost(std.mem.sliceAsBytes(&zeros), .float32, &.{8});
    const owed = try ops.sliceUpdate(owner, kept.?, &.{0}, &.{8});
    release(owner);
    try t.expectError(error.PlanEscape, ops.settle(owed));
    release(owed);
    // The arena does not go while the escaped store is alive.
    try t.expectError(error.TensorUnsupported, arenaRelease());
    release(kept.?);
    var at: usize = 0;
    const host_need = try planOfTest(HostWrite{ .at = &at });
    try arenaFor(.{ .g = host_need.scratch, .h = host_need.host });
    defer arenaRelease() catch {};
    try beginNarrow();
    const vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const host = try fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{8});
    release(try ops.binary(.add, host, host));
    try t.expectError(error.PlanEscape, endNarrow());
    try t.expectError(error.PlanEscape, hostRead(host));
    release(host);
}

/// A chain of `n` one-dispatch ops on a vector of eight, read out into `out`.
const Chain = struct {
    n: usize,
    out: []f32,

    fn go(self: Chain) !void {
        const ops = @import("ops.zig");
        const vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
        var x = try fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{8});
        defer release(x);
        for (0..self.n) |_| {
            const y = try ops.binary(.maximum, x, x);
            release(x);
            x = y;
        }
        const got = std.mem.bytesAsSlice(f32, try hostResult(x, null));
        for (self.out, got) |*o, v| o.* = v;
    }
};

test "arena: an execution hands a pass over at its bound on dispatches and waits while its bound on passes is in flight" {
    const t = std.testing;
    try mlx.requireGpu();
    var out: [2][8]f32 = undefined;
    const need = try planOfTest(Chain{ .n = 64, .out = &out[0] });
    try arenaOfTest(need);
    defer arenaRelease() catch {};
    const was = execution_pass_bounds;
    execution_pass_bounds = .{ .dispatches = 8, .passes = 2 };
    defer execution_pass_bounds = was;
    var highs: [2]@TypeOf(takePassHighs()) = undefined;
    for (&highs, 0..) |*h, arm| {
        try sync();
        _ = takePassHighs();
        if (arm == 1) try beginNarrow();
        try (Chain{ .n = 64, .out = &out[arm] }).go();
        if (arm == 1) try endNarrow();
        h.* = takePassHighs();
    }
    try t.expectEqualSlices(f32, &out[0], &out[1]);
    // On the pool the kicks' doubling grows a pass past the bound; on the arena none passes it.
    try t.expect(highs[0].longest > 8);
    try t.expect(highs[1].longest <= 8);
    try t.expect(highs[1].flying <= 2);
}

/// A scratch written one byte past its end after its dispatch ran, as a kernel that overruns its output would.
const Overrun = struct {
    fn go(_: Overrun) !void {
        const ops = @import("ops.zig");
        const vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
        const x = try fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{8});
        defer release(x);
        const y = try ops.binary(.add, x, x);
        defer release(y);
        if (dryOn()) return;
        try sync();
        y.store.ptr[y.store.len] = 0;
    }
};

test "arena: with poison on, a write past a place is found by its canary, and a forward that writes only its own bytes gives the bytes of the pool" {
    const t = std.testing;
    try mlx.requireGpu();
    arena_check.byte = 0xFF;
    defer arena_check.byte = null;
    const over = try planOfTestWith(Overrun{}, 256);
    var out: [2][8]f32 = undefined;
    const small = try planOfTestWith(SmallForward{ .n = 8, .out = &out[0] }, 256);
    try arenaFor(.{ .g = @max(over.scratch, small.scratch), .h = @max(over.host, small.host), .guard = 256 });
    defer arenaRelease() catch {};
    const hits = arena_check.hits;
    try beginNarrow();
    try (Overrun{}).go();
    try endNarrow();
    try t.expectEqual(hits + 1, arena_check.hits);
    try (SmallForward{ .n = 8, .out = &out[0] }).go();
    try beginNarrow();
    try (SmallForward{ .n = 8, .out = &out[1] }).go();
    try endNarrow();
    try t.expectEqual(hits + 1, arena_check.hits);
    try t.expectEqualSlices(f32, &out[0], &out[1]);
}

/// A sum over 8192 floats: `reduce.all` asks for its partial sums with its pass already open.
const SumAll = struct {
    out: *f32,

    fn go(self: SumAll) !void {
        var vals: [8192]f32 = undefined;
        for (&vals, 0..) |*v, i| v.* = @floatFromInt(i % 7);
        const x = try fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{8192});
        defer release(x);
        const out = try fresh(.float32, &.{1});
        defer release(out);
        try @import("reduce.zig").all(.sum, x, out);
        self.out.* = std.mem.bytesAsSlice(f32, try hostResult(out, null))[0];
    }
};

test "arena: with poison on, an op that asks for scratch with its pass open keeps every dispatch it encodes" {
    const t = std.testing;
    try mlx.requireGpu();
    var got: [2]f32 = undefined;
    const need = try planOfTestWith(SumAll{ .out = &got[0] }, 256);
    try arenaFor(.{ .g = need.scratch, .h = need.host, .guard = 256 });
    defer arenaRelease() catch {};
    try (SumAll{ .out = &got[0] }).go();
    arena_check.byte = 0xFF;
    defer arena_check.byte = null;
    try beginNarrow();
    try (SumAll{ .out = &got[1] }).go();
    try endNarrow();
    try t.expectEqual(got[0], got[1]);
}

test "arena: its bytes count in the engine's live bytes from its making, as its weights do" {
    const t = std.testing;
    try mlx.requireGpu();
    const gpu_mem = @import("../gpu_mem.zig");
    var out: [8]f32 = undefined;
    const need = try planOfTest(SmallForward{ .n = 8, .out = &out });
    try sync();
    const before = gpu_mem.activeBytes();
    const peak_before = gpu_mem.peakBytes();
    try arenaOfTest(need);
    defer arenaRelease() catch {};
    try t.expectError(error.TensorUnsupported, arenaFor(.{ .g = need.scratch, .h = need.host, .replicas = 3 }));
    try t.expect(arenaTotal() > 0);
    try t.expectEqual(before + arenaTotal(), gpu_mem.activeBytes());
    try t.expect(gpu_mem.peakBytes() >= peak_before + arenaTotal());
}

test "a closed pool refuses an ask by name and counts it, a census counts and serves it, and a wide phase opens it for its own asks" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    defer closePool(.open) catch {};
    const before = stats();
    try closePool(.refuse);
    try t.expectError(error.PoolClosed, fresh(.uint8, &.{64}));
    try t.expectEqual(before.closed_asks + 1, stats().closed_asks);
    try t.expectEqual(before.asks, stats().asks);
    {
        const wide = widePhase();
        defer wide.end();
        const a = try fresh(.uint8, &.{64});
        release(a);
    }
    try t.expectEqual(before.closed_asks + 1, stats().closed_asks);
    try t.expectError(error.PoolClosed, fresh(.uint8, &.{64}));
    try closePool(.census);
    const b = try fresh(.uint8, &.{128});
    release(b);
    try t.expectEqual(before.closed_asks + 3, stats().closed_asks);
    try t.expectEqual(before.closed_ask_bytes + 64 + 64 + 128, stats().closed_ask_bytes);
    try closePool(.open);
    const c = try fresh(.uint8, &.{64});
    release(c);
    try t.expectEqual(before.closed_asks + 3, stats().closed_asks);
}

/// The region a forward asks by `plan.region.need` over its dry recording: what a wide execution of it places.
fn regionOfTest(run: anytype) !plan.region.Need {
    var r: TestRecording = undefined;
    try r.begin(.zeros);
    defer r.deinit();
    {
        defer endRecording() catch {};
        try run.go();
    }
    var tr = try r.recorder.end();
    defer tr.deinit();
    return plan.region.need(std.testing.allocator, &tr, 256);
}

test "wide: an execution gives the bytes of the pool, asks the pool for nothing, and its scratch tops out where its recording's first fit says" {
    const t = std.testing;
    try mlx.requireGpu();
    var out: [2][64]f32 = undefined;
    const need = try regionOfTest(SmallForward{ .n = 64, .out = &out[0] });
    try arenaFor(.{ .g = 1 << 20, .h = 64 << 10 });
    defer arenaRelease() catch {};
    try (SmallForward{ .n = 64, .out = &out[0] }).go();
    try sync();
    const before = stats();
    try beginWide();
    try (SmallForward{ .n = 64, .out = &out[1] }).go();
    try endWide();
    try t.expectEqualSlices(f32, &out[0], &out[1]);
    try t.expectEqual(before.asks, stats().asks);
    try t.expectEqual(before.pool_bytes, stats().pool_bytes);
    try t.expect(stats().wide_asks > before.wide_asks);
    try t.expectEqual(need.scratch, stats().wide_high);
}

test "wide: a gap reused while its last tenant is still read in the open pass is written only after that read" {
    const t = std.testing;
    try mlx.requireGpu();
    var out: [2][8]f32 = undefined;
    try arenaFor(.{ .g = 1 << 20, .h = 64 << 10 });
    defer arenaRelease() catch {};
    var barriers: [2]u64 = undefined;
    for (&barriers, 0..) |*b, arm| {
        try sync();
        const before = stats();
        if (arm == 1) try beginWide();
        try (Reuse{ .out = &out[arm] }).go();
        if (arm == 1) try endWide();
        b.* = stats().barriers - before.barriers;
        if (arm == 1) try t.expect(stats().arena_floors > before.arena_floors);
    }
    try t.expectEqualSlices(f32, &out[0], &out[1]);
    // On the pool x*x runs beside x+x; on its bytes it waits for (x+x)^2, one level more.
    try t.expectEqual(barriers[0] + 1, barriers[1]);
}

test "wide: an ask past the region is refused by name and takes nothing; a store alive at the end is refused by name" {
    const t = std.testing;
    try mlx.requireGpu();
    try arenaFor(.{ .g = 8 << 10, .h = 4 << 10 });
    defer arenaRelease() catch {};
    const before = stats();
    try beginWide();
    const a = try fresh(.uint8, &.{6 << 10});
    try t.expectError(error.WideFull, fresh(.uint8, &.{4 << 10}));
    try t.expectEqual(@as(u64, 8 << 10), refused_wide.?.room);
    try t.expect(!refused_wide.?.host);
    try t.expectError(error.WideFull, freshHost(.uint8, &.{8 << 10}));
    // The first refusal is the one kept.
    try t.expect(!refused_wide.?.host);
    try t.expectError(error.PlanEscape, endWide());
    release(a);
    try t.expectEqual(before.asks, stats().asks);
    try t.expectEqual(before.pool_bytes, stats().pool_bytes);
}

const HostAfterWait = struct {
    at: *[2]usize,

    fn go(self: HostAfterWait) !void {
        const ops = @import("ops.zig");
        const vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
        const x = try fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{8});
        self.at[0] = x.store.at;
        const y = try ops.binary(.add, x, x);
        release(x);
        try evalPoint();
        const z = try fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{8});
        self.at[1] = z.store.at;
        const w = try ops.binary(.add, y, z);
        release(y);
        release(z);
        try evalPoint();
        release(w);
    }
};

test "wide: a host-filled ask after an eval takes the host bytes of the asks dead before it, as its recording's region says" {
    const t = std.testing;
    try mlx.requireGpu();
    var at: [2]usize = undefined;
    const need = try regionOfTest(HostAfterWait{ .at = &at });
    try t.expectEqual(@as(u64, 256), need.host);
    try arenaFor(.{ .g = 64 << 10, .h = 16 << 10 });
    defer arenaRelease() catch {};
    try beginWide();
    try (HostAfterWait{ .at = &at }).go();
    try endWide();
    try t.expectEqual(at[0], at[1]);
}

test "wide: a host-filled ask takes the host ring's replica of its execution, its scratch the region past the ring" {
    const t = std.testing;
    try mlx.requireGpu();
    try arenaFor(.{ .g = 64 << 10, .h = 16 << 10 });
    defer arenaRelease() catch {};
    var at: [2]usize = undefined;
    for (&at) |*x| {
        try beginWide();
        try (HostWrite{ .at = x }).go();
        try endWide();
    }
    // Two executions fill the two replicas in turn.
    try t.expect(at[0] < 2 * (16 << 10) and at[1] < 2 * (16 << 10));
    try t.expect(at[0] / (16 << 10) != at[1] / (16 << 10));
    try beginWide();
    const s = try fresh(.float32, &.{8});
    try t.expect(s.store.at >= 2 * (16 << 10));
    release(s);
    try endWide();
}

test "engine: a dispatch's level is its stores' last use, and a later pass starts them over" {
    const t = std.testing;
    try mlx.requireGpu();
    const s = try st();
    const a = try fresh(.float32, &.{4});
    defer release(a);
    const b = try fresh(.float32, &.{4});
    defer release(b);
    var p = try pass();
    bind(p, a, 0);
    bindOut(p, b, 0);
    beforeDispatch();
    try t.expectEqual(@as(u32, 2), s.rec.next_level);
    bind(p, b, 0);
    beforeDispatch();
    try t.expectEqual(@as(u32, 4), s.rec.next_level);
    bind(p, b, 0);
    bind(p, b, 1);
    beforeDispatch();
    try t.expectEqual(@as(u32, 4), s.rec.next_level);
    bind(p, b, 0);
    bindOut(p, b, 1);
    beforeDispatch();
    try t.expectEqual(@as(u32, 6), s.rec.next_level);
    bind(p, b, 0);
    beforeDispatch();
    try t.expectEqual(@as(u32, 8), s.rec.next_level);
    try submit();
    p = try pass();
    bind(p, b, 0);
    beforeDispatch();
    try t.expectEqual(@as(u32, 2), s.rec.next_level);
    try submit();
}

test "arena tail lease: PlanNeedsLease, arenaTakeLease, ReadsFillingSlab, arenaReturnLease, and arenaRelease" {
    const t = std.testing;
    try mlx.requireGpu();
    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    try arenaFor(.{ .g = 2 * page, .h = page, .keep = page });
    defer arenaRelease() catch {};

    const tail = arenaTail() orelse return error.TestUnexpectedResult;
    try t.expectEqual(page, tail.len);
    try t.expect(!arenaLeaseHeld());

    // Without the tail lease, a wide ask past Layout.keep fails with PlanNeedsLease.
    try beginWide();
    const head = try fresh(.uint8, &.{page});
    var head_released = false;
    defer if (!head_released) release(head);
    try t.expectError(error.PlanNeedsLease, fresh(.uint8, &.{page}));
    release(head);
    head_released = true;
    try endWide();

    // Holding the lease allows wide asks into the tail, while still guarding against active fill_marks.
    try arenaTakeLease();
    try t.expect(arenaLeaseHeld());
    try t.expectError(error.TensorUnsupported, arenaRelease());

    try beginWide();
    const first = try fresh(.uint8, &.{page});
    var first_released = false;
    defer if (!first_released) release(first);
    const in_tail = try fresh(.uint8, &.{page});
    try t.expectEqual(@as(usize, 2 * page + page), in_tail.store.at);
    var in_tail_released = false;
    defer if (!in_tail_released) release(in_tail);
    fill_marks.add(@intFromPtr(tail.ptr), tail.len);
    const pass_open = try pass();
    bind(pass_open, in_tail, 0);
    submit() catch |e| {
        fill_marks.remove(@intFromPtr(tail.ptr));
        if (e != error.ReadsFillingSlab) return e;
        const retry_pass = try pass();
        bind(retry_pass, in_tail, 0);
        try submit();
        release(in_tail);
        in_tail_released = true;
        release(first);
        first_released = true;
        try endWide();
        try arenaReturnLease();
        try t.expect(!arenaLeaseHeld());
        try arenaRelease();
        return;
    };
    fill_marks.remove(@intFromPtr(tail.ptr));
    return error.TestUnexpectedResult;
}

test "arena tail binding: refuses arenaDrop UAF on resize and refuses double-aliasing by a second borrower" {
    const t = std.testing;
    try mlx.requireGpu();
    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    try arenaFor(.{ .g = 2 * page, .h = page, .keep = page });
    defer arenaRelease() catch {};

    const tail = try arenaBindTail();
    defer arenaUnbindTail();
    try t.expectEqual(page, tail.len);

    // A second borrower cannot double-alias the same bound tail.
    try t.expectError(error.TensorUnsupported, arenaBindTail());

    // A second model asking for a larger mapped arena with the same `keep` must not munmap the bound tail!
    try t.expectError(error.TensorUnsupported, arenaFor(.{ .g = 4 * page, .h = page, .keep = page }));

    // Releasing the arena while the tail is still bound must also be refused.
    try t.expectError(error.TensorUnsupported, arenaRelease());

    // The bound tail remains intact and writable.
    tail[0] = 0x5a;
    try t.expectEqual(@as(u8, 0x5a), tail[0]);
}

test "core: pool_class handles zero and near-max sizes without underflow or overflow" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), pool_class.classOf(0));
    try t.expectEqual(@as(usize, 0), pool_class.poolBytes(0));
    try t.expectEqual(@as(usize, 0), pool_class.classOf(1));
    try t.expectEqual(@as(usize, 0), pool_class.classOf(pool_class.page_bytes));
    try t.expectEqual(@as(usize, 1), pool_class.classOf(pool_class.page_bytes + 1));
    try t.expect(pool_class.classOf(std.math.maxInt(usize)) >= pool_class.classes);
    try t.expectEqual(std.math.maxInt(usize), pool_class.poolBytes(std.math.maxInt(usize)));
}

test "core: resolveAxis and resolveInsertAxis reject out-of-range positive and negative axes" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), try resolveAxis(0, 3));
    try t.expectEqual(@as(usize, 2), try resolveAxis(-1, 3));
    try t.expectEqual(@as(usize, 0), try resolveAxis(-3, 3));
    try t.expectError(error.TensorShape, resolveAxis(3, 3));
    try t.expectError(error.TensorShape, resolveAxis(-4, 3));
    try t.expectError(error.TensorShape, resolveAxis(std.math.minInt(c_int), 3));
    try t.expectError(error.TensorShape, resolveAxis(0, 0));
    try t.expectError(error.TensorShape, resolveAxis(-1, 0));

    try t.expectEqual(@as(usize, 0), try resolveInsertAxis(0, 0));
    try t.expectEqual(@as(usize, 0), try resolveInsertAxis(-1, 0));
    try t.expectError(error.TensorShape, resolveInsertAxis(1, 0));
    try t.expectError(error.TensorShape, resolveInsertAxis(-2, 0));
    try t.expectEqual(@as(usize, 3), try resolveInsertAxis(3, 3));
    try t.expectEqual(@as(usize, 0), try resolveInsertAxis(-4, 3));
    try t.expectError(error.TensorShape, resolveInsertAxis(4, 3));
    try t.expectError(error.TensorShape, resolveInsertAxis(-5, 3));
    try t.expectError(error.TensorShape, resolveInsertAxis(std.math.minInt(c_int), 3));
}

test "core: lendsOnce rejects sliced or strided mapped views and moveToMapped refuses actively lent stores" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops_mod = @import("ops.zig");
    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    const noop = struct {
        fn rel(_: ?*anyopaque) callconv(.c) void {}
    }.rel;

    // 1. Mapped tensor: base view lends once, sliced/transposed views do not.
    const map1 = std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch return error.OutOfMemory;
    defer std.posix.munmap(map1);
    const base = try wrapMapped(map1.ptr, .float32, &.{ 4, 4 }, null, noop);
    defer release(base);
    try t.expect(lendsOnce(base));

    const sliced = try ops_mod.slice(base, &.{ 1, 0 }, &.{ 4, 4 }, &.{ 1, 1 });
    defer release(sliced);
    try t.expect(sliced.offset != 0);
    try t.expect(!lendsOnce(sliced));

    const trans = try ops_mod.transpose(base, &.{ 1, 0 });
    defer release(trans);
    try t.expect(!trans.rowContiguous());
    try t.expect(!lendsOnce(trans));

    // 2. moveToMapped must refuse a pool store currently lent to MLX, and succeed once MLX drops the lend.
    const map2 = std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch return error.OutOfMemory;
    defer std.posix.munmap(map2);
    const vals = [_]f32{ 1, 2, 3, 4 };
    const pooled = try fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{4});
    defer release(pooled);
    const lent = try lend(pooled);
    var holder = mlx.raw.mlx_array_new();
    try mlx.check(mlx.raw.mlx_array_set(&holder, lent));
    try t.expectError(error.TensorUnsupported, moveToMapped(pooled, map2.ptr, map2.len, null, noop));
    _ = mlx.raw.mlx_array_free(holder);
    // Drop the tensor's own cached twin too so the store's lent count reaches zero.
    _ = mlx.raw.mlx_array_free(pooled.twin);
    pooled.twin = .{};
    try moveToMapped(pooled, map2.ptr, map2.len, null, noop);
    try t.expectEqual(Store.Origin.mapped, std.meta.activeTag(pooled.store.origin));
    try t.expectEqualSlices(f32, &vals, @alignCast(std.mem.bytesAsSlice(f32, try hostBytes(pooled))));
}

test "core: MappedSlab refcounting, wrapMappedSlice bounds/overflow, moveToMappedSlice PR154 guards, and offset lend" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops_mod = @import("ops.zig");
    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    try sync();
    const mapped0 = stats().mapped_bytes;

    const Counter = struct {
        released: usize = 0,
        fn rel(payload: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(payload.?));
            self.released += 1;
        }
    };

    // 1. Slab with 0 wrapped tensors releases cleanly and restores mapped_bytes.
    {
        const map = std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch return error.OutOfMemory;
        defer std.posix.munmap(map);
        var c: Counter = .{};
        try t.expectError(error.TensorShape, createMappedSlab(map.ptr, 0, &c, Counter.rel));
        try t.expectEqual(@as(usize, 0), c.released);
        const slab = try createMappedSlab(map.ptr, map.len, &c, Counter.rel);
        try t.expectEqual(mapped0 + map.len, stats().mapped_bytes);
        try t.expectEqual(mapped0 + map.len, mappedTotal());
        // Out-of-bounds offset and shape overflow must fail without retaining a ref.
        try t.expectError(error.TensorShape, wrapMappedSlice(slab, map.len, .uint8, &.{1}));
        try t.expectError(error.TensorShape, wrapMappedSlice(slab, std.math.maxInt(usize) - 2, .float32, &.{4}));
        try t.expectError(error.TensorShape, wrapMappedSlice(slab, 0, .float32, &.{ 1 << 30, 1 << 30, 1 << 30 }));
        releaseMappedSlab(slab);
        try t.expectEqual(@as(usize, 1), c.released);
        try t.expectEqual(mapped0, stats().mapped_bytes);
        try t.expectEqual(mapped0, mappedTotal());
    }

    // 2. moveToMappedSlice enforces PR #154 guards (released, lent, already_synced with pending GPU op)
    //    and keeps the slab alive while a retired slice is still bound by an open/in-flight pass.
    {
        const map = std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch return error.OutOfMemory;
        defer std.posix.munmap(map);
        var c: Counter = .{};
        const slab = try createMappedSlab(map.ptr, map.len, &c, Counter.rel);
        var builder_held = true;
        defer if (builder_held) releaseMappedSlab(slab);

        // Released tensor refused.
        const dead = try fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2 }), .float32, &.{2});
        release(dead);
        try t.expectError(error.TensorUnsupported, moveToMappedSlice(dead, slab, 0, true));

        // Lent pool store refused until MLX drops all holds and twin is cleared.
        const vals = [_]f32{ 10, 20, 30, 40 };
        const pooled = try fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{4});
        var pooled_held = true;
        defer if (pooled_held) release(pooled);
        const lent = try lend(pooled);
        var holder = mlx.raw.mlx_array_new();
        try mlx.check(mlx.raw.mlx_array_set(&holder, lent));
        try t.expectError(error.TensorUnsupported, moveToMappedSlice(pooled, slab, 256, true));
        _ = mlx.raw.mlx_array_free(holder);
        _ = mlx.raw.mlx_array_free(pooled.twin);
        pooled.twin = .{};
        try moveToMappedSlice(pooled, slab, 256, true);
        try t.expectEqual(@as(usize, 256), pooled.store.at);
        try t.expectEqualSlices(f32, &vals, @alignCast(std.mem.bytesAsSlice(f32, try hostRead(pooled))));

        // Lending a sub-allocated slab tensor at non-zero Store.at works cleanly.
        try t.expect(lendsOnce(pooled));
        const slab_lent = try lend(pooled);
        try mlx.check(mlx.raw.mlx_array_eval(slab_lent));
        try t.expectEqualSlices(f32, &vals, mlx.mlx_array_data_float32(slab_lent).?[0..4]);
        _ = mlx.raw.mlx_array_free(slab_lent);

        // already_synced = true must STILL sync if a GPU op produced the tensor after caller's last sync.
        const produced = try ops_mod.unary(.negative, pooled);
        var produced_held = true;
        defer if (produced_held) release(produced);
        // `produced` is still in the open pass (`store.seq > s.done`); moveToMappedSlice must sync before memcpy.
        try moveToMappedSlice(produced, slab, 512, true);
        try t.expectEqualSlices(f32, &[_]f32{ -10, -20, -30, -40 }, @alignCast(std.mem.bytesAsSlice(f32, try hostRead(produced))));

        // Retire path: encode a GPU read of `produced`, release builder + both tensors BEFORE sync;
        // slab MUST NOT be released until `sync()` finishes the GPU pass!
        const out = try ops_mod.unary(.negative, produced);
        defer release(out);
        releaseMappedSlab(slab);
        builder_held = false;
        release(pooled);
        pooled_held = false;
        release(produced);
        produced_held = false;
        try t.expectEqual(@as(usize, 0), c.released);
        try sync();
        try t.expectEqual(@as(usize, 1), c.released);
        try t.expectEqualSlices(f32, &vals, @alignCast(std.mem.bytesAsSlice(f32, try hostRead(out))));
        try t.expectEqual(mapped0, stats().mapped_bytes);
    }
}

test "core: dropStore OOM fallback waits on flying passes even when commitPass fails on OOM" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops_mod = @import("ops.zig");
    try sync();
    const s = try st();

    // 1. Mapped store OOM fallback: pass 1 is flying, pass 2 is open and binds the store too.
    // On host OOM, `retired.append` fails and `commitPass` fails; pass 1 MUST still finish before `freeAlias` releases the mapping.
    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    const map = std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch return error.OutOfMemory;
    defer std.posix.munmap(map);
    const Probe = struct {
        released: bool = false,
        done_at_release: u64 = 0,
        flying_at_release: usize = 0,
        pass_open_at_release: bool = false,
        fn rel(payload: ?*anyopaque) callconv(.c) void {
            const p: *@This() = @ptrCast(@alignCast(payload.?));
            const cur = &state.?;
            p.released = true;
            p.done_at_release = cur.done;
            p.flying_at_release = cur.flying.items.len;
            p.pass_open_at_release = cur.pass != null;
        }
    };
    var probe: Probe = .{};
    const mapped_t = try wrapMapped(map.ptr, .float32, &.{4}, &probe, Probe.rel);
    var mapped_released = false;
    errdefer if (!mapped_released) {
        release(mapped_t);
        sync() catch {};
    };
    const out1 = try ops_mod.unary(.negative, mapped_t);
    defer release(out1);
    try submit();
    const pass1_seq = s.seq - 1;
    try t.expectEqual(@as(usize, 1), s.flying.items.len);
    const out2 = try ops_mod.unary(.negative, mapped_t);
    defer release(out2);
    try t.expect(s.pass != null);
    s.retired.shrinkAndFree(gpa, s.retired.items.len);
    s.flying.shrinkAndFree(gpa, s.flying.items.len);
    try t.expectEqual(s.retired.items.len, s.retired.capacity);
    try t.expectEqual(s.flying.items.len, s.flying.capacity);
    {
        test_host_alloc.fail_alloc = true;
        defer test_host_alloc.fail_alloc = false;
        mapped_released = true;
        release(mapped_t);
    }
    try t.expect(probe.released);
    try t.expect(probe.done_at_release >= pass1_seq);
    try t.expectEqual(@as(usize, 0), probe.flying_at_release);
    try t.expect(!probe.pass_open_at_release);
    try sync();

    // 2. Pool store OOM fallback: same hazard when `free[class].append` fails while a flying pass and an open pass both bind the store.
    const vals = [_]f32{ 1, 2, 3, 4 };
    const pooled = try fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{4});
    var pooled_released = false;
    errdefer if (!pooled_released) release(pooled);
    const class = pooled.store.origin.pool;
    const pout1 = try ops_mod.unary(.negative, pooled);
    defer release(pout1);
    try submit();
    const pool_pass1_seq = s.seq - 1;
    try t.expectEqual(@as(usize, 1), s.flying.items.len);
    const pout2 = try ops_mod.unary(.negative, pooled);
    defer release(pout2);
    try t.expect(s.pass != null);
    s.free[class].shrinkAndFree(gpa, s.free[class].items.len);
    s.flying.shrinkAndFree(gpa, s.flying.items.len);
    try t.expectEqual(s.free[class].items.len, s.free[class].capacity);
    try t.expectEqual(s.flying.items.len, s.flying.capacity);
    {
        test_host_alloc.fail_alloc = true;
        defer test_host_alloc.fail_alloc = false;
        pooled_released = true;
        release(pooled);
    }
    try t.expect(s.done >= pool_pass1_seq);
    try t.expectEqual(@as(usize, 0), s.flying.items.len);
    try t.expect(s.pass == null);
    try sync();
}

test "core: fault.armEvery refuses every ask until disarmed and stays mutually exclusive with arm and armAt" {
    const t = std.testing;
    defer fault.disarm();

    const Probe = struct {
        const Outcome = struct {
            hits: [4]bool = .{ false, false, false, false },
            len: usize = 0,
        };
        noinline fn viaTarget(out: *Outcome, tag: usize) void {
            out.hits[out.len] = fault.hit();
            out.len += 1;
            std.mem.doNotOptimizeAway(tag +% 11);
        }
        noinline fn viaOther(out: *Outcome, tag: usize) void {
            // Distinct body so ICF cannot fold viaOther into viaTarget.
            out.hits[out.len] = fault.hit();
            out.len += 1;
            std.mem.doNotOptimizeAway(tag *% 37 +% 5);
        }
        noinline fn step(out: *Outcome, idx: usize) void {
            viaTarget(out, idx);
            std.mem.doNotOptimizeAway(idx +% 1);
        }
        fn run(out: *Outcome) anyerror!void {
            out.* = .{};
            viaOther(out, 0);
            var i: usize = 0;
            while (i < 2) : (i += 1) step(out, i);
            viaOther(out, 9);
        }
    };

    fault.disarm();
    const count0 = fault.count();
    try t.expect(!fault.armed());
    try t.expect(!fault.hit());
    try t.expectEqual(count0 + 1, fault.count());

    // armEvery refuses every ask and remains armed until disarmed or superseded.
    fault.armEvery();
    try t.expect(fault.armed());
    for (0..3) |_| {
        try t.expect(fault.hit());
        try t.expect(fault.armed());
    }
    try t.expectEqual(count0 + 4, fault.count());

    // disarm clears armEvery.
    fault.disarm();
    try t.expect(!fault.armed());
    try t.expect(!fault.hit());

    // armEvery -> arm(k) clears `every` and fires once on the k-th ask.
    fault.armEvery();
    fault.arm(2);
    try t.expect(fault.armed());
    try t.expect(!fault.hit());
    try t.expect(fault.armed());
    try t.expect(fault.hit());
    try t.expect(!fault.armed());
    try t.expect(!fault.hit());

    // armEvery -> arm(0) disarms cleanly.
    fault.armEvery();
    fault.arm(0);
    try t.expect(!fault.armed());
    try t.expect(!fault.hit());

    // arm(k) -> armEvery clears `remaining` and refuses immediately on every ask.
    fault.arm(3);
    fault.armEvery();
    try t.expect(fault.armed());
    try t.expect(fault.hit());
    try t.expect(fault.hit());
    try t.expect(fault.armed());
    fault.disarm();

    // Record real site points through Probe.run: viaOther(0), viaTarget#1, viaTarget#2, viaOther(9).
    var rec_out: Probe.Outcome = .{};
    const pts = try mlx.sweepSites(t.allocator, &fault.sites, &rec_out, Probe.run);
    defer t.allocator.free(pts);
    var pt_target_1: ?mlx.FaultSites.SitePoint = null;
    var pt_target_2: ?mlx.FaultSites.SitePoint = null;
    for (pts) |p| if (p.n == 2) {
        pt_target_2 = p;
        pt_target_1 = .{ .site = p.site, .n = 1, .strict = p.strict };
    };
    const pt1 = pt_target_1 orelse return error.MissingSitePoint;
    const pt2 = pt_target_2 orelse return error.MissingSitePoint;

    // armEvery -> armAt(pt2) clears `every`: only the 2nd viaTarget call (index 2) fails, then disarms.
    fault.armEvery();
    fault.armAt(pt2);
    try t.expect(fault.armed());
    var out: Probe.Outcome = .{};
    try Probe.run(&out);
    try t.expectEqualSlices(bool, &.{ false, false, true, false }, out.hits[0..out.len]);
    try t.expect(!fault.armed());

    // armAt(pt1) -> armEvery clears `sites.target`: every call in Probe.run refuses, and stays armed.
    fault.armAt(pt1);
    fault.armEvery();
    try t.expect(fault.armed());
    try Probe.run(&out);
    try t.expectEqualSlices(bool, &.{ true, true, true, true }, out.hits[0..out.len]);
    try t.expect(fault.armed());

    // armAt(pt1) -> arm(3) clears `sites.target`: fires on overall 3rd ask (index 2), NOT viaTarget#1 (index 1).
    fault.armAt(pt1);
    fault.arm(3);
    try t.expect(fault.armed());
    try Probe.run(&out);
    try t.expectEqualSlices(bool, &.{ false, false, true, false }, out.hits[0..out.len]);
    try t.expect(!fault.armed());

    // armAt(pt1) -> disarm clears `sites.target`: nothing fires.
    fault.armAt(pt1);
    try t.expect(fault.armed());
    fault.disarm();
    try t.expect(!fault.armed());
    try Probe.run(&out);
    try t.expectEqualSlices(bool, &.{ false, false, false, false }, out.hits[0..out.len]);
}

test "suspend/resume: mid-wide execution with live scratch and host-ring tensors hosts narrow executions on NarrowArena with bit-identical results" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    try sync();

    const vals_a = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const vals_a2 = [_]f32{ 10, 20, 30, 40, 50, 60, 70, 80 };
    // Reference result computed on pool: ((a + a) * a) + a2 = 2*a^2 + a2.
    var ref_wide: [8]f32 = undefined;
    for (vals_a, vals_a2, &ref_wide) |a, a2, *dst| dst.* = (2.0 * a * a) + a2;
    var ref_narrow: [8]f32 = undefined;
    try (SmallForward{ .n = 8, .out = &ref_narrow }).go();
    try sync();

    try arenaFor(.{ .g = 64 << 10, .h = 16 << 10, .guard = 256 });
    defer arenaRelease() catch {};
    const na_b = try narrowArenaCreate(.{ .g = 64 << 10, .h = 16 << 10, .guard = 256 });
    defer narrowArenaDestroy(na_b) catch {};

    arena_check.byte = 0xFF;
    defer arena_check.byte = null;
    const hits0 = arena_check.hits;
    const before = stats();

    try beginWide();
    var wide_open = true;
    errdefer if (wide_open) abortWide();

    {
        // Live host-ring tensor + scratch gap + live scratch tensor across suspension.
        const w_host = try fromHost(std.mem.sliceAsBytes(&vals_a), .float32, &.{8});
        defer release(w_host);
        const w_gap = try ops.binary(.add, w_host, w_host);
        const w_mid = try ops.binary(.multiply, w_gap, w_host);
        defer release(w_mid);
        release(w_gap); // leaves a live first-fit gap inside suspended `region.fit.gaps`
        // Close open Metal pass (matching route readback / submit before suspension).
        try submit();
        try t.expect(canSuspendExecution());

        {
            const saved = try suspendExecution();
            defer resumeExecution(saved);
            try t.expect(isSuspended());
            try t.expectEqual(plan.Mode.off, plan.session.mode);

            // Run 5 hosted narrow executions on `na_b`, cycling host-ring replicas multiple times.
            for (0..5) |_| {
                var hosted_out: [8]f32 = undefined;
                try beginNarrowOn(na_b);
                var n_open = true;
                errdefer if (n_open) abortNarrow();
                try (SmallForward{ .n = 8, .out = &hosted_out }).go();
                try endNarrow();
                n_open = false;
                try t.expectEqualSlices(f32, &ref_narrow, &hosted_out);
                try submit();
            }
            try t.expect(!hasOpenPass());
        }

        try t.expect(!isSuspended());
        try t.expectEqual(plan.Mode.wide, plan.session.mode);
        // Resume wide execution: allocate more host + scratch tensors and read back final result.
        const w_host2 = try fromHost(std.mem.sliceAsBytes(&vals_a2), .float32, &.{8});
        defer release(w_host2);
        const w_final = try ops.binary(.add, w_mid, w_host2);
        defer release(w_final);
        const got = std.mem.bytesAsSlice(f32, try hostResult(w_final, null));
        try t.expectEqualSlices(f32, &ref_wide, @alignCast(got));
    }
    wide_open = false;
    try endWide();
    try t.expectEqual(hits0, arena_check.hits);
    try t.expectEqual(before.asks, stats().asks);
    try t.expectEqual(before.pool_bytes, stats().pool_bytes);
}

test "suspend/resume: mid-narrow execution on NarrowArena A hosts narrow executions on NarrowArena B with bit-identical results" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    try sync();

    const vals_a = [_]f32{ 2, 4, 6, 8, 10, 12, 14, 16 };
    const vals_a2 = [_]f32{ 1, 3, 5, 7, 9, 11, 13, 15 };
    var ref_a: [8]f32 = undefined;
    for (vals_a, vals_a2, &ref_a) |a, a2, *dst| dst.* = (2.0 * a * a) + a2;
    var ref_b: [8]f32 = undefined;
    try (SmallForward{ .n = 8, .out = &ref_b }).go();
    try sync();

    const na_a = try narrowArenaCreate(.{ .g = 64 << 10, .h = 16 << 10, .guard = 256 });
    defer narrowArenaDestroy(na_a) catch {};
    const na_b = try narrowArenaCreate(.{ .g = 64 << 10, .h = 16 << 10, .guard = 256 });
    defer narrowArenaDestroy(na_b) catch {};

    arena_check.byte = 0xFF;
    defer arena_check.byte = null;
    const hits0 = arena_check.hits;
    const before = stats();

    try beginNarrowOn(na_a);
    var a_open = true;
    errdefer if (a_open) abortNarrow();
    const a_exec_before = na_a.executions;
    {
        const a_host = try fromHost(std.mem.sliceAsBytes(&vals_a), .float32, &.{8});
        defer release(a_host);
        const a_gap = try ops.binary(.add, a_host, a_host);
        const a_mid = try ops.binary(.multiply, a_gap, a_host);
        defer release(a_mid);
        release(a_gap);
        try submit();

        {
            const saved = try suspendExecution();
            defer resumeExecution(saved);
            for (0..5) |_| {
                var hosted_out: [8]f32 = undefined;
                try beginNarrowOn(na_b);
                var b_open = true;
                errdefer if (b_open) abortNarrow();
                try (SmallForward{ .n = 8, .out = &hosted_out }).go();
                try endNarrow();
                b_open = false;
                try t.expectEqualSlices(f32, &ref_b, &hosted_out);
                try submit();
            }
        }

        // `na_a`'s execution counter & host-ring replica were untouched by `na_b`'s 5 hosted ticks.
        try t.expectEqual(a_exec_before, na_a.executions);
        try t.expectEqual(@as(u64, 5), na_b.executions);
        const a_host2 = try fromHost(std.mem.sliceAsBytes(&vals_a2), .float32, &.{8});
        defer release(a_host2);
        const a_final = try ops.binary(.add, a_mid, a_host2);
        defer release(a_final);
        const got = std.mem.bytesAsSlice(f32, try hostResult(a_final, null));
        try t.expectEqualSlices(f32, &ref_a, @alignCast(got));
    }
    a_open = false;
    try endNarrow();
    try t.expectEqual(hits0, arena_check.hits);
    try t.expectEqual(before.asks, stats().asks);
    try t.expectEqual(before.pool_bytes, stats().pool_bytes);
}

test "suspend/resume: contract failures refuse cleanly" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    try sync();

    try arenaFor(.{ .g = 64 << 10, .h = 16 << 10 });
    defer arenaRelease() catch {};
    const na_a = try narrowArenaCreate(.{ .g = 64 << 10, .h = 16 << 10 });
    defer narrowArenaDestroy(na_a) catch {};
    const na_b = try narrowArenaCreate(.{ .g = 64 << 10, .h = 16 << 10 });
    defer narrowArenaDestroy(na_b) catch {};

    // 1. Suspend outside an active narrow/wide execution fails.
    try t.expect(!canSuspendExecution());
    try t.expectError(error.TensorUnsupported, suspendExecution());

    const dst = try fresh(.float32, &.{4});
    defer release(dst);

    try beginNarrowOn(na_a);
    var a_open = true;
    errdefer if (a_open) abortNarrow();
    {
        const vals = [_]f32{ 1, 2, 3, 4 };
        const x = try fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{4});
        defer release(x);

        // 2. Suspend with an open Metal compute pass fails.
        const y = try ops.binary(.add, x, x);
        defer release(y);
        try t.expect(hasOpenPass());
        try t.expect(!canSuspendExecution());
        try t.expectError(error.TensorUnsupported, suspendExecution());
        try submit();
        try t.expect(!hasOpenPass());

        // 3. Suspend with armed `into_next` fails.
        {
            const armed = try into(dst);
            defer armed.end();
            try t.expect(!canSuspendExecution());
            try t.expectError(error.TensorUnsupported, suspendExecution());
        }

        // 4. Valid suspend: verify all forbidden operations while suspended.
        try t.expect(canSuspendExecution());
        const saved = try suspendExecution();
        defer resumeExecution(saved);
        try t.expect(isSuspended());

        // 4a. Nested suspend fails.
        try t.expectError(error.TensorUnsupported, suspendExecution());
        // 4b. beginWide while suspended fails.
        try t.expectError(error.TensorUnsupported, beginWide());
        // 4c. beginNarrow without a dedicated NarrowArena fails while suspended.
        try t.expectError(error.TensorUnsupported, beginNarrow());
        // 4d. Re-entering the suspended arena (`na_a`) fails.
        try t.expectError(error.TensorUnsupported, beginNarrowOn(na_a));
        // 4e. Mutating or destroying arenas while suspended fails.
        try t.expectError(error.TensorUnsupported, arenaRelease());
        try t.expectError(error.TensorUnsupported, narrowArenaDestroy(na_a));
        try t.expectError(error.TensorUnsupported, narrowArenaDestroy(na_b));

        // 4f. Nested suspend inside a hosted narrow execution on `na_b` also fails.
        try beginNarrowOn(na_b);
        try t.expectError(error.TensorUnsupported, suspendExecution());
        try endNarrow();
    }
    a_open = false;
    try endNarrow();
    refused_why = null;
}

test "narrow arena: exact arenaTotal, gpu_mem.activeBytes, and static_bill.Before.modelBill parity across multi-model mount and unload" {
    const t = std.testing;
    try mlx.requireGpu();
    const gpu_mem = @import("../gpu_mem.zig");
    const static_bill = @import("../static_bill.zig");
    try sync();
    trim();

    if (arenaLayout() != null or arenaTotal() != 0) return error.SkipZigTest;

    const before1 = static_bill.Before.now();
    // Model 1: shared wide arena (256 KB + 2*16 KB) + NarrowArena 1 (64 KB + 2*16 KB).
    try arenaFor(.{ .g = 256 << 10, .h = 16 << 10 });
    var wide1 = true;
    errdefer if (wide1) arenaRelease() catch {};
    const na1 = try narrowArenaCreate(.{ .g = 64 << 10, .h = 16 << 10 });
    var na1_live = true;
    errdefer if (na1_live) narrowArenaDestroy(na1) catch {};

    const w1 = wideArenaTotal();
    const n1 = narrowArenaBytes(na1);
    try t.expectEqual(w1 + n1, arenaTotal());
    try t.expectEqual(n1, narrowArenaTotal());
    try t.expectEqual(before1.active + w1 + n1, gpu_mem.activeBytes());
    const bill1 = before1.modelBill();
    try t.expectEqual(w1 + n1, bill1.arena);
    try t.expectEqual(@as(u64, 0), bill1.pipelines);

    // Model 2 beside Model 1: fits inside shared wide arena (0 wide delta!) + own NarrowArena 2 (96 KB + 2*16 KB).
    const before2 = static_bill.Before.now();
    try arenaFor(.{ .g = 128 << 10, .h = 16 << 10 });
    var wide2 = true;
    errdefer if (wide2) arenaRelease() catch {};
    const na2 = try narrowArenaCreate(.{ .g = 96 << 10, .h = 16 << 10 });
    var na2_live = true;
    errdefer if (na2_live) narrowArenaDestroy(na2) catch {};

    const n2 = narrowArenaBytes(na2);
    try t.expectEqual(w1, wideArenaTotal());
    try t.expectEqual(n1 + n2, narrowArenaTotal());
    try t.expectEqual(w1 + n1 + n2, arenaTotal());
    const bill2 = before2.modelBill();
    try t.expectEqual(n2, bill2.arena);
    try t.expectEqual(@as(u64, 0), bill2.pipelines);
    try t.expectEqual(before2.active + n2, gpu_mem.activeBytes());

    // Unload Model 2: returns exact `n2` bytes without disturbing shared wide arena or Model 1's NarrowArena.
    try narrowArenaDestroy(na2);
    na2_live = false;
    try arenaRelease();
    wide2 = false;
    try t.expectEqual(w1, wideArenaTotal());
    try t.expectEqual(n1, narrowArenaTotal());
    try t.expectEqual(w1 + n1, arenaTotal());
    try t.expectEqual(before1.active + w1 + n1, gpu_mem.activeBytes());

    // Unload Model 1: returns exact remaining bytes -> 0.
    try narrowArenaDestroy(na1);
    na1_live = false;
    try arenaRelease();
    wide1 = false;
    try t.expectEqual(@as(u64, 0), wideArenaTotal());
    try t.expectEqual(@as(u64, 0), narrowArenaTotal());
    try t.expectEqual(@as(u64, 0), arenaTotal());
    try t.expectEqual(before1.active, gpu_mem.activeBytes());
}

test "suspend/resume: matmul.exact_f32 is cleared while suspended and restored on resume" {
    const t = std.testing;
    try mlx.requireGpu();
    try sync();

    try arenaFor(.{ .g = 64 << 10, .h = 16 << 10 });
    defer arenaRelease() catch {};

    const exact = matmul.exactF32();
    defer exact.end();
    // Verify outer scope has exact_f32 enabled.
    try t.expect(matmul.swapExactF32(true));

    try beginWide();
    var wide_open = true;
    errdefer if (wide_open) abortWide();
    {
        const saved = try suspendExecution();
        defer resumeExecution(saved);
        // Suspended: exact_f32 MUST be false so hosted models keep their own TF32 mode.
        try t.expect(!matmul.swapExactF32(false));
        // Even if hosted code temporarily toggles exact_f32, resume restores the outer value.
        _ = matmul.swapExactF32(true);
        _ = matmul.swapExactF32(false);
    }
    // Resumed: outer exact_f32 == true is restored.
    try t.expect(matmul.swapExactF32(true));
    wide_open = false;
    try endWide();
}

test "arenaUnbindTail: clears Layout.keep so unaliased peer allocates past old keep and larger load resizes cleanly" {
    const t = std.testing;
    try mlx.requireGpu();
    try sync();
    if (arenaLayout() != null) return error.SkipZigTest;

    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    // 1. Tail-aliased owner mounts [keep = page, g = 2*page], binds tail.
    try arenaFor(.{ .g = 2 * page, .h = page, .keep = page });
    var owner_held = true;
    errdefer if (owner_held) arenaRelease() catch {};
    _ = try arenaBindTail();
    var tail_bound = true;
    errdefer if (tail_bound) arenaUnbindTail();

    // 2. Unaliased peer mounts beside owner (fits inside g = 2*page, h = page).
    try arenaFor(.{ .g = 2 * page, .h = page });
    var peer_held = true;
    errdefer if (peer_held) arenaRelease() catch {};

    // 3. Unload owner BEFORE peer: unbind tail + release owner refcount.
    arenaUnbindTail();
    tail_bound = false;
    try arenaRelease();
    owner_held = false;
    try t.expect(arenaLayout().?.keep == null);

    // 4. Peer's wide forward allocates past old `keep` (2 * page) without PlanNeedsLease!
    try beginWide();
    var w_open = true;
    errdefer if (w_open) abortWide();
    {
        const a1 = try fresh(.uint8, &.{page});
        defer release(a1);
        const a2 = try fresh(.uint8, &.{page});
        defer release(a2);
        try t.expectEqual(@as(usize, 2 * page + page), a2.store.at);
    }
    w_open = false;
    try endWide();

    // 5. Larger unaliased m3 mounts beside peer and resizes the wide arena cleanly (no TensorUnsupported).
    try arenaFor(.{ .g = 4 * page, .h = page });
    defer arenaRelease() catch {};
    try t.expectEqual(@as(u64, 4 * page), arenaLayout().?.g);
    try t.expect(arenaLayout().?.keep == null);

    try arenaRelease();
    peer_held = false;
}

test "arena_check: guards are purged on ended with byte==null and on narrowArenaDestroy" {
    const t = std.testing;
    try mlx.requireGpu();
    try sync();

    const na = try narrowArenaCreate(.{ .g = 64 << 10, .h = 16 << 10, .guard = 256 });
    var na_live = true;
    errdefer if (na_live) narrowArenaDestroy(na) catch {};

    arena_check.byte = 0xFF;
    defer arena_check.byte = null;
    const guards_before = arena_check.guards.items.len;

    try beginNarrowOn(na);
    var n_open = true;
    errdefer if (n_open) abortNarrow();
    const x = try fresh(.float32, &.{4});
    release(x);
    try t.expect(arena_check.guards.items.len > guards_before);
    // Clearing arena_check.byte before endNarrow must still purge `na`'s guards on leaveRegion!
    arena_check.byte = null;
    n_open = false;
    try endNarrow();
    try t.expectEqual(guards_before, arena_check.guards.items.len);

    // Destroying na also purges any guards belonging to it.
    try arena_check.guards.append(gpa, .{ .ar = na, .lo = 0, .hi = 16, .store = null });
    try narrowArenaDestroy(na);
    na_live = false;
    for (arena_check.guards.items) |g| try t.expect(g.ar != na);
}

test "submitForRdma protects D97 arena scratch reuse, hostRead, and host-ring wraparound without host drains" {
    const t = std.testing;
    try mlx.requireGpu();
    const stock = @import("stock.zig");
    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    defer gbuf.release();
    @memset(gbuf.bytes(), 0);
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    @memset(rbuf.bytes(), 0);
    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));

    const Ctx = struct {
        gpu_ptr: *std.atomic.Value(u32),
        rdma_ptr: *std.atomic.Value(u32),
        done: std.atomic.Value(u64) = .init(0),
        src: [*]const u8 = undefined,
        dst: [*]u8 = undefined,
        len: usize = 0,
        fn wait(ptr: *anyopaque, seq: u64) Error!void {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            while (c.done.load(.acquire) < seq) std.atomic.spinLoopHint();
        }
    };
    var ctx: Ctx = .{ .gpu_ptr = gpu_ptr, .rdma_ptr = rdma_ptr };
    setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("fence_update"),
        .wait_fn = Ctx.wait,
        .ctx = &ctx,
    });
    defer {
        sync() catch {};
        setRdmaSync(null);
    }

    try arenaFor(.{ .g = 64 * 1024, .h = 64 * 1024, .guard = 0 });
    defer arenaRelease() catch {};

    try beginNarrow();
    var narrow_open = true;
    defer if (narrow_open) abortNarrow();

    const ops = @import("ops.zig");
    const a = try fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4});
    const xc = try ops.binary(.add, a, a);
    release(a);
    const y = try freshHost(.float32, &.{4});

    ctx.src = xc.store.ptr + xc.offset;
    ctx.dst = y.store.ptr + y.offset;
    ctx.len = 16;
    const s = try st();
    const seq_before_submit = s.seq;
    try submitForRdma(xc, y, 1);
    // Dropping xc returns its scratch to region.fit.gaps with mark = seq_before_submit.
    release(xc);

    // Reusing xc's gap in the next pass arms pass_wait_rdma and binds y without a host wait.
    const next_scratch = try fresh(.float32, &.{4});
    const y2 = try ops.binary(.add, y, y);
    try t.expect(s.pass_wait_rdma >= 1);
    try t.expect(s.rdma_pending_src_seq >= seq_before_submit);

    // Simulate RDMA worker after GPU signals gpu_done_buf = 1.
    const Worker = struct {
        fn run(c: *Ctx) void {
            while (c.gpu_ptr.load(.acquire) < 1) std.atomic.spinLoopHint();
            const src_f: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, c.src[0..c.len]));
            const dst_f: []f32 = @alignCast(std.mem.bytesAsSlice(f32, c.dst[0..c.len]));
            for (src_f, dst_f) |sv, *dv| dv.* = sv * 10.0;
            c.rdma_ptr.store(1, .release);
            c.done.store(1, .release);
        }
    };
    const thr = try std.Thread.spawn(.{}, Worker.run, .{&ctx});
    defer thr.join();

    // hostRead waits on Ctx.wait + GPU pass writing y2 without hanging.
    const got = std.mem.bytesAsSlice(f32, try hostRead(y2));
    try t.expectEqual(@as(f32, 40.0), got[0]);
    try t.expectEqual(@as(f32, 160.0), got[3]);

    release(next_scratch);
    release(y);
    release(y2);
    try endNarrow();
    narrow_open = false;
}

test "evict and poolStore(for_host) wait for rdma_done_buf even when gpu_waited_rdma advanced at encode time" {
    const t = std.testing;
    try mlx.requireGpu();
    const stock = @import("stock.zig");
    const s = try st();
    const was_stride = rdma_cb_stride;
    rdma_cb_stride = 1;
    defer rdma_cb_stride = was_stride;
    const was_free_cap = free_cap;
    free_cap = null;
    defer free_cap = was_free_cap;
    const was_limit = s.pool_limit;
    s.pool_limit = null;
    defer s.pool_limit = was_limit;

    try sync();
    trim();
    const base_pool_bytes = s.stats.pool_bytes;

    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    defer gbuf.release();
    @memset(gbuf.bytes(), 0);
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    @memset(rbuf.bytes(), 0);
    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));

    const Ctx = struct {
        done: std.atomic.Value(u64) = .init(0),
        fn wait(ptr: *anyopaque, seq: u64) Error!void {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            while (c.done.load(.acquire) < seq) std.atomic.spinLoopHint();
        }
    };
    var ctx: Ctx = .{};
    setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("fence_update"),
        .wait_fn = Ctx.wait,
        .ctx = &ctx,
    });
    defer {
        sync() catch {};
        setRdmaSync(null);
    }
    defer {
        rdma_ptr.store(10, .release);
        ctx.done.store(10, .release);
    }

    const ops = @import("ops.zig");
    const a = try fresh(.float32, &.{ 256 * 1024 });
    @memset(try hostBytes(a), 0);
    const src = try ops.unary(.negative, a);
    release(a);
    const dst = try freshHost(.float32, &.{ 256 * 1024 });
    var dst_released = false;
    defer if (!dst_released) release(dst);

    const src_store = src.store;
    const src_class = classOf(src_store.len);
    const pass10_seq = s.seq;
    try submitForRdma(src, dst, 1);

    // Pass 11 binds dst and encodes fence_wait(rdma_done_buf, 1), advancing gpu_waited_rdma = 1
    // while rdma_done_buf is still 0. Release src after y's allocation so y cannot pop src_store.
    const y = try ops.unary(.negative, dst);
    var y_released = false;
    defer if (!y_released) release(y);
    release(src);
    try submit();
    try t.expectEqual(@as(u64, 1), s.gpu_waited_rdma);

    // Wait only for Pass 10 so src_store.seq <= s.done while RDMA worker is still reading src_store.
    try waitFor(s, pass10_seq);
    try t.expect(src_store.seq <= s.done);
    try t.expectEqual(@as(u32, 0), rdma_ptr.load(.acquire));

    // Neither evict() nor poolStore(for_host=true) may touch src_store before rdma_done_buf reaches 1.
    try t.expect(!evict(s, base_pool_bytes));
    try t.expect(std.mem.indexOfScalar(*Store, s.free[src_class].items, src_store) != null);
    const host_reuse = try freshHost(.float32, &.{ 256 * 1024 });
    try t.expect(host_reuse.store != src_store);
    release(host_reuse);

    // Complete RDMA 1; now Pass 11 finishes and evict() can release src_store.
    rdma_ptr.store(1, .release);
    ctx.done.store(1, .release);
    release(y);
    y_released = true;
    release(dst);
    dst_released = true;
    try sync();
    try t.expect(evict(s, base_pool_bytes));
    try t.expectEqual(@as(?usize, null), std.mem.indexOfScalar(*Store, s.free[src_class].items, src_store));
}

test "cross-region beginNarrow -> leaveNarrow -> beginNarrow protects rdma_pending_src_rdma_seq after region.fit reset" {
    const t = std.testing;
    try mlx.requireGpu();
    const stock = @import("stock.zig");
    try sync();
    trim();

    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    defer gbuf.release();
    @memset(gbuf.bytes(), 0);
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    @memset(rbuf.bytes(), 0);
    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));

    const Ctx = struct {
        done: std.atomic.Value(u64) = .init(0),
        fn wait(ptr: *anyopaque, seq: u64) Error!void {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            while (c.done.load(.acquire) < seq) std.atomic.spinLoopHint();
        }
    };
    var ctx: Ctx = .{};
    setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("fence_update"),
        .wait_fn = Ctx.wait,
        .ctx = &ctx,
    });
    defer {
        sync() catch {};
        setRdmaSync(null);
    }
    defer {
        rdma_ptr.store(10, .release);
        ctx.done.store(10, .release);
    }

    try arenaFor(.{ .g = 64 * 1024, .h = 64 * 1024, .guard = 0 });
    defer arenaRelease() catch {};

    const ops = @import("ops.zig");
    const s = try st();
    const ar = &arena.?;

    // Execution 1: submitForRdma on scratch xc, endNarrow without any GPU op binding y (gpu_waited_rdma stays 0).
    try beginNarrow();
    var narrow_open = true;
    defer if (narrow_open) abortNarrow();

    const a = try fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4});
    const xc = try ops.binary(.add, a, a);
    release(a);
    const xc_at = xc.store.at;
    const y = try freshHost(.float32, &.{4});
    try submitForRdma(xc, y, 1);
    release(xc);
    release(y);
    try t.expectEqual(@as(u64, 0), s.gpu_waited_rdma);
    try t.expectEqual(@as(u64, 1), s.rdma_pending_src_rdma_seq);
    try endNarrow();
    narrow_open = false;
    try t.expectEqual(@as(u64, 1), ar.scratch_rdma_seq);

    // Execution 2: region.fit resets to offset 0 (gap_mark == 0), yet pass_wait_rdma must still arm for RDMA 1.
    try beginNarrow();
    narrow_open = true;
    try t.expect(s.pass_wait_rdma >= 1);
    const next_scratch = try fresh(.float32, &.{4});
    try t.expectEqual(xc_at, next_scratch.store.at);
    try t.expect(s.pass_wait_rdma >= 1);
    const z = try ops.unary(.negative, next_scratch);
    try submit();
    try t.expect(s.gpu_waited_rdma >= 1);
    release(z);
    release(next_scratch);
    rdma_ptr.store(1, .release);
    ctx.done.store(1, .release);
    try endNarrow();
    narrow_open = false;

    // Execution 3: once gpu_waited_rdma >= ar.scratch_rdma_seq, no redundant wait is armed.
    try beginNarrow();
    narrow_open = true;
    try t.expectEqual(@as(u64, 0), s.pass_wait_rdma);
    try endNarrow();
    narrow_open = false;
}

test "hostRead and waitWritten flush an open signal pass held by rdma_cb_stride > 1" {
    const t = std.testing;
    try mlx.requireGpu();
    const stock = @import("stock.zig");
    const ops = @import("ops.zig");
    try sync();
    trim();

    const prev_sync = rdma_sync;
    const prev_stride = rdma_cb_stride;
    defer {
        sync() catch {};
        setRdmaSync(prev_sync);
        rdma_cb_stride = prev_stride;
    }

    const dev = try metal.device();
    const gbuf = try dev.alloc(64);
    defer gbuf.release();
    @memset(gbuf.bytes(), 0);
    const rbuf = try dev.alloc(64);
    defer rbuf.release();
    @memset(rbuf.bytes(), 0);
    const gpu_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(gbuf.bytes().ptr));
    const rdma_ptr: *std.atomic.Value(u32) = @ptrCast(@alignCast(rbuf.bytes().ptr));

    const Ctx = struct {
        waited: u64 = 0,
        pass_closed_when_waited: bool = false,
        fn waitFn(ctx_p: *anyopaque, seq: u64) Error!void {
            const c: *@This() = @ptrCast(@alignCast(ctx_p));
            c.pass_closed_when_waited = (try st()).pass == null;
            c.waited = seq;
        }
    };
    var ctx = Ctx{};
    setRdmaSync(.{
        .gpu_done_buf = gbuf,
        .rdma_done_buf = rbuf,
        .gpu_done_ptr = gpu_ptr,
        .rdma_done_ptr = rdma_ptr,
        .fence_wait = try stock.kernel("fence_wait"),
        .input_coherent = try stock.kernel("input_coherent"),
        .fence_update = try stock.kernel("fence_update"),
        .wait_fn = Ctx.waitFn,
        .ctx = &ctx,
    });
    rdma_cb_stride = 4;

    const a = try fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4});
    defer release(a);
    const x = try ops.binary(.add, a, a);
    defer release(x);
    const y = try freshHost(.float32, &.{4});
    defer release(y);

    // flushPassForRdma leaves the GPU->RDMA fence update in s.pass because rdma_cb_stride == 4 > 1.
    try submitForRdma(x, y, 7);
    const s = try st();
    try t.expect(s.pass != null);

    // Reading or waiting on y must hand over s.pass before calling rdma_sync.wait_fn.
    _ = try hostRead(y);
    try t.expect(ctx.pass_closed_when_waited);
    try t.expectEqual(@as(u64, 7), ctx.waited);
    try sync();
}

test "commitPass and pass cap flying command buffers below Metal 256 limit across wide and narrow" {
    const t = std.testing;
    try mlx.requireGpu();
    try sync();
    trim();

    const a = try fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4});
    defer release(a);
    const s = try st();
    try t.expectEqual(@as(usize, 0), s.flying.items.len);

    // Wide/off mode: submit > 256 consecutive passes without caller sync; flying must stay <= 254.
    var max_seen: usize = 0;
    for (0..265) |_| {
        _ = try pass();
        try submit();
        max_seen = @max(max_seen, s.flying.items.len);
        try t.expect(s.flying.items.len <= 254);
    }
    try t.expect(max_seen > 0);
    try sync();
}

test "arena host ring: narrow bump cursor avoids waits across consecutive executions, skips ring_seq on zero host asks, wraps cleanly, and preserves WideFull" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    try sync();

    // (a) 10 consecutive narrow executions writing 16 B each into h=4096 trigger 0 waits and 0 drains,
    //     and zero-host executions do not stamp ring_seq or advance the host cursor.
    {
        const na = try narrowArenaCreate(.{ .g = 64 << 10, .h = 4096 });
        defer narrowArenaDestroy(na) catch {};
        var outs: [10]*Tensor = undefined;
        var built: usize = 0;
        defer for (outs[0..built]) |o| release(o);
        for (&outs) |*o| {
            o.* = try fresh(.float32, &.{4});
            built += 1;
        }
        try sync();
        const waits0 = stats().waits;
        const submits0 = stats().submits;
        for (0..10) |i| {
            const v: f32 = @floatFromInt(i + 1);
            const vals = [_]f32{ v, v * 2, v * 3, v * 4 };
            try beginNarrowOn(na);
            var open = true;
            errdefer if (open) abortNarrow();
            {
                const x = try fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{4});
                defer release(x);
                const y = try ops.binary(.add, x, x);
                defer release(y);
                const cp = try ops.sliceUpdate(outs[i], y, &.{0}, &.{4});
                release(outs[i]);
                outs[i] = cp;
                try ops.settle(outs[i]);
            }
            open = false;
            try endNarrow();
        }
        // Interleave narrow executions with zero host asks: ring_seq and host_top stay untouched.
        const ring_before = na.ring_seq;
        const top_before = na.host_top;
        const rep_before = na.host_replica;
        for (0..4) |_| {
            try beginNarrowOn(na);
            var open = true;
            errdefer if (open) abortNarrow();
            {
                const scratch = try ops.binary(.add, outs[0], outs[0]);
                defer release(scratch);
            }
            open = false;
            try endNarrow();
        }
        try t.expectEqual(waits0, stats().waits);
        try t.expectEqual(ring_before, na.ring_seq);
        try t.expectEqual(top_before, na.host_top);
        try t.expectEqual(rep_before, na.host_replica);
        try t.expect(stats().submits - submits0 <= 3); // no per-execution pass flushes
        // Verify every execution's host payload survived intact in the single replica.
        for (outs, 0..) |o, i| {
            const v: f32 = @floatFromInt(i + 1);
            const got = std.mem.bytesAsSlice(f32, try hostRead(o));
            try t.expectEqualSlices(f32, &.{ v * 2, v * 4, v * 6, v * 8 }, @alignCast(got));
        }
    }

    // (b) Wrapping past `ar.layout.h` across narrow executions (including mid-execution flip)
    //     synchronizes cleanly on the prior replica with zero data corruption.
    {
        const na = try narrowArenaCreate(.{ .g = 64 << 10, .h = 512 });
        defer narrowArenaDestroy(na) catch {};
        var outs: [8]*Tensor = undefined;
        var built: usize = 0;
        defer for (outs[0..built]) |o| release(o);
        for (&outs) |*o| {
            o.* = try fresh(.float32, &.{4});
            built += 1;
        }
        try sync();
        const waits0 = stats().waits;
        // 6 single-slot executions (256 B each): execs 0..1 fill rep 0, execs 2..3 fill rep 1,
        // exec 4 wraps back to rep 0 (waits on rep 0), exec 5 fills rep 0.
        for (0..6) |i| {
            const v: f32 = @floatFromInt(100 + i);
            const vals = [_]f32{ v, v + 1, v + 2, v + 3 };
            try beginNarrowOn(na);
            var open = true;
            errdefer if (open) abortNarrow();
            {
                const x = try fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{4});
                defer release(x);
                const y = try ops.binary(.add, x, x);
                defer release(y);
                const cp = try ops.sliceUpdate(outs[i], y, &.{0}, &.{4});
                release(outs[i]);
                outs[i] = cp;
                try ops.settle(outs[i]);
            }
            open = false;
            try endNarrow();
        }
        // First 4 executions fill both replicas without waiting; wrapping back to rep 0 waits once.
        try t.expect(stats().waits >= waits0 + 1);

        // Now start a single execution with 256 B already occupied in the current replica,
        // asking for 512 B total (2 x 256 B): the second ask must flip replicas mid-execution and succeed!
        try beginNarrowOn(na);
        var open = true;
        errdefer if (open) abortNarrow();
        {
            const a_vals = [_]f32{ 1, 2, 3, 4 };
            const b_vals = [_]f32{ 10, 20, 30, 40 };
            const a = try fromHost(std.mem.sliceAsBytes(&a_vals), .float32, &.{4});
            defer release(a);
            const b = try fromHost(std.mem.sliceAsBytes(&b_vals), .float32, &.{4});
            defer release(b);
            const sum = try ops.binary(.add, a, b);
            defer release(sum);
            const cp = try ops.sliceUpdate(outs[6], sum, &.{0}, &.{4});
            release(outs[6]);
            outs[6] = cp;
            try ops.settle(outs[6]);
        }
        open = false;
        try endNarrow();

        // Also test single-execution overflow past `h = 512` (3 x 256 B > 512 B) from mid-replica -> WideFull.
        try beginNarrowOn(na);
        open = true;
        {
            const v = [_]f32{ 7, 7, 7, 7 };
            const a = try fromHost(std.mem.sliceAsBytes(&v), .float32, &.{4});
            defer release(a);
            const b = try fromHost(std.mem.sliceAsBytes(&v), .float32, &.{4});
            defer release(b);
            try t.expectError(error.WideFull, fromHost(std.mem.sliceAsBytes(&v), .float32, &.{4}));
            try t.expect(refused_wide != null and refused_wide.?.host);
            try t.expectEqual(@as(u64, 512), refused_wide.?.room);
            const sum = try ops.binary(.add, a, b);
            defer release(sum);
            const cp = try ops.sliceUpdate(outs[7], sum, &.{0}, &.{4});
            release(outs[7]);
            outs[7] = cp;
            try ops.settle(outs[7]);
        }
        open = false;
        try endNarrow();

        for (0..6) |i| {
            const v: f32 = @floatFromInt(100 + i);
            const got = std.mem.bytesAsSlice(f32, try hostRead(outs[i]));
            try t.expectEqualSlices(f32, &.{ v * 2, (v + 1) * 2, (v + 2) * 2, (v + 3) * 2 }, @alignCast(got));
        }
        try t.expectEqualSlices(f32, &.{ 11, 22, 33, 44 }, @alignCast(std.mem.bytesAsSlice(f32, try hostRead(outs[6]))));
        try t.expectEqualSlices(f32, &.{ 14, 14, 14, 14 }, @alignCast(std.mem.bytesAsSlice(f32, try hostRead(outs[7]))));
    }
}
