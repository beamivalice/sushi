//! Tensors of our own on our own Metal queue: the handles `mlx.zig` routes here in place of MLX arrays.
//!
//! Top-level Cooler engine orchestration wiring the acyclic `src/tensor/` leaves:
//! - `storage.zig` (tensor/store types, box pool, mapped/slab storage, MLX import & lend queue)
//! - `pass.zig` (Metal pass scheduling, dependency-level hazards, RDMA sync, profiling, late tracking)
//! - `pool.zig` (size-class buffer pool, budget/trim/eviction, pool gate, peak tracking, fault/poison)
//! - `arena.zig` (D97 wide/narrow arenas, first-fit region & host-ring replicas, tail lease, suspend/resume)
//!
//! Eager: an op encodes its dispatch into the open pass at once and returns a tensor over the output buffer. A view
//! (reshape, slice, transpose) is arithmetic on the host and encodes nothing. `submit` hands the pass to the GPU,
//! `sync` waits for everything submitted; a host read of a tensor's bytes syncs first.
//!
//! One thread drives the engine, the inference thread, as it does MLX.

const std = @import("std");
const builtin = @import("builtin");
const metal = @import("../metal.zig");
const mlx = @import("../mlx.zig");
const fill_marks = @import("../fill_marks.zig");
const plan = @import("plan/plan_api.zig");
const matmul = @import("matmul.zig");
const pool_class = @import("pool_class.zig");
const storage = @import("storage.zig");
const pass_mod = @import("pass.zig");
const pool_mod = @import("pool.zig");
const arena_mod = @import("arena.zig");

const gpa = storage.gpa;

pub const max_dims = storage.max_dims;
pub const Dtype = storage.Dtype;
pub const Error = storage.Error;
pub const Dims = storage.Dims;
pub const Store = storage.Store;
pub const MappedRelease = storage.MappedRelease;
pub const MappedSlab = storage.MappedSlab;
pub const Tensor = storage.Tensor;
pub const Pending = storage.Pending;
pub const Stats = storage.Stats;
pub const counter_page_words = storage.counter_page_words;
pub const counter_words = storage.counter_words;

pub const RdmaSync = pass_mod.RdmaSync;
pub const KernelStat = pass_mod.KernelStat;
pub const LateUnallowed = pass_mod.LateUnallowed;

pub const Peak = pool_mod.Peak;
pub const PoolGate = pool_mod.PoolGate;
pub const Uncapped = pool_mod.Uncapped;
pub const PeakAsk = pool_mod.PeakAsk;

pub const NarrowArena = arena_mod.NarrowArena;
pub const WideRefusal = arena_mod.WideRefusal;

/// The restriction behind the last `TensorUnsupported` or `TensorDtype` an op returned through `refusing`; the route
/// that reports the refusal names it once and clears it.
pub var refused_why: ?[]const u8 = null;

/// `e` for a call the port refuses, with the restriction it enforces: a string that outlives the call.
pub fn refusing(why: []const u8, e: Error) Error {
    refused_why = why;
    return e;
}

fn refusal() storage.Refusal {
    return .{ .why = &refused_why };
}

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
    return storage.itemSize(d);
}

pub fn nowNs() u64 {
    return pass_mod.nowNs();
}

/// What the engine refused last for a fill in flight: the bytes a dispatch of the pass binds, the range the fill is
/// writing, and how many dispatches the dropped pass held. For the refusal's message.
pub var refused_fill: pass_mod.RefusedFill = .{};

/// What the pool refused last for its budget: the buffer wanted, what Metal held for the pool, what the tensors in use
/// asked for, and the limit on the first of those. For the refusal's message.
pub var refused_budget: pool_mod.RefusedBudget = .{};
/// Buffers the pool refused since the process began: a caller that handles a failure reads whether memory was its cause.
pub var pool_refusals: u64 = 0;

/// What the host is building, set by the model: a pause is charged to the phase of the pass that ends it.
pub var phase: u8 = 0;

pub var rdma_cb_stride: u32 = 1;
pub var use_input_coherent: bool = false;
var rdma_sync: ?RdmaSync = null;

/// Tests set this; otherwise `SUSHI_ENGINE_KERNEL_PROF` decides, read once.
pub var kernel_prof_hook: ?bool = null;
/// Tests set this; otherwise `SUSHI_ENGINE_KERNEL_DOUBLE` decides, read when the engine starts.
pub var kernel_double_hook: ?[]const u8 = null;
/// Tests set this; otherwise `SUSHI_ENGINE_POOL_PEAK_TRACE` decides, read once.
pub var peak_trace_hook: ?bool = null;

/// An execution's passes on the arena: max dispatches per pass and max passes in flight. Tests set them.
pub var execution_pass_bounds: pass_mod.PassBounds = .{};
/// The most free bytes the pool keeps, MLX's cache limit beside it (`gpu_mem`); null keeps every free buffer.
pub var free_cap: ?u64 = null;

/// Releases of a tensor already released, since the process began: each was a defect in a caller's error path.
pub var double_releases: u64 = 0;
/// The first ask the open or last region execution was refused (`WideFull`): what it wanted and the room available.
pub var refused_wide: ?WideRefusal = null;
/// The return addresses of the last dry host read refused (`DryReadback`): the site a classification is owed.
pub var refused_readback: [8]usize = @splat(0);

/// Pipelines made since the process began, the time they took, and those made after `sealed`.
pub var pipelines: u64 = 0;
pub var pipeline_ns: u64 = 0;
pub var pipelines_late: u64 = 0;
/// Pipelines a launch took from those a manifest made ahead: no compile, so neither counted above nor late.
pub var pipelines_preloaded: u64 = 0;
pub var sealed: bool = false;
/// Where the inference thread is, for the late line: a caller's own words for the step that may make a pipeline.
pub var late_where: []const u8 = "outside a forward";

// ── Engine singleton state ──

const State = struct {
    dev: *const metal.Device,
    boxes: storage.BoxPool = .{},
    mapped: storage.MappedStorage = .{},
    sched: pass_mod.Scheduler = .{},
    pool: pool_mod.Pool = .{},
    stats: Stats = .{},
};

var state: ?State = null;
var mapped_counters: storage.MappedCounters = .{};
var lend_queue: storage.LendQueue = .{};
var profiler: pass_mod.KernelProfiler = .{};
var late_tracker: pass_mod.LateTracker = .{};
var peaks: pool_mod.PeakTracker = .{};
var arena_mgr: arena_mod.Manager = .{};

fn st() Error!*State {
    if (state == null) {
        try profiler.initDoubleEnv();
        state = .{ .dev = try metal.device() };
    }
    return &state.?;
}

fn execEnv(s: *State) pass_mod.ExecEnv {
    return .{
        .dev = s.dev,
        .stats = &s.stats,
        .narrow_mode = plan.session.mode == .narrow,
        .pass_bounds = execution_pass_bounds,
        .phase = phase,
        .rdma_cfg = rdma_sync,
        .use_input_coherent = use_input_coherent,
        .rdma_cb_stride = rdma_cb_stride,
        .refused_fill = &refused_fill,
        .counters = s.boxes.counters,
        .profiler = &profiler,
        .retired = &s.mapped.retired,
        .mapped_counters = &mapped_counters,
        .take_back_fn = takeBack,
    };
}

pub fn setRdmaSync(cfg: ?RdmaSync) void {
    rdma_sync = cfg;
    if (state) |*s| s.sched.rdma.reset();
    arena_mgr.resetRdmaSeqs();
}

pub fn stats() Stats {
    return if (state) |s| s.stats else .{};
}

pub fn gpuTimeTaken() [2]u64 {
    return if (state) |*s| s.sched.takeGpuTime(&s.stats) else .{ 0, 0 };
}

pub fn poolTotal() u64 {
    return peaks.poolTotal();
}

pub fn poolFree() u64 {
    return peaks.poolFree();
}

/// `Stats.mapped_bytes`, readable off the inference thread.
pub fn mappedTotal() u64 {
    return mapped_counters.mappedTotal();
}

/// `Stats.aliased_mapped_bytes`, readable off the inference thread.
pub fn aliasedMappedTotal() u64 {
    return mapped_counters.aliasedMappedTotal();
}

/// A pass on our queue when it keeps mappings resident (`metal.Device.touch`); nothing otherwise.
pub fn touch() void {
    const s = &(state orelse return);
    storage.MappedStorage.touch(&s.stats);
}

/// Like `touch`, waiting for Metal to finish wiring the committed residency sets before returning.
pub fn touchSync() void {
    const s = &(state orelse return);
    storage.MappedStorage.touchSync(&s.stats);
}

pub fn poolPeak(which: Peak) u64 {
    return peaks.poolPeak(which);
}

/// The high-water of what the pool holds, its free buffers included: what Metal counts against the device.
pub fn poolHeldPeak(which: Peak) u64 {
    return peaks.poolHeldPeak(which);
}

/// Both high-waters start again from now: in use, and held.
pub fn resetPoolPeak(which: Peak) void {
    peaks.resetPoolPeak(which);
}

// ── Kernel profile ──

pub fn kernelProfOn() bool {
    return profiler.kernelProfOn(kernel_prof_hook);
}

/// The kernels dispatched since the last reset, longest total GPU time first. Valid until the next call; the
/// caller has synced.
pub fn kernelProfile() []const KernelStat {
    if (state) |*s| s.sched.flushSpans(&s.stats, &profiler);
    return profiler.sortedView();
}

pub fn resetKernelProfile() void {
    if (state) |*s| s.sched.flushSpans(&s.stats, &profiler);
    profiler.reset();
}

/// Debug lines for the profile, `per` forwards to the totals; nothing while the switch is off.
pub fn logKernelProfile(per: f64) void {
    if (!kernelProfOn()) return;
    profiler.logProfile(kernel_prof_hook, kernelProfile(), per);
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

// ── Pool orchestration & test fault/poison hooks ──

/// TEST-ONLY, `mlx.fault` for the engine's allocations: `arm(k)` makes the pool refuse its k-th buffer from here with
/// `PoolOverBudget`, so a test walks every error path of a forward without patching it. Compiled only under test.
pub const fault = struct {
    var inner: pool_mod.FaultInjector = .{};
    /// Recording for a sweep by site (`mlx.sweepPoints`).
    pub var sites: mlx.FaultSites = .{};

    pub fn arm(k: u64) void {
        inner.arm(&sites, k);
    }

    /// Refuses every ask until `disarm`, as a pool with nothing left does.
    pub fn armEvery() void {
        inner.armEvery(&sites);
    }

    pub fn disarm() void {
        inner.disarm(&sites);
    }

    /// Refuses the buffer of the n-th ask at `p.site`, whatever order the asks come in.
    pub fn armAt(p: mlx.FaultSites.SitePoint) void {
        inner.armAt(&sites, p);
    }

    pub fn armed() bool {
        return inner.armed(&sites);
    }

    /// Buffers the pool was asked for since the process began: the difference over a request is its sweep's length.
    pub fn count() u64 {
        return inner.count();
    }

    fn hit() bool {
        return inner.hit(&sites);
    }
};

/// TEST-ONLY: with `byte` set, the pool writes it over every buffer it hands out, and `free` writes it over the free ones.
pub const poison = struct {
    pub var byte: ?u8 = null;
    /// Reused buffers handed out as they were: the open pass's predecessors still bound them.
    pub var skipped: u64 = 0;

    /// Writes `b` over every free buffer, every pass having run. The bytes written.
    pub fn free(b: u8) usize {
        const s = &(state orelse return 0);
        return s.pool.poisonFree(b, &s.sched, execEnv(s));
    }
};

/// The asks in use when the pool was fullest since the process peak's last reset.
pub fn peakTrace() []const PeakAsk {
    return peaks.peakTrace();
}

/// Debug lines for the trace: the asks in use at the pool's fullest, by call site, largest first.
pub fn logPoolPeakTrace() void {
    peaks.logPoolPeakTrace(peak_trace_hook);
}

pub fn closePool(gate: PoolGate) Error!void {
    (try st()).pool.pool_gate = gate;
}

/// The gate in force; `.open` before the engine begins, when there is no pool to gate.
pub fn poolGate() PoolGate {
    return if (state) |s| s.pool.pool_gate else .open;
}

/// `closePool` from a model's turn (`route.turnToModel`): a closed gate begins the engine, so no ask made after passes
/// it; an engine with no device has no pool to gate.
pub fn gatePool(gate: PoolGate) void {
    if (state == null and gate == .open) return;
    const s = st() catch return;
    s.pool.pool_gate = gate;
}

/// A phase that asks the pool past the seal by design (a prefill, an encode, a capture or restore until each is
/// planned): its asks pass the gate until `end`. Before the engine begins there is no gate to pass.
pub const Wide = struct {
    counted: bool,

    pub fn end(w: Wide) void {
        if (w.counted) state.?.pool.wide -= 1;
    }
};

pub fn widePhase() Wide {
    const s = &(state orelse return .{ .counted = false });
    s.pool.wide += 1;
    return .{ .counted = true };
}

/// The pool's cap in force: the in-use bytes when the budget went in plus the budget; null with none.
pub fn poolLimit() ?u64 {
    return if (state) |s| s.pool.pool_limit else null;
}

/// Releases every free buffer no pass still binds; the budget stays as it was.
pub fn trim() void {
    const s = &(state orelse return);
    s.pool.trim(&s.sched, rdma_sync, &s.stats, &peaks, takeBack);
}

/// From here Metal holds at most `bytes` for the pool beyond the buffers of the tensors in use.
pub fn budget(bytes: u64) Error!void {
    const s = &(state orelse return);
    return s.pool.budget(bytes, &s.sched, execEnv(s), &peaks);
}

/// The cap rises by the buffers that tensors of these `lens` bytes take from the pool.
pub fn room(lens: []const usize) void {
    const s = &(state orelse return);
    s.pool.room(lens);
}

/// No cap from here until `capped`.
pub fn uncapped() Uncapped {
    const s = &(state orelse return .{});
    return s.pool.uncapped(&s.stats, takeBack);
}

/// The cap `uncapped` lifted, raised by the buffers that came into use since; free buffers past it go.
pub fn capped(was: Uncapped) void {
    const s = &(state orelse return);
    s.pool.capped(was, &s.sched, rdma_sync, &s.stats, &peaks, takeBack);
}

// ── Store lifecycle & MLX lending ──

fn freeAlias(s: *State, store: *Store) void {
    const Remover = struct {
        writers: *@TypeOf(s.sched.writers),
        pub fn removeWriter(r: @This(), st_ptr: *Store) void {
            _ = r.writers.remove(st_ptr);
        }
    };
    storage.MappedStorage.freeAlias(&mapped_counters, &s.stats, store, Remover{ .writers = &s.sched.writers });
}

fn dropStore(store: *Store) void {
    store.refs -= 1;
    if (store.refs > 0) return;
    const s = &state.?;
    if (recordingOn()) noteDeath(store);
    switch (store.origin) {
        .dry => |scratch| {
            if (scratch) |b| storage.freeDryScratch(b);
            gpa.destroy(store);
        },
        .pool => |class| s.pool.dropPoolStore(store, class, &s.sched, execEnv(s), &peaks, peak_trace_hook, free_cap),
        .held => {},
        .arena => |a| arena_mgr.dropArenaStore(store, a.owner, a.at, a.len, a.host, &s.sched, execEnv(s), &arena_check.inner),
        // The buffer aliases pages someone else keeps: the last pass that binds it runs before they may go.
        .mlx, .mapped => if (store.seq > s.sched.done or (store.rdma_read_seq > 0 and rdma_sync != null and store.rdma_read_seq > pass_mod.RdmaState.doneCached(rdma_sync))) {
            s.mapped.retired.append(gpa, store) catch {
                s.sched.waitFor(store.seq, execEnv(s)) catch {};
                if (store.rdma_read_seq > 0) if (rdma_sync) |rs| rs.wait_fn(rs.ctx, store.rdma_read_seq) catch {};
                freeAlias(s, store);
            };
        } else freeAlias(s, store),
    }
}

fn twinGone(payload: ?*anyopaque) callconv(.c) void {
    lend_queue.pushFromCallback(@ptrCast(@alignCast(payload.?)));
}

fn takeBack() void {
    lend_queue.drain(dropStore);
}

/// `t` as an MLX array over the same bytes, for an op on MLX's queue: ours is waited on first.
pub fn lend(t: *Tensor) Error!mlx.mlx_array {
    if (t.twin.ctx != null) return t.twin;
    // A lent store dies on MLX's thread, at a time no recording can order.
    if (plan.session.mode != .off) return refusing("a tensor lent to MLX inside a recording", error.TensorUnsupported);
    if (t.store.escaped) return refusing("an arena store its execution left alive, lent to MLX", error.PlanEscape);
    if (t.store.origin == .arena) return refusing("an arena store lent to MLX: its bytes are an execution's", error.TensorUnsupported);
    if (mlx.engine.mlx_at_rest.on.load(.monotonic)) return error.MlxAtRest;
    if (t.offset != 0 or !t.rowContiguous() or t.pending != null) return error.NotRowContiguous;
    const s = try st();
    if (t.store.seq > s.sched.done) try s.sched.waitFor(t.store.seq, execEnv(s));
    return storage.lendTensor(t, &s.stats, twinGone);
}

// ── Tensor allocation & `into` ──

/// A row-contiguous tensor over a pool buffer whose bytes are whatever the buffer last held.
pub fn fresh(dtype: Dtype, shape: []const c_int) Error!*Tensor {
    const t = try freshFor(dtype, shape, false);
    t.store.known_zero = false;
    return t;
}

/// `fresh` for a launch's output (`kernel.launchWith`), as against its scratch: the tensor `into` named when one is
/// armed, else a new ask.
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
    /// `result` must be the named tensor's bytes, its output asked through `freshOut`.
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
    const s = try st();
    const t = try s.boxes.box();
    errdefer s.boxes.unbox(t);
    try t.setShape(shape);
    t.dtype = dtype;
    t.offset = 0;
    const nbytes = std.math.mul(usize, t.size(), itemSize(dtype)) catch return error.TensorShape;
    const len = @max(nbytes, 1);
    if (plan.arenaActive()) {
        t.store = try arena_mgr.arenaStore(
            len,
            for_host,
            plan.session.mode == .narrow,
            &s.sched,
            execEnv(s),
            &arena_check.inner,
            arena_check.byte,
            &arena_check.hits,
            &arena_check.skipped,
            &refused_wide,
            refusal(),
        );
    } else if (dryOn()) {
        t.store = try storage.dryStore(len, for_host);
    } else {
        try s.pool.gateAsk(len, &s.stats);
        t.store = try s.pool.poolStore(
            len,
            for_host,
            &s.sched,
            execEnv(s),
            &peaks,
            peak_trace_hook,
            &refused_budget,
            &pool_refusals,
            &fault.inner,
            &fault.sites,
            poison.byte,
            &poison.skipped,
        );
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

/// Whether `t`'s bytes are a dry ask's, zeros until a host writes them (`dryStore`).
pub fn dryFresh(t: *const Tensor) bool {
    return t.store.origin == .dry;
}

/// Whether `t`, an ask nothing has written yet, is zeros already (a buffer new from the device).
pub fn takeZero(t: *const Tensor) bool {
    defer t.store.known_zero = false;
    return t.store.known_zero;
}

/// `n` bytes a zero fill wrote (`Stats.zero_fill_bytes`).
pub fn noteZeroFill(n: usize) void {
    if (state) |*s| s.stats.zero_fill_bytes += n;
}

/// `t`'s bytes for a host read (`route.data`, `route.item`). In a recording, a read of bytes the execution's own
/// dispatches wrote is a readback (D10): a real one reads them, a dry one has none and is refused by name.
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

/// A readback that steers no shape (`plan.hostResult`): `t`'s bytes, and in a dry recording made-up ones under its fill.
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

/// The made-up bytes a dry recording's classified readbacks read (`hostResult`): zeros, or a ramp of distinct words.
pub const Fill = enum { zeros, ramp };

/// How a recording runs: real, on the pool and the GPU (`plan.Mode.real`), or dry, no GPU work.
pub const How = union(enum) {
    real,
    dry: struct { driver: *plan.Driver, fill: Fill = .zeros },
};

/// From here to `endRecording` every ask, death and dispatch is `recorder`'s.
pub fn beginRecording(how: How, recorder: *plan.Recorder) Error!void {
    if (arena_mgr.isSuspended()) return refusing("a recording while an execution is suspended", error.TensorUnsupported);
    if (plan.session.mode != .off) return refusing("a recording inside an execution", error.TensorUnsupported);
    if (into_next != null) return refusing("a recording begun with an `into` armed", error.TensorUnsupported);
    const s = try st();
    recording_gens += 1;
    recording = .{ .gen = recording_gens };
    switch (how) {
        .real => plan.session = .{ .mode = .real, .recorder = recorder },
        .dry => |d| {
            // A dry recording starts with nothing of a real pass open or in flight.
            try s.sched.syncState(execEnv(s));
            recording.fill = d.fill;
            plan.session = .{ .mode = .dry, .recorder = recorder, .driver = d.driver };
        },
    }
}

/// The recording's end.
pub fn endRecording() Error!void {
    if (dryOn()) {
        state.?.sched.clearHazards();
        dry_rec.clear();
    }
    plan.session = .{};
    into_next = null;
    into_taken = null;
    recording.deinit();
    recording = .{};
}

// ── Arena lifecycle & suspend/resume orchestration ──

/// Exact Metal bytes held across the shared wide arena and all live per-model narrow arenas, readable off the
/// inference thread.
pub fn arenaTotal() u64 {
    return arena_mgr.arenaTotal();
}

/// Exact Metal bytes held by the shared wide arena alone, readable off the inference thread.
pub fn wideArenaTotal() u64 {
    return arena_mgr.wideArenaTotal();
}

/// Exact Metal bytes summed across all live per-model narrow arenas, readable off the inference thread.
pub fn narrowArenaTotal() u64 {
    return arena_mgr.narrowArenaTotal();
}

/// The shared wide arena's layout; null before the first planned load.
pub fn arenaLayout() ?plan.region.Layout {
    return arena_mgr.arenaLayout();
}

/// Exact Metal bytes held by `na`.
pub fn narrowArenaBytes(na: *const NarrowArena) u64 {
    return arena_mod.Manager.narrowArenaBytes(na);
}

/// Layout of `na`.
pub fn narrowArenaLayout(na: *const NarrowArena) plan.region.Layout {
    return arena_mod.Manager.narrowArenaLayout(na);
}

/// Allocates a dedicated per-model narrow arena (`[narrow_host_ring x ring_replicas | narrow_scratch]`).
pub fn narrowArenaCreate(layout: plan.region.Layout) Error!*NarrowArena {
    const s = try st();
    return arena_mgr.narrowArenaCreate(layout, plan.session.mode != .off, s.dev, refusal());
}

/// Destroys a per-model narrow arena once none of its stores is alive, returning its exact bytes from `arenaTotal()`.
pub fn narrowArenaDestroy(na: *NarrowArena) Error!void {
    const s = try st();
    return arena_mgr.narrowArenaDestroy(na, &s.sched, execEnv(s), &arena_check.inner, refusal());
}

/// Makes the arena `layout` asks for, at a planned load's end, or keeps/grows the shared wide arena.
pub fn arenaFor(layout: plan.region.Layout) Error!void {
    const s = try st();
    return arena_mgr.arenaFor(layout, plan.session.mode != .off, plan.arenaActive(), &s.sched, execEnv(s), &arena_check.inner, refusal());
}

/// A planned load lets go of the arena: it goes with the last holder, when none of its stores is alive.
pub fn arenaRelease() Error!void {
    if (arena_mgr.isSuspended()) return refusing("the arena released while an execution is suspended", error.TensorUnsupported);
    const s = &(state orelse return);
    return arena_mgr.arenaRelease(plan.arenaActive(), &s.sched, execEnv(s), &arena_check.inner, refusal());
}

/// The page-aligned tail past `Layout.keep` in a mapped arena, ready to alias as `PageSlab`s; null without a kept tail.
pub fn arenaTail() ?[]align(std.heap.page_size_max) u8 {
    return arena_mgr.arenaTail();
}

/// Claims exclusive ownership of the mapped arena tail for aliasing (`expert_stream.installAliasedLayers`).
pub fn arenaBindTail() Error![]align(std.heap.page_size_max) u8 {
    return arena_mgr.arenaBindTail(refusal());
}

/// Releases the borrower's claim on the mapped arena tail after all aliased slabs have been destroyed.
pub fn arenaUnbindTail() void {
    arena_mgr.arenaUnbindTail();
}

/// True while the tail past `Layout.keep` is leased from its borrower for GPU use.
pub fn arenaLeaseHeld() bool {
    return arena_mgr.arenaLeaseHeld();
}

/// Leases the arena's tail past `Layout.keep` to the GPU after its borrower drains its aliased slabs.
pub fn arenaTakeLease() Error!void {
    return arena_mgr.arenaTakeLease(plan.arenaActive(), refusal());
}

/// Waits for any pass touching the arena's tail to complete and returns the tail lease to the borrower.
pub fn arenaReturnLease() Error!void {
    if (arena_mgr.isSuspended()) return refusing("a tail lease returned while an execution is suspended", error.TensorUnsupported);
    const s = try st();
    return arena_mgr.arenaReturnLease(plan.arenaActive(), &s.sched, execEnv(s), refusal());
}

/// TEST-ONLY, the arena's `poison`: with `byte` set, a place is handed out over `byte` once every pass before it has run,
/// and its guard (`Layout.guard`) holds a canary. A canary found changed counts in `hits`.
pub const arena_check = struct {
    pub var byte: ?u8 = null;
    pub var hits: u64 = 0;
    /// Places handed out unpoisoned: a tenant before them is still in the open pass, which an op may be encoding.
    pub var skipped: u64 = 0;
    var inner: arena_mod.GuardCheck = .{};
};

/// Saved execution context held on the caller's stack while a hosted narrow execution runs on another `NarrowArena`.
pub const SavedExecution = struct {
    session: plan.Session,
    arena: arena_mod.SavedArena,
    into_next: ?*Tensor,
    into_taken: ?*const Store,
    refused_wide: ?WideRefusal,
    refused_why: ?[]const u8,
    phase: u8,
    wide_phase: u32,
    exact_f32: bool,
};

/// True while a Metal compute pass is currently open on the engine queue.
pub fn hasOpenPass() bool {
    const s = &(state orelse return false);
    return s.sched.hasOpenPass();
}

/// True while an outer execution context is suspended via `suspendExecution()`.
pub fn isSuspended() bool {
    return arena_mgr.isSuspended();
}

/// TEST-ONLY: resets leaked suspension state so a failing test does not poison subsequent tests.
pub fn resetSuspendedForTest() void {
    if (comptime !builtin.is_test) return;
    if (!arena_mgr.isSuspended()) return;
    arena_mgr.resetSuspendedForTest();
    plan.session = .{};
    into_next = null;
    into_taken = null;
    if (state) |*s| s.pool.wide = 0;
    _ = matmul.swapExactF32(false);
}

/// True when `suspendExecution()` preconditions hold (active narrow/wide execution, no open pass, no armed `into`,
/// no nested suspension).
pub fn canSuspendExecution() bool {
    if (arena_mgr.isSuspended()) return false;
    if (plan.session.mode != .narrow and plan.session.mode != .wide) return false;
    if (arena_mgr.active_arena == null) return false;
    if (into_next != null or into_taken != null) return false;
    const s = &(state orelse return false);
    if (s.sched.pass != null or s.sched.next_in.count() != 0 or s.sched.next_out.count() != 0) return false;
    return true;
}

/// Suspends the active narrow or wide execution on the inference thread so another model's narrow execution can run
/// on its own `NarrowArena`.
pub fn suspendExecution() Error!SavedExecution {
    if (arena_mgr.isSuspended()) return refusing("nested execution suspension", error.TensorUnsupported);
    if (plan.session.mode != .narrow and plan.session.mode != .wide)
        return refusing("suspendExecution outside a narrow or wide execution", error.TensorUnsupported);
    const ar = arena_mgr.active_arena orelse return refusing("suspendExecution without an active arena", error.TensorUnsupported);
    if (into_next != null or into_taken != null)
        return refusing("suspendExecution with an armed `into`", error.TensorUnsupported);
    const s = try st();
    if (s.sched.pass != null or s.sched.next_in.count() != 0 or s.sched.next_out.count() != 0)
        return refusing("suspendExecution with an open Metal compute pass", error.TensorUnsupported);

    const saved: SavedExecution = .{
        .session = plan.session,
        .arena = arena_mgr.suspendState(ar),
        .into_next = into_next,
        .into_taken = into_taken,
        .refused_wide = refused_wide,
        .refused_why = refused_why,
        .phase = phase,
        .wide_phase = s.pool.wide,
        .exact_f32 = matmul.swapExactF32(false),
    };
    plan.session = .{};
    into_next = null;
    into_taken = null;
    refused_wide = null;
    refused_why = null;
    s.pool.wide = 0;
    return saved;
}

/// Resumes a suspended execution context once hosted work has finished and closed any Metal pass.
pub fn resumeExecution(saved: SavedExecution) void {
    const s = &state.?;
    std.debug.assert(s.sched.pass == null);
    std.debug.assert(s.sched.next_in.count() == 0 and s.sched.next_out.count() == 0);
    std.debug.assert(plan.session.mode == .off);
    std.debug.assert(into_next == null and into_taken == null);

    arena_mgr.resumeState(saved.arena);
    plan.session = saved.session;
    into_next = saved.into_next;
    into_taken = saved.into_taken;
    refused_wide = saved.refused_wide;
    refused_why = saved.refused_why;
    phase = saved.phase;
    s.pool.wide = saved.wide_phase;
    _ = matmul.swapExactF32(saved.exact_f32);
}

/// Begins a planned narrow execution (decode, verify, draft, joined, sample) on the shared D97 arena region.
pub fn beginNarrow() Error!void {
    return beginRegion(.narrow, null, 0);
}

/// Begins a planned narrow execution on a dedicated per-model `NarrowArena`.
pub fn beginNarrowOn(target: *NarrowArena) Error!void {
    return beginRegion(.narrow, target, 0);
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
pub fn beginWide() Error!void {
    return beginWideBand(0);
}

/// Begins a planned wide execution whose scratch asks of at most `band_limit` bytes take the band down from the
/// region's top (`plan.region.Split`); its region is sized by `plan.region.needSplit` with the same limit.
pub fn beginWideBand(band_limit: u64) Error!void {
    return beginRegion(.wide, null, band_limit);
}

/// Ends a planned wide execution; refuses with `PlanEscape` if any store of it remains alive.
pub fn endWide() Error!void {
    return endRegion();
}

/// Aborts a planned wide execution; any live stores become escaped.
pub fn abortWide() void {
    abortRegion();
}

fn beginRegion(mode: plan.Mode, target: ?*NarrowArena, band_limit: u64) Error!void {
    std.debug.assert(mode == .narrow or mode == .wide);
    if (plan.session.mode != .off) return refusing("an execution begun inside a recording or another execution", error.TensorUnsupported);
    if (into_next != null) return refusing("an execution begun with an `into` armed", error.TensorUnsupported);
    const kind: arena_mod.ExecutionKind = if (mode == .narrow) .narrow else .wide;
    const s = try st();
    try arena_mgr.beginRegion(kind, target, band_limit, false, false, &s.sched, rdma_sync, &s.stats, &refused_wide, refusal());
    plan.session = .{ .mode = mode };
}

fn endRegion() Error!void {
    const s = &state.?;
    const was_wide = plan.session.mode == .wide;
    defer {
        plan.session = .{};
        into_next = null;
        into_taken = null;
    }
    try arena_mgr.endRegion(was_wide, &s.sched, execEnv(s), &arena_check.inner, arena_check.byte, &arena_check.hits, refusal());
}

fn abortRegion() void {
    const s = &(state orelse return);
    const was_wide = plan.session.mode == .wide;
    if (!arena_mgr.abortRegion(was_wide, &s.sched, execEnv(s), &arena_check.inner, arena_check.byte, &arena_check.hits)) return;
    plan.session = .{};
    into_next = null;
    into_taken = null;
}

// ── Host, mapped, slab, view, and MLX-import constructors ──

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

/// A handle on the engine's counter page, u32 [counter_page_words], zero when Metal makes it and held for the process.
pub fn counterPage() Error!*Tensor {
    const s = try st();
    return s.boxes.counterPage(s.dev);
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

/// A tensor over `ptr`, page-aligned memory its maker mapped and filled: no copy, and the pages are wired once.
pub fn wrapMapped(ptr: [*]u8, dtype: Dtype, shape: []const c_int, payload: ?*anyopaque, release_fn: MappedRelease) Error!*Tensor {
    const s = try st();
    return storage.MappedStorage.wrapMappedInner(&s.boxes, &mapped_counters, &s.stats, ptr, dtype, shape, payload, release_fn, false);
}

/// Like `wrapMapped`, for pages already owned and accounted for under another Metal buffer (e.g. static arena tail).
pub fn wrapMappedAliased(ptr: [*]u8, dtype: Dtype, shape: []const c_int, payload: ?*anyopaque, release_fn: MappedRelease) Error!*Tensor {
    const s = try st();
    return storage.MappedStorage.wrapMappedInner(&s.boxes, &mapped_counters, &s.stats, ptr, dtype, shape, payload, release_fn, true);
}

/// `wrapMapped` for a state owner's buffer (a request's `Media`): written in place by an op while it is sole.
pub fn wrapOwned(ptr: [*]u8, dtype: Dtype, shape: []const c_int, payload: ?*anyopaque, release_fn: MappedRelease) Error!*Tensor {
    const t = try wrapMapped(ptr, dtype, shape, payload, release_fn);
    t.store.origin.mapped.owned = true;
    return t;
}

/// Wraps a page-aligned mapping (`ptr[0..len]`) ONCE as a shared `MappedSlab` holding one `metal.Buffer`.
pub fn createMappedSlab(ptr: [*]u8, len: usize, payload: ?*anyopaque, release_fn: MappedRelease) Error!*MappedSlab {
    const s = try st();
    return storage.MappedStorage.createMappedSlab(&mapped_counters, &s.stats, ptr, len, payload, release_fn);
}

/// Drops one reference on `slab`; when the last reference dies, releases its `metal.Buffer` and invokes `release_fn`.
pub fn releaseMappedSlab(slab: *MappedSlab) void {
    storage.MappedStorage.releaseMappedSlab(slab, &mapped_counters, if (state) |*s| &s.stats else null);
}

/// A tensor over `[offset .. offset + nbytes]` inside an existing `MappedSlab`.
pub fn wrapMappedSlice(slab: *MappedSlab, offset: usize, dtype: Dtype, shape: []const c_int) Error!*Tensor {
    const s = try st();
    return storage.MappedStorage.wrapMappedSlice(&s.boxes, slab, offset, dtype, shape);
}

const Core = @This();

const MoveHooks = struct {
    s: *State,

    pub fn takeBack(_: MoveHooks) void {
        Core.takeBack();
    }

    pub fn done(h: MoveHooks) u64 {
        return h.s.sched.done;
    }

    pub fn sync(h: MoveHooks) Error!void {
        return h.s.sched.syncState(execEnv(h.s));
    }

    pub fn untrackPeak(_: MoveHooks, store: *const Store) void {
        peaks.removeLive(peak_trace_hook, store);
    }

    pub fn dropStore(_: MoveHooks, old: *Store) void {
        Core.dropStore(old);
    }
};

/// Moves the pool buffer under `t` into the mapping at `ptr` (`len` bytes, at least the store's).
pub fn moveToMapped(t: *Tensor, ptr: [*]u8, len: usize, payload: ?*anyopaque, release_fn: MappedRelease) Error!void {
    const s = try st();
    return storage.MappedStorage.moveToMappedInner(t, &mapped_counters, &s.stats, refusal(), ptr, len, payload, release_fn, false, MoveHooks{ .s = s });
}

/// Like `moveToMapped`, assuming the caller already called `core.sync()` after all GPU ops producing `t`.
pub fn moveToMappedSynced(t: *Tensor, ptr: [*]u8, len: usize, payload: ?*anyopaque, release_fn: MappedRelease) Error!void {
    const s = try st();
    return storage.MappedStorage.moveToMappedInner(t, &mapped_counters, &s.stats, refusal(), ptr, len, payload, release_fn, true, MoveHooks{ .s = s });
}

/// Like `moveToMapped`, moving `t`'s pool store into `[offset .. offset + store.len]` of `slab`.
pub fn moveToMappedSlice(t: *Tensor, slab: *MappedSlab, offset: usize, already_synced: bool) Error!void {
    const s = try st();
    return storage.MappedStorage.moveToMappedSlice(t, refusal(), slab, offset, already_synced, MoveHooks{ .s = s });
}

/// Another tensor on `base`'s bytes, to be given its own shape, strides and offset.
pub fn share(base: *const Tensor) Error!*Tensor {
    const s = try st();
    return s.boxes.share(base);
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
    state.?.boxes.unbox(t);
}

/// A tensor over the memory of an MLX array, evaluated here if it was not; no copy.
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
    return storage.MappedStorage.importMlxArray(&s.boxes, &s.stats, a, dims);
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
    state.?.boxes.unbox(from);
}

/// Whether no one else reads `store`'s bytes, so that a write into them changes nothing another holder sees.
pub fn sole(store: *const Store) Error!bool {
    return storage.sole(store);
}

pub fn countUpdate(in_place: bool) void {
    const s = &state.?.stats;
    if (in_place) s.updates_in_place += 1 else s.updates_copied += 1;
}

pub fn newPending(update: *Tensor, start: []const c_int, stop: []const c_int) Error!*Pending {
    return storage.newPending(update, start, stop);
}

pub fn freePending(p: *Pending) void {
    release(p.update);
    gpa.destroy(p);
}

// ── Passes & host synchronization ──

/// The open pass, begun now if none is.
pub fn pass() Error!metal.Pass {
    const s = try st();
    if (dryOn()) return .{ .pool = null, .cmd = null, .encoder = null, .rec = &dry_rec };
    return s.sched.openPass(execEnv(s), kernelProfOn());
}

/// Binds the bytes of `t`, which the dispatch being encoded reads, at `index` of the open pass.
pub fn bind(p: metal.Pass, t: *const Tensor, index: usize) void {
    const s = &state.?;
    const dry = dryOn();
    const tail_range = if (!dry and !t.store.escaped) arena_mod.noteBindTail(t, s.sched.seq) else null;
    s.sched.bind(p, t, index, dry, kernelProfOn(), tail_range);
}

/// `bind` for bytes the dispatch being encoded writes.
pub fn bindOut(p: metal.Pass, t: *const Tensor, index: usize) void {
    const s = &state.?;
    const dry = dryOn();
    const tail_range = if (!dry and !t.store.escaped) arena_mod.noteBindTail(t, s.sched.seq) else null;
    s.sched.bindOut(p, t, index, dry, kernelProfOn(), tail_range);
}

/// `bindOut` for a write that misses every element the dispatches before it write to `t`.
pub fn bindOutDisjoint(p: metal.Pass, t: *const Tensor, index: usize) void {
    const s = &state.?;
    const dry = dryOn();
    const tail_range = if (!dry and !t.store.escaped) arena_mod.noteBindTail(t, s.sched.seq) else null;
    s.sched.bindOutDisjoint(p, t, index, dry, kernelProfOn(), tail_range);
}

fn beforeDispatch() void {
    const s = &state.?;
    s.sched.beforeDispatch(&s.stats, dryOn(), &dry_rec, s.boxes.counters, recordingOn(), recording.gen, kernelProfOn(), &profiler);
}

/// Records the dispatch whose buffers were just bound, at its level in the pass.
pub fn dispatch(p: metal.Pass, grid: metal.Size, group: metal.Size) void {
    beforeDispatch();
    if (dryOn()) return;
    p.dispatch(grid, group);
    if (profiler.kernelDoubled(kernel_double_hook, &state.?.stats)) {
        state.?.sched.doubledLevel();
        p.dispatch(grid, group);
    }
}

/// `dispatch` with `grid` in threadgroups.
pub fn dispatchGroups(p: metal.Pass, grid: metal.Size, group: metal.Size) void {
    beforeDispatch();
    if (dryOn()) return;
    p.dispatchGroups(grid, group);
    if (profiler.kernelDoubled(kernel_double_hook, &state.?.stats)) {
        state.?.sched.doubledLevel();
        p.dispatchGroups(grid, group);
    }
}

/// The pipeline `pipeline`, named `name`, was made since `t0`.
pub fn madePipeline(name: []const u8, t0: u64, pipeline: metal.Pipeline) void {
    const ns = nowNs() - t0;
    profiler.nameOf(name, pipeline);
    pipelines += 1;
    pipeline_ns += ns;
    const log = @import("../log.zig");
    if (!sealed) return log.debug("[engine] compiled {s}\n", .{name});
    pipelines_late += 1;
    if (comptime builtin.is_test) noteLate(name);
    log.warn("[engine] compiled inside a request ({d} ms, {s}): {s}\n", .{ ns / std.time.ns_per_ms, late_where, name });
}

/// The test that calls this compiles after the seal on purpose, for `why`; the allowance ends with the test.
pub fn allowLate(why: []const u8) void {
    late_tracker.allowLate(why);
}

pub fn warmSkipped() void {
    late_tracker.warmSkipped();
}

pub fn warmSkippedEnd() void {
    late_tracker.warmSkippedEnd();
}

pub fn warmSkippedLoads() usize {
    return late_tracker.warmSkippedLoads();
}

/// Resets `warm_skipped` down to `kept` if a test leaked warm-skipped loads; returns the leaked count (0 if none).
pub fn takeLeakedWarmSkipped(kept: usize) usize {
    return late_tracker.takeLeakedWarmSkipped(kept);
}

/// Tests only: sets `warm_skipped` to an exact value while holding `late_mu` (for restoring unit-test state).
pub fn setWarmSkippedForTest(n: usize) void {
    late_tracker.setWarmSkippedForTest(n);
}

/// A pipeline named `name` was made after the seal, in a test process.
pub fn noteLate(name: []const u8) void {
    late_tracker.noteLate(name);
}

/// The late pipelines the test did not allow: an owned copy of their count and first name.
pub fn takeLateUnallowed() ?LateUnallowed {
    return late_tracker.takeLateUnallowed();
}

/// The first late pipelines' names in a test process, for a test that finds one to say which.
pub const late_names = struct {
    pub const Snapshot = pass_mod.LateNamesSnapshot;

    /// Copies up to `out.len` bytes of the recorded late pipeline names into `out` while holding `late_mu`.
    pub fn copy(out: []u8) []const u8 {
        return late_tracker.copyNames(out);
    }

    /// An owned value copy of the recorded late pipeline names snapshotted while holding `late_mu`.
    pub fn snapshot() Snapshot {
        return late_tracker.snapshotNames();
    }

    pub fn clear() void {
        late_tracker.clearNames();
    }
};

/// `pipeline`, which a manifest made ahead, is first used as `name`.
pub fn preloadedPipeline(name: []const u8, pipeline: metal.Pipeline) void {
    profiler.nameOf(name, pipeline);
    pipelines_preloaded += 1;
}

/// The most dispatches one pass held and the most passes in flight at once since the last take; both start again.
pub fn takePassHighs() pass_mod.Scheduler.PassHighs {
    const s = &(state orelse return .{ .longest = 0, .flying = 0 });
    return pass_mod.Scheduler.takePassHighs(&s.stats);
}

/// Hands the open pass to the GPU without waiting for it.
pub fn submit() Error!void {
    const s = try st();
    return s.sched.submit(execEnv(s));
}

/// Hands the open pass to the GPU signaling `gpu_done_buf` at `rdma_seq` after making `src` coherent.
pub fn submitForRdma(src: *const Tensor, dst: *Tensor, rdma_seq: u64) Error!void {
    const s = try st();
    return s.sched.submitForRdma(src, dst, rdma_seq, execEnv(s), kernelProfOn());
}

/// Dispatches encoded into the open pass and not yet handed to the GPU.
pub fn openDispatches() u32 {
    const s = &(state orelse return 0);
    return s.sched.openDispatches();
}

/// Submits the open pass and waits until the GPU has run everything submitted.
pub fn sync() Error!void {
    const s = try st();
    return s.sched.syncState(execEnv(s));
}

/// The forward evaluated an array: a recording marks the wait, and an arena execution waits for every pass submitted
/// and gives back its host ring's bytes past the highest host ask still alive (`plan_region`).
pub fn evalPoint() Error!void {
    if (recordingOn()) plan.session.recorder.?.wait() catch return error.OutOfMemory;
    if (!plan.arenaActive()) return;
    const s = try st();
    try s.sched.syncState(execEnv(s));
    arena_mgr.resetHostRingAfterEval();
}

/// A store over an MLX array that waits for a pass of ours is freed now, its passes waited on.
pub fn settleMlxAliases() void {
    const s = &(state orelse return);
    if (!s.mapped.hasRetiredMlx()) return;
    s.sched.syncState(execEnv(s)) catch {};
}

/// Ends the open pass and waits for everything submitted; nothing when the engine never ran.
pub fn close() void {
    const s = &(state orelse return);
    s.sched.syncState(execEnv(s)) catch {};
    metal.commitResident();
    s.sched.readGpuSpans(&s.stats, &profiler, 0);
}

/// No pass is open and none is running.
pub fn idle() bool {
    const s = &(state orelse return true);
    return s.sched.idle();
}

/// Whether every pass that binds `t`'s bytes has run.
pub fn settled(t: *const Tensor) bool {
    return state.?.sched.settled(t);
}

/// `fresh` for a tensor the host fills: its buffer is one no submitted pass still binds.
pub fn freshForHost(dtype: Dtype, shape: []const c_int) Error!*Tensor {
    return freshFor(dtype, shape, true);
}

/// `t`'s bytes for the host to read once the pass that last wrote them has run. Row-contiguous tensors only.
pub fn hostRead(t: *const Tensor) Error![]u8 {
    const s = try st();
    return s.sched.hostRead(t, dryOn(), refusal(), execEnv(s));
}

/// Waits only until the submitted pass that last wrote `t` finishes on the GPU, leaving later submitted passes
/// in flight and skipping `evalPoint`.
pub fn waitWritten(t: *const Tensor) Error!void {
    const s = try st();
    return s.sched.waitWritten(t, execEnv(s));
}

/// `t`'s bytes on the host once every pass that binds them has run, for the host to write. Row-contiguous tensors only.
pub fn hostBytes(t: *const Tensor) Error![]u8 {
    const s = try st();
    return s.sched.hostBytes(t, dryOn(), refusal(), execEnv(s));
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
    try t.expect(stats().pool_bytes - held0 <= in_use + pass_mod.pass_freed_cap + 2 * 8 * 1024 * 1024);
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

test "under a budget the pool gives its free buffers up for a new one, and refuses what does not fit" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const s = try st();
    const was = s.pool.pool_limit;
    defer s.pool.pool_limit = was;
    const mb = 1 << 20;
    // Nothing free to start with, so the free lists hold only what this test returns.
    try sync();
    try budget(0);
    s.pool.pool_limit = null;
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
    try t.expectEqual(@as(usize, 0), s.pool.free[pool_class.classOf(7 * mb + 5)].items.len);
    try t.expectEqual(@as(usize, 1), s.pool.free[pool_class.classOf(5 * mb + 5)].items.len);
    // A new size inside the budget takes the room of the free buffer.
    const c = try fresh(.uint8, &.{4 * mb + 5});
    try t.expectEqual(@as(usize, 0), s.pool.free[pool_class.classOf(5 * mb + 5)].items.len);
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
    const was = s.pool.pool_limit;
    defer s.pool.pool_limit = was;
    const mb = 1 << 20;
    try sync();
    trim();
    // A tensor one byte past a size class holds its whole next class: 4 MB more than it asks at 64 MB.
    const held = try fresh(.uint8, &.{64 * mb + 1});
    defer release(held);
    try t.expect(pool_class.classBytes(pool_class.classOf(64 * mb + 1)) - (64 * mb + 1) > 3 * mb);
    const want = pool_class.classBytes(pool_class.classOf(8 * mb));
    try budget(want);
    const made = try fresh(.uint8, &.{8 * mb});
    release(made);
}

test "under a budget the pool hands the open pass over for the free buffers it binds, rather than refuse" {
    const t = std.testing;
    _ = metal.device() catch return error.SkipZigTest;
    const ops = @import("ops.zig");
    const s = try st();
    const was = s.pool.pool_limit;
    defer s.pool.pool_limit = was;
    try sync();
    trim();
    const mb = 1 << 20;
    const x = try fresh(.float32, &.{ 2048, 1024 });
    @memset(try hostBytes(x), 0);
    // The open pass binds x, so its buffer, freed, cannot go until that pass is handed over.
    const y = try ops.unary(.negative, x);
    defer release(y);
    release(x);
    try t.expect(s.sched.pass != null);
    const want = pool_class.classBytes(pool_class.classOf(7 * mb));
    s.pool.pool_limit = s.stats.pool_bytes - pool_class.classBytes(pool_class.classOf(8 * mb)) + want;
    const z = try fresh(.uint8, &.{7 * mb});
    release(z);
    try t.expect(s.stats.pool_bytes <= s.pool.pool_limit.?);
}

test "what is built with the cap lifted stays, and the cap comes back raised by it" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = try st();
    const was = s.pool.pool_limit;
    defer s.pool.pool_limit = was;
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
    try t.expectEqual(lifted.limit.? + pool_class.classBytes(pool_class.classOf(3 * mb)), s.pool.pool_limit.?);
    try t.expectEqual(@as(usize, 0), s.pool.free[pool_class.classOf(5 * mb)].items.len);
    try t.expectError(error.PoolOverBudget, fresh(.uint8, &.{3 * mb}));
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
    try t.expectEqual(arena_mgr.arena.?.buffer.allocatedSize(), arenaTotal());
    const laid = arena_mgr.arena.?.layout.arenaBytes();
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
    try t.expectEqual(@as(u32, 2), s.sched.rec.next_level);
    bind(p, b, 0);
    beforeDispatch();
    try t.expectEqual(@as(u32, 4), s.sched.rec.next_level);
    bind(p, b, 0);
    bind(p, b, 1);
    beforeDispatch();
    try t.expectEqual(@as(u32, 4), s.sched.rec.next_level);
    bind(p, b, 0);
    bindOut(p, b, 1);
    beforeDispatch();
    try t.expectEqual(@as(u32, 6), s.sched.rec.next_level);
    bind(p, b, 0);
    beforeDispatch();
    try t.expectEqual(@as(u32, 8), s.sched.rec.next_level);
    try submit();
    p = try pass();
    bind(p, b, 0);
    beforeDispatch();
    try t.expectEqual(@as(u32, 2), s.sched.rec.next_level);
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
    try t.expect(storage.lendsOnce(base));

    const sliced = try ops_mod.slice(base, &.{ 1, 0 }, &.{ 4, 4 }, &.{ 1, 1 });
    defer release(sliced);
    try t.expect(sliced.offset != 0);
    try t.expect(!storage.lendsOnce(sliced));

    const trans = try ops_mod.transpose(base, &.{ 1, 0 });
    defer release(trans);
    try t.expect(!trans.rowContiguous());
    try t.expect(!storage.lendsOnce(trans));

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
        try t.expect(storage.lendsOnce(pooled));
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
            p.done_at_release = cur.sched.done;
            p.flying_at_release = cur.sched.flying.items.len;
            p.pass_open_at_release = cur.sched.pass != null;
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
    const pass1_seq = s.sched.seq - 1;
    try t.expectEqual(@as(usize, 1), s.sched.flying.items.len);
    const out2 = try ops_mod.unary(.negative, mapped_t);
    defer release(out2);
    try t.expect(s.sched.pass != null);
    s.mapped.retired.shrinkAndFree(gpa, s.mapped.retired.items.len);
    s.sched.flying.shrinkAndFree(gpa, s.sched.flying.items.len);
    try t.expectEqual(s.mapped.retired.items.len, s.mapped.retired.capacity);
    try t.expectEqual(s.sched.flying.items.len, s.sched.flying.capacity);
    {
        storage.test_host_alloc.fail_alloc = true;
        defer storage.test_host_alloc.fail_alloc = false;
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
    const pool_pass1_seq = s.sched.seq - 1;
    try t.expectEqual(@as(usize, 1), s.sched.flying.items.len);
    const pout2 = try ops_mod.unary(.negative, pooled);
    defer release(pout2);
    try t.expect(s.sched.pass != null);
    s.pool.free[class].shrinkAndFree(gpa, s.pool.free[class].items.len);
    s.sched.flying.shrinkAndFree(gpa, s.sched.flying.items.len);
    try t.expectEqual(s.pool.free[class].items.len, s.pool.free[class].capacity);
    try t.expectEqual(s.sched.flying.items.len, s.sched.flying.capacity);
    {
        storage.test_host_alloc.fail_alloc = true;
        defer storage.test_host_alloc.fail_alloc = false;
        pooled_released = true;
        release(pooled);
    }
    try t.expect(s.sched.done >= pool_pass1_seq);
    try t.expectEqual(@as(usize, 0), s.sched.flying.items.len);
    try t.expect(s.sched.pass == null);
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
        release(w_gap); // leaves a live first-fit gap inside suspended `region.split`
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
    const guards_before = arena_check.inner.guards.items.len;

    try beginNarrowOn(na);
    var n_open = true;
    errdefer if (n_open) abortNarrow();
    const x = try fresh(.float32, &.{4});
    release(x);
    try t.expect(arena_check.inner.guards.items.len > guards_before);
    // Clearing arena_check.byte before endNarrow must still purge `na`'s guards on leaveRegion!
    arena_check.byte = null;
    n_open = false;
    try endNarrow();
    try t.expectEqual(guards_before, arena_check.inner.guards.items.len);

    // Destroying na also purges any guards belonging to it.
    try arena_check.inner.guards.append(gpa, .{ .ar = na, .lo = 0, .hi = 16, .store = null });
    try narrowArenaDestroy(na);
    na_live = false;
    for (arena_check.inner.guards.items) |g| try t.expect(g.ar != na);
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
    const seq_before_submit = s.sched.seq;
    try submitForRdma(xc, y, 1);
    // Dropping xc returns its scratch to region.split gaps with mark = seq_before_submit.
    release(xc);

    // Reusing xc's gap in the next pass arms pass_wait_rdma and binds y without a host wait.
    const next_scratch = try fresh(.float32, &.{4});
    const y2 = try ops.binary(.add, y, y);
    try t.expect(s.sched.rdma.pass_wait_rdma >= 1);
    try t.expect(s.sched.rdma.rdma_pending_src_seq >= seq_before_submit);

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
    const was_limit = s.pool.pool_limit;
    s.pool.pool_limit = null;
    defer s.pool.pool_limit = was_limit;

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
    const src_class = pool_class.classOf(src_store.len);
    const pass10_seq = s.sched.seq;
    try submitForRdma(src, dst, 1);

    // Pass 11 binds dst and encodes fence_wait(rdma_done_buf, 1), advancing gpu_waited_rdma = 1
    // while rdma_done_buf is still 0. Release src after y's allocation so y cannot pop src_store.
    const y = try ops.unary(.negative, dst);
    var y_released = false;
    defer if (!y_released) release(y);
    release(src);
    try submit();
    try t.expectEqual(@as(u64, 1), s.sched.rdma.gpu_waited_rdma);

    // Wait only for Pass 10 so src_store.seq <= s.sched.done while RDMA worker is still reading src_store.
    try s.sched.waitFor(pass10_seq, execEnv(s));
    try t.expect(src_store.seq <= s.sched.done);
    try t.expectEqual(@as(u32, 0), rdma_ptr.load(.acquire));

    // Neither evict() nor poolStore(for_host=true) may touch src_store before rdma_done_buf reaches 1.
    try t.expect(!s.pool.evict(base_pool_bytes, &s.sched, rdma_sync, &s.stats, &peaks));
    try t.expect(std.mem.indexOfScalar(*Store, s.pool.free[src_class].items, src_store) != null);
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
    try t.expect(s.pool.evict(base_pool_bytes, &s.sched, rdma_sync, &s.stats, &peaks));
    try t.expectEqual(@as(?usize, null), std.mem.indexOfScalar(*Store, s.pool.free[src_class].items, src_store));
}

test "cross-region beginNarrow -> leaveNarrow -> beginNarrow protects rdma_pending_src_rdma_seq after region.split reset" {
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
    const ar = &arena_mgr.arena.?;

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
    try t.expectEqual(@as(u64, 0), s.sched.rdma.gpu_waited_rdma);
    try t.expectEqual(@as(u64, 1), s.sched.rdma.rdma_pending_src_rdma_seq);
    try endNarrow();
    narrow_open = false;
    try t.expectEqual(@as(u64, 1), ar.scratch_rdma_seq);

    // Execution 2: region.split resets to offset 0 (gap_mark == 0), yet pass_wait_rdma must still arm for RDMA 1.
    try beginNarrow();
    narrow_open = true;
    try t.expect(s.sched.rdma.pass_wait_rdma >= 1);
    const next_scratch = try fresh(.float32, &.{4});
    try t.expectEqual(xc_at, next_scratch.store.at);
    try t.expect(s.sched.rdma.pass_wait_rdma >= 1);
    const z = try ops.unary(.negative, next_scratch);
    try submit();
    try t.expect(s.sched.rdma.gpu_waited_rdma >= 1);
    release(z);
    release(next_scratch);
    rdma_ptr.store(1, .release);
    ctx.done.store(1, .release);
    try endNarrow();
    narrow_open = false;

    // Execution 3: once gpu_waited_rdma >= ar.scratch_rdma_seq, no redundant wait is armed.
    try beginNarrow();
    narrow_open = true;
    try t.expectEqual(@as(u64, 0), s.sched.rdma.pass_wait_rdma);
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
            c.pass_closed_when_waited = (try st()).sched.pass == null;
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

    // flushPassForRdma leaves the GPU->RDMA fence update in s.sched.pass because rdma_cb_stride == 4 > 1.
    try submitForRdma(x, y, 7);
    const s = try st();
    try t.expect(s.sched.pass != null);

    // Reading or waiting on y must hand over s.sched.pass before calling rdma_sync.wait_fn.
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
    try t.expectEqual(@as(usize, 0), s.sched.flying.items.len);

    // Wide/off mode: submit > 256 consecutive passes without caller sync; flying must stay <= 254.
    var max_seen: usize = 0;
    for (0..265) |_| {
        _ = try pass();
        try submit();
        max_seen = @max(max_seen, s.sched.flying.items.len);
        try t.expect(s.sched.flying.items.len <= 254);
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

test "abortNarrow and abortWide with no active arena preserve an active recording session and armed into" {
    const t = std.testing;
    try mlx.requireGpu();
    try sync();

    // 1. Active dry recording: abortNarrow()/abortWide() with no active arena must leave plan.session intact.
    {
        var r: TestRecording = undefined;
        try r.begin(.zeros);
        defer r.deinit();
        defer endRecording() catch {};
        try t.expect(dryOn());
        try t.expectEqual(plan.Mode.dry, plan.session.mode);
        abortNarrow();
        abortWide();
        try t.expect(dryOn());
        try t.expectEqual(plan.Mode.dry, plan.session.mode);
        try t.expect(plan.session.recorder != null);
    }

    // 2. Armed `into` outside an arena: abortNarrow()/abortWide() must keep `into` armed.
    {
        const dst = try fresh(.float32, &.{4});
        defer release(dst);
        const armed = try into(dst);
        defer armed.end();
        try t.expectEqual(@as(?*const Store, dst.store), intoArmed());
        abortNarrow();
        abortWide();
        try t.expectEqual(@as(?*const Store, dst.store), intoArmed());
    }
}

test "discardOpenPass drains retired mapped aliases, clears stale intra-pass levels, and preserves pass_wait_rdma" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    try sync();
    const s = try st();

    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    const mapped = try std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(mapped);
    @memset(mapped, 0);

    const ReleaseState = struct {
        released: bool = false,
        fn cb(p: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(p.?));
            self.released = true;
        }
    };
    var rel: ReleaseState = .{};
    defer if (!rel.released) sync() catch {};

    const m = try wrapMapped(mapped.ptr, .float32, &.{@intCast(page / 4)}, &rel, ReleaseState.cb);
    var m_released = false;
    defer if (!m_released) release(m);

    // Encode a dispatch reading `m` into the open pass, plus a pending RDMA wait watermark.
    const y = try ops.unary(.negative, m);
    defer release(y);
    try t.expectEqual(s.sched.seq, y.store.lev_seq);
    try t.expect(y.store.lev_write > 0);
    const saved_rdma_wait = s.sched.rdma.pass_wait_rdma;
    defer s.sched.rdma.pass_wait_rdma = saved_rdma_wait;
    s.sched.rdma.pass_wait_rdma = 42;

    // Release `m` while the open pass still binds it so `dropStore` queues it onto `s.mapped.retired`.
    release(m);
    m_released = true;
    try t.expect(!rel.released);
    try t.expect(s.mapped.retired.items.len > 0);

    // Trigger `ReadsFillingSlab` via `sync()` (`waitFor`): open pass is discarded and `retired` must drain immediately.
    fill_marks.add(@intFromPtr(mapped.ptr), page);
    defer fill_marks.remove(@intFromPtr(mapped.ptr));
    try t.expectError(error.ReadsFillingSlab, sync());

    try t.expect(rel.released);
    try t.expectEqual(@as(usize, 0), s.mapped.retired.items.len);
    try t.expectEqual(@as(u64, 0), y.store.lev_seq);
    try t.expectEqual(@as(u32, 0), y.store.lev_write);
    try t.expectEqual(@as(u64, 42), s.sched.rdma.pass_wait_rdma);
    s.sched.rdma.pass_wait_rdma = saved_rdma_wait;
}

test "poolStore removes candidate from free list before poisonHandOut waits, preventing re-entrant evict UAF" {
    const t = std.testing;
    try mlx.requireGpu();
    const ops = @import("ops.zig");
    try sync();
    trim();

    const s = try st();
    const len: usize = 1 << 20;
    const elems: c_int = @intCast(len / @sizeOf(f32));
    const class = pool_class.classOf(len);
    const bytes = pool_class.classBytes(class);

    const a_in = try fresh(.float32, &.{elems});
    defer release(a_in);
    const a = try ops.unary(.negative, a_in);
    const a_store = a.store;
    try submit();
    const b = try fresh(.float32, &.{elems});
    var b_dropped = false;
    defer if (!b_dropped) release(b);

    // Return `a` to `free[class]` while its pass is still unwaited (`a_store.seq > s.sched.done`).
    release(a);
    try t.expect(a_store.seq > s.sched.done);

    // On the second `takeBack` call (inside `poisonHandOut` -> `sched.waitFor(a_store.seq)`), drop `b` with
    // `free_cap = 0` so `evict` runs over `free[class]`. Because `a_store` is removed from `free[class]` before
    // `poisonHandOut`, `evict` frees only `b` and never destroys `a_store` out from under `poisonHandOut`.
    const Hook = struct {
        var calls: usize = 0;
        var target: ?*Tensor = null;
        var dropped_flag: *bool = undefined;

        fn takeBackHook() void {
            calls += 1;
            if (calls == 2) {
                if (target) |tb| {
                    target = null;
                    const saved_cap = free_cap;
                    free_cap = 0;
                    defer free_cap = saved_cap;
                    release(tb);
                    dropped_flag.* = true;
                }
            }
            takeBack();
        }
    };
    Hook.calls = 0;
    Hook.target = b;
    Hook.dropped_flag = &b_dropped;

    var env = execEnv(s);
    env.take_back_fn = Hook.takeBackHook;
    var poison_skipped_local: u64 = 0;
    const got = try s.pool.poolStore(
        len,
        false,
        &s.sched,
        env,
        &peaks,
        peak_trace_hook,
        &refused_budget,
        &pool_refusals,
        &fault.inner,
        &fault.sites,
        0x5a,
        &poison_skipped_local,
    );
    defer s.pool.dropPoolStore(got, @intCast(class), &s.sched, execEnv(s), &peaks, peak_trace_hook, free_cap);

    try t.expect(b_dropped);
    try t.expectEqual(a_store, got);
    try t.expect(std.mem.allEqual(u8, got.ptr[0..bytes], 0x5a));
    try t.expectEqual(@as(usize, 0), s.pool.free[class].items.len);
    try sync();
}
