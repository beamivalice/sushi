//! Tensors of our own on our own Metal queue: the handles `mlx.zig` routes here in place of MLX arrays.
//!
//! Top-level Cooler engine orchestration wiring the acyclic `src/tensor/` leaves:
//! - `storage.zig` (tensor/store types, box pool, mapped/slab storage)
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
const build_options = @import("build_options");
const metal = @import("../metal.zig");
const mlx = @import("../tensor.zig");
const wired_pin = @import("../wired_pin.zig");
const kv_offload_types = @import("../kv_offload/types.zig");
const plan = @import("plan/plan_api.zig");
const matmul = @import("matmul.zig");
const storage = @import("storage.zig");
const timeline = @import("../timeline_trace.zig");
const pass_mod = @import("pass.zig");
const pool_mod = @import("pool.zig");
const arena_mod = @import("arena.zig");
const split = @import("../unit_split.zig");
const cooler_call = @import("../cooler_call.zig");

const gpa = storage.gpa;

pub const max_dims = storage.max_dims;
pub const Dtype = storage.Dtype;
pub const Error = storage.Error;
pub const Dims = storage.Dims;
pub const PassSeq = storage.PassSeq;
pub const RdmaSeq = storage.RdmaSeq;
pub const MappedBacking = storage.MappedBacking;
pub const Store = storage.Store;
pub const MappedRelease = storage.MappedRelease;
pub const MappedSlab = storage.MappedSlab;
pub const Tensor = storage.Tensor;
pub const Pending = storage.Pending;
pub const Stats = storage.Stats;
pub const counter_page_words = storage.counter_page_words;
pub const counter_words = storage.counter_words;

pub const RdmaSync = pass_mod.RdmaSync;
pub const ExternalEventAbort = pass_mod.ExternalEventAbort;
pub const SharedEvent = metal.SharedEvent;
pub const SharedEventListener = metal.SharedEventListener;
pub const WaitOutcome = metal.WaitOutcome;
pub const KernelStat = pass_mod.KernelStat;
pub const LateUnallowed = pass_mod.LateUnallowed;

pub const Peak = pool_mod.Peak;
pub const PoolGate = pool_mod.PoolGate;
pub const Uncapped = pool_mod.Uncapped;
pub const PeakAsk = pool_mod.PeakAsk;

pub const NarrowArena = arena_mod.NarrowArena;
pub const TailState = arena_mod.TailState;
pub const WideRefusal = arena_mod.WideRefusal;

/// The restriction behind the last `TensorUnsupported` or `TensorDtype` an op returned through `refusing`; the route
/// that reports the refusal names it once and clears it.
pub var refused_why: ?[]const u8 = null;

/// `e` for a call the port refuses, with the restriction it enforces: a string that outlives the call.
pub fn refusing(why: []const u8, e: Error) Error {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_refusing", @TypeOf(refusing), .{ why, e });
    refused_why = why;
    return e;
}

/// The restriction behind the last refusal, read and cleared: a failure that reports it names it once, so a stale
/// reason can never be read as the next, unrelated failure's.
pub fn takeRefusal() ?[]const u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_takeRefusal", @TypeOf(takeRefusal), .{});
    const why = refused_why;
    refused_why = null;
    return why;
}

/// Records the restriction behind a refusal a caller outside `src/tensor/` is about to return, so the failure that
/// reports it names the site and its reason.
pub fn setRefusal(why: []const u8) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_setRefusal", @TypeOf(setRefusal), .{why});
    refused_why = why;
}

/// The session's mode for a log line: `"off"`, `"record"`, `"narrow"` or `"wide"`.
pub fn sessionModeName() []const u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_sessionModeName", @TypeOf(sessionModeName), .{});
    return switch (plan.current().mode) {
        .off => "off",
        .real, .dry => "record",
        .narrow => "narrow",
        .wide => "wide",
    };
}

/// A failed decode tick may have left an execution open (a narrow or wide region, a recording, or an armed `into`)
/// when its error unwound past the end: abort it here, so the refusal cannot cascade onto the next tick. A suspended
/// outer execution is never touched. Returns a short label for the log line, or null when nothing leaked.
pub fn recoverTickState() ?[]const u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_recoverTickState", @TypeOf(recoverTickState), .{});
    if (arena_mgr.isSuspended()) return null;
    var label: ?[]const u8 = null;
    switch (plan.current().mode) {
        .off => {},
        .narrow, .wide => {
            const wide = plan.current().mode == .wide;
            label = if (wide) "leaked wide execution" else "leaked narrow execution";
            if (state) |*s| _ = arena_mgr.abortRegion(wide, &s.sched, execEnv(s), &arena_check.inner, arena_check.byte, &arena_check.hits);
            plan.current().* = .{};
            exec_session.clearInto();
        },
        .real, .dry => {
            label = "leaked recording";
            endRecording() catch {};
        },
    }
    if (exec_session.clearLeakedInto()) {
        if (label == null) label = "leaked armed into";
    }
    if (state) |*s| {
        if (s.sched.rec.gate != null or s.sched.no_kick_depth != 0) {
            if (label == null) label = "leaked dispatch gate";
            if (s.sched.rec.grids == .pending) s.sched.rec.cancelPendingGrids();
            s.sched.rec.grids = .idle;
            s.sched.rec.gate = null;
            s.sched.no_kick_depth = 0;
        }
    }
    if (ext_event_abort) |hook| {
        if (hook.reset_fn) |reset| {
            if (state) |*s| s.sched.syncState(execEnv(s)) catch {};
            metal.recoverStalledQueue();
            if (!metal.isMetal4Stalled()) reset(hook.ctx);
        }
    }
    return label;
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
/// Rich per-pass serving phase + batch shape metadata threaded into `SUSHI_TIMELINE_TRACE`.
pub var pass_phase: timeline.PassPhase = .{};

var rdma_cb_stride: u32 = 1;
pub var use_input_coherent: bool = false;
var rdma_sync: ?RdmaSync = null;
var kv_offload_active: bool = false;
var kv_offload_refs: std.atomic.Value(u32) = .init(0);
var ext_event_abort: ?ExternalEventAbort = null;
var external_slab_bytes: std.atomic.Value(u64) = .init(0);
var failed_external_slabs: std.ArrayList(*ExternalSlab) = .empty;

/// Tests set this; otherwise `SUSHI_ENGINE_KERNEL_PROF` decides, read once.
pub var kernel_prof_hook: ?bool = null;
/// Tests set this; otherwise `SUSHI_ENGINE_KERNEL_DOUBLE` decides, read when the engine starts.
pub var kernel_double_hook: ?[]const u8 = null;
/// Tests set this; otherwise `SUSHI_ENGINE_POOL_PEAK_TRACE` decides, read once.
pub var peak_trace_hook: ?bool = null;
/// Maximum in-pass dispatch repeat factor (`SUSHI_REP_STAGE` / `SUSHI_REP_N`).
pub const max_repeat_n: u32 = 64;
/// Active in-pass dispatch repeat count (`SUSHI_REP_STAGE` / `SUSHI_REP_N`). `1` = disabled.
var rep_stage_n: u32 = 1;

pub fn setRepStage(n: u32) u32 {
    const prev = rep_stage_n;
    const clamped = if (recordingOn()) 1 else std.math.clamp(n, 1, max_repeat_n);
    rep_stage_n = clamped;
    if (state) |*s| s.sched.setRepeat(clamped);
    return prev;
}

/// An execution's passes on the arena: max dispatches per pass and max passes in flight. Tests set them.
pub var execution_pass_bounds: pass_mod.PassBounds = .{};
/// The most free bytes the pool keeps, MLX's cache limit beside it (`gpu_mem`); null keeps every free buffer.
pub var free_cap: ?u64 = null;

/// Releases of a tensor already released, since the process began: each was a defect in a caller's error path.
var double_releases: u64 = 0;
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

pub fn doubleReleases() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_doubleReleases", @TypeOf(doubleReleases), .{});
    return double_releases;
}

pub fn isSealed() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_isSealed", @TypeOf(isSealed), .{});
    return sealed;
}

pub fn pipelineCount() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_pipelineCount", @TypeOf(pipelineCount), .{});
    return pipelines;
}

pub fn refusedWide() ?WideRefusal {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_refusedWide", @TypeOf(refusedWide), .{});
    return refused_wide;
}

pub fn setDryMakes(on: bool) bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_setDryMakes", @TypeOf(setDryMakes), .{on});
    const prev = dry_makes;
    dry_makes = on;
    return prev;
}

pub fn rdmaCbStride() u32 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_rdmaCbStride", @TypeOf(rdmaCbStride), .{});
    return rdma_cb_stride;
}

pub fn setRdmaCbStride(v: u32) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_setRdmaCbStride", @TypeOf(setRdmaCbStride), .{v});
    rdma_cb_stride = v;
}

pub fn useInputCoherent() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_useInputCoherent", @TypeOf(useInputCoherent), .{});
    return use_input_coherent;
}

pub fn setUseInputCoherent(v: bool) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_setUseInputCoherent", @TypeOf(setUseInputCoherent), .{v});
    use_input_coherent = v;
}

pub fn setKernelProfHook(v: ?bool) ?bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_setKernelProfHook", @TypeOf(setKernelProfHook), .{v});
    const prev = kernel_prof_hook;
    kernel_prof_hook = v;
    return prev;
}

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
var profiler: pass_mod.KernelProfiler = .{};
var late_tracker: pass_mod.LateTracker = .{};
var peaks: pool_mod.PeakTracker = .{};
var arena_mgr: arena_mod.Manager = .{};

fn st() Error!*State {
    if (state == null) {
        try profiler.initDoubleEnv();
        const dev = try metal.device();
        state = .{ .dev = dev, .sched = .{ .rdma_active = rdma_sync != null } };
        state.?.sched.setExternalEventAbort(ext_event_abort);
        timeline.setCoolerSnapshotProvider(&populateSnapshotExtra);
    }
    return &state.?;
}

fn execEnv(s: *State) pass_mod.ExecEnv {
    return .{
        .dev = s.dev,
        .stats = &s.stats,
        .narrow_mode = plan.current().mode == .narrow,
        .pass_bounds = execution_pass_bounds,
        .phase = phase,
        .pass_phase = pass_phase,
        .rdma_cfg = rdma_sync,
        .use_input_coherent = use_input_coherent,
        .rdma_cb_stride = rdma_cb_stride,
        .refused_fill = &refused_fill,
        .counters = s.boxes.counters,
        .profiler = &profiler,
        .retired = &s.mapped.retired,
        .mapped_counters = &mapped_counters,
        .release_tail_borrow_fn = releaseTailBorrow,
        .kv_offload_active = kv_offload_active,
        .ext_abort = ext_event_abort,
    };
}

pub fn setRdmaSync(cfg: ?RdmaSync) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_setRdmaSync", @TypeOf(setRdmaSync), .{cfg});
    var resolved = cfg;
    if (resolved) |*rs| {
        if (rs.stage_copy) |sc| {
            if (sc.raw != null and rs.stage_buf != null and rs.stage_buf.?.raw != null and rs.stage_ptr != null and !dryOn()) {
                const stock = @import("stock.zig");
                if (rs.stage_copy_v4 == null) {
                    rs.stage_copy_v4 = stock.kernel("sushi_rdma_stage_copy_v4") catch null;
                }
                if (rs.stage_signal == null) {
                    rs.stage_signal = stock.kernel("sushi_rdma_stage_signal") catch null;
                }
            }
        }
    }
    if (state) |*s| {
        _ = s.sched.drainBeforeRdmaChange(execEnv(s));
        rdma_sync = resolved;
        s.sched.rdma.reset();
        s.sched.rdma_active = resolved != null;
    } else {
        rdma_sync = resolved;
    }
    storage.changeRdmaQueue();
}

/// Raises Cooler's flying-pass cap above `PassBounds.passes` (`16`) so Metal 4 Split-CB
/// KV offload (`24-46` CBs/token) incurs zero host `waitFor` stalls.
/// Refcounted global activation: `true` acquires, `false` releases; clears only at zero refs
/// (and clears the abort hook) so one runtime's teardown never disarms a co-live runtime.
pub fn setKvOffloadActive(active: bool) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_setKvOffloadActive", @TypeOf(setKvOffloadActive), .{active});
    if (active) {
        _ = kv_offload_refs.fetchAdd(1, .acq_rel);
        kv_offload_active = true;
    } else {
        var cur = kv_offload_refs.load(.acquire);
        while (cur > 0) {
            cur = kv_offload_refs.cmpxchgWeak(cur, cur - 1, .acq_rel, .monotonic) orelse break;
        }
        if (kv_offload_refs.load(.acquire) == 0) {
            kv_offload_active = false;
            ext_event_abort = null;
            if (state) |*sx| sx.sched.setExternalEventAbort(null);
        }
    }
}

pub fn isKvOffloadActive() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_isKvOffloadActive", @TypeOf(isKvOffloadActive), .{});
    return kv_offload_active;
}

/// Test/leak-cleanup path (`route`): force-clears refs + hook regardless of refcount.
pub fn resetKvOffloadForTest() void {
    if (comptime split.call_cooler_extern) {
        comptime std.debug.assert(build_options.test_seams);
        const uc = @import("../unit_call.zig");
        const Fn = @TypeOf(resetKvOffloadForTest);
        return uc.callTyped("sushi_cooler_test_core_reset_kv_offload_" ++ uc.abiSigHex(Fn), Fn, .{});
    }
    OffloadRegistration.head = null;
    kv_offload_refs.store(0, .release);
    kv_offload_active = false;
    ext_event_abort = null;
    if (state) |*sx| sx.sched.setExternalEventAbort(null);
}

/// Owned by a stable runtime on the inference thread. Multiple hosted models
/// share one queue, so a failed pass must release all their outstanding waits.
/// Unlink by identity before freeing the runtime, regardless of unload order.
pub const OffloadRegistration = struct {
    var head: ?*OffloadRegistration = null;
    var mu: std.c.pthread_mutex_t = .{};

    hook: ExternalEventAbort,
    next: ?*OffloadRegistration,

    pub fn register(self: *OffloadRegistration, hook: ExternalEventAbort) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_OffloadRegistration_register", @TypeOf(register), .{ self, hook });
        _ = std.c.pthread_mutex_lock(&mu);
        defer _ = std.c.pthread_mutex_unlock(&mu);
        self.* = .{ .hook = hook, .next = head };
        head = self;
        setKvOffloadActive(true);
        refresh();
    }

    pub fn unregister(self: *OffloadRegistration) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_OffloadRegistration_unregister", @TypeOf(unregister), .{self});
        _ = std.c.pthread_mutex_lock(&mu);
        defer _ = std.c.pthread_mutex_unlock(&mu);
        var link = &head;
        while (link.*) |node| : (link = &node.next) {
            if (node != self) continue;
            link.* = self.next;
            setKvOffloadActive(false);
            refresh();
            return;
        }
        unreachable;
    }

    fn refresh() void {
        const first = head orelse return setExternalEventAbort(null);
        if (first.next == null) return setExternalEventAbort(first.hook);
        setExternalEventAbort(.{ .ctx = first, .abort_fn = abortAll, .reset_fn = resetAll, .inflight_fn = anyInflight, .drain_fn = drainAll });
    }

    fn abortAll(_: *anyopaque, seq: u64) void {
        var it = head;
        while (it) |node| : (it = node.next) node.hook.abort_fn(node.hook.ctx, seq);
    }

    fn resetAll(_: ?*anyopaque) void {
        // Runtime lifetime belongs to the inference thread. Snapshot before
        // calling out so a reset can unlink its own registration.
        var hooks: std.ArrayList(ExternalEventAbort) = .empty;
        defer hooks.deinit(gpa);
        {
            _ = std.c.pthread_mutex_lock(&mu);
            defer _ = std.c.pthread_mutex_unlock(&mu);
            var it = head;
            while (it) |node| : (it = node.next) {
                if (node.hook.reset_fn != null) hooks.append(gpa, node.hook) catch return;
            }
        }
        for (hooks.items) |hook| hook.reset_fn.?(hook.ctx);
    }

    fn anyInflight(_: *anyopaque) bool {
        var it = head;
        while (it) |node| : (it = node.next) {
            if (node.hook.inflight_fn) |f| if (f(node.hook.ctx)) return true;
        }
        return false;
    }

    fn drainAll(_: *anyopaque) void {
        var it = head;
        while (it) |node| : (it = node.next) {
            if (node.hook.drain_fn) |f| f(node.hook.ctx);
        }
    }
};

/// Registers (or clears) the external GPU<->CPU `MTLSharedEvent` abort/poison and
/// suspension-drain hook (`ExternalEventAbort`).
pub fn setExternalEventAbort(cfg: ?ExternalEventAbort) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_setExternalEventAbort", @TypeOf(setExternalEventAbort), .{cfg});
    ext_event_abort = cfg;
    if (state) |*s| s.sched.setExternalEventAbort(cfg);
}

pub fn hasExternalEventAbort() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_hasExternalEventAbort", @TypeOf(hasExternalEventAbort), .{});
    return ext_event_abort != null;
}

pub fn newSharedEvent() Error!metal.SharedEvent {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_newSharedEvent", @TypeOf(newSharedEvent), .{});
    const s = try st();
    return s.dev.sharedEvent();
}

pub fn maxBufferLength() Error!usize {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_maxBufferLength", @TypeOf(maxBufferLength), .{});
    const s = try st();
    return s.dev.maxBufferLength();
}

/// Contiguous `MTLStorageModeShared` buffer allocated on Metal's `.arena` residency set
/// (never `.pool`), checked against `Device.maxBufferLength()`, and wired-pinned via `wired_pin`.
/// Never enters `fill_marks`.
pub const ExternalSlab = struct {
    buffer: metal.Buffer,
    ptr: [*]u8,
    len: usize,
    allocated_bytes: usize,
    pin_len: usize,
    pin_state: wired_pin.PinState = .none,
    mapped_slab: *MappedSlab,

    pub fn bytes(self: *const ExternalSlab) []u8 {
        return self.ptr[0..self.len];
    }

    pub fn alignedBytes(self: *const ExternalSlab) []align(4096) u8 {
        return @as([*]align(4096) u8, @alignCast(self.ptr))[0..self.len];
    }
};

fn noopExternalSlabRelease(_: ?*anyopaque) callconv(.c) void {}

/// Allocates a single contiguous `MTLStorageModeShared` slab pool buffer on the `.arena`
/// residency set (never `.pool`), verifies `len <= dev.maxBufferLength()`, pins it via
/// `wired_pin.pin`, and tracks its allocated bytes in `kv_offload_types.slab_bytes`.
pub fn allocExternalSlab(len: usize) Error!*ExternalSlab {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_allocExternalSlab", @TypeOf(allocExternalSlab), .{len});
    if (len == 0) return error.TensorShape;
    const s = try st();
    const max_len = s.dev.maxBufferLength();
    if (max_len > 0 and len > max_len) {
        return refusing("external slab exceeds Metal Device.maxBufferLength", error.MetalBuffer);
    }
    const buffer = try s.dev.allocArena(len);
    errdefer {
        buffer.release();
        metal.commitResident();
    }
    const buf_bytes = buffer.bytes();
    const alloc_sz = buffer.allocatedSize();
    const billed_len: usize = if (alloc_sz > 0) alloc_sz else len;
    const pin_len: usize = if (alloc_sz > 0) alloc_sz else buf_bytes.len;

    const mapped_slab = gpa.create(MappedSlab) catch return error.OutOfMemory;
    errdefer gpa.destroy(mapped_slab);
    const ext = gpa.create(ExternalSlab) catch return error.OutOfMemory;
    errdefer gpa.destroy(ext);

    const pin_state = wired_pin.pin(buf_bytes.ptr, pin_len);
    mapped_slab.* = .{
        .buffer = buffer,
        .ptr = buf_bytes.ptr,
        .len = len,
        .payload = null,
        .release_fn = noopExternalSlabRelease,
    };
    ext.* = .{
        .buffer = buffer,
        .ptr = buf_bytes.ptr,
        .len = len,
        .allocated_bytes = billed_len,
        .pin_len = pin_len,
        .pin_state = pin_state,
        .mapped_slab = mapped_slab,
    };
    if (pin_state == .failed) failed_external_slabs.append(gpa, ext) catch {};
    s.stats.mapped_bytes += len;
    mapped_counters.mapped_total.store(s.stats.mapped_bytes, .monotonic);
    storage.registerGuardSlab(mapped_slab, @returnAddress());
    _ = external_slab_bytes.fetchAdd(billed_len, .monotonic);
    _ = kv_offload_types.slab_bytes.fetchAdd(billed_len, .monotonic);
    return ext;
}

/// Syncs any GPU passes binding `slab`, unpins wired memory, decrements `kv_offload_types.slab_bytes`,
/// and releases the underlying Metal buffer from its `.arena` residency set.
/// Batch-teardown variant: frees without a per-slab GPU sync; caller issues one `sync()` after
/// the batch (e.g. `Runtime.deinit` frees ~9 slabs). Safe because callers already synchronized
/// (`api.synchronize` in `deinit`) before the batch.
pub fn freeExternalSlabNoSync(slab: *ExternalSlab) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_freeExternalSlabNoSync", @TypeOf(freeExternalSlabNoSync), .{slab});
    freeExternalSlabInner(slab, false);
}

pub fn freeExternalSlab(slab: *ExternalSlab) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_freeExternalSlab", @TypeOf(freeExternalSlab), .{slab});
    freeExternalSlabInner(slab, true);
}

/// Returns true if releasing/unmapping an external slab must be deferred because a timed-out
/// Metal 4 pass or uncompleted synced GPU/RDMA work may still reference its pages.
pub fn shouldQuarantineExternalSlab(
    timeout_done_cap: ?PassSeq,
    do_sync: bool,
    sched_seq: PassSeq,
    sched_done: PassSeq,
    rdma_submitted: RdmaSeq,
    rdma_done: RdmaSeq,
) bool {
    if (timeout_done_cap != null) return true;
    return do_sync and (sched_seq.prevSat().gt(sched_done) or rdma_submitted.gt(rdma_done));
}

fn freeExternalSlabInner(slab: *ExternalSlab, do_sync: bool) void {
    if (do_sync) {
        if (state) |*s| s.sched.syncState(execEnv(s)) catch {};
    }
    if (state) |*s| {
        if (shouldQuarantineExternalSlab(
            s.sched.timeout_done_cap,
            do_sync,
            s.sched.seq,
            s.sched.done,
            s.sched.rdma.rdma_seq_submitted,
            pass_mod.RdmaState.doneCachedSeq(rdma_sync),
        )) {
            return;
        }
    }
    for (failed_external_slabs.items, 0..) |item, idx| {
        if (item == slab) {
            _ = failed_external_slabs.swapRemove(idx);
            break;
        }
    }
    wired_pin.unpin(slab.ptr, slab.pin_len, &slab.pin_state);
    _ = external_slab_bytes.fetchSub(slab.allocated_bytes, .monotonic);
    _ = kv_offload_types.slab_bytes.fetchSub(slab.allocated_bytes, .monotonic);
    storage.MappedStorage.releaseMappedSlabWithSeq(slab.mapped_slab, &mapped_counters, if (state) |*s| &s.stats else null, if (state) |s| s.sched.done else null);
    metal.commitResident();
    gpa.destroy(slab);
}

/// Wraps `[offset .. offset + nbytes]` inside `slab` as a Cooler `Tensor` (`Origin.mapped`,
/// `.owned = true`, zero copy, zero `fill_marks` registration, and resident in `.arena` set).
pub fn wrapExternalSlabTensor(slab: *ExternalSlab, offset: usize, dtype: Dtype, shape: []const c_int) Error!*Tensor {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_wrapExternalSlabTensor", @TypeOf(wrapExternalSlabTensor), .{ slab, offset, dtype, shape });
    const s = try st();
    const t = try storage.MappedStorage.wrapMappedSlice(&s.boxes, slab.mapped_slab, offset, dtype, shape);
    t.store.origin.mapped.owned = true;
    noteTensorNew(t, @returnAddress());
    return t;
}

/// Retries `mlock` on any live external slabs whose initial pin failed under load-time pressure.
pub fn retryUnpinnedExternalSlabs() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_retryUnpinnedExternalSlabs", @TypeOf(retryUnpinnedExternalSlabs), .{});
    var i: usize = 0;
    while (i < failed_external_slabs.items.len) {
        const slab = failed_external_slabs.items[i];
        if (wired_pin.retryPin(slab.ptr, slab.pin_len, &slab.pin_state)) {
            _ = failed_external_slabs.swapRemove(i);
        } else {
            i += 1;
        }
    }
}

/// Exact Metal-allocated bytes held across all live `ExternalSlab`s, readable off the inference thread.
pub fn externalSlabTotal() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_externalSlabTotal", @TypeOf(externalSlabTotal), .{});
    return external_slab_bytes.load(.monotonic);
}

pub fn stats() Stats {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_stats", @TypeOf(stats), .{});
    return if (state) |s| s.stats else .{};
}

pub fn gpuTimeTaken() [2]u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_gpuTimeTaken", @TypeOf(gpuTimeTaken), .{});
    return if (state) |*s| s.sched.takeGpuTime(&s.stats) else .{ 0, 0 };
}

pub fn poolTotal() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_poolTotal", @TypeOf(poolTotal), .{});
    return peaks.poolTotal();
}

pub fn poolFree() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_poolFree", @TypeOf(poolFree), .{});
    return peaks.poolFree();
}

/// `Stats.mapped_bytes`, readable off the inference thread.
pub fn mappedTotal() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_mappedTotal", @TypeOf(mappedTotal), .{});
    return mapped_counters.mappedTotal();
}

/// `Stats.aliased_mapped_bytes`, readable off the inference thread.
pub fn aliasedMappedTotal() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_aliasedMappedTotal", @TypeOf(aliasedMappedTotal), .{});
    return mapped_counters.aliasedMappedTotal();
}

/// Snapshot of lightweight Cooler memory counters readable off the inference thread in one cross-unit call.
pub const MemCounters = struct {
    pool_live: u64 = 0,
    pool_free: u64 = 0,
    pool_requested: u64 = 0,
    pool_misses: u64 = 0,
    pool_allocs: u64 = 0,
    pool_trims: u64 = 0,
    arena_cap: u64 = 0,
    arena_hwm: u64 = 0,
    mapped_total: u64 = 0,
    mapped_retired: u64 = 0,
    live_arrays: u64 = 0,
    tail_leased: u64 = 0,
};

pub fn memCounters() MemCounters {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_memCounters", @TypeOf(memCounters), .{});
    const pt = peaks.poolTotal();
    const pf = peaks.poolFree();
    const tail: u64 = if (arena_mgr.arenaLeaseHeld()) blk: {
        if (arena_mgr.arenaLayout()) |l| {
            break :blk l.g -| (l.keep orelse l.g);
        }
        break :blk 0;
    } else 0;
    return .{
        .pool_live = pt -| pf,
        .pool_free = pf,
        .pool_requested = peaks.poolRequested(),
        .pool_misses = peaks.poolMisses(),
        .pool_allocs = peaks.poolAllocs(),
        .pool_trims = peaks.poolTrims(),
        .arena_cap = arena_mgr.arenaTotal(),
        .arena_hwm = arena_mgr.arenaHwm(),
        .mapped_total = mapped_counters.mappedTotal(),
        .mapped_retired = mapped_counters.mappedRetired(),
        .live_arrays = if (state) |*s| s.boxes.liveArrays() else 0,
        .tail_leased = tail,
    };
}

pub fn poolLive() u64 {
    if (comptime split.call_cooler_extern) return memCounters().pool_live;
    return peaks.poolTotal() -| peaks.poolFree();
}

pub fn poolRequested() u64 {
    if (comptime split.call_cooler_extern) return memCounters().pool_requested;
    return peaks.poolRequested();
}

pub fn poolMisses() u64 {
    if (comptime split.call_cooler_extern) return memCounters().pool_misses;
    return peaks.poolMisses();
}

pub fn poolAllocs() u64 {
    if (comptime split.call_cooler_extern) return memCounters().pool_allocs;
    return peaks.poolAllocs();
}

pub fn poolTrims() u64 {
    if (comptime split.call_cooler_extern) return memCounters().pool_trims;
    return peaks.poolTrims();
}

pub fn mappedRetired() u64 {
    if (comptime split.call_cooler_extern) return memCounters().mapped_retired;
    return mapped_counters.mappedRetired();
}

pub fn liveArrays() u64 {
    if (comptime split.call_cooler_extern) return memCounters().live_arrays;
    return if (state) |*s| s.boxes.liveArrays() else 0;
}

pub fn arenaCap() u64 {
    return arenaTotal();
}

pub fn arenaHwm() u64 {
    if (comptime split.call_cooler_extern) return memCounters().arena_hwm;
    return arena_mgr.arenaHwm();
}

/// Populates all Cooler pool/arena/mapped/array/tail_leased/metal_alloc fields of a `MemSnapshotExtra`.
pub fn populateSnapshotExtra(extra: *timeline.MemSnapshotExtra) void {
    const mc = memCounters();
    extra.pool_live = mc.pool_live;
    extra.pool_free = mc.pool_free;
    extra.pool_requested = mc.pool_requested;
    extra.pool_misses = mc.pool_misses;
    extra.pool_allocs = mc.pool_allocs;
    extra.pool_trims = mc.pool_trims;
    extra.arena_cap = mc.arena_cap;
    extra.arena_hwm = mc.arena_hwm;
    extra.mapped_total = mc.mapped_total;
    extra.mapped_retired = mc.mapped_retired;
    extra.live_arrays = mc.live_arrays;
    if (extra.tail_leased == 0) extra.tail_leased = mc.tail_leased;
    if (extra.metal_alloc == 0 and metal.deviceInitialized()) extra.metal_alloc = metal.allocatedBytes();
}

/// A pass on our queue when it keeps mappings resident (`metal.Device.touch`); nothing otherwise.
pub fn touch() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_touch", @TypeOf(touch), .{});
    const s = &(state orelse return);
    storage.MappedStorage.touch(&s.stats, arena_mgr.hasTailBorrows());
}

/// Like `touch`, waiting for Metal to finish wiring the committed residency sets before returning.
pub fn touchSync() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_touchSync", @TypeOf(touchSync), .{});
    const s = &(state orelse return);
    storage.MappedStorage.touchSync(&s.stats, arena_mgr.hasTailBorrows());
}

pub fn poolPeak(which: Peak) u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_poolPeak", @TypeOf(poolPeak), .{which});
    return peaks.poolPeak(which);
}

/// The high-water of what the pool holds, its free buffers included: what Metal counts against the device.
pub fn poolHeldPeak(which: Peak) u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_poolHeldPeak", @TypeOf(poolHeldPeak), .{which});
    return peaks.poolHeldPeak(which);
}

/// Both high-waters start again from now: in use, and held.
pub fn resetPoolPeak(which: Peak) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_resetPoolPeak", @TypeOf(resetPoolPeak), .{which});
    peaks.resetPoolPeak(which);
}

// ── Kernel profile ──

pub fn kernelProfOn() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_kernelProfOn", @TypeOf(kernelProfOn), .{});
    return profiler.kernelProfOn(kernel_prof_hook);
}

/// The kernels dispatched since the last reset, longest total GPU time first. Valid until the next call; the
/// caller has synced.
pub fn kernelProfile() []const KernelStat {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_kernelProfile", @TypeOf(kernelProfile), .{});
    if (state) |*s| s.sched.flushSpans(&s.stats, &profiler);
    return profiler.sortedView();
}

pub fn resetKernelProfile() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_resetKernelProfile", @TypeOf(resetKernelProfile), .{});
    if (state) |*s| s.sched.flushSpans(&s.stats, &profiler);
    profiler.reset();
}

/// Debug lines for the profile, `per` forwards to the totals; nothing while the switch is off.
pub fn logKernelProfile(per: f64) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_logKernelProfile", @TypeOf(logKernelProfile), .{per});
    if (!kernelProfOn()) return;
    profiler.logProfile(kernel_prof_hook, kernelProfile(), per);
}

// ── Handles ──

/// Fixed odd-tagged sentinel address shared identically across all `-Dunits` compile units
/// (never dereferenced — only compared as an opaque `mlx_stream` handle).
const stream_sentinel: usize = 0x5355_5348_4953_5451;

/// The stream that names the engine: an op given it, or given a tensor of ours, runs here.
pub fn stream() mlx.mlx_stream {
    return .{ .ctx = @ptrFromInt(stream_sentinel) };
}

pub fn isStream(s: mlx.mlx_stream) bool {
    return @intFromPtr(s.ctx) == stream_sentinel;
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
    var sites_ptr: *mlx.FaultSites = &sites;
    var caller_bound: bool = false;

    inline fn activeSites() *mlx.FaultSites {
        return if (comptime build_options.test_seams) sites_ptr else &sites;
    }

    pub inline fn sitesPtr() *mlx.FaultSites {
        bindSites();
        return &sites;
    }

    pub fn bindRemoteSites(p: *mlx.FaultSites) void {
        sites_ptr = p;
    }

    pub fn setPausedImpl(paused: bool) void {
        activeSites().paused = paused;
    }

    pub fn setPaused(paused: bool) void {
        if (comptime build_options.test_seams and split.call_cooler_extern) {
            const uc = @import("../unit_call.zig");
            const Fn = @TypeOf(setPausedImpl);
            uc.callTyped("sushi_cooler_test_set_fault_paused_" ++ uc.abiSigHex(Fn), Fn, .{paused});
            return;
        }
        activeSites().paused = paused;
    }

    pub inline fn bindSites() void {
        if (comptime build_options.test_seams and split.call_cooler_extern) {
            if (!caller_bound) {
                caller_bound = true;
                const uc = @import("../unit_call.zig");
                const Fn = @TypeOf(bindRemoteSites);
                uc.callTyped("sushi_cooler_test_bind_fault_sites_" ++ uc.abiSigHex(Fn), Fn, .{&sites});
            }
        }
    }

    pub fn arm(k: u64) void {
        if (comptime split.call_cooler_extern) {
            bindSites();
            return cooler_call.callTyped("core_fault_arm", @TypeOf(arm), .{k});
        }
        inner.arm(activeSites(), k);
    }

    /// Refuses every ask until `disarm`, as a pool with nothing left does.
    pub fn armEvery() void {
        if (comptime split.call_cooler_extern) {
            bindSites();
            return cooler_call.callTyped("core_fault_armEvery", @TypeOf(armEvery), .{});
        }
        inner.armEvery(activeSites());
    }

    pub fn disarm() void {
        if (comptime split.call_cooler_extern) {
            bindSites();
            return cooler_call.callTyped("core_fault_disarm", @TypeOf(disarm), .{});
        }
        inner.disarm(activeSites());
    }

    /// Refuses the buffer of the n-th ask at `p.site`, whatever order the asks come in.
    pub fn armAt(p: mlx.FaultSites.SitePoint) void {
        if (comptime split.call_cooler_extern) {
            bindSites();
            return cooler_call.callTyped("core_fault_armAt", @TypeOf(armAt), .{p});
        }
        inner.armAt(activeSites(), p);
    }

    pub fn armed() bool {
        if (comptime split.call_cooler_extern) {
            bindSites();
            return cooler_call.callTyped("core_fault_armed", @TypeOf(armed), .{});
        }
        return inner.armed(activeSites());
    }

    /// Buffers the pool was asked for since the process began: the difference over a request is its sweep's length.
    pub fn count() u64 {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_fault_count", @TypeOf(count), .{});
        return inner.count();
    }

    fn hit() bool {
        return inner.hit(activeSites());
    }
};

/// TEST-ONLY: with `byte` set, the pool writes it over every buffer it hands out, and `free` writes it over the free ones.
pub const poison = struct {
    pub var byte: ?u8 = null;
    /// Reused buffers handed out as they were: the open pass's predecessors still bound them.
    pub var skipped: u64 = 0;

    pub inline fn bytePtr() *?u8 {
        return testPtrs().poison_byte;
    }

    /// Writes `b` over every free buffer, every pass having run. The bytes written.
    pub fn free(b: u8) usize {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_poison_free", @TypeOf(free), .{b});
        const s = &(state orelse return 0);
        return s.pool.poisonFree(b, &s.sched, execEnv(s));
    }
};

/// The asks in use when the pool was fullest since the process peak's last reset.
pub fn peakTrace() []const PeakAsk {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_peakTrace", @TypeOf(peakTrace), .{});
    return peaks.peakTrace();
}

/// Debug lines for the trace: the asks in use at the pool's fullest, by call site, largest first.
pub fn logPoolPeakTrace() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_logPoolPeakTrace", @TypeOf(logPoolPeakTrace), .{});
    peaks.logPoolPeakTrace(peak_trace_hook);
}

pub fn closePool(gate: PoolGate) Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_closePool", @TypeOf(closePool), .{gate});
    (try st()).pool.pool_gate = gate;
}

/// The gate in force; `.open` before the engine begins, when there is no pool to gate.
pub fn poolGate() PoolGate {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_poolGate", @TypeOf(poolGate), .{});
    return if (state) |s| s.pool.pool_gate else .open;
}

/// `closePool` from a model's turn (`route.turnToModel`): a closed gate begins the engine, so no ask made after passes
/// it; an engine with no device has no pool to gate.
pub fn gatePool(gate: PoolGate) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_gatePool", @TypeOf(gatePool), .{gate});
    if (state == null and gate == .open) return;
    const s = st() catch return;
    s.pool.pool_gate = gate;
}

/// A phase that asks the pool past the seal by design (a prefill, an encode, a capture or restore until each is
/// planned): its asks pass the gate until `end`. Before the engine begins there is no gate to pass.
pub const Wide = struct {
    counted: bool,

    pub fn end(w: Wide) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_Wide_end", @TypeOf(end), .{w});
        if (w.counted) state.?.pool.wide -= 1;
    }
};

pub fn widePhase() Wide {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_widePhase", @TypeOf(widePhase), .{});
    const s = &(state orelse return .{ .counted = false });
    s.pool.wide += 1;
    return .{ .counted = true };
}

/// The pool's cap in force: the in-use bytes when the budget went in plus the budget; null with none.
pub fn poolLimit() ?u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_poolLimit", @TypeOf(poolLimit), .{});
    return if (state) |s| s.pool.pool_limit else null;
}

/// Releases every free buffer no pass still binds; the budget stays as it was.
pub fn trim() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_trim", @TypeOf(trim), .{});
    const s = &(state orelse return);
    s.pool.trim(&s.sched, rdma_sync, &s.stats, &peaks);
}

/// Non-blocking: evicts already-finished idle pool buffers (largest classes first) until `pool_free <= cap`.
pub fn trimFreeAbove(cap: u64) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_trimFreeAbove", @TypeOf(trimFreeAbove), .{cap});
    const s = &(state orelse return);
    s.pool.trimFreeAbove(cap, &s.sched, rdma_sync, &s.stats, &peaks);
}

/// From here Metal holds at most `bytes` for the pool beyond the buffers of the tensors in use.
pub fn budget(bytes: u64) Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_budget", @TypeOf(budget), .{bytes});
    const s = &(state orelse return);
    return s.pool.budget(bytes, &s.sched, execEnv(s), &peaks);
}

/// The cap rises by the buffers that tensors of these `lens` bytes take from the pool.
pub fn room(lens: []const usize) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_room", @TypeOf(room), .{lens});
    const s = &(state orelse return);
    s.pool.room(lens);
}

/// No cap from here until `capped`.
pub fn uncapped() Uncapped {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_uncapped", @TypeOf(uncapped), .{});
    const s = &(state orelse return .{});
    return s.pool.uncapped(&s.stats);
}

/// The cap `uncapped` lifted, raised by the buffers that came into use since; free buffers past it go.
pub fn capped(was: Uncapped) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_capped", @TypeOf(capped), .{was});
    const s = &(state orelse return);
    s.pool.capped(was, &s.sched, rdma_sync, &s.stats, &peaks);
}

// ── Store lifecycle ──

fn releaseTailBorrow(owner: *storage.ArenaHandle) void {
    arena_mgr.releaseTailBorrow(owner);
}

fn freeAlias(s: *State, store: *Store) void {
    const Remover = struct {
        writers: *@TypeOf(s.sched.writers),
        done_seq: PassSeq,
        pub fn removeWriter(r: @This(), st_ptr: *Store) void {
            _ = r.writers.remove(st_ptr);
        }
        pub fn releaseTailBorrow(_: @This(), owner: *storage.ArenaHandle) void {
            arena_mgr.releaseTailBorrow(owner);
        }
        pub fn schedDone(r: @This()) PassSeq {
            return r.done_seq;
        }
    };
    storage.MappedStorage.freeAlias(&mapped_counters, &s.stats, store, Remover{ .writers = &s.sched.writers, .done_seq = s.sched.done });
}

inline fn noteTensorNew(t: *const Tensor, pc: usize) void {
    if (timeline.memArrayTraceEnabled()) {
        @branchHint(.unlikely);
        timeline.recordMemLife(.{
            .op = "array_new",
            .id = @intFromPtr(t),
            .gen = t.gen,
            .ptr = @intFromPtr(t.store.ptr) + t.offset,
            .bytes = t.nbytes(),
            .tag = "array",
            .pc = pc,
            .sched_done_seq = if (state) |s| s.sched.done.raw() else 0,
            .last_use_seq = t.store.seq.raw(),
        });
    }
}

fn dropStore(store: *Store) void {
    if (timeline.memGuardEnabled()) {
        @branchHint(.unlikely);
        if (store.refs == 0 or store.guard_freed) {
            timeline.recordGuardFault(
                "double_free",
                "store",
                @intFromPtr(store),
                store.gen,
                @intFromPtr(store.ptr),
                store.len,
                @returnAddress(),
                if (state) |s| s.sched.done.raw() else 0,
                store.seq.raw(),
            );
            return;
        }
    }
    store.refs -= 1;
    if (store.refs > 0) return;
    store.guard_freed = true;
    const s = &state.?;
    if (recordingOn()) noteDeath(store);
    switch (store.origin) {
        .dry => if (exec_session.dry_store_pool_holds > 0 or dryOn()) storage.recycleDryStore(store) else storage.freeDryStore(store),
        .pool => |class| s.pool.dropPoolStore(store, class, &s.sched, execEnv(s), &peaks, peak_trace_hook, free_cap),
        .held => {},
        .arena => |a| arena_mgr.dropArenaStore(store, a.owner, a.at, a.len, a.host, &s.sched, execEnv(s), &arena_check.inner),
        // The buffer aliases pages someone else keeps: the last pass that binds it runs before they may go.
        .mapped => |m| {
            const pending = store.rdma.get().last();
            if (store.seq.gt(s.sched.done) or pending.gt(pass_mod.RdmaState.doneCachedSeq(rdma_sync))) {
                if (s.mapped.retired.append(gpa, store)) |_| {
                    mapped_counters.addRetired(store.len);
                    if (m.backing != .arena_tail and timeline.memTraceEnabled()) {
                        @branchHint(.unlikely);
                        const id: u64 = switch (m.backing) {
                            .slab => |sl| @intFromPtr(sl),
                            .standalone, .arena_tail, .aliased => @intFromPtr(store),
                        };
                        const gen: u32 = switch (m.backing) {
                            .slab => |sl| sl.gen,
                            .standalone, .arena_tail, .aliased => store.gen,
                        };
                        timeline.recordMemLife(.{
                            .op = "retire",
                            .id = id,
                            .gen = gen,
                            .ptr = @intFromPtr(store.ptr),
                            .bytes = store.len,
                            .tag = "mapped_slab",
                            .pc = @returnAddress(),
                            .sched_done_seq = s.sched.done.raw(),
                            .last_use_seq = store.seq.raw(),
                        });
                    }
                } else |_| {
                    s.sched.waitFor(store.seq, execEnv(s)) catch {};
                    if (pending.isSome()) if (rdma_sync) |rs| {
                        s.sched.commitOpenRdmaPass(execEnv(s)) catch {};
                        rs.wait(pending) catch {};
                    };
                    if (pool_mod.Pool.storeStillBound(store, &s.sched, rdma_sync)) return;
                    freeAlias(s, store);
                }
            } else freeAlias(s, store);
        },
    }
}

// ── Tensor allocation & `into` ──

/// A row-contiguous tensor over a pool buffer whose bytes are whatever the buffer last held.
pub fn fresh(dtype: Dtype, shape: []const c_int) Error!*Tensor {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_fresh", @TypeOf(fresh), .{ dtype, shape });
    const t = try freshFor(dtype, shape, false);
    t.store.known_zero = false;
    return t;
}

/// `fresh` for a launch's output (`kernel.launchWith`), as against its scratch: the tensor `into` named when one is
/// armed, else a new ask.
pub fn freshOut(dtype: Dtype, shape: []const c_int) Error!*Tensor {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_freshOut", @TypeOf(freshOut), .{ dtype, shape });
    const dst = exec_session.takeArmedInto() orelse {
        const t = try freshFor(dtype, shape, false);
        t.store.known_zero = false;
        return t;
    };
    if (dst.dtype != dtype or !std.mem.eql(c_int, dst.dims(), shape) or !dst.rowContiguous() or dst.pending != null or dst.offset != 0)
        return refusing("an op's output unlike the tensor `into` named for it", error.TensorShape);
    const t = try share(dst);
    errdefer release(t);
    if (recordingOn()) if (plan.current().recorder) |rec| {
        _ = rec.ask(@max(t.nbytes(), 1), false, true) catch return error.OutOfMemory;
    };
    exec_session.markIntoTaken(dst.store);
    return t;
}

/// Armed `into` lifecycle: `.idle` -> `.armed` (via `into(dst)`) -> `.taken` (via `freshOut`) -> `.idle` (via `Into.end()`).
/// Makes simultaneous `into_next != null and into_taken != null` unrepresentable at compile time.
pub const IntoState = union(enum) {
    idle,
    armed: *Tensor,
    taken: *const Store,
};

/// The tensor the next op's output is (`plan.into`): a state owner's, which the op writes and the forward holds nothing
/// of after. `taken` with the op's result checks the op wrote there; `end` disarms it, on every path.
pub fn into(dst: *Tensor) Error!Into {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_into", @TypeOf(into), .{dst});
    try exec_session.armInto(dst);
    return .{};
}

/// The store an armed `into` names: a launch that reads it is refused (`kernel.launchWith`).
pub fn intoArmed() ?*const Store {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_intoArmed", @TypeOf(intoArmed), .{});
    return exec_session.armedStore();
}

pub const Into = struct {
    /// `result` must be the named tensor's bytes, its output asked through `freshOut`.
    pub fn taken(self: Into, result: *const Tensor) Error!void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_Into_taken", @TypeOf(taken), .{ self, result });
        return exec_session.checkIntoTaken(result);
    }

    pub fn end(self: Into) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_Into_end", @TypeOf(end), .{self});
        exec_session.clearInto();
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
    if (plan.arenaActive() and arena_mgr.active_arena != null) {
        t.store = try arena_mgr.arenaStore(
            len,
            for_host,
            plan.current().mode == .narrow,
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
            fault.activeSites(),
            poison.byte,
            &poison.skipped,
        );
        s.stats.asks += 1;
        s.stats.ask_bytes += len;
    }
    t.store.plan_gen = 0;
    t.store.wrote_gen = 0;
    t.store.dry_written = false;
    if (recordingOn()) if (plan.current().recorder) |rec| {
        errdefer dropStore(t.store);
        t.store.plan_ref = rec.ask(len, for_host, false) catch return error.OutOfMemory;
        t.store.plan_gen = exec_session.recording.gen;
    };
    noteTensorNew(t, @returnAddress());
    return t;
}

// ── Execution session & recording (docs/bill_redesign.md#recorder) ──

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

/// Consolidates `into` arming/taken state, recording metadata, dry recorder, and dry store pool holds
/// into a single state machine checked exhaustively by `recoverTickState()`.
pub const ExecSession = struct {
    into: IntoState = .idle,
    recording: Recording = .{},
    recording_gens: u32 = 0,
    /// A dry pass's dispatches go nowhere: each is dropped as it is made.
    dry_rec: metal.Recorder = .{},
    /// Refcount of scopes holding `storage`'s dry `Store` free-list across multiple dry recordings.
    /// When zero, `endRecording()` drains the pool automatically so unheld callers retain zero idle stores.
    dry_store_pool_holds: usize = 0,
    /// Test-seam compatibility mirror for external tests injecting a leaked `into_taken` via `test_hooks.intoTakenPtr()`.
    test_into_taken_seam: if (build_options.test_seams) ?*const Store else void = if (build_options.test_seams) null else {},

    pub fn armInto(self: *ExecSession, dst: *Tensor) Error!void {
        switch (self.into) {
            .armed => return refusing("an `into` while another is armed", error.TensorUnsupported),
            .idle, .taken => {
                self.into = .{ .armed = dst };
                if (comptime build_options.test_seams) self.test_into_taken_seam = null;
            },
        }
    }

    pub fn armedStore(self: *const ExecSession) ?*const Store {
        return switch (self.into) {
            .armed => |t| t.store,
            .idle, .taken => null,
        };
    }

    pub fn isIntoActive(self: *const ExecSession) bool {
        const seam_active = if (comptime build_options.test_seams) self.test_into_taken_seam != null else false;
        return switch (self.into) {
            .idle => seam_active,
            .armed, .taken => true,
        };
    }

    pub fn takeArmedInto(self: *ExecSession) ?*Tensor {
        return switch (self.into) {
            .armed => |dst| blk: {
                self.into = .idle;
                break :blk dst;
            },
            .idle, .taken => null,
        };
    }

    pub fn markIntoTaken(self: *ExecSession, store: *const Store) void {
        self.into = .{ .taken = store };
        if (comptime build_options.test_seams) self.test_into_taken_seam = store;
    }

    pub fn checkIntoTaken(self: *const ExecSession, result: *const Tensor) Error!void {
        switch (self.into) {
            .armed => return refusing("an `into` that no op's output took", error.TensorUnsupported),
            .idle => return refusing("an op's result that is not the tensor `into` named", error.TensorUnsupported),
            .taken => |store| {
                if (store != result.store) return refusing("an op's result that is not the tensor `into` named", error.TensorUnsupported);
            },
        }
    }

    pub fn clearInto(self: *ExecSession) void {
        self.into = .idle;
        if (comptime build_options.test_seams) self.test_into_taken_seam = null;
    }

    pub fn clearLeakedInto(self: *ExecSession) bool {
        const leaked = self.isIntoActive();
        self.clearInto();
        return leaked;
    }

    pub fn beginNewRecording(self: *ExecSession) void {
        self.recording_gens += 1;
        self.recording = .{ .gen = self.recording_gens };
    }

    pub fn resetRecording(self: *ExecSession, was_dry: bool, sched: ?*pass_mod.Scheduler) void {
        if (was_dry) {
            if (sched) |sc| sc.clearHazards();
            self.dry_rec.clear();
        }
        self.clearInto();
        self.recording.deinit();
        self.recording = .{};
        if (self.dry_store_pool_holds == 0) storage.deinitDryStorePool();
    }

    pub fn toSavedInto(self: *const ExecSession) struct { next: ?*Tensor, taken: ?*const Store } {
        return switch (self.into) {
            .idle => .{ .next = null, .taken = null },
            .armed => |t| .{ .next = t, .taken = null },
            .taken => |st_ptr| .{ .next = null, .taken = st_ptr },
        };
    }

    pub fn restoreSavedInto(self: *ExecSession, next: ?*Tensor, taken: ?*const Store) void {
        if (next) |t| {
            std.debug.assert(taken == null);
            self.into = .{ .armed = t };
            if (comptime build_options.test_seams) self.test_into_taken_seam = null;
        } else if (taken) |st_ptr| {
            self.into = .{ .taken = st_ptr };
            if (comptime build_options.test_seams) self.test_into_taken_seam = st_ptr;
        } else {
            self.clearInto();
        }
    }
};
var exec_session: ExecSession = .{};

fn recordingOn() bool {
    return plan.current().mode == .real or plan.current().mode == .dry;
}

/// Dry mode (`plan.Mode.dry`): every host decision runs and no GPU work does.
pub fn dryOn() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_dryOn", @TypeOf(dryOn), .{});
    return plan.current().mode == .dry;
}

/// True under any planned mode (`.real`, `.dry`, `.narrow`, or `.wide`): a process-global
/// cache must not capture transient recorded or arena-backed allocations here.
pub fn planActive() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_planActive", @TypeOf(planActive), .{});
    return plan.planned();
}

/// True while executing on `core`'s first-fit arena region (`.narrow` or `.wide`).
pub fn arenaActive() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_arenaActive", @TypeOf(arenaActive), .{});
    return plan.arenaActive();
}

/// Whether `ops.concatenate` may zero-copy alias `store` as a contiguous view:
/// strictly transient GPU scratch matching the active Cooler mode (1-to-1 dry/real/arena parity,
/// never aliasing persistent state owners, host rings, filling slabs, `.held`/`.mapped`, or
/// sub-ranges of un-planned `.pool` buffers).
pub fn canCoalesceStore(store: *const Store, full_span: bool) bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_canCoalesceStore", @TypeOf(canCoalesceStore), .{ store, full_span });
    if (store.escaped or store.fillable) return false;
    return switch (plan.current().mode) {
        .narrow, .wide => store.origin == .arena and !store.origin.arena.host and
            if (arena_mgr.active_arena) |ar| store.origin.arena.owner == ar.asHandle() else false,
        .dry => exec_session.recording.gen != 0 and store.origin == .dry and store.origin.dry == null and store.plan_gen == exec_session.recording.gen,
        .real => exec_session.recording.gen != 0 and store.origin == .pool and !store.dry_written and store.plan_gen == exec_session.recording.gen and
            if (plan.current().recorder) |rec| store.plan_ref < rec.asks.items.len and !rec.asks.items[store.plan_ref].host else false,
        .off => store.origin == .pool and !store.dry_written and full_span,
    };
}

/// A dry pass that makes the pipelines its dispatches name, as a real launch would, and still drops every dispatch:
/// a warm read off recorded plans, with no forward run.
pub var dry_makes: bool = false;

/// Whether a kernel's pipeline is neither looked up nor made here: a dry recording that is not making its own.
pub fn dryNoPipeline() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_dryNoPipeline", @TypeOf(dryNoPipeline), .{});
    return dryOn() and !dry_makes;
}

/// A dry recording's pipeline: none is looked up or made; a group may hold Metal's most threads.
pub const dry_pipeline: metal.Pipeline = .{ .raw = null, .max_threads = 1024 };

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
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_noteZeroFill", @TypeOf(noteZeroFill), .{n});
    if (state) |*s| s.stats.zero_fill_bytes += n;
}

/// `t`'s bytes for a host read (`route.data`, `route.item`). In a recording, a read of bytes the execution's own
/// dispatches wrote is a readback (D10): a real one reads them, a dry one has none and is refused by name.
pub fn readBytes(t: *const Tensor) Error![]u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_readBytes", @TypeOf(readBytes), .{t});
    if (!recordingOn()) return hostRead(t);
    if (t.store.wrote_gen == exec_session.recording.gen) {
        exec_session.recording.readbacks += 1;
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
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_recordingReadbacks", @TypeOf(recordingReadbacks), .{});
    return .{ .all = exec_session.recording.readbacks, .results = exec_session.recording.results };
}

/// A readback that steers no shape (`plan.hostResult`): `t`'s bytes, and in a dry recording made-up ones under its fill.
pub fn hostResult(t: *const Tensor, below: ?u32) Error![]u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_hostResult", @TypeOf(hostResult), .{ t, below });
    if (!dryOn() or t.store.wrote_gen != exec_session.recording.gen) {
        if (recordingOn() and t.store.wrote_gen == exec_session.recording.gen) exec_session.recording.results += 1;
        return readBytes(t);
    }
    if (!t.rowContiguous()) return error.NotRowContiguous;
    exec_session.recording.readbacks += 1;
    exec_session.recording.results += 1;
    const b = gpa.alloc(u8, t.nbytes()) catch return error.OutOfMemory;
    exec_session.recording.made_up.append(gpa, b) catch {
        gpa.free(b);
        return error.OutOfMemory;
    };
    @memset(b, 0);
    if (exec_session.recording.fill == .ramp) for (std.mem.bytesAsSlice(u32, b[0 .. b.len / 4 * 4]), 0..) |*w, i| {
        const v: u32 = @intCast((i + 1) & 0xffff_ffff);
        w.* = if (below) |m| v % m else v;
    };
    return b;
}

/// The store's last reference went: notify the active recording if this ask belonged to it.
fn noteDeath(store: *const Store) void {
    if (store.plan_gen != 0 and store.plan_gen == exec_session.recording.gen) {
        if (plan.current().recorder) |rec| rec.free(store.plan_ref);
    }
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
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_beginRecording", @TypeOf(beginRecording), .{ how, recorder });
    if (arena_mgr.isSuspended()) return refusing("a recording while an execution is suspended", error.TensorUnsupported);
    if (plan.current().mode != .off) return refusing("a recording inside an execution", error.TensorUnsupported);
    if (exec_session.armedStore() != null) return refusing("a recording begun with an `into` armed", error.TensorUnsupported);
    const s = try st();
    exec_session.beginNewRecording();
    switch (how) {
        .real => plan.current().* = .{ .mode = .real, .recorder = recorder },
        .dry => |d| {
            // A dry recording starts with nothing of a real pass open or in flight.
            try s.sched.syncState(execEnv(s));
            exec_session.recording.fill = d.fill;
            plan.current().* = .{ .mode = .dry, .recorder = recorder, .driver = d.driver };
        },
    }
}

pub fn holdDryStorePool() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_holdDryStorePool", @TypeOf(holdDryStorePool), .{});
    exec_session.dry_store_pool_holds += 1;
}

pub fn releaseDryStorePool() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_releaseDryStorePool", @TypeOf(releaseDryStorePool), .{});
    std.debug.assert(exec_session.dry_store_pool_holds > 0);
    exec_session.dry_store_pool_holds -= 1;
    if (exec_session.dry_store_pool_holds == 0 and !dryOn()) storage.deinitDryStorePool();
}

pub fn dryStorePoolLen() usize {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_dryStorePoolLen", @TypeOf(dryStorePoolLen), .{});
    return storage.dryStorePoolLen();
}

/// The recording's end.
pub fn endRecording() Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_endRecording", @TypeOf(endRecording), .{});
    const was_dry = dryOn();
    plan.current().* = .{};
    exec_session.resetRecording(was_dry, if (state) |*s| &s.sched else null);
}

// ── Arena lifecycle & suspend/resume orchestration ──

/// Exact Metal bytes held across the shared wide arena and all live per-model narrow arenas, readable off the
/// inference thread.
pub fn arenaTotal() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_arenaTotal", @TypeOf(arenaTotal), .{});
    return arena_mgr.arenaTotal();
}

/// Exact Metal bytes held by the shared wide arena alone, readable off the inference thread.
pub fn wideArenaTotal() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_wideArenaTotal", @TypeOf(wideArenaTotal), .{});
    return arena_mgr.wideArenaTotal();
}

/// Exact Metal bytes summed across all live per-model narrow arenas, readable off the inference thread.
pub fn narrowArenaTotal() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_narrowArenaTotal", @TypeOf(narrowArenaTotal), .{});
    return arena_mgr.narrowArenaTotal();
}

/// The shared wide arena's layout; null before the first planned load.
pub fn arenaLayout() ?plan.region.Layout {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_arenaLayout", @TypeOf(arenaLayout), .{});
    return arena_mgr.arenaLayout();
}

/// Exact Metal bytes held by `na`.
pub fn narrowArenaBytes(na: *const NarrowArena) u64 {
    return arena_mod.Manager.narrowArenaBytes(na);
}

/// Allocates a dedicated per-model narrow arena (`[narrow_host_ring x ring_replicas | narrow_scratch]`).
pub fn narrowArenaCreate(layout: plan.region.Layout) Error!*NarrowArena {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_narrowArenaCreate", @TypeOf(narrowArenaCreate), .{layout});
    const s = try st();
    return arena_mgr.narrowArenaCreate(layout, plan.current().mode != .off, s.dev, refusal());
}

/// Destroys a per-model narrow arena once none of its stores is alive, returning its exact bytes from `arenaTotal()`.
pub fn narrowArenaDestroy(na: *NarrowArena) Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_narrowArenaDestroy", @TypeOf(narrowArenaDestroy), .{na});
    const s = try st();
    return arena_mgr.narrowArenaDestroy(na, &s.sched, execEnv(s), &arena_check.inner, refusal());
}

/// Makes the arena `layout` asks for, at a planned load's end, or keeps/grows the shared wide arena.
pub fn arenaFor(layout: plan.region.Layout) Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_arenaFor", @TypeOf(arenaFor), .{layout});
    const s = try st();
    return arena_mgr.arenaFor(layout, plan.current().mode != .off, plan.arenaActive(), &s.sched, execEnv(s), &arena_check.inner, refusal());
}

/// A planned load lets go of the arena: it goes with the last holder, when none of its stores is alive.
pub fn arenaRelease() Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_arenaRelease", @TypeOf(arenaRelease), .{});
    if (arena_mgr.isSuspended()) return refusing("the arena released while an execution is suspended", error.TensorUnsupported);
    const s = &(state orelse return);
    return arena_mgr.arenaRelease(plan.arenaActive(), &s.sched, execEnv(s), &arena_check.inner, refusal());
}

/// Retries `mlock` on any live static wide or narrow arenas whose initial pin failed under load-time pressure.
pub fn retryUnpinnedArenas() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_retryUnpinnedArenas", @TypeOf(retryUnpinnedArenas), .{});
    arena_mgr.retryUnpinned();
}

/// The page-aligned tail past `Layout.keep` in a mapped arena, ready to alias as `PageSlab`s; null without a kept tail.
pub fn arenaTail() ?[]align(std.heap.page_size_max) u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_arenaTail", @TypeOf(arenaTail), .{});
    return arena_mgr.arenaTail();
}

/// Claims exclusive ownership of the mapped arena tail for aliasing (`expert_stream.installAliasedLayers`).
pub fn arenaBindTail() Error![]align(std.heap.page_size_max) u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_arenaBindTail", @TypeOf(arenaBindTail), .{});
    return arena_mgr.arenaBindTail(refusal());
}

/// Releases the borrower's claim on the mapped arena tail after all aliased slabs have been destroyed.
pub fn arenaUnbindTail() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_arenaUnbindTail", @TypeOf(arenaUnbindTail), .{});
    arena_mgr.arenaUnbindTail();
}

/// True while the tail past `Layout.keep` is leased from its borrower for GPU use.
pub fn arenaLeaseHeld() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_arenaLeaseHeld", @TypeOf(arenaLeaseHeld), .{});
    return arena_mgr.arenaLeaseHeld();
}

/// Leases the arena's tail past `Layout.keep` to the GPU after its borrower drains its aliased slabs.
pub fn arenaTakeLease() Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_arenaTakeLease", @TypeOf(arenaTakeLease), .{});
    return arena_mgr.arenaTakeLease(plan.arenaActive(), refusal());
}

/// Waits for any pass touching the arena's tail to complete and returns the tail lease to the borrower.
pub fn arenaReturnLease() Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_arenaReturnLease", @TypeOf(arenaReturnLease), .{});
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
    pass_phase: timeline.PassPhase,
    wide_phase: u32,
    exact_f32: bool,
};

/// True while a Metal compute pass is currently open on the engine queue.
pub fn hasOpenPass() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_hasOpenPass", @TypeOf(hasOpenPass), .{});
    const s = &(state orelse return false);
    return s.sched.hasOpenPass();
}

/// True while an outer execution context is suspended via `suspendExecution()`.
pub fn isSuspended() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_isSuspended", @TypeOf(isSuspended), .{});
    return arena_mgr.isSuspended();
}

/// TEST-ONLY: resets leaked suspension state so a failing test does not poison subsequent tests.
pub fn resetSuspendedForTest() void {
    if (comptime !build_options.test_seams) return;
    if (comptime split.call_cooler_extern) {
        const uc = @import("../unit_call.zig");
        const Fn = @TypeOf(resetSuspendedForTest);
        return uc.callTyped("sushi_cooler_test_core_reset_suspended_" ++ uc.abiSigHex(Fn), Fn, .{});
    }
    if (!arena_mgr.isSuspended()) return;
    arena_mgr.resetSuspendedForTest();
    plan.current().* = .{};
    exec_session.clearInto();
    if (state) |*s| s.pool.wide = 0;
    _ = matmul.swapExactF32(false);
}

/// True when `suspendExecution()` preconditions hold (active narrow/wide execution, no open pass, no armed `into`,
/// no nested suspension).
pub fn canSuspendExecution() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_canSuspendExecution", @TypeOf(canSuspendExecution), .{});
    if (arena_mgr.isSuspended()) return false;
    if (plan.current().mode != .narrow and plan.current().mode != .wide) return false;
    if (arena_mgr.active_arena == null) return false;
    if (exec_session.isIntoActive()) return false;
    const s = &(state orelse return false);
    if (s.sched.pass != null or s.sched.next_in.count() != 0 or s.sched.next_out.count() != 0) return false;
    if (s.sched.hasPendingExternalEvents(ext_event_abort)) return false;
    return true;
}

/// Suspends the active narrow or wide execution on the inference thread so another model's narrow execution can run
/// on its own `NarrowArena`.
pub fn suspendExecution() Error!SavedExecution {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_suspendExecution", @TypeOf(suspendExecution), .{});
    if (arena_mgr.isSuspended()) return refusing("nested execution suspension", error.TensorUnsupported);
    if (plan.current().mode != .narrow and plan.current().mode != .wide)
        return refusing("suspendExecution outside a narrow or wide execution", error.TensorUnsupported);
    const ar = arena_mgr.active_arena orelse return refusing("suspendExecution without an active arena", error.TensorUnsupported);
    if (exec_session.isIntoActive())
        return refusing("suspendExecution with an armed `into`", error.TensorUnsupported);
    const s = try st();
    if (s.sched.pass != null or s.sched.next_in.count() != 0 or s.sched.next_out.count() != 0)
        return refusing("suspendExecution with an open Metal compute pass", error.TensorUnsupported);
    if (s.sched.hasPendingExternalEvents(ext_event_abort)) {
        try s.sched.syncState(execEnv(s));
        if (ext_event_abort) |ea| {
            if (ea.drain_fn) |drain| drain(ea.ctx);
        }
        if (s.sched.hasPendingExternalEvents(ext_event_abort)) {
            return refusing("suspendExecution with active external offload waits or pins", error.TensorUnsupported);
        }
    }

    const saved_into = exec_session.toSavedInto();
    const saved: SavedExecution = .{
        .session = plan.current().*,
        .arena = arena_mgr.suspendState(ar),
        .into_next = saved_into.next,
        .into_taken = saved_into.taken,
        .refused_wide = refused_wide,
        .refused_why = refused_why,
        .phase = phase,
        .pass_phase = pass_phase,
        .wide_phase = s.pool.wide,
        .exact_f32 = matmul.swapExactF32(false),
    };
    plan.current().* = .{};
    exec_session.clearInto();
    refused_wide = null;
    refused_why = null;
    s.pool.wide = 0;
    return saved;
}

/// Resumes a suspended execution context once hosted work has finished and closed any Metal pass.
pub fn resumeExecution(saved: SavedExecution) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_resumeExecution", @TypeOf(resumeExecution), .{saved});
    const s = &state.?;
    std.debug.assert(s.sched.pass == null);
    std.debug.assert(s.sched.next_in.count() == 0 and s.sched.next_out.count() == 0);
    std.debug.assert(plan.current().mode == .off);
    std.debug.assert(!exec_session.isIntoActive());

    arena_mgr.resumeState(saved.arena);
    plan.current().* = saved.session;
    exec_session.restoreSavedInto(saved.into_next, saved.into_taken);
    refused_wide = saved.refused_wide;
    refused_why = saved.refused_why;
    phase = saved.phase;
    pass_phase = saved.pass_phase;
    s.pool.wide = saved.wide_phase;
    _ = matmul.swapExactF32(saved.exact_f32);
}

/// Begins a planned narrow execution (decode, verify, draft, joined, sample) on the shared D97 arena region.
pub fn beginNarrow() Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_beginNarrow", @TypeOf(beginNarrow), .{});
    return beginRegion(.narrow, null, 0);
}

/// Begins a planned narrow execution on a dedicated per-model `NarrowArena`.
pub fn beginNarrowOn(target: *NarrowArena) Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_beginNarrowOn", @TypeOf(beginNarrowOn), .{target});
    return beginRegion(.narrow, target, 0);
}

/// Ends a planned narrow execution; refuses with `PlanEscape` if any store of it remains alive.
pub fn endNarrow() Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_endNarrow", @TypeOf(endNarrow), .{});
    return endRegion();
}

/// Aborts a planned narrow execution; any live stores become escaped.
pub fn abortNarrow() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_abortNarrow", @TypeOf(abortNarrow), .{});
    abortRegion();
}

/// Begins a planned wide execution (prefill chunk, vision encode) on the shared D97 arena region.
pub fn beginWide() Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_beginWide", @TypeOf(beginWide), .{});
    return beginWideBand(0);
}

/// Begins a planned wide execution whose scratch asks of at most `band_limit` bytes take the band down from the
/// region's top (`plan.region.Split`); its region is sized by `plan.region.needSplit` with the same limit.
pub fn beginWideBand(band_limit: u64) Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_beginWideBand", @TypeOf(beginWideBand), .{band_limit});
    return beginRegion(.wide, null, band_limit);
}

/// Ends a planned wide execution; refuses with `PlanEscape` if any store of it remains alive.
pub fn endWide() Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_endWide", @TypeOf(endWide), .{});
    return endRegion();
}

/// Aborts a planned wide execution; any live stores become escaped.
pub fn abortWide() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_abortWide", @TypeOf(abortWide), .{});
    abortRegion();
}

fn beginRegion(mode: plan.Mode, target: ?*NarrowArena, band_limit: u64) Error!void {
    std.debug.assert(mode == .narrow or mode == .wide);
    if (plan.current().mode != .off) return refusing("an execution begun inside a recording or another execution", error.TensorUnsupported);
    if (exec_session.armedStore() != null) return refusing("an execution begun with an `into` armed", error.TensorUnsupported);
    const kind: arena_mod.ExecutionKind = if (mode == .narrow) .narrow else .wide;
    const s = try st();
    try arena_mgr.beginRegion(kind, target, band_limit, false, false, &s.sched, rdma_sync, &s.stats, &refused_wide, refusal());
    plan.current().* = .{ .mode = mode };
}

fn endRegion() Error!void {
    const s = &state.?;
    const was_wide = plan.current().mode == .wide;
    defer {
        plan.current().* = .{};
        exec_session.clearInto();
    }
    try arena_mgr.endRegion(was_wide, &s.sched, execEnv(s), &arena_check.inner, arena_check.byte, &arena_check.hits, refusal());
}

fn abortRegion() void {
    const s = &(state orelse return);
    const was_wide = plan.current().mode == .wide;
    if (!arena_mgr.abortRegion(was_wide, &s.sched, execEnv(s), &arena_check.inner, arena_check.byte, &arena_check.hits)) return;
    plan.current().* = .{};
    exec_session.clearInto();
}

// ── Host, mapped, slab, and view constructors ──

/// `fresh` over a buffer no pass has yet to run over: the host may write it at once.
pub fn freshHost(dtype: Dtype, shape: []const c_int) Error!*Tensor {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_freshHost", @TypeOf(freshHost), .{ dtype, shape });
    const t = try freshFor(dtype, shape, true);
    t.store.known_zero = false;
    return t;
}

/// MLX's `array(value, dtype)` for a float dtype: the value through float, rounded to the dtype on the host.
pub fn scalar(value: f64, dtype: Dtype) Error!*Tensor {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_scalar", @TypeOf(scalar), .{ value, dtype });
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
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_counterPage", @TypeOf(counterPage), .{});
    const s = try st();
    const t = try s.boxes.counterPage(s.dev);
    noteTensorNew(t, @returnAddress());
    return t;
}

/// A tensor holding a copy of `bytes`.
pub fn fromHost(bytes: []const u8, dtype: Dtype, shape: []const c_int) Error!*Tensor {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_fromHost", @TypeOf(fromHost), .{ bytes, dtype, shape });
    const t = try freshFor(dtype, shape, true);
    errdefer release(t);
    t.store.known_zero = false;
    if (t.nbytes() != bytes.len) return error.TensorShape;
    @memcpy(t.store.ptr[0..bytes.len], bytes);
    return t;
}

const TailBorrowHooks = struct {
    pub fn borrow(_: @This(), ptr: [*]u8, len: usize) ?storage.TailBorrow {
        return arena_mgr.borrowTailBuffer(ptr, len);
    }
};

/// A tensor over `ptr`, page-aligned memory its maker mapped and filled: no copy, and the pages are wired once.
pub fn wrapMapped(ptr: [*]u8, dtype: Dtype, shape: []const c_int, payload: ?*anyopaque, release_fn: MappedRelease) Error!*Tensor {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_wrapMapped", @TypeOf(wrapMapped), .{ ptr, dtype, shape, payload, release_fn });
    const s = try st();
    const t = try storage.MappedStorage.wrapMappedInner(&s.boxes, &mapped_counters, &s.stats, ptr, dtype, shape, payload, release_fn, false, false, TailBorrowHooks{});
    noteTensorNew(t, @returnAddress());
    return t;
}

/// Like `wrapMapped`, for pages already owned and accounted for under another Metal buffer (e.g. static arena tail).
pub fn wrapMappedAliased(ptr: [*]u8, dtype: Dtype, shape: []const c_int, payload: ?*anyopaque, release_fn: MappedRelease) Error!*Tensor {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_wrapMappedAliased", @TypeOf(wrapMappedAliased), .{ ptr, dtype, shape, payload, release_fn });
    const s = try st();
    const t = try storage.MappedStorage.wrapMappedInner(&s.boxes, &mapped_counters, &s.stats, ptr, dtype, shape, payload, release_fn, true, false, TailBorrowHooks{});
    noteTensorNew(t, @returnAddress());
    return t;
}

/// Like `wrapMapped`, for streaming `PageSlab` mappings whose bytes may be asynchronously filled under `fill_marks`.
pub fn wrapMappedFillable(ptr: [*]u8, dtype: Dtype, shape: []const c_int, payload: ?*anyopaque, release_fn: MappedRelease) Error!*Tensor {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_wrapMappedFillable", @TypeOf(wrapMappedFillable), .{ ptr, dtype, shape, payload, release_fn });
    const s = try st();
    const t = try storage.MappedStorage.wrapMappedInner(&s.boxes, &mapped_counters, &s.stats, ptr, dtype, shape, payload, release_fn, false, true, TailBorrowHooks{});
    noteTensorNew(t, @returnAddress());
    return t;
}

/// Like `wrapMappedAliased`, for streaming `PageSlab` mappings whose bytes may be asynchronously filled under `fill_marks`.
pub fn wrapMappedAliasedFillable(ptr: [*]u8, dtype: Dtype, shape: []const c_int, payload: ?*anyopaque, release_fn: MappedRelease) Error!*Tensor {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_wrapMappedAliasedFillable", @TypeOf(wrapMappedAliasedFillable), .{ ptr, dtype, shape, payload, release_fn });
    const s = try st();
    const t = try storage.MappedStorage.wrapMappedInner(&s.boxes, &mapped_counters, &s.stats, ptr, dtype, shape, payload, release_fn, true, true, TailBorrowHooks{});
    noteTensorNew(t, @returnAddress());
    return t;
}

/// `wrapMapped` for a state owner's buffer (a request's `Media`): written in place by an op while it is sole.
pub fn wrapOwned(ptr: [*]u8, dtype: Dtype, shape: []const c_int, payload: ?*anyopaque, release_fn: MappedRelease) Error!*Tensor {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_wrapOwned", @TypeOf(wrapOwned), .{ ptr, dtype, shape, payload, release_fn });
    const t = try wrapMapped(ptr, dtype, shape, payload, release_fn);
    t.store.origin.mapped.owned = true;
    return t;
}

/// Wraps a page-aligned mapping (`ptr[0..len]`) ONCE as a shared `MappedSlab` holding one `metal.Buffer`.
pub fn createMappedSlab(ptr: [*]u8, len: usize, payload: ?*anyopaque, release_fn: MappedRelease) Error!*MappedSlab {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_createMappedSlab", @TypeOf(createMappedSlab), .{ ptr, len, payload, release_fn });
    const s = try st();
    return storage.MappedStorage.createMappedSlab(&mapped_counters, &s.stats, ptr, len, payload, release_fn);
}

/// Drops one reference on `slab`; when the last reference dies, releases its `metal.Buffer` and invokes `release_fn`.
pub fn releaseMappedSlab(slab: *MappedSlab) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_releaseMappedSlab", @TypeOf(releaseMappedSlab), .{slab});
    storage.MappedStorage.releaseMappedSlabWithSeq(slab, &mapped_counters, if (state) |*s| &s.stats else null, if (state) |s| s.sched.done else null);
}

/// A tensor over `[offset .. offset + nbytes]` inside an existing `MappedSlab`.
pub fn wrapMappedSlice(slab: *MappedSlab, offset: usize, dtype: Dtype, shape: []const c_int) Error!*Tensor {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_wrapMappedSlice", @TypeOf(wrapMappedSlice), .{ slab, offset, dtype, shape });
    const s = try st();
    const t = try storage.MappedStorage.wrapMappedSlice(&s.boxes, slab, offset, dtype, shape);
    noteTensorNew(t, @returnAddress());
    return t;
}

const Core = @This();

const MoveHooks = struct {
    s: *State,

    pub fn done(h: MoveHooks) PassSeq {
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
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_moveToMapped", @TypeOf(moveToMapped), .{ t, ptr, len, payload, release_fn });
    const s = try st();
    return storage.MappedStorage.moveToMappedInner(t, &mapped_counters, &s.stats, refusal(), ptr, len, payload, release_fn, false, MoveHooks{ .s = s });
}

/// Like `moveToMapped`, assuming the caller already called `core.sync()` after all GPU ops producing `t`.
pub fn moveToMappedSynced(t: *Tensor, ptr: [*]u8, len: usize, payload: ?*anyopaque, release_fn: MappedRelease) Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_moveToMappedSynced", @TypeOf(moveToMappedSynced), .{ t, ptr, len, payload, release_fn });
    const s = try st();
    return storage.MappedStorage.moveToMappedInner(t, &mapped_counters, &s.stats, refusal(), ptr, len, payload, release_fn, true, MoveHooks{ .s = s });
}

/// Like `moveToMapped`, moving `t`'s pool store into `[offset .. offset + store.len]` of `slab`.
pub fn moveToMappedSlice(t: *Tensor, slab: *MappedSlab, offset: usize, already_synced: bool) Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_moveToMappedSlice", @TypeOf(moveToMappedSlice), .{ t, slab, offset, already_synced });
    const s = try st();
    return storage.MappedStorage.moveToMappedSlice(t, refusal(), slab, offset, already_synced, MoveHooks{ .s = s });
}

/// Another tensor on `base`'s bytes, to be given its own shape, strides and offset.
pub fn share(base: *const Tensor) Error!*Tensor {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_share", @TypeOf(share), .{base});
    const s = try st();
    const t = try s.boxes.share(base);
    noteTensorNew(t, @returnAddress());
    return t;
}

pub fn release(t: *Tensor) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_release", @TypeOf(release), .{t});
    // A box holds one tensor at a time: released again before it is reused, it would sit in the free list twice and
    // give two owners one tensor, and its store would go back to the pool while in use.
    if (!t.live) {
        double_releases += 1;
        if (timeline.memGuardEnabled()) {
            @branchHint(.unlikely);
            timeline.recordGuardFault(
                "double_free",
                "array",
                @intFromPtr(t),
                t.gen,
                0,
                0,
                @returnAddress(),
                if (state) |s| s.sched.done.raw() else 0,
                0,
            );
        }
        return mlx.latchError("[engine] release: a tensor released twice");
    }
    if (timeline.memArrayTraceEnabled()) {
        @branchHint(.unlikely);
        timeline.recordMemLife(.{
            .op = "array_free",
            .id = @intFromPtr(t),
            .gen = t.gen,
            .ptr = @intFromPtr(t.store.ptr) + t.offset,
            .bytes = t.nbytes(),
            .tag = "array",
            .pc = @returnAddress(),
            .sched_done_seq = if (state) |s| s.sched.done.raw() else 0,
            .last_use_seq = t.store.seq.raw(),
        });
    }
    if (t.pending) |p| freePending(p);
    dropStore(t.store);
    state.?.boxes.unbox(t);
}

/// `a` as a tensor the caller releases: ours with one more reference.
pub fn take(a: mlx.mlx_array) Error!*Tensor {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_take", @TypeOf(take), .{a});
    // An empty handle is what a maker that failed gave its caller: the op that takes it says so.
    if (a.ctx == null) return error.TensorNull;
    if (isOurs(a)) return share(try ready(a));
    return refusing("non-Cooler handle in zero-MLX build", error.TensorUnsupported);
}

/// The tensor behind `a` with its bytes final: a slice update still pending is written first.
pub fn ready(a: mlx.mlx_array) Error!*Tensor {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_ready", @TypeOf(ready), .{a});
    const t = of(a);
    // Its box waits for the next tensor, and its store may already be another's.
    if (!t.live) {
        if (timeline.memGuardEnabled()) {
            @branchHint(.unlikely);
            timeline.recordGuardFault(
                "use_after_free",
                "array",
                @intFromPtr(t),
                t.gen,
                0,
                0,
                @returnAddress(),
                if (state) |s| s.sched.done.raw() else 0,
                0,
            );
        }
        return refusing("a tensor used after its release", error.TensorUnsupported);
    }
    if (t.pending != null) try @import("ops.zig").settle(t);
    return t;
}

/// `t` now owns `from`'s bytes and layout; `from` is gone.
pub fn adopt(t: *Tensor, from: *Tensor) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_adopt", @TypeOf(adopt), .{ t, from });
    if (timeline.memArrayTraceEnabled()) {
        @branchHint(.unlikely);
        timeline.recordMemLife(.{
            .op = "array_free",
            .id = @intFromPtr(from),
            .gen = from.gen,
            .ptr = @intFromPtr(from.store.ptr) + from.offset,
            .bytes = from.nbytes(),
            .tag = "array",
            .pc = @returnAddress(),
            .sched_done_seq = if (state) |s| s.sched.done.raw() else 0,
            .last_use_seq = from.store.seq.raw(),
        });
    }
    dropStore(t.store);
    t.store = from.store;
    t.offset = from.offset;
    t.strides = from.strides;
    t.row_contiguous = from.row_contiguous;
    state.?.boxes.unbox(from);
}

/// Whether no one else reads `store`'s bytes, so that a write into them changes nothing another holder sees.
pub fn sole(store: *const Store) Error!bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_sole", @TypeOf(sole), .{store});
    return storage.sole(store);
}

/// Like `sole`, allowing `extra_refs` caller-owned alias handles on `store`.
pub fn soleWith(store: *const Store, extra_refs: u32) Error!bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_soleWith", @TypeOf(soleWith), .{ store, extra_refs });
    return storage.soleWith(store, extra_refs);
}

pub fn countUpdate(in_place: bool) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_countUpdate", @TypeOf(countUpdate), .{in_place});
    const s = &state.?.stats;
    if (in_place) s.updates_in_place += 1 else s.updates_copied += 1;
}

pub fn newPending(update: *Tensor, start: []const c_int, stop: []const c_int) Error!*Pending {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_newPending", @TypeOf(newPending), .{ update, start, stop });
    return storage.newPending(update, start, stop);
}

pub fn freePending(p: *Pending) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_freePending", @TypeOf(freePending), .{p});
    release(p.update);
    gpa.destroy(p);
}

/// Drops any pending slice update on `t`, releasing its update tensor without applying it.
pub fn dropPending(t: *Tensor) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_dropPending", @TypeOf(dropPending), .{t});
    if (t.pending) |p| {
        t.pending = null;
        freePending(p);
    }
}

// ── Passes & host synchronization ──

/// The open pass, begun now if none is.
pub fn pass() Error!metal.Pass {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_pass", @TypeOf(pass), .{});
    const s = try st();
    const dry = dryOn();
    const prof = kernelProfOn();
    const rec = recordingOn();
    const dbl = (if (comptime build_options.test_seams) kernel_double_hook != null else false) or profiler.double_env != null;
    s.sched.pass_flags = .{
        .dry_on = dry,
        .kernel_prof_on = prof,
        .recording_on = rec,
        .doubling_on = dbl,
    };
    s.sched.setRepeat(if (rec) 1 else rep_stage_n);
    if (dry) return .{ .cmd = null, .encoder = null, .rec = &exec_session.dry_rec };
    return s.sched.openPass(execEnv(s), prof);
}

/// Binds the bytes of `t`, which the dispatch being encoded reads, at `index` of the open pass.
pub fn bind(p: metal.Pass, t: *const Tensor, index: usize) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_bind", @TypeOf(bind), .{ p, t, index });
    const s = &state.?;
    const flags = s.sched.pass_flags;
    if (flags.dry_on) return;
    const tail_range = if (t.store.origin == .arena and !t.store.escaped) arena_mod.noteBindTail(t, s.sched.seq) else null;
    s.sched.bind(p, t, index, false, flags.kernel_prof_on, tail_range);
}

/// `bind` for bytes the dispatch being encoded writes.
pub fn bindOut(p: metal.Pass, t: *const Tensor, index: usize) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_bindOut", @TypeOf(bindOut), .{ p, t, index });
    const s = &state.?;
    const flags = s.sched.pass_flags;
    if (flags.dry_on) {
        t.store.wrote_gen = exec_session.recording.gen;
        if (t.store.origin != .dry and (s.boxes.counters == null or t.store != s.boxes.counters.?.store)) {
            t.store.dry_written = true;
        }
        return;
    }
    const tail_range = if (t.store.origin == .arena and !t.store.escaped) arena_mod.noteBindTail(t, s.sched.seq) else null;
    s.sched.bindOut(p, t, index, false, flags.kernel_prof_on, tail_range);
}

/// `bindOut` for a write that misses every element the dispatches before it write to `t`.
pub fn bindOutDisjoint(p: metal.Pass, t: *const Tensor, index: usize) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_bindOutDisjoint", @TypeOf(bindOutDisjoint), .{ p, t, index });
    const s = &state.?;
    const flags = s.sched.pass_flags;
    if (flags.dry_on) {
        t.store.wrote_gen = exec_session.recording.gen;
        if (t.store.origin != .dry and (s.boxes.counters == null or t.store != s.boxes.counters.?.store)) {
            t.store.dry_written = true;
        }
        return;
    }
    const tail_range = if (t.store.origin == .arena and !t.store.escaped) arena_mod.noteBindTail(t, s.sched.seq) else null;
    s.sched.bindOutDisjoint(p, t, index, false, flags.kernel_prof_on, tail_range);
}

inline fn beforeDispatch() void {
    const s = &state.?;
    const flags = s.sched.pass_flags;
    s.sched.beforeDispatch(&s.stats, flags.dry_on, &exec_session.dry_rec, s.boxes.counters, flags.recording_on, exec_session.recording.gen, flags.kernel_prof_on, &profiler);
}

/// Records the dispatch whose buffers were just bound, at its level in the pass.
pub fn dispatch(p: metal.Pass, grid: metal.Size, group: metal.Size) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_dispatch", @TypeOf(dispatch), .{ p, grid, group });
    const s = &state.?;
    const flags = s.sched.pass_flags;
    if (flags.dry_on) {
        exec_session.dry_rec.clear();
        return;
    }
    beforeDispatch();
    p.dispatch(grid, group);
    if (flags.doubling_on and !flags.rep_on) {
        @branchHint(.unlikely);
        const hook = if (comptime build_options.test_seams) kernel_double_hook else null;
        if (profiler.kernelDoubled(hook, &s.stats)) {
            s.sched.doubledLevel();
            p.dispatch(grid, group);
        }
    }
    if (flags.rep_on and s.sched.rec.gate == null) {
        @branchHint(.unlikely);
        var r: u32 = 1;
        while (r < s.sched.repeat_n) : (r += 1) {
            s.sched.doubledLevel();
            p.dispatch(grid, group);
        }
    }
}

pub const DispatchGateResult = struct { slots: u32, bad: u32 };
var active_gate: metal.Recorder.DispatchGate = undefined;

/// Begins a scoped GPU indirect-dispatch gate on the open pass scheduler. Every subsequent
/// `dispatch`/`dispatchGroups` reads its `[3]u32` threadgroup count from `args` at
/// `base_offset + slot * 12` and records the original threadgroup grid into `full`.
/// Returns `false` in dry recording mode so dry probes keep recording worst-case work.
pub fn beginDispatchGate(args: *const Tensor, base_offset: usize, full: []u32, max_slots: u32) Error!bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_beginDispatchGate", @TypeOf(beginDispatchGate), .{ args, base_offset, full, max_slots });
    const s = try st();
    if (dryOn()) return false;
    if (s.sched.rec.gate != null) return refusing("nested dispatch gate", error.TensorUnsupported);
    if (s.sched.no_kick_depth == 0) return refusing("dispatch gate outside no-kick scope", error.TensorUnsupported);
    const total_bytes = std.math.mul(usize, max_slots, 12) catch return error.TensorShape;
    const end_off = std.math.add(usize, base_offset, total_bytes) catch return error.TensorShape;
    if (args.dtype != .uint32 or !args.rowContiguous() or (args.store.at + args.offset) % 4 != 0 or base_offset % 4 != 0 or end_off > args.nbytes() or full.len < @as(usize, max_slots) * 3) return error.TensorShape;
    active_gate = .{
        .args = args.store.buffer,
        .base_offset = args.store.at + args.offset + base_offset,
        .full = full,
        .slot = 0,
        .max_slots = max_slots,
        .bad = 0,
        .store = @ptrCast(args.store),
    };
    s.sched.rec.gate = &active_gate;
    return true;
}

/// Cache moves that preserve committed rows must follow host metadata even on rejection.
/// Returns the previous setting, or null outside a gate.
pub fn setGateMaintenance(on: bool) ?bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_setGateMaintenance", @TypeOf(setGateMaintenance), .{on});
    const s = &(state orelse return null);
    const g = s.sched.rec.gate orelse return null;
    const prev = g.maintenance;
    g.maintenance = on;
    return prev;
}

/// Closes the active indirect-dispatch gate and returns the consumed slot count and fallback error count.
pub fn endDispatchGate() DispatchGateResult {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_endDispatchGate", @TypeOf(endDispatchGate), .{});
    const s = &(state orelse return .{ .slots = 0, .bad = 0 });
    const g = s.sched.rec.gate orelse return .{ .slots = 0, .bad = 0 };
    s.sched.rec.gate = null;
    if (g.bad != 0) s.sched.rec.cancelPendingGrids();
    return .{ .slots = g.slot, .bad = g.bad };
}

/// Suppresses automatic pass kicks until the matching `endNoKick()` call so multi-step
/// gated GPU sequences stay inside one command buffer.
pub fn beginNoKick() Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_beginNoKick", @TypeOf(beginNoKick), .{});
    const s = try st();
    if (dryOn()) return;
    if (s.sched.no_kick_depth != 0 or s.sched.rec.gate != null) return refusing("nested no-kick scope", error.TensorUnsupported);
    s.sched.no_kick_depth = 1;
    s.sched.rec.grids = .pending;
}

pub fn endNoKick() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_endNoKick", @TypeOf(endNoKick), .{});
    const s = &(state orelse return);
    if (s.sched.rec.grids == .pending) s.sched.rec.cancelPendingGrids();
    s.sched.rec.grids = .idle;
    s.sched.rec.gate = null;
    s.sched.no_kick_depth = 0;
}

/// Copies CPU-recorded indirect dispatch grid words directly into a shared-memory tensor
/// before the open pass is submitted. Caller must hold `beginNoKick()` so the pass is unsubmitted.
pub fn writeSharedWords(dst: *Tensor, word_offset: usize, src: []const u32) Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_writeSharedWords", @TypeOf(writeSharedWords), .{ dst, word_offset, src });
    if (dryOn()) return;
    const s = try st();
    if (s.sched.no_kick_depth == 0 or s.sched.rec.gate != null) return refusing("grid publication outside closed gate", error.TensorUnsupported);
    if (s.sched.rec.grids == .direct) return;
    if (s.sched.rec.grids != .pending or dst.dtype != .uint32 or !dst.rowContiguous() or
        word_offset > dst.size() or src.len > dst.size() - word_offset) return error.TensorShape;
    const bytes = dst.store.ptr + dst.offset + word_offset * @sizeOf(u32);
    @memcpy(bytes[0 .. src.len * @sizeOf(u32)], std.mem.sliceAsBytes(src));
    s.sched.rec.grids = .idle;
}

/// `dispatchGroups` whose `[3]u32` threadgroup grid is supplied by the GPU from `args` at `offset`.
pub fn dispatchGroupsIndirect(p: metal.Pass, args: *const Tensor, offset: usize, group: metal.Size) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_dispatchGroupsIndirect", @TypeOf(dispatchGroupsIndirect), .{ p, args, offset, group });
    const s = &state.?;
    const flags = s.sched.pass_flags;
    if (flags.dry_on) {
        exec_session.dry_rec.clear();
        return;
    }
    if (!args.rowContiguous() or args.nbytes() -| offset < 12) @panic("invalid indirect tensor range");
    args.store.seq = s.sched.seq;
    if (args.store.bind_seq != s.sched.seq) {
        args.store.bind_seq = s.sched.seq;
        s.sched.pass_binds.append(gpa, args.store) catch @panic("engine: out of memory tracking a pass");
    }
    _ = s.sched.next_in.add(gpa, args.store) catch @panic("engine: out of memory tracking a pass");
    beforeDispatch();
    p.dispatchGroupsIndirect(args.store.buffer, args.store.at + args.offset + offset, group);
}

/// `dispatch` with `grid` in threadgroups.
pub fn dispatchGroups(p: metal.Pass, grid: metal.Size, group: metal.Size) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_dispatchGroups", @TypeOf(dispatchGroups), .{ p, grid, group });
    const s = &state.?;
    const flags = s.sched.pass_flags;
    if (flags.dry_on) {
        exec_session.dry_rec.clear();
        return;
    }
    beforeDispatch();
    p.dispatchGroups(grid, group);
    if (flags.doubling_on and !flags.rep_on) {
        @branchHint(.unlikely);
        const hook = if (comptime build_options.test_seams) kernel_double_hook else null;
        if (profiler.kernelDoubled(hook, &s.stats)) {
            s.sched.doubledLevel();
            p.dispatchGroups(grid, group);
        }
    }
    if (flags.rep_on and s.sched.rec.gate == null) {
        @branchHint(.unlikely);
        var r: u32 = 1;
        while (r < s.sched.repeat_n) : (r += 1) {
            s.sched.doubledLevel();
            p.dispatchGroups(grid, group);
        }
    }
}

/// The pipeline `pipeline`, named `name`, was made since `t0`.
pub fn madePipeline(name: []const u8, t0: u64, pipeline: metal.Pipeline) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_madePipeline", @TypeOf(madePipeline), .{ name, t0, pipeline });
    const ns = nowNs() - t0;
    profiler.nameOf(name, pipeline);
    pipelines += 1;
    pipeline_ns += ns;
    const log = @import("../log.zig");
    if (!sealed) return log.debug("[engine] compiled {s}\n", .{name});
    pipelines_late += 1;
    if (comptime build_options.test_seams) noteLate(name);
    log.warn("[engine] compiled inside a request ({d} ms, {s}): {s}\n", .{ ns / std.time.ns_per_ms, late_where, name });
}

/// The test that calls this compiles after the seal on purpose, for `why`; the allowance ends with the test.
pub fn allowLate(why: []const u8) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_allowLate", @TypeOf(allowLate), .{why});
    late_tracker.allowLate(why);
}

pub fn warmSkipped() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_warmSkipped", @TypeOf(warmSkipped), .{});
    late_tracker.warmSkipped();
}

pub fn warmSkippedEnd() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_warmSkippedEnd", @TypeOf(warmSkippedEnd), .{});
    late_tracker.warmSkippedEnd();
}

pub fn warmSkippedLoads() usize {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_warmSkippedLoads", @TypeOf(warmSkippedLoads), .{});
    return late_tracker.warmSkippedLoads();
}

/// Resets `warm_skipped` down to `kept` if a test leaked warm-skipped loads; returns the leaked count (0 if none).
pub fn takeLeakedWarmSkipped(kept: usize) usize {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_takeLeakedWarmSkipped", @TypeOf(takeLeakedWarmSkipped), .{kept});
    return late_tracker.takeLeakedWarmSkipped(kept);
}

/// Tests only: sets `warm_skipped` to an exact value while holding `late_mu` (for restoring unit-test state).
pub fn setWarmSkippedForTest(n: usize) void {
    late_tracker.setWarmSkippedForTest(n);
}

/// A pipeline named `name` was made after the seal, in a test process.
pub fn noteLate(name: []const u8) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_noteLate", @TypeOf(noteLate), .{name});
    late_tracker.noteLate(name);
}

/// The late pipelines the test did not allow: an owned copy of their count and first name.
pub fn takeLateUnallowed() ?LateUnallowed {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_takeLateUnallowed", @TypeOf(takeLateUnallowed), .{});
    return late_tracker.takeLateUnallowed();
}

/// The first late pipelines' names in a test process, for a test that finds one to say which.
pub const late_names = struct {
    pub const Snapshot = pass_mod.LateNamesSnapshot;

    /// Copies up to `out.len` bytes of the recorded late pipeline names into `out` while holding `late_mu`.
    pub fn copy(out: []u8) []const u8 {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_late_names_copy", @TypeOf(copy), .{out});
        return late_tracker.copyNames(out);
    }

    /// An owned value copy of the recorded late pipeline names snapshotted while holding `late_mu`.
    pub fn snapshot() Snapshot {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_late_names_snapshot", @TypeOf(snapshot), .{});
        return late_tracker.snapshotNames();
    }

    pub fn clear() void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_late_names_clear", @TypeOf(clear), .{});
        late_tracker.clearNames();
    }
};

/// `pipeline`, which a manifest made ahead, is first used as `name`.
pub fn preloadedPipeline(name: []const u8, pipeline: metal.Pipeline) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_preloadedPipeline", @TypeOf(preloadedPipeline), .{ name, pipeline });
    profiler.nameOf(name, pipeline);
    pipelines_preloaded += 1;
}

/// The most dispatches one pass held and the most passes in flight at once since the last take; both start again.
pub fn takePassHighs() pass_mod.Scheduler.PassHighs {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_takePassHighs", @TypeOf(takePassHighs), .{});
    const s = &(state orelse return .{ .longest = 0, .flying = 0 });
    return pass_mod.Scheduler.takePassHighs(&s.stats);
}

/// Hands the open pass to the GPU without waiting for it.
pub fn submit() Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_submit", @TypeOf(submit), .{});
    const s = try st();
    return s.sched.submit(execEnv(s));
}

/// Hands the open pass to the GPU signaling `gpu_done_buf` at `rdma_seq` after making `src` coherent.
pub fn submitForRdma(src: *const Tensor, dst: *Tensor, rdma_seq: u64) Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_submitForRdma", @TypeOf(submitForRdma), .{ src, dst, rdma_seq });
    const s = try st();
    return s.sched.submitForRdma(src, dst, RdmaSeq.from(rdma_seq), execEnv(s), kernelProfOn(), refusal());
}

/// Returns the coherent RDMA staging pointer `submitForRdma` will copy `src` into for `rdma_seq`,
/// or `null` when staging is unavailable, `src` exceeds `stage_slot_bytes`, or `src` is unaligned.
pub fn rdmaStagePtr(src: *const Tensor, rdma_seq: u64) ?[*]const u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_rdmaStagePtr", @TypeOf(rdmaStagePtr), .{ src, rdma_seq });
    const rs = rdma_sync orelse return null;
    const sl = rs.stageSlice(src, RdmaSeq.from(rdma_seq)) orelse return null;
    return sl.ptr;
}

/// Records RDMA read/write watermarks for a collective whose source was synchronized via `hostRead`.
pub fn recordHostSyncedRdma(src: *const Tensor, dst: *Tensor, rdma_seq: u64) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_recordHostSyncedRdma", @TypeOf(recordHostSyncedRdma), .{ src, dst, rdma_seq });
    const s = &(state orelse return);
    s.sched.recordHostSyncedRdma(src, dst, RdmaSeq.from(rdma_seq));
}

/// Commits the open pass (opening one if needed) with a GPU->CPU `MTLSharedEvent` signal.
/// Strict no-op during `plan.Mode.dry` recordings (`dryOn()`).
pub fn encodeExternalSignal(ev: metal.SharedEvent, val: u64) Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_encodeExternalSignal", @TypeOf(encodeExternalSignal), .{ ev, val });
    if (dryOn()) return;
    const s = try st();
    return s.sched.encodeExternalSignal(ev, val, execEnv(s), kernelProfOn());
}

/// Dual-path GPU wait for `ev >= val` preserving Encoder 1 GPU overlap with CPU offload I/O
/// (Metal 4 Split-CB vs Metal 3 Two-Encoder Same-CB). Strict no-op during `dryOn()`.
pub fn flushEncoderAndWaitEvent(ev: metal.SharedEvent, val: u64) Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_flushEncoderAndWaitEvent", @TypeOf(flushEncoderAndWaitEvent), .{ ev, val });
    if (dryOn()) return;
    const s = try st();
    return s.sched.flushEncoderAndWaitEvent(ev, val, execEnv(s), kernelProfOn());
}

/// Convenience alias for `flushEncoderAndWaitEvent` (strict no-op during `dryOn()`).
pub fn waitExternalEvent(ev: metal.SharedEvent, val: u64) Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_waitExternalEvent", @TypeOf(waitExternalEvent), .{ ev, val });
    return flushEncoderAndWaitEvent(ev, val);
}

/// Dispatches encoded into the open pass and not yet handed to the GPU.
pub fn openDispatches() u32 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_openDispatches", @TypeOf(openDispatches), .{});
    const s = &(state orelse return 0);
    return s.sched.openDispatches();
}

/// Submits the open pass and waits until the GPU has run everything submitted.
pub fn sync() Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_sync", @TypeOf(sync), .{});
    const s = try st();
    return s.sched.syncState(execEnv(s));
}

/// The forward evaluated an array: a recording marks the wait, and an arena execution waits for every pass submitted
/// and gives back its host ring's bytes past the highest host ask still alive (`plan_region`).
pub fn evalPoint() Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_evalPoint", @TypeOf(evalPoint), .{});
    if (recordingOn()) if (plan.current().recorder) |rec| {
        rec.wait() catch return error.OutOfMemory;
    };
    if (!plan.arenaActive()) return;
    const s = try st();
    try s.sched.syncState(execEnv(s));
    arena_mgr.resetHostRingAfterEval();
}

/// Ends the open pass and waits for everything submitted; nothing when the engine never ran.
pub fn close() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_close", @TypeOf(close), .{});
    const s = &(state orelse return);
    s.sched.syncState(execEnv(s)) catch {};
    s.sched.readGpuSpans(&s.stats, &profiler, 0);
    metal.commitResident();
}

/// No pass is open and none is running.
pub fn idle() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_idle", @TypeOf(idle), .{});
    const s = &(state orelse return true);
    return s.sched.idle();
}

/// Whether every pass that binds `t`'s bytes has run.
pub fn settled(t: *const Tensor) bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_settled", @TypeOf(settled), .{t});
    return state.?.sched.settled(t);
}

/// `fresh` for a tensor the host fills: its buffer is one no submitted pass still binds.
pub fn freshForHost(dtype: Dtype, shape: []const c_int) Error!*Tensor {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_freshForHost", @TypeOf(freshForHost), .{ dtype, shape });
    return freshFor(dtype, shape, true);
}

/// `t`'s bytes for the host to read once the pass that last wrote them has run. Row-contiguous tensors only.
pub fn hostRead(t: *const Tensor) Error![]u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_hostRead", @TypeOf(hostRead), .{t});
    const s = try st();
    return s.sched.hostRead(t, dryOn(), refusal(), execEnv(s));
}

/// Waits only until the submitted pass that last wrote `t` finishes on the GPU, leaving later submitted passes
/// in flight and skipping `evalPoint`.
pub fn waitWritten(t: *const Tensor) Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_waitWritten", @TypeOf(waitWritten), .{t});
    const s = try st();
    return s.sched.waitWritten(t, execEnv(s));
}

/// `t`'s bytes on the host once every pass that binds them has run, for the host to write. Row-contiguous tensors only.
pub fn hostBytes(t: *const Tensor) Error![]u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("core_hostBytes", @TypeOf(hostBytes), .{t});
    const s = try st();
    return s.sched.hostBytes(t, dryOn(), refusal(), execEnv(s));
}

/// Cross-unit test-seam pointers into `cooler_test.o`'s private engine state (`build_options.test_seams` only).
/// Zero symbols or storage exist in production (`test_seams == false`).
pub const TestPtrs = struct {
    sealed: *bool,
    pipelines: *u64,
    pipelines_late: *u64,
    pool_refusals: *u64,
    refused_wide: *?WideRefusal,
    dry_makes: *bool,
    kernel_prof_hook: *?bool,
    poison_byte: *?u8,
    arena_check_byte: *?u8,
    arena_check_hits: *u64,
    arena_mgr: *arena_mod.Manager,
    into_taken: *?*const Store,
};

/// Returns direct pointers to the live Cooler unit's test-seam globals (whether local or in `cooler_test.o`).
pub fn testPtrs() TestPtrs {
    comptime std.debug.assert(build_options.test_seams);
    if (comptime split.call_cooler_extern) {
        const uc = @import("../unit_call.zig");
        const Fn = @TypeOf(testPtrs);
        return uc.callTyped("sushi_cooler_test_core_ptrs_" ++ uc.abiSigHex(Fn), Fn, .{});
    }
    return .{
        .sealed = &sealed,
        .pipelines = &pipelines,
        .pipelines_late = &pipelines_late,
        .pool_refusals = &pool_refusals,
        .refused_wide = &refused_wide,
        .dry_makes = &dry_makes,
        .kernel_prof_hook = &kernel_prof_hook,
        .poison_byte = &poison.byte,
        .arena_check_byte = &arena_check.byte,
        .arena_check_hits = &arena_check.hits,
        .arena_mgr = &arena_mgr,
        .into_taken = &exec_session.test_into_taken_seam,
    };
}

/// Test-only hooks for `src/tensor/core_test.zig`; empty in non-test builds so private engine state stays hidden.
pub const test_hooks = if (build_options.test_seams) struct {
    pub fn externalEventAbort() ?ExternalEventAbort {
        return ext_event_abort;
    }

    pub fn getState() Error!*State {
        return st();
    }

    pub fn makeExecEnv(s: *State) pass_mod.ExecEnv {
        return execEnv(s);
    }

    pub fn runBeforeDispatch() void {
        beforeDispatch();
    }

    pub fn statePtr() *?State {
        return &state;
    }

    pub fn arenaMgrPtr() *arena_mod.Manager {
        return testPtrs().arena_mgr;
    }

    pub fn peaksPtr() *pool_mod.PeakTracker {
        return &peaks;
    }

    pub fn rdmaSyncPtr() *?RdmaSync {
        return &rdma_sync;
    }

    pub fn faultHit() bool {
        return fault.hit();
    }

    pub fn faultInnerPtr() *pool_mod.FaultInjector {
        return &fault.inner;
    }

    pub fn arenaCheckInnerPtr() *arena_mod.GuardCheck {
        return &arena_check.inner;
    }

    pub fn intoTakenPtr() *?*const Store {
        return testPtrs().into_taken;
    }

    pub fn execSessionPtr() *ExecSession {
        return &exec_session;
    }
} else struct {};

/// Host-tier (zero-GPU) test seam verifying `SUSHI_MEM_GUARD=1` catches synthetic:
///   1. Cooler `BoxPool` `live_arrays` + generation bump on reuse
///   2. `Tensor` double-free (`release`) and UAF (`ready`)
///   3. `Store` double-free (`dropStore`)
///   4. `MappedSlab` GPU async UAF, double-free, and stale-generation UAF
///   5. `Pool.checkPoolReuseGuard` GPU async UAF (host reuse & same-pass reuse)
/// Returns 0 on pass, or a non-zero failure step code.
pub fn runMemGuardSelfTest() u32 {
    if (comptime !build_options.test_seams) return 0;
    if (comptime split.call_cooler_extern) {
        const uc = @import("../unit_call.zig");
        const Fn = @TypeOf(runMemGuardSelfTest);
        return uc.callTyped("sushi_cooler_test_core_mem_guard_selftest_" ++ uc.abiSigHex(Fn), Fn, .{});
    }
    const prev_guard = timeline.memGuardEnabled();
    timeline.setMemGuardForTest(true);
    timeline.resetGuardFaultCountForTest();
    defer {
        timeline.setMemGuardForTest(prev_guard);
        timeline.resetGuardFaultCountForTest();
    }

    // 1. BoxPool live_arrays + generation tags on reuse.
    var bp: storage.BoxPool = .{};
    defer {
        for (bp.boxes.items) |b| gpa.destroy(b);
        bp.boxes.deinit(gpa);
    }
    const t1 = bp.box() catch return 1;
    const g1 = t1.gen;
    if (g1 == 0 or bp.liveArrays() != 1) return 2;
    bp.unbox(t1);
    if (bp.liveArrays() != 0 or t1.live) return 3;
    const t2 = bp.box() catch return 4;
    if (t2 != t1 or t2.gen == g1 or bp.liveArrays() != 1) return 5;
    bp.unbox(t2);
    if (bp.liveArrays() != 0) return 6;

    // 2. Tensor double-free (`release`) & UAF (`ready`) on a released box (zero GPU).
    var fake_store: Store = .{
        .buffer = .{ .raw = null },
        .at = 0,
        .ptr = storage.dry_ptr,
        .len = 64,
        .refs = 0,
        .guard_freed = true,
        .gen = 7,
        .origin = .held,
    };
    var dead_tensor: Tensor = .{
        .store = &fake_store,
        .offset = 0,
        .dtype = .float32,
        .ndim = 1,
        .shape = .{ 16, 0, 0, 0, 0, 0, 0, 0 },
        .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
        .live = false,
        .gen = 42,
    };
    const dbl_before = double_releases;
    release(&dead_tensor);
    _ = mlx.takeError(&.{});
    if (double_releases != dbl_before + 1) return 7;
    if (timeline.guardFaultCount() != 1) return 8;
    const uaf_res = ready(handle(&dead_tensor));
    if (uaf_res != error.TensorUnsupported) return 9;
    _ = takeRefusal();
    if (timeline.guardFaultCount() != 2) return 10;

    // 3. Store double-free (`dropStore` when refs == 0 / guard_freed == true).
    dropStore(&fake_store);
    if (fake_store.refs != 0 or timeline.guardFaultCount() != 3) return 11;

    // 4. MappedSlab GPU async UAF + double-free + stale-generation UAF.
    var dummy_buf: [64]u8 = @splat(0);
    const noop = struct {
        fn f(_: ?*anyopaque) callconv(.c) void {}
    }.f;
    var fake_slab: MappedSlab = .{
        .buffer = .{ .raw = null },
        .ptr = &dummy_buf,
        .len = dummy_buf.len,
        .payload = null,
        .release_fn = noop,
        .refs = .init(2),
        .last_seq = PassSeq.from(12),
    };
    storage.registerGuardSlab(&fake_slab, @returnAddress());
    if (!storage.checkGuardSlabLive(&fake_slab, @returnAddress())) return 12;
    // First release on multi-ref slab (2 -> 1) must keep slab live in guard_live_slabs with 0 faults.
    if (storage.guardDetachMappedSlab(&fake_slab, PassSeq.from(10), @returnAddress()) != .keep) return 25;
    if (fake_slab.refs.load(.acquire) != 1 or timeline.guardFaultCount() != 3) return 26;
    if (!storage.checkGuardSlabLive(&fake_slab, @returnAddress())) return 27;
    // Stale-generation release at the same address must be caught as double_free without decrementing refs.
    const saved_gen = fake_slab.gen;
    fake_slab.gen +%= 1;
    if (storage.guardDetachMappedSlab(&fake_slab, PassSeq.from(12), @returnAddress()) != .abort) return 28;
    if (fake_slab.refs.load(.acquire) != 1 or timeline.guardFaultCount() != 4) return 29;
    fake_slab.gen = saved_gen;
    // Final premature release (1 -> 0) while GPU done=10 < last_seq=12 -> records gpu_async_uaf & removes from live set.
    if (storage.guardDetachMappedSlab(&fake_slab, PassSeq.from(10), @returnAddress()) != .freed) return 13;
    if (timeline.guardFaultCount() != 5) return 14;
    // Second release on already-freed slab -> caught as double_free and returns false!
    if (storage.checkGuardSlabRelease(&fake_slab, PassSeq.from(12), @returnAddress())) return 15;
    if (timeline.guardFaultCount() != 6) return 16;
    // Subsequent alias check against stale slab -> caught as use_after_free!
    if (storage.checkGuardSlabLive(&fake_slab, @returnAddress())) return 17;
    if (timeline.guardFaultCount() != 7) return 18;

    // 5. Pool reuse GPU async UAF check (host reuse with seq > done & same-pass reuse).
    var sched: pass_mod.Scheduler = .{ .seq = PassSeq.from(9), .done = PassSeq.from(7) };
    var pool_store: Store = .{
        .buffer = .{ .raw = null },
        .at = 0,
        .ptr = &dummy_buf,
        .len = dummy_buf.len,
        .seq = PassSeq.from(8),
        .gen = 3,
        .origin = .{ .pool = 0 },
    };
    // Legal completed reuse (done=8 >= seq=8) -> passes with 0 new faults.
    sched.done = PassSeq.from(8);
    if (!pool_mod.Pool.checkPoolReuseGuard(&pool_store, true, &sched, @returnAddress())) return 19;
    if (timeline.guardFaultCount() != 7) return 20;
    // Illegal host reuse (done=7 < seq=8) -> caught as gpu_async_uaf!
    sched.done = PassSeq.from(7);
    if (pool_mod.Pool.checkPoolReuseGuard(&pool_store, true, &sched, @returnAddress())) return 21;
    if (timeline.guardFaultCount() != 8) return 22;
    // Illegal same-pass GPU reuse (store.seq == sched.seq with pass open) -> caught as gpu_async_uaf!
    pool_store.seq = PassSeq.from(9);
    sched.pass = .{ .cmd = null, .encoder = null, .rec = null };
    if (pool_mod.Pool.checkPoolReuseGuard(&pool_store, false, &sched, @returnAddress())) return 23;
    if (timeline.guardFaultCount() != 9) return 24;

    return 0;
}

/// Host-tier (zero-GPU) test seam verifying `SUSHI_MEM_GUARD=2` deep corruption guards:
///   1. Guard level gating (`0` off, `1` fast-only, `2` deep)
///   2. Pool trailing 64-byte redzone canary (`redzone_corrupt` with exact offset/expected/actual)
///   3. Pool head/tail 4 KiB GPU WAF poison (`waf_gpu` with `0x7FC0DEAD` & exact offset/expected/actual)
///   4. Metal 4 `mem.bind` JSONL telemetry (`cb_seq`, `level`, `dispatch`, `slot`, `kernel`, `gpu_addr`, `bytes`, `rw`, `inplace`)
///   5. Residency-set unmap race (`residency_add`/`residency_remove`/`commit_resident` + `residency_unmap_race`)
/// Returns 0 on pass, or a non-zero failure step code.
pub fn runMemGuardDeepSelfTest() u32 {
    if (comptime !build_options.test_seams) return 0;
    if (comptime split.call_cooler_extern) {
        const uc = @import("../unit_call.zig");
        const Fn = @TypeOf(runMemGuardDeepSelfTest);
        return uc.callTyped("sushi_cooler_test_core_mem_guard_deep_selftest_" ++ uc.abiSigHex(Fn), Fn, .{});
    }
    const prev_level = timeline.memGuardLevel();
    timeline.resetGuardFaultCountForTest();
    metal.resetGuardResidencyForTest();
    defer {
        timeline.setMemGuardLevelForTest(prev_level);
        timeline.resetGuardFaultCountForTest();
        metal.resetGuardResidencyForTest();
    }

    // 1. Level gating: 0 = off, 1 = fast only, 2 = deep.
    timeline.setMemGuardLevelForTest(0);
    if (timeline.memGuardEnabled() or timeline.memGuardDeepEnabled()) return 1;
    timeline.setMemGuardLevelForTest(1);
    if (!timeline.memGuardEnabled() or timeline.memGuardDeepEnabled()) return 2;
    timeline.setMemGuardLevelForTest(2);
    if (!timeline.memGuardEnabled() or !timeline.memGuardDeepEnabled()) return 3;

    // 2. Pool redzone canary: clean check passes, single-byte corruption fires `redzone_corrupt`.
    const class_bytes: usize = 16384;
    const raw_mem = gpa.alloc(u8, class_bytes) catch return 4;
    defer gpa.free(raw_mem);
    @memset(raw_mem, 0);
    var pstore: Store = .{
        .buffer = .{ .raw = null },
        .at = 0,
        .ptr = raw_mem.ptr,
        .len = 256,
        .seq = PassSeq.from(14),
        .gen = 5,
        .origin = .{ .pool = 0 },
    };
    pool_mod.Pool.stampRedzone(&pstore, class_bytes);
    if (!pstore.guard_redzone) return 5;
    // GPU still in-flight (done=13 < seq=14): must defer check without faulting or clearing flag.
    if (!pool_mod.Pool.verifyRedzone(&pstore, class_bytes, PassSeq.from(13), @returnAddress())) return 6;
    if (!pstore.guard_redzone or timeline.guardFaultCount() != 0) return 7;
    // GPU complete (done=14 >= seq=14): intact redzone passes with 0 faults.
    if (!pool_mod.Pool.verifyRedzone(&pstore, class_bytes, PassSeq.from(14), @returnAddress())) return 8;
    if (pstore.guard_redzone or timeline.guardFaultCount() != 0) return 9;
    // Re-stamp and corrupt byte at offset 256 + 13 = 269 -> catches `redzone_corrupt`.
    pool_mod.Pool.stampRedzone(&pstore, class_bytes);
    raw_mem[256 + 13] ^= 0x5A;
    if (pool_mod.Pool.verifyRedzone(&pstore, class_bytes, PassSeq.from(14), @returnAddress())) return 10;
    if (timeline.guardFaultCount() != 1) return 11;

    // 3. GPU WAF poison: head + tail 4 KiB windows scribbled with 0x7FC0DEAD; tail write fires `waf_gpu`.
    pool_mod.Pool.poisonWaf(&pstore, class_bytes, PassSeq.from(14));
    if (!pstore.guard_poisoned) return 12;
    if (!pool_mod.Pool.verifyWafPoison(&pstore, class_bytes, PassSeq.from(14), @returnAddress())) return 13;
    if (pstore.guard_poisoned or timeline.guardFaultCount() != 1) return 14;
    pool_mod.Pool.poisonWaf(&pstore, class_bytes, PassSeq.from(14));
    std.mem.writeInt(u32, raw_mem[class_bytes - 16 ..][0..4], 0x12345678, .little);
    if (pool_mod.Pool.verifyWafPoison(&pstore, class_bytes, PassSeq.from(14), @returnAddress())) return 15;
    if (timeline.guardFaultCount() != 2) return 16;

    // 3b. Small buffers (< 8 KiB) poison/verify cleanly across overlapping head/tail clamps without OOB.
    {
        var small6k: [6144]u8 = @splat(0);
        var sstore: Store = .{ .buffer = .{ .raw = null }, .at = 0, .ptr = &small6k, .len = 512, .seq = PassSeq.from(14), .gen = 6, .origin = .{ .pool = 0 } };
        pool_mod.Pool.poisonWaf(&sstore, small6k.len, PassSeq.from(14));
        if (!sstore.guard_poisoned) return 28;
        if (std.mem.readInt(u32, small6k[0..4], .little) != pool_mod.Pool.guard_waf_poison_word) return 29;
        if (std.mem.readInt(u32, small6k[4096..4100], .little) != pool_mod.Pool.guard_waf_poison_word) return 30;
        if (std.mem.readInt(u32, small6k[6140..6144], .little) != pool_mod.Pool.guard_waf_poison_word) return 31;
        if (!pool_mod.Pool.verifyWafPoison(&sstore, small6k.len, PassSeq.from(14), @returnAddress())) return 32;

        var tiny: [100]u8 = @splat(0);
        var tstore: Store = .{ .buffer = .{ .raw = null }, .at = 0, .ptr = &tiny, .len = 32, .seq = PassSeq.from(14), .gen = 7, .origin = .{ .pool = 0 } };
        pool_mod.Pool.poisonWaf(&tstore, tiny.len, PassSeq.from(14));
        if (!pool_mod.Pool.verifyWafPoison(&tstore, tiny.len, PassSeq.from(14), @returnAddress())) return 33;
    }

    // 4. Metal 4 buffer bind telemetry (`mem.bind`).
    timeline.recordMemBind(.{
        .cb_seq = 77,
        .level = 2,
        .dispatch = 3,
        .slot = 1,
        .kernel = "sushi_test_gemm_nax",
        .gpu_addr = 0x1000_8000,
        .bytes = 4096,
        .rw = "w",
        .inplace = false,
    });

    // 5. Residency-set unmap race: resident -> fault, removed_uncommitted -> fault, committed -> pass.
    var dummy_mtl: u64 = 0;
    const fake_buf: metal.id = @ptrCast(&dummy_mtl);
    metal.noteGuardResidencyAdd(fake_buf, class_bytes, @returnAddress());
    if (!metal.isBufferResidentOrUncommitted(fake_buf)) return 17;
    if (storage.MappedStorage.checkResidencyBeforeUnmap(fake_buf, 0x9001, 2, @intFromPtr(raw_mem.ptr), class_bytes, "mapped_slab", @returnAddress())) return 18;
    if (timeline.guardFaultCount() != 3) return 19;

    metal.noteGuardResidencyRemove(fake_buf, class_bytes, @returnAddress());
    if (!metal.isBufferResidentOrUncommitted(fake_buf)) return 20;
    if (storage.MappedStorage.checkResidencyBeforeUnmap(fake_buf, 0x9001, 2, @intFromPtr(raw_mem.ptr), class_bytes, "mapped_slab", @returnAddress())) return 21;
    if (timeline.guardFaultCount() != 4) return 22;

    metal.noteGuardCommitResident(1, @returnAddress());
    if (metal.isBufferResidentOrUncommitted(fake_buf)) return 23;
    if (!storage.MappedStorage.checkResidencyBeforeUnmap(fake_buf, 0x9001, 2, @intFromPtr(raw_mem.ptr), class_bytes, "mapped_slab", @returnAddress())) return 24;
    if (timeline.guardFaultCount() != 4) return 25;

    // Under level 0 and level 1, residency query must stay disabled (0-cost no-op).
    metal.noteGuardResidencyAdd(fake_buf, class_bytes, @returnAddress());
    timeline.setMemGuardLevelForTest(1);
    if (metal.isBufferResidentOrUncommitted(fake_buf)) return 26;
    timeline.setMemGuardLevelForTest(0);
    if (metal.isBufferResidentOrUncommitted(fake_buf)) return 27;

    // 6. Regression: `moveToMappedSlice` under `SUSHI_TIMELINE_MEM=1` + `SUSHI_MEM_GUARD=2`
    // must preserve `old.gen` so clean moves emit 0 `redzone_corrupt` faults while real OOB writes still fire!
    timeline.setMemGuardLevelForTest(2);
    const prev_mem_trace = timeline.memTraceEnabled();
    timeline.setMemTraceForTest(true);
    defer timeline.setMemTraceForTest(prev_mem_trace);
    {
        const noop = struct {
            fn f(_: ?*anyopaque) callconv(.c) void {}
        }.f;
        var slab_mem: [4096]u8 = @splat(0);
        var fake_slab: MappedSlab = .{
            .buffer = .{ .raw = null },
            .ptr = &slab_mem,
            .len = slab_mem.len,
            .payload = null,
            .release_fn = noop,
            .refs = .init(1),
        };
        // `moveToMappedSlice` checks slab liveness under the guard, so the slab must be registered.
        storage.registerGuardSlab(&fake_slab, @returnAddress());
        defer _ = storage.guardDetachMappedSlab(&fake_slab, null, @returnAddress());
        var why: ?[]const u8 = null;
        const move_refusal: storage.Refusal = .{ .why = &why };
        const MoveTestHooks = struct {
            checked: *bool,
            ok: *bool,
            pub fn done(_: @This()) PassSeq {
                return PassSeq.from(20);
            }
            pub fn sync(_: @This()) Error!void {}
            pub fn untrackPeak(_: @This(), _: *Store) void {}
            pub fn dropStore(self: @This(), old: *Store) void {
                self.checked.* = true;
                self.ok.* = pool_mod.Pool.verifyRedzone(old, class_bytes, PassSeq.from(20), @returnAddress());
                gpa.destroy(old);
            }
        };

        // 6a. Clean move: redzone stays intact across `old.* = store.*` -> 0 new faults.
        @memset(raw_mem, 0);
        var move_store: Store = .{
            .buffer = .{ .raw = null },
            .at = 0,
            .ptr = raw_mem.ptr,
            .len = 256,
            .seq = PassSeq.from(18),
            .gen = 11,
            .origin = .{ .pool = 0 },
        };
        pool_mod.Pool.stampRedzone(&move_store, class_bytes);
        var move_tensor: Tensor = .{
            .store = &move_store,
            .offset = 0,
            .dtype = .float32,
            .ndim = 1,
            .shape = .{ 64, 0, 0, 0, 0, 0, 0, 0 },
            .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
            .live = true,
            .gen = 1,
        };
        var checked = false;
        var ok = false;
        const faults_before = timeline.guardFaultCount();
        storage.MappedStorage.moveToMappedSlice(&move_tensor, move_refusal, &fake_slab, 0, true, MoveTestHooks{ .checked = &checked, .ok = &ok }) catch return 34;
        if (!checked or !ok or timeline.guardFaultCount() != faults_before) return 35;

        // 6b. Real OOB byte written into trailing redzone before move -> MUST still fire `redzone_corrupt`!
        @memset(raw_mem, 0);
        var oob_store: Store = .{
            .buffer = .{ .raw = null },
            .at = 0,
            .ptr = raw_mem.ptr,
            .len = 256,
            .seq = PassSeq.from(18),
            .gen = 12,
            .origin = .{ .pool = 0 },
        };
        pool_mod.Pool.stampRedzone(&oob_store, class_bytes);
        raw_mem[256 + 7] ^= 0x3C;
        var oob_tensor: Tensor = .{
            .store = &oob_store,
            .offset = 0,
            .dtype = .float32,
            .ndim = 1,
            .shape = .{ 64, 0, 0, 0, 0, 0, 0, 0 },
            .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
            .live = true,
            .gen = 2,
        };
        checked = false;
        ok = true;
        storage.MappedStorage.moveToMappedSlice(&oob_tensor, move_refusal, &fake_slab, 256, true, MoveTestHooks{ .checked = &checked, .ok = &ok }) catch return 36;
        if (!checked or ok or timeline.guardFaultCount() != faults_before + 1) return 37;
    }

    // 7. Regression: `Recorder` stale-slot suppression & `M4Slot.recordSerialBinds` per-dispatch levels.
    if (metal.runBindTelemetrySelfTest() != 0) return 38;

    return 0;
}
