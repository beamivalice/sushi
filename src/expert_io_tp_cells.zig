//! Process-wide shared cells owned by the `expert_io_tp` compile unit (`expert_io_tp.o`).
//! Pure `std` + `shared_cell.zig` leaf — zero MLX, Metal, tensor, or ibverbs dependencies.
const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const tp_contract = @import("tp/contract.zig");

/// Cooperative fill-wait yield hook armed by the scheduler around a streamed model's prefill or decode forward.
pub const FillWaitHook = struct {
    ctx: *anyopaque,
    host_model: usize,
    has_ready: *const fn (*anyopaque, usize) callconv(.c) bool,
    /// Runs one hosted narrow decode tick of another model; writes its wall-clock duration in nanoseconds to `out_ns`
    /// and returns true, or returns false if no eligible hosted slot ran.
    yield_tick: *const fn (*anyopaque, usize, *u64) callconv(.c) bool,
    /// Reports wall-clock nanoseconds by which hosted ticks extended a fill wait past the background SSD read.
    note_overshoot: ?*const fn (*anyopaque, u64) callconv(.c) void = null,
};

pub const FillWaitGuard = struct {
    prev: ?FillWaitHook,

    pub fn end(self: FillWaitGuard) void {
        expert_stream_fill_wait_hook_tls.get().* = self.prev;
    }
};

pub const expert_stream_fill_wait_hook_tls = shared_cell.SharedThreadLocalOwned(
    .expert_io_tp,
    ?FillWaitHook,
    "expert_stream_fill_wait_hook",
    null,
);

pub const ExpertStreamSlabsSharedState = struct {
    slab_release_timeouts: std.atomic.Value(u64) = .init(0),
};
pub const expert_stream_slabs_state_cell = shared_cell.SharedOwned(
    .expert_io_tp,
    ExpertStreamSlabsSharedState,
    "expert_stream_slabs_state",
    .{},
);

pub const ExpertStreamSharedState = struct {
    _reserved: u8 = 0,
};
pub const expert_stream_state_cell = shared_cell.SharedOwned(
    .expert_io_tp,
    ExpertStreamSharedState,
    "expert_stream_state",
    .{},
);

pub const ExpertIoSharedState = struct {
    slab_bytes: std.atomic.Value(u64) = .init(0),
    failed_pin_mu: std.c.pthread_mutex_t = .{},
    failed_pin_count: std.atomic.Value(usize) = .init(0),
    failed_pin_gen: std.atomic.Value(u64) = .init(0),
    /// Stores `*expert_io.PageSlab` erased to `*anyopaque` so this cell module stays pure `std`.
    failed_pin_slabs: std.ArrayList(*anyopaque) = .empty,
    aliased_imports: std.atomic.Value(u64) = .init(0),
    fallback_imports: std.atomic.Value(u64) = .init(0),
};
pub const expert_io_state_cell = shared_cell.SharedOwned(
    .expert_io_tp,
    ExpertIoSharedState,
    "expert_io_state",
    .{},
);

pub const ExpertPlanSharedState = struct {
    pick_tolerance: f32 = 0,
};
pub const expert_plan_state_cell = shared_cell.SharedOwned(
    .expert_io_tp,
    ExpertPlanSharedState,
    "expert_plan_state",
    .{},
);

pub const OnLostFn = *const fn () callconv(.c) void;
pub const QueueErrorInt = @TypeOf(@intFromError(error.TpLost));

/// Lock-free first-error name latch shared across `.o` compile units via `Shared(TpHotState)`.
/// Copies the formatted error name (never a raw `u16` `anyerror` ID) before publishing `state = 2`
/// with `.release`, so concurrent readers in any compile unit safely observe the complete slice.
pub const ErrorNameLatch = struct {
    /// 0 = empty, 1 = writing, 2 = published.
    state: std.atomic.Value(u8) = .init(0),
    len: usize = 0,
    buf: [128]u8 = @splat(0),

    pub fn latch(self: *ErrorNameLatch, name: []const u8) void {
        if (name.len == 0) return;
        if (self.state.cmpxchgStrong(0, 1, .acq_rel, .acquire) != null) return;
        const n = @min(name.len, self.buf.len);
        @memcpy(self.buf[0..n], name[0..n]);
        self.len = n;
        self.state.store(2, .release);
    }

    pub fn get(self: *const ErrorNameLatch) ?[]const u8 {
        while (true) {
            const s = self.state.load(.acquire);
            if (s == 2) return self.buf[0..self.len];
            if (s == 0) return null;
            std.atomic.spinLoopHint();
        }
    }

    pub fn reset(self: *ErrorNameLatch) void {
        while (true) {
            const s = self.state.load(.acquire);
            if (s == 0) return;
            if (s == 2) {
                if (self.state.cmpxchgWeak(2, 0, .acq_rel, .acquire) == null) return;
                continue;
            }
            std.atomic.spinLoopHint();
        }
    }
};

/// Hot pure-`std` TP state shared across compile units for 0-ns inline predicates
/// (`on`, `isLead`, `isFollower`, `isLost`, `isHealthLost`, `isReconnecting`, `configured`,
/// `effSize`, `leaving`, `isShuttingDown`, `phase`, `sessionEpoch`).
/// Heavy JACCL/RDMA/Metal state lives unit-private inside `src/tp.zig`.
pub const TpHotState = struct {
    rank: u32 = 0,
    size: u32 = 1,
    planned_size: u32 = 1,
    suppress_lead: bool = false,
    sums: std.atomic.Value(u64) = .init(0),
    sum_bytes: std.atomic.Value(u64) = .init(0),
    phase: std.atomic.Value(tp_contract.TpLifecyclePhase) = .init(.standalone),
    session_epoch: std.atomic.Value(u64) = .init(0),
    lost_err_code: std.atomic.Value(QueueErrorInt) = .init(0),
    lost_err_name: ErrorNameLatch = .{},
    lost_logged: std.atomic.Value(bool) = .init(false),
    lost_log_count: std.atomic.Value(u32) = .init(0),
    on_lost_hook: std.atomic.Value(?OnLostFn) = .init(null),
    on_lost_fatal_hook: std.atomic.Value(?OnLostFn) = .init(null),
    tp_sum_off: bool = false,
    shutting_down: std.atomic.Value(bool) = .init(false),
    grp_live: std.atomic.Value(bool) = .init(false),
    rdma_err_seq: std.atomic.Value(u64) = .init(0),
    lead_tid: ?std.Thread.Id = null,
    cfg_alloc: ?std.mem.Allocator = null,
    cfg_rank: ?u32 = null,
    cfg_size: ?u32 = null,
    cfg_coord: ?[]u8 = null,
    cfg_ibv: ?[]u8 = null,
    cfg_digest: [16]u8 = @splat(0),
    loopback_all_gather_for_test: bool = false,
};

pub const tp_state_cell = shared_cell.SharedOwned(
    .expert_io_tp,
    TpHotState,
    "tp_state",
    .{},
);

pub const tp_local_forward_tls = shared_cell.SharedThreadLocalOwned(
    .expert_io_tp,
    bool,
    "tp_local_forward",
    false,
);

pub const TpJacclSharedState = struct {
    release_failures: std.atomic.Value(u32) = .init(0),
    pinned_bytes: std.atomic.Value(usize) = .init(0),
};
pub const tp_jaccl_state_cell = shared_cell.SharedOwned(
    .expert_io_tp,
    TpJacclSharedState,
    "tp_jaccl_state",
    .{},
);

pub const cells = .{
    expert_stream_fill_wait_hook_tls,
    expert_stream_slabs_state_cell,
    expert_stream_state_cell,
    expert_io_state_cell,
    expert_plan_state_cell,
    tp_state_cell,
    tp_local_forward_tls,
    tp_jaccl_state_cell,
};
