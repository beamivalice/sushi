const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const cfg = @import("adaptive_config.zig");
const mode = @import("internal_mode.zig");
const transfer = @import("cache_transfer.zig");
const billing_call = @import("billing/engine_call.zig");
const scheduler_call = @import("scheduler_call.zig");
const clock = @import("io_util.zig").nowMsMonotonic;
const rdma = @import("cache_rdma.zig");
const tp = @import("tp_types.zig");
const arch = @import("arch/handle.zig");
const arch_sched = @import("arch/sched.zig");
const Loaded = @import("model_registry.zig").LoadedModel;
const Scheduler = @import("scheduler/state.zig").Scheduler;
const handle = @import("arch/handle.zig");
const expectError = @import("test_expect.zig").expectError;
const split = @import("unit_split.zig");
const err_name = @import("err_name.zig");

pub const current_cell = shared_cell.SharedOwned(.scheduler, ?*Runtime, "adaptive_serving_current", null);
pub inline fn currentPtr() *?*Runtime {
    return current_cell.get();
}

pub const RuntimeOpaque = @import("adaptive_serving_types.zig").RuntimeOpaque;

pub const Runtime = struct {
    scheduler: *Scheduler,
    config: cfg.Config,
    controller: mode.InternalModeController,
    manager: rdma.Manager,
    parked_exports: transfer.ParkedExportStore = undefined,
    distributed: std.atomic.Value(bool) = .init(false),
    budget_lock: std.Io.Mutex = .init,
    group_model: ?*Loaded = null,
    serving_group: std.atomic.Value(?*Loaded) = .init(null),

    pub inline fn toOpaque(self: *Runtime) *RuntimeOpaque {
        return @ptrCast(self);
    }

    pub inline fn fromOpaque(raw: *RuntimeOpaque) *Runtime {
        return @ptrCast(@alignCast(raw));
    }

    pub fn init(self: *Runtime, sch: *Scheduler, config: cfg.Config) void {
        self.config = config;
        self.initServices(sch);
    }

    /// Initializes the runtime around an already-populated `self.config` in place, so pointers to
    /// `self.config.profiles` published ahead of `Scheduler.init` remain stable.
    pub fn initServices(self: *Runtime, sch: *Scheduler) void {
        if (comptime split.call_scheduler_extern) return scheduler_call.adaptiveInitServices(self.toOpaque(), sch);
        return initServicesImpl(self, sch);
    }

    pub fn initServicesImpl(self: *Runtime, sch: *Scheduler) void {
        self.scheduler = sch;
        self.manager = .init(sch.allocator, rdma.nativeTransport());
        self.parked_exports = .{ .allocator = sch.allocator };
        self.controller = .init(sch.io, .{
            .ctx = self,
            .onForm = onFormCb,
            .onJoin = onJoinCb,
            .onTp1 = onTp1Cb,
            .onAbort = onAbortCb,
            .inFlight = detachedWork,
            .roomMib = roomMib,
            .buildId = buildIdCb,
        });
        self.distributed = .init(false);
        self.budget_lock = .init;
        self.group_model = null;
        self.serving_group = .init(null);
        self.manager.distributed_active = distributedActive;
        self.controller.key = self.config.internal;
        self.controller.cache_rdma = self.config.transfer_key != null and self.manager.isAvailable();
    }

    pub fn servesModel(self: *Runtime, id: []const u8) bool {
        const bound = self.serving_group.load(.acquire) orelse return true;
        return (self.scheduler.registry.resolveEntry(id) catch null) == bound;
    }

    pub fn holdDefault(self: *Runtime) !*Loaded {
        const reg = self.scheduler.registry;
        reg.mutex.lockUncancelable(self.scheduler.io);
        defer reg.mutex.unlock(self.scheduler.io);
        const lm = reg.peekLocked(reg.default_id) orelse return error.IdentityPending;
        if (lm.state != .ready or lm.handle == null) return error.IdentityPending;
        _ = lm.refcount.fetchAdd(1, .acq_rel);
        return lm;
    }

    pub fn parkExportsForUnload(self: *Runtime, entry: *Loaded) void {
        if (self.config.transfer_key == null or entry.handle == null or entry.config == null) return;
        const io = self.scheduler.io;
        const is_default = blk: {
            const reg = self.scheduler.registry;
            reg.mutex.lockUncancelable(io);
            defer reg.mutex.unlock(io);
            break :blk std.mem.eql(u8, entry.id, reg.default_id);
        };
        if (!is_default) return;
        const base_id = entry.config.?.cache_identity orelse return;
        const base_dir = if (env("TMPDIR")) |d| (if (std.fs.path.isAbsolute(d)) d else "/tmp") else "/tmp";
        self.parked_exports.beginPark(io, base_dir, entry.id, base_id) catch |err| {
            @import("log.zig").warn("[cache-transfer] parkExportsForUnload setup failed: {s}\n", .{@errorName(err)});
            return;
        };
        const n = arch_sched.parkAll(arch_sched.loadedView(entry), self.scheduler.allocator, io, &self.parked_exports, .{ .ctx = self, .acquire = reserveParkCb, .relinquish = relinquish });
        if (n == 0) {
            self.parked_exports.clear(io);
        } else {
            self.parked_exports.publish(io);
            @import("log.zig").info("[cache-transfer] parked {d} unloaded session(s) on SSD\n", .{n});
        }
    }

    pub fn onModelReady(self: *Runtime, entry: *Loaded) void {
        if (entry.config != null and entry.config.?.cache_identity != null) {
            self.parked_exports.clear(self.scheduler.io);
        } else {
            self.parked_exports.clearIfModel(self.scheduler.io, entry.id);
        }
    }

    fn shutdown(ctx: *anyopaque) void {
        cast(ctx).teardown() catch cast(ctx).controller.quarantine(.teardown);
    }

    fn teardown(self: *Runtime) !void {
        if (self.group_model) |lm| {
            try arch.rebind(handle.trunk(lm.handle.?), 0, 1);
            self.serving_group.store(null, .release);
            self.scheduler.registry.releaseStatus(lm);
            self.group_model = null;
        }
        try tp.release();
        self.distributed.store(false, .release);
    }
};

fn cast(ctx: *anyopaque) *Runtime {
    return @ptrCast(@alignCast(ctx));
}

pub fn distributedActive(ctx: *anyopaque) callconv(.c) bool {
    return cast(ctx).distributed.load(.acquire);
}

fn buildId(_: *anyopaque) []const u8 {
    return @import("round_cost.zig").engineBuildId();
}

fn buildIdCb(ctx: *anyopaque, out_len: *usize) callconv(.c) [*]const u8 {
    const id = buildId(ctx);
    out_len.* = id.len;
    return id.ptr;
}

// The controller holds its admission lock. A disconnected Responses request may
// still occupy a scheduler slot after its handler has left.
fn detachedWork(ctx: *anyopaque) callconv(.c) u32 {
    const rt = cast(ctx);
    const sch = rt.scheduler;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    return sch.in_flight -| rt.controller.in_flight;
}

fn roomMib(_: *anyopaque, out: *u64) callconv(.c) bool {
    const bytes = (if (comptime split.call_model_load_billing_extern)
        billing_call.billingPreflightAvailableNow()
    else
        @import("module_root").model_load_billing_backend.billing_machine.preflightAvailableNow()) orelse return false;
    out.* = bytes >> 20;
    return true;
}

const Work = struct {
    runtime: *Runtime,
    spec: mode.FormSpec,
    action: enum { form, join, release },
    refs: std.atomic.Value(u8) = .init(2),
    event: std.Io.Event = .unset,
    signaled: bool = false,
    failure: ?anyerror = null,
    arena: std.heap.ArenaAllocator,

    fn of(ctx: *anyopaque) *Work {
        return @ptrCast(@alignCast(ctx));
    }

    fn drop(w: *Work) void {
        if (w.refs.fetchSub(1, .acq_rel) != 1) return;
        const a = w.runtime.scheduler.allocator;
        w.arena.deinit();
        a.destroy(w);
    }

    fn signal(w: *Work, failure: ?anyerror) void {
        if (w.signaled) return;
        w.failure = failure;
        w.signaled = true;
        w.event.set(w.runtime.scheduler.io);
    }

    fn listening(ctx: *anyopaque) callconv(.c) void {
        of(ctx).signal(null);
    }

    fn cancelled(ctx: *anyopaque) callconv(.c) void {
        const w = of(ctx);
        defer w.drop();
        if (w.action != .release) _ = w.runtime.controller.formationFailed(w.spec.n, .cancelled, null);
        w.signal(error.Shutdown);
    }

    fn deferIfActive(w: *Work) bool {
        const sch = w.runtime.scheduler;
        sch.queue_mu.lockUncancelable(sch.io);
        const ticking = sch.decoding.items.len > 0 or sch.prefilling.items.len > 0 or (!sch.draining and sch.pending.items.len > 0);
        const draining_slots = sch.in_flight > 0 or !sch.cleanupSettledLocked();
        if ((!ticking and !draining_slots) or sch.shutdown.load(.acquire)) {
            sch.queue_mu.unlock(sch.io);
            return false;
        }
        _ = w.refs.fetchAdd(1, .acq_rel);
        sch.admin.items.append(sch.allocator, .{ .inference_work = .{ .ctx = w, .run = Work.run, .cancel = Work.cancelled } }) catch {
            _ = w.refs.fetchSub(1, .acq_rel);
            sch.queue_mu.unlock(sch.io);
            return false;
        };
        sch.queue_cond.broadcast(sch.io);
        sch.queue_mu.unlock(sch.io);
        if (!ticking) std.Io.sleep(sch.io, .fromMilliseconds(1), .awake) catch {};
        return true;
    }

    fn run(ctx: *anyopaque) callconv(.c) void {
        const w = of(ctx);
        defer w.drop();
        if (w.action == .release) {
            if (w.deferIfActive()) return;
            w.runtime.teardown() catch |err| {
                w.signal(err);
                return;
            };
        } else w.form() catch |err| {
            const why = mode.Failure.ofFormError(err);
            w.runtime.teardown() catch {
                w.runtime.controller.quarantine(.teardown);
                w.signal(error.TeardownFailed);
                return;
            };
            _ = w.runtime.controller.formationFailed(w.spec.n, why, null);
            w.signal(err);
            return;
        };
        w.signal(null);
    }

    fn form(w: *Work) !void {
        const rt = w.runtime;
        const sch = rt.scheduler;
        if (rt.group_model == null) {
            const lm = try rt.holdDefault();
            errdefer sch.registry.releaseStatus(lm);
            if (!arch.enabled(handle.trunk(lm.handle.?))) return error.UnsupportedModel;
            rt.group_model = lm;
            sch.adaptive_exit = .{ .ctx = rt, .run = Runtime.shutdown };
        }
        const lm = rt.group_model.?;
        const trunk = handle.trunk(lm.handle.?);
        if (!arch.enabled(trunk)) return error.UnsupportedModel;
        arch.attachProfiles(trunk, if (rt.config.profiles) |*reg| reg else null);
        const defaults = lm.config.?.tp;
        const rank: u32 = w.spec.rank orelse if (w.action == .form) @as(u32, 0) else (defaults.rank orelse (try tp.slice_plan.resolveRankSize(null, w.spec.size, w.spec.ibv_devices)).rank);
        if ((rank == 0) != (w.action == .form) or rank >= w.spec.size) return error.InvalidArgs;
        const fingerprint: [32]u8 = if (rt.config.profiles) |*reg| reg.fingerprint() else @splat(0);
        if (w.spec.coordinator) |c| {
            if (!mode.validCoordinator(c)) return error.InvalidArgs;
        }
        if (w.spec.ibv_devices) |d| {
            const trimmed = std.mem.trim(u8, d, " \t\r\n");
            if (trimmed.len == 0 or trimmed[0] != '[') return error.InvalidArgs;
        }
        const coord = w.spec.coordinator orelse defaults.coord orelse env("MLX_JACCL_COORDINATOR") orelse env("JACCL_COORDINATOR") orelse return error.InvalidArgs;
        const devices = w.spec.ibv_devices orelse defaults.ibv_devices orelse env("MLX_IBV_DEVICES") orelse env("JACCL_IBV_DEVICES") orelse return error.InvalidArgs;
        const remaining = try w.spec.remainingMs(std.Io.Timestamp.now(sch.io, .real).toMilliseconds());
        try tp.form(sch.allocator, .{ .rank = rank, .world_size = w.spec.size, .coordinator = coord, .ibv_devices = devices, .config_digest = lm.config.?.tpConfigDigest(), .deadline_ms = remaining, .listening = if (w.action == .form) .{ .ctx = w, .ready = listening } else null });
        var leader_fp = fingerprint;
        try tp.bcastBytes(&leader_fp);
        if (try tp.minU32(@intFromBool(std.mem.eql(u8, &leader_fp, &fingerprint))) == 0) return error.SushiTpConfigMismatch;
        const rebound = if (arch.rebind(trunk, rank, w.spec.size)) |_| true else |_| false;
        if (try tp.minU32(@intFromBool(rebound)) == 0) return error.RebindFailed;
        rt.serving_group.store(lm, .release);
        rt.distributed.store(true, .release);
        if (!rt.controller.formed(w.spec.n, w.spec.size - 1)) return error.JacclCancelled;
        w.signal(null);
        if (rank != 0) {
            arch.follow(trunk) catch |err| {
                if (err != error.TpLost or !tp.leaving()) rt.controller.quarantine(.other);
            };
            rt.teardown() catch {
                rt.controller.quarantine(.teardown);
                return;
            };
            _ = rt.controller.released(w.spec.n);
        }
    }
};

fn env(comptime name: [:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name.ptr)) |s| std.mem.span(s) else null;
}

fn submit(rt: *Runtime, spec: mode.FormSpec, action: @FieldType(Work, "action")) !void {
    const sch = rt.scheduler;
    const w = try sch.allocator.create(Work);
    w.* = .{ .runtime = rt, .spec = spec, .action = action, .arena = .init(sch.allocator) };
    defer w.drop();
    {
        errdefer w.drop();
        w.spec = try spec.clone(w.arena.allocator());
        try sch.postAdmin(.{ .inference_work = .{ .ctx = w, .run = Work.run, .cancel = Work.cancelled } });
    }
    if (action == .join) return;
    w.event.waitUncancelable(sch.io);
    if (w.failure) |err| return err;
}

fn start(ctx: *anyopaque, spec: mode.FormSpec, leader: bool) mode.StartError!void {
    const rt = cast(ctx);
    _ = rt.manager.quiesce(rt.scheduler.io);
    submit(rt, spec, if (leader) .form else .join) catch |err| return switch (err) {
        error.JacclTcpBindFailed, error.JacclTcpListenFailed => error.Listener,
        error.InvalidArgs => error.InvalidArgs,
        else => error.Unavailable,
    };
}

fn onForm(ctx: *anyopaque, spec: mode.FormSpec) mode.StartError!void {
    return start(ctx, spec, true);
}

fn onJoin(ctx: *anyopaque, spec: mode.FormSpec) mode.StartError!void {
    return start(ctx, spec, false);
}

fn onTp1(ctx: *anyopaque, n: u64) mode.TeardownError!void {
    const rt = cast(ctx);
    _ = rt.manager.quiesce(rt.scheduler.io);
    if (rt.controller.snapshot().role == .follower) tp.cancelLink();
    submit(rt, .{ .n = n }, .release) catch return error.TeardownFailed;
}

fn onAbort(ctx: *anyopaque, n: u64) mode.TeardownError!void {
    tp.cancelLink();
    return onTp1(ctx, n);
}

fn onFormCb(ctx: *anyopaque, spec: *const mode.FormSpec) callconv(.c) err_name.CResult {
    return .from(onForm(ctx, spec.*));
}
fn onJoinCb(ctx: *anyopaque, spec: *const mode.FormSpec) callconv(.c) err_name.CResult {
    return .from(onJoin(ctx, spec.*));
}
fn onTp1Cb(ctx: *anyopaque, n: u64) callconv(.c) err_name.CResult {
    return .from(onTp1(ctx, n));
}
fn onAbortCb(ctx: *anyopaque, n: u64) callconv(.c) err_name.CResult {
    return .from(onAbort(ctx, n));
}

pub fn service(rt: *Runtime) transfer.Service {
    if (comptime split.call_scheduler_extern) return scheduler_call.adaptiveService(rt.toOpaque());
    return serviceImpl(rt);
}

pub fn serviceImpl(rt: *Runtime) transfer.Service {
    return .{ .ctx = rt, .version = buildId(rt), .session_variants = true, .budget = budget(rt), .key = rt.config.transfer_key, .identity = identityCb, .export_identity = exportIdentityCb, .headroom = headroomCb, .export_session = exportSessionCb, .import_session = importSessionCb };
}

fn budget(rt: *Runtime) transfer.Budget {
    return .{ .ctx = rt, .acquire = reserveCb, .relinquish = relinquish };
}

fn identityCb(ctx: *anyopaque, out: *transfer.Identity) callconv(.c) err_name.CResult {
    out.* = identity(ctx) catch |err| return .fail(err);
    return .success();
}
fn exportIdentityCb(ctx: *anyopaque, out: *transfer.Identity) callconv(.c) err_name.CResult {
    out.* = exportIdentity(ctx) catch |err| return .fail(err);
    return .success();
}
fn headroomCb(ctx: *anyopaque, bytes: u64) callconv(.c) err_name.CResult {
    return .from(headroom(ctx, bytes));
}
fn reserveCb(ctx: *anyopaque, bytes: u64) callconv(.c) err_name.CResult {
    return .from(reserve(ctx, bytes));
}
fn reserveParkCb(ctx: *anyopaque, bytes: u64) callconv(.c) err_name.CResult {
    return .from(reservePark(ctx, bytes));
}
fn exportSessionCb(ctx: *anyopaque, a: *const std.mem.Allocator, session_ptr: [*]const u8, session_len: usize, has_ms: bool, ms: u64, out: *transfer.Snapshot) callconv(.c) err_name.CResult {
    out.* = exportSession(ctx, a.*, session_ptr[0..session_len], if (has_ms) ms else null) catch |err| return .fail(err);
    return .success();
}
fn importSessionCb(ctx: *anyopaque, session_ptr: [*]const u8, session_len: usize, view: *const transfer.Decoded, has_ms: bool, ms: u64) callconv(.c) err_name.CResult {
    return .from(importSession(ctx, session_ptr[0..session_len], view.*, if (has_ms) ms else null));
}

fn identity(ctx: *anyopaque) !transfer.Identity {
    const rt = cast(ctx);
    const lm = try rt.holdDefault();
    defer rt.scheduler.registry.releaseStatus(lm);
    return lm.config.?.cache_identity orelse error.UnsupportedModel;
}

fn exportIdentity(ctx: *anyopaque) !transfer.Identity {
    return identity(ctx) catch |err| (cast(ctx).parked_exports.exportIdentity(cast(ctx).scheduler.io) orelse return err);
}

fn headroom(ctx: *anyopaque, bytes: u64) !void {
    const rt = cast(ctx);
    const lm = try rt.holdDefault();
    defer rt.scheduler.registry.releaseStatus(lm);
    const live = if (comptime split.call_model_load_billing_extern)
        billing_call.billingTransferHeadroomLiveNow(lm.config.?)
    else
        @import("module_root").model_load_billing_backend.billing_policy.transferHeadroomNow(lm.config.?, 0).live;
    if (bytes > live) return error.NoHeadroom;
}

fn unloadedHeadroom(_: *anyopaque, bytes: u64) !void {
    const avail = (if (comptime split.call_model_load_billing_extern)
        billing_call.billingPreflightAvailableNow()
    else
        @import("module_root").model_load_billing_backend.billing_machine.preflightAvailableNow()) orelse return error.NoHeadroom;
    if (avail <= (2 << 30) or bytes > avail -| (2 << 30)) return error.NoHeadroom;
}

fn exportHeadroom(ctx: *anyopaque, bytes: u64) !void {
    return headroom(ctx, bytes) catch |err| if (err == error.IdentityPending) {
        if (cast(ctx).parked_exports.exportIdentity(cast(ctx).scheduler.io) == null) return error.IdentityPending;
        try unloadedHeadroom(ctx, bytes);
    } else err;
}

fn reserve(ctx: *anyopaque, bytes: u64) !void {
    try reserveChecked(cast(ctx), bytes, exportHeadroom);
}
fn reservePark(ctx: *anyopaque, bytes: u64) !void {
    try reserveChecked(cast(ctx), bytes, unloadedHeadroom);
}

fn reserveChecked(rt: *Runtime, bytes: u64, check: *const fn (*anyopaque, u64) anyerror!void) !void {
    rt.budget_lock.lockUncancelable(rt.scheduler.io);
    defer rt.budget_lock.unlock(rt.scheduler.io);
    try check(rt, bytes);
    if (comptime split.call_model_load_billing_extern) {
        billing_call.billingTransferBytesAdd(bytes);
    } else {
        _ = @import("module_root").model_load_billing_backend.billing_policy.transferBytes().fetchAdd(bytes, .acq_rel);
    }
}

fn relinquish(_: *anyopaque, bytes: u64) callconv(.c) void {
    if (bytes == 0) return;
    if (comptime split.call_model_load_billing_extern) {
        billing_call.billingTransferBytesSub(bytes);
        return;
    }
    const tb = @import("module_root").model_load_billing_backend.billing_policy.transferBytes();
    var cur = tb.load(.acquire);
    while (cur > 0) {
        const next = cur -| bytes;
        cur = tb.cmpxchgWeak(cur, next, .acq_rel, .acquire) orelse return;
    }
}

const SnapshotWork = struct {
    rt: *Runtime,
    allocator: std.mem.Allocator,
    session: []const u8,
    deadline: i64,
    input: ?transfer.Decoded = null,
    output: ?transfer.Snapshot = null,
    failure: ?anyerror = null,
    done: std.Io.Event = .unset,

    fn execute(w: *SnapshotWork) !void {
        if (clock(w.rt.scheduler.io) >= w.deadline) return error.Timeout;
        if (w.rt.distributed.load(.acquire)) return error.Unavailable;
        const lm = try w.rt.holdDefault();
        defer w.rt.scheduler.registry.releaseStatus(lm);
        if (w.input) |view| {
            try arch_sched.attach(arch_sched.loadedView(lm), w.session, view, budget(w.rt), if (w.rt.config.profiles) |*reg| reg else null);
            @import("module_root").scheduler_backend.scheduler.publishHotCacheResidency(w.rt.scheduler);
        } else w.output = try arch_sched.capture(arch_sched.loadedView(lm), w.allocator, w.session, budget(w.rt));
    }

    fn run(ctx: *anyopaque) callconv(.c) void {
        const w: *SnapshotWork = @ptrCast(@alignCast(ctx));
        w.execute() catch |err| {
            w.failure = err;
        };
        w.done.set(w.rt.scheduler.io);
    }

    fn cancel(ctx: *anyopaque) callconv(.c) void {
        const w: *SnapshotWork = @ptrCast(@alignCast(ctx));
        w.failure = error.Unavailable;
        w.done.set(w.rt.scheduler.io);
    }

    fn dispatch(w: *SnapshotWork) !void {
        try w.rt.scheduler.postAdmin(.{ .inference_work = .{ .ctx = w, .run = run, .cancel = cancel } });
        w.done.waitUncancelable(w.rt.scheduler.io);
        if (w.failure) |err| return err;
    }
};

fn work(rt: *Runtime, a: std.mem.Allocator, session: []const u8, ms: ?u64) SnapshotWork {
    return .{ .rt = rt, .allocator = a, .session = session, .deadline = clock(rt.scheduler.io) +| (std.math.cast(i64, ms orelse 30000) orelse std.math.maxInt(i64)) };
}

fn exportSession(ctx: *anyopaque, a: std.mem.Allocator, session: []const u8, ms: ?u64) !transfer.Snapshot {
    const rt = cast(ctx);
    if (rt.distributed.load(.acquire)) return error.Unavailable;
    var live_err: ?anyerror = null;
    if (rt.holdDefault()) |lm| {
        const has_id = lm.config != null and lm.config.?.cache_identity != null;
        rt.scheduler.registry.releaseStatus(lm);
        if (has_id) {
            var w = work(rt, a, session, ms);
            if (w.dispatch()) |_| return w.output.? else |err| {
                if (err != error.IdentityPending and err != error.UnsupportedModel) return err;
                live_err = err;
            }
        } else {
            live_err = error.UnsupportedModel;
        }
    } else |_| {}
    return rt.parked_exports.load(rt.scheduler.io, a, session, budget(rt)) catch |err| {
        if (err == error.IdentityPending) if (live_err) |orig| return orig;
        return err;
    };
}

fn importSession(ctx: *anyopaque, session: []const u8, view: transfer.Decoded, ms: ?u64) !void {
    const rt = cast(ctx);
    var w = work(rt, rt.scheduler.allocator, session, ms);
    w.input = view;
    try w.dispatch();
}

test "detachedWork counts scheduler slots that outlive an HTTP handler" {
    var rt: Runtime = undefined;
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    rt.init(&sch, .{});
    defer rt.manager.deinit(std.testing.io);
    rt.controller.in_flight = 1;
    sch.in_flight = 3;
    try std.testing.expectEqual(@as(u32, 2), detachedWork(&rt));
    rt.controller.in_flight = 0;
    try std.testing.expectEqual(@as(u32, 3), detachedWork(&rt));
    rt.controller.in_flight = 4;
    try std.testing.expectEqual(@as(u32, 0), detachedWork(&rt));
}

test "serving group admits its bound model by id or default alias and rejects a cold model" {
    const t = std.testing;
    var sch = Scheduler.initForTest(t.io, t.allocator);
    sch.registry = try @import("model_registry.zig").ModelRegistry.init(t.allocator, t.io, null, 1, 0, null);
    defer sch.registry.deinit();
    var resident: Loaded = undefined;
    try sch.registry.entries.put("bound", &resident);
    defer _ = sch.registry.entries.remove("bound");
    sch.registry.default_id = "bound";
    var rt: Runtime = undefined;
    rt.init(&sch, .{});
    defer rt.manager.deinit(t.io);
    try t.expect(rt.servesModel("other"));
    rt.serving_group.store(&resident, .release);
    try t.expect(rt.servesModel("sushi"));
    try t.expect(rt.servesModel("bound"));
    try t.expect(!rt.servesModel("other"));
}

test "transfer staging lease reduces admission room until release and a refusal leaves the bill intact" {
    const t = std.testing;
    const policy = @import("billing/policy.zig");
    const Check = struct {
        fn fit(_: *anyopaque, bytes: u64) !void {
            if (bytes > 4096) return error.NoHeadroom;
        }
    };
    var sch = Scheduler.initForTest(t.io, t.allocator);
    var rt: Runtime = undefined;
    rt.init(&sch, .{});
    defer rt.manager.deinit(t.io);
    const held_before = policy.transferBytes().load(.acquire);
    const model_config: @import("model.zig").ModelConfig = .{};
    const available = policy.admissionAvailableFor(&model_config, 1 << 30, 0, 0);
    try reserveChecked(&rt, 1024, Check.fit);
    {
        defer relinquish(&rt, 1024);
        try t.expectEqual(held_before + 1024, policy.transferBytes().load(.acquire));
        try t.expectEqual(available - 1024, policy.admissionAvailableFor(&model_config, 1 << 30, 0, 0));
        try expectError(error.NoHeadroom, reserveChecked(&rt, 4097, Check.fit));
        try t.expectEqual(held_before + 1024, policy.transferBytes().load(.acquire));
    }
    try t.expectEqual(held_before, policy.transferBytes().load(.acquire));
}

test "evicted default model parks and keeps serving SSD exports across sidecar load until original reloads" {
    const t = std.testing;
    const policy = @import("billing/policy.zig");
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];

    var sch = Scheduler.initForTest(t.io, t.allocator);
    sch.registry = try @import("model_registry.zig").ModelRegistry.init(t.allocator, t.io, null, 2, 0, null);
    defer sch.registry.deinit();
    const model_a = try sch.registry.registerStub("model-a", "/a", 1);
    const model_b = try sch.registry.registerStub("model-b", "/b", 1);
    sch.registry.default_id = "model-a";
    sch.registry.default_source = .explicit;
    sch.registry.mutex.lockUncancelable(t.io);
    sch.registry.markReadyLocked(model_a, 1);
    sch.registry.markEvictingLocked(model_a);
    sch.registry.mutex.unlock(t.io);

    var rt: Runtime = undefined;
    rt.init(&sch, .{});
    defer {
        rt.parked_exports.deinit(t.io);
        rt.manager.deinit(t.io);
    }

    try expectError(error.IdentityPending, budget(&rt).reserve(1024));
    (try (transfer.Budget{ .ctx = &rt, .acquire = reserveParkCb, .relinquish = relinquish }).reserve(1024)).release();

    const base_id: transfer.Identity = .{ .pack_identity = @splat(0x11), .settings_key = @splat(0x22), .ablation_key = @splat(0x33) };
    try rt.parked_exports.beginPark(t.io, root, model_a.id, base_id);
    var tag: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("sid-after-unload", &tag, .{});
    const ids_in = [_]u32{ 10, 20, 30 };
    try rt.parked_exports.put(t.io, tag, .{ .identity = base_id, .ids = @constCast(&ids_in), .payload = @constCast("parked-kv"), .import_peak = 4096 });
    try expectError(error.IdentityPending, exportIdentity(&rt));
    rt.parked_exports.publish(t.io);

    sch.registry.mutex.lockUncancelable(t.io);
    sch.registry.finalizeEvictionLocked(model_a);
    sch.registry.mutex.unlock(t.io);

    try expectError(error.IdentityPending, identity(&rt));
    try expectError(error.IdentityPending, headroom(&rt, 1024));
    try t.expectEqualDeep(base_id, try exportIdentity(&rt));
    const held_before = policy.transferBytes().load(.acquire);
    {
        const snap = try exportSession(&rt, t.allocator, "sid-after-unload", 5000);
        defer {
            snap.lease.release();
            t.allocator.free(snap.ids);
            t.allocator.free(snap.payload);
        }
        try t.expect(policy.transferBytes().load(.acquire) > held_before);
        try t.expectEqualSlices(u32, &ids_in, snap.ids);
        try t.expectEqualStrings("parked-kv", snap.payload);
        try expectError(error.NotFound, exportSession(&rt, t.allocator, "missing-sid", 5000));
    }
    try t.expectEqual(held_before, policy.transferBytes().load(.acquire));

    // Loading a sidecar model B reassigns default_id to B; A's parked exports must survive and stay exportable.
    var cfg_b: @import("model.zig").ModelConfig = .{};
    var dummy_trunk_b: @import("trunk.zig").Trunk = undefined;
    dummy_trunk_b.config = cfg_b;
    model_b.config = &cfg_b;
    model_b.handle = arch.fixtureHandle(&dummy_trunk_b);
    defer {
        model_b.config = null;
        model_b.handle = null;
    }
    sch.registry.mutex.lockUncancelable(t.io);
    sch.registry.markReadyLocked(model_b, 1);
    sch.registry.mutex.unlock(t.io);
    try t.expectEqualStrings("model-b", sch.registry.default_id);
    rt.onModelReady(model_b);
    try expectError(error.UnsupportedModel, identity(&rt));
    try t.expectEqualDeep(base_id, try exportIdentity(&rt));
    {
        const snap = try exportSession(&rt, t.allocator, "sid-after-unload", 5000);
        defer {
            snap.lease.release();
            t.allocator.free(snap.ids);
            t.allocator.free(snap.payload);
        }
        try t.expectEqualStrings("parked-kv", snap.payload);
    }

    // Loading an adaptive (identity-bearing) replacement model clears A's parked exports so nothing is stranded.
    const id_b: transfer.Identity = .{ .pack_identity = @splat(0x44), .settings_key = @splat(0x55), .ablation_key = @splat(0x66) };
    cfg_b.cache_identity = id_b;
    rt.onModelReady(model_b);
    try t.expectEqual(@as(?transfer.Identity, null), rt.parked_exports.exportIdentity(t.io));
    try t.expectEqualDeep(id_b, try exportIdentity(&rt));

    // Re-parking and reloading A clears A's parked exports via model_id match.
    cfg_b.cache_identity = null;
    try rt.parked_exports.beginPark(t.io, root, model_a.id, base_id);
    try rt.parked_exports.put(t.io, tag, .{ .identity = base_id, .ids = @constCast(&ids_in), .payload = @constCast("parked-kv"), .import_peak = 4096 });
    rt.parked_exports.publish(t.io);
    rt.onModelReady(model_a);
    try expectError(error.UnsupportedModel, exportIdentity(&rt));
    try expectError(error.UnsupportedModel, exportSession(&rt, t.allocator, "sid-after-unload", 5000));
}

// Proof anchor: `proof/bill-dsv41/LedgerSoundness.lean` (`transfer_static_ledger_double_lending_counterexample`, `repaired_transfer_ledger_safety`).
test "CE-1: transfer headroom respects default static ledger unseen bytes and prevents double-lending" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const policy = @import("billing/policy.zig");
    const ledger = @import("billing/ledger.zig");
    const machine = @import("billing/machine.zig");
    const gpu_mem = @import("gpu_mem.zig");
    const status = @import("status.zig");

    const prev_wired = machine.wiredLimitMbOverride().*;
    const prev_ceil = machine.staticCeilingOverride().*;
    const prev_avail = status.shared().available_mem_override;
    const prev_active = gpu_mem.shared().active_bytes_override;
    const prev_cache = gpu_mem.shared().cache_bytes_override;
    const prev_transfer = policy.transferBytes().swap(0, .acq_rel);
    defer {
        machine.wiredLimitMbOverride().* = prev_wired;
        machine.staticCeilingOverride().* = prev_ceil;
        status.shared().available_mem_override = prev_avail;
        gpu_mem.shared().active_bytes_override = prev_active;
        gpu_mem.shared().cache_bytes_override = prev_cache;
        policy.transferBytes().store(prev_transfer, .release);
    }

    // Counterexample witness: 96 GiB ceiling, 80 GiB model_bill (seen), 96 GiB ledger budget (16 GiB unseen), 12 GiB transfer ask.
    machine.wiredLimitMbOverride().* = 0;
    machine.staticCeilingOverride().* = 96 * GiB;
    status.shared().available_mem_override = 128 * GiB;
    gpu_mem.shared().active_bytes_override = 80 * GiB;
    gpu_mem.shared().cache_bytes_override = 0;

    var l: ledger.Ledger = .{};
    l.setBudget(96 * GiB);
    try l.reserve(.weights, 80 * GiB, null);
    l.holdWhole(80 * GiB);
    defer l.letGo();
    try t.expectEqual(16 * GiB, l.unseenNow());

    var cfg_m: @import("model.zig").ModelConfig = .{ .static_ledger = &l };
    var sch = Scheduler.initForTest(t.io, t.allocator);
    sch.registry = try @import("model_registry.zig").ModelRegistry.init(t.allocator, t.io, null, 1, 0, null);
    defer sch.registry.deinit();
    const lm = try sch.registry.registerStub("ledger-model", "/m", 1);
    sch.registry.default_id = "ledger-model";
    var dummy_trunk: @import("trunk.zig").Trunk = undefined;
    dummy_trunk.config = cfg_m;
    lm.config = &cfg_m;
    lm.handle = arch.fixtureHandle(&dummy_trunk);
    defer {
        lm.config = null;
        lm.handle = null;
    }
    sch.registry.mutex.lockUncancelable(t.io);
    sch.registry.markReadyLocked(lm, 1);
    sch.registry.mutex.unlock(t.io);

    var rt: Runtime = undefined;
    rt.init(&sch, .{});
    defer {
        rt.parked_exports.deinit(t.io);
        rt.manager.deinit(t.io);
    }

    // All 16 GiB above 80 GiB active belong exclusively to `l` (unseen = 16 GiB), so a 12 GiB transfer must be refused.
    try t.expectEqual(@as(u64, 0), policy.transferHeadroomNow(&cfg_m, 0).live);
    try expectError(error.NoHeadroom, headroom(&rt, 12 * GiB));
    try expectError(error.NoHeadroom, reserve(&rt, 12 * GiB));
    try t.expectEqual(@as(u64, 0), policy.transferBytes().load(.acquire));
    // Meanwhile `l`'s own 16 GiB request admission remains valid inside its 96 GiB budget.
    try t.expectEqual(ledger.Verdict.admit, ledger.decide(l.snapshot(), 16 * GiB));

    // With 16 GiB of genuine unowned headroom above the 96 GiB ledger (ceiling = 112 GiB), 12 GiB transfer succeeds
    // and leaves 4 GiB for further transfers without encroaching on `l`'s 16 GiB unseen room.
    machine.staticCeilingOverride().* = 112 * GiB;
    try t.expectEqual(16 * GiB, policy.transferHeadroomNow(&cfg_m, 0).live);
    try reserve(&rt, 12 * GiB);
    defer relinquish(&rt, 12 * GiB);
    try t.expectEqual(12 * GiB, policy.transferBytes().load(.acquire));
    try t.expectEqual(4 * GiB, policy.transferHeadroomNow(&cfg_m, 0).live);
    try expectError(error.NoHeadroom, headroom(&rt, 5 * GiB));
    try headroom(&rt, 4 * GiB);
}

// Proof anchor: `proof/bill-dsv41/LedgerSoundness.lean` (`repaired_transfer_ledger_safety`).
test "CE-1: static_bill.budgetFor and budgetShortfall deduct active transfer_bytes" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const policy = @import("billing/policy.zig");
    const static_bill = if (@hasDecl(@import("module_root"), "adaptive_static_bill_test"))
        @import("module_root").adaptive_static_bill_test
    else
        @import("module_root").model_load_billing_backend.static_bill;
    const machine = @import("billing/machine.zig");
    const gpu_mem = @import("gpu_mem.zig");
    const status = @import("status.zig");

    const prev_wired = machine.wiredLimitMbOverride().*;
    const prev_ceil = machine.staticCeilingOverride().*;
    const prev_avail = status.shared().available_mem_override;
    const prev_active = gpu_mem.shared().active_bytes_override;
    const prev_cache = gpu_mem.shared().cache_bytes_override;
    const prev_transfer = policy.transferBytes().swap(0, .acq_rel);
    defer {
        machine.wiredLimitMbOverride().* = prev_wired;
        machine.staticCeilingOverride().* = prev_ceil;
        status.shared().available_mem_override = prev_avail;
        gpu_mem.shared().active_bytes_override = prev_active;
        gpu_mem.shared().cache_bytes_override = prev_cache;
        policy.transferBytes().store(prev_transfer, .release);
    }

    machine.wiredLimitMbOverride().* = 0;
    machine.staticCeilingOverride().* = 96 * GiB;
    status.shared().available_mem_override = 128 * GiB;
    gpu_mem.shared().active_bytes_override = 0;
    gpu_mem.shared().cache_bytes_override = 0;

    const before = static_bill.Before.now();
    const clean_budget = static_bill.budgetFor(before);
    try t.expect(clean_budget >= 12 * GiB);
    try t.expectEqual(@as(u64, 0), static_bill.budgetShortfall(before, clean_budget));

    policy.transferBytes().store(12 * GiB, .release);
    try t.expectEqual(clean_budget - 12 * GiB, static_bill.budgetFor(before));
    try t.expectEqual(12 * GiB, static_bill.budgetShortfall(before, clean_budget));

    policy.transferBytes().store(0, .release);
    try t.expectEqual(clean_budget, static_bill.budgetFor(before));
    try t.expectEqual(@as(u64, 0), static_bill.budgetShortfall(before, clean_budget));
}

// Proof anchor: `proof/bill-dsv41/LedgerSoundness.lean` (`transfer_relinquish_underflow_counterexample`, `repaired_transfer_ledger_safety`).
test "CE-1: relinquish clamps at zero instead of wrapping transfer_bytes on double-relinquish" {
    const t = std.testing;
    const policy = @import("billing/policy.zig");
    const prev_transfer = policy.transferBytes().swap(0, .acq_rel);
    defer policy.transferBytes().store(prev_transfer, .release);

    var sch = Scheduler.initForTest(t.io, t.allocator);
    var rt: Runtime = undefined;
    rt.init(&sch, .{});
    defer rt.manager.deinit(t.io);

    const Check = struct {
        fn ok(_: *anyopaque, _: u64) !void {}
    };
    const model_config: @import("model.zig").ModelConfig = .{};
    const baseline = policy.admissionAvailableFor(&model_config, 1 << 30, 0, 0);

    try reserveChecked(&rt, 1024, Check.ok);
    try t.expectEqual(@as(u64, 1024), policy.transferBytes().load(.acquire));
    relinquish(&rt, 0);
    try t.expectEqual(@as(u64, 1024), policy.transferBytes().load(.acquire));
    relinquish(&rt, 1024);
    try t.expectEqual(@as(u64, 0), policy.transferBytes().load(.acquire));
    // Double-relinquish must clamp to 0 rather than wrapping to u64.max - 1023.
    relinquish(&rt, 1024);
    try t.expectEqual(@as(u64, 0), policy.transferBytes().load(.acquire));
    try t.expectEqual(baseline, policy.admissionAvailableFor(&model_config, 1 << 30, 0, 0));

    // Partial over-relinquish also clamps cleanly.
    try reserveChecked(&rt, 512, Check.ok);
    relinquish(&rt, 2048);
    try t.expectEqual(@as(u64, 0), policy.transferBytes().load(.acquire));
}

// Proof anchor: `proof/bill-dsv41/LedgerSoundness.lean` (`decide64_u64Max_saturation_counterexample`, `decide64_sound_below_u64Max`).
test "CE-4: ledger.decide matches reserveMany at budget = maxInt(u64) without saturating-add false positive" {
    const t = std.testing;
    const ledger = @import("billing/ledger.zig");
    const max_u64 = std.math.maxInt(u64);

    // Default initial Ledger limit is maxInt(u64).
    var l: ledger.Ledger = .{};
    try l.reserve(.weights, max_u64 - 100, null);

    // Need = 200 exceeds remaining 100: both decide and reserveMany must refuse.
    try t.expectEqual(ledger.Verdict.refuse, ledger.decide(l.snapshot(), 200));
    try expectError(error.OverBudget, l.reserve(.state, 200, null));

    // Need = 100 fits exactly: both decide and reserveMany must admit.
    try t.expectEqual(ledger.Verdict.admit, ledger.decide(l.snapshot(), 100));
    try l.reserve(.state, 100, null);
    // With .state = 100 committed at budget = maxInt(u64), need = 100 waits for running state and need = 101 refuses.
    try t.expectEqual(ledger.Verdict.wait, ledger.decide(l.snapshot(), 100));
    try t.expectEqual(ledger.Verdict.refuse, ledger.decide(l.snapshot(), 101));

    // release_parked and wait also obey exact arithmetic at budget = maxInt(u64).
    l.release(.state, 100);
    try l.reserve(.parked, 50, null);
    try t.expectEqual(ledger.Verdict.admit, ledger.decide(l.snapshot(), 50));
    try t.expectEqual(ledger.Verdict.release_parked, ledger.decide(l.snapshot(), 100));
    try t.expectEqual(ledger.Verdict.refuse, ledger.decide(l.snapshot(), 101));

    // Over-budget snapshot with need = 0 still refuses.
    var over: ledger.Snapshot = .{ .budget = 500, .committed = 600, .by_line = @splat(0) };
    over.by_line[@backingInt(ledger.Line.weights)] = 600;
    try t.expectEqual(ledger.Verdict.refuse, ledger.decide(over, 0));
}

// Proof anchor: `proof/bill-qwen4/Residency.lean` (`pickLruVictimPos_sentinel_bug_counterexample`, `planLoad_loads_alone_zero_resident_counterexample`).
test "residency: pickLruVictimPos handles maxInt sentinel entry and planLoad loads_alone requires unseen == 0 and projected_count == 1" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const residency = @import("billing/residency.zig");

    // Bug 1: single eligible unpinned .ready entry at (maxInt(i64), maxInt(usize)) must be picked, not skipped.
    const sentinel_only = [_]residency.Entry{.{
        .index = std.math.maxInt(usize),
        .state = .ready,
        .pinned = false,
        .last_used_ns = std.math.maxInt(i64),
        .bytes_resident = 10 * GiB,
    }};
    try t.expectEqual(@as(?usize, 0), residency.pickLruVictimPos(&sentinel_only, null, &.{}, false));

    const with_older = [_]residency.Entry{
        sentinel_only[0],
        .{
            .index = 7,
            .state = .ready,
            .pinned = false,
            .last_used_ns = std.math.maxInt(i64),
            .bytes_resident = 10 * GiB,
        },
    };
    try t.expectEqual(@as(?usize, 1), residency.pickLruVictimPos(&with_older, null, &.{}, false));

    // Bug 2: pinned .ready ledger entry with bytes_resident = 0 and post_cede_unseen = 40 GiB must NOT let
    // an incoming 40 GiB model bypass static_ceiling = 64 GiB via loads_alone (total_projected = 80 GiB, count = 2).
    const pol: residency.Policy = .{
        .max_resident_models = 3,
        .max_resident_mem = 48 * GiB,
        .mem_cap_binds_alone = false,
        .static_ceiling_bytes = 64 * GiB,
    };
    const entries = [_]residency.Entry{.{
        .index = 0,
        .state = .ready,
        .pinned = true,
        .is_ledger = true,
        .bytes_resident = 0,
        .post_cede_unseen = 40 * GiB,
        .ledger_budget = 40 * GiB,
        .ledger_floor = 40 * GiB,
    }};
    var victims: [4]usize = undefined;
    const outcome = residency.planLoad(
        pol,
        residency.Totals.fromEntries(&entries),
        &entries,
        .{ .target_index = 1, .estimate_bytes = 40 * GiB, .on_ledger = true },
        &victims,
    );
    switch (outcome) {
        .refuse => |r| {
            try t.expectEqual(residency.RefusalReason.memory_cap, r.reason);
            try t.expectEqual(@as(usize, 1), r.pinned_count);
        },
        .admit => return error.TestUnexpectedResult,
    }
}

// Proof anchor: `proof/bill-qwen4/Qwen4Bill.lean` (`kvBytesPerTokenAtBits_u64_overflow_counterexample`, `kvBytesPerTokenAtBits_exact_g64`).
test "policy: kvBytesPerTokenAtBits computes exact quantized bytes without u64 overflow" {
    const t = std.testing;
    const policy = @import("billing/policy.zig");
    const big: u64 = 1 << 60;
    try t.expectEqual(@as(u64, 9) << 56, policy.kvBytesPerTokenAtBits(big, 8));
    try t.expectEqual(@as(u64, 13) << 55, policy.kvBytesPerTokenAtBits(big, 6));
    try t.expectEqual(@as(u64, 9) << 55, policy.kvBytesPerTokenAtBits(big, 4));

    const max_u64 = std.math.maxInt(u64);
    for ([_]u64{ 4, 6, 8, 15 }) |bits| {
        const expected: u64 = if (bits == 8)
            @intCast((@as(u128, max_u64) * 9) / 16)
        else
            @intCast((@as(u128, max_u64) * (2 * bits + 1)) / 32);
        try t.expectEqual(expected, policy.kvBytesPerTokenAtBits(max_u64, bits));
    }
    try t.expectEqual(max_u64, policy.kvBytesPerTokenAtBits(max_u64, 16));
}

// Splithunt Round-2 RED test attacking #1094 (`proof/bill-dsv41/LedgerSoundness.lean` `repaired_transfer_ledger_safety`):
// #1094 deducted `policy.transfer_bytes` from `static_bill.othersBytes` (`budgetFor` / `budgetShortfall`) and
// `adaptive_serving.headroom`, but missed `RawMemoryReadings.nowFor` / `FitReadings.nowFor*` / `preflightAvailableNow`
// (and `cooler_lifecycle.cedeDonorsToFit`). With 12 GiB reserved in `transfer_bytes`, preflight and donor-cede math
// still double-lend those 12 GiB: `FitReadings.nowFor(true)` reports 36 GiB instead of 24 GiB, and `cedeShortfall`
// reports 0 instead of 12 GiB (disagreeing with `static_bill.budgetShortfall` by the full `transfer_bytes`).
test "splithunt2: #1094 RawMemoryReadings and FitReadings must deduct active transfer_bytes to match static_bill" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const policy = @import("billing/policy.zig");
    const ledger = @import("billing/ledger.zig");
    const machine = @import("billing/machine.zig");
    const static_bill = if (@hasDecl(@import("module_root"), "adaptive_static_bill_test"))
        @import("module_root").adaptive_static_bill_test
    else
        @import("module_root").model_load_billing_backend.static_bill;
    const gpu_mem = @import("gpu_mem.zig");
    const status = @import("status.zig");

    const prev_wired = machine.wiredLimitMbOverride().*;
    const prev_ceil = machine.staticCeilingOverride().*;
    const prev_avail = status.shared().available_mem_override;
    const prev_active = gpu_mem.shared().active_bytes_override;
    const prev_cache = gpu_mem.shared().cache_bytes_override;
    const prev_transfer = policy.transferBytes().swap(0, .acq_rel);
    defer {
        machine.wiredLimitMbOverride().* = prev_wired;
        machine.staticCeilingOverride().* = prev_ceil;
        status.shared().available_mem_override = prev_avail;
        gpu_mem.shared().active_bytes_override = prev_active;
        gpu_mem.shared().cache_bytes_override = prev_cache;
        policy.transferBytes().store(prev_transfer, .release);
    }

    // 96 GiB ceiling, 40 GiB donor active + 20 GiB donor unseen (60 GiB donor budget), 12 GiB transfer_bytes reserved.
    machine.wiredLimitMbOverride().* = 0;
    machine.staticCeilingOverride().* = 96 * GiB;
    status.shared().available_mem_override = 128 * GiB;
    gpu_mem.shared().active_bytes_override = 40 * GiB;
    gpu_mem.shared().cache_bytes_override = 0;

    var donor: ledger.Ledger = .{};
    donor.setBudget(60 * GiB);
    try donor.reserve(.weights, 40 * GiB, null);
    donor.holdWhole(40 * GiB);
    defer donor.letGo();

    const before = static_bill.Before.now();
    const clean_budget = static_bill.budgetFor(before);
    policy.transferBytes().store(12 * GiB, .release);

    // static_bill (#1094) correctly deducts 12 GiB transfer_bytes -> shortfall for `clean_budget` is 12 GiB.
    try t.expectEqual(clean_budget - 12 * GiB, static_bill.budgetFor(before));
    try t.expectEqual(12 * GiB, static_bill.budgetShortfall(before, clean_budget));

    // RawMemoryReadings / FitReadings MUST also deduct `transfer_bytes` and never double-lend those 12 GiB!
    const raw = machine.RawMemoryReadings.nowFor(true);
    try t.expect(raw.project(0).preflightAvailable().bytes.? <= clean_budget - 12 * GiB);
    try t.expect(raw.cedeShortfall(clean_budget, 0) >= 12 * GiB);

    // `unloadedHeadroom` must deduct `transfer_bytes` exactly once (via `preflightAvailableNow`),
    // admitting `avail - 2 GiB` (`24 - 2 = 22 GiB`) and refusing `22 GiB + 1`.
    var dummy_ctx: u8 = 0;
    try unloadedHeadroom(&dummy_ctx, 22 * GiB);
    try expectError(error.NoHeadroom, unloadedHeadroom(&dummy_ctx, 22 * GiB + 1));
}
