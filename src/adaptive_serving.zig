const std = @import("std");
const cfg = @import("adaptive_config.zig");
const mode = @import("internal_mode.zig");
const transfer = @import("cache_transfer.zig");
const policy = @import("billing/policy.zig");
const clock = @import("io_util.zig").nowMsMonotonic;
const rdma = @import("cache_rdma.zig");
const tp = @import("tp.zig");
const arch = @import("arch/handle.zig");
const Loaded = @import("model_registry.zig").LoadedModel;
const Scheduler = @import("scheduler.zig").Scheduler;
const handle = @import("arch/handle.zig");

pub var current: ?*Runtime = null;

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

    pub fn init(self: *Runtime, sch: *Scheduler, config: cfg.Config) void {
        self.config = config;
        self.initServices(sch);
    }

    /// Initializes the runtime around an already-populated `self.config` in place, so pointers to
    /// `self.config.profiles` published ahead of `Scheduler.init` remain stable.
    pub fn initServices(self: *Runtime, sch: *Scheduler) void {
        self.scheduler = sch;
        self.manager = .init(sch.allocator, rdma.nativeTransport());
        self.parked_exports = .{ .allocator = sch.allocator };
        self.controller = .init(sch.io, .{
            .ctx = self,
            .onForm = onForm,
            .onJoin = onJoin,
            .onTp1 = onTp1,
            .onAbort = onAbort,
            .inFlight = detachedWork,
            .roomMib = roomMib,
            .buildId = buildId,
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
        if (!std.mem.eql(u8, entry.id, self.scheduler.registry.default_id)) return;
        const base_id = entry.config.?.cache_identity orelse return;
        const io = self.scheduler.io;
        const base_dir = if (env("TMPDIR")) |d| (if (std.fs.path.isAbsolute(d)) d else "/tmp") else "/tmp";
        self.parked_exports.beginPark(io, base_dir, entry.id, base_id) catch |err| {
            @import("log.zig").warn("[cache-transfer] parkExportsForUnload setup failed: {s}\n", .{@errorName(err)});
            return;
        };
        const n = arch.parkAll(entry, self.scheduler.allocator, io, &self.parked_exports, .{ .ctx = self, .acquire = reservePark, .relinquish = relinquish });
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

pub fn distributedActive(ctx: *anyopaque) bool {
    return cast(ctx).distributed.load(.acquire);
}

fn buildId(_: *anyopaque) []const u8 {
    return @import("round_cost.zig").engineBuildId();
}

// The controller holds its admission lock. A disconnected Responses request may
// still occupy a scheduler slot after its handler has left.
fn detachedWork(ctx: *anyopaque) u32 {
    const rt = cast(ctx);
    const sch = rt.scheduler;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    return sch.in_flight -| rt.controller.in_flight;
}

fn roomMib(_: *anyopaque) ?u64 {
    const bytes = @import("billing/machine.zig").preflightAvailableNow() orelse return null;
    return bytes >> 20;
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

    fn listening(ctx: *anyopaque) void {
        of(ctx).signal(null);
    }

    fn cancelled(ctx: *anyopaque) void {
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

    fn run(ctx: *anyopaque) void {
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

pub fn service(rt: *Runtime) transfer.Service {
    return .{ .ctx = rt, .version = buildId(rt), .session_variants = true, .budget = budget(rt), .key = rt.config.transfer_key, .identity = identity, .export_identity = exportIdentity, .headroom = headroom, .export_session = exportSession, .import_session = importSession };
}

fn budget(rt: *Runtime) transfer.Budget {
    return .{ .ctx = rt, .acquire = reserve, .relinquish = relinquish };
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
    if (bytes > policy.headroomNow(lm.config.?, 0).live) return error.NoHeadroom;
}

fn unloadedHeadroom(_: *anyopaque, bytes: u64) !void {
    const avail = @import("billing/machine.zig").preflightAvailableNow() orelse return error.NoHeadroom;
    const held = policy.transfer_bytes.load(.acquire);
    if (avail <= (2 << 30) +| held or bytes > avail -| (2 << 30) -| held) return error.NoHeadroom;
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
    _ = policy.transfer_bytes.fetchAdd(bytes, .acq_rel);
}

fn relinquish(_: *anyopaque, bytes: u64) void {
    _ = policy.transfer_bytes.fetchSub(bytes, .acq_rel);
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
            try arch.attach(lm, w.session, view, budget(w.rt), if (w.rt.config.profiles) |*reg| reg else null);
            @import("scheduler.zig").publishHotCacheResidency(w.rt.scheduler);
        } else w.output = try arch.capture(lm, w.allocator, w.session, budget(w.rt));
    }

    fn run(ctx: *anyopaque) void {
        const w: *SnapshotWork = @ptrCast(@alignCast(ctx));
        w.execute() catch |err| {
            w.failure = err;
        };
        w.done.set(w.rt.scheduler.io);
    }

    fn cancel(ctx: *anyopaque) void {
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
    if (rt.holdDefault()) |lm| {
        const has_id = lm.config != null and lm.config.?.cache_identity != null;
        rt.scheduler.registry.releaseStatus(lm);
        if (has_id) {
            var w = work(rt, a, session, ms);
            if (w.dispatch()) |_| return w.output.? else |err| if (err != error.IdentityPending and err != error.UnsupportedModel) return err;
        }
    } else |_| {}
    return rt.parked_exports.load(rt.scheduler.io, a, session, budget(rt));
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
    const Check = struct {
        fn fit(_: *anyopaque, bytes: u64) !void {
            if (bytes > 4096) return error.NoHeadroom;
        }
    };
    var sch = Scheduler.initForTest(t.io, t.allocator);
    var rt: Runtime = undefined;
    rt.init(&sch, .{});
    defer rt.manager.deinit(t.io);
    const held_before = policy.transfer_bytes.load(.acquire);
    const model_config: @import("model.zig").ModelConfig = .{};
    const available = policy.admissionAvailableFor(&model_config, 1 << 30, 0, 0);
    try reserveChecked(&rt, 1024, Check.fit);
    {
        defer relinquish(&rt, 1024);
        try t.expectEqual(held_before + 1024, policy.transfer_bytes.load(.acquire));
        try t.expectEqual(available - 1024, policy.admissionAvailableFor(&model_config, 1 << 30, 0, 0));
        try t.expectError(error.NoHeadroom, reserveChecked(&rt, 4097, Check.fit));
        try t.expectEqual(held_before + 1024, policy.transfer_bytes.load(.acquire));
    }
    try t.expectEqual(held_before, policy.transfer_bytes.load(.acquire));
}

test "evicted default model parks and keeps serving SSD exports across sidecar load until original reloads" {
    const t = std.testing;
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

    try t.expectError(error.IdentityPending, budget(&rt).reserve(1024));
    (try (transfer.Budget{ .ctx = &rt, .acquire = reservePark, .relinquish = relinquish }).reserve(1024)).release();

    const base_id: transfer.Identity = .{ .pack_identity = @splat(0x11), .settings_key = @splat(0x22), .ablation_key = @splat(0x33) };
    try rt.parked_exports.beginPark(t.io, root, model_a.id, base_id);
    var tag: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("sid-after-unload", &tag, .{});
    const ids_in = [_]u32{ 10, 20, 30 };
    try rt.parked_exports.put(t.io, tag, .{ .identity = base_id, .ids = @constCast(&ids_in), .payload = @constCast("parked-kv"), .import_peak = 4096 });
    try t.expectError(error.IdentityPending, exportIdentity(&rt));
    rt.parked_exports.publish(t.io);

    sch.registry.mutex.lockUncancelable(t.io);
    sch.registry.finalizeEvictionLocked(model_a);
    sch.registry.mutex.unlock(t.io);

    try t.expectError(error.IdentityPending, identity(&rt));
    try t.expectError(error.IdentityPending, headroom(&rt, 1024));
    try t.expectEqualDeep(base_id, try exportIdentity(&rt));
    const held_before = policy.transfer_bytes.load(.acquire);
    {
        const snap = try exportSession(&rt, t.allocator, "sid-after-unload", 5000);
        defer {
            snap.lease.release();
            t.allocator.free(snap.ids);
            t.allocator.free(snap.payload);
        }
        try t.expect(policy.transfer_bytes.load(.acquire) > held_before);
        try t.expectEqualSlices(u32, &ids_in, snap.ids);
        try t.expectEqualStrings("parked-kv", snap.payload);
        try t.expectError(error.NotFound, exportSession(&rt, t.allocator, "missing-sid", 5000));
    }
    try t.expectEqual(held_before, policy.transfer_bytes.load(.acquire));

    // Loading a sidecar model B reassigns default_id to B; A's parked exports must survive and stay exportable.
    var cfg_b: @import("model.zig").ModelConfig = .{};
    const dummy_handle: arch.Handle = undefined;
    model_b.config = &cfg_b;
    model_b.handle = dummy_handle;
    defer {
        model_b.config = null;
        model_b.handle = null;
    }
    sch.registry.mutex.lockUncancelable(t.io);
    sch.registry.markReadyLocked(model_b, 1);
    sch.registry.mutex.unlock(t.io);
    try t.expectEqualStrings("model-b", sch.registry.default_id);
    rt.onModelReady(model_b);
    try t.expectError(error.UnsupportedModel, identity(&rt));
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
    try t.expectError(error.UnsupportedModel, exportIdentity(&rt));
}
