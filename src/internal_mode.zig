//! `/v1/internal/*` for one box: the router's layout-switch commands (`drain`, `form`/`tp4`, `join`, `tp1`,
//! `abort`) and its mode poll, behind an internal key that is never the serving key. The attempt table is pure;
//! `InternalModeController` adds the clock, the admission gate and the backend callbacks. No transport here: the
//! server hands `handle` a parsed request and the callbacks form or tear down the TP group.

const std = @import("std");
const io_util = @import("io_util.zig");
const log = @import("log.zig");
const err_name = @import("err_name.zig");

pub const prefix = "/v1/internal/";
pub const default_formation_ms: i64 = 1900;
/// A held request whose progress has not moved this long makes `health` report `stalled`.
pub const stall_limit_ms: i64 = 120_000;
pub const max_body = 4096;
/// A reply always fits a buffer this large.
pub const response_bytes = 1024;
/// A formation deadline further out than this is a router bug, not a deadline.
const max_deadline_ahead_ms: i64 = 10_000;
const max_drain_wait_ms: i64 = 1000;
const max_build_id = 128;

pub const State = enum { idle, draining, forming, formed, releasing, released, aborting, aborted };
pub const Role = enum { none, leader, follower };
pub const Mode = enum { tp1, tp2, tp4 };
pub const Group = enum {
    P12,
    P34,
    T4,

    fn size(g: Group) u8 {
        return if (g == .T4) 4 else 2;
    }
};
pub const Cmd = enum { drain, form, join, tp1, abort };
/// Why an attempt ended without a group, or `teardown` when a group could not be taken down.
pub const Failure = enum {
    none,
    listener,
    join,
    ready,
    go,
    deadline,
    cancelled,
    drain_expired,
    teardown,
    other,

    /// The tag for an error the transport's formation returned, for `formationFailed`.
    pub fn ofFormError(err: anyerror) Failure {
        return switch (err) {
            error.JacclTcpBindFailed, error.JacclTcpListenFailed => .listener,
            error.JacclCoordinatorTimeout => .deadline,
            error.JacclCancelled => .cancelled,
            error.TpTeardownFailed => .teardown,
            else => .other,
        };
    }
};
pub const Health = enum { ok, quarantined, aborting, stalled };

pub const Timing = struct {
    /// A box that took `drain` but saw no `form` or `join` this long aborts the attempt itself.
    drain_expiry_ms: i64 = 3500,
    /// A teardown still running after this long quarantines the box.
    unwind_limit_ms: i64 = 2500,
    /// How far past the router's deadline a formation may still report before the box is quarantined.
    form_grace_ms: i64 = 600,
};

/// What the controller does after an accepted command.
pub const Effect = enum { none, close_admission, reopen_admission, start_formation, cancel_formation, leave_group, begin_release };

pub const Refusal = enum {
    /// Attempt 0, which no router issues.
    invalid,
    /// `n` is below the box's high water: a delayed command of an attempt already fenced.
    stale,
    /// The command is not accepted in the box's state for this `n`.
    state,
    quarantined,
    /// Retry later: `form` or `join` while a request is still in flight or while the same one's start callback
    /// still runs, `tp1` while a request is still in flight, or `drain` while a start callback still runs.
    busy,
    /// `form` or `join` for the attempt already accepted, naming another group, role or rank.
    conflict,
};

pub const Outcome = union(enum) {
    ok: Effect,
    /// An idempotent repeat: nothing changes.
    noop,
    refused: Refusal,
};

/// The group a `form` or `join` asks for.
pub const Shape = struct {
    size: u8 = 4,
    group: ?Group = null,
    /// Monotonic time by which the formation must have reported.
    limit_ms: i64 = 0,
    /// Digest of what the table does not hold (rank, coordinator, devices), so a repeat can be told from a change.
    key: u64 = 0,
};

/// The attempt state table of one box: pure, no clock, no I/O.
pub const Attempt = struct {
    timing: Timing = .{},
    state: State = .idle,
    /// The running attempt's identity, retained until a newer attempt replaces it.
    n: u64 = 0,
    /// A higher abort fences later commands without renaming the running attempt.
    fence: u64 = 0,
    role: Role = .none,
    size: u8 = 1,
    group: ?Group = null,
    entered_ms: i64 = 0,
    form_limit_ms: i64 = 0,
    shape_key: u64 = 0,
    quarantined: bool = false,
    failure: Failure = .none,
    /// Set from `formed` until the group is gone.
    grouped: bool = false,
    /// Set from an accepted `form` or `join` until the backend's start callback has returned.
    starting: bool = false,

    pub fn command(self: *Attempt, cmd: Cmd, n: u64, shape: Shape, now_ms: i64) Outcome {
        self.tick(now_ms);
        if (n == 0) return .{ .refused = .invalid };
        if (n < self.highWater()) return .{ .refused = .stale };
        if (self.quarantined) return .{ .refused = .quarantined };
        return switch (cmd) {
            .drain => self.drain(n, now_ms),
            .form => self.form(.leader, n, shape, now_ms),
            .join => self.form(.follower, n, shape, now_ms),
            .tp1 => self.release(n, now_ms),
            .abort => self.abort(n, now_ms),
        };
    }

    fn atRest(self: *const Attempt) bool {
        return switch (self.state) {
            .idle, .released, .aborted => true,
            else => false,
        };
    }

    fn enter(self: *Attempt, state: State, now_ms: i64) void {
        self.state = state;
        self.entered_ms = now_ms;
    }

    /// Back to TP1: no group, no role.
    fn rest(self: *Attempt, state: State, now_ms: i64) void {
        self.role = .none;
        self.size = 1;
        self.group = null;
        self.grouped = false;
        self.enter(state, now_ms);
    }

    fn drain(self: *Attempt, n: u64, now_ms: i64) Outcome {
        if (n <= self.fence) return .{ .refused = .stale };
        if (n == self.n) return if (self.state == .draining) .noop else .{ .refused = .state };
        if (!self.atRest()) return .{ .refused = .state };
        if (self.starting) return .{ .refused = .busy };
        self.n = n;
        self.failure = .none;
        self.rest(.draining, now_ms);
        return .{ .ok = .close_admission };
    }

    fn form(self: *Attempt, role: Role, n: u64, shape: Shape, now_ms: i64) Outcome {
        if (n != self.n) return .{ .refused = .state };
        if (self.state == .forming or self.state == .formed) return self.repeated(role, shape);
        if (self.state != .draining) return .{ .refused = .state };
        self.role = role;
        self.size = shape.size;
        self.group = shape.group;
        self.shape_key = shape.key;
        self.form_limit_ms = shape.limit_ms;
        self.starting = true;
        self.enter(.forming, now_ms);
        return .{ .ok = .start_formation };
    }

    /// A second `form` or `join` for the attempt already started: the same request again, or a different one.
    /// The same one is no yes until its start callback has returned, since a leader's yes means it listens.
    fn repeated(self: *const Attempt, role: Role, shape: Shape) Outcome {
        const same = role == self.role and shape.size == self.size and shape.group == self.group and shape.key == self.shape_key;
        if (!same) return .{ .refused = .conflict };
        return if (self.starting) .{ .refused = .busy } else .noop;
    }

    /// The backend's start callback returned, whatever it reported meanwhile.
    pub fn started(self: *Attempt) void {
        self.starting = false;
    }

    fn release(self: *Attempt, n: u64, now_ms: i64) Outcome {
        if (n != self.n) return .{ .refused = .state };
        return switch (self.state) {
            .formed => blk: {
                self.enter(.releasing, now_ms);
                break :blk .{ .ok = .begin_release };
            },
            .releasing, .released, .aborted => .noop,
            else => .{ .refused = .state },
        };
    }

    fn abort(self: *Attempt, n: u64, now_ms: i64) Outcome {
        const out: Outcome = switch (self.state) {
            .draining => blk: {
                self.failure = .cancelled;
                self.rest(.aborted, now_ms);
                break :blk .{ .ok = .reopen_admission };
            },
            .forming => blk: {
                self.enter(.aborting, now_ms);
                break :blk .{ .ok = .cancel_formation };
            },
            .formed => blk: {
                self.enter(.aborting, now_ms);
                break :blk .{ .ok = if (self.role == .leader) .begin_release else .leave_group };
            },
            .releasing => if (n == self.n) .noop else .{ .ok = .none },
            .aborting => .noop,
            .idle, .released, .aborted => if (n == self.n) .noop else blk: {
                self.rest(.aborted, now_ms);
                break :blk .{ .ok = .none };
            },
        };
        if (self.state == .aborting or self.state == .releasing) {
            self.fence = @max(self.fence, n);
        } else self.n = n;
        return out;
    }

    /// Time-driven transitions; every observation of the table runs it first, so no timer thread exists.
    pub fn tick(self: *Attempt, now_ms: i64) void {
        const waited = now_ms - self.entered_ms;
        switch (self.state) {
            .draining => if (waited >= self.timing.drain_expiry_ms) {
                self.failure = .drain_expired;
                self.rest(.aborted, now_ms);
            },
            .forming => if (now_ms >= self.form_limit_ms) {
                self.quarantined = true;
            },
            .aborting, .releasing => if (waited >= self.timing.unwind_limit_ms) {
                self.quarantined = true;
            },
            else => {},
        }
    }

    /// The backend formed the group. False: this attempt is no longer live, publish nothing.
    pub fn formed(self: *Attempt, n: u64, now_ms: i64) bool {
        if (self.quarantined or n != self.n or self.state != .forming) return false;
        self.grouped = true;
        self.enter(.formed, now_ms);
        return true;
    }

    /// The formation unwound without a group: a missed deadline or a missing peer. One that an abort is already
    /// cancelling publishes nothing, and `.teardown` (the unwind left transport state behind) quarantines the box.
    pub fn formationFailed(self: *Attempt, n: u64, now_ms: i64, why: Failure) bool {
        if (self.quarantined or n != self.n) return false;
        const live = self.state == .forming;
        if (!live and !(why == .teardown and self.state == .aborting)) return false;
        if (why == .teardown) self.quarantined = true;
        self.failure = why;
        if (live) self.rest(.aborted, now_ms);
        return true;
    }

    /// The backend reports the group gone and the box in TP1. A teardown this box runs itself ends in `unwound`.
    pub fn released(self: *Attempt, n: u64, now_ms: i64) bool {
        if (self.quarantined or n != self.n or self.state != .formed) return false;
        self.rest(.released, now_ms);
        return true;
    }

    /// The teardown callback returned and the attempt is over; one that failed quarantines the box.
    pub fn unwound(self: *Attempt, now_ms: i64, clean: bool) void {
        if (!clean) self.quarantine(.teardown);
        const to: State = switch (self.state) {
            .aborting => .aborted,
            .releasing => .released,
            else => return,
        };
        if (to == .aborted and !self.quarantined) self.failure = .cancelled;
        self.rest(to, now_ms);
    }

    /// A teardown failed: the box holds a group in an unknown state and only a restart clears it.
    pub fn quarantine(self: *Attempt, why: Failure) void {
        self.quarantined = true;
        self.failure = why;
    }

    /// Public inference is admitted in TP1 and by a group's leader; never while an attempt moves the box or one
    /// of its callbacks is still inside the backend.
    pub fn admits(self: *const Attempt) bool {
        if (self.quarantined or self.starting) return false;
        return self.atRest() or (self.state == .formed and self.role == .leader);
    }

    pub fn highWater(self: *const Attempt) u64 {
        return @max(self.n, self.fence);
    }

    pub fn mode(self: *const Attempt) Mode {
        const up = switch (self.state) {
            .formed, .releasing => true,
            .aborting => self.grouped,
            else => false,
        };
        if (!up) return .tp1;
        return if (self.size == 2) .tp2 else .tp4;
    }
};

pub const StartError = error{
    /// The leader's listener did not open.
    Listener,
    Unavailable,
    InvalidArgs,
};
pub const TeardownError = error{TeardownFailed};

/// What a `form` or `join` asks the backend for. Strings live only for the callback: copy what outlives it.
pub const FormSpec = struct {
    n: u64,
    group: ?Group = null,
    size: u8 = 4,
    /// Null: the rank the box was launched with.
    rank: ?u8 = null,
    /// Null: the coordinator the box was launched with.
    coordinator: ?[]const u8 = null,
    /// The device matrix as JSON text, or a path to it. Null: the launch-time matrix.
    ibv_devices: ?[]const u8 = null,
    /// Wall-clock deadline shared by every rank of the group.
    deadline_epoch_ms: i64 = 0,

    pub fn clone(self: FormSpec, arena: std.mem.Allocator) !FormSpec {
        var owned = self;
        if (self.coordinator) |v| owned.coordinator = try arena.dupe(u8, v);
        if (self.ibv_devices) |v| owned.ibv_devices = try arena.dupe(u8, v);
        return owned;
    }

    pub fn remainingMs(self: FormSpec, now_epoch_ms: i64) !i64 {
        const left = self.deadline_epoch_ms -| now_epoch_ms;
        if (left <= 0) return error.JacclCoordinatorTimeout;
        return left;
    }
};

/// The backend. Every callback runs with the controller unlocked, on the thread that called `handle`, so the mode
/// poll keeps answering while one blocks; `inFlight`, `roomMib`, `buildId` and `progress` run under the lock and
/// must not call back into the controller.
pub const Callbacks = struct {
    ctx: *anyopaque,
    /// Start forming as rank 0 and return once the listener is open. The router sends `join` to the followers
    /// only after this returns, so it must not wait for them: report through `formed` or `formationFailed`.
    /// Admission stays closed and a teardown is held back until a start callback has returned.
    onForm: *const fn (ctx: *anyopaque, spec: *const FormSpec) callconv(.c) err_name.CResult,
    /// Start joining as a follower and return without waiting for the group; report through `formed` or
    /// `formationFailed`.
    onJoin: *const fn (ctx: *anyopaque, spec: *const FormSpec) callconv(.c) err_name.CResult,
    /// Tear the formed group down and return with the box serving TP1. Never runs beside a start callback.
    onTp1: *const fn (ctx: *anyopaque, n: u64) callconv(.c) err_name.CResult,
    /// Cancel a formation in progress, or leave a formed group as a follower, and return with the box in TP1.
    /// Never runs beside a start callback.
    onAbort: *const fn (ctx: *anyopaque, n: u64) callconv(.c) err_name.CResult,
    /// Requests the server counts itself, added to those admitted through `enter`.
    inFlight: ?*const fn (ctx: *anyopaque) callconv(.c) u32 = null,
    /// Free plus inactive memory; false when the query failed.
    roomMib: *const fn (ctx: *anyopaque, out: *u64) callconv(.c) bool,
    buildId: *const fn (ctx: *anyopaque, out_len: *usize) callconv(.c) [*]const u8,
    /// A sum that moves while a held request makes progress; false when nothing reports one.
    progress: ?*const fn (ctx: *anyopaque, out: *u64) callconv(.c) bool = null,
};

comptime {
    err_name.assertNoRawErrors(Callbacks);
    err_name.assertKnown(StartError);
    err_name.assertKnown(TeardownError);
}

pub const Snapshot = struct {
    mode: Mode,
    group: ?Group,
    size: u8,
    n: u64,
    high_water: u64,
    state: State,
    role: Role,
    peers: u8,
    progress: ?u64,
    quarantined: bool,
    admitting: bool,
    in_flight: u32,
    stalled_ms: i64,
    stalled: bool,
    failure: Failure,
    failure_rank: ?u32,
};

pub const Params = struct {
    n: u64,
    /// Wall-clock formation deadline; null means `default_formation_ms` from now.
    deadline_ms: ?i64 = null,
    wait_ms: i64 = max_drain_wait_ms,
    group: ?Group = null,
    size: u8 = 4,
    rank: ?u8 = null,
    coordinator: ?[]const u8 = null,
    ibv_devices: ?[]const u8 = null,
};

pub const Reply = struct {
    status: u16,
    /// A static tag; empty on success.
    reason: []const u8 = "",
    snap: Snapshot,
};

pub const Request = struct {
    method: []const u8,
    path: []const u8,
    /// The `Authorization` header value, or null.
    authorization: ?[]const u8,
    body: []const u8,
};

pub const Response = struct { status: u16, body: []const u8 };

const Stall = struct {
    sum: u64 = 0,
    since_ms: i64 = 0,
    tracking: bool = false,

    fn observe(self: *Stall, now_ms: i64, in_flight: u32, sum: u64) i64 {
        if (in_flight == 0) {
            self.tracking = false;
            return 0;
        }
        if (!self.tracking or sum != self.sum) {
            self.tracking = true;
            self.sum = sum;
            self.since_ms = now_ms;
            return 0;
        }
        return now_ms - self.since_ms;
    }
};

fn monotonicMs(io: *const std.Io) callconv(.c) i64 {
    return std.Io.Timestamp.now(io_util.local(io.*), .awake).toMilliseconds();
}

fn wallMs(io: *const std.Io) callconv(.c) i64 {
    return std.Io.Timestamp.now(io_util.local(io.*), .real).toMilliseconds();
}

pub const InternalModeController = struct {
    io: std.Io,
    cb: Callbacks,
    /// sha256 of the `--internal-key-file` secret; null leaves `/v1/internal/*` nonexistent.
    key: ?[32]u8 = null,
    cache_rdma: bool = false,
    now_fn_c: *const fn (*const std.Io) callconv(.c) i64 = monotonicMs,
    wall_fn_c: *const fn (*const std.Io) callconv(.c) i64 = wallMs,
    mu: std.Io.Mutex = .init,
    m: Attempt = .{},
    in_flight: u32 = 0,
    peers: u8 = 0,
    failure_rank: ?u32 = null,
    stall: Stall = .{},

    pub fn init(io: std.Io, cb: Callbacks) InternalModeController {
        return .{ .io = io, .cb = cb };
    }

    pub fn now_fn(self: *const InternalModeController, io: std.Io) i64 {
        return self.now_fn_c(&io);
    }

    fn localIo(self: *const InternalModeController) std.Io {
        return io_util.local(self.io);
    }

    fn lock(self: *InternalModeController) void {
        self.mu.lockUncancelable(self.localIo());
    }

    fn unlock(self: *InternalModeController) void {
        self.mu.unlock(self.localIo());
    }

    fn inFlightLocked(self: *InternalModeController) u32 {
        const external = if (self.cb.inFlight) |f| f(self.cb.ctx) else 0;
        return self.in_flight +| external;
    }

    fn snapshotLocked(self: *InternalModeController, now_ms: i64) Snapshot {
        self.m.tick(now_ms);
        const in_flight = self.inFlightLocked();
        const progress: ?u64 = if (self.cb.progress) |p| blk: {
            var out: u64 = 0;
            break :blk if (p(self.cb.ctx, &out)) out else null;
        } else null;
        const stalled_ms = if (progress) |sum| self.stall.observe(now_ms, in_flight, sum) else 0;
        const mode = self.m.mode();
        return .{
            .mode = mode,
            .group = if (mode == .tp1) null else self.m.group,
            .size = if (mode == .tp1) 1 else self.m.size,
            .n = self.m.n,
            .high_water = self.m.highWater(),
            .state = self.m.state,
            .role = self.m.role,
            .peers = if (self.m.grouped) self.peers else 0,
            .progress = progress,
            .quarantined = self.m.quarantined,
            .admitting = self.m.admits(),
            .in_flight = in_flight,
            .stalled_ms = stalled_ms,
            .stalled = stalled_ms >= stall_limit_ms,
            .failure = self.m.failure,
            .failure_rank = self.failure_rank,
        };
    }

    pub fn snapshot(self: *InternalModeController) Snapshot {
        self.lock();
        defer self.unlock();
        return self.snapshotLocked(self.now_fn_c(&self.io));
    }

    /// `/health` is 503 for anything but `ok`.
    pub fn quarantine(self: *InternalModeController, why: Failure) void {
        self.lock();
        defer self.unlock();
        self.m.quarantine(why);
    }

    pub fn health(self: *InternalModeController) Health {
        const s = self.snapshot();
        if (s.quarantined) return .quarantined;
        if (s.state == .aborting) return .aborting;
        if (s.stalled) return .stalled;
        return .ok;
    }

    /// Admit one public inference request, or refuse it while an attempt moves the box or it follows a leader.
    /// Check and count are one step, so a drain never reports drained around a request that is entering.
    pub fn enter(self: *InternalModeController) bool {
        self.lock();
        defer self.unlock();
        self.m.tick(self.now_fn_c(&self.io));
        if (!self.m.admits()) return false;
        self.in_flight += 1;
        return true;
    }

    pub fn leave(self: *InternalModeController) void {
        self.lock();
        defer self.unlock();
        self.in_flight -|= 1;
    }

    /// True once no request remains while attempt `n` is still draining, waiting at most `wait_ms`. An attempt
    /// aborted, fenced or expired meanwhile is not drained, however empty the count.
    pub fn waitDrained(self: *InternalModeController, n: u64, wait_ms: i64) bool {
        const deadline = monotonicMs(&self.io) + wait_ms;
        while (true) {
            self.lock();
            self.m.tick(self.now_fn_c(&self.io));
            const draining = self.m.n == n and self.m.state == .draining;
            const idle = self.inFlightLocked() == 0;
            self.unlock();
            if (!draining) return false;
            if (idle) return true;
            if (monotonicMs(&self.io) >= deadline) return false;
            std.Io.sleep(self.localIo(), .fromMilliseconds(1), .awake) catch {};
        }
    }

    /// The backend formed attempt `n` with `peers` other ranks. False: the attempt was aborted or replaced
    /// meanwhile, so the backend tears its group down and publishes nothing.
    pub fn formed(self: *InternalModeController, n: u64, peers: u8) bool {
        self.lock();
        defer self.unlock();
        const now_ms = self.now_fn_c(&self.io);
        self.m.tick(now_ms);
        if (!self.m.formed(n, now_ms)) return false;
        self.peers = peers;
        log.info("[mode] formed n={d} {s} size={d} peers={d}\n", .{ n, @tagName(self.m.role), self.m.size, peers });
        return true;
    }

    /// The backend's formation of attempt `n` ended without a group; `rank` names the peer at fault when known.
    pub fn formationFailed(self: *InternalModeController, n: u64, why: Failure, rank: ?u32) bool {
        self.lock();
        defer self.unlock();
        const now_ms = self.now_fn_c(&self.io);
        self.m.tick(now_ms);
        if (!self.m.formationFailed(n, now_ms, why)) return false;
        self.failure_rank = rank;
        log.warn("[mode] formation n={d} failed: {s}\n", .{ n, @tagName(why) });
        return true;
    }

    /// A follower's group ended because its leader released it, and the box already runs TP1 again.
    pub fn released(self: *InternalModeController, n: u64) bool {
        self.lock();
        defer self.unlock();
        const now_ms = self.now_fn_c(&self.io);
        self.m.tick(now_ms);
        if (!self.m.released(n, now_ms)) return false;
        log.info("[mode] released n={d}\n", .{n});
        return true;
    }

    /// Apply one router command.
    pub fn command(self: *InternalModeController, cmd: Cmd, p: Params) Reply {
        const now_ms = self.now_fn_c(&self.io);
        const wall_ms = self.wall_fn_c(&self.io);
        const starts = cmd == .form or cmd == .join;
        const ahead_ms = formationWindowMs(p.deadline_ms, wall_ms) orelse return .{ .status = 400, .reason = "deadline", .snap = self.snapshot() };
        const deadline = wall_ms + ahead_ms;
        self.lock();
        self.m.tick(now_ms);
        const busy_start = starts and !self.m.quarantined and self.m.state == .draining and p.n == self.m.n and self.inFlightLocked() != 0;
        const busy_release = cmd == .tp1 and !self.m.quarantined and self.m.state == .formed and p.n == self.m.n and self.inFlightLocked() != 0;
        const busy = busy_start or busy_release;
        const out: Outcome = if (busy) .{ .refused = .busy } else self.m.command(cmd, p.n, .{
            .size = p.size,
            .group = p.group,
            .limit_ms = now_ms + ahead_ms + self.m.timing.form_grace_ms,
            .key = shapeKey(p),
        }, now_ms);
        if (out == .ok and out.ok == .start_formation) {
            self.failure_rank = null;
            self.peers = 0;
        }
        const role = self.m.role;
        const attempt_n = self.m.n;
        const snap = self.snapshotLocked(now_ms);
        self.unlock();
        log.info("[mode] {s} n={d} -> {s} state={s} n_box={d}\n", .{ @tagName(cmd), p.n, outcomeName(out), @tagName(snap.state), snap.n });
        return switch (out) {
            .refused => |why| .{ .status = 409, .reason = @tagName(why), .snap = snap },
            .noop => .{ .status = 200, .snap = snap },
            .ok => |effect| self.perform(effect, role, attempt_n, p, deadline, snap),
        };
    }

    fn perform(self: *InternalModeController, effect: Effect, role: Role, n: u64, p: Params, deadline: i64, snap: Snapshot) Reply {
        switch (effect) {
            .none, .close_admission, .reopen_admission => return .{ .status = 200, .snap = snap },
            .start_formation => {
                const start = if (role == .leader) self.cb.onForm else self.cb.onJoin;
                const spec: FormSpec = .{
                    .n = n,
                    .group = p.group,
                    .size = p.size,
                    .rank = p.rank,
                    .coordinator = p.coordinator,
                    .ibv_devices = p.ibv_devices,
                    .deadline_epoch_ms = deadline,
                };
                const res = start(self.cb.ctx, &spec);
                const err: ?StartError = if (res.ok) null else err_name.tryToErrorSet(StartError, res.err_ptr[0..res.err_len]) orelse error.Unavailable;
                return self.startReturned(n, err);
            },
            .cancel_formation, .leave_group => return self.unwind(self.cb.onAbort, n, "abort_failed"),
            .begin_release => return self.unwind(self.cb.onTp1, n, "release_failed"),
        }
    }

    fn startReturned(self: *InternalModeController, n: u64, err: ?StartError) Reply {
        self.lock();
        defer self.unlock();
        const now_ms = self.now_fn_c(&self.io);
        self.m.tick(now_ms);
        self.m.started();
        const e = err orelse return .{ .status = 200, .snap = self.snapshotLocked(now_ms) };
        const why: Failure = if (e == error.Listener) .listener else .other;
        if (self.m.formationFailed(n, now_ms, why)) self.failure_rank = null;
        log.warn("[mode] formation n={d} did not start: {s}\n", .{ n, @errorName(e) });
        return .{ .status = 502, .reason = @tagName(why), .snap = self.snapshotLocked(now_ms) };
    }

    /// Holds a teardown back while the attempt's start callback is still inside the backend. False: the unwind
    /// limit quarantined the box first, and the teardown must not run beside the start.
    fn startSettled(self: *InternalModeController) bool {
        while (true) {
            self.lock();
            self.m.tick(self.now_fn_c(&self.io));
            const starting = self.m.starting;
            const expired = self.m.quarantined;
            self.unlock();
            if (!starting) return true;
            if (expired) return false;
            std.Io.sleep(self.localIo(), .fromMilliseconds(1), .awake) catch {};
        }
    }

    const Teardown = *const fn (ctx: *anyopaque, n: u64) callconv(.c) err_name.CResult;

    /// Runs one teardown callback and ends the attempt. The box reopens only when it returned clean inside the
    /// unwind limit; anything else is quarantine.
    fn unwind(self: *InternalModeController, teardown: Teardown, n: u64, reason: []const u8) Reply {
        const ran = self.startSettled();
        const clean = ran and teardown(self.cb.ctx, n).ok;
        self.lock();
        const now_ms = self.now_fn_c(&self.io);
        self.m.tick(now_ms);
        if (ran) self.m.unwound(now_ms, clean);
        const snap = self.snapshotLocked(now_ms);
        self.unlock();
        if (!snap.quarantined) return .{ .status = 200, .snap = snap };
        log.err("[mode] teardown of n={d} failed ({s}): quarantined until restart\n", .{ n, reason });
        return .{ .status = 500, .reason = reason, .snap = snap };
    }

    /// One `/v1/internal/*` request. `buf` holds the reply body and must be `response_bytes` long.
    pub fn handle(self: *InternalModeController, req: Request, buf: []u8) Response {
        const key = self.key orelse return plain(buf, 404, "not found");
        if (!authorized(key, req.authorization)) return plain(buf, 401, "unauthorized");
        if (!isInternalPath(req.path)) return plain(buf, 404, "not found");
        const route = req.path[prefix.len..];
        if (std.mem.eql(u8, route, "health")) {
            if (!std.mem.eql(u8, req.method, "GET")) return plain(buf, 405, "method not allowed");
            const h = self.health();
            if (h == .ok) return .{ .status = 200, .body = "{\"ok\":true}" };
            return plain(buf, 503, @tagName(h));
        }
        if (std.mem.eql(u8, route, "mode")) {
            if (!std.mem.eql(u8, req.method, "GET")) return plain(buf, 405, "method not allowed");
            return self.render(buf, 200, "", null, self.snapshot());
        }
        const verb = std.meta.stringToEnum(Verb, route) orelse return plain(buf, 404, "not found");
        if (!std.mem.eql(u8, req.method, "POST")) return plain(buf, 405, "method not allowed");
        var arena_buf: [8 * max_body]u8 = undefined;
        var arena = std.heap.FixedBufferAllocator.init(&arena_buf);
        const p = switch (parseParams(verb, req.body, arena.allocator())) {
            .ok => |params| params,
            .bad => |msg| return plain(buf, 400, msg),
        };
        const cmd = verb.cmd();
        const reply = self.command(cmd, p);
        if (cmd != .drain or reply.status != 200) return self.render(buf, reply.status, reply.reason, null, reply.snap);
        const drained = self.waitDrained(p.n, p.wait_ms);
        return self.render(buf, 200, "", drained, self.snapshot());
    }

    fn render(self: *InternalModeController, buf: []u8, status: u16, reason: []const u8, drained: ?bool, s: Snapshot) Response {
        var w: std.Io.Writer = .fixed(buf);
        self.write(&w, status, reason, drained, s) catch return .{ .status = 500, .body = "{}" };
        return .{ .status = status, .body = w.buffered() };
    }

    fn write(self: *InternalModeController, w: *std.Io.Writer, status: u16, reason: []const u8, drained: ?bool, s: Snapshot) !void {
        try w.print("{{\"ok\":{},\"reason\":\"{s}\"", .{ status == 200, reason });
        if (drained) |d| try w.print(",\"drained\":{}", .{d});
        try w.print(",\"mode\":\"{s}\",\"group\":", .{@tagName(s.mode)});
        if (s.group) |g| try w.print("\"{s}\"", .{@tagName(g)}) else try w.writeAll("null");
        try w.print(",\"size\":{d},\"n\":{d},\"high_water\":{d},\"state\":\"{s}\",\"role\":\"{s}\",\"peers\":{d},\"progress\":", .{
            s.size, s.n, s.high_water, @tagName(s.state), @tagName(s.role), s.peers,
        });
        try writeOptional(w, s.progress);
        try w.print(",\"quarantined\":{},\"admitting\":{},\"in_flight\":{d},\"stalled_ms\":{d},\"failure\":\"{s}\",\"failure_rank\":", .{
            s.quarantined, s.admitting, s.in_flight, s.stalled_ms, @tagName(s.failure),
        });
        try writeOptional(w, s.failure_rank);
        try w.print(",\"clock_ms\":{d},\"room_mib\":", .{self.wall_fn_c(&self.io)});
        var room_val: u64 = 0;
        const room: ?u64 = if (self.cb.roomMib(self.cb.ctx, &room_val)) room_val else null;
        try writeOptional(w, room);
        try w.writeAll(",\"build_id\":");
        var build_len: usize = 0;
        const build_ptr = self.cb.buildId(self.cb.ctx, &build_len);
        const build = build_ptr[0..build_len];
        try std.json.Stringify.encodeJsonString(build[0..@min(build.len, max_build_id)], .{}, w);
        try w.print(",\"cache_rdma\":{}}}", .{self.cache_rdma});
    }
};

/// How long a formation has from `wall_ms`; null for a deadline that is past, too far ahead or out of range.
fn formationWindowMs(deadline_ms: ?i64, wall_ms: i64) ?i64 {
    const ahead = (deadline_ms orelse return default_formation_ms) -| wall_ms;
    return if (ahead > 0 and ahead <= max_deadline_ahead_ms) ahead else null;
}

fn shapeKey(p: Params) u64 {
    var h = std.hash.Wyhash.init(0);
    h.update(&.{p.rank orelse 0xff});
    h.update(p.coordinator orelse "");
    h.update(&.{0});
    h.update(p.ibv_devices orelse "");
    return h.final();
}

fn writeOptional(w: *std.Io.Writer, v: anytype) !void {
    if (v) |x| try w.print("{d}", .{x}) else try w.writeAll("null");
}

fn outcomeName(out: Outcome) []const u8 {
    return switch (out) {
        .ok => |e| @tagName(e),
        .noop => "noop",
        .refused => |r| @tagName(r),
    };
}

pub fn isInternalPath(path: []const u8) bool {
    return std.mem.startsWith(u8, path, prefix);
}

pub fn statusLine(status: u16) []const u8 {
    return switch (status) {
        200 => "200 OK",
        400 => "400 Bad Request",
        401 => "401 Unauthorized",
        404 => "404 Not Found",
        405 => "405 Method Not Allowed",
        409 => "409 Conflict",
        408 => "408 Request Timeout",
        413 => "413 Payload Too Large",
        422 => "422 Unprocessable Entity",
        502 => "502 Bad Gateway",
        503 => "503 Service Unavailable",
        507 => "507 Insufficient Storage",
        else => "500 Internal Server Error",
    };
}

/// The internal key as the controller holds it: the sha256 of the key file's secret, so neither length nor
/// content leaks from a compare. Null for an empty file, which must never authorize an empty bearer.
pub fn digestKey(secret: []const u8) ?[32]u8 {
    const trimmed = std.mem.trim(u8, secret, " \t\r\n");
    if (trimmed.len == 0) return null;
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(trimmed, &d, .{});
    return d;
}

pub fn authorized(key: [32]u8, authorization: ?[]const u8) bool {
    const header = authorization orelse return false;
    const bearer = "Bearer ";
    if (header.len <= bearer.len or !std.ascii.eqlIgnoreCase(header[0..bearer.len], bearer)) return false;
    const presented = digestKey(header[bearer.len..]) orelse return false;
    return std.crypto.timing_safe.eql([32]u8, presented, key);
}

/// Validates a `host:port` coordinator supplied over HTTP: must be a numeric IPv4
/// loopback (`127/8`), RFC 1918 private (`10/8`, `172.16/12`, `192.168/16`), or
/// link-local (`169.254/16`) address with a non-zero port. Rejects `0.0.0.0`,
/// broadcast, multicast, and public routable IPs.
pub fn validCoordinator(addr: []const u8) bool {
    const colon = std.mem.lastIndexOfScalar(u8, addr, ':') orelse return false;
    const host = addr[0..colon];
    const port_str = addr[colon + 1 ..];
    if (port_str.len == 0 or port_str.len > 5) return false;
    for (port_str) |ch| if (ch < '0' or ch > '9') return false;
    const port = std.fmt.parseInt(u16, port_str, 10) catch return false;
    if (port == 0) return false;
    var octets: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, host, '.');
    for (&octets) |*o| {
        const part = it.next() orelse return false;
        if (part.len == 0 or part.len > 3) return false;
        for (part) |ch| if (ch < '0' or ch > '9') return false;
        o.* = std.fmt.parseInt(u8, part, 10) catch return false;
    }
    if (it.next() != null) return false;
    const is_loopback = octets[0] == 127;
    const is_private = octets[0] == 10 or
        (octets[0] == 172 and octets[1] >= 16 and octets[1] <= 31) or
        (octets[0] == 192 and octets[1] == 168);
    const is_link_local = octets[0] == 169 and octets[1] == 254;
    return is_loopback or is_private or is_link_local;
}

fn plain(buf: []u8, status: u16, msg: []const u8) Response {
    return .{ .status = status, .body = std.fmt.bufPrint(buf, "{{\"ok\":false,\"error\":\"{s}\"}}", .{msg}) catch "{}" };
}

/// `tp4` is the two-state router's name for `form` of the four-box group.
const Verb = enum {
    drain,
    tp4,
    form,
    join,
    tp1,
    abort,

    fn cmd(v: Verb) Cmd {
        return switch (v) {
            .drain => .drain,
            .tp4, .form => .form,
            .join => .join,
            .tp1 => .tp1,
            .abort => .abort,
        };
    }
};

const Parsed = union(enum) { ok: Params, bad: []const u8 };

fn parseParams(verb: Verb, body: []const u8, arena: std.mem.Allocator) Parsed {
    const needs_n: Parsed = .{ .bad = "body needs a positive integer n" };
    if (body.len == 0) return needs_n;
    if (body.len > max_body) return .{ .bad = "body too large" };
    const root = std.json.parseFromSliceLeaky(std.json.Value, arena, body, .{}) catch return needs_n;
    if (root != .object) return needs_n;
    const obj = root.object;
    const n = obj.get("n") orelse return needs_n;
    if (n != .integer or n.integer <= 0) return needs_n;
    var p: Params = .{ .n = std.math.cast(u64, n.integer) orelse return needs_n };
    if (obj.get("deadline_ms")) |d| {
        if (d != .integer) return .{ .bad = "deadline_ms must be an integer" };
        p.deadline_ms = d.integer;
    }
    if (obj.get("wait_ms")) |w| {
        if (w != .integer) return .{ .bad = "wait_ms must be an integer" };
        p.wait_ms = std.math.clamp(w.integer, 0, max_drain_wait_ms);
    }
    const cmd = verb.cmd();
    if (cmd != .form and cmd != .join) return .{ .ok = p };
    if (parseShape(verb, obj, arena, &p)) |msg| return .{ .bad = msg };
    return .{ .ok = p };
}

/// Fills the group fields of a `form`, `tp4` or `join`; returns what is wrong with them, or null.
fn parseShape(verb: Verb, obj: std.json.ObjectMap, arena: std.mem.Allocator, p: *Params) ?[]const u8 {
    if (obj.get("group")) |g| {
        if (g != .string) return "group must be P12, P34 or T4";
        p.group = std.meta.stringToEnum(Group, g.string) orelse return "group must be P12, P34 or T4";
    } else if (verb == .tp4) p.group = .T4;
    if (obj.get("size")) |s| {
        if (s != .integer or (s.integer != 2 and s.integer != 4)) return "size must be 2 or 4";
        p.size = std.math.cast(u8, s.integer) orelse return "size must be 2 or 4";
    } else if (p.group) |g| p.size = g.size();
    if (p.group) |g| if (g.size() != p.size) return "group and size disagree";
    if (verb == .tp4 and p.size != 4) return "tp4 forms the four-box group";
    const leads = verb != .join;
    if (leads) p.rank = 0;
    if (obj.get("rank")) |r| {
        if (r != .integer or r.integer < 0 or r.integer >= p.size) return "rank is outside the group";
        if (leads != (r.integer == 0)) return "rank 0 forms and the other ranks join";
        p.rank = std.math.cast(u8, r.integer) orelse return "rank is outside the group";
    }
    if (obj.get("coordinator")) |c| {
        if (c != .string or !validCoordinator(c.string)) return "coordinator must be a private, loopback, or link-local ip:port";
        p.coordinator = c.string;
    }
    if (obj.get("ibv_devices")) |d| switch (d) {
        .string => |text| {
            const trimmed = std.mem.trim(u8, text, " \t\r\n");
            if (trimmed.len == 0 or trimmed[0] != '[') return "ibv_devices must be an inline JSON device matrix";
            const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, trimmed, .{}) catch return "ibv_devices must be valid JSON";
            if (parsed != .array) return "ibv_devices must be an inline JSON device matrix";
            p.ibv_devices = trimmed;
        },
        .array => p.ibv_devices = std.json.Stringify.valueAlloc(arena, d, .{}) catch return "ibv_devices is too large",
        else => return "ibv_devices must be an inline JSON device matrix",
    };
    return null;
}
