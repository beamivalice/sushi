//! Pure Sushi-native worker pool for `sushi mcp` (zero subprocess / `omp` / `pi` debt).
//!
//! Manages in-process `native_worker.NativeWorker` instances in a bounded, auto-pruning pool
//! (`MAX_WORKERS = 64`): when the pool is full on `spawn`, the oldest `.exited` worker is
//! automatically evicted and released (via intrusive refcounting so concurrent readers/waiters
//! never experience use-after-free) before rejecting with `error.TooManyWorkers`.
//!
//! Lock hierarchy (strictly acyclic DAG):
//!   `WorkerPool.mu` -> `NativeWorker.mailbox_mu` -> `Telemetry.mu` (leaf)
//! Thread joins, HTTP I/O, and worker destruction (`release()` -> `deinit()`) NEVER run while
//! holding `WorkerPool.mu`.
const std = @import("std");
const json_text = @import("../text/json_text.zig");
const repl_tools = @import("../repl_tools.zig");
const mcp_board = @import("board.zig");
const mcp_http = @import("http_client.zig");
const native_worker = @import("native_worker.zig");
const worker_log = @import("worker_log.zig");

pub const MAX_WORKERS: usize = 64;
pub const MAX_WAIT_MS: u64 = 30_000;
pub const MAX_RECENT_EVENTS: usize = native_worker.MAX_RECENT_EVENTS;
pub const MAX_TURNS_TOPUP_LIMIT: u64 = native_worker.MAX_TURNS_TOPUP_LIMIT;

pub const WorkerState = native_worker.WorkerState;
pub const DeliveryMode = native_worker.DeliveryMode;
pub const BoardHooks = native_worker.BoardHooks;
pub const UnreadInfo = native_worker.UnreadInfo;
pub const SamplingParams = native_worker.SamplingParams;
pub const TurnBudgetUpdate = native_worker.TurnBudgetUpdate;

/// Validates a human-friendly worker name: `1..=32` lowercase ASCII bytes (`[a-z0-9][a-z0-9_-]*`)
/// and never a reserved broadcast name (`"all"`, `"only-actives"`, `"only-idlers"`).
/// Reuses `board.isValidSender` directly.
pub fn isValidWorkerName(name: []const u8) bool {
    return mcp_board.isValidSender(name);
}

pub const SpawnRequest = struct {
    prompt: []const u8,
    cwd: ?[]const u8 = null,
    model: ?[]const u8 = null,
    tools: ?[]const u8 = null,
    thinking: ?[]const u8 = null,
    system_prompt: ?[]const u8 = null,
    append_system_prompt: ?[]const u8 = null,
    /// Optional human-friendly worker name (`isValidWorkerName`); defaults to the worker id.
    name: ?[]const u8 = null,
    /// Optional per-worker sampling overrides (all-null = server/model defaults).
    sampling: SamplingParams = .{},
    /// Optional per-burst turn budget (1..`native_worker.MAX_TURNS_LIMIT`); defaults to 96.
    max_turns: ?u64 = null,
};

pub const DeliverySummary = struct {
    steered: usize = 0,
    woken: usize = 0,
    queued: usize = 0,
    failed: usize = 0,
};

const Worker = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    id: []u8,
    name: []u8,
    cwd: []u8,
    model: []u8,
    /// Intrusive refcount (`1` held by `WorkerPool.workers`, incremented under `WorkerPool.mu`
    /// for every active caller handle so auto-pruning an `.exited` worker is 100% UAF-free).
    refs: std.atomic.Value(usize) = .init(1),
    native: ?*native_worker.NativeWorker = null,
    tel: native_worker.Telemetry,

    fn retain(self: *Worker) void {
        _ = self.refs.fetchAdd(1, .monotonic);
    }

    pub fn release(self: *Worker) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            self.deinit();
        }
    }

    fn terminateAndJoin(self: *Worker) void {
        if (self.native) |nw| nw.terminateAndJoin();
    }

    fn deinit(self: *Worker) void {
        const a = self.allocator;
        if (self.native) |nw| {
            nw.deinit();
            self.native = null;
        }
        a.free(self.id);
        a.free(self.name);
        a.free(self.cwd);
        a.free(self.model);
        self.tel.deinit();
        a.destroy(self);
    }
};

pub const WorkerPool = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    sushi_url: []const u8,
    root: []const u8,
    api_key: ?[]const u8,
    /// Bounded worker capacity (defaults to `MAX_WORKERS`; overridable in unit tests).
    max_workers: usize = MAX_WORKERS,

    mu: std.Io.Mutex = .init,
    next_id: u64 = 0,
    /// Atomic so `status(wid, wait_ms)` observes shutdown without taking `WorkerPool.mu` under `w.tel.mu`.
    shutting_down: std.atomic.Value(bool) = .init(false),
    workers: std.ArrayList(*Worker) = .empty,
    /// Optional in-process board hooks attached to spawned native workers (guarded by `mu`).
    board_hooks: ?BoardHooks = null,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        sushi_url: []const u8,
        root: []const u8,
        api_key: ?[]const u8,
    ) WorkerPool {
        return .{
            .allocator = allocator,
            .io = io,
            .sushi_url = sushi_url,
            .root = root,
            .api_key = api_key,
        };
    }

    /// Attaches (or clears) in-process message-board hooks for future native workers.
    pub fn setBoardHooks(self: *WorkerPool, hooks: ?BoardHooks) void {
        self.mu.lockUncancelable(self.io);
        self.board_hooks = hooks;
        self.mu.unlock(self.io);
    }

    /// Wakes all `status(wait_ms)` waiters and terminates/joins every worker in the pool.
    /// Never holds `self.mu` while joining worker threads.
    pub fn shutdownAll(self: *WorkerPool) void {
        self.shutting_down.store(true, .release);

        var buf: [MAX_WORKERS]*Worker = undefined;
        var count: usize = 0;

        self.mu.lockUncancelable(self.io);
        const cap = @min(self.workers.items.len, MAX_WORKERS);
        for (self.workers.items[0..cap]) |w| {
            w.retain();
            buf[count] = w;
            count += 1;
        }
        self.mu.unlock(self.io);

        for (buf[0..count]) |w| {
            w.tel.mu.lockUncancelable(self.io);
            w.tel.cv.broadcast(self.io);
            w.tel.mu.unlock(self.io);
        }
        for (buf[0..count]) |w| {
            w.terminateAndJoin();
            w.release();
        }
    }

    pub fn deinit(self: *WorkerPool) void {
        self.shutdownAll();
        self.mu.lockUncancelable(self.io);
        var list = self.workers;
        self.workers = .empty;
        self.mu.unlock(self.io);

        for (list.items) |w| w.release();
        list.deinit(self.allocator);
    }

    /// Caller holds `self.mu`. Returns true if `wid` or `worker_name` collides with any
    /// existing worker's immutable `id` (even exited) or any live worker's `name`.
    fn hasIdentityCollisionLocked(self: *WorkerPool, wid: []const u8, worker_name: []const u8) bool {
        for (self.workers.items) |w| {
            if (std.mem.eql(u8, w.id, wid) or std.mem.eql(u8, w.id, worker_name)) return true;
            w.tel.mu.lockUncancelable(self.io);
            const live = w.tel.state != .exited;
            w.tel.mu.unlock(self.io);
            if (live and (std.mem.eql(u8, w.name, worker_name) or std.mem.eql(u8, w.name, wid))) {
                return true;
            }
        }
        return false;
    }

    /// Caller holds `self.mu`. Returns true if at least one `.exited` worker can be pruned.
    fn hasExitedWorkerLocked(self: *WorkerPool) bool {
        for (self.workers.items) |w| {
            w.tel.mu.lockUncancelable(self.io);
            const exited = w.tel.state == .exited;
            w.tel.mu.unlock(self.io);
            if (exited) return true;
        }
        return false;
    }

    /// Caller holds `self.mu`. Removes and returns the oldest `.exited` worker (transferring
    /// the pool's reference to the caller, who MUST call `release()` AFTER unlocking `self.mu`).
    fn pruneOldestExitedLocked(self: *WorkerPool) ?*Worker {
        for (self.workers.items, 0..) |w, idx| {
            w.tel.mu.lockUncancelable(self.io);
            const exited = w.tel.state == .exited;
            w.tel.mu.unlock(self.io);
            if (exited) {
                return self.workers.orderedRemove(idx);
            }
        }
        return null;
    }

    /// Resolves a worker by `id` OR human-friendly `name`: exact `w.id` always wins, then live
    /// `w.name`, then the most recently spawned exited worker matching `w.name`.
    /// Returns a retained `*Worker` handle; caller MUST `defer w.release()`.
    pub fn findWorker(self: *WorkerPool, id_or_name: []const u8) ?*Worker {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        var live_name_match: ?*Worker = null;
        var exited_name_match: ?*Worker = null;
        for (self.workers.items) |w| {
            if (std.mem.eql(u8, w.id, id_or_name)) {
                w.retain();
                return w;
            }
            if (!std.mem.eql(u8, w.name, id_or_name)) continue;
            w.tel.mu.lockUncancelable(self.io);
            const live = w.tel.state != .exited;
            w.tel.mu.unlock(self.io);
            if (live) {
                live_name_match = w;
            } else {
                exited_name_match = w;
            }
        }
        const picked = live_name_match orelse exited_name_match orelse return null;
        picked.retain();
        return picked;
    }

    /// Spawns a native Sushi worker confined to `cwd`, auto-discovering the default model from
    /// `/v1/models` when `req.model` is omitted, and auto-pruning the oldest `.exited` worker
    /// when the pool is at capacity. Returns an owned JSON summary object.
    pub fn spawn(self: *WorkerPool, req: SpawnRequest, cancel_slot: ?*mcp_http.CancelSlot) ![]u8 {
        const a = self.allocator;
        if (req.prompt.len == 0) return error.EmptyPrompt;
        if (req.max_turns) |mt| {
            if (mt < native_worker.MIN_TURNS_PER_BURST or mt > native_worker.MAX_TURNS_LIMIT) return error.InvalidMaxTurns;
        }

        const req_name: ?[]const u8 = if (req.name) |n| (if (n.len > 0) n else null) else null;
        if (req_name) |n| if (!isValidWorkerName(n)) return error.InvalidWorkerName;

        var wid_owned: ?[]u8 = null;
        errdefer if (wid_owned) |p| a.free(p);
        var worker_name_owned: ?[]u8 = null;
        errdefer if (worker_name_owned) |p| a.free(p);
        var board_hooks_snapshot: ?BoardHooks = null;

        // 1. Pre-check capacity, shutdown, and name collisions; reserve monotonic worker id.
        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);

            if (self.shutting_down.load(.acquire)) return error.ShuttingDown;
            if (req_name) |n| {
                for (self.workers.items) |w| {
                    if (std.mem.eql(u8, w.id, n)) return error.DuplicateWorkerName;
                    w.tel.mu.lockUncancelable(self.io);
                    const live = w.tel.state != .exited;
                    w.tel.mu.unlock(self.io);
                    if (live and std.mem.eql(u8, w.name, n)) return error.DuplicateWorkerName;
                }
            }
            if (self.workers.items.len >= self.max_workers and !self.hasExitedWorkerLocked()) {
                return error.TooManyWorkers;
            }

            var id_buf: [32]u8 = undefined;
            const wid_slice = while (true) {
                self.next_id += 1;
                const cand = std.fmt.bufPrint(&id_buf, "w{d}", .{self.next_id}) catch unreachable;
                var clash = false;
                for (self.workers.items) |w| {
                    if (std.mem.eql(u8, w.id, cand) or std.mem.eql(u8, w.name, cand)) {
                        clash = true;
                        break;
                    }
                }
                if (!clash) break cand;
            };
            wid_owned = try a.dupe(u8, wid_slice);
            worker_name_owned = try a.dupe(u8, req_name orelse wid_owned.?);
            board_hooks_snapshot = self.board_hooks;
        }

        // 2. Confine `cwd` under workspace `self.root` and verify it is an existing directory.
        var confined_cwd_owned: ?[]u8 = if (req.cwd) |raw_cwd| blk: {
            switch (try repl_tools.confinePath(a, self.io, self.root, raw_cwd)) {
                .ok => |p| break :blk p,
                .refused => return error.CwdOutsideWorkspace,
            }
        } else try a.dupe(u8, self.root);
        errdefer if (confined_cwd_owned) |p| a.free(p);
        {
            var dir = std.Io.Dir.openDirAbsolute(self.io, confined_cwd_owned.?, .{}) catch return error.CwdNotDirectory;
            dir.close(self.io);
        }

        // 3. Resolve model (skip `/v1/models` round-trip when caller supplied an explicit model).
        if (cancel_slot) |cs| if (cs.isCancelled(self.io)) return error.Cancelled;
        var chosen_model_owned: ?[]u8 = if (req.model) |m| (if (m.len > 0)
            try a.dupe(u8, m)
        else
            discoverDefaultModel(a, self.io, self.sushi_url, self.api_key, cancel_slot) orelse try a.dupe(u8, "default")) else discoverDefaultModel(a, self.io, self.sushi_url, self.api_key, cancel_slot) orelse try a.dupe(u8, "default");
        errdefer if (chosen_model_owned) |p| a.free(p);
        if (cancel_slot) |cs| if (cs.isCancelled(self.io)) return error.Cancelled;

        // 4. Construct worker and its `NativeWorker` state WITHOUT touching the filesystem (`.jsonl` log)
        //    or launching the OS thread yet. If atomic registration in step 5 rejects this spawn,
        //    `errdefer worker.deinit()` frees everything with zero external side effects.
        const worker = try a.create(Worker);
        worker.* = .{
            .allocator = a,
            .io = self.io,
            .id = wid_owned.?,
            .name = worker_name_owned.?,
            .cwd = confined_cwd_owned.?,
            .model = chosen_model_owned.?,
            .tel = .{
                .allocator = a,
                .io = self.io,
                .last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds(),
            },
        };
        wid_owned = null;
        worker_name_owned = null;
        confined_cwd_owned = null;
        chosen_model_owned = null;
        var worker_owned: ?*Worker = worker;
        errdefer if (worker_owned) |w| w.deinit();

        worker.native = try native_worker.NativeWorker.create(a, self.io, &worker.tel, .{
            .worker_id = worker.id,
            .worker_name = worker.name,
            .cwd = worker.cwd,
            .model = worker.model,
            .sushi_url = self.sushi_url,
            .api_key = self.api_key,
            .tools = req.tools,
            .thinking = req.thinking,
            .system_prompt = req.system_prompt,
            .append_system_prompt = req.append_system_prompt,
            .initial_prompt = req.prompt,
            .board_hooks = board_hooks_snapshot,
            .sampling = req.sampling,
            .max_turns = req.max_turns orelse native_worker.MAX_TURNS_PER_BURST,
        });

        // 5. Register atomically under `self.mu`, auto-pruning the oldest `.exited` worker if full.
        //    `pruned` is released AFTER `self.mu` unlocks so thread joins/frees never run under `self.mu`.
        var pruned: ?*Worker = null;
        defer if (pruned) |p| p.release();
        var retained: ?*Worker = null;
        defer if (retained) |w| w.release();

        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);

            if (self.shutting_down.load(.acquire)) return error.ShuttingDown;
            if (self.hasIdentityCollisionLocked(worker.id, worker.name)) {
                return error.DuplicateWorkerName;
            }
            if (self.workers.items.len >= self.max_workers) {
                if (!self.hasExitedWorkerLocked()) return error.TooManyWorkers;
                pruned = self.pruneOldestExitedLocked() orelse return error.TooManyWorkers;
                self.workers.appendAssumeCapacity(worker);
            } else {
                try self.workers.ensureUnusedCapacity(a, 1);
                self.workers.appendAssumeCapacity(worker);
            }
            worker.retain();
            retained = worker;
            worker_owned = null;
        }

        const w = retained.?;

        // 6. Launch the OS thread and initialize the `.jsonl` log ONLY AFTER atomic registration succeeded.
        //    On failure (`Thread.spawn` failure or concurrent shutdown/abort), unlink from `self.workers`
        //    and wake any concurrent `status()` waiter so no ghost worker remains in the pool.
        w.native.?.launch(req.prompt) catch |err| {
            var unlinked: ?*Worker = null;
            {
                self.mu.lockUncancelable(self.io);
                defer self.mu.unlock(self.io);
                for (self.workers.items, 0..) |item, idx| {
                    if (item == w) {
                        unlinked = self.workers.orderedRemove(idx);
                        break;
                    }
                }
            }
            w.terminateAndJoin();
            if (unlinked) |u| u.release();
            return err;
        };

        return std.fmt.allocPrint(
            a,
            "{{\"worker_id\":{f},\"name\":{f},\"flavor\":\"sushi\",\"cwd\":{f},\"model\":{f},\"state\":\"running\",\"command_id\":\"prompt-1\"}}",
            .{
                json_text.Str{ .s = w.id },
                json_text.Str{ .s = w.name },
                json_text.Str{ .s = w.cwd },
                json_text.Str{ .s = w.model },
            },
        );
    }

    /// Sends a steering message to a worker. When `interrupt` is `true` and the worker is
    /// currently `.running`, soft-aborts the active SSE stream / tool immediately and waits
    /// at 0% CPU for the turn to unwind before injecting the new steer message.
    pub fn steer(self: *WorkerPool, worker_id: []const u8, message: []const u8, interrupt: bool) ![]u8 {
        if (message.len == 0) return error.EmptyMessage;
        const w = self.findWorker(worker_id) orelse return error.WorkerNotFound;
        defer w.release();
        const nw = w.native orelse return error.WorkerNotRunning;

        var interrupted = false;
        if (interrupt) {
            w.tel.mu.lockUncancelable(self.io);
            const st = w.tel.state;
            w.tel.mu.unlock(self.io);
            if (st == .exited) return error.WorkerNotRunning;
            if (st == .running) {
                const ab_id = try nw.softAbort();
                self.allocator.free(ab_id);
                interrupted = true;

                // Wait for the aborted turn to settle so a still-draining `abort_requested` flag
                // cannot swallow the newly injected steer message.
                const deadline_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds() +
                    @as(i96, 2_000) * std.time.ns_per_ms;
                w.tel.mu.lockUncancelable(self.io);
                while (w.tel.state == .running and !self.shutting_down.load(.acquire)) {
                    const now_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds();
                    if (now_ns >= deadline_ns) break;
                    const rem_ns = deadline_ns - now_ns;
                    const rem_ms: i64 = @intCast(@max(@as(i96, 1), @divTrunc(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms)));
                    w.tel.cv.waitTimeout(self.io, &w.tel.mu, .{
                        .duration = .{ .raw = .fromMilliseconds(rem_ms), .clock = .awake },
                    }) catch {};
                }
                const after_st = w.tel.state;
                w.tel.mu.unlock(self.io);
                if (self.shutting_down.load(.acquire)) return error.ShuttingDown;
                if (after_st == .exited) return error.WorkerNotRunning;
            }
        } else {
            w.tel.mu.lockUncancelable(self.io);
            const exited = w.tel.state == .exited;
            w.tel.mu.unlock(self.io);
            if (exited) return error.WorkerNotRunning;
        }

        const cmd_id = try nw.steer(message);
        defer self.allocator.free(cmd_id);
        return std.fmt.allocPrint(
            self.allocator,
            "{{\"worker_id\":{f},\"name\":{f},\"command\":\"steer\",\"command_id\":{f},\"interrupted\":{s},\"sent\":true}}",
            .{
                json_text.Str{ .s = w.id },
                json_text.Str{ .s = w.name },
                json_text.Str{ .s = cmd_id },
                if (interrupted) "true" else "false",
            },
        );
    }

    pub fn followUp(self: *WorkerPool, worker_id: []const u8, message: []const u8) ![]u8 {
        if (message.len == 0) return error.EmptyMessage;
        const w = self.findWorker(worker_id) orelse return error.WorkerNotFound;
        defer w.release();
        const nw = w.native orelse return error.WorkerNotRunning;

        w.tel.mu.lockUncancelable(self.io);
        const exited = w.tel.state == .exited;
        w.tel.mu.unlock(self.io);
        if (exited) return error.WorkerNotRunning;

        const cmd_id = try nw.followUp(message);
        defer self.allocator.free(cmd_id);
        return std.fmt.allocPrint(
            self.allocator,
            "{{\"worker_id\":{f},\"name\":{f},\"command\":\"follow_up\",\"command_id\":{f},\"sent\":true}}",
            .{ json_text.Str{ .s = w.id }, json_text.Str{ .s = w.name }, json_text.Str{ .s = cmd_id } },
        );
    }

    /// Delivers a centralized board `@mention` to matching live workers according to `mode`:
    /// - `.auto` / `.steer`: steer running workers, wake idle/errored workers.
    /// - `.follow_up`: queue follow-up on running workers, wake idle/errored workers.
    /// - `.none`: skip all delivery.
    ///
    /// Audience: `@all` (`mention_all`) reaches every live worker, `@only-actives`
    /// only `.running` ones, and `@only-idlers` only idle/errored ones (state read
    /// once under `tel.mu` during the scan as a fast-path pre-filter, then enforced
    /// atomically under `mailbox_mu -> tel.mu` in `deliverBoardMessageWithSeqFiltered`).
    /// An explicit `@name` in `targets` always delivers regardless of state; the sender
    /// is always skipped.
    pub fn deliverBoardNotificationWithMode(
        self: *WorkerPool,
        sender: []const u8,
        seq: u64,
        clear_gen: u64,
        text: []const u8,
        targets: []const []const u8,
        mention_all: bool,
        mention_only_actives: bool,
        mention_only_idlers: bool,
        mode: DeliveryMode,
    ) DeliverySummary {
        var summary: DeliverySummary = .{};
        if (mode == .none) return summary;

        const MatchedWorker = struct {
            w: *Worker,
            filter: native_worker.NativeWorker.StateFilter,
        };
        var matched: [MAX_WORKERS]MatchedWorker = undefined;
        var matched_len: usize = 0;

        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            if (self.shutting_down.load(.acquire)) return summary;
            for (self.workers.items) |w| {
                if (matched_len >= MAX_WORKERS) break;
                w.tel.mu.lockUncancelable(self.io);
                const st = w.tel.state;
                w.tel.mu.unlock(self.io);
                if (st == .exited) continue;
                // Never echo a board notification back to its author.
                if (std.mem.eql(u8, w.name, sender) or std.mem.eql(u8, w.id, sender)) continue;

                // Always inspect explicit `@name` targets even when a state-filtered
                // group broadcast is also present so an explicitly named worker gets
                // `.any` and still receives delivery if its state changes mid-flight.
                var explicit_target = false;
                for (targets) |t| {
                    if (std.mem.eql(u8, t, w.name) or std.mem.eql(u8, t, w.id)) {
                        explicit_target = true;
                        break;
                    }
                }

                const filter: native_worker.NativeWorker.StateFilter = if (explicit_target or mention_all or (mention_only_actives and mention_only_idlers))
                    .any
                else if (mention_only_actives) blk: {
                    if (st != .running) continue;
                    break :blk .only_running;
                } else if (mention_only_idlers) blk: {
                    if (st == .running) continue;
                    break :blk .only_idle;
                } else continue;

                w.retain();
                matched[matched_len] = .{ .w = w, .filter = filter };
                matched_len += 1;
            }
        }
        defer for (matched[0..matched_len]) |m| m.w.release();

        if (matched_len == 0) return summary;

        const msg = std.fmt.allocPrint(self.allocator, "[Board #{d} from @{s}]\n{s}", .{ seq, sender, text }) catch {
            summary.failed = matched_len;
            return summary;
        };
        defer self.allocator.free(msg);

        for (matched[0..matched_len]) |m| {
            const nw = m.w.native orelse continue;
            if (nw.deliverBoardMessageWithSeqFiltered(seq, clear_gen, msg, mode, m.filter)) |outcome| {
                switch (outcome) {
                    .steered => summary.steered += 1,
                    .woken => summary.woken += 1,
                    .queued => summary.queued += 1,
                    .exited, .skipped => {},
                }
            } else |_| {
                summary.failed += 1;
            }
        }
        return summary;
    }

    pub fn abort(self: *WorkerPool, worker_id: []const u8, terminate: bool) ![]u8 {
        const w = self.findWorker(worker_id) orelse return error.WorkerNotFound;
        defer w.release();
        const nw = w.native orelse return error.WorkerNotRunning;

        if (terminate) {
            nw.terminateAndJoin();
            w.tel.mu.lockUncancelable(self.io);
            const ec = w.tel.exit_code;
            w.tel.mu.unlock(self.io);
            if (ec) |code| {
                return std.fmt.allocPrint(
                    self.allocator,
                    "{{\"worker_id\":{f},\"name\":{f},\"command\":\"abort\",\"terminated\":true,\"state\":\"exited\",\"exit_code\":{d}}}",
                    .{ json_text.Str{ .s = w.id }, json_text.Str{ .s = w.name }, code },
                );
            }
            return std.fmt.allocPrint(
                self.allocator,
                "{{\"worker_id\":{f},\"name\":{f},\"command\":\"abort\",\"terminated\":true,\"state\":\"exited\"}}",
                .{ json_text.Str{ .s = w.id }, json_text.Str{ .s = w.name } },
            );
        }

        const cmd_id = try nw.softAbort();
        defer self.allocator.free(cmd_id);
        return std.fmt.allocPrint(
            self.allocator,
            "{{\"worker_id\":{f},\"name\":{f},\"command\":\"abort\",\"command_id\":{f},\"terminated\":false,\"sent\":true}}",
            .{ json_text.Str{ .s = w.id }, json_text.Str{ .s = w.name }, json_text.Str{ .s = cmd_id } },
        );
    }

    /// Live non-interrupting turn-budget adjustment (`delta` or explicit `max_turns` in `1..=512`,
    /// with optional `resume_if_idle`) looked up by worker `id` OR `name`.
    pub fn updateTurnBudget(self: *WorkerPool, worker_id: []const u8, opts: TurnBudgetUpdate) ![]u8 {
        try native_worker.validateTurnBudgetUpdate(opts);
        if (worker_id.len == 0) return error.WorkerNotFound;
        const w = self.findWorker(worker_id) orelse return error.WorkerNotFound;
        defer w.release();
        const nw = w.native orelse return error.WorkerNotRunning;

        const res = try nw.updateTurnBudget(opts);
        return std.fmt.allocPrint(
            self.allocator,
            "{{\"worker_id\":{f},\"name\":{f},\"state\":{f},\"burst_turns\":{d},\"turn_budget\":{d},\"max_turns\":{d},\"turns\":{d},\"resumed\":{s}}}",
            .{
                json_text.Str{ .s = w.id },
                json_text.Str{ .s = w.name },
                json_text.Str{ .s = res.state.name() },
                res.burst_turns,
                res.turn_budget,
                res.max_turns,
                res.turns,
                if (res.resumed) "true" else "false",
            },
        );
    }

    /// Formats list status (`worker_id_opt == null` or empty) or single-worker status.
    /// When `wait_ms > 0` on a single worker, sleeps at 0% CPU on `w.tel.cv` with `CancelSlot.bindWake`.
    pub fn status(
        self: *WorkerPool,
        worker_id_opt: ?[]const u8,
        wait_ms_raw: u64,
        max_events_raw: usize,
        cancel_slot: ?*mcp_http.CancelSlot,
    ) ![]u8 {
        const a = self.allocator;
        const max_events = @max(@as(usize, 1), @min(max_events_raw, MAX_RECENT_EVENTS));

        if (worker_id_opt == null or worker_id_opt.?.len == 0) {
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(a);
            try out.appendSlice(a, "{\"workers\":[");
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            for (self.workers.items, 0..) |w, idx| {
                if (idx > 0) try out.append(a, ',');
                try self.appendWorkerStatusJson(a, &out, w, false, max_events);
            }
            try out.appendSlice(a, "]}");
            return out.toOwnedSlice(a);
        }

        const w = self.findWorker(worker_id_opt.?) orelse return error.WorkerNotFound;
        defer w.release();

        const wait_ms = @min(wait_ms_raw, MAX_WAIT_MS);
        if (wait_ms > 0) {
            const deadline_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds() +
                @as(i96, @intCast(wait_ms)) * std.time.ns_per_ms;

            // Bind `cancel_slot` to `w.tel.cv` so cancellation wakes immediately at 0% CPU.
            const wake_bound = if (cancel_slot) |cs| cs.bindWake(self.io, &w.tel.mu, &w.tel.cv) else true;
            defer if (cancel_slot) |cs| cs.clearWake(self.io);

            if (wake_bound) {
                w.tel.mu.lockUncancelable(self.io);
                while (w.tel.state == .running) {
                    if (cancel_slot) |cs| if (cs.isCancelled(self.io)) break;
                    if (self.shutting_down.load(.acquire)) break;
                    const now_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds();
                    if (now_ns >= deadline_ns) break;
                    const rem_ns = deadline_ns - now_ns;
                    const rem_ms: i64 = @intCast(@max(@as(i96, 1), @divTrunc(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms)));
                    w.tel.cv.waitTimeout(self.io, &w.tel.mu, .{
                        .duration = .{ .raw = .fromMilliseconds(rem_ms), .clock = .awake },
                    }) catch {};
                }
                w.tel.mu.unlock(self.io);
            }
        }

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try self.appendWorkerStatusJson(a, &out, w, true, max_events);
        return out.toOwnedSlice(a);
    }

    /// Formats a worker's JSON status (summary for list view, or full detail when `include_details` is true).
    /// Acquires `nw.mailbox_mu` -> `w.tel.mu` in canonical lock order.
    fn appendWorkerStatusJson(
        self: *WorkerPool,
        a: std.mem.Allocator,
        out: *std.ArrayList(u8),
        w: *Worker,
        include_details: bool,
        max_events: usize,
    ) !void {
        var queued_steers: usize = 0;
        var queued_follow_ups: usize = 0;
        if (w.native) |nw| nw.mailbox_mu.lockUncancelable(self.io);
        defer if (w.native) |nw| nw.mailbox_mu.unlock(self.io);
        if (w.native) |nw| {
            queued_steers = nw.steer_queue.items.len;
            queued_follow_ups = nw.follow_up_queue.items.len;
        }

        w.tel.mu.lockUncancelable(self.io);
        defer w.tel.mu.unlock(self.io);

        try out.print(
            a,
            "{{\"worker_id\":{f},\"name\":{f},\"flavor\":\"sushi\"",
            .{ json_text.Str{ .s = w.id }, json_text.Str{ .s = w.name } },
        );
        if (include_details) {
            try out.print(a, ",\"cwd\":{f},\"model\":{f}", .{
                json_text.Str{ .s = w.cwd },
                json_text.Str{ .s = w.model },
            });
        }
        try out.print(
            a,
            ",\"state\":{f},\"turns\":{d},\"burst_turns\":{d},\"turn_budget\":{d},\"max_turns\":{d},\"tool_calls\":{d},\"thinking_chars\":{d},\"streaming_chars\":{d},\"last_event_ms\":{d},\"queued_steers\":{d},\"queued_follow_ups\":{d}",
            .{
                json_text.Str{ .s = w.tel.state.name() },
                w.tel.turns,
                w.tel.burst_turns,
                w.tel.turn_budget,
                w.tel.max_turns,
                w.tel.tool_calls,
                w.tel.thinking_chars,
                w.tel.stream_text_buf.items.len,
                w.tel.last_event_ms,
                queued_steers,
                queued_follow_ups,
            },
        );
        if (w.tel.active_tool) |at| {
            try out.print(a, ",\"active_tool\":{f}", .{json_text.Str{ .s = at }});
        }
        if (w.tel.last_error) |le| {
            try out.print(a, ",\"last_error\":{f}", .{json_text.Str{ .s = le }});
        }
        if (w.tel.prompt_tokens > 0 or w.tel.completion_tokens > 0 or w.tel.cached_tokens > 0) {
            try out.print(a, ",\"prompt_tokens\":{d},\"completion_tokens\":{d},\"cached_tokens\":{d}", .{
                w.tel.prompt_tokens,
                w.tel.completion_tokens,
                w.tel.cached_tokens,
            });
        }
        const think_prev = w.tel.thinkingPreviewLocked();
        if (think_prev.len > 0) {
            try out.print(a, ",\"thinking_preview\":{f}", .{json_text.Str{ .s = think_prev }});
        }
        if (w.tel.logPath()) |lp| {
            // Expose only the basename: never leak the absolute `$HOME/.sushi/logs/...` path to clients.
            try out.print(a, ",\"log_path\":{f}", .{json_text.Str{ .s = std.fs.path.basename(lp) }});
        }
        if (w.tel.state == .exited or include_details) {
            if (w.tel.exit_code) |ec| {
                try out.print(a, ",\"exit_code\":{d}", .{ec});
            }
        }
        if (include_details) {
            try out.print(
                a,
                ",\"aborted\":{s},\"streaming_text\":{f},\"latest_assistant_text\":{f},\"recent_events\":[",
                .{
                    if (w.tel.aborted) "true" else "false",
                    json_text.Str{ .s = w.tel.stream_text_buf.items },
                    json_text.Str{ .s = w.tel.latest_assistant_text.items },
                },
            );
            const start_idx = if (w.tel.recent_events.items.len > max_events)
                w.tel.recent_events.items.len - max_events
            else
                0;
            for (w.tel.recent_events.items[start_idx..], 0..) |ev, i| {
                if (i > 0) try out.append(a, ',');
                try out.appendSlice(a, ev);
            }
            try out.append(a, ']');
        }
        try out.append(a, '}');
    }

    /// Queries a worker's categorized action + thinking log (and live turn streaming snapshot)
    /// by worker `id` OR `name`.
    pub fn workerLog(
        self: *WorkerPool,
        allocator: std.mem.Allocator,
        worker_id_or_name: []const u8,
        category_opt: ?[]const u8,
        since: u64,
        limit_opt: ?usize,
    ) ![]u8 {
        const category = try worker_log.parseCategoryFilter(category_opt);
        const w = self.findWorker(worker_id_or_name) orelse return error.WorkerNotFound;
        defer w.release();
        const limit = limit_opt orelse worker_log.DEFAULT_QUERY_LIMIT;

        // Snapshot live stream & session telemetry under `w.tel.mu`, then release BEFORE locking `WorkerLog.mu`.
        var state_name: []const u8 = "running";
        var turns: u64 = 0;
        var tool_calls: u64 = 0;
        var prompt_tokens: u64 = 0;
        var completion_tokens: u64 = 0;
        var cached_tokens: u64 = 0;
        var thinking_chars: usize = 0;
        var streaming_chars: usize = 0;
        var live_thinking: []u8 = &.{};
        defer if (live_thinking.len > 0) allocator.free(live_thinking);
        var live_assistant: []u8 = &.{};
        defer if (live_assistant.len > 0) allocator.free(live_assistant);
        var active_tool_copy: ?[]u8 = null;
        defer if (active_tool_copy) |s| allocator.free(s);
        var active_tool_args_copy: ?[]u8 = null;
        defer if (active_tool_args_copy) |s| allocator.free(s);

        w.tel.mu.lockUncancelable(self.io);
        state_name = w.tel.state.name();
        turns = w.tel.turns;
        tool_calls = w.tel.tool_calls;
        prompt_tokens = w.tel.prompt_tokens;
        completion_tokens = w.tel.completion_tokens;
        cached_tokens = w.tel.cached_tokens;
        thinking_chars = w.tel.thinking_chars;
        streaming_chars = w.tel.stream_text_buf.items.len;
        const lt_slice = w.tel.liveThinkingTextLocked();
        if (lt_slice.len > 0) {
            live_thinking = allocator.dupe(u8, lt_slice) catch &.{};
        }
        const la_slice = w.tel.liveAssistantTextLocked();
        if (la_slice.len > 0) {
            live_assistant = allocator.dupe(u8, la_slice) catch &.{};
        }
        if (w.tel.active_tool) |at| {
            active_tool_copy = allocator.dupe(u8, at) catch null;
        }
        if (w.tel.active_tool_args) |ata| {
            active_tool_args_copy = allocator.dupe(u8, ata) catch null;
        }
        w.tel.mu.unlock(self.io);

        const snap: worker_log.LiveSnapshot = .{
            .state = state_name,
            .turns = turns,
            .tool_calls = tool_calls,
            .prompt_tokens = prompt_tokens,
            .completion_tokens = completion_tokens,
            .cached_tokens = cached_tokens,
            .thinking_text = live_thinking,
            .thinking_chars = thinking_chars,
            .assistant_text = live_assistant,
            .streaming_chars = streaming_chars,
            .active_tool = active_tool_copy,
            .active_tool_args = active_tool_args_copy,
        };

        if (w.tel.getLog()) |wl| {
            return wl.queryJsonWithLive(allocator, w.id, w.name, category, since, limit, snap);
        }
        var empty_log = worker_log.WorkerLog{ .allocator = allocator, .io = self.io };
        defer empty_log.deinit();
        return empty_log.queryJsonWithLive(allocator, w.id, w.name, category, since, limit, snap);
    }
};

fn discoverDefaultModel(
    allocator: std.mem.Allocator,
    io: std.Io,
    sushi_url: []const u8,
    api_key: ?[]const u8,
    cancel_slot: ?*mcp_http.CancelSlot,
) ?[]u8 {
    const resp = mcp_http.requestWithOptions(
        allocator,
        io,
        sushi_url,
        "GET",
        "/v1/models",
        null,
        "application/json",
        api_key,
        &.{},
        cancel_slot,
        .{ .send_timeout_sec = 2, .recv_timeout_sec = 3, .max_response_bytes = 2 * 1024 * 1024 },
    ) catch return null;
    defer resp.deinit(allocator);
    if (resp.status != 200) return null;
    return parseDefaultModel(allocator, resp.body);
}

/// Picks the first `"loaded": true` model id from `/v1/models`, falling back to the first model id.
pub fn parseDefaultModel(allocator: std.mem.Allocator, body: []const u8) ?[]u8 {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const data = parsed.value.object.get("data") orelse return null;
    if (data != .array) return null;

    var fallback_id: ?[]const u8 = null;
    for (data.array.items) |item| {
        if (item != .object) continue;
        const id_v = item.object.get("id") orelse continue;
        if (id_v != .string or id_v.string.len == 0) continue;
        const loaded = if (item.object.get("loaded")) |v| (v == .bool and v.bool) else false;
        if (loaded) return allocator.dupe(u8, id_v.string) catch null;
        if (fallback_id == null) fallback_id = id_v.string;
    }
    if (fallback_id) |id| return allocator.dupe(u8, id) catch null;
    return null;
}
