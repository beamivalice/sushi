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

    fn release(self: *Worker) void {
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
    fn findWorker(self: *WorkerPool, id_or_name: []const u8) ?*Worker {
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

        // 6. Initialize `.jsonl` log and launch the OS thread ONLY AFTER atomic registration succeeded.
        //    On failure (OOM, `Thread.spawn` failure, or concurrent shutdown/abort), unlink from `self.workers`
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

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;
const posix = std.posix;

const MockSushiServer = struct {
    lfd: posix.socket_t,
    port: u16,
    stop: std.atomic.Value(bool) = .init(false),
    pause_on_marker: ?[]const u8 = null,
    usage_chunk: ?[]const u8 = null,
    paused: std.atomic.Value(bool) = .init(false),
    release_pause: std.atomic.Value(bool) = .init(false),
    hold_models: std.atomic.Value(bool) = .init(false),
    models_requests: std.atomic.Value(usize) = .init(0),
    chat_requests: std.atomic.Value(usize) = .init(0),
    thread: ?std.Thread = null,

    fn start(self: *MockSushiServer) !void {
        const raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (raw < 0) return error.SocketFailed;
        const lfd: posix.socket_t = @intCast(raw);
        errdefer _ = std.c.close(lfd);
        _ = std.c.fcntl(lfd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
        const one: c_int = 1;
        _ = std.c.setsockopt(lfd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
        var addr: posix.sockaddr.in = .{
            .family = posix.AF.INET,
            .port = 0,
            .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
        };
        if (std.c.bind(lfd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) != 0) return error.BindFailed;
        if (std.c.listen(lfd, 16) != 0) return error.ListenFailed;
        var bound: posix.sockaddr.in = undefined;
        var blen: posix.socklen_t = @sizeOf(posix.sockaddr.in);
        if (std.c.getsockname(lfd, @ptrCast(&bound), &blen) != 0) return error.BindFailed;
        self.lfd = lfd;
        self.port = std.mem.bigToNative(u16, bound.port);
        self.thread = try std.Thread.spawn(.{}, run, .{self});
    }

    fn shutdown(self: *MockSushiServer) void {
        self.hold_models.store(false, .release);
        self.release_pause.store(true, .release);
        self.stop.store(true, .release);
        _ = std.c.shutdown(self.lfd, std.c.SHUT.RDWR);
        const wake = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            var wa: posix.sockaddr.in = .{
                .family = posix.AF.INET,
                .port = std.mem.nativeToBig(u16, self.port),
                .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
            };
            _ = std.c.connect(wake, @ptrCast(&wa), @sizeOf(posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        if (self.thread) |th| {
            th.join();
            self.thread = null;
        }
        _ = std.c.close(self.lfd);
    }

    fn sendChunk(cfd: posix.socket_t, data: []const u8) bool {
        var hbuf: [64]u8 = undefined;
        const hdr = std.fmt.bufPrint(&hbuf, "{x}\r\n", .{data.len}) catch return false;
        if (std.c.write(cfd, hdr.ptr, hdr.len) <= 0) return false;
        if (data.len > 0 and std.c.write(cfd, data.ptr, data.len) <= 0) return false;
        if (std.c.write(cfd, "\r\n", 2) <= 0) return false;
        return true;
    }

    fn handleClient(self: *MockSushiServer, cfd: posix.socket_t) void {
        defer _ = std.c.close(cfd);
        const one: c_int = 1;
        _ = std.c.setsockopt(cfd, posix.SOL.SOCKET, posix.SO.NOSIGPIPE, @ptrCast(&one), @sizeOf(c_int));

        var req_buf: [65536]u8 = undefined;
        var total: usize = 0;
        while (total < req_buf.len) {
            const n = std.c.read(cfd, req_buf[total..].ptr, req_buf.len - total);
            if (n <= 0) break;
            total += @intCast(n);
            if (std.mem.indexOf(u8, req_buf[0..total], "\r\n\r\n")) |sep| {
                var cl: usize = 0;
                if (std.ascii.findIgnoreCase(req_buf[0..sep], "content-length:")) |ci| {
                    const rest = req_buf[ci + "content-length:".len .. sep];
                    const eol = std.mem.indexOf(u8, rest, "\r\n") orelse rest.len;
                    cl = std.fmt.parseInt(usize, std.mem.trim(u8, rest[0..eol], " \t"), 10) catch 0;
                }
                if (total >= sep + 4 + cl) break;
            }
        }
        const req = req_buf[0..total];
        if (std.mem.startsWith(u8, req, "GET /v1/models ")) {
            _ = self.models_requests.fetchAdd(1, .acq_rel);
            while (self.hold_models.load(.acquire) and !self.stop.load(.acquire)) {
                var pfd = [_]posix.pollfd{.{ .fd = cfd, .events = posix.POLL.IN, .revents = 0 }};
                _ = std.c.poll(&pfd, 1, 2);
            }
            const body = "{\"data\":[{\"id\":\"cold-model\",\"loaded\":false},{\"id\":\"sushi-loaded-model\",\"loaded\":true}]}";
            var hbuf: [256]u8 = undefined;
            const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len}) catch return;
            _ = std.c.write(cfd, h.ptr, h.len);
            _ = std.c.write(cfd, body.ptr, body.len);
            return;
        }
        if (!std.mem.startsWith(u8, req, "POST /v1/chat/completions ")) return;
        _ = self.chat_requests.fetchAdd(1, .acq_rel);

        const sep = std.mem.indexOf(u8, req, "\r\n\r\n") orelse return;
        const body = req[sep + 4 ..];

        const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        if (std.c.write(cfd, hdr.ptr, hdr.len) <= 0) return;

        // Determine reply based on last user message content.
        if (self.pause_on_marker) |marker| {
            if (std.mem.indexOf(u8, body, marker) != null and std.mem.indexOf(u8, body, "INTERRUPT_TARGET") == null) {
                if (!sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think...\",\"content\":\"turn-2-live\"}}]}\n\n")) return;
                self.paused.store(true, .release);
                while (!self.release_pause.load(.acquire) and !self.stop.load(.acquire)) {
                    var pfd = [_]posix.pollfd{.{ .fd = cfd, .events = posix.POLL.IN, .revents = 0 }};
                    const prc = std.c.poll(&pfd, 1, 10);
                    if (prc > 0 and (pfd[0].revents & (posix.POLL.HUP | posix.POLL.ERR | posix.POLL.IN)) != 0) {
                        var peek: [1]u8 = undefined;
                        if (std.c.recv(cfd, &peek, 1, posix.MSG.PEEK | posix.MSG.DONTWAIT) == 0) return;
                    }
                }
                _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"-done\"}}]}\n\n");
                if (self.usage_chunk) |uc| _ = sendChunk(cfd, uc);
                _ = sendChunk(cfd, "data: [DONE]\n\n");
                _ = sendChunk(cfd, "");
                return;
            }
        }

        const reply = if (std.mem.indexOf(u8, body, "INTERRUPT_TARGET") != null)
            "interrupted-ok"
        else if (std.mem.indexOf(u8, body, "BOARD_PING") != null)
            "board-pong"
        else
            "turn-1-done";

        var chunk_buf: [256]u8 = undefined;
        const delta = std.fmt.bufPrint(&chunk_buf, "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{s}\"}}}}]}}\n\n", .{reply}) catch return;
        _ = sendChunk(cfd, delta);
        if (self.usage_chunk) |uc| _ = sendChunk(cfd, uc);
        _ = sendChunk(cfd, "data: [DONE]\n\n");
        _ = sendChunk(cfd, "");
    }

    fn run(self: *MockSushiServer) void {
        while (!self.stop.load(.acquire)) {
            const cfd_raw = std.c.accept(self.lfd, null, null);
            if (cfd_raw < 0) break;
            if (self.stop.load(.acquire)) {
                _ = std.c.close(cfd_raw);
                break;
            }
            const t = std.Thread.spawn(.{}, handleClient, .{ self, @as(posix.socket_t, @intCast(cfd_raw)) }) catch {
                _ = std.c.close(cfd_raw);
                continue;
            };
            t.detach();
        }
    }
};

test "worker_pool: name validation delegates to board.isValidSender and parseDefaultModel prefers loaded" {
    const a = testing.allocator;

    try testing.expect(isValidWorkerName("alpha"));
    try testing.expect(isValidWorkerName("w1-test_9"));
    try testing.expect(!isValidWorkerName("all"));
    try testing.expect(!isValidWorkerName("only-actives"));
    try testing.expect(!isValidWorkerName("only-idlers"));
    try testing.expect(!isValidWorkerName(""));
    try testing.expect(!isValidWorkerName("Upper"));
    try testing.expect(!isValidWorkerName("-bad"));
    try testing.expect(!isValidWorkerName("bad name"));

    const m1 = parseDefaultModel(a, "{\"data\":[{\"id\":\"cold\",\"loaded\":false},{\"id\":\"hot\",\"loaded\":true}]}").?;
    defer a.free(m1);
    try testing.expectEqualStrings("hot", m1);

    const m2 = parseDefaultModel(a, "{\"data\":[{\"id\":\"first\",\"loaded\":false},{\"id\":\"second\"}]}").?;
    defer a.free(m2);
    try testing.expectEqualStrings("first", m2);

    try testing.expect(parseDefaultModel(a, "{\"data\":[]}") == null);
    try testing.expect(parseDefaultModel(a, "not json") == null);
}

test "worker_pool: spawn, streaming_text separation, queued counters, interrupt steer, and cancel wake" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var log_tmp = testing.tmpDir(.{});
    defer log_tmp.cleanup();
    const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(log_dir);
    var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
    defer env_guard.restore();

    var srv: MockSushiServer = .{
        .lfd = -1,
        .port = 0,
        .pause_on_marker = "PAUSE_TURN_2",
        .usage_chunk = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":15,\"prompt_tokens_details\":{\"cached_tokens\":80}}}\n\n",
    };
    try srv.start();
    defer srv.shutdown();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    var pool = WorkerPool.init(a, io, url, root_real, null);
    defer pool.deinit();

    // Security & input validation guards.
    try testing.expectError(error.EmptyPrompt, pool.spawn(.{ .prompt = "" }, null));
    try testing.expectError(error.InvalidWorkerName, pool.spawn(.{ .prompt = "hi", .name = "all" }, null));
    try testing.expectError(error.InvalidWorkerName, pool.spawn(.{ .prompt = "hi", .name = "BadName" }, null));
    try testing.expectError(error.CwdOutsideWorkspace, pool.spawn(.{ .prompt = "hi", .cwd = "../../etc" }, null));

    // 1. Spawn without `model` -> discovers loaded model; JSON omits `pid` noise.
    const sp = try pool.spawn(.{ .prompt = "hello", .name = "bee" }, null);
    defer a.free(sp);
    var sp_p = try std.json.parseFromSlice(std.json.Value, a, sp, .{});
    defer sp_p.deinit();
    try testing.expectEqualStrings("sushi", sp_p.value.object.get("flavor").?.string);
    try testing.expectEqualStrings("sushi-loaded-model", sp_p.value.object.get("model").?.string);
    try testing.expectEqualStrings("bee", sp_p.value.object.get("name").?.string);
    try testing.expect(sp_p.value.object.get("pid") == null);
    try testing.expect(sp_p.value.object.get("agent") == null);

    // Wait for turn 1 completion.
    const st1 = try pool.status("bee", 3000, 10, null);
    defer a.free(st1);
    var st1_p = try std.json.parseFromSlice(std.json.Value, a, st1, .{});
    defer st1_p.deinit();
    try testing.expectEqualStrings("idle", st1_p.value.object.get("state").?.string);
    try testing.expectEqualStrings("turn-1-done", st1_p.value.object.get("latest_assistant_text").?.string);
    try testing.expectEqualStrings("", st1_p.value.object.get("streaming_text").?.string);
    try testing.expectEqual(@as(i64, 120), st1_p.value.object.get("prompt_tokens").?.integer);
    try testing.expectEqual(@as(i64, 80), st1_p.value.object.get("cached_tokens").?.integer);

    // 2. Turn 2 pauses mid-stream: `streaming_text` surfaces live deltas without hiding turn 1's `latest_assistant_text`.
    const fu = try pool.followUp("bee", "PAUSE_TURN_2");
    defer a.free(fu);
    for (0..200) |_| {
        if (srv.paused.load(.acquire)) break;
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    try testing.expect(srv.paused.load(.acquire));

    // Queue a non-interrupting steer + follow-up while running and verify queued counts in list & single status.
    const st_q = try pool.steer("bee", "queued-steer", false);
    defer a.free(st_q);
    const fu_q = try pool.followUp("bee", "queued-fu");
    defer a.free(fu_q);

    // Wait briefly for stream delta to land in telemetry.
    for (0..100) |_| {
        const probe = try pool.status("bee", 0, 10, null);
        defer a.free(probe);
        if (std.mem.indexOf(u8, probe, "\"turn-2-live\"") != null) break;
        std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
    }

    const st2 = try pool.status("bee", 0, 10, null);
    defer a.free(st2);
    var st2_p = try std.json.parseFromSlice(std.json.Value, a, st2, .{});
    defer st2_p.deinit();
    try testing.expectEqualStrings("running", st2_p.value.object.get("state").?.string);
    try testing.expectEqualStrings("turn-2-live", st2_p.value.object.get("streaming_text").?.string);
    try testing.expectEqualStrings("turn-1-done", st2_p.value.object.get("latest_assistant_text").?.string);
    try testing.expectEqual(@as(i64, 1), st2_p.value.object.get("queued_steers").?.integer);
    try testing.expectEqual(@as(i64, 1), st2_p.value.object.get("queued_follow_ups").?.integer);

    const list_j = try pool.status(null, 0, 10, null);
    defer a.free(list_j);
    var lp = try std.json.parseFromSlice(std.json.Value, a, list_j, .{});
    defer lp.deinit();
    const w0 = lp.value.object.get("workers").?.array.items[0].object;
    try testing.expectEqual(@as(i64, 1), w0.get("queued_steers").?.integer);
    try testing.expectEqual(@as(i64, 1), w0.get("queued_follow_ups").?.integer);
    try testing.expect(w0.get("pid") == null);
    try testing.expect(std.mem.indexOfScalar(u8, w0.get("log_path").?.string, '/') == null);
    try testing.expect(std.mem.indexOfScalar(u8, st2_p.value.object.get("log_path").?.string, '/') == null);

    // Verify `workerLog` returns live streaming snapshot (`live.assistant_text`, `counts`, `entries`, `log_path`).
    try testing.expectError(error.InvalidCategory, pool.workerLog(a, "bee", "bogus", 0, 50));
    try testing.expectError(error.WorkerNotFound, pool.workerLog(a, "missing", null, 0, 50));
    const log_j = try pool.workerLog(a, "bee", null, 0, 50);
    defer a.free(log_j);
    var log_p = try std.json.parseFromSlice(std.json.Value, a, log_j, .{});
    defer log_p.deinit();
    try testing.expectEqualStrings("running", log_p.value.object.get("state").?.string);
    const live_obj = log_p.value.object.get("live").?.object;
    try testing.expectEqualStrings("turn-2-live", live_obj.get("assistant_text").?.string);
    try testing.expect(std.mem.indexOfScalar(u8, log_p.value.object.get("log_path").?.string, '/') == null);
    try testing.expect(log_p.value.object.get("counts").?.object.get("lifecycle").?.integer >= 1);

    // 3. CancelSlot.bindWake wakes a 30s `status(wait_ms)` promptly at 0% CPU.
    {
        var slot: mcp_http.CancelSlot = .{};
        const Canceller = struct {
            s: *mcp_http.CancelSlot,
            io_: std.Io,
            fn run(c: @This()) void {
                std.Io.sleep(c.io_, .fromMilliseconds(25), .awake) catch {};
                c.s.cancel(c.io_);
            }
        };
        const t0 = std.Io.Timestamp.now(io, .awake).toMilliseconds();
        const ct = try std.Thread.spawn(.{}, Canceller.run, .{Canceller{ .s = &slot, .io_ = io }});
        defer ct.join();
        const cancelled_st = try pool.status("bee", 30_000, 10, &slot);
        defer a.free(cancelled_st);
        const elapsed = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0;
        try testing.expect(elapsed < 1_000);
    }

    // 4. `steer(..., interrupt=true)` aborts the stalled turn immediately and executes the new steer!
    const t0_int = std.Io.Timestamp.now(io, .awake).toMilliseconds();
    const int_j = try pool.steer("bee", "INTERRUPT_TARGET", true);
    defer a.free(int_j);
    const int_elapsed = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0_int;
    try testing.expect(int_elapsed < 1_000);
    try testing.expect(std.mem.indexOf(u8, int_j, "\"interrupted\":true") != null);

    const st3 = try pool.status("bee", 3000, 10, null);
    defer a.free(st3);
    var st3_p = try std.json.parseFromSlice(std.json.Value, a, st3, .{});
    defer st3_p.deinit();
    try testing.expectEqualStrings("idle", st3_p.value.object.get("state").?.string);
    try testing.expectEqualStrings("interrupted-ok", st3_p.value.object.get("latest_assistant_text").?.string);
}

test "worker_pool: auto-pruning oldest exited worker at capacity and safe refcounted retention" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var srv: MockSushiServer = .{ .lfd = -1, .port = 0 };
    try srv.start();
    defer srv.shutdown();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    var pool = WorkerPool.init(a, io, url, root_real, null);
    pool.max_workers = 2;
    defer pool.deinit();

    const s1 = try pool.spawn(.{ .prompt = "one", .model = "m", .name = "first" }, null);
    defer a.free(s1);
    const s2 = try pool.spawn(.{ .prompt = "two", .model = "m", .name = "second" }, null);
    defer a.free(s2);

    // Duplicate live name rejected; full live pool returns TooManyWorkers.
    try testing.expectError(error.DuplicateWorkerName, pool.spawn(.{ .prompt = "dup", .model = "m", .name = "first" }, null));
    try testing.expectError(error.TooManyWorkers, pool.spawn(.{ .prompt = "three", .model = "m", .name = "third" }, null));

    // Terminate `first`, hold a retained handle across auto-prune to prove zero UAF.
    const ab1 = try pool.abort("first", true);
    defer a.free(ab1);
    const held_first = pool.findWorker("first") orelse return error.TestUnexpectedResult;
    defer held_first.release();

    // A duplicate-name spawn while at capacity with an exited worker MUST NOT evict `first`!
    try testing.expectError(error.DuplicateWorkerName, pool.spawn(.{ .prompt = "dup", .model = "m", .name = "second" }, null));
    const still_first = try pool.status("first", 0, 10, null);
    defer a.free(still_first);

    // Spawning `third` auto-prunes exited `first` instead of failing with TooManyWorkers!
    const s3 = try pool.spawn(.{ .prompt = "three", .model = "m", .name = "third" }, null);
    defer a.free(s3);

    // `first` was pruned from pool lookups, while `held_first` remains valid until `release()`.
    try testing.expectError(error.WorkerNotFound, pool.status("first", 0, 10, null));
    try testing.expectEqualStrings("first", held_first.name);

    const list_j = try pool.status(null, 0, 10, null);
    defer a.free(list_j);
    var lp = try std.json.parseFromSlice(std.json.Value, a, list_j, .{});
    defer lp.deinit();
    try testing.expectEqual(@as(usize, 2), lp.value.object.get("workers").?.array.items.len);
}

test "worker_pool: deliverBoardNotificationWithMode handles wake, none, self-skip, and mention_all" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var srv: MockSushiServer = .{ .lfd = -1, .port = 0 };
    try srv.start();
    defer srv.shutdown();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    var pool = WorkerPool.init(a, io, url, root_real, null);
    defer pool.deinit();

    const s1 = try pool.spawn(.{ .prompt = "init", .model = "m", .name = "alpha" }, null);
    defer a.free(s1);
    const s2 = try pool.spawn(.{ .prompt = "init", .model = "m", .name = "beta" }, null);
    defer a.free(s2);

    // Wait for both workers to settle to idle.
    const st_a = try pool.status("alpha", 3000, 10, null);
    defer a.free(st_a);
    const st_b = try pool.status("beta", 3000, 10, null);
    defer a.free(st_b);

    // DeliveryMode.none skips all workers.
    const none_res = pool.deliverBoardNotificationWithMode("coordinator", 1, 0, "BOARD_PING", &.{"alpha"}, false, false, false, .none);
    try testing.expectEqual(@as(usize, 0), none_res.woken);
    try testing.expectEqual(@as(usize, 0), none_res.steered);

    // Self-mention is skipped, while broadcast wakes peer only.
    const bc_res = pool.deliverBoardNotificationWithMode("alpha", 2, 0, "BOARD_PING @all", &.{}, true, false, false, .auto);
    try testing.expectEqual(@as(usize, 1), bc_res.woken);

    const st_b2 = try pool.status("beta", 3000, 10, null);
    defer a.free(st_b2);
    var p_b2 = try std.json.parseFromSlice(std.json.Value, a, st_b2, .{});
    defer p_b2.deinit();
    try testing.expectEqualStrings("board-pong", p_b2.value.object.get("latest_assistant_text").?.string);

    // `findWorker` priority: exited name can be reused; live name beats exited; id always wins.
    const ab_a1 = try pool.abort("alpha", true);
    defer a.free(ab_a1);
    const s_a2 = try pool.spawn(.{ .prompt = "init", .model = "m", .name = "alpha" }, null);
    defer a.free(s_a2);
    var sp_a1 = try std.json.parseFromSlice(std.json.Value, a, s1, .{});
    defer sp_a1.deinit();
    var sp_a2 = try std.json.parseFromSlice(std.json.Value, a, s_a2, .{});
    defer sp_a2.deinit();
    const wid1 = sp_a1.value.object.get("worker_id").?.string;
    const wid2 = sp_a2.value.object.get("worker_id").?.string;

    const by_name_live = pool.findWorker("alpha") orelse return error.TestUnexpectedResult;
    defer by_name_live.release();
    try testing.expectEqualStrings(wid2, by_name_live.id);

    const by_old_id = pool.findWorker(wid1) orelse return error.TestUnexpectedResult;
    defer by_old_id.release();
    try testing.expectEqualStrings(wid1, by_old_id.id);

    // List status surfaces `active_tool` and `last_error` when present.
    {
        by_name_live.tel.mu.lockUncancelable(io);
        by_name_live.tel.setActiveToolLocked("read_file");
        by_name_live.tel.setLastErrorLocked("sample error");
        by_name_live.tel.mu.unlock(io);
    }
    const list_j = try pool.status(null, 0, 10, null);
    defer a.free(list_j);
    try testing.expect(std.mem.indexOf(u8, list_j, "\"active_tool\":\"read_file\"") != null);
    try testing.expect(std.mem.indexOf(u8, list_j, "\"last_error\":\"sample error\"") != null);

    // After 2nd `alpha` exits too, `findWorker("alpha")` picks the latest exited worker (`wid2`).
    const ab_a2 = try pool.abort(wid2, true);
    defer a.free(ab_a2);
    const by_name_exited = pool.findWorker("alpha") orelse return error.TestUnexpectedResult;
    defer by_name_exited.release();
    try testing.expectEqualStrings(wid2, by_name_exited.id);
}

test "worker_pool: auto delivery steers running workers without duplicates and stale board items are pruned" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var srv: MockSushiServer = .{
        .lfd = -1,
        .port = 0,
        .pause_on_marker = "PAUSE_TURN_2",
    };
    try srv.start();
    defer srv.shutdown();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    var pool = WorkerPool.init(a, io, url, root_real, null);
    defer pool.deinit();

    const sp = try pool.spawn(.{ .prompt = "hello", .model = "m", .name = "alpha" }, null);
    defer a.free(sp);
    const st1 = try pool.status("alpha", 3000, 10, null);
    defer a.free(st1);

    // Put the worker back into `.running` and keep it there so `.auto` must steer (not wake).
    const fu = try pool.followUp("alpha", "PAUSE_TURN_2");
    defer a.free(fu);
    for (0..200) |_| {
        if (srv.paused.load(.acquire)) break;
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    try testing.expect(srv.paused.load(.acquire));

    const w = pool.findWorker("alpha") orelse return error.TestUnexpectedResult;
    defer w.release();
    const nw = w.native orelse return error.TestUnexpectedResult;

    // `.auto` on a running worker steers (non-interrupting) instead of waking it.
    const auto1 = pool.deliverBoardNotificationWithMode("coordinator", 5, 0, "BOARD_PING", &.{"alpha"}, false, false, false, .auto);
    try testing.expectEqual(@as(usize, 1), auto1.steered);
    try testing.expectEqual(@as(usize, 0), auto1.woken);
    try testing.expectEqual(@as(usize, 0), auto1.queued);
    try testing.expectEqual(@as(usize, 1), nw.queuedSteers());
    {
        const st = try pool.status("alpha", 0, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try testing.expectEqualStrings("running", p.value.object.get("state").?.string);
        try testing.expectEqual(@as(i64, 1), p.value.object.get("queued_steers").?.integer);
    }

    // Retried delivery of the SAME board seq must never leave a duplicate notification behind:
    // it reports the existing outcome but the mailbox length stays at 1.
    const auto1_dup = pool.deliverBoardNotificationWithMode("coordinator", 5, 0, "BOARD_PING", &.{"alpha"}, false, false, false, .auto);
    try testing.expectEqual(@as(usize, 1), auto1_dup.steered);
    try testing.expectEqual(@as(usize, 0), auto1_dup.woken);
    try testing.expectEqual(@as(usize, 0), auto1_dup.queued);
    try testing.expectEqual(@as(usize, 1), nw.queuedSteers());

    // Simulate the worker having read past seq #5 (`board_read`) -> the stale board steer is pruned.
    nw.last_seen_board_seq = 5;
    try testing.expectEqual(@as(usize, 1), nw.pruneStaleBoardMailbox());
    try testing.expectEqual(@as(usize, 0), nw.queuedSteers());
    {
        const st = try pool.status("alpha", 0, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try testing.expectEqual(@as(i64, 0), p.value.object.get("queued_steers").?.integer);
    }

    // A newer board follow_up (#6 > last_seen_board_seq) IS preserved.
    const fu6 = pool.deliverBoardNotificationWithMode("coordinator", 6, 0, "BOARD_PING", &.{"alpha"}, false, false, false, .follow_up);
    try testing.expectEqual(@as(usize, 1), fu6.queued);
    try testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());
    try testing.expectEqual(@as(usize, 0), nw.pruneStaleBoardMailbox());
    try testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());

    // A direct (non-board) follow_up is NEVER pruned, even with the cursor at the head.
    const direct = try pool.followUp("alpha", "direct-follow-up");
    defer a.free(direct);
    try testing.expectEqual(@as(usize, 2), nw.queuedFollowUps());
    nw.last_seen_board_seq = 6;
    try testing.expectEqual(@as(usize, 1), nw.pruneStaleBoardMailbox());
    try testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());
    {
        const st = try pool.status("alpha", 0, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try testing.expectEqual(@as(i64, 1), p.value.object.get("queued_follow_ups").?.integer);
    }

    // `.none` never delivers anything.
    const none_res = pool.deliverBoardNotificationWithMode("coordinator", 7, 0, "BOARD_PING", &.{"alpha"}, false, false, false, .none);
    try testing.expectEqual(@as(usize, 0), none_res.steered + none_res.woken + none_res.queued);
}

test "worker_pool: @only-actives/@only-idlers deliveries filter by worker state" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var srv: MockSushiServer = .{
        .lfd = -1,
        .port = 0,
        .pause_on_marker = "PAUSE_TURN_2",
    };
    try srv.start();
    defer srv.shutdown();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    var pool = WorkerPool.init(a, io, url, root_real, null);
    defer pool.deinit();

    const sp_busy = try pool.spawn(.{ .prompt = "hello", .model = "m", .name = "busy" }, null);
    defer a.free(sp_busy);
    const st_busy = try pool.status("busy", 3000, 10, null);
    defer a.free(st_busy);
    const sp_free = try pool.spawn(.{ .prompt = "hello", .model = "m", .name = "free" }, null);
    defer a.free(sp_free);
    const st_free = try pool.status("free", 3000, 10, null);
    defer a.free(st_free);
    const sp_gone = try pool.spawn(.{ .prompt = "hello", .model = "m", .name = "gone" }, null);
    defer a.free(sp_gone);
    const st_gone = try pool.status("gone", 3000, 10, null);
    defer a.free(st_gone);
    const ab_gone = try pool.abort("gone", true);
    defer a.free(ab_gone);

    // Hold `busy` in `.running` (paused mid-turn); `free` stays `.idle`; `gone` is `.exited`.
    const fu = try pool.followUp("busy", "PAUSE_TURN_2");
    defer a.free(fu);
    for (0..200) |_| {
        if (srv.paused.load(.acquire)) break;
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    try testing.expect(srv.paused.load(.acquire));

    const w_busy = pool.findWorker("busy") orelse return error.TestUnexpectedResult;
    defer w_busy.release();
    const nw_busy = w_busy.native orelse return error.TestUnexpectedResult;
    const w_free = pool.findWorker("free") orelse return error.TestUnexpectedResult;
    defer w_free.release();
    const nw_free = w_free.native orelse return error.TestUnexpectedResult;

    // `@only-actives` steers the running worker only; idle and exited workers are untouched.
    const act = pool.deliverBoardNotificationWithMode("coordinator", 11, 0, "@only-actives BOARD_PING", &.{}, false, true, false, .auto);
    try testing.expectEqual(@as(usize, 1), act.steered);
    try testing.expectEqual(@as(usize, 0), act.woken);
    try testing.expectEqual(@as(usize, 0), act.queued);
    try testing.expectEqual(@as(usize, 0), act.failed);
    try testing.expectEqual(@as(usize, 1), nw_busy.queuedSteers());
    try testing.expectEqual(@as(usize, 0), nw_free.queuedSteers());
    try testing.expectEqual(@as(usize, 0), nw_free.queuedFollowUps());
    {
        const st = try pool.status("free", 0, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try testing.expectEqualStrings("idle", p.value.object.get("state").?.string);
    }
    {
        const st = try pool.status("gone", 0, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try testing.expectEqualStrings("exited", p.value.object.get("state").?.string);
    }

    // `@only-idlers` wakes the idle worker only; running and exited workers are untouched.
    const idl = pool.deliverBoardNotificationWithMode("coordinator", 12, 0, "@only-idlers BOARD_PING", &.{}, false, false, true, .auto);
    try testing.expectEqual(@as(usize, 0), idl.steered);
    try testing.expectEqual(@as(usize, 1), idl.woken);
    try testing.expectEqual(@as(usize, 0), idl.queued);
    try testing.expectEqual(@as(usize, 0), idl.failed);
    try testing.expectEqual(@as(usize, 1), nw_busy.queuedSteers());
    const st_free2 = try pool.status("free", 3000, 10, null);
    defer a.free(st_free2);
    {
        const st = try pool.status("gone", 0, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try testing.expectEqualStrings("exited", p.value.object.get("state").?.string);
    }

    // Explicit `@name` overrides `@only-idlers`: `busy` is running yet steered by name,
    // while `free` wakes via the group flag and `gone` remains exited.
    const named = pool.deliverBoardNotificationWithMode("coordinator", 13, 0, "@only-idlers @busy BOARD_PING", &.{"busy"}, false, false, true, .auto);
    try testing.expectEqual(@as(usize, 1), named.steered);
    try testing.expectEqual(@as(usize, 1), named.woken);
    try testing.expectEqual(@as(usize, 2), nw_busy.queuedSteers());
    const st_free_named = try pool.status("free", 3000, 10, null);
    defer a.free(st_free_named);

    // Explicit `@name` overrides `@only-actives`: `free` is idle yet woken by name,
    // while `busy` is steered via the group flag and `gone` remains exited.
    const named_act = pool.deliverBoardNotificationWithMode("coordinator", 14, 0, "@only-actives @free BOARD_PING", &.{"free"}, false, true, false, .auto);
    try testing.expectEqual(@as(usize, 1), named_act.steered);
    try testing.expectEqual(@as(usize, 1), named_act.woken);
    try testing.expectEqual(@as(usize, 0), named_act.queued);
    try testing.expectEqual(@as(usize, 0), named_act.failed);
    try testing.expectEqual(@as(usize, 3), nw_busy.queuedSteers());
    const st_free_act = try pool.status("free", 3000, 10, null);
    defer a.free(st_free_act);

    // Both group flags together reach every live worker (union), still excluding `.exited`.
    const both = pool.deliverBoardNotificationWithMode("coordinator", 15, 0, "@only-actives @only-idlers BOARD_PING", &.{}, false, true, true, .auto);
    try testing.expectEqual(@as(usize, 1), both.steered);
    try testing.expectEqual(@as(usize, 1), both.woken);
    try testing.expectEqual(@as(usize, 4), nw_busy.queuedSteers());
    const st_free3 = try pool.status("free", 3000, 10, null);
    defer a.free(st_free3);

    // The sender never receives its own group broadcast, even as the only active.
    const self_res = pool.deliverBoardNotificationWithMode("busy", 16, 0, "@only-actives BOARD_PING", &.{}, false, true, false, .auto);
    try testing.expectEqual(@as(usize, 0), self_res.steered + self_res.woken + self_res.queued + self_res.failed);
    try testing.expectEqual(@as(usize, 4), nw_busy.queuedSteers());

    // `.none` suppresses group broadcasts too.
    const none_res = pool.deliverBoardNotificationWithMode("coordinator", 17, 0, "@only-actives BOARD_PING", &.{}, false, true, false, .none);
    try testing.expectEqual(@as(usize, 0), none_res.steered + none_res.woken + none_res.queued + none_res.failed);

    // Let `busy` settle to `.idle`: `@only-actives` now matches nobody, while
    // `@only-actives @free` still wakes the explicitly named idle worker `free`.
    srv.release_pause.store(true, .release);
    const st_busy_idle = try pool.status("busy", 3000, 10, null);
    defer a.free(st_busy_idle);
    try testing.expect(std.mem.indexOf(u8, st_busy_idle, "\"state\":\"idle\"") != null);

    const act_none = pool.deliverBoardNotificationWithMode("coordinator", 18, 0, "@only-actives BOARD_PING", &.{}, false, true, false, .auto);
    try testing.expectEqual(@as(usize, 0), act_none.steered + act_none.woken + act_none.queued + act_none.failed);

    const act_named_idle = pool.deliverBoardNotificationWithMode("coordinator", 19, 0, "@only-actives @free BOARD_PING", &.{"free"}, false, true, false, .auto);
    try testing.expectEqual(@as(usize, 0), act_named_idle.steered);
    try testing.expectEqual(@as(usize, 1), act_named_idle.woken);
    try testing.expectEqual(@as(usize, 0), act_named_idle.queued);
    try testing.expectEqual(@as(usize, 0), act_named_idle.failed);
    const st_free_final = try pool.status("free", 3000, 10, null);
    defer a.free(st_free_final);
    {
        const st = try pool.status("busy", 0, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try testing.expectEqualStrings("idle", p.value.object.get("state").?.string);
    }
    {
        const st = try pool.status("gone", 0, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try testing.expectEqualStrings("exited", p.value.object.get("state").?.string);
    }
}

test "worker_pool: burst_turns/turn_budget/max_turns telemetry and live non-interrupting updateTurnBudget" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var srv: MockSushiServer = .{
        .lfd = -1,
        .port = 0,
        .pause_on_marker = "PAUSE_BUDGET",
    };
    try srv.start();
    defer srv.shutdown();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    var pool = WorkerPool.init(a, io, url, root_real, null);
    defer pool.deinit();

    const sp = try pool.spawn(.{ .prompt = "PAUSE_BUDGET", .model = "m", .name = "runner", .max_turns = 8 }, null);
    defer a.free(sp);

    for (0..200) |_| {
        if (srv.paused.load(.acquire)) break;
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    try testing.expect(srv.paused.load(.acquire));

    // Bounds & unknown-worker validation.
    try testing.expectError(error.InvalidTurnBudget, pool.updateTurnBudget("runner", .{}));
    try testing.expectError(error.InvalidTurnBudget, pool.updateTurnBudget("runner", .{ .delta = 0 }));
    try testing.expectError(error.InvalidTurnBudget, pool.updateTurnBudget("runner", .{ .delta = 513 }));
    try testing.expectError(error.InvalidTurnBudget, pool.updateTurnBudget("runner", .{ .max_turns = 513 }));
    try testing.expectError(error.WorkerNotFound, pool.updateTurnBudget("ghost", .{ .delta = 32 }));

    // Live non-interrupting top-up while running: zero follow-up injected, budget raised 8 -> 40.
    const up1 = try pool.updateTurnBudget("runner", .{ .delta = 32, .resume_if_idle = true });
    defer a.free(up1);
    {
        var p = try std.json.parseFromSlice(std.json.Value, a, up1, .{});
        defer p.deinit();
        const obj = p.value.object;
        try testing.expectEqualStrings("runner", obj.get("name").?.string);
        try testing.expectEqualStrings("running", obj.get("state").?.string);
        try testing.expectEqual(@as(i64, 1), obj.get("burst_turns").?.integer);
        try testing.expectEqual(@as(i64, 40), obj.get("turn_budget").?.integer);
        try testing.expectEqual(@as(i64, 40), obj.get("max_turns").?.integer);
        try testing.expect(!obj.get("resumed").?.bool);
    }

    // Both single status and list status serialize `burst_turns`, `turn_budget`, `max_turns`.
    const list_j = try pool.status(null, 0, 10, null);
    defer a.free(list_j);
    {
        var lp = try std.json.parseFromSlice(std.json.Value, a, list_j, .{});
        defer lp.deinit();
        const w0 = lp.value.object.get("workers").?.array.items[0].object;
        try testing.expectEqual(@as(i64, 1), w0.get("burst_turns").?.integer);
        try testing.expectEqual(@as(i64, 40), w0.get("turn_budget").?.integer);
        try testing.expectEqual(@as(i64, 40), w0.get("max_turns").?.integer);
        try testing.expectEqual(@as(i64, 0), w0.get("queued_follow_ups").?.integer);
    }

    // Let turn 1 finish cleanly to `.idle`, then top-up with `resume_if_idle = true`.
    srv.release_pause.store(true, .release);
    const st_idle = try pool.status("runner", 3000, 10, null);
    defer a.free(st_idle);
    try testing.expect(std.mem.indexOf(u8, st_idle, "\"state\":\"idle\"") != null);

    const up2 = try pool.updateTurnBudget("runner", .{ .delta = 64, .resume_if_idle = true });
    defer a.free(up2);
    {
        var p = try std.json.parseFromSlice(std.json.Value, a, up2, .{});
        defer p.deinit();
        const obj = p.value.object;
        try testing.expectEqualStrings("running", obj.get("state").?.string);
        try testing.expectEqual(@as(i64, 104), obj.get("turn_budget").?.integer);
        try testing.expectEqual(@as(i64, 104), obj.get("max_turns").?.integer);
        try testing.expect(obj.get("resumed").?.bool);
    }

    const st_after = try pool.status("runner", 3000, 10, null);
    defer a.free(st_after);
    {
        var p = try std.json.parseFromSlice(std.json.Value, a, st_after, .{});
        defer p.deinit();
        const obj = p.value.object;
        try testing.expectEqualStrings("idle", obj.get("state").?.string);
        try testing.expectEqual(@as(i64, 2), obj.get("turns").?.integer);
        try testing.expectEqual(@as(i64, 1), obj.get("burst_turns").?.integer);
        try testing.expectEqual(@as(i64, 104), obj.get("turn_budget").?.integer);
        try testing.expectEqual(@as(i64, 104), obj.get("max_turns").?.integer);
    }

    // Terminated worker returns `error.WorkerNotRunning`.
    const ab = try pool.abort("runner", true);
    defer a.free(ab);
    try testing.expectError(error.WorkerNotRunning, pool.updateTurnBudget("runner", .{ .max_turns = 200 }));
}

fn countJsonlFiles(io: std.Io, dir: std.Io.Dir) !usize {
    var count: usize = 0;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind == .file and std.mem.endsWith(u8, entry.name, ".jsonl")) {
            count += 1;
        }
    }
    return count;
}

test "worker_pool: ST-2 concurrent duplicate-name, at-capacity, and shutdown spawns emit zero stray threads or logs" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var srv: MockSushiServer = .{
        .lfd = -1,
        .port = 0,
    };
    try srv.start();
    defer srv.shutdown();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    const SpawnOutcome = enum { pending, ok, duplicate, too_many, shutting_down, other };
    const RaceJob = struct {
        pool: *WorkerPool,
        name: []const u8,
        outcome: SpawnOutcome = .pending,
        ok_name: ?[]const u8 = null,

        fn run(job: *@This()) void {
            const res = job.pool.spawn(.{
                .prompt = "hello",
                .name = job.name,
            }, null) catch |err| {
                job.outcome = switch (err) {
                    error.DuplicateWorkerName => .duplicate,
                    error.TooManyWorkers => .too_many,
                    error.ShuttingDown => .shutting_down,
                    else => .other,
                };
                return;
            };
            job.pool.allocator.free(res);
            job.outcome = .ok;
            job.ok_name = job.name;
        }
    };

    // 1. Concurrent duplicate-name race: 6 callers pass Step 1 together, pause in `/v1/models`,
    //    then storm atomic Step 5 simultaneously -> exactly 1 succeeds, 5 rejected with ZERO stray
    //    `/v1/chat/completions` calls and ZERO stray `.jsonl` logs on disk.
    {
        var log_tmp = testing.tmpDir(.{});
        defer log_tmp.cleanup();
        const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(log_dir);
        var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
        defer env_guard.restore();

        srv.models_requests.store(0, .release);
        srv.chat_requests.store(0, .release);
        srv.hold_models.store(true, .release);

        var pool = WorkerPool.init(a, io, url, root_real, null);
        defer pool.deinit();

        var jobs: [6]RaceJob = undefined;
        var threads: [6]std.Thread = undefined;
        for (&jobs, 0..) |*j, i| {
            j.* = .{ .pool = &pool, .name = "dup-race" };
            threads[i] = try std.Thread.spawn(.{}, RaceJob.run, .{j});
        }

        for (0..300) |_| {
            if (srv.models_requests.load(.acquire) >= jobs.len) break;
            std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
        }
        try testing.expectEqual(jobs.len, srv.models_requests.load(.acquire));
        srv.hold_models.store(false, .release);

        for (&threads) |th| th.join();

        var ok_n: usize = 0;
        var dup_n: usize = 0;
        for (&jobs) |*j| {
            switch (j.outcome) {
                .ok => ok_n += 1,
                .duplicate => dup_n += 1,
                else => return error.TestUnexpectedResult,
            }
        }
        try testing.expectEqual(@as(usize, 1), ok_n);
        try testing.expectEqual(@as(usize, 5), dup_n);

        const st = try pool.status("dup-race", 3000, 10, null);
        defer a.free(st);
        try testing.expect(std.mem.indexOf(u8, st, "\"state\":\"idle\"") != null);
        try testing.expectEqual(@as(usize, 1), srv.chat_requests.load(.acquire));
        try testing.expectEqual(@as(usize, 1), try countJsonlFiles(io, log_tmp.dir));
    }

    // 2. Concurrent at-capacity race (`max_workers = 2`): 6 distinct names pass Step 1 together,
    //    then collide in Step 5 -> exactly 2 succeed, 4 return `TooManyWorkers`, ZERO stray threads/logs.
    {
        var log_tmp = testing.tmpDir(.{});
        defer log_tmp.cleanup();
        const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(log_dir);
        var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
        defer env_guard.restore();

        srv.models_requests.store(0, .release);
        srv.chat_requests.store(0, .release);
        srv.hold_models.store(true, .release);

        var pool = WorkerPool.init(a, io, url, root_real, null);
        pool.max_workers = 2;
        defer pool.deinit();

        const names = [_][]const u8{ "cap-0", "cap-1", "cap-2", "cap-3", "cap-4", "cap-5" };
        var jobs: [6]RaceJob = undefined;
        var threads: [6]std.Thread = undefined;
        for (&jobs, 0..) |*j, i| {
            j.* = .{ .pool = &pool, .name = names[i] };
            threads[i] = try std.Thread.spawn(.{}, RaceJob.run, .{j});
        }

        for (0..300) |_| {
            if (srv.models_requests.load(.acquire) >= jobs.len) break;
            std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
        }
        try testing.expectEqual(jobs.len, srv.models_requests.load(.acquire));
        srv.hold_models.store(false, .release);

        for (&threads) |th| th.join();

        var ok_n: usize = 0;
        var cap_n: usize = 0;
        for (&jobs) |*j| {
            switch (j.outcome) {
                .ok => {
                    ok_n += 1;
                    const st = try pool.status(j.ok_name.?, 3000, 10, null);
                    defer a.free(st);
                    try testing.expect(std.mem.indexOf(u8, st, "\"state\":\"idle\"") != null);
                },
                .too_many => cap_n += 1,
                else => return error.TestUnexpectedResult,
            }
        }
        try testing.expectEqual(@as(usize, 2), ok_n);
        try testing.expectEqual(@as(usize, 4), cap_n);
        try testing.expectEqual(@as(usize, 2), srv.chat_requests.load(.acquire));
        try testing.expectEqual(@as(usize, 2), try countJsonlFiles(io, log_tmp.dir));
    }

    // 3. Concurrent shutdown race during model discovery -> rejected cleanly with ZERO stray threads/logs.
    {
        var log_tmp = testing.tmpDir(.{});
        defer log_tmp.cleanup();
        const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(log_dir);
        var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
        defer env_guard.restore();

        srv.models_requests.store(0, .release);
        srv.chat_requests.store(0, .release);
        srv.hold_models.store(true, .release);

        var pool = WorkerPool.init(a, io, url, root_real, null);
        defer pool.deinit();

        var jobs: [2]RaceJob = .{
            .{ .pool = &pool, .name = "sd-0" },
            .{ .pool = &pool, .name = "sd-1" },
        };
        var threads: [2]std.Thread = undefined;
        for (&jobs, 0..) |*j, i| {
            threads[i] = try std.Thread.spawn(.{}, RaceJob.run, .{j});
        }

        for (0..300) |_| {
            if (srv.models_requests.load(.acquire) >= jobs.len) break;
            std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
        }
        try testing.expectEqual(jobs.len, srv.models_requests.load(.acquire));
        pool.shutdownAll();
        srv.hold_models.store(false, .release);

        for (&threads) |th| th.join();

        for (&jobs) |*j| {
            try testing.expectEqual(SpawnOutcome.shutting_down, j.outcome);
        }
        try testing.expectEqual(@as(usize, 0), srv.chat_requests.load(.acquire));
        try testing.expectEqual(@as(usize, 0), try countJsonlFiles(io, log_tmp.dir));
    }

    // 4. `NativeWorker.launch` after `terminateAndJoin` refuses to launch a thread or create a `.jsonl` log.
    {
        var log_tmp = testing.tmpDir(.{});
        defer log_tmp.cleanup();
        const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(log_dir);
        var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
        defer env_guard.restore();

        var tel: native_worker.Telemetry = .{ .allocator = a, .io = io };
        defer tel.deinit();
        const nw = try native_worker.NativeWorker.create(a, io, &tel, .{
            .worker_id = "w-race",
            .worker_name = "race-term",
            .cwd = root_real,
            .model = "m",
            .sushi_url = url,
            .initial_prompt = "hi",
        });
        defer nw.deinit();

        nw.terminateAndJoin();
        try testing.expectError(error.ShuttingDown, nw.launch("hi"));
        try testing.expect(nw.thread == null);
        try testing.expect(tel.logPath() == null);
        try testing.expectEqual(@as(usize, 0), try countJsonlFiles(io, log_tmp.dir));
    }
}
