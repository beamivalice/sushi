//! Pure Sushi-native worker pool for `sushi mcp` (zero subprocess / `omp` / `pi` debt).
//!
//! Manages in-process `native_worker.NativeWorker` instances in a bounded, auto-pruning pool
//! (`MAX_WORKERS = 64`): when the pool is full on `spawn`, the oldest `.exited` worker is
//! automatically evicted and released (via intrusive refcounting so concurrent readers/waiters
//! never experience use-after-free) before rejecting with `error.TooManyWorkers`.
//!
//! Lock hierarchy (strictly acyclic DAG):
//!   `SessionNamer.mutex` -> `WorkerPool.mu` -> `NativeWorker.mailbox_mu` -> `Telemetry.mu` (leaf)
//! Thread joins, HTTP I/O, git worktree commands, and worker destruction (`release()` -> `deinit()`)
//! NEVER run while holding `WorkerPool.mu`.
const std = @import("std");
const json_text = @import("../text/json_text.zig");
const workspace_fs = @import("../workspace_fs.zig");
const mcp_board = @import("board.zig");
const mcp_http = @import("http_client.zig");
const mcp_namer = @import("namer.zig");
const native_worker = @import("native_worker.zig");
const worker_log = @import("worker_log.zig");
const worker_types = @import("worker_types.zig");

pub const MAX_WORKERS: usize = 64;
pub const MAX_WAIT_MS: u64 = 30_000;
pub const MAX_RECENT_EVENTS: usize = native_worker.MAX_RECENT_EVENTS;
pub const MAX_TURNS_TOPUP_LIMIT: u64 = native_worker.MAX_TURNS_TOPUP_LIMIT;
pub const WORKTREES_DIR_NAME = ".sushi-worktrees";

pub const AccessMode = worker_types.AccessMode;
pub const FastModelResolver = worker_types.FastModelResolver;
pub const NamerName = mcp_namer.Name;
pub const WorkerState = native_worker.WorkerState;
pub const DeliveryMode = native_worker.DeliveryMode;
pub const BoardHooks = native_worker.BoardHooks;
pub const UnreadInfo = native_worker.UnreadInfo;
pub const SamplingParams = native_worker.SamplingParams;
pub const TurnBudgetUpdate = native_worker.TurnBudgetUpdate;

/// Project-agnostic worker role presets selectable from the Board UI or MCP `fleet` tool.
pub const RolePreset = enum {
    coder,
    reviewer,
    researcher,

    pub fn parse(raw: []const u8) ?RolePreset {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "coder")) return .coder;
        if (std.mem.eql(u8, trimmed, "reviewer")) return .reviewer;
        if (std.mem.eql(u8, trimmed, "researcher")) return .researcher;
        return null;
    }

    pub fn name(self: RolePreset) []const u8 {
        return @tagName(self);
    }

    pub fn defaultAccessMode(self: RolePreset) AccessMode {
        return switch (self) {
            .coder => .full_access,
            .reviewer, .researcher => .read_only,
        };
    }

    pub fn systemPromptAddendum(self: RolePreset) []const u8 {
        return switch (self) {
            .coder => "Role preset: Coder. Implement the assigned changes cleanly, run the project's relevant lint, build, and test checks to verify your work, and post a concise summary with verification results to @coordinator.",
            .reviewer => "Role preset: Reviewer. Audit the target changes carefully for bugs, regressions, security issues, and edge cases; post concrete file:line findings with APPROVE or REQUEST_CHANGES to @coordinator.",
            .researcher => "Role preset: Researcher. Explore the target area thoroughly, map key files and data flow, and report concrete file:line findings to @coordinator.",
        };
    }
};

/// Validates a human-friendly worker name: `1..=32` lowercase ASCII bytes (`[a-z0-9][a-z0-9_-]*`)
/// and never a reserved broadcast, selector, or system name (`all`, `coordinator`, `user`, `only`,
/// `actives`, `idlers`, `only-actives`, `only-idlers`, `ended`).
pub fn isValidWorkerName(name: []const u8) bool {
    return mcp_board.isValidSender(name) and !mcp_namer.isReservedName(name);
}

pub const SpawnRequest = struct {
    prompt: []const u8,
    cwd: ?[]const u8 = null,
    model: ?[]const u8 = null,
    tools: ?[]const u8 = null,
    /// Server-enforced privilege tier (`read_only` strictly blocks `edit_file` & `bash`).
    /// When `null`, defaults to `preset.defaultAccessMode()` if `preset` is set, else `.read_only`.
    access_mode: ?AccessMode = null,
    /// Optional project-agnostic role preset (`coder`, `reviewer`, `researcher`).
    preset: ?RolePreset = null,
    /// Optional isolated git worktree under `<root>/.sushi-worktrees/<name>` (strictly `full_access` only).
    worktree: bool = false,
    thinking: ?[]const u8 = null,
    system_prompt: ?[]const u8 = null,
    append_system_prompt: ?[]const u8 = null,
    /// Optional human-friendly worker name (`isValidWorkerName`); auto-generated via `SessionNamer` when omitted.
    name: ?[]const u8 = null,
    /// Optional per-worker sampling overrides (all-null = server/model defaults).
    sampling: SamplingParams = .{},
    /// Optional per-burst turn budget (1..`native_worker.MAX_TURNS_LIMIT`); defaults to 96.
    max_turns: ?u64 = null,
    /// Optional explicit model context window (`null` -> default 131072, or `/v1/models` when discovered).
    max_context_tokens: ?u64 = null,
    /// When true and `max_context_tokens` is null, query `/v1/models` `max_model_len` at startup.
    query_model_max_context: bool = false,
    /// Auto-compaction threshold (`0` = off, or `50..=98`, default `90`).
    compact_threshold_pct: u8 = worker_types.DEFAULT_COMPACT_THRESHOLD_PCT,
    /// When true and `board_hooks` are attached, posts the initial `@<name> <prompt>` brief
    /// silently (`DeliveryMode.none`) right before `launch()` so the worker's initial board
    /// cursor includes it and Turn 1 never emits a spurious unread notice.
    post_initial_brief: bool = false,
    /// Sender identity used when `post_initial_brief` is true.
    brief_sender: []const u8 = "user",
};

pub const DeliverySummary = worker_types.DeliverySummary;

pub const ExternalNameCheck = struct {
    ctx: *anyopaque,
    isTakenFn: *const fn (ctx: *anyopaque, name: []const u8) bool,
};

const Worker = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    id: []u8,
    name: []u8,
    cwd: []u8,
    model: []u8,
    access_mode: AccessMode = .read_only,
    worktree_path: ?[]u8 = null,
    worktree_rel: ?[]u8 = null,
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
        if (self.worktree_path) |p| a.free(p);
        if (self.worktree_rel) |p| a.free(p);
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

    namer: mcp_namer.SessionNamer,
    mu: std.Io.Mutex = .init,
    next_id: u64 = 0,
    /// Atomic so `status(wid, wait_ms)` observes shutdown without taking `WorkerPool.mu` under `w.tel.mu`.
    shutting_down: std.atomic.Value(bool) = .init(false),
    workers: std.ArrayList(*Worker) = .empty,
    /// Optional in-process board hooks attached to spawned native workers (guarded by `mu`).
    board_hooks: ?BoardHooks = null,
    /// Optional fast-model resolver attached to spawned native workers for compaction (guarded by `mu`).
    fast_model_resolver: ?FastModelResolver = null,
    /// Optional external-worker name/id collision check (leaf lock; guarded by `mu`).
    external_name_check: ?ExternalNameCheck = null,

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
            .namer = mcp_namer.SessionNamer.init(allocator, io),
        };
    }

    /// Non-consuming preview of the next auto-generated `<adj>-<noun>-<seq>` worker name.
    /// Avoids collisions with any worker currently registered in the pool without advancing `next_seq`.
    pub fn suggestName(self: *WorkerPool) NamerName {
        return self.namer.suggestWithCheck(self, isNameOrIdInPool);
    }

    fn isNameOrIdInPool(self: *WorkerPool, cand: []const u8) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        for (self.workers.items) |w| {
            if (std.mem.eql(u8, w.id, cand) or std.mem.eql(u8, w.name, cand)) return true;
        }
        if (self.external_name_check) |chk| {
            if (chk.isTakenFn(chk.ctx, cand)) return true;
        }
        return false;
    }

    fn neverTaken(_: void, _: []const u8) bool {
        return false;
    }

    /// Attaches (or clears) in-process message-board hooks for future native workers.
    pub fn setBoardHooks(self: *WorkerPool, hooks: ?BoardHooks) void {
        self.mu.lockUncancelable(self.io);
        self.board_hooks = hooks;
        self.mu.unlock(self.io);
    }

    /// Attaches (or clears) the fast-model resolver callback for future native workers' compaction passes.
    pub fn setFastModelResolver(self: *WorkerPool, resolver: ?FastModelResolver) void {
        self.mu.lockUncancelable(self.io);
        self.fast_model_resolver = resolver;
        self.mu.unlock(self.io);
    }

    /// Attaches (or clears) the cross-namespace external name/id collision check.
    pub fn setExternalNameCheck(self: *WorkerPool, check: ?ExternalNameCheck) void {
        self.mu.lockUncancelable(self.io);
        self.external_name_check = check;
        self.mu.unlock(self.io);
    }

    /// Caller holds `self.mu`. True if `cand` collides with any native worker's id (even exited)
    /// or any live native worker's name.
    pub fn hasLiveNameOrIdLocked(self: *const WorkerPool, cand: []const u8) bool {
        for (self.workers.items) |w| {
            if (std.mem.eql(u8, w.id, cand)) return true;
            w.tel.mu.lockUncancelable(self.io);
            const live = w.tel.state != .exited;
            w.tel.mu.unlock(self.io);
            if (live and std.mem.eql(u8, w.name, cand)) return true;
        }
        return false;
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
        self.namer.deinit();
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

    /// Spawns a native Sushi worker confined to `cwd`, enforcing server-side `AccessMode`,
    /// reserving a monotonic `<adj>-<noun>-<seq>` name via `SessionNamer` when omitted,
    /// optionally creating an isolated git worktree under `<root>/.sushi-worktrees/<name>`,
    /// auto-discovering the default model from `/v1/models` when `req.model` is omitted, and
    /// auto-pruning the oldest `.exited` worker when the pool is at capacity.
    /// Returns an owned JSON summary object.
    pub fn spawn(self: *WorkerPool, req: SpawnRequest, cancel_slot: ?*mcp_http.CancelSlot) ![]u8 {
        const a = self.allocator;
        if (req.prompt.len == 0) return error.EmptyPrompt;
        if (req.max_turns) |mt| {
            if (mt < native_worker.MIN_TURNS_PER_BURST or mt > native_worker.MAX_TURNS_LIMIT) return error.InvalidMaxTurns;
        }
        if (!worker_types.isValidCompactThresholdPct(req.compact_threshold_pct)) return error.InvalidCompactThreshold;

        const effective_access: AccessMode = req.access_mode orelse
            if (req.preset) |p| p.defaultAccessMode() else .read_only;
        if (req.worktree and !effective_access.allowsWriteTools()) return error.WorktreeRequiresFullAccess;

        const req_name: ?[]const u8 = if (req.name) |n| (if (n.len > 0) n else null) else null;
        if (req_name) |n| if (!isValidWorkerName(n)) return error.InvalidWorkerName;

        // 1. Pre-check shutdown, live explicit-name collision, and capacity; snapshot hooks.
        var wid_owned: ?[]u8 = null;
        errdefer if (wid_owned) |p| a.free(p);
        var board_hooks_snapshot: ?BoardHooks = null;
        var fast_model_resolver_snapshot: ?FastModelResolver = null;
        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);

            if (self.shutting_down.load(.acquire)) return error.ShuttingDown;
            if (req_name) |n| {
                if (self.hasLiveNameOrIdLocked(n)) return error.DuplicateWorkerName;
                if (self.external_name_check) |chk| {
                    if (chk.isTakenFn(chk.ctx, n)) return error.DuplicateWorkerName;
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
                if (!clash) {
                    if (self.external_name_check) |chk| clash = chk.isTakenFn(chk.ctx, cand);
                }
                if (!clash) break cand;
            };
            wid_owned = try a.dupe(u8, wid_slice);
            board_hooks_snapshot = self.board_hooks;
            fast_model_resolver_snapshot = self.fast_model_resolver;
        }

        // 2. Confine `cwd` under workspace `self.root` via `workspace_fs.confinePath` and verify directory.
        var confined_cwd_owned: ?[]u8 = if (req.cwd) |raw_cwd| blk: {
            switch (try workspace_fs.confinePath(a, self.io, self.root, raw_cwd, workspace_fs.repl_policy)) {
                .ok => |p| break :blk p,
                .refused => return error.CwdOutsideWorkspace,
            }
        } else try a.dupe(u8, self.root);
        errdefer if (confined_cwd_owned) |p| a.free(p);
        {
            var dir = std.Io.Dir.openDirAbsolute(self.io, confined_cwd_owned.?, .{}) catch return error.CwdNotDirectory;
            dir.close(self.io);
        }
        const cwd_rel_slice = workspace_fs.withinRoot(self.root, confined_cwd_owned.?) orelse "";
        const cwd_rel_owned = try a.dupe(u8, cwd_rel_slice);
        defer a.free(cwd_rel_owned);

        // 3. Resolve model (skip `/v1/models` round-trip when caller supplied an explicit model).
        if (cancel_slot) |cs| if (cs.isCancelled(self.io)) return error.Cancelled;
        var discovered_max_ctx: ?u64 = req.max_context_tokens;
        var chosen_model_owned: ?[]u8 = if (req.model) |m| (if (m.len > 0)
            try a.dupe(u8, m)
        else blk: {
            if (discoverDefaultModelInfo(a, self.io, self.sushi_url, self.api_key, cancel_slot)) |info| {
                if (discovered_max_ctx == null) discovered_max_ctx = info.max_context_tokens;
                break :blk info.id;
            }
            break :blk try a.dupe(u8, "default");
        }) else blk: {
            if (discoverDefaultModelInfo(a, self.io, self.sushi_url, self.api_key, cancel_slot)) |info| {
                if (discovered_max_ctx == null) discovered_max_ctx = info.max_context_tokens;
                break :blk info.id;
            }
            break :blk try a.dupe(u8, "default");
        };
        errdefer if (chosen_model_owned) |p| a.free(p);
        if (cancel_slot) |cs| if (cs.isCancelled(self.io)) return error.Cancelled;

        // 3b. Validate git repo preconditions BEFORE reserving a `SessionNamer` sequence number so
        //     `worktree: true` on a non-git or empty-HEAD workspace never burns a counter.
        if (req.worktree) {
            try verifyGitRepoWithHead(a, self.io, self.root);
        }

        // 3c. Resolve worker name via `SessionNamer` when omitted (preserves monotonic counter on invalid requests).
        var worker_name_owned: ?[]u8 = if (req_name) |n|
            try a.dupe(u8, n)
        else blk: {
            const auto_name = self.namer.reserve(null, self, isNameOrIdInPool) catch |err| return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.NameExhausted,
            };
            break :blk try a.dupe(u8, auto_name.slice());
        };
        errdefer if (worker_name_owned) |p| a.free(p);

        // 3d. Optional isolated git worktree (`full_access` only, project-agnostic git check, errdefer cleanup).
        var worktree_path_owned: ?[]u8 = null;
        errdefer if (worktree_path_owned) |wt_path| {
            removeGitWorktree(a, self.io, self.root, wt_path);
            a.free(wt_path);
        };
        var worktree_rel_owned: ?[]u8 = null;
        errdefer if (worktree_rel_owned) |p| a.free(p);

        if (req.worktree) {
            var wt = try createGitWorktree(a, self.io, self.root, worker_name_owned.?, cwd_rel_owned);
            // Hand over ownership into errdefer-guarded locals immediately.
            worktree_path_owned = wt.worktree_path;
            worktree_rel_owned = wt.worktree_rel;
            a.free(confined_cwd_owned.?);
            confined_cwd_owned = wt.effective_cwd;
            wt = undefined;
        }

        // Compose optional role preset addendum with caller's `append_system_prompt`.
        var combined_append_owned: ?[]u8 = null;
        defer if (combined_append_owned) |p| a.free(p);
        const effective_append: ?[]const u8 = blk: {
            const preset_add = if (req.preset) |p| p.systemPromptAddendum() else null;
            const user_add = if (req.append_system_prompt) |s| (if (s.len > 0) s else null) else null;
            if (preset_add != null and user_add != null) {
                combined_append_owned = try std.fmt.allocPrint(a, "{s}\n\n{s}", .{ preset_add.?, user_add.? });
                break :blk combined_append_owned.?;
            }
            break :blk preset_add orelse user_add;
        };

        // 4. Construct worker and its `NativeWorker` state WITHOUT touching `.jsonl` log or launching thread yet.
        const worker = try a.create(Worker);
        worker.* = .{
            .allocator = a,
            .io = self.io,
            .id = wid_owned.?,
            .name = worker_name_owned.?,
            .cwd = confined_cwd_owned.?,
            .model = chosen_model_owned.?,
            .access_mode = effective_access,
            .worktree_path = worktree_path_owned,
            .worktree_rel = worktree_rel_owned,
            .tel = .{
                .allocator = a,
                .io = self.io,
                .active_started_ms = std.Io.Timestamp.now(self.io, .awake).toMilliseconds(),
                .last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds(),
            },
        };
        wid_owned = null;
        worker_name_owned = null;
        confined_cwd_owned = null;
        chosen_model_owned = null;
        worktree_path_owned = null;
        worktree_rel_owned = null;
        var worker_owned: ?*Worker = worker;
        errdefer if (worker_owned) |w| {
            if (w.worktree_path) |wt_path| removeGitWorktree(a, self.io, self.root, wt_path);
            w.deinit();
        };

        worker.native = try native_worker.NativeWorker.create(a, self.io, &worker.tel, .{
            .worker_id = worker.id,
            .worker_name = worker.name,
            .cwd = worker.cwd,
            .model = worker.model,
            .sushi_url = self.sushi_url,
            .api_key = self.api_key,
            .tools = req.tools,
            .access_mode = effective_access,
            .thinking = req.thinking,
            .system_prompt = req.system_prompt,
            .append_system_prompt = effective_append,
            .initial_prompt = req.prompt,
            .board_hooks = board_hooks_snapshot,
            .sampling = req.sampling,
            .max_turns = req.max_turns orelse native_worker.MAX_TURNS_PER_BURST,
            .max_context_tokens = discovered_max_ctx,
            .query_model_max_context = req.query_model_max_context,
            .compact_threshold_pct = req.compact_threshold_pct,
            .cwd_rel = cwd_rel_owned,
            .fast_model_resolver = fast_model_resolver_snapshot,
        });

        // 5. Register atomically under `self.mu`, auto-pruning the oldest `.exited` worker if full.
        //    `pruned` is joined, its worktree removed, and released AFTER `self.mu` unlocks so
        //    thread joins / git commands / frees never run under `self.mu`.
        var pruned: ?*Worker = null;
        defer if (pruned) |p| {
            p.terminateAndJoin();
            if (p.worktree_path) |wt_path| removeGitWorktree(a, self.io, self.root, wt_path);
            p.release();
        };
        var retained: ?*Worker = null;
        defer if (retained) |w| w.release();

        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);

            if (self.shutting_down.load(.acquire)) return error.ShuttingDown;
            if (self.hasIdentityCollisionLocked(worker.id, worker.name)) {
                return error.DuplicateWorkerName;
            }
            if (self.external_name_check) |chk| {
                if (chk.isTakenFn(chk.ctx, worker.name) or chk.isTakenFn(chk.ctx, worker.id)) {
                    return error.DuplicateWorkerName;
                }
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

        // Record explicit/suggested names in `SessionNamer` AFTER atomic registration succeeds (never
        // holding `self.mu`) so winning spawns consume any matching preview and advance `next_seq`,
        // while losing concurrent duplicate races never advance the counter.
        if (req_name != null) {
            _ = self.namer.reserve(w.name, {}, neverTaken) catch {};
        }

        // Optional silent `@<name> <prompt>` board brief posted BEFORE `launch()` so `workerMain`'s
        // initial board unread cursor already includes it (preventing a spurious Turn-1 unread notice).
        if (req.post_initial_brief) {
            if (board_hooks_snapshot) |hooks| {
                var prefix_buf: [mcp_board.MAX_AGENT_NAME_BYTES + 2]u8 = undefined;
                if (std.fmt.bufPrint(&prefix_buf, "@{s}", .{w.name})) |mp| {
                    const already_tagged = std.mem.startsWith(u8, req.prompt, mp) and
                        (req.prompt.len == mp.len or req.prompt[mp.len] == ' ' or req.prompt[mp.len] == '\n' or req.prompt[mp.len] == ':');
                    const brief_owned: ?[]u8 = if (already_tagged)
                        a.dupe(u8, workspace_fs.truncateUtf8(req.prompt, mcp_board.MAX_TEXT_BYTES)) catch null
                    else blk: {
                        const max_body = mcp_board.MAX_TEXT_BYTES -| (mp.len + 1);
                        const clipped = workspace_fs.truncateUtf8(req.prompt, max_body);
                        break :blk std.fmt.allocPrint(a, "{s} {s}", .{ mp, clipped }) catch null;
                    };
                    if (brief_owned) |brief| {
                        defer a.free(brief);
                        if (hooks.postFn(hooks.ctx, a, req.brief_sender, brief, .none)) |post_j| {
                            a.free(post_j);
                        } else |_| {}
                    }
                } else |_| {}
            }
        }

        // 6. Launch the OS thread and initialize the `.jsonl` log ONLY AFTER atomic registration succeeded.
        //    On failure (`Thread.spawn` failure or concurrent shutdown/abort), unlink from `self.workers`,
        //    clean up any worktree created for this spawn, and wake waiters so no ghost remains.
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
            if (w.worktree_path) |wt_path| removeGitWorktree(a, self.io, self.root, wt_path);
            if (unlinked) |u| u.release();
            return err;
        };

        var max_ctx_snap: u64 = worker_types.DEFAULT_MAX_CONTEXT_TOKENS;
        var compact_pct_snap: u8 = req.compact_threshold_pct;
        var cwd_rel_snap_buf: [worker_types.MAX_CWD_REL_BYTES]u8 = @splat(0);
        var cwd_rel_snap_len: usize = 0;
        {
            w.tel.mu.lockUncancelable(self.io);
            max_ctx_snap = w.tel.max_context_tokens;
            compact_pct_snap = w.tel.compact_threshold_pct;
            const cr = w.tel.cwdRelLocked();
            @memcpy(cwd_rel_snap_buf[0..cr.len], cr);
            cwd_rel_snap_len = cr.len;
            w.tel.mu.unlock(self.io);
        }

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.print(
            a,
            "{{\"worker_id\":{f},\"name\":{f},\"flavor\":\"sushi\",\"cwd\":{f},\"cwd_rel\":{f},\"model\":{f},\"access_mode\":{f},\"max_context_tokens\":{d},\"compact_threshold_pct\":{d},\"worktree_rel\":",
            .{
                json_text.Str{ .s = w.id },
                json_text.Str{ .s = w.name },
                json_text.Str{ .s = w.cwd },
                json_text.Str{ .s = cwd_rel_snap_buf[0..cwd_rel_snap_len] },
                json_text.Str{ .s = w.model },
                json_text.Str{ .s = w.access_mode.name() },
                max_ctx_snap,
                compact_pct_snap,
            },
        );
        if (w.worktree_rel) |wr| {
            try out.print(a, "{f}", .{json_text.Str{ .s = wr }});
        } else {
            try out.appendSlice(a, "null");
        }
        try out.appendSlice(a, ",\"state\":\"running\",\"command_id\":\"prompt-1\"}");
        return out.toOwnedSlice(a);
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
            skip_paused: bool,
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

                const match_spec: struct { filter: native_worker.NativeWorker.StateFilter, skip_paused: bool } =
                    if (explicit_target or mention_all)
                        .{ .filter = .any, .skip_paused = false }
                    else if (mention_only_actives and mention_only_idlers) blk: {
                        if (st == .paused) continue;
                        break :blk .{ .filter = .any, .skip_paused = true };
                    } else if (mention_only_actives) blk: {
                        if (st != .running) continue;
                        break :blk .{ .filter = .only_running, .skip_paused = true };
                    } else if (mention_only_idlers) blk: {
                        if (st != .idle and st != .@"error") continue;
                        break :blk .{ .filter = .only_idle, .skip_paused = true };
                    } else continue;

                w.retain();
                matched[matched_len] = .{ .w = w, .filter = match_spec.filter, .skip_paused = match_spec.skip_paused };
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
            const res = if (m.filter == .any and m.skip_paused)
                nw.deliverBoardMessageWithSeqNotPaused(seq, clear_gen, msg, mode)
            else
                nw.deliverBoardMessageWithSeqFiltered(seq, clear_gen, msg, mode, m.filter);
            if (res) |outcome| {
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

    /// Triggers an immediate non-destructive manual compaction pass on worker `target` (by `id` or `name`).
    pub fn compactWorker(self: *WorkerPool, target: []const u8) ![]u8 {
        if (target.len == 0) return error.WorkerNotFound;
        const w = self.findWorker(target) orelse return error.WorkerNotFound;
        defer w.release();
        const nw = w.native orelse return error.WorkerNotRunning;

        w.tel.mu.lockUncancelable(self.io);
        const st = w.tel.state;
        w.tel.mu.unlock(self.io);
        if (st == .exited) return error.WorkerNotRunning;

        nw.requestCompact();
        return std.fmt.allocPrint(
            self.allocator,
            "{{\"worker_id\":{f},\"name\":{f},\"command\":\"compact\",\"state\":{f},\"queued\":true}}",
            .{ json_text.Str{ .s = w.id }, json_text.Str{ .s = w.name }, json_text.Str{ .s = st.name() } },
        );
    }

    /// Pauses an active/idle worker (cancelling any in-flight generation/tool without killing it,
    /// preserving full conversation history for `@steer`, compaction, or `resumeWorker`).
    pub fn pauseWorker(self: *WorkerPool, target: []const u8) ![]u8 {
        if (target.len == 0) return error.WorkerNotFound;
        const w = self.findWorker(target) orelse return error.WorkerNotFound;
        defer w.release();
        const nw = w.native orelse return error.WorkerNotRunning;

        if (!nw.pause()) return error.WorkerNotRunning;
        w.tel.mu.lockUncancelable(self.io);
        const st = w.tel.state;
        w.tel.mu.unlock(self.io);
        return std.fmt.allocPrint(
            self.allocator,
            "{{\"worker_id\":{f},\"name\":{f},\"command\":\"pause\",\"paused\":true,\"state\":{f}}}",
            .{ json_text.Str{ .s = w.id }, json_text.Str{ .s = w.name }, json_text.Str{ .s = st.name() } },
        );
    }

    /// Resumes a `.paused` worker cleanly, preserving conversation history and draining queued steers.
    pub fn resumeWorker(self: *WorkerPool, target: []const u8) ![]u8 {
        if (target.len == 0) return error.WorkerNotFound;
        const w = self.findWorker(target) orelse return error.WorkerNotFound;
        defer w.release();
        const nw = w.native orelse return error.WorkerNotRunning;

        w.tel.mu.lockUncancelable(self.io);
        const before_st = w.tel.state;
        w.tel.mu.unlock(self.io);
        if (before_st == .exited) return error.WorkerNotRunning;

        if (!nw.resumePaused()) return error.WorkerNotPaused;
        w.tel.mu.lockUncancelable(self.io);
        const st = w.tel.state;
        w.tel.mu.unlock(self.io);
        return std.fmt.allocPrint(
            self.allocator,
            "{{\"worker_id\":{f},\"name\":{f},\"command\":\"resume\",\"resumed\":true,\"state\":{f}}}",
            .{ json_text.Str{ .s = w.id }, json_text.Str{ .s = w.name }, json_text.Str{ .s = st.name() } },
        );
    }

    /// Emergency fleet kill switch: terminates and joins every non-exited worker in the pool.
    /// Never holds `self.mu` while joining worker threads.
    pub fn abortAll(self: *WorkerPool) ![]u8 {
        var targets: [MAX_WORKERS]*Worker = undefined;
        var count: usize = 0;

        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            for (self.workers.items) |w| {
                if (count >= MAX_WORKERS) break;
                w.tel.mu.lockUncancelable(self.io);
                const live = w.tel.state != .exited;
                w.tel.mu.unlock(self.io);
                if (!live) continue;
                w.retain();
                targets[count] = w;
                count += 1;
            }
        }
        defer for (targets[0..count]) |w| w.release();

        for (targets[0..count]) |w| {
            w.terminateAndJoin();
        }
        return std.fmt.allocPrint(
            self.allocator,
            "{{\"command\":\"abort_all\",\"aborted\":{d}}}",
            .{count},
        );
    }

    /// Deletes one ended/aborted worker (`target` = worker `id` or `name`) or bulk-deletes all
    /// ended/aborted workers (`target == "ended"`), removing any isolated git worktree owned by
    /// the deleted worker(s) while leaving all board messages intact.
    /// Refuses active/running/idle/paused/error workers with `error.WorkerStillActive`.
    pub fn deleteWorker(self: *WorkerPool, target: []const u8) ![]u8 {
        if (target.len == 0) return error.WorkerNotFound;

        if (std.mem.eql(u8, target, "ended")) {
            var removed: [MAX_WORKERS]*Worker = undefined;
            var removed_len: usize = 0;
            var remaining: usize = 0;

            {
                self.mu.lockUncancelable(self.io);
                defer self.mu.unlock(self.io);
                var write_idx: usize = 0;
                for (self.workers.items) |w| {
                    w.tel.mu.lockUncancelable(self.io);
                    const exited = w.tel.state == .exited;
                    w.tel.mu.unlock(self.io);
                    if (exited and removed_len < MAX_WORKERS) {
                        removed[removed_len] = w;
                        removed_len += 1;
                    } else {
                        self.workers.items[write_idx] = w;
                        write_idx += 1;
                    }
                }
                self.workers.shrinkRetainingCapacity(write_idx);
                remaining = write_idx;
            }

            for (removed[0..removed_len]) |w| {
                w.terminateAndJoin();
                if (w.worktree_path) |wt_path| removeGitWorktree(self.allocator, self.io, self.root, wt_path);
                w.release();
            }

            return std.fmt.allocPrint(
                self.allocator,
                "{{\"command\":\"delete\",\"target\":\"ended\",\"deleted\":{d},\"remaining\":{d}}}",
                .{ removed_len, remaining },
            );
        }

        // Single-worker delete: resolve with `findWorker` priority (exact `id` -> live `name` -> latest exited `name`).
        var removed_worker: ?*Worker = null;
        var remaining: usize = 0;
        {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            var id_idx: ?usize = null;
            var live_name_idx: ?usize = null;
            var exited_name_idx: ?usize = null;
            for (self.workers.items, 0..) |w, idx| {
                if (std.mem.eql(u8, w.id, target)) {
                    id_idx = idx;
                    break;
                }
                if (!std.mem.eql(u8, w.name, target)) continue;
                w.tel.mu.lockUncancelable(self.io);
                const live = w.tel.state != .exited;
                w.tel.mu.unlock(self.io);
                if (live) {
                    live_name_idx = idx;
                } else {
                    exited_name_idx = idx;
                }
            }
            const picked_idx = id_idx orelse live_name_idx orelse exited_name_idx orelse return error.WorkerNotFound;
            const picked = self.workers.items[picked_idx];
            picked.tel.mu.lockUncancelable(self.io);
            const is_exited = picked.tel.state == .exited;
            picked.tel.mu.unlock(self.io);
            if (!is_exited) return error.WorkerStillActive;

            removed_worker = self.workers.orderedRemove(picked_idx);
            remaining = self.workers.items.len;
        }

        const w = removed_worker.?;
        defer w.release();
        w.terminateAndJoin();
        if (w.worktree_path) |wt_path| removeGitWorktree(self.allocator, self.io, self.root, wt_path);
        return std.fmt.allocPrint(
            self.allocator,
            "{{\"command\":\"delete\",\"worker_id\":{f},\"name\":{f},\"deleted\":1,\"remaining\":{d}}}",
            .{ json_text.Str{ .s = w.id }, json_text.Str{ .s = w.name }, remaining },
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
            queued_steers = nw.steer_queue.len;
            queued_follow_ups = nw.follow_up_queue.len;
        }

        w.tel.mu.lockUncancelable(self.io);
        defer w.tel.mu.unlock(self.io);

        try out.print(
            a,
            "{{\"worker_id\":{f},\"name\":{f},\"flavor\":\"sushi\",\"model\":{f},\"access_mode\":{f},\"cwd_rel\":{f},\"worktree_rel\":",
            .{
                json_text.Str{ .s = w.id },
                json_text.Str{ .s = w.name },
                json_text.Str{ .s = w.model },
                json_text.Str{ .s = w.access_mode.name() },
                json_text.Str{ .s = w.tel.cwdRelLocked() },
            },
        );
        if (w.worktree_rel) |wr| {
            try out.print(a, "{f}", .{json_text.Str{ .s = wr }});
        } else {
            try out.appendSlice(a, "null");
        }
        if (include_details) {
            try out.print(a, ",\"cwd\":{f}", .{json_text.Str{ .s = w.cwd }});
        }
        const stall_sec = w.tel.refreshStallSecLocked();
        const active_sec = w.tel.activeSecLocked();
        const last_cm = w.tel.lastCompactModelLocked();
        try out.print(
            a,
            ",\"state\":{f},\"turns\":{d},\"burst_turns\":{d},\"turn_budget\":{d},\"max_turns\":{d},\"tool_calls\":{d},\"thinking_chars\":{d},\"streaming_chars\":{d},\"last_event_ms\":{d},\"queued_steers\":{d},\"queued_follow_ups\":{d},\"max_context_tokens\":{d},\"context_tokens\":{d},\"ctx_pct\":{d},\"compact_threshold_pct\":{d},\"compactions\":{d},\"compacting\":{s},\"last_compact_model\":",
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
                w.tel.max_context_tokens,
                w.tel.context_tokens,
                w.tel.ctx_pct,
                w.tel.compact_threshold_pct,
                w.tel.compactions,
                if (w.tel.compacting) "true" else "false",
            },
        );
        if (last_cm.len > 0) {
            try out.print(a, "{f}", .{json_text.Str{ .s = last_cm }});
        } else {
            try out.appendSlice(a, "null");
        }
        try out.print(
            a,
            ",\"stall_sec\":{d},\"active_sec\":{d},\"prompt_tokens\":{d},\"completion_tokens\":{d},\"cached_tokens\":{d}",
            .{
                stall_sec,
                active_sec,
                w.tel.prompt_tokens,
                w.tel.completion_tokens,
                w.tel.cached_tokens,
            },
        );
        if (w.tel.active_tool) |at| {
            try out.print(a, ",\"active_tool\":{f}", .{json_text.Str{ .s = at }});
        }
        if (w.tel.last_error) |le| {
            try out.print(a, ",\"last_error\":{f}", .{json_text.Str{ .s = le }});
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

const GitWorktreeResult = struct {
    worktree_path: []u8,
    worktree_rel: []u8,
    effective_cwd: []u8,
};

fn runGitStdout(allocator: std.mem.Allocator, io: std.Io, argv: []const []const u8) ?[]u8 {
    const r = std.process.run(allocator, io, .{
        .argv = argv,
        .stdout_limit = .limited(64 * 1024),
        .stderr_limit = .limited(64 * 1024),
    }) catch return null;
    allocator.free(r.stderr);
    const ok = switch (r.term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (ok) return r.stdout;
    allocator.free(r.stdout);
    return null;
}

fn verifyGitRepoWithHead(allocator: std.mem.Allocator, io: std.Io, root: []const u8) !void {
    const inside_out = runGitStdout(allocator, io, &.{ "git", "-C", root, "rev-parse", "--is-inside-work-tree" }) orelse
        return error.NotAGitRepository;
    defer allocator.free(inside_out);
    if (!std.mem.eql(u8, std.mem.trim(u8, inside_out, " \t\r\n"), "true")) {
        return error.NotAGitRepository;
    }

    const head_out = runGitStdout(allocator, io, &.{ "git", "-C", root, "rev-parse", "--verify", "HEAD" }) orelse
        return error.GitNoCommits;
    allocator.free(head_out);
}

/// Creates a detached isolated git worktree under `<root>/.sushi-worktrees/<worker_name>` at `HEAD`.
/// 100% project-agnostic: checks `git rev-parse --is-inside-work-tree` and `HEAD` first, returning
/// clean typed errors (`NotAGitRepository`, `GitNoCommits`, `WorktreeExists`, `WorktreeCreateFailed`)
/// on non-git or empty directories. Cleans up any partially created worktree on error.
fn createGitWorktree(
    allocator: std.mem.Allocator,
    io: std.Io,
    root: []const u8,
    worker_name: []const u8,
    cwd_rel: []const u8,
) !GitWorktreeResult {
    // Guard worker_name safety again at the worktree boundary (no slashes, no dots, no traversal).
    if (!isValidWorkerName(worker_name)) return error.InvalidWorkerName;
    if (std.mem.indexOfAny(u8, worker_name, "/\\.") != null) return error.InvalidWorkerName;

    // 1. Verify `root` is inside a git working tree with at least one commit (`HEAD`).
    try verifyGitRepoWithHead(allocator, io, root);

    // Optional monorepo subdir prefix when `--mcp-root` points inside a subdirectory of a git repo.
    const prefix_out = runGitStdout(allocator, io, &.{ "git", "-C", root, "rev-parse", "--show-prefix" });
    defer if (prefix_out) |p| allocator.free(p);
    const git_prefix = if (prefix_out) |p|
        std.mem.trimEnd(u8, std.mem.trim(u8, p, " \t\r\n"), "/")
    else
        "";

    // 2. Ensure `<root>/.sushi-worktrees` exists and stays strictly inside `root` (no symlink escape).
    {
        var root_dir = std.Io.Dir.openDirAbsolute(io, root, .{}) catch return error.WorktreeCreateFailed;
        defer root_dir.close(io);
        root_dir.createDir(io, WORKTREES_DIR_NAME, .default_dir) catch |err| switch (err) {
            error.PathAlreadyExists => {},
            else => return error.WorktreeCreateFailed,
        };
    }
    const wt_parent_joined = try std.fs.path.join(allocator, &.{ root, WORKTREES_DIR_NAME });
    defer allocator.free(wt_parent_joined);
    const wt_parent_real = std.Io.Dir.realPathFileAbsoluteAlloc(io, wt_parent_joined, allocator) catch
        return error.WorktreeCreateFailed;
    defer allocator.free(wt_parent_real);
    const parent_rel = workspace_fs.withinRoot(root, wt_parent_real) orelse return error.CwdOutsideWorkspace;
    if (!std.mem.eql(u8, parent_rel, WORKTREES_DIR_NAME)) return error.CwdOutsideWorkspace;

    // 3. Refuse collisions with an already-existing worktree directory of the same name.
    const wt_target = try std.fs.path.join(allocator, &.{ wt_parent_real, worker_name });
    defer allocator.free(wt_target);
    if (std.Io.Dir.accessAbsolute(io, wt_target, .{})) |_| {
        return error.WorktreeExists;
    } else |_| {}

    // 4. Create detached worktree at `HEAD` (never pollutes user's git branch namespace).
    const add_out = runGitStdout(allocator, io, &.{ "git", "-C", root, "worktree", "add", "--detach", wt_target, "HEAD" }) orelse
        return error.WorktreeCreateFailed;
    allocator.free(add_out);

    const wt_real_z = std.Io.Dir.realPathFileAbsoluteAlloc(io, wt_target, allocator) catch {
        removeGitWorktree(allocator, io, root, wt_target);
        return error.WorktreeCreateFailed;
    };
    defer allocator.free(wt_real_z);

    var wt_real_owned: ?[]u8 = allocator.dupe(u8, wt_real_z) catch |err| {
        removeGitWorktree(allocator, io, root, wt_real_z);
        return err;
    };
    errdefer if (wt_real_owned) |p| {
        removeGitWorktree(allocator, io, root, p);
        allocator.free(p);
    };

    var wt_rel_owned: ?[]u8 = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ WORKTREES_DIR_NAME, worker_name });
    errdefer if (wt_rel_owned) |p| allocator.free(p);

    // 5. Resolve effective `cwd` inside the new worktree (preserving `git_prefix` and optional `cwd_rel`).
    const sub_rel_owned: ?[]u8 = if (git_prefix.len > 0 and cwd_rel.len > 0)
        try std.fmt.allocPrint(allocator, "{s}/{s}", .{ git_prefix, cwd_rel })
    else if (git_prefix.len > 0)
        try allocator.dupe(u8, git_prefix)
    else if (cwd_rel.len > 0)
        try allocator.dupe(u8, cwd_rel)
    else
        null;
    defer if (sub_rel_owned) |s| allocator.free(s);

    var effective_cwd_owned: ?[]u8 = if (sub_rel_owned) |sub_rel| blk: {
        switch (try workspace_fs.confinePath(allocator, io, wt_real_owned.?, sub_rel, workspace_fs.repl_policy)) {
            .ok => |p| break :blk p,
            .refused => return error.CwdNotDirectory,
        }
    } else try allocator.dupe(u8, wt_real_owned.?);
    errdefer if (effective_cwd_owned) |p| allocator.free(p);
    {
        var dir = std.Io.Dir.openDirAbsolute(io, effective_cwd_owned.?, .{}) catch return error.CwdNotDirectory;
        dir.close(io);
    }

    const res: GitWorktreeResult = .{
        .worktree_path = wt_real_owned.?,
        .worktree_rel = wt_rel_owned.?,
        .effective_cwd = effective_cwd_owned.?,
    };
    wt_real_owned = null;
    wt_rel_owned = null;
    effective_cwd_owned = null;
    return res;
}

/// Best-effort cleanup of an isolated git worktree created under `<root>/.sushi-worktrees/<name>`.
/// Strictly refuses traversal (`..`, `.`), invalid/flag-like names, symlinked `.sushi-worktrees`
/// parents escaping `root`, and symlinked leaf entries (unlinking only the symlink, never `deleteTree`).
pub fn removeGitWorktree(allocator: std.mem.Allocator, io: std.Io, root: []const u8, wt_path: []const u8) void {
    const rel = workspace_fs.withinRoot(root, wt_path) orelse return;
    if (!std.mem.startsWith(u8, rel, WORKTREES_DIR_NAME ++ "/")) return;
    const leaf = rel[(WORKTREES_DIR_NAME ++ "/").len..];
    // Reject `.`, `..`, `/`, `\`, leading `-`, and any non-worker-name leaf.
    if (!isValidWorkerName(leaf)) return;
    if (std.mem.indexOfAny(u8, leaf, "/\\.") != null) return;

    // Verify `<root>/.sushi-worktrees` is a real directory strictly confined inside `root`
    // (blocks a full_access worker swapping `.sushi-worktrees` for an external symlink).
    const wt_parent_joined = std.fs.path.join(allocator, &.{ root, WORKTREES_DIR_NAME }) catch return;
    defer allocator.free(wt_parent_joined);
    const wt_parent_real = std.Io.Dir.realPathFileAbsoluteAlloc(io, wt_parent_joined, allocator) catch return;
    defer allocator.free(wt_parent_real);
    const parent_rel = workspace_fs.withinRoot(root, wt_parent_real) orelse return;
    if (!std.mem.eql(u8, parent_rel, WORKTREES_DIR_NAME)) return;

    var parent_dir = std.Io.Dir.openDirAbsolute(io, wt_parent_real, .{}) catch return;
    defer parent_dir.close(io);

    // Inspect leaf WITHOUT following symlinks: if a worker replaced the leaf directory with a symlink,
    // unlink ONLY the symlink itself and never invoke `git worktree remove` or `deleteTree` through it.
    const st = parent_dir.statFile(io, leaf, .{ .follow_symlinks = false }) catch |err| switch (err) {
        error.FileNotFound => {
            if (runGitStdout(allocator, io, &.{ "git", "-C", root, "worktree", "prune" })) |out| {
                allocator.free(out);
            }
            return;
        },
        else => return,
    };
    if (st.kind == .sym_link) {
        parent_dir.deleteFile(io, leaf) catch {};
        if (runGitStdout(allocator, io, &.{ "git", "-C", root, "worktree", "prune" })) |out| {
            allocator.free(out);
        }
        return;
    }
    if (st.kind != .directory) return;

    const wt_child_abs = std.fs.path.join(allocator, &.{ wt_parent_real, leaf }) catch return;
    defer allocator.free(wt_child_abs);

    if (runGitStdout(allocator, io, &.{ "git", "-C", root, "worktree", "remove", "--force", wt_child_abs })) |out| {
        allocator.free(out);
    }
    if (runGitStdout(allocator, io, &.{ "git", "-C", root, "worktree", "prune" })) |out| {
        allocator.free(out);
    }
    // Fallback directory removal only if the real directory still exists under `.sushi-worktrees/`.
    const st_after = parent_dir.statFile(io, leaf, .{ .follow_symlinks = false }) catch return;
    if (st_after.kind == .directory) {
        parent_dir.deleteTree(io, leaf) catch {};
    }
}

pub const DiscoveredModelInfo = struct {
    id: []u8,
    max_context_tokens: ?u64 = null,
};

fn discoverDefaultModelInfo(
    allocator: std.mem.Allocator,
    io: std.Io,
    sushi_url: []const u8,
    api_key: ?[]const u8,
    cancel_slot: ?*mcp_http.CancelSlot,
) ?DiscoveredModelInfo {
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
    return parseDefaultModelInfo(allocator, resp.body);
}

fn extractModelMaxContext(obj: std.json.ObjectMap) ?u64 {
    for ([_][]const u8{ "max_model_len", "context_length", "max_context_tokens" }) |k| {
        if (obj.get(k)) |v| {
            if (v == .integer and v.integer > 0) return std.math.cast(u64, v.integer);
        }
    }
    return null;
}

/// Picks the first `"loaded": true` model id (and `max_model_len`) from `/v1/models`,
/// falling back to the first listed model id.
pub fn parseDefaultModelInfo(allocator: std.mem.Allocator, body: []const u8) ?DiscoveredModelInfo {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const data = parsed.value.object.get("data") orelse return null;
    if (data != .array) return null;

    var fallback_id: ?[]const u8 = null;
    var fallback_ctx: ?u64 = null;
    for (data.array.items) |item| {
        if (item != .object) continue;
        const id_v = item.object.get("id") orelse continue;
        if (id_v != .string or id_v.string.len == 0) continue;
        const loaded = if (item.object.get("loaded")) |v| (v == .bool and v.bool) else false;
        const ctx = extractModelMaxContext(item.object);
        if (loaded) {
            return .{
                .id = allocator.dupe(u8, id_v.string) catch return null,
                .max_context_tokens = ctx,
            };
        }
        if (fallback_id == null) {
            fallback_id = id_v.string;
            fallback_ctx = ctx;
        }
    }
    if (fallback_id) |id| {
        return .{
            .id = allocator.dupe(u8, id) catch return null,
            .max_context_tokens = fallback_ctx,
        };
    }
    return null;
}

/// Picks the first `"loaded": true` model id from `/v1/models`, falling back to the first model id.
pub fn parseDefaultModel(allocator: std.mem.Allocator, body: []const u8) ?[]u8 {
    const info = parseDefaultModelInfo(allocator, body) orelse return null;
    return info.id;
}
