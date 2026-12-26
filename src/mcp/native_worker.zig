//! Built-in minimal 6-tool native coding agent actor loop (`flavor = .sushi`, Pure Zig, MLX-free).
//!
//! Runs a single dedicated worker thread per active worker talking directly to Sushi's
//! OpenAI-compatible `/v1/chat/completions` (`"stream": true`, `"stream_options": {"include_usage": true}`,
//! `"prompt_cache_key": worker_id`) with strictly append-only message history for maximum KV prefix-cache reuse.
//!
//! Modular layout:
//! - `worker_types.zig`: shared enums, telemetry, turn-budget policy, history & spawn config.
//! - `worker_tools.zig`: project-agnostic confined file/bash tools, RO/RW policy gate, schemas & uniform clipping.
//! - `sse_client.zig`: SSE turn streaming, incremental tool-call accumulator, and runaway-thinking watchdog.
//! - `native_worker.zig` (this file): thin worker lifecycle, mailbox/steer/follow-up, board cursor, and actor loop.
const std = @import("std");
pub const posix = std.posix;
const json_text = @import("../text/json_text.zig");
pub const compactor = @import("compactor.zig");
const mcp_http = @import("http_client.zig");
const sse_client = @import("sse_client.zig");
const worker_log = @import("worker_log.zig");
const worker_tools = @import("worker_tools.zig");
const worker_types = @import("worker_types.zig");

// ── Public Re-Exports (Stable Facade for worker_pool, stdio, & tests) ───

pub const MAX_RECENT_EVENTS = worker_types.MAX_RECENT_EVENTS;
pub const MAX_EVENT_FIELD_BYTES = worker_types.MAX_EVENT_FIELD_BYTES;
pub const MAX_ASSISTANT_TEXT_BYTES = worker_types.MAX_ASSISTANT_TEXT_BYTES;
pub const MAX_TURNS_PER_BURST = worker_types.MAX_TURNS_PER_BURST;
pub const MAX_TURNS_LIMIT = worker_types.MAX_TURNS_LIMIT;
pub const MAX_TURNS_TOPUP_LIMIT = worker_types.MAX_TURNS_TOPUP_LIMIT;
pub const MIN_TURNS_PER_BURST = worker_types.MIN_TURNS_PER_BURST;
pub const TURNS_NUDGE_NUM = worker_types.TURNS_NUDGE_NUM;
pub const TURNS_NUDGE_DEN = worker_types.TURNS_NUDGE_DEN;
pub const STEER_TURN_EXTENSION = worker_types.STEER_TURN_EXTENSION;
pub const MAX_TOOL_CALLS_PER_TURN = worker_types.MAX_TOOL_CALLS_PER_TURN;
pub const DEFAULT_MAX_CONTEXT_TOKENS = worker_types.DEFAULT_MAX_CONTEXT_TOKENS;
pub const DEFAULT_COMPACT_THRESHOLD_PCT = worker_types.DEFAULT_COMPACT_THRESHOLD_PCT;
pub const MIN_COMPACT_THRESHOLD_PCT = worker_types.MIN_COMPACT_THRESHOLD_PCT;
pub const MAX_COMPACT_THRESHOLD_PCT = worker_types.MAX_COMPACT_THRESHOLD_PCT;
pub const DEFAULT_COMPACT_TIMEOUT_SEC = worker_types.DEFAULT_COMPACT_TIMEOUT_SEC;

pub const isValidCompactThresholdPct = worker_types.isValidCompactThresholdPct;
pub const normalizeCompactThresholdPct = worker_types.normalizeCompactThresholdPct;
pub const computeCtxPct = worker_types.computeCtxPct;
pub const shouldAutoCompact = worker_types.shouldAutoCompact;
pub const FastModelResolveFn = worker_types.FastModelResolveFn;
pub const FastModelResolver = worker_types.FastModelResolver;

pub const nudgeTurnFor = worker_types.nudgeTurnFor;
pub const shouldResetNudge = worker_types.shouldResetNudge;
pub const TurnBudgetUpdate = worker_types.TurnBudgetUpdate;
pub const TurnBudgetResult = worker_types.TurnBudgetResult;
pub const validateTurnBudgetUpdate = worker_types.validateTurnBudgetUpdate;
pub const extendTurnBudget = worker_types.extendTurnBudget;
pub const buildWrapUpNudge = worker_types.buildWrapUpNudge;

pub const AccessMode = worker_types.AccessMode;
pub const WorkerState = worker_types.WorkerState;
pub const DeliveryMode = worker_types.DeliveryMode;
pub const BoardPostFn = worker_types.BoardPostFn;
pub const BoardReadFn = worker_types.BoardReadFn;
pub const UnreadInfo = worker_types.UnreadInfo;
pub const BoardUnreadFn = worker_types.BoardUnreadFn;
pub const BoardHooks = worker_types.BoardHooks;
pub const truncateUtf8 = worker_types.truncateUtf8;
pub const Telemetry = worker_types.Telemetry;
pub const ToolCall = worker_types.ToolCall;
pub const HistoryMsg = worker_types.HistoryMsg;
pub const rollbackHistoryTo = worker_types.rollbackHistoryTo;
pub const SamplingParams = worker_types.SamplingParams;
pub const ToolExecResult = worker_types.ToolExecResult;
pub const SpawnConfig = worker_types.SpawnConfig;
const QueuedPrompt = worker_types.QueuedPrompt;

pub const MAX_THINKING_CHARS_PER_TURN = sse_client.MAX_THINKING_CHARS_PER_TURN;
pub const THINKING_LOOP_MIN_WINDOW = sse_client.THINKING_LOOP_MIN_WINDOW;
pub const THINKING_LOOP_MAX_WINDOW = sse_client.THINKING_LOOP_MAX_WINDOW;
pub const THINKING_LOOP_REPEATS = sse_client.THINKING_LOOP_REPEATS;
pub const MAX_WATCHDOG_RECOVERIES = sse_client.MAX_WATCHDOG_RECOVERIES;
pub const WATCHDOG_RECOVERY_MSG = sse_client.WATCHDOG_RECOVERY_MSG;
pub const detectThinkingLoop = sse_client.detectThinkingLoop;
pub const detectCountingLoop = sse_client.detectCountingLoop;
pub const PendingToolCall = sse_client.PendingToolCall;
pub const materializeToolCalls = sse_client.materializeToolCalls;
pub const SseTurnAcc = sse_client.SseTurnAcc;

pub const CLIP_HEAD_BYTES = worker_tools.CLIP_HEAD_BYTES;
pub const CLIP_TAIL_BYTES = worker_tools.CLIP_TAIL_BYTES;
pub const MAX_TOOL_OUTPUT_BYTES = worker_tools.MAX_TOOL_OUTPUT_BYTES;
pub const MAX_READ_LINES = worker_tools.MAX_READ_LINES;
pub const MAX_READ_OUTPUT_BYTES = worker_tools.MAX_READ_OUTPUT_BYTES;
pub const MAX_FILE_LOAD_BYTES = worker_tools.MAX_FILE_LOAD_BYTES;
pub const BASH_DEFAULT_TIMEOUT_MS = worker_tools.BASH_DEFAULT_TIMEOUT_MS;
pub const BASH_MIN_TIMEOUT_MS = worker_tools.BASH_MIN_TIMEOUT_MS;
pub const BASH_MAX_TIMEOUT_MS = worker_tools.BASH_MAX_TIMEOUT_MS;
pub const BASH_HEAD_BYTES = worker_tools.BASH_HEAD_BYTES;
pub const BASH_TAIL_BYTES = worker_tools.BASH_TAIL_BYTES;
pub const GREP_MAX_PATTERN_BYTES = worker_tools.GREP_MAX_PATTERN_BYTES;
pub const GREP_DEFAULT_MATCHES = worker_tools.GREP_DEFAULT_MATCHES;
pub const GREP_MAX_MATCHES = worker_tools.GREP_MAX_MATCHES;
pub const GREP_MAX_FILE_BYTES = worker_tools.GREP_MAX_FILE_BYTES;
pub const GREP_MAX_FILES = worker_tools.GREP_MAX_FILES;
pub const GREP_MAX_DEPTH = worker_tools.GREP_MAX_DEPTH;
pub const GREP_MAX_OUTPUT_BYTES = worker_tools.GREP_MAX_OUTPUT_BYTES;
pub const GREP_MAX_LINE_BYTES = worker_tools.GREP_MAX_LINE_BYTES;

pub const Confined = worker_tools.Confined;
pub const confineCodingPath = worker_tools.confineCodingPath;
pub const confineCodingWriteTarget = worker_tools.confineCodingWriteTarget;
pub const openRegularFile = worker_tools.openRegularFile;
pub const openRegularFileAt = worker_tools.openRegularFileAt;
pub const ToolAllowlist = worker_tools.ToolAllowlist;
pub const appendToolsJson = worker_tools.appendToolsJson;
pub const buildSystemPrompt = worker_tools.buildSystemPrompt;
pub const buildChatRequestJson = worker_tools.buildChatRequestJson;
pub const HeadTailCapture = worker_tools.HeadTailCapture;
pub const clipHeadTail = worker_tools.clipHeadTail;
pub const clipOutputOwned = worker_tools.clipOutputOwned;
pub const execReadFile = worker_tools.execReadFile;
pub const execGrep = worker_tools.execGrep;
pub const execEditFile = worker_tools.execEditFile;

// ── NativeWorker Actor Loop ─────────────────────────────────────────────

pub const NativeWorker = struct {
    pub const DeliverOutcome = worker_types.DeliverOutcome;
    pub const StateFilter = worker_types.StateFilter;

    allocator: std.mem.Allocator,
    io: std.Io,
    tel: *Telemetry,

    worker_id: []u8,
    worker_name: []u8,
    cwd: []u8,
    model: []u8,
    sushi_url: []u8,
    api_key: ?[]u8,
    thinking: ?[]u8,
    system_prompt_text: []u8,
    access_mode: AccessMode = .full_access,
    allow: ToolAllowlist,
    board_hooks: ?BoardHooks,
    sampling: SamplingParams = .{},
    max_turns: u64,
    max_context_tokens: u64 = DEFAULT_MAX_CONTEXT_TOKENS,
    query_model_max_context: bool = false,
    compact_threshold_pct: u8 = DEFAULT_COMPACT_THRESHOLD_PCT,
    fast_model_resolver: ?FastModelResolver = null,
    compact_timeout_sec: i64 = DEFAULT_COMPACT_TIMEOUT_SEC,

    // Worker-thread-only board unread cursor, turn number, & compaction tracking (no mutex needed).
    last_seen_board_seq: u64 = 0,
    last_notified_board_seq: u64 = 0,
    last_board_clear_gen: u64 = 0,
    current_turn: u64 = 0,
    last_context_tokens: u64 = 0,
    last_compaction_turn: ?u64 = null,
    last_auto_compact_turn: ?u64 = null,
    delivered_mention_seqs: [64]u64 = @splat(0),
    delivered_mention_len: usize = 0,

    // Self-pipe (`abort_pipe[0]` polled inside `bash`, `abort_pipe[1]` poked on abort/terminate).
    abort_pipe: [2]posix.fd_t,
    turn_cancel: mcp_http.CancelSlot = .{},

    // Protects `active_bash_pgid` for immediate `-pgid` process-group signaling.
    proc_mu: std.Io.Mutex = .init,
    active_bash_pgid: posix.pid_t = 0,

    // Serializes `terminateAndJoin` against concurrent `abort(true)` + `shutdownAll()`.
    terminate_mu: std.Io.Mutex = .init,
    thread: ?std.Thread = null,

    // Mailbox (`mailbox_mu` -> `tel.mu` lock order; never reversed).
    mailbox_mu: std.Io.Mutex = .init,
    mailbox_cv: std.Io.Condition = .init,
    steer_queue: std.Deque(QueuedPrompt) = .empty,
    follow_up_queue: std.Deque(QueuedPrompt) = .empty,
    control: ControlState = .{ .running = .{} },
    cmd_seq: u64 = 0,

    /// Mutually exclusive worker control state (guarded by `mailbox_mu`).
    /// Replaces 6 independent control booleans so impossible combinations (e.g.
    /// paused + resuming, terminating + compacting, aborting + paused) are
    /// unrepresentable at compile time.
    pub const ControlState = union(enum) {
        running: struct { compact_pending: bool = false },
        pausing: struct { compact_pending: bool = false },
        paused: struct { compact_pending: bool = false },
        resuming: struct { compact_pending: bool = false },
        aborting,
        terminating,

        pub fn isTerminating(self: ControlState) bool {
            return self == .terminating;
        }

        pub fn isAborting(self: ControlState) bool {
            return self == .aborting;
        }

        pub fn isAbortedOrTerminating(self: ControlState) bool {
            return self == .terminating or self == .aborting;
        }

        pub fn isPauseRequested(self: ControlState) bool {
            return self == .pausing;
        }

        pub fn isPausedOrPausing(self: ControlState) bool {
            return self == .pausing or self == .paused;
        }

        pub fn cancelsInflight(self: ControlState) bool {
            return switch (self) {
                .terminating, .aborting, .pausing => true,
                .running, .paused, .resuming => false,
            };
        }

        pub fn compactPending(self: ControlState) bool {
            return switch (self) {
                .running => |s| s.compact_pending,
                .pausing => |s| s.compact_pending,
                .paused => |s| s.compact_pending,
                .resuming => |s| s.compact_pending,
                .aborting, .terminating => false,
            };
        }

        pub fn setCompactPending(self: *ControlState, pending: bool) void {
            switch (self.*) {
                .running => |*s| s.compact_pending = pending,
                .pausing => |*s| s.compact_pending = pending,
                .paused => |*s| s.compact_pending = pending,
                .resuming => |*s| s.compact_pending = pending,
                .aborting, .terminating => {},
            }
        }

        pub fn consumeCompactPending(self: *ControlState) bool {
            if (!self.compactPending()) return false;
            self.setCompactPending(false);
            return true;
        }

        pub fn clearResuming(self: *ControlState) void {
            switch (self.*) {
                .resuming => |s| self.* = .{ .running = .{ .compact_pending = s.compact_pending } },
                else => {},
            }
        }
    };

    /// Constructs a `NativeWorker` and initializes its mailbox and telemetry state without
    /// creating a disk `.jsonl` log or spawning its OS thread yet. Callers (e.g. `WorkerPool.spawn`)
    /// can register the worker atomically first, then call `launch()` to create the log and start
    /// the thread (or `deinit()` on rejection with zero filesystem or thread side effects).
    pub fn create(allocator: std.mem.Allocator, io: std.Io, tel: *Telemetry, cfg: SpawnConfig) !*NativeWorker {
        var abort_pipe: [2]posix.fd_t = undefined;
        if (std.c.pipe(&abort_pipe) != 0) return error.PipeFailed;
        errdefer {
            _ = std.c.close(abort_pipe[0]);
            _ = std.c.close(abort_pipe[1]);
        }
        for (abort_pipe) |fd| {
            _ = std.c.fcntl(fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
            const cur_fl = std.c.fcntl(fd, std.c.F.GETFL, @as(c_int, 0));
            if (cur_fl >= 0) {
                const nonblock: c_int = @bitCast(posix.O{ .NONBLOCK = true });
                _ = std.c.fcntl(fd, std.c.F.SETFL, cur_fl | nonblock);
            }
        }

        const allow = ToolAllowlist.parseForAccess(cfg.tools, cfg.board_hooks != null, cfg.access_mode);
        const sys_prompt = try buildSystemPrompt(
            allocator,
            cfg.worker_name,
            cfg.cwd,
            allow,
            cfg.system_prompt,
            cfg.append_system_prompt,
        );
        errdefer allocator.free(sys_prompt);

        const worker_id = try allocator.dupe(u8, cfg.worker_id);
        errdefer allocator.free(worker_id);
        const worker_name = try allocator.dupe(u8, cfg.worker_name);
        errdefer allocator.free(worker_name);
        const cwd = try allocator.dupe(u8, cfg.cwd);
        errdefer allocator.free(cwd);
        const model = try allocator.dupe(u8, cfg.model);
        errdefer allocator.free(model);
        const sushi_url = try allocator.dupe(u8, cfg.sushi_url);
        errdefer allocator.free(sushi_url);
        const api_key: ?[]u8 = if (cfg.api_key) |k| (if (k.len > 0) try allocator.dupe(u8, k) else null) else null;
        errdefer if (api_key) |k| allocator.free(k);
        const thinking: ?[]u8 = if (cfg.thinking) |t| (if (t.len > 0) try allocator.dupe(u8, t) else null) else null;
        errdefer if (thinking) |t| allocator.free(t);
        const init_prompt = try allocator.dupe(u8, cfg.initial_prompt);
        errdefer allocator.free(init_prompt);

        const self = try allocator.create(NativeWorker);
        errdefer allocator.destroy(self);

        const init_max_turns = @min(@max(MIN_TURNS_PER_BURST, cfg.max_turns), MAX_TURNS_LIMIT);
        const init_max_ctx: u64 = if (cfg.max_context_tokens) |mc|
            (if (mc > 0) mc else DEFAULT_MAX_CONTEXT_TOKENS)
        else
            DEFAULT_MAX_CONTEXT_TOKENS;
        const init_compact_pct = normalizeCompactThresholdPct(cfg.compact_threshold_pct);
        const init_compact_timeout: i64 = if (cfg.compact_timeout_sec > 0) cfg.compact_timeout_sec else DEFAULT_COMPACT_TIMEOUT_SEC;

        self.* = .{
            .allocator = allocator,
            .io = io,
            .tel = tel,
            .worker_id = worker_id,
            .worker_name = worker_name,
            .cwd = cwd,
            .model = model,
            .sushi_url = sushi_url,
            .api_key = api_key,
            .thinking = thinking,
            .system_prompt_text = sys_prompt,
            .access_mode = cfg.access_mode,
            .allow = allow,
            .board_hooks = cfg.board_hooks,
            .sampling = cfg.sampling,
            .max_turns = init_max_turns,
            .max_context_tokens = init_max_ctx,
            .query_model_max_context = cfg.query_model_max_context and (cfg.max_context_tokens == null or cfg.max_context_tokens.? == 0),
            .compact_threshold_pct = init_compact_pct,
            .fast_model_resolver = cfg.fast_model_resolver,
            .compact_timeout_sec = init_compact_timeout,
            .abort_pipe = abort_pipe,
        };
        self.follow_up_queue.pushBack(allocator, .{ .text = init_prompt }) catch |err| {
            // Cleanup handled by outer errdefers; `follow_up_queue` has 0 items.
            return err;
        };

        // Mark running before registration/thread launch so an immediate `status(wait_ms=...)` blocks cleanly.
        tel.mu.lockUncancelable(io);
        tel.setStateLocked(.running);
        tel.burst_turns = 0;
        tel.turn_budget = init_max_turns;
        tel.max_turns = init_max_turns;
        tel.max_context_tokens = init_max_ctx;
        tel.context_tokens = 0;
        tel.ctx_pct = 0;
        tel.compact_threshold_pct = init_compact_pct;
        if (cfg.cwd_rel) |rel| tel.setCwdRelLocked(rel);
        tel.last_event_ms = std.Io.Timestamp.now(io, .real).toMilliseconds();
        tel.mu.unlock(io);

        return self;
    }

    /// Spawns `workerMain` and initializes the disk `.jsonl` log. Serialized with
    /// `terminateAndJoin()` via `terminate_mu` -> `mailbox_mu`.
    pub fn launch(self: *NativeWorker, initial_prompt: []const u8) !void {
        self.terminate_mu.lockUncancelable(self.io);
        defer self.terminate_mu.unlock(self.io);

        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);

        if (self.control.isTerminating()) return error.ShuttingDown;
        if (self.thread != null) return;

        self.thread = try std.Thread.spawn(.{}, workerMain, .{self});

        self.tel.initLog(self.worker_id, self.worker_name) catch {};
        {
            const spawn_sum = std.fmt.allocPrint(self.allocator, "spawned sushi worker (model={s} cwd={s})", .{ self.model, self.cwd }) catch null;
            defer if (spawn_sum) |s| self.allocator.free(s);
            self.tel.appendLog(.{
                .turn = 0,
                .category = .lifecycle,
                .kind = "spawn",
                .summary = spawn_sum orelse "spawned sushi worker",
                .text = initial_prompt,
            });
        }
    }

    pub fn start(allocator: std.mem.Allocator, io: std.Io, tel: *Telemetry, cfg: SpawnConfig) !*NativeWorker {
        const self = try create(allocator, io, tel, cfg);
        errdefer self.deinit();
        try self.launch(cfg.initial_prompt);
        return self;
    }

    fn pokeAbortPipe(self: *NativeWorker) void {
        const b = [1]u8{'a'};
        _ = std.c.write(self.abort_pipe[1], &b, 1);
    }

    fn drainAbortPipe(self: *NativeWorker) void {
        var drain: [64]u8 = undefined;
        while (std.c.read(self.abort_pipe[0], &drain, drain.len) > 0) {}
    }

    fn signalActiveBash(self: *NativeWorker, sig: posix.SIG) void {
        self.proc_mu.lockUncancelable(self.io);
        defer self.proc_mu.unlock(self.io);
        const pgid = self.active_bash_pgid;
        if (pgid > 0) {
            _ = std.c.kill(-pgid, sig);
            _ = std.c.kill(pgid, sig);
        }
    }

    /// Frees the owned prompt texts of a queue (both are `std.Deque`, so items are indexed via `at`).
    fn freeQueuedTexts(self: *NativeWorker, queue: *std.Deque(QueuedPrompt)) void {
        var it = queue.iterator();
        while (it.next()) |m| self.allocator.free(m.text);
    }

    /// Frees every queued prompt text and empties the queue, keeping its capacity.
    fn clearQueuedTexts(self: *NativeWorker, queue: *std.Deque(QueuedPrompt)) void {
        while (queue.popFront()) |m| self.allocator.free(m.text);
    }

    pub fn queuedSteers(self: *NativeWorker) usize {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        return self.steer_queue.len;
    }

    pub fn queuedFollowUps(self: *NativeWorker) usize {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        return self.follow_up_queue.len;
    }

    fn enqueueDirectCommand(self: *NativeWorker, message: []const u8, is_steer: bool) ![]u8 {
        var msg_owned: ?[]u8 = try self.allocator.dupe(u8, message);
        errdefer if (msg_owned) |m| self.allocator.free(m);

        var cmd_id: []u8 = undefined;
        var turn_snap: u64 = 0;
        {
            self.mailbox_mu.lockUncancelable(self.io);
            defer self.mailbox_mu.unlock(self.io);
            if (self.control.isTerminating()) return error.WorkerNotRunning;

            self.tel.mu.lockUncancelable(self.io);
            defer self.tel.mu.unlock(self.io);
            if (self.tel.state == .exited) return error.WorkerNotRunning;

            // Pre-allocate command id and queue capacity before mutating any state so an OOM
            // can never leave `mailbox_mu` locked, mutate queues partially, or free `msg_copy` after queuing.
            const next_seq = self.cmd_seq + 1;
            const prefix: []const u8 = if (is_steer) "steer" else "prompt";
            cmd_id = try std.fmt.allocPrint(self.allocator, "{s}-{d}", .{ prefix, next_seq });
            errdefer self.allocator.free(cmd_id);
            const queue = if (is_steer) &self.steer_queue else &self.follow_up_queue;
            try queue.ensureUnusedCapacity(self.allocator, 1);

            queue.pushBackAssumeCapacity(.{ .text = msg_owned.? });
            msg_owned = null;
            self.cmd_seq = next_seq;
            turn_snap = self.tel.turns;
            if (self.tel.state == .idle or self.tel.state == .@"error") {
                self.tel.setStateLocked(.running);
                self.tel.run_had_error = false;
                self.tel.aborted = false;
                self.tel.clearLastErrorLocked();
            }
        }

        self.mailbox_cv.broadcast(self.io);
        {
            const sum = worker_log.makeCompactSummary(self.allocator, message, worker_log.MAX_SUMMARY_BYTES) catch null;
            defer if (sum) |s| self.allocator.free(s);
            self.tel.appendLog(.{
                .turn = turn_snap,
                .category = .board,
                .kind = if (is_steer) "steer" else "follow_up",
                .summary = sum orelse worker_log.truncateUtf8(message, worker_log.MAX_SUMMARY_BYTES),
                .text = message,
            });
        }
        return cmd_id;
    }

    pub fn steer(self: *NativeWorker, message: []const u8) ![]u8 {
        return self.enqueueDirectCommand(message, true);
    }

    pub fn followUp(self: *NativeWorker, message: []const u8) ![]u8 {
        return self.enqueueDirectCommand(message, false);
    }

    /// Delivers a board mention atomically and tags the queued message with its board `seq`
    /// and `clear_gen` so `maybeInjectUnreadBoardNotice` never double-notifies for a message
    /// already delivered verbatim and ignores stale pre-clear mentions after `board_clear`.
    pub fn deliverBoardMessageWithSeq(self: *NativeWorker, seq: u64, clear_gen: u64, message: []const u8, mode: DeliveryMode) !DeliverOutcome {
        return self.deliverBoardMessageWithSeqFiltered(seq, clear_gen, message, mode, .any);
    }

    /// Like `deliverBoardMessageWithSeq`, enforcing `filter` atomically under
    /// `mailbox_mu -> tel.mu` (returning `.skipped` without mutating state, queues,
    /// or logs when the worker's live state does not match `filter`).
    pub fn deliverBoardMessageWithSeqFiltered(self: *NativeWorker, seq: u64, clear_gen: u64, message: []const u8, mode: DeliveryMode, filter: StateFilter) !DeliverOutcome {
        return self.deliverBoardMessageWithSeqFilteredInternal(seq, clear_gen, message, mode, filter, filter != .any);
    }

    /// Like `deliverBoardMessageWithSeq`, atomically delivering to `.running`, `.idle`, or `.@"error"`
    /// workers while skipping `.paused` workers (used for combined `@only-actives @only-idlers`).
    pub fn deliverBoardMessageWithSeqNotPaused(self: *NativeWorker, seq: u64, clear_gen: u64, message: []const u8, mode: DeliveryMode) !DeliverOutcome {
        return self.deliverBoardMessageWithSeqFilteredInternal(seq, clear_gen, message, mode, .any, true);
    }

    fn deliverBoardMessageWithSeqFilteredInternal(self: *NativeWorker, seq: u64, clear_gen: u64, message: []const u8, mode: DeliveryMode, filter: StateFilter, skip_paused: bool) !DeliverOutcome {
        var msg_owned: ?[]u8 = try self.allocator.dupe(u8, message);
        defer if (msg_owned) |m| self.allocator.free(m);

        var outcome: DeliverOutcome = .exited;
        var push_steer = false;
        var turn_snap: u64 = 0;
        {
            self.mailbox_mu.lockUncancelable(self.io);
            defer self.mailbox_mu.unlock(self.io);
            if (self.control.isTerminating()) return .exited;

            if (seq != 0) {
                if (self.queuedBoardSeqLocked(seq, clear_gen)) |existing| return existing;
            }

            self.tel.mu.lockUncancelable(self.io);
            defer self.tel.mu.unlock(self.io);
            turn_snap = self.tel.turns;
            outcome = switch (self.tel.state) {
                .exited => .exited,
                .running => if (filter == .only_idle)
                    .skipped
                else if (mode == .follow_up)
                    .queued
                else
                    .steered,
                .paused => if (skip_paused)
                    .skipped
                else
                    .queued,
                .idle, .@"error" => if (filter == .only_running)
                    .skipped
                else
                    .woken,
            };

            if (outcome == .exited or outcome == .skipped) return outcome;

            const item: QueuedPrompt = .{
                .text = msg_owned.?,
                .board_seq = if (seq != 0) seq else null,
                .board_clear_gen = clear_gen,
            };
            push_steer = (outcome == .steered) or (self.tel.state == .paused and mode != .follow_up);
            if (push_steer) {
                try self.steer_queue.ensureUnusedCapacity(self.allocator, 1);
                self.steer_queue.pushBackAssumeCapacity(item);
            } else {
                try self.follow_up_queue.ensureUnusedCapacity(self.allocator, 1);
                self.follow_up_queue.pushBackAssumeCapacity(item);
                if (outcome == .woken) {
                    self.tel.setStateLocked(.running);
                    self.tel.run_had_error = false;
                    self.tel.aborted = false;
                    self.tel.clearLastErrorLocked();
                }
            }
            msg_owned = null;
        }

        self.mailbox_cv.broadcast(self.io);
        {
            const sum = worker_log.makeCompactSummary(self.allocator, message, worker_log.MAX_SUMMARY_BYTES) catch null;
            defer if (sum) |s| self.allocator.free(s);
            self.tel.appendLog(.{
                .turn = turn_snap,
                .category = .board,
                .kind = if (push_steer) "steer" else "follow_up",
                .summary = sum orelse worker_log.truncateUtf8(message, worker_log.MAX_SUMMARY_BYTES),
                .text = message,
            });
        }
        return outcome;
    }

    /// Live non-interrupting turn-budget mutation (`delta` top-up or explicit `max_turns`, `1..=512`).
    /// Never cancels/aborts an active turn or injects a prompt into a `.running` worker.
    /// When `resume_if_idle == true` and the worker is `.idle`, enqueues a clean `follow_up` wake prompt.
    pub fn updateTurnBudget(self: *NativeWorker, opts: TurnBudgetUpdate) !TurnBudgetResult {
        try validateTurnBudgetUpdate(opts);

        var wake_msg: ?[]u8 = null;
        errdefer if (wake_msg) |m| self.allocator.free(m);

        var old_budget: u64 = 0;
        var new_budget: u64 = 0;
        var new_max: u64 = 0;
        var should_resume = false;
        var result: TurnBudgetResult = undefined;

        {
            self.mailbox_mu.lockUncancelable(self.io);
            defer self.mailbox_mu.unlock(self.io);
            if (self.control.isTerminating()) return error.WorkerNotRunning;

            self.tel.mu.lockUncancelable(self.io);
            defer self.tel.mu.unlock(self.io);
            if (self.tel.state == .exited) return error.WorkerNotRunning;

            old_budget = self.tel.turn_budget;
            const old_max = self.tel.max_turns;
            const cur_burst = self.tel.burst_turns;
            const cur_state = self.tel.state;

            if (opts.delta) |d| {
                new_budget = @max(old_budget, @min(MAX_TURNS_TOPUP_LIMIT, old_budget +| d));
                new_max = @min(MAX_TURNS_TOPUP_LIMIT, @max(old_max, new_budget));
            } else {
                const v = opts.max_turns.?;
                new_max = v;
                new_budget = if (cur_state == .running) @max(cur_burst, v) else v;
            }

            should_resume = opts.resume_if_idle and cur_state == .idle;
            if (should_resume) {
                wake_msg = try std.fmt.allocPrint(
                    self.allocator,
                    "Turn budget updated to {d} turns. Continue your task and post your summary when complete.",
                    .{new_max},
                );
                try self.follow_up_queue.ensureUnusedCapacity(self.allocator, 1);
            }

            self.max_turns = new_max;
            self.tel.max_turns = new_max;
            self.tel.turn_budget = new_budget;
            if (should_resume) {
                self.follow_up_queue.pushBackAssumeCapacity(.{ .text = wake_msg.? });
                wake_msg = null;
                self.tel.burst_turns = 0;
                self.tel.setStateLocked(.running);
                self.tel.run_had_error = false;
                self.tel.aborted = false;
                self.tel.clearLastErrorLocked();
            }
            self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
            const ev = std.fmt.allocPrint(
                self.allocator,
                "{{\"type\":\"max_turns_updated\",\"old_budget\":{d},\"turn_budget\":{d},\"max_turns\":{d},\"resumed\":{s}}}",
                .{ old_budget, new_budget, new_max, if (should_resume) "true" else "false" },
            ) catch null;
            if (ev) |s| {
                defer self.allocator.free(s);
                self.tel.pushEventLocked(s);
            }
            result = .{
                .state = self.tel.state,
                .burst_turns = self.tel.burst_turns,
                .turn_budget = self.tel.turn_budget,
                .max_turns = self.tel.max_turns,
                .turns = self.tel.turns,
                .resumed = should_resume,
            };
        }

        if (should_resume) self.mailbox_cv.broadcast(self.io);
        self.tel.cv.broadcast(self.io);
        {
            var sum_buf: [128]u8 = undefined;
            const sum = std.fmt.bufPrint(
                &sum_buf,
                "turn budget updated: {d} -> {d} (max_turns={d}{s})",
                .{ old_budget, new_budget, new_max, if (should_resume) ", resumed" else "" },
            ) catch "turn budget updated";
            self.tel.appendLog(.{
                .turn = result.turns,
                .category = .lifecycle,
                .kind = "max_turns_updated",
                .summary = sum,
            });
        }
        return result;
    }

    /// Schedules an immediate non-destructive manual compaction pass.
    /// Wakes an `.idle` or `.paused` worker cleanly to compact in place without changing its state;
    /// for a `.running` worker, compacts at the end of the active turn without cancelling generation.
    pub fn requestCompact(self: *NativeWorker) void {
        self.mailbox_mu.lockUncancelable(self.io);
        var wake = false;
        if (!self.control.isTerminating()) {
            self.tel.mu.lockUncancelable(self.io);
            const alive = self.tel.state != .exited;
            self.tel.mu.unlock(self.io);
            if (alive) {
                self.control.setCompactPending(true);
                wake = true;
            }
        }
        self.mailbox_mu.unlock(self.io);
        if (wake) self.mailbox_cv.broadcast(self.io);
    }

    /// Cancels any in-flight generation / active tool and transitions the worker to `.paused`,
    /// preserving full conversation history so callers can `@steer`, compact, or resume without
    /// terminating the actor. Returns `false` if the worker has already exited, is aborting, or is terminating.
    pub fn pause(self: *NativeWorker) bool {
        var need_cancel = false;
        var emit_log = false;
        var turn_snap: u64 = 0;
        {
            self.mailbox_mu.lockUncancelable(self.io);
            defer self.mailbox_mu.unlock(self.io);
            if (self.control.isAbortedOrTerminating()) return false; // `.aborting`/`.terminating` dominate pause/resume.

            self.tel.mu.lockUncancelable(self.io);
            defer self.tel.mu.unlock(self.io);
            if (self.tel.state == .exited) return false;
            if (self.control.isPausedOrPausing() and self.tel.state == .paused) return true;

            const compact = self.control.compactPending();
            self.clearWatchdogNudgesLocked();
            turn_snap = self.tel.turns;
            if (self.tel.state == .running or self.tel.compacting) {
                self.control = .{ .pausing = .{ .compact_pending = compact } };
                need_cancel = true;
            } else {
                self.control = .{ .paused = .{ .compact_pending = compact } };
                self.tel.thinking_chars = 0;
                self.tel.clearLiveThinkingLocked();
                self.tel.stream_text_buf.clearRetainingCapacity();
                self.tel.setActiveToolLocked(null);
                self.tel.setStateLocked(.paused);
                self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                self.tel.pushEventLocked("{\"type\":\"paused\"}");
                emit_log = true;
            }
        }

        if (need_cancel) {
            self.turn_cancel.cancel(self.io);
            self.pokeAbortPipe();
            self.signalActiveBash(.TERM);
        }
        self.mailbox_cv.broadcast(self.io);
        self.tel.cv.broadcast(self.io);
        if (emit_log) {
            self.tel.appendLog(.{
                .turn = turn_snap,
                .category = .lifecycle,
                .kind = "paused",
                .summary = "worker paused",
            });
        }
        return true;
    }

    /// Resumes a `.paused` worker cleanly, preserving full conversation history and draining any
    /// steers/follow-ups queued while paused. Returns `false` if the worker is not paused, is aborting/terminating, or exited.
    pub fn resumePaused(self: *NativeWorker) bool {
        var turn_snap: u64 = 0;
        {
            self.mailbox_mu.lockUncancelable(self.io);
            defer self.mailbox_mu.unlock(self.io);
            if (self.control.isAbortedOrTerminating()) return false; // `.aborting`/`.terminating` dominate pause/resume.

            self.tel.mu.lockUncancelable(self.io);
            defer self.tel.mu.unlock(self.io);
            if (self.tel.state == .exited) return false;
            if (!self.control.isPausedOrPausing() and self.tel.state != .paused) return false;

            const compact = self.control.compactPending();
            self.control = .{ .resuming = .{ .compact_pending = compact } };
            turn_snap = self.tel.turns;
            self.tel.setStateLocked(.running);
            self.tel.run_had_error = false;
            self.tel.aborted = false;
            self.tel.clearLastErrorLocked();
            self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
            self.tel.pushEventLocked("{\"type\":\"resumed\"}");
        }

        self.mailbox_cv.broadcast(self.io);
        self.tel.cv.broadcast(self.io);
        self.tel.appendLog(.{
            .turn = turn_snap,
            .category = .lifecycle,
            .kind = "resumed",
            .summary = "worker resumed",
        });
        return true;
    }

    /// Soft abort (`terminate=false`): cancels the active SSE stream and kills any active `bash` process group,
    /// unwinding the current run cleanly to `idle` while keeping the worker alive for future wakes.
    pub fn softAbort(self: *NativeWorker) ![]u8 {
        self.mailbox_mu.lockUncancelable(self.io);
        if (self.control.isTerminating()) {
            self.mailbox_mu.unlock(self.io);
            return error.WorkerNotRunning;
        }
        self.control = .aborting;
        self.clearQueuedTexts(&self.steer_queue);
        self.clearQueuedTexts(&self.follow_up_queue);
        self.cmd_seq += 1;
        const seq = self.cmd_seq;
        self.mailbox_mu.unlock(self.io);

        self.turn_cancel.cancel(self.io);
        self.pokeAbortPipe();
        self.signalActiveBash(.TERM);
        self.mailbox_cv.broadcast(self.io);
        return std.fmt.allocPrint(self.allocator, "abort-{d}", .{seq});
    }

    /// Serialized, idempotent hard termination & thread join.
    pub fn terminateAndJoin(self: *NativeWorker) void {
        self.terminate_mu.lockUncancelable(self.io);
        defer self.terminate_mu.unlock(self.io);

        self.mailbox_mu.lockUncancelable(self.io);
        self.control = .terminating;
        self.mailbox_mu.unlock(self.io);

        self.turn_cancel.cancel(self.io);
        self.pokeAbortPipe();
        self.signalActiveBash(.TERM);
        self.mailbox_cv.broadcast(self.io);

        if (self.thread) |th| {
            th.join();
            self.thread = null;
        }

        var emitted_exit = false;
        var exit_turn: u64 = 0;
        self.tel.mu.lockUncancelable(self.io);
        exit_turn = self.tel.turns;
        if (self.tel.state != .exited) {
            self.tel.thinking_chars = 0;
            self.tel.clearLiveThinkingLocked();
            self.tel.stream_text_buf.clearRetainingCapacity();
            self.tel.setActiveToolLocked(null);
            self.tel.exit_code = 0;
            self.tel.setStateLocked(.exited);
            self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
            self.tel.pushEventLocked("{\"type\":\"exited\",\"exit_code\":0}");
            emitted_exit = true;
        }
        self.tel.mu.unlock(self.io);
        if (emitted_exit) {
            self.tel.appendLog(.{
                .turn = exit_turn,
                .category = .lifecycle,
                .kind = "exit",
                .summary = "exited (code=0)",
            });
        }
        self.tel.cv.broadcast(self.io);
    }

    pub fn deinit(self: *NativeWorker) void {
        const a = self.allocator;
        self.terminateAndJoin();
        _ = std.c.close(self.abort_pipe[0]);
        _ = std.c.close(self.abort_pipe[1]);
        self.freeQueuedTexts(&self.steer_queue);
        self.steer_queue.deinit(a);
        self.freeQueuedTexts(&self.follow_up_queue);
        self.follow_up_queue.deinit(a);
        a.free(self.worker_id);
        a.free(self.worker_name);
        a.free(self.cwd);
        a.free(self.model);
        a.free(self.sushi_url);
        if (self.api_key) |k| a.free(k);
        if (self.thinking) |t| a.free(t);
        a.free(self.system_prompt_text);
        a.destroy(self);
    }

    pub fn isAbortRequested(self: *NativeWorker) bool {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        return self.control.isAborting();
    }

    fn isAbortedOrTerminating(self: *NativeWorker) bool {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        return self.control.isAbortedOrTerminating();
    }

    fn isPauseRequested(self: *NativeWorker) bool {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        return self.control.isPauseRequested();
    }

    fn isCancelledByControl(self: *NativeWorker) bool {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        return self.control.cancelsInflight();
    }

    fn consumeCompactRequest(self: *NativeWorker) bool {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        return self.control.consumeCompactPending();
    }

    pub const CancelReason = enum { terminating, aborted, paused, resumed, watchdog };

    /// Classifies why an in-flight SSE stream or compaction HTTP call was cancelled under a
    /// single atomic `mailbox_mu` lock so concurrent `pause()` -> `resumePaused()` transitions
    /// never clobber `.running` back to `.paused` or fall through to a spurious `settleAborted()`.
    pub fn classifyCancel(self: *NativeWorker, watchdog_tripped: bool) CancelReason {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        return switch (self.control) {
            .terminating => .terminating,
            .aborting => .aborted,
            .pausing, .paused => .paused,
            .resuming => .resumed,
            .running => if (watchdog_tripped) blk: {
                self.turn_cancel.reset(self.io);
                break :blk .watchdog;
            } else .aborted,
        };
    }

    fn shouldRunAutoCompactNow(self: *const NativeWorker) bool {
        if (!shouldAutoCompact(self.last_context_tokens, self.max_context_tokens, self.compact_threshold_pct)) return false;
        if (self.last_auto_compact_turn) |t| if (t == self.current_turn) return false;
        return true;
    }

    fn isAbortedErased(raw: *anyopaque) bool {
        const self: *NativeWorker = @ptrCast(@alignCast(raw));
        return self.isCancelledByControl();
    }

    fn isTerminating(self: *NativeWorker) bool {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        return self.control.isTerminating();
    }

    pub fn popNextSteer(self: *NativeWorker) ?QueuedPrompt {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        return self.steer_queue.popFront();
    }

    pub fn popNextFollowUp(self: *NativeWorker) ?QueuedPrompt {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        return self.follow_up_queue.popFront();
    }

    fn queuedBoardSeqLocked(self: *NativeWorker, seq: u64, clear_gen: u64) ?DeliverOutcome {
        var steer_it = self.steer_queue.iterator();
        while (steer_it.next()) |m| {
            if (m.board_seq) |s| if (s == seq and m.board_clear_gen == clear_gen) return .steered;
        }
        var follow_it = self.follow_up_queue.iterator();
        while (follow_it.next()) |m| {
            if (m.board_seq) |s| if (s == seq and m.board_clear_gen == clear_gen) return .queued;
        }
        return null;
    }

    fn pruneStaleBoardMailboxLocked(self: *NativeWorker) usize {
        const seen = self.last_seen_board_seq;
        const cur_gen = self.last_board_clear_gen;
        var pruned: usize = 0;

        // Both queues are `std.Deque` (no `removeAt`), so stale entries are dropped by draining
        // the front and pushing back the survivors. Order is preserved and capacity never grows
        // (each pop frees a slot before its push).
        var steer_len = self.steer_queue.len;
        while (steer_len > 0) : (steer_len -= 1) {
            const m = self.steer_queue.popFront() orelse break;
            if (m.board_seq) |s| {
                const is_stale = (m.board_clear_gen < cur_gen) or (m.board_clear_gen == cur_gen and s <= seen);
                if (is_stale) {
                    self.allocator.free(m.text);
                    pruned += 1;
                    continue;
                }
            }
            self.steer_queue.pushBackAssumeCapacity(m);
        }

        var follow_len = self.follow_up_queue.len;
        while (follow_len > 0) : (follow_len -= 1) {
            const m = self.follow_up_queue.popFront() orelse break;
            if (m.board_seq) |s| {
                const is_stale = (m.board_clear_gen < cur_gen) or (m.board_clear_gen == cur_gen and s <= seen);
                if (is_stale) {
                    self.allocator.free(m.text);
                    pruned += 1;
                    continue;
                }
            }
            self.follow_up_queue.pushBackAssumeCapacity(m);
        }

        return pruned;
    }

    pub fn pruneStaleBoardMailbox(self: *NativeWorker) usize {
        self.mailbox_mu.lockUncancelable(self.io);
        defer self.mailbox_mu.unlock(self.io);
        return self.pruneStaleBoardMailboxLocked();
    }

    // ── Tool Dispatch & Board Tool Wrappers ─────────────────────────────

    pub fn execBash(self: *NativeWorker, args: std.json.ObjectMap) !ToolExecResult {
        if (!self.access_mode.allowsWriteTools()) {
            return .{ .output = try self.allocator.dupe(u8, "error: tool 'bash' is not allowed"), .is_error = true };
        }
        const ctx: worker_tools.BashExecCtx = .{
            .allocator = self.allocator,
            .io = self.io,
            .cwd = self.cwd,
            .worker_name = self.worker_name,
            .sushi_url = self.sushi_url,
            .api_key = self.api_key,
            .abort_pipe = self.abort_pipe,
            .proc_mu = &self.proc_mu,
            .active_bash_pgid = &self.active_bash_pgid,
            .abort_ctx = self,
            .isAbortedFn = isAbortedErased,
        };
        return worker_tools.execBash(&ctx, args);
    }

    pub fn execBoardPost(self: *NativeWorker, args: std.json.ObjectMap) !ToolExecResult {
        const a = self.allocator;
        const hooks = self.board_hooks orelse {
            return .{ .output = try a.dupe(u8, "error: board is not attached"), .is_error = true };
        };
        const text = worker_tools.getOptString(args, "text") orelse {
            return .{ .output = try a.dupe(u8, "error: 'text' must be a non-empty string"), .is_error = true };
        };
        if (text.len == 0) {
            return .{ .output = try a.dupe(u8, "error: 'text' must be a non-empty string"), .is_error = true };
        }
        const mode = worker_tools.parseBoardDeliveryOptions(args) catch |err| {
            const msg = switch (err) {
                error.InvalidDeliveryMode => "error: 'delivery' must be one of: auto, steer, follow_up, none",
                error.InvalidNotifyFlag => "error: 'notify' must be a boolean",
            };
            return .{ .output = try a.dupe(u8, msg), .is_error = true };
        };
        const res = hooks.postFn(hooks.ctx, a, self.worker_name, text, mode) catch |err| {
            const out_err = try std.fmt.allocPrint(a, "error: board_post failed: {s}", .{@errorName(err)});
            self.tel.appendLog(.{
                .turn = self.current_turn,
                .category = .board,
                .kind = "board_post",
                .is_error = true,
                .summary = out_err,
                .text = text,
            });
            return .{ .output = out_err, .is_error = true };
        };
        {
            const preview = worker_log.makeCompactSummary(a, text, 180) catch null;
            defer if (preview) |p| a.free(p);
            const sum = std.fmt.allocPrint(a, "[delivery={s} notify={s}] {s}", .{
                @tagName(mode),
                if (mode == .none) "false" else "true",
                preview orelse worker_log.truncateUtf8(text, 180),
            }) catch null;
            defer if (sum) |s| a.free(s);
            self.tel.appendLog(.{
                .turn = self.current_turn,
                .category = .board,
                .kind = "board_post",
                .is_error = false,
                .summary = sum orelse preview orelse worker_log.truncateUtf8(text, worker_log.MAX_SUMMARY_BYTES),
                .text = text,
            });
        }
        return .{ .output = res, .is_error = false };
    }

    pub fn execBoardRead(self: *NativeWorker, args: std.json.ObjectMap) !ToolExecResult {
        const a = self.allocator;
        const hooks = self.board_hooks orelse {
            return .{ .output = try a.dupe(u8, "error: board is not attached"), .is_error = true };
        };
        var since: u64 = 0;
        var limit: usize = 20;
        if (args.get("since")) |sv| {
            switch (sv) {
                .null => {},
                .integer => |iv| {
                    since = std.math.cast(u64, iv) orelse {
                        return .{ .output = try a.dupe(u8, "error: 'since' must be a non-negative integer"), .is_error = true };
                    };
                },
                else => return .{ .output = try a.dupe(u8, "error: 'since' must be a non-negative integer"), .is_error = true },
            }
        }
        if (args.get("limit")) |lv| {
            switch (lv) {
                .null => {},
                .integer => |iv| {
                    if (iv <= 0) {
                        return .{ .output = try a.dupe(u8, "error: 'limit' must be a positive integer"), .is_error = true };
                    }
                    limit = @min(std.math.cast(usize, iv) orelse 100, 100);
                },
                else => return .{ .output = try a.dupe(u8, "error: 'limit' must be a positive integer"), .is_error = true },
            }
        }
        const res = hooks.readFn(hooks.ctx, a, since, limit) catch |err| {
            const out_err = try std.fmt.allocPrint(a, "error: board_read failed: {s}", .{@errorName(err)});
            self.tel.appendLog(.{
                .turn = self.current_turn,
                .category = .board,
                .kind = "board_read",
                .is_error = true,
                .summary = out_err,
            });
            return .{ .output = out_err, .is_error = true };
        };
        self.observeBoardReadFromJson(res);
        {
            const sum = std.fmt.allocPrint(a, "since={d} limit={d} seen={d}", .{ since, limit, self.last_seen_board_seq }) catch null;
            defer if (sum) |s| a.free(s);
            self.tel.appendLog(.{
                .turn = self.current_turn,
                .category = .board,
                .kind = "board_read",
                .is_error = false,
                .summary = sum orelse "board_read",
                .text = res,
            });
        }
        return .{ .output = res, .is_error = false };
    }

    fn observeBoardReadFromJson(self: *NativeWorker, json_body: []const u8) void {
        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, json_body, .{}) catch return;
        defer parsed.deinit();
        if (parsed.value != .object) return;
        const obj = parsed.value.object;

        if (obj.get("clear_gen")) |cgv| if (cgv == .integer) {
            if (std.math.cast(u64, cgv.integer)) |cg| {
                if (cg != self.last_board_clear_gen) {
                    self.last_board_clear_gen = cg;
                    self.last_seen_board_seq = 0;
                    self.last_notified_board_seq = 0;
                    self.delivered_mention_len = 0;
                    _ = self.pruneStaleBoardMailbox();
                }
            }
        };

        const msgs_v = obj.get("messages") orelse return;
        if (msgs_v != .array or msgs_v.array.items.len == 0) return;

        var max_seq: u64 = 0;
        for (msgs_v.array.items) |item| {
            if (item != .object) continue;
            const sv = item.object.get("seq") orelse continue;
            if (sv != .integer) continue;
            if (std.math.cast(u64, sv.integer)) |s| {
                if (s > max_seq) max_seq = s;
            }
        }
        if (max_seq > self.last_seen_board_seq) {
            self.last_seen_board_seq = max_seq;
            self.last_notified_board_seq = @max(self.last_notified_board_seq, max_seq);
            self.compactDeliveredMentionSeqs();
            _ = self.pruneStaleBoardMailbox();
        }
    }

    fn syncBoardClearGen(self: *NativeWorker) void {
        const hooks = self.board_hooks orelse return;
        const unreadFn = hooks.unreadInfoFn orelse return;
        const info = unreadFn(hooks.ctx, self.last_seen_board_seq, self.worker_name);
        if (info.clear_gen != self.last_board_clear_gen or info.head < self.last_seen_board_seq) {
            self.last_board_clear_gen = info.clear_gen;
            self.last_seen_board_seq = 0;
            self.last_notified_board_seq = 0;
            self.delivered_mention_len = 0;
            _ = self.pruneStaleBoardMailbox();
        }
    }

    fn compactDeliveredMentionSeqs(self: *NativeWorker) void {
        var changed = true;
        while (changed) {
            changed = false;
            var i: usize = 0;
            while (i < self.delivered_mention_len) {
                const s = self.delivered_mention_seqs[i];
                if (s <= self.last_seen_board_seq) {
                    self.delivered_mention_len -= 1;
                    self.delivered_mention_seqs[i] = self.delivered_mention_seqs[self.delivered_mention_len];
                    changed = true;
                } else if (s == self.last_seen_board_seq + 1) {
                    self.last_seen_board_seq = s;
                    self.last_notified_board_seq = @max(self.last_notified_board_seq, s);
                    self.delivered_mention_len -= 1;
                    self.delivered_mention_seqs[i] = self.delivered_mention_seqs[self.delivered_mention_len];
                    changed = true;
                } else {
                    if (s == self.last_notified_board_seq + 1) {
                        self.last_notified_board_seq = s;
                        changed = true;
                    }
                    i += 1;
                }
            }
        }
    }

    pub fn recordDeliveredBoardSeq(self: *NativeWorker, seq: u64, clear_gen: u64) void {
        if (seq == 0) return;
        self.syncBoardClearGen();
        if (clear_gen != self.last_board_clear_gen) return;
        if (seq <= self.last_seen_board_seq) return;
        if (seq == self.last_seen_board_seq + 1) {
            self.last_seen_board_seq = seq;
            self.last_notified_board_seq = @max(self.last_notified_board_seq, seq);
            self.compactDeliveredMentionSeqs();
            return;
        }
        var already = false;
        for (self.delivered_mention_seqs[0..self.delivered_mention_len]) |existing| {
            if (existing == seq) {
                already = true;
                break;
            }
        }
        if (!already) {
            if (self.delivered_mention_len < self.delivered_mention_seqs.len) {
                self.delivered_mention_seqs[self.delivered_mention_len] = seq;
                self.delivered_mention_len += 1;
            } else {
                std.mem.copyForwards(u64, self.delivered_mention_seqs[0 .. self.delivered_mention_seqs.len - 1], self.delivered_mention_seqs[1..]);
                self.delivered_mention_seqs[self.delivered_mention_seqs.len - 1] = seq;
            }
        }
        if (seq == self.last_notified_board_seq + 1) {
            self.last_notified_board_seq = seq;
        }
        self.compactDeliveredMentionSeqs();
    }

    pub fn maybeInjectUnreadBoardNotice(self: *NativeWorker, history: *std.ArrayList(HistoryMsg)) void {
        if (!self.allow.board_read) return;
        const hooks = self.board_hooks orelse return;
        const unreadFn = hooks.unreadInfoFn orelse return;

        var info = unreadFn(hooks.ctx, self.last_seen_board_seq, self.worker_name);
        if (info.clear_gen != self.last_board_clear_gen or info.head < self.last_seen_board_seq) {
            self.last_board_clear_gen = info.clear_gen;
            self.last_seen_board_seq = 0;
            self.last_notified_board_seq = 0;
            self.delivered_mention_len = 0;
            info = unreadFn(hooks.ctx, 0, self.worker_name);
        }
        var already_delivered: usize = 0;
        for (self.delivered_mention_seqs[0..self.delivered_mention_len]) |s| {
            if (s > self.last_seen_board_seq and s <= info.head) {
                already_delivered += 1;
            }
        }
        const effective_unread = info.unread_from_others -| already_delivered;
        if (effective_unread == 0 or info.head <= self.last_notified_board_seq) return;

        const a = self.allocator;
        const notice = std.fmt.allocPrint(
            a,
            "[board] {d} unread peer message(s) (head #{d}) — call board_read(since={d}) if relevant to your task",
            .{ effective_unread, info.head, self.last_seen_board_seq },
        ) catch return;
        defer a.free(notice);

        // Append to the trailing unsent `user` or `tool` message so prior turns remain immutable for KV prefix cache.
        var injected = false;
        if (history.items.len > 0) {
            const last = &history.items[history.items.len - 1];
            switch (last.*) {
                .user => |*u_ptr| {
                    const combined = std.fmt.allocPrint(a, "{s}\n\n{s}", .{ u_ptr.*, notice }) catch return;
                    a.free(u_ptr.*);
                    u_ptr.* = combined;
                    self.last_notified_board_seq = info.head;
                    injected = true;
                },
                .tool => |*t_ptr| {
                    const combined = std.fmt.allocPrint(a, "{s}\n\n{s}", .{ t_ptr.content, notice }) catch return;
                    a.free(t_ptr.content);
                    t_ptr.content = combined;
                    self.last_notified_board_seq = info.head;
                    injected = true;
                },
                else => {},
            }
        }
        if (!injected) {
            const dup = a.dupe(u8, notice) catch return;
            history.append(a, .{ .user = dup }) catch {
                a.free(dup);
                return;
            };
            self.last_notified_board_seq = info.head;
        }
        self.tel.appendLog(.{
            .turn = self.current_turn,
            .category = .board,
            .kind = "unread_notice",
            .summary = notice,
            .text = notice,
        });
    }

    pub fn dispatchTool(self: *NativeWorker, name: []const u8, arguments_json: []const u8) !ToolExecResult {
        const a = self.allocator;
        if (!self.allow.isPermitted(self.access_mode, name)) {
            return .{
                .output = try std.fmt.allocPrint(a, "error: tool '{s}' is not allowed", .{name}),
                .is_error = true,
            };
        }

        const trimmed = std.mem.trim(u8, arguments_json, " \t\r\n");
        const json_src = if (trimmed.len > 0) trimmed else "{}";
        var parsed = std.json.parseFromSlice(std.json.Value, a, json_src, .{}) catch {
            return .{
                .output = try a.dupe(u8, "error: invalid JSON tool arguments"),
                .is_error = true,
            };
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            return .{
                .output = try a.dupe(u8, "error: tool arguments must be a JSON object"),
                .is_error = true,
            };
        }
        const args = parsed.value.object;

        if (std.mem.eql(u8, name, "read_file")) return execReadFile(a, self.io, self.cwd, args);
        if (std.mem.eql(u8, name, "edit_file")) return execEditFile(a, self.io, self.cwd, args);
        if (std.mem.eql(u8, name, "bash")) return self.execBash(args);
        if (std.mem.eql(u8, name, "grep")) return execGrep(a, self.io, self.cwd, args);
        if (std.mem.eql(u8, name, "board_post")) return self.execBoardPost(args);
        if (std.mem.eql(u8, name, "board_read")) return self.execBoardRead(args);
        return .{
            .output = try std.fmt.allocPrint(a, "error: unknown tool '{s}'", .{name}),
            .is_error = true,
        };
    }

    // ── Main Actor Loop ─────────────────────────────────────────────────

    fn workerMain(self: *NativeWorker) void {
        const a = self.allocator;
        var history: std.ArrayList(HistoryMsg) = .empty;
        defer {
            for (history.items) |m| m.deinit(a);
            history.deinit(a);
        }

        // Seed immutable system prompt once at history[0] for KV prefix-cache stability.
        if (a.dupe(u8, self.system_prompt_text)) |sys_copy| {
            history.append(a, .{ .system = sys_copy }) catch a.free(sys_copy);
        } else |_| {}

        // Initialize board unread cursor to the current board head & clear generation at spawn time.
        if (self.board_hooks) |hooks| {
            if (hooks.unreadInfoFn) |unreadFn| {
                const init_info = unreadFn(hooks.ctx, 0, self.worker_name);
                self.last_seen_board_seq = init_info.head;
                self.last_notified_board_seq = init_info.head;
                self.last_board_clear_gen = init_info.clear_gen;
            }
        }

        // Optionally discover model's `max_model_len` from `/v1/models` when not supplied in `SpawnConfig`.
        if (self.query_model_max_context and !self.isTerminating()) {
            if (compactor.queryModelMaxContext(a, self.io, self.sushi_url, self.api_key, self.model, &self.turn_cancel)) |discovered| {
                if (discovered > 0) {
                    self.max_context_tokens = discovered;
                    self.tel.mu.lockUncancelable(self.io);
                    self.tel.max_context_tokens = discovered;
                    self.tel.updateContextLocked(self.tel.context_tokens);
                    self.tel.mu.unlock(self.io);
                }
            }
        }

        outer: while (true) {
            var next_prompt: ?QueuedPrompt = null;
            var resuming_burst = false;
            self.mailbox_mu.lockUncancelable(self.io);
            while (true) {
                if (self.control.isTerminating()) {
                    self.mailbox_mu.unlock(self.io);
                    break :outer;
                }
                if (self.control.isAborting()) {
                    self.control = .{ .running = .{} };
                    var logged_abort = false;
                    self.tel.mu.lockUncancelable(self.io);
                    if (self.tel.state == .running or self.tel.state == .paused) {
                        self.tel.aborted = true;
                        self.tel.run_had_error = false;
                        self.tel.clearLastErrorLocked();
                        self.tel.setActiveToolLocked(null);
                        self.tel.thinking_chars = 0;
                        self.tel.clearLiveThinkingLocked();
                        self.tel.setStateLocked(.idle);
                        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                        self.tel.pushEventLocked("{\"type\":\"agent_settled\",\"aborted\":true}");
                        logged_abort = true;
                    }
                    self.tel.mu.unlock(self.io);
                    if (logged_abort) {
                        self.tel.appendLog(.{
                            .turn = self.current_turn,
                            .category = .lifecycle,
                            .kind = "abort",
                            .summary = "turn aborted",
                        });
                    }
                    self.tel.cv.broadcast(self.io);
                    continue;
                }
                if (self.control.consumeCompactPending()) {
                    self.mailbox_mu.unlock(self.io);
                    _ = self.runCompaction(&history, true, false);
                    self.mailbox_mu.lockUncancelable(self.io);
                    continue;
                }
                if (self.control.isPausedOrPausing()) {
                    self.control = .{ .paused = .{ .compact_pending = self.control.compactPending() } };
                    var logged_pause = false;
                    self.tel.mu.lockUncancelable(self.io);
                    if (self.tel.state != .paused and self.tel.state != .exited) {
                        self.tel.thinking_chars = 0;
                        self.tel.setActiveToolLocked(null);
                        self.tel.clearLiveThinkingLocked();
                        self.tel.stream_text_buf.clearRetainingCapacity();
                        self.tel.setStateLocked(.paused);
                        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                        self.tel.pushEventLocked("{\"type\":\"paused\"}");
                        logged_pause = true;
                    }
                    self.tel.mu.unlock(self.io);
                    if (logged_pause) {
                        self.tel.appendLog(.{
                            .turn = self.current_turn,
                            .category = .lifecycle,
                            .kind = "paused",
                            .summary = "worker paused",
                        });
                    }
                    self.tel.cv.broadcast(self.io);
                    self.mailbox_cv.waitUncancelable(self.io, &self.mailbox_mu);
                    continue;
                }
                _ = self.pruneStaleBoardMailboxLocked();
                self.clearWatchdogNudgesLocked();
                if (self.steer_queue.len > 0) {
                    next_prompt = self.steer_queue.popFront();
                    self.control.clearResuming();
                    break;
                }
                if (self.follow_up_queue.len > 0) {
                    next_prompt = self.follow_up_queue.popFront();
                    self.control.clearResuming();
                    break;
                }
                if (self.control == .resuming) {
                    self.control.clearResuming();
                    resuming_burst = true;
                    break;
                }
                self.tel.mu.lockUncancelable(self.io);
                if (self.tel.state == .running) {
                    self.tel.setActiveToolLocked(null);
                    self.tel.clearLiveThinkingLocked();
                    self.tel.setStateLocked(if (self.tel.run_had_error) .@"error" else .idle);
                    self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                }
                self.tel.mu.unlock(self.io);
                self.tel.cv.broadcast(self.io);
                self.mailbox_cv.waitUncancelable(self.io, &self.mailbox_mu);
            }
            if (self.control.isAborting()) self.control = .{ .running = .{} };
            if (!self.control.cancelsInflight()) {
                self.turn_cancel.reset(self.io);
            }
            self.mailbox_mu.unlock(self.io);

            self.drainAbortPipe();

            if (next_prompt) |first_item| {
                self.last_compaction_turn = null;
                if (first_item.board_seq) |bs| self.recordDeliveredBoardSeq(bs, first_item.board_clear_gen);
                history.append(a, .{ .user = first_item.text }) catch {
                    a.free(first_item.text);
                    continue;
                };
            } else if (resuming_burst) {
                self.last_compaction_turn = null;
                const needs_resume_prompt = history.items.len == 0 or switch (history.items[history.items.len - 1]) {
                    .assistant, .system => true,
                    .user, .tool => false,
                };
                if (needs_resume_prompt) {
                    const resume_text = a.dupe(u8, "Resumed. Continue your task from where you left off.") catch continue;
                    history.append(a, .{ .user = resume_text }) catch {
                        a.free(resume_text);
                        continue;
                    };
                }
            } else {
                continue;
            }

            self.tel.mu.lockUncancelable(self.io);
            self.tel.setStateLocked(.running);
            self.tel.run_had_error = false;
            self.tel.aborted = false;
            self.tel.clearLastErrorLocked();
            self.tel.thinking_chars = 0;
            self.tel.clearLiveThinkingLocked();
            self.tel.stream_text_buf.clearRetainingCapacity();
            self.tel.burst_turns = 0;
            self.tel.turn_budget = self.max_turns;
            self.tel.max_turns = self.max_turns;
            self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
            self.tel.pushEventLocked("{\"type\":\"agent_start\"}");
            self.tel.mu.unlock(self.io);
            self.tel.cv.broadcast(self.io);

            var burst_turns: u64 = 0;
            var watchdog_recoveries: u8 = 0;
            var nudged = false;
            burst: while (true) {
                if (self.isTerminating()) break :outer;
                if (self.isAbortedOrTerminating()) {
                    self.settleAborted();
                    break;
                }
                if (self.isPauseRequested()) {
                    self.settlePaused(false);
                    break;
                }
                {
                    const manual_compact = self.consumeCompactRequest();
                    const auto_compact = self.shouldRunAutoCompactNow();
                    if (manual_compact or auto_compact) {
                        switch (self.runCompaction(&history, manual_compact, auto_compact)) {
                            .compacted, .skipped => {},
                            .paused_thrash => break :burst,
                            .cancelled => switch (self.classifyCancel(false)) {
                                .terminating => break :outer,
                                .aborted, .watchdog => {
                                    self.settleAborted();
                                    break :burst;
                                },
                                .paused => {
                                    self.settlePaused(false);
                                    break :burst;
                                },
                                .resumed => break :burst,
                            },
                        }
                    }
                }
                self.tel.mu.lockUncancelable(self.io);
                const has_budget = burst_turns < self.tel.turn_budget;
                self.tel.mu.unlock(self.io);
                if (!has_budget) {
                    self.mailbox_mu.lockUncancelable(self.io);
                    _ = self.pruneStaleBoardMailboxLocked();
                    self.clearWatchdogNudgesLocked();
                    const has_queued = self.steer_queue.len > 0 or self.follow_up_queue.len > 0;
                    self.tel.mu.lockUncancelable(self.io);
                    if (burst_turns < self.tel.turn_budget) {
                        self.tel.mu.unlock(self.io);
                        self.mailbox_mu.unlock(self.io);
                        continue :burst;
                    }
                    const reached_max = self.tel.max_turns;
                    const reached_budget = self.tel.turn_budget;
                    self.tel.thinking_chars = 0;
                    self.tel.clearLiveThinkingLocked();
                    self.tel.setActiveToolLocked(null);
                    self.tel.stream_text_buf.clearRetainingCapacity();
                    const mt_ev = std.fmt.allocPrint(a, "{{\"type\":\"max_turns_reached\",\"max_turns\":{d},\"turn_budget\":{d}}}", .{ reached_max, reached_budget }) catch null;
                    if (mt_ev) |s| {
                        defer a.free(s);
                        self.tel.pushEventLocked(s);
                    }
                    if (self.tel.latest_assistant_text.items.len == 0) {
                        Telemetry.appendBounded(a, &self.tel.latest_assistant_text, "[stopped: reached max_turns limit]", MAX_ASSISTANT_TEXT_BYTES);
                    }
                    if (!has_queued) self.tel.setStateLocked(.idle);
                    self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                    self.tel.pushEventLocked("{\"type\":\"agent_end\"}");
                    self.tel.mu.unlock(self.io);
                    self.mailbox_mu.unlock(self.io);
                    if (!has_queued) {
                        self.tel.appendLog(.{
                            .turn = self.current_turn,
                            .category = .lifecycle,
                            .kind = "idle",
                            .summary = "worker idle (max_turns reached)",
                        });
                    }
                    self.tel.cv.broadcast(self.io);
                    break :burst;
                }
                burst_turns += 1;
                const turn_start_ms = std.Io.Timestamp.now(self.io, .awake).toMilliseconds();

                self.tel.mu.lockUncancelable(self.io);
                self.tel.turns += 1;
                self.tel.burst_turns = burst_turns;
                const turn_no = self.tel.turns;
                const cur_budget = self.tel.turn_budget;
                self.tel.thinking_chars = 0;
                self.tel.clearLiveThinkingLocked();
                self.tel.stream_text_buf.clearRetainingCapacity();
                self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                const ts_ev = std.fmt.allocPrint(a, "{{\"type\":\"turn_start\",\"turn\":{d}}}", .{turn_no}) catch null;
                if (ts_ev) |s| {
                    defer a.free(s);
                    self.tel.pushEventLocked(s);
                }
                self.tel.mu.unlock(self.io);
                self.tel.cv.broadcast(self.io);

                self.current_turn = turn_no;
                {
                    var ts_buf: [64]u8 = undefined;
                    const ts_sum = std.fmt.bufPrint(&ts_buf, "turn {d} started", .{turn_no}) catch "turn started";
                    self.tel.appendLog(.{
                        .turn = turn_no,
                        .category = .lifecycle,
                        .kind = "turn_start",
                        .summary = ts_sum,
                    });
                }

                self.maybeInjectUnreadBoardNotice(&history);

                if (nudged and shouldResetNudge(burst_turns, cur_budget)) {
                    nudged = false;
                }
                if (!nudged) if (nudgeTurnFor(cur_budget)) |at| {
                    if (burst_turns >= at) {
                        nudged = true;
                        const turns_left = cur_budget -| burst_turns;
                        if (buildWrapUpNudge(a, cur_budget, turns_left)) |nudge_text| {
                            history.append(a, .{ .user = nudge_text }) catch a.free(nudge_text);
                        } else |_| {}
                        self.tel.appendLog(.{
                            .turn = turn_no,
                            .category = .lifecycle,
                            .kind = "wrap_up_nudge",
                            .summary = "soft wrap-up nudge injected (80% of max_turns)",
                        });
                        self.tel.mu.lockUncancelable(self.io);
                        self.tel.pushEventLocked("{\"type\":\"wrap_up_nudge\"}");
                        self.tel.mu.unlock(self.io);
                    }
                };

                var acc = self.initTurnAcc(turn_no);
                defer acc.deinit();

                var overflow_retried = false;
                var stream_ok = false;
                while (true) {
                    const req_body = buildChatRequestJson(
                        a,
                        self.model,
                        self.worker_id,
                        self.thinking,
                        self.allow.enforceAccessMode(self.access_mode),
                        history.items,
                        self.sampling,
                    ) catch |err| {
                        self.settleError("failed to serialize chat request", err);
                        break;
                    };
                    defer a.free(req_body);

                    const sse_res = sse_client.streamChatTurn(
                        a,
                        self.io,
                        self.sushi_url,
                        self.api_key,
                        req_body,
                        &self.turn_cancel,
                        &acc,
                    ) catch |err| {
                        const thinking_len = acc.thinking_bytes;
                        acc.flushThinking();
                        if (err == error.Cancelled) {
                            switch (self.classifyCancel(acc.watchdog_tripped)) {
                                .terminating => break :outer,
                                .paused => {
                                    self.settlePaused(false);
                                    break :burst;
                                },
                                .resumed => {
                                    self.mailbox_mu.lockUncancelable(self.io);
                                    self.clearWatchdogNudgesLocked();
                                    self.mailbox_mu.unlock(self.io);
                                    break :burst;
                                },
                                .watchdog => {
                                    self.mailbox_mu.lockUncancelable(self.io);
                                    self.clearWatchdogNudgesLocked();
                                    self.mailbox_mu.unlock(self.io);
                                    const will_recover = watchdog_recoveries < MAX_WATCHDOG_RECOVERIES;
                                    self.noteWatchdogTrip(turn_no, acc.watchdog_reason, thinking_len, will_recover);
                                    if (will_recover) {
                                        watchdog_recoveries += 1;
                                        const rec = a.dupe(u8, WATCHDOG_RECOVERY_MSG) catch |dupe_err| {
                                            self.settleError("failed to allocate watchdog recovery prompt", dupe_err);
                                            break :burst;
                                        };
                                        history.append(a, .{ .user = rec }) catch a.free(rec);
                                        continue :burst;
                                    }
                                    self.settleWatchdogExhausted(turn_no);
                                    break :burst;
                                },
                                .aborted => {
                                    self.settleAborted();
                                    break :burst;
                                },
                            }
                        }
                        self.settleError("chat completion stream failed", err);
                        break :burst;
                    };
                    defer sse_res.deinit(a);

                    acc.flushThinking();

                    if (sse_res.status >= 200 and sse_res.status < 300) {
                        stream_ok = true;
                        break;
                    }

                    const detail = sse_res.error_body orelse "";
                    if (!overflow_retried and compactor.isContextOverflowError(sse_res.status, detail)) {
                        overflow_retried = true;
                        switch (self.runCompaction(&history, true, true)) {
                            .compacted => {
                                acc.deinit();
                                acc = self.initTurnAcc(turn_no);
                                continue;
                            },
                            .paused_thrash => break :burst,
                            .cancelled => switch (self.classifyCancel(false)) {
                                .terminating => break :outer,
                                .aborted, .watchdog => {
                                    self.settleAborted();
                                    break :burst;
                                },
                                .paused => {
                                    self.settlePaused(false);
                                    break :burst;
                                },
                                .resumed => break :burst,
                            },
                            .skipped => {},
                        }
                    }

                    const msg = std.fmt.allocPrint(a, "HTTP {d}: {s}", .{
                        sse_res.status,
                        truncateUtf8(detail, 512),
                    }) catch null;
                    defer if (msg) |m| a.free(m);
                    self.settleErrorMessage(msg orelse "HTTP error from /v1/chat/completions");
                    break;
                }
                if (!stream_ok) break :burst;

                // Commit turn token usage telemetry & active context accounting (`usage.prompt_tokens`
                // or conservative `chars / 3.5` fallback if the server omitted usage).
                const llm_elapsed_ms = @max(@as(i64, 0), std.Io.Timestamp.now(self.io, .awake).toMilliseconds() - turn_start_ms);
                const turn_ctx_tokens: u64 = if (acc.prompt_tokens > 0)
                    acc.prompt_tokens
                else
                    compactor.estimateHistoryTokens(history.items);
                self.last_context_tokens = turn_ctx_tokens;

                self.tel.mu.lockUncancelable(self.io);
                self.tel.prompt_tokens += acc.prompt_tokens;
                self.tel.completion_tokens += acc.completion_tokens;
                self.tel.cached_tokens += acc.cached_tokens;
                self.tel.updateContextLocked(turn_ctx_tokens);
                self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                self.tel.mu.unlock(self.io);

                {
                    const finish_label: []const u8 = if (acc.finish_reason.items.len > 0)
                        acc.finish_reason.items
                    else if (acc.tool_calls.items.len > 0)
                        "tool_calls"
                    else
                        "stop";
                    const pct: f64 = if (acc.prompt_tokens > 0)
                        @as(f64, @floatFromInt(acc.cached_tokens)) * 100.0 / @as(f64, @floatFromInt(acc.prompt_tokens))
                    else
                        0.0;
                    const usage_sum = std.fmt.allocPrint(
                        a,
                        "ptok={d} ctok={d} cached={d} ({d:.1}%) finish={s}",
                        .{ acc.prompt_tokens, acc.completion_tokens, acc.cached_tokens, pct, finish_label },
                    ) catch null;
                    defer if (usage_sum) |s| a.free(s);
                    self.tel.appendLog(.{
                        .turn = turn_no,
                        .category = .usage,
                        .kind = "usage",
                        .duration_ms = llm_elapsed_ms,
                        .summary = usage_sum orelse "usage",
                    });
                }

                if (acc.saw_sse_error or std.mem.eql(u8, acc.finish_reason.items, "error")) {
                    self.settleErrorMessage(if (acc.sse_error.items.len > 0) acc.sse_error.items else "generation failed (finish_reason=error)");
                    break :burst;
                }

                if (acc.content.items.len > 0) {
                    const asst_sum = worker_log.makeCompactSummary(a, acc.content.items, worker_log.MAX_SUMMARY_BYTES) catch null;
                    defer if (asst_sum) |s| a.free(s);
                    self.tel.appendLog(.{
                        .turn = turn_no,
                        .category = .assistant,
                        .kind = "assistant",
                        .summary = asst_sum orelse worker_log.truncateUtf8(acc.content.items, worker_log.MAX_SUMMARY_BYTES),
                        .text = acc.content.items,
                    });
                }

                if (std.mem.eql(u8, acc.finish_reason.items, "length") and acc.tool_calls.items.len > 0) {
                    self.settleErrorMessage("generation truncated (finish_reason=length) before tool call completed");
                    break;
                }

                const owned_calls = materializeToolCalls(a, acc.tool_calls.items, turn_no) catch {
                    self.settleErrorMessage("out of memory recording tool calls");
                    break;
                };

                if (acc.tool_call_cut and owned_calls.len == 0) {
                    a.free(owned_calls);
                    const msg = if (acc.cut_tool_name.items.len > 0)
                        std.fmt.allocPrint(a, "tool call cut before completion: {s}", .{acc.cut_tool_name.items}) catch null
                    else
                        null;
                    defer if (msg) |m| a.free(m);
                    self.settleErrorMessage(msg orelse "tool call cut before completion");
                    break :burst;
                }

                const asst_content: ?[]u8 = if (acc.content.items.len > 0)
                    a.dupe(u8, acc.content.items) catch null
                else if (owned_calls.len == 0)
                    a.dupe(u8, "") catch null
                else
                    null;

                history.append(a, .{ .assistant = .{
                    .content = asst_content,
                    .tool_calls = owned_calls,
                } }) catch {
                    if (asst_content) |c| a.free(c);
                    for (owned_calls) |tc| tc.deinit(a);
                    a.free(owned_calls);
                    self.settleErrorMessage("out of memory appending assistant message");
                    break;
                };

                if (owned_calls.len > 0) {
                    const asst_idx = history.items.len - 1;
                    const saved_calls = history.items[asst_idx].assistant.tool_calls;
                    var aborted_mid_batch = false;
                    var paused_mid_batch = false;
                    var history_oom = false;
                    for (saved_calls) |tc| {
                        if (self.isCancelledByControl()) {
                            const is_pause_only = self.isPauseRequested() and !self.isAbortedOrTerminating();
                            if (is_pause_only) {
                                paused_mid_batch = true;
                            } else {
                                aborted_mid_batch = true;
                            }
                            const id_c = a.dupe(u8, tc.id) catch {
                                history_oom = true;
                                break;
                            };
                            const body_c = a.dupe(u8, if (is_pause_only) "error: paused" else "error: aborted") catch {
                                a.free(id_c);
                                history_oom = true;
                                break;
                            };
                            history.append(a, .{ .tool = .{ .tool_call_id = id_c, .content = body_c } }) catch {
                                a.free(id_c);
                                a.free(body_c);
                                history_oom = true;
                                break;
                            };
                            continue;
                        }

                        const args_summary = worker_log.formatToolArgsSummary(a, tc.name, tc.arguments) catch null;
                        defer if (args_summary) |s| a.free(s);

                        self.tel.mu.lockUncancelable(self.io);
                        self.tel.tool_calls += 1;
                        self.tel.thinking_chars = 0;
                        self.tel.clearLiveThinkingLocked();
                        self.tel.stream_text_buf.clearRetainingCapacity();
                        self.tel.setActiveToolWithArgsLocked(tc.name, args_summary);
                        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                        const start_ev = std.fmt.allocPrint(a, "{{\"type\":\"tool_execution_start\",\"tool\":{f}}}", .{
                            json_text.Str{ .s = truncateUtf8(tc.name, MAX_EVENT_FIELD_BYTES) },
                        }) catch null;
                        if (start_ev) |s| {
                            defer a.free(s);
                            self.tel.pushEventLocked(s);
                        }
                        self.tel.mu.unlock(self.io);
                        self.tel.cv.broadcast(self.io);

                        self.tel.appendLog(.{
                            .turn = turn_no,
                            .category = .tool,
                            .kind = "tool_start",
                            .tool = tc.name,
                            .summary = args_summary,
                            .text = tc.arguments,
                        });

                        const tool_t0 = std.Io.Timestamp.now(self.io, .awake).toMilliseconds();
                        const exec_res: ToolExecResult = self.dispatchTool(tc.name, tc.arguments) catch |err| blk: {
                            const err_out = std.fmt.allocPrint(a, "error: tool '{s}' failed: {s}", .{ tc.name, @errorName(err) }) catch
                                a.dupe(u8, "error: tool failed") catch {
                                self.tel.mu.lockUncancelable(self.io);
                                self.tel.setActiveToolLocked(null);
                                self.tel.mu.unlock(self.io);
                                history_oom = true;
                                break;
                            };
                            break :blk .{ .output = err_out, .is_error = true };
                        };
                        const tool_dur_ms = @max(@as(i64, 0), std.Io.Timestamp.now(self.io, .awake).toMilliseconds() - tool_t0);

                        self.tel.mu.lockUncancelable(self.io);
                        self.tel.setActiveToolLocked(null);
                        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                        const end_ev = std.fmt.allocPrint(a, "{{\"type\":\"tool_execution_end\",\"tool\":{f},\"isError\":{s}}}", .{
                            json_text.Str{ .s = truncateUtf8(tc.name, MAX_EVENT_FIELD_BYTES) },
                            if (exec_res.is_error) "true" else "false",
                        }) catch null;
                        if (end_ev) |s| {
                            defer a.free(s);
                            self.tel.pushEventLocked(s);
                        }
                        self.tel.mu.unlock(self.io);
                        self.tel.cv.broadcast(self.io);

                        self.tel.appendLog(.{
                            .turn = turn_no,
                            .category = .tool,
                            .kind = "tool_end",
                            .tool = tc.name,
                            .is_error = exec_res.is_error,
                            .duration_ms = tool_dur_ms,
                            .summary = worker_log.firstLinePreview(exec_res.output, worker_log.MAX_SUMMARY_BYTES),
                            .text = exec_res.output,
                        });

                        const id_c = a.dupe(u8, tc.id) catch {
                            a.free(exec_res.output);
                            history_oom = true;
                            break;
                        };
                        history.append(a, .{ .tool = .{ .tool_call_id = id_c, .content = exec_res.output } }) catch {
                            a.free(id_c);
                            a.free(exec_res.output);
                            history_oom = true;
                            break;
                        };
                    }

                    if (history_oom) {
                        rollbackHistoryTo(a, &history, asst_idx);
                        self.settleErrorMessage("out of memory recording tool result");
                        break;
                    }

                    const tool_turn_dur_ms = @max(@as(i64, 0), std.Io.Timestamp.now(self.io, .awake).toMilliseconds() - turn_start_ms);
                    self.last_context_tokens = @max(self.last_context_tokens, compactor.estimateHistoryTokens(history.items));
                    self.tel.mu.lockUncancelable(self.io);
                    self.tel.updateContextLocked(self.last_context_tokens);
                    self.tel.thinking_chars = 0;
                    self.tel.clearLiveThinkingLocked();
                    self.tel.stream_text_buf.clearRetainingCapacity();
                    self.tel.pushEventLocked("{\"type\":\"turn_end\"}");
                    self.tel.mu.unlock(self.io);
                    {
                        var te_buf: [64]u8 = undefined;
                        const te_sum = std.fmt.bufPrint(&te_buf, "turn {d} ended", .{turn_no}) catch "turn ended";
                        self.tel.appendLog(.{
                            .turn = turn_no,
                            .category = .lifecycle,
                            .kind = "turn_end",
                            .duration_ms = tool_turn_dur_ms,
                            .summary = te_sum,
                        });
                    }

                    if (self.isTerminating()) break :outer;
                    if (aborted_mid_batch or self.isAbortedOrTerminating()) {
                        self.settleAborted();
                        break;
                    }
                    if (paused_mid_batch or self.isPauseRequested()) {
                        switch (self.classifyCancel(false)) {
                            .terminating => break :outer,
                            .aborted => self.settleAborted(),
                            .paused => self.settlePaused(false),
                            .resumed, .watchdog => {},
                        }
                        break;
                    }

                    var user_steered_any = false;
                    while (true) {
                        self.mailbox_mu.lockUncancelable(self.io);
                        switch (self.control) {
                            .terminating => {
                                self.mailbox_mu.unlock(self.io);
                                break :outer;
                            },
                            .aborting => {
                                self.mailbox_mu.unlock(self.io);
                                self.settleAborted();
                                break :burst;
                            },
                            .pausing => {
                                self.mailbox_mu.unlock(self.io);
                                self.settlePaused(false);
                                break :burst;
                            },
                            .running, .paused, .resuming => {},
                        }
                        _ = self.pruneStaleBoardMailboxLocked();
                        self.tel.mu.lockUncancelable(self.io);
                        const live_budget = self.tel.turn_budget;
                        const max_steer_budget = @max(live_budget, extendTurnBudget(live_budget, self.tel.max_turns));
                        self.tel.mu.unlock(self.io);
                        if (self.steer_queue.len == 0) {
                            self.mailbox_mu.unlock(self.io);
                            break;
                        }
                        if (burst_turns >= max_steer_budget) {
                            self.clearWatchdogNudgesLocked();
                            self.mailbox_mu.unlock(self.io);
                            break;
                        }
                        const front = self.steer_queue.front().?;
                        if (front.is_watchdog_nudge and burst_turns >= live_budget and !user_steered_any and !self.hasNonWatchdogSteerLocked()) {
                            self.clearWatchdogNudgesLocked();
                            self.mailbox_mu.unlock(self.io);
                            break;
                        }
                        const steer_item = self.steer_queue.popFront().?;
                        self.mailbox_mu.unlock(self.io);
                        if (!steer_item.is_watchdog_nudge) user_steered_any = true;
                        if (steer_item.board_seq) |bs| self.recordDeliveredBoardSeq(bs, steer_item.board_clear_gen);
                        history.append(a, .{ .user = steer_item.text }) catch a.free(steer_item.text);
                    }
                    if (user_steered_any) {
                        self.tel.mu.lockUncancelable(self.io);
                        self.tel.turn_budget = @max(self.tel.turn_budget, extendTurnBudget(self.tel.turn_budget, self.tel.max_turns));
                        self.tel.mu.unlock(self.io);
                        self.tel.cv.broadcast(self.io);
                    }
                    continue;
                }

                // Assistant completed without tool calls: finalize assistant text & reset thinking_chars.
                const final_turn_dur_ms = @max(@as(i64, 0), std.Io.Timestamp.now(self.io, .awake).toMilliseconds() - turn_start_ms);
                self.tel.mu.lockUncancelable(self.io);
                self.tel.thinking_chars = 0;
                self.tel.clearLiveThinkingLocked();
                self.tel.latest_assistant_text.clearRetainingCapacity();
                Telemetry.appendBounded(a, &self.tel.latest_assistant_text, acc.content.items, MAX_ASSISTANT_TEXT_BYTES);
                self.tel.stream_text_buf.clearRetainingCapacity();
                self.tel.setActiveToolLocked(null);
                self.tel.pushEventLocked("{\"type\":\"turn_end\"}");
                self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                self.tel.mu.unlock(self.io);
                {
                    var te_buf: [64]u8 = undefined;
                    const te_sum = std.fmt.bufPrint(&te_buf, "turn {d} ended", .{turn_no}) catch "turn ended";
                    self.tel.appendLog(.{
                        .turn = turn_no,
                        .category = .lifecycle,
                        .kind = "turn_end",
                        .duration_ms = final_turn_dur_ms,
                        .summary = te_sum,
                    });
                }

                if (self.isTerminating()) break :outer;
                if (self.isAbortedOrTerminating()) {
                    self.settleAborted();
                    break;
                }
                if (self.isPauseRequested()) {
                    self.settlePaused(false);
                    break;
                }
                {
                    const manual_compact = self.consumeCompactRequest();
                    const auto_compact = self.shouldRunAutoCompactNow();
                    if (manual_compact or auto_compact) {
                        switch (self.runCompaction(&history, manual_compact, auto_compact)) {
                            .compacted, .skipped => {},
                            .paused_thrash => break :burst,
                            .cancelled => switch (self.classifyCancel(false)) {
                                .terminating => break :outer,
                                .aborted, .watchdog => {
                                    self.settleAborted();
                                    break :burst;
                                },
                                .paused => {
                                    self.settlePaused(false);
                                    break :burst;
                                },
                                .resumed => break :burst,
                            },
                        }
                    }
                }

                self.mailbox_mu.lockUncancelable(self.io);
                switch (self.control) {
                    .terminating => {
                        self.mailbox_mu.unlock(self.io);
                        break :outer;
                    },
                    .aborting => {
                        self.mailbox_mu.unlock(self.io);
                        self.settleAborted();
                        break :burst;
                    },
                    .pausing, .paused => {
                        self.mailbox_mu.unlock(self.io);
                        self.settlePaused(false);
                        break :burst;
                    },
                    .running, .resuming => {},
                }
                _ = self.pruneStaleBoardMailboxLocked();
                while (self.steer_queue.len > 0) {
                    const front = self.steer_queue.front().?;
                    self.tel.mu.lockUncancelable(self.io);
                    const live_budget = self.tel.turn_budget;
                    const next_budget = if (front.is_watchdog_nudge)
                        live_budget
                    else
                        @max(live_budget, extendTurnBudget(live_budget, self.tel.max_turns));
                    const can_continue = burst_turns < next_budget;
                    if (can_continue and !front.is_watchdog_nudge) self.tel.turn_budget = next_budget;
                    self.tel.mu.unlock(self.io);
                    if (can_continue) {
                        const sm = self.steer_queue.popFront().?;
                        self.mailbox_mu.unlock(self.io);
                        if (sm.board_seq) |bs| self.recordDeliveredBoardSeq(bs, sm.board_clear_gen);
                        history.append(a, .{ .user = sm.text }) catch a.free(sm.text);
                        self.tel.cv.broadcast(self.io);
                        continue :burst;
                    }
                    if (front.is_watchdog_nudge) {
                        self.clearWatchdogNudgesLocked();
                        continue;
                    }
                    self.mailbox_mu.unlock(self.io);
                    continue :burst;
                }
                if (self.follow_up_queue.len > 0) {
                    const fm = self.follow_up_queue.popFront().?;
                    self.tel.mu.lockUncancelable(self.io);
                    self.tel.burst_turns = 0;
                    self.tel.turn_budget = self.max_turns;
                    self.tel.max_turns = self.max_turns;
                    self.tel.mu.unlock(self.io);
                    self.mailbox_mu.unlock(self.io);
                    if (fm.board_seq) |bs| self.recordDeliveredBoardSeq(bs, fm.board_clear_gen);
                    history.append(a, .{ .user = fm.text }) catch a.free(fm.text);
                    burst_turns = 0;
                    nudged = false;
                    watchdog_recoveries = 0;
                    self.tel.cv.broadcast(self.io);
                    continue;
                }
                self.tel.mu.lockUncancelable(self.io);
                self.tel.run_had_error = false;
                self.tel.clearLastErrorLocked();
                self.tel.setStateLocked(.idle);
                self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
                self.tel.pushEventLocked("{\"type\":\"agent_end\"}");
                self.tel.mu.unlock(self.io);
                self.mailbox_mu.unlock(self.io);
                self.tel.appendLog(.{
                    .turn = turn_no,
                    .category = .lifecycle,
                    .kind = "idle",
                    .summary = "worker idle",
                });
                self.tel.cv.broadcast(self.io);
                break;
            }
        }

        // Clean worker exit.
        self.tel.mu.lockUncancelable(self.io);
        self.tel.thinking_chars = 0;
        self.tel.clearLiveThinkingLocked();
        self.tel.stream_text_buf.clearRetainingCapacity();
        self.tel.setActiveToolLocked(null);
        self.tel.exit_code = 0;
        self.tel.setStateLocked(.exited);
        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
        self.tel.pushEventLocked("{\"type\":\"exited\",\"exit_code\":0}");
        self.tel.mu.unlock(self.io);
        self.tel.appendLog(.{
            .turn = self.current_turn,
            .category = .lifecycle,
            .kind = "exit",
            .summary = "exited (code=0)",
        });
        self.tel.cv.broadcast(self.io);
    }

    // ── Compaction & Settlement Helpers ─────────────────────────────────

    const CompactionOutcome = enum { skipped, compacted, paused_thrash, cancelled };

    fn runCompaction(
        self: *NativeWorker,
        history: *std.ArrayList(HistoryMsg),
        force: bool,
        allow_anti_thrash: bool,
    ) CompactionOutcome {
        const a = self.allocator;

        // Atomically verify no terminate/abort/pause cancel is pending before resetting `turn_cancel`.
        {
            self.mailbox_mu.lockUncancelable(self.io);
            defer self.mailbox_mu.unlock(self.io);
            if (self.control.cancelsInflight()) return .cancelled;
            self.turn_cancel.reset(self.io);
        }

        self.tel.mu.lockUncancelable(self.io);
        self.tel.compacting = true;
        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
        self.tel.mu.unlock(self.io);
        self.tel.cv.broadcast(self.io);

        defer {
            self.tel.mu.lockUncancelable(self.io);
            self.tel.compacting = false;
            self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
            self.tel.mu.unlock(self.io);
            self.tel.cv.broadcast(self.io);
        }

        const res = compactor.compactHistory(a, self.io, history, .{
            .sushi_url = self.sushi_url,
            .api_key = self.api_key,
            .primary_model = self.model,
            .max_context_tokens = self.max_context_tokens,
            .observed_context_tokens = self.last_context_tokens,
            .fast_model_resolver = self.fast_model_resolver,
            .timeout_sec = self.compact_timeout_sec,
            .cancel_slot = &self.turn_cancel,
            .force = force,
        }) catch |err| switch (err) {
            error.Cancelled => return .cancelled,
            error.OutOfMemory => return .skipped,
        };

        if (allow_anti_thrash) {
            self.last_auto_compact_turn = self.current_turn;
        }

        const model_used = res.modelUsed();
        if (!res.compacted) {
            if (res.fallback) {
                self.tel.appendCompactionLog(
                    self.current_turn,
                    .{
                        .before_tokens = res.before_tokens,
                        .after_tokens = res.after_tokens,
                        .model_used = model_used,
                        .fallback = true,
                    },
                    res.elapsed_ms,
                    "fallback compaction could not shrink context further",
                );
                if (allow_anti_thrash) {
                    const eff_pct = computeCtxPct(self.last_context_tokens, self.max_context_tokens);
                    const prev_opt = self.last_compaction_turn;
                    self.last_compaction_turn = self.current_turn;
                    if (prev_opt) |prev_turn| {
                        const within_window = (self.current_turn -| prev_turn) <= compactor.ANTI_THRASH_TURN_WINDOW;
                        if (within_window and eff_pct >= compactor.ANTI_THRASH_PCT) {
                            self.emitAntiThrashWarning(self.last_context_tokens, eff_pct);
                            self.settlePaused(true);
                            return .paused_thrash;
                        }
                    }
                }
            }
            return .skipped;
        }

        self.last_context_tokens = res.after_tokens;

        var after_pct: u8 = 0;
        self.tel.mu.lockUncancelable(self.io);
        self.tel.compactions += 1;
        self.tel.updateContextLocked(res.after_tokens);
        after_pct = self.tel.ctx_pct;
        self.tel.setLastCompactModelLocked(model_used);
        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
        const ev = std.fmt.allocPrint(
            a,
            "{{\"type\":\"compaction\",\"before_tokens\":{d},\"after_tokens\":{d},\"model_used\":{f},\"elapsed_ms\":{d},\"fallback\":{s}}}",
            .{
                res.before_tokens,
                res.after_tokens,
                json_text.Str{ .s = model_used },
                res.elapsed_ms,
                if (res.fallback) "true" else "false",
            },
        ) catch null;
        if (ev) |s| {
            defer a.free(s);
            self.tel.pushEventLocked(s);
        }
        self.tel.mu.unlock(self.io);
        self.tel.cv.broadcast(self.io);

        self.tel.appendCompactionLog(
            self.current_turn,
            .{
                .before_tokens = res.before_tokens,
                .after_tokens = res.after_tokens,
                .model_used = model_used,
                .fallback = res.fallback,
            },
            res.elapsed_ms,
            null,
        );

        // Anti-thrash guard: 2 consecutive compactions within 2 turns where compacted context
        // still exceeds 85% -> warn @coordinator and pause cleanly instead of looping.
        if (allow_anti_thrash) {
            const prev_opt = self.last_compaction_turn;
            self.last_compaction_turn = self.current_turn;
            if (prev_opt) |prev_turn| {
                const within_window = (self.current_turn -| prev_turn) <= compactor.ANTI_THRASH_TURN_WINDOW;
                if (within_window and after_pct >= compactor.ANTI_THRASH_PCT) {
                    self.emitAntiThrashWarning(res.after_tokens, after_pct);
                    self.settlePaused(true);
                    return .paused_thrash;
                }
            }
        }
        return .compacted;
    }

    fn emitAntiThrashWarning(self: *NativeWorker, after_tokens: u64, after_pct: u8) void {
        const a = self.allocator;
        const warn = std.fmt.allocPrint(
            a,
            "@coordinator Compaction anti-thrash paused @{s}: compacted context remains at {d}% ({d}/{d} tokens) after consecutive compactions within 2 turns. Steer, narrow scope, or resume when ready.",
            .{ self.worker_name, after_pct, after_tokens, self.max_context_tokens },
        ) catch null;
        defer if (warn) |w| a.free(w);

        if (self.board_hooks) |hooks| {
            const msg = warn orelse "@coordinator Compaction anti-thrash paused worker: context still >= 85% after consecutive compactions.";
            if (hooks.postFn(hooks.ctx, a, self.worker_name, msg, .auto)) |resp| {
                a.free(resp);
            } else |_| {}
        }

        self.tel.mu.lockUncancelable(self.io);
        const ev = std.fmt.allocPrint(a, "{{\"type\":\"compaction_thrash\",\"ctx_pct\":{d},\"context_tokens\":{d}}}", .{
            after_pct,
            after_tokens,
        }) catch null;
        if (ev) |s| {
            defer a.free(s);
            self.tel.pushEventLocked(s);
        }
        self.tel.mu.unlock(self.io);

        self.tel.appendLog(.{
            .turn = self.current_turn,
            .category = .lifecycle,
            .kind = "compaction_thrash",
            .is_error = true,
            .summary = warn orelse "compaction anti-thrash paused worker",
            .text = warn,
        });
    }

    fn settlePaused(self: *NativeWorker, force_pause: bool) void {
        self.mailbox_mu.lockUncancelable(self.io);
        self.clearWatchdogNudgesLocked();
        if (self.control.isAbortedOrTerminating()) {
            self.mailbox_mu.unlock(self.io);
            return;
        }
        if (!force_pause and !self.control.isPausedOrPausing()) {
            // Concurrent `resumePaused()` cleared pause: never clobber `.running` back to `.paused`.
            self.mailbox_mu.unlock(self.io);
            return;
        }
        self.control = .{ .paused = .{ .compact_pending = self.control.compactPending() } };
        self.tel.mu.lockUncancelable(self.io);
        const turn_snap = self.tel.turns;
        self.tel.thinking_chars = 0;
        self.tel.clearLiveThinkingLocked();
        self.tel.setActiveToolLocked(null);
        self.tel.stream_text_buf.clearRetainingCapacity();
        self.tel.setStateLocked(.paused);
        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
        self.tel.pushEventLocked("{\"type\":\"paused\"}");
        self.tel.mu.unlock(self.io);
        self.mailbox_mu.unlock(self.io);
        self.tel.appendLog(.{
            .turn = turn_snap,
            .category = .lifecycle,
            .kind = "paused",
            .summary = "worker paused",
        });
        self.tel.cv.broadcast(self.io);
    }

    fn initTurnAcc(self: *NativeWorker, turn_no: u64) SseTurnAcc {
        return .{
            .allocator = self.allocator,
            .io = self.io,
            .tel = self.tel,
            .turn_no = turn_no,
            .max_thinking_chars = worker_types.thinkingWatchdogChars().load(.monotonic),
            .on_soft_nudge_ctx = self,
            .on_soft_nudge_fn = onWatchdogSoftNudge,
            .cancel_slot = &self.turn_cancel,
        };
    }

    fn onWatchdogSoftNudge(ctx: *anyopaque, thinking_len: usize, limit: usize) void {
        const self: *NativeWorker = @ptrCast(@alignCast(ctx));
        self.enqueueWatchdogSoftNudge(thinking_len, limit);
    }

    pub fn enqueueWatchdogSoftNudge(self: *NativeWorker, thinking_len: usize, limit: usize) void {
        const msg = sse_client.WATCHDOG_SOFT_NUDGE_MSG;
        const turn = blk: {
            self.mailbox_mu.lockUncancelable(self.io);
            defer self.mailbox_mu.unlock(self.io);
            if (self.control.isAbortedOrTerminating() or self.control.isPausedOrPausing()) return;
            self.tel.mu.lockUncancelable(self.io);
            defer self.tel.mu.unlock(self.io);
            if (self.tel.state == .exited) return;

            var it = self.steer_queue.iterator();
            while (it.next()) |item| {
                if (item.is_watchdog_nudge) return;
            }
            self.steer_queue.ensureUnusedCapacity(self.allocator, 1) catch return;
            const text = self.allocator.dupe(u8, msg) catch return;
            self.steer_queue.pushBackAssumeCapacity(.{ .text = text, .is_watchdog_nudge = true });
            self.cmd_seq += 1;
            self.tel.pushEventLocked("{\"type\":\"thinking_watchdog\",\"action\":\"nudge\"}");
            self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
            break :blk self.tel.turns;
        };
        self.mailbox_cv.broadcast(self.io);
        self.tel.cv.broadcast(self.io);
        var buf: [128]u8 = undefined;
        const summary = std.fmt.bufPrint(&buf, "thinking reached {d} bytes (half of {d}), auto-sent steer", .{ thinking_len, limit }) catch "thinking nudge";
        self.tel.appendLog(.{
            .turn = turn,
            .category = .thinking,
            .kind = "thinking_nudge",
            .summary = summary,
            .text = msg,
        });
    }

    /// Caller holds mailbox_mu. Rotate the original queue once to preserve steer order.
    pub fn clearWatchdogNudgesLocked(self: *NativeWorker) void {
        for (0..self.steer_queue.len) |_| {
            const item = self.steer_queue.popFront().?;
            if (item.is_watchdog_nudge) {
                self.allocator.free(item.text);
            } else {
                self.steer_queue.pushBackAssumeCapacity(item);
            }
        }
    }

    fn hasNonWatchdogSteerLocked(self: *NativeWorker) bool {
        var it = self.steer_queue.iterator();
        while (it.next()) |item| {
            if (!item.is_watchdog_nudge) return true;
        }
        return false;
    }

    fn noteWatchdogTrip(self: *NativeWorker, turn_no: u64, reason: []const u8, thinking_len: usize, will_recover: bool) void {
        const a = self.allocator;
        const sum = std.fmt.allocPrint(a, "thinking watchdog tripped ({s}, {d} thinking chars)", .{ reason, thinking_len }) catch null;
        defer if (sum) |s| a.free(s);
        self.tel.appendLog(.{
            .turn = turn_no,
            .category = .thinking,
            .kind = "watchdog",
            .summary = sum orelse "thinking watchdog tripped",
        });
        if (!will_recover) return;
        self.tel.mu.lockUncancelable(self.io);
        self.tel.thinking_chars = 0;
        self.tel.clearLiveThinkingLocked();
        self.tel.stream_text_buf.clearRetainingCapacity();
        self.tel.pushEventLocked("{\"type\":\"thinking_watchdog\",\"action\":\"recover\"}");
        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
        self.tel.mu.unlock(self.io);
        self.tel.cv.broadcast(self.io);
    }

    fn settleWatchdogExhausted(self: *NativeWorker, turn_no: u64) void {
        self.mailbox_mu.lockUncancelable(self.io);
        _ = self.pruneStaleBoardMailboxLocked();
        self.clearWatchdogNudgesLocked();
        const has_queued = self.steer_queue.len > 0 or self.follow_up_queue.len > 0;
        self.tel.mu.lockUncancelable(self.io);
        self.tel.thinking_chars = 0;
        self.tel.clearLiveThinkingLocked();
        self.tel.setActiveToolLocked(null);
        self.tel.stream_text_buf.clearRetainingCapacity();
        if (self.tel.latest_assistant_text.items.len == 0) {
            Telemetry.appendBounded(self.allocator, &self.tel.latest_assistant_text, "[stopped: thinking watchdog tripped repeatedly]", MAX_ASSISTANT_TEXT_BYTES);
        }
        self.tel.pushEventLocked("{\"type\":\"thinking_watchdog\",\"action\":\"settled\"}");
        if (!has_queued) self.tel.setStateLocked(.idle);
        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
        self.tel.pushEventLocked("{\"type\":\"agent_end\"}");
        self.tel.mu.unlock(self.io);
        self.mailbox_mu.unlock(self.io);
        self.tel.appendLog(.{
            .turn = turn_no,
            .category = .lifecycle,
            .kind = "watchdog_settled",
            .summary = "worker settled after repeated thinking watchdog trips",
        });
        self.tel.cv.broadcast(self.io);
    }

    fn settleAborted(self: *NativeWorker) void {
        self.mailbox_mu.lockUncancelable(self.io);
        if (self.control.isAborting()) self.control = .{ .running = .{} };
        _ = self.pruneStaleBoardMailboxLocked();
        self.clearWatchdogNudgesLocked();
        const has_queued = self.steer_queue.len > 0 or self.follow_up_queue.len > 0;
        self.tel.mu.lockUncancelable(self.io);
        const turn_snap = self.tel.turns;
        self.tel.thinking_chars = 0;
        self.tel.clearLiveThinkingLocked();
        self.tel.aborted = true;
        self.tel.run_had_error = false;
        self.tel.clearLastErrorLocked();
        self.tel.setActiveToolLocked(null);
        self.tel.stream_text_buf.clearRetainingCapacity();
        if (!has_queued) self.tel.setStateLocked(.idle);
        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
        self.tel.pushEventLocked("{\"type\":\"agent_settled\",\"aborted\":true}");
        self.tel.mu.unlock(self.io);
        self.mailbox_mu.unlock(self.io);
        self.tel.appendLog(.{
            .turn = turn_snap,
            .category = .lifecycle,
            .kind = "abort",
            .summary = "turn aborted",
        });
        self.tel.cv.broadcast(self.io);
    }

    fn settleError(self: *NativeWorker, prefix: []const u8, err: anyerror) void {
        const msg = std.fmt.allocPrint(self.allocator, "{s}: {s}", .{ prefix, @errorName(err) }) catch null;
        defer if (msg) |m| self.allocator.free(m);
        self.settleErrorMessage(msg orelse prefix);
    }

    fn settleErrorMessage(self: *NativeWorker, msg: []const u8) void {
        self.mailbox_mu.lockUncancelable(self.io);
        _ = self.pruneStaleBoardMailboxLocked();
        self.clearWatchdogNudgesLocked();
        const has_queued = self.steer_queue.len > 0 or self.follow_up_queue.len > 0;
        self.tel.mu.lockUncancelable(self.io);
        const turn_snap = self.tel.turns;
        self.tel.thinking_chars = 0;
        self.tel.clearLiveThinkingLocked();
        self.tel.stream_text_buf.clearRetainingCapacity();
        self.tel.setActiveToolLocked(null);
        self.tel.setLastErrorLocked(msg);
        self.tel.run_had_error = true;
        if (!has_queued) self.tel.setStateLocked(.@"error");
        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
        const ev = std.fmt.allocPrint(self.allocator, "{{\"type\":\"error\",\"detail\":{f}}}", .{
            json_text.Str{ .s = truncateUtf8(msg, MAX_EVENT_FIELD_BYTES) },
        }) catch null;
        if (ev) |s| {
            defer self.allocator.free(s);
            self.tel.pushEventLocked(s);
        }
        self.tel.mu.unlock(self.io);
        self.mailbox_mu.unlock(self.io);
        self.tel.appendLog(.{
            .turn = turn_snap,
            .category = .lifecycle,
            .kind = "error",
            .is_error = true,
            .summary = msg,
            .text = msg,
        });
        self.tel.cv.broadcast(self.io);
    }
};
