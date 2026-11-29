//! The process globals of the server: what `main.zig` and the settings API set at launch and the handlers, bills and the
//! scheduler read. Written before `serve` accepts a connection unless a field says otherwise.
const std = @import("std");
const settings_resolve = @import("settings_resolve.zig");
const model_settings = @import("model_settings.zig");
const trunk = @import("trunk.zig");
const scheduler_mod = @import("scheduler.zig");
const model_registry_mod = @import("model_registry.zig");
const vision_queue = @import("vision_queue.zig");
const disk_placement = @import("disk_placement.zig");
const kv_disk_writer = @import("kv_disk_writer.zig");

const ModelRegistry = model_registry_mod.ModelRegistry;

/// Global flag set by signal handler for graceful shutdown.
pub var shutdown_requested = std.atomic.Value(bool).init(false);

var shutdown_wake_state = std.atomic.Value(u8).init(0);
var shutdown_wake_read = std.atomic.Value(std.posix.fd_t).init(-1);
var shutdown_wake_write = std.atomic.Value(std.posix.fd_t).init(-1);

/// A self-pipe that a shutdown writes so the accept loop and connection waits wake at once instead of at their poll
/// timeout; the write end is safe to use from the signal handler.
pub fn ensureShutdownWake() std.posix.fd_t {
    while (true) {
        switch (shutdown_wake_state.load(.acquire)) {
            2 => return shutdown_wake_read.load(.acquire),
            3 => return -1,
            1 => std.atomic.spinLoopHint(),
            else => {
                if (shutdown_wake_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) != null) continue;
                var fds: [2]std.posix.fd_t = undefined;
                if (std.c.pipe(&fds) != 0) {
                    shutdown_wake_state.store(3, .release);
                    return -1;
                }
                const nonblock: usize = @as(u32, @bitCast(std.c.O{ .NONBLOCK = true }));
                for (fds) |fd| {
                    _ = std.posix.system.fcntl(fd, std.posix.F.SETFD, @as(usize, std.posix.FD_CLOEXEC));
                    const fl = std.posix.system.fcntl(fd, std.posix.F.GETFL, @as(usize, 0));
                    if (fl >= 0) _ = std.posix.system.fcntl(fd, std.posix.F.SETFL, @as(usize, @intCast(fl)) | nonblock);
                }
                shutdown_wake_read.store(fds[0], .release);
                shutdown_wake_write.store(fds[1], .release);
                shutdown_wake_state.store(2, .release);
                return fds[0];
            },
        }
    }
}

pub fn shutdownWakeReadFd() std.posix.fd_t {
    return shutdown_wake_read.load(.acquire);
}

pub fn wakeShutdown() void {
    const wfd = shutdown_wake_write.load(.acquire);
    if (wfd < 0) return;
    const b = [_]u8{1};
    _ = std.posix.system.write(wfd, &b, 1);
}

pub fn drainShutdownWakeIfNotRequested() void {
    const rfd = shutdown_wake_read.load(.acquire);
    if (rfd < 0) return;
    var buf: [64]u8 = undefined;
    while (!shutdown_requested.load(.acquire)) {
        const rc = std.posix.system.read(rfd, &buf, buf.len);
        if (rc <= 0) break;
    }
    if (shutdown_requested.load(.acquire)) wakeShutdown();
}

pub var completion_id_counter = std.atomic.Value(i64).init(0);

/// The cap in bytes on an HTTP request and a WebSocket message. The settings API changes it while serving; each reads it once.
pub var max_request_bytes = std.atomic.Value(usize).init(@as(usize, model_settings.default_max_request_mb) << 20);

pub fn setMaxRequestMb(value: ?u32) void {
    max_request_bytes.store(@as(usize, value orelse model_settings.default_max_request_mb) << 20, .monotonic);
}

/// `server.continue_after_thought`: a reply whose turn ends inside its thought is continued once after its closed think
/// block. The settings API changes it while serving; each request reads it once, at its turn's end.
var continue_after_thought = std.atomic.Value(bool).init(true);

pub fn setContinueAfterThought(on: bool) void {
    continue_after_thought.store(on, .monotonic);
}

pub fn continueAfterThought() bool {
    return continue_after_thought.load(.monotonic);
}

/// Optional global API key (`--api-key`). When set, every NON-LOOPBACK request
/// (i.e. from another machine over the network) except the `/health` probe and
/// CORS preflight requires the key — the OpenAI/Anthropic APIs AND the
/// metrics feed. Loopback (127.0.0.0/8, ::1) is TRUSTED and
/// exempt, so the local app + a local browser keep working with no credentials;
/// the key protects the surface that actually matters — network exposure
/// (`--host 0.0.0.0`). Accepted as `Authorization: Bearer <key>`, `x-api-key:
/// <key>` (Anthropic), HTTP Basic (browser pages — the key is the password), or
/// an `?api_key=` / `?key=` query param. null ⇒ fully open (default, unchanged).
pub var g_api_key: ?[]const u8 = null;

/// `--api-key-strict`: drop the loopback exemption, so the key is required
/// from 127.0.0.1 too (`/health` and CORS preflight stay open). For hosts
/// where localhost is NOT one trust domain — an embedding application that
/// generates a fresh key per start wants "only the process holding the key
/// can drive inference", and loopback exemption made any local process (and
/// any browser page via a simple no-preflight POST) a key holder. No effect
/// unless `--api-key` is set.
pub var g_api_key_strict: bool = false;

/// Tool-call ARGUMENT auto-correct. When true (default), parsed tool-call
/// arguments are coerced to the types the request's tool schema declares
/// (`tool_schema.coerceToolArgsToSchema` — e.g. Python's `False` → JSON `false`, an
/// `edits` array shipped as a string → a real array). `--no-tool-autocorrect`
/// turns it OFF: arguments pass through exactly as the model emitted them (still
/// valid JSON — the parse-repair + safety net always run; this gates ONLY the
/// schema-type coercion, the opinionated layer). Off means a weak model's
/// mistyped value reaches the client verbatim, which strict clients reject.
pub var g_tool_autocorrect: bool = true;

/// `--parent-pid`: a host runs this engine, so the host (not `/v1/update`) updates it.
pub var host_managed: bool = false;
/// The bind `serve` listens on; `/v1/update` checks the page's Origin against it.
pub var listen_host: []const u8 = default_host;
pub var listen_port: u16 = default_port;

pub const default_host: []const u8 = "127.0.0.1";
pub const default_port: u16 = @import("default_port.zig").port;

/// Server-level configuration. Single source of truth for all process-wide
/// defaults that handlers might consult. Populated once by `serve()` from
/// its CLI args; read-only afterwards (no synchronization required, the
/// values don't change for the server's lifetime).
pub const ServerConfig = struct {
    /// Starts an embedded client only after this process owns its listening socket.
    on_ready: ?*const fn (u16) anyerror!std.Thread = null,
    /// Starts a client that submits to the scheduler directly, once the model is loaded and the context is
    /// pinned. The server binds no socket; the client ends the run with `requestShutdown`.
    embedded_client: ?*const fn () anyerror!std.Thread = null,
    /// A test build's server names the side its loads run on (`cooler_side.forTest`); null keeps a test's MLX.
    test_on_cooler: ?bool = null,
    /// A test build's cold loads skip the served warm sweep (`cooler_warm.warmServed`); a release build ignores it.
    test_skip_warm: bool = false,
    /// Maximum context size (0 = unlimited). `--ctx-size N`.
    max_context_size: u32 = 0,
    /// Request timeout in seconds (0 = no timeout). `--timeout N`.
    request_timeout_sec: u32 = 300,
    /// Default reasoning budget in tokens (-1 = unlimited).
    /// Defaults for sampling fields the request OMITS, set by `--temp` /
    /// `--top-p` / `--top-k` in serve mode (the macOS app passes its Settings
    /// values so external clients like Claude Code — which send no sampling
    /// params at all — inherit them). null = flag not given; resolution falls
    /// through to the model's generation_config.json recommendation, then the
    /// hardcoded fallback. Explicit request body fields always win. See
    /// `resolveSamplingDefault`.
    default_temperature: ?f32 = null,
    default_top_p: ?f32 = null,
    default_top_k: ?u32 = null,
    /// Default `max_tokens` for a request that omits the field (`--max-tokens N` in serve mode;
    /// 0 = flag not given, the model's default then the engine's apply). Read through `launchMaxTokensDefault`.
    default_max_tokens: u32 = 0,
    /// `--mtp`: force the native MTP head ON for MoE targets too. The
    /// per-request default is otherwise `sidecar loaded and !isMoe()` (the
    /// verify-forward expert-routing caution the drafter shares), which makes
    /// a MoE MTP checkpoint unreachable from any client that doesn't send
    /// `enable_mtp:true` in the body. Per-request `enable_mtp` still wins.
    default_force_mtp: bool = false,
};

/// Explicit launch choice, for the bills a load runs before `global_scheduler` is published.
pub var configured_mtp: ?bool = null;

/// Live process-wide config. Mutated by `serve()` at startup from its
/// parameters; never written from a handler after that. Public so main.zig
/// can supply defaults (notably the per-request override CLI flags don't
/// flow through `serve()` arguments).
pub var server_config: ServerConfig = .{};

/// Plan 01 Phase 2 — continuous-batching scheduler. Always non-null in
/// serve mode (set by `serve()`); null only before `serve()` runs. Every
/// inference request handler routes through this; the scheduler's
/// inference thread is the single mlx-call site.
pub var global_scheduler: ?*scheduler_mod.Scheduler = null;

/// The boot's explicit `--kv-quant`, published by `serve()` before `Scheduler.init` so a
/// load-time bill sees it (the scheduler does not exist yet during the load; asking it billed
/// the SSD-first session at bf16, ~8.6 GB of idle allowance lost at 786k). Null = unflagged.
pub var configured_kv_quant: ?trunk.KVQuantConfig = null;

/// Plan 05 — model registry. Always non-null in serve mode (set by
/// `serve()`); handleConnection resolves `model` body fields against this
/// per request via `ensureLoaded`/`release`.
pub var global_registry: ?*ModelRegistry = null;

/// `--edit on|off`: whether a new chat on the page starts with its write tools on. Each chat's
/// Edit chip then switches them for itself.
pub var g_web_edit: bool = false;

/// Whether prefix reuse is configured at all: 1 when RAM retention or the SSD tier is on, 0 only when both are off.
/// Not a count: the hot cache keeps what its memory holds.
pub var prefix_cache_capacity: u32 = 1;
/// RAM retention is opt-in: `--prefix-cache-mem` turns it on, `0` or `off` keeps it off.
pub var prefix_cache_ram_enabled: bool = false;

/// The RAM tier's byte budget, read only where RAM retention is on (`--prefix-cache-mem`). The cache
/// evicts LRU entries on commit until `current_kv_bytes + new_bytes <= prefix_cache_mem_bytes`. 0
/// disables the byte budget (the machine's headroom and a model's `max_kv_tokens` still apply).
pub var prefix_cache_mem_bytes: u64 = PREFIX_CACHE_MEM_DEFAULT;
pub const PREFIX_CACHE_MEM_DEFAULT: u64 = 2 * 1024 * 1024 * 1024;
/// `.flag` once `--prefix-cache-mem` is given: the operator's number is used as given, even when it equals the default.
pub var prefix_cache_mem_source: settings_resolve.Source = .default;

/// `--prefix-cache-mem 0` (or `off`) is "no RAM retention".
pub fn ramRetentionForMemArg(mem_bytes: u64) bool {
    return mem_bytes > 0;
}

test "ramRetentionForMemArg: a zero budget keeps RAM retention off" {
    try std.testing.expect(!ramRetentionForMemArg(0));
    try std.testing.expect(ramRetentionForMemArg(1 << 30));
}

/// The SSD tier's byte ask (`--prefix-cache-disk`, 0 = off). Committed KV prefixes persist as chunked
/// safetensors under `~/.sushi/kv-cache/<model-fingerprint>` and are restored across restarts instead
/// of recomputed, LRU-evicted to the budget. Unnamed, the ask is the 20 GB ceiling and the tier is on;
/// `prefixCacheDiskForLoad` sizes the real budget per model (the Swift app's Settings toggle passes the flag).
pub var prefix_cache_disk_bytes: u64 = disk_placement.DEFAULT_DISK_CAP;
/// Who named the ask: `--prefix-cache-disk` (`.flag`) or `server.prefix_cache_disk_gb` (`.model_settings`) make the
/// number the budget as given; `.default` leaves it to the per-model sizing.
pub var prefix_cache_disk_source: settings_resolve.Source = .default;

/// The settings API's write. Publishes the bytes before a named source, so a reader that sees the source sees its number.
pub fn setDiskAsk(bytes: u64, source: settings_resolve.Source) void {
    if (source != .default) {
        @atomicStore(u64, &prefix_cache_disk_bytes, bytes, .monotonic);
        @atomicStore(settings_resolve.Source, &prefix_cache_disk_source, source, .release);
    } else {
        @atomicStore(settings_resolve.Source, &prefix_cache_disk_source, source, .release);
        @atomicStore(u64, &prefix_cache_disk_bytes, bytes, .monotonic);
    }
}

/// The SSD writer's permit, sized once from host RAM at startup (`kv_disk_writer.permitForRam`); the
/// scheduler arms every writer with it.
pub var disk_writer_permit_bytes: u64 = kv_disk_writer.DEFAULT_PERMIT_BYTES;

/// Phase 1 (performance-plan): SSM/conv state snapshot stride during prefill,
/// in tokens. Non-zero values enable multi-turn warm reuse on hybrid SSM
/// architectures (Flash-Next GatedDeltaNet). Set to 0 to disable (fall back to pre-Phase-1 behavior:
/// hybrid models bypass the hot prefix cache entirely). Override via
/// `--ssm-checkpoint-stride N`.
///
/// Default 256. The stride forces a prefill CHUNK boundary at every multiple
/// (to snapshot SSM/sliding-window state mid-prompt). On dense / non-MoE-hybrid
/// models prefill is compute-bound, so a fine 256 stride is ~free and buys
/// finer warm mid-prompt reuse. **MoE models are different**: their prefill is
/// memory-bound on the per-expert weights, and every extra chunk re-streams
/// ~all expert weights from HBM, so a fine stride silently costs cold prefill
/// on a MoE (an 850-token prompt = 4 chunks = ~4x expert-weight traffic). To
/// avoid that, the prefill loop
/// **coarsens this stride to >= PREFILL_CHUNK for MoE models only** (see
/// `generate.effectiveSsmCheckpointStride`), so MoE prefill is never
/// over-chunked at any prompt length while non-MoE keeps the fine stride.
/// The always-on end-of-prompt snapshot preserves append-growth multi-turn
/// reuse for MoE regardless. 0 disables (hybrid models then bypass the hot cache);
/// only tests move it off the default.
pub const SSM_CHECKPOINT_STRIDE_DEFAULT: u32 = 256;
pub var ssm_checkpoint_stride: u32 = SSM_CHECKPOINT_STRIDE_DEFAULT;

/// Phase 1: cap on the number of checkpoints retained per request. Snapshots
/// past this drop the oldest (front of list) to keep memory bounded on very
/// long prompts. 0 = unlimited (rely on the prefix-cache byte budget alone).
pub var ssm_checkpoint_max: u32 = 16;

/// Plan 01 — continuous batching: maximum concurrent in-flight requests sharing
/// the inference thread's batched-decode pass. Set via `--max-concurrent N`.
/// Default 1 = legacy single-slot behavior (no scheduler engagement, every
/// existing test bit-identical). Values >1 require Phase 2's scheduler wiring
/// (handler refactor + per-connection threads), which the `serve()` startup
/// guard checks before enabling.
pub var max_concurrent: u32 = 1;
/// `--max-concurrent` as given; null = the flag was not passed, so a model's own key, else the saved
/// `server.max_concurrent`, else 1 decides.
pub var max_concurrent_flag: ?u32 = null;

const no_max_concurrent_file = std.math.maxInt(u32);
var max_concurrent_file = std.atomic.Value(u32).init(no_max_concurrent_file);

/// The saved `server.max_concurrent`, the default of every model without a key of its own; the settings API sets it
/// while serving, and a load reads it.
pub fn setMaxConcurrentFile(n: ?u32) void {
    max_concurrent_file.store(n orelse no_max_concurrent_file, .monotonic);
}

pub fn maxConcurrentFile() ?u32 {
    const n = max_concurrent_file.load(.monotonic);
    return if (n == no_max_concurrent_file) null else n;
}

/// How far under the enforced wired limit a plan may reach: past the limit Metal returns
/// zeros before an uncatchable abort, so a real transient's worth of margin stays unplanned.
pub const WIRED_LIMIT_MARGIN_BYTES: u64 = @as(u64, model_settings.default_wired_margin_gib) << 30;
pub const STATIC_WIRED_LIMIT_MARGIN_BYTES: u64 = @as(u64, model_settings.default_static_wired_margin_gib) << 30;

/// `--wired-margin-gib` in bytes; null = not given. It outranks the saved `server.wired_margin_gib`.
pub var wired_margin_flag_bytes: ?u64 = null;

/// The saved `server.wired_margin_gib`, `no_wired_margin_file` = none (0 is a margin). The settings API sets it while
/// serving.
const no_wired_margin_file = std.math.maxInt(u32);
var wired_margin_file_gib = std.atomic.Value(u32).init(no_wired_margin_file);

pub fn setWiredMarginFile(gib: ?u32) void {
    wired_margin_file_gib.store(gib orelse no_wired_margin_file, .monotonic);
}

fn wiredMarginBytesWithDefault(default_bytes: u64) u64 {
    const file = wired_margin_file_gib.load(.monotonic);
    return settings_resolve.resolve(u64, wired_margin_flag_bytes, if (file != no_wired_margin_file) @as(u64, file) << 30 else null, default_bytes).value;
}

/// What stays unplanned under a raised wired limit: flag, else the saved value, else the default. Every reader asks at
/// the moment it plans, so a save reaches the next request and the next load.
pub fn wiredMarginBytes() u64 {
    return wiredMarginBytesWithDefault(WIRED_LIMIT_MARGIN_BYTES);
}

/// Default wired margin for static-bill loads (`0 GiB`): static loads measure their weights, slabs, static pool,
/// pipelines, and arena on the ledger and add `BILL_MARGIN_BYTES`, leaving `GPU_FLOOR_SLACK_BYTES` + `gpu_floor` under
/// the declared limit unless `--wired-margin-gib` or `server.wired_margin_gib` overrides.
pub fn staticWiredMarginBytes() u64 {
    return wiredMarginBytesWithDefault(STATIC_WIRED_LIMIT_MARGIN_BYTES);
}

// Numeric slot diagnostics cross to error mapping only on this connection's thread.
pub threadlocal var slot_memory_context_refusal: ?model_registry_mod.MemoryContextRefusal = null;
pub threadlocal var slot_media_refusal: ?vision_queue.MediaRefusal = null;
pub threadlocal var slot_forward_refusal: ?@import("forward_refusal.zig").Text = null;

/// Lifecycle gate for the background gauge sampler thread: starts at most once per `serve()` run
/// (`--metrics` at boot or `POST /metrics/enable`), joins and closes on `stop()`, and re-arms on
/// `reset()` when a subsequent `serve()` starts in the same process.
pub const GaugeSampler = struct {
    pub const idle: u8 = 0;
    pub const spawning: u8 = 1;
    pub const running: u8 = 2;
    pub const stopping: u8 = 3;
    pub const closed: u8 = 4;

    state: std.atomic.Value(u8) = .init(idle),
    thread: std.Thread = undefined,
    stop_flag: std.atomic.Value(bool) = .init(false),

    /// Re-arms the gate for a fresh `serve()` run once any prior run has finished `stop()`.
    pub fn reset(self: *GaugeSampler) void {
        const cur = self.state.load(.acquire);
        std.debug.assert(cur == idle or cur == closed);
        self.stop_flag.store(false, .monotonic);
        self.state.store(idle, .release);
    }

    /// Spawns `comptime run(ctx, &self.stop_flag)` once while in `idle`. A no-op once already
    /// spawning, running, stopping, or closed.
    pub fn start(self: *GaugeSampler, comptime run: anytype, ctx: anytype) !void {
        if (self.state.cmpxchgStrong(idle, spawning, .acq_rel, .monotonic) != null) return;
        if (self.stop_flag.load(.acquire)) {
            self.state.store(closed, .release);
            return;
        }
        self.thread = std.Thread.spawn(.{}, run, .{ ctx, &self.stop_flag }) catch |err| {
            self.state.store(if (self.stop_flag.load(.acquire)) closed else idle, .release);
            return err;
        };
        self.state.store(running, .release);
    }

    /// Signals any running thread to exit, joins it once, and closes the gate so late `POST /metrics/enable`
    /// calls during shutdown cannot spawn a thread against a freed scheduler.
    pub fn stop(self: *GaugeSampler) void {
        self.stop_flag.store(true, .release);
        while (true) switch (self.state.load(.acquire)) {
            idle => if (self.state.cmpxchgStrong(idle, closed, .acq_rel, .monotonic) == null) return,
            spawning, stopping => std.atomic.spinLoopHint(),
            running => if (self.state.cmpxchgStrong(running, stopping, .acq_rel, .monotonic) == null) {
                self.thread.join();
                self.state.store(closed, .release);
                return;
            },
            else => return,
        };
    }
};

test "gauge sampler: stop closes the gate, and reset re-arms both state and stop flag for a subsequent serve" {
    const t = std.testing;
    const Probe = struct {
        starts: std.atomic.Value(u32) = .init(0),
        stayed_running: std.atomic.Value(u32) = .init(0),
        exits: std.atomic.Value(u32) = .init(0),

        fn loop(self: *@This(), stop: *const std.atomic.Value(bool)) void {
            if (!stop.load(.acquire)) _ = self.stayed_running.fetchAdd(1, .acq_rel);
            _ = self.starts.fetchAdd(1, .acq_rel);
            const nap = std.c.timespec{ .sec = 0, .nsec = 1_000_000 };
            while (!stop.load(.acquire)) _ = std.c.nanosleep(&nap, null);
            _ = self.exits.fetchAdd(1, .acq_rel);
        }
    };

    var gate: GaugeSampler = .{};
    var probe: Probe = .{};

    // Run 1: idle -> stop (e.g. a serve() without --metrics) closes the gate.
    gate.stop();
    try t.expectEqual(GaugeSampler.closed, gate.state.load(.acquire));
    try t.expect(gate.stop_flag.load(.acquire));
    // Starting while closed is a no-op.
    try gate.start(Probe.loop, &probe);
    try t.expectEqual(@as(u32, 0), probe.starts.load(.acquire));

    // Racing stop_flag before spawn transitions idle -> spawning -> closed without spawning.
    gate.reset();
    gate.stop_flag.store(true, .release);
    try gate.start(Probe.loop, &probe);
    try t.expectEqual(GaugeSampler.closed, gate.state.load(.acquire));
    try t.expectEqual(@as(u32, 0), probe.starts.load(.acquire));

    // Run 2: reset re-arms both state and stop_flag, so start spawns and runs until stop.
    gate.reset();
    try t.expectEqual(GaugeSampler.idle, gate.state.load(.acquire));
    try t.expect(!gate.stop_flag.load(.acquire));
    try gate.start(Probe.loop, &probe);
    defer gate.stop();
    try t.expectEqual(GaugeSampler.running, gate.state.load(.acquire));
    // Second start while running is idempotent.
    try gate.start(Probe.loop, &probe);
    var wait1: @import("test_wait.zig").Bounded = .{ .what = "gauge sampler probe run 2" };
    while (probe.starts.load(.acquire) < 1) try wait1.tick();
    gate.stop();
    try t.expectEqual(GaugeSampler.closed, gate.state.load(.acquire));
    try t.expectEqual(@as(u32, 1), probe.starts.load(.acquire));
    try t.expectEqual(@as(u32, 1), probe.stayed_running.load(.acquire));
    try t.expectEqual(@as(u32, 1), probe.exits.load(.acquire));

    // Run 3: a second running -> concurrent stop -> reset -> start cycle also sees stop_flag == false
    // and joins the thread exactly once across racing stop() callers.
    gate.reset();
    try gate.start(Probe.loop, &probe);
    var wait2: @import("test_wait.zig").Bounded = .{ .what = "gauge sampler probe run 3" };
    while (probe.starts.load(.acquire) < 2) try wait2.tick();
    const Stopper = struct {
        fn run(g: *GaugeSampler, go: *const std.atomic.Value(bool)) void {
            while (!go.load(.acquire)) std.atomic.spinLoopHint();
            g.stop();
        }
    };
    var go = std.atomic.Value(bool).init(false);
    const s1 = try std.Thread.spawn(.{}, Stopper.run, .{ &gate, &go });
    const s2 = try std.Thread.spawn(.{}, Stopper.run, .{ &gate, &go });
    go.store(true, .release);
    s1.join();
    s2.join();
    try t.expectEqual(GaugeSampler.closed, gate.state.load(.acquire));
    try t.expectEqual(@as(u32, 2), probe.starts.load(.acquire));
    try t.expectEqual(@as(u32, 2), probe.stayed_running.load(.acquire));
    try t.expectEqual(@as(u32, 2), probe.exits.load(.acquire));
}
