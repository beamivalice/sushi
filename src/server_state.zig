//! The process globals of the server: what `main.zig` and the settings API set at launch and the handlers, bills and the
//! scheduler read. Written before `serve` accepts a connection unless a field says otherwise.
const std = @import("std");
const io_util = @import("io_util.zig");
const setting_source = @import("setting_source.zig");
const model_settings = @import("model_settings.zig");
const trunk = @import("trunk.zig");
const scheduler_mod = @import("scheduler.zig");
const model_registry_mod = @import("model_registry.zig");
const vision_queue = @import("vision_queue.zig");
const kv_disk_writer = @import("kv_disk_writer.zig");
const prefix_policy = @import("prefix_policy.zig");
const loop_spec = @import("loop_spec.zig");
const mcp_http_server = @import("mcp/http_server.zig");
const script_ban = @import("text/script_ban.zig");
const kv_offload_types = @import("kv_offload/types.zig");
const expectError = @import("test_expect.zig").expectError;

const ModelRegistry = model_registry_mod.ModelRegistry;

/// Global flag set by signal handler for graceful shutdown.
pub var shutdown_requested: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false);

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

/// Marks shutdown requested and wakes the accept loop and connection waits via the self-pipe.
/// Safe to call from any thread or from a POSIX signal handler.
pub fn requestShutdown() void {
    shutdown_requested.store(true, .release);
    wakeShutdown();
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

/// Contended cross-connection completion ID counter isolated from read-mostly server globals.
pub var completion_id_counter: std.atomic.Value(i64) align(std.atomic.cache_line) = .init(0);

/// The cap in bytes on an HTTP request and a WebSocket message. The settings API changes it while serving; each reads it once.
pub var max_request_bytes: std.atomic.Value(usize) align(std.atomic.cache_line) = .init(@as(usize, model_settings.default_max_request_mb) << 20);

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
/// unless `--api-key` or `--admin-key` is set.
pub var g_api_key_strict: bool = false;

/// Optional admin-only key (`--admin-key` / `--admin-key-env`). When set without
/// `--api-key`, inference and read-only routes stay open on the LAN while admin,
/// state-mutating, and network-reaching routes (`/v1/settings`, `/v1/downloads`,
/// `/v1/models/loop/*`, `/v1/load-model`, `/v1/unload-model`, `/v1/models/rescan`,
/// `/v1/prefix-cache*`, `/v1/slots/cancel`, `/metrics/enable`, `/v1/update`,
/// `/v1/tools`) require this key from non-loopback peers (or all peers with
/// `--api-key-strict`), unlocking remote downloads and admin from another Mac.
/// When both `--api-key` and `--admin-key` are set, inference routes accept either
/// key while admin routes require `--admin-key`.
pub var g_admin_key: ?[]const u8 = null;

pub var adaptive_tp = false;

/// Tool-call ARGUMENT auto-correct. When true (default), parsed tool-call
/// arguments are coerced to the types the request's tool schema declares
/// (`tool_schema.coerceToolArgsToSchema` — e.g. Python's `False` → JSON `false`, an
/// `edits` array shipped as a string → a real array). `--no-tool-autocorrect`
/// turns it OFF: arguments pass through exactly as the model emitted them (still
/// valid JSON — the parse-repair + safety net always run; this gates ONLY the
/// schema-type coercion, the opinionated layer). Off means a weak model's
/// mistyped value reaches the client verbatim, which strict clients reject.
pub var g_tool_autocorrect: bool = true;

/// The bind `serve` listens on; `/v1/update` checks the page's Origin against it.
pub var listen_host: []const u8 = default_host;
pub var listen_port: u16 = default_port;

pub const default_host: []const u8 = "127.0.0.1";
pub const default_port: u16 = @import("default_port.zig").port;

/// Normalizes a raw host name (from `gethostname`) into this machine's lowercase
/// mDNS `.local` name (e.g. `"MSMAX"` or `"msmax.local"` or `"msmax.lan"` ->
/// `"msmax.local"`). Returns null for empty, invalid, numeric-only, or `localhost`
/// names so wildcard cross-origin checks never match bogus hostnames.
pub fn normalizeOwnLocalHost(raw: []const u8, buf: []u8) ?[]const u8 {
    var s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len > 0 and s[s.len - 1] == '.') s = s[0 .. s.len - 1];
    if (s.len == 0) return null;
    const base = if (std.ascii.endsWithIgnoreCase(s, ".local"))
        s[0 .. s.len - ".local".len]
    else if (std.mem.indexOfScalar(u8, s, '.')) |dot|
        s[0..dot]
    else
        s;
    if (base.len == 0 or base.len > 63) return null;
    if (!std.ascii.isAlphanumeric(base[0]) or !std.ascii.isAlphanumeric(base[base.len - 1])) return null;
    var all_digits = true;
    for (base) |c| {
        if (!std.ascii.isAlphanumeric(c) and c != '-') return null;
        if (!std.ascii.isDigit(c)) all_digits = false;
    }
    if (all_digits) return null;
    if (std.ascii.eqlIgnoreCase(base, "localhost")) return null;
    const suffix = ".local";
    if (buf.len < base.len + suffix.len) return null;
    for (base, 0..) |c, i| buf[i] = std.ascii.toLower(c);
    @memcpy(buf[base.len .. base.len + suffix.len], suffix);
    return buf[0 .. base.len + suffix.len];
}

var own_local_host_state = std.atomic.Value(u8).init(0);
var own_local_host_buf: [128]u8 = undefined;
var own_local_host_len: usize = 0;

/// This Mac's own mDNS `.local` hostname (e.g. `"msmax.local"`), resolved once via
/// `posix.gethostname` without blocking or shelling out. Null if unavailable.
pub fn ownLocalHost() ?[]const u8 {
    while (true) {
        switch (own_local_host_state.load(.acquire)) {
            2 => return if (own_local_host_len > 0) own_local_host_buf[0..own_local_host_len] else null,
            1 => std.atomic.spinLoopHint(),
            else => {
                if (own_local_host_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) != null) continue;
                var raw_buf: [std.posix.HOST_NAME_MAX]u8 = @splat(0);
                if (std.posix.gethostname(&raw_buf)) |raw| {
                    if (normalizeOwnLocalHost(raw, &own_local_host_buf)) |norm| {
                        own_local_host_len = norm.len;
                    } else {
                        own_local_host_len = 0;
                    }
                } else |_| {
                    own_local_host_len = 0;
                }
                own_local_host_state.store(2, .release);
                return if (own_local_host_len > 0) own_local_host_buf[0..own_local_host_len] else null;
            },
        }
    }
}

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
    /// Serving inside a host process (the engine dylib): its SIGINT and SIGTERM stay the host's.
    hosted: bool = false,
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

/// Launch-level looped-decoder options (`--loop`, `--no-loop`, `--loop-depth`, `--loopcd-omega`, `--loopcd-ref`).
/// Default-initialized means no launch loop flags were passed (strict default-off unless a model's settings opt in).
pub var loop_flag: loop_spec.LoopSpec = .{};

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

/// Optional loopback HTTP MCP server + centralized message board (`--mcp-port`).
/// Published by `cli_serve.prepareServeEnv` before `serve()` starts accepting connections,
/// and cleared by `ServeEnv.deinit` after `serve()` has drained all connection threads.
pub var global_mcp_server: ?*mcp_http_server.HttpMcpServer = null;

/// Effective active workspace root of the running MCP listener (CLI `--mcp-root`, saved
/// `server.board.workspace_root`, or auto-created `~/.sushi/workspace`; null when MCP is off).
/// Read-only after startup.
pub var mcp_root: ?[]const u8 = null;

/// Explicit `--mcp-root <dir>` CLI flag value (null when not passed on the command line).
pub var mcp_root_flag: ?[]const u8 = null;

/// True when `--mcp-root` was explicitly passed on the CLI, locking `server.board.workspace_root`.
pub var mcp_root_locked: bool = false;

/// Optional `--fast-model <id>` launch flag; outranks `server.board.fast_model` when set.
pub var fast_model_flag: ?[]const u8 = null;

const board_unset_u8: u8 = std.math.maxInt(u8);
const board_unset_u16: u16 = std.math.maxInt(u16);
var board_enabled_file = std.atomic.Value(u8).init(board_unset_u8);
var board_compact_pct_file = std.atomic.Value(u8).init(board_unset_u8);
var board_max_turns_file = std.atomic.Value(u16).init(board_unset_u16);
var board_access_file = std.atomic.Value(u8).init(board_unset_u8);
var board_fast_model_mu: std.Io.Mutex = .init;
var board_fast_model_buf: [@import("flag_value.zig").MAX_FAST_MODEL_BYTES]u8 = undefined;
var board_fast_model_len: usize = 0;

pub fn setBoardEnabled(on: ?bool) void {
    board_enabled_file.store(if (on) |v| @intFromBool(v) else board_unset_u8, .monotonic);
}

/// True when the MCP Board listener is running in this process (`global_mcp_server != null`),
/// or when no listener is bound yet, reflects persisted `server.board.enabled`.
pub fn boardEnabled() bool {
    if (global_mcp_server != null) return true;
    const v = board_enabled_file.load(.monotonic);
    return if (v == board_unset_u8) model_settings.default_board_enabled else v != 0;
}

pub fn setBoardDefaultCompactPct(pct: ?u8) void {
    board_compact_pct_file.store(pct orelse board_unset_u8, .monotonic);
}

pub fn boardDefaultCompactPct() u8 {
    const v = board_compact_pct_file.load(.monotonic);
    return if (v == board_unset_u8) model_settings.default_board_compact_pct else v;
}

pub fn setBoardDefaultMaxTurns(turns: ?u16) void {
    board_max_turns_file.store(turns orelse board_unset_u16, .monotonic);
}

pub fn boardDefaultMaxTurns() u16 {
    const v = board_max_turns_file.load(.monotonic);
    return if (v == board_unset_u16) model_settings.default_board_max_turns else v;
}

pub const default_thinking_watchdog_chars = @import("mcp/sse_client.zig").MAX_THINKING_CHARS_PER_TURN;
const worker_types = @import("mcp/worker_types.zig");

pub fn setBoardThinkingWatchdogChars(chars: ?usize) void {
    worker_types.thinking_watchdog_chars.store(chars orelse default_thinking_watchdog_chars, .monotonic);
}

pub fn boardThinkingWatchdogChars() usize {
    return worker_types.thinking_watchdog_chars.load(.monotonic);
}

pub fn setBoardDefaultAccess(access: ?model_settings.BoardAccess) void {
    board_access_file.store(if (access) |a| @backingInt(a) else board_unset_u8, .monotonic);
}

pub fn boardDefaultAccess() model_settings.BoardAccess {
    const v = board_access_file.load(.monotonic);
    return if (v == @backingInt(model_settings.BoardAccess.full_access)) .full_access else .read_only;
}

pub fn setBoardFastModelFile(io: std.Io, id: ?[]const u8) void {
    board_fast_model_mu.lockUncancelable(io);
    defer board_fast_model_mu.unlock(io);
    if (id) |s| {
        const n = @min(s.len, board_fast_model_buf.len);
        @memcpy(board_fast_model_buf[0..n], s[0..n]);
        board_fast_model_len = n;
    } else {
        board_fast_model_len = 0;
    }
}

pub fn boardFastModelFile(io: std.Io, out_buf: *[@import("flag_value.zig").MAX_FAST_MODEL_BYTES]u8) ?[]const u8 {
    board_fast_model_mu.lockUncancelable(io);
    defer board_fast_model_mu.unlock(io);
    if (board_fast_model_len == 0) return null;
    @memcpy(out_buf[0..board_fast_model_len], board_fast_model_buf[0..board_fast_model_len]);
    return out_buf[0..board_fast_model_len];
}

/// Effective configured fast model ID (`--fast-model` launch flag > `server.board.fast_model`), or null if unset.
pub fn configuredFastModel(io: std.Io, out_buf: *[@import("flag_value.zig").MAX_FAST_MODEL_BYTES]u8) ?[]const u8 {
    if (fast_model_flag) |f| if (f.len > 0) return f;
    return boardFastModelFile(io, out_buf);
}

pub fn applyBoardSettings(io: std.Io, board: model_settings.Board) void {
    setBoardEnabled(board.enabled);
    setBoardFastModelFile(io, board.fast_model);
    setBoardDefaultCompactPct(board.default_compact_pct);
    setBoardDefaultMaxTurns(board.default_max_turns);
    setBoardThinkingWatchdogChars(board.thinking_watchdog_chars);
    setBoardDefaultAccess(board.default_access);
}

/// `--edit on|off`: whether a new chat on the page starts with its write tools on. Each chat's
/// Edit chip then switches them for itself.
pub var g_web_edit: bool = false;

/// `--prefix-cache-disk` as given at launch; null = unflagged (`<model>.prefix_cache_disk_gb`, else
/// `server.prefix_cache_disk_gb`, else automatic per-model sizing capped at 20 GiB).
pub var prefix_cache_disk_flag: ?prefix_policy.DiskCacheAsk = null;

/// `--prefix-cache-mem` as given at launch; null = unflagged (`<model>.prefix_cache_mem_gb`, else
/// `server.prefix_cache_mem_gb`, else off).
pub var prefix_cache_mem_flag: ?prefix_policy.RamCacheAsk = null;

pub const PREFIX_CACHE_MEM_DEFAULT: u64 = 2 * 1024 * 1024 * 1024;

const no_server_cache_file = std.math.maxInt(u32);
var server_disk_cache_gb = std.atomic.Value(u32).init(no_server_cache_file);
var server_ram_cache_tenths = std.atomic.Value(u32).init(no_server_cache_file);

/// Saved `server.prefix_cache_disk_gb` (whole GiB; `0` = off, `null` = auto 20 GiB cap).
/// Initialized at startup from `model-settings.json` and updated live by `POST /v1/settings`.
pub fn setServerDiskCacheGb(gb: ?u32) void {
    server_disk_cache_gb.store(gb orelse no_server_cache_file, .monotonic);
}

pub fn serverDiskCacheGb() ?u32 {
    const v = server_disk_cache_gb.load(.monotonic);
    return if (v == no_server_cache_file) null else v;
}

/// Saved `server.prefix_cache_mem_gb` in tenths of GiB (`0` = off, `null` = default off).
/// Initialized at startup from `model-settings.json` and updated live by `POST /v1/settings`.
pub fn setServerRamCacheTenths(tenths: ?u32) void {
    server_ram_cache_tenths.store(tenths orelse no_server_cache_file, .monotonic);
}

pub fn serverRamCacheTenths() ?u32 {
    const v = server_ram_cache_tenths.load(.monotonic);
    return if (v == no_server_cache_file) null else v;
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

/// `--ban-script` as given; null = not passed, so `server.ban_script`, else `.off` decides.
pub var ban_script_flag: ?script_ban.Script = null;

const no_ban_script_file: u8 = std.math.maxInt(u8);
var ban_script_file = std.atomic.Value(u8).init(no_ban_script_file);

/// The saved `server.ban_script`, read at each model load; the settings API updates it while serving.
pub fn setBanScriptFile(s: ?script_ban.Script) void {
    ban_script_file.store(if (s) |v| @backingInt(v) else no_ban_script_file, .monotonic);
}

pub fn banScriptFile() ?script_ban.Script {
    const raw = ban_script_file.load(.monotonic);
    if (raw == no_ban_script_file) return null;
    return std.enums.fromInt(script_ban.Script, raw);
}

pub fn activeBanScript() setting_source.Setting(script_ban.Script) {
    return model_settings.banScript(ban_script_flag, banScriptFile());
}

/// `--kv-offload` as given; null = not passed, so `server.kv_offload`, else `off` decides.
pub var kv_offload_flag: ?kv_offload_types.Mode = null;
/// `--kv-offload-dir` as given (borrows argv); null = not passed.
pub var kv_offload_dir_flag: ?[]const u8 = null;

const no_kv_offload_file: u8 = std.math.maxInt(u8);
var kv_offload_file = std.atomic.Value(u8).init(no_kv_offload_file);
var kv_offload_dir_mu: std.Io.Mutex = .init;
var kv_offload_dir_buf: [std.fs.max_path_bytes]u8 = undefined;
var kv_offload_dir_len: usize = 0;

/// The saved `server.kv_offload`, read at each model load; the settings API updates it while serving.
pub fn setKvOffloadFile(m: ?kv_offload_types.Mode) void {
    kv_offload_file.store(if (m) |v| @backingInt(v) else no_kv_offload_file, .monotonic);
}

pub fn kvOffloadFile() ?kv_offload_types.Mode {
    const raw = kv_offload_file.load(.monotonic);
    if (raw == no_kv_offload_file) return null;
    return std.enums.fromInt(kv_offload_types.Mode, raw);
}

/// The saved `server.kv_offload_dir` (absolute path); null clears it. Paths past `max_path_bytes` are dropped.
pub fn setKvOffloadDirFile(io: std.Io, dir: ?[]const u8) void {
    kv_offload_dir_mu.lockUncancelable(io);
    defer kv_offload_dir_mu.unlock(io);
    kv_offload_dir_len = 0;
    if (dir) |d| if (d.len <= kv_offload_dir_buf.len) {
        @memcpy(kv_offload_dir_buf[0..d.len], d);
        kv_offload_dir_len = d.len;
    };
}

/// Copies the saved `server.kv_offload_dir` into `out_buf`; null when unset.
pub fn kvOffloadDirFile(io: std.Io, out_buf: *[std.fs.max_path_bytes]u8) ?[]const u8 {
    kv_offload_dir_mu.lockUncancelable(io);
    defer kv_offload_dir_mu.unlock(io);
    if (kv_offload_dir_len == 0) return null;
    @memcpy(out_buf[0..kv_offload_dir_len], kv_offload_dir_buf[0..kv_offload_dir_len]);
    return out_buf[0..kv_offload_dir_len];
}

pub fn activeKvOffloadMode() setting_source.Setting(kv_offload_types.Mode) {
    return model_settings.kvOffloadMode(kv_offload_flag, kvOffloadFile());
}

/// Internal benchmark knob, never a user flag: `SUSHI_KV_OFFLOAD_RAM_MB=<n>` pins the offload slab pool to `n` MiB
/// (still raised to the static admission minimum). 0 = unset: D97 sizes the pool (`kv_offload_types.autoSlabPoolBytes`).
pub fn kvOffloadRamOverrideBytes() u64 {
    const raw = std.c.getenv("SUSHI_KV_OFFLOAD_RAM_MB") orelse return 0;
    const mb = std.fmt.parseInt(u32, std.mem.span(raw), 10) catch return 0;
    return @as(u64, mb) << 20;
}

/// `kvOffloadRamOverrideBytes` in tenths of GiB, for callers that still ask in that unit (0 = unset).
pub fn activeKvOffloadRamTenths() setting_source.Setting(u32) {
    const bytes = kvOffloadRamOverrideBytes();
    const tenths: u32 = @intCast(@min(bytes * 10 / (1 << 30), std.math.maxInt(u32)));
    return .{ .value = tenths, .source = if (bytes != 0) .flag else .default };
}

/// Effective offload directory (`--kv-offload-dir` > `server.kv_offload_dir`); null = default placement.
pub fn activeKvOffloadDir(io: std.Io, out_buf: *[std.fs.max_path_bytes]u8) ?[]const u8 {
    if (kv_offload_dir_flag) |d| return d;
    return kvOffloadDirFile(io, out_buf);
}

/// The resolved offload `Config` for a load; `dir` borrows from `dir_buf` or argv.
pub fn activeKvOffloadConfig(io: std.Io, dir_buf: *[std.fs.max_path_bytes]u8) kv_offload_types.Config {
    return model_settings.kvOffloadConfig(activeKvOffloadMode().value, activeKvOffloadDir(io, dir_buf));
}

/// Extra headroom kept unplanned under the enforced wired limit (default `0 GiB` = auto: leave `GPU_FLOOR_SLACK_BYTES`
/// + `gpu_floor` unplanned under a declared limit unless `--wired-margin-gib` or `server.wired_margin_gib` overrides).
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
    return setting_source.resolve(u64, wired_margin_flag_bytes, if (file != no_wired_margin_file) @as(u64, file) << 30 else null, default_bytes).value;
}

/// What stays unplanned under a raised wired limit: flag, else the saved value, else the default. Every reader asks at
/// the moment it plans, so a save reaches the next request and the next load.
pub fn wiredMarginBytes() u64 {
    return wiredMarginBytesWithDefault(WIRED_LIMIT_MARGIN_BYTES);
}

/// Default wired margin for static-bill loads (`0 GiB` = auto, matching `wiredMarginBytes()`): static loads measure
/// their weights, slabs, static pool, pipelines, and arena on the ledger and add `BILL_MARGIN_BYTES`, leaving
/// `GPU_FLOOR_SLACK_BYTES` + `gpu_floor` under the declared limit unless `--wired-margin-gib` or `server.wired_margin_gib` overrides.
pub fn staticWiredMarginBytes() u64 {
    return wiredMarginBytesWithDefault(STATIC_WIRED_LIMIT_MARGIN_BYTES);
}

// Numeric slot diagnostics cross to error mapping only on this connection's thread.
pub threadlocal var slot_memory_context_refusal: ?model_registry_mod.MemoryContextRefusal = null;
pub threadlocal var slot_media_refusal: ?vision_queue.MediaRefusal = null;
pub threadlocal var slot_forward_refusal: ?@import("forward_refusal.zig").Text = null;

/// Pure cadence policy for the background gauge sampler: 2 s ticks while work or scrapes are active,
/// parking at 0 wakeups/s once idle and unscraped.
pub const GaugeSamplerPolicy = struct {
    pub const interval_ms: i64 = 2_000;
    pub const work_cooldown_ms: i64 = 10_000;
    pub const scrape_window_ms: i64 = 15_000;
    pub const clock_reset_gap_ms: i64 = 10_000;

    /// Next sleep duration in ms, or null to park indefinitely until work, scrape, or stop wakes the thread.
    pub fn nextWaitMs(work_active: bool, now_ms: i64, last_work_ms: ?i64, last_scrape_ms: ?i64) ?i64 {
        if (work_active) return interval_ms;
        if (last_work_ms) |t| if (now_ms - t < work_cooldown_ms) return interval_ms;
        if (last_scrape_ms) |t| if (now_ms - t < scrape_window_ms) return interval_ms;
        return null;
    }

    /// True when the gap since the previous sample is wide enough that an IOReport delta would average
    /// stale GPU residency across an idle park.
    pub fn shouldResetClockBaseline(now_ms: i64, last_sample_ms: ?i64) bool {
        const prev = last_sample_ms orelse return false;
        return now_ms - prev > clock_reset_gap_ms;
    }
};

/// Lifecycle gate and wake channel for the background gauge sampler thread: starts at most once per `serve()` run
/// (`--metrics` at boot or `POST /metrics/enable`), parks on a condition variable when idle, refreshes synchronously
/// on a stale scrape, joins and closes on `stop()`, and re-arms on `reset()` for a subsequent `serve()`.
pub const GaugeSampler = struct {
    pub const idle: u8 = 0;
    pub const spawning: u8 = 1;
    pub const running: u8 = 2;
    pub const stopping: u8 = 3;
    pub const closed: u8 = 4;

    const never_ms: i64 = std.math.minInt(i64);

    state: std.atomic.Value(u8) = .init(idle),
    thread: std.Thread = undefined,
    stop_flag: std.atomic.Value(bool) = .init(false),
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done_cond: std.Io.Condition = .init,
    io: ?std.Io = null,
    parked: std.atomic.Value(bool) = .init(false),
    activity_seq: std.atomic.Value(u64) = .init(0),
    scrape_seq: std.atomic.Value(u64) = .init(0),
    wake_seq: u64 = 0,
    sample_seq: u64 = 0,
    last_scrape_ms: std.atomic.Value(i64) = .init(never_ms),
    last_sample_ms: std.atomic.Value(i64) = .init(never_ms),

    /// Re-arms the gate for a fresh `serve()` run once any prior run has finished `stop()`.
    pub fn reset(self: *GaugeSampler) void {
        const cur = self.state.load(.acquire);
        std.debug.assert(cur == idle or cur == closed);
        self.stop_flag.store(false, .monotonic);
        self.parked.store(false, .monotonic);
        self.activity_seq.store(0, .monotonic);
        self.scrape_seq.store(0, .monotonic);
        self.wake_seq = 0;
        self.sample_seq = 0;
        self.last_scrape_ms.store(never_ms, .monotonic);
        self.last_sample_ms.store(never_ms, .monotonic);
        self.io = null;
        self.state.store(idle, .release);
    }

    /// Spawns `comptime run(ctx, self)` once while in `idle`. A no-op once already
    /// spawning, running, stopping, or closed.
    pub fn start(self: *GaugeSampler, io: std.Io, comptime run: anytype, ctx: anytype) !void {
        if (self.state.cmpxchgStrong(idle, spawning, .acq_rel, .monotonic) != null) return;
        if (self.stop_flag.load(.acquire)) {
            self.state.store(closed, .release);
            return;
        }
        self.io = io;
        self.thread = std.Thread.spawn(.{}, run, .{ ctx, self }) catch |err| {
            self.io = null;
            self.state.store(if (self.stop_flag.load(.acquire)) closed else idle, .release);
            return err;
        };
        self.state.store(running, .release);
    }

    /// Signals any running thread to exit, wakes it immediately, joins it once, and closes the gate so
    /// late `POST /metrics/enable` calls during shutdown cannot spawn a thread against a freed scheduler.
    pub fn stop(self: *GaugeSampler) void {
        self.stop_flag.store(true, .release);
        while (true) switch (self.state.load(.acquire)) {
            idle => if (self.state.cmpxchgStrong(idle, closed, .acq_rel, .monotonic) == null) return,
            spawning, stopping => std.atomic.spinLoopHint(),
            running => if (self.state.cmpxchgStrong(running, stopping, .acq_rel, .monotonic) == null) {
                if (self.io) |io| {
                    self.mu.lockUncancelable(io);
                    self.cond.broadcast(io);
                    self.done_cond.broadcast(io);
                    self.mu.unlock(io);
                }
                self.thread.join();
                self.state.store(closed, .release);
                return;
            },
            else => return,
        };
    }

    pub fn activitySeq(self: *const GaugeSampler) u64 {
        return self.activity_seq.load(.seq_cst);
    }

    pub fn scrapeSeq(self: *const GaugeSampler) u64 {
        return self.scrape_seq.load(.seq_cst);
    }

    /// Inference-thread wake edge: lock-free when the sampler is already awake or metrics are off.
    pub fn noteActivity(self: *GaugeSampler) void {
        _ = self.activity_seq.fetchAdd(1, .seq_cst);
        if (self.parked.load(.seq_cst)) self.signalWake();
    }

    fn signalWake(self: *GaugeSampler) void {
        if (self.state.load(.acquire) != running) return;
        const io = self.io orelse return;
        self.mu.lockUncancelable(io);
        self.wake_seq +%= 1;
        self.cond.signal(io);
        self.mu.unlock(io);
    }

    pub fn noteScrape(self: *GaugeSampler, io: std.Io) void {
        self.last_scrape_ms.store(io_util.nowMsMonotonic(io), .seq_cst);
        _ = self.scrape_seq.fetchAdd(1, .seq_cst);
        if (self.parked.load(.seq_cst)) self.signalWake();
    }

    pub fn lastScrapeMs(self: *const GaugeSampler) ?i64 {
        const t = self.last_scrape_ms.load(.acquire);
        return if (t == never_ms) null else t;
    }

    /// Records a `/metrics*` scrape and, when the sampler is parked or its latest sample is stale,
    /// wakes it and waits briefly for one fresh sample so the caller never observes stale idle gauges.
    pub fn noteScrapeAndRefresh(self: *GaugeSampler, io: std.Io, stale_ms: i64) void {
        const now_ms = io_util.nowMsMonotonic(io);
        self.last_scrape_ms.store(now_ms, .seq_cst);
        _ = self.scrape_seq.fetchAdd(1, .seq_cst);
        if (self.state.load(.acquire) != running) return;
        const last = self.last_sample_ms.load(.acquire);
        if (!self.parked.load(.seq_cst) and last != never_ms and now_ms - last < stale_ms) return;
        const sampler_io = self.io orelse return;
        self.mu.lockUncancelable(sampler_io);
        defer self.mu.unlock(sampler_io);
        if (self.stop_flag.load(.acquire)) return;
        const before = self.sample_seq;
        self.wake_seq +%= 1;
        self.cond.signal(sampler_io);
        const deadline = io_util.nowMsMonotonic(sampler_io) + 100;
        while (self.sample_seq == before and !self.stop_flag.load(.acquire)) {
            const left = deadline - io_util.nowMsMonotonic(sampler_io);
            if (left <= 0) break;
            self.done_cond.waitTimeout(sampler_io, &self.mu, .{ .duration = .{ .raw = .fromMilliseconds(left), .clock = .awake } }) catch {};
        }
    }

    /// Called by the sampler thread right after `sampleGauges` finishes.
    pub fn noteSampled(self: *GaugeSampler, now_ms: i64) void {
        self.last_sample_ms.store(now_ms, .release);
        const io = self.io orelse return;
        self.mu.lockUncancelable(io);
        self.sample_seq +%= 1;
        self.done_cond.broadcast(io);
        self.mu.unlock(io);
    }

    /// Waits for `timeout_ms` (or indefinitely when null) until stopped, woken by work/scrape, or elapsed.
    /// Returns false once stopped.
    pub fn waitNext(self: *GaugeSampler, timeout_ms: ?i64, seen_activity: *u64, seen_wake: *u64, seen_scrape: *u64) bool {
        const io = self.io orelse return false;
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.stop_flag.load(.acquire)) return false;
        if (self.wake_seq != seen_wake.*) {
            seen_wake.* = self.wake_seq;
            seen_activity.* = self.activity_seq.load(.seq_cst);
            seen_scrape.* = self.scrape_seq.load(.seq_cst);
            return true;
        }
        const act_before = self.activity_seq.load(.seq_cst);
        if (act_before != seen_activity.*) {
            seen_activity.* = act_before;
            seen_scrape.* = self.scrape_seq.load(.seq_cst);
            return true;
        }
        if (timeout_ms) |ms| {
            if (ms > 0) {
                self.cond.waitTimeout(io, &self.mu, .{ .duration = .{ .raw = .fromMilliseconds(ms), .clock = .awake } }) catch {};
            }
        } else {
            self.parked.store(true, .seq_cst);
            if (!self.stop_flag.load(.acquire) and self.wake_seq == seen_wake.* and self.activity_seq.load(.seq_cst) == seen_activity.* and self.scrape_seq.load(.seq_cst) == seen_scrape.*) {
                self.cond.waitUncancelable(io, &self.mu);
            }
            self.parked.store(false, .release);
        }
        seen_wake.* = self.wake_seq;
        seen_activity.* = self.activity_seq.load(.seq_cst);
        seen_scrape.* = self.scrape_seq.load(.seq_cst);
        return !self.stop_flag.load(.acquire);
    }
};

/// Process-wide gauge sampler gate: started by `server.zig`, poked by `scheduler.zig` on work wake.
pub var gauge_sampler: GaugeSampler = .{};

test "gauge sampler policy: samples at 2 s while active, cooled down, or scraped, and parks once idle" {
    const t = std.testing;
    const P = GaugeSamplerPolicy;
    try t.expectEqual(@as(?i64, P.interval_ms), P.nextWaitMs(true, 100_000, null, null));
    try t.expectEqual(@as(?i64, P.interval_ms), P.nextWaitMs(false, 100_000, 95_000, null));
    try t.expectEqual(@as(?i64, null), P.nextWaitMs(false, 100_000, 90_000, null));
    try t.expectEqual(@as(?i64, P.interval_ms), P.nextWaitMs(false, 100_000, 80_000, 90_000));
    try t.expectEqual(@as(?i64, null), P.nextWaitMs(false, 100_000, 80_000, 85_000));
    try t.expectEqual(@as(?i64, null), P.nextWaitMs(false, 100_000, null, null));

    try t.expect(!P.shouldResetClockBaseline(100_000, null));
    try t.expect(!P.shouldResetClockBaseline(100_000, 90_000));
    try t.expect(P.shouldResetClockBaseline(100_001, 90_000));
}

test "gauge sampler: stop closes the gate, reset re-arms, and parked sampler wakes on activity, scrape, and stop" {
    const t = std.testing;
    const Probe = struct {
        starts: std.atomic.Value(u32) = .init(0),
        samples: std.atomic.Value(u32) = .init(0),
        stayed_running: std.atomic.Value(u32) = .init(0),
        exits: std.atomic.Value(u32) = .init(0),

        fn loop(self: *@This(), gate: *GaugeSampler) void {
            if (!gate.stop_flag.load(.acquire)) _ = self.stayed_running.fetchAdd(1, .acq_rel);
            _ = self.starts.fetchAdd(1, .acq_rel);
            var seen_act = gate.activitySeq();
            var seen_scrape = gate.scrapeSeq();
            var seen_wake: u64 = 0;
            _ = self.samples.fetchAdd(1, .acq_rel);
            gate.noteSampled(io_util.nowMsMonotonic(t.io));
            while (gate.waitNext(null, &seen_act, &seen_wake, &seen_scrape)) {
                _ = self.samples.fetchAdd(1, .acq_rel);
                gate.noteSampled(io_util.nowMsMonotonic(t.io));
            }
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
    try gate.start(t.io, Probe.loop, &probe);
    try t.expectEqual(@as(u32, 0), probe.starts.load(.acquire));

    // Racing stop_flag before spawn transitions idle -> spawning -> closed without spawning.
    gate.reset();
    gate.stop_flag.store(true, .release);
    try gate.start(t.io, Probe.loop, &probe);
    try t.expectEqual(GaugeSampler.closed, gate.state.load(.acquire));
    try t.expectEqual(@as(u32, 0), probe.starts.load(.acquire));

    // Run 2: reset re-arms both state and stop_flag; parked thread wakes on activity, scrape refresh, and stop.
    gate.reset();
    try t.expectEqual(GaugeSampler.idle, gate.state.load(.acquire));
    try t.expect(!gate.stop_flag.load(.acquire));
    try gate.start(t.io, Probe.loop, &probe);
    defer gate.stop();
    try t.expectEqual(GaugeSampler.running, gate.state.load(.acquire));
    // Second start while running is idempotent.
    try gate.start(t.io, Probe.loop, &probe);
    var wait1: @import("test_wait.zig").Bounded = .{ .what = "gauge sampler probe run 2" };
    while (!gate.parked.load(.acquire)) try wait1.tick();
    try t.expectEqual(@as(u32, 1), probe.samples.load(.acquire));

    // Activity wakes the parked sampler.
    gate.noteActivity();
    var wait_act: @import("test_wait.zig").Bounded = .{ .what = "gauge sampler activity wake" };
    while (probe.samples.load(.acquire) < 2 or !gate.parked.load(.acquire)) try wait_act.tick();

    // Stale scrape wakes the parked sampler and waits for the fresh sample before returning.
    gate.noteScrapeAndRefresh(t.io, 0);
    try t.expectEqual(@as(u32, 3), probe.samples.load(.acquire));

    // noteScrape also wakes a parked sampler.
    var wait_park: @import("test_wait.zig").Bounded = .{ .what = "gauge sampler re-park" };
    while (!gate.parked.load(.acquire)) try wait_park.tick();
    gate.noteScrape(t.io);
    var wait_scrape: @import("test_wait.zig").Bounded = .{ .what = "gauge sampler noteScrape wake" };
    while (probe.samples.load(.acquire) < 4 or !gate.parked.load(.acquire)) try wait_scrape.tick();

    // A scrape recorded between `lastScrapeMs` and `waitNext(null)` returns without parking forever.
    var race_gate: GaugeSampler = .{};
    race_gate.io = t.io;
    var r_act = race_gate.activitySeq();
    var r_wake: u64 = 0;
    var r_scrape = race_gate.scrapeSeq();
    race_gate.noteScrape(t.io);
    try t.expect(race_gate.waitNext(null, &r_act, &r_wake, &r_scrape));
    try t.expect(!race_gate.parked.load(.acquire));

    gate.stop();
    try t.expectEqual(GaugeSampler.closed, gate.state.load(.acquire));
    try t.expectEqual(@as(u32, 1), probe.starts.load(.acquire));
    try t.expectEqual(@as(u32, 1), probe.stayed_running.load(.acquire));
    try t.expectEqual(@as(u32, 1), probe.exits.load(.acquire));

    // Run 3: a second running -> concurrent stop -> reset -> start cycle also sees stop_flag == false
    // and joins the thread exactly once across racing stop() callers.
    gate.reset();
    try gate.start(t.io, Probe.loop, &probe);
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

test "normalizeOwnLocalHost normalizes mDNS .local hostnames and rejects invalid/numeric/localhost" {
    const t = std.testing;
    var buf: [128]u8 = undefined;
    try t.expectEqualStrings("msmax.local", normalizeOwnLocalHost("msmax", &buf).?);
    try t.expectEqualStrings("msmax.local", normalizeOwnLocalHost("msmax.local", &buf).?);
    try t.expectEqualStrings("msmax.local", normalizeOwnLocalHost("MSMAX.LOCAL", &buf).?);
    try t.expectEqualStrings("msmax.local", normalizeOwnLocalHost("msmax.local.", &buf).?);
    try t.expectEqualStrings("m5-ultra.local", normalizeOwnLocalHost("M5-Ultra.lan", &buf).?);
    try t.expectEqualStrings("studio-1.local", normalizeOwnLocalHost("  Studio-1.home.arpa. \n", &buf).?);

    for ([_][]const u8{
        "",
        "   ",
        ".",
        ".local",
        "localhost",
        "LOCALHOST.local",
        "127.0.0.1",
        "192.168.1.42",
        "12345",
        "-leading",
        "trailing-",
        "bad host",
        "bad_under",
    }) |bad| {
        try t.expect(normalizeOwnLocalHost(bad, &buf) == null);
    }

    var tiny: [8]u8 = undefined;
    try t.expect(normalizeOwnLocalHost("msmax", &tiny) == null);
}

test "server_state isolates completion_id_counter from read-mostly server globals" {
    const t = std.testing;
    const cl = std.atomic.cache_line;

    const cid_addr = @intFromPtr(&completion_id_counter);
    const shut_addr = @intFromPtr(&shutdown_requested);
    const max_req_addr = @intFromPtr(&max_request_bytes);

    try t.expectEqual(@as(usize, 0), cid_addr % cl);
    try t.expectEqual(@as(usize, 0), shut_addr % cl);
    try t.expectEqual(@as(usize, 0), max_req_addr % cl);
    try t.expect(cid_addr / cl != shut_addr / cl);
    try t.expect(cid_addr / cl != max_req_addr / cl);
}

test "mcp workspace root: resolution priority, ~/.sushi/workspace auto-create, fallback, and confinement" {
    const t = std.testing;
    const io = t.io;
    const a = t.allocator;
    const settings_schema = @import("settings_schema.zig");

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    try tmp.dir.createDirPath(io, "home");
    try tmp.dir.createDirPath(io, "home/saved_proj");
    try tmp.dir.createDirPath(io, "cli_dir");
    try tmp.dir.writeFile(io, .{ .sub_path = "not_a_dir.txt", .data = "hi" });

    var home_buf: [std.fs.max_path_bytes]u8 = undefined;
    const home = try std.fmt.bufPrint(&home_buf, "{s}/home", .{base});
    var saved_buf: [std.fs.max_path_bytes]u8 = undefined;
    const saved_dir = try std.fmt.bufPrint(&saved_buf, "{s}/home/saved_proj", .{base});
    var cli_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cli_dir = try std.fmt.bufPrint(&cli_buf, "{s}/cli_dir", .{base});
    var file_buf: [std.fs.max_path_bytes]u8 = undefined;
    const regular_file = try std.fmt.bufPrint(&file_buf, "{s}/not_a_dir.txt", .{base});
    var expected_default_buf: [std.fs.max_path_bytes]u8 = undefined;
    const expected_default = try std.fmt.bufPrint(&expected_default_buf, "{s}/.sushi/workspace", .{home});

    // 1. Default auto-creates <home>/.sushi/workspace when neither CLI nor file sets one.
    {
        const res = try model_settings.resolveMcpWorkspaceRoot(a, io, null, null, home);
        defer if (res.path) |p| a.free(p);
        try t.expectEqual(model_settings.McpWorkspaceSource.default, res.source);
        try t.expectEqualStrings(expected_default, res.path.?);
        var created = try std.Io.Dir.openDirAbsolute(io, expected_default, .{});
        created.close(io);
    }

    // 2. Saved server.board.workspace_root (absolute or ~/...) overrides auto-default.
    {
        const res = try model_settings.resolveMcpWorkspaceRoot(a, io, null, "~/saved_proj", home);
        defer if (res.path) |p| a.free(p);
        try t.expectEqual(model_settings.McpWorkspaceSource.file, res.source);
        try t.expectEqualStrings(saved_dir, res.path.?);
    }

    // 3. Explicit CLI --mcp-root overrides both saved setting and auto-default.
    {
        const res = try model_settings.resolveMcpWorkspaceRoot(a, io, cli_dir, saved_dir, home);
        defer if (res.path) |p| a.free(p);
        try t.expectEqual(model_settings.McpWorkspaceSource.flag, res.source);
        try t.expectEqualStrings(cli_dir, res.path.?);
    }

    // 4. Missing or non-directory saved path falls back cleanly to default ~/.sushi/workspace.
    {
        var missing_buf: [std.fs.max_path_bytes]u8 = undefined;
        const missing = try std.fmt.bufPrint(&missing_buf, "{s}/does_not_exist", .{base});
        const res = try model_settings.resolveMcpWorkspaceRoot(a, io, null, missing, home);
        defer if (res.path) |p| a.free(p);
        try t.expectEqual(model_settings.McpWorkspaceSource.default, res.source);
        try t.expectEqualStrings(expected_default, res.path.?);
    }
    {
        const res = try model_settings.resolveMcpWorkspaceRoot(a, io, null, regular_file, home);
        defer if (res.path) |p| a.free(p);
        try t.expectEqual(model_settings.McpWorkspaceSource.default, res.source);
        try t.expectEqualStrings(expected_default, res.path.?);
    }

    // 5. Explicit CLI --mcp-root that is empty, missing, or a regular file errors instead of silently falling back.
    try expectError(error.Empty, model_settings.resolveMcpWorkspaceRoot(a, io, "", saved_dir, home));
    try expectError(error.NotDir, model_settings.resolveMcpWorkspaceRoot(a, io, regular_file, null, home));

    // 6. Security invariant: unset HOME never exposes `/` or `$HOME`, and symlinked workspace -> `.`, `..`, or `../..`
    //    is refused (blocks `~/.sushi`, `$HOME`, and ancestors), while an external symlink target is allowed.
    {
        const res = try model_settings.resolveMcpWorkspaceRoot(a, io, null, null, null);
        defer if (res.path) |p| a.free(p);
        try t.expectEqual(model_settings.McpWorkspaceSource.none, res.source);
        try t.expect(res.path == null);
    }
    for ([_][2][]const u8{
        .{ "evil_dot_home", "." },
        .{ "evil_home", ".." },
        .{ "evil_parent_home", "../.." },
    }) |case| {
        var sub_buf: [128]u8 = undefined;
        try tmp.dir.createDirPath(io, try std.fmt.bufPrint(&sub_buf, "nest/{s}/.sushi", .{case[0]}));
        var link_buf: [128]u8 = undefined;
        try tmp.dir.symLink(io, case[1], try std.fmt.bufPrint(&link_buf, "nest/{s}/.sushi/workspace", .{case[0]}), .{ .is_directory = true });
        var evil_buf: [std.fs.max_path_bytes]u8 = undefined;
        const evil_home = try std.fmt.bufPrint(&evil_buf, "{s}/nest/{s}", .{ base, case[0] });
        const res = try model_settings.resolveMcpWorkspaceRoot(a, io, null, null, evil_home);
        defer if (res.path) |p| a.free(p);
        try t.expectEqual(model_settings.McpWorkspaceSource.none, res.source);
        try t.expect(res.path == null);
    }
    {
        try tmp.dir.createDirPath(io, "ext_vol/my_ws");
        try tmp.dir.createDirPath(io, "ext_home/.sushi");
        var ext_target_buf: [std.fs.max_path_bytes]u8 = undefined;
        const ext_target = try std.fmt.bufPrint(&ext_target_buf, "{s}/ext_vol/my_ws", .{base});
        try tmp.dir.symLink(io, ext_target, "ext_home/.sushi/workspace", .{ .is_directory = true });
        var ext_home_buf: [std.fs.max_path_bytes]u8 = undefined;
        const ext_home = try std.fmt.bufPrint(&ext_home_buf, "{s}/ext_home", .{base});
        const res = try model_settings.resolveMcpWorkspaceRoot(a, io, null, null, ext_home);
        defer if (res.path) |p| a.free(p);
        try t.expectEqual(model_settings.McpWorkspaceSource.default, res.source);
        try t.expectEqualStrings(ext_target, res.path.?);
    }

    // 7. Syntax, UTF-8, & ~/ expansion rules.
    var exp_buf: [std.fs.max_path_bytes]u8 = undefined;
    try t.expectEqualStrings("/Users/u/proj", try settings_schema.expandWorkspaceRoot(&exp_buf, "~/proj/", "/Users/u"));
    try t.expectEqualStrings("/Users/u", try settings_schema.expandWorkspaceRoot(&exp_buf, "~", "/Users/u/"));
    try t.expectEqualStrings("/var/work/a..b", try settings_schema.expandWorkspaceRoot(&exp_buf, "/var/work/a..b/", "/Users/u"));
    try expectError(error.Empty, settings_schema.expandWorkspaceRoot(&exp_buf, "", "/Users/u"));
    try expectError(error.NotAbsolute, settings_schema.expandWorkspaceRoot(&exp_buf, "relative/dir", "/Users/u"));
    try expectError(error.NotAbsolute, settings_schema.expandWorkspaceRoot(&exp_buf, "~other/dir", "/Users/u"));
    try expectError(error.PathTraversal, settings_schema.expandWorkspaceRoot(&exp_buf, "/Users/u/../etc", "/Users/u"));
    try expectError(error.PathTraversal, settings_schema.expandWorkspaceRoot(&exp_buf, "~/../etc", "/Users/u"));
    try expectError(error.InvalidCharacters, settings_schema.expandWorkspaceRoot(&exp_buf, "/tmp/bad\x00dir", "/Users/u"));
    try expectError(error.InvalidCharacters, settings_schema.expandWorkspaceRoot(&exp_buf, "/tmp/bad\ndir", "/Users/u"));
    try expectError(error.InvalidCharacters, settings_schema.expandWorkspaceRoot(&exp_buf, "/tmp/bad\xffdir", "/Users/u"));
    try expectError(error.InvalidCharacters, settings_schema.expandWorkspaceRoot(&exp_buf, "~/\xc0\xaf", "/Users/u"));
    try expectError(error.InvalidCharacters, settings_schema.expandWorkspaceRoot(&exp_buf, "~/proj", "/Users/\xff"));
    try t.expectEqualStrings("", settings_schema.defaultWorkspaceRootForHome(&exp_buf, "/Users/\xff"));
    try expectError(error.HomeNotSet, settings_schema.expandWorkspaceRoot(&exp_buf, "~/proj", null));
}

test "board settings: validate and apply the live thinking watchdog" {
    const t = std.testing;
    const watchdog = model_settings.findKey(&model_settings.board_keys, "thinking_watchdog_chars") orelse return error.MissingWatchdog;
    for ([_]i64{ 0, 64_000, 131072, 524288 }) |v| try model_settings.validate(watchdog, .{ .integer = v });
    for ([_]i64{ -1, 524289 }) |v| try expectError(error.InvalidSetting, model_settings.validate(watchdog, .{ .integer = v }));

    defer applyBoardSettings(t.io, .{});
    var settings = try model_settings.parse(t.allocator,
        \\{"server":{"board":{"thinking_watchdog_chars":131072}}}
    );
    defer settings.deinit();
    applyBoardSettings(t.io, model_settings.server(&settings).board);
    try t.expectEqual(@as(usize, 131072), boardThinkingWatchdogChars());
    applyBoardSettings(t.io, .{ .thinking_watchdog_chars = 0 });
    try t.expectEqual(@as(usize, 0), boardThinkingWatchdogChars());
    applyBoardSettings(t.io, .{});
    try t.expectEqual(@as(usize, 64_000), boardThinkingWatchdogChars());
}

test "requestShutdown sets shutdown_requested and leaves the wake pipe readable across drain checks" {
    const t = std.testing;
    const prev = shutdown_requested.swap(false, .acq_rel);
    defer {
        shutdown_requested.store(prev, .release);
        drainShutdownWakeIfNotRequested();
    }

    const rfd = ensureShutdownWake();
    try t.expect(rfd >= 0);
    drainShutdownWakeIfNotRequested();

    // wakeShutdown() alone is drained when shutdown_requested is false (the bug that kept TP followers alive).
    wakeShutdown();
    drainShutdownWakeIfNotRequested();
    var pfd = [_]std.posix.pollfd{.{ .fd = rfd, .events = std.posix.POLL.IN, .revents = 0 }};
    try t.expectEqual(@as(usize, 0), try std.posix.poll(&pfd, 0));
    try t.expect(!shutdown_requested.load(.acquire));

    // requestShutdown() sets shutdown_requested = true AND wakes the pipe so drainShutdownWakeIfNotRequested preserves it.
    requestShutdown();
    try t.expect(shutdown_requested.load(.acquire));
    drainShutdownWakeIfNotRequested();
    pfd[0].revents = 0;
    try t.expectEqual(@as(usize, 1), try std.posix.poll(&pfd, 0));
    try t.expect((pfd[0].revents & std.posix.POLL.IN) != 0);
}
