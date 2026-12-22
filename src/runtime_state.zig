//! Minimal engine/runtime process state needed by `model.zig`, `model_load/*`, `billing/*`,
//! `kld.zig`, `cooler_warm.zig`, `prefix_cache_commit.zig`, and architecture modules.
//!
//! Kept strictly free of HTTP/MCP/scheduler/model_registry/vision_queue/trunk imports so
//! engine & arch modules never pull host/server state (`src/server_state.zig`) into their
//! compilation closure or `engine_digest`.
const std = @import("std");
const io_util = @import("io_util.zig");
const shared_cell = @import("shared_cell.zig");
const setting_source = @import("setting_source.zig");
const model_settings = @import("model_settings.zig");
const kv_quant_config = @import("kv_quant_config.zig");
const prefix_policy = @import("prefix_policy.zig");
const loop_spec = @import("loop_spec.zig");
const script_ban = @import("text_chat.zig").script_ban;
const kv_offload_types = @import("kv_offload/types.zig");
const sched_policy = @import("sched_policy.zig");

pub const default_host: []const u8 = "127.0.0.1";

pub const PREFIX_CACHE_MEM_DEFAULT: u64 = 2 * 1024 * 1024 * 1024;
pub const DEFAULT_DISK_WRITER_PERMIT_BYTES: u64 = 1024 * 1024 * 1024;
pub const SSM_CHECKPOINT_STRIDE_DEFAULT: u32 = 256;
pub const WIRED_LIMIT_MARGIN_BYTES: u64 = @as(u64, model_settings.default_wired_margin_gib) << 30;
pub const STATIC_WIRED_LIMIT_MARGIN_BYTES: u64 = @as(u64, model_settings.default_static_wired_margin_gib) << 30;
/// Runaway-thinking watchdog: single-turn thinking budget (UTF-8 bytes) for native MCP workers.
pub const default_thinking_watchdog_chars: usize = 64_000;

const no_server_cache_file = std.math.maxInt(u32);
const no_max_concurrent_file = std.math.maxInt(u32);
const no_ban_script_file: u8 = std.math.maxInt(u8);
const no_kv_offload_file: u8 = std.math.maxInt(u8);
const no_wired_margin_file = std.math.maxInt(u32);

/// Server-level configuration. Single source of truth for all process-wide
/// defaults that handlers and runtime policy might consult. Populated once by `serve()` from
/// its CLI args; read-only afterwards.
pub const ServerConfig = struct {
    /// Starts an embedded client only after this process owns its listening socket.
    on_ready: ?*const fn (u16) anyerror!std.Thread = null,
    /// Starts a client that submits to the scheduler directly, once the model is loaded and the context is
    /// pinned. The server binds no socket; the client ends the run with `requestShutdown`.
    embedded_client: ?*const fn () anyerror!std.Thread = null,
    /// Serving inside a host process (the engine dylib): its SIGINT and SIGTERM stay the host's.
    hosted: bool = false,
    /// A test build's cold loads skip the served warm sweep (`cooler_warm.warmServed`); a release build ignores it.
    test_skip_warm: bool = false,
    /// Maximum context size (0 = unlimited). `--ctx-size N`.
    max_context_size: u32 = 0,
    /// Request timeout in seconds (0 = no timeout). `--timeout N`.
    request_timeout_sec: u32 = 300,
    /// Defaults for sampling fields the request OMITS, set by `--temp` / `--top-p` / `--top-k` in serve mode.
    default_temperature: ?f32 = null,
    default_top_p: ?f32 = null,
    default_top_k: ?u32 = null,
    /// Default `max_tokens` for a request that omits the field (`--max-tokens N` in serve mode).
    default_max_tokens: u32 = 0,
    /// `--mtp`: force the native MTP head ON for MoE targets too.
    default_force_mtp: bool = false,
};

/// Optional live-scheduler launch-option reader registered by `server.zig` so `billing/policy.zig`
/// observes active scheduler `mtp`/`kv_quant` without importing `server_state.zig` or `scheduler.zig`.
pub const LiveSchedulerLaunch = struct {
    mtp: ?bool = null,
    kv_quant: ?kv_quant_config.KVQuantConfig = null,
    io: std.Io = undefined,
};

pub const SharedState = struct {
    shutdown_requested: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
    shutdown_wake_state: std.atomic.Value(u8) = .init(0),
    shutdown_wake_read: std.atomic.Value(std.posix.fd_t) = .init(-1),
    shutdown_wake_write: std.atomic.Value(std.posix.fd_t) = .init(-1),
    adaptive_tp: bool = false,
    server_config: ServerConfig = .{},
    configured_mtp: ?bool = null,
    configured_kv_quant: ?kv_quant_config.KVQuantConfig = null,
    live_scheduler_launch_fn: ?*const fn (*LiveSchedulerLaunch) callconv(.c) bool = null,
    pack_watch_fn: ?*const fn ([*]const u8, usize) callconv(.c) void = null,
    other_ready_arena_fn: ?*const fn (*const anyopaque) callconv(.c) bool = null,
    off_ledger_resident_bytes_fn: ?*const fn () callconv(.c) u64 = null,
    loop_flag: loop_spec.LoopSpec = .{},
    prefix_cache_disk_flag: ?prefix_policy.DiskCacheAsk = null,
    prefix_cache_mem_flag: ?prefix_policy.RamCacheAsk = null,
    server_disk_cache_gb: std.atomic.Value(u32) = .init(no_server_cache_file),
    server_ram_cache_tenths: std.atomic.Value(u32) = .init(no_server_cache_file),
    disk_writer_permit_bytes: u64 = DEFAULT_DISK_WRITER_PERMIT_BYTES,
    ssm_checkpoint_stride: u32 = SSM_CHECKPOINT_STRIDE_DEFAULT,
    ssm_checkpoint_max: u32 = 16,
    max_concurrent: u32 = 1,
    max_concurrent_flag: ?u32 = null,
    max_concurrent_file: std.atomic.Value(u32) = .init(no_max_concurrent_file),
    ban_script_flag: ?script_ban.Script = null,
    ban_script_file: std.atomic.Value(u8) = .init(no_ban_script_file),
    kv_offload_flag: ?kv_offload_types.Mode = null,
    kv_offload_dir_flag: ?[]const u8 = null,
    kv_offload_file: std.atomic.Value(u8) = .init(no_kv_offload_file),
    kv_offload_dir_mu: std.Io.Mutex = .init,
    kv_offload_dir_buf: [std.fs.max_path_bytes]u8 = undefined,
    kv_offload_dir_len: usize = 0,
    wired_margin_flag_bytes: ?u64 = null,
    wired_margin_file_gib: std.atomic.Value(u32) = .init(no_wired_margin_file),
    skip_mem_preflight: std.atomic.Value(bool) = .init(false),
    prefill_decode_share: f32 = sched_policy.PREFILL_DECODE_SHARE_DEFAULT,
    prefill_decode_share_explicit: bool = false,
    thinking_watchdog_chars: std.atomic.Value(usize) = .init(default_thinking_watchdog_chars),
    /// Bumped every time a model becomes `.ready`; readers compare against the value they last acted on.
    model_load_generation: std.atomic.Value(u64) = .init(0),
};

pub const state_cell = shared_cell.Shared(SharedState, "runtime_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

/// A self-pipe that a shutdown writes so the accept loop and connection waits wake at once instead of at their poll
/// timeout; the write end is safe to use from the signal handler.
pub fn ensureShutdownWake() std.posix.fd_t {
    const st = shared();
    while (true) {
        switch (st.shutdown_wake_state.load(.acquire)) {
            2 => return st.shutdown_wake_read.load(.acquire),
            3 => return -1,
            1 => std.atomic.spinLoopHint(),
            else => {
                if (st.shutdown_wake_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) != null) continue;
                var fds: [2]std.posix.fd_t = undefined;
                if (std.c.pipe(&fds) != 0) {
                    st.shutdown_wake_state.store(3, .release);
                    return -1;
                }
                const nonblock: usize = @as(u32, @bitCast(std.c.O{ .NONBLOCK = true }));
                for (fds) |fd| {
                    _ = std.posix.system.fcntl(fd, std.posix.F.SETFD, @as(usize, std.posix.FD_CLOEXEC));
                    const fl = std.posix.system.fcntl(fd, std.posix.F.GETFL, @as(usize, 0));
                    if (fl >= 0) _ = std.posix.system.fcntl(fd, std.posix.F.SETFL, @as(usize, @intCast(fl)) | nonblock);
                }
                st.shutdown_wake_read.store(fds[0], .release);
                st.shutdown_wake_write.store(fds[1], .release);
                st.shutdown_wake_state.store(2, .release);
                return fds[0];
            },
        }
    }
}

pub fn shutdownWakeReadFd() std.posix.fd_t {
    return shared().shutdown_wake_read.load(.acquire);
}

pub fn wakeShutdown() void {
    const wfd = shared().shutdown_wake_write.load(.acquire);
    if (wfd < 0) return;
    const b = [_]u8{1};
    _ = std.posix.system.write(wfd, &b, 1);
}

/// Marks shutdown requested and wakes the accept loop and connection waits via the self-pipe.
/// Safe to call from any thread or from a POSIX signal handler.
pub fn requestShutdown() void {
    shared().shutdown_requested.store(true, .release);
    wakeShutdown();
}

pub fn drainShutdownWakeIfNotRequested() void {
    const st = shared();
    const rfd = st.shutdown_wake_read.load(.acquire);
    if (rfd < 0) return;
    var buf: [64]u8 = undefined;
    while (!st.shutdown_requested.load(.acquire)) {
        const rc = std.posix.system.read(rfd, &buf, buf.len);
        if (rc <= 0) break;
    }
    if (st.shutdown_requested.load(.acquire)) wakeShutdown();
}

pub fn liveSchedulerLaunch() ?LiveSchedulerLaunch {
    const f = shared().live_scheduler_launch_fn orelse return null;
    var out: LiveSchedulerLaunch = undefined;
    if (!f(&out)) return null;
    out.io = io_util.local(out.io);
    return out;
}

pub fn watchPack(path: []const u8) void {
    const f = shared().pack_watch_fn orelse return;
    f(path.ptr, path.len);
}

pub fn otherReadyArenaHoldsShared(config: *const anyopaque) bool {
    const f = shared().other_ready_arena_fn orelse return false;
    return f(config);
}

pub fn offLedgerResidentBytes() u64 {
    const f = shared().off_ledger_resident_bytes_fn orelse return 0;
    return f();
}

pub fn setServerDiskCacheGb(gb: ?u32) void {
    shared().server_disk_cache_gb.store(gb orelse no_server_cache_file, .monotonic);
}

pub fn serverDiskCacheGb() ?u32 {
    const v = shared().server_disk_cache_gb.load(.monotonic);
    return if (v == no_server_cache_file) null else v;
}

pub fn setServerRamCacheTenths(tenths: ?u32) void {
    shared().server_ram_cache_tenths.store(tenths orelse no_server_cache_file, .monotonic);
}

pub fn serverRamCacheTenths() ?u32 {
    const v = shared().server_ram_cache_tenths.load(.monotonic);
    return if (v == no_server_cache_file) null else v;
}

pub fn setMaxConcurrentFile(n: ?u32) void {
    shared().max_concurrent_file.store(n orelse no_max_concurrent_file, .monotonic);
}

pub fn maxConcurrentFile() ?u32 {
    const n = shared().max_concurrent_file.load(.monotonic);
    return if (n == no_max_concurrent_file) null else n;
}

pub fn setBanScriptFile(s: ?script_ban.Script) void {
    shared().ban_script_file.store(if (s) |v| @backingInt(v) else no_ban_script_file, .monotonic);
}

pub fn banScriptFile() ?script_ban.Script {
    const raw = shared().ban_script_file.load(.monotonic);
    if (raw == no_ban_script_file) return null;
    return std.enums.fromInt(script_ban.Script, raw);
}

pub fn activeBanScript() setting_source.Setting(script_ban.Script) {
    return model_settings.banScript(shared().ban_script_flag, banScriptFile());
}

pub fn setKvOffloadFile(m: ?kv_offload_types.Mode) void {
    shared().kv_offload_file.store(if (m) |v| @backingInt(v) else no_kv_offload_file, .monotonic);
}

pub fn kvOffloadFile() ?kv_offload_types.Mode {
    const raw = shared().kv_offload_file.load(.monotonic);
    if (raw == no_kv_offload_file) return null;
    return std.enums.fromInt(kv_offload_types.Mode, raw);
}

pub fn setKvOffloadDirFile(io: std.Io, dir: ?[]const u8) void {
    const st = shared();
    st.kv_offload_dir_mu.lockUncancelable(io);
    defer st.kv_offload_dir_mu.unlock(io);
    st.kv_offload_dir_len = 0;
    if (dir) |d| if (d.len <= st.kv_offload_dir_buf.len) {
        @memcpy(st.kv_offload_dir_buf[0..d.len], d);
        st.kv_offload_dir_len = d.len;
    };
}

pub fn kvOffloadDirFile(io: std.Io, out_buf: *[std.fs.max_path_bytes]u8) ?[]const u8 {
    const st = shared();
    st.kv_offload_dir_mu.lockUncancelable(io);
    defer st.kv_offload_dir_mu.unlock(io);
    if (st.kv_offload_dir_len == 0) return null;
    @memcpy(out_buf[0..st.kv_offload_dir_len], st.kv_offload_dir_buf[0..st.kv_offload_dir_len]);
    return out_buf[0..st.kv_offload_dir_len];
}

pub fn activeKvOffloadMode() setting_source.Setting(kv_offload_types.Mode) {
    return model_settings.kvOffloadMode(shared().kv_offload_flag, kvOffloadFile());
}

pub fn kvOffloadRamOverrideBytes() u64 {
    const raw = std.c.getenv("SUSHI_KV_OFFLOAD_RAM_MB") orelse return 0;
    const mb = std.fmt.parseInt(u32, std.mem.span(raw), 10) catch return 0;
    return @as(u64, mb) << 20;
}

pub fn activeKvOffloadRamTenths() setting_source.Setting(u32) {
    const bytes = kvOffloadRamOverrideBytes();
    const tenths: u32 = @intCast(@min(bytes * 10 / (1 << 30), std.math.maxInt(u32)));
    return .{ .value = tenths, .source = if (bytes != 0) .flag else .default };
}

pub fn activeKvOffloadDir(io: std.Io, out_buf: *[std.fs.max_path_bytes]u8) ?[]const u8 {
    if (shared().kv_offload_dir_flag) |d| return d;
    return kvOffloadDirFile(io, out_buf);
}

pub fn activeKvOffloadConfig(io: std.Io, dir_buf: *[std.fs.max_path_bytes]u8) kv_offload_types.Config {
    return model_settings.kvOffloadConfig(activeKvOffloadMode().value, activeKvOffloadDir(io, dir_buf));
}

pub fn setWiredMarginFile(gib: ?u32) void {
    shared().wired_margin_file_gib.store(gib orelse no_wired_margin_file, .monotonic);
}

fn wiredMarginBytesWithDefault(default_bytes: u64) u64 {
    const st = shared();
    const file = st.wired_margin_file_gib.load(.monotonic);
    return setting_source.resolve(u64, st.wired_margin_flag_bytes, if (file != no_wired_margin_file) @as(u64, file) << 30 else null, default_bytes).value;
}

pub fn wiredMarginBytes() u64 {
    return wiredMarginBytesWithDefault(WIRED_LIMIT_MARGIN_BYTES);
}

pub fn staticWiredMarginBytes() u64 {
    return wiredMarginBytesWithDefault(STATIC_WIRED_LIMIT_MARGIN_BYTES);
}

pub fn setSkipMemPreflight(on: bool) void {
    shared().skip_mem_preflight.store(on, .release);
}

pub fn skipMemPreflight() bool {
    return shared().skip_mem_preflight.load(.acquire);
}
