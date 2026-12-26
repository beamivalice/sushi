//! Minimal engine/runtime process state needed by `model.zig`, `model_load/*`, `billing/*`,
//! `kld.zig`, `cooler_warm.zig`, `prefix_cache_commit.zig`, and architecture modules.
//!
//! Kept strictly free of HTTP/MCP/scheduler/model_registry/vision_queue/trunk imports so
//! engine & arch modules never pull host/server state (`src/server_state.zig`) into their
//! compilation closure or `engine_digest`.
const std = @import("std");
const io_util = @import("io_util.zig");
const runtime_cells = @import("runtime_cells.zig");
const setting_source = @import("setting_source.zig");
const model_settings = @import("model_settings.zig");
const sched_policy = @import("sched_policy.zig");
const script_ban = @import("text_chat.zig").script_ban;
const kv_offload_types = @import("kv_offload/types.zig");

pub const default_host: []const u8 = "127.0.0.1";

pub const PREFIX_CACHE_MEM_DEFAULT: u64 = 2 * 1024 * 1024 * 1024;
pub const DEFAULT_DISK_WRITER_PERMIT_BYTES: u64 = 1024 * 1024 * 1024;
pub const SSM_CHECKPOINT_STRIDE_DEFAULT: u32 = 256;
pub const WIRED_LIMIT_MARGIN_BYTES: u64 = @as(u64, model_settings.default_wired_margin_gib) << 30;
pub const STATIC_WIRED_LIMIT_MARGIN_BYTES: u64 = @as(u64, model_settings.default_static_wired_margin_gib) << 30;
/// Runaway-thinking watchdog: single-turn thinking budget (UTF-8 bytes) for native MCP workers.
pub const default_thinking_watchdog_chars: usize = 64_000;
/// Default bounded reconnect window (ms) for static TP on transport loss (0 = immediate fail-fast exit).
pub const DEFAULT_TP_RECONNECT_MS: u32 = 5_000;

const no_server_cache_file = std.math.maxInt(u32);
const no_max_concurrent_file = std.math.maxInt(u32);
const no_ban_script_file: u8 = std.math.maxInt(u8);
const no_kv_offload_file: u8 = std.math.maxInt(u8);
const no_wired_margin_file = std.math.maxInt(u32);

/// Server-level configuration. Single source of truth for all process-wide
/// defaults that handlers and runtime policy might consult. Populated once by `serve()` from
/// its CLI args; read-only afterwards.
pub const ServerConfig = runtime_cells.ServerConfig;

/// Optional live-scheduler launch-option reader registered by `server.zig` so `billing/policy.zig`
/// observes active scheduler `mtp`/`kv_quant` without importing `server_state.zig` or `scheduler.zig`.
pub const LiveSchedulerLaunch = runtime_cells.LiveSchedulerLaunch;

pub const SharedState = runtime_cells.RuntimeState;

pub const state_cell = runtime_cells.runtime_state_cell;
comptime {
    std.debug.assert(runtime_cells.prefill_decode_share_default == sched_policy.PREFILL_DECODE_SHARE_DEFAULT);
}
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

pub fn setBanScriptFlag(s: ?script_ban.Script) void {
    shared().ban_script_flag_raw = if (s) |v| @backingInt(v) else null;
}

pub fn banScriptFlag() ?script_ban.Script {
    const raw = shared().ban_script_flag_raw orelse return null;
    return std.enums.fromInt(script_ban.Script, raw);
}

pub fn activeBanScript() setting_source.Setting(script_ban.Script) {
    return model_settings.banScript(banScriptFlag(), banScriptFile());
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

pub fn parseTpReconnectMs(flag: ?u32, env_raw: ?[]const u8) u32 {
    if (flag) |ms| return ms;
    if (env_raw) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (std.fmt.parseInt(u32, s, 10)) |ms| return ms else |_| {}
    }
    return DEFAULT_TP_RECONNECT_MS;
}

pub fn resolvedTpReconnectMs() u32 {
    const env_raw: ?[]const u8 = if (std.c.getenv("SUSHI_TP_RECONNECT_MS")) |raw| std.mem.span(raw) else null;
    return parseTpReconnectMs(shared().tp_reconnect_ms_flag, env_raw);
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
