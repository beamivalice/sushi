//! Cross-unit C-ABI client for `host_cli_ops.o` (`src/host_cli_ops_unit.zig`) under `-Dunits=true`.
//!
//! Deliberately imports ONLY lightweight shared leaves — NEVER `cli.zig`, `repl_tools.zig`,
//! `repl_input.zig`, `web_tools.zig`, `downloads.zig`, `bench.zig`, `bench_box.zig`,
//! `energy.zig`, `gpu_clock.zig`, `launch.zig`, `zcode_launch.zig`, `opencode_persist.zig`,
//! `repack.zig`, or `repack_stamp.zig` — so editing CLI/bench/launch/downloads/REPL code
//! never invalidates `host_http.o`'s Zig build cache.
//!
//! Under `-Dunits=true`, entry trampolines resolve through `sushi_link_cli_ops_entry`
//! (exported by `src/exe.zig` forwarding to `host_cli_ops.o`, and stubbed to return `null`
//! by `src/engine_dylib_root.zig` so `libsushi_engine.dylib` omits `host_cli_ops.o` while
//! sharing the exact same `host_http.o`).
//! Every signature in `Sigs` is comptime-checked against `cli_ops_exports.fns` via
//! `unit_call.verifySigs`.
const std = @import("std");
const split = @import("unit_split.zig");
const unit_call = @import("unit_call.zig");
const types = @import("cli_ops_types.zig");

pub const Conn = types.Conn;
pub const FolderId = types.FolderId;
pub const PullArgs = types.PullArgs;
pub const ListOptions = types.ListOptions;
pub const EnsureModelOptions = types.EnsureModelOptions;
pub const ReplOptions = types.ReplOptions;
pub const BenchInProcessOpaque = types.BenchInProcessOpaque;

pub const Sigs = struct {
    pub const cli_cmdPull = fn (std.mem.Allocator, std.Io, PullArgs) anyerror!void;
    pub const cli_cmdList = fn (std.mem.Allocator, std.Io, ListOptions) anyerror!void;
    pub const cli_ensureModelAvailableWithOptions = fn (std.mem.Allocator, std.Io, []const u8, EnsureModelOptions) anyerror![]u8;
    pub const cli_configurePackUpdates = fn (std.Io, bool, bool) void;
    pub const cli_runRepl = fn (std.mem.Allocator, std.Io, u16, ReplOptions) anyerror!void;
    pub const cli_runPrompt = fn (std.mem.Allocator, std.Io, u16, []const u8, bool, ?[]const u8) anyerror!void;

    pub const launch_agentNames = fn () []const u8;
    pub const launch_cmdLaunch = fn (std.mem.Allocator, std.Io, []const []const u8) anyerror!void;

    pub const repack_cmdRepack = fn (std.mem.Allocator, std.Io, []const []const u8) anyerror!void;

    pub const bench_start = fn (std.mem.Allocator, std.Io, []const []const u8) anyerror!?*BenchInProcessOpaque;
    pub const bench_prepare = fn (*BenchInProcessOpaque) anyerror!void;
    pub const bench_logPath = fn (*BenchInProcessOpaque) anyerror![]const u8;
    pub const bench_argv = fn (*BenchInProcessOpaque, []const u8) anyerror![]const []const u8;
    pub const bench_finish = fn (*BenchInProcessOpaque) void;
    pub const bench_checkErr = fn (*BenchInProcessOpaque) anyerror!void;
    pub const bench_setCurrent = fn (*BenchInProcessOpaque) void;
    pub const bench_embeddedClient = fn () anyerror!std.Thread;

    pub const webTools_handleWebTools = fn (std.mem.Allocator, *Conn, []const u8, []const u8) anyerror!void;

    pub const downloads_start = fn () void;
    pub const downloads_stop = fn () void;
    pub const downloads_hasActiveJobFor = fn (std.Io, *const FolderId) bool;
    pub const downloads_hasAnyActiveJob = fn () bool;
    pub const downloads_registryBusy = fn () bool;
    pub const downloads_forgetFinishedJobFor = fn (std.Io, *const FolderId) void;
    pub const downloads_loadGate = fn (std.Io, []u8, *const FolderId) ?[]const u8;
    pub const downloads_handleGet = fn (std.mem.Allocator, *Conn, []const u8) anyerror!void;
    pub const downloads_handleStart = fn (std.mem.Allocator, *Conn, []const u8) anyerror!void;
    pub const downloads_handleCancel = fn (std.mem.Allocator, *Conn, []const u8) anyerror!void;
    pub const downloads_handleSettings = fn (std.mem.Allocator, *Conn, []const u8) anyerror!void;
};

pub fn sigIndex(comptime name: []const u8) u32 {
    inline for (comptime std.meta.declarations(Sigs), 0..) |decl_name, idx| {
        if (comptime std.mem.eql(u8, decl_name, name)) return @intCast(idx);
    }
    @compileError("cli_ops_call.sigIndex: unknown sig " ++ name);
}

inline fn resolveEntry(comptime name: []const u8) ?unit_call.Entry {
    const abi = struct {
        extern fn sushi_link_cli_ops_entry(idx: u32) callconv(.c) ?unit_call.Entry;
    };
    return abi.sushi_link_cli_ops_entry(comptime sigIndex(name));
}

inline fn callRequired(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    const entry = resolveEntry(name) orelse @panic("host_cli_ops unit not linked: " ++ name);
    return unit_call.callEntry(@field(Sigs, name), entry, "sushi_cli_ops_" ++ name, args);
}

pub fn cliCmdPull(allocator: std.mem.Allocator, io: std.Io, args: PullArgs) anyerror!void {
    if (comptime split.call_cli_ops_extern) return callRequired("cli_cmdPull", .{ allocator, io, args });
    return @import("module_root").cli_ops_backend.cli.cmdPull(allocator, io, args);
}

pub fn cliCmdList(allocator: std.mem.Allocator, io: std.Io, opts: ListOptions) anyerror!void {
    if (comptime split.call_cli_ops_extern) return callRequired("cli_cmdList", .{ allocator, io, opts });
    return @import("module_root").cli_ops_backend.cli.cmdList(allocator, io, opts);
}

pub fn cliEnsureModelAvailableWithOptions(allocator: std.mem.Allocator, io: std.Io, name: []const u8, opts: EnsureModelOptions) anyerror![]u8 {
    if (comptime split.call_cli_ops_extern) return callRequired("cli_ensureModelAvailableWithOptions", .{ allocator, io, name, opts });
    return @import("module_root").cli_ops_backend.cli.ensureModelAvailableWithOptions(allocator, io, name, opts);
}

pub fn cliConfigurePackUpdates(io: std.Io, on: bool, auto: bool) void {
    if (comptime split.call_cli_ops_extern) {
        const entry = resolveEntry("cli_configurePackUpdates") orelse return;
        return unit_call.callEntry(Sigs.cli_configurePackUpdates, entry, "sushi_cli_ops_cli_configurePackUpdates", .{ io, on, auto });
    }
    @import("module_root").cli_ops_backend.cli.configurePackUpdates(io, on, auto);
}

pub fn cliRunRepl(allocator: std.mem.Allocator, io: std.Io, port: u16, opts: ReplOptions) anyerror!void {
    if (comptime split.call_cli_ops_extern) return callRequired("cli_runRepl", .{ allocator, io, port, opts });
    return @import("module_root").cli_ops_backend.cli.runRepl(allocator, io, port, opts);
}

pub fn cliRunPrompt(allocator: std.mem.Allocator, io: std.Io, port: u16, body: []const u8, stream: bool, api_key: ?[]const u8) anyerror!void {
    if (comptime split.call_cli_ops_extern) return callRequired("cli_runPrompt", .{ allocator, io, port, body, stream, api_key });
    return @import("module_root").cli_ops_backend.cli.runPrompt(allocator, io, port, body, stream, api_key);
}

pub fn launchAgentNames() []const u8 {
    if (comptime split.call_cli_ops_extern) return callRequired("launch_agentNames", .{});
    return @import("module_root").cli_ops_backend.launch.AgentKind.names;
}

pub fn launchCmdLaunch(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!void {
    if (comptime split.call_cli_ops_extern) return callRequired("launch_cmdLaunch", .{ allocator, io, args });
    return @import("module_root").cli_ops_backend.launch.cmdLaunch(allocator, io, args);
}

pub fn repackCmdRepack(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!void {
    if (comptime split.call_cli_ops_extern) return callRequired("repack_cmdRepack", .{ allocator, io, args });
    return @import("module_root").cli_ops_backend.repack.cmdRepack(allocator, io, args);
}

pub fn benchStart(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!?*BenchInProcessOpaque {
    if (comptime split.call_cli_ops_extern) return callRequired("bench_start", .{ allocator, io, args });
    return switch (try @import("module_root").cli_ops_backend.bench.start(allocator, io, args)) {
        .done => null,
        .in_process => |r| @ptrCast(r),
    };
}

pub fn benchPrepare(run: *BenchInProcessOpaque) anyerror!void {
    if (comptime split.call_cli_ops_extern) return callRequired("bench_prepare", .{run});
    const bench_mod = @import("module_root").cli_ops_backend.bench;
    const r: *bench_mod.InProcess = @ptrCast(@alignCast(run));
    return r.prepare();
}

pub fn benchLogPath(run: *BenchInProcessOpaque) anyerror![]const u8 {
    if (comptime split.call_cli_ops_extern) return callRequired("bench_logPath", .{run});
    const bench_mod = @import("module_root").cli_ops_backend.bench;
    const r: *bench_mod.InProcess = @ptrCast(@alignCast(run));
    return r.logPath();
}

pub fn benchArgv(run: *BenchInProcessOpaque, prog: []const u8) anyerror![]const []const u8 {
    if (comptime split.call_cli_ops_extern) return callRequired("bench_argv", .{ run, prog });
    const bench_mod = @import("module_root").cli_ops_backend.bench;
    const r: *bench_mod.InProcess = @ptrCast(@alignCast(run));
    return r.argv(prog);
}

pub fn benchFinish(run: *BenchInProcessOpaque) void {
    if (comptime split.call_cli_ops_extern) return callRequired("bench_finish", .{run});
    const bench_mod = @import("module_root").cli_ops_backend.bench;
    const r: *bench_mod.InProcess = @ptrCast(@alignCast(run));
    r.finish();
}

pub fn benchCheckErr(run: *BenchInProcessOpaque) anyerror!void {
    if (comptime split.call_cli_ops_extern) return callRequired("bench_checkErr", .{run});
    const bench_mod = @import("module_root").cli_ops_backend.bench;
    const r: *bench_mod.InProcess = @ptrCast(@alignCast(run));
    if (r.err) |err| return err;
}

pub fn benchSetCurrent(run: *BenchInProcessOpaque) void {
    if (comptime split.call_cli_ops_extern) return callRequired("bench_setCurrent", .{run});
    const bench_mod = @import("module_root").cli_ops_backend.bench;
    const r: *bench_mod.InProcess = @ptrCast(@alignCast(run));
    bench_mod.setCurrent(r);
}

pub fn benchEmbeddedClient() anyerror!std.Thread {
    if (comptime split.call_cli_ops_extern) return callRequired("bench_embeddedClient", .{});
    return @import("module_root").cli_ops_backend.bench.embeddedClient();
}

pub fn webToolsHandleWebTools(allocator: std.mem.Allocator, stream: *Conn, headers: []const u8, body: []const u8) anyerror!void {
    if (comptime split.call_cli_ops_extern) return callRequired("webTools_handleWebTools", .{ allocator, stream, headers, body });
    return @import("module_root").cli_ops_backend.web_tools.handleWebTools(allocator, stream, headers, body);
}

pub fn downloadsStart() void {
    if (comptime split.call_cli_ops_extern) {
        const entry = resolveEntry("downloads_start") orelse return;
        return unit_call.callEntry(Sigs.downloads_start, entry, "sushi_cli_ops_downloads_start", .{});
    }
    @import("module_root").cli_ops_backend.downloads.start();
}

pub fn downloadsStop() void {
    if (comptime split.call_cli_ops_extern) {
        const entry = resolveEntry("downloads_stop") orelse return;
        return unit_call.callEntry(Sigs.downloads_stop, entry, "sushi_cli_ops_downloads_stop", .{});
    }
    @import("module_root").cli_ops_backend.downloads.stop();
}

pub fn downloadsHasActiveJobFor(io: std.Io, folder: *const FolderId) bool {
    if (comptime split.call_cli_ops_extern) {
        const entry = resolveEntry("downloads_hasActiveJobFor") orelse return false;
        return unit_call.callEntry(Sigs.downloads_hasActiveJobFor, entry, "sushi_cli_ops_downloads_hasActiveJobFor", .{ io, folder });
    }
    return @import("module_root").cli_ops_backend.downloads.hasActiveJobFor(io, folder);
}

pub fn downloadsHasAnyActiveJob() bool {
    if (comptime split.call_cli_ops_extern) {
        const entry = resolveEntry("downloads_hasAnyActiveJob") orelse return false;
        return unit_call.callEntry(Sigs.downloads_hasAnyActiveJob, entry, "sushi_cli_ops_downloads_hasAnyActiveJob", .{});
    }
    return @import("module_root").cli_ops_backend.downloads.hasAnyActiveJob();
}

pub fn downloadsRegistryBusy() bool {
    if (comptime split.call_cli_ops_extern) {
        const entry = resolveEntry("downloads_registryBusy") orelse return false;
        return unit_call.callEntry(Sigs.downloads_registryBusy, entry, "sushi_cli_ops_downloads_registryBusy", .{});
    }
    return @import("module_root").cli_ops_backend.downloads.registryBusy();
}

pub fn downloadsForgetFinishedJobFor(io: std.Io, folder: *const FolderId) void {
    if (comptime split.call_cli_ops_extern) {
        const entry = resolveEntry("downloads_forgetFinishedJobFor") orelse return;
        return unit_call.callEntry(Sigs.downloads_forgetFinishedJobFor, entry, "sushi_cli_ops_downloads_forgetFinishedJobFor", .{ io, folder });
    }
    @import("module_root").cli_ops_backend.downloads.forgetFinishedJobFor(io, folder);
}

pub fn downloadsLoadGate(io: std.Io, buf: []u8, folder: *const FolderId) ?[]const u8 {
    if (comptime split.call_cli_ops_extern) {
        const entry = resolveEntry("downloads_loadGate") orelse return null;
        return unit_call.callEntry(Sigs.downloads_loadGate, entry, "sushi_cli_ops_downloads_loadGate", .{ io, buf, folder });
    }
    return @import("module_root").cli_ops_backend.downloads.loadGate(io, buf, folder);
}

pub fn downloadsHandleGet(allocator: std.mem.Allocator, stream: *Conn, raw_path: []const u8) anyerror!void {
    if (comptime split.call_cli_ops_extern) return callRequired("downloads_handleGet", .{ allocator, stream, raw_path });
    return @import("module_root").cli_ops_backend.downloads.handleGet(allocator, stream, raw_path);
}

pub fn downloadsHandleStart(allocator: std.mem.Allocator, stream: *Conn, body: []const u8) anyerror!void {
    if (comptime split.call_cli_ops_extern) return callRequired("downloads_handleStart", .{ allocator, stream, body });
    return @import("module_root").cli_ops_backend.downloads.handleStart(allocator, stream, body);
}

pub fn downloadsHandleCancel(allocator: std.mem.Allocator, stream: *Conn, body: []const u8) anyerror!void {
    if (comptime split.call_cli_ops_extern) return callRequired("downloads_handleCancel", .{ allocator, stream, body });
    return @import("module_root").cli_ops_backend.downloads.handleCancel(allocator, stream, body);
}

pub fn downloadsHandleSettings(allocator: std.mem.Allocator, stream: *Conn, body: []const u8) anyerror!void {
    if (comptime split.call_cli_ops_extern) return callRequired("downloads_handleSettings", .{ allocator, stream, body });
    return @import("module_root").cli_ops_backend.downloads.handleSettings(allocator, stream, body);
}
