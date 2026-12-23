//! CLI/REPL/bench/launch/downloads/web_tools/repack C-ABI exports (`sushi_cli_ops_*`)
//! compiled exclusively inside `host_cli_ops.o` (`src/host_cli_ops_unit.zig`).
//!
//! Every exported signature is comptime-checked against `cli_ops_call.Sigs`, and
//! `sushi_cli_ops_entry` dispatches by `cli_ops_call.sigIndex` so `src/exe.zig` links
//! `host_cli_ops.o` through a single symbol while `src/engine_dylib_root.zig` omits it.
const std = @import("std");
const io_util = @import("io_util.zig");
const unit_call = @import("unit_call.zig");
const types = @import("cli_ops_types.zig");
const cli_ops_call = @import("cli_ops_call.zig");
const cli = @import("cli.zig");
const launch = @import("launch.zig");
const repack = @import("repack.zig");
const bench = @import("bench.zig");
const web_tools = @import("web_tools.zig");
const downloads = @import("downloads.zig");

const Conn = types.Conn;
const FolderId = types.FolderId;
const PullArgs = types.PullArgs;
const ListOptions = types.ListOptions;
const EnsureModelOptions = types.EnsureModelOptions;
const ReplOptions = types.ReplOptions;
const BenchInProcessOpaque = types.BenchInProcessOpaque;

pub const fns = struct {
    pub fn cli_cmdPull(allocator: std.mem.Allocator, io: std.Io, args: PullArgs) anyerror!void {
        return cli.cmdPull(allocator, io_util.local(io), args);
    }

    pub fn cli_cmdList(allocator: std.mem.Allocator, io: std.Io, opts: ListOptions) anyerror!void {
        return cli.cmdList(allocator, io_util.local(io), opts);
    }

    pub fn cli_ensureModelAvailableWithOptions(allocator: std.mem.Allocator, io: std.Io, name: []const u8, opts: EnsureModelOptions) anyerror![]u8 {
        return cli.ensureModelAvailableWithOptions(allocator, io_util.local(io), name, opts);
    }

    pub fn cli_configurePackUpdates(io: std.Io, on: bool, auto: bool) void {
        cli.configurePackUpdates(io_util.local(io), on, auto);
    }

    pub fn cli_runRepl(allocator: std.mem.Allocator, io: std.Io, port: u16, opts: ReplOptions) anyerror!void {
        return cli.runRepl(allocator, io_util.local(io), port, opts);
    }

    pub fn cli_runPrompt(allocator: std.mem.Allocator, io: std.Io, port: u16, body: []const u8, stream: bool, api_key: ?[]const u8) anyerror!void {
        return cli.runPrompt(allocator, io_util.local(io), port, body, stream, api_key);
    }

    pub fn launch_agentNames() []const u8 {
        return launch.AgentKind.names;
    }

    pub fn launch_cmdLaunch(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!void {
        return launch.cmdLaunch(allocator, io_util.local(io), args);
    }

    pub fn repack_cmdRepack(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!void {
        return repack.cmdRepack(allocator, io_util.local(io), args);
    }

    pub fn bench_start(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!?*BenchInProcessOpaque {
        return switch (try bench.start(allocator, io_util.local(io), args)) {
            .done => null,
            .in_process => |r| @ptrCast(r),
        };
    }

    pub fn bench_prepare(run: *BenchInProcessOpaque) anyerror!void {
        const r: *bench.InProcess = @ptrCast(@alignCast(run));
        return r.prepare();
    }

    pub fn bench_logPath(run: *BenchInProcessOpaque) anyerror![]const u8 {
        const r: *bench.InProcess = @ptrCast(@alignCast(run));
        return r.logPath();
    }

    pub fn bench_argv(run: *BenchInProcessOpaque, prog: []const u8) anyerror![]const []const u8 {
        const r: *bench.InProcess = @ptrCast(@alignCast(run));
        return r.argv(prog);
    }

    pub fn bench_finish(run: *BenchInProcessOpaque) void {
        const r: *bench.InProcess = @ptrCast(@alignCast(run));
        r.finish();
    }

    pub fn bench_checkErr(run: *BenchInProcessOpaque) anyerror!void {
        const r: *bench.InProcess = @ptrCast(@alignCast(run));
        if (r.err) |err| return err;
    }

    pub fn bench_setCurrent(run: *BenchInProcessOpaque) void {
        const r: *bench.InProcess = @ptrCast(@alignCast(run));
        bench.setCurrent(r);
    }

    pub fn bench_embeddedClient() anyerror!std.Thread {
        return bench.embeddedClient();
    }

    pub fn webTools_handleWebTools(allocator: std.mem.Allocator, stream: *Conn, headers: []const u8, body: []const u8) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return web_tools.handleWebTools(allocator, stream, headers, body);
    }

    pub fn downloads_start() void {
        downloads.start();
    }

    pub fn downloads_stop() void {
        downloads.stop();
    }

    pub fn downloads_hasActiveJobFor(io: std.Io, folder: *const FolderId) bool {
        return downloads.hasActiveJobFor(io_util.local(io), folder);
    }

    pub fn downloads_hasAnyActiveJob() bool {
        return downloads.hasAnyActiveJob();
    }

    pub fn downloads_registryBusy() bool {
        return downloads.registryBusy();
    }

    pub fn downloads_forgetFinishedJobFor(io: std.Io, folder: *const FolderId) void {
        downloads.forgetFinishedJobFor(io_util.local(io), folder);
    }

    pub fn downloads_loadGate(io: std.Io, buf: []u8, folder: *const FolderId) ?[]const u8 {
        return downloads.loadGate(io_util.local(io), buf, folder);
    }

    pub fn downloads_handleGet(allocator: std.mem.Allocator, stream: *Conn, raw_path: []const u8) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return downloads.handleGet(allocator, stream, raw_path);
    }

    pub fn downloads_handleStart(allocator: std.mem.Allocator, stream: *Conn, body: []const u8) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return downloads.handleStart(allocator, stream, body);
    }

    pub fn downloads_handleCancel(allocator: std.mem.Allocator, stream: *Conn, body: []const u8) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return downloads.handleCancel(allocator, stream, body);
    }

    pub fn downloads_handleSettings(allocator: std.mem.Allocator, stream: *Conn, body: []const u8) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return downloads.handleSettings(allocator, stream, body);
    }
};

fn entryByIndex(idx: u32) callconv(.c) ?unit_call.Entry {
    inline for (comptime std.meta.declarations(cli_ops_call.Sigs), 0..) |decl_name, i| {
        if (idx == i) return @extern(unit_call.Entry, .{ .name = "sushi_cli_ops_" ++ decl_name });
    }
    return null;
}

pub fn exportAll() void {
    unit_call.verifySigs(cli_ops_call.Sigs, fns);
    unit_call.exportAll("sushi_cli_ops_", fns);
    @export(&entryByIndex, .{ .name = "sushi_cli_ops_entry", .visibility = .hidden });
}
