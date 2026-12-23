//! Host Net/TLS (`sushi_host_api_*`, `sushi_host_http_*`, `sushi_host_net_tls_entry`)
//! C-ABI exports compiled exclusively inside `host_net_tls.o` (`src/host_net_tls_unit.zig`)
//! for consumption by `host_http.o`, `server_api_admin.o`, and `host_cli_ops.o`.
//!
//! Every exported signature is comptime-checked against `host_http_call.ApiSigs` and
//! `host_http_call.HttpSigs`. `sushi_host_net_tls_entry` dispatches by `host_http_call.sigIndex`
//! so `src/exe.zig` links `host_net_tls.o` through a single symbol while
//! `src/engine_dylib_root.zig` omits it (keeping `libsushi_engine.dylib` 100% TLS-free).
const std = @import("std");
const io_util = @import("io_util.zig");
const unit_call = @import("unit_call.zig");
const loop_spec = @import("loop_spec.zig");
const pack_update_types = @import("pack_update_types.zig");
const wft = @import("web_fetch_types.zig");
const http_conn = @import("http_conn.zig");
const FolderId = @import("folder_identity.zig").FolderId;
const host_http_call = @import("host_http_call.zig");
const backend = @import("host_net_tls_backend.zig");
const update_mod = backend.update;
const pack_update = backend.pack_update;
const loop_download = backend.loop_download;
const http_client_bridge = backend.http_client_bridge;

pub const api_fns = struct {
    pub fn update_propsJson(allocator: std.mem.Allocator) anyerror![]u8 {
        return update_mod.propsJson(allocator);
    }

    pub fn update_setAutoCheck(on: bool) void {
        update_mod.setAutoCheck(on);
    }

    pub fn update_autoCheckOn() bool {
        return update_mod.autoCheckOn();
    }

    pub fn update_availableVersion(buf: []u8) ?[]const u8 {
        return update_mod.availableVersion(buf);
    }

    pub fn update_homebrewInstall() bool {
        return update_mod.homebrewInstall();
    }

    pub fn update_selfInstallRefusal(io: std.Io, path_buf: []u8, why_buf: []u8) ?[]const u8 {
        return update_mod.selfInstallRefusal(io_util.local(io), path_buf, why_buf);
    }

    pub fn update_checkNow(arena: std.mem.Allocator, io: std.Io, pre: bool) anyerror!?host_http_call.UpdateRelease {
        const found = (try update_mod.checkNow(arena, io_util.local(io), pre)) orelse return null;
        return .{
            .version = found.version,
            .page = found.page,
            .tarball = found.tarball,
            .sha256 = found.sha256,
        };
    }

    pub fn update_requestRelaunch() void {
        update_mod.relaunch_requested.store(true, .release);
    }

    pub fn update_relaunchIfRequested(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) void {
        update_mod.relaunchIfRequested(allocator, io_util.local(io), args);
    }

    pub fn update_cmdUpdate(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!void {
        return update_mod.cmdUpdate(allocator, io_util.local(io), args);
    }

    pub fn update_startDailyCheck(io: std.Io, flag_off: bool, file_on: ?bool) void {
        update_mod.startDailyCheck(io_util.local(io), flag_off, file_on);
    }

    pub fn update_handlePost(
        allocator: std.mem.Allocator,
        stream: *http_conn.Conn,
        headers: []const u8,
        raw_path: []const u8,
        busy: bool,
    ) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return backend.handleUpdatePost(allocator, stream, headers, raw_path, busy);
    }

    pub fn packUpdate_rowFragment(io: std.Io, allocator: std.mem.Allocator, path: []const u8) anyerror![]u8 {
        return pack_update.rowFragment(io_util.local(io), allocator, path);
    }

    pub fn packUpdate_setAuto(on: bool) void {
        pack_update.setAuto(on);
    }

    pub fn packUpdate_autoOn() bool {
        return pack_update.autoOn();
    }

    pub fn packUpdate_configure(io: std.Io, on: bool, auto: bool, known: []const pack_update_types.Known) void {
        pack_update.configure(io_util.local(io), on, auto, known);
    }

    pub fn packUpdate_checkPack(arena: std.mem.Allocator, io: std.Io, known: []const pack_update_types.Known, path: []const u8) pack_update_types.Status {
        return pack_update.checkPack(arena, io_util.local(io), known, path);
    }

    pub fn packUpdate_autoChecksOn() bool {
        return pack_update.autoChecksOn();
    }

    pub fn packUpdate_record(io: std.Io, path: []const u8, status: pack_update_types.Status) void {
        pack_update.record(io_util.local(io), path, status);
    }

    pub fn loopDownload_start() void {
        loop_download.start();
    }

    pub fn loopDownload_stop() void {
        loop_download.stop();
    }

    pub fn loopDownload_hasActiveJobFor(io: std.Io, folder: *const FolderId) bool {
        return loop_download.hasActiveJobFor(io_util.local(io), folder);
    }

    pub fn loopDownload_hasAnyActiveJob() bool {
        return loop_download.hasAnyActiveJob();
    }

    pub fn loopDownload_registryBusy() bool {
        return loop_download.registryBusy();
    }

    pub fn loopDownload_forgetFinishedJobFor(io: std.Io, folder: *const FolderId) void {
        loop_download.forgetFinishedJobFor(io_util.local(io), folder);
    }

    pub fn loopDownload_handleDownload(allocator: std.mem.Allocator, stream: *http_conn.Conn, body: []const u8) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return loop_download.handleDownload(allocator, stream, body);
    }

    pub fn loopDownload_handleCheck(allocator: std.mem.Allocator, stream: *http_conn.Conn, body: []const u8) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return loop_download.handleCheck(allocator, stream, body);
    }

    pub fn loopDownload_populateLoopProps(
        allocator: std.mem.Allocator,
        io: std.Io,
        lp: *loop_spec.LoopProps,
        arch: []const u8,
        num_hidden_layers: u32,
        hidden_size: u32,
        model_path: []const u8,
        from_hf_cache: bool,
    ) void {
        loop_download.populateLoopProps(allocator, io_util.local(io), lp, arch, num_hidden_layers, hidden_size, model_path, from_hf_cache);
    }

    pub fn loopDownload_refreshUpstreamAll(io: std.Io) void {
        loop_download.refreshUpstreamAll(io_util.local(io));
    }
};

pub const http_fns = struct {
    pub fn fetch(allocator: std.mem.Allocator, io: std.Io, opts: wft.FetchOptions) anyerror!wft.FetchResponse {
        return http_client_bridge.fetch(allocator, io_util.local(io), opts);
    }

    pub fn streamPost(
        allocator: std.mem.Allocator,
        io: std.Io,
        url: []const u8,
        body: []const u8,
        authorization: ?[]const u8,
        cb: wft.StreamPostCallbacks,
    ) anyerror!void {
        return http_client_bridge.streamPost(allocator, io_util.local(io), url, body, authorization, cb);
    }

    pub fn webGetFollow(allocator: std.mem.Allocator, io: std.Io, start_url: []const u8, max_bytes: usize) anyerror!wft.WebResult {
        return http_client_bridge.webGetFollow(allocator, io_util.local(io), start_url, max_bytes);
    }
};

fn entryByIndex(idx: u32) callconv(.c) ?unit_call.Entry {
    const api_decls = comptime std.meta.declarations(host_http_call.ApiSigs);
    inline for (api_decls, 0..) |decl_name, i| {
        if (idx == i) return @extern(unit_call.Entry, .{ .name = "sushi_host_api_" ++ decl_name });
    }
    const http_decls = comptime std.meta.declarations(host_http_call.HttpSigs);
    inline for (http_decls, 0..) |decl_name, i| {
        if (idx == api_decls.len + i) return @extern(unit_call.Entry, .{ .name = "sushi_host_http_" ++ decl_name });
    }
    return null;
}

pub fn exportAll() void {
    unit_call.verifySigs(host_http_call.ApiSigs, api_fns);
    unit_call.exportAll("sushi_host_api_", api_fns);
    unit_call.verifySigs(host_http_call.HttpSigs, http_fns);
    unit_call.exportAll("sushi_host_http_", http_fns);
    @export(&entryByIndex, .{ .name = "sushi_host_net_tls_entry", .visibility = .hidden });
}
