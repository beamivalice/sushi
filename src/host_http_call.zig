//! Cross-unit C-ABI client for `host_net_tls.o` (`src/host_net_tls_unit.zig`) under `-Dunits=true`.
//!
//! Deliberately imports ONLY lightweight leaf modules — NEVER `src/update.zig`,
//! `src/pack_update.zig`, `src/loop_download.zig`, or `src/http_client_bridge.zig` — so
//! `host_http.o`, `server_api_infer.o`, `server_api_admin.o`, `host_cli_ops.o`, and `mcp.o`
//! stay completely free of `std.http.Client` / `std.crypto.tls` and background updater/downloader
//! globals.
//!
//! Under `-Dunits=true`, entry trampolines resolve through `sushi_link_host_net_tls_entry`
//! (exported by `src/exe.zig` forwarding to `host_net_tls.o`, and stubbed to return `null`
//! by `src/engine_dylib_root.zig` so `libsushi_engine.dylib` omits `host_net_tls.o` and links
//! ZERO TLS symbols while sharing the exact same `host_http.o`).
//! Every signature in `ApiSigs` and `HttpSigs` is comptime-checked against `host_net_tls_exports`
//! via `unit_call.verifySigs`.
const std = @import("std");
const split = @import("unit_split.zig");
const unit_call = @import("unit_call.zig");
const version_abi = @import("version_abi.zig");
const loop_spec = @import("loop_spec.zig");
const pack_update_types = @import("pack_update_types.zig");
const wft = @import("web_fetch_types.zig");
const http_conn = @import("http_conn.zig");
const FolderId = @import("folder_identity.zig").FolderId;

pub const update_brew_upgrade = "brew upgrade sushi";
pub const update_asset = "sushi-bin-macos-arm64.tar.gz";

pub fn updateVersion() []const u8 {
    return version_abi.current();
}

pub fn updateIsNewer(candidate: []const u8, current: []const u8) bool {
    const c = std.SemanticVersion.parse(candidate) catch return false;
    const r = std.SemanticVersion.parse(current) catch return false;
    return c.order(r) == .gt;
}

pub const UpdateRelease = struct {
    version: []const u8,
    page: []const u8,
    tarball: []const u8,
    sha256: []const u8,
};

pub const ApiSigs = struct {
    pub const update_propsJson = fn (std.mem.Allocator) anyerror![]u8;
    pub const update_setAutoCheck = fn (bool) void;
    pub const update_autoCheckOn = fn () bool;
    pub const update_availableVersion = fn ([]u8) ?[]const u8;
    pub const update_homebrewInstall = fn () bool;
    pub const update_selfInstallRefusal = fn (std.Io, []u8, []u8) ?[]const u8;
    pub const update_checkNow = fn (std.mem.Allocator, std.Io, bool) anyerror!?UpdateRelease;
    pub const update_requestRelaunch = fn () void;
    pub const update_relaunchIfRequested = fn (std.mem.Allocator, std.Io, []const []const u8) void;
    pub const update_cmdUpdate = fn (std.mem.Allocator, std.Io, []const []const u8) anyerror!void;
    pub const update_startDailyCheck = fn (std.Io, bool, ?bool) void;
    pub const update_handlePost = fn (std.mem.Allocator, *http_conn.Conn, []const u8, []const u8, bool) anyerror!void;

    pub const packUpdate_rowFragment = fn (std.Io, std.mem.Allocator, []const u8) anyerror![]u8;
    pub const packUpdate_setAuto = fn (bool) void;
    pub const packUpdate_autoOn = fn () bool;
    pub const packUpdate_configure = fn (std.Io, bool, bool, []const pack_update_types.Known) void;
    pub const packUpdate_checkPack = fn (std.mem.Allocator, std.Io, []const pack_update_types.Known, []const u8) pack_update_types.Status;
    pub const packUpdate_autoChecksOn = fn () bool;
    pub const packUpdate_record = fn (std.Io, []const u8, pack_update_types.Status) void;

    pub const loopDownload_start = fn () void;
    pub const loopDownload_stop = fn () void;
    pub const loopDownload_hasActiveJobFor = fn (std.Io, *const FolderId) bool;
    pub const loopDownload_hasAnyActiveJob = fn () bool;
    pub const loopDownload_registryBusy = fn () bool;
    pub const loopDownload_forgetFinishedJobFor = fn (std.Io, *const FolderId) void;
    pub const loopDownload_handleDownload = fn (std.mem.Allocator, *http_conn.Conn, []const u8) anyerror!void;
    pub const loopDownload_handleCheck = fn (std.mem.Allocator, *http_conn.Conn, []const u8) anyerror!void;
    pub const loopDownload_populateLoopProps = fn (std.mem.Allocator, std.Io, *loop_spec.LoopProps, []const u8, u32, u32, []const u8, bool) void;
    pub const loopDownload_refreshUpstreamAll = fn (std.Io) void;
};

pub const HttpSigs = struct {
    pub const fetch = fn (std.mem.Allocator, std.Io, wft.FetchOptions) anyerror!wft.FetchResponse;
    pub const streamPost = fn (std.mem.Allocator, std.Io, []const u8, []const u8, ?[]const u8, wft.StreamPostCallbacks) anyerror!void;
    pub const webGetFollow = fn (std.mem.Allocator, std.Io, []const u8, usize) anyerror!wft.WebResult;
};

pub fn apiSigIndex(comptime name: []const u8) u32 {
    inline for (comptime std.meta.declarations(ApiSigs), 0..) |decl_name, idx| {
        if (comptime std.mem.eql(u8, decl_name, name)) return @intCast(idx);
    }
    @compileError("host_http_call.apiSigIndex: unknown sig " ++ name);
}

pub fn httpSigIndex(comptime name: []const u8) u32 {
    const base = (comptime std.meta.declarations(ApiSigs)).len;
    inline for (comptime std.meta.declarations(HttpSigs), 0..) |decl_name, idx| {
        if (comptime std.mem.eql(u8, decl_name, name)) return @intCast(base + idx);
    }
    @compileError("host_http_call.httpSigIndex: unknown sig " ++ name);
}

inline fn resolveEntry(idx: u32) ?unit_call.Entry {
    const abi = struct {
        extern fn sushi_link_host_net_tls_entry(i: u32) callconv(.c) ?unit_call.Entry;
    };
    return abi.sushi_link_host_net_tls_entry(idx);
}

inline fn callApi(comptime name: []const u8, args: std.meta.ArgsTuple(@field(ApiSigs, name))) @typeInfo(@field(ApiSigs, name)).@"fn".return_type.? {
    const entry = resolveEntry(comptime apiSigIndex(name)) orelse @panic("host_net_tls unit not linked: " ++ name);
    return unit_call.callEntry(@field(ApiSigs, name), entry, "sushi_host_api_" ++ name, args);
}

inline fn callHttp(comptime name: []const u8, args: std.meta.ArgsTuple(@field(HttpSigs, name))) @typeInfo(@field(HttpSigs, name)).@"fn".return_type.? {
    const entry = resolveEntry(comptime httpSigIndex(name)) orelse @panic("host_net_tls unit not linked: " ++ name);
    return unit_call.callEntry(@field(HttpSigs, name), entry, "sushi_host_http_" ++ name, args);
}

pub fn updatePropsJson(allocator: std.mem.Allocator) anyerror![]u8 {
    if (comptime split.call_host_net_tls_extern) return callApi("update_propsJson", .{allocator});
    return @import("module_root").host_backend.update.propsJson(allocator);
}

pub fn updateSetAutoCheck(on: bool) void {
    if (comptime split.call_host_net_tls_extern) return callApi("update_setAutoCheck", .{on});
    @import("module_root").host_backend.update.setAutoCheck(on);
}

pub fn updateAutoCheckOn() bool {
    if (comptime split.call_host_net_tls_extern) {
        const entry = resolveEntry(comptime apiSigIndex("update_autoCheckOn")) orelse return false;
        return unit_call.callEntry(ApiSigs.update_autoCheckOn, entry, "sushi_host_api_update_autoCheckOn", .{});
    }
    return @import("module_root").host_backend.update.autoCheckOn();
}

pub fn updateAvailableVersion(buf: []u8) ?[]const u8 {
    if (comptime split.call_host_net_tls_extern) return callApi("update_availableVersion", .{buf});
    return @import("module_root").host_backend.update.availableVersion(buf);
}

pub fn updateHomebrewInstall() bool {
    if (comptime split.call_host_net_tls_extern) return callApi("update_homebrewInstall", .{});
    return @import("module_root").host_backend.update.homebrewInstall();
}

pub fn updateSelfInstallRefusal(io: std.Io, path_buf: []u8, why_buf: []u8) ?[]const u8 {
    if (comptime split.call_host_net_tls_extern) return callApi("update_selfInstallRefusal", .{ io, path_buf, why_buf });
    return @import("module_root").host_backend.update.selfInstallRefusal(io, path_buf, why_buf);
}

pub fn updateCheckNow(arena: std.mem.Allocator, io: std.Io, pre: bool) anyerror!?UpdateRelease {
    if (comptime split.call_host_net_tls_extern) return callApi("update_checkNow", .{ arena, io, pre });
    const found = (try @import("module_root").host_backend.update.checkNow(arena, io, pre)) orelse return null;
    return .{
        .version = found.version,
        .page = found.page,
        .tarball = found.tarball,
        .sha256 = found.sha256,
    };
}

pub fn updateRequestRelaunch() void {
    if (comptime split.call_host_net_tls_extern) return callApi("update_requestRelaunch", .{});
    @import("module_root").host_backend.update.relaunch_requested.store(true, .release);
}

pub fn updateRelaunchIfRequested(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) void {
    if (comptime split.call_host_net_tls_extern) {
        const entry = resolveEntry(comptime apiSigIndex("update_relaunchIfRequested")) orelse return;
        return unit_call.callEntry(ApiSigs.update_relaunchIfRequested, entry, "sushi_host_api_update_relaunchIfRequested", .{ allocator, io, args });
    }
    @import("module_root").host_backend.update.relaunchIfRequested(allocator, io, args);
}

pub fn updateCmdUpdate(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!void {
    if (comptime split.call_host_net_tls_extern) return callApi("update_cmdUpdate", .{ allocator, io, args });
    return @import("module_root").host_backend.update.cmdUpdate(allocator, io, args);
}

pub fn updateStartDailyCheck(io: std.Io, flag_off: bool, file_on: ?bool) void {
    if (comptime split.call_host_net_tls_extern) {
        const entry = resolveEntry(comptime apiSigIndex("update_startDailyCheck")) orelse return;
        return unit_call.callEntry(ApiSigs.update_startDailyCheck, entry, "sushi_host_api_update_startDailyCheck", .{ io, flag_off, file_on });
    }
    @import("module_root").host_backend.update.startDailyCheck(io, flag_off, file_on);
}

pub fn updateHandlePost(allocator: std.mem.Allocator, stream: *http_conn.Conn, headers: []const u8, raw_path: []const u8, busy: bool) anyerror!void {
    if (comptime split.call_host_net_tls_extern) return callApi("update_handlePost", .{ allocator, stream, headers, raw_path, busy });
    return @import("module_root").host_backend.handleUpdatePost(allocator, stream, headers, raw_path, busy);
}

pub fn packUpdateRowFragment(io: std.Io, allocator: std.mem.Allocator, path: []const u8) anyerror![]u8 {
    if (comptime split.call_host_net_tls_extern) return callApi("packUpdate_rowFragment", .{ io, allocator, path });
    return @import("module_root").host_backend.pack_update.rowFragment(io, allocator, path);
}

pub fn packUpdateSetAuto(on: bool) void {
    if (comptime split.call_host_net_tls_extern) return callApi("packUpdate_setAuto", .{on});
    @import("module_root").host_backend.pack_update.setAuto(on);
}

pub fn packUpdateAutoOn() bool {
    if (comptime split.call_host_net_tls_extern) {
        const entry = resolveEntry(comptime apiSigIndex("packUpdate_autoOn")) orelse return false;
        return unit_call.callEntry(ApiSigs.packUpdate_autoOn, entry, "sushi_host_api_packUpdate_autoOn", .{});
    }
    return @import("module_root").host_backend.pack_update.autoOn();
}

pub fn packUpdateConfigure(io: std.Io, on: bool, auto: bool, known: []const pack_update_types.Known) void {
    if (comptime split.call_host_net_tls_extern) return callApi("packUpdate_configure", .{ io, on, auto, known });
    @import("module_root").host_backend.pack_update.configure(io, on, auto, known);
}

pub fn packUpdateCheckPack(arena: std.mem.Allocator, io: std.Io, known: []const pack_update_types.Known, path: []const u8) pack_update_types.Status {
    if (comptime split.call_host_net_tls_extern) return callApi("packUpdate_checkPack", .{ arena, io, known, path });
    return @import("module_root").host_backend.pack_update.checkPack(arena, io, known, path);
}

pub fn packUpdateAutoChecksOn() bool {
    if (comptime split.call_host_net_tls_extern) return callApi("packUpdate_autoChecksOn", .{});
    return @import("module_root").host_backend.pack_update.autoChecksOn();
}

pub fn packUpdateRecord(io: std.Io, path: []const u8, status: pack_update_types.Status) void {
    if (comptime split.call_host_net_tls_extern) return callApi("packUpdate_record", .{ io, path, status });
    @import("module_root").host_backend.pack_update.record(io, path, status);
}

pub fn loopDownloadStart() void {
    if (comptime split.call_host_net_tls_extern) {
        const entry = resolveEntry(comptime apiSigIndex("loopDownload_start")) orelse return;
        return unit_call.callEntry(ApiSigs.loopDownload_start, entry, "sushi_host_api_loopDownload_start", .{});
    }
    @import("module_root").host_backend.loop_download.start();
}

pub fn loopDownloadStop() void {
    if (comptime split.call_host_net_tls_extern) {
        const entry = resolveEntry(comptime apiSigIndex("loopDownload_stop")) orelse return;
        return unit_call.callEntry(ApiSigs.loopDownload_stop, entry, "sushi_host_api_loopDownload_stop", .{});
    }
    @import("module_root").host_backend.loop_download.stop();
}

pub fn loopDownloadHasActiveJobFor(io: std.Io, folder: *const FolderId) bool {
    if (comptime split.call_host_net_tls_extern) {
        const entry = resolveEntry(comptime apiSigIndex("loopDownload_hasActiveJobFor")) orelse return false;
        return unit_call.callEntry(ApiSigs.loopDownload_hasActiveJobFor, entry, "sushi_host_api_loopDownload_hasActiveJobFor", .{ io, folder });
    }
    return @import("module_root").host_backend.loop_download.hasActiveJobFor(io, folder);
}

pub fn loopDownloadHasAnyActiveJob() bool {
    if (comptime split.call_host_net_tls_extern) {
        const entry = resolveEntry(comptime apiSigIndex("loopDownload_hasAnyActiveJob")) orelse return false;
        return unit_call.callEntry(ApiSigs.loopDownload_hasAnyActiveJob, entry, "sushi_host_api_loopDownload_hasAnyActiveJob", .{});
    }
    return @import("module_root").host_backend.loop_download.hasAnyActiveJob();
}

pub fn loopDownloadRegistryBusy() bool {
    if (comptime split.call_host_net_tls_extern) {
        const entry = resolveEntry(comptime apiSigIndex("loopDownload_registryBusy")) orelse return false;
        return unit_call.callEntry(ApiSigs.loopDownload_registryBusy, entry, "sushi_host_api_loopDownload_registryBusy", .{});
    }
    return @import("module_root").host_backend.loop_download.registryBusy();
}

pub fn loopDownloadForgetFinishedJobFor(io: std.Io, folder: *const FolderId) void {
    if (comptime split.call_host_net_tls_extern) {
        const entry = resolveEntry(comptime apiSigIndex("loopDownload_forgetFinishedJobFor")) orelse return;
        return unit_call.callEntry(ApiSigs.loopDownload_forgetFinishedJobFor, entry, "sushi_host_api_loopDownload_forgetFinishedJobFor", .{ io, folder });
    }
    @import("module_root").host_backend.loop_download.forgetFinishedJobFor(io, folder);
}

pub fn loopDownloadHandleDownload(allocator: std.mem.Allocator, stream: *http_conn.Conn, body: []const u8) anyerror!void {
    if (comptime split.call_host_net_tls_extern) return callApi("loopDownload_handleDownload", .{ allocator, stream, body });
    return @import("module_root").host_backend.loop_download.handleDownload(allocator, stream, body);
}

pub fn loopDownloadHandleCheck(allocator: std.mem.Allocator, stream: *http_conn.Conn, body: []const u8) anyerror!void {
    if (comptime split.call_host_net_tls_extern) return callApi("loopDownload_handleCheck", .{ allocator, stream, body });
    return @import("module_root").host_backend.loop_download.handleCheck(allocator, stream, body);
}

pub fn loopDownloadPopulateLoopProps(
    allocator: std.mem.Allocator,
    io: std.Io,
    lp: *loop_spec.LoopProps,
    arch: []const u8,
    num_hidden_layers: u32,
    hidden_size: u32,
    model_path: []const u8,
    from_hf_cache: bool,
) void {
    if (comptime split.call_host_net_tls_extern) {
        return callApi("loopDownload_populateLoopProps", .{ allocator, io, lp, arch, num_hidden_layers, hidden_size, model_path, from_hf_cache });
    }
    @import("module_root").host_backend.loop_download.populateLoopProps(allocator, io, lp, arch, num_hidden_layers, hidden_size, model_path, from_hf_cache);
}

pub fn loopDownloadRefreshUpstreamAll(io: std.Io) void {
    if (comptime split.call_host_net_tls_extern) return callApi("loopDownload_refreshUpstreamAll", .{io});
    @import("module_root").host_backend.loop_download.refreshUpstreamAll(io);
}

pub fn http_fetch(allocator: std.mem.Allocator, io: std.Io, opts: wft.FetchOptions) anyerror!wft.FetchResponse {
    if (comptime split.call_host_net_tls_extern) return callHttp("fetch", .{ allocator, io, opts });
    return @import("module_root").host_backend.http_client_bridge.fetch(allocator, io, opts);
}

pub fn http_streamPost(
    allocator: std.mem.Allocator,
    io: std.Io,
    url: []const u8,
    body: []const u8,
    authorization: ?[]const u8,
    cb: wft.StreamPostCallbacks,
) anyerror!void {
    if (comptime split.call_host_net_tls_extern) return callHttp("streamPost", .{ allocator, io, url, body, authorization, cb });
    return @import("module_root").host_backend.http_client_bridge.streamPost(allocator, io, url, body, authorization, cb);
}

pub fn http_webGetFollow(allocator: std.mem.Allocator, io: std.Io, start_url: []const u8, max_bytes: usize) anyerror!wft.WebResult {
    if (comptime split.call_host_net_tls_extern) return callHttp("webGetFollow", .{ allocator, io, start_url, max_bytes });
    return @import("module_root").host_backend.http_client_bridge.webGetFollow(allocator, io, start_url, max_bytes);
}
