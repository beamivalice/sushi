//! Cross-unit C-ABI client for `server_api.o` and `host_cli_ops.o` -> `host_http.o` reverse
//! hooks under `-Dunits=true`.
//!
//! Deliberately imports ONLY lightweight leaf modules — NEVER `src/update.zig`,
//! `src/pack_update.zig`, `src/loop_download.zig`, `src/completions.zig`, or
//! `src/http_client_bridge.zig` — so `server_api.o` and `host_cli_ops.o` stay completely
//! free of `std.http.Client` / `std.crypto.tls` and host background-updater/downloader globals.
//! Every signature in `ApiSigs` and `HttpSigs` is comptime-checked against `host_http_exports`
//! via `unit_call.verifySigs`.
const std = @import("std");
const split = @import("unit_split.zig");
const unit_call = @import("unit_call.zig");
const version_abi = @import("version_abi.zig");
const loop_spec = @import("loop_spec.zig");
const pack_update_types = @import("pack_update_types.zig");
const wft = @import("web_fetch_types.zig");
const model_registry = @import("model_registry.zig");
const generate_mod = @import("generate.zig");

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
    pub const update_availableVersion = fn ([]u8) ?[]const u8;
    pub const update_homebrewInstall = fn () bool;
    pub const update_selfInstallRefusal = fn (std.Io, []u8, []u8) ?[]const u8;
    pub const update_checkNow = fn (std.mem.Allocator, std.Io, bool) anyerror!?UpdateRelease;
    pub const update_requestRelaunch = fn () void;

    pub const packUpdate_rowFragment = fn (std.Io, std.mem.Allocator, []const u8) anyerror![]u8;
    pub const packUpdate_setAuto = fn (bool) void;
    pub const packUpdate_configure = fn (std.Io, bool, bool, []const pack_update_types.Known) void;
    pub const packUpdate_checkPack = fn (std.mem.Allocator, std.Io, []const pack_update_types.Known, []const u8) pack_update_types.Status;
    pub const packUpdate_autoChecksOn = fn () bool;
    pub const packUpdate_record = fn (std.Io, []const u8, pack_update_types.Status) void;

    pub const loopDownload_populateLoopProps = fn (std.mem.Allocator, std.Io, *loop_spec.LoopProps, []const u8, u32, u32, []const u8, bool) void;
    pub const loopDownload_refreshUpstreamAll = fn (std.Io) void;

    pub const completions_completeIds = fn (std.mem.Allocator, *model_registry.LoadedModel, []const u32, u32) anyerror!generate_mod.GenerationResult;
};

pub const HttpSigs = struct {
    pub const fetch = fn (std.mem.Allocator, std.Io, wft.FetchOptions) anyerror!wft.FetchResponse;
    pub const streamPost = fn (std.mem.Allocator, std.Io, []const u8, []const u8, ?[]const u8, wft.StreamPostCallbacks) anyerror!void;
    pub const webGetFollow = fn (std.mem.Allocator, std.Io, []const u8, usize) anyerror!wft.WebResult;
};

inline fn callApi(comptime name: []const u8, args: std.meta.ArgsTuple(@field(ApiSigs, name))) @typeInfo(@field(ApiSigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_host_api_" ++ name, @field(ApiSigs, name), args);
}

inline fn callHttp(comptime name: []const u8, args: std.meta.ArgsTuple(@field(HttpSigs, name))) @typeInfo(@field(HttpSigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_host_http_" ++ name, @field(HttpSigs, name), args);
}

pub fn updatePropsJson(allocator: std.mem.Allocator) anyerror![]u8 {
    if (comptime split.call_host_extern) return callApi("update_propsJson", .{allocator});
    return @import("module_root").host_backend.update.propsJson(allocator);
}

pub fn updateSetAutoCheck(on: bool) void {
    if (comptime split.call_host_extern) return callApi("update_setAutoCheck", .{on});
    @import("module_root").host_backend.update.setAutoCheck(on);
}

pub fn updateAvailableVersion(buf: []u8) ?[]const u8 {
    if (comptime split.call_host_extern) return callApi("update_availableVersion", .{buf});
    return @import("module_root").host_backend.update.availableVersion(buf);
}

pub fn updateHomebrewInstall() bool {
    if (comptime split.call_host_extern) return callApi("update_homebrewInstall", .{});
    return @import("module_root").host_backend.update.homebrewInstall();
}

pub fn updateSelfInstallRefusal(io: std.Io, path_buf: []u8, why_buf: []u8) ?[]const u8 {
    if (comptime split.call_host_extern) return callApi("update_selfInstallRefusal", .{ io, path_buf, why_buf });
    return @import("module_root").host_backend.update.selfInstallRefusal(io, path_buf, why_buf);
}

pub fn updateCheckNow(arena: std.mem.Allocator, io: std.Io, pre: bool) anyerror!?UpdateRelease {
    if (comptime split.call_host_extern) return callApi("update_checkNow", .{ arena, io, pre });
    const found = (try @import("module_root").host_backend.update.checkNow(arena, io, pre)) orelse return null;
    return .{
        .version = found.version,
        .page = found.page,
        .tarball = found.tarball,
        .sha256 = found.sha256,
    };
}

pub fn updateRequestRelaunch() void {
    if (comptime split.call_host_extern) return callApi("update_requestRelaunch", .{});
    @import("module_root").host_backend.update.relaunch_requested.store(true, .release);
}

pub fn packUpdateRowFragment(io: std.Io, allocator: std.mem.Allocator, path: []const u8) anyerror![]u8 {
    if (comptime split.call_host_extern) return callApi("packUpdate_rowFragment", .{ io, allocator, path });
    return @import("module_root").host_backend.pack_update.rowFragment(io, allocator, path);
}

pub fn packUpdateSetAuto(on: bool) void {
    if (comptime split.call_host_extern) return callApi("packUpdate_setAuto", .{on});
    @import("module_root").host_backend.pack_update.setAuto(on);
}

pub fn packUpdateConfigure(io: std.Io, on: bool, auto: bool, known: []const pack_update_types.Known) void {
    if (comptime split.call_host_extern) return callApi("packUpdate_configure", .{ io, on, auto, known });
    @import("module_root").host_backend.pack_update.configure(io, on, auto, known);
}

pub fn packUpdateCheckPack(arena: std.mem.Allocator, io: std.Io, known: []const pack_update_types.Known, path: []const u8) pack_update_types.Status {
    if (comptime split.call_host_extern) return callApi("packUpdate_checkPack", .{ arena, io, known, path });
    return @import("module_root").host_backend.pack_update.checkPack(arena, io, known, path);
}

pub fn packUpdateAutoChecksOn() bool {
    if (comptime split.call_host_extern) return callApi("packUpdate_autoChecksOn", .{});
    return @import("module_root").host_backend.pack_update.autoChecksOn();
}

pub fn packUpdateRecord(io: std.Io, path: []const u8, status: pack_update_types.Status) void {
    if (comptime split.call_host_extern) return callApi("packUpdate_record", .{ io, path, status });
    @import("module_root").host_backend.pack_update.record(io, path, status);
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
    if (comptime split.call_host_extern) {
        return callApi("loopDownload_populateLoopProps", .{ allocator, io, lp, arch, num_hidden_layers, hidden_size, model_path, from_hf_cache });
    }
    @import("module_root").host_backend.loop_download.populateLoopProps(allocator, io, lp, arch, num_hidden_layers, hidden_size, model_path, from_hf_cache);
}

pub fn loopDownloadRefreshUpstreamAll(io: std.Io) void {
    if (comptime split.call_host_extern) return callApi("loopDownload_refreshUpstreamAll", .{io});
    @import("module_root").host_backend.loop_download.refreshUpstreamAll(io);
}

pub fn completionsCompleteIds(
    allocator: std.mem.Allocator,
    lm: *model_registry.LoadedModel,
    ids: []const u32,
    max_tokens: u32,
) anyerror!generate_mod.GenerationResult {
    if (comptime split.call_host_extern) return callApi("completions_completeIds", .{ allocator, lm, ids, max_tokens });
    return @import("module_root").host_backend.completions.completeIds(allocator, lm, ids, max_tokens);
}

pub fn http_fetch(allocator: std.mem.Allocator, io: std.Io, opts: wft.FetchOptions) anyerror!wft.FetchResponse {
    if (comptime split.call_host_extern) return callHttp("fetch", .{ allocator, io, opts });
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
    if (comptime split.call_host_extern) return callHttp("streamPost", .{ allocator, io, url, body, authorization, cb });
    return @import("module_root").host_backend.http_client_bridge.streamPost(allocator, io, url, body, authorization, cb);
}

pub fn http_webGetFollow(allocator: std.mem.Allocator, io: std.Io, start_url: []const u8, max_bytes: usize) anyerror!wft.WebResult {
    if (comptime split.call_host_extern) return callHttp("webGetFollow", .{ allocator, io, start_url, max_bytes });
    return @import("module_root").host_backend.http_client_bridge.webGetFollow(allocator, io, start_url, max_bytes);
}
