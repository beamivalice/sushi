//! Host reverse-hook (`sushi_host_api_*`) and HTTP-client bridge (`sushi_host_http_*`)
//! C-ABI exports compiled exclusively inside `host_http.o` (`src/host_http_unit.zig`) for
//! consumption by `server_api.o` and `host_cli_ops.o`.
//!
//! Every exported signature is comptime-checked against `host_http_call.ApiSigs` and
//! `host_http_call.HttpSigs`.
const std = @import("std");
const io_util = @import("io_util.zig");
const unit_call = @import("unit_call.zig");
const loop_spec = @import("loop_spec.zig");
const pack_update_types = @import("pack_update_types.zig");
const wft = @import("web_fetch_types.zig");
const model_registry = @import("model_registry.zig");
const generate_mod = @import("generate.zig");
const host_http_call = @import("host_http_call.zig");
const update_mod = @import("update.zig");
const pack_update = @import("pack_update.zig");
const loop_download = @import("loop_download.zig");
const completions = @import("completions.zig");
const http_client_bridge = @import("http_client_bridge.zig");

pub const api_fns = struct {
    pub fn update_propsJson(allocator: std.mem.Allocator) anyerror![]u8 {
        return update_mod.propsJson(allocator);
    }

    pub fn update_setAutoCheck(on: bool) void {
        update_mod.setAutoCheck(on);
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

    pub fn packUpdate_rowFragment(io: std.Io, allocator: std.mem.Allocator, path: []const u8) anyerror![]u8 {
        return pack_update.rowFragment(io_util.local(io), allocator, path);
    }

    pub fn packUpdate_setAuto(on: bool) void {
        pack_update.setAuto(on);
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

    pub fn completions_completeIds(
        allocator: std.mem.Allocator,
        lm: *model_registry.LoadedModel,
        ids: []const u32,
        max_tokens: u32,
    ) anyerror!generate_mod.GenerationResult {
        return completions.completeIds(allocator, lm, ids, max_tokens);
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

pub fn exportAll() void {
    unit_call.verifySigs(host_http_call.ApiSigs, api_fns);
    unit_call.exportAll("sushi_host_api_", api_fns);
    unit_call.verifySigs(host_http_call.HttpSigs, http_fns);
    unit_call.exportAll("sushi_host_http_", http_fns);
}
