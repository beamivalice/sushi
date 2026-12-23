//! Cross-unit C-ABI client for `server_api_admin.o` (`src/server_api_admin_unit.zig`)
//! under `-Dunits=true`.
//!
//! Deliberately imports ONLY lightweight shared modules — NEVER `settings_api.zig`,
//! `models_api.zig`, `webui.zig`, `webui_generated`, `prefix_cache_admin.zig`,
//! `server_admin_handlers.zig`, or `cache_rdma.zig` — so editing admin/WebUI/discovery
//! handlers never invalidates `host_http.o` or `server_api_infer.o`.
//!
//! Under `-Dunits=true`, entry trampolines resolve through `sushi_link_server_api_admin_entry`
//! (exported by `src/exe.zig` forwarding to `server_api_admin.o`, and stubbed to return `null`
//! by `src/engine_dylib_root.zig` so `libsushi_engine.dylib` links neither `server_api_admin.o`
//! nor `webui_assets`).
//! Every signature in `Sigs` is comptime-checked against `server_api_admin_exports.fns` via
//! `unit_call.verifySigs`.
const std = @import("std");
const split = @import("unit_split.zig");
const unit_call = @import("unit_call.zig");
const http_conn = @import("http_conn.zig");
const instr = @import("metrics.zig");
const model_discovery = @import("model_discovery.zig");
const prompt_tok_cache_mod = @import("text_chat.zig").prompt_tok_cache;
const sat = @import("server_api_types.zig");

pub const Conn = sat.Conn;
pub const LoadedModel = sat.LoadedModel;

pub const Sigs = struct {
    pub const webui_indexHtml = fn () []const u8;

    pub const models_handleModels = fn (std.mem.Allocator, *Conn) anyerror!void;
    pub const models_handleModelsLoadPreview = fn (std.mem.Allocator, *Conn, []const u8) anyerror!void;
    pub const models_handleModelGet = fn (std.mem.Allocator, *Conn, []const u8) anyerror!void;
    pub const models_handleModelsRescan = fn (std.mem.Allocator, *Conn) anyerror!void;
    pub const models_handlePropsNoModel = fn (std.mem.Allocator, *Conn) anyerror!void;
    pub const models_handleProps = fn (std.mem.Allocator, *Conn, *LoadedModel) anyerror!void;

    pub const settings_handleGet = fn (std.mem.Allocator, *Conn) anyerror!void;
    pub const settings_handlePost = fn (std.mem.Allocator, *Conn, []const u8) anyerror!void;

    pub const prefixCache_handleList = fn (std.mem.Allocator, *Conn) anyerror!void;
    pub const prefixCache_handleClear = fn (std.mem.Allocator, *Conn, []const u8) anyerror!void;

    pub const metrics_handlePrometheus = fn (std.mem.Allocator, *Conn, prompt_tok_cache_mod.StatsSnapshot) anyerror!void;
    pub const metrics_handleJson = fn (std.mem.Allocator, *Conn, []const u8, prompt_tok_cache_mod.StatsSnapshot, []const instr.Session) anyerror!void;
    pub const cacheTransfer_handle = fn (std.mem.Allocator, *Conn, *const http_conn.RequestHead, []const u8) anyerror!void;

    pub const discovery_hfHubCacheRoot = fn (std.mem.Allocator) anyerror!?[]u8;
    pub const discovery_discoverModelsWithHf = fn (std.Io, std.mem.Allocator, []const []const u8, ?[]const u8) anyerror!model_discovery.DiscoveryResult;
    pub const discovery_classifyModelPath = fn (std.Io, std.mem.Allocator, []const u8) ?model_discovery.ModelKind;
};

pub fn sigIndex(comptime name: []const u8) u32 {
    inline for (comptime std.meta.declarations(Sigs), 0..) |decl_name, idx| {
        if (comptime std.mem.eql(u8, decl_name, name)) return @intCast(idx);
    }
    @compileError("server_api_admin_call.sigIndex: unknown sig " ++ name);
}

inline fn resolveEntry(comptime name: []const u8) ?unit_call.Entry {
    const abi = struct {
        extern fn sushi_link_server_api_admin_entry(idx: u32) callconv(.c) ?unit_call.Entry;
    };
    return abi.sushi_link_server_api_admin_entry(comptime sigIndex(name));
}

inline fn callRequired(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    const entry = resolveEntry(name) orelse @panic("server_api_admin unit not linked: " ++ name);
    return unit_call.callEntry(@field(Sigs, name), entry, "sushi_server_api_admin_" ++ name, args);
}

pub fn webuiIndexHtml() []const u8 {
    if (comptime split.call_server_api_admin_extern) return callRequired("webui_indexHtml", .{});
    return @import("module_root").server_api_admin_backend.webui.index_html;
}

pub fn handleModels(allocator: std.mem.Allocator, stream: *Conn) anyerror!void {
    if (comptime split.call_server_api_admin_extern) return callRequired("models_handleModels", .{ allocator, stream });
    return @import("module_root").server_api_admin_backend.models_api.handleModels(allocator, stream);
}

pub fn handleModelsLoadPreview(allocator: std.mem.Allocator, stream: *Conn, raw_path: []const u8) anyerror!void {
    if (comptime split.call_server_api_admin_extern) return callRequired("models_handleModelsLoadPreview", .{ allocator, stream, raw_path });
    return @import("module_root").server_api_admin_backend.models_api.handleModelsLoadPreview(allocator, stream, raw_path);
}

pub fn handleModelGet(allocator: std.mem.Allocator, stream: *Conn, id: []const u8) anyerror!void {
    if (comptime split.call_server_api_admin_extern) return callRequired("models_handleModelGet", .{ allocator, stream, id });
    return @import("module_root").server_api_admin_backend.models_api.handleModelGet(allocator, stream, id);
}

pub fn handleModelsRescan(allocator: std.mem.Allocator, stream: *Conn) anyerror!void {
    if (comptime split.call_server_api_admin_extern) return callRequired("models_handleModelsRescan", .{ allocator, stream });
    return @import("module_root").server_api_admin_backend.models_api.handleModelsRescan(allocator, stream);
}

pub fn handlePropsNoModel(allocator: std.mem.Allocator, stream: *Conn) anyerror!void {
    if (comptime split.call_server_api_admin_extern) return callRequired("models_handlePropsNoModel", .{ allocator, stream });
    return @import("module_root").server_api_admin_backend.models_api.handlePropsNoModel(allocator, stream);
}

pub fn handleProps(allocator: std.mem.Allocator, stream: *Conn, lm: *LoadedModel) anyerror!void {
    if (comptime split.call_server_api_admin_extern) return callRequired("models_handleProps", .{ allocator, stream, lm });
    return @import("module_root").server_api_admin_backend.models_api.handleProps(allocator, stream, lm);
}

pub fn handleSettingsGet(allocator: std.mem.Allocator, stream: *Conn) anyerror!void {
    if (comptime split.call_server_api_admin_extern) return callRequired("settings_handleGet", .{ allocator, stream });
    return @import("module_root").server_api_admin_backend.settings_api.handleGet(allocator, stream);
}

pub fn handleSettingsPost(allocator: std.mem.Allocator, stream: *Conn, body: []const u8) anyerror!void {
    if (comptime split.call_server_api_admin_extern) return callRequired("settings_handlePost", .{ allocator, stream, body });
    return @import("module_root").server_api_admin_backend.settings_api.handlePost(allocator, stream, body);
}

pub fn handlePrefixCacheList(allocator: std.mem.Allocator, stream: *Conn) anyerror!void {
    if (comptime split.call_server_api_admin_extern) return callRequired("prefixCache_handleList", .{ allocator, stream });
    return @import("module_root").server_api_admin_backend.prefix_cache_admin.handleList(allocator, stream);
}

pub fn handlePrefixCacheClear(allocator: std.mem.Allocator, stream: *Conn, body: []const u8) anyerror!void {
    if (comptime split.call_server_api_admin_extern) return callRequired("prefixCache_handleClear", .{ allocator, stream, body });
    return @import("module_root").server_api_admin_backend.prefix_cache_admin.handleClear(allocator, stream, body);
}

pub fn handleMetricsPrometheus(
    allocator: std.mem.Allocator,
    stream: *Conn,
    prompt_stats: prompt_tok_cache_mod.StatsSnapshot,
) anyerror!void {
    if (comptime split.call_server_api_admin_extern) return callRequired("metrics_handlePrometheus", .{ allocator, stream, prompt_stats });
    return @import("module_root").server_api_admin_backend.admin_handlers.handleMetricsPrometheus(allocator, stream, prompt_stats);
}

pub fn handleMetricsJson(
    allocator: std.mem.Allocator,
    stream: *Conn,
    raw_path: []const u8,
    prompt_stats: prompt_tok_cache_mod.StatsSnapshot,
    sessions: []const instr.Session,
) anyerror!void {
    if (comptime split.call_server_api_admin_extern) return callRequired("metrics_handleJson", .{ allocator, stream, raw_path, prompt_stats, sessions });
    return @import("module_root").server_api_admin_backend.admin_handlers.handleMetricsJson(allocator, stream, raw_path, prompt_stats, sessions);
}

pub fn handleCacheTransfer(
    allocator: std.mem.Allocator,
    stream: *Conn,
    head: *const http_conn.RequestHead,
    path: []const u8,
) anyerror!void {
    if (comptime split.call_server_api_admin_extern) return callRequired("cacheTransfer_handle", .{ allocator, stream, head, path });
    return @import("module_root").server_api_admin_backend.admin_handlers.handleCacheTransfer(allocator, stream, head.*, path);
}

pub fn discoveryHfHubCacheRoot(allocator: std.mem.Allocator) anyerror!?[]u8 {
    if (comptime split.call_server_api_admin_extern) {
        const entry = resolveEntry("discovery_hfHubCacheRoot") orelse return null;
        return unit_call.callEntry(Sigs.discovery_hfHubCacheRoot, entry, "sushi_server_api_admin_discovery_hfHubCacheRoot", .{allocator});
    }
    return @import("module_root").server_api_admin_backend.model_discovery.hfHubCacheRoot(allocator);
}

pub fn discoveryDiscoverModelsWithHf(
    io: std.Io,
    allocator: std.mem.Allocator,
    roots: []const []const u8,
    hf_root: ?[]const u8,
) anyerror!?model_discovery.DiscoveryResult {
    if (comptime split.call_server_api_admin_extern) {
        const entry = resolveEntry("discovery_discoverModelsWithHf") orelse return null;
        return try unit_call.callEntry(Sigs.discovery_discoverModelsWithHf, entry, "sushi_server_api_admin_discovery_discoverModelsWithHf", .{ io, allocator, roots, hf_root });
    }
    return try @import("module_root").server_api_admin_backend.model_discovery.discoverModelsWithHf(io, allocator, roots, hf_root);
}

pub fn discoveryClassifyModelPath(
    io: std.Io,
    allocator: std.mem.Allocator,
    abs_path: []const u8,
) ?model_discovery.ModelKind {
    if (comptime split.call_server_api_admin_extern) {
        const entry = resolveEntry("discovery_classifyModelPath") orelse return null;
        return unit_call.callEntry(Sigs.discovery_classifyModelPath, entry, "sushi_server_api_admin_discovery_classifyModelPath", .{ io, allocator, abs_path });
    }
    return @import("module_root").server_api_admin_backend.model_discovery.classifyModelPath(io, allocator, abs_path);
}
