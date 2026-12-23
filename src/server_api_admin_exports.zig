//! HTTP admin/WebUI/diagnostic API C-ABI exports (`sushi_server_api_admin_*`) compiled
//! exclusively inside `server_api_admin.o` (`src/server_api_admin_unit.zig`).
//!
//! Every exported signature is comptime-checked against `server_api_admin_call.Sigs`, and
//! `sushi_server_api_admin_entry` dispatches by `server_api_admin_call.sigIndex` so `src/exe.zig`
//! links `server_api_admin.o` through a single symbol while `src/engine_dylib_root.zig` omits it.
const std = @import("std");
const io_util = @import("io_util.zig");
const unit_call = @import("unit_call.zig");
const http_conn = @import("http_conn.zig");
const instr = @import("metrics.zig");
const model_discovery = @import("model_discovery.zig");
const prompt_tok_cache_mod = @import("text_chat.zig").prompt_tok_cache;
const sat = @import("server_api_types.zig");
const call = @import("server_api_admin_call.zig");
const settings_api = @import("settings_api.zig");
const models_api = @import("models_api.zig");
const webui = @import("webui.zig");
const prefix_cache_admin = @import("prefix_cache_admin.zig");
const admin_handlers = @import("server_admin_handlers.zig");

const Conn = sat.Conn;
const LoadedModel = sat.LoadedModel;

pub const fns = struct {
    pub fn webui_indexHtml() []const u8 {
        return webui.index_html;
    }

    pub fn models_handleModels(allocator: std.mem.Allocator, stream: *Conn) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return models_api.handleModels(allocator, stream);
    }

    pub fn models_handleModelsLoadPreview(allocator: std.mem.Allocator, stream: *Conn, raw_path: []const u8) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return models_api.handleModelsLoadPreview(allocator, stream, raw_path);
    }

    pub fn models_handleModelGet(allocator: std.mem.Allocator, stream: *Conn, id: []const u8) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return models_api.handleModelGet(allocator, stream, id);
    }

    pub fn models_handleModelsRescan(allocator: std.mem.Allocator, stream: *Conn) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return models_api.handleModelsRescan(allocator, stream);
    }

    pub fn models_handlePropsNoModel(allocator: std.mem.Allocator, stream: *Conn) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return models_api.handlePropsNoModel(allocator, stream);
    }

    pub fn models_handleProps(allocator: std.mem.Allocator, stream: *Conn, lm: *LoadedModel) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return models_api.handleProps(allocator, stream, lm);
    }

    pub fn settings_handleGet(allocator: std.mem.Allocator, stream: *Conn) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return settings_api.handleGet(allocator, stream);
    }

    pub fn settings_handlePost(allocator: std.mem.Allocator, stream: *Conn, body: []const u8) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return settings_api.handlePost(allocator, stream, body);
    }

    pub fn prefixCache_handleList(allocator: std.mem.Allocator, stream: *Conn) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return prefix_cache_admin.handleList(allocator, stream);
    }

    pub fn prefixCache_handleClear(allocator: std.mem.Allocator, stream: *Conn, body: []const u8) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return prefix_cache_admin.handleClear(allocator, stream, body);
    }

    pub fn metrics_handlePrometheus(
        allocator: std.mem.Allocator,
        stream: *Conn,
        prompt_stats: prompt_tok_cache_mod.StatsSnapshot,
    ) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return admin_handlers.handleMetricsPrometheus(allocator, stream, prompt_stats);
    }

    pub fn metrics_handleJson(
        allocator: std.mem.Allocator,
        stream: *Conn,
        raw_path: []const u8,
        prompt_stats: prompt_tok_cache_mod.StatsSnapshot,
        sessions: []const instr.Session,
    ) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return admin_handlers.handleMetricsJson(allocator, stream, raw_path, prompt_stats, sessions);
    }

    pub fn cacheTransfer_handle(
        allocator: std.mem.Allocator,
        stream: *Conn,
        head: *const http_conn.RequestHead,
        path: []const u8,
    ) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return admin_handlers.handleCacheTransfer(allocator, stream, head.*, path);
    }

    pub fn discovery_hfHubCacheRoot(allocator: std.mem.Allocator) anyerror!?[]u8 {
        return model_discovery.hfHubCacheRoot(allocator);
    }

    pub fn discovery_discoverModelsWithHf(
        io: std.Io,
        allocator: std.mem.Allocator,
        roots: []const []const u8,
        hf_root: ?[]const u8,
    ) anyerror!model_discovery.DiscoveryResult {
        return model_discovery.discoverModelsWithHf(io_util.local(io), allocator, roots, hf_root);
    }

    pub fn discovery_classifyModelPath(
        io: std.Io,
        allocator: std.mem.Allocator,
        abs_path: []const u8,
    ) ?model_discovery.ModelKind {
        return model_discovery.classifyModelPath(io_util.local(io), allocator, abs_path);
    }
};

fn entryByIndex(idx: u32) callconv(.c) ?unit_call.Entry {
    inline for (comptime std.meta.declarations(call.Sigs), 0..) |decl_name, i| {
        if (idx == i) return @extern(unit_call.Entry, .{ .name = "sushi_server_api_admin_" ++ decl_name });
    }
    return null;
}

pub fn exportAll() void {
    unit_call.verifySigs(call.Sigs, fns);
    unit_call.exportAll("sushi_server_api_admin_", fns);
    @export(&entryByIndex, .{ .name = "sushi_server_api_admin_entry", .visibility = .hidden });
}
