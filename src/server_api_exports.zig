//! HTTP/WebUI API C-ABI exports (`sushi_server_api_*`) compiled exclusively inside
//! `server_api.o` (`src/server_api_unit.zig`).
//!
//! Every exported signature is comptime-checked against `server_api_call.Sigs`, and
//! `sushi_server_api_entry` dispatches by `server_api_call.sigIndex` so `src/exe.zig`
//! links `server_api.o` through a single symbol while `src/engine_dylib_root.zig` omits it.
const std = @import("std");
const io_util = @import("io_util.zig");
const unit_call = @import("unit_call.zig");
const gemini = @import("gemini.zig");
const sat = @import("server_api_types.zig");
const server_api_call = @import("server_api_call.zig");
const settings_api = @import("settings_api.zig");
const responses_api = @import("responses_api.zig");
const models_api = @import("models_api.zig");
const chat_completions = @import("chat_completions.zig");
const anthropic = @import("anthropic.zig");
const gemini_api = @import("gemini_api.zig");
const webui = @import("webui.zig");

const Conn = sat.Conn;
const LoadedModel = sat.LoadedModel;
const TurnModels = sat.TurnModels;

comptime {
    sat.assertIdenticalLayout(sat.TurnModels, responses_api.TurnModels);
}

pub const fns = struct {
    pub fn webui_indexHtml() []const u8 {
        return webui.index_html;
    }

    pub fn responses_initGlobalStore(io: std.Io, allocator: std.mem.Allocator) void {
        responses_api.initGlobalResponseStore(io_util.local(io), allocator);
    }

    pub fn responses_deinitGlobalStore() void {
        responses_api.deinitGlobalResponseStore();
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

    pub fn responses_handleGet(allocator: std.mem.Allocator, stream: *Conn, id: []const u8) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return responses_api.handleResponsesGet(allocator, stream, id);
    }

    pub fn responses_handleDelete(allocator: std.mem.Allocator, stream: *Conn, id: []const u8) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return responses_api.handleResponsesDelete(allocator, stream, id);
    }

    pub fn responses_handleCompact(allocator: std.mem.Allocator, stream: *Conn, body: []const u8) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return responses_api.handleResponsesCompact(allocator, stream, body);
    }

    pub fn responses_handleWebSocket(allocator: std.mem.Allocator, stream: *Conn, headers: []const u8, models: TurnModels) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return responses_api.handleResponsesWebSocket(allocator, stream, headers, models);
    }

    pub fn responses_handlePost(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return responses_api.handleResponses(allocator, stream, body, lm, .{});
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

    pub fn chat_handleCompletions(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return chat_completions.handleChatCompletions(allocator, stream, body, lm);
    }

    pub fn anthropic_handleMessages(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return anthropic.handleAnthropicMessages(allocator, stream, body, lm);
    }

    pub fn anthropic_handleCountTokens(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return anthropic.handleAnthropicCountTokens(allocator, stream, body, lm);
    }

    pub fn gemini_handle(
        allocator: std.mem.Allocator,
        stream: *Conn,
        raw_path: []const u8,
        body: []const u8,
        lm: *LoadedModel,
        action: gemini.Action,
    ) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return gemini_api.handleGemini(allocator, stream, raw_path, body, lm, action);
    }
};

fn entryByIndex(idx: u32) callconv(.c) ?unit_call.Entry {
    inline for (comptime std.meta.declarations(server_api_call.Sigs), 0..) |decl_name, i| {
        if (idx == i) return @extern(unit_call.Entry, .{ .name = "sushi_server_api_" ++ decl_name });
    }
    return null;
}

pub fn exportAll() void {
    unit_call.verifySigs(server_api_call.Sigs, fns);
    unit_call.exportAll("sushi_server_api_", fns);
    @export(&entryByIndex, .{ .name = "sushi_server_api_entry", .visibility = .hidden });
}
