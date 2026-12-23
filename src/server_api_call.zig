//! Cross-unit C-ABI client for `server_api.o` (`src/server_api_unit.zig`) under `-Dunits=true`.
//!
//! Deliberately imports ONLY lightweight shared modules — NEVER `settings_api.zig`,
//! `responses_api.zig`, `models_api.zig`, `chat_completions.zig`, `anthropic.zig`,
//! `gemini_api.zig`, `webui.zig`, or `webui_generated` — so editing HTTP/WebUI handlers
//! never invalidates `host_http.o`'s Zig build cache.
//!
//! Under `-Dunits=true`, entry trampolines resolve through `sushi_link_server_api_entry`
//! (exported by `src/exe.zig` forwarding to `server_api.o`, and stubbed to return `null`
//! by `src/engine_dylib_root.zig` so `libsushi_engine.dylib` links neither `server_api.o`
//! nor `webui_assets` while still sharing the exact same `host_http.o`).
//! Every signature in `Sigs` is comptime-checked against `server_api_exports.fns` via
//! `unit_call.verifySigs`.
const std = @import("std");
const split = @import("unit_split.zig");
const unit_call = @import("unit_call.zig");
const gemini = @import("gemini.zig");
const sat = @import("server_api_types.zig");

pub const Conn = sat.Conn;
pub const LoadedModel = sat.LoadedModel;
pub const TurnModels = sat.TurnModels;

pub const Sigs = struct {
    pub const webui_indexHtml = fn () []const u8;
    pub const responses_initGlobalStore = fn (std.Io, std.mem.Allocator) void;
    pub const responses_deinitGlobalStore = fn () void;

    pub const models_handleModels = fn (std.mem.Allocator, *Conn) anyerror!void;
    pub const models_handleModelsLoadPreview = fn (std.mem.Allocator, *Conn, []const u8) anyerror!void;
    pub const models_handleModelGet = fn (std.mem.Allocator, *Conn, []const u8) anyerror!void;
    pub const models_handleModelsRescan = fn (std.mem.Allocator, *Conn) anyerror!void;
    pub const models_handlePropsNoModel = fn (std.mem.Allocator, *Conn) anyerror!void;
    pub const models_handleProps = fn (std.mem.Allocator, *Conn, *LoadedModel) anyerror!void;

    pub const responses_handleGet = fn (std.mem.Allocator, *Conn, []const u8) anyerror!void;
    pub const responses_handleDelete = fn (std.mem.Allocator, *Conn, []const u8) anyerror!void;
    pub const responses_handleCompact = fn (std.mem.Allocator, *Conn, []const u8) anyerror!void;
    pub const responses_handleWebSocket = fn (std.mem.Allocator, *Conn, []const u8, TurnModels) anyerror!void;
    pub const responses_handlePost = fn (std.mem.Allocator, *Conn, []const u8, *LoadedModel) anyerror!void;

    pub const settings_handleGet = fn (std.mem.Allocator, *Conn) anyerror!void;
    pub const settings_handlePost = fn (std.mem.Allocator, *Conn, []const u8) anyerror!void;

    pub const chat_handleCompletions = fn (std.mem.Allocator, *Conn, []const u8, *LoadedModel) anyerror!void;
    pub const anthropic_handleMessages = fn (std.mem.Allocator, *Conn, []const u8, *LoadedModel) anyerror!void;
    pub const anthropic_handleCountTokens = fn (std.mem.Allocator, *Conn, []const u8, *LoadedModel) anyerror!void;
    pub const gemini_handle = fn (std.mem.Allocator, *Conn, []const u8, []const u8, *LoadedModel, gemini.Action) anyerror!void;
};

pub fn sigIndex(comptime name: []const u8) u32 {
    inline for (comptime std.meta.declarations(Sigs), 0..) |decl_name, idx| {
        if (comptime std.mem.eql(u8, decl_name, name)) return @intCast(idx);
    }
    @compileError("server_api_call.sigIndex: unknown sig " ++ name);
}

inline fn resolveEntry(comptime name: []const u8) ?unit_call.Entry {
    const abi = struct {
        extern fn sushi_link_server_api_entry(idx: u32) callconv(.c) ?unit_call.Entry;
    };
    return abi.sushi_link_server_api_entry(comptime sigIndex(name));
}

inline fn callRequired(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    const entry = resolveEntry(name) orelse @panic("server_api unit not linked: " ++ name);
    return unit_call.callEntry(@field(Sigs, name), entry, "sushi_server_api_" ++ name, args);
}

pub fn webuiIndexHtml() []const u8 {
    if (comptime split.call_server_api_extern) return callRequired("webui_indexHtml", .{});
    return @import("module_root").server_api_backend.webui.index_html;
}

pub fn initGlobalResponseStore(io: std.Io, allocator: std.mem.Allocator) void {
    if (comptime split.call_server_api_extern) {
        // Embedded `libsushi_engine.dylib` omits `server_api.o` and opens no HTTP listener.
        const entry = resolveEntry("responses_initGlobalStore") orelse return;
        return unit_call.callEntry(Sigs.responses_initGlobalStore, entry, "sushi_server_api_responses_initGlobalStore", .{ io, allocator });
    }
    @import("module_root").server_api_backend.responses_api.initGlobalResponseStore(io, allocator);
}

pub fn deinitGlobalResponseStore() void {
    if (comptime split.call_server_api_extern) {
        const entry = resolveEntry("responses_deinitGlobalStore") orelse return;
        return unit_call.callEntry(Sigs.responses_deinitGlobalStore, entry, "sushi_server_api_responses_deinitGlobalStore", .{});
    }
    @import("module_root").server_api_backend.responses_api.deinitGlobalResponseStore();
}

pub fn handleModels(allocator: std.mem.Allocator, stream: *Conn) anyerror!void {
    if (comptime split.call_server_api_extern) return callRequired("models_handleModels", .{ allocator, stream });
    return @import("module_root").server_api_backend.models_api.handleModels(allocator, stream);
}

pub fn handleModelsLoadPreview(allocator: std.mem.Allocator, stream: *Conn, raw_path: []const u8) anyerror!void {
    if (comptime split.call_server_api_extern) return callRequired("models_handleModelsLoadPreview", .{ allocator, stream, raw_path });
    return @import("module_root").server_api_backend.models_api.handleModelsLoadPreview(allocator, stream, raw_path);
}

pub fn handleModelGet(allocator: std.mem.Allocator, stream: *Conn, id: []const u8) anyerror!void {
    if (comptime split.call_server_api_extern) return callRequired("models_handleModelGet", .{ allocator, stream, id });
    return @import("module_root").server_api_backend.models_api.handleModelGet(allocator, stream, id);
}

pub fn handleModelsRescan(allocator: std.mem.Allocator, stream: *Conn) anyerror!void {
    if (comptime split.call_server_api_extern) return callRequired("models_handleModelsRescan", .{ allocator, stream });
    return @import("module_root").server_api_backend.models_api.handleModelsRescan(allocator, stream);
}

pub fn handlePropsNoModel(allocator: std.mem.Allocator, stream: *Conn) anyerror!void {
    if (comptime split.call_server_api_extern) return callRequired("models_handlePropsNoModel", .{ allocator, stream });
    return @import("module_root").server_api_backend.models_api.handlePropsNoModel(allocator, stream);
}

pub fn handleProps(allocator: std.mem.Allocator, stream: *Conn, lm: *LoadedModel) anyerror!void {
    if (comptime split.call_server_api_extern) return callRequired("models_handleProps", .{ allocator, stream, lm });
    return @import("module_root").server_api_backend.models_api.handleProps(allocator, stream, lm);
}

pub fn handleResponsesGet(allocator: std.mem.Allocator, stream: *Conn, id: []const u8) anyerror!void {
    if (comptime split.call_server_api_extern) return callRequired("responses_handleGet", .{ allocator, stream, id });
    return @import("module_root").server_api_backend.responses_api.handleResponsesGet(allocator, stream, id);
}

pub fn handleResponsesDelete(allocator: std.mem.Allocator, stream: *Conn, id: []const u8) anyerror!void {
    if (comptime split.call_server_api_extern) return callRequired("responses_handleDelete", .{ allocator, stream, id });
    return @import("module_root").server_api_backend.responses_api.handleResponsesDelete(allocator, stream, id);
}

pub fn handleResponsesCompact(allocator: std.mem.Allocator, stream: *Conn, body: []const u8) anyerror!void {
    if (comptime split.call_server_api_extern) return callRequired("responses_handleCompact", .{ allocator, stream, body });
    return @import("module_root").server_api_backend.responses_api.handleResponsesCompact(allocator, stream, body);
}

pub fn handleResponsesWebSocket(allocator: std.mem.Allocator, stream: *Conn, headers: []const u8, models: TurnModels) anyerror!void {
    if (comptime split.call_server_api_extern) return callRequired("responses_handleWebSocket", .{ allocator, stream, headers, models });
    return @import("module_root").server_api_backend.responses_api.handleResponsesWebSocket(allocator, stream, headers, models);
}

pub fn handleResponses(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel) anyerror!void {
    if (comptime split.call_server_api_extern) return callRequired("responses_handlePost", .{ allocator, stream, body, lm });
    return @import("module_root").server_api_backend.responses_api.handleResponses(allocator, stream, body, lm, .{});
}

pub fn handleSettingsGet(allocator: std.mem.Allocator, stream: *Conn) anyerror!void {
    if (comptime split.call_server_api_extern) return callRequired("settings_handleGet", .{ allocator, stream });
    return @import("module_root").server_api_backend.settings_api.handleGet(allocator, stream);
}

pub fn handleSettingsPost(allocator: std.mem.Allocator, stream: *Conn, body: []const u8) anyerror!void {
    if (comptime split.call_server_api_extern) return callRequired("settings_handlePost", .{ allocator, stream, body });
    return @import("module_root").server_api_backend.settings_api.handlePost(allocator, stream, body);
}

pub fn handleChatCompletions(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel) anyerror!void {
    if (comptime split.call_server_api_extern) return callRequired("chat_handleCompletions", .{ allocator, stream, body, lm });
    return @import("module_root").server_api_backend.chat_completions.handleChatCompletions(allocator, stream, body, lm);
}

pub fn handleAnthropicMessages(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel) anyerror!void {
    if (comptime split.call_server_api_extern) return callRequired("anthropic_handleMessages", .{ allocator, stream, body, lm });
    return @import("module_root").server_api_backend.anthropic.handleAnthropicMessages(allocator, stream, body, lm);
}

pub fn handleAnthropicCountTokens(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel) anyerror!void {
    if (comptime split.call_server_api_extern) return callRequired("anthropic_handleCountTokens", .{ allocator, stream, body, lm });
    return @import("module_root").server_api_backend.anthropic.handleAnthropicCountTokens(allocator, stream, body, lm);
}

pub fn handleGemini(
    allocator: std.mem.Allocator,
    stream: *Conn,
    raw_path: []const u8,
    body: []const u8,
    lm: *LoadedModel,
    action: gemini.Action,
) anyerror!void {
    if (comptime split.call_server_api_extern) return callRequired("gemini_handle", .{ allocator, stream, raw_path, body, lm, action });
    return @import("module_root").server_api_backend.gemini_api.handleGemini(allocator, stream, raw_path, body, lm, action);
}
