//! Cross-unit C-ABI client for `server_api_infer.o` (`src/server_api_infer_unit.zig`)
//! under `-Dunits=true`.
//!
//! Deliberately imports ONLY lightweight shared modules — NEVER `responses_api.zig`,
//! `chat_completions.zig`, `completions.zig`, `anthropic.zig`, `gemini_api.zig`,
//! `generation_stream.zig`, `stream_pump.zig`, `request_ingress.zig`, or `request_fields.zig` —
//! so editing inference API surfaces never invalidates `host_http.o` or `server_api_admin.o`.
//!
//! Under `-Dunits=true`, entry trampolines resolve through `sushi_link_server_api_infer_entry`
//! (exported by `src/exe.zig` forwarding to `server_api_infer.o`, and stubbed to return `null`
//! by `src/engine_dylib_root.zig` so `libsushi_engine.dylib` omits `server_api_infer.o`).
//! Every signature in `Sigs` is comptime-checked against `server_api_infer_exports.fns` via
//! `unit_call.verifySigs`.
const std = @import("std");
const split = @import("unit_split.zig");
const unit_call = @import("unit_call.zig");
const err_name = @import("err_name.zig");
const gemini = @import("gemini.zig");
const generate_mod = @import("generate.zig");
const scheduler_mod = @import("scheduler/state.zig");
const sat = @import("server_api_types.zig");

pub const Conn = sat.Conn;
pub const LoadedModel = sat.LoadedModel;
pub const TurnModels = sat.TurnModels;

pub const Sigs = struct {
    pub const responses_initGlobalStore = fn (std.Io, std.mem.Allocator) void;
    pub const responses_deinitGlobalStore = fn () void;

    pub const responses_handleGet = fn (std.mem.Allocator, *Conn, []const u8) anyerror!void;
    pub const responses_handleDelete = fn (std.mem.Allocator, *Conn, []const u8) anyerror!void;
    pub const responses_handleCompact = fn (std.mem.Allocator, *Conn, []const u8) anyerror!void;
    pub const responses_handleWebSocket = fn (std.mem.Allocator, *Conn, []const u8, TurnModels) anyerror!void;
    pub const responses_handlePost = fn (std.mem.Allocator, *Conn, []const u8, *LoadedModel) anyerror!void;

    pub const chat_handleCompletions = fn (std.mem.Allocator, *Conn, []const u8, *LoadedModel) anyerror!void;
    pub const completions_handleCompletions = fn (std.mem.Allocator, *Conn, []const u8, *LoadedModel) anyerror!void;
    pub const completions_completeIds = fn (std.mem.Allocator, *LoadedModel, []const u32, u32) anyerror!generate_mod.GenerationResult;
    pub const anthropic_handleMessages = fn (std.mem.Allocator, *Conn, []const u8, *LoadedModel) anyerror!void;
    pub const anthropic_handleCountTokens = fn (std.mem.Allocator, *Conn, []const u8, *LoadedModel) anyerror!void;
    pub const gemini_handle = fn (std.mem.Allocator, *Conn, []const u8, []const u8, *LoadedModel, gemini.Action) anyerror!void;

    pub const generation_sendLoadFailedResponse = fn (std.mem.Allocator, *Conn, *const scheduler_mod.LoadReport) anyerror!void;
    pub const generation_sendNamedLoadRefusal = fn (std.mem.Allocator, *Conn, *scheduler_mod.Scheduler, []const u8, []const u8, *const scheduler_mod.LoadReport) anyerror!bool;
};

pub fn sigIndex(comptime name: []const u8) u32 {
    inline for (comptime std.meta.declarations(Sigs), 0..) |decl_name, idx| {
        if (comptime std.mem.eql(u8, decl_name, name)) return @intCast(idx);
    }
    @compileError("server_api_infer_call.sigIndex: unknown sig " ++ name);
}

inline fn resolveEntry(comptime name: []const u8) ?unit_call.Entry {
    const abi = struct {
        extern fn sushi_link_server_api_infer_entry(idx: u32) callconv(.c) ?unit_call.Entry;
    };
    return abi.sushi_link_server_api_infer_entry(comptime sigIndex(name));
}

inline fn callRequired(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    const entry = resolveEntry(name) orelse @panic("server_api_infer unit not linked: " ++ name);
    return unit_call.callEntry(@field(Sigs, name), entry, "sushi_server_api_infer_" ++ name, args);
}

pub fn initGlobalResponseStore(io: std.Io, allocator: std.mem.Allocator) void {
    if (comptime split.call_server_api_infer_extern) {
        // Embedded `libsushi_engine.dylib` omits `server_api_infer.o` and opens no HTTP listener.
        const entry = resolveEntry("responses_initGlobalStore") orelse return;
        return unit_call.callEntry(Sigs.responses_initGlobalStore, entry, "sushi_server_api_infer_responses_initGlobalStore", .{ io, allocator });
    }
    @import("module_root").server_api_infer_backend.responses_api.initGlobalResponseStore(io, allocator);
}

pub fn deinitGlobalResponseStore() void {
    if (comptime split.call_server_api_infer_extern) {
        const entry = resolveEntry("responses_deinitGlobalStore") orelse return;
        return unit_call.callEntry(Sigs.responses_deinitGlobalStore, entry, "sushi_server_api_infer_responses_deinitGlobalStore", .{});
    }
    @import("module_root").server_api_infer_backend.responses_api.deinitGlobalResponseStore();
}

pub fn handleResponsesGet(allocator: std.mem.Allocator, stream: *Conn, id: []const u8) anyerror!void {
    if (comptime split.call_server_api_infer_extern) return callRequired("responses_handleGet", .{ allocator, stream, id });
    return @import("module_root").server_api_infer_backend.responses_api.handleResponsesGet(allocator, stream, id);
}

pub fn handleResponsesDelete(allocator: std.mem.Allocator, stream: *Conn, id: []const u8) anyerror!void {
    if (comptime split.call_server_api_infer_extern) return callRequired("responses_handleDelete", .{ allocator, stream, id });
    return @import("module_root").server_api_infer_backend.responses_api.handleResponsesDelete(allocator, stream, id);
}

pub fn handleResponsesCompact(allocator: std.mem.Allocator, stream: *Conn, body: []const u8) anyerror!void {
    if (comptime split.call_server_api_infer_extern) return callRequired("responses_handleCompact", .{ allocator, stream, body });
    return @import("module_root").server_api_infer_backend.responses_api.handleResponsesCompact(allocator, stream, body);
}

pub fn handleResponsesWebSocket(allocator: std.mem.Allocator, stream: *Conn, headers: []const u8, models: TurnModels) anyerror!void {
    if (comptime split.call_server_api_infer_extern) return callRequired("responses_handleWebSocket", .{ allocator, stream, headers, models });
    return @import("module_root").server_api_infer_backend.responses_api.handleResponsesWebSocket(allocator, stream, headers, models);
}

pub fn handleResponses(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel) anyerror!void {
    if (comptime split.call_server_api_infer_extern) return callRequired("responses_handlePost", .{ allocator, stream, body, lm });
    return @import("module_root").server_api_infer_backend.responses_api.handleResponses(allocator, stream, body, lm, .{});
}

pub fn handleChatCompletions(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel) anyerror!void {
    if (comptime split.call_server_api_infer_extern) return callRequired("chat_handleCompletions", .{ allocator, stream, body, lm });
    return @import("module_root").server_api_infer_backend.chat_completions.handleChatCompletions(allocator, stream, body, lm);
}

pub fn handleCompletions(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel) anyerror!void {
    if (comptime split.call_server_api_infer_extern) return callRequired("completions_handleCompletions", .{ allocator, stream, body, lm });
    return @import("module_root").server_api_infer_backend.completions.handleCompletions(allocator, stream, body, lm);
}

pub fn completeIds(
    allocator: std.mem.Allocator,
    lm: *LoadedModel,
    ids: []const u32,
    max_tokens: u32,
) anyerror!generate_mod.GenerationResult {
    if (comptime split.call_server_api_infer_extern) return callRequired("completions_completeIds", .{ allocator, lm, ids, max_tokens });
    return @import("module_root").server_api_infer_backend.completions.completeIds(allocator, lm, ids, max_tokens);
}

pub fn handleAnthropicMessages(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel) anyerror!void {
    if (comptime split.call_server_api_infer_extern) return callRequired("anthropic_handleMessages", .{ allocator, stream, body, lm });
    return @import("module_root").server_api_infer_backend.anthropic.handleAnthropicMessages(allocator, stream, body, lm);
}

pub fn handleAnthropicCountTokens(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel) anyerror!void {
    if (comptime split.call_server_api_infer_extern) return callRequired("anthropic_handleCountTokens", .{ allocator, stream, body, lm });
    return @import("module_root").server_api_infer_backend.anthropic.handleAnthropicCountTokens(allocator, stream, body, lm);
}

pub fn handleGemini(
    allocator: std.mem.Allocator,
    stream: *Conn,
    raw_path: []const u8,
    body: []const u8,
    lm: *LoadedModel,
    action: gemini.Action,
) anyerror!void {
    if (comptime split.call_server_api_infer_extern) return callRequired("gemini_handle", .{ allocator, stream, raw_path, body, lm, action });
    return @import("module_root").server_api_infer_backend.gemini_api.handleGemini(allocator, stream, raw_path, body, lm, action);
}

pub fn sendLoadFailedResponse(allocator: std.mem.Allocator, stream: *Conn, report: *const scheduler_mod.LoadReport) anyerror!void {
    if (comptime split.call_server_api_infer_extern) return callRequired("generation_sendLoadFailedResponse", .{ allocator, stream, report });
    return @import("module_root").server_api_infer_backend.generation_stream.sendLoadFailedResponse(allocator, stream, report);
}

pub fn sendNamedLoadRefusal(
    allocator: std.mem.Allocator,
    stream: *Conn,
    scheduler: *scheduler_mod.Scheduler,
    id: []const u8,
    err: anyerror,
    report: *const scheduler_mod.LoadReport,
) anyerror!bool {
    if (comptime split.call_server_api_infer_extern) {
        return callRequired("generation_sendNamedLoadRefusal", .{ allocator, stream, scheduler, id, err_name.format(err), report });
    }
    return @import("module_root").server_api_infer_backend.generation_stream.sendNamedLoadRefusal(allocator, stream, scheduler, id, err, report);
}
