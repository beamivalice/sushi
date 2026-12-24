//! HTTP inference-API C-ABI exports (`sushi_server_api_infer_*`) compiled exclusively inside
//! `server_api_infer.o` (`src/server_api_infer_unit.zig`).
//!
//! Every exported signature is comptime-checked against `server_api_infer_call.Sigs`, and
//! `sushi_server_api_infer_entry` dispatches by `server_api_infer_call.sigIndex` so `src/exe.zig`
//! links `server_api_infer.o` through a single symbol while `src/engine_dylib_root.zig` omits it.
const std = @import("std");
const io_util = @import("io_util.zig");
const err_name = @import("err_name.zig");
const unit_call = @import("unit_call.zig");
const gemini = @import("gemini.zig");
const generate_mod = @import("generate.zig");
const scheduler_mod = @import("scheduler/state.zig");
const sat = @import("server_api_types.zig");
const call = @import("server_api_infer_call.zig");
const responses_api = @import("responses_api.zig");
const chat_completions = @import("chat_completions.zig");
const completions = @import("completions.zig");
const anthropic = @import("anthropic.zig");
const gemini_api = @import("gemini_api.zig");
const generation_stream = @import("generation_stream.zig");

const Conn = sat.Conn;
const LoadedModel = sat.LoadedModel;
const TurnModels = sat.TurnModels;

comptime {
    sat.assertIdenticalLayout(sat.TurnModels, responses_api.TurnModels);
}

pub const fns = struct {
    pub fn responses_initGlobalStore(io: std.Io, allocator: std.mem.Allocator) void {
        responses_api.initGlobalResponseStore(io_util.local(io), allocator);
    }

    pub fn responses_deinitGlobalStore() void {
        responses_api.deinitGlobalResponseStore();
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

    pub fn chat_handleCompletions(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return chat_completions.handleChatCompletions(allocator, stream, body, lm);
    }

    pub fn completions_handleCompletions(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return completions.handleCompletions(allocator, stream, body, lm);
    }

    pub fn completions_completeIds(
        allocator: std.mem.Allocator,
        lm: *LoadedModel,
        ids: []const u32,
        max_tokens: u32,
    ) anyerror!generate_mod.GenerationResult {
        return completions.completeIds(allocator, lm, ids, max_tokens);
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

    pub fn generation_sendLoadFailedResponse(allocator: std.mem.Allocator, stream: *Conn, report: *const scheduler_mod.LoadReport) anyerror!void {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        return generation_stream.sendLoadFailedResponse(allocator, stream, report);
    }

    pub fn generation_sendNamedLoadRefusal(
        allocator: std.mem.Allocator,
        stream: *Conn,
        scheduler: *scheduler_mod.Scheduler,
        id: []const u8,
        ename: []const u8,
        report: *const scheduler_mod.LoadReport,
    ) anyerror!bool {
        const guard = stream.rebindLocalIo();
        defer guard.restore();
        const err = err_name.toError(ename);
        return generation_stream.sendNamedLoadRefusal(allocator, stream, scheduler, id, err, report);
    }
};

fn entryByIndex(idx: u32) callconv(.c) ?unit_call.Entry {
    inline for (comptime std.meta.declarations(call.Sigs), 0..) |decl_name, i| {
        if (idx == i) return @extern(unit_call.Entry, .{ .name = "sushi_server_api_infer_" ++ decl_name });
    }
    return null;
}

pub fn exportAll() void {
    unit_call.verifySigs(call.Sigs, fns);
    unit_call.exportAll("sushi_server_api_infer_", fns);
    @export(&entryByIndex, .{ .name = "sushi_server_api_infer_entry", .visibility = .hidden });
}
