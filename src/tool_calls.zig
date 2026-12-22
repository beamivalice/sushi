//! Public facade for multi-dialect tool-call parsing, JSON/XML repair, and `tool_choice` validation.
//! Rank 6 in the `chat-parse-layer` DAG (peer of `think_tags.zig`).
const std = @import("std");
const build_options = @import("build_options");
const log = @import("log.zig");
const reply_tags = @import("reply_tags.zig");
const tool_syntax = @import("tool_syntax.zig");
const json_repair = @import("tool_calls/json_repair.zig");
const tag_dispatch = @import("tool_calls/tag_dispatch.zig");
const Dialect = tool_syntax.Dialect;
const ParsedToolCall = tool_syntax.ParsedToolCall;
const shared_cell = @import("shared_cell.zig");
const toolNameIsDeclared = tool_syntax.toolNameIsDeclared;

pub const TlsState = struct {
    /// Set around a read of the text of a generation that is still running (`reply.pendingCall`, which a stream's keepalive
    /// repeats on the growing buffer): the final read writes each `[tool-parse]` note once, so the partial one writes none.
    /// Only these notes wait; every other line a read raises still writes.
    partial_read_depth: u32 = 0,
    /// `[tool-parse]` lines this thread has written: a test holds a reply to the lines its one final read writes.
    notes_written: usize = 0,
};
pub const tls_cell = shared_cell.SharedThreadLocalOwned(.host, TlsState, "tool_calls_tls", .{});

pub const PartialRead = struct {
    pub fn begin() PartialRead {
        tls_cell.get().partial_read_depth += 1;
        return .{};
    }

    pub fn end(self: PartialRead) void {
        _ = self;
        tls_cell.get().partial_read_depth -= 1;
    }
};

pub fn notesWritten() usize {
    return tls_cell.get().notes_written;
}

/// A `[tool-parse]` line: what the parse chain did to the text it read.
pub fn note(level: log.Level, comptime fmt: []const u8, args: anytype) void {
    const tls = tls_cell.get();
    if (tls.partial_read_depth > 0) return;
    tls.notes_written += 1;
    log.atLevel(level, fmt, args);
}

fn noteLooseRepair() void {
    note(.info, "  [tool-parse] loose-repair recovered mangled tool-call JSON (raw control bytes / unescaped quotes)\n", .{});
}

fn noteUnrepairableArgs(tool_name: []const u8) void {
    note(.info, "  [tool-parse] unrepairable args for '{s}' → empty object (never ship invalid JSON)\n", .{tool_name});
}

const note_sink: json_repair.NoteSink = .{
    .on_loose_repair = noteLooseRepair,
    .on_unrepairable_args = noteUnrepairableArgs,
};

/// Parse tool calls from model output of no known dialect, its think tags read as text.
pub fn parseToolCalls(allocator: std.mem.Allocator, text: []const u8) !?[]ParsedToolCall {
    return parseToolCallsAs(.text, allocator, text, null);
}

/// Parse tool calls from model output. The served dialect is read first and the others only when it finds no call:
/// a parameter VALUE carrying another family's markup must never decide the call.
pub fn parseToolCallsAs(reading: reply_tags.Reading, allocator: std.mem.Allocator, text: []const u8, dialect: ?Dialect) !?[]ParsedToolCall {
    var open: ?[]u8 = null;
    defer if (open) |name| allocator.free(name);
    return parseToolCallsOpen(reading, allocator, text, dialect, &open);
}

/// `parseToolCallsAs`, and `open_bare`: the tool a bare unmarked JSON call names when the generation left it open (the
/// name is whole, the object or its array element never closed), owned by the caller. Bare JSON is read only when no
/// marked call is, so a marked call's text never sets it.
pub fn parseToolCallsOpen(reading: reply_tags.Reading, allocator: std.mem.Allocator, text: []const u8, dialect: ?Dialect, open_bare: *?[]u8) !?[]ParsedToolCall {
    return tag_dispatch.parseToolCallsOpen(reading, allocator, text, dialect, open_bare, note_sink);
}

pub const dropLeads = tag_dispatch.dropLeads;
pub const balancedJsonObject = json_repair.balancedJsonObject;
pub const bareJsonCallStart = json_repair.bareJsonCallStart;
pub const looseRepairContainer = json_repair.looseRepairContainer;

/// A request's `tool_choice`, read from any surface's wire shape: chat nests the
/// name under `function`, Responses and Anthropic carry it flat, Anthropic
/// spells required `any`. Anything unrecognised is `auto`.
pub const ToolChoice = union(enum) {
    auto,
    none,
    required,
    named: []const u8,

    /// The prompt-side instruction of a forced choice; null for auto and none.
    pub fn instruction(self: ToolChoice, allocator: std.mem.Allocator) !?[]u8 {
        return switch (self) {
            .auto, .none => null,
            .required => try allocator.dupe(u8, "\nYou MUST call one of the available functions. Do not respond with text."),
            .named => |name| try std.fmt.allocPrint(allocator, "\nYou MUST call the function \"{s}\". Do not respond with text.", .{name}),
        };
    }
};

pub fn parseToolChoice(value: ?std.json.Value) ToolChoice {
    const v = value orelse return .auto;
    switch (v) {
        .string => |s| {
            if (std.mem.eql(u8, s, "none")) return .none;
            if (std.mem.eql(u8, s, "required") or std.mem.eql(u8, s, "any")) return .required;
            return .auto;
        },
        .object => |obj| {
            const kind = if (obj.get("type")) |t| (if (t == .string) t.string else "") else "";
            if (std.mem.eql(u8, kind, "none")) return .none;
            if (std.mem.eql(u8, kind, "auto")) return .auto;
            if (std.mem.eql(u8, kind, "any") or std.mem.eql(u8, kind, "required")) return .required;
            const holder = if (obj.get("function")) |f| (if (f == .object) f.object else obj) else obj;
            const name = holder.get("name") orelse return .auto;
            if (name != .string or name.string.len == 0) return .auto;
            return .{ .named = name.string };
        },
        else => return .auto,
    }
}

/// Every function name the OpenAI-shaped tools array declares, in order; empty
/// when it does not parse. Strings live in `arena`.
pub fn declaredToolNames(arena: std.mem.Allocator, tools_json: []const u8) ![]const []const u8 {
    const tools = std.json.parseFromSliceLeaky(std.json.Value, arena, tools_json, .{}) catch return &.{};
    if (tools != .array) return &.{};
    var names = std.ArrayList([]const u8).empty;
    for (tools.array.items) |tool| {
        if (tool != .object) continue;
        const holder = if (tool.object.get("function")) |f| (if (f == .object) f.object else tool.object) else tool.object;
        const name = holder.get("name") orelse continue;
        if (name == .string and name.string.len > 0) try names.append(arena, name.string);
    }
    return names.toOwnedSlice(arena);
}

/// A named choice for a function the request never declared cannot be honoured.
pub fn toolChoiceNamesUndeclared(allocator: std.mem.Allocator, choice: ToolChoice, tools_json: ?[]const u8) bool {
    const name = switch (choice) {
        .named => |n| n,
        else => return false,
    };
    return !toolNameIsDeclared(allocator, tools_json orelse "[]", name);
}

pub const ToolChoiceFault = enum {
    none,
    no_tools_declared,
    undeclared_name,
};

/// Validates `choice` against whether the request declared any tools (`has_tools`) and their JSON (`tools_json`).
/// Allows `auto`/`none` even when `tools` is absent/empty; rejects `required` or `named` without tools, and
/// rejects a `named` tool missing from `tools_json`.
pub fn validateToolChoice(allocator: std.mem.Allocator, choice: ToolChoice, has_tools: bool, tools_json: ?[]const u8) ToolChoiceFault {
    if (!has_tools) {
        return switch (choice) {
            .auto, .none => .none,
            .required => .no_tools_declared,
            .named => .undeclared_name,
        };
    }
    if (toolChoiceNamesUndeclared(allocator, choice, tools_json)) return .undeclared_name;
    return .none;
}

pub const test_hooks = if (build_options.test_seams) struct {
    const xml_hermes = @import("tool_calls/xml_hermes.zig");
    pub const parseHermesToolCall = xml_hermes.parseHermesToolCall;
    pub const parseSelfClosingToolTag = xml_hermes.parseSelfClosingToolTag;
    pub const parseXmlElementToolCall = xml_hermes.parseXmlElementToolCall;
} else struct {};
