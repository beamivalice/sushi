//! OpenAI Responses API helpers.
//!
//! Pure data-handling for `POST /v1/responses` — input-item parsing, tool-shape
//! translation, output-item JSON builders, and the in-memory response store.
//! HTTP plumbing and generation orchestration live in `server.zig`.

const arch_fx = @import("arch_fixtures_test.zig");
const std = @import("std");
const request_fields = @import("request_fields.zig");
const request_parse = @import("request_parse.zig");
const json_text = @import("text/json_text.zig");
const chat_mod = @import("text_chat.zig").chat;
const request_arm = @import("request_arm.zig");
const expectError = @import("test_expect.zig").expectError;

// ─── ID generation ────────────────────────────────────────────────────────

pub const MAX_INPUT_ITEMS: usize = request_parse.MAX_INPUT_ITEMS;

/// Generate an unpredictable 128-bit CSPRNG hex identifier (`<prefix>_<32 lowercase hex>`).
pub fn makeId(io: std.Io, allocator: std.mem.Allocator, prefix: []const u8) ![]u8 {
    var bytes: [16]u8 = undefined;
    io.random(&bytes);
    const hex = std.fmt.bytesToHex(bytes, .lower);
    return std.fmt.allocPrint(allocator, "{s}_{s}", .{ prefix, hex });
}

// ─── reasoning effort ────────────────────────────────────────────────────

pub const ReasoningConfig = struct {
    enable: bool,
    budget: i32,
    /// The client's raw `reasoning.effort` string, borrowed from the parsed
    /// request JSON — DeepSeek templates map it into the render
    /// (`chat.dsv41EffortFor`); null when the request didn't send one.
    effort: ?[]const u8 = null,
};

/// Map `reasoning` (`{effort?, enabled?}`) → (enable_thinking, reasoning_budget).
/// `enabled: false` or `effort: "none"|"off"` is an explicit off, matching the chat and Anthropic surfaces;
/// `null` / non-object → thinking disabled, budget unchanged.
pub fn parseReasoning(reasoning_val: ?std.json.Value) ReasoningConfig {
    const v = reasoning_val orelse return .{ .enable = false, .budget = -1 };
    if (v != .object) return .{ .enable = false, .budget = -1 };
    if (v.object.get("enabled")) |en| switch (en) {
        .bool => |b| if (!b) return .{ .enable = false, .budget = -1 },
        else => {},
    };
    const effort_val = v.object.get("effort") orelse return .{ .enable = true, .budget = -1 };
    if (effort_val != .string) return .{ .enable = true, .budget = -1 };
    const word = effort_val.string;
    if (std.mem.eql(u8, word, "none") or std.mem.eql(u8, word, "off")) return .{ .enable = false, .budget = -1, .effort = word };
    return .{ .enable = true, .budget = effortBudget(word), .effort = word };
}

/// Effort → thinking-budget mapping shared by the Responses `reasoning.effort`
/// object and the chat-completions `reasoning_effort` string. Unknown efforts
/// (model-dependent spec values like "xhigh") are uncapped (-1).
pub fn effortBudget(effort: []const u8) i32 {
    if (std.mem.eql(u8, effort, "minimal")) return 1024;
    if (std.mem.eql(u8, effort, "low")) return 2048;
    if (std.mem.eql(u8, effort, "medium")) return 8192;
    return -1;
}

// ─── text.format → schema constraint ──────────────────────────────────────

pub const TextFormat = struct {
    /// "text" | "json_object" | "json_schema"
    kind: []const u8,
    /// When kind == "json_schema": the schema value to enforce.
    schema_value: ?std.json.Value,
    /// The object that holds `schema` (and `strict`) on the wire.
    holder: ?std.json.ObjectMap = null,
};

/// Decode the `text` field of a Responses request. Accepts both shapes:
///   • flat (current OpenAI Responses spec):
///       text.format = {type, name, schema, strict}
///   • nested (chat-completions-style, used by some clients/benches):
///       text.format = {type, json_schema: {name, schema, strict}}
/// Returns text-format ("text" by default) and the schema value to enforce.
pub fn parseTextFormat(text_val: ?std.json.Value) TextFormat {
    const v = text_val orelse return .{ .kind = "text", .schema_value = null };
    if (v != .object) return .{ .kind = "text", .schema_value = null };
    const fmt_val = v.object.get("format") orelse return .{ .kind = "text", .schema_value = null };
    if (fmt_val != .object) return .{ .kind = "text", .schema_value = null };
    const t_val = fmt_val.object.get("type") orelse return .{ .kind = "text", .schema_value = null };
    const t = if (t_val == .string) t_val.string else "text";
    // Only a json_schema format carries a schema: one beside another type is not enforced.
    if (!std.mem.eql(u8, t, "json_schema")) return .{ .kind = t, .schema_value = null };
    // Prefer flat `schema`; fall back to nested `json_schema.schema`.
    var schema = fmt_val.object.get("schema");
    var holder = fmt_val.object;
    if (schema == null) {
        if (fmt_val.object.get("json_schema")) |js| if (js == .object) {
            schema = js.object.get("schema");
            holder = js.object;
        };
    }
    return .{ .kind = t, .schema_value = schema, .holder = holder };
}

/// Decode a chat-completions-style `response_format` field as an alternative to
/// `text.format` on /v1/responses. Some clients/benches send their /v1/chat/
/// completions adapter body to /v1/responses; accept it as an alias to avoid
/// silently dropping the schema constraint.
///   response_format = {type, json_schema: {name, schema, strict}}
///   response_format = {type, schema, name, strict}        (flat, also accepted)
pub fn parseResponseFormatAlias(rf_val: ?std.json.Value) TextFormat {
    const v = rf_val orelse return .{ .kind = "text", .schema_value = null };
    if (v != .object) return .{ .kind = "text", .schema_value = null };
    const t_val = v.object.get("type") orelse return .{ .kind = "text", .schema_value = null };
    const t = if (t_val == .string) t_val.string else "text";
    if (!std.mem.eql(u8, t, "json_schema")) return .{ .kind = t, .schema_value = null };
    var schema = v.object.get("schema");
    var holder = v.object;
    if (schema == null) {
        if (v.object.get("json_schema")) |js| if (js == .object) {
            schema = js.object.get("schema");
            holder = js.object;
        };
    }
    return .{ .kind = t, .schema_value = schema, .holder = holder };
}

pub fn inputContainsFunctionCallOutput(input_val: std.json.Value) bool {
    if (input_val != .array) return false;
    for (input_val.array.items) |item| {
        if (item != .object) continue;
        const t_val = item.object.get("type") orelse continue;
        if (t_val == .string and std.mem.eql(u8, t_val.string, "function_call_output")) return true;
    }
    return false;
}

// ─── tools: Responses (flat) → OpenAI (nested) ───────────────────────────

/// Re-shape Responses tools (`{type:"function", name, parameters, description}`)
/// into the nested OpenAI form (`{type:"function", function:{name, parameters,
/// description}}`) that `chat_mod.formatChat` expects. A `namespace` tool's member functions are
/// listed in place under their own names; the reply names the namespace back (`appendFunctionCallItem`).
/// The caller has run `request_parse.toolsFault`, which refuses every other tool type. Returns owned JSON.
pub fn buildToolsJson(allocator: std.mem.Allocator, tools_array: std.json.Array) ![]const u8 {
    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(allocator);
    try buf.append(allocator, '[');
    var emitted: usize = 0;
    var it = request_parse.responsesFunctions(.{ .array = tools_array });
    while (it.next()) |f| {
        const tool = if (f.namespace == null) request_parse.functionHolder(f.tool) else f.tool;
        if (emitted > 0) try buf.append(allocator, ',');
        emitted += 1;
        const name = if (tool.get("name")) |v| (if (v == .string) v.string else "") else "";
        const desc = if (tool.get("description")) |v| (if (v == .string) v.string else "") else "";
        const esc_n = try json_text.jsonEscape(allocator, name);
        defer allocator.free(esc_n);
        const esc_d = try json_text.jsonEscape(allocator, desc);
        defer allocator.free(esc_d);
        try buf.appendSlice(allocator, "{\"type\":\"function\",\"function\":{\"name\":");
        try buf.appendSlice(allocator, esc_n);
        try buf.appendSlice(allocator, ",\"description\":");
        try buf.appendSlice(allocator, esc_d);
        try buf.appendSlice(allocator, ",\"parameters\":");
        if (tool.get("parameters")) |params_val| {
            try json_text.appendValue(allocator, &buf, params_val);
        } else {
            try buf.appendSlice(allocator, "{}");
        }
        try buf.appendSlice(allocator, "}}");
    }
    try buf.append(allocator, ']');
    return try buf.toOwnedSlice(allocator);
}

// ─── output-item JSON builders ────────────────────────────────────────────

pub fn appendOutputTextMessage(
    allocator: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    item_id: []const u8,
    text: []const u8,
) !void {
    const esc_id = try json_text.jsonEscape(allocator, item_id);
    defer allocator.free(esc_id);
    const esc_text = try json_text.jsonEscape(allocator, text);
    defer allocator.free(esc_text);
    try buf.appendSlice(allocator, "{\"type\":\"message\",\"id\":");
    try buf.appendSlice(allocator, esc_id);
    try buf.appendSlice(allocator, ",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":");
    try buf.appendSlice(allocator, esc_text);
    try buf.appendSlice(allocator, ",\"annotations\":[]}]}");
}

pub fn appendReasoningItem(
    allocator: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    item_id: []const u8,
    summary_text: []const u8,
) !void {
    const esc_id = try json_text.jsonEscape(allocator, item_id);
    defer allocator.free(esc_id);
    const esc_text = try json_text.jsonEscape(allocator, summary_text);
    defer allocator.free(esc_text);
    try buf.appendSlice(allocator, "{\"type\":\"reasoning\",\"id\":");
    try buf.appendSlice(allocator, esc_id);
    try buf.appendSlice(allocator, ",\"summary\":[{\"type\":\"summary_text\",\"text\":");
    try buf.appendSlice(allocator, esc_text);
    try buf.appendSlice(allocator, "}]}");
}

/// A `function_call` output item. `namespace` is set for a call to a member of a `namespace` tool, which the client
/// routes by (namespace, name).
pub const CallItem = struct {
    id: []const u8,
    call_id: []const u8,
    name: []const u8,
    namespace: ?[]const u8 = null,
    arguments: []const u8,
    status: []const u8 = "completed",
};

fn appendEscaped(allocator: std.mem.Allocator, buf: *std.ArrayList(u8), text: []const u8) !void {
    const esc = try json_text.jsonEscape(allocator, text);
    defer allocator.free(esc);
    try buf.appendSlice(allocator, esc);
}

/// The item as the envelope's `output` and a stream's `output_item.done` carry it: one writer, so the two agree.
pub fn appendFunctionCallItem(allocator: std.mem.Allocator, buf: *std.ArrayList(u8), item: CallItem) !void {
    try buf.appendSlice(allocator, "{\"type\":\"function_call\",\"id\":");
    try appendEscaped(allocator, buf, item.id);
    try buf.appendSlice(allocator, ",\"call_id\":");
    try appendEscaped(allocator, buf, item.call_id);
    try buf.appendSlice(allocator, ",\"name\":");
    try appendEscaped(allocator, buf, item.name);
    if (item.namespace) |ns| {
        try buf.appendSlice(allocator, ",\"namespace\":");
        try appendEscaped(allocator, buf, ns);
    }
    try buf.appendSlice(allocator, ",\"arguments\":");
    try appendEscaped(allocator, buf, item.arguments);
    try buf.appendSlice(allocator, ",\"status\":\"");
    try buf.appendSlice(allocator, item.status);
    try buf.appendSlice(allocator, "\"}");
}

// ─── input-item parser ────────────────────────────────────────────────────

/// Owns parsed messages and their backing buffers. Free with `deinit`.
pub const ParsedInput = struct {
    messages: std.ArrayList(chat_mod.Message),
    /// Owned heap allocations backing message fields (tool_calls slices, image
    /// pixel bufs, concatenated content, etc.). Not arena-allocated because
    /// some pieces (image pixels) are freed by other paths.
    owned_strings: std.ArrayList([]const u8),
    owned_tool_calls: std.ArrayList([]chat_mod.ToolCall),
    owned_images: std.ArrayList([]chat_mod.ImageData),
    owned_parts: std.ArrayList([]chat_mod.MediaPart) = .empty,
    allocator: std.mem.Allocator,
    /// `input_image` parts named anywhere in the input, decoded or not.
    n_images: usize = 0,
    /// The first media part refused.
    media_fault: ?MediaFault = null,

    pub fn deinit(self: *ParsedInput) void {
        for (self.owned_strings.items) |s| self.allocator.free(s);
        for (self.owned_tool_calls.items) |tcs| self.allocator.free(tcs);
        for (self.owned_images.items) |imgs| {
            for (imgs) |img| self.allocator.free(img.pixels);
            self.allocator.free(imgs);
        }
        for (self.owned_parts.items) |parts| self.allocator.free(parts);
        self.owned_strings.deinit(self.allocator);
        self.owned_tool_calls.deinit(self.allocator);
        self.owned_images.deinit(self.allocator);
        self.owned_parts.deinit(self.allocator);
        self.messages.deinit(self.allocator);
    }
};

/// A media part refused: the `input` item it sat in, what it was, and why.
pub const MediaFault = struct {
    item: usize,
    kind: enum { undecodable_image, unsupported_audio } = .undecodable_image,
    reason: []const u8 = "",
};

/// Decode a single image_url string into preprocessed pixels. Provided as a
/// callback because the actual decoder lives in `server.zig` (uses stb_image
/// + pure-Zig WebP). Returns null when it appended the image, else the reason it
/// could not, recorded as `image_fault` so the surface refuses by name.
/// Appends one entry per tower call an `image_url` expands into — usually one,
/// so a decoder may produce more than one per URL.
pub const ImageUrlDecoder = *const fn (
    allocator: std.mem.Allocator,
    list: *std.ArrayList(chat_mod.ImageData),
    url: []const u8,
    vp: chat_mod.VisionPreproc,
) ?[]const u8;

/// How one `input` item's image parts decode: the callback, the processor,
/// and the item index a fault names.
const ImageSink = struct {
    decoder: ?ImageUrlDecoder,
    vp: chat_mod.VisionPreproc,
    item: usize,
};

/// Translate a Responses `input` value (string or array of input items) into
/// `chat_mod.Message`s. Optionally prepends `instructions` as the leading
/// `system` msg, replacing the stored history's leading one. A system or
/// developer turn later in the conversation stays where it was sent; the render
/// folds it only for a template that cannot place it.
/// `previous_messages` are deep-referenced (not copied) into the result if
/// non-null — caller must keep them alive.
pub fn parseInput(
    allocator: std.mem.Allocator,
    input_val: std.json.Value,
    instructions: ?[]const u8,
    previous_messages: ?[]const chat_mod.Message,
    image_decoder: ?ImageUrlDecoder,
    vp: chat_mod.VisionPreproc,
) !ParsedInput {
    var pi: ParsedInput = .{
        .messages = std.ArrayList(chat_mod.Message).empty,
        .owned_strings = std.ArrayList([]const u8).empty,
        .owned_tool_calls = std.ArrayList([]chat_mod.ToolCall).empty,
        .owned_images = std.ArrayList([]chat_mod.ImageData).empty,
        .allocator = allocator,
    };
    errdefer pi.deinit();

    const fresh_instructions = if (instructions) |ins| (if (ins.len > 0) ins else null) else null;
    if (fresh_instructions) |ins| {
        try pi.messages.append(allocator, .{
            .role = "system",
            .content = ins,
        });
    }

    if (previous_messages) |prev| {
        for (prev, 0..) |m, i| {
            if (fresh_instructions != null and i == 0 and std.mem.eql(u8, m.role, "system")) {
                continue;
            }
            try pi.messages.append(allocator, m);
        }
    }

    switch (input_val) {
        .string => |s| {
            try pi.messages.append(allocator, .{ .role = "user", .content = s });
        },
        .array => |arr| {
            if (arr.items.len > MAX_INPUT_ITEMS) return error.TooManyInputItems;
            // Count expanded input before assistant turns merge, excluding stored history and instructions.
            var expanded_input_items: usize = 0;
            // The assistant message the items before this one opened, still open to join.
            var open_turn: ?usize = null;
            // Accumulate consecutive function_calls in place (linear O(N)) instead of
            // reallocating and retaining O(N^2) slices on every join.
            var open_calls: std.ArrayList(chat_mod.ToolCall) = .empty;
            defer open_calls.deinit(allocator);
            for (arr.items, 0..) |item, item_index| {
                if (item != .object) return error.InputItemWrongShape;
                const obj = item.object;
                const sink: ImageSink = .{ .decoder = image_decoder, .vp = vp, .item = item_index };
                const before = pi.messages.items.len;
                // Some clients send bare {role, content} messages.
                const t_val = obj.get("type") orelse std.json.Value{ .string = "message" };
                if (t_val != .string) return error.InputItemWrongShape;
                const t = t_val.string;
                if (!std.mem.eql(u8, t, "message") and !std.mem.eql(u8, t, "function_call")) {
                    try flushOpenCalls(allocator, &pi, &open_turn, &open_calls);
                }
                if (std.mem.eql(u8, t, "compaction")) {
                    try appendCompactionInputItem(allocator, &pi, obj, &expanded_input_items);
                    continue;
                }
                expanded_input_items += 1;
                if (expanded_input_items > MAX_INPUT_ITEMS) return error.TooManyInputItems;
                if (std.mem.eql(u8, t, "message")) {
                    try appendMessageItem(allocator, &pi, obj, sink);
                    try joinAssistantTurn(allocator, &pi, &open_turn, &open_calls, before);
                } else if (std.mem.eql(u8, t, "function_call")) {
                    try appendFunctionCallInputItem(allocator, &pi, &open_turn, &open_calls, obj);
                } else if (std.mem.eql(u8, t, "function_call_output")) {
                    try appendFunctionCallOutputItem(allocator, &pi, obj, sink);
                } else if (std.mem.eql(u8, t, "reasoning")) {
                    if (try appendReasoningInputItem(allocator, &pi, obj)) open_turn = pi.messages.items.len - 1;
                }
            }
            try flushOpenCalls(allocator, &pi, &open_turn, &open_calls);
        },
        else => return error.InputWrongShape,
    }

    return pi;
}

/// Appends the item's plaintext reasoning (`content[].reasoning_text`, else `summary[].summary_text`)
/// as an assistant turn. An item this server cannot read (encrypted body, malformed or empty) is
/// dropped: false = nothing appended.
fn appendReasoningInputItem(
    allocator: std.mem.Allocator,
    pi: *ParsedInput,
    obj: std.json.ObjectMap,
) !bool {
    if (obj.get("encrypted_content")) |value| switch (value) {
        .null => {},
        .string => |enc| if (enc.len > 0) return false,
        else => return false,
    };
    const content: ?std.json.Value = if (obj.get("content")) |value| (if (value == .null) null else value) else null;
    const parts = content orelse obj.get("summary") orelse return false;
    if (parts != .array) return false;
    var text: chat_mod.TextJoin = .{};
    defer text.deinit(allocator);
    for (parts.array.items) |part| {
        if (part != .object) return false;
        const kind = part.object.get("type") orelse return false;
        const value = part.object.get("text") orelse return false;
        if (kind != .string or value != .string) return false;
        const valid = if (content != null)
            std.mem.eql(u8, kind.string, "reasoning_text") or std.mem.eql(u8, kind.string, "text")
        else
            std.mem.eql(u8, kind.string, "summary_text");
        if (!valid) return false;
        try text.add(allocator, value.string);
    }
    const joined = try text.finish(allocator);
    if (joined.text.len == 0) return false;
    if (joined.owned) pi.owned_strings.append(allocator, joined.text) catch |e| {
        allocator.free(joined.text);
        return e;
    };
    try pi.messages.append(allocator, .{ .role = "assistant", .content = "", .reasoning_content = joined.text });
    return true;
}

/// Finalizes any tool calls accumulated in `open_calls` onto the open assistant turn (once, in O(N) total memory)
/// and closes `turn`.
fn flushOpenCalls(
    allocator: std.mem.Allocator,
    pi: *ParsedInput,
    turn: *?usize,
    open_calls: *std.ArrayList(chat_mod.ToolCall),
) !void {
    if (turn.*) |idx| {
        if (open_calls.items.len > 0) {
            const owned = try open_calls.toOwnedSlice(allocator);
            pi.owned_tool_calls.append(allocator, owned) catch |e| {
                allocator.free(owned);
                return e;
            };
            pi.messages.items[idx].tool_calls = owned;
        }
    }
    turn.* = null;
}

/// Folds the assistant message just appended (index `before`) into the assistant turn it follows, so
/// reasoning, text and parallel calls render as ONE assistant turn like chat completions. Never joins
/// across a user/tool turn or two nonempty assistant texts: the message then opens a turn of its own.
fn joinAssistantTurn(
    allocator: std.mem.Allocator,
    pi: *ParsedInput,
    turn: *?usize,
    open_calls: *std.ArrayList(chat_mod.ToolCall),
    before: usize,
) !void {
    if (pi.messages.items.len != before + 1 or !std.mem.eql(u8, pi.messages.items[before].role, "assistant")) {
        try flushOpenCalls(allocator, pi, turn, open_calls);
        return;
    }
    const index = turn.* orelse {
        turn.* = before;
        return;
    };
    const next = pi.messages.items[before];
    const target = &pi.messages.items[index];
    if ((target.content.len > 0 and next.content.len > 0) or (target.images != null and next.images != null)) {
        try flushOpenCalls(allocator, pi, turn, open_calls);
        turn.* = before;
        return;
    }
    if (next.content.len > 0) target.content = next.content;
    if (next.images) |images| {
        target.images = images;
        target.media_parts = next.media_parts;
    }
    pi.messages.items.len = before;
}

/// One item's content parts: text joined by '\n', and each `input_image`
/// decoded and placed at the text offset it sat at.
const InputParts = struct {
    text: []const u8 = "",
    images: ?[]const chat_mod.ImageData = null,
    media_parts: ?[]const chat_mod.MediaPart = null,
};

fn readInputParts(allocator: std.mem.Allocator, pi: *ParsedInput, parts: []const std.json.Value, sink: ImageSink) !InputParts {
    var text_parts: chat_mod.TextJoin = .{};
    defer text_parts.deinit(allocator);
    var image_list = std.ArrayList(chat_mod.ImageData).empty;
    errdefer {
        for (image_list.items) |img| allocator.free(img.pixels);
        image_list.deinit(allocator);
    }
    var placed = std.ArrayList(chat_mod.MediaPart).empty;
    defer placed.deinit(allocator);
    for (parts) |part| {
        if (part != .object) continue;
        const pt_val = part.object.get("type") orelse continue;
        if (pt_val != .string) continue;
        const pt = pt_val.string;
        if (std.mem.eql(u8, pt, "input_text") or std.mem.eql(u8, pt, "text") or std.mem.eql(u8, pt, "output_text")) {
            const tx = part.object.get("text") orelse continue;
            if (tx == .string) try text_parts.add(allocator, tx.string);
        } else if (std.mem.eql(u8, pt, "input_image")) {
            pi.n_images += 1;
            const dec = sink.decoder orelse continue;
            if (pi.n_images > chat_mod.MAX_REQUEST_IMAGES or pi.media_fault != null) continue;
            const detail_val: ?std.json.Value = part.object.get("detail") orelse blk: {
                const url_val = part.object.get("image_url") orelse break :blk null;
                break :blk if (url_val == .object) url_val.object.get("detail") else null;
            };
            const detail: chat_mod.ImageDetail = if (detail_val) |dv| switch (dv) {
                .null => .auto,
                .string => |s| if (std.mem.eql(u8, s, "auto"))
                    .auto
                else if (std.mem.eql(u8, s, "low"))
                    .low
                else if (std.mem.eql(u8, s, "high"))
                    .high
                else {
                    pi.media_fault = .{ .item = sink.item, .reason = "detail must be \"low\", \"high\", or \"auto\"" };
                    continue;
                },
                else => {
                    pi.media_fault = .{ .item = sink.item, .reason = "detail must be \"low\", \"high\", or \"auto\"" };
                    continue;
                },
            } else .auto;
            const url: ?[]const u8 = if (part.object.get("image_url")) |url_val| switch (url_val) {
                .string => |u| u,
                .object => |io| if (io.get("url")) |u| (if (u == .string) u.string else null) else null,
                else => null,
            } else null;
            const before_len = image_list.items.len;
            const reason = if (url) |u| dec(allocator, &image_list, u, sink.vp) else "the part carries no image_url";
            if (reason) |r| {
                pi.media_fault = .{ .item = sink.item, .reason = r };
            } else {
                for (image_list.items[before_len..]) |*img| img.detail = detail;
                try placed.append(allocator, .{ .at = text_parts.len(), .kind = .image });
            }
        } else if (std.mem.eql(u8, pt, "input_audio")) {
            if (pi.media_fault == null) pi.media_fault = .{ .item = sink.item, .kind = .unsupported_audio };
        }
    }
    var out: InputParts = .{};
    const joined = try text_parts.finish(allocator);
    if (joined.owned) pi.owned_strings.append(allocator, joined.text) catch |e| {
        allocator.free(joined.text);
        return e;
    };
    out.text = joined.text;
    if (placed.items.len > 0) {
        try pi.owned_parts.ensureUnusedCapacity(allocator, 1);
        const owned = try placed.toOwnedSlice(allocator);
        pi.owned_parts.appendAssumeCapacity(owned);
        out.media_parts = owned;
    }
    if (image_list.items.len > 0) {
        try pi.owned_images.ensureUnusedCapacity(allocator, 1);
        const owned = try image_list.toOwnedSlice(allocator);
        pi.owned_images.appendAssumeCapacity(owned);
        out.images = owned;
    } else {
        image_list.deinit(allocator);
    }
    return out;
}

fn appendMessageItem(
    allocator: std.mem.Allocator,
    pi: *ParsedInput,
    obj: std.json.ObjectMap,
    sink: ImageSink,
) !void {
    const message = try request_fields.messageOf(.{ .object = obj });
    const role = chat_mod.canonicalRole(message.role);

    var read: InputParts = .{};
    switch (try request_fields.contentOf(obj.get("content"))) {
        .none => {},
        .text => |t| read.text = t,
        .parts => |parts| read = try readInputParts(allocator, pi, parts, sink),
    }

    const msg: chat_mod.Message = .{ .role = role, .content = read.text, .images = read.images, .media_parts = read.media_parts };
    if (!msg.carriesNothing()) try pi.messages.append(allocator, msg);
}

fn appendFunctionCallInputItem(
    allocator: std.mem.Allocator,
    pi: *ParsedInput,
    turn: *?usize,
    open_calls: *std.ArrayList(chat_mod.ToolCall),
    obj: std.json.ObjectMap,
) !void {
    const call_id_v = obj.get("call_id") orelse return error.MissingCallId;
    if (call_id_v != .string or call_id_v.string.len == 0) return error.MissingCallId;
    const call_id = call_id_v.string;
    const name_v = obj.get("name") orelse return error.MissingToolName;
    if (name_v != .string or name_v.string.len == 0) return error.MissingToolName;
    const name = name_v.string;
    const args = try json_text.callArguments(allocator, obj.get("arguments"));
    if (args.owned) pi.owned_strings.append(allocator, args.text) catch |e| {
        allocator.free(args.text);
        return e;
    };

    if (turn.* == null) {
        try pi.messages.append(allocator, .{
            .role = "assistant",
            .content = "",
        });
        turn.* = pi.messages.items.len - 1;
    }
    try open_calls.append(allocator, .{ .id = call_id, .name = name, .arguments = args.text });
}

fn appendFunctionCallOutputItem(
    allocator: std.mem.Allocator,
    pi: *ParsedInput,
    obj: std.json.ObjectMap,
    sink: ImageSink,
) !void {
    const call_id_v = obj.get("call_id") orelse return error.MissingCallId;
    if (call_id_v != .string or call_id_v.string.len == 0) return error.MissingCallId;
    const call_id = call_id_v.string;
    // `output` is a string, or a part list that can carry `input_image`.
    var read: InputParts = .{};
    if (obj.get("output")) |v| switch (v) {
        .string => |out| read.text = out,
        .array => |arr| read = try readInputParts(allocator, pi, arr.items, sink),
        else => {},
    };
    try pi.messages.append(allocator, .{
        .role = "tool",
        .content = read.text,
        .tool_call_id = call_id,
        .images = read.images,
        .media_parts = read.media_parts,
    });
}

// ─── compaction (round-trippable opaque blob) ────────────────────────────
//
// The OpenAI Responses spec treats `encrypted_content` as opaque, provider-
// defined data. We synthesize a self-describing blob: base64-encoded JSON of
// `{v:1, msgs:[{role, content}, ...]}`. No LLM call is required — the message
// list is a faithful (lossy on tool-calls / images) snapshot of the resolved
// input that round-trips back into a fresh response.create as `input`.

/// Encode a sequence of messages as a compaction blob (base64 over JSON).
/// Caller owns the returned slice. Tool calls / images are dropped — the blob
/// only carries text-form turns. That matches the spec's "summarized" framing
/// while staying self-contained.
pub fn encodeCompactionBlob(allocator: std.mem.Allocator, messages: []const chat_mod.Message) ![]u8 {
    var json_buf = std.ArrayList(u8).empty;
    defer json_buf.deinit(allocator);
    try json_buf.appendSlice(allocator, "{\"v\":1,\"msgs\":[");
    var emitted: usize = 0;
    for (messages) |m| {
        // Skip empty turns and tool-role messages (no faithful round-trip path).
        if (m.content.len == 0 or std.mem.eql(u8, m.role, "tool")) continue;
        if (emitted > 0) try json_buf.append(allocator, ',');
        emitted += 1;
        const esc_role = try json_text.jsonEscape(allocator, m.role);
        defer allocator.free(esc_role);
        const esc_content = try json_text.jsonEscape(allocator, m.content);
        defer allocator.free(esc_content);
        try json_buf.appendSlice(allocator, "{\"role\":");
        try json_buf.appendSlice(allocator, esc_role);
        try json_buf.appendSlice(allocator, ",\"content\":");
        try json_buf.appendSlice(allocator, esc_content);
        try json_buf.append(allocator, '}');
    }
    try json_buf.appendSlice(allocator, "]}");

    const enc = std.base64.standard.Encoder;
    const out_len = enc.calcSize(json_buf.items.len);
    const out = try allocator.alloc(u8, out_len);
    _ = enc.encode(out, json_buf.items);
    return out;
}

fn appendCompactionInputItem(
    allocator: std.mem.Allocator,
    pi: *ParsedInput,
    obj: std.json.ObjectMap,
    expanded_input_items: *usize,
) !void {
    const enc_val = obj.get("encrypted_content") orelse return;
    if (enc_val != .string) return;
    const enc_str = enc_val.string;
    if (enc_str.len == 0) return;

    const dec = std.base64.standard.Decoder;
    const dec_len = dec.calcSizeForSlice(enc_str) catch return;
    const decoded = try allocator.alloc(u8, dec_len);
    defer allocator.free(decoded);
    dec.decode(decoded, enc_str) catch return;

    const parsed = std.json.parseFromSlice(std.json.Value, allocator, decoded, .{}) catch return;
    defer parsed.deinit();
    if (parsed.value != .object) return;
    const root = parsed.value.object;
    const v_val = root.get("v") orelse return;
    if (v_val != .integer or v_val.integer != 1) return;
    const msgs_val = root.get("msgs") orelse return;
    if (msgs_val != .array) return;
    if (msgs_val.array.items.len > MAX_INPUT_ITEMS - expanded_input_items.*) return error.TooManyInputItems;
    expanded_input_items.* += msgs_val.array.items.len;

    for (msgs_val.array.items) |m_val| {
        if (m_val != .object) continue;
        const role_val = m_val.object.get("role") orelse continue;
        if (role_val != .string) continue;
        const content_val = m_val.object.get("content") orelse continue;
        if (content_val != .string) continue;

        // Inner JSON values are owned by `parsed` (freed at scope end).
        // Dupe both fields so they outlive this function.
        const role_owned = try allocator.dupe(u8, role_val.string);
        pi.owned_strings.append(allocator, role_owned) catch |e| {
            allocator.free(role_owned);
            return e;
        };
        const content_owned = try allocator.dupe(u8, content_val.string);
        pi.owned_strings.append(allocator, content_owned) catch |e| {
            allocator.free(content_owned);
            return e;
        };

        try pi.messages.append(allocator, .{
            .role = role_owned,
            .content = content_owned,
        });
    }
}

// ─── in-memory response store ────────────────────────────────────────────

pub const StoredResponse = struct {
    id: []u8,
    created_at: i64,
    model: []u8,
    status: []u8, // "completed" | "failed" | "incomplete"
    /// Pre-rendered final response JSON envelope (full body returned by
    /// `GET /v1/responses/{id}`). Owned by the arena.
    body_json: []u8,
    /// Snapshot of input + assistant messages used to produce this response.
    /// Used when a later request supplies `previous_response_id` — the saved
    /// messages are concatenated in front of the new input items. Owned by
    /// the arena (including all inner []const u8 slices and tool_calls).
    history: []chat_mod.Message,

    arena: std.heap.ArenaAllocator,

    list_node: std.DoublyLinkedList.Node = .{},
    /// Approximate heap bytes charged against the store's byte budget while resident.
    cached_bytes: usize = 0,
    /// The `ResponseStore.acquire` holds not yet released, and whether the store has let the record go (deleted,
    /// evicted or replaced): the last release of a let-go record frees it. Both under the store's lock.
    holds: u32 = 0,
    dropped: bool = false,

    /// Approximate resident heap bytes owned by this stored response (struct, strings, body JSON, history, tool calls).
    pub fn approxBytes(self: *const StoredResponse) usize {
        var total: usize = @sizeOf(StoredResponse) +| self.id.len +| self.model.len +| self.status.len +| self.body_json.len;
        total +|= self.history.len *| @sizeOf(chat_mod.Message);
        for (self.history) |m| {
            total +|= m.role.len +| m.content.len;
            if (m.reasoning_content) |rc| total +|= rc.len;
            if (m.tool_call_id) |tid| total +|= tid.len;
            if (m.tool_calls) |tcs| {
                total +|= tcs.len *| @sizeOf(chat_mod.ToolCall);
                for (tcs) |tc| total +|= tc.id.len +| tc.name.len +| tc.arguments.len;
            }
        }
        return total;
    }

    pub fn deinit(self: *StoredResponse) void {
        var arena = self.arena;
        const gpa = arena.child_allocator;
        arena.deinit();
        gpa.destroy(self);
    }
};

/// The stored responses, bounded LRU by both entry count (`cap`) and resident byte budget (`max_bytes`).
/// Every read and write takes its lock: a caller holds a record through `acquire`/`release`, never a bare pointer,
/// so a delete or an eviction while it reads frees nothing under it.
pub const ResponseStore = struct {
    /// Default resident memory cap for the global HTTP Responses store (64 MiB).
    pub const default_max_bytes: usize = 64 * 1024 * 1024;

    mu: std.Io.Mutex = .init,
    by_id: std.StringHashMapUnmanaged(*StoredResponse) = .{},
    recency: std.DoublyLinkedList = .{},
    cap: usize,
    max_bytes: usize,
    used_bytes: usize = 0,
    gpa: std.mem.Allocator,
    io: std.Io,

    pub fn init(io: std.Io, gpa: std.mem.Allocator, cap: usize) ResponseStore {
        return initWithByteCap(io, gpa, cap, default_max_bytes);
    }

    pub fn initWithByteCap(io: std.Io, gpa: std.mem.Allocator, cap: usize, max_bytes: usize) ResponseStore {
        return .{ .io = io, .gpa = gpa, .cap = cap, .max_bytes = max_bytes };
    }

    pub fn usedBytes(self: *ResponseStore) usize {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.used_bytes;
    }

    /// Frees every record; a record still held is the holder's to release, and its release frees it.
    pub fn deinit(self: *ResponseStore) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        while (self.recency.first) |n| self.dropLocked(@fieldParentPtr("list_node", n));
        self.by_id.deinit(self.gpa);
    }

    /// Take ownership of `sr`. Evicts LRU entries to satisfy both `cap` and `max_bytes`.
    /// An entry larger than `max_bytes` (or when `cap == 0`) is dropped without evicting existing entries.
    /// `sr.id` must already be set.
    pub fn put(self: *ResponseStore, sr: *StoredResponse) !void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const entry_bytes = sr.approxBytes();
        if (self.by_id.get(sr.id)) |old| self.dropLocked(old);
        if (self.cap == 0 or entry_bytes > self.max_bytes) {
            sr.deinit();
            return;
        }
        while (self.by_id.count() >= self.cap or self.used_bytes +| entry_bytes > self.max_bytes) {
            const tail = self.recency.last orelse break;
            self.dropLocked(@fieldParentPtr("list_node", tail));
        }
        try self.by_id.put(self.gpa, sr.id, sr);
        sr.cached_bytes = entry_bytes;
        self.used_bytes += entry_bytes;
        self.recency.prepend(&sr.list_node);
    }

    /// The record `id` held until `release`, which the caller owes; it stays whole whatever the store does meanwhile.
    /// Touches LRU.
    pub fn acquire(self: *ResponseStore, id: []const u8) ?*StoredResponse {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const sr = self.by_id.get(id) orelse return null;
        self.recency.remove(&sr.list_node);
        self.recency.prepend(&sr.list_node);
        sr.holds += 1;
        return sr;
    }

    pub fn release(self: *ResponseStore, sr: *StoredResponse) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        sr.holds -= 1;
        if (sr.dropped and sr.holds == 0) sr.deinit();
    }

    /// Returns true if removed.
    pub fn delete(self: *ResponseStore, id: []const u8) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.dropLocked(self.by_id.get(id) orelse return false);
        return true;
    }

    fn dropLocked(self: *ResponseStore, sr: *StoredResponse) void {
        _ = self.by_id.remove(sr.id);
        self.recency.remove(&sr.list_node);
        self.used_bytes -|= sr.cached_bytes;
        sr.cached_bytes = 0;
        sr.dropped = true;
        if (sr.holds == 0) sr.deinit();
    }
};

// ─── tests ────────────────────────────────────────────────────────────────

const testing = std.testing;

test "parseReasoning maps effort levels" {
    const v_low = try std.json.parseFromSlice(std.json.Value, testing.allocator, "{\"effort\":\"low\"}", .{});
    defer v_low.deinit();
    try testing.expectEqual(@as(i32, 2048), parseReasoning(v_low.value).budget);

    // high is uncapped: the default budget rides through.
    const v_high = try std.json.parseFromSlice(std.json.Value, testing.allocator, "{\"effort\":\"high\"}", .{});
    defer v_high.deinit();
    try testing.expectEqual(@as(i32, -1), parseReasoning(v_high.value).budget);

    try testing.expectEqual(false, parseReasoning(null).enable);
    try testing.expectEqual(@as(i32, -1), parseReasoning(null).budget);
}

// `none` is the OpenAI/gpt-5.1 spelling of an explicit thinking-off on the chat
// and Anthropic surfaces; Responses must agree, not treat a present effort as on.
test "parseReasoning: effort none is an explicit thinking-off" {
    const v = try std.json.parseFromSlice(std.json.Value, testing.allocator, "{\"effort\":\"none\"}", .{});
    defer v.deinit();
    const cfg = parseReasoning(v.value);
    try testing.expectEqual(false, cfg.enable);
    try testing.expectEqualStrings("none", cfg.effort.?);
}

test "issue #1502: parseReasoning honors enabled bool and effort off" {
    const cases = [_]struct { body: []const u8, enable: bool, budget: i32, effort: ?[]const u8 }{
        .{ .body = "{\"enabled\":false}", .enable = false, .budget = -1, .effort = null },
        .{ .body = "{\"enabled\":true}", .enable = true, .budget = -1, .effort = null },
        .{ .body = "{\"enabled\":false,\"effort\":\"high\"}", .enable = false, .budget = -1, .effort = null },
        .{ .body = "{\"enabled\":true,\"effort\":\"low\"}", .enable = true, .budget = 2048, .effort = "low" },
        .{ .body = "{\"enabled\":true,\"effort\":\"none\"}", .enable = false, .budget = -1, .effort = "none" },
        .{ .body = "{\"effort\":\"off\"}", .enable = false, .budget = -1, .effort = "off" },
        .{ .body = "{\"enabled\":null}", .enable = true, .budget = -1, .effort = null },
    };
    for (cases) |c| {
        const v = try std.json.parseFromSlice(std.json.Value, testing.allocator, c.body, .{});
        defer v.deinit();
        const cfg = parseReasoning(v.value);
        try testing.expectEqual(c.enable, cfg.enable);
        try testing.expectEqual(c.budget, cfg.budget);
        if (c.effort) |w| {
            try testing.expectEqualStrings(w, cfg.effort.?);
        } else {
            try testing.expectEqual(@as(?[]const u8, null), cfg.effort);
        }
    }
}

test "parseTextFormat extracts schema from flat shape" {
    const json =
        \\{"format":{"type":"json_schema","name":"x","schema":{"type":"object"}}}
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    const tf = parseTextFormat(parsed.value);
    try testing.expectEqualStrings("json_schema", tf.kind);
    try testing.expect(tf.schema_value != null);
}

test "parseTextFormat default is text" {
    const tf = parseTextFormat(null);
    try testing.expectEqualStrings("text", tf.kind);
    try testing.expect(tf.schema_value == null);
}

test "parseTextFormat extracts schema from nested json_schema shape" {
    const json =
        \\{"format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object"},"strict":true}}}
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    const tf = parseTextFormat(parsed.value);
    try testing.expectEqualStrings("json_schema", tf.kind);
    try testing.expect(tf.schema_value != null);
    try testing.expect(tf.holder.?.get("strict").?.bool);
}

test "parseResponseFormatAlias accepts chat-style nested shape" {
    const json =
        \\{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object"},"strict":true}}
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    const tf = parseResponseFormatAlias(parsed.value);
    try testing.expectEqualStrings("json_schema", tf.kind);
    try testing.expect(tf.schema_value != null);
    try testing.expect(tf.holder.?.get("strict").?.bool);
}

test "parseResponseFormatAlias accepts flat shape too" {
    const json =
        \\{"type":"json_schema","name":"x","schema":{"type":"object"},"strict":true}
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    const tf = parseResponseFormatAlias(parsed.value);
    try testing.expectEqualStrings("json_schema", tf.kind);
    try testing.expect(tf.schema_value != null);
}

test "parseResponseFormatAlias default is text" {
    const tf = parseResponseFormatAlias(null);
    try testing.expectEqualStrings("text", tf.kind);
    try testing.expect(tf.schema_value == null);
}

test "inputContainsFunctionCallOutput detects tool result items" {
    const json =
        \\[
        \\  {"type":"message","role":"user","content":"hi"},
        \\  {"type":"function_call_output","call_id":"call_1","output":"{}"}
        \\]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    try testing.expect(inputContainsFunctionCallOutput(parsed.value));
    try testing.expect(!inputContainsFunctionCallOutput(.{ .string = "hi" }));
}

test "buildToolsJson nests Responses-shape into OpenAI-shape" {
    const json =
        \\[{"type":"function","name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    const out = try buildToolsJson(testing.allocator, parsed.value.array);
    defer testing.allocator.free(out);
    try testing.expect(std.mem.indexOf(u8, out, "\"function\":{\"name\":\"get_weather\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"parameters\":{") != null);
    // Make sure top-level "type" wraps it
    try testing.expect(std.mem.startsWith(u8, out, "[{\"type\":\"function\""));
}

const codex_tools =
    \\[{"type":"function","name":"exec_command","description":"Runs a command.","strict":false,"parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}},
    \\ {"type":"namespace","name":"multi_agent_v1","description":"Tools for spawning and managing sub-agents.","tools":[
    \\   {"type":"function","name":"close_agent","description":"Close an agent.","strict":false,"parameters":{"type":"object","properties":{"target":{"type":"string"}}}},
    \\   {"type":"function","name":"spawn_agent","description":"Spawn one.","strict":false,"parameters":{"type":"object","properties":{}}}]},
    \\ {"type":"function","name":"view_image","description":"View.","strict":false,"parameters":{"type":"object","properties":{}}}]
;

test "buildToolsJson lists a namespace's member functions in place, each under its own name" {
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, codex_tools, .{});
    defer parsed.deinit();
    const out = try buildToolsJson(testing.allocator, parsed.value.array);
    defer testing.allocator.free(out);
    const listed = try std.json.parseFromSlice(std.json.Value, testing.allocator, out, .{});
    defer listed.deinit();
    const want = [_][]const u8{ "exec_command", "close_agent", "spawn_agent", "view_image" };
    try testing.expectEqual(want.len, listed.value.array.items.len);
    for (want, listed.value.array.items) |name, tool| {
        try testing.expectEqualStrings("function", tool.object.get("type").?.string);
        try testing.expectEqualStrings(name, tool.object.get("function").?.object.get("name").?.string);
    }
    try testing.expect(std.mem.indexOf(u8, out, "multi_agent_v1") == null);
}

test "a call item names the namespace of a member function, and no namespace for a top-level one" {
    const a = testing.allocator;
    const cases = [_]struct { namespace: ?[]const u8, want: []const u8 }{
        .{ .namespace = "multi_agent_v1", .want = "{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"close_agent\",\"namespace\":\"multi_agent_v1\",\"arguments\":\"{\\\"target\\\":\\\"a\\\"}\",\"status\":\"completed\"}" },
        .{ .namespace = null, .want = "{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"close_agent\",\"arguments\":\"{\\\"target\\\":\\\"a\\\"}\",\"status\":\"completed\"}" },
    };
    for (cases) |c| {
        var buf = std.ArrayList(u8).empty;
        defer buf.deinit(a);
        try appendFunctionCallItem(a, &buf, .{ .id = "fc_1", .call_id = "call_1", .name = "close_agent", .namespace = c.namespace, .arguments = "{\"target\":\"a\"}" });
        try testing.expectEqualStrings(c.want, buf.items);
    }
}

test "buildToolsJson skips non-function tools" {
    const json =
        \\[{"type":"web_search"},{"type":"function","name":"f","parameters":{}}]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    const out = try buildToolsJson(testing.allocator, parsed.value.array);
    defer testing.allocator.free(out);
    // Only the function tool should be emitted, no leading comma
    try testing.expect(std.mem.startsWith(u8, out, "[{"));
    try testing.expect(std.mem.indexOf(u8, out, "web_search") == null);
}

test "parseInput string becomes single user message" {
    const v: std.json.Value = .{ .string = "hello" };
    var pi = try parseInput(testing.allocator, v, null, null, null, .{});
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 1), pi.messages.items.len);
    try testing.expectEqualStrings("user", pi.messages.items[0].role);
    try testing.expectEqualStrings("hello", pi.messages.items[0].content);
}

test "parseInput reads a developer item as the system turn" {
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator,
        \\[{"role":"developer","content":"You are S."},{"role":"user","content":"hi"}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(testing.allocator, parsed.value, null, null, null, .{});
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 2), pi.messages.items.len);
    try testing.expectEqualStrings("system", pi.messages.items[0].role);
    try testing.expectEqualStrings("You are S.", pi.messages.items[0].content);
}

fn testRejectingDecoder(_: std.mem.Allocator, _: *std.ArrayList(chat_mod.ImageData), _: []const u8, _: chat_mod.VisionPreproc) ?[]const u8 {
    return "unreadable";
}

test "parseInput records an input_image the decoder could not read" {
    const allocator = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator,
        \\[{"role":"user","content":[{"type":"input_text","text":"what is this"},{"type":"input_image","image_url":"http://example.invalid/x.png"}]}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(allocator, parsed.value, null, null, testRejectingDecoder, .{});
    defer pi.deinit();
    try std.testing.expectEqual(@as(usize, 0), pi.media_fault.?.item);
    try std.testing.expectEqualStrings("unreadable", pi.media_fault.?.reason);
    try std.testing.expectEqual(@as(usize, 1), pi.messages.items.len);
}

fn testAcceptingDecoder(allocator: std.mem.Allocator, list: *std.ArrayList(chat_mod.ImageData), _: []const u8, _: chat_mod.VisionPreproc) ?[]const u8 {
    const pixels = allocator.alloc(u8, 4) catch return "oom";
    list.append(allocator, .{ .pixels = pixels, .width = 1, .height = 1 }) catch {
        allocator.free(pixels);
        return "oom";
    };
    return null;
}

test "parseInput places input_image parts wherever they appear, tool outputs included" {
    const allocator = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator,
        \\[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,AAAA"},{"type":"input_text","text":"open it"}]},
        \\ {"type":"function_call","call_id":"c1","name":"screenshot","arguments":"{}"},
        \\ {"type":"function_call_output","call_id":"c1","output":[{"type":"input_text","text":"shot:"},{"type":"input_image","image_url":{"url":"data:image/png;base64,AAAA"}}]}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(allocator, parsed.value, null, null, testAcceptingDecoder, .{});
    defer pi.deinit();
    try std.testing.expect(pi.media_fault == null);
    try std.testing.expectEqual(@as(usize, 2), pi.n_images);
    const msgs = pi.messages.items;
    try std.testing.expectEqual(@as(usize, 3), msgs.len);
    try std.testing.expectEqualSlices(chat_mod.MediaPart, &.{.{ .at = 0, .kind = .image }}, msgs[0].media_parts.?);
    try std.testing.expectEqualStrings("tool", msgs[2].role);
    try std.testing.expectEqualStrings("shot:", msgs[2].content);
    try std.testing.expectEqual(@as(usize, 1), msgs[2].images.?.len);
    try std.testing.expectEqualSlices(chat_mod.MediaPart, &.{.{ .at = 5, .kind = .image }}, msgs[2].media_parts.?);
}

test "parseInput parses input_image detail (low/high/auto) and rejects invalid values" {
    const allocator = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator,
        \\[{"role":"user","content":[
        \\  {"type":"input_image","image_url":"data:image/png;base64,AAAA","detail":"low"},
        \\  {"type":"input_image","image_url":{"url":"data:image/png;base64,AAAA","detail":"high"}},
        \\  {"type":"input_image","image_url":"data:image/png;base64,AAAA"}
        \\]}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(allocator, parsed.value, null, null, testAcceptingDecoder, .{});
    defer pi.deinit();
    try std.testing.expect(pi.media_fault == null);
    const imgs = pi.messages.items[0].images.?;
    try std.testing.expectEqual(@as(usize, 3), imgs.len);
    try std.testing.expectEqual(chat_mod.ImageDetail.low, imgs[0].detail);
    try std.testing.expectEqual(chat_mod.ImageDetail.high, imgs[1].detail);
    try std.testing.expectEqual(chat_mod.ImageDetail.auto, imgs[2].detail);

    for ([_][]const u8{
        \\[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,AAAA","detail":"ultra"}]}]
        ,
        \\[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,AAAA","detail":42}]}]
        ,
    }) |bad_body| {
        var bad = try std.json.parseFromSlice(std.json.Value, allocator, bad_body, .{});
        defer bad.deinit();
        var bad_pi = try parseInput(allocator, bad.value, null, null, testAcceptingDecoder, .{});
        defer bad_pi.deinit();
        const fault = bad_pi.media_fault orelse return error.ExpectedDetailFault;
        try std.testing.expect(std.mem.indexOf(u8, fault.reason, "detail") != null);
    }
}

test "parseInput names the input item of an image it could not decode" {
    const allocator = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator,
        \\[{"role":"user","content":"hi"},
        \\ {"type":"function_call_output","call_id":"c1","output":[{"type":"input_image","image_url":"http://example.invalid/x.png"}]}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(allocator, parsed.value, null, null, testRejectingDecoder, .{});
    defer pi.deinit();
    try std.testing.expectEqual(@as(usize, 1), pi.media_fault.?.item);
}

test "parseInput refuses an input_audio part by name" {
    const allocator = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator,
        \\[{"role":"user","content":[{"type":"input_text","text":"listen"},{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}]}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(allocator, parsed.value, null, null, testAcceptingDecoder, .{});
    defer pi.deinit();
    try std.testing.expectEqual(@as(usize, 0), pi.media_fault.?.item);
    try std.testing.expect(pi.media_fault.?.kind == .unsupported_audio);
}

test "parseInput with instructions prepends system" {
    const v: std.json.Value = .{ .string = "hi" };
    var pi = try parseInput(testing.allocator, v, "You are a pirate", null, null, .{});
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 2), pi.messages.items.len);
    try testing.expectEqualStrings("system", pi.messages.items[0].role);
    try testing.expectEqualStrings("user", pi.messages.items[1].role);
}

test "parseInput replaces stored system when fresh instructions are provided" {
    const v: std.json.Value = .{ .string = "next" };
    const prev = [_]chat_mod.Message{
        .{ .role = "system", .content = "old instructions" },
        .{ .role = "user", .content = "first" },
        .{ .role = "assistant", .content = "answer" },
    };
    var pi = try parseInput(testing.allocator, v, "new instructions", &prev, null, .{});
    defer pi.deinit();

    try testing.expectEqual(@as(usize, 4), pi.messages.items.len);
    try testing.expectEqualStrings("system", pi.messages.items[0].role);
    try testing.expectEqualStrings("new instructions", pi.messages.items[0].content);
    try testing.expectEqualStrings("user", pi.messages.items[1].role);
    try testing.expectEqualStrings("assistant", pi.messages.items[2].role);
    try testing.expectEqualStrings("user", pi.messages.items[3].role);
    for (pi.messages.items[1..]) |m| {
        try testing.expect(!std.mem.eql(u8, m.role, "system"));
    }
}

test "parseInput keeps a mid-input developer turn where it was sent" {
    // Codex sends a mid-input `developer` turn beside `instructions`; the render
    // folds it only for a template that cannot place it.
    const allocator = testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator,
        \\[{"role":"user","content":"hi"},{"role":"developer","content":"mid"},{"role":"user","content":"again"}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(allocator, parsed.value, "You are S.", null, null, .{});
    defer pi.deinit();
    const want = [_][2][]const u8{ .{ "system", "You are S." }, .{ "user", "hi" }, .{ "system", "mid" }, .{ "user", "again" } };
    try testing.expectEqual(want.len, pi.messages.items.len);
    for (want, pi.messages.items) |w, m| {
        try testing.expectEqualStrings(w[0], m.role);
        try testing.expectEqualStrings(w[1], m.content);
    }
}

test "parseInput: fresh instructions replace only the leading stored system turn" {
    const v: std.json.Value = .{ .string = "next" };
    const prev = [_]chat_mod.Message{
        .{ .role = "system", .content = "old instructions" },
        .{ .role = "user", .content = "first" },
        .{ .role = "system", .content = "mid" },
        .{ .role = "assistant", .content = "answer" },
    };
    var pi = try parseInput(testing.allocator, v, "new instructions", &prev, null, .{});
    defer pi.deinit();
    const want = [_][2][]const u8{ .{ "system", "new instructions" }, .{ "user", "first" }, .{ "system", "mid" }, .{ "assistant", "answer" }, .{ "user", "next" } };
    try testing.expectEqual(want.len, pi.messages.items.len);
    for (want, pi.messages.items) |w, m| {
        try testing.expectEqualStrings(w[0], m.role);
        try testing.expectEqualStrings(w[1], m.content);
    }
}

test "parseInput function_call + function_call_output round-trip" {
    const json =
        \\[
        \\  {"type":"message","role":"user","content":"what's the weather?"},
        \\  {"type":"function_call","call_id":"call_1","name":"get_weather","arguments":"{\"city\":\"sf\"}"},
        \\  {"type":"function_call_output","call_id":"call_1","output":"sunny"}
        \\]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    var pi = try parseInput(testing.allocator, parsed.value, null, null, null, .{});
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 3), pi.messages.items.len);
    try testing.expectEqualStrings("user", pi.messages.items[0].role);
    try testing.expectEqualStrings("assistant", pi.messages.items[1].role);
    try testing.expect(pi.messages.items[1].tool_calls != null);
    try testing.expectEqualStrings("call_1", pi.messages.items[1].tool_calls.?[0].id);
    try testing.expectEqualStrings("tool", pi.messages.items[2].role);
    try testing.expectEqualStrings("call_1", pi.messages.items[2].tool_call_id.?);
}

test "compaction blob round-trips through encode + parseInput" {
    const msgs = [_]chat_mod.Message{
        .{ .role = "user", .content = "hello there" },
        .{ .role = "assistant", .content = "hi back" },
    };
    const blob = try encodeCompactionBlob(testing.allocator, &msgs);
    defer testing.allocator.free(blob);

    // Build the input array with a compaction item carrying the blob.
    const input_json = try std.fmt.allocPrint(testing.allocator,
        \\[{{"type":"compaction","id":"cmp_1","encrypted_content":"{s}"}}]
    , .{blob});
    defer testing.allocator.free(input_json);

    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, input_json, .{});
    defer parsed.deinit();

    var pi = try parseInput(testing.allocator, parsed.value, null, null, null, .{});
    defer pi.deinit();

    try testing.expectEqual(@as(usize, 2), pi.messages.items.len);
    try testing.expectEqualStrings("user", pi.messages.items[0].role);
    try testing.expectEqualStrings("hello there", pi.messages.items[0].content);
    try testing.expectEqualStrings("assistant", pi.messages.items[1].role);
    try testing.expectEqualStrings("hi back", pi.messages.items[1].content);
}

test "L-56: encodeCompactionBlob skips tool-role turns and empty turns" {
    const msgs = [_]chat_mod.Message{
        .{ .role = "user", .content = "run lookup" },
        .{ .role = "assistant", .content = "" },
        .{ .role = "tool", .content = "{\"result\":42}", .tool_call_id = "call_1" },
        .{ .role = "assistant", .content = "The result is 42." },
    };
    const blob = try encodeCompactionBlob(testing.allocator, &msgs);
    defer testing.allocator.free(blob);

    const input_json = try std.fmt.allocPrint(testing.allocator,
        \\[{{"type":"compaction","id":"cmp_2","encrypted_content":"{s}"}}]
    , .{blob});
    defer testing.allocator.free(input_json);

    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, input_json, .{});
    defer parsed.deinit();

    var pi = try parseInput(testing.allocator, parsed.value, null, null, null, .{});
    defer pi.deinit();

    try testing.expectEqual(@as(usize, 2), pi.messages.items.len);
    try testing.expectEqualStrings("user", pi.messages.items[0].role);
    try testing.expectEqualStrings("run lookup", pi.messages.items[0].content);
    try testing.expectEqualStrings("assistant", pi.messages.items[1].role);
    try testing.expectEqualStrings("The result is 42.", pi.messages.items[1].content);
}

test "compaction with malformed envelope is silently skipped" {
    // Bad base64 + bogus inner JSON shouldn't crash, just produces no messages.
    const inputs = [_][]const u8{
        \\[{"type":"compaction","encrypted_content":"!!!not-base64!!!"}]
        ,
        \\[{"type":"compaction","encrypted_content":""}]
        ,
    };
    for (inputs) |body| {
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
        defer parsed.deinit();
        var pi = try parseInput(testing.allocator, parsed.value, null, null, null, .{});
        defer pi.deinit();
        try testing.expectEqual(@as(usize, 0), pi.messages.items.len);
    }
}

fn makeTestStored(gpa: std.mem.Allocator, id: []const u8) !*StoredResponse {
    const sr = try gpa.create(StoredResponse);
    var arena = std.heap.ArenaAllocator.init(gpa);
    sr.* = .{
        .id = try arena.allocator().dupe(u8, id),
        .created_at = 0,
        .model = try arena.allocator().dupe(u8, "m"),
        .status = try arena.allocator().dupe(u8, "completed"),
        .body_json = try arena.allocator().dupe(u8, "{}"),
        .history = &[_]chat_mod.Message{},
        .arena = arena,
    };
    return sr;
}

test "ResponseStore basic put/get/delete" {
    const gpa = testing.allocator;
    var store = ResponseStore.init(testing.io, gpa, 4);
    defer store.deinit();

    const sr = try makeTestStored(gpa, "resp_1");
    try store.put(sr);

    store.release(store.acquire("resp_1").?);
    try testing.expect(store.acquire("missing") == null);
    try testing.expectEqual(true, store.delete("resp_1"));
    try testing.expect(store.acquire("resp_1") == null);
}

test "ResponseStore evicts LRU at cap" {
    const gpa = testing.allocator;
    var store = ResponseStore.init(testing.io, gpa, 2);
    defer store.deinit();

    var ids: [3][]const u8 = undefined;
    inline for (0..3) |i| ids[i] = std.fmt.comptimePrint("id_{d}", .{i});
    for (ids) |id| {
        const sr = try makeTestStored(gpa, id);
        try store.put(sr);
    }
    // Cap is 2, inserted 3 — first one should be evicted
    try testing.expect(store.acquire("id_0") == null);
    store.release(store.acquire("id_1").?);
    store.release(store.acquire("id_2").?);
}

test "ResponseStore: a held record stays whole through its delete and its eviction, and its last release frees it" {
    const gpa = testing.allocator;
    var store = ResponseStore.init(testing.io, gpa, 1);
    defer store.deinit();
    try store.put(try makeTestStored(gpa, "a"));
    const held = store.acquire("a").?;
    const again = store.acquire("a").?;
    try testing.expect(store.delete("a"));
    try testing.expectEqualStrings("a", held.id);
    store.release(again);
    try testing.expectEqualStrings("{}", held.body_json);
    store.release(held);
    try store.put(try makeTestStored(gpa, "b"));
    const b = store.acquire("b").?;
    try store.put(try makeTestStored(gpa, "c"));
    try testing.expect(store.acquire("b") == null);
    try testing.expectEqualStrings("b", b.id);
    store.release(b);
}

/// `holds`: text the prompt must carry, so two renders that both lost it do not pass as equal.
fn expectSameQwenPrompt(actual: []const chat_mod.Message, expected: []const chat_mod.Message, holds: []const u8) !void {
    const a = testing.allocator;
    var config = (try arch_fx.qwenChatConfig(a)) orelse return error.SkipZigTest;
    defer config.dropCompiled();
    config.preserve_thinking = true;
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"integer\"}}}}}]";
    const got = try chat_mod.renderChatTemplate(a, actual, &config, tools, null, true, null, false);
    defer a.free(got);
    const want = try chat_mod.renderChatTemplate(a, expected, &config, tools, null, true, null, false);
    defer a.free(want);
    try testing.expectEqualStrings(want, got);
    try testing.expect(std.mem.indexOf(u8, got, holds) != null);
}

test "parseInput: a replayed reasoning item renders the chat-completions prompt" {
    const a = testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"role":"user","content":"compare"},
        \\ {"type":"reasoning","summary":[{"type":"summary_text","text":"inspect both"}]},
        \\ {"type":"function_call","call_id":"c1","name":"lookup","arguments":"{\"id\":1}"},
        \\ {"type":"function_call","call_id":"c2","name":"lookup","arguments":"{\"id\":2}"},
        \\ {"type":"function_call_output","call_id":"c1","output":"first"},
        \\ {"type":"function_call_output","call_id":"c2","output":"second"}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(a, parsed.value, null, null, null, .{});
    defer pi.deinit();
    const calls = [_]chat_mod.ToolCall{
        .{ .id = "c1", .name = "lookup", .arguments = "{\"id\":1}" },
        .{ .id = "c2", .name = "lookup", .arguments = "{\"id\":2}" },
    };
    const expected = [_]chat_mod.Message{
        .{ .role = "user", .content = "compare" },
        .{ .role = "assistant", .content = "", .reasoning_content = "inspect both", .tool_calls = &calls },
        .{ .role = "tool", .content = "first", .tool_call_id = "c1" },
        .{ .role = "tool", .content = "second", .tool_call_id = "c2" },
    };
    try testing.expectEqual(expected.len, pi.messages.items.len);
    try expectSameQwenPrompt(pi.messages.items, &expected, "inspect both");
}

test "parseInput: an assistant's text and parallel calls are one turn with no reasoning item before them" {
    const a = testing.allocator;
    const calls = [_]chat_mod.ToolCall{
        .{ .id = "c1", .name = "lookup", .arguments = "{\"id\":1}" },
        .{ .id = "c2", .name = "lookup", .arguments = "{\"id\":2}" },
    };
    const results = [_]chat_mod.Message{
        .{ .role = "tool", .content = "first", .tool_call_id = "c1" },
        .{ .role = "tool", .content = "second", .tool_call_id = "c2" },
    };
    const cases = [_]struct { input: []const u8, turn: chat_mod.Message }{
        .{ .input =
        \\[{"role":"user","content":"compare"},
        \\ {"type":"function_call","call_id":"c1","name":"lookup","arguments":"{\"id\":1}"},
        \\ {"type":"function_call","call_id":"c2","name":"lookup","arguments":"{\"id\":2}"},
        \\ {"type":"function_call_output","call_id":"c1","output":"first"},
        \\ {"type":"function_call_output","call_id":"c2","output":"second"}]
        , .turn = .{ .role = "assistant", .content = "", .tool_calls = &calls } },
        .{ .input =
        \\[{"role":"user","content":"compare"},
        \\ {"type":"message","role":"assistant","content":[{"type":"output_text","text":"Looking both up."}]},
        \\ {"type":"function_call","call_id":"c1","name":"lookup","arguments":"{\"id\":1}"},
        \\ {"type":"function_call","call_id":"c2","name":"lookup","arguments":"{\"id\":2}"},
        \\ {"type":"function_call_output","call_id":"c1","output":"first"},
        \\ {"type":"function_call_output","call_id":"c2","output":"second"}]
        , .turn = .{ .role = "assistant", .content = "Looking both up.", .tool_calls = &calls } },
    };
    for (cases) |case| {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, case.input, .{});
        defer parsed.deinit();
        var pi = try parseInput(a, parsed.value, null, null, null, .{});
        defer pi.deinit();
        const expected = [_]chat_mod.Message{ .{ .role = "user", .content = "compare" }, case.turn, results[0], results[1] };
        try testing.expectEqual(expected.len, pi.messages.items.len);
        try expectSameQwenPrompt(pi.messages.items, &expected, "second");
    }
}

test "parseInput: two assistant texts in a row stay two turns, and calls join the later one" {
    const a = testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"role":"user","content":"compare"},
        \\ {"type":"message","role":"assistant","content":[{"type":"output_text","text":"One."}]},
        \\ {"type":"message","role":"assistant","content":[{"type":"output_text","text":"Two."}]},
        \\ {"type":"function_call","call_id":"c1","name":"lookup","arguments":"{}"}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(a, parsed.value, null, null, null, .{});
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 3), pi.messages.items.len);
    try testing.expectEqualStrings("One.", pi.messages.items[1].content);
    try testing.expect(pi.messages.items[1].tool_calls == null);
    try testing.expectEqualStrings("Two.", pi.messages.items[2].content);
    try testing.expectEqualStrings("c1", pi.messages.items[2].tool_calls.?[0].id);
}

test "parseInput: an unreadable reasoning item is dropped without an error" {
    const a = testing.allocator;
    for ([_][]const u8{
        \\{"type":"reasoning","encrypted_content":"opaque","summary":[{"type":"summary_text","text":"s"}]}
        ,
        \\{"type":"reasoning","encrypted_content":17}
        ,
        \\{"type":"reasoning","summary":"invalid"}
        ,
        \\{"type":"reasoning","content":[{"type":"unknown","text":"lost"}]}
        ,
        \\{"type":"reasoning","summary":[]}
        ,
        \\{"type":"reasoning"}
        ,
    }) |bad| {
        const json = try std.fmt.allocPrint(a, "[{{\"role\":\"user\",\"content\":\"hi\"}},{s},{{\"role\":\"assistant\",\"content\":\"hello\"}}]", .{bad});
        defer a.free(json);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        var pi = try parseInput(a, parsed.value, null, null, null, .{});
        defer pi.deinit();
        try testing.expectEqual(@as(usize, 2), pi.messages.items.len);
        try testing.expectEqualStrings("hello", pi.messages.items[1].content);
        try testing.expect(pi.messages.items[1].reasoning_content == null);
    }
}

test "parseInput: reasoning joins the assistant message that follows it" {
    const a = testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"role":"user","content":"q"},
        \\ {"type":"reasoning","content":[{"type":"reasoning_text","text":"think"},{"type":"reasoning_text","text":"hard"}]},
        \\ {"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]},
        \\ {"role":"user","content":"next"}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(a, parsed.value, null, null, null, .{});
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 3), pi.messages.items.len);
    try testing.expectEqualStrings("answer", pi.messages.items[1].content);
    // Reasoning parts join as a message's text parts do (`chat.TextJoin`).
    try testing.expectEqualStrings("think\nhard", pi.messages.items[1].reasoning_content.?);
}

test "parseInput: a function_call whose arguments are a JSON object keeps them" {
    const a = testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\[{"role":"user","content":"q"},
        \\ {"type":"function_call","call_id":"c1","name":"f","arguments":{"path":"a.txt","n":2}},
        \\ {"type":"function_call","call_id":"c2","name":"g","arguments":"{\"k\":1}"},
        \\ {"type":"function_call","call_id":"c3","name":"h","arguments":7}]
    , .{});
    defer parsed.deinit();
    var pi = try parseInput(a, parsed.value, null, null, null, .{});
    defer pi.deinit();
    var args: [3][]const u8 = undefined;
    var n: usize = 0;
    for (pi.messages.items) |m| if (m.tool_calls) |tcs| for (tcs) |tc| {
        args[n] = tc.arguments;
        n += 1;
    };
    try testing.expectEqual(@as(usize, 3), n);
    try testing.expectEqualStrings("{\"path\":\"a.txt\",\"n\":2}", args[0]);
    try testing.expectEqualStrings("{\"k\":1}", args[1]);
    try testing.expectEqualStrings("{}", args[2]);
}

test "EVERY JSON string escaper survives bytes that are not valid UTF-8" {
    // Class guard over the three escapers (OpenAI/Anthropic, Responses, the prompt
    // render): one passing bytes through loses a whole reply.
    const a = std.testing.allocator;
    const cases = [_][]const u8{
        "near\xe8\x91\xe4\xb8\x89 in", // 3-byte lead, one continuation, then another lead
        "\xff\xfe", // never-valid lead bytes
        "tail\xf0\x9f", // first half of a 4-byte emoji, cut by max_tokens
    };
    for (cases) |bad| {
        const a1 = try json_text.jsonEscape(a, bad);
        defer a.free(a1);
        try std.testing.expect(std.unicode.utf8ValidateSlice(a1));

        var buf = std.ArrayList(u8).empty;
        defer buf.deinit(a);
        try json_text.appendJsonString(a, &buf, bad);
        try std.testing.expect(std.unicode.utf8ValidateSlice(buf.items));
        try std.testing.expectEqualStrings(buf.items, a1);
    }
    // Valid input is passed through byte for byte.
    const good = try json_text.jsonEscape(a, "héllo \u{1F600}");
    defer a.free(good);
    try std.testing.expectEqualStrings("\"héllo \u{1F600}\"", good);
}

test "responses: a forced tool_choice is committed at the answer boundary on every family" {
    const a = std.testing.allocator;
    const wire =
        \\[{"type":"function","name":"get_time","parameters":{"type":"object","properties":{"timezone":{"type":"string"}}}},
        \\ {"type":"function","name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, wire, .{});
    defer parsed.deinit();
    const tools = try buildToolsJson(a, parsed.value.array);
    defer a.free(tools);
    try request_arm.expectSurfaceForcesCall("{\"type\":\"function\",\"name\":\"get_time\"}", tools, "get_time");
    try request_arm.expectSurfaceForcesCall("\"required\"", tools, null);
}

test "H-03: parseInput builds consecutive function_call tool_calls in linear heap memory" {
    const a = testing.allocator;
    const n_calls: usize = 500;
    var body = std.ArrayList(u8).empty;
    defer body.deinit(a);
    try body.appendSlice(a, "[{\"role\":\"user\",\"content\":\"go\"}");
    var tmp: [128]u8 = undefined;
    for (0..n_calls) |i| {
        try body.appendSlice(a, try std.fmt.bufPrint(&tmp, ",{{\"type\":\"function_call\",\"call_id\":\"c{d}\",\"name\":\"lookup\",\"arguments\":\"{{}}\"}}", .{i}));
    }
    try body.append(a, ']');
    const parsed = try std.json.parseFromSlice(std.json.Value, a, body.items, .{});
    defer parsed.deinit();

    var pi = try parseInput(a, parsed.value, null, null, null, .{});
    defer pi.deinit();
    try testing.expectEqual(@as(usize, 2), pi.messages.items.len);
    try testing.expectEqual(n_calls, pi.messages.items[1].tool_calls.?.len);
    // Linear accumulation keeps a single owned slice of N calls, never O(N^2) intermediate copies.
    try testing.expectEqual(@as(usize, 1), pi.owned_tool_calls.items.len);
    var retained_slots: usize = 0;
    for (pi.owned_tool_calls.items) |s| retained_slots += s.len;
    try testing.expectEqual(n_calls, retained_slots);

    // Over-cap input arrays are rejected by parseInput as well.
    var over = std.json.Array.init(a);
    defer over.deinit();
    try over.appendNTimes(.null, MAX_INPUT_ITEMS + 1);
    try expectError(error.TooManyInputItems, parseInput(a, .{ .array = over }, null, null, null, .{}));
}

test "H-06: makeId generates 128-bit CSPRNG hex IDs without predictable timestamp or counter" {
    const a = testing.allocator;
    const id1 = try makeId(testing.io, a, "resp");
    defer a.free(id1);
    const id2 = try makeId(testing.io, a, "resp");
    defer a.free(id2);

    try testing.expect(std.mem.startsWith(u8, id1, "resp_"));
    try testing.expectEqual("resp_".len + 32, id1.len);
    try testing.expectEqual("resp_".len + 32, id2.len);
    for (id1["resp_".len..]) |c| {
        try testing.expect((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'));
    }
    try testing.expect(!std.mem.eql(u8, id1, id2));
}

test "M-15: ResponseStore enforces byte budget and evicts LRU before count cap" {
    const gpa = testing.allocator;
    var store = ResponseStore.init(testing.io, gpa, 256);
    defer store.deinit();

    // 20 entries x 4 MiB = 80 MiB exceeds the 64 MiB default byte budget even though 20 < 256.
    const chunk_len: usize = 4 * 1024 * 1024;
    var id_buf: [32]u8 = undefined;
    for (0..20) |i| {
        const sr = try gpa.create(StoredResponse);
        errdefer gpa.destroy(sr);
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const aa = arena.allocator();
        const id = try std.fmt.bufPrint(&id_buf, "big_{d}", .{i});
        const payload = try aa.alloc(u8, chunk_len);
        @memset(payload, 'a');
        sr.* = .{
            .id = try aa.dupe(u8, id),
            .created_at = 0,
            .model = try aa.dupe(u8, "m"),
            .status = try aa.dupe(u8, "completed"),
            .body_json = payload,
            .history = &[_]chat_mod.Message{},
            .arena = arena,
        };
        try store.put(sr);
    }
    // Oldest entries must have been evicted by the byte budget before hitting the 256 count cap.
    if (store.acquire("big_0")) |sr| {
        store.release(sr);
        return error.ExpectedEvictedByByteCap;
    }
    const newest = store.acquire("big_19") orelse return error.ExpectedNewestRetained;
    store.release(newest);
    try testing.expect(store.usedBytes() <= ResponseStore.default_max_bytes);

    // Tight byte-cap edge cases: LRU touch protection, delete accounting, and oversized single-entry rejection.
    const makeSized = struct {
        fn build(alloc: std.mem.Allocator, id: []const u8, payload_len: usize) !*StoredResponse {
            const sr = try alloc.create(StoredResponse);
            errdefer alloc.destroy(sr);
            var arena = std.heap.ArenaAllocator.init(alloc);
            errdefer arena.deinit();
            const aa = arena.allocator();
            const payload = try aa.alloc(u8, payload_len);
            @memset(payload, 'z');
            sr.* = .{
                .id = try aa.dupe(u8, id),
                .created_at = 0,
                .model = try aa.dupe(u8, "m"),
                .status = try aa.dupe(u8, "completed"),
                .body_json = payload,
                .history = &[_]chat_mod.Message{},
                .arena = arena,
            };
            return sr;
        }
    }.build;

    const one = try makeSized(gpa, "s1", 512);
    const one_bytes = one.approxBytes();
    var tight = ResponseStore.initWithByteCap(testing.io, gpa, 64, one_bytes * 2 + 64);
    defer tight.deinit();

    try tight.put(one);
    try tight.put(try makeSized(gpa, "s2", 512));
    // Touch s1 so s2 becomes the LRU victim when s3 pushes over byte cap.
    tight.release(tight.acquire("s1").?);
    try tight.put(try makeSized(gpa, "s3", 512));
    try testing.expect(tight.acquire("s2") == null);
    tight.release(tight.acquire("s1").?);
    tight.release(tight.acquire("s3").?);
    try testing.expect(tight.usedBytes() <= tight.max_bytes);

    // A single entry exceeding max_bytes is dropped without evicting s1/s3 or leaking.
    try tight.put(try makeSized(gpa, "huge", one_bytes * 4));
    try testing.expect(tight.acquire("huge") == null);
    tight.release(tight.acquire("s1").?);
    tight.release(tight.acquire("s3").?);
    try testing.expect(tight.delete("s1"));
    try testing.expect(tight.delete("s3"));
    try testing.expectEqual(@as(usize, 0), tight.usedBytes());
}

test "L-89: parseInput refuses missing or empty call_id or name on function_call and function_call_output" {
    const a = testing.allocator;
    const Case = struct { input: []const u8, want: anyerror };
    for ([_]Case{
        .{ .input = "[{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\"}]", .want = error.MissingCallId },
        .{ .input = "[{\"type\":\"function_call\",\"call_id\":\"\",\"name\":\"f\",\"arguments\":\"{}\"}]", .want = error.MissingCallId },
        .{ .input = "[{\"type\":\"function_call\",\"call_id\":\"c1\",\"arguments\":\"{}\"}]", .want = error.MissingToolName },
        .{ .input = "[{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"\",\"arguments\":\"{}\"}]", .want = error.MissingToolName },
        .{ .input = "[{\"type\":\"function_call_output\",\"output\":\"ok\"}]", .want = error.MissingCallId },
        .{ .input = "[{\"type\":\"function_call_output\",\"call_id\":\"\",\"output\":\"ok\"}]", .want = error.MissingCallId },
    }) |c| {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, c.input, .{});
        defer parsed.deinit();
        if (parseInput(a, parsed.value, null, null, null, .{})) |*pi_ok| {
            var pi = pi_ok.*;
            pi.deinit();
            return error.TestExpectedError;
        } else |err| {
            try testing.expectEqual(c.want, err);
        }
    }
}
