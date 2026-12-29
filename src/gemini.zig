//! Pure host-tier Gemini API dialect (`/v1beta/models/{model}:{action}`).
//!
//! Strictly MLX-free L4 host leaf (`scripts/lint/server_ingress_layer.zig`, `src/tests_host.zig`):
//! path/action parsing, request validation and translation into `chat.Message`s and canonical
//! OpenAI-shaped `tools_json`, legacy Gemini schema normalization, and streaming/non-streaming/
//! countTokens JSON formatters. HTTP plumbing and generation live in `src/gemini_api.zig`.
const std = @import("std");
const chat_mod = @import("text_chat.zig").chat;
const json_schema = @import("text_chat.zig").json_schema;
const json_text = @import("text/json_text.zig");
const request_parse = @import("request_parse.zig");
const stop_sequences = @import("text_chat.zig").stop_sequences;
const tool_calls_mod = @import("text_chat.zig").tool_calls;
const expectError = @import("test_expect.zig").expectError;

/// First non-null JSON value among aliased keys (`a`, then `b`): an explicit JSON
/// `null` under the camelCase key must not shadow a snake_case (or legacy) alias
/// that SDKs/proxies filled in, and vice versa.
fn getNonNull(obj: std.json.ObjectMap, a: []const u8, b: []const u8) ?std.json.Value {
    if (obj.get(a)) |v| if (v != .null) return v;
    if (obj.get(b)) |v| if (v != .null) return v;
    return null;
}

pub const MODELS_PREFIX = "/v1beta/models/";

pub const Action = enum {
    generate,
    stream,
    count_tokens,
};

pub const ModelAction = struct {
    model: []const u8,
    action: Action,
};

pub const AltMode = enum {
    sse,
    json_array,
    invalid,
};

/// Parse `/v1beta/models/<model>:<action>` (with optional query string stripped).
/// `<model>` is everything between `/v1beta/models/` and the final `:`, supporting
/// slash-containing IDs (`org/repo`, verbatim or `%2F`-encoded). Rejects empty models,
/// invalid percent escapes, control bytes, backslashes, and `.` / `..` path segments.
pub fn parseModelAction(path: []const u8, model_buf: []u8) ?ModelAction {
    const clean = if (std.mem.indexOfScalar(u8, path, '?')) |q| path[0..q] else path;
    if (!std.mem.startsWith(u8, clean, MODELS_PREFIX)) return null;
    const rest = clean[MODELS_PREFIX.len..];
    const colon = std.mem.lastIndexOfScalar(u8, rest, ':') orelse return null;
    const raw_model = rest[0..colon];
    const action_str = rest[colon + 1 ..];
    const action: Action = if (std.mem.eql(u8, action_str, "generateContent"))
        .generate
    else if (std.mem.eql(u8, action_str, "streamGenerateContent"))
        .stream
    else if (std.mem.eql(u8, action_str, "countTokens"))
        .count_tokens
    else
        return null;

    const model = decodeModelSegment(raw_model, model_buf) orelse return null;
    return .{ .model = model, .action = action };
}

fn decodeModelSegment(raw: []const u8, out: []u8) ?[]const u8 {
    if (raw.len == 0) return null;
    var n: usize = 0;
    var i: usize = 0;
    while (i < raw.len) {
        var b: u8 = raw[i];
        if (b == '%') {
            if (i + 2 >= raw.len) return null;
            const hi = std.fmt.charToDigit(raw[i + 1], 16) catch return null;
            const lo = std.fmt.charToDigit(raw[i + 2], 16) catch return null;
            b = (hi << 4) | lo;
            i += 3;
        } else {
            i += 1;
        }
        if (b < 0x20 or b == 0x7f or b == '\\') return null;
        if (n >= out.len) return null;
        out[n] = b;
        n += 1;
    }
    const decoded = out[0..n];
    if (decoded.len == 0 or decoded[0] == '/' or decoded[decoded.len - 1] == '/') return null;
    var segs = std.mem.splitScalar(u8, decoded, '/');
    while (segs.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return null;
    }
    return decoded;
}

/// Inspect `?alt=...` on `:streamGenerateContent`: `alt=sse` streams SSE (`data: {...}\n\n`),
/// omitted or `alt=json` streams a JSON array, and any other value is invalid (400).
pub fn streamAltMode(raw_path: []const u8) AltMode {
    const qpos = std.mem.indexOfScalar(u8, raw_path, '?') orelse return .json_array;
    var it = std.mem.splitScalar(u8, raw_path[qpos + 1 ..], '&');
    var mode: AltMode = .json_array;
    while (it.next()) |pair| {
        const eq = std.mem.indexOfScalar(u8, pair, '=') orelse continue;
        if (!std.mem.eql(u8, pair[0..eq], "alt")) continue;
        const val = pair[eq + 1 ..];
        if (std.mem.eql(u8, val, "sse")) {
            mode = .sse;
        } else if (std.mem.eql(u8, val, "json")) {
            mode = .json_array;
        } else {
            return .invalid;
        }
    }
    return mode;
}

/// Decode a single `data:image/...;base64,...` URL into preprocessed pixels (provided by
/// L5 `request_media.decodeImageUrlInto` so this L4 leaf stays MLX/stb-free).
pub const ImageUrlDecoder = *const fn (
    allocator: std.mem.Allocator,
    list: *std.ArrayList(chat_mod.ImageData),
    url: []const u8,
    vp: chat_mod.VisionPreproc,
) ?[]const u8;

pub const ThinkingConfig = struct {
    present: bool = false,
    include_thoughts: bool = true,
    budget: ?i32 = null,
    level: ?[]const u8 = null,
};

pub const GenerationConfig = struct {
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?u32 = null,
    max_output_tokens: ?u32 = null,
    seed: ?u64 = null,
    stop_sequences: std.ArrayList([]const u8) = .empty,
    response_json: bool = false,
    response_schema_json: ?[]u8 = null,
    thinking: ThinkingConfig = .{},
};

pub const ParsedRequest = struct {
    allocator: std.mem.Allocator,
    messages: std.ArrayList(chat_mod.Message) = .empty,
    owned_strings: std.ArrayList([]const u8) = .empty,
    owned_tool_calls: std.ArrayList([]chat_mod.ToolCall) = .empty,
    owned_images: std.ArrayList([]chat_mod.ImageData) = .empty,
    owned_parts: std.ArrayList([]chat_mod.MediaPart) = .empty,
    tools_json: ?[]u8 = null,
    tool_choice: tool_calls_mod.ToolChoice = .auto,
    allowed_function_names: std.ArrayList([]const u8) = .empty,
    gen: GenerationConfig = .{},
    cache_prompt: ?bool = null,
    n_images: usize = 0,
    media_fault: ?[]u8 = null,

    pub fn deinit(self: *ParsedRequest) void {
        const a = self.allocator;
        for (self.owned_strings.items) |s| a.free(s);
        for (self.owned_tool_calls.items) |tcs| a.free(tcs);
        for (self.owned_images.items) |imgs| {
            for (imgs) |img| a.free(img.pixels);
            a.free(imgs);
        }
        for (self.owned_parts.items) |parts| a.free(parts);
        if (self.tools_json) |tj| a.free(tj);
        if (self.gen.response_schema_json) |sj| a.free(sj);
        if (self.media_fault) |mf| a.free(mf);
        self.owned_strings.deinit(a);
        self.owned_tool_calls.deinit(a);
        self.owned_images.deinit(a);
        self.owned_parts.deinit(a);
        self.allowed_function_names.deinit(a);
        self.gen.stop_sequences.deinit(a);
        self.messages.deinit(a);
    }
};

pub const ParseOutcome = union(enum) {
    ok: ParsedRequest,
    fault: []u8,
};

fn makeFault(allocator: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !ParseOutcome {
    return .{ .fault = try std.fmt.allocPrint(allocator, fmt, args) };
}

const DeclaredTool = struct {
    name: []const u8,
    json: []u8,
};

const PendingCallQueue = struct {
    ids: std.ArrayList([]const u8) = .empty,
    head: usize = 0,
};

/// Per-function-name FIFO queue of preceding `functionCall` IDs so ID-less
/// `functionResponse` turns (standard `google-genai` SDK behavior) correlate
/// cleanly with synthesized `call_1`, `call_2`, ... IDs.
const PendingCalls = struct {
    by_name: std.StringHashMap(PendingCallQueue),

    fn init(allocator: std.mem.Allocator) PendingCalls {
        return .{ .by_name = std.StringHashMap(PendingCallQueue).init(allocator) };
    }

    fn deinit(self: *PendingCalls, allocator: std.mem.Allocator) void {
        var it = self.by_name.valueIterator();
        while (it.next()) |q| q.ids.deinit(allocator);
        self.by_name.deinit();
    }

    fn push(self: *PendingCalls, allocator: std.mem.Allocator, name: []const u8, id: []const u8) !void {
        const gop = try self.by_name.getOrPut(name);
        if (!gop.found_existing) gop.value_ptr.* = .{};
        try gop.value_ptr.ids.append(allocator, id);
    }

    fn popByName(self: *PendingCalls, name: []const u8) ?[]const u8 {
        const q = self.by_name.getPtr(name) orelse return null;
        while (q.head < q.ids.items.len) {
            const id = q.ids.items[q.head];
            q.head += 1;
            if (id.len > 0) return id;
        }
        return null;
    }

    fn markMatched(self: *PendingCalls, name: []const u8, id: []const u8) void {
        if (name.len > 0) {
            if (self.by_name.getPtr(name)) |q| {
                for (q.ids.items[q.head..]) |*slot| {
                    if (std.mem.eql(u8, slot.*, id)) {
                        slot.* = "";
                        while (q.head < q.ids.items.len and q.ids.items[q.head].len == 0) q.head += 1;
                        return;
                    }
                }
            }
            return;
        }
        var it = self.by_name.valueIterator();
        while (it.next()) |q| {
            for (q.ids.items[q.head..]) |*slot| {
                if (std.mem.eql(u8, slot.*, id)) {
                    slot.* = "";
                    while (q.head < q.ids.items.len and q.ids.items[q.head].len == 0) q.head += 1;
                    return;
                }
            }
        }
    }
};

/// Parse and strictly validate a Gemini `:generateContent` / `:streamGenerateContent` /
/// `:countTokens` JSON request object into `chat.Message`s, canonical OpenAI-shaped
/// `tools_json`, `ToolChoice`, and `GenerationConfig`.
pub fn parseRequest(
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    image_decoder: ?ImageUrlDecoder,
    vp: chat_mod.VisionPreproc,
) !ParseOutcome {
    var req: ParsedRequest = .{ .allocator = allocator };
    errdefer req.deinit();

    // 1. Optional `systemInstruction` (or `system_instruction`) -> leading system turn.
    if (getNonNull(root, "systemInstruction", "system_instruction")) |sys_val| {
        if (try parseSystemInstruction(allocator, &req, sys_val)) |fault| {
            req.deinit();
            return .{ .fault = fault };
        }
    }

    // 2. Required `contents` array.
    const contents_val = root.get("contents") orelse {
        req.deinit();
        return makeFault(allocator, "'contents' is required", .{});
    };
    const contents_arr = switch (contents_val) {
        .array => |arr| arr.items,
        else => {
            req.deinit();
            return makeFault(allocator, "'contents' must be an array", .{});
        },
    };
    if (contents_arr.len == 0) {
        req.deinit();
        return makeFault(allocator, "'contents' must not be empty", .{});
    }
    if (contents_arr.len > request_parse.MAX_INPUT_ITEMS) {
        req.deinit();
        return makeFault(allocator, "'contents' may have at most {d} items", .{request_parse.MAX_INPUT_ITEMS});
    }

    var next_call_seq: usize = 1;
    var total_parts: usize = 0;
    var pending_calls = PendingCalls.init(allocator);
    defer pending_calls.deinit(allocator);
    for (contents_arr, 0..) |item, idx| {
        const obj = switch (item) {
            .object => |o| o,
            else => {
                req.deinit();
                return makeFault(allocator, "'contents[{d}]' must be an object", .{idx});
            },
        };
        if (try parseContentItem(allocator, &req, obj, idx, &next_call_seq, &total_parts, &pending_calls, image_decoder, vp)) |fault| {
            req.deinit();
            return .{ .fault = fault };
        }
    }

    // 3. Optional `tools` array (`functionDeclarations[]`).
    var declared = std.StringHashMap(void).init(allocator);
    defer declared.deinit();
    var declared_tools: std.ArrayList(DeclaredTool) = .empty;
    defer {
        for (declared_tools.items) |dt| allocator.free(dt.json);
        declared_tools.deinit(allocator);
    }
    if (root.get("tools")) |tools_val| {
        if (try parseTools(allocator, tools_val, &declared, &declared_tools)) |fault| {
            req.deinit();
            return .{ .fault = fault };
        }
    }

    // 4. Optional `toolConfig`.
    var allowed_set = std.StringHashMap(void).init(allocator);
    defer allowed_set.deinit();
    if (getNonNull(root, "toolConfig", "tool_config")) |tc_val| {
        if (try parseToolConfig(allocator, &req, tc_val, &declared, &allowed_set)) |fault| {
            req.deinit();
            return .{ .fault = fault };
        }
    }

    // Assemble `tools_json` after `toolConfig` so `allowedFunctionNames` filters the declared
    // toolset (preserving declaration order) instead of silently exposing disallowed tools.
    if (declared_tools.items.len > 0) {
        const filter_allowed = allowed_set.count() > 0;
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        try out.append(allocator, '[');
        var emitted: usize = 0;
        for (declared_tools.items) |dt| {
            if (filter_allowed and !allowed_set.contains(dt.name)) continue;
            if (emitted > 0) try out.append(allocator, ',');
            try out.appendSlice(allocator, dt.json);
            emitted += 1;
        }
        if (emitted > 0) {
            try out.append(allocator, ']');
            req.tools_json = try out.toOwnedSlice(allocator);
        } else {
            out.deinit(allocator);
        }
    }

    // 5. Optional `generationConfig`.
    if (getNonNull(root, "generationConfig", "generation_config")) |gc_val| {
        if (try parseGenerationConfig(allocator, &req, gc_val)) |fault| {
            req.deinit();
            return .{ .fault = fault };
        }
    }

    // 6. Optional top-level `cache_prompt` boolean (llama.cpp convention).
    if (root.get("cache_prompt")) |cp_val| switch (cp_val) {
        .null => {},
        .bool => |b| req.cache_prompt = b,
        else => {
            req.deinit();
            return makeFault(allocator, "'cache_prompt' must be a boolean", .{});
        },
    };

    return .{ .ok = req };
}

fn parseSystemInstruction(
    allocator: std.mem.Allocator,
    req: *ParsedRequest,
    val: std.json.Value,
) !?[]u8 {
    switch (val) {
        .null => return null,
        .string => |s| {
            if (s.len > 0) {
                if (req.messages.items.len >= request_parse.MAX_INPUT_ITEMS) {
                    return try std.fmt.allocPrint(allocator, "'contents' expands to more than {d} messages", .{request_parse.MAX_INPUT_ITEMS});
                }
                try req.messages.append(allocator, .{ .role = "system", .content = s });
            }
            return null;
        },
        .object => |obj| {
            const parts_val = obj.get("parts") orelse return null;
            const parts = switch (parts_val) {
                .null => return null,
                .array => |a| a.items,
                else => return try std.fmt.allocPrint(allocator, "'systemInstruction.parts' must be an array", .{}),
            };
            if (parts.len > request_parse.MAX_INPUT_ITEMS) {
                return try std.fmt.allocPrint(allocator, "'systemInstruction.parts' may have at most {d} items", .{request_parse.MAX_INPUT_ITEMS});
            }
            var join: chat_mod.TextJoin = .{};
            defer join.deinit(allocator);
            for (parts, 0..) |part, i| {
                const pobj = switch (part) {
                    .object => |o| o,
                    else => return try std.fmt.allocPrint(allocator, "'systemInstruction.parts[{d}]' must be an object", .{i}),
                };
                if (pobj.get("text")) |tv| {
                    switch (tv) {
                        .null => {},
                        .string => |s| try join.add(allocator, s),
                        else => return try std.fmt.allocPrint(allocator, "'systemInstruction.parts[{d}].text' must be a string", .{i}),
                    }
                }
            }
            try req.owned_strings.ensureUnusedCapacity(allocator, 1);
            const joined = try join.finish(allocator);
            if (joined.owned) req.owned_strings.appendAssumeCapacity(joined.text);
            if (joined.text.len > 0) {
                if (req.messages.items.len >= request_parse.MAX_INPUT_ITEMS) {
                    return try std.fmt.allocPrint(allocator, "'contents' expands to more than {d} messages", .{request_parse.MAX_INPUT_ITEMS});
                }
                try req.messages.append(allocator, .{ .role = "system", .content = joined.text });
            }
            return null;
        },
        else => return try std.fmt.allocPrint(allocator, "'systemInstruction' must be an object", .{}),
    }
}

const TurnAccumulator = struct {
    role: []const u8,
    text: chat_mod.TextJoin = .{},
    thought: chat_mod.TextJoin = .{},
    calls: std.ArrayList(chat_mod.ToolCall) = .empty,
    images: std.ArrayList(chat_mod.ImageData) = .empty,
    media_parts: std.ArrayList(chat_mod.MediaPart) = .empty,
    has_any: bool = false,

    fn deinit(self: *TurnAccumulator, allocator: std.mem.Allocator) void {
        self.text.deinit(allocator);
        self.thought.deinit(allocator);
        self.calls.deinit(allocator);
        for (self.images.items) |img| allocator.free(img.pixels);
        self.images.deinit(allocator);
        self.media_parts.deinit(allocator);
    }

    fn flush(self: *TurnAccumulator, allocator: std.mem.Allocator, req: *ParsedRequest) !?[]u8 {
        if (!self.has_any) return null;
        if (req.messages.items.len >= request_parse.MAX_INPUT_ITEMS) {
            return try std.fmt.allocPrint(allocator, "'contents' expands to more than {d} messages", .{request_parse.MAX_INPUT_ITEMS});
        }

        // Reserve destination capacity upfront so ownership transfers from `self` into `req`
        // cannot leak slices (or decoded `img.pixels`) if an append would otherwise OOM.
        try req.owned_strings.ensureUnusedCapacity(allocator, 2);
        if (self.calls.items.len > 0) try req.owned_tool_calls.ensureUnusedCapacity(allocator, 1);
        if (self.images.items.len > 0) try req.owned_images.ensureUnusedCapacity(allocator, 1);
        if (self.media_parts.items.len > 0) try req.owned_parts.ensureUnusedCapacity(allocator, 1);
        try req.messages.ensureUnusedCapacity(allocator, 1);

        const text_j = try self.text.finish(allocator);
        if (text_j.owned) req.owned_strings.appendAssumeCapacity(text_j.text);
        const thought_j = try self.thought.finish(allocator);
        if (thought_j.owned) req.owned_strings.appendAssumeCapacity(thought_j.text);

        var msg: chat_mod.Message = .{
            .role = self.role,
            .content = text_j.text,
        };
        if (std.mem.eql(u8, self.role, "assistant") and thought_j.text.len > 0) {
            msg.reasoning_content = thought_j.text;
        }
        if (self.calls.items.len > 0) {
            const owned_calls = try self.calls.toOwnedSlice(allocator);
            req.owned_tool_calls.appendAssumeCapacity(owned_calls);
            msg.tool_calls = owned_calls;
        }
        if (self.images.items.len > 0) {
            const owned_imgs = try self.images.toOwnedSlice(allocator);
            req.owned_images.appendAssumeCapacity(owned_imgs);
            msg.images = owned_imgs;
        }
        if (self.media_parts.items.len > 0) {
            const owned_mp = try self.media_parts.toOwnedSlice(allocator);
            req.owned_parts.appendAssumeCapacity(owned_mp);
            msg.media_parts = owned_mp;
        }
        req.messages.appendAssumeCapacity(msg);

        self.text = .{};
        self.thought = .{};
        self.calls = .empty;
        self.images = .empty;
        self.media_parts = .empty;
        self.has_any = false;
        return null;
    }
};

fn parseContentItem(
    allocator: std.mem.Allocator,
    req: *ParsedRequest,
    obj: std.json.ObjectMap,
    idx: usize,
    next_call_seq: *usize,
    total_parts: *usize,
    pending_calls: *PendingCalls,
    image_decoder: ?ImageUrlDecoder,
    vp: chat_mod.VisionPreproc,
) !?[]u8 {
    const raw_role: []const u8 = if (obj.get("role")) |rv| switch (rv) {
        .null => "user",
        .string => |s| s,
        else => return try std.fmt.allocPrint(allocator, "'contents[{d}].role' must be a string", .{idx}),
    } else "user";

    const mapped_role: []const u8 = if (std.mem.eql(u8, raw_role, "user"))
        "user"
    else if (std.mem.eql(u8, raw_role, "model"))
        "assistant"
    else if (std.mem.eql(u8, raw_role, "system"))
        "system"
    else
        return try std.fmt.allocPrint(allocator, "'contents[{d}].role' has unsupported value \"{s}\" (expected \"user\" or \"model\")", .{ idx, request_parse.utf8Prefix(raw_role, 32) });

    const parts_val = obj.get("parts") orelse return try std.fmt.allocPrint(allocator, "'contents[{d}].parts' is required", .{idx});
    const parts = switch (parts_val) {
        .array => |a| a.items,
        else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts' must be an array", .{idx}),
    };
    if (parts.len > request_parse.MAX_INPUT_ITEMS or total_parts.* +| parts.len > request_parse.MAX_INPUT_ITEMS) {
        return try std.fmt.allocPrint(allocator, "'contents' may have at most {d} total parts", .{request_parse.MAX_INPUT_ITEMS});
    }
    total_parts.* += parts.len;

    var acc: TurnAccumulator = .{ .role = mapped_role };
    defer acc.deinit(allocator);

    for (parts, 0..) |part, pidx| {
        const pobj = switch (part) {
            .object => |o| o,
            else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}]' must be an object", .{ idx, pidx }),
        };

        const is_thought: bool = if (pobj.get("thought")) |tv| switch (tv) {
            .null => false,
            .bool => |b| b,
            else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].thought' must be a boolean", .{ idx, pidx }),
        } else false;

        // `agy` sends `functionResponse` parts under `role: "model"` (while standard Gemini
        // SDKs send them under `role: "user"`), and places parallel responses in one `parts[]`.
        // Always flush prior turn parts and emit one `role: "tool"` message per `functionResponse`.
        if (getNonNull(pobj, "functionResponse", "function_response")) |fr_val| {
            switch (fr_val) {
                .null => {},
                .object => |fr| {
                    if (try acc.flush(allocator, req)) |fault| return fault;
                    if (try appendFunctionResponse(allocator, req, fr, idx, pidx, pending_calls)) |fault| return fault;
                    continue;
                },
                else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].functionResponse' must be an object", .{ idx, pidx }),
            }
        }

        if (getNonNull(pobj, "functionCall", "function_call")) |fc_val| {
            switch (fc_val) {
                .null => {},
                .object => |fc| {
                    if (!std.mem.eql(u8, mapped_role, "assistant")) {
                        return try std.fmt.allocPrint(
                            allocator,
                            "'contents[{d}].parts[{d}].functionCall' is only allowed when role is \"model\" (got \"{s}\")",
                            .{ idx, pidx, request_parse.utf8Prefix(raw_role, 32) },
                        );
                    }
                    if (try appendFunctionCall(allocator, req, &acc, fc, idx, pidx, next_call_seq, pending_calls)) |fault| return fault;
                    continue;
                },
                else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].functionCall' must be an object", .{ idx, pidx }),
            }
        }

        if (getNonNull(pobj, "inlineData", "inline_data")) |id_val| {
            switch (id_val) {
                .null => {},
                .object => |inl| {
                    if (try appendInlineData(allocator, req, &acc, inl, idx, pidx, image_decoder, vp)) |fault| return fault;
                    continue;
                },
                else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].inlineData' must be an object", .{ idx, pidx }),
            }
        }

        if (getNonNull(pobj, "fileData", "file_data")) |fd_val| {
            switch (fd_val) {
                .null => {},
                else => {
                    if (req.media_fault == null) {
                        req.media_fault = try std.fmt.allocPrint(allocator, "contents[{d}]: fileData URIs are not supported; pass inlineData with base64 image/* bytes", .{idx});
                    }
                    continue;
                },
            }
        }

        if (pobj.get("text")) |text_val| {
            switch (text_val) {
                .null => {},
                .string => |s| {
                    if (is_thought) {
                        if (std.mem.eql(u8, mapped_role, "assistant") and s.len > 0) {
                            try acc.thought.add(allocator, s);
                            acc.has_any = true;
                        }
                    } else {
                        try acc.text.add(allocator, s);
                        acc.has_any = true;
                    }
                },
                else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].text' must be a string", .{ idx, pidx }),
            }
        }
        // Incoming `thoughtSignature` / `thought_signature` fields are ignored cleanly.
    }

    if (try acc.flush(allocator, req)) |fault| return fault;
    return null;
}

fn appendFunctionCall(
    allocator: std.mem.Allocator,
    req: *ParsedRequest,
    acc: *TurnAccumulator,
    fc: std.json.ObjectMap,
    idx: usize,
    pidx: usize,
    next_call_seq: *usize,
    pending_calls: *PendingCalls,
) !?[]u8 {
    const name_val = fc.get("name") orelse return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].functionCall.name' is required", .{ idx, pidx });
    const name = switch (name_val) {
        .string => |s| if (s.len > 0) s else return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].functionCall.name' must be a non-empty string", .{ idx, pidx }),
        else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].functionCall.name' must be a string", .{ idx, pidx }),
    };

    var call_id: []const u8 = "";
    if (fc.get("id")) |id_val| {
        switch (id_val) {
            .null => {},
            .string => |s| call_id = s,
            else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].functionCall.id' must be a string", .{ idx, pidx }),
        }
    }
    if (call_id.len == 0) {
        try req.owned_strings.ensureUnusedCapacity(allocator, 1);
        const synth = try std.fmt.allocPrint(allocator, "call_{d}", .{next_call_seq.*});
        next_call_seq.* += 1;
        req.owned_strings.appendAssumeCapacity(synth);
        call_id = synth;
    }

    var args_text: []const u8 = "{}";
    if (fc.get("args")) |av| {
        switch (av) {
            .null => {},
            .object => args_text = try serializeOwnedValue(allocator, req, av),
            .string => |s| args_text = s,
            else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].functionCall.args' must be an object", .{ idx, pidx }),
        }
    }

    try pending_calls.push(allocator, name, call_id);
    try acc.calls.append(allocator, .{ .id = call_id, .name = name, .arguments = args_text });
    acc.has_any = true;
    return null;
}

fn appendFunctionResponse(
    allocator: std.mem.Allocator,
    req: *ParsedRequest,
    fr: std.json.ObjectMap,
    idx: usize,
    pidx: usize,
    pending_calls: *PendingCalls,
) !?[]u8 {
    var id_str: []const u8 = "";
    if (fr.get("id")) |v| switch (v) {
        .null => {},
        .string => |s| id_str = s,
        else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].functionResponse.id' must be a string", .{ idx, pidx }),
    };
    var name_str: []const u8 = "";
    if (fr.get("name")) |v| switch (v) {
        .null => {},
        .string => |s| name_str = s,
        else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].functionResponse.name' must be a string", .{ idx, pidx }),
    };
    if (id_str.len == 0 and name_str.len == 0) {
        return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].functionResponse' requires a non-empty 'name' or 'id'", .{ idx, pidx });
    }
    const tool_call_id: []const u8 = if (id_str.len > 0) blk: {
        pending_calls.markMatched(name_str, id_str);
        break :blk id_str;
    } else pending_calls.popByName(name_str) orelse name_str;

    var content: []const u8 = "";
    if (fr.get("response")) |rv| {
        switch (rv) {
            .null => {},
            .string => |s| content = s,
            .object => |robj| {
                // `agy` wraps plain tool stdout in `{"output": "..."}` (and standard Gemini
                // wrappers often use `{"result": "..."}`). Unwrap single-key string payloads
                // directly so tool results stay crisp; serialize any other object losslessly.
                if (robj.count() == 1) {
                    if (robj.get("output")) |ov| {
                        switch (ov) {
                            .string => |s| content = s,
                            else => content = try serializeOwnedValue(allocator, req, rv),
                        }
                    } else if (robj.get("result")) |resv| {
                        switch (resv) {
                            .string => |s| content = s,
                            else => content = try serializeOwnedValue(allocator, req, rv),
                        }
                    } else {
                        content = try serializeOwnedValue(allocator, req, rv);
                    }
                } else {
                    content = try serializeOwnedValue(allocator, req, rv);
                }
            },
            else => content = try serializeOwnedValue(allocator, req, rv),
        }
    }

    if (req.messages.items.len >= request_parse.MAX_INPUT_ITEMS) {
        return try std.fmt.allocPrint(allocator, "'contents' expands to more than {d} messages", .{request_parse.MAX_INPUT_ITEMS});
    }
    try req.messages.append(allocator, .{
        .role = "tool",
        .tool_call_id = tool_call_id,
        .content = content,
    });
    return null;
}

fn serializeOwnedValue(allocator: std.mem.Allocator, req: *ParsedRequest, val: std.json.Value) ![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    try json_text.appendValue(allocator, &buf, val);
    try req.owned_strings.ensureUnusedCapacity(allocator, 1);
    const owned = try buf.toOwnedSlice(allocator);
    req.owned_strings.appendAssumeCapacity(owned);
    return owned;
}

fn validInlineMime(mime: []const u8) bool {
    if (mime.len == 0) return false;
    for (mime) |c| {
        if (c <= 0x20 or c >= 0x7f or c == ';' or c == ',') return false;
    }
    return true;
}

fn appendInlineData(
    allocator: std.mem.Allocator,
    req: *ParsedRequest,
    acc: *TurnAccumulator,
    inl: std.json.ObjectMap,
    idx: usize,
    pidx: usize,
    image_decoder: ?ImageUrlDecoder,
    vp: chat_mod.VisionPreproc,
) !?[]u8 {
    // Once a prior media part has faulted, stop decoding immediately (zero base64 decode /
    // DecodeGate acquisition on remaining parts; the request will 400 on `req.media_fault`).
    if (req.media_fault != null) return null;

    const mime_val = getNonNull(inl, "mimeType", "mime_type") orelse
        return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].inlineData.mimeType' is required", .{ idx, pidx });
    const mime = switch (mime_val) {
        .string => |s| if (s.len > 0) s else return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].inlineData.mimeType' must be non-empty", .{ idx, pidx }),
        else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].inlineData.mimeType' must be a string", .{ idx, pidx }),
    };
    if (!validInlineMime(mime)) {
        return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].inlineData.mimeType' contains invalid MIME characters", .{ idx, pidx });
    }
    const data_val = inl.get("data") orelse
        return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].inlineData.data' is required", .{ idx, pidx });
    const data = switch (data_val) {
        .string => |s| s,
        else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].inlineData.data' must be a string", .{ idx, pidx }),
    };

    if (!std.mem.startsWith(u8, mime, "image/")) {
        if (req.media_fault == null) {
            req.media_fault = try std.fmt.allocPrint(
                allocator,
                "contents[{d}]: unsupported inlineData mimeType \"{s}\"; only image/* is supported",
                .{ idx, request_parse.utf8Prefix(mime, 64) },
            );
        }
        return null;
    }

    req.n_images += 1;
    if (req.n_images > chat_mod.MAX_REQUEST_IMAGES) {
        if (req.media_fault == null) {
            req.media_fault = try std.fmt.allocPrint(
                allocator,
                "contents[{d}]: too many images in request (limit {d})",
                .{ idx, chat_mod.MAX_REQUEST_IMAGES },
            );
        }
        return null;
    }

    if (image_decoder) |decode| {
        const data_url = try std.fmt.allocPrint(allocator, "data:{s};base64,{s}", .{ mime, data });
        defer allocator.free(data_url);
        const before = acc.images.items.len;
        if (decode(allocator, &acc.images, data_url, vp)) |why| {
            if (req.media_fault == null) {
                req.media_fault = try std.fmt.allocPrint(allocator, "contents[{d}]: {s}", .{ idx, why });
            }
            return null;
        }
        const at = acc.text.len();
        for (before..acc.images.items.len) |_| {
            try acc.media_parts.append(allocator, .{ .at = at, .kind = .image });
        }
    }
    acc.has_any = true;
    return null;
}

fn parseTools(
    allocator: std.mem.Allocator,
    tools_val: std.json.Value,
    declared: *std.StringHashMap(void),
    declared_tools: *std.ArrayList(DeclaredTool),
) !?[]u8 {
    const tools_arr = switch (tools_val) {
        .null => return null,
        .array => |a| a.items,
        else => return try std.fmt.allocPrint(allocator, "'tools' must be an array", .{}),
    };
    if (tools_arr.len > request_parse.MAX_TOOLS) {
        return try std.fmt.allocPrint(allocator, "'tools' may have at most {d} entries", .{request_parse.MAX_TOOLS});
    }

    // One request-wide SchemaVisitBudget across all functionDeclarations (`#322` parity).
    var schema_budget: json_schema.SchemaVisitBudget = .{};
    var total_fns: usize = 0;

    for (tools_arr, 0..) |tool_val, ti| {
        const tobj = switch (tool_val) {
            .object => |o| o,
            else => return try std.fmt.allocPrint(allocator, "'tools[{d}]' must be an object", .{ti}),
        };
        const decls_val = getNonNull(tobj, "functionDeclarations", "function_declarations") orelse continue;
        const decls = switch (decls_val) {
            .null => continue,
            .array => |a| a.items,
            else => return try std.fmt.allocPrint(allocator, "'tools[{d}].functionDeclarations' must be an array", .{ti}),
        };
        if (decls.len > request_parse.MAX_TOOLS -| total_fns) {
            return try std.fmt.allocPrint(allocator, "'tools' may declare at most {d} functions", .{request_parse.MAX_TOOLS});
        }
        for (decls, 0..) |decl_val, di| {
            const decl = switch (decl_val) {
                .object => |o| o,
                else => return try std.fmt.allocPrint(allocator, "'tools[{d}].functionDeclarations[{d}]' must be an object", .{ ti, di }),
            };
            total_fns += 1;
            if (total_fns > request_parse.MAX_TOOLS) {
                return try std.fmt.allocPrint(allocator, "'tools' may declare at most {d} functions", .{request_parse.MAX_TOOLS});
            }

            const name_val = decl.get("name") orelse
                return try std.fmt.allocPrint(allocator, "'tools[{d}].functionDeclarations[{d}].name' is required", .{ ti, di });
            const name = switch (name_val) {
                .string => |s| if (s.len > 0) s else return try std.fmt.allocPrint(allocator, "'tools[{d}].functionDeclarations[{d}].name' must be a non-empty string", .{ ti, di }),
                else => return try std.fmt.allocPrint(allocator, "'tools[{d}].functionDeclarations[{d}].name' must be a string", .{ ti, di }),
            };
            if (!request_parse.toolNameCarriable(name)) {
                return try std.fmt.allocPrint(
                    allocator,
                    "'tools[{d}].functionDeclarations[{d}]' names \"{s}\", which holds disallowed characters or exceeds 128 bytes",
                    .{ ti, di, request_parse.utf8Prefix(name, 64) },
                );
            }
            const gop = try declared.getOrPut(name);
            if (gop.found_existing) {
                return try std.fmt.allocPrint(
                    allocator,
                    "'tools[{d}].functionDeclarations[{d}]' repeats the function name \"{s}\"",
                    .{ ti, di, request_parse.utf8Prefix(name, 64) },
                );
            }

            var desc: []const u8 = "";
            if (decl.get("description")) |dv| switch (dv) {
                .null => {},
                .string => |s| desc = s,
                else => return try std.fmt.allocPrint(allocator, "'tools[{d}].functionDeclarations[{d}].description' must be a string", .{ ti, di }),
            };

            var entry_buf: std.ArrayList(u8) = .empty;
            defer entry_buf.deinit(allocator);
            try entry_buf.appendSlice(allocator, "{\"type\":\"function\",\"function\":{\"name\":");
            try json_text.appendJsonString(allocator, &entry_buf, name);
            try entry_buf.appendSlice(allocator, ",\"description\":");
            try json_text.appendJsonString(allocator, &entry_buf, desc);
            try entry_buf.appendSlice(allocator, ",\"parameters\":");

            if (getNonNull(decl, "parametersJsonSchema", "parameters_json_schema")) |pjs| {
                switch (pjs) {
                    .null => try entry_buf.appendSlice(allocator, "{\"type\":\"object\",\"properties\":{}}"),
                    .object, .bool => {
                        if (!validateSchemaBudget(pjs, 0, &schema_budget)) {
                            return try std.fmt.allocPrint(allocator, "'tools[{d}].functionDeclarations[{d}].parametersJsonSchema' exceeds schema depth or size budget", .{ ti, di });
                        }
                        try json_text.appendValue(allocator, &entry_buf, pjs);
                    },
                    else => return try std.fmt.allocPrint(allocator, "'tools[{d}].functionDeclarations[{d}].parametersJsonSchema' must be a JSON schema object", .{ ti, di }),
                }
            } else if (decl.get("parameters")) |legacy_p| {
                switch (legacy_p) {
                    .null => try entry_buf.appendSlice(allocator, "{\"type\":\"object\",\"properties\":{}}"),
                    .object => {
                        if (!try appendNormalizedGeminiSchema(allocator, &entry_buf, legacy_p, 0, &schema_budget)) {
                            return try std.fmt.allocPrint(allocator, "'tools[{d}].functionDeclarations[{d}].parameters' is invalid or exceeds schema depth or size budget", .{ ti, di });
                        }
                    },
                    else => return try std.fmt.allocPrint(allocator, "'tools[{d}].functionDeclarations[{d}].parameters' must be a JSON schema object", .{ ti, di }),
                }
            } else {
                try entry_buf.appendSlice(allocator, "{\"type\":\"object\",\"properties\":{}}");
            }
            try entry_buf.appendSlice(allocator, "}}");

            try declared_tools.ensureUnusedCapacity(allocator, 1);
            const entry_json = try entry_buf.toOwnedSlice(allocator);
            declared_tools.appendAssumeCapacity(.{ .name = name, .json = entry_json });
        }
    }

    return null;
}

fn parseToolConfig(
    allocator: std.mem.Allocator,
    req: *ParsedRequest,
    val: std.json.Value,
    declared: *const std.StringHashMap(void),
    allowed_set: *std.StringHashMap(void),
) !?[]u8 {
    const obj = switch (val) {
        .null => return null,
        .object => |o| o,
        else => return try std.fmt.allocPrint(allocator, "'toolConfig' must be an object", .{}),
    };
    const fcc_val = getNonNull(obj, "functionCallingConfig", "function_calling_config") orelse return null;
    const fcc = switch (fcc_val) {
        .null => return null,
        .object => |o| o,
        else => return try std.fmt.allocPrint(allocator, "'toolConfig.functionCallingConfig' must be an object", .{}),
    };

    var choice: tool_calls_mod.ToolChoice = .auto;
    if (fcc.get("mode")) |mv| {
        switch (mv) {
            .null => {},
            .string => |s| {
                if (std.ascii.eqlIgnoreCase(s, "AUTO") or std.ascii.eqlIgnoreCase(s, "VALIDATED")) {
                    choice = .auto;
                } else if (std.ascii.eqlIgnoreCase(s, "NONE")) {
                    choice = .none;
                } else if (std.ascii.eqlIgnoreCase(s, "ANY")) {
                    choice = .required;
                } else {
                    return try std.fmt.allocPrint(allocator, "'toolConfig.functionCallingConfig.mode' must be AUTO, ANY, NONE, or VALIDATED", .{});
                }
            },
            else => return try std.fmt.allocPrint(allocator, "'toolConfig.functionCallingConfig.mode' must be a string", .{}),
        }
    }

    if (getNonNull(fcc, "allowedFunctionNames", "allowed_function_names")) |afn_val| {
        const arr = switch (afn_val) {
            .null => &[_]std.json.Value{},
            .array => |a| a.items,
            else => return try std.fmt.allocPrint(allocator, "'toolConfig.functionCallingConfig.allowedFunctionNames' must be an array", .{}),
        };
        if (arr.len > request_parse.MAX_TOOLS) {
            return try std.fmt.allocPrint(allocator, "'toolConfig.functionCallingConfig.allowedFunctionNames' may have at most {d} entries", .{request_parse.MAX_TOOLS});
        }
        if (choice == .none and arr.len > 0) {
            return try std.fmt.allocPrint(allocator, "'toolConfig.functionCallingConfig.allowedFunctionNames' cannot be non-empty when mode is NONE", .{});
        }
        for (arr, 0..) |item, i| {
            const name = switch (item) {
                .string => |s| if (s.len > 0) s else return try std.fmt.allocPrint(allocator, "'toolConfig.functionCallingConfig.allowedFunctionNames[{d}]' must be a non-empty string", .{i}),
                else => return try std.fmt.allocPrint(allocator, "'toolConfig.functionCallingConfig.allowedFunctionNames[{d}]' must be a string", .{i}),
            };
            if (!declared.contains(name)) {
                return try std.fmt.allocPrint(
                    allocator,
                    "'toolConfig.functionCallingConfig.allowedFunctionNames[{d}]' names undeclared function \"{s}\"",
                    .{ i, request_parse.utf8Prefix(name, 64) },
                );
            }
            const gop = try allowed_set.getOrPut(name);
            if (!gop.found_existing) {
                try req.allowed_function_names.append(allocator, name);
            }
        }
    }

    if (choice == .required and req.allowed_function_names.items.len == 1) {
        choice = .{ .named = req.allowed_function_names.items[0] };
    }
    req.tool_choice = choice;
    return null;
}

fn parseGenerationConfig(
    allocator: std.mem.Allocator,
    req: *ParsedRequest,
    val: std.json.Value,
) !?[]u8 {
    const gc = switch (val) {
        .null => return null,
        .object => |o| o,
        else => return try std.fmt.allocPrint(allocator, "'generationConfig' must be an object", .{}),
    };

    if (gc.get("temperature")) |v| switch (v) {
        .null => {},
        else => {
            const n = request_parse.jsonNumber(v) orelse
                return try std.fmt.allocPrint(allocator, "'generationConfig.temperature' must be a number", .{});
            if (n < 0.0 or n > 2.0) {
                return try std.fmt.allocPrint(allocator, "'generationConfig.temperature' must be between 0 and 2", .{});
            }
            req.gen.temperature = @floatCast(n);
        },
    };

    if (getNonNull(gc, "topP", "top_p")) |v| switch (v) {
        .null => {},
        else => {
            const n = request_parse.jsonNumber(v) orelse
                return try std.fmt.allocPrint(allocator, "'generationConfig.topP' must be a number", .{});
            if (n < 0.0 or n > 1.0) {
                return try std.fmt.allocPrint(allocator, "'generationConfig.topP' must be between 0 and 1", .{});
            }
            req.gen.top_p = @floatCast(n);
        },
    };

    if (getNonNull(gc, "topK", "top_k")) |v| switch (v) {
        .null => {},
        else => {
            const n = request_parse.wholeNumber(v) orelse
                return try std.fmt.allocPrint(allocator, "'generationConfig.topK' must be an integer", .{});
            if (n < 0 or n > 1000) {
                return try std.fmt.allocPrint(allocator, "'generationConfig.topK' must be between 0 and 1000", .{});
            }
            req.gen.top_k = std.math.cast(u32, n) orelse
                return try std.fmt.allocPrint(allocator, "'generationConfig.topK' is out of range", .{});
        },
    };

    if (getNonNull(gc, "maxOutputTokens", "max_output_tokens")) |v| switch (v) {
        .null => {},
        else => {
            const n = request_parse.wholeNumber(v) orelse
                return try std.fmt.allocPrint(allocator, "'generationConfig.maxOutputTokens' must be an integer", .{});
            if (n < 1) {
                return try std.fmt.allocPrint(allocator, "'generationConfig.maxOutputTokens' must be a positive integer", .{});
            }
            req.gen.max_output_tokens = std.math.cast(u32, n) orelse
                return try std.fmt.allocPrint(allocator, "'generationConfig.maxOutputTokens' is out of range", .{});
        },
    };

    if (gc.get("seed")) |v| switch (v) {
        .null => {},
        else => {
            const n = request_parse.wholeNumber(v) orelse
                return try std.fmt.allocPrint(allocator, "'generationConfig.seed' must be an integer", .{});
            if (n < 0) {
                return try std.fmt.allocPrint(allocator, "'generationConfig.seed' must be a non-negative integer", .{});
            }
            req.gen.seed = std.math.cast(u64, n) orelse
                return try std.fmt.allocPrint(allocator, "'generationConfig.seed' is out of range", .{});
        },
    };

    if (getNonNull(gc, "candidateCount", "candidate_count")) |v| switch (v) {
        .null => {},
        else => {
            const n = request_parse.wholeNumber(v) orelse
                return try std.fmt.allocPrint(allocator, "'generationConfig.candidateCount' must be the integer 1", .{});
            if (n != 1) {
                return try std.fmt.allocPrint(allocator, "'generationConfig.candidateCount' > 1 is not supported: this server returns a single candidate per request", .{});
            }
        },
    };

    if (getNonNull(gc, "stopSequences", "stop_sequences")) |v| switch (v) {
        .null => {},
        .array => |arr| {
            if (arr.items.len > stop_sequences.max_stops) {
                return try std.fmt.allocPrint(allocator, "'generationConfig.stopSequences' may have at most {d} entries", .{stop_sequences.max_stops});
            }
            for (arr.items, 0..) |sv, si| {
                const s = switch (sv) {
                    .string => |st| st,
                    else => return try std.fmt.allocPrint(allocator, "'generationConfig.stopSequences[{d}]' must be a string", .{si}),
                };
                if (s.len > 0) try req.gen.stop_sequences.append(allocator, s);
            }
        },
        else => return try std.fmt.allocPrint(allocator, "'generationConfig.stopSequences' must be an array of strings", .{}),
    };

    var explicit_mime: ?[]const u8 = null;
    if (getNonNull(gc, "responseMimeType", "response_mime_type")) |v| switch (v) {
        .null => {},
        .string => |s| {
            explicit_mime = s;
            if (std.mem.eql(u8, s, "application/json")) {
                req.gen.response_json = true;
            } else if (s.len == 0 or std.mem.eql(u8, s, "text/plain")) {
                req.gen.response_json = false;
            } else {
                return try std.fmt.allocPrint(allocator, "'generationConfig.responseMimeType' must be \"text/plain\" or \"application/json\"", .{});
            }
        },
        else => return try std.fmt.allocPrint(allocator, "'generationConfig.responseMimeType' must be a string", .{}),
    };

    if (getNonNull(gc, "responseJsonSchema", "response_json_schema")) |rjs| {
        switch (rjs) {
            .null => {},
            .object, .bool => {
                if (explicit_mime) |m| if (m.len > 0 and !std.mem.eql(u8, m, "application/json")) {
                    return try std.fmt.allocPrint(allocator, "'generationConfig.responseJsonSchema' requires responseMimeType \"application/json\"", .{});
                };
                var budget: json_schema.SchemaVisitBudget = .{};
                if (!validateSchemaBudget(rjs, 0, &budget)) {
                    return try std.fmt.allocPrint(allocator, "'generationConfig.responseJsonSchema' exceeds schema depth or size budget", .{});
                }
                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(allocator);
                try json_text.appendValue(allocator, &buf, rjs);
                req.gen.response_schema_json = try buf.toOwnedSlice(allocator);
                req.gen.response_json = true;
            },
            else => return try std.fmt.allocPrint(allocator, "'generationConfig.responseJsonSchema' must be a JSON schema object", .{}),
        }
    } else if (getNonNull(gc, "responseSchema", "response_schema")) |rs| {
        switch (rs) {
            .null => {},
            .object => {
                if (explicit_mime) |m| if (m.len > 0 and !std.mem.eql(u8, m, "application/json")) {
                    return try std.fmt.allocPrint(allocator, "'generationConfig.responseSchema' requires responseMimeType \"application/json\"", .{});
                };
                var budget: json_schema.SchemaVisitBudget = .{};
                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(allocator);
                if (!try appendNormalizedGeminiSchema(allocator, &buf, rs, 0, &budget)) {
                    return try std.fmt.allocPrint(allocator, "'generationConfig.responseSchema' is invalid or exceeds schema depth or size budget", .{});
                }
                req.gen.response_schema_json = try buf.toOwnedSlice(allocator);
                req.gen.response_json = true;
            },
            else => return try std.fmt.allocPrint(allocator, "'generationConfig.responseSchema' must be a JSON schema object", .{}),
        }
    }

    if (getNonNull(gc, "thinkingConfig", "thinking_config")) |tc_val| {
        switch (tc_val) {
            .null => {},
            .object => |tc| {
                req.gen.thinking.present = true;
                if (getNonNull(tc, "includeThoughts", "include_thoughts")) |iv| switch (iv) {
                    .null => {},
                    .bool => |b| req.gen.thinking.include_thoughts = b,
                    else => return try std.fmt.allocPrint(allocator, "'generationConfig.thinkingConfig.includeThoughts' must be a boolean", .{}),
                };
                if (getNonNull(tc, "thinkingBudget", "thinking_budget")) |bv| switch (bv) {
                    .null => {},
                    else => {
                        const n = request_parse.wholeNumber(bv) orelse
                            return try std.fmt.allocPrint(allocator, "'generationConfig.thinkingConfig.thinkingBudget' must be an integer", .{});
                        if (n < -1) {
                            return try std.fmt.allocPrint(allocator, "'generationConfig.thinkingConfig.thinkingBudget' must be >= -1", .{});
                        }
                        req.gen.thinking.budget = std.math.cast(i32, n) orelse
                            return try std.fmt.allocPrint(allocator, "'generationConfig.thinkingConfig.thinkingBudget' is out of range", .{});
                    },
                };
                if (getNonNull(tc, "thinkingLevel", "thinking_level")) |lv| switch (lv) {
                    .null => {},
                    .string => |s| {
                        if (s.len == 0) {
                            return try std.fmt.allocPrint(allocator, "'generationConfig.thinkingConfig.thinkingLevel' must be a non-empty string", .{});
                        }
                        if (!std.ascii.eqlIgnoreCase(s, "THINKING_LEVEL_UNSPECIFIED")) {
                            try req.owned_strings.ensureUnusedCapacity(allocator, 1);
                            const lower = try std.ascii.allocLowerString(allocator, s);
                            req.owned_strings.appendAssumeCapacity(lower);
                            req.gen.thinking.level = lower;
                        }
                    },
                    else => return try std.fmt.allocPrint(allocator, "'generationConfig.thinkingConfig.thinkingLevel' must be a string", .{}),
                };
            },
            else => return try std.fmt.allocPrint(allocator, "'generationConfig.thinkingConfig' must be an object", .{}),
        }
    }

    return null;
}

// ── Schema budget checks & legacy Gemini schema normalization ──────────────────

fn validateSchemaBudget(val: std.json.Value, depth: usize, budget: *json_schema.SchemaVisitBudget) bool {
    if (depth > json_schema.max_schema_depth or !budget.consume()) return false;
    switch (val) {
        .object => |obj| {
            var it = obj.iterator();
            while (it.next()) |entry| {
                if (!validateSchemaBudget(entry.value_ptr.*, depth + 1, budget)) return false;
            }
        },
        .array => |arr| {
            for (arr.items) |item| {
                if (!validateSchemaBudget(item, depth + 1, budget)) return false;
            }
        },
        else => {},
    }
    return true;
}

fn normalizeGeminiTypeName(raw: []const u8) []const u8 {
    if (std.ascii.eqlIgnoreCase(raw, "OBJECT")) return "object";
    if (std.ascii.eqlIgnoreCase(raw, "STRING")) return "string";
    if (std.ascii.eqlIgnoreCase(raw, "INTEGER")) return "integer";
    if (std.ascii.eqlIgnoreCase(raw, "NUMBER")) return "number";
    if (std.ascii.eqlIgnoreCase(raw, "BOOLEAN")) return "boolean";
    if (std.ascii.eqlIgnoreCase(raw, "ARRAY")) return "array";
    if (std.ascii.eqlIgnoreCase(raw, "NULL")) return "null";
    return raw;
}

fn isSchemaMapKey(key: []const u8) bool {
    return std.mem.eql(u8, key, "properties") or
        std.mem.eql(u8, key, "patternProperties") or
        std.mem.eql(u8, key, "$defs") or
        std.mem.eql(u8, key, "definitions");
}

fn isSchemaSingleKey(key: []const u8) bool {
    return std.mem.eql(u8, key, "items") or
        std.mem.eql(u8, key, "additionalProperties") or
        std.mem.eql(u8, key, "additionalItems") or
        std.mem.eql(u8, key, "not") or
        std.mem.eql(u8, key, "contains") or
        std.mem.eql(u8, key, "propertyNames");
}

fn isSchemaListKey(key: []const u8) bool {
    return std.mem.eql(u8, key, "anyOf") or
        std.mem.eql(u8, key, "oneOf") or
        std.mem.eql(u8, key, "allOf") or
        std.mem.eql(u8, key, "prefixItems");
}

/// Recursively convert a legacy Gemini Schema (`"type": "OBJECT"`, `"STRING"`, `"nullable": true`,
/// etc.) into standard JSON Schema, enforcing `json_schema.max_schema_depth` and `SchemaVisitBudget`
/// across every branch (including non-object fallbacks and `"type"` lists).
pub fn appendNormalizedGeminiSchema(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    val: std.json.Value,
    depth: usize,
    budget: *json_schema.SchemaVisitBudget,
) std.mem.Allocator.Error!bool {
    if (val != .object) {
        if (!validateSchemaBudget(val, depth, budget)) return false;
        try json_text.appendValue(allocator, out, val);
        return true;
    }
    if (depth > json_schema.max_schema_depth or !budget.consume()) return false;
    const obj = val.object;

    const nullable_true: bool = if (obj.get("nullable")) |nv| switch (nv) {
        .bool => |b| b,
        else => false,
    } else false;
    const has_normalizable_type: bool = if (obj.get("type")) |tv| switch (tv) {
        .string, .array => true,
        else => false,
    } else false;

    try out.append(allocator, '{');
    var first = true;
    var it = obj.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        const child = entry.value_ptr.*;
        if (nullable_true and has_normalizable_type and std.mem.eql(u8, key, "nullable")) continue;

        if (!first) try out.append(allocator, ',');
        first = false;
        try json_text.appendJsonString(allocator, out, key);
        try out.append(allocator, ':');

        if (std.mem.eql(u8, key, "type")) {
            switch (child) {
                .string => |s| {
                    if (depth + 1 > json_schema.max_schema_depth or !budget.consume()) return false;
                    const norm = normalizeGeminiTypeName(s);
                    if (nullable_true and !std.mem.eql(u8, norm, "null")) {
                        try out.append(allocator, '[');
                        try json_text.appendJsonString(allocator, out, norm);
                        try out.appendSlice(allocator, ",\"null\"]");
                    } else {
                        try json_text.appendJsonString(allocator, out, norm);
                    }
                },
                .array => |arr| {
                    if (depth + 1 > json_schema.max_schema_depth or !budget.consume()) return false;
                    if (arr.items.len > json_schema.max_type_list_len) return false;
                    try out.append(allocator, '[');
                    var has_null = false;
                    for (arr.items, 0..) |item, i| {
                        if (i > 0) try out.append(allocator, ',');
                        switch (item) {
                            .string => |s| {
                                if (depth + 2 > json_schema.max_schema_depth or !budget.consume()) return false;
                                const norm = normalizeGeminiTypeName(s);
                                if (std.mem.eql(u8, norm, "null")) has_null = true;
                                try json_text.appendJsonString(allocator, out, norm);
                            },
                            else => return false,
                        }
                    }
                    if (nullable_true and !has_null) {
                        if (arr.items.len + 1 > json_schema.max_type_list_len) return false;
                        if (arr.items.len > 0) try out.append(allocator, ',');
                        try out.appendSlice(allocator, "\"null\"");
                    }
                    try out.append(allocator, ']');
                },
                else => {
                    if (!validateSchemaBudget(child, depth + 1, budget)) return false;
                    try json_text.appendValue(allocator, out, child);
                },
            }
        } else if (isSchemaMapKey(key)) {
            switch (child) {
                .object => |map_obj| {
                    if (depth + 1 > json_schema.max_schema_depth or !budget.consume()) return false;
                    try out.append(allocator, '{');
                    var mfirst = true;
                    var mit = map_obj.iterator();
                    while (mit.next()) |mentry| {
                        if (!mfirst) try out.append(allocator, ',');
                        mfirst = false;
                        try json_text.appendJsonString(allocator, out, mentry.key_ptr.*);
                        try out.append(allocator, ':');
                        if (!try appendNormalizedGeminiSchema(allocator, out, mentry.value_ptr.*, depth + 2, budget)) return false;
                    }
                    try out.append(allocator, '}');
                },
                else => {
                    if (!validateSchemaBudget(child, depth + 1, budget)) return false;
                    try json_text.appendValue(allocator, out, child);
                },
            }
        } else if (isSchemaSingleKey(key)) {
            if (!try appendNormalizedGeminiSchema(allocator, out, child, depth + 1, budget)) return false;
        } else if (isSchemaListKey(key)) {
            switch (child) {
                .array => |arr| {
                    if (depth + 1 > json_schema.max_schema_depth or !budget.consume()) return false;
                    try out.append(allocator, '[');
                    for (arr.items, 0..) |item, i| {
                        if (i > 0) try out.append(allocator, ',');
                        if (!try appendNormalizedGeminiSchema(allocator, out, item, depth + 2, budget)) return false;
                    }
                    try out.append(allocator, ']');
                },
                else => {
                    if (!validateSchemaBudget(child, depth + 1, budget)) return false;
                    try json_text.appendValue(allocator, out, child);
                },
            }
        } else {
            if (!validateSchemaBudget(child, depth + 1, budget)) return false;
            try json_text.appendValue(allocator, out, child);
        }
    }
    try out.append(allocator, '}');
    return true;
}

// ── Response & SSE formatters ────────────────────────────────────────────────

pub fn finishReason(sushi_reason: []const u8) []const u8 {
    if (std.mem.eql(u8, sushi_reason, "length")) return "MAX_TOKENS";
    if (std.mem.eql(u8, sushi_reason, "cancelled")) return "OTHER";
    return "STOP";
}

pub const UsageMetadata = struct {
    prompt_tokens: u32,
    cached_tokens: u32 = 0,
    completion_tokens: u32,
    thoughts_tokens: u32 = 0,

    pub fn clampedThoughtsTokens(self: UsageMetadata) u32 {
        return @min(self.thoughts_tokens, self.completion_tokens);
    }

    pub fn candidatesTokens(self: UsageMetadata) u32 {
        return self.completion_tokens - self.clampedThoughtsTokens();
    }

    pub fn totalTokens(self: UsageMetadata) u32 {
        return self.prompt_tokens +| self.completion_tokens;
    }
};

pub const FunctionCallPart = struct {
    id: []const u8,
    name: []const u8,
    arguments: []const u8,
};

pub const ChunkSpec = struct {
    thought_text: ?[]const u8 = null,
    text: ?[]const u8 = null,
    tool_calls: []const FunctionCallPart = &.{},
    finish_reason: ?[]const u8 = null,
    usage: ?UsageMetadata = null,
    model_version: ?[]const u8 = null,
    /// When true (non-streaming `:generateContent`), always emit `candidates[0].content`
    /// even if `parts` is empty.
    always_include_content: bool = false,
};

fn writeUsageMetadata(w: *std.Io.Writer, u: UsageMetadata) std.Io.Writer.Error!void {
    const cached = @min(u.cached_tokens, u.prompt_tokens);
    const thoughts = u.clampedThoughtsTokens();
    const candidates = u.candidatesTokens();
    const total = u.totalTokens();

    try w.print("\"usageMetadata\":{{\"promptTokenCount\":{d}", .{u.prompt_tokens});
    if (cached > 0) {
        try w.print(",\"cachedContentTokenCount\":{d}", .{cached});
    }
    try w.print(",\"candidatesTokenCount\":{d}", .{candidates});
    if (thoughts > 0) {
        try w.print(",\"thoughtsTokenCount\":{d}", .{thoughts});
    }
    try w.print(",\"totalTokenCount\":{d}}}", .{total});
}

fn writeFunctionCallArgs(
    w: *std.Io.Writer,
    allocator: std.mem.Allocator,
    raw_args: []const u8,
) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
    const trimmed = std.mem.trim(u8, raw_args, " \t\r\n");
    if (trimmed.len >= 2 and trimmed[0] == '{') {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{
            .parse_numbers = false,
            .duplicate_field_behavior = .use_last,
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                try w.writeAll("{}");
                return;
            },
        };
        defer parsed.deinit();
        switch (parsed.value) {
            .object => {
                const text = try std.json.Stringify.valueAlloc(allocator, parsed.value, .{});
                defer allocator.free(text);
                try w.writeAll(text);
                return;
            },
            else => {},
        }
    }
    try w.writeAll("{}");
}

/// Write a Gemini streaming chunk (or non-streaming response when `always_include_content` is set)
/// directly into `w` with no intermediate escape buffers. `allocator` is used only when stripping
/// an internal reply tag lead or parsing `tool_calls` JSON arguments.
pub fn writeChunk(
    w: *std.Io.Writer,
    allocator: std.mem.Allocator,
    spec: ChunkSpec,
) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
    const has_thought = if (spec.thought_text) |t| t.len > 0 else false;
    const has_text = if (spec.text) |t| t.len > 0 else false;
    const has_calls = spec.tool_calls.len > 0;
    const emit_content = spec.always_include_content or has_thought or has_text or has_calls;

    try w.writeAll("{\"candidates\":[{\"index\":0");
    if (emit_content) {
        try w.writeAll(",\"content\":{\"role\":\"model\",\"parts\":[");
        var part_count: usize = 0;
        if (has_thought) {
            try w.writeAll("{\"thought\":true,\"text\":");
            try json_text.writeGenerated(w, allocator, spec.thought_text.?);
            try w.writeByte('}');
            part_count += 1;
        }
        if (has_text) {
            if (part_count > 0) try w.writeByte(',');
            try w.writeAll("{\"text\":");
            try json_text.writeGenerated(w, allocator, spec.text.?);
            try w.writeByte('}');
            part_count += 1;
        }
        for (spec.tool_calls) |tc| {
            if (part_count > 0) try w.writeByte(',');
            try w.writeAll("{\"functionCall\":{");
            if (tc.id.len > 0) {
                try w.writeAll("\"id\":");
                try json_text.write(w, tc.id);
                try w.writeByte(',');
            }
            try w.writeAll("\"name\":");
            try json_text.write(w, tc.name);
            try w.writeAll(",\"args\":");
            try writeFunctionCallArgs(w, allocator, tc.arguments);
            try w.writeAll("}}");
            part_count += 1;
        }
        try w.writeAll("]}");
    }
    if (spec.finish_reason) |fr| {
        try w.writeAll(",\"finishReason\":");
        try json_text.write(w, fr);
    }
    try w.writeAll("}]");

    if (spec.usage) |u| {
        try w.writeByte(',');
        try writeUsageMetadata(w, u);
    }
    if (spec.model_version) |mv| {
        try w.writeAll(",\"modelVersion\":");
        try json_text.write(w, mv);
    }
    try w.writeByte('}');
}

/// Format a Gemini streaming chunk (or non-streaming response when `always_include_content` is set).
pub fn formatChunk(allocator: std.mem.Allocator, spec: ChunkSpec) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    writeChunk(&out.writer, allocator, spec) catch |err| switch (err) {
        error.WriteFailed => return error.OutOfMemory,
        error.OutOfMemory => return error.OutOfMemory,
    };
    return out.toOwnedSlice();
}

pub fn formatNonStreamingResponse(
    allocator: std.mem.Allocator,
    thought_text: ?[]const u8,
    include_thoughts: bool,
    visible_text: []const u8,
    tool_calls: []const FunctionCallPart,
    sushi_finish_reason: []const u8,
    usage: UsageMetadata,
    model_version: []const u8,
) ![]u8 {
    return formatChunk(allocator, .{
        .thought_text = if (include_thoughts) thought_text else null,
        .text = if (visible_text.len > 0) visible_text else null,
        .tool_calls = tool_calls,
        .finish_reason = finishReason(sushi_finish_reason),
        .usage = usage,
        .model_version = model_version,
        .always_include_content = true,
    });
}

pub fn formatCountTokensResponse(allocator: std.mem.Allocator, total_tokens: usize) ![]u8 {
    return std.fmt.allocPrint(allocator, "{{\"totalTokens\":{d}}}", .{total_tokens});
}

// ── Tests (MLX-free, host tier) ──────────────────────────────────────────────

const testing = std.testing;

const TestParsed = struct {
    doc: std.json.Parsed(std.json.Value),
    outcome: ParseOutcome,

    fn deinit(self: *TestParsed) void {
        switch (self.outcome) {
            .ok => |*r| r.deinit(),
            .fault => |f| testing.allocator.free(f),
        }
        self.doc.deinit();
    }
};

fn parseTestRequest(body: []const u8, decoder: ?ImageUrlDecoder) !TestParsed {
    var doc = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{ .parse_numbers = false });
    errdefer doc.deinit();
    const outcome = try parseRequest(testing.allocator, doc.value.object, decoder, .{});
    return .{ .doc = doc, .outcome = outcome };
}

test "parseModelAction supports slash model IDs, percent encoding, and all three actions" {
    var buf: [256]u8 = undefined;

    const r1 = parseModelAction("/v1beta/models/org/local-flash-stq-2.7bpw:streamGenerateContent?alt=sse", &buf) orelse return error.ExpectedMatch;
    try testing.expectEqualStrings("org/local-flash-stq-2.7bpw", r1.model);
    try testing.expectEqual(Action.stream, r1.action);

    const r2 = parseModelAction("/v1beta/models/org%2Flocal-pack:generateContent", &buf) orelse return error.ExpectedMatch;
    try testing.expectEqualStrings("org/local-pack", r2.model);
    try testing.expectEqual(Action.generate, r2.action);

    const r3 = parseModelAction("/v1beta/models/plain-model:countTokens", &buf) orelse return error.ExpectedMatch;
    try testing.expectEqualStrings("plain-model", r3.model);
    try testing.expectEqual(Action.count_tokens, r3.action);

    // Reject unknown actions, empty model, path traversal, control chars, invalid escapes.
    try testing.expect(parseModelAction("/v1beta/models/plain-model:embedContent", &buf) == null);
    try testing.expect(parseModelAction("/v1beta/models/:generateContent", &buf) == null);
    try testing.expect(parseModelAction("/v1beta/models/plain-model", &buf) == null);
    try testing.expect(parseModelAction("/v1beta/models/../etc:generateContent", &buf) == null);
    try testing.expect(parseModelAction("/v1beta/models/org/%2e%2e/x:generateContent", &buf) == null);
    try testing.expect(parseModelAction("/v1beta/models/bad%00id:generateContent", &buf) == null);
    try testing.expect(parseModelAction("/v1beta/models/bad%ZZid:generateContent", &buf) == null);
    try testing.expect(parseModelAction("/v1beta/models//leading:generateContent", &buf) == null);
    try testing.expect(parseModelAction("/v1/models/plain-model:generateContent", &buf) == null);
}

test "streamAltMode distinguishes sse, default json array, and invalid alt query values" {
    try testing.expectEqual(AltMode.sse, streamAltMode("/v1beta/models/m:streamGenerateContent?alt=sse"));
    try testing.expectEqual(AltMode.sse, streamAltMode("/v1beta/models/m:streamGenerateContent?key=k&alt=sse"));
    try testing.expectEqual(AltMode.json_array, streamAltMode("/v1beta/models/m:streamGenerateContent"));
    try testing.expectEqual(AltMode.json_array, streamAltMode("/v1beta/models/m:streamGenerateContent?alt=json"));
    try testing.expectEqual(AltMode.invalid, streamAltMode("/v1beta/models/m:streamGenerateContent?alt=xml"));
}

test "parseRequest handles agent multi-turn tool call replay with model-role parallel functionResponse" {
    const body =
        \\{
        \\  "systemInstruction": {
        \\    "parts": [{"text": "You are a coding assistant."}, {"text": "Be concise."}]
        \\  },
        \\  "contents": [
        \\    {"role": "user", "parts": [{"text": "Inspect two files."}]},
        \\    {
        \\      "role": "model",
        \\      "parts": [
        \\        {"thought": true, "text": "Need to read both files."},
        \\        {"functionCall": {"id": "call_a", "name": "read_file", "args": {"path": "a.txt"}}, "thoughtSignature": "skip_thought_signature_validator"},
        \\        {"functionCall": {"id": "call_b", "name": "read_file", "args": {"path": "b.txt"}}}
        \\      ]
        \\    },
        \\    {
        \\      "role": "model",
        \\      "parts": [
        \\        {"functionResponse": {"id": "call_a", "name": "read_file", "response": {"output": "alpha"}}},
        \\        {"functionResponse": {"id": "call_b", "name": "read_file", "response": {"output": "beta"}}}
        \\      ]
        \\    }
        \\  ],
        \\  "tools": [{
        \\    "functionDeclarations": [{
        \\      "name": "read_file",
        \\      "description": "Read a file",
        \\      "parametersJsonSchema": {
        \\        "type": "object",
        \\        "properties": {"path": {"type": "string"}},
        \\        "required": ["path"]
        \\      }
        \\    }]
        \\  }],
        \\  "generationConfig": {
        \\    "temperature": 0.4,
        \\    "topP": 0.9,
        \\    "topK": 40,
        \\    "maxOutputTokens": 2048,
        \\    "stopSequences": ["END"],
        \\    "seed": 42,
        \\    "thinkingConfig": {
        \\      "includeThoughts": true,
        \\      "thinkingLevel": "LOW"
        \\    }
        \\  }
        \\}
    ;
    var tp = try parseTestRequest(body, null);
    defer tp.deinit();
    const req = switch (tp.outcome) {
        .ok => |*r| r,
        .fault => return error.UnexpectedFault,
    };

    // system + user + assistant(reasoning + 2 calls) + tool(call_a) + tool(call_b)
    try testing.expectEqual(@as(usize, 5), req.messages.items.len);
    try testing.expectEqualStrings("system", req.messages.items[0].role);
    try testing.expectEqualStrings("You are a coding assistant.\nBe concise.", req.messages.items[0].content);
    try testing.expectEqualStrings("user", req.messages.items[1].role);
    try testing.expectEqualStrings("Inspect two files.", req.messages.items[1].content);

    const asst = req.messages.items[2];
    try testing.expectEqualStrings("assistant", asst.role);
    try testing.expectEqualStrings("Need to read both files.", asst.reasoning_content.?);
    try testing.expectEqual(@as(usize, 2), asst.tool_calls.?.len);
    try testing.expectEqualStrings("call_a", asst.tool_calls.?[0].id);
    try testing.expectEqualStrings("read_file", asst.tool_calls.?[0].name);
    try testing.expectEqualStrings("{\"path\":\"a.txt\"}", asst.tool_calls.?[0].arguments);
    try testing.expectEqualStrings("call_b", asst.tool_calls.?[1].id);

    try testing.expectEqualStrings("tool", req.messages.items[3].role);
    try testing.expectEqualStrings("call_a", req.messages.items[3].tool_call_id.?);
    try testing.expectEqualStrings("alpha", req.messages.items[3].content);
    try testing.expectEqualStrings("tool", req.messages.items[4].role);
    try testing.expectEqualStrings("call_b", req.messages.items[4].tool_call_id.?);
    try testing.expectEqualStrings("beta", req.messages.items[4].content);

    try testing.expect(req.tools_json != null);
    try testing.expect(std.mem.indexOf(u8, req.tools_json.?, "\"name\":\"read_file\"") != null);
    try testing.expectApproxEqAbs(@as(f32, 0.4), req.gen.temperature.?, 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 0.9), req.gen.top_p.?, 1e-5);
    try testing.expectEqual(@as(u32, 40), req.gen.top_k.?);
    try testing.expectEqual(@as(u32, 2048), req.gen.max_output_tokens.?);
    try testing.expectEqual(@as(u64, 42), req.gen.seed.?);
    try testing.expectEqual(@as(usize, 1), req.gen.stop_sequences.items.len);
    try testing.expectEqualStrings("END", req.gen.stop_sequences.items[0]);
    try testing.expect(req.gen.thinking.present);
    try testing.expect(req.gen.thinking.include_thoughts);
    try testing.expectEqualStrings("low", req.gen.thinking.level.?);
}

test "parseRequest handles user-role functionResponse objects and legacy uppercase parameters" {
    const body =
        \\{
        \\  "contents": [
        \\    {"role": "user", "parts": [{"text": "Weather?"}]},
        \\    {"role": "model", "parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Bangkok"}}}]},
        \\    {"role": "user", "parts": [{"functionResponse": {"name": "get_weather", "response": {"temp_c": 31, "humid": true}}}]}
        \\  ],
        \\  "tools": [{
        \\    "functionDeclarations": [{
        \\      "name": "get_weather",
        \\      "description": "Lookup weather",
        \\      "parameters": {
        \\        "type": "OBJECT",
        \\        "properties": {
        \\          "city": {"type": "STRING", "nullable": true},
        \\          "days": {"type": "INTEGER"},
        \\          "tags": {"type": "ARRAY", "items": {"type": "STRING"}}
        \\        },
        \\        "required": ["city"]
        \\      }
        \\    }]
        \\  }],
        \\  "toolConfig": {
        \\    "functionCallingConfig": {
        \\      "mode": "ANY",
        \\      "allowedFunctionNames": ["get_weather"]
        \\    }
        \\  }
        \\}
    ;
    var tp = try parseTestRequest(body, null);
    defer tp.deinit();
    const req = switch (tp.outcome) {
        .ok => |*r| r,
        .fault => return error.UnexpectedFault,
    };

    try testing.expectEqual(@as(usize, 3), req.messages.items.len);
    // Synthesized call id when omitted, correlated to the matching ID-less functionResponse.
    try testing.expectEqualStrings("call_1", req.messages.items[1].tool_calls.?[0].id);
    // Multi-key response object serialized as JSON.
    try testing.expectEqualStrings("tool", req.messages.items[2].role);
    try testing.expectEqualStrings("call_1", req.messages.items[2].tool_call_id.?);
    try testing.expect(std.mem.indexOf(u8, req.messages.items[2].content, "\"temp_c\":31") != null);

    // Normalized legacy Gemini types (lowercase + nullable array).
    const tj = req.tools_json.?;
    try testing.expect(std.mem.indexOf(u8, tj, "\"type\":\"object\"") != null);
    try testing.expect(std.mem.indexOf(u8, tj, "\"type\":[\"string\",\"null\"]") != null);
    try testing.expect(std.mem.indexOf(u8, tj, "\"type\":\"integer\"") != null);
    try testing.expect(std.mem.indexOf(u8, tj, "\"type\":\"array\"") != null);
    try testing.expect(std.mem.indexOf(u8, tj, "\"OBJECT\"") == null);
    try testing.expect(std.mem.indexOf(u8, tj, "\"STRING\"") == null);

    // Single allowed function with mode ANY -> named tool choice.
    try testing.expectEqualDeep(tool_calls_mod.ToolChoice{ .named = "get_weather" }, req.tool_choice);
}

test "parseRequest parses thinkingConfig budgets, responseMimeType, and legacy responseSchema" {
    const body =
        \\{
        \\  "contents": [{"parts": [{"text": "Return JSON"}]}],
        \\  "generationConfig": {
        \\    "responseMimeType": "application/json",
        \\    "responseSchema": {
        \\      "type": "OBJECT",
        \\      "properties": {"ok": {"type": "BOOLEAN"}},
        \\      "required": ["ok"]
        \\    },
        \\    "thinkingConfig": {
        \\      "includeThoughts": false,
        \\      "thinkingBudget": 1024
        \\    }
        \\  }
        \\}
    ;
    var tp = try parseTestRequest(body, null);
    defer tp.deinit();
    const req = switch (tp.outcome) {
        .ok => |*r| r,
        .fault => return error.UnexpectedFault,
    };

    try testing.expect(req.gen.response_json);
    try testing.expect(req.gen.response_schema_json != null);
    try testing.expect(std.mem.indexOf(u8, req.gen.response_schema_json.?, "\"type\":\"boolean\"") != null);
    try testing.expect(!req.gen.thinking.include_thoughts);
    try testing.expectEqual(@as(i32, 1024), req.gen.thinking.budget.?);
}

fn stubImageDecoder(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(chat_mod.ImageData),
    url: []const u8,
    _: chat_mod.VisionPreproc,
) ?[]const u8 {
    if (!std.mem.startsWith(u8, url, "data:image/png;base64,")) return "bad image url";
    const px = allocator.dupe(u8, "px") catch return "oom";
    list.append(allocator, .{ .pixels = px, .width = 1, .height = 1 }) catch {
        allocator.free(px);
        return "oom";
    };
    return null;
}

test "parseRequest decodes inlineData images and records media_fault for unsupported MIME types" {
    const ok_body =
        \\{"contents":[{"role":"user","parts":[{"text":"Look:"},{"inlineData":{"mimeType":"image/png","data":"AAAA"}}]}]}
    ;
    var ok_tp = try parseTestRequest(ok_body, stubImageDecoder);
    defer ok_tp.deinit();
    const ok_req = switch (ok_tp.outcome) {
        .ok => |*r| r,
        .fault => return error.UnexpectedFault,
    };
    try testing.expect(ok_req.media_fault == null);
    try testing.expectEqual(@as(usize, 1), ok_req.n_images);
    try testing.expectEqual(@as(usize, 1), ok_req.messages.items[0].images.?.len);
    try testing.expectEqual(@as(usize, 5), ok_req.messages.items[0].media_parts.?[0].at);

    const pdf_body =
        \\{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"application/pdf","data":"AAAA"}}]}]}
    ;
    var pdf_tp = try parseTestRequest(pdf_body, stubImageDecoder);
    defer pdf_tp.deinit();
    const pdf_req = switch (pdf_tp.outcome) {
        .ok => |*r| r,
        .fault => return error.UnexpectedFault,
    };
    try testing.expect(pdf_req.media_fault != null);
    try testing.expect(std.mem.indexOf(u8, pdf_req.media_fault.?, "application/pdf") != null);
}

test "parseRequest refuses malformed types, bad ranges, duplicate tools, and deep schemas" {
    const bad_cases = [_][]const u8{
        "{}",
        "{\"contents\":[]}",
        "{\"contents\":[{\"role\":\"unknown\",\"parts\":[]}]}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"thought\":\"yes\",\"text\":\"hi\"}]}]}",
        "{\"contents\":[{\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"temperature\":3.0}}",
        "{\"contents\":[{\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"maxOutputTokens\":0}}",
        "{\"contents\":[{\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"candidateCount\":2}}",
        "{\"contents\":[{\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"thinkingConfig\":{\"thinkingBudget\":-2}}}",
        "{\"contents\":[{\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"thinkingConfig\":{\"includeThoughts\":\"true\"}}}",
        "{\"contents\":[{\"parts\":[{\"text\":\"hi\"}]}],\"tools\":[{\"functionDeclarations\":[{\"name\":\"dup\"},{\"name\":\"dup\"}]}]}",
        "{\"contents\":[{\"parts\":[{\"text\":\"hi\"}]}],\"toolConfig\":{\"functionCallingConfig\":{\"mode\":\"ANY\",\"allowedFunctionNames\":[\"ghost\"]}}}",
    };
    for (bad_cases) |body| {
        var tp = try parseTestRequest(body, null);
        defer tp.deinit();
        switch (tp.outcome) {
            .ok => return error.ExpectedFault,
            .fault => {},
        }
    }

    // Deeply nested legacy schema beyond max_schema_depth fails closed.
    var deep: std.ArrayList(u8) = .empty;
    defer deep.deinit(testing.allocator);
    try deep.appendSlice(testing.allocator, "{\"contents\":[{\"parts\":[{\"text\":\"x\"}]}],\"tools\":[{\"functionDeclarations\":[{\"name\":\"f\",\"parameters\":");
    for (0..json_schema.max_schema_depth + 4) |_| {
        try deep.appendSlice(testing.allocator, "{\"type\":\"ARRAY\",\"items\":");
    }
    try deep.appendSlice(testing.allocator, "{\"type\":\"STRING\"}");
    for (0..json_schema.max_schema_depth + 4) |_| {
        try deep.append(testing.allocator, '}');
    }
    try deep.appendSlice(testing.allocator, "}]}]}");
    var deep_tp = try parseTestRequest(deep.items, null);
    defer deep_tp.deinit();
    switch (deep_tp.outcome) {
        .ok => return error.ExpectedDeepSchemaFault,
        .fault => {},
    }
}

test "formatChunk, formatNonStreamingResponse, and formatCountTokensResponse emit canonical Gemini JSON" {
    const a = testing.allocator;

    // Thinking delta chunk.
    const t_chunk = try formatChunk(a, .{ .thought_text = "plan \"a\"" });
    defer a.free(t_chunk);
    try testing.expectEqualStrings(
        "{\"candidates\":[{\"index\":0,\"content\":{\"role\":\"model\",\"parts\":[{\"thought\":true,\"text\":\"plan \\\"a\\\"\"}]}}]}",
        t_chunk,
    );

    // Function call chunk with JSON args.
    const calls = [_]FunctionCallPart{.{ .id = "call_1", .name = "read_file", .arguments = "{\"path\":\"a.zig\"}" }};
    const c_chunk = try formatChunk(a, .{ .tool_calls = &calls });
    defer a.free(c_chunk);
    try testing.expectEqualStrings(
        "{\"candidates\":[{\"index\":0,\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"id\":\"call_1\",\"name\":\"read_file\",\"args\":{\"path\":\"a.zig\"}}}]}}]}",
        c_chunk,
    );

    // Terminal chunk with finishReason + usageMetadata (cached + thoughts accounting).
    const end_chunk = try formatChunk(a, .{
        .finish_reason = finishReason("stop"),
        .usage = .{ .prompt_tokens = 100, .cached_tokens = 60, .completion_tokens = 30, .thoughts_tokens = 12 },
        .model_version = "org/local-model",
    });
    defer a.free(end_chunk);
    try testing.expectEqualStrings(
        "{\"candidates\":[{\"index\":0,\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":100,\"cachedContentTokenCount\":60,\"candidatesTokenCount\":18,\"thoughtsTokenCount\":12,\"totalTokenCount\":130},\"modelVersion\":\"org/local-model\"}",
        end_chunk,
    );

    // Non-streaming with includeThoughts=false suppresses thought part while keeping thoughtsTokenCount.
    const resp = try formatNonStreamingResponse(
        a,
        "hidden reasoning",
        false,
        "visible answer",
        &.{},
        "length",
        .{ .prompt_tokens = 20, .cached_tokens = 0, .completion_tokens = 10, .thoughts_tokens = 4 },
        "m1",
    );
    defer a.free(resp);
    try testing.expect(std.mem.indexOf(u8, resp, "hidden reasoning") == null);
    try testing.expect(std.mem.indexOf(u8, resp, "\"text\":\"visible answer\"") != null);
    try testing.expect(std.mem.indexOf(u8, resp, "\"finishReason\":\"MAX_TOKENS\"") != null);
    try testing.expect(std.mem.indexOf(u8, resp, "\"candidatesTokenCount\":6") != null);
    try testing.expect(std.mem.indexOf(u8, resp, "\"thoughtsTokenCount\":4") != null);
    try testing.expect(std.mem.indexOf(u8, resp, "cachedContentTokenCount") == null);

    // countTokens response.
    const ct = try formatCountTokensResponse(a, 77);
    defer a.free(ct);
    try testing.expectEqualStrings("{\"totalTokens\":77}", ct);
}

fn expectParseFault(body: []const u8, substr: ?[]const u8) !void {
    var tp = try parseTestRequest(body, null);
    defer tp.deinit();
    switch (tp.outcome) {
        .ok => return error.ExpectedFault,
        .fault => |f| if (substr) |want| {
            try testing.expect(std.mem.indexOf(u8, f, want) != null);
        },
    }
}

test "appendNormalizedGeminiSchema and parseTools enforce depth, type list cap, and shared visit budget" {
    const a = testing.allocator;

    // 1. Non-object `items` (isSchemaSingleKey) nesting deeper than max_schema_depth -> 400.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "{\"contents\":[{\"parts\":[{\"text\":\"x\"}]}],\"tools\":[{\"functionDeclarations\":[{\"name\":\"f\",\"parameters\":{\"type\":\"ARRAY\",\"items\":");
        for (0..json_schema.max_schema_depth + 4) |_| try buf.append(a, '[');
        try buf.append(a, '1');
        for (0..json_schema.max_schema_depth + 4) |_| try buf.append(a, ']');
        try buf.appendSlice(a, "}}]}]}");
        try expectParseFault(buf.items, "budget");
    }

    // 2. Non-object `items` wide array exceeding SchemaVisitBudget -> 400.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "{\"contents\":[{\"parts\":[{\"text\":\"x\"}]}],\"tools\":[{\"functionDeclarations\":[{\"name\":\"f\",\"parameters\":{\"type\":\"ARRAY\",\"items\":[");
        for (0..json_schema.max_schema_visits + 8) |i| {
            if (i > 0) try buf.append(a, ',');
            try buf.append(a, '1');
        }
        try buf.appendSlice(a, "]}}]}]}");
        try expectParseFault(buf.items, "budget");
    }

    // 3. `"type"` array exceeding max_type_list_len and non-string items -> 400.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "{\"contents\":[{\"parts\":[{\"text\":\"x\"}]}],\"tools\":[{\"functionDeclarations\":[{\"name\":\"f\",\"parameters\":{\"type\":[");
        for (0..json_schema.max_type_list_len + 1) |i| {
            if (i > 0) try buf.append(a, ',');
            try buf.appendSlice(a, "\"STRING\"");
        }
        try buf.appendSlice(a, "]}}]}]}");
        try expectParseFault(buf.items, "parameters");
    }
    try expectParseFault(
        "{\"contents\":[{\"parts\":[{\"text\":\"x\"}]}],\"tools\":[{\"functionDeclarations\":[{\"name\":\"f\",\"parameters\":{\"type\":[\"STRING\",123]}}]}]}",
        "parameters",
    );

    // 4. Non-string/non-array `"type"`, non-object `properties`, non-array `anyOf` deep subtrees -> 400.
    inline for (.{ "type", "properties", "anyOf" }) |kw| {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "{\"contents\":[{\"parts\":[{\"text\":\"x\"}]}],\"tools\":[{\"functionDeclarations\":[{\"name\":\"f\",\"parameters\":{\"" ++ kw ++ "\":");
        for (0..json_schema.max_schema_depth + 4) |_| try buf.appendSlice(a, if (std.mem.eql(u8, kw, "properties")) "[" else "{\"a\":");
        try buf.append(a, '1');
        for (0..json_schema.max_schema_depth + 4) |_| try buf.append(a, if (std.mem.eql(u8, kw, "properties")) ']' else '}');
        try buf.appendSlice(a, "}}]}]}");
        try expectParseFault(buf.items, "budget");
    }

    // 5. Shared request-wide SchemaVisitBudget across multiple functionDeclarations -> 400.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "{\"contents\":[{\"parts\":[{\"text\":\"x\"}]}],\"tools\":[{\"functionDeclarations\":[");
        // 20 tools x ~250 nodes each = ~5000 visits (> 4096), while each individual tool is well under 4096.
        for (0..20) |ti| {
            if (ti > 0) try buf.append(a, ',');
            try buf.print(a, "{{\"name\":\"f_{d}\",\"parameters\":{{\"type\":\"OBJECT\",\"properties\":{{", .{ti});
            for (0..120) |pi| {
                if (pi > 0) try buf.append(a, ',');
                try buf.print(a, "\"p{d}\":{{\"type\":\"STRING\"}}", .{pi});
            }
            try buf.appendSlice(a, "}}}");
        }
        try buf.appendSlice(a, "]}]}");
        try expectParseFault(buf.items, "budget");
    }
}

test "parseRequest enforces DoS caps on total parts, expanded messages, tools, and allowedFunctionNames" {
    const a = testing.allocator;

    // 1. Single content item with > MAX_INPUT_ITEMS parts -> 400.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "{\"contents\":[{\"role\":\"user\",\"parts\":[");
        for (0..request_parse.MAX_INPUT_ITEMS + 1) |i| {
            if (i > 0) try buf.append(a, ',');
            try buf.appendSlice(a, "{\"functionResponse\":{\"name\":\"f\",\"response\":\"ok\"}}");
        }
        try buf.appendSlice(a, "]}]}");
        try expectParseFault(buf.items, "total parts");
    }

    // 2. Expanded messages exceeding MAX_INPUT_ITEMS (systemInstruction + MAX_INPUT_ITEMS turns) -> 400.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "{\"systemInstruction\":\"sys\",\"contents\":[");
        for (0..request_parse.MAX_INPUT_ITEMS) |i| {
            if (i > 0) try buf.append(a, ',');
            try buf.appendSlice(a, "{\"role\":\"user\",\"parts\":[{\"text\":\"x\"}]}");
        }
        try buf.appendSlice(a, "]}");
        try expectParseFault(buf.items, "messages");
    }

    // 3. tools_arr.len > MAX_TOOLS -> 400.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "{\"contents\":[{\"parts\":[{\"text\":\"x\"}]}],\"tools\":[");
        for (0..request_parse.MAX_TOOLS + 1) |i| {
            if (i > 0) try buf.append(a, ',');
            try buf.appendSlice(a, "{}");
        }
        try buf.appendSlice(a, "]}");
        try expectParseFault(buf.items, "'tools' may have at most");
    }

    // 4. allowedFunctionNames.len > MAX_TOOLS -> 400.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "{\"contents\":[{\"parts\":[{\"text\":\"x\"}]}],\"tools\":[{\"functionDeclarations\":[{\"name\":\"f\"}]}],\"toolConfig\":{\"functionCallingConfig\":{\"mode\":\"ANY\",\"allowedFunctionNames\":[");
        for (0..request_parse.MAX_TOOLS + 1) |i| {
            if (i > 0) try buf.append(a, ',');
            try buf.appendSlice(a, "\"f\"");
        }
        try buf.appendSlice(a, "]}}}");
        try expectParseFault(buf.items, "allowedFunctionNames");
    }
}

test "parseRequest filters tools_json by allowedFunctionNames and refuses NONE with allowedFunctionNames" {
    const tools_prefix =
        \\{"contents":[{"parts":[{"text":"hi"}]}],
        \\ "tools":[{"functionDeclarations":[
        \\   {"name":"read_file","description":"r"},
        \\   {"name":"grep","description":"g"},
        \\   {"name":"write_file","description":"w"},
        \\   {"name":"bash","description":"b"}
        \\ ]}],
    ;

    // Multi-tool ANY subset (out-of-order + duplicate): filters tools_json in declaration order, keeps .required.
    {
        const body = tools_prefix ++
            \\"toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":["bash","read_file","read_file"]}}}
        ;
        var tp = try parseTestRequest(body, null);
        defer tp.deinit();
        const req = switch (tp.outcome) {
            .ok => |*r| r,
            .fault => return error.UnexpectedFault,
        };
        try testing.expectEqualDeep(tool_calls_mod.ToolChoice.required, req.tool_choice);
        try testing.expectEqual(@as(usize, 2), req.allowed_function_names.items.len);
        const tj = req.tools_json.?;
        const pos_read = std.mem.indexOf(u8, tj, "\"name\":\"read_file\"") orelse return error.MissingAllowedTool;
        const pos_bash = std.mem.indexOf(u8, tj, "\"name\":\"bash\"") orelse return error.MissingAllowedTool;
        try testing.expect(pos_read < pos_bash);
        try testing.expect(std.mem.indexOf(u8, tj, "\"name\":\"grep\"") == null);
        try testing.expect(std.mem.indexOf(u8, tj, "\"name\":\"write_file\"") == null);
    }

    // Deduplicated single-tool ANY subset -> .named forced tool choice + filtered tools_json.
    {
        const body = tools_prefix ++
            \\"toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":["grep","grep"]}}}
        ;
        var tp = try parseTestRequest(body, null);
        defer tp.deinit();
        const req = switch (tp.outcome) {
            .ok => |*r| r,
            .fault => return error.UnexpectedFault,
        };
        try testing.expectEqualDeep(tool_calls_mod.ToolChoice{ .named = "grep" }, req.tool_choice);
        const tj = req.tools_json.?;
        try testing.expect(std.mem.indexOf(u8, tj, "\"name\":\"grep\"") != null);
        try testing.expect(std.mem.indexOf(u8, tj, "\"name\":\"read_file\"") == null);
    }

    // AUTO and VALIDATED subsets: keep .auto and expose ONLY the allowed tools.
    inline for (.{ "AUTO", "VALIDATED" }) |mode| {
        const body = tools_prefix ++
            \\"toolConfig":{"functionCallingConfig":{"mode":"
        ++ mode ++
            \\","allowedFunctionNames":["write_file"]}}}
        ;
        var tp = try parseTestRequest(body, null);
        defer tp.deinit();
        const req = switch (tp.outcome) {
            .ok => |*r| r,
            .fault => return error.UnexpectedFault,
        };
        try testing.expectEqualDeep(tool_calls_mod.ToolChoice.auto, req.tool_choice);
        const tj = req.tools_json.?;
        try testing.expect(std.mem.indexOf(u8, tj, "\"name\":\"write_file\"") != null);
        try testing.expect(std.mem.indexOf(u8, tj, "\"name\":\"bash\"") == null);
        try testing.expect(std.mem.indexOf(u8, tj, "\"name\":\"read_file\"") == null);
    }

    // Unknown function name -> 400 naming the unknown function.
    try expectParseFault(
        tools_prefix ++ "\"toolConfig\":{\"functionCallingConfig\":{\"mode\":\"AUTO\",\"allowedFunctionNames\":[\"no_such_tool\"]}}}",
        "no_such_tool",
    );

    // NONE + non-empty allowedFunctionNames -> 400 naming allowedFunctionNames.
    try expectParseFault(
        tools_prefix ++ "\"toolConfig\":{\"functionCallingConfig\":{\"mode\":\"NONE\",\"allowedFunctionNames\":[\"read_file\"]}}}",
        "allowedFunctionNames",
    );
}

test "parseRequest correlates ID-less functionResponse FIFO per name and rejects empty response or user functionCall" {
    // Repeated calls to same function name without IDs correlate FIFO to call_1, call_2, call_3.
    {
        const body =
            \\{
            \\  "contents": [
            \\    {"role": "user", "parts": [{"text": "check"}]},
            \\    {
            \\      "role": "model",
            \\      "parts": [
            \\        {"functionCall": {"name": "read_file", "args": {"path": "a"}}},
            \\        {"functionCall": {"name": "grep", "args": {"q": "x"}}},
            \\        {"functionCall": {"name": "read_file", "args": {"path": "b"}}}
            \\      ]
            \\    },
            \\    {
            \\      "role": "user",
            \\      "parts": [
            \\        {"functionResponse": {"name": "read_file", "response": {"output": "first"}}},
            \\        {"functionResponse": {"name": "grep", "response": {"output": "mid"}}},
            \\        {"functionResponse": {"name": "read_file", "response": {"output": "second"}}}
            \\      ]
            \\    }
            \\  ]
            \\}
        ;
        var tp = try parseTestRequest(body, null);
        defer tp.deinit();
        const req = switch (tp.outcome) {
            .ok => |*r| r,
            .fault => return error.UnexpectedFault,
        };
        try testing.expectEqual(@as(usize, 5), req.messages.items.len);
        const tcs = req.messages.items[1].tool_calls.?;
        try testing.expectEqualStrings("call_1", tcs[0].id);
        try testing.expectEqualStrings("call_2", tcs[1].id);
        try testing.expectEqualStrings("call_3", tcs[2].id);
        try testing.expectEqualStrings("call_1", req.messages.items[2].tool_call_id.?);
        try testing.expectEqualStrings("first", req.messages.items[2].content);
        try testing.expectEqualStrings("call_2", req.messages.items[3].tool_call_id.?);
        try testing.expectEqualStrings("mid", req.messages.items[3].content);
        try testing.expectEqualStrings("call_3", req.messages.items[4].tool_call_id.?);
        try testing.expectEqualStrings("second", req.messages.items[4].content);
    }

    // Explicit id consumes its matching entry so a later ID-less response gets the remaining call.
    {
        const body =
            \\{
            \\  "contents": [
            \\    {"role": "model", "parts": [
            \\      {"functionCall": {"id": "fc_1", "name": "read_file", "args": {}}},
            \\      {"functionCall": {"id": "fc_2", "name": "read_file", "args": {}}}
            \\    ]},
            \\    {"role": "user", "parts": [
            \\      {"functionResponse": {"id": "fc_1", "name": "read_file", "response": {"output": "one"}}},
            \\      {"functionResponse": {"name": "read_file", "response": {"output": "two"}}}
            \\    ]}
            \\  ]
            \\}
        ;
        var tp = try parseTestRequest(body, null);
        defer tp.deinit();
        const req = switch (tp.outcome) {
            .ok => |*r| r,
            .fault => return error.UnexpectedFault,
        };
        try testing.expectEqualStrings("fc_1", req.messages.items[1].tool_call_id.?);
        try testing.expectEqualStrings("fc_2", req.messages.items[2].tool_call_id.?);
    }

    // Missing/empty both id and name on functionResponse -> 400.
    try expectParseFault(
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"functionResponse\":{\"response\":{\"output\":\"x\"}}}]}]}",
        "functionResponse",
    );
    try expectParseFault(
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"functionResponse\":{\"id\":\"\",\"name\":\"\",\"response\":{\"output\":\"x\"}}}]}]}",
        "functionResponse",
    );

    // functionCall under role "user" or "system" -> 400.
    try expectParseFault(
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"functionCall\":{\"name\":\"f\",\"args\":{}}}]}]}",
        "functionCall",
    );
    try expectParseFault(
        "{\"contents\":[{\"role\":\"system\",\"parts\":[{\"functionCall\":{\"name\":\"f\",\"args\":{}}}]}]}",
        "functionCall",
    );
}

var counting_decoder_calls: usize = 0;

fn countingFailingImageDecoder(
    _: std.mem.Allocator,
    _: *std.ArrayList(chat_mod.ImageData),
    _: []const u8,
    _: chat_mod.VisionPreproc,
) ?[]const u8 {
    counting_decoder_calls += 1;
    return "corrupt image bytes";
}

test "appendInlineData short-circuits after first media_fault and rejects invalid MIME syntax" {
    // 1. After an unsupported MIME sets media_fault, subsequent inlineData parts do not invoke decoder.
    counting_decoder_calls = 0;
    {
        const body =
            \\{"contents":[{"role":"user","parts":[
            \\  {"inlineData":{"mimeType":"application/pdf","data":"AAAA"}},
            \\  {"inlineData":{"mimeType":"image/png","data":"AAAA"}},
            \\  {"inlineData":{"mimeType":"image/png","data":"BBBB"}}
            \\]}]}
        ;
        var tp = try parseTestRequest(body, countingFailingImageDecoder);
        defer tp.deinit();
        const req = switch (tp.outcome) {
            .ok => |*r| r,
            .fault => return error.UnexpectedFault,
        };
        try testing.expect(req.media_fault != null);
        try testing.expectEqual(@as(usize, 0), counting_decoder_calls);
    }

    // 2. After first image decode fails, subsequent images do not invoke decoder.
    counting_decoder_calls = 0;
    {
        const body =
            \\{"contents":[{"role":"user","parts":[
            \\  {"inlineData":{"mimeType":"image/png","data":"AAAA"}},
            \\  {"inlineData":{"mimeType":"image/png","data":"BBBB"}},
            \\  {"inlineData":{"mimeType":"image/png","data":"CCCC"}}
            \\]}]}
        ;
        var tp = try parseTestRequest(body, countingFailingImageDecoder);
        defer tp.deinit();
        const req = switch (tp.outcome) {
            .ok => |*r| r,
            .fault => return error.UnexpectedFault,
        };
        try testing.expect(req.media_fault != null);
        try testing.expectEqual(@as(usize, 1), counting_decoder_calls);
    }

    // 3. Invalid MIME characters (`;`, `,`, whitespace, control bytes) -> 400 fault.
    const bad_mimes = [_][]const u8{
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"inlineData\":{\"mimeType\":\"image/png;charset=utf-8\",\"data\":\"AA==\"}}]}]}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"inlineData\":{\"mimeType\":\"image/png,extra\",\"data\":\"AA==\"}}]}]}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"inlineData\":{\"mimeType\":\"image/ png\",\"data\":\"AA==\"}}]}]}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"inlineData\":{\"mimeType\":\"image/png\\r\\n\",\"data\":\"AA==\"}}]}]}",
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"inlineData\":{\"mimeType\":\"image/png\\u0000\",\"data\":\"AA==\"}}]}]}",
    };
    for (bad_mimes) |body| {
        try expectParseFault(body, "mimeType");
    }
}

test "parseRequest treats THINKING_LEVEL_UNSPECIFIED as unset" {
    inline for (.{ "THINKING_LEVEL_UNSPECIFIED", "thinking_level_unspecified" }) |lvl| {
        const body = "{\"contents\":[{\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"thinkingConfig\":{\"thinkingLevel\":\"" ++ lvl ++ "\"}}}";
        var tp = try parseTestRequest(body, null);
        defer tp.deinit();
        const req = switch (tp.outcome) {
            .ok => |*r| r,
            .fault => return error.UnexpectedFault,
        };
        try testing.expect(req.gen.thinking.present);
        try testing.expect(req.gen.thinking.level == null);
    }
}

test "formatChunk preserves last value for duplicate functionCall arg keys, propagates OOM, and clamps thoughtsTokenCount" {
    const a = testing.allocator;

    // Duplicate keys preserve last value instead of collapsing args to `{}`.
    const dup_calls = [_]FunctionCallPart{.{
        .id = "call_1",
        .name = "read_file",
        .arguments = "{\"path\":\"a.zig\",\"path\":\"b.zig\"}",
    }};
    const dup_chunk = try formatChunk(a, .{ .tool_calls = &dup_calls });
    defer a.free(dup_chunk);
    try testing.expectEqualStrings(
        "{\"candidates\":[{\"index\":0,\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"id\":\"call_1\",\"name\":\"read_file\",\"args\":{\"path\":\"b.zig\"}}}]}}]}",
        dup_chunk,
    );

    // OOM inside writeFunctionCallArgs propagates error.OutOfMemory rather than collapsing to `{}`.
    {
        var out: std.Io.Writer.Allocating = .init(a);
        defer out.deinit();
        var failing = testing.FailingAllocator.init(a, .{ .fail_index = 0 });
        try expectError(error.OutOfMemory, writeFunctionCallArgs(&out.writer, failing.allocator(), "{\"k\":\"v\"}"));
    }

    // thoughts_tokens > completion_tokens clamps thoughtsTokenCount to preserve exact sum identity.
    const clamped = try formatChunk(a, .{
        .finish_reason = "STOP",
        .usage = .{ .prompt_tokens = 100, .cached_tokens = 150, .completion_tokens = 10, .thoughts_tokens = 18 },
    });
    defer a.free(clamped);
    try testing.expectEqualStrings(
        "{\"candidates\":[{\"index\":0,\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":100,\"cachedContentTokenCount\":100,\"candidatesTokenCount\":0,\"thoughtsTokenCount\":10,\"totalTokenCount\":110}}",
        clamped,
    );

    // Zero completion_tokens with positive thoughts_tokens clamps to 0 and omits thoughtsTokenCount.
    const zero_comp = try formatChunk(a, .{
        .finish_reason = "STOP",
        .usage = .{ .prompt_tokens = 50, .completion_tokens = 0, .thoughts_tokens = 5 },
    });
    defer a.free(zero_comp);
    try testing.expectEqualStrings(
        "{\"candidates\":[{\"index\":0,\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":50,\"candidatesTokenCount\":0,\"totalTokenCount\":50}}",
        zero_comp,
    );
}

test "parseRequest leaks zero memory on OOM across ownership transfers" {
    const body =
        \\{
        \\  "systemInstruction": {"parts": [{"text": "s1"}, {"text": "s2"}]},
        \\  "contents": [
        \\    {"role": "user", "parts": [{"text": "t1"}, {"text": "t2"}, {"inlineData": {"mimeType": "image/png", "data": "AA=="}}]},
        \\    {"role": "model", "parts": [
        \\      {"thought": true, "text": "r1"},
        \\      {"thought": true, "text": "r2"},
        \\      {"functionCall": {"name": "read_file", "args": {"path": "a.zig"}}}
        \\    ]},
        \\    {"role": "user", "parts": [{"functionResponse": {"name": "read_file", "response": {"k": 1, "m": 2}}}]}
        \\  ],
        \\  "tools": [{"functionDeclarations": [{"name": "read_file", "parameters": {"type": "OBJECT"}}]}],
        \\  "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["read_file"]}},
        \\  "generationConfig": {"responseSchema": {"type": "OBJECT"}, "thinkingConfig": {"thinkingLevel": "LOW"}}
        \\}
    ;
    var doc = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{ .parse_numbers = false });
    defer doc.deinit();

    const Run = struct {
        fn call(alloc: std.mem.Allocator, root: std.json.ObjectMap) !void {
            var outcome = try parseRequest(alloc, root, stubImageDecoder, .{});
            switch (outcome) {
                .ok => |*r| r.deinit(),
                .fault => |f| alloc.free(f),
            }
        }
    };
    // Wrap `testing.allocator` (`std.heap.SafeAllocator`) so `resize`/`remap` always fall back
    // to `alloc`+`free`. `SafeAllocator.remap` succeeds or fails depending on remaining space in
    // its bump bucket, which shifts across iterations of `checkAllAllocationFailures` and causes
    // spurious `error.NondeterministicMemoryUsage` whenever a `toOwnedSlice`/growth `remap`
    // crosses a bucket boundary. Disabling in-place resize also exercises OOM on every fallback
    // `toOwnedSlice` and growth allocation while preserving `SafeAllocator`'s full leak checks.
    const NoInPlaceResize = struct {
        backing: std.mem.Allocator,
        fn allocator(self: *@This()) std.mem.Allocator {
            return .{
                .ptr = self,
                .vtable = &.{
                    .alloc = allocFn,
                    .resize = std.mem.Allocator.noResize,
                    .remap = std.mem.Allocator.noRemap,
                    .free = freeFn,
                },
            };
        }
        fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.backing.rawAlloc(len, alignment, ra);
        }
        fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ra: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.backing.rawFree(memory, alignment, ra);
        }
    };
    var det_alloc: NoInPlaceResize = .{ .backing = testing.allocator };
    try testing.checkAllAllocationFailures(det_alloc.allocator(), Run.call, .{doc.value.object});
}

test "parseRequest refuses negative generationConfig.seed by name and accepts zero" {
    try expectParseFault(
        "{\"contents\":[{\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"seed\":-5}}",
        "'generationConfig.seed' must be a non-negative integer",
    );
    var tp = try parseTestRequest(
        "{\"contents\":[{\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"seed\":0}}",
        null,
    );
    defer tp.deinit();
    const req = switch (tp.outcome) {
        .ok => |*r| r,
        .fault => return error.UnexpectedFault,
    };
    try testing.expectEqual(@as(?u64, 0), req.gen.seed);
}

test "appendNormalizedGeminiSchema merges nullable into array type lists and drops nullable" {
    const body =
        \\{"contents":[{"parts":[{"text":"hi"}]}],"tools":[{"functionDeclarations":[{"name":"f","parameters":{
        \\  "type":"OBJECT",
        \\  "properties":{
        \\    "a":{"type":"STRING","nullable":true},
        \\    "b":{"type":["STRING","INTEGER"],"nullable":true},
        \\    "c":{"type":["STRING","NULL"],"nullable":true}
        \\  }
        \\}}]}]}
    ;
    var tp = try parseTestRequest(body, null);
    defer tp.deinit();
    const req = switch (tp.outcome) {
        .ok => |*r| r,
        .fault => return error.UnexpectedFault,
    };
    const tj = req.tools_json.?;
    try testing.expect(std.mem.indexOf(u8, tj, "\"nullable\"") == null);
    try testing.expect(std.mem.indexOf(u8, tj, "\"a\":{\"type\":[\"string\",\"null\"]}") != null);
    try testing.expect(std.mem.indexOf(u8, tj, "\"b\":{\"type\":[\"string\",\"integer\",\"null\"]}") != null);
    try testing.expect(std.mem.indexOf(u8, tj, "\"c\":{\"type\":[\"string\",\"null\"]}") != null);
}

test "writeChunk: zero heap allocations on normal text/thought deltas and bit-exact parity with formatChunk including >4 KiB fallback" {
    const a = testing.allocator;
    const special = "hi \"q\"\\b\n\r\t\x00\x1b héllo \u{4e2d}\u{6587} \u{1F600}";

    const specs = [_]ChunkSpec{
        .{ .thought_text = special, .model_version = "org/model" },
        .{ .text = special, .model_version = "org/model" },
        .{ .thought_text = special, .text = special, .finish_reason = "STOP", .usage = .{
            .prompt_tokens = 12,
            .cached_tokens = 4,
            .completion_tokens = 8,
            .thoughts_tokens = 3,
        }, .model_version = "org/model" },
    };

    for (specs) |spec| {
        const expected = try formatChunk(a, spec);
        defer a.free(expected);

        var stack_buf: [4096]u8 = undefined;
        var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, testing.failing_allocator);
        var out: std.Io.Writer.Allocating = try .initCapacity(bfa.allocator(), stack_buf.len);
        defer out.deinit();

        try writeChunk(&out.writer, testing.failing_allocator, spec);
        try testing.expectEqualStrings(expected, out.written());
    }

    var big: [5000]u8 = @splat('G');
    big[0] = '"';
    big[2500] = '\n';
    big[4999] = '\\';
    const big_spec: ChunkSpec = .{ .text = &big, .model_version = "org/model" };
    const expected_big = try formatChunk(a, big_spec);
    defer a.free(expected_big);

    var stack_buf: [4096]u8 = undefined;
    var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, a);
    var out: std.Io.Writer.Allocating = try .initCapacity(bfa.allocator(), stack_buf.len);
    defer out.deinit();
    try writeChunk(&out.writer, a, big_spec);
    try testing.expectEqualStrings(expected_big, out.written());
}

test "hunt repro: explicit JSON null parametersJsonSchema and responseJsonSchema must not shadow legacy parameters and responseSchema" {
    const body =
        \\{
        \\  "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        \\  "tools": [{
        \\    "functionDeclarations": [{
        \\      "name": "get_weather",
        \\      "parametersJsonSchema": null,
        \\      "parameters": {
        \\        "type": "OBJECT",
        \\        "properties": {"city": {"type": "STRING"}},
        \\        "required": ["city"]
        \\      }
        \\    }]
        \\  }],
        \\  "generationConfig": {
        \\    "responseMimeType": "application/json",
        \\    "responseJsonSchema": null,
        \\    "responseSchema": {
        \\      "type": "OBJECT",
        \\      "properties": {"answer": {"type": "STRING"}},
        \\      "required": ["answer"]
        \\    }
        \\  }
        \\}
    ;
    var tp = try parseTestRequest(body, null);
    defer tp.deinit();
    const req = switch (tp.outcome) {
        .ok => |*r| r,
        .fault => return error.UnexpectedFault,
    };
    // Tool parameters must not be erased to empty properties when parametersJsonSchema is JSON null.
    try testing.expect(req.tools_json != null);
    try testing.expect(std.mem.indexOf(u8, req.tools_json.?, "\"city\"") != null);
    // Structured output responseSchema must not be dropped when responseJsonSchema is JSON null.
    try testing.expect(req.gen.response_schema_json != null);
    try testing.expect(std.mem.indexOf(u8, req.gen.response_schema_json.?, "\"answer\"") != null);

    // Explicit JSON null on camelCase keys falls through to snake_case aliases across all alias lookups.
    const alias_body =
        \\{
        \\  "systemInstruction": null,
        \\  "system_instruction": {"parts": [{"text": "be concise"}]},
        \\  "contents": [{"role": "user", "parts": [
        \\    {"text": "look"},
        \\    {"inlineData": null, "inline_data": {"mimeType": null, "mime_type": "image/png", "data": "AA=="}}
        \\  ]}],
        \\  "tools": [{
        \\    "functionDeclarations": null,
        \\    "function_declarations": [{
        \\      "name": "lookup",
        \\      "parametersJsonSchema": null,
        \\      "parameters_json_schema": {"type": "object", "properties": {"q": {"type": "string"}}}
        \\    }]
        \\  }],
        \\  "generationConfig": null,
        \\  "generation_config": {
        \\    "responseMimeType": null,
        \\    "response_mime_type": "application/json",
        \\    "responseJsonSchema": null,
        \\    "response_json_schema": null,
        \\    "responseSchema": null,
        \\    "response_schema": {"type": "OBJECT", "properties": {"ok": {"type": "BOOLEAN"}}},
        \\    "thinkingConfig": null,
        \\    "thinking_config": {
        \\      "includeThoughts": null,
        \\      "include_thoughts": false,
        \\      "thinkingBudget": null,
        \\      "thinking_budget": 256
        \\    }
        \\  }
        \\}
    ;
    var tp_alias = try parseTestRequest(alias_body, null);
    defer tp_alias.deinit();
    const alias_req = switch (tp_alias.outcome) {
        .ok => |*r| r,
        .fault => return error.UnexpectedFault,
    };
    try testing.expectEqualStrings("system", alias_req.messages.items[0].role);
    try testing.expectEqualStrings("be concise", alias_req.messages.items[0].content);
    try testing.expectEqual(@as(usize, 1), alias_req.n_images);
    try testing.expect(std.mem.indexOf(u8, alias_req.tools_json.?, "\"q\"") != null);
    try testing.expect(std.mem.indexOf(u8, alias_req.gen.response_schema_json.?, "\"ok\"") != null);
    try testing.expect(alias_req.gen.thinking.present);
    try testing.expect(!alias_req.gen.thinking.include_thoughts);
    try testing.expectEqual(@as(?i32, 256), alias_req.gen.thinking.budget);

    // Explicit null on required inlineData.mimeType without mime_type still faults 400.
    try expectParseFault(
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"inlineData\":{\"mimeType\":null,\"data\":\"AA==\"}}]}]}",
        "mimeType",
    );
}

test "issue #1155: Gemini parseModelAction accepts plain, slash, percent-encoded, and colon-tag --alias IDs" {
    const Case = struct { path: []const u8, model: []const u8, action: Action };
    for ([_]Case{
        .{ .path = "/v1beta/models/gemini-2.5-pro:generateContent", .model = "gemini-2.5-pro", .action = .generate },
        .{ .path = "/v1beta/models/openai/gpt-4o:streamGenerateContent?alt=sse", .model = "openai/gpt-4o", .action = .stream },
        .{ .path = "/v1beta/models/openai%2Fgpt-4o:countTokens", .model = "openai/gpt-4o", .action = .count_tokens },
        .{ .path = "/v1beta/models/qwen3:32b:generateContent", .model = "qwen3:32b", .action = .generate },
    }) |c| {
        var buf: [512]u8 = undefined;
        const parsed = parseModelAction(c.path, &buf) orelse return error.TestUnexpectedResult;
        try testing.expectEqualStrings(c.model, parsed.model);
        try testing.expectEqual(c.action, parsed.action);
    }
}

test "issue #1656: Gemini parseRequest parses cache_prompt boolean and rejects non-booleans" {
    for ([_]struct { body: []const u8, want: ?bool }{
        .{ .body = "{\"contents\":[{\"parts\":[{\"text\":\"hi\"}]}]}", .want = null },
        .{ .body = "{\"contents\":[{\"parts\":[{\"text\":\"hi\"}]}],\"cache_prompt\":null}", .want = null },
        .{ .body = "{\"contents\":[{\"parts\":[{\"text\":\"hi\"}]}],\"cache_prompt\":true}", .want = true },
        .{ .body = "{\"contents\":[{\"parts\":[{\"text\":\"hi\"}]}],\"cache_prompt\":false}", .want = false },
    }) |c| {
        var tp = try parseTestRequest(c.body, null);
        defer tp.deinit();
        const req = switch (tp.outcome) {
            .ok => |*r| r,
            .fault => return error.UnexpectedFault,
        };
        try testing.expectEqual(c.want, req.cache_prompt);
    }
    try expectParseFault(
        "{\"contents\":[{\"parts\":[{\"text\":\"hi\"}]}],\"cache_prompt\":\"false\"}",
        "cache_prompt",
    );
}
