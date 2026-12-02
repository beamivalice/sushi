//! Pure host-tier Gemini API dialect (`/v1beta/models/{model}:{action}`).
//!
//! Strictly MLX-free L4 host leaf (`scripts/lint/server_ingress_layer.zig`, `src/tests_host.zig`):
//! path/action parsing, request validation and translation into `chat.Message`s and canonical
//! OpenAI-shaped `tools_json`, legacy Gemini schema normalization, and streaming/non-streaming/
//! countTokens JSON formatters. HTTP plumbing and generation live in `src/gemini_api.zig`.
const std = @import("std");
const chat_mod = @import("chat.zig");
const json_schema = @import("text/json_schema.zig");
const json_text = @import("text/json_text.zig");
const request_parse = @import("request_parse.zig");
const stop_sequences = @import("stop_sequences.zig");
const tool_calls_mod = @import("tool_calls.zig");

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
    if (root.get("systemInstruction") orelse root.get("system_instruction")) |sys_val| {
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
    for (contents_arr, 0..) |item, idx| {
        const obj = switch (item) {
            .object => |o| o,
            else => {
                req.deinit();
                return makeFault(allocator, "'contents[{d}]' must be an object", .{idx});
            },
        };
        if (try parseContentItem(allocator, &req, obj, idx, &next_call_seq, image_decoder, vp)) |fault| {
            req.deinit();
            return .{ .fault = fault };
        }
    }

    // 3. Optional `tools` array (`functionDeclarations[]`).
    var declared = std.StringHashMap(void).init(allocator);
    defer declared.deinit();
    if (root.get("tools")) |tools_val| {
        if (try parseTools(allocator, &req, tools_val, &declared)) |fault| {
            req.deinit();
            return .{ .fault = fault };
        }
    }

    // 4. Optional `toolConfig`.
    if (root.get("toolConfig") orelse root.get("tool_config")) |tc_val| {
        if (try parseToolConfig(allocator, &req, tc_val, &declared)) |fault| {
            req.deinit();
            return .{ .fault = fault };
        }
    }

    // 5. Optional `generationConfig`.
    if (root.get("generationConfig") orelse root.get("generation_config")) |gc_val| {
        if (try parseGenerationConfig(allocator, &req, gc_val)) |fault| {
            req.deinit();
            return .{ .fault = fault };
        }
    }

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
            if (s.len > 0) try req.messages.append(allocator, .{ .role = "system", .content = s });
            return null;
        },
        .object => |obj| {
            const parts_val = obj.get("parts") orelse return null;
            const parts = switch (parts_val) {
                .null => return null,
                .array => |a| a.items,
                else => return try std.fmt.allocPrint(allocator, "'systemInstruction.parts' must be an array", .{}),
            };
            var join: chat_mod.TextJoin = .{};
            errdefer join.deinit(allocator);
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
            const joined = try join.finish(allocator);
            if (joined.owned) try req.owned_strings.append(allocator, joined.text);
            if (joined.text.len > 0) {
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

    fn flush(self: *TurnAccumulator, allocator: std.mem.Allocator, req: *ParsedRequest) !void {
        if (!self.has_any) return;
        const text_j = try self.text.finish(allocator);
        if (text_j.owned) try req.owned_strings.append(allocator, text_j.text);
        const thought_j = try self.thought.finish(allocator);
        if (thought_j.owned) try req.owned_strings.append(allocator, thought_j.text);

        var msg: chat_mod.Message = .{
            .role = self.role,
            .content = text_j.text,
        };
        if (std.mem.eql(u8, self.role, "assistant") and thought_j.text.len > 0) {
            msg.reasoning_content = thought_j.text;
        }
        if (self.calls.items.len > 0) {
            const owned_calls = try self.calls.toOwnedSlice(allocator);
            try req.owned_tool_calls.append(allocator, owned_calls);
            msg.tool_calls = owned_calls;
        }
        if (self.images.items.len > 0) {
            const owned_imgs = try self.images.toOwnedSlice(allocator);
            try req.owned_images.append(allocator, owned_imgs);
            msg.images = owned_imgs;
        }
        if (self.media_parts.items.len > 0) {
            const owned_mp = try self.media_parts.toOwnedSlice(allocator);
            try req.owned_parts.append(allocator, owned_mp);
            msg.media_parts = owned_mp;
        }
        try req.messages.append(allocator, msg);

        self.text = .{};
        self.thought = .{};
        self.calls = .empty;
        self.images = .empty;
        self.media_parts = .empty;
        self.has_any = false;
    }
};

fn parseContentItem(
    allocator: std.mem.Allocator,
    req: *ParsedRequest,
    obj: std.json.ObjectMap,
    idx: usize,
    next_call_seq: *usize,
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
        return try std.fmt.allocPrint(allocator, "'contents[{d}].role' has unsupported value \"{s}\" (expected \"user\" or \"model\")", .{ idx, raw_role[0..@min(raw_role.len, 32)] });

    const parts_val = obj.get("parts") orelse return try std.fmt.allocPrint(allocator, "'contents[{d}].parts' is required", .{idx});
    const parts = switch (parts_val) {
        .array => |a| a.items,
        else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts' must be an array", .{idx}),
    };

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
        if (pobj.get("functionResponse") orelse pobj.get("function_response")) |fr_val| {
            switch (fr_val) {
                .null => {},
                .object => |fr| {
                    try acc.flush(allocator, req);
                    if (try appendFunctionResponse(allocator, req, fr, idx, pidx)) |fault| return fault;
                    continue;
                },
                else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].functionResponse' must be an object", .{ idx, pidx }),
            }
        }

        if (pobj.get("functionCall") orelse pobj.get("function_call")) |fc_val| {
            switch (fc_val) {
                .null => {},
                .object => |fc| {
                    if (try appendFunctionCall(allocator, req, &acc, fc, idx, pidx, next_call_seq)) |fault| return fault;
                    continue;
                },
                else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].functionCall' must be an object", .{ idx, pidx }),
            }
        }

        if (pobj.get("inlineData") orelse pobj.get("inline_data")) |id_val| {
            switch (id_val) {
                .null => {},
                .object => |inl| {
                    if (try appendInlineData(allocator, req, &acc, inl, idx, pidx, image_decoder, vp)) |fault| return fault;
                    continue;
                },
                else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].inlineData' must be an object", .{ idx, pidx }),
            }
        }

        if (pobj.get("fileData") orelse pobj.get("file_data")) |fd_val| {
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

    try acc.flush(allocator, req);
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
        const synth = try std.fmt.allocPrint(allocator, "call_{d}", .{next_call_seq.*});
        next_call_seq.* += 1;
        try req.owned_strings.append(allocator, synth);
        call_id = synth;
    }

    var args_text: []const u8 = "{}";
    if (fc.get("args")) |av| {
        switch (av) {
            .null => {},
            .object => {
                var buf: std.ArrayList(u8) = .empty;
                errdefer buf.deinit(allocator);
                try json_text.appendValue(allocator, &buf, av);
                const owned = try buf.toOwnedSlice(allocator);
                try req.owned_strings.append(allocator, owned);
                args_text = owned;
            },
            .string => |s| args_text = s,
            else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].functionCall.args' must be an object", .{ idx, pidx }),
        }
    }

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
    const tool_call_id = if (id_str.len > 0) id_str else name_str;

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
    const owned = try buf.toOwnedSlice(allocator);
    try req.owned_strings.append(allocator, owned);
    return owned;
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
    const mime_val = inl.get("mimeType") orelse inl.get("mime_type") orelse
        return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].inlineData.mimeType' is required", .{ idx, pidx });
    const mime = switch (mime_val) {
        .string => |s| if (s.len > 0) s else return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].inlineData.mimeType' must be non-empty", .{ idx, pidx }),
        else => return try std.fmt.allocPrint(allocator, "'contents[{d}].parts[{d}].inlineData.mimeType' must be a string", .{ idx, pidx }),
    };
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
                .{ idx, mime[0..@min(mime.len, 64)] },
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
    req: *ParsedRequest,
    tools_val: std.json.Value,
    declared: *std.StringHashMap(void),
) !?[]u8 {
    const tools_arr = switch (tools_val) {
        .null => return null,
        .array => |a| a.items,
        else => return try std.fmt.allocPrint(allocator, "'tools' must be an array", .{}),
    };

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    try out.append(allocator, '[');
    var total_fns: usize = 0;

    for (tools_arr, 0..) |tool_val, ti| {
        const tobj = switch (tool_val) {
            .object => |o| o,
            else => return try std.fmt.allocPrint(allocator, "'tools[{d}]' must be an object", .{ti}),
        };
        const decls_val = tobj.get("functionDeclarations") orelse tobj.get("function_declarations") orelse continue;
        const decls = switch (decls_val) {
            .null => continue,
            .array => |a| a.items,
            else => return try std.fmt.allocPrint(allocator, "'tools[{d}].functionDeclarations' must be an array", .{ti}),
        };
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
                    .{ ti, di, name[0..@min(name.len, 64)] },
                );
            }
            const gop = try declared.getOrPut(name);
            if (gop.found_existing) {
                return try std.fmt.allocPrint(
                    allocator,
                    "'tools[{d}].functionDeclarations[{d}]' repeats the function name \"{s}\"",
                    .{ ti, di, name[0..@min(name.len, 64)] },
                );
            }

            var desc: []const u8 = "";
            if (decl.get("description")) |dv| switch (dv) {
                .null => {},
                .string => |s| desc = s,
                else => return try std.fmt.allocPrint(allocator, "'tools[{d}].functionDeclarations[{d}].description' must be a string", .{ ti, di }),
            };

            if (total_fns > 1) try out.append(allocator, ',');
            try out.appendSlice(allocator, "{\"type\":\"function\",\"function\":{\"name\":");
            try json_text.appendJsonString(allocator, &out, name);
            try out.appendSlice(allocator, ",\"description\":");
            try json_text.appendJsonString(allocator, &out, desc);
            try out.appendSlice(allocator, ",\"parameters\":");

            if (decl.get("parametersJsonSchema") orelse decl.get("parameters_json_schema")) |pjs| {
                switch (pjs) {
                    .null => try out.appendSlice(allocator, "{\"type\":\"object\",\"properties\":{}}"),
                    .object, .bool => {
                        var budget: json_schema.SchemaVisitBudget = .{};
                        if (!validateSchemaBudget(pjs, 0, &budget)) {
                            return try std.fmt.allocPrint(allocator, "'tools[{d}].functionDeclarations[{d}].parametersJsonSchema' exceeds schema depth or size budget", .{ ti, di });
                        }
                        try json_text.appendValue(allocator, &out, pjs);
                    },
                    else => return try std.fmt.allocPrint(allocator, "'tools[{d}].functionDeclarations[{d}].parametersJsonSchema' must be a JSON schema object", .{ ti, di }),
                }
            } else if (decl.get("parameters")) |legacy_p| {
                switch (legacy_p) {
                    .null => try out.appendSlice(allocator, "{\"type\":\"object\",\"properties\":{}}"),
                    .object => {
                        var budget: json_schema.SchemaVisitBudget = .{};
                        if (!try appendNormalizedGeminiSchema(allocator, &out, legacy_p, 0, &budget)) {
                            return try std.fmt.allocPrint(allocator, "'tools[{d}].functionDeclarations[{d}].parameters' exceeds schema depth or size budget", .{ ti, di });
                        }
                    },
                    else => return try std.fmt.allocPrint(allocator, "'tools[{d}].functionDeclarations[{d}].parameters' must be a JSON schema object", .{ ti, di }),
                }
            } else {
                try out.appendSlice(allocator, "{\"type\":\"object\",\"properties\":{}}");
            }
            try out.appendSlice(allocator, "}}");
        }
    }

    if (total_fns > 0) {
        try out.append(allocator, ']');
        req.tools_json = try out.toOwnedSlice(allocator);
    }
    return null;
}

fn parseToolConfig(
    allocator: std.mem.Allocator,
    req: *ParsedRequest,
    val: std.json.Value,
    declared: *const std.StringHashMap(void),
) !?[]u8 {
    const obj = switch (val) {
        .null => return null,
        .object => |o| o,
        else => return try std.fmt.allocPrint(allocator, "'toolConfig' must be an object", .{}),
    };
    const fcc_val = obj.get("functionCallingConfig") orelse obj.get("function_calling_config") orelse return null;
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

    if (fcc.get("allowedFunctionNames") orelse fcc.get("allowed_function_names")) |afn_val| {
        const arr = switch (afn_val) {
            .null => &[_]std.json.Value{},
            .array => |a| a.items,
            else => return try std.fmt.allocPrint(allocator, "'toolConfig.functionCallingConfig.allowedFunctionNames' must be an array", .{}),
        };
        for (arr, 0..) |item, i| {
            const name = switch (item) {
                .string => |s| if (s.len > 0) s else return try std.fmt.allocPrint(allocator, "'toolConfig.functionCallingConfig.allowedFunctionNames[{d}]' must be a non-empty string", .{i}),
                else => return try std.fmt.allocPrint(allocator, "'toolConfig.functionCallingConfig.allowedFunctionNames[{d}]' must be a string", .{i}),
            };
            if (!declared.contains(name)) {
                return try std.fmt.allocPrint(
                    allocator,
                    "'toolConfig.functionCallingConfig.allowedFunctionNames[{d}]' names undeclared function \"{s}\"",
                    .{ i, name[0..@min(name.len, 64)] },
                );
            }
            try req.allowed_function_names.append(allocator, name);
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

    if (gc.get("topP") orelse gc.get("top_p")) |v| switch (v) {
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

    if (gc.get("topK") orelse gc.get("top_k")) |v| switch (v) {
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

    if (gc.get("maxOutputTokens") orelse gc.get("max_output_tokens")) |v| switch (v) {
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
            if (n >= 0) {
                req.gen.seed = std.math.cast(u64, n);
            }
        },
    };

    if (gc.get("candidateCount") orelse gc.get("candidate_count")) |v| switch (v) {
        .null => {},
        else => {
            const n = request_parse.wholeNumber(v) orelse
                return try std.fmt.allocPrint(allocator, "'generationConfig.candidateCount' must be the integer 1", .{});
            if (n != 1) {
                return try std.fmt.allocPrint(allocator, "'generationConfig.candidateCount' > 1 is not supported: this server returns a single candidate per request", .{});
            }
        },
    };

    if (gc.get("stopSequences") orelse gc.get("stop_sequences")) |v| switch (v) {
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
    if (gc.get("responseMimeType") orelse gc.get("response_mime_type")) |v| switch (v) {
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

    if (gc.get("responseJsonSchema") orelse gc.get("response_json_schema")) |rjs| {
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
                errdefer buf.deinit(allocator);
                try json_text.appendValue(allocator, &buf, rjs);
                req.gen.response_schema_json = try buf.toOwnedSlice(allocator);
                req.gen.response_json = true;
            },
            else => return try std.fmt.allocPrint(allocator, "'generationConfig.responseJsonSchema' must be a JSON schema object", .{}),
        }
    } else if (gc.get("responseSchema") orelse gc.get("response_schema")) |rs| {
        switch (rs) {
            .null => {},
            .object => {
                if (explicit_mime) |m| if (m.len > 0 and !std.mem.eql(u8, m, "application/json")) {
                    return try std.fmt.allocPrint(allocator, "'generationConfig.responseSchema' requires responseMimeType \"application/json\"", .{});
                };
                var budget: json_schema.SchemaVisitBudget = .{};
                var buf: std.ArrayList(u8) = .empty;
                errdefer buf.deinit(allocator);
                if (!try appendNormalizedGeminiSchema(allocator, &buf, rs, 0, &budget)) {
                    return try std.fmt.allocPrint(allocator, "'generationConfig.responseSchema' exceeds schema depth or size budget", .{});
                }
                req.gen.response_schema_json = try buf.toOwnedSlice(allocator);
                req.gen.response_json = true;
            },
            else => return try std.fmt.allocPrint(allocator, "'generationConfig.responseSchema' must be a JSON schema object", .{}),
        }
    }

    if (gc.get("thinkingConfig") orelse gc.get("thinking_config")) |tc_val| {
        switch (tc_val) {
            .null => {},
            .object => |tc| {
                req.gen.thinking.present = true;
                if (tc.get("includeThoughts") orelse tc.get("include_thoughts")) |iv| switch (iv) {
                    .null => {},
                    .bool => |b| req.gen.thinking.include_thoughts = b,
                    else => return try std.fmt.allocPrint(allocator, "'generationConfig.thinkingConfig.includeThoughts' must be a boolean", .{}),
                };
                if (tc.get("thinkingBudget") orelse tc.get("thinking_budget")) |bv| switch (bv) {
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
                if (tc.get("thinkingLevel") orelse tc.get("thinking_level")) |lv| switch (lv) {
                    .null => {},
                    .string => |s| {
                        if (s.len == 0) {
                            return try std.fmt.allocPrint(allocator, "'generationConfig.thinkingConfig.thinkingLevel' must be a non-empty string", .{});
                        }
                        const lower = try std.ascii.allocLowerString(allocator, s);
                        try req.owned_strings.append(allocator, lower);
                        req.gen.thinking.level = lower;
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
/// etc.) into standard JSON Schema, enforcing `json_schema.max_schema_depth` and `SchemaVisitBudget`.
pub fn appendNormalizedGeminiSchema(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    val: std.json.Value,
    depth: usize,
    budget: *json_schema.SchemaVisitBudget,
) std.mem.Allocator.Error!bool {
    if (depth > json_schema.max_schema_depth or !budget.consume()) return false;
    const obj = switch (val) {
        .object => |o| o,
        else => {
            try json_text.appendValue(allocator, out, val);
            return true;
        },
    };

    const nullable_true: bool = if (obj.get("nullable")) |nv| switch (nv) {
        .bool => |b| b,
        else => false,
    } else false;
    const has_string_type: bool = if (obj.get("type")) |tv| switch (tv) {
        .string => true,
        else => false,
    } else false;

    try out.append(allocator, '{');
    var first = true;
    var it = obj.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        const child = entry.value_ptr.*;
        if (nullable_true and has_string_type and std.mem.eql(u8, key, "nullable")) continue;

        if (!first) try out.append(allocator, ',');
        first = false;
        try json_text.appendJsonString(allocator, out, key);
        try out.append(allocator, ':');

        if (std.mem.eql(u8, key, "type")) {
            switch (child) {
                .string => |s| {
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
                    try out.append(allocator, '[');
                    for (arr.items, 0..) |item, i| {
                        if (i > 0) try out.append(allocator, ',');
                        switch (item) {
                            .string => |s| try json_text.appendJsonString(allocator, out, normalizeGeminiTypeName(s)),
                            else => try json_text.appendValue(allocator, out, item),
                        }
                    }
                    try out.append(allocator, ']');
                },
                else => try json_text.appendValue(allocator, out, child),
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
                else => try json_text.appendValue(allocator, out, child),
            }
        } else if (isSchemaSingleKey(key)) {
            if (!try appendNormalizedGeminiSchema(allocator, out, child, depth + 1, budget)) return false;
        } else if (isSchemaListKey(key)) {
            switch (child) {
                .array => |arr| {
                    try out.append(allocator, '[');
                    for (arr.items, 0..) |item, i| {
                        if (i > 0) try out.append(allocator, ',');
                        if (!try appendNormalizedGeminiSchema(allocator, out, item, depth + 1, budget)) return false;
                    }
                    try out.append(allocator, ']');
                },
                else => try json_text.appendValue(allocator, out, child),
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

    pub fn candidatesTokens(self: UsageMetadata) u32 {
        return self.completion_tokens -| self.thoughts_tokens;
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

fn appendUsageMetadata(allocator: std.mem.Allocator, out: *std.ArrayList(u8), u: UsageMetadata) !void {
    const cached = @min(u.cached_tokens, u.prompt_tokens);
    const candidates = u.candidatesTokens();
    const total = u.totalTokens();
    var num_buf: [32]u8 = undefined;

    try out.appendSlice(allocator, "\"usageMetadata\":{\"promptTokenCount\":");
    try out.appendSlice(allocator, std.fmt.bufPrint(&num_buf, "{d}", .{u.prompt_tokens}) catch unreachable);
    if (cached > 0) {
        try out.appendSlice(allocator, ",\"cachedContentTokenCount\":");
        try out.appendSlice(allocator, std.fmt.bufPrint(&num_buf, "{d}", .{cached}) catch unreachable);
    }
    try out.appendSlice(allocator, ",\"candidatesTokenCount\":");
    try out.appendSlice(allocator, std.fmt.bufPrint(&num_buf, "{d}", .{candidates}) catch unreachable);
    if (u.thoughts_tokens > 0) {
        try out.appendSlice(allocator, ",\"thoughtsTokenCount\":");
        try out.appendSlice(allocator, std.fmt.bufPrint(&num_buf, "{d}", .{u.thoughts_tokens}) catch unreachable);
    }
    try out.appendSlice(allocator, ",\"totalTokenCount\":");
    try out.appendSlice(allocator, std.fmt.bufPrint(&num_buf, "{d}", .{total}) catch unreachable);
    try out.append(allocator, '}');
}

fn appendFunctionCallArgs(allocator: std.mem.Allocator, out: *std.ArrayList(u8), raw_args: []const u8) !void {
    const trimmed = std.mem.trim(u8, raw_args, " \t\r\n");
    if (trimmed.len >= 2 and trimmed[0] == '{') {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{ .parse_numbers = false }) catch {
            try out.appendSlice(allocator, "{}");
            return;
        };
        defer parsed.deinit();
        switch (parsed.value) {
            .object => {
                try json_text.appendValue(allocator, out, parsed.value);
                return;
            },
            else => {},
        }
    }
    try out.appendSlice(allocator, "{}");
}

/// Format a Gemini streaming chunk (or non-streaming response when `always_include_content` is set).
pub fn formatChunk(allocator: std.mem.Allocator, spec: ChunkSpec) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    const has_thought = if (spec.thought_text) |t| t.len > 0 else false;
    const has_text = if (spec.text) |t| t.len > 0 else false;
    const has_calls = spec.tool_calls.len > 0;
    const emit_content = spec.always_include_content or has_thought or has_text or has_calls;

    try out.appendSlice(allocator, "{\"candidates\":[{\"index\":0");
    if (emit_content) {
        try out.appendSlice(allocator, ",\"content\":{\"role\":\"model\",\"parts\":[");
        var part_count: usize = 0;
        if (has_thought) {
            const esc = try json_text.jsonEscape(allocator, spec.thought_text.?);
            defer allocator.free(esc);
            try out.appendSlice(allocator, "{\"thought\":true,\"text\":");
            try out.appendSlice(allocator, esc);
            try out.append(allocator, '}');
            part_count += 1;
        }
        if (has_text) {
            if (part_count > 0) try out.append(allocator, ',');
            const esc = try json_text.jsonEscape(allocator, spec.text.?);
            defer allocator.free(esc);
            try out.appendSlice(allocator, "{\"text\":");
            try out.appendSlice(allocator, esc);
            try out.append(allocator, '}');
            part_count += 1;
        }
        for (spec.tool_calls) |tc| {
            if (part_count > 0) try out.append(allocator, ',');
            try out.appendSlice(allocator, "{\"functionCall\":{");
            if (tc.id.len > 0) {
                try out.appendSlice(allocator, "\"id\":");
                try json_text.appendJsonString(allocator, &out, tc.id);
                try out.append(allocator, ',');
            }
            try out.appendSlice(allocator, "\"name\":");
            try json_text.appendJsonString(allocator, &out, tc.name);
            try out.appendSlice(allocator, ",\"args\":");
            try appendFunctionCallArgs(allocator, &out, tc.arguments);
            try out.appendSlice(allocator, "}}");
            part_count += 1;
        }
        try out.appendSlice(allocator, "]}");
    }
    if (spec.finish_reason) |fr| {
        try out.appendSlice(allocator, ",\"finishReason\":");
        try json_text.appendJsonString(allocator, &out, fr);
    }
    try out.appendSlice(allocator, "}]");

    if (spec.usage) |u| {
        try out.append(allocator, ',');
        try appendUsageMetadata(allocator, &out, u);
    }
    if (spec.model_version) |mv| {
        try out.appendSlice(allocator, ",\"modelVersion\":");
        try json_text.appendJsonString(allocator, &out, mv);
    }
    try out.append(allocator, '}');
    return out.toOwnedSlice(allocator);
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
    // Synthesized call id when omitted.
    try testing.expectEqualStrings("call_1", req.messages.items[1].tool_calls.?[0].id);
    // Multi-key response object serialized as JSON.
    try testing.expectEqualStrings("tool", req.messages.items[2].role);
    try testing.expectEqualStrings("get_weather", req.messages.items[2].tool_call_id.?);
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
