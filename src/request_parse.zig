//! Reading a request: query parameters, sampling and budget fields, cache key,
//! content parts and tool definitions. Pure functions of the bytes, so the host tier tests them.
const chat_mod = @import("text_chat.zig").chat;
const http_head = @import("http_head.zig");
const log = @import("log.zig");
const std = @import("std");
const json_text = @import("text/json_text.zig");
const trunk = @import("trunk.zig");
const json_schema = @import("text_chat.zig").json_schema;
const testing = std.testing;

/// Hard cap on the number of items in a Responses `input` array (and expanded compaction items).
pub const MAX_INPUT_ITEMS: usize = 8192;
/// Hard cap on the number of declared function tools in a single request (including namespace members).
pub const MAX_TOOLS: usize = 512;

/// Per-request prefix-cache policy for inference routes.
/// - `read_write`: default — restore from and commit to RAM/SSD prefix cache.
/// - `read_only`: restore shared prefixes from cache, but skip write-through and end-of-request commit.
/// - `bypass`: skip both prefix-cache lookup and commit (llama.cpp `"cache_prompt": false` semantics).
pub const PrefixCacheMode = enum {
    read_write,
    read_only,
    bypass,
};

/// Connection-thread default populated by `server.handleConnection` from HTTP headers + body;
/// `SubmitParams.prefix_cache_mode` overrides it when explicitly set.
pub threadlocal var current_prefix_cache_mode: PrefixCacheMode = .read_write;

/// Parses `X-Sushi-Prefix-Cache: read-write | read-only | no-store | bypass | off`.
pub fn parsePrefixCacheHeader(raw_headers: []const u8) ?PrefixCacheMode {
    const raw = http_head.value(raw_headers, "x-sushi-prefix-cache") orelse return null;
    const v = std.mem.trim(u8, raw, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(v, "read-only") or std.ascii.eqlIgnoreCase(v, "no-store")) return .read_only;
    if (std.ascii.eqlIgnoreCase(v, "bypass") or std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false")) return .bypass;
    if (std.ascii.eqlIgnoreCase(v, "read-write") or std.ascii.eqlIgnoreCase(v, "default") or std.ascii.eqlIgnoreCase(v, "on") or std.ascii.eqlIgnoreCase(v, "true")) return .read_write;
    return null;
}

fn skipJsonSpace(body: []const u8, from: usize) usize {
    var pos = from;
    while (pos < body.len and std.ascii.isWhitespace(body[pos])) pos += 1;
    return pos;
}

fn skipJsonString(body: []const u8, from: usize) ?usize {
    if (from >= body.len or body[from] != '"') return null;
    var pos = from + 1;
    while (pos < body.len) : (pos += 1) {
        switch (body[pos]) {
            '\\' => pos += 1,
            '"' => return pos + 1,
            else => {},
        }
    }
    return null;
}

fn skipJsonValue(body: []const u8, from: usize) ?usize {
    if (from >= body.len) return null;
    var depth: usize = 0;
    var pos = from;
    while (pos < body.len) {
        switch (body[pos]) {
            '"' => pos = skipJsonString(body, pos) orelse return null,
            '{', '[' => {
                depth += 1;
                pos += 1;
            },
            '}', ']' => {
                if (depth == 0) return pos;
                depth -= 1;
                pos += 1;
            },
            ',' => {
                if (depth == 0) return pos;
                pos += 1;
            },
            else => pos += 1,
        }
        if (depth == 0 and pos > from and (body[from] == '{' or body[from] == '[' or body[from] == '"')) return pos;
    }
    return if (depth == 0) pos else null;
}

/// Top-level `"cache_prompt"` boolean of a JSON object body (llama.cpp convention); null when absent or non-boolean.
pub fn parseCachePromptFromBody(body: []const u8) ?bool {
    var pos = skipJsonSpace(body, 0);
    if (pos >= body.len or body[pos] != '{') return null;
    pos = skipJsonSpace(body, pos + 1);
    while (pos < body.len and body[pos] != '}') {
        const key_end = skipJsonString(body, pos) orelse return null;
        const key = body[pos + 1 .. key_end - 1];
        pos = skipJsonSpace(body, key_end);
        if (pos >= body.len or body[pos] != ':') return null;
        pos = skipJsonSpace(body, pos + 1);
        if (std.mem.eql(u8, key, "cache_prompt")) {
            const val_end = skipJsonValue(body, pos) orelse return null;
            const raw = std.mem.trim(u8, body[pos..val_end], " \t\r\n");
            if (std.mem.eql(u8, raw, "false")) return false;
            if (std.mem.eql(u8, raw, "true")) return true;
            return null;
        }
        pos = skipJsonSpace(body, skipJsonValue(body, pos) orelse return null);
        if (pos < body.len and body[pos] == ',') pos = skipJsonSpace(body, pos + 1) else break;
    }
    return null;
}

/// Resolves the effective per-request prefix-cache mode from headers and body.
/// Body `"cache_prompt": false` always forces `.bypass`; otherwise `X-Sushi-Prefix-Cache` applies.
pub fn resolvePrefixCacheMode(raw_headers: []const u8, body: []const u8) PrefixCacheMode {
    if (parseCachePromptFromBody(body)) |cp| {
        if (!cp) return .bypass;
    }
    return parsePrefixCacheHeader(raw_headers) orelse .read_write;
}

pub const QueryModel = union(enum) {
    absent,
    ok: []const u8,
    too_long,
};

pub const QUERY_MODEL_TOO_LONG = "Query parameter 'model' is too long (maximum 512 bytes)";

/// `?model=<id>` for bodiless GETs (`/props`, `/v1/models/load-preview`), percent-decoded into `buf`.
pub fn queryModel(buf: []u8, raw_path: []const u8) QueryModel {
    const q = raw_path[(std.mem.indexOfScalar(u8, raw_path, '?') orelse return .absent) + 1 ..];
    var it = std.mem.splitScalar(u8, q, '&');
    while (it.next()) |kv| {
        if (!std.mem.startsWith(u8, kv, "model=") or kv.len == "model=".len) continue;
        const v = kv["model=".len..];
        if (v.len > buf.len) return .too_long;
        @memcpy(buf[0..v.len], v);
        return .{ .ok = std.Uri.percentDecodeInPlace(buf[0..v.len]) };
    }
    return .absent;
}

/// Assistant-history reasoning field on an incoming chat message:
/// `reasoning_content` (our own SSE/vLLM field, what pi rounds-trips) with
/// `reasoning` (the vLLM request spelling some templates read first) as
/// the fallback. Non-empty strings only — an empty string would render an
/// empty <think></think> block, which is exactly the nothink signature this
/// field exists to avoid.
pub fn messageReasoningFromObj(obj: std.json.ObjectMap) ?[]const u8 {
    inline for (.{ "reasoning_content", "reasoning" }) |key| {
        if (obj.get(key)) |v| {
            if (v == .string and v.string.len > 0) return v.string;
        }
    }
    return null;
}

/// Widest string `describeMaxTokens` writes: a 10-digit budget plus
/// " (launch default)".
pub const MAX_TOKENS_DESC_LEN: usize = 27;

pub fn parseCancelRequestId(allocator: std.mem.Allocator, body: []const u8) ?u64 {
    if (body.len == 0) return null;
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const obj = parsed.value.object;
    const v = obj.get("id") orelse obj.get("request_id") orelse return null;
    return switch (v) {
        .integer => |i| std.math.cast(u64, i),
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch null,
        .string => |s| std.fmt.parseInt(u64, s, 10) catch null,
        else => null,
    };
}

/// A request body read with every number as the client spelled it (`number_string`). Retained
/// for standalone callers/tests; HTTP handlers parse once via `request_ingress.parseBodyObject`.
pub fn parseSpelled(allocator: std.mem.Allocator, body: []const u8) !std.json.Parsed(std.json.Value) {
    return std.json.parseFromSlice(std.json.Value, allocator, body, .{ .parse_numbers = false });
}

/// A finite number from either parse: an integer, a float, or a spelled number.
pub fn jsonNumber(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| if (std.math.isFinite(f)) f else null,
        .number_string => |n| blk: {
            const f = std.fmt.parseFloat(f64, n) catch break :blk null;
            break :blk if (std.math.isFinite(f)) f else null;
        },
        else => null,
    };
}

/// A chat body's `tools` (from `parseSpelled`), written by the one writer; null when it declares none. Caller frees.
pub fn chatToolsJson(allocator: std.mem.Allocator, spelled_root: std.json.ObjectMap) !?[]u8 {
    const tools = spelled_root.get("tools") orelse return null;
    if (tools != .array or tools.array.items.len == 0) return null;
    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(allocator);
    try json_text.appendValue(allocator, &buf, tools);
    return try buf.toOwnedSlice(allocator);
}

pub const JoinedText = chat_mod.JoinedText;
pub const TextJoin = chat_mod.TextJoin;

/// Every `{"type":"text"}` part of a content array, joined by `TextJoin`.
pub fn joinedTextParts(allocator: std.mem.Allocator, parts: []const std.json.Value) !JoinedText {
    var join: TextJoin = .{};
    errdefer join.deinit(allocator);
    for (parts) |part| {
        if (part != .object) continue;
        const ptype = part.object.get("type") orelse continue;
        if (ptype != .string or !std.mem.eql(u8, ptype.string, "text")) continue;
        const tv = part.object.get("text") orelse continue;
        if (tv == .string) try join.add(allocator, tv.string);
    }
    return join.finish(allocator);
}

/// Workload key for hot-cache eviction (#378): `prompt_cache_key` (OpenAI's own
/// routing field) > `metadata.user_id` (Anthropic; Claude Code sends its session
/// id) > the system prompt (OpenAI `messages[0]`, Anthropic `system`, Responses
/// `instructions`) > 0 = anonymous. Text parts hash in order like `joinedTextParts`.
pub fn requestCacheKey(root: std.json.ObjectMap) u64 {
    if (root.get("prompt_cache_key")) |v| if (v == .string and v.string.len > 0)
        return std.hash.Wyhash.hash(1, v.string);
    if (root.get("metadata")) |mv| if (mv == .object) {
        if (mv.object.get("user_id")) |v| if (v == .string and v.string.len > 0)
            return std.hash.Wyhash.hash(2, v.string);
    };
    if (root.get("messages")) |mv| if (mv == .array and mv.array.items.len > 0) {
        const first = mv.array.items[0];
        if (first == .object) if (first.object.get("role")) |r| if (r == .string and std.mem.eql(u8, chat_mod.canonicalRole(r.string), "system")) {
            if (first.object.get("content")) |c| return hashTextValue(c) orelse 0;
        };
    };
    if (root.get("system")) |v| return hashTextValue(v) orelse 0;
    if (root.get("instructions")) |v| return hashTextValue(v) orelse 0;
    if (root.get("systemInstruction") orelse root.get("system_instruction")) |v| return hashGeminiSystemValue(v) orelse 0;
    return 0;
}

fn hashGeminiSystemValue(v: std.json.Value) ?u64 {
    return switch (v) {
        .string => |t| if (t.len == 0) null else std.hash.Wyhash.hash(3, t),
        .object => |obj| blk: {
            const parts = obj.get("parts") orelse break :blk null;
            if (parts != .array) break :blk null;
            var h = std.hash.Wyhash.init(3);
            var n: usize = 0;
            for (parts.array.items) |part| {
                if (part != .object) continue;
                const tv = part.object.get("text") orelse continue;
                if (tv != .string or tv.string.len == 0) continue;
                if (n > 0) h.update("\n");
                h.update(tv.string);
                n += 1;
            }
            break :blk if (n == 0) null else h.final();
        },
        else => null,
    };
}

fn hashTextValue(v: std.json.Value) ?u64 {
    var h = std.hash.Wyhash.init(3);
    var n: usize = 0;
    switch (v) {
        .string => |t| {
            if (t.len == 0) return null;
            h.update(t);
            n = 1;
        },
        .array => |parts| for (parts.items) |part| {
            if (part != .object) continue;
            const ptype = part.object.get("type") orelse continue;
            if (ptype != .string or !std.mem.eql(u8, ptype.string, "text")) continue;
            const tv = part.object.get("text") orelse continue;
            if (tv != .string or tv.string.len == 0) continue;
            if (n > 0) h.update("\n");
            h.update(tv.string);
            n += 1;
        },
        else => {},
    }
    return if (n == 0) null else h.final();
}

/// A request's `n`: absent, null and 1 are served; this server returns a single choice per request.
pub fn nChoicesFault(v: std.json.Value) ?[]const u8 {
    const n = wholeNumber(v) orelse switch (v) {
        .null => return null,
        else => return "'n' must be the integer 1: this server returns a single choice per request",
    };
    if (n == 1) return null;
    if (n < 1) return "'n' must be a positive integer, and this server returns a single choice per request: omit 'n' or set it to 1";
    return "'n' > 1 is not supported: this server returns a single choice per request; omit 'n' or set it to 1";
}

/// A JSON integer, or a float with no fractional part (Python's `json.dumps(7.0)`), as an i64.
/// Accepts both default-parsed values (`.integer`/`.float`) and `.number_string` from `.parse_numbers = false`.
pub fn wholeNumber(v: std.json.Value) ?i64 {
    return switch (v) {
        .integer => |i| i,
        .float => |f| if (std.math.isFinite(f) and f == @floor(f) and @abs(f) < 9.0e15) @intFromFloat(f) else null,
        .number_string => |s| parseWholeNumberString(s),
        else => null,
    };
}

/// An exact JSON integer (no decimal point or exponent), accepting both `.integer` and `.number_string`.
pub fn exactInt(v: std.json.Value) ?i64 {
    return switch (v) {
        .integer => |i| i,
        .number_string => |s| std.fmt.parseInt(i64, s, 10) catch null,
        else => null,
    };
}

fn parseWholeNumberString(s: []const u8) ?i64 {
    if (s.len == 0) return null;
    const negative = s[0] == '-';
    const start: usize = @intFromBool(negative);
    var pos = start;
    while (pos < s.len and std.ascii.isDigit(s[pos])) pos += 1;
    if (pos == start or (pos - start > 1 and s[start] == '0')) return null;
    if (pos == s.len) return std.fmt.parseInt(i64, s, 10) catch null;
    const int_digits = s[start..pos];
    var frac_digits: []const u8 = "";
    if (pos < s.len and s[pos] == '.') {
        pos += 1;
        const frac_start = pos;
        while (pos < s.len and std.ascii.isDigit(s[pos])) pos += 1;
        if (pos == frac_start) return null;
        frac_digits = s[frac_start..pos];
    }

    var exponent: ?[]const u8 = null;
    if (pos < s.len) {
        if (s[pos] != 'e' and s[pos] != 'E') return null;
        pos += 1;
        const exp_start = pos;
        if (pos < s.len and (s[pos] == '+' or s[pos] == '-')) pos += 1;
        if (pos == s.len) return null;
        for (s[pos..]) |c| if (!std.ascii.isDigit(c)) return null;
        exponent = s[exp_start..];
    }

    // Zeros can cross the decimal point in either direction (100.00 or 0.001).
    var frac = std.mem.trimEnd(u8, frac_digits, "0");
    var whole = if (frac.len == 0) std.mem.trimEnd(u8, int_digits, "0") else int_digits;
    const trailing = (int_digits.len - whole.len) + (frac_digits.len - frac.len);
    whole = std.mem.trimStart(u8, whole, "0");
    if (whole.len == 0) frac = std.mem.trimStart(u8, frac, "0");
    if (whole.len + frac.len == 0) return 0;

    const exp: i32 = if (exponent) |digits| std.fmt.parseInt(i32, digits, 10) catch return null else 0;
    const scale = @as(i64, exp) - @as(i64, @intCast(frac_digits.len)) + @as(i64, @intCast(trailing));
    if (scale < 0 or scale > 20) return null;
    const zeros: usize = @intCast(scale);
    // Even the magnitude of minInt(i64) has only 19 digits.
    if (whole.len + frac.len + zeros > 19) return null;
    var magnitude: i128 = 0;
    for ([_][]const u8{ whole, frac }) |digits| {
        for (digits) |digit| magnitude = magnitude * 10 + (digit - '0');
    }
    for (0..zeros) |_| magnitude *= 10;
    const value = if (negative) -magnitude else magnitude;
    if (value < std.math.minInt(i64) or value > std.math.maxInt(i64)) return null;
    return @intCast(value);
}

pub const utf8Prefix = log.utf8Prefix;

pub fn fieldFault(buf: []u8, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch "a request field has an invalid value";
}

pub fn responsesToolChoiceShape(buf: []u8, tc: std.json.Value) ?[]const u8 {
    switch (tc) {
        .null => return null,
        .string => |s| {
            const ok = std.mem.eql(u8, s, "auto") or std.mem.eql(u8, s, "none") or std.mem.eql(u8, s, "required");
            if (ok) return null;
            return fieldFault(buf, "'tool_choice' must be auto, none, required or a function object; got \"{s}\"", .{log.utf8Prefix(s, 32)});
        },
        .object => |o| return functionChoiceFault(o),
        else => return "'tool_choice' must be auto, none, required or a function object",
    }
}

/// Chat's `tool_choice`: a mode word or an object `functionChoiceFault` accepts.
pub fn chatToolChoiceFault(tc: std.json.Value) ?[]const u8 {
    switch (tc) {
        .null => {},
        .object => |o| return functionChoiceFault(o),
        .string => |s| {
            const ok = std.mem.eql(u8, s, "auto") or std.mem.eql(u8, s, "none") or std.mem.eql(u8, s, "required") or std.mem.eql(u8, s, "any");
            if (!ok) return "'tool_choice' must be auto, none, required or a function object";
        },
        else => return "'tool_choice' must be auto, none, required or a function object",
    }
    return null;
}

/// An object `tool_choice` on chat and Responses: a form `parseToolChoice` honours, a mode (none, auto, any, required)
/// or a function to call (type function or tool, named flat or under `function`).
fn functionChoiceFault(o: std.json.ObjectMap) ?[]const u8 {
    const t = o.get("type") orelse return "'tool_choice.type' is required: none, auto, required or function";
    if (t != .string) return "'tool_choice.type' must be none, auto, required or function";
    for ([_][]const u8{ "none", "auto", "any", "required" }) |mode| if (std.mem.eql(u8, t.string, mode)) return null;
    if (std.mem.eql(u8, t.string, "allowed_tools")) return "'tool_choice.type' allowed_tools is not supported: send only the allowed tools in 'tools' and set 'tool_choice' to their mode";
    if (!std.mem.eql(u8, t.string, "function") and !std.mem.eql(u8, t.string, "tool")) return "'tool_choice.type' must be none, auto, required or function: this server calls function tools only";
    const holder = if (o.get("function")) |f| (if (f == .object) f.object else o) else o;
    const name = holder.get("name") orelse return "'tool_choice.name' is required: the function the model must call";
    if (name != .string or name.string.len == 0) return "'tool_choice.name' must be the name of a declared function";
    return null;
}

/// Anthropic's `tool_choice`: an object typed auto, any, tool or none, `tool` naming a function.
pub fn anthropicToolChoiceFault(tc: std.json.Value) ?[]const u8 {
    switch (tc) {
        .null => {},
        .object => |o| {
            const t = o.get("type") orelse return "'tool_choice.type' is required: auto, any, tool or none";
            if (t != .string) return "'tool_choice.type' must be auto, any, tool or none";
            if (std.mem.eql(u8, t.string, "tool")) {
                const name = o.get("name") orelse return "'tool_choice.name' is required when 'tool_choice.type' is tool";
                if (name != .string or name.string.len == 0) return "'tool_choice.name' must be the name of a declared tool";
            } else if (!std.mem.eql(u8, t.string, "auto") and !std.mem.eql(u8, t.string, "any") and !std.mem.eql(u8, t.string, "none")) {
                return "'tool_choice.type' must be auto, any, tool or none";
            }
            if (o.get("disable_parallel_tool_use")) |d| if (d != .null and d != .bool) {
                return "'tool_choice.disable_parallel_tool_use' must be true or false";
            };
        },
        else => return "'tool_choice' must be an object typed auto, any, tool or none",
    }
    return null;
}

/// Each `tool_result` and `tool_use` block of a /v1/messages conversation must carry its required IDs/name
/// and valid `content` / `is_error` types.
pub fn toolResultFault(buf: []u8, items: []const std.json.Value) ?[]const u8 {
    for (items, 0..) |m, mi| {
        if (m != .object) continue;
        const content = m.object.get("content") orelse continue;
        if (content != .array) continue;
        for (content.array.items, 0..) |block, bi| {
            if (block != .object) continue;
            const kind = block.object.get("type") orelse continue;
            if (kind != .string) continue;
            if (std.mem.eql(u8, kind.string, "tool_result")) {
                const tid = block.object.get("tool_use_id") orelse return fieldFault(buf, "'messages[{d}].content[{d}].tool_use_id' is required", .{ mi, bi });
                if (tid != .string or tid.string.len == 0) {
                    return fieldFault(buf, "'messages[{d}].content[{d}].tool_use_id' must be a non-empty string", .{ mi, bi });
                }
                if (block.object.get("content")) |c| switch (c) {
                    .null, .string, .array => {},
                    else => return fieldFault(buf, "'messages[{d}].content[{d}].content' must be a string or an array of content parts", .{ mi, bi }),
                };
                const flag = block.object.get("is_error") orelse continue;
                if (flag != .null and flag != .bool) {
                    return fieldFault(buf, "'messages[{d}].content[{d}].is_error' must be true or false", .{ mi, bi });
                }
            } else if (std.mem.eql(u8, kind.string, "tool_use")) {
                const id = block.object.get("id") orelse return fieldFault(buf, "'messages[{d}].content[{d}].id' is required", .{ mi, bi });
                if (id != .string or id.string.len == 0) {
                    return fieldFault(buf, "'messages[{d}].content[{d}].id' must be a non-empty string", .{ mi, bi });
                }
                const name = block.object.get("name") orelse return fieldFault(buf, "'messages[{d}].content[{d}].name' is required", .{ mi, bi });
                if (name != .string or name.string.len == 0) {
                    return fieldFault(buf, "'messages[{d}].content[{d}].name' must be a non-empty string", .{ mi, bi });
                }
            }
        }
    }
    return null;
}

/// Whether a `tool_result` block says its tool failed.
pub fn toolResultIsError(block: std.json.ObjectMap) bool {
    const v = block.get("is_error") orelse return false;
    return v == .bool and v.bool;
}

/// `tool_choice.disable_parallel_tool_use`: at most one call per reply.
pub fn disableParallelToolUse(root: std.json.ObjectMap) bool {
    const tc = root.get("tool_choice") orelse return false;
    if (tc != .object) return false;
    const v = tc.object.get("disable_parallel_tool_use") orelse return false;
    return v == .bool and v.bool;
}

/// Whether the request declares at least one tool: `tools` null or `[]` is no tools.
pub fn toolsDeclared(root: std.json.ObjectMap) bool {
    const t = root.get("tools") orelse return false;
    return t == .array and t.array.items.len > 0;
}

/// Where a surface carries a structured-output schema: the object holding `schema` and `strict`, named for messages.
pub const SchemaHolder = struct {
    obj: std.json.ObjectMap,
    path: []const u8,
    /// Anthropic's `output_config.format` has no `strict`: its schema is always meant to be enforced.
    implied_strict: bool = false,
};

/// `strict: true` promises the output conforms. A strict schema the grammar cannot enforce, or one that cannot be
/// enforced because `has_tools` keeps the grammar off, is a message naming why (caller frees). A non-strict one falls
/// back to prompt-only guidance.
pub fn strictSchemaFault(allocator: std.mem.Allocator, holder: SchemaHolder, has_tools: bool) ?[]u8 {
    const flag = holder.obj.get("strict");
    const explicit = flag != null and flag.? == .bool;
    const strict = if (explicit) flag.?.bool else holder.implied_strict;
    if (!strict) return null;
    if (has_tools) {
        if (!explicit) return null;
        return std.fmt.allocPrint(allocator, "{s}.strict is true, but the schema is not enforced while tools are present: remove strict or the tools", .{holder.path}) catch null;
    }
    const schema = holder.obj.get("schema") orelse return null;
    var detail: json_schema.Detail = .{};
    const relaxed_opt = json_schema.validateExplained(allocator, schema, &detail) catch |err| {
        const what = if (detail.len > 0) detail.text() else @errorName(err);
        return std.fmt.allocPrint(allocator, "{s}.schema cannot be enforced as a strict schema: {s}", .{ holder.path, what }) catch null;
    };
    const relaxed = relaxed_opt orelse return null;
    defer allocator.free(relaxed);
    return std.fmt.allocPrint(allocator, "{s}.schema cannot be enforced as a strict schema: {s}", .{ holder.path, relaxed }) catch null;
}

/// The first entry of a `/detokenize` list that is no id of a `vocab`-sized vocabulary, as a message naming it.
pub fn tokenIdFault(buf: []u8, items: []const std.json.Value, vocab: usize) ?[]const u8 {
    for (items, 0..) |item, i| {
        const id = wholeNumber(item) orelse -1;
        if (id < 0 or id >= vocab) return fieldFault(buf, "'tokens[{d}]' must be a token id between 0 and {d}", .{ i, vocab -| 1 });
    }
    return null;
}

test "tokenIdFault names the first entry that is no token id" {
    var buf: [128]u8 = undefined;
    var ok = try std.json.parseFromSlice(std.json.Value, testing.allocator, "[0, 5.0, 99]", .{});
    defer ok.deinit();
    try testing.expectEqual(@as(?[]const u8, null), tokenIdFault(&buf, ok.value.array.items, 100));
    for ([_][]const u8{ "[1, -1]", "[1, 100]", "[1, \"2\"]", "[2.5]", "[9999999999]" }) |body| {
        var bad = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
        defer bad.deinit();
        try testing.expect(std.mem.indexOf(u8, tokenIdFault(&buf, bad.value.array.items, 100).?, "'tokens[") != null);
    }
}

/// A tool name the call markup can carry: no whitespace, quote, angle bracket or control byte, at most 128 long.
pub fn toolNameCarriable(name: []const u8) bool {
    if (name.len == 0 or name.len > 128) return false;
    for (name) |c| switch (c) {
        0...0x20, 0x7f, '<', '>', '"' => return false,
        else => {},
    };
    return true;
}

/// The surfaces that carry a `tools` array, which differ in the tool types they serve.
pub const ToolsShape = enum {
    /// OpenAI chat and completions: function tools.
    chat,
    /// OpenAI Responses: function tools and `namespace` tools of function tools.
    responses,
    /// Anthropic Messages: custom tools.
    messages,
};

fn toolType(tool: std.json.ObjectMap) ?[]const u8 {
    const t = tool.get("type") orelse return null;
    return if (t == .string) t.string else null;
}

/// Unwrap a nested `{"type":"function","function":{...}}` tool object to its inner `"function"` map,
/// or return `tool` directly when fields live flat on the top-level object.
pub fn functionHolder(tool: std.json.ObjectMap) std.json.ObjectMap {
    if (tool.get("function")) |f| if (f == .object) return f.object;
    return tool;
}

/// A function tool's own faults: a name the model can call, once, and a schema that is an object. `path` names the
/// entry (`tools[2]` or `tools[2].tools[0]`); a member holds its name flat, a top-level tool may nest it in `function`.
fn functionFault(buf: []u8, path: []const u8, tool: std.json.ObjectMap, nested_ok: bool, seen: *std.StringHashMap(void)) ?[]const u8 {
    const holder = if (nested_ok) functionHolder(tool) else tool;
    const name = holder.get("name") orelse return fieldFault(buf, "'{s}' has no function name", .{path});
    if (name != .string or name.string.len == 0) return fieldFault(buf, "'{s}' needs a function name that is a non-empty string", .{path});
    if (!toolNameCarriable(name.string)) return fieldFault(buf, "'{s}' names the function \"{s}\", which the model cannot call: a name holds no whitespace, quote or angle bracket and is at most 128 bytes", .{ path, log.utf8Prefix(name.string, 64) });
    const gop = seen.getOrPutAssumeCapacity(name.string);
    if (gop.found_existing) return fieldFault(buf, "'{s}' repeats the function name \"{s}\"", .{ path, log.utf8Prefix(name.string, 64) });
    for ([_][]const u8{ "parameters", "input_schema" }) |pk| {
        const p = holder.get(pk) orelse continue;
        if (p != .object and p != .null) return fieldFault(buf, "'{s}.{s}' must be a JSON schema object", .{ path, pk });
    }
    return null;
}

/// A `namespace` tool's faults: a name, and a non-empty `tools` array of function tools, each served under its own
/// name. A member of another type is refused, as a top-level tool of that type is.
fn namespaceFault(buf: []u8, i: usize, ns: std.json.ObjectMap, seen: *std.StringHashMap(void)) ?[]const u8 {
    const name = ns.get("name") orelse return fieldFault(buf, "'tools[{d}].name' is required: a namespace tool is named", .{i});
    if (name != .string or name.string.len == 0) return fieldFault(buf, "'tools[{d}].name' must be a non-empty string", .{i});
    const members = ns.get("tools") orelse return fieldFault(buf, "'tools[{d}].tools' is required: the namespace \"{s}\" holds an array of function tools", .{ i, log.utf8Prefix(name.string, 64) });
    if (members != .array or members.array.items.len == 0) return fieldFault(buf, "'tools[{d}].tools' must be a non-empty array of function tools (the namespace \"{s}\")", .{ i, log.utf8Prefix(name.string, 64) });
    for (members.array.items, 0..) |m, j| {
        var path_buf: [48]u8 = undefined;
        const path = std.fmt.bufPrint(&path_buf, "tools[{d}].tools[{d}]", .{ i, j }) catch "tools";
        if (m != .object) return fieldFault(buf, "'{s}' must be an object", .{path});
        const t = toolType(m.object) orelse return fieldFault(buf, "'{s}.type' must be \"function\": a namespace serves function tools only", .{path});
        if (!std.mem.eql(u8, t, "function")) return fieldFault(buf, "'{s}' is a \"{s}\" tool: a namespace serves function tools only", .{ path, log.utf8Prefix(t, 64) });
        if (functionFault(buf, path, m.object, false, seen)) |why| return why;
    }
    return null;
}

/// A Responses tool this server does not run, as a message naming it. A hosted web search is the one a client can
/// switch off, so its message says how for Codex.
fn hostedToolFault(buf: []u8, i: usize, t: []const u8) []const u8 {
    const shown = log.utf8Prefix(t, 64);
    if (std.mem.startsWith(u8, t, "web_search")) return fieldFault(buf, "'tools[{d}]' is a \"{s}\" tool: this server runs no hosted web search; turn it off in the client (Codex: web_search = \"disabled\" in config.toml)", .{ i, shown });
    return fieldFault(buf, "'tools[{d}]' is a \"{s}\" tool: this server serves function tools, and namespaces of function tools, only", .{ i, shown });
}

/// The first malformed entry of a `tools` array, as a message naming it.
/// Enforces `MAX_TOOLS` across top-level tools and flattened namespace members, and checks duplicate
/// function names in O(N) via `std.StringHashMap`.
pub fn toolsFault(buf: []u8, tools: std.json.Value, shape: ToolsShape) ?[]const u8 {
    if (tools == .null) return null;
    if (tools != .array) return "'tools' must be an array";
    if (tools.array.items.len > MAX_TOOLS) {
        return fieldFault(buf, "'tools' may have at most {d} tools", .{MAX_TOOLS});
    }
    var total_fns: usize = 0;
    for (tools.array.items) |tool| {
        if (shape == .responses and tool == .object) {
            if (toolType(tool.object)) |t| if (std.mem.eql(u8, t, "namespace")) {
                if (tool.object.get("tools")) |members| if (members == .array) {
                    total_fns +|= members.array.items.len;
                    if (total_fns > MAX_TOOLS) {
                        return fieldFault(buf, "'tools' may have at most {d} tools", .{MAX_TOOLS});
                    }
                    continue;
                };
            };
        }
        total_fns += 1;
        if (total_fns > MAX_TOOLS) {
            return fieldFault(buf, "'tools' may have at most {d} tools", .{MAX_TOOLS});
        }
    }

    // `total_fns <= MAX_TOOLS` (512): a single StringHashMap(void) table of capacity <= 1024 needs < 18 KiB.
    var seen_buf: [32 * 1024]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&seen_buf);
    var seen = std.StringHashMap(void).init(fba.allocator());
    if (total_fns > 0) seen.ensureTotalCapacity(@intCast(total_fns)) catch unreachable;

    for (tools.array.items, 0..) |tool, i| {
        if (tool != .object) return fieldFault(buf, "'tools[{d}]' must be an object", .{i});
        var path_buf: [24]u8 = undefined;
        const path = std.fmt.bufPrint(&path_buf, "tools[{d}]", .{i}) catch "tools";
        if (tool.object.get("type")) |t| switch (shape) {
            .chat => if (t != .string or !std.mem.eql(u8, t.string, "function")) return fieldFault(buf, "'tools[{d}].type' must be \"function\"", .{i}),
            .responses => {
                if (t != .string) return fieldFault(buf, "'tools[{d}].type' must be a string", .{i});
                if (std.mem.eql(u8, t.string, "namespace")) {
                    if (namespaceFault(buf, i, tool.object, &seen)) |why| return why;
                    continue;
                }
                if (!std.mem.eql(u8, t.string, "function")) return hostedToolFault(buf, i, t.string);
            },
            // Anthropic's server tools and its own client tools (bash, text editor, computer) carry no schema this
            // server can hand a model, and it runs none of them: only a custom tool is served.
            .messages => {
                if (t != .string) return fieldFault(buf, "'tools[{d}].type' must be a string", .{i});
                if (!std.mem.eql(u8, t.string, "custom")) return fieldFault(buf, "'tools[{d}]' is a \"{s}\" tool: this server serves custom tools only (a name, a description and an input_schema)", .{ i, log.utf8Prefix(t.string, 64) });
            },
        };
        if (functionFault(buf, path, tool.object, true, &seen)) |why| return why;
    }
    return null;
}

/// One function a Responses `tools` array offers the model: a top-level function tool, or a member of a `namespace`
/// tool, which a call to it names back as `namespace`.
pub const ResponsesFunction = struct { tool: std.json.ObjectMap, namespace: ?[]const u8 };

/// The functions of a Responses `tools` array in declaration order, namespace members flattened in place. A tool of
/// another type yields nothing: `toolsFault` refuses it before a request is served.
pub const ResponsesFunctions = struct {
    tools: []const std.json.Value,
    at: usize = 0,
    member: usize = 0,

    pub fn next(self: *ResponsesFunctions) ?ResponsesFunction {
        while (self.at < self.tools.len) {
            const tool = self.tools[self.at];
            const t = if (tool == .object) toolType(tool.object) orelse "" else "";
            if (std.mem.eql(u8, t, "function")) {
                self.at += 1;
                return .{ .tool = tool.object, .namespace = null };
            }
            if (std.mem.eql(u8, t, "namespace")) {
                const members = tool.object.get("tools") orelse .null;
                const ns_name = tool.object.get("name") orelse .null;
                if (members == .array and ns_name == .string) while (self.member < members.array.items.len) {
                    const m = members.array.items[self.member];
                    self.member += 1;
                    if (m == .object and std.mem.eql(u8, toolType(m.object) orelse "", "function")) return .{ .tool = m.object, .namespace = ns_name.string };
                };
            }
            self.at += 1;
            self.member = 0;
        }
        return null;
    }
};

pub fn responsesFunctions(tools: std.json.Value) ResponsesFunctions {
    return .{ .tools = if (tools == .array) tools.array.items else &.{} };
}

/// The function a Responses `tools` array declares under `name`, or null.
pub fn findResponsesFunction(tools: ?std.json.Value, name: []const u8) ?ResponsesFunction {
    var it = responsesFunctions(tools orelse return null);
    while (it.next()) |f| {
        const holder = if (f.namespace == null) functionHolder(f.tool) else f.tool;
        const n = holder.get("name") orelse continue;
        if (n == .string and std.mem.eql(u8, n.string, name)) return f;
    }
    return null;
}

test "strictSchemaFault refuses a strict schema the grammar cannot enforce or tools would leave unenforced" {
    const a = testing.allocator;
    const bad = "\"schema\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"nonsense\"}}}";
    const good = "\"schema\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\"}}}";
    const Case = struct { body: []const u8, tools: bool, implied: bool = false, names: ?[]const u8 };
    const cases = [_]Case{
        .{ .body = "{\"strict\":true," ++ bad ++ "}", .tools = false, .names = "type 'nonsense'" },
        .{ .body = "{\"strict\":false," ++ bad ++ "}", .tools = false, .names = null },
        .{ .body = "{" ++ bad ++ "}", .tools = false, .names = null },
        .{ .body = "{\"strict\":true," ++ good ++ "}", .tools = false, .names = null },
        .{ .body = "{\"strict\":true," ++ good ++ "}", .tools = true, .names = "not enforced while tools are present" },
        .{ .body = "{\"strict\":false," ++ good ++ "}", .tools = true, .names = null },
        .{ .body = "{" ++ good ++ "}", .tools = true, .names = null },
        .{ .body = "{" ++ bad ++ "}", .tools = false, .implied = true, .names = "type 'nonsense'" },
        .{ .body = "{" ++ good ++ "}", .tools = true, .implied = true, .names = null },
        .{ .body = "{\"strict\":false," ++ bad ++ "}", .tools = false, .implied = true, .names = null },
        // The parser owns what the grammar enforces: a construct it relaxes, or a schema it refuses, is the fault.
        .{ .body = "{\"strict\":true,\"schema\":{\"type\":\"object\",\"properties\":{\"r\":{\"$ref\":\"https://example.com/r.json\"}}}}", .tools = false, .names = "$ref" },
        .{ .body = "{\"strict\":false,\"schema\":{\"type\":\"object\",\"properties\":{\"r\":{\"$ref\":\"#/$defs/none\"}}}}", .tools = false, .names = null },
        .{ .body = "{\"strict\":true,\"schema\":{\"type\":\"object\",\"properties\":{},\"required\":[\"b\"]}}", .tools = false, .names = "'b'" },
        .{ .body = "{\"strict\":true,\"schema\":{\"type\":\"string\",\"maxLength\":4294967296}}", .tools = false, .names = "'maxLength'" },
        .{ .body = "{\"strict\":true,\"schema\":{\"type\":\"array\",\"items\":false}}", .tools = false, .names = null },
        .{ .body = "{\"strict\":true,\"schema\":{\"type\":\"object\",\"required\":[\"b\"],\"additionalProperties\":{\"type\":\"integer\"}}}", .tools = false, .names = null },
    };
    for (cases) |c| {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, c.body, .{});
        defer parsed.deinit();
        const got = strictSchemaFault(a, .{ .obj = parsed.value.object, .path = "text.format", .implied_strict = c.implied }, c.tools);
        defer if (got) |g| a.free(g);
        errdefer std.debug.print("\nbody: {s} tools: {}\ngot: {?s}\n", .{ c.body, c.tools, got });
        if (c.names) |n| {
            try testing.expect(std.mem.startsWith(u8, got.?, "text.format."));
            try testing.expect(std.mem.indexOf(u8, got.?, n) != null);
        } else try testing.expectEqual(@as(?[]u8, null), got);
    }
}

/// Wave 1.A — parse the optional per-request `kv_quant` body field. Accepts
/// the string forms `"off"`, `"0"`, `"4"`, `"6"`, `"8"` and the integer forms `0`,
/// `4`, `6`, `8`. Returns null when the field is absent or unrecognized (the
/// caller falls back to the process-level `--kv-quant` default carried on
/// the scheduler). Returns `KVQuantConfig.dense` for "off"/0.
pub fn parseKvQuantOverride(root: std.json.ObjectMap) ?trunk.KVQuantConfig {
    const v = root.get("kv_quant") orelse return null;
    const kq = trunk.KVQuantConfig.fromJsonValue(v) orelse return null;
    switch (kq.scheme) {
        .off => log.info("  kv-quant override: off (per-request)\n", .{}),
        .sym_i8 => log.info("  kv-quant override: sym_i8 (group={d}, per-request)\n", .{kq.group_size}),
        .affine => log.info("  kv-quant override: affine {d}-bit (per-request)\n", .{kq.bits}),
    }
    return kq;
}

/// Convert Anthropic tools format to OpenAI tools format for chat template compatibility.
pub fn buildOpenAIToolsJson(allocator: std.mem.Allocator, tools_array: std.json.Array) ![]const u8 {
    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(allocator);
    try buf.append(allocator, '[');
    for (tools_array.items) |tool_val| {
        if (tool_val != .object) continue;
        if (buf.items.len > 1) try buf.append(allocator, ',');
        const holder = functionHolder(tool_val.object);
        const name = if (holder.get("name")) |v| (if (v == .string) v.string else "") else "";
        const desc = if (holder.get("description")) |v| (if (v == .string) v.string else "") else "";
        const esc_n = try json_text.jsonEscape(allocator, name);
        defer allocator.free(esc_n);
        const esc_d = try json_text.jsonEscape(allocator, desc);
        defer allocator.free(esc_d);
        try buf.appendSlice(allocator, "{\"type\":\"function\",\"function\":{\"name\":");
        try buf.appendSlice(allocator, esc_n);
        try buf.appendSlice(allocator, ",\"description\":");
        try buf.appendSlice(allocator, esc_d);
        try buf.appendSlice(allocator, ",\"parameters\":");
        var schema = holder.get("input_schema") orelse std.json.Value.null;
        if (schema == .null) schema = holder.get("parameters") orelse std.json.Value.null;
        if (schema != .null) {
            try json_text.appendValue(allocator, &buf, schema);
        } else {
            try buf.appendSlice(allocator, "{}");
        }
        try buf.appendSlice(allocator, "}}");
    }
    try buf.append(allocator, ']');
    return try buf.toOwnedSlice(allocator);
}

test "content-array text parts JOIN in order — plan-mode's [prompt, reminder] shape (issue #195)" {
    // opencode plan mode appends its system-reminder as a SECOND text part on
    // the user message. Last-wins parsing kept only the reminder, so the model
    // saw no user prompt at all.
    const body =
        \\[{"type":"text","text":"analyze project"},
        \\ {"type":"image_url","image_url":{"url":"data:x"}},
        \\ {"type":"text","text":"<system-reminder>plan mode</system-reminder>"}]
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const j = try joinedTextParts(testing.allocator, parsed.value.array.items);
    defer if (j.owned) testing.allocator.free(j.text);
    try testing.expect(j.owned);
    try testing.expectEqualStrings("analyze project\n<system-reminder>plan mode</system-reminder>", j.text);
}

test "joinedTextParts: single text part borrows; empty and non-text parts ignored" {
    const body =
        \\[{"type":"text","text":""}, {"type":"input_audio"}, {"type":"text","text":"hello"}, {"nope":1}]
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const j = try joinedTextParts(testing.allocator, parsed.value.array.items);
    try testing.expect(!j.owned);
    try testing.expectEqualStrings("hello", j.text);

    const none = try joinedTextParts(testing.allocator, &.{});
    try testing.expect(!none.owned);
    try testing.expectEqualStrings("", none.text);
}

fn cacheKeyOf(body: []const u8) !u64 {
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    return requestCacheKey(parsed.value.object);
}

test "canonicalRole: developer is the system turn, a function result a tool's; every other role is itself" {
    try testing.expectEqualStrings("system", chat_mod.canonicalRole("developer"));
    try testing.expectEqualStrings("tool", chat_mod.canonicalRole("function"));
    try testing.expectEqualStrings("system", chat_mod.canonicalRole("system"));
    try testing.expectEqualStrings("tool", chat_mod.canonicalRole("tool"));
    try testing.expectEqualStrings("assistant", chat_mod.canonicalRole("assistant"));
}

test "requestCacheKey: prompt_cache_key > metadata.user_id > system prompt > anonymous" {
    const sys_str = try cacheKeyOf(
        \\{"messages":[{"role":"system","content":"You are S."},{"role":"user","content":"hi"}]}
    );
    const sys_parts = try cacheKeyOf(
        \\{"messages":[{"role":"system","content":[{"type":"text","text":"You are S."}]}]}
    );
    const anth = try cacheKeyOf(
        \\{"system":[{"type":"text","text":"You are S."}],"messages":[{"role":"user","content":"hi"}]}
    );
    const resp = try cacheKeyOf(
        \\{"instructions":"You are S.","input":"hi"}
    );
    try testing.expect(sys_str != 0);
    try testing.expectEqual(sys_str, sys_parts);
    try testing.expectEqual(sys_str, anth);
    try testing.expectEqual(sys_str, resp);
    // OpenAI's reasoning-model spelling of the system turn (pi sends it).
    try testing.expectEqual(sys_str, try cacheKeyOf(
        \\{"messages":[{"role":"developer","content":"You are S."},{"role":"user","content":"hi"}]}
    ));
    try testing.expect(sys_str != try cacheKeyOf(
        \\{"messages":[{"role":"system","content":"You are T."}]}
    ));

    const uid = try cacheKeyOf(
        \\{"metadata":{"user_id":"sess-1"},"messages":[{"role":"system","content":"You are S."}]}
    );
    try testing.expect(uid != 0 and uid != sys_str);
    const pck = try cacheKeyOf(
        \\{"prompt_cache_key":"batch","metadata":{"user_id":"sess-1"},"messages":[{"role":"system","content":"You are S."}]}
    );
    try testing.expect(pck != 0 and pck != uid);
    try testing.expectEqual(pck, try cacheKeyOf(
        \\{"prompt_cache_key":"batch","prompt":"doc"}
    ));

    try testing.expectEqual(@as(u64, 0), try cacheKeyOf(
        \\{"messages":[{"role":"user","content":"hi"}]}
    ));
    try testing.expectEqual(@as(u64, 0), try cacheKeyOf(
        \\{"prompt_cache_key":"","prompt":"doc"}
    ));
}

test "messageReasoningFromObj: reasoning_content round-trip, reasoning fallback, empty dropped" {
    const t = std.testing;
    const allocator = t.allocator;
    const cases = [_]struct { body: []const u8, want: ?[]const u8 }{
        // pi/vLLM SSE spelling (live 2026-07-29).
        .{ .body = "{\"role\":\"assistant\",\"content\":\"4\",\"reasoning_content\":\"two plus two\"}", .want = "two plus two" },
        // vLLM request spelling.
        .{ .body = "{\"role\":\"assistant\",\"content\":\"4\",\"reasoning\":\"twice two\"}", .want = "twice two" },
        // reasoning_content wins when both are present.
        .{ .body = "{\"role\":\"assistant\",\"reasoning_content\":\"a\",\"reasoning\":\"b\"}", .want = "a" },
        // Empty string is NOT reasoning — it would render the empty
        // <think></think> nothink signature the field exists to avoid.
        .{ .body = "{\"role\":\"assistant\",\"content\":\"4\",\"reasoning_content\":\"\"}", .want = null },
        // Non-string shapes are ignored, never crash.
        .{ .body = "{\"role\":\"assistant\",\"content\":\"4\",\"reasoning_content\":{\"x\":1}}", .want = null },
        .{ .body = "{\"role\":\"assistant\",\"content\":\"4\"}", .want = null },
    };
    for (cases) |case| {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, case.body, .{});
        defer parsed.deinit();
        const got = messageReasoningFromObj(parsed.value.object);
        if (case.want) |w| {
            try t.expectEqualStrings(w, got.?);
        } else {
            try t.expect(got == null);
        }
    }
}

test "?model= is percent-decoded out of a bodiless GET, distinguishes absent vs oversized" {
    var buf: [64]u8 = undefined;
    try testing.expectEqualStrings("org/name x", queryModel(&buf, "/props?x=1&model=org%2Fname%20x").ok);
    try testing.expect(queryModel(&buf, "/props") == .absent);
    try testing.expect(queryModel(&buf, "/props?model=") == .absent);
    var long_path: [13 + 65]u8 = undefined;
    @memcpy(long_path[0..13], "/props?model=");
    @memset(long_path[13..], 'a');
    try testing.expect(queryModel(&buf, &long_path) == .too_long);
}

test "prefix cache mode parses X-Sushi-Prefix-Cache header and cache_prompt body field" {
    try testing.expectEqual(PrefixCacheMode.read_write, resolvePrefixCacheMode("", "{}"));
    try testing.expectEqual(PrefixCacheMode.read_only, resolvePrefixCacheMode("X-Sushi-Prefix-Cache: read-only\r\n", "{}"));
    try testing.expectEqual(PrefixCacheMode.read_only, resolvePrefixCacheMode("x-sushi-prefix-cache: no-store\r\n", "{}"));
    try testing.expectEqual(PrefixCacheMode.bypass, resolvePrefixCacheMode("X-Sushi-Prefix-Cache: bypass\r\n", "{}"));
    try testing.expectEqual(PrefixCacheMode.bypass, resolvePrefixCacheMode("", "{\"model\":\"m\",\"cache_prompt\":false}"));
    try testing.expectEqual(PrefixCacheMode.read_write, resolvePrefixCacheMode("", "{\"model\":\"m\",\"cache_prompt\":true}"));
    try testing.expectEqual(PrefixCacheMode.bypass, resolvePrefixCacheMode("X-Sushi-Prefix-Cache: read-only\r\n", "{\"cache_prompt\":false}"));
    try testing.expectEqual(PrefixCacheMode.read_only, resolvePrefixCacheMode("X-Sushi-Prefix-Cache: read-only\r\n", "{\"metadata\":{\"cache_prompt\":false}}"));
}

test "a cancel id is a number or a numeric string" {
    const a = testing.allocator;
    try testing.expectEqual(@as(?u64, 12), parseCancelRequestId(a, "{\"id\":12}"));
    try testing.expectEqual(@as(?u64, 12), parseCancelRequestId(a, "{\"request_id\":\"12\"}"));
    try testing.expectEqual(@as(?u64, null), parseCancelRequestId(a, "{\"id\":-3}"));
    try testing.expectEqual(@as(?u64, null), parseCancelRequestId(a, ""));
    try testing.expectEqual(@as(?u64, null), parseCancelRequestId(a, "[1]"));
}

test "chatToolsJson reads the body's own top-level tools, whatever else names tools before them" {
    const want = "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{\"x\":{\"maximum\":1e22}}}}}]";
    const bodies = [_][]const u8{
        "{\"messages\":[{\"role\":\"user\",\"content\":\"tools\"}],\"tools\":" ++ want ++ "}",
        "{\"messages\":[],\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"tools\"}},\"tools\":" ++ want ++ "}",
        "{\"messages\":[],\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"schema\":{\"properties\":{\"tools\":{\"type\":\"array\"}}}}},\"tools\":" ++ want ++ "}",
        "{\"messages\":[],\"metadata\":{\"tools\":[\"x\"]},\"tools\":" ++ want ++ "}",
        "{\"messages\":[],\"\\u0074ools\":" ++ want ++ "}",
    };
    for (bodies) |body| {
        const spelled = try parseSpelled(testing.allocator, body);
        defer spelled.deinit();
        const got = (try chatToolsJson(testing.allocator, spelled.value.object)).?;
        defer testing.allocator.free(got);
        try testing.expectEqualStrings(want, got);
    }
    const none = try parseSpelled(testing.allocator, "{\"messages\":[],\"tools\":[]}");
    defer none.deinit();
    try testing.expect((try chatToolsJson(testing.allocator, none.value.object)) == null);
}

test "toolResultIsError reads the flag, and disableParallelToolUse the Anthropic parallel clamp" {
    const Case = struct { body: []const u8, error_flag: bool, no_parallel: bool };
    const cases = [_]Case{
        .{ .body = "{}", .error_flag = false, .no_parallel = false },
        .{ .body = "{\"is_error\":true,\"tool_choice\":{\"type\":\"auto\",\"disable_parallel_tool_use\":true}}", .error_flag = true, .no_parallel = true },
        .{ .body = "{\"is_error\":false,\"tool_choice\":{\"type\":\"auto\",\"disable_parallel_tool_use\":false}}", .error_flag = false, .no_parallel = false },
        .{ .body = "{\"is_error\":null,\"tool_choice\":{\"type\":\"auto\"}}", .error_flag = false, .no_parallel = false },
    };
    for (cases) |c| {
        var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, c.body, .{});
        defer parsed.deinit();
        try testing.expectEqual(c.error_flag, toolResultIsError(parsed.value.object));
        try testing.expectEqual(c.no_parallel, disableParallelToolUse(parsed.value.object));
    }
}

test "M-44: toolsFault enforces max tools cap across top-level and namespace tools" {
    const a = testing.allocator;
    // Exactly MAX_TOOLS (512) unique tools is accepted (proves stack StringHashMap capacity).
    {
        var body = std.ArrayList(u8).empty;
        defer body.deinit(a);
        try body.append(a, '[');
        var tmp: [96]u8 = undefined;
        for (0..MAX_TOOLS) |i| {
            if (i > 0) try body.append(a, ',');
            try body.appendSlice(a, try std.fmt.bufPrint(&tmp, "{{\"type\":\"function\",\"function\":{{\"name\":\"fn_{d}\"}}}}", .{i}));
        }
        try body.append(a, ']');
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body.items, .{});
        defer parsed.deinit();
        var buf: [256]u8 = undefined;
        try testing.expectEqual(@as(?[]const u8, null), toolsFault(&buf, parsed.value, .chat));
    }
    // Duplicate at the tail of a full MAX_TOOLS list is still caught in O(N).
    {
        var body = std.ArrayList(u8).empty;
        defer body.deinit(a);
        try body.append(a, '[');
        var tmp: [96]u8 = undefined;
        for (0..MAX_TOOLS) |i| {
            if (i > 0) try body.append(a, ',');
            const idx = if (i == MAX_TOOLS - 1) 0 else i;
            try body.appendSlice(a, try std.fmt.bufPrint(&tmp, "{{\"type\":\"function\",\"function\":{{\"name\":\"fn_{d}\"}}}}", .{idx}));
        }
        try body.append(a, ']');
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body.items, .{});
        defer parsed.deinit();
        var buf: [256]u8 = undefined;
        const why = toolsFault(&buf, parsed.value, .chat) orelse return error.ExpectedDuplicateFault;
        try testing.expect(std.mem.indexOf(u8, why, "repeats") != null);
    }
    // MAX_TOOLS + 1 unique top-level tools must be rejected by cap.
    {
        var body = std.ArrayList(u8).empty;
        defer body.deinit(a);
        try body.append(a, '[');
        var tmp: [96]u8 = undefined;
        for (0..MAX_TOOLS + 1) |i| {
            if (i > 0) try body.append(a, ',');
            try body.appendSlice(a, try std.fmt.bufPrint(&tmp, "{{\"type\":\"function\",\"function\":{{\"name\":\"fn_{d}\"}}}}", .{i}));
        }
        try body.append(a, ']');
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body.items, .{});
        defer parsed.deinit();
        var buf: [256]u8 = undefined;
        const why = toolsFault(&buf, parsed.value, .chat) orelse return error.ExpectedToolsCapFault;
        try testing.expect(std.mem.indexOf(u8, why, "'tools'") != null);
    }
    // 2 namespaces totaling MAX_TOOLS + 1 unique member functions must also be rejected by cap.
    {
        var body = std.ArrayList(u8).empty;
        defer body.deinit(a);
        var tmp: [96]u8 = undefined;
        try body.appendSlice(a, "[{\"type\":\"namespace\",\"name\":\"ns0\",\"tools\":[");
        for (0..300) |i| {
            if (i > 0) try body.append(a, ',');
            try body.appendSlice(a, try std.fmt.bufPrint(&tmp, "{{\"type\":\"function\",\"name\":\"m_{d}\"}}", .{i}));
        }
        try body.appendSlice(a, "]},{\"type\":\"namespace\",\"name\":\"ns1\",\"tools\":[");
        for (300..MAX_TOOLS + 1) |i| {
            if (i > 300) try body.append(a, ',');
            try body.appendSlice(a, try std.fmt.bufPrint(&tmp, "{{\"type\":\"function\",\"name\":\"m_{d}\"}}", .{i}));
        }
        try body.appendSlice(a, "]}]");
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body.items, .{});
        defer parsed.deinit();
        var buf: [256]u8 = undefined;
        const why = toolsFault(&buf, parsed.value, .responses) orelse return error.ExpectedNamespaceToolsCapFault;
        try testing.expect(std.mem.indexOf(u8, why, "'tools'") != null);
    }
}

test "requestCacheKey hashes Gemini systemInstruction text parts" {
    const a = testing.allocator;
    var p1 = try std.json.parseFromSlice(std.json.Value, a,
        \\{"systemInstruction":{"parts":[{"text":"alpha"},{"text":"beta"}]}}
    , .{});
    defer p1.deinit();
    var p2 = try std.json.parseFromSlice(std.json.Value, a,
        \\{"system":"alpha\nbeta"}
    , .{});
    defer p2.deinit();
    var p3 = try std.json.parseFromSlice(std.json.Value, a,
        \\{"systemInstruction":{"parts":[{"text":"other"}]}}
    , .{});
    defer p3.deinit();
    const k1 = requestCacheKey(p1.value.object);
    const k2 = requestCacheKey(p2.value.object);
    const k3 = requestCacheKey(p3.value.object);
    try testing.expect(k1 != 0);
    try testing.expectEqual(k1, k2);
    try testing.expect(k1 != k3);
}
