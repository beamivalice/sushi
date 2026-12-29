//! The HTTP protocol primitives of the server: the bind address, API envelope
//! selection, debug body logging, and error envelopes. Connection I/O and
//! response writers live in `http_conn.zig`, and JSON escaping lives in
//! `json_text.zig`; no request is interpreted here.
const default_port_mod = @import("default_port.zig");
const json_text = @import("text/json_text.zig");
const instr = @import("metrics.zig");
const log = @import("log.zig");
const std = @import("std");
const expectError = @import("test_expect.zig").expectError;
const testing = std.testing;

pub const default_host: []const u8 = "127.0.0.1";

/// Thin re-export for callers outside the HTTP surface (e.g. `prefix_cache_admin.zig`).
pub const jsonEscape = json_text.jsonEscape;

/// The error envelope a request's API takes: OpenAI's `{"error":{...}}`, Anthropic's `{"type":"error",...}`,
/// or Gemini's `{"error":{"code":N,"message":...,"status":"..."}}`.
pub const Api = enum { openai, anthropic, gemini };

/// The one predicate of a request's API: `/v1/messages` is Anthropic's, `/v1beta/models` is Gemini's,
/// their 401 and 404 included.
pub fn apiOfPath(path: []const u8) Api {
    if (std.mem.eql(u8, path, "/v1/messages") or std.mem.startsWith(u8, path, "/v1/messages/")) return .anthropic;
    if (std.mem.eql(u8, path, "/v1beta/models") or std.mem.startsWith(u8, path, "/v1beta/models/")) return .gemini;
    return .openai;
}

pub const BindConfig = struct {
    host: []const u8,
    port: u16,
};

/// `settings_port` is the settings file's `server.port` or the built-in default: `--port` wins over both.
pub fn resolveBind(host_flag: ?[]const u8, port_flag: ?u16, settings_port: u16) BindConfig {
    return .{
        .host = host_flag orelse default_host,
        .port = port_flag orelse settings_port,
    };
}

pub fn bindAddress(host: []const u8, port: u16) error{InvalidHost}!std.Io.net.IpAddress {
    var ip4_bytes: [4]u8 = undefined;
    if (std.mem.eql(u8, host, "localhost")) {
        ip4_bytes = .{ 127, 0, 0, 1 };
    } else if (std.mem.eql(u8, host, "0.0.0.0")) {
        ip4_bytes = .{ 0, 0, 0, 0 };
    } else {
        // Parse dotted-decimal IP
        var parts = std.mem.splitScalar(u8, host, '.');
        var idx: usize = 0;
        while (parts.next()) |part| {
            if (idx >= 4) return error.InvalidHost;
            ip4_bytes[idx] = std.fmt.parseInt(u8, part, 10) catch return error.InvalidHost;
            idx += 1;
        }
        if (idx != 4) return error.InvalidHost;
    }
    return .{ .ip4 = .{ .bytes = ip4_bytes, .port = port } };
}

pub fn startupRefusal(err: anyerror, host: []const u8, port: u16, buf: []u8) ?[]const u8 {
    switch (err) {
        error.AddressInUse => return std.fmt.bufPrint(buf, "port {d} is already in use", .{port}) catch unreachable,
        error.InvalidHost => return std.fmt.bufPrint(buf, "invalid --host '{s}'", .{host}) catch "invalid --host",
        else => return null,
    }
}

/// The chat page URL printed at startup. A wildcard bind is shown as loopback,
/// because browsers refuse to open 0.0.0.0.
pub fn chatPageUrl(buf: []u8, host: []const u8, port: u16) []const u8 {
    const shown = if (std.mem.eql(u8, host, "0.0.0.0")) "127.0.0.1" else host;
    return std.fmt.bufPrint(buf, "http://{s}:{d}/", .{ shown, port }) catch "http://127.0.0.1/";
}

pub fn isLoopbackHost(host: []const u8) bool {
    return std.mem.eql(u8, host, "localhost") or std.mem.startsWith(u8, host, "127.");
}

pub fn originMatches(origin: []const u8, host: []const u8, port: u16) bool {
    var buf: [64]u8 = undefined;
    const exact = std.fmt.bufPrint(&buf, "http://{s}:{d}", .{ host, port }) catch return false;
    if (std.mem.eql(u8, origin, exact)) return true;
    if (!std.mem.eql(u8, host, "127.0.0.1") and !std.mem.eql(u8, host, "localhost")) return false;
    for ([_][]const u8{ "127.0.0.1", "localhost" }) |h| {
        const alt = std.fmt.bufPrint(&buf, "http://{s}:{d}", .{ h, port }) catch return false;
        if (std.mem.eql(u8, origin, alt)) return true;
    }
    return false;
}

fn hexNibble(c: u8) ?u8 {
    return switch (c) {
        '0'...'9' => c - '0',
        'a'...'f' => c - 'a' + 10,
        'A'...'F' => c - 'A' + 10,
        else => null,
    };
}

/// True when `raw`, after URL query decoding (`%XX` hex escapes and `+` as space),
/// equals `expected`. Malformed `%` escapes compare literally as `'%'`.
pub fn queryNameEql(raw: []const u8, expected: []const u8) bool {
    var i: usize = 0;
    var j: usize = 0;
    while (i < raw.len) {
        if (j >= expected.len) return false;
        const decoded: u8 = blk: {
            if (raw[i] == '%' and i + 2 < raw.len) {
                if (hexNibble(raw[i + 1])) |hi| {
                    if (hexNibble(raw[i + 2])) |lo| {
                        i += 3;
                        break :blk (hi << 4) | lo;
                    }
                }
            }
            const c = raw[i];
            i += 1;
            break :blk if (c == '+') ' ' else c;
        };
        if (decoded != expected[j]) return false;
        j += 1;
    }
    return j == expected.len;
}

/// `raw_path` with the value of every `api_key` / `key` query parameter replaced by `***`; a query too long for
/// `buf` is dropped whole rather than risk logging a key.
pub fn redactQueryKeys(buf: []u8, raw_path: []const u8) []const u8 {
    const qpos = std.mem.indexOfScalar(u8, raw_path, '?') orelse return raw_path;
    const fail_closed = raw_path[0 .. qpos + 1];
    if (qpos + 1 > buf.len) return fail_closed[0..@min(fail_closed.len, buf.len)];
    @memcpy(buf[0 .. qpos + 1], fail_closed);
    var n = qpos + 1;
    var it = std.mem.splitScalar(u8, raw_path[qpos + 1 ..], '&');
    var first = true;
    while (it.next()) |pair| {
        const eq = std.mem.indexOfScalar(u8, pair, '=');
        const secret = eq != null and (queryNameEql(pair[0..eq.?], "api_key") or queryNameEql(pair[0..eq.?], "key"));
        const kept = if (secret) pair[0 .. eq.? + 1] else pair;
        const tail = if (secret) "***" else "";
        const need = @intFromBool(!first) + kept.len + tail.len;
        if (n + need > buf.len) return fail_closed;
        if (!first) {
            buf[n] = '&';
            n += 1;
        }
        @memcpy(buf[n..][0..kept.len], kept);
        n += kept.len;
        @memcpy(buf[n..][0..tail.len], tail);
        n += tail.len;
        first = false;
    }
    return buf[0..n];
}

pub fn logHttpRequest(method: []const u8, raw_path: []const u8, body: []const u8) void {
    if (!log.isDebug()) return;
    var buf: [1024]u8 = undefined;
    log.debug("[http] -> {s} {s} body={d}b\n", .{ method, redactQueryKeys(&buf, raw_path), body.len });
    logHttpBody("[http] request body", body);
}

pub fn logHttpResponse(status: []const u8, content_type: []const u8, body: []const u8) void {
    if (!log.isDebug()) return;
    log.debug("[http] <- {s} {s} body={d}b\n", .{ status, content_type, body.len });
    logHttpBody("[http] response body", body);
}

/// Standard CORS methods and SDK request headers advertised on open API routes
/// (origin-restricted routes omit wildcard CORS entirely via `Conn.cors_restricted`).
pub const CORS_ALLOW_METHODS = "POST, GET, DELETE, OPTIONS";
pub const CORS_ALLOW_HEADERS = "Content-Type, Authorization, x-api-key, x-goog-api-key, anthropic-version, anthropic-beta, anthropic-dangerous-direct-browser-access, OpenAI-Beta, OpenAI-Organization, OpenAI-Project, X-Sushi-Prefix-Cache, x-stainless-lang, x-stainless-package-version, x-stainless-os, x-stainless-arch, x-stainless-runtime, x-stainless-runtime-version, x-stainless-retry-count, x-stainless-timeout, x-stainless-helper-method";

/// The `Access-Control-Allow-Headers` value each SSE surface advertises.
pub const SSE_ALLOW_HEADERS_DEFAULT = CORS_ALLOW_HEADERS;

pub fn logHttpSseData(data: []const u8) void {
    if (!log.isDebug()) return;
    log.debug("[http] <- sse data={d}b\n", .{data.len});
    logHttpBody("[http] sse data", data);
}

pub fn logHttpSseEvent(event_name: []const u8, data: []const u8) void {
    if (!log.isDebug()) return;
    log.debug("[http] <- sse event={s} data={d}b\n", .{ event_name, data.len });
    logHttpBody("[http] sse event data", data);
}

/// Cap on how much of a BINARY body reaches the debug log.
const BODY_LOG_LIMIT = 4096;

/// True when every byte is printable or ordinary whitespace. Multibyte UTF-8
/// (≥0x80) counts as text, so an emoji in a chat body doesn't demote it.
fn bodyIsText(body: []const u8) bool {
    for (body) |c| {
        if (c == '\n' or c == '\r' or c == '\t') continue;
        if (c < 0x20 or c == 0x7f) return false;
    }
    return true;
}

/// Bounded, strictly-printable view of a body, copied into `out`.
fn bodyPreview(out: []u8, body: []const u8) []const u8 {
    const n = @min(@min(body.len, out.len), BODY_LOG_LIMIT);
    for (body[0..n], 0..) |c, i| {
        out[i] = if (c == '\n' or c == '\r' or c == '\t' or (c >= 0x20 and c < 0x7f)) c else '.';
    }
    return out[0..n];
}

pub fn logHttpBody(label: []const u8, body: []const u8) void {
    if (body.len == 0) return;
    // Text bodies go out WHOLE — reading a full request body out of the debug
    // log is the documented way to reproduce a tool-calling bug.
    if (bodyIsText(body)) {
        log.debug("{s} ({d}b):\n{s}\n", .{ label, body.len, body });
        return;
    }
    // Binary is a different story. `/v1/images/edits` is multipart, so one image
    // upload wrote raw PNG bytes into the log, and a body near the 64 MB request
    // cap blew through the 32 MB rotation — taking the post-mortem file with it.
    var buf: [BODY_LOG_LIMIT]u8 = undefined;
    const preview = bodyPreview(&buf, body);
    log.debug("{s} ({d}b binary, first {d} sanitized):\n{s}…\n", .{ label, body.len, preview.len, preview });
}

/// True if the connection's peer is a loopback address (127.0.0.0/8, ::1, or an
/// IPv4-mapped-IPv6 loopback). Loopback is the local machine → trusted and
/// exempt from the API key, so the same-host app never needs credentials.
pub fn ipIsLoopback(addr: std.Io.net.IpAddress) bool {
    return switch (addr) {
        .ip4 => |a4| a4.bytes[0] == 127, // 127.0.0.0/8
        .ip6 => |a6| blk: {
            const b = a6.bytes; // big-endian 16 bytes
            const zeros10: [10]u8 = @splat(0);
            // ::1
            const zeros15: [15]u8 = @splat(0);
            if (std.mem.eql(u8, b[0..15], &zeros15) and b[15] == 1) break :blk true;
            // ::ffff:127.x.x.x  (IPv4-mapped loopback)
            if (std.mem.eql(u8, b[0..10], &zeros10) and b[10] == 0xff and b[11] == 0xff and b[12] == 127) break :blk true;
            break :blk false;
        },
    };
}

pub fn responseBody(response: []const u8) []const u8 {
    const at = std.mem.indexOf(u8, response, "\r\n\r\n") orelse return "";
    return response[at + 4 ..];
}

/// The `error.NotEnoughMemory` refusal, in ONE place because two identical
/// copies of it is how they drift.
///
/// ONE gate reaches this arm: the resident-model budget with no evictable
/// LRU victim (scheduler's `planEvictionsLocked` refusal). The free-memory
/// PREFLIGHT refuses as `error.InsufficientMemory` and gets its own message
/// below.
pub const not_enough_memory_message =
    "Not enough memory to load this model: it would pass the resident-model budget, and every loaded model is in use.\n" ++
    "To load it:\n" ++
    "- Unload a model on the Models page (or with Unload in Sushibar), then retry.\n" ++
    "- Restart sushi with a larger --max-resident-mem <size>, or 0 for none (a launch flag; Settings has none). The server log names the figures and the budget.";

/// The count cap: `--max-resident-models` models are resident and each is serving a request.
pub const resident_models_cap_message =
    "Cannot load another model: the most models this server keeps loaded (--max-resident-models) are loaded, and each is serving a request.\n" ++
    "- Retry when one finishes.\n" ++
    "- Or restart sushi with a larger --max-resident-models <n> (a launch flag; Settings has none).";

/// The one-line 503s: each says what clears it, since the web UI and Sushibar show the server's text as is.
pub const shutting_down_message = "The server is shutting down: start it again, then retry.";
/// The OpenAI error type of every shutdown refusal, whichever path refused it.
pub const shutting_down_type = "shutting_down";
pub const model_not_loaded_message = "The requested model is not loaded: load it on the Models page, then retry.";
pub const no_model_message = "No model is loaded: load one on the Models page, then retry.";
pub const not_ready_message = "The server is still starting: retry in a moment.";

/// Seconds a client waits before retrying a refusal that clears when a running request ends.
pub const BUSY_RETRY_AFTER_SECS: u32 = 5;

/// The memory PREFLIGHT refusal (free RAM can't hold weights + warmup headroom).
pub const insufficient_free_memory_message =
    "Not enough free memory to load model: weights + warmup headroom exceed what is currently available. " ++
    "Close other apps or models and retry (the server log names the peak estimate and available memory), or turn on \"Skip the memory check before loading\" in Settings (or pass --skip-mem-preflight) to override.";

/// A request refused before it owned a slot. A null sink (metrics off) is one branch.
pub fn countRejected() void {
    if (instr.current()) |m| m.recordRejected();
}

/// An error's type in each API: OpenAI's names the case, Anthropic's the status class.
pub const ErrorTypes = struct { openai: []const u8, anthropic: []const u8 };

/// One error answer, whichever API and frame carries it. The only place an error envelope is spelled (lint
/// `error-body-literal`): every sender builds its bytes here, and each builder returns them owned. `message` is raw
/// text, escaped as it is written.
pub const ErrorEnvelope = struct {
    /// The HTTP status the answer carries; a Responses WebSocket frame names it.
    status: u32,
    types: ErrorTypes,
    message: []const u8,
    /// The OpenAI body's `code`; null is written as `null`.
    code: ?u32,

    /// The answer for a status line (`NNN Reason`).
    pub fn of(status_line: []const u8, types: ErrorTypes, message: []const u8, code: ?u32) ErrorEnvelope {
        return .{ .status = statusCode(status_line), .types = types, .message = message, .code = code };
    }

    /// A refusal that names its status and OpenAI type; Anthropic's type is the status's class.
    pub fn refusal(status: u32, openai_type: []const u8, message: []const u8) ErrorEnvelope {
        return .{ .status = status, .types = .{ .openai = openai_type, .anthropic = anthropicErrorType(status) }, .message = message, .code = null };
    }

    /// The body of a non-streaming answer on the request's API.
    pub fn body(self: ErrorEnvelope, allocator: std.mem.Allocator, api: Api) ![]u8 {
        const esc = try json_text.jsonEscape(allocator, self.message);
        defer allocator.free(esc);
        var code_buf: [16]u8 = undefined;
        return switch (api) {
            .openai => std.fmt.allocPrint(allocator,
                \\{{"error":{{"message":{s},"type":"{s}","param":null,"code":{s}}}}}
            , .{ esc, self.types.openai, codeText(&code_buf, self.code) }),
            .anthropic => std.fmt.allocPrint(allocator,
                \\{{"type":"error","error":{{"type":"{s}","message":{s}}}}}
            , .{ self.types.anthropic, esc }),
            .gemini => std.fmt.allocPrint(allocator,
                \\{{"error":{{"code":{d},"message":{s},"status":"{s}"}}}}
            , .{ self.status, esc, geminiErrorStatus(self.status) }),
        };
    }

    /// The terminal frame of a refused Responses WebSocket turn: a client ends the turn on `"type":"error"`.
    pub fn wsFrame(self: ErrorEnvelope, allocator: std.mem.Allocator) ![]u8 {
        const esc_code = try json_text.jsonEscape(allocator, self.types.openai);
        defer allocator.free(esc_code);
        const esc_msg = try json_text.jsonEscape(allocator, self.message);
        defer allocator.free(esc_msg);
        return std.fmt.allocPrint(allocator,
            \\{{"type":"error","status":{d},"error":{{"code":{s},"message":{s}}}}}
        , .{ self.status, esc_code, esc_msg });
    }

    /// The terminal SSE frame of the OpenAI dialects, with a `finish_reason: "error"` choice in the surface's own chunk
    /// shape (chat's `delta`, completions' `text`) so a chunk-only client terminates.
    pub fn openaiStreamFrame(self: ErrorEnvelope, allocator: std.mem.Allocator, text_chunk: bool) ![]u8 {
        const esc = try json_text.jsonEscape(allocator, self.message);
        defer allocator.free(esc);
        const choice = if (text_chunk) "\"text\":\"\",\"logprobs\":null" else "\"delta\":{}";
        var code_buf: [16]u8 = undefined;
        return std.fmt.allocPrint(allocator,
            \\data: {{"error":{{"message":{s},"type":"{s}","param":null,"code":{s}}},"choices":[{{"index":0,{s},"finish_reason":"error"}}]}}
        ++ "\n\n", .{ esc, self.types.openai, codeText(&code_buf, self.code), choice });
    }

    /// The `/v1/messages` terminal `error` event payload.
    pub fn anthropicStreamEvent(self: ErrorEnvelope, allocator: std.mem.Allocator) ![]u8 {
        return self.body(allocator, .anthropic);
    }

    /// The `/v1/responses` terminal `error` event payload (`sendResponsesEvent` adds `sequence_number`).
    pub fn responsesStreamEvent(self: ErrorEnvelope, allocator: std.mem.Allocator) ![]u8 {
        const esc = try json_text.jsonEscape(allocator, self.message);
        defer allocator.free(esc);
        return std.fmt.allocPrint(allocator,
            \\{{"type":"error","code":"{s}","message":{s},"param":null}}
        , .{ self.types.openai, esc });
    }

    /// The terminal SSE frame of a Gemini `:streamGenerateContent` error after headers were sent.
    pub fn geminiStreamFrame(self: ErrorEnvelope, allocator: std.mem.Allocator) ![]u8 {
        const body_bytes = try self.body(allocator, .gemini);
        defer allocator.free(body_bytes);
        return std.fmt.allocPrint(allocator, "data: {s}\n\n", .{body_bytes});
    }
};

/// JSON-RPC 2.0 error response line for `sushi mcp` stdio transport (single place for error envelopes).
pub fn formatJsonRpcError(allocator: std.mem.Allocator, id_json: []const u8, code: i32, message: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{{\"jsonrpc\":\"2.0\",\"id\":{s},\"error\":{{\"code\":{d},\"message\":{f}}}}}", .{
        id_json, code, json_text.Str{ .s = message },
    });
}

/// Streams a JSON-RPC 2.0 error response line directly to `w` with zero heap allocations,
/// preserving arbitrarily long `id_json` values even under OOM.
pub fn writeJsonRpcError(w: *std.Io.Writer, id_json: []const u8, code: i32, message: []const u8) !void {
    try w.print("{{\"jsonrpc\":\"2.0\",\"id\":{s},\"error\":{{\"code\":{d},\"message\":{f}}}}}", .{
        id_json, code, json_text.Str{ .s = message },
    });
}

/// A code as written in a body: its number, or `null`.
fn codeText(buf: *[16]u8, code: ?u32) []const u8 {
    const c = code orelse return "null";
    return std.fmt.bufPrint(buf, "{d}", .{c}) catch "null";
}

/// Anthropic's error type for a status: its API types the status class.
pub fn anthropicErrorType(status: u32) []const u8 {
    return switch (status) {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        else => if (status >= 500) "api_error" else "invalid_request_error",
    };
}

/// Gemini's canonical gRPC status string for an HTTP status code.
pub fn geminiErrorStatus(status: u32) []const u8 {
    return switch (status) {
        400 => "INVALID_ARGUMENT",
        401 => "UNAUTHENTICATED",
        403 => "PERMISSION_DENIED",
        404 => "NOT_FOUND",
        429 => "RESOURCE_EXHAUSTED",
        503 => "UNAVAILABLE",
        else => if (status >= 500) "INTERNAL" else "INVALID_ARGUMENT",
    };
}

/// `NNN Reason` for a status number, in `buf`.
pub fn statusLine(buf: []u8, status: u32) []const u8 {
    const reason = if (status <= std.math.maxInt(u10)) (@as(std.http.Status, @fromBackingInt(@intCast(status))).phrase() orelse "Error") else "Error";
    return std.fmt.bufPrint(buf, "{d} {s}", .{ status, reason }) catch "500 Internal Server Error";
}

/// The number of a status line (`NNN Reason`); one without a number is the server's own error.
pub fn statusCode(status: []const u8) u32 {
    return std.fmt.parseInt(u32, status[0..@min(status.len, 3)], 10) catch 500;
}

test "ipIsLoopback exempts local addresses only" {
    // IPv4 loopback (whole 127.0.0.0/8) is exempt; a LAN address is not.
    try std.testing.expect(ipIsLoopback(.{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 0 } }));
    try std.testing.expect(ipIsLoopback(.{ .ip4 = .{ .bytes = .{ 127, 3, 2, 1 }, .port = 0 } }));
    try std.testing.expect(!ipIsLoopback(.{ .ip4 = .{ .bytes = .{ 192, 168, 1, 42 }, .port = 0 } }));
    try std.testing.expect(!ipIsLoopback(.{ .ip4 = .{ .bytes = .{ 10, 0, 0, 5 }, .port = 0 } }));
    // IPv6 ::1 is exempt; a routable v6 address is not.
    try std.testing.expect(ipIsLoopback(.{ .ip6 = .{ .bytes = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 }, .port = 0 } }));
    // IPv4-mapped loopback ::ffff:127.0.0.1
    try std.testing.expect(ipIsLoopback(.{ .ip6 = .{ .bytes = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 127, 0, 0, 1 }, .port = 0 } }));
    try std.testing.expect(!ipIsLoopback(.{ .ip6 = .{ .bytes = .{ 0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 }, .port = 0 } }));
}

test "debug body log bounds BINARY but never truncates text (multipart PNG class)" {
    try testing.expect(bodyIsText("{\"model\":\"x\",\"prompt\":\"hi\"}"));
    try testing.expect(bodyIsText("multi\nline\twith\r\nwhitespace"));
    try testing.expect(bodyIsText("utf8 stays text: é ✓ 🎉")); // multibyte, not control
    try testing.expect(!bodyIsText("\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"));
    try testing.expect(!bodyIsText("--B\r\nContent-Disposition: form-data; name=\"image\"\r\n\r\n\x89PNG\x00\x01\r\n--B--"));

    var buf: [64]u8 = undefined;
    const png = "\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\xffbinary tail";
    const p = bodyPreview(&buf, png);
    try testing.expect(p.len <= buf.len);
    for (p) |c| try testing.expect(c == '\n' or c == '\r' or c == '\t' or (c >= 0x20 and c < 0x7f));

    const big = try std.testing.allocator.alloc(u8, 1024 * 1024);
    defer std.testing.allocator.free(big);
    @memset(big, 0);
    try testing.expectEqual(@as(usize, buf.len), bodyPreview(&buf, big).len);
    var huge: [BODY_LOG_LIMIT * 2]u8 = undefined;
    try testing.expectEqual(@as(usize, BODY_LOG_LIMIT), bodyPreview(&huge, big).len);
}

test "resolveBind: the port is the flag's, else the settings file's, else 12345" {
    try std.testing.expectEqual(@as(u16, 8080), resolveBind(null, null, 8080).port);
    try std.testing.expectEqual(@as(u16, 23817), resolveBind(null, 23817, 8080).port);
    try std.testing.expectEqual(default_port_mod.port, resolveBind(null, null, default_port_mod.port).port);
}

test "resolveBind: no flags bind 127.0.0.1:12345" {
    const d = resolveBind(null, null, default_port_mod.port);
    try std.testing.expectEqualStrings("127.0.0.1", d.host);
    try std.testing.expectEqual(@as(u16, 12345), d.port);
    const e = resolveBind("0.0.0.0", 23817, default_port_mod.port);
    try std.testing.expectEqualStrings("0.0.0.0", e.host);
    try std.testing.expectEqual(@as(u16, 23817), e.port);
    const p = resolveBind(null, 23817, default_port_mod.port);
    try std.testing.expectEqualStrings("127.0.0.1", p.host);
    try std.testing.expectEqual(@as(u16, 23817), p.port);
    const h = resolveBind("192.168.7.9", null, default_port_mod.port);
    try std.testing.expectEqualStrings("192.168.7.9", h.host);
    try std.testing.expectEqual(@as(u16, 12345), h.port);
}

test "startupRefusal: AddressInUse refuses naming the port" {
    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("port 12345 is already in use", startupRefusal(error.AddressInUse, "127.0.0.1", 12345, &buf).?);
    try std.testing.expectEqualStrings("port 23817 is already in use", startupRefusal(error.AddressInUse, "127.0.0.1", 23817, &buf).?);
    try std.testing.expect(startupRefusal(error.AccessDenied, "127.0.0.1", 23817, &buf) == null);
    try std.testing.expect(startupRefusal(error.SystemResources, "127.0.0.1", 23817, &buf) == null);
}

test "bindAddress: localhost is loopback; wildcards stay" {
    const l = try bindAddress("localhost", 12345);
    try std.testing.expect(std.mem.eql(u8, &l.ip4.bytes, &.{ 127, 0, 0, 1 }));
    try std.testing.expectEqual(@as(u16, 12345), l.ip4.port);
    const e = try bindAddress("127.0.0.1", 23817);
    try std.testing.expect(std.mem.eql(u8, &e.ip4.bytes, &.{ 127, 0, 0, 1 }));
    try std.testing.expectEqual(@as(u16, 23817), e.ip4.port);
    const w = try bindAddress("0.0.0.0", 12345);
    try std.testing.expect(std.mem.eql(u8, &w.ip4.bytes, &.{ 0, 0, 0, 0 }));
    try std.testing.expectEqual(@as(u16, 12345), w.ip4.port);
}

test "bindAddress: garbage is refused by name" {
    try expectError(error.InvalidHost, bindAddress("example.com", 80));
    try expectError(error.InvalidHost, bindAddress("999.1.2.3", 80));
    try expectError(error.InvalidHost, bindAddress("1.2.3", 80));
    var buf: [512]u8 = undefined;
    try std.testing.expectEqualStrings("invalid --host 'example.com'", startupRefusal(error.InvalidHost, "example.com", 80, &buf).?);
    try std.testing.expectEqualStrings("invalid --host '999.1.2.3'", startupRefusal(error.InvalidHost, "999.1.2.3", 80, &buf).?);
}

test "chat page URL: a wildcard bind is opened through loopback" {
    const t = std.testing;
    var buf: [64]u8 = undefined;
    try t.expectEqualStrings("http://127.0.0.1:12345/", chatPageUrl(&buf, "127.0.0.1", 12345));
    try t.expectEqualStrings("http://127.0.0.1:8080/", chatPageUrl(&buf, "0.0.0.0", 8080));
    try t.expectEqualStrings("http://localhost:1/", chatPageUrl(&buf, "localhost", 1));
    try t.expectEqualStrings("http://192.168.1.5:18800/", chatPageUrl(&buf, "192.168.1.5", 18800));
}

test "the debug log redacts api_key and key query values and keeps the rest" {
    var buf: [128]u8 = undefined;
    try std.testing.expectEqualStrings("/metrics", redactQueryKeys(&buf, "/metrics"));
    try std.testing.expectEqualStrings("/metrics?api_key=***", redactQueryKeys(&buf, "/metrics?api_key=s3cret"));
    try std.testing.expectEqualStrings("/metrics?api%5Fkey=***", redactQueryKeys(&buf, "/metrics?api%5Fkey=s3cret"));
    try std.testing.expectEqualStrings("/metrics?%6bey=***", redactQueryKeys(&buf, "/metrics?%6bey=s3cret"));
    try std.testing.expectEqualStrings("/m?a=1&%61%70%69%5f%6b%65%79=***&b=2", redactQueryKeys(&buf, "/m?a=1&%61%70%69%5f%6b%65%79=s3cret&b=2"));
    try std.testing.expectEqualStrings("/m?a=1&key=***&b=2", redactQueryKeys(&buf, "/m?a=1&key=abc&b=2"));
    try std.testing.expectEqualStrings("/m?api_key=***&key=***", redactQueryKeys(&buf, "/m?api_key=x&key=y"));
    try std.testing.expectEqualStrings("/m?apikey=1&flag", redactQueryKeys(&buf, "/m?apikey=1&flag"));
    var small_buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("/m?", redactQueryKeys(&small_buf, "/m?" ++ "a=1&a=1&a=1&a=1&a=1&a=1&a=1&a=1&a=1&a=1&a=1&a=1&a=1&a=1&a=1&a=1&a=1&" ++ "key=zzzz"));
    try std.testing.expect(queryNameEql("foo+bar", "foo bar"));
    try std.testing.expect(!queryNameEql("api+key", "api_key"));
    try std.testing.expect(!queryNameEql("api%5", "api_key"));
    try std.testing.expect(!queryNameEql("api%ZZkey", "api_key"));
}

test "an error envelope is the same bytes in every frame and API" {
    const a = testing.allocator;
    const e = ErrorEnvelope.of("429 Too Many Requests", .{ .openai = "rate_limit", .anthropic = "rate_limit_error" }, "slow \"down\"", 429);
    const quoted = "\"slow \\\"down\\\"\"";
    const openai = try e.body(a, .openai);
    defer a.free(openai);
    try testing.expectEqualStrings("{\"error\":{\"message\":" ++ quoted ++ ",\"type\":\"rate_limit\",\"param\":null,\"code\":429}}", openai);
    const anthropic = try e.body(a, .anthropic);
    defer a.free(anthropic);
    try testing.expectEqualStrings("{\"type\":\"error\",\"error\":{\"type\":\"rate_limit_error\",\"message\":" ++ quoted ++ "}}", anthropic);
    const ws = try e.wsFrame(a);
    defer a.free(ws);
    try testing.expectEqualStrings("{\"type\":\"error\",\"status\":429,\"error\":{\"code\":\"rate_limit\",\"message\":" ++ quoted ++ "}}", ws);
    // A sender that names no code writes `null`, and a refusal's Anthropic type is its status class.
    const refused = ErrorEnvelope.refusal(404, "not_found", "gone");
    const bare = try refused.body(a, .openai);
    defer a.free(bare);
    try testing.expectEqualStrings("{\"error\":{\"message\":\"gone\",\"type\":\"not_found\",\"param\":null,\"code\":null}}", bare);
    const class = try refused.body(a, .anthropic);
    defer a.free(class);
    try testing.expectEqualStrings("{\"type\":\"error\",\"error\":{\"type\":\"not_found_error\",\"message\":\"gone\"}}", class);

    const gem = try e.body(a, .gemini);
    defer a.free(gem);
    try testing.expectEqualStrings("{\"error\":{\"code\":429,\"message\":" ++ quoted ++ ",\"status\":\"RESOURCE_EXHAUSTED\"}}", gem);
    const gem_refused = try refused.body(a, .gemini);
    defer a.free(gem_refused);
    try testing.expectEqualStrings("{\"error\":{\"code\":404,\"message\":\"gone\",\"status\":\"NOT_FOUND\"}}", gem_refused);
    const gem_sse = try e.geminiStreamFrame(a);
    defer a.free(gem_sse);
    try testing.expectEqualStrings("data: {\"error\":{\"code\":429,\"message\":" ++ quoted ++ ",\"status\":\"RESOURCE_EXHAUSTED\"}}\n\n", gem_sse);
}

test "apiOfPath and geminiErrorStatus classify Gemini routes and gRPC status codes" {
    try testing.expectEqual(Api.gemini, apiOfPath("/v1beta/models"));
    try testing.expectEqual(Api.gemini, apiOfPath("/v1beta/models/local:generateContent"));
    try testing.expectEqual(Api.gemini, apiOfPath("/v1beta/models/org/repo:streamGenerateContent"));
    try testing.expectEqual(Api.anthropic, apiOfPath("/v1/messages"));
    try testing.expectEqual(Api.anthropic, apiOfPath("/v1/messages/count_tokens"));
    try testing.expectEqual(Api.openai, apiOfPath("/v1/chat/completions"));
    try testing.expectEqual(Api.openai, apiOfPath("/v1/models"));

    try testing.expectEqualStrings("INVALID_ARGUMENT", geminiErrorStatus(400));
    try testing.expectEqualStrings("UNAUTHENTICATED", geminiErrorStatus(401));
    try testing.expectEqualStrings("PERMISSION_DENIED", geminiErrorStatus(403));
    try testing.expectEqualStrings("NOT_FOUND", geminiErrorStatus(404));
    try testing.expectEqualStrings("RESOURCE_EXHAUSTED", geminiErrorStatus(429));
    try testing.expectEqualStrings("UNAVAILABLE", geminiErrorStatus(503));
    try testing.expectEqualStrings("INTERNAL", geminiErrorStatus(500));
    try testing.expectEqualStrings("INVALID_ARGUMENT", geminiErrorStatus(413));
}
