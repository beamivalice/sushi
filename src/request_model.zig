//! Unified RFC-8259 JSON top-level `"model"` key extraction and request-object parsing.
//!
//! Used at HTTP/WebSocket ingress (routing before any model cold-load) and by every JSON-object
//! request handler so `/v1/chat/completions`, `/v1/completions`, `/v1/messages`,
//! `/v1/messages/count_tokens`, `/v1/responses`, `/v1/responses/compact`, `/v1/load-model`, and
//! `/v1/unload-model` agree on:
//! - decoding JSON-escaped keys (`"\u006dodel"`) and escaped string values (`"org\/repo"`,
//!   `"org\u002frepo"`, UTF-16 surrogate pairs);
//! - ignoring nested `"model"` keys inside messages, tools, metadata, or input items;
//! - rejecting duplicate top-level `"model"` keys with a single 400 message before any model load.
//!
//! `extractTopLevelModel` uses `std.json.Scanner` with `skipValue()` for non-`"model"` fields, so
//! large payloads (e.g. multi-megabyte base64 image arrays) are validated and skipped without
//! materializing a full DOM.
const std = @import("std");
const testing = std.testing;

pub const duplicate_model_message = "Duplicate top-level 'model' key in request body";

/// The decoded string value of a unique top-level `"model"` key, or null when absent / non-string.
/// Borrows directly from the request body when unescaped (`owned == false`) and owns a heap slice
/// only when JSON escape decoding was required (`owned == true`).
pub const ModelValue = struct {
    value: ?[]const u8 = null,
    owned: bool = false,

    pub fn deinit(self: *ModelValue, allocator: std.mem.Allocator) void {
        if (self.owned) {
            if (self.value) |v| allocator.free(v);
        }
        self.* = .{};
    }
};

/// Result of scanning a raw request body for its top-level `"model"` key.
pub const ExtractResult = union(enum) {
    /// Body is empty or contains only ASCII JSON whitespace (e.g. bodiless GETs or default unload).
    empty,
    /// Well-formed JSON object with at most one top-level `"model"` key.
    ok: ModelValue,
    /// Well-formed JSON value whose root is not an object (array, string, number, bool, null).
    not_object,
    /// Well-formed JSON object containing two or more top-level `"model"` keys (plain or escaped).
    duplicate_model,
    /// Syntactically invalid JSON (including invalid escapes, unpaired surrogates, or trailing tokens).
    malformed_json,

    pub fn deinit(self: *ExtractResult, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .ok => |*m| m.deinit(allocator),
            else => {},
        }
    }
};

/// A parsed JSON document guaranteed to have a root JSON object.
pub const ParsedObject = struct {
    parsed: std.json.Parsed(std.json.Value),
    object: std.json.ObjectMap,

    pub fn deinit(self: ParsedObject) void {
        self.parsed.deinit();
    }
};

/// Result of full JSON-object parsing for request handlers.
pub const BodyObject = union(enum) {
    ok: ParsedObject,
    invalid_json,
    not_object,
    duplicate_model,
};

const KeyScan = enum {
    object_end,
    model,
    other,
    malformed,
};

fn readObjectKey(scanner: *std.json.Scanner) std.mem.Allocator.Error!KeyScan {
    const next_type = scanner.peekNextTokenType() catch |err| return switch (err) {
        error.BufferUnderrun => unreachable,
        else => .malformed,
    };
    switch (next_type) {
        .object_end => {
            _ = scanner.next() catch |err| return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => .malformed,
            };
            return .object_end;
        },
        .string => {},
        else => return .malformed,
    }

    // Match `"model"` in a 5-byte stack buffer so arbitrary (even huge escaped) keys allocate zero heap memory.
    var key_buf: [5]u8 = undefined;
    var key_len: usize = 0;
    var overflow = false;
    while (true) {
        const tok = scanner.next() catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => .malformed,
        };
        switch (tok) {
            .partial_string => |s| appendKeyChunk(&key_buf, &key_len, &overflow, s),
            .partial_string_escaped_1 => |b| appendKeyChunk(&key_buf, &key_len, &overflow, b[0..]),
            .partial_string_escaped_2 => |b| appendKeyChunk(&key_buf, &key_len, &overflow, b[0..]),
            .partial_string_escaped_3 => |b| appendKeyChunk(&key_buf, &key_len, &overflow, b[0..]),
            .partial_string_escaped_4 => |b| appendKeyChunk(&key_buf, &key_len, &overflow, b[0..]),
            .string => |s| {
                appendKeyChunk(&key_buf, &key_len, &overflow, s);
                return if (!overflow and key_len == 5 and std.mem.eql(u8, key_buf[0..5], "model")) .model else .other;
            },
            else => return .malformed,
        }
    }
}

fn appendKeyChunk(buf: *[5]u8, len: *usize, overflow: *bool, chunk: []const u8) void {
    if (overflow.*) return;
    if (chunk.len > buf.len - len.*) {
        overflow.* = true;
        return;
    }
    @memcpy(buf[len.* .. len.* + chunk.len], chunk);
    len.* += chunk.len;
}

/// Extracts and fully decodes the top-level `"model"` string from `body` using RFC-8259 JSON
/// scanning. Scans the entire top-level object so duplicate `"model"` keys anywhere in the root
/// object (including JSON-escaped key spellings and non-string duplicates) are rejected.
pub fn extractTopLevelModel(allocator: std.mem.Allocator, body: []const u8) std.mem.Allocator.Error!ExtractResult {
    if (std.mem.trim(u8, body, " \t\r\n").len == 0) return .empty;

    var scanner = std.json.Scanner.initCompleteInput(allocator, body);
    defer scanner.deinit();

    const root_type = scanner.peekNextTokenType() catch |err| return switch (err) {
        error.BufferUnderrun => unreachable,
        else => .malformed_json,
    };
    if (root_type != .object_begin) {
        switch (root_type) {
            .object_end, .array_end, .end_of_document => return .malformed_json,
            else => {},
        }
        scanner.skipValue() catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => .malformed_json,
        };
        const end_tok = scanner.next() catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => .malformed_json,
        };
        return if (end_tok == .end_of_document) .not_object else .malformed_json;
    }

    // Consume the opening `{`.
    _ = scanner.next() catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => .malformed_json,
    };

    var seen_model = false;
    var duplicate_model = false;
    var model_val: ModelValue = .{};
    errdefer model_val.deinit(allocator);

    while (true) {
        const key_kind = try readObjectKey(&scanner);
        switch (key_kind) {
            .object_end => break,
            .malformed => {
                model_val.deinit(allocator);
                return .malformed_json;
            },
            .model, .other => {},
        }

        const val_type = scanner.peekNextTokenType() catch |err| switch (err) {
            error.BufferUnderrun => unreachable,
            else => {
                model_val.deinit(allocator);
                return .malformed_json;
            },
        };
        switch (val_type) {
            .object_end, .array_end, .end_of_document => {
                model_val.deinit(allocator);
                return .malformed_json;
            },
            else => {},
        }

        if (key_kind == .model) {
            if (seen_model) {
                duplicate_model = true;
                scanner.skipValue() catch |err| {
                    model_val.deinit(allocator);
                    return switch (err) {
                        error.OutOfMemory => error.OutOfMemory,
                        else => .malformed_json,
                    };
                };
            } else {
                seen_model = true;
                if (val_type == .string) {
                    const vtok = scanner.nextAllocMax(allocator, .alloc_if_needed, body.len) catch |err| {
                        model_val.deinit(allocator);
                        return switch (err) {
                            error.OutOfMemory => error.OutOfMemory,
                            else => .malformed_json,
                        };
                    };
                    switch (vtok) {
                        .string => |s| model_val = .{ .value = s, .owned = false },
                        .allocated_string => |s| model_val = .{ .value = s, .owned = true },
                        else => unreachable,
                    }
                } else {
                    scanner.skipValue() catch |err| {
                        model_val.deinit(allocator);
                        return switch (err) {
                            error.OutOfMemory => error.OutOfMemory,
                            else => .malformed_json,
                        };
                    };
                }
            }
        } else {
            scanner.skipValue() catch |err| {
                model_val.deinit(allocator);
                return switch (err) {
                    error.OutOfMemory => error.OutOfMemory,
                    else => .malformed_json,
                };
            };
        }
    }

    const end_tok = scanner.next() catch |err| {
        model_val.deinit(allocator);
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => .malformed_json,
        };
    };
    if (end_tok != .end_of_document) {
        model_val.deinit(allocator);
        return .malformed_json;
    }
    if (duplicate_model) {
        model_val.deinit(allocator);
        return .duplicate_model;
    }
    return .{ .ok = model_val };
}

/// Parses a JSON request body ONCE into a root object (`std.json.Value.object`) with
/// `.parse_numbers = false` so numbers preserve their exact client spelling (`1.0`, `1e22`)
/// for prompt/tool serialization while scalar validators decode them on demand without a
/// second full-body JSON parse. Distinguishes duplicate top-level `"model"` keys from
/// general syntax/duplicate-field errors and non-object JSON.
pub fn parseBodyObject(allocator: std.mem.Allocator, body: []const u8) std.mem.Allocator.Error!BodyObject {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{ .parse_numbers = false }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.DuplicateField => {
            var res = try extractTopLevelModel(allocator, body);
            defer res.deinit(allocator);
            return if (res == .duplicate_model) .duplicate_model else .invalid_json;
        },
        else => return .invalid_json,
    };
    if (parsed.value != .object) {
        parsed.deinit();
        return .not_object;
    }
    return .{ .ok = .{ .parsed = parsed, .object = parsed.value.object } };
}

test "extractTopLevelModel: normal top-level model, absence, and non-string values" {
    const a = testing.allocator;
    {
        var r = try extractTopLevelModel(a, "{\"model\":\"a/b\",\"messages\":[]}");
        defer r.deinit(a);
        try testing.expect(r == .ok);
        try testing.expectEqualStrings("a/b", r.ok.value.?);
        try testing.expect(!r.ok.owned);
    }
    {
        var r = try extractTopLevelModel(a, "{\"role\":\"model\", \"model\" :\n \"m\"}");
        defer r.deinit(a);
        try testing.expect(r == .ok);
        try testing.expectEqualStrings("m", r.ok.value.?);
    }
    {
        var r = try extractTopLevelModel(a, "{\"model\":\"\"}");
        defer r.deinit(a);
        try testing.expect(r == .ok);
        try testing.expectEqualStrings("", r.ok.value.?);
    }
    for ([_][]const u8{
        "{}",
        "{\"messages\":[]}",
        "{\"model\":null}",
        "{\"model\":123}",
        "{\"model\":true}",
        "{\"model\":[\"a\"]}",
        "{\"model\":{\"model\":\"X\"}}",
    }) |body| {
        var r = try extractTopLevelModel(a, body);
        defer r.deinit(a);
        try testing.expect(r == .ok);
        try testing.expect(r.ok.value == null);
    }
}

test "extractTopLevelModel: decodes JSON-escaped keys and escaped string values" {
    const a = testing.allocator;
    const Case = struct { body: []const u8, want: ?[]const u8 };
    for ([_]Case{
        // Escaped key spellings (lowercase, uppercase hex, full escape).
        .{ .body = "{\"\\u006dodel\":\"org/repo\",\"messages\":[]}", .want = "org/repo" },
        .{ .body = "{\"\\u006Dodel\":\"org/repo\"}", .want = "org/repo" },
        .{ .body = "{\"\\u006d\\u006f\\u0064\\u0065\\u006c\":\"org/repo\"}", .want = "org/repo" },
        // Escaped non-model key (must not false-match `"model"`).
        .{ .body = "{\"\\u006dodel2\":\"wrong\",\"model\":\"right\"}", .want = "right" },
        .{ .body = "{\"\\u006dodel_id\":\"wrong\"}", .want = null },
        // Escaped string values: Swift `\/`, `\u002f`, quotes, backslashes, control chars, UTF-16 surrogates.
        .{ .body = "{\"model\":\"ddalcu\\/gemma-e2b\"}", .want = "ddalcu/gemma-e2b" },
        .{ .body = "{\"model\":\"org\\u002frepo\"}", .want = "org/repo" },
        .{ .body = "{\"model\":\"a\\\"b\\\\c\"}", .want = "a\"b\\c" },
        .{ .body = "{\"model\":\"a\\tb\"}", .want = "a\tb" },
        .{ .body = "{\"model\":\"org/\\ud83c\\udf63\"}", .want = "org/🍣" },
        // Escaped key AND escaped value together.
        .{ .body = "{\"\\u006dodel\":\"Runpod\\/FLUX.2\\u002ddev\"}", .want = "Runpod/FLUX.2-dev" },
    }) |c| {
        var r = try extractTopLevelModel(a, c.body);
        defer r.deinit(a);
        try testing.expect(r == .ok);
        if (c.want) |w| {
            try testing.expectEqualStrings(w, r.ok.value orelse return error.ExpectedModel);
        } else {
            try testing.expect(r.ok.value == null);
        }
    }
}

test "extractTopLevelModel: ignores nested model keys inside messages, tools, metadata, and input" {
    const a = testing.allocator;
    const Case = struct { body: []const u8, want: ?[]const u8 };
    for ([_]Case{
        .{ .body = "{\"metadata\":{\"model\":\"X\"},\"messages\":[]}", .want = null },
        .{ .body = "{\"model\":\"top\",\"metadata\":{\"model\":\"X\"}}", .want = "top" },
        .{ .body = "{\"metadata\":{\"model\":\"X\"},\"model\":\"top\"}", .want = "top" },
        .{ .body = "{\"messages\":[{\"role\":\"user\",\"model\":\"X\"}]}", .want = null },
        .{ .body = "{\"messages\":[{\"role\":\"user\",\"model\":\"X\"}],\"model\":\"top\"}", .want = "top" },
        .{ .body = "{\"input\":[{\"type\":\"message\",\"model\":\"X\"}],\"model\":\"top\"}", .want = "top" },
        .{ .body = "{\"tools\":[{\"parameters\":{\"properties\":{\"model\":{\"type\":\"string\"}}}}]}", .want = null },
        .{ .body = "{\"tools\":[{\"parameters\":{\"properties\":{\"model\":{\"type\":\"string\"}}}}],\"model\":\"top\"}", .want = "top" },
        .{ .body = "{\"messages\":[{\"content\":\"{\\\"model\\\":\\\"X\\\"}\"}]}", .want = null },
        .{ .body = "{\"content\":\"a, \\\"model\\\": \\\"X\\\"\",\"model\":\"top\"}", .want = "top" },
        .{ .body = "{\"a\":\"}\",\"model\":\"top\"}", .want = "top" },
        .{ .body = "{\"a\":\"\\\\\",\"model\":\"top\"}", .want = "top" },
        .{ .body = "{\"stream\":true,\"n\":-1.5e3,\"x\":null,\"model\":\"top\"}", .want = "top" },
        .{ .body = " {\n \"a\" : [1, [2, \"]\"]] ,\n \"model\" : \"top\" }", .want = "top" },
        // Deeply nested escaped `"model"` keys do not affect top-level detection.
        .{ .body = "{\"messages\":[{\"\\u006dodel\":\"nested\"}]}", .want = null },
    }) |c| {
        var r = try extractTopLevelModel(a, c.body);
        defer r.deinit(a);
        try testing.expect(r == .ok);
        if (c.want) |w| {
            try testing.expectEqualStrings(w, r.ok.value orelse return error.ExpectedModel);
        } else {
            try testing.expect(r.ok.value == null);
        }
    }
}

test "extractTopLevelModel and parseBodyObject: reject duplicate top-level model keys" {
    const a = testing.allocator;
    const duplicates = [_][]const u8{
        "{\"model\":\"a\",\"model\":\"b\"}",
        "{\"model\":\"a\",\"model\":\"a\"}",
        "{\"model\":\"a\",\"messages\":[],\"model\":\"b\"}",
        "{\"\\u006dodel\":\"a\",\"model\":\"b\"}",
        "{\"model\":\"a\",\"\\u006dodel\":\"b\"}",
        "{\"\\u006dodel\":\"a\",\"\\u006dodel\":\"b\"}",
        "{\"model\":\"a\\/b\",\"model\":\"c\"}",
        "{\"model\":\"a\",\"model\":null}",
        "{\"model\":null,\"model\":\"a\"}",
        "{\"model\":123,\"model\":\"a\"}",
        "{\"model\":\"a\",\"model\":{}}",
        "{\"model\":null,\"model\":null}",
        "{\"messages\":[{\"k\":1,\"k\":2}],\"model\":\"a\",\"model\":\"b\"}",
    };
    for (duplicates) |body| {
        var r = try extractTopLevelModel(a, body);
        defer r.deinit(a);
        try testing.expectEqual(ExtractResult.duplicate_model, r);

        const parsed = try parseBodyObject(a, body);
        switch (parsed) {
            .duplicate_model => {},
            .ok => |p| {
                p.deinit();
                return error.ExpectedDuplicateModel;
            },
            else => return error.ExpectedDuplicateModel,
        }
    }
}

test "extractTopLevelModel and parseBodyObject: empty, non-object, malformed JSON, and non-model duplicates" {
    const a = testing.allocator;
    for ([_][]const u8{ "", "   ", "\r\n\t " }) |body| {
        var r = try extractTopLevelModel(a, body);
        defer r.deinit(a);
        try testing.expectEqual(ExtractResult.empty, r);

        const p = try parseBodyObject(a, body);
        try testing.expect(p == .invalid_json);
    }

    for ([_][]const u8{ "[{\"model\":\"X\"}]", "42", "\"model\"", "true", "false", "null" }) |body| {
        var r = try extractTopLevelModel(a, body);
        defer r.deinit(a);
        try testing.expectEqual(ExtractResult.not_object, r);

        const p = try parseBodyObject(a, body);
        try testing.expect(p == .not_object);
    }

    for ([_][]const u8{
        "not json",
        "{",
        "{\"a\":",
        "{\"a\":{\"model\":\"X\"",
        "{\"model\":\"a\"",
        "{\"model\":\"a\",}",
        "{\"model\":\"a\"} trailing",
        "{\"model\":\"\\q\"}",
        "{\"model\":\"\\uD800\"}",
        "{\"model\":\"a\",\"model\":",
        "{\"model\":\"a\",\"broken\":}",
        "[1, 2",
        "42 trailing",
    }) |body| {
        var r = try extractTopLevelModel(a, body);
        defer r.deinit(a);
        try testing.expectEqual(ExtractResult.malformed_json, r);

        const p = try parseBodyObject(a, body);
        try testing.expect(p == .invalid_json);
    }

    // Duplicate non-model keys or nested duplicate `"model"` keys are invalid JSON, NOT duplicate top-level `"model"`.
    for ([_][]const u8{
        "{\"stream\":true,\"stream\":false,\"model\":\"top\"}",
        "{\"messages\":[{\"model\":\"a\",\"model\":\"b\"}],\"model\":\"top\"}",
    }) |body| {
        var r = try extractTopLevelModel(a, body);
        defer r.deinit(a);
        try testing.expect(r == .ok);
        try testing.expectEqualStrings("top", r.ok.value.?);

        const p = try parseBodyObject(a, body);
        try testing.expect(p == .invalid_json);
    }
}

test "extractTopLevelModel: zero leaks under allocation failure" {
    const body = "{\"nested\":{\"a\":[1,{\"b\":true}]},\"\\u006dodel\":\"org\\/repo\\u002dv1\",\"tail\":[1,2,3]}";
    const check = struct {
        fn run(allocator: std.mem.Allocator) !void {
            var r = try extractTopLevelModel(allocator, body);
            defer r.deinit(allocator);
            try testing.expect(r == .ok);
            try testing.expectEqualStrings("org/repo-v1", r.ok.value.?);
        }
    }.run;
    try testing.checkAllAllocationFailures(testing.allocator, check, .{});
}
