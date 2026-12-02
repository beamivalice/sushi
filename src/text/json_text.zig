//! The single JSON string escaper and text helpers across the engine and HTTP surfaces:
//! `{f}` formatting (`Str` / `write`), buffer-append (`appendJsonString`), unquoted
//! escaping (`innerAlloc`), and model-output escaping (`jsonEscape` / `jsonEscapeOrEmpty`,
//! stripping internal reply tag leads via `reply_tags.withoutLead`).
const std = @import("std");
const utf8_seq = @import("utf8_seq.zig");
const reply_tags = @import("../reply_tags.zig");

/// `{f}` writes `s` quoted and escaped; invalid UTF-8 sequences become U+FFFD and
/// every control byte < 0x20 is escaped.
pub const Str = struct {
    s: []const u8,

    pub fn format(self: Str, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try write(w, self.s);
    }
};

/// THE single core JSON string escaper: wraps `s` in quotes, escapes `"`, `\`, `\n`, `\r`, `\t`,
/// and all other control bytes < 0x20 as `\u00xx`, passes valid UTF-8 through verbatim, and
/// replaces ill-formed UTF-8 subparts with U+FFFD.
pub fn write(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    try w.writeByte('"');
    var i: usize = 0;
    while (i < s.len) {
        const c = s[i];
        if (c >= 0x80) {
            // A strict JSON parser rejects ill-formed UTF-8 like a raw control byte.
            const seq = utf8_seq.utf8Next(s, i);
            try w.writeAll(if (seq.valid) s[i..seq.end] else "\u{FFFD}");
            i = seq.end;
            continue;
        }
        i += 1;
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            // Every other control char (e.g. ESC from ANSI codes in tool
            // results) must be \u-escaped: a strict JSON parser rejects raw
            // control bytes.
            0...8, 0x0B, 0x0C, 0x0E...0x1F => {
                var esc: [6]u8 = undefined;
                const n = std.fmt.bufPrint(&esc, "\\u{x:0>4}", .{c}) catch unreachable;
                try w.writeAll(n);
            },
            else => try w.writeByte(c),
        }
    }
    try w.writeByte('"');
}

/// `value` as JSON text appended to `buf`: a number keeps its digits as the parser read them (`std.json.Stringify`),
/// the one writer for a request's JSON that is read again later.
pub fn appendValue(allocator: std.mem.Allocator, buf: *std.ArrayList(u8), value: std.json.Value) std.mem.Allocator.Error!void {
    const text = try std.json.Stringify.valueAlloc(allocator, value, .{});
    defer allocator.free(text);
    try buf.appendSlice(allocator, text);
}

/// A tool call's `arguments` as the text a message carries: a string as sent, an object as its JSON, anything else
/// `{}`. `owned` is set when `text` was allocated here.
pub const CallArguments = struct { text: []const u8, owned: bool };

pub fn callArguments(allocator: std.mem.Allocator, value: ?std.json.Value) std.mem.Allocator.Error!CallArguments {
    switch (value orelse return .{ .text = "{}", .owned = false }) {
        .string => |s| return .{ .text = s, .owned = false },
        .object => |o| {
            var buf: std.ArrayList(u8) = .empty;
            errdefer buf.deinit(allocator);
            try appendValue(allocator, &buf, .{ .object = o });
            return .{ .text = try buf.toOwnedSlice(allocator), .owned = true };
        },
        else => return .{ .text = "{}", .owned = false },
    }
}

/// The escaped content without its outer quotes, for a format string that supplies them. Caller frees.
pub fn innerAlloc(allocator: std.mem.Allocator, s: []const u8) std.mem.Allocator.Error![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    write(&out.writer, s) catch return error.OutOfMemory;
    return allocator.dupe(u8, out.written()[1 .. out.written().len - 1]);
}

/// Append `s` as a quoted, escaped JSON string to `buf`.
pub fn appendJsonString(allocator: std.mem.Allocator, buf: *std.ArrayList(u8), s: []const u8) std.mem.Allocator.Error!void {
    var out: std.Io.Writer.Allocating = .fromArrayList(allocator, buf);
    errdefer buf.* = out.toArrayList();
    write(&out.writer, s) catch return error.OutOfMemory;
    buf.* = out.toArrayList();
}

/// THE JSON string escaper for every response body. Strips any internal reply tag lead
/// (`reply_tags.withoutLead`), sanitizes ill-formed UTF-8 (one U+FFFD per invalid sequence),
/// and escapes quotes, backslashes, and control bytes < 0x20.
pub fn jsonEscape(allocator: std.mem.Allocator, generated: []const u8) std.mem.Allocator.Error![]const u8 {
    const bare = try reply_tags.withoutLead(allocator, generated);
    defer if (bare) |b| allocator.free(b);
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    write(&out.writer, bare orelse generated) catch return error.OutOfMemory;
    return out.toOwnedSlice();
}

pub const EscapedText = struct { slice: []const u8, owned: bool };

pub fn jsonEscapeOrEmpty(allocator: std.mem.Allocator, text: []const u8) EscapedText {
    const s = jsonEscape(allocator, text) catch return .{ .slice = "\"\"", .owned = false };
    return .{ .slice = s, .owned = true };
}

const testing = std.testing;

fn quoted(s: []const u8) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    errdefer out.deinit();
    try out.writer.print("{f}", .{Str{ .s = s }});
    return out.toOwnedSlice();
}

test "json text: a quote, a backslash and a control character are escaped and the string parses back" {
    const input = "a\"b\\c\x01d\n";
    const text = try quoted(input);
    defer testing.allocator.free(text);
    const parsed = try std.json.parseFromSlice([]const u8, testing.allocator, text, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings(input, parsed.value);
}

test "json text: invalid UTF-8 becomes U+FFFD per bad byte and valid multibyte text passes" {
    const text = try quoted("é\xff\xc3x");
    defer testing.allocator.free(text);
    const parsed = try std.json.parseFromSlice([]const u8, testing.allocator, text, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("é\u{FFFD}\u{FFFD}x", parsed.value);
}

test "json text: the unquoted form drops only the quotes" {
    const inner = try innerAlloc(testing.allocator, "a\"b");
    defer testing.allocator.free(inner);
    try testing.expectEqualStrings("a\\\"b", inner);
}

fn numberValue(v: std.json.Value) !f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        .number_string => |s| try std.fmt.parseFloat(f64, s),
        else => error.NotANumber,
    };
}

test "json text: a re-serialized request value keeps every number's value" {
    const a = testing.allocator;
    const body = "{\"big\":1e40,\"one\":1.0,\"tiny\":-1e-30,\"huge_int\":12345678901234567890,\"pi\":3.141592653589793}";
    var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try appendValue(a, &buf, parsed.value);
    var back = try std.json.parseFromSlice(std.json.Value, a, buf.items, .{});
    defer back.deinit();
    const o = back.value.object;
    try testing.expectEqual(@as(f64, 1e40), try numberValue(o.get("big").?));
    try testing.expectEqual(@as(f64, 1.0), try numberValue(o.get("one").?));
    try testing.expectEqual(@as(f64, -1e-30), try numberValue(o.get("tiny").?));
    try testing.expectEqual(@as(f64, 12345678901234567890.0), try numberValue(o.get("huge_int").?));
    try testing.expectEqual(@as(f64, 3.141592653589793), try numberValue(o.get("pi").?));
}

test "json text: call arguments sent as a JSON object are the object's text, a string is as sent, anything else is {}" {
    const a = testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"o\":{\"x\":1.50},\"s\":\"{\\\"y\\\":2}\",\"n\":5,\"z\":null}", .{});
    defer parsed.deinit();
    const o = parsed.value.object;
    const obj = try callArguments(a, o.get("o"));
    defer if (obj.owned) a.free(obj.text);
    try testing.expectEqualStrings("{\"x\":1.5}", obj.text);
    try testing.expect(obj.owned);
    const str = try callArguments(a, o.get("s"));
    try testing.expectEqualStrings("{\"y\":2}", str.text);
    try testing.expect(!str.owned);
    for ([_]?std.json.Value{ o.get("n"), o.get("z"), null }) |other| {
        const c = try callArguments(a, other);
        try testing.expectEqualStrings("{}", c.text);
    }
}

test "appendJsonString escapes special chars" {
    const allocator = testing.allocator;
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);

    try appendJsonString(allocator, &buf, "hello \"world\"\nnew\\line");
    try testing.expectEqualStrings("\"hello \\\"world\\\"\\nnew\\\\line\"", buf.items);
}

test "appendJsonString empty string" {
    const allocator = testing.allocator;
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);

    try appendJsonString(allocator, &buf, "");
    try testing.expectEqualStrings("\"\"", buf.items);
}

test "appendJsonString escapes ALL control characters (2026-06-11 ESC-byte regression)" {
    // Live failure: a tool result carrying raw ANSI terminal codes (ESC = 0x1B
    // from `\x1b[?25l`) passed through unescaped, the C++ template engine of the
    // time rejected the messages JSON, and the prompt silently fell
    // back to the wrong-format fallbackFormatChat — gemma-4-31b then
    // hallucinated entire conversations. JSON strings must escape EVERY
    // control char < 0x20, not just \n \r \t.
    const allocator = testing.allocator;

    var input: [0x20]u8 = undefined;
    for (&input, 0..) |*c, i| c.* = @intCast(i);

    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);
    try appendJsonString(allocator, &buf, &input);

    // No raw control byte may survive in the serialized form.
    for (buf.items) |c| {
        try testing.expect(c >= 0x20);
    }

    // And the result must round-trip through a strict JSON parser byte-exact.
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, buf.items, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings(&input, parsed.value.string);
}

test "appendJsonString: invalid UTF-8 becomes U+FFFD, valid multibyte is byte-exact" {
    // Bar: the escaper's output is always well-formed UTF-8 (a strict JSON
    // parser rejects anything else), and every valid sequence survives unchanged.
    const allocator = testing.allocator;
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);
    try appendJsonString(allocator, &buf, "\xff\xfe\x80 binary");
    try testing.expect(std.unicode.utf8ValidateSlice(buf.items));
    try testing.expectEqualStrings("\"\u{FFFD}\u{FFFD}\u{FFFD} binary\"", buf.items);

    buf.clearRetainingCapacity();
    const valid = "héllo \u{4e2d}\u{6587} \u{1F600} ok";
    try appendJsonString(allocator, &buf, valid);
    try testing.expectEqualStrings("\"" ++ valid ++ "\"", buf.items);

    // A truncated multibyte sequence at end-of-input is one replacement.
    buf.clearRetainingCapacity();
    try appendJsonString(allocator, &buf, "a\xe4\xb8");
    try testing.expectEqualStrings("\"a\u{FFFD}\"", buf.items);
}

test "jsonEscape basic, special, control, empty, and UTF-8 parity with appendJsonString" {
    const allocator = testing.allocator;
    const basic = try jsonEscape(allocator, "hello");
    defer allocator.free(basic);
    try testing.expectEqualStrings("\"hello\"", basic);

    const special = try jsonEscape(allocator, "line1\nline2\t\"quoted\"\\back");
    defer allocator.free(special);
    try testing.expectEqualStrings("\"line1\\nline2\\t\\\"quoted\\\"\\\\back\"", special);

    const ctrl = try jsonEscape(allocator, &[_]u8{ 0x01, 0x02 });
    defer allocator.free(ctrl);
    try testing.expectEqualStrings("\"\\u0001\\u0002\"", ctrl);

    const empty = try jsonEscape(allocator, "");
    defer allocator.free(empty);
    try testing.expectEqualStrings("\"\"", empty);

    const good = try jsonEscape(allocator, "héllo \u{1F600}");
    defer allocator.free(good);
    try testing.expectEqualStrings("\"héllo \u{1F600}\"", good);

    for ([_][]const u8{
        "near\xe8\x91\xe4\xb8\x89 in",
        "\xff\xfe",
        "tail\xf0\x9f",
    }) |bad| {
        const escaped = try jsonEscape(allocator, bad);
        defer allocator.free(escaped);
        try testing.expect(std.unicode.utf8ValidateSlice(escaped));
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(allocator);
        try appendJsonString(allocator, &buf, bad);
        try testing.expectEqualStrings(buf.items, escaped);
    }
}

test "jsonEscapeOrEmpty: escaping an empty string is OWNED and OOM falls back to static" {
    const a = testing.allocator;
    const empty = jsonEscapeOrEmpty(a, "");
    try testing.expect(empty.owned);
    try testing.expectEqualStrings("\"\"", empty.slice);
    a.free(empty.slice);

    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    const oom = jsonEscapeOrEmpty(failing.allocator(), "anything");
    try testing.expect(!oom.owned);
    try testing.expectEqualStrings("\"\"", oom.slice);
}
