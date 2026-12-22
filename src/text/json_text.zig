//! The single JSON string escaper and text helpers across the engine and HTTP surfaces:
//! `{f}` formatting (`Str` / `write`), buffer-append (`appendJsonString`), unquoted
//! escaping (`innerAlloc`), and model-output escaping (`jsonEscape` / `jsonEscapeOrEmpty`,
//! stripping internal reply tag leads via `reply_tags.withoutLead`).
const std = @import("std");
const builtin = @import("builtin");
const utf8_seq = @import("utf8_seq.zig");
const reply_lead = @import("tag_lead.zig");

/// `{f}` writes `s` quoted and escaped; invalid UTF-8 sequences become U+FFFD and
/// every control byte < 0x20 is escaped.
pub const Str = struct {
    s: []const u8,

    pub fn format(self: Str, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try write(w, self.s);
    }
};

inline fn write2(w: *std.Io.Writer, a: u8, b: u8) std.Io.Writer.Error!void {
    if (w.buffer.len - w.end >= 2) {
        @branchHint(.likely);
        w.buffer[w.end] = a;
        w.buffer[w.end + 1] = b;
        w.end += 2;
        return;
    }
    const buf = [2]u8{ a, b };
    try w.writeAll(&buf);
}

inline fn emitAsciiEscape(w: *std.Io.Writer, c: u8) std.Io.Writer.Error!void {
    const b: u8 = switch (c) {
        '"' => '"',
        '\\' => '\\',
        '\n' => 'n',
        '\r' => 'r',
        '\t' => 't',
        // Every other control char (e.g. ESC from ANSI codes in tool
        // results) must be \u-escaped: a strict JSON parser rejects raw
        // control bytes.
        0...8, 0x0B, 0x0C, 0x0E...0x1F => {
            @branchHint(.unlikely);
            const hex = "0123456789abcdef";
            const esc6 = [6]u8{ '\\', 'u', '0', '0', hex[c >> 4], hex[c & 0x0F] };
            return w.writeAll(&esc6);
        },
        else => unreachable,
    };
    try write2(w, '\\', b);
}

inline fn flushRun(w: *std.Io.Writer, slice: []const u8) std.Io.Writer.Error!void {
    if (slice.len == 0) return;
    if (slice.len == 1) return w.writeByte(slice[0]);
    try w.writeAll(slice);
}

fn writeInner(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    const V16 = @Vector(16, u8);
    const I16 = @Vector(16, i8);
    const B16 = @Vector(16, bool);
    const all_true: B16 = @splat(true);

    var run_start: usize = 0;
    var i: usize = 0;

    while (i + 16 <= s.len) {
        const v: V16 = s[i..][0..16].*;
        // Signed i8 < 0x20 matches both 0x00..0x1F (0..31) and 0x80..0xFF (-128..-1) in one compare.
        const need_esc: B16 = @select(
            bool,
            @as(I16, @bitCast(v)) < @as(I16, @splat(0x20)),
            all_true,
            @select(bool, v == @as(V16, @splat('"')), all_true, v == @as(V16, @splat('\\'))),
        );
        if (!@reduce(.Or, need_esc)) {
            i += 16;
            continue;
        }
        const raw_mask: u16 = @bitCast(need_esc);
        var mask: u16 = if (comptime builtin.cpu.arch.endian() == .big) @bitReverse(raw_mask) else raw_mask;
        const base = i;
        while (mask != 0) {
            const lane: usize = @ctz(mask);
            const pos = base + lane;
            const c = s[pos];
            if (c >= 0x80) {
                // A strict JSON parser rejects ill-formed UTF-8 like a raw control byte.
                const seq = utf8_seq.utf8Next(s, pos);
                if (!seq.valid) {
                    @branchHint(.unlikely);
                    try flushRun(w, s[run_start..pos]);
                    try w.writeAll("\u{FFFD}");
                    run_start = seq.end;
                }
                const skip = seq.end - base;
                if (skip >= 16) {
                    i = seq.end;
                    break;
                }
                mask &= ~((@as(u16, 1) << @intCast(skip)) - 1);
            } else {
                try flushRun(w, s[run_start..pos]);
                try emitAsciiEscape(w, c);
                run_start = pos + 1;
                mask &= mask - 1;
            }
        } else {
            i = base + 16;
        }
    }

    while (i < s.len) {
        const c = s[i];
        if (c >= 0x80) {
            const seq = utf8_seq.utf8Next(s, i);
            if (!seq.valid) {
                @branchHint(.unlikely);
                try flushRun(w, s[run_start..i]);
                try w.writeAll("\u{FFFD}");
                run_start = seq.end;
            }
            i = seq.end;
        } else if (c < 0x20 or c == '"' or c == '\\') {
            @branchHint(.unlikely);
            try flushRun(w, s[run_start..i]);
            try emitAsciiEscape(w, c);
            i += 1;
            run_start = i;
        } else {
            i += 1;
        }
    }

    try flushRun(w, s[run_start..]);
}

/// THE single core JSON string escaper: wraps `s` in quotes, escapes `"`, `\`, `\n`, `\r`, `\t`,
/// and all other control bytes < 0x20 as `\u00xx`, passes valid UTF-8 through verbatim, and
/// replaces ill-formed UTF-8 subparts with U+FFFD.
pub fn write(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    try w.writeByte('"');
    try writeInner(w, s);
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
    var out: std.Io.Writer.Allocating = try .initCapacity(allocator, s.len);
    errdefer out.deinit();
    writeInner(&out.writer, s) catch return error.OutOfMemory;
    return out.toOwnedSlice();
}

/// Append `s` as a quoted, escaped JSON string to `buf`.
pub fn appendJsonString(allocator: std.mem.Allocator, buf: *std.ArrayList(u8), s: []const u8) std.mem.Allocator.Error!void {
    try buf.ensureUnusedCapacity(allocator, std.math.add(usize, s.len, 2) catch return error.OutOfMemory);
    var out: std.Io.Writer.Allocating = .fromArrayList(allocator, buf);
    errdefer buf.* = out.toArrayList();
    write(&out.writer, s) catch return error.OutOfMemory;
    buf.* = out.toArrayList();
}

/// Direct-writer counterpart to `jsonEscape`: strips any internal reply tag lead
/// (`reply_tags.withoutLead`), sanitizes ill-formed UTF-8, and writes `generated`
/// quoted and JSON-escaped directly into `w` with no intermediate escape buffer.
/// Zero allocations when `generated` has no tag lead; falls back to `allocator` only
/// for stripped payloads larger than the 512 B stack scratch buffer.
pub fn writeGenerated(
    w: *std.Io.Writer,
    allocator: std.mem.Allocator,
    generated: []const u8,
) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
    if (!reply_lead.hasLead(generated)) return write(w, generated);
    var stack_buf: [512]u8 = undefined;
    var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, allocator);
    const scratch = bfa.allocator();
    const bare = (try reply_lead.withoutLead(scratch, generated)).?;
    defer scratch.free(bare);
    try write(w, bare);
}

/// THE JSON string escaper for every response body. Strips any internal reply tag lead
/// (`reply_tags.withoutLead`), sanitizes ill-formed UTF-8 (one U+FFFD per invalid sequence),
/// and escapes quotes, backslashes, and control bytes < 0x20.
pub fn jsonEscape(allocator: std.mem.Allocator, generated: []const u8) std.mem.Allocator.Error![]const u8 {
    const bare = try reply_lead.withoutLead(allocator, generated);
    defer if (bare) |b| allocator.free(b);
    const src = bare orelse generated;
    var out: std.Io.Writer.Allocating = try .initCapacity(allocator, std.math.add(usize, src.len, 2) catch return error.OutOfMemory);
    errdefer out.deinit();
    write(&out.writer, src) catch return error.OutOfMemory;
    return out.toOwnedSlice();
}

pub const EscapedText = struct { slice: []const u8, owned: bool };

pub fn jsonEscapeOrEmpty(allocator: std.mem.Allocator, text: []const u8) EscapedText {
    const s = jsonEscape(allocator, text) catch return .{ .slice = "\"\"", .owned = false };
    return .{ .slice = s, .owned = true };
}

/// Copies every slice in `parts` directly into `w`'s buffer in one pass when space permits,
/// falling back to `writeAll` so fixed, streaming, allocating, and unbuffered writers all work.
pub inline fn writeParts(w: *std.Io.Writer, parts: anytype) std.Io.Writer.Error!void {
    var total: usize = 0;
    inline for (parts) |part| total += part.len;
    if (w.buffer.len - w.end >= total) {
        @branchHint(.likely);
        var pos = w.end;
        inline for (parts) |part| {
            @memcpy(w.buffer[pos..][0..part.len], part);
            pos += part.len;
        }
        w.end = pos;
        return;
    }
    inline for (parts) |part| try w.writeAll(part);
}

/// Zero-allocation streaming RFC 8259 JSON writer over any `*std.Io.Writer`.
/// Tracks nested object/array comma state in a 64-level bitmask without per-field heap allocations.
pub const JsonWriter = struct {
    w: *std.Io.Writer,
    has_item: u64 = 0,
    depth: u8 = 0,
    expect_value: bool = false,

    pub const max_depth: u8 = 63;

    pub fn init(w: *std.Io.Writer) JsonWriter {
        return .{ .w = w };
    }

    inline fn bit(self: *const JsonWriter) u64 {
        return @as(u64, 1) << @intCast(self.depth);
    }

    inline fn commaIfNeeded(self: *JsonWriter) std.Io.Writer.Error!void {
        if (self.expect_value) {
            self.expect_value = false;
            return;
        }
        const b = self.bit();
        if ((self.has_item & b) != 0) {
            try self.w.writeByte(',');
        } else {
            self.has_item |= b;
        }
    }

    inline fn writeKey(self: *JsonWriter, name: []const u8) std.Io.Writer.Error!void {
        std.debug.assert(!self.expect_value);
        const b = self.bit();
        if ((self.has_item & b) != 0) {
            try writeParts(self.w, .{ ",\"", name, "\":" });
        } else {
            try writeParts(self.w, .{ "\"", name, "\":" });
            self.has_item |= b;
        }
    }

    inline fn writeFiniteFloat(w: *std.Io.Writer, val: anytype) std.Io.Writer.Error!void {
        const T = @TypeOf(val);
        const f: f64 = switch (@typeInfo(T)) {
            .float => @floatCast(val),
            .comptime_float => val,
            else => @compileError("JsonWriter float methods require a float value"),
        };
        if (!std.math.isFinite(f)) return w.writeAll("null");
        try w.print("{d}", .{val});
    }

    pub fn beginObject(self: *JsonWriter) std.Io.Writer.Error!void {
        if (self.depth >= max_depth) return error.WriteFailed;
        try self.commaIfNeeded();
        try self.w.writeByte('{');
        self.depth += 1;
        self.has_item &= ~self.bit();
    }

    pub fn endObject(self: *JsonWriter) std.Io.Writer.Error!void {
        if (self.depth == 0) return error.WriteFailed;
        self.expect_value = false;
        self.has_item &= ~self.bit();
        self.depth -= 1;
        try self.w.writeByte('}');
    }

    pub fn beginArray(self: *JsonWriter) std.Io.Writer.Error!void {
        if (self.depth >= max_depth) return error.WriteFailed;
        try self.commaIfNeeded();
        try self.w.writeByte('[');
        self.depth += 1;
        self.has_item &= ~self.bit();
    }

    pub fn endArray(self: *JsonWriter) std.Io.Writer.Error!void {
        if (self.depth == 0) return error.WriteFailed;
        self.expect_value = false;
        self.has_item &= ~self.bit();
        self.depth -= 1;
        try self.w.writeByte(']');
    }

    /// Writes `"name":` (with a leading comma after the first field) for a static/JSON-safe key,
    /// arming the next value emitter (`beginObject`, `beginArray`, `elem*`) without a duplicate comma.
    pub fn key(self: *JsonWriter, name: []const u8) std.Io.Writer.Error!void {
        try self.writeKey(name);
        self.expect_value = true;
    }

    /// Completes a manual raw value written directly to `self.w` after `key(...)`.
    pub fn markValueWritten(self: *JsonWriter) void {
        self.expect_value = false;
    }

    /// Writes an arbitrary RFC 8259 escaped key followed by `:`, arming the next value emitter.
    pub fn keyEscaped(self: *JsonWriter, name: []const u8) std.Io.Writer.Error!void {
        std.debug.assert(!self.expect_value);
        try self.commaIfNeeded();
        try write(self.w, name);
        try self.w.writeByte(':');
        self.expect_value = true;
    }

    pub fn beginObjectField(self: *JsonWriter, name: []const u8) std.Io.Writer.Error!void {
        if (self.depth >= max_depth) return error.WriteFailed;
        try self.writeKey(name);
        try self.w.writeByte('{');
        self.depth += 1;
        self.has_item &= ~self.bit();
    }

    pub fn beginArrayField(self: *JsonWriter, name: []const u8) std.Io.Writer.Error!void {
        if (self.depth >= max_depth) return error.WriteFailed;
        try self.writeKey(name);
        try self.w.writeByte('[');
        self.depth += 1;
        self.has_item &= ~self.bit();
    }

    pub fn fieldStr(self: *JsonWriter, name: []const u8, val: []const u8) std.Io.Writer.Error!void {
        try self.writeKey(name);
        try write(self.w, val);
    }

    /// Writes a string field whose value is already inner-escaped without quotes (e.g. `innerAlloc`).
    pub fn fieldInnerEscaped(self: *JsonWriter, name: []const u8, inner: []const u8) std.Io.Writer.Error!void {
        try self.writeKey(name);
        try writeParts(self.w, .{ "\"", inner, "\"" });
    }

    pub fn fieldOptStr(self: *JsonWriter, name: []const u8, val: ?[]const u8) std.Io.Writer.Error!void {
        try self.writeKey(name);
        if (val) |s| try write(self.w, s) else try self.w.writeAll("null");
    }

    /// Writes a model-generated string field (strips internal reply tag leads via `writeGenerated`).
    pub fn fieldGenerated(self: *JsonWriter, name: []const u8, scratch: std.mem.Allocator, val: []const u8) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
        try self.writeKey(name);
        try writeGenerated(self.w, scratch, val);
    }

    pub fn fieldOptGenerated(self: *JsonWriter, name: []const u8, scratch: std.mem.Allocator, val: ?[]const u8) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
        try self.writeKey(name);
        if (val) |s| try writeGenerated(self.w, scratch, s) else try self.w.writeAll("null");
    }

    pub fn fieldInt(self: *JsonWriter, name: []const u8, val: anytype) std.Io.Writer.Error!void {
        try self.writeKey(name);
        try self.w.print("{d}", .{val});
    }

    pub fn fieldOptInt(self: *JsonWriter, name: []const u8, val: anytype) std.Io.Writer.Error!void {
        try self.writeKey(name);
        if (val) |v| try self.w.print("{d}", .{v}) else try self.w.writeAll("null");
    }

    /// Writes a finite float field, or JSON `null` when `val` is `NaN`/`Inf` (RFC 8259 compliant).
    pub fn fieldFloat(self: *JsonWriter, name: []const u8, val: anytype) std.Io.Writer.Error!void {
        try self.writeKey(name);
        try writeFiniteFloat(self.w, val);
    }

    pub fn fieldBool(self: *JsonWriter, name: []const u8, val: bool) std.Io.Writer.Error!void {
        try self.writeKey(name);
        try self.w.writeAll(if (val) "true" else "false");
    }

    pub fn fieldNull(self: *JsonWriter, name: []const u8) std.Io.Writer.Error!void {
        try self.writeKey(name);
        try self.w.writeAll("null");
    }

    /// Writes a pre-serialized JSON fragment (`{...}`, `[...]`, `"..."`, `null`, etc.) verbatim.
    pub fn fieldRaw(self: *JsonWriter, name: []const u8, raw_json: []const u8) std.Io.Writer.Error!void {
        try self.writeKey(name);
        try self.w.writeAll(raw_json);
    }

    /// Writes a formatted raw JSON token (e.g. fixed-point `{d}.{d}`) unquoted.
    pub fn fieldPrintRaw(self: *JsonWriter, name: []const u8, comptime fmt: []const u8, args: anytype) std.Io.Writer.Error!void {
        try self.writeKey(name);
        try self.w.print(fmt, args);
    }

    /// Writes a formatted string field (e.g. `"chatcmpl-{d}"`) where `fmt`/`args` produce JSON-safe ASCII.
    pub fn fieldPrintStr(self: *JsonWriter, name: []const u8, comptime fmt: []const u8, args: anytype) std.Io.Writer.Error!void {
        try self.writeKey(name);
        try self.w.writeByte('"');
        try self.w.print(fmt, args);
        try self.w.writeByte('"');
    }

    /// Writes any Zig value via `std.json.Stringify.value` directly into the underlying writer.
    pub fn fieldValue(self: *JsonWriter, name: []const u8, val: anytype) std.Io.Writer.Error!void {
        try self.writeKey(name);
        try std.json.Stringify.value(val, .{}, self.w);
    }

    /// Appends a pre-formatted `,"k":v` tail fragment verbatim (no-op when empty).
    pub fn rawTail(self: *JsonWriter, comma_prefixed_raw: []const u8) std.Io.Writer.Error!void {
        if (comma_prefixed_raw.len == 0) return;
        try self.w.writeAll(comma_prefixed_raw);
        self.has_item |= self.bit();
    }

    pub fn elemStr(self: *JsonWriter, val: []const u8) std.Io.Writer.Error!void {
        try self.commaIfNeeded();
        try write(self.w, val);
    }

    pub fn elemRaw(self: *JsonWriter, raw_json: []const u8) std.Io.Writer.Error!void {
        try self.commaIfNeeded();
        try self.w.writeAll(raw_json);
    }

    pub fn elemInt(self: *JsonWriter, val: anytype) std.Io.Writer.Error!void {
        try self.commaIfNeeded();
        try self.w.print("{d}", .{val});
    }

    /// Writes a finite float array element, or JSON `null` when `val` is `NaN`/`Inf` (RFC 8259 compliant).
    pub fn elemFloat(self: *JsonWriter, val: anytype) std.Io.Writer.Error!void {
        try self.commaIfNeeded();
        try writeFiniteFloat(self.w, val);
    }

    pub fn elemValue(self: *JsonWriter, val: anytype) std.Io.Writer.Error!void {
        try self.commaIfNeeded();
        try std.json.Stringify.value(val, .{}, self.w);
    }
};

/// Resets `out`, runs `write_fn(&jw, ...args)` into `&out.writer`, and returns `out.written()`.
/// Maps `std.Io.Writer.Allocating`'s OOM `error.WriteFailed` strictly to `error.OutOfMemory` so
/// HTTP surfaces never misclassify in-memory JSON serialization OOM as a socket disconnect.
pub fn writeAllocating(
    out: *std.Io.Writer.Allocating,
    args: anytype,
    comptime write_fn: anytype,
) error{OutOfMemory}![]const u8 {
    out.clearRetainingCapacity();
    var jw = JsonWriter.init(&out.writer);
    @call(.auto, write_fn, .{&jw} ++ args) catch |err| switch (@as(error{ WriteFailed, OutOfMemory }, err)) {
        error.WriteFailed, error.OutOfMemory => return error.OutOfMemory,
    };
    return out.written();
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

fn writeScalarRef(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    try w.writeByte('"');
    var i: usize = 0;
    while (i < s.len) {
        const c = s[i];
        if (c >= 0x80) {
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

fn expectScalarParity(input: []const u8) !void {
    const a = testing.allocator;
    var ref_out: std.Io.Writer.Allocating = .init(a);
    defer ref_out.deinit();
    try writeScalarRef(&ref_out.writer, input);

    var got_out: std.Io.Writer.Allocating = .init(a);
    defer got_out.deinit();
    try write(&got_out.writer, input);

    try testing.expectEqualStrings(ref_out.written(), got_out.written());

    const inner = try innerAlloc(a, input);
    defer a.free(inner);
    try testing.expectEqualStrings(ref_out.written()[1 .. ref_out.written().len - 1], inner);
}

test "json text: vectorized write matches scalar reference across boundary lengths" {
    const lengths = [_]usize{ 0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 257 };
    var ascii_buf: [257]u8 = undefined;
    for (&ascii_buf, 0..) |*b, idx| {
        // Cycle printable ASCII excluding '"' (0x22) and '\\' (0x5C).
        const cand: u8 = @intCast(0x20 + (idx % 0x60));
        b.* = if (cand == '"' or cand == '\\') 'A' else cand;
    }

    var dense_buf: [257]u8 = undefined;
    const dense_pat = "\"\\\n\r\t\x08\x0c\x00\x1fa";
    for (&dense_buf, 0..) |*b, idx| {
        b.* = dense_pat[idx % dense_pat.len];
    }

    for (lengths) |len| {
        try expectScalarParity(ascii_buf[0..len]);
        try expectScalarParity(dense_buf[0..len]);
    }
}

test "json text: vectorized write matches scalar reference for every special byte at every lane offset and tail" {
    const specials = [_]u8{ '"', '\\', '\n', '\r', '\t', 0x08, 0x0C, 0x00, 0x1F, 0x7F };

    // Inside chunk 0 (offset 0..15) of a 32-byte string, and inside chunk 1 (offset 16..31).
    for (specials) |sp| {
        for (0..16) |lane| {
            var buf32: [32]u8 = @splat('x');
            buf32[lane] = sp;
            try expectScalarParity(&buf32);

            var buf32_hi: [32]u8 = @splat('y');
            buf32_hi[16 + lane] = sp;
            try expectScalarParity(&buf32_hi);
        }
        // In the < 16-byte tail after a full 16-byte chunk (offsets 16..30 across lengths 17..31).
        for (1..16) |tail_len| {
            var buf: [31]u8 = @splat('z');
            for (0..tail_len) |tpos| {
                @memset(buf[0 .. 16 + tail_len], 'z');
                buf[16 + tpos] = sp;
                try expectScalarParity(buf[0 .. 16 + tail_len]);
            }
        }
    }

    // All 256 byte values individually and packed together.
    var all_bytes: [256]u8 = undefined;
    for (&all_bytes, 0..) |*b, idx| {
        b.* = @intCast(idx);
        try expectScalarParity(all_bytes[idx .. idx + 1]);
    }
    try expectScalarParity(&all_bytes);
}

test "json text: vectorized write matches scalar reference for valid and invalid UTF-8 at all lane offsets and chunk boundaries" {
    const sequences = [_][]const u8{
        // Valid 2, 3, and 4-byte UTF-8.
        "\xC3\xA9", // é
        "\xE4\xB8\xAD", // 中
        "\xF0\x9F\x98\x80", // 😀
        // Invalid UTF-8: lone continuation, overlong, surrogate, out-of-range, truncated 2/3/4-byte.
        "\x80",
        "\xC0\xAF",
        "\xED\xA0\x80",
        "\xF4\x90\x80\x80",
        "\xC3",
        "\xE4\xB8",
        "\xF0\x9F\x98",
        "\xFF",
    };

    for (sequences) |seq| {
        // Place at every lane offset 0..15 with ASCII before and after, covering intra-chunk and chunk-straddling cases.
        for (0..16) |lane| {
            var buf: [48]u8 = @splat('a');
            @memcpy(buf[lane..][0..seq.len], seq);
            // Full 48-byte string (seq inside chunk 0 or straddling 16-byte boundary into chunk 1).
            try expectScalarParity(&buf);
            // Exact end immediately after seq (tests truncated sequences at EOF across all offsets).
            try expectScalarParity(buf[0 .. lane + seq.len]);
            // Sequence followed by an escape byte right after it.
            if (lane + seq.len < buf.len) {
                buf[lane + seq.len] = '"';
                try expectScalarParity(&buf);
                try expectScalarParity(buf[0 .. lane + seq.len + 1]);
            }
        }
        // Also place spanning the 16->17 boundary with a full prefix chunk before it (lanes 16..31).
        for (13..20) |pos| {
            var buf: [40]u8 = @splat('b');
            @memcpy(buf[pos..][0..seq.len], seq);
            try expectScalarParity(&buf);
            try expectScalarParity(buf[0 .. pos + seq.len]);
        }
    }

    // Multiple adjacent valid + invalid UTF-8 sequences mixed with ASCII escapes in one chunk.
    try expectScalarParity("a\xC3\xA9\"\xE4\xB8\xAD\\\x80\xF0\x9F\x98\x80\n\xED\xA0\x80\x00bcdefghijklmnop\xF0\x9F");
}

test "json text: vectorized write matches scalar reference on unbuffered / 1-byte-buffered writer" {
    const input = "0123456789abcdef\"\\\n\r\t\x00\x08\x0c\x1f\xC3\xA9\x80\xF0\x9F\x98\x80tail\"";
    var expected: std.Io.Writer.Allocating = .init(testing.allocator);
    defer expected.deinit();
    try writeScalarRef(&expected.writer, input);

    // Custom writer with 0-byte buffer forces write2's fallback path on every escape.
    const UnbufferedSink = struct {
        list: std.ArrayList(u8) = .empty,
        allocator: std.mem.Allocator,
        writer: std.Io.Writer,

        fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
            const self: *@This() = @fieldParentPtr("writer", w);
            var total: usize = 0;
            if (w.end > 0) {
                self.list.appendSlice(self.allocator, w.buffer[0..w.end]) catch return error.WriteFailed;
                w.end = 0;
            }
            for (data[0 .. data.len - 1]) |slice| {
                self.list.appendSlice(self.allocator, slice) catch return error.WriteFailed;
                total += slice.len;
            }
            const last = data[data.len - 1];
            for (0..splat) |_| {
                self.list.appendSlice(self.allocator, last) catch return error.WriteFailed;
                total += last.len;
            }
            return total;
        }
    };

    var sink = UnbufferedSink{
        .allocator = testing.allocator,
        .writer = .{
            .buffer = &.{},
            .vtable = &.{ .drain = UnbufferedSink.drain },
        },
    };
    defer sink.list.deinit(testing.allocator);

    try write(&sink.writer, input);
    try testing.expectEqualStrings(expected.written(), sink.list.items);
}

test "writeGenerated matches jsonEscape bit-for-bit with zero heap allocations on normal and small lead-bearing tokens" {
    const a = testing.allocator;
    const lead = reply_lead.leadBytes();

    // Small lead-bearing input (< 512 B) and large lead-bearing input (> 512 B fallback).
    const with_small_lead = try std.fmt.allocPrint(a, "hi \"q\"\\b\n\x01é{s}<think>ok", .{lead});
    defer a.free(with_small_lead);

    var big_lead_buf: std.ArrayList(u8) = .empty;
    defer big_lead_buf.deinit(a);
    try big_lead_buf.appendSlice(a, lead);
    for (0..700) |_| try big_lead_buf.append(a, 'x');
    try big_lead_buf.appendSlice(a, "\"\n\x1b");

    const cases = [_]struct { text: []const u8, zero_alloc: bool }{
        .{ .text = "", .zero_alloc = true },
        .{ .text = "hello world", .zero_alloc = true },
        .{ .text = "a\"b\\c\n\r\t\x00\x08\x0c\x1f", .zero_alloc = true },
        .{ .text = "héllo \u{4e2d}\u{6587} \u{1F600} \xff\xc3x", .zero_alloc = true },
        .{ .text = with_small_lead, .zero_alloc = true },
        .{ .text = big_lead_buf.items, .zero_alloc = false },
    };

    for (cases) |c| {
        const expected = try jsonEscape(a, c.text);
        defer a.free(expected);

        var stack_buf: [2048]u8 = undefined;
        var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, if (c.zero_alloc) testing.failing_allocator else a);
        var out: std.Io.Writer.Allocating = try .initCapacity(bfa.allocator(), stack_buf.len);
        defer out.deinit();

        try writeGenerated(&out.writer, if (c.zero_alloc) testing.failing_allocator else a, c.text);
        try testing.expectEqualStrings(expected, out.written());
    }
}

test "JsonWriter: zero-allocation nested object/array emission, RFC 8259 escaping, and round-trip" {
    var stack_buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&stack_buf);
    var jw = JsonWriter.init(&w);
    try jw.beginObject();
    try jw.fieldPrintStr("id", "chatcmpl-{d}", .{42});
    try jw.fieldStr("msg", "a\"b\\c\x01\n\xff");
    try jw.fieldOptStr("opt_some", "ok");
    try jw.fieldOptStr("opt_none", null);
    try jw.fieldGenerated("gen", testing.failing_allocator, "hello\tworld");
    try jw.fieldInt("n", @as(u32, 7));
    try jw.fieldOptInt("opt_n", @as(?u32, null));
    try jw.fieldBool("flag", true);
    try jw.fieldNull("nil");
    try jw.beginArrayField("items");
    try jw.beginObject();
    try jw.fieldStr("k", "v1");
    try jw.endObject();
    try jw.beginObject();
    try jw.fieldStr("k", "v2");
    try jw.endObject();
    try jw.elemInt(@as(u32, 9));
    try jw.elemStr("tail");
    try jw.endArray();
    try jw.rawTail(",\"extra\":1");
    try jw.endObject();

    const want =
        \\{"id":"chatcmpl-42","msg":"a\"b\\c\u0001\n
    ++ "\u{FFFD}" ++
        \\","opt_some":"ok","opt_none":null,"gen":"hello\tworld","n":7,"opt_n":null,"flag":true,"nil":null,"items":[{"k":"v1"},{"k":"v2"},9,"tail"],"extra":1}
    ;
    try testing.expectEqualStrings(want, w.buffered());
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, w.buffered(), .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("chatcmpl-42", parsed.value.object.get("id").?.string);
    try testing.expectEqual(@as(i64, 1), parsed.value.object.get("extra").?.integer);
}

test "JsonWriter: works on unbuffered writer without writableSlice failure" {
    const UnbufferedSink = struct {
        list: std.ArrayList(u8) = .empty,
        allocator: std.mem.Allocator,
        writer: std.Io.Writer,

        fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
            const self: *@This() = @fieldParentPtr("writer", w);
            var total: usize = 0;
            for (data[0 .. data.len - 1]) |slice| {
                self.list.appendSlice(self.allocator, slice) catch return error.WriteFailed;
                total += slice.len;
            }
            const last = data[data.len - 1];
            for (0..splat) |_| {
                self.list.appendSlice(self.allocator, last) catch return error.WriteFailed;
                total += last.len;
            }
            return total;
        }
    };
    var sink = UnbufferedSink{
        .allocator = testing.allocator,
        .writer = .{ .buffer = &.{}, .vtable = &.{ .drain = UnbufferedSink.drain } },
    };
    defer sink.list.deinit(testing.allocator);

    var jw = JsonWriter.init(&sink.writer);
    try jw.beginObject();
    try jw.fieldStr("a", "hello");
    try jw.fieldInt("b", @as(u32, 3));
    try jw.endObject();
    try testing.expectEqualStrings("{\"a\":\"hello\",\"b\":3}", sink.list.items);
}

test "JsonWriter: non-finite floats emit RFC 8259 null, depth overflow/underflow return WriteFailed, and writeAllocating maps OOM" {
    // 1) Finite f32/f64 keep shortest decimal representation; NaN/+Inf/-Inf emit valid JSON null.
    {
        var buf: [256]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        var jw = JsonWriter.init(&w);
        try jw.beginObject();
        try jw.fieldFloat("f32_ok", @as(f32, 0.7));
        try jw.fieldFloat("f64_ok", @as(f64, 1.25));
        try jw.fieldFloat("nan", std.math.nan(f64));
        try jw.fieldFloat("pos_inf", std.math.inf(f32));
        try jw.fieldFloat("neg_inf", -std.math.inf(f64));
        try jw.beginArrayField("arr");
        try jw.elemFloat(@as(f32, 2.5));
        try jw.elemFloat(std.math.nan(f32));
        try jw.elemFloat(std.math.inf(f64));
        try jw.endArray();
        try jw.fieldPrintRaw("dec", "{d}.{d}", .{ @as(u32, 45), @as(u32, 5) });
        try jw.endObject();

        const want = "{\"f32_ok\":0.7,\"f64_ok\":1.25,\"nan\":null,\"pos_inf\":null,\"neg_inf\":null,\"arr\":[2.5,null,null],\"dec\":45.5}";
        try testing.expectEqualStrings(want, w.buffered());
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, w.buffered(), .{});
        defer parsed.deinit();
        try testing.expect(parsed.value.object.get("nan").? == .null);
        try testing.expect(parsed.value.object.get("pos_inf").? == .null);
        try testing.expect(parsed.value.object.get("neg_inf").? == .null);
    }

    // 2) Depth overflow (> 63 nested containers) and underflow (endObject/endArray at root) return WriteFailed cleanly.
    {
        const expectErr = struct {
            fn check(want: anyerror, res: anytype) !void {
                if (res) |_| return error.TestUnexpectedResult else |err| try testing.expectEqual(want, err);
            }
        }.check;
        var buf: [256]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        var jw = JsonWriter.init(&w);
        try expectErr(error.WriteFailed, jw.endObject());
        try expectErr(error.WriteFailed, jw.endArray());
        for (0..JsonWriter.max_depth) |_| try jw.beginArray();
        try expectErr(error.WriteFailed, jw.beginArray());
        try expectErr(error.WriteFailed, jw.beginObject());
        for (0..JsonWriter.max_depth) |_| try jw.endArray();
        try expectErr(error.WriteFailed, jw.endArray());
    }

    // 3) writeAllocating maps Allocating drain OOM (`error.WriteFailed`) strictly to `error.OutOfMemory` with zero leaks.
    {
        var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
        var out: std.Io.Writer.Allocating = .init(failing.allocator());
        defer out.deinit();
        const res = writeAllocating(&out, .{}, struct {
            fn build(jw: *JsonWriter) std.Io.Writer.Error!void {
                try jw.beginObject();
                try jw.fieldStr("big", "payload that forces allocating writer growth");
                try jw.endObject();
            }
        }.build);
        if (res) |_| return error.TestUnexpectedResult else |err| try testing.expectEqual(error.OutOfMemory, err);
    }
}
