//! Strict + loose JSON repair, `tryParseJsonToolCall`, and JSON completion/recovery helpers.
//! Rank 3 in the `chat-parse-layer` DAG (imports only L0..L2).
const std = @import("std");
const builtin = @import("builtin");
const tool_syntax = @import("../tool_syntax.zig");
const tool_reading = @import("../tool_reading.zig");
const ParsedToolCall = tool_syntax.ParsedToolCall;
pub const balancedJsonObject = tool_syntax.balancedJsonObject;
pub const bareJsonCallStart = tool_reading.bareJsonCallStart;

const Vec16 = @Vector(16, u8);

/// A 16-lane comparison result as an endian-safe bitmask: lane `k` is bit `k`. Zig 0.17 has no bitwise
/// operators on `@Vector(16, bool)`, so every mask is folded into a `u16` first.
inline fn maskOf(v: @Vector(16, bool)) u16 {
    const raw: u16 = @bitCast(v);
    return if (comptime builtin.cpu.arch.endian() == .big) @bitReverse(raw) else raw;
}

/// Narrow diagnostic sink so `json_repair` (Rank 3) and `tag_dispatch` (Rank 5)
/// record `[tool-parse]` notes through `tool_calls.note` (Rank 6) without any upward import.
pub const NoteSink = struct {
    on_loose_repair: *const fn () void = noop,
    on_unrepairable_args: *const fn (tool_name: []const u8) void = noopNamed,

    fn noop() void {}
    fn noopNamed(_: []const u8) void {}
};

fn jsonKeyEqlName(quoted: []const u8) bool {
    std.debug.assert(quoted.len >= 2 and quoted[0] == '"' and quoted[quoted.len - 1] == '"');
    const raw = quoted[1 .. quoted.len - 1];
    if (std.mem.indexOfScalar(u8, raw, '\\') == null) return std.mem.eql(u8, raw, "name");
    if (raw.len > 24) return false; // 4 ASCII chars in "name" take at most 4 * 6 = 24 bytes escaped
    var fba_buf: [256]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&fba_buf);
    const parsed = std.json.parseFromSliceLeaky([]const u8, fba.allocator(), quoted, .{}) catch return false;
    return std.mem.eql(u8, parsed, "name");
}

fn decodeJsonStringAlloc(allocator: std.mem.Allocator, quoted: []const u8) std.mem.Allocator.Error!?[]u8 {
    std.debug.assert(quoted.len >= 2 and quoted[0] == '"' and quoted[quoted.len - 1] == '"');
    const raw = quoted[1 .. quoted.len - 1];
    if (std.mem.indexOfScalar(u8, raw, '\\') == null) {
        if (raw.len == 0) return null;
        return try allocator.dupe(u8, raw);
    }
    const parsed = std.json.parseFromSlice([]u8, allocator, quoted, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer parsed.deinit();
    if (parsed.value.len == 0) return null;
    return try allocator.dupe(u8, parsed.value);
}

/// The decoded value of a depth-1 `"name"` key in an UNBALANCED JSON object (a tool
/// call truncated mid-body). String-aware and JSON-escape-aware, so a `"name"` inside a
/// nested value or string never counts, and escaped keys/values like `"r\u0065ad"` decode
/// identically to complete JSON parsing. Null when the text is not an object or carries no
/// valid non-empty top-level name.
pub fn truncatedJsonCallName(allocator: std.mem.Allocator, content: []const u8) std.mem.Allocator.Error!?[]u8 {
    const t = std.mem.trimStart(u8, content, " \t\n\r");
    if (!std.mem.startsWith(u8, t, "{")) return null;
    const v_quote: Vec16 = @splat('"');
    const v_bslash: Vec16 = @splat('\\');
    const v_lbrace: Vec16 = @splat('{');
    const v_lbrack: Vec16 = @splat('[');
    const v_rbrace: Vec16 = @splat('}');
    const v_rbrack: Vec16 = @splat(']');
    const v_colon: Vec16 = @splat(':');
    const v_comma: Vec16 = @splat(',');
    var depth: usize = 0;
    var i: usize = 0;
    var last_str: ?[]const u8 = null; // most recent complete quoted string at depth 1
    var after_name_colon = false;
    while (i < t.len) {
        if (!after_name_colon) {
            if (depth == 1) {
                while (i + 16 <= t.len) {
                    const v: Vec16 = t[i..][0..16].*;
                    const hit = maskOf(v == v_quote) | maskOf(v == v_lbrace) | maskOf(v == v_lbrack) |
                        maskOf(v == v_rbrace) | maskOf(v == v_rbrack) | maskOf(v == v_colon) | maskOf(v == v_comma);
                    if (hit != 0) {
                        i += @ctz(hit);
                        break;
                    }
                    i += 16;
                }
            } else {
                while (i + 16 <= t.len) {
                    const v: Vec16 = t[i..][0..16].*;
                    const hit = maskOf(v == v_quote) | maskOf(v == v_lbrace) | maskOf(v == v_lbrack) |
                        maskOf(v == v_rbrace) | maskOf(v == v_rbrack);
                    if (hit != 0) {
                        i += @ctz(hit);
                        break;
                    }
                    i += 16;
                }
            }
            if (i >= t.len) break;
        }
        const c = t[i];
        if (c == '"') {
            const start = i + 1;
            var j = start;
            while (j < t.len) {
                while (j + 16 <= t.len) {
                    const v: Vec16 = t[j..][0..16].*;
                    const hit = maskOf(v == v_quote) | maskOf(v == v_bslash);
                    if (hit != 0) {
                        j += @ctz(hit);
                        break;
                    }
                    j += 16;
                }
                if (j >= t.len) break;
                if (t[j] == '"') break;
                if (t[j] == '\\') {
                    j += 2;
                } else {
                    j += 1;
                }
            }
            if (j >= t.len) return null; // unterminated string = the cut
            const quoted = t[i .. j + 1];
            if (depth == 1) {
                if (after_name_colon) return decodeJsonStringAlloc(allocator, quoted);
                last_str = quoted;
            }
            i = j + 1;
            continue;
        }
        switch (c) {
            '{', '[' => {
                depth += 1;
                after_name_colon = false;
            },
            '}', ']' => {
                if (depth == 0) return null;
                depth -= 1;
            },
            ':' => if (depth == 1) {
                if (last_str) |k| after_name_colon = jsonKeyEqlName(k);
            },
            ',' => {
                after_name_colon = false;
                if (depth == 1) last_str = null;
            },
            ' ', '\t', '\n', '\r' => {},
            else => after_name_colon = false,
        }
        i += 1;
    }
    return null;
}

const JsonScanState = enum { normal, in_string, escape };

/// Whether the JSON value `text` starts (`{` or `[`) is still open where the text ends: no bracket of it is left
/// unclosed by a mismatch, and no closer of a call's own markup stands outside a string. A value the model ended with
/// a closer after it is finished, however malformed; only one that runs to the end of the generation is cut.
pub fn jsonValueOpenAtEnd(text: []const u8) bool {
    const v_quote: Vec16 = @splat('"');
    const v_bslash: Vec16 = @splat('\\');
    const v_lbrace: Vec16 = @splat('{');
    const v_lbrack: Vec16 = @splat('[');
    const v_rbrace: Vec16 = @splat('}');
    const v_rbrack: Vec16 = @splat(']');
    const v_lt: Vec16 = @splat('<');
    var stack: [64]u8 = undefined;
    var depth: usize = 0;
    var i: usize = 0;
    sw: switch (JsonScanState.normal) {
        .normal => {
            while (i < text.len) : (i += 1) {
                while (i + 16 <= text.len) {
                    const v: Vec16 = text[i..][0..16].*;
                    const hit = maskOf(v == v_quote) | maskOf(v == v_lbrace) | maskOf(v == v_lbrack) |
                        maskOf(v == v_rbrace) | maskOf(v == v_rbrack) | maskOf(v == v_lt);
                    if (hit != 0) {
                        i += @ctz(hit);
                        break;
                    }
                    i += 16;
                }
                if (i >= text.len) break;
                switch (text[i]) {
                    '"' => {
                        i += 1;
                        continue :sw .in_string;
                    },
                    '{', '[' => |c| {
                        if (depth == stack.len) return false;
                        stack[depth] = if (c == '{') '}' else ']';
                        depth += 1;
                    },
                    '}', ']' => |c| {
                        if (depth == 0 or stack[depth - 1] != c) return false;
                        depth -= 1;
                        if (depth == 0) return false;
                    },
                    '<' => if (std.mem.startsWith(u8, text[i..], "</tool")) return false,
                    else => {},
                }
            }
            return depth > 0;
        },
        .in_string => {
            while (i < text.len) : (i += 1) {
                while (i + 16 <= text.len) {
                    const v: Vec16 = text[i..][0..16].*;
                    const hit = maskOf(v == v_quote) | maskOf(v == v_bslash);
                    if (hit != 0) {
                        i += @ctz(hit);
                        break;
                    }
                    i += 16;
                }
                if (i >= text.len) break;
                switch (text[i]) {
                    '\\' => {
                        i += 1;
                        continue :sw .escape;
                    },
                    '"' => {
                        i += 1;
                        continue :sw .normal;
                    },
                    else => {},
                }
            }
            return depth > 0;
        },
        .escape => {
            if (i >= text.len) return depth > 0;
            i += 1;
            continue :sw .in_string;
        },
    }
}

/// Appends an owned `ParsedToolCall` to `list`, freeing `tc.name` and `tc.arguments` on OOM.
fn appendOwnedCall(allocator: std.mem.Allocator, list: *std.ArrayList(ParsedToolCall), tc: ParsedToolCall) !void {
    list.append(allocator, tc) catch |err| {
        allocator.free(tc.name);
        allocator.free(tc.arguments);
        return err;
    };
}

/// The calls bare JSON holds: an array of `{name, arguments}` objects, or the first object. A value the model
/// finished ships (or not) as it reads; one cut at the end of the text never does, its complete array elements aside,
/// and its text from its first byte on is returned.
pub fn appendBareJsonCalls(allocator: std.mem.Allocator, effective_text: []const u8, calls: *std.ArrayList(ParsedToolCall), sink: NoteSink) !?[]const u8 {
    var trimmed = std.mem.trim(u8, effective_text, " \t\n\r");
    if (std.mem.startsWith(u8, trimmed, "</tool_call>")) {
        trimmed = std.mem.trim(u8, trimmed["</tool_call>".len..], " \t\n\r");
    }
    // JSON ARRAY of {name, arguments} objects — parallel tool calls from
    // models without a trained tool format. Gemma 3 emits a ```json fence
    // around the array; skip one leading fence line before the check so
    // the array (not the first object inside it) is what we parse —
    // otherwise only the first call survives and the rest silently drop.
    var array_probe = trimmed;
    if (std.mem.startsWith(u8, array_probe, "```")) {
        if (std.mem.indexOfScalar(u8, array_probe, '\n')) |nl| {
            array_probe = std.mem.trim(u8, array_probe[nl + 1 ..], " \t\n\r");
        }
    }
    // A numeric citation can label a separate array or object.
    if (std.mem.startsWith(u8, array_probe, "[")) {
        var end: usize = 1;
        while (end < array_probe.len and std.ascii.isDigit(array_probe[end])) end += 1;
        if (end > 1 and end < array_probe.len and array_probe[end] == ']') {
            const rest = std.mem.trimStart(u8, array_probe[end + 1 ..], " \t\n\r");
            if (rest.len > 0 and (rest[0] == '[' or rest[0] == '{')) array_probe = rest;
        }
    }
    const brace_pos = std.mem.indexOfScalar(u8, trimmed, '{') orelse return null;
    // Skip prose and bracketed labels, but let an enclosing array own the first
    // object even when strings, scalars or nested arrays precede it.
    var pos = @intFromPtr(array_probe.ptr) - @intFromPtr(trimmed.ptr);
    while (pos < brace_pos) {
        const start = std.mem.indexOfScalarPos(u8, trimmed[0..brace_pos], pos, '[') orelse break;
        const tail = trimmed[start..];
        if (balancedJsonArray(tail)) |arr_body| {
            pos = start + arr_body.len;
            if (pos <= brace_pos and tail.ptr != array_probe.ptr) continue;
            switch (try appendJsonToolCallArray(allocator, arr_body, calls, sink)) {
                .appended, .rejected_mixed => return null,
                .not_json_array => continue,
            }
        }
        if (jsonValueOpenAtEnd(tail)) return appendCompleteArrayElements(allocator, tail, calls, sink);
        break;
    }
    const json_start = trimmed[brace_pos..];
    // Snap the first balanced object so trailing garbage can't poison
    // the parse — models without a trained tool format (Gemma 3) emit
    // the call inside a ```json fence, leaving "\n```" after the `}`.
    if (balancedJsonObject(json_start)) |json_body| {
        if (tool_reading.isBareJsonCandidate(json_body)) {
            if (tryParseJsonToolCall(allocator, json_body, sink)) |tc| try appendOwnedCall(allocator, calls, tc);
        }
        return null;
    }
    if (jsonValueOpenAtEnd(json_start)) return json_start;
    if (tool_reading.isBareJsonCandidate(json_start)) {
        if (tryParseJsonToolCall(allocator, json_start, sink)) |tc| try appendOwnedCall(allocator, calls, tc);
    }
    return null;
}

/// The elements of an array that never closed, up to the one the text cut: the complete ones are appended (as
/// `appendJsonToolCallArray` does, all or none), and the cut one's text from its `{` on is returned.
pub fn appendCompleteArrayElements(allocator: std.mem.Allocator, array: []const u8, calls: *std.ArrayList(ParsedToolCall), sink: NoteSink) !?[]const u8 {
    var i: usize = 1;
    var complete_end: usize = 1;
    var cut: ?[]const u8 = null;
    while (true) {
        while (i < array.len and (std.ascii.isWhitespace(array[i]) or array[i] == ',')) i += 1;
        if (i == array.len) break;
        if (array[i] != '{') return null;
        const element = balancedJsonObject(array[i..]) orelse {
            cut = array[i..];
            break;
        };
        i += element.len;
        complete_end = i;
    }
    if (complete_end > 1) {
        const closed = try std.mem.concat(allocator, u8, &.{ array[0..complete_end], "]" });
        defer allocator.free(closed);
        if (try appendJsonToolCallArray(allocator, closed, calls, sink) != .appended) return null;
    }
    return cut;
}

/// Repair a JSON object whose trailing closer(s) were dropped — e.g. the
/// model wrote `{"name":"edit","arguments":{…,"edits":[{…}]}` and went
/// straight to its close tag, one `}` short. String/escape-aware bracket
/// stack; appends exactly the missing closers in nesting order. Returns null
/// when the text doesn't start with `{`, is already balanced (trailing
/// garbage is someone else's problem), ends mid-string, or nests deeper
/// than the stack (not worth guessing).
fn completeUnbalancedJsonObject(allocator: std.mem.Allocator, content: []const u8) ?[]u8 {
    const trimmed = std.mem.trim(u8, content, " \t\n\r");
    if (trimmed.len == 0 or trimmed[0] != '{') return null;
    const v_quote: Vec16 = @splat('"');
    const v_bslash: Vec16 = @splat('\\');
    const v_lbrace: Vec16 = @splat('{');
    const v_lbrack: Vec16 = @splat('[');
    const v_rbrace: Vec16 = @splat('}');
    const v_rbrack: Vec16 = @splat(']');
    var stack: [16]u8 = undefined;
    var depth: usize = 0;
    var idx: usize = 0;
    sw: switch (JsonScanState.normal) {
        .normal => {
            while (idx < trimmed.len) : (idx += 1) {
                while (idx + 16 <= trimmed.len) {
                    const v: Vec16 = trimmed[idx..][0..16].*;
                    const hit = maskOf(v == v_quote) | maskOf(v == v_lbrace) | maskOf(v == v_lbrack) |
                        maskOf(v == v_rbrace) | maskOf(v == v_rbrack);
                    if (hit != 0) {
                        idx += @ctz(hit);
                        break;
                    }
                    idx += 16;
                }
                if (idx >= trimmed.len) break;
                switch (trimmed[idx]) {
                    '"' => {
                        idx += 1;
                        continue :sw .in_string;
                    },
                    '{' => {
                        if (depth == stack.len) return null;
                        stack[depth] = '}';
                        depth += 1;
                    },
                    '[' => {
                        if (depth == stack.len) return null;
                        stack[depth] = ']';
                        depth += 1;
                    },
                    '}', ']' => |c| {
                        if (depth == 0 or stack[depth - 1] != c) return null;
                        depth -= 1;
                        // Balanced before the end → trailing garbage, not a
                        // truncated tail. balancedJsonObject owns that case.
                        if (depth == 0) return null;
                    },
                    else => {},
                }
            }
        },
        .in_string => {
            while (idx < trimmed.len) : (idx += 1) {
                while (idx + 16 <= trimmed.len) {
                    const v: Vec16 = trimmed[idx..][0..16].*;
                    const hit = maskOf(v == v_quote) | maskOf(v == v_bslash);
                    if (hit != 0) {
                        idx += @ctz(hit);
                        break;
                    }
                    idx += 16;
                }
                if (idx >= trimmed.len) break;
                switch (trimmed[idx]) {
                    '\\' => {
                        idx += 1;
                        continue :sw .escape;
                    },
                    '"' => {
                        idx += 1;
                        continue :sw .normal;
                    },
                    else => {},
                }
            }
            return null; // ends mid-string
        },
        .escape => {
            if (idx >= trimmed.len) return null; // ends mid-string escape
            idx += 1;
            continue :sw .in_string;
        },
    }
    if (depth == 0) return null;
    var out = allocator.alloc(u8, trimmed.len + depth) catch return null;
    @memcpy(out[0..trimmed.len], trimmed);
    var i: usize = 0;
    while (i < depth) : (i += 1) {
        out[trimmed.len + i] = stack[depth - 1 - i];
    }
    return out;
}

/// Snap a balanced JSON array starting at the first `[`. Mirrors
/// balancedJsonObject: string/escape aware, tracks BOTH bracket kinds so
/// objects nested in the array can't fool the depth count.
pub fn balancedJsonArray(content: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, content, " \t\n\r");
    const start = std.mem.indexOfScalar(u8, trimmed, '[') orelse return null;
    const v_quote: Vec16 = @splat('"');
    const v_bslash: Vec16 = @splat('\\');
    const v_lbrace: Vec16 = @splat('{');
    const v_lbrack: Vec16 = @splat('[');
    const v_rbrace: Vec16 = @splat('}');
    const v_rbrack: Vec16 = @splat(']');
    var stack: [64]u8 = undefined;
    var depth: usize = 0;
    var i: usize = start;
    sw: switch (JsonScanState.normal) {
        .normal => {
            while (i < trimmed.len) : (i += 1) {
                while (i + 16 <= trimmed.len) {
                    const v: Vec16 = trimmed[i..][0..16].*;
                    const hit = maskOf(v == v_quote) | maskOf(v == v_lbrace) | maskOf(v == v_lbrack) |
                        maskOf(v == v_rbrace) | maskOf(v == v_rbrack);
                    if (hit != 0) {
                        i += @ctz(hit);
                        break;
                    }
                    i += 16;
                }
                if (i >= trimmed.len) break;
                switch (trimmed[i]) {
                    '"' => {
                        i += 1;
                        continue :sw .in_string;
                    },
                    '[', '{' => |c| {
                        if (depth == stack.len) return null;
                        stack[depth] = if (c == '[') ']' else '}';
                        depth += 1;
                    },
                    ']', '}' => |c| {
                        if (depth == 0 or stack[depth - 1] != c) return null;
                        depth -= 1;
                        if (depth == 0) return trimmed[start .. i + 1];
                    },
                    else => {},
                }
            }
            return null;
        },
        .in_string => {
            while (i < trimmed.len) : (i += 1) {
                while (i + 16 <= trimmed.len) {
                    const v: Vec16 = trimmed[i..][0..16].*;
                    const hit = maskOf(v == v_quote) | maskOf(v == v_bslash);
                    if (hit != 0) {
                        i += @ctz(hit);
                        break;
                    }
                    i += 16;
                }
                if (i >= trimmed.len) break;
                switch (trimmed[i]) {
                    '\\' => {
                        i += 1;
                        continue :sw .escape;
                    },
                    '"' => {
                        i += 1;
                        continue :sw .normal;
                    },
                    else => {},
                }
            }
            return null;
        },
        .escape => {
            if (i >= trimmed.len) return null;
            i += 1;
            continue :sw .in_string;
        },
    }
}

/// A tool name is one identifier: a client cannot execute or repair a nameless placeholder, and a name that spans a
/// line or holds a tag is another family's markup read as a name.
pub fn isToolName(name: []const u8) bool {
    return std.mem.trim(u8, name, " \t\r\n").len > 0 and std.mem.indexOfAny(u8, name, "\r\n<>") == null;
}

pub const ArrayParseOutcome = enum { not_json_array, rejected_mixed, appended };

/// Parse a JSON array of tool-call objects (`[{"name":…,"arguments":…}, …]`)
/// and append EVERY call. All-or-nothing: if any element fails to parse as a
/// tool call, nothing is appended — a prose-ish array must pass through as
/// text rather than half-execute.
pub fn appendJsonToolCallArray(
    allocator: std.mem.Allocator,
    arr_text: []const u8,
    calls: *std.ArrayList(ParsedToolCall),
    sink: NoteSink,
) !ArrayParseOutcome {
    const parsed = tool_syntax.parseArgs(allocator, arr_text) catch return .not_json_array;
    defer parsed.deinit();
    if (parsed.value != .array) return .not_json_array;
    const items = parsed.value.array.items;
    if (items.len == 0) return .not_json_array;

    var pending = std.ArrayList(ParsedToolCall).empty;
    var ok = true;
    defer {
        for (pending.items) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        pending.deinit(allocator);
    }
    for (items) |item| {
        if (item != .object) {
            ok = false;
            break;
        }
        // Reuse tryParseJsonToolCall (leaf-name walk, flat-shape synthesis)
        // by round-tripping the element through its text form.
        const item_text = std.json.Stringify.valueAlloc(allocator, item, .{}) catch {
            ok = false;
            break;
        };
        defer allocator.free(item_text);
        if (!tool_reading.isBareJsonCandidate(item_text)) {
            ok = false;
            break;
        }
        const tc = tryParseJsonToolCall(allocator, item_text, sink) orelse {
            ok = false;
            break;
        };
        try appendOwnedCall(allocator, &pending, tc);
        if (!isToolName(tc.name)) return .rejected_mixed;
    }
    if (!ok) return .rejected_mixed;
    try calls.appendSlice(allocator, pending.items);
    pending.clearRetainingCapacity();
    return .appended;
}

/// Lenient recovery for tool-call argument JSON that small models mangle when
/// emitting large string values (file contents). Two failure modes, both of
/// which make strict std.json reject the WHOLE blob so the call would be dropped
/// and leak as visible text:
///   • raw control bytes (literal newlines/tabs) inside a string instead of
///     `\n`/`\t` — the dominant big-file failure;
///   • unescaped inner double-quotes (`<meta charset="UTF-8">`) and invalid
///     backslash escapes (Windows paths, regex) inside a string.
/// Re-serializes a CLEAN object by walking the input with a position-aware
/// tolerant parser (key vs value context): control bytes are re-escaped, lone/
/// invalid backslashes are escaped, and a `"` closes a string only at a
/// structural delimiter (`:` after a key; `,`/`}`/`]`/end after a value) — any
/// other `"` is an inner content quote and gets escaped. The CALLER strict-parses
/// the result, so a mis-recovery that yields invalid JSON is discarded; the only
/// residual risk is a value string closed early on pathological content (a
/// literal `"}` / `",` byte-sequence inside the file), which still beats dropping
/// the call. Does NOT tolerate truncation (no auto-close of open containers) —
/// that stays with completeUnbalancedJsonObject. Returns an allocator-owned
/// normalized JSON string, or null when no well-formed leading object recovers.
pub fn looseRepairToolCallJson(allocator: std.mem.Allocator, text: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    const obj_start = std.mem.indexOfScalar(u8, trimmed, '{') orelse return null;
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    _ = looseEmitObject(allocator, &out, trimmed, obj_start, 0) catch return null;
    return out.toOwnedSlice(allocator) catch null;
}

/// Tolerant re-serialize of a top-level JSON CONTAINER (`[…]` or `{…}`) — the
/// array-aware sibling of looseRepairToolCallJson. Used by the schema coercion to
/// salvage a container-typed argument the model mangled (e.g. a missing comma
/// inside an `edits` array). Same discipline: the caller strict-parses the
/// result, so a mis-repair yielding invalid JSON is discarded. Returns null when
/// the text doesn't start with `[`/`{` or can't be re-serialized.
pub fn looseRepairContainer(allocator: std.mem.Allocator, text: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0 or (trimmed[0] != '[' and trimmed[0] != '{')) return null;
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    _ = looseEmitValue(allocator, &out, trimmed, 0, 0, .object_value) catch return null;
    return out.toOwnedSlice(allocator) catch null;
}

const LooseStringCtx = enum { key, object_value, array_value };
const LooseError = error{ Malformed, OutOfMemory };
const loose_max_depth = 32;

/// Bytes `looseEmitString` copies as themselves: not `"`, not `\`, not a control byte.
inline fn ordinaryMask(v: Vec16) u16 {
    return ~(maskOf(v == @as(Vec16, @splat('"'))) | maskOf(v == @as(Vec16, @splat('\\'))) | maskOf(v < @as(Vec16, @splat(0x20))));
}

fn looseSkipWs(body: []const u8, start: usize) usize {
    var i = start;
    while (i < body.len) : (i += 1) {
        switch (body[i]) {
            ' ', '\t', '\n', '\r' => {},
            else => break,
        }
    }
    return i;
}

fn looseSkipWsCommas(body: []const u8, start: usize) usize {
    var i = start;
    while (i < body.len) : (i += 1) {
        switch (body[i]) {
            ' ', '\t', '\n', '\r', ',' => {},
            else => break,
        }
    }
    return i;
}

fn looseIsHex4(s: []const u8) bool {
    if (s.len != 4) return false;
    for (s) |c| {
        const ok = (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F');
        if (!ok) return false;
    }
    return true;
}

fn looseEmitObject(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    body: []const u8,
    start: usize,
    depth: usize,
) LooseError!usize {
    if (depth > loose_max_depth) return error.Malformed;
    var i = looseSkipWs(body, start);
    if (i >= body.len or body[i] != '{') return error.Malformed;
    i += 1;
    try out.append(allocator, '{');
    var first = true;
    while (true) {
        i = looseSkipWsCommas(body, i);
        if (i >= body.len) return error.Malformed; // unterminated (not truncation-tolerant)
        if (body[i] == '}') {
            try out.append(allocator, '}');
            return i + 1;
        }
        if (body[i] != '"') return error.Malformed; // key must be a string
        if (!first) try out.append(allocator, ',');
        first = false;
        i = try looseEmitString(allocator, out, body, i, .key);
        i = looseSkipWs(body, i);
        if (i >= body.len or body[i] != ':') return error.Malformed;
        i += 1;
        try out.append(allocator, ':');
        i = try looseEmitValue(allocator, out, body, i, depth, .object_value);
    }
}

fn looseEmitArray(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    body: []const u8,
    start: usize,
    depth: usize,
) LooseError!usize {
    if (depth > loose_max_depth) return error.Malformed;
    var i = looseSkipWs(body, start);
    if (i >= body.len or body[i] != '[') return error.Malformed;
    i += 1;
    try out.append(allocator, '[');
    var first = true;
    while (true) {
        i = looseSkipWsCommas(body, i);
        if (i >= body.len) return error.Malformed;
        if (body[i] == ']') {
            try out.append(allocator, ']');
            return i + 1;
        }
        if (!first) try out.append(allocator, ',');
        first = false;
        i = try looseEmitValue(allocator, out, body, i, depth, .array_value);
    }
}

fn looseEmitValue(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    body: []const u8,
    start: usize,
    depth: usize,
    str_ctx: LooseStringCtx,
) LooseError!usize {
    const i = looseSkipWs(body, start);
    if (i >= body.len) return error.Malformed;
    return switch (body[i]) {
        '"' => try looseEmitString(allocator, out, body, i, str_ctx),
        '{' => try looseEmitObject(allocator, out, body, i, depth + 1),
        '[' => try looseEmitArray(allocator, out, body, i, depth + 1),
        else => try looseEmitScalar(allocator, out, body, i),
    };
}

fn looseEmitScalar(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    body: []const u8,
    start: usize,
) LooseError!usize {
    var i = start;
    while (i < body.len) : (i += 1) {
        switch (body[i]) {
            ',', '}', ']', ' ', '\t', '\n', '\r' => break,
            else => try out.append(allocator, body[i]),
        }
    }
    if (i == start) return error.Malformed;
    return i; // strict re-parse validates the token was a real number/bool/null
}

fn looseEmitString(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    body: []const u8,
    start: usize,
    ctx: LooseStringCtx,
) LooseError!usize {
    // body[start] == '"'
    try out.append(allocator, '"');
    var i = start + 1;
    while (i < body.len) {
        // ── the ordinary run at `i`: bytes the scalar walk copies as themselves ──
        var end = i;
        while (end + 16 <= body.len) {
            const v: Vec16 = body[end..][0..16].*;
            const m = ordinaryMask(v);
            if (m == 0xFFFF) {
                end += 16;
                continue;
            }
            end += @ctz(~m);
            break;
        }
        while (end < body.len) : (end += 1) {
            const c = body[end];
            if (c == '"' or c == '\\' or c < 0x20) break;
        }
        if (end > i) {
            try out.appendSlice(allocator, body[i..end]);
            i = end;
            continue;
        }

        const c = body[i];
        if (c == '\\') {
            if (i + 1 >= body.len) {
                try out.appendSlice(allocator, "\\\\"); // trailing backslash → literal
                i += 1;
                continue;
            }
            const n = body[i + 1];
            switch (n) {
                '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => {
                    try out.append(allocator, '\\');
                    try out.append(allocator, n);
                    i += 2;
                },
                'u' => {
                    if (i + 6 <= body.len and looseIsHex4(body[i + 2 .. i + 6])) {
                        try out.appendSlice(allocator, body[i .. i + 6]);
                        i += 6;
                    } else {
                        try out.appendSlice(allocator, "\\\\"); // invalid \u → literal backslash
                        i += 1;
                    }
                },
                else => {
                    try out.appendSlice(allocator, "\\\\"); // invalid escape → literal backslash
                    i += 1;
                },
            }
            continue;
        }
        if (c == '"') {
            const j = looseSkipWs(body, i + 1);
            const is_close = switch (ctx) {
                .key => j < body.len and body[j] == ':',
                .object_value => j >= body.len or body[j] == ',' or body[j] == '}',
                .array_value => j >= body.len or body[j] == ',' or body[j] == ']',
            };
            if (is_close) {
                try out.append(allocator, '"');
                return i + 1;
            }
            try out.appendSlice(allocator, "\\\""); // inner content quote → escape
            i += 1;
            continue;
        }
        if (c < 0x20) {
            switch (c) {
                '\n' => try out.appendSlice(allocator, "\\n"),
                '\t' => try out.appendSlice(allocator, "\\t"),
                '\r' => try out.appendSlice(allocator, "\\r"),
                0x08 => try out.appendSlice(allocator, "\\b"),
                0x0c => try out.appendSlice(allocator, "\\f"),
                else => {
                    var buf: [6]u8 = undefined;
                    const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c}) catch unreachable;
                    try out.appendSlice(allocator, esc);
                },
            }
            i += 1;
            continue;
        }
        try out.append(allocator, c);
        i += 1;
    }
    // Ran off the end with no structural close — unterminated. The enclosing
    // container won't find its close either → looseEmitObject returns Malformed
    // and the whole recovery is discarded (truncation handled elsewhere). Emit
    // a closing quote so the discarded buffer stays well-formed.
    try out.append(allocator, '"');
    return i;
}

fn parseJsonObjectWithRepair(allocator: std.mem.Allocator, text: []const u8, sink: NoteSink) ?std.json.Parsed(std.json.Value) {
    return tool_syntax.parseArgs(allocator, text) catch blk: {
        // Strict parse failed. Try a chain of repairs for known shapes:
        //   1. {"name":"shell", {"command":"ls"}}           — missing `"arguments":` key entirely (Qwen MoE)
        //   2. {"name":"shell", arguments":{"command":..}}   — missing OPENING quote on `arguments` (Qwen MoE)
        //   3. {"name":"edit", "arguments": {…}]}            — truncated tail, final closer(s) dropped
        //      before the close tag (DSV4-Flash, captured live)
        // Repairs are cheap and run only on the parse-failure path.
        if (repairBrokenToolCallJson(allocator, text)) |repaired| {
            defer allocator.free(repaired);
            if (tool_syntax.parseArgs(allocator, repaired)) |reparsed| {
                break :blk reparsed;
            } else |_| {}
        }
        //   4. Mangled big-file content: raw control bytes (literal newlines/
        //      tabs) and unescaped inner quotes inside a string value — what
        //      small models emit when writing a large file in one shot. The
        //      re-escaped copy is re-validated by the strict parse below, so a
        //      mis-recovery that yields invalid JSON is silently discarded.
        if (looseRepairToolCallJson(allocator, text)) |repaired| {
            defer allocator.free(repaired);
            if (tool_syntax.parseArgs(allocator, repaired)) |reparsed| {
                sink.on_loose_repair();
                break :blk reparsed;
            } else |_| {}
        }
        const completed = completeUnbalancedJsonObject(allocator, text) orelse return null;
        defer allocator.free(completed);
        const reparsed = tool_syntax.parseArgs(allocator, completed) catch return null;
        break :blk reparsed;
    };
}

/// Parse an attribute-named tool call (`<tool_call name="X">{...}</tool_call>` or truncated
/// `<tool_call name="X">{...}`). Preserves legitimate `"name"` parameters (e.g.
/// `<tool_call name="create_user">{"name":"Alice","role":"admin"}</tool_call>`) and only
/// unwraps as a redundant outer Hermes envelope when `obj["name"] == attr_name` AND every
/// other top-level key is in `{"arguments", "parameters", "id", "type"}`.
pub fn parseAttributeToolCall(allocator: std.mem.Allocator, attr_name: []const u8, json_body: []const u8, sink: NoteSink) ?ParsedToolCall {
    var parsed = parseJsonObjectWithRepair(allocator, json_body, sink) orelse return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const obj = parsed.value.object;

    const is_redundant_envelope = blk: {
        const nv = obj.get("name") orelse break :blk false;
        if (nv != .string or !std.mem.eql(u8, nv.string, attr_name)) break :blk false;
        var it = obj.iterator();
        while (it.next()) |entry| {
            const k = entry.key_ptr.*;
            if (!std.mem.eql(u8, k, "name") and
                !std.mem.eql(u8, k, "arguments") and
                !std.mem.eql(u8, k, "parameters") and
                !std.mem.eql(u8, k, "id") and
                !std.mem.eql(u8, k, "type"))
            {
                break :blk false;
            }
        }
        break :blk true;
    };

    const args_str: []const u8 = blk: {
        if (is_redundant_envelope) {
            if (obj.get("arguments") orelse obj.get("parameters")) |args_val| {
                break :blk switch (args_val) {
                    .object => std.json.Stringify.valueAlloc(allocator, args_val, .{}) catch return null,
                    .string => |s| allocator.dupe(u8, s) catch return null,
                    else => return null,
                };
            }
            break :blk allocator.dupe(u8, "{}") catch return null;
        }
        break :blk std.json.Stringify.valueAlloc(allocator, parsed.value, .{}) catch return null;
    };

    return .{
        .name = allocator.dupe(u8, attr_name) catch {
            allocator.free(args_str);
            return null;
        },
        .arguments = args_str,
    };
}

pub fn tryParseJsonToolCall(allocator: std.mem.Allocator, text: []const u8, sink: NoteSink) ?ParsedToolCall {
    var parsed = parseJsonObjectWithRepair(allocator, text, sink) orelse return null;
    defer parsed.deinit();

    if (parsed.value != .object) return null;
    var obj = parsed.value.object;

    // Qwen 3.5/3.6 MoE sometimes emits nested-name garbage like
    //   {"name":{"name":{"name":"write","arguments":{...}}}}
    // Walk down through up to a few levels of nested "name" objects to find the
    // leaf object that has a string name + arguments/parameters. Observed in the
    // wild with pi + Qwen3.6-35B in non-thinking mode.
    {
        var depth: u8 = 0;
        while (depth < 4) : (depth += 1) {
            const nv = obj.get("name") orelse return null;
            switch (nv) {
                .string => break,
                .object => |inner| obj = inner,
                else => return null,
            }
        }
    }

    const name_val = obj.get("name") orelse return null;
    if (name_val != .string) return null;

    const args_str: []const u8 = blk: {
        if (obj.get("arguments") orelse obj.get("parameters")) |args_val| {
            break :blk switch (args_val) {
                .object => std.json.Stringify.valueAlloc(allocator, args_val, .{}) catch return null,
                .string => |s| allocator.dupe(u8, s) catch return null,
                else => return null,
            };
        }
        // Flat shape (e.g. Qwen MoE): {"name":"shell","command":"ls"} —
        // parameters live at top level. Synthesize an arguments object from
        // every non-metadata key.
        var flat_map: std.json.ObjectMap = .empty;
        defer flat_map.deinit(allocator);
        var it = obj.iterator();
        while (it.next()) |entry| {
            const k = entry.key_ptr.*;
            if (std.mem.eql(u8, k, "name") or
                std.mem.eql(u8, k, "id") or
                std.mem.eql(u8, k, "type"))
            {
                continue;
            }
            flat_map.put(allocator, k, entry.value_ptr.*) catch return null;
        }
        if (flat_map.count() == 0) return null;
        const flat_value = std.json.Value{ .object = flat_map };
        break :blk std.json.Stringify.valueAlloc(allocator, flat_value, .{}) catch return null;
    };

    return .{
        .name = allocator.dupe(u8, name_val.string) catch {
            allocator.free(args_str);
            return null;
        },
        .arguments = args_str,
    };
}

/// Run known Qwen-MoE-broken-JSON repairs in sequence; return the first
/// successfully-repaired string (allocator-owned), or null if none match.
fn repairBrokenToolCallJson(allocator: std.mem.Allocator, text: []const u8) ?[]const u8 {
    if (repairFlatBraceToolCallJson(allocator, text)) |s| return s;
    if (repairUnquotedArgsKey(allocator, text)) |s| return s;
    return null;
}

/// Repair `{"name":"x", arguments":{...}}` (missing OPENING quote on
/// `arguments`/`parameters`) by injecting the quote.
pub fn repairUnquotedArgsKey(allocator: std.mem.Allocator, text: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, text, " \t\n\r");
    // Look for the unquoted-key pattern. Both `arguments` and `parameters`
    // have been observed; both are short fixed strings, so direct search is fine.
    const candidates = [_][]const u8{ ", arguments\":", ",arguments\":", ", parameters\":", ",parameters\":" };
    for (candidates) |needle| {
        if (std.mem.indexOf(u8, trimmed, needle)) |at| {
            const insert_at = at + 1; // right after the comma
            // Skip leading whitespace after the comma so the injected `"` lands on the identifier.
            var p = insert_at;
            while (p < trimmed.len and (trimmed[p] == ' ' or trimmed[p] == '\t')) p += 1;
            return std.fmt.allocPrint(allocator, "{s}\"{s}", .{ trimmed[0..p], trimmed[p..] }) catch null;
        }
    }
    return null;
}

/// Repair the Qwen-MoE-broken shape `{"name":"x", {"k":"v"}}` by injecting
/// the missing `"arguments":` key between the comma and the inner object.
/// Returns an allocator-owned repaired JSON string, or null if the pattern
/// doesn't match.
fn repairFlatBraceToolCallJson(allocator: std.mem.Allocator, text: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, text, " \t\n\r");
    if (trimmed.len < 4 or trimmed[0] != '{') return null;

    // Locate `"name"` key.
    const name_at = std.mem.indexOf(u8, trimmed, "\"name\"") orelse return null;
    var p = name_at + 6;
    while (p < trimmed.len and (trimmed[p] == ' ' or trimmed[p] == '\t')) p += 1;
    if (p >= trimmed.len or trimmed[p] != ':') return null;
    p += 1;
    while (p < trimmed.len and (trimmed[p] == ' ' or trimmed[p] == '\t')) p += 1;
    if (p >= trimmed.len or trimmed[p] != '"') return null;

    // Skip the string value.
    p += 1;
    while (p < trimmed.len and trimmed[p] != '"') {
        if (trimmed[p] == '\\' and p + 1 < trimmed.len) p += 2 else p += 1;
    }
    if (p >= trimmed.len) return null;
    p += 1;

    // Expect `, {` (any whitespace).
    while (p < trimmed.len and (trimmed[p] == ' ' or trimmed[p] == '\t' or trimmed[p] == '\n')) p += 1;
    if (p >= trimmed.len or trimmed[p] != ',') return null;
    p += 1;
    while (p < trimmed.len and (trimmed[p] == ' ' or trimmed[p] == '\t' or trimmed[p] == '\n')) p += 1;
    if (p >= trimmed.len or trimmed[p] != '{') return null;

    return std.fmt.allocPrint(allocator, "{s}\"arguments\":{s}", .{ trimmed[0..p], trimmed[p..] }) catch null;
}

/// Strip one layer of outer braces from a `{{…}}`-wrapped JSON object. Models
/// sometimes emit args with a doubled brace layer (a literal-brace artifact from
/// Jinja `{{ }}` templates). Only touches strings that start with `{{` and end
/// with `}}`, so well-formed single-brace JSON passes through unchanged.
pub fn unwrapDoubleBraces(s: []const u8) []const u8 {
    if (s.len >= 4 and std.mem.startsWith(u8, s, "{{") and std.mem.endsWith(u8, s, "}}")) {
        return s[1 .. s.len - 1];
    }
    return s;
}

test "looseEmitString: the 16-byte ordinary-run copy matches the per-byte walk" {
    const testing = std.testing;
    const a = testing.allocator;
    const Scalar = struct {
        fn emit(allocator: std.mem.Allocator, out: *std.ArrayList(u8), body: []const u8, start: usize, ctx: LooseStringCtx) LooseError!usize {
            try out.append(allocator, '"');
            var i = start + 1;
            while (i < body.len) {
                const c = body[i];
                if (c == '\\') {
                    if (i + 1 >= body.len) {
                        try out.appendSlice(allocator, "\\\\");
                        i += 1;
                        continue;
                    }
                    const n = body[i + 1];
                    switch (n) {
                        '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => {
                            try out.append(allocator, '\\');
                            try out.append(allocator, n);
                            i += 2;
                        },
                        'u' => {
                            if (i + 6 <= body.len and looseIsHex4(body[i + 2 .. i + 6])) {
                                try out.appendSlice(allocator, body[i .. i + 6]);
                                i += 6;
                            } else {
                                try out.appendSlice(allocator, "\\\\");
                                i += 1;
                            }
                        },
                        else => {
                            try out.appendSlice(allocator, "\\\\");
                            i += 1;
                        },
                    }
                    continue;
                }
                if (c == '"') {
                    const j = looseSkipWs(body, i + 1);
                    const is_close = switch (ctx) {
                        .key => j < body.len and body[j] == ':',
                        .object_value => j >= body.len or body[j] == ',' or body[j] == '}',
                        .array_value => j >= body.len or body[j] == ',' or body[j] == ']',
                    };
                    if (is_close) {
                        try out.append(allocator, '"');
                        return i + 1;
                    }
                    try out.appendSlice(allocator, "\\\"");
                    i += 1;
                    continue;
                }
                if (c < 0x20) {
                    switch (c) {
                        '\n' => try out.appendSlice(allocator, "\\n"),
                        '\t' => try out.appendSlice(allocator, "\\t"),
                        '\r' => try out.appendSlice(allocator, "\\r"),
                        0x08 => try out.appendSlice(allocator, "\\b"),
                        0x0c => try out.appendSlice(allocator, "\\f"),
                        else => {
                            var buf: [6]u8 = undefined;
                            const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c}) catch unreachable;
                            try out.appendSlice(allocator, esc);
                        },
                    }
                    i += 1;
                    continue;
                }
                try out.append(allocator, c);
                i += 1;
            }
            try out.append(allocator, '"');
            return i;
        }
    }.emit;

    var want: std.ArrayList(u8) = .empty;
    defer want.deinit(a);
    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(a);
    const check = struct {
        fn run(allocator: std.mem.Allocator, want_buf: *std.ArrayList(u8), got_buf: *std.ArrayList(u8), body: []const u8, ctx: LooseStringCtx) !void {
            want_buf.clearRetainingCapacity();
            got_buf.clearRetainingCapacity();
            const want_end = try Scalar(allocator, want_buf, body, 0, ctx);
            const got_end = try looseEmitString(allocator, got_buf, body, 0, ctx);
            try testing.expectEqual(want_end, got_end);
            try testing.expectEqualSlices(u8, want_buf.items, got_buf.items);
        }
    }.run;

    // 1. Every 1-byte payload in every context, plus every 2-byte pair touching any special
    //    escape/quote/control/delimiter/hex/non-ASCII boundary byte.
    const special_bytes = [_]u8{
        0x00, 0x01, 0x08, 0x09, 0x0a, 0x0c, 0x0d, 0x1f,
        ' ',  '"',  '/',  '0',  '9',  ':',  'A',  'F',
        '\\', ']',  'a',  'b',  'f',  'n',  'q',  'r',
        't',  'u',  '{',  ',',  '}',  0x7f, 0x80, 0xc3,
        0xff,
    };
    var triple: [3]u8 = undefined;
    for (0..256) |b0| {
        triple[0] = '"';
        triple[1] = @intCast(b0);
        for ([_]LooseStringCtx{ .key, .object_value, .array_value }) |ctx| try check(a, &want, &got, triple[0..2], ctx);
        for (special_bytes) |b1| {
            triple[2] = b1;
            for ([_]LooseStringCtx{ .key, .object_value, .array_value }) |ctx| try check(a, &want, &got, triple[0..3], ctx);
        }
    }
    for (special_bytes) |b0| {
        triple[0] = '"';
        triple[1] = b0;
        for (0..256) |b1| {
            triple[2] = @intCast(b1);
            for ([_]LooseStringCtx{ .key, .object_value, .array_value }) |ctx| try check(a, &want, &got, triple[0..3], ctx);
        }
    }

    // 2. Random bodies over ordinary bytes, escapes, quotes and control bytes, at every edge length.
    var prng = std.Random.DefaultPrng.init(0x10_57_0001);
    const rnd = prng.random();
    const alphabet = "abcdefXYZ019 \t\n\r\"\\/ubfnrtq{}[],:\x00\x01\x08\x0c\x7f\xc3\xa9\xf0\x9f\x98\x80";
    for ([_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129 }) |n| {
        for (0..16) |_| {
            const body = try a.alloc(u8, n);
            defer a.free(body);
            for (body) |*c| c.* = alphabet[rnd.uintLessThan(usize, alphabet.len)];
            for ([_]LooseStringCtx{ .key, .object_value, .array_value }) |ctx| try check(a, &want, &got, body, ctx);
        }
    }

    // 3. Adversarial: long ordinary runs straddling every 16-byte boundary, and a run that ends
    //    exactly on a boundary followed by a quote, a backslash and a control byte.
    for ([_]usize{ 15, 16, 17, 31, 32, 33, 47, 48, 49 }) |n| {
        const body = try a.alloc(u8, n);
        defer a.free(body);
        @memset(body, 'q');
        for ([_]LooseStringCtx{ .key, .object_value, .array_value }) |ctx| try check(a, &want, &got, body, ctx);
        for ([_]u8{ '"', '\\', 0x01, 0x7f, 0xc3 }) |tail| {
            @memset(body, 'q');
            body[n - 1] = tail;
            for ([_]LooseStringCtx{ .key, .object_value, .array_value }) |ctx| try check(a, &want, &got, body, ctx);
        }
    }
}

test "looseRepairToolCallJson and looseRepairContainer leak zero memory on OOM (including toOwnedSlice)" {
    const testing = std.testing;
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

    const inputs = [_]struct { container: bool, raw: []const u8 }{
        .{ .container = false, .raw = "{\"name\":\"edit\",\"arguments\":{\"path\":\"a\nb\"}}" },
        .{ .container = true, .raw = "[{\"oldText\":\"a\nb\",\"newText\":\"c\"}]" },
    };

    for (inputs) |inp| {
        const needed = blk: {
            var fa = testing.FailingAllocator.init(det_alloc.allocator(), .{});
            const repaired = (if (inp.container)
                looseRepairContainer(fa.allocator(), inp.raw)
            else
                looseRepairToolCallJson(fa.allocator(), inp.raw)) orelse return error.ExpectedRepair;
            fa.allocator().free(repaired);
            break :blk fa.alloc_index;
        };
        try testing.expect(needed >= 2); // at least buffer grow + toOwnedSlice fallback
        for (0..needed) |fail_index| {
            var fa = testing.FailingAllocator.init(det_alloc.allocator(), .{ .fail_index = fail_index });
            const repaired = if (inp.container)
                looseRepairContainer(fa.allocator(), inp.raw)
            else
                looseRepairToolCallJson(fa.allocator(), inp.raw);
            try testing.expect(repaired == null);
            try testing.expectEqual(fa.allocated_bytes, fa.freed_bytes);
        }
    }
}

test "appendBareJsonCalls leaks zero memory on OOM across single object and array paths" {
    const testing = std.testing;
    const cases = [_][]const u8{
        "{\"name\":\"read\",\"arguments\":{\"path\":\"a.zig\"}}",
        "[{\"name\":\"read\",\"arguments\":{\"path\":\"a.zig\"}},{\"name\":\"edit\",\"arguments\":{\"path\":\"b.zig\"}}]",
    };
    for (cases) |raw| {
        const needed = blk: {
            var fa = testing.FailingAllocator.init(testing.allocator, .{});
            var calls: std.ArrayList(ParsedToolCall) = .empty;
            defer {
                for (calls.items) |tc| {
                    fa.allocator().free(tc.name);
                    fa.allocator().free(tc.arguments);
                }
                calls.deinit(fa.allocator());
            }
            _ = try appendBareJsonCalls(fa.allocator(), raw, &calls, .{});
            try testing.expect(calls.items.len >= 1);
            break :blk fa.alloc_index;
        };
        for (0..needed) |fail_idx| {
            var fa = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_idx });
            {
                var calls: std.ArrayList(ParsedToolCall) = .empty;
                defer {
                    for (calls.items) |tc| {
                        fa.allocator().free(tc.name);
                        fa.allocator().free(tc.arguments);
                    }
                    calls.deinit(fa.allocator());
                }
                _ = appendBareJsonCalls(fa.allocator(), raw, &calls, .{}) catch |err| {
                    try testing.expectEqual(error.OutOfMemory, err);
                };
            }
            try testing.expectEqual(fa.allocated_bytes, fa.freed_bytes);
        }
    }
}

fn truncatedJsonCallNameScalarRef(allocator: std.mem.Allocator, content: []const u8) std.mem.Allocator.Error!?[]u8 {
    const t = std.mem.trimStart(u8, content, " \t\n\r");
    if (!std.mem.startsWith(u8, t, "{")) return null;
    var depth: usize = 0;
    var i: usize = 0;
    var last_str: ?[]const u8 = null;
    var after_name_colon = false;
    while (i < t.len) : (i += 1) {
        const c = t[i];
        if (c == '"') {
            const start = i + 1;
            var j = start;
            while (j < t.len and t[j] != '"') : (j += 1) {
                if (t[j] == '\\') j += 1;
            }
            if (j >= t.len) return null;
            const quoted = t[i .. j + 1];
            if (depth == 1) {
                if (after_name_colon) return decodeJsonStringAlloc(allocator, quoted);
                last_str = quoted;
            }
            i = j;
            continue;
        }
        switch (c) {
            '{', '[' => {
                depth += 1;
                after_name_colon = false;
            },
            '}', ']' => {
                if (depth == 0) return null;
                depth -= 1;
            },
            ':' => if (depth == 1) {
                if (last_str) |k| after_name_colon = jsonKeyEqlName(k);
            },
            ',' => {
                after_name_colon = false;
                if (depth == 1) last_str = null;
            },
            ' ', '\t', '\n', '\r' => {},
            else => after_name_colon = false,
        }
    }
    return null;
}

fn jsonValueOpenAtEndScalarRef(text: []const u8) bool {
    var stack: [64]u8 = undefined;
    var depth: usize = 0;
    var i: usize = 0;
    sw: switch (JsonScanState.normal) {
        .normal => {
            while (i < text.len) : (i += 1) {
                switch (text[i]) {
                    '"' => {
                        i += 1;
                        continue :sw .in_string;
                    },
                    '{', '[' => |c| {
                        if (depth == stack.len) return false;
                        stack[depth] = if (c == '{') '}' else ']';
                        depth += 1;
                    },
                    '}', ']' => |c| {
                        if (depth == 0 or stack[depth - 1] != c) return false;
                        depth -= 1;
                        if (depth == 0) return false;
                    },
                    '<' => if (std.mem.startsWith(u8, text[i..], "</tool")) return false,
                    else => {},
                }
            }
            return depth > 0;
        },
        .in_string => {
            while (i < text.len) : (i += 1) {
                switch (text[i]) {
                    '\\' => {
                        i += 1;
                        continue :sw .escape;
                    },
                    '"' => {
                        i += 1;
                        continue :sw .normal;
                    },
                    else => {},
                }
            }
            return depth > 0;
        },
        .escape => {
            if (i >= text.len) return depth > 0;
            i += 1;
            continue :sw .in_string;
        },
    }
}

fn completeUnbalancedJsonObjectScalarRef(allocator: std.mem.Allocator, content: []const u8) ?[]u8 {
    const trimmed = std.mem.trim(u8, content, " \t\n\r");
    if (trimmed.len == 0 or trimmed[0] != '{') return null;
    var stack: [16]u8 = undefined;
    var depth: usize = 0;
    var idx: usize = 0;
    sw: switch (JsonScanState.normal) {
        .normal => {
            while (idx < trimmed.len) : (idx += 1) {
                switch (trimmed[idx]) {
                    '"' => {
                        idx += 1;
                        continue :sw .in_string;
                    },
                    '{' => {
                        if (depth == stack.len) return null;
                        stack[depth] = '}';
                        depth += 1;
                    },
                    '[' => {
                        if (depth == stack.len) return null;
                        stack[depth] = ']';
                        depth += 1;
                    },
                    '}', ']' => |c| {
                        if (depth == 0 or stack[depth - 1] != c) return null;
                        depth -= 1;
                        if (depth == 0) return null;
                    },
                    else => {},
                }
            }
        },
        .in_string => {
            while (idx < trimmed.len) : (idx += 1) {
                switch (trimmed[idx]) {
                    '\\' => {
                        idx += 1;
                        continue :sw .escape;
                    },
                    '"' => {
                        idx += 1;
                        continue :sw .normal;
                    },
                    else => {},
                }
            }
            return null;
        },
        .escape => {
            if (idx >= trimmed.len) return null;
            idx += 1;
            continue :sw .in_string;
        },
    }
    if (depth == 0) return null;
    var out = allocator.alloc(u8, trimmed.len + depth) catch return null;
    @memcpy(out[0..trimmed.len], trimmed);
    var i: usize = 0;
    while (i < depth) : (i += 1) {
        out[trimmed.len + i] = stack[depth - 1 - i];
    }
    return out;
}

fn balancedJsonArrayScalarRef(content: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, content, " \t\n\r");
    const start = std.mem.indexOfScalar(u8, trimmed, '[') orelse return null;
    var stack: [64]u8 = undefined;
    var depth: usize = 0;
    var i: usize = start;
    sw: switch (JsonScanState.normal) {
        .normal => {
            while (i < trimmed.len) : (i += 1) {
                switch (trimmed[i]) {
                    '"' => {
                        i += 1;
                        continue :sw .in_string;
                    },
                    '[', '{' => |c| {
                        if (depth == stack.len) return null;
                        stack[depth] = if (c == '[') ']' else '}';
                        depth += 1;
                    },
                    ']', '}' => |c| {
                        if (depth == 0 or stack[depth - 1] != c) return null;
                        depth -= 1;
                        if (depth == 0) return trimmed[start .. i + 1];
                    },
                    else => {},
                }
            }
            return null;
        },
        .in_string => {
            while (i < trimmed.len) : (i += 1) {
                switch (trimmed[i]) {
                    '\\' => {
                        i += 1;
                        continue :sw .escape;
                    },
                    '"' => {
                        i += 1;
                        continue :sw .normal;
                    },
                    else => {},
                }
            }
            return null;
        },
        .escape => {
            if (i >= trimmed.len) return null;
            i += 1;
            continue :sw .in_string;
        },
    }
}

test "TC6 parity: SIMD JSON scanners in json_repair match scalar references across lanes, edge cases, and 32 KiB payloads" {
    const testing = std.testing;
    const a = testing.allocator;

    const checkAll = struct {
        fn run(allocator: std.mem.Allocator, s: []const u8) !void {
            const want_name = try truncatedJsonCallNameScalarRef(allocator, s);
            defer if (want_name) |w| allocator.free(w);
            const got_name = try truncatedJsonCallName(allocator, s);
            defer if (got_name) |g| allocator.free(g);
            try testing.expectEqual(want_name != null, got_name != null);
            if (want_name) |w| try testing.expectEqualStrings(w, got_name.?);

            try testing.expectEqual(jsonValueOpenAtEndScalarRef(s), jsonValueOpenAtEnd(s));

            const want_comp = completeUnbalancedJsonObjectScalarRef(allocator, s);
            defer if (want_comp) |w| allocator.free(w);
            const got_comp = completeUnbalancedJsonObject(allocator, s);
            defer if (got_comp) |g| allocator.free(g);
            try testing.expectEqual(want_comp != null, got_comp != null);
            if (want_comp) |w| try testing.expectEqualStrings(w, got_comp.?);

            const want_arr = balancedJsonArrayScalarRef(s);
            const got_arr = balancedJsonArray(s);
            try testing.expectEqual(want_arr != null, got_arr != null);
            if (want_arr) |w| try testing.expectEqualStrings(w, got_arr.?);
        }
    }.run;

    // 1. Empty, normal, truncated, mismatched, escape-at-EOF, `</tool` inside vs outside strings.
    const samples = [_][]const u8{
        "",
        "   ",
        "{}",
        "[]",
        "{\"name\":\"write_file\",\"arguments\":{\"content\":\"hello",
        "{\"arguments\":{\"nested\":{\"name\":\"inner\",\"s\":\"0123456789abcdef\\\"</tool_call>\"}},\"name\":\"outer\"",
        "{\"name\": 123, \"name\": \"after_num\"",
        "{\"name\": \"\"",
        "{\"a\":\"0123456789abcde\\",
        "{\"a\":\"0123456789abcdef</tool_call>\" , \"b\": [1, 2",
        "{\"a\": 12345678901234567890} </tool_call>",
        "{\"a\": [1, 2, {\"b\": \"0123456789abcdef\\\"}\"}",
        "[{\"name\":\"a\",\"arguments\":{\"x\":\"0123456789abcdef\\\"[}]\"}},{\"name\":\"b\"}] extra",
        "[{\"name\":\"a\",\"arguments\":{\"x\":\"0123456789abcdef\"}},{\"name\":\"b\"",
        "[[[[[[[[[[[[[[[[[",
        "{]}",
        "[{]}",
        "[}",
        "{\"name\":\"r\\u0065ad\",\"arguments\":{\"path\":\"unfin",
        "{\"n\\u0061me\":\"r\\u0065ad\",\"arguments\":{\"path\":\"unfin",
    };
    for (samples) |s| try checkAll(a, s);

    // 2. Lane sweep 0..17 for escapes, quotes, brackets, and `</tool` across 16-byte vector boundaries.
    var lane_buf: [96]u8 = undefined;
    const markers = [_][]const u8{ "\"", "\\\"", "\\\\\"", "\\", "{", "}", "[", "]", "</tool", "</tool_call>" };
    for (markers) |m| {
        for (0..18) |lane| {
            @memset(&lane_buf, 'a');
            lane_buf[0] = '{';
            lane_buf[1] = '"';
            lane_buf[2] = 'x';
            lane_buf[3] = '"';
            lane_buf[4] = ':';
            lane_buf[5] = '"';
            @memcpy(lane_buf[6 + lane ..][0..m.len], m);
            lane_buf[48] = '"';
            lane_buf[49] = ',';
            @memcpy(lane_buf[50..][0..15], "\"name\":\"tool_x\"");
            for ([_]usize{ 24, 49, 65, 96 }) |cut| {
                try checkAll(a, lane_buf[0..cut]);
            }
        }
    }

    // 3. 32 KiB JSON payload (arguments before name, unbalanced object, and array of calls).
    {
        var big: std.ArrayList(u8) = .empty;
        defer big.deinit(a);
        try big.appendSlice(a, "{\"arguments\":{\"content\":\"");
        try big.appendNTimes(a, 'A', 16 * 1024);
        try big.appendSlice(a, "\\\"</tool_call>\\\\");
        try big.appendNTimes(a, 'B', 16 * 1024);
        try big.appendSlice(a, "\"},\"name\":\"write_file\"");
        try checkAll(a, big.items);

        try big.append(a, '}');
        try checkAll(a, big.items);
    }
    {
        var arr: std.ArrayList(u8) = .empty;
        defer arr.deinit(a);
        try arr.appendSlice(a, "[{\"name\":\"write\",\"arguments\":{\"c\":\"");
        try arr.appendNTimes(a, 'Z', 32 * 1024);
        try arr.appendSlice(a, "\"}},{\"name\":\"read\",\"arguments\":{\"p\":\"a.zig\"}}]");
        try checkAll(a, arr.items);
        try checkAll(a, arr.items[0 .. arr.items.len - 5]);
    }
}

test "repro: balancedJsonArray rejects mismatched closers" {
    const testing = std.testing;
    try testing.expectEqual(@as(?[]const u8, null), balancedJsonArray("[{]}"));
    try testing.expectEqual(@as(?[]const u8, null), balancedJsonArray("[}"));
    try testing.expectEqual(@as(?[]const u8, null), balancedJsonArray("[{\"a\":[1,2}]"));
    try testing.expectEqualStrings("[{\"a\":[1,2]}]", balancedJsonArray("[{\"a\":[1,2]}] tail").?);
}

test "repro: truncatedJsonCallName unescapes JSON-escaped tool names and keys" {
    const testing = std.testing;
    const a = testing.allocator;
    const n1 = (try truncatedJsonCallName(a, "{\"name\":\"r\\u0065ad\",\"arguments\":{\"path\":\"unfin")).?;
    defer a.free(n1);
    try testing.expectEqualStrings("read", n1);

    const n2 = (try truncatedJsonCallName(a, "{\"n\\u0061me\":\"a\\/b\",\"arguments\":{\"x\":\"unfin")).?;
    defer a.free(n2);
    try testing.expectEqualStrings("a/b", n2);

    try testing.expectEqual(@as(?[]u8, null), try truncatedJsonCallName(a, "{\"name\":\"bad\\qescape\",\"x\":\"unfin"));
}
