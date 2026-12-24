//! Pure tool-call dialect syntax, data types, and parameter value-span scanners.
//! Shared leaf below `tool_reading`, `think_tags`, `tool_calls`, `tool_schema`,
//! and `chat`, importing only `std` and `reply_tags.zig` so the entire chat/parse
//! subsystem stays strictly acyclic.
const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;
const reply_tags = @import("reply_tags.zig");
const abi = @import("text_chat_abi.zig");
const tagLenAt = reply_tags.callTagLenAt;

const V16 = @Vector(16, u8);

inline fn maskOf16(v: @Vector(16, bool)) u16 {
    const raw: u16 = @bitCast(v);
    return if (comptime builtin.cpu.arch.endian() == .big) @bitReverse(raw) else raw;
}

/// A tool-call family a chat template teaches (`chat.callDialect`).
pub const Dialect = abi.Dialect;

pub const MISTRAL_CALL_OPEN = "[TOOL_CALLS]";
pub const MISTRAL_CALL_ID = "[CALL_ID]";
pub const MISTRAL_ARGS_OPEN = "[ARGS]";

pub const MistralCallSpan = struct {
    name: []const u8,
    args_start: usize,
    end: ?usize,
};

pub fn isMistralNameByte(b: u8) bool {
    return b != '[' and b != ']' and !std.ascii.isWhitespace(b) and !std.ascii.isControl(b);
}

pub fn isMistralAtom(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |b| if (!isMistralNameByte(b)) return false;
    return true;
}

/// Parse one `[TOOL_CALLS]NAME([CALL_ID]ID)?[ARGS]+{...}` call at `at`.
/// Returns null if `text[at..]` does not open with `[TOOL_CALLS]`, lacks `[ARGS]`, has an invalid/empty name or
/// call id, has extra header text or repeated `[CALL_ID]`, or crosses another `[TOOL_CALLS]` before `[ARGS]`.
/// Tolerates repeated consecutive `[ARGS]` markers (e.g. quantized control-token stutter `[ARGS][ARGS]{...}`).
/// `end` is the byte offset just past the balanced `}`, or null if the JSON object is missing or incomplete.
pub fn mistralCallSpan(text: []const u8, at: usize) ?MistralCallSpan {
    if (!std.mem.startsWith(u8, text[at..], MISTRAL_CALL_OPEN)) return null;
    const name_start = skipSpace(text, at + MISTRAL_CALL_OPEN.len);
    const args_pos = std.mem.indexOfPos(u8, text, name_start, MISTRAL_ARGS_OPEN) orelse return null;
    if (std.mem.indexOfPos(u8, text[0..args_pos], name_start, MISTRAL_CALL_OPEN) != null) return null;
    const header = text[name_start..args_pos];
    const name = if (std.mem.indexOf(u8, header, MISTRAL_CALL_ID)) |cid| blk: {
        const name_part = std.mem.trim(u8, header[0..cid], " \t\r\n");
        const id_part = std.mem.trim(u8, header[cid + MISTRAL_CALL_ID.len ..], " \t\r\n");
        if (std.mem.indexOf(u8, id_part, MISTRAL_CALL_ID) != null) return null;
        if (!isMistralAtom(id_part)) return null;
        break :blk name_part;
    } else std.mem.trim(u8, header, " \t\r\n");
    if (!isMistralAtom(name)) return null;
    var json_start = skipSpace(text, args_pos + MISTRAL_ARGS_OPEN.len);
    while (std.mem.startsWith(u8, text[json_start..], MISTRAL_ARGS_OPEN)) {
        json_start = skipSpace(text, json_start + MISTRAL_ARGS_OPEN.len);
    }
    if (json_start >= text.len or text[json_start] != '{') {
        return .{ .name = name, .args_start = json_start, .end = null };
    }
    const obj = balancedJsonObject(text[json_start..]) orelse {
        return .{ .name = name, .args_start = json_start, .end = null };
    };
    return .{ .name = name, .args_start = json_start, .end = json_start + obj.len };
}

pub fn mistralCallEnd(text: []const u8, at: usize) ?usize {
    const span = mistralCallSpan(text, at) orelse return null;
    return span.end;
}

pub const ParsedToolCall = abi.ParsedToolCall;

pub fn freeParsedCalls(calls: []ParsedToolCall) void {
    for (calls) |tc| {
        testing.allocator.free(tc.name);
        testing.allocator.free(tc.arguments);
    }
    testing.allocator.free(calls);
}

/// True when `s` strict-parses as a JSON object. Cheap arbiter for the
/// parseToolCalls safety net.
pub fn jsonIsValidObject(allocator: std.mem.Allocator, s: []const u8) bool {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, s, .{}) catch return false;
    defer parsed.deinit();
    return parsed.value == .object;
}

/// JSON read so that a rewrite never reprints a number (every number stays its spelling, `1.50` is not `1.5`)
/// and duplicate keys resolve last-wins rather than failing with `error.DuplicateField`.
pub fn parseArgs(allocator: std.mem.Allocator, text: []const u8) !std.json.Parsed(std.json.Value) {
    return std.json.parseFromSlice(std.json.Value, allocator, text, .{
        .parse_numbers = false,
        .duplicate_field_behavior = .use_last,
    });
}

/// Return the substring of `content` covering the first brace-balanced JSON
/// object, or null if no balanced object is present. Handles quoted strings
/// (so `}` inside a string doesn't close the object) and escape sequences.
/// Used to tolerate the DSV4 `{"…"}}` extra-trailing-`}` artifact.
pub fn balancedJsonObject(content: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, content, " \t\n\r");
    const start = std.mem.indexOfScalar(u8, trimmed, '{') orelse return null;
    const v_quote: V16 = @splat('"');
    const v_bslash: V16 = @splat('\\');
    const v_lbrace: V16 = @splat('{');
    const v_rbrace: V16 = @splat('}');
    var depth: i32 = 0;
    var in_string: bool = false;
    var escape: bool = false;
    var i: usize = start;
    while (i < trimmed.len) {
        if (escape) {
            escape = false;
            i += 1;
            continue;
        }
        if (in_string) {
            while (i + 16 <= trimmed.len) {
                const v: V16 = trimmed[i..][0..16].*;
                const hit = maskOf16(v == v_quote) | maskOf16(v == v_bslash);
                if (hit != 0) {
                    i += @ctz(hit);
                    break;
                }
                i += 16;
            }
            if (i >= trimmed.len) break;
            const c = trimmed[i];
            i += 1;
            if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        while (i + 16 <= trimmed.len) {
            const v: V16 = trimmed[i..][0..16].*;
            const hit = maskOf16(v == v_quote) | maskOf16(v == v_lbrace) | maskOf16(v == v_rbrace);
            if (hit != 0) {
                i += @ctz(hit);
                break;
            }
            i += 16;
        }
        if (i >= trimmed.len) break;
        const c = trimmed[i];
        i += 1;
        if (c == '"') {
            in_string = true;
        } else if (c == '{') {
            depth += 1;
        } else if (c == '}') {
            depth -= 1;
            if (depth == 0) return trimmed[start..i];
            if (depth < 0) return null; // mismatched — give up
        }
    }
    return null;
}

/// Does the parsed OpenAI-shaped tools array declare a function with this name?
/// Accepts both the wrapped ({"type":"function","function":{…}}) and flat
/// forms, mirroring `toolParametersFor`. A non-array root returns TRUE so an
/// odd schema never drops a call.
pub fn toolNameIsDeclaredInValue(tools: std.json.Value, name: []const u8) bool {
    if (tools != .array) return true;
    for (tools.array.items) |tool_val| {
        if (tool_val != .object) continue;
        const func = blk: {
            if (tool_val.object.get("function")) |f| {
                if (f == .object) break :blk f.object;
            }
            break :blk tool_val.object;
        };
        const nv = func.get("name") orelse continue;
        if (nv == .string and std.mem.eql(u8, nv.string, name)) return true;
    }
    return false;
}

/// Does the OpenAI-shaped tools array declare a function with this name?
/// Accepts both the wrapped ({"type":"function","function":{…}}) and flat
/// forms, mirroring `toolParametersFor`. An unparseable/odd `tools_json`
/// returns TRUE — never drop a call because OUR schema parse failed.
pub fn toolNameIsDeclared(allocator: std.mem.Allocator, tools_json: []const u8, name: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, tools_json, .{}) catch return true;
    defer parsed.deinit();
    return toolNameIsDeclaredInValue(parsed.value, name);
}

/// JSON's number grammar; `parseFloat` is wider (`Infinity`, `0755`, `.5`) and the literal is spliced UNQUOTED.
pub fn isJsonNumber(s: []const u8) bool {
    var i: usize = 0;
    if (i < s.len and s[i] == '-') i += 1;
    if (i >= s.len or !std.ascii.isDigit(s[i])) return false;
    if (s[i] == '0') {
        i += 1;
    } else {
        while (i < s.len and std.ascii.isDigit(s[i])) i += 1;
    }
    if (i < s.len and s[i] == '.') {
        i += 1;
        if (i >= s.len or !std.ascii.isDigit(s[i])) return false;
        while (i < s.len and std.ascii.isDigit(s[i])) i += 1;
    }
    if (i < s.len and (s[i] == 'e' or s[i] == 'E')) {
        i += 1;
        if (i < s.len and (s[i] == '+' or s[i] == '-')) i += 1;
        if (i >= s.len or !std.ascii.isDigit(s[i])) return false;
        while (i < s.len and std.ascii.isDigit(s[i])) i += 1;
    }
    return i == s.len;
}

pub fn skipSpace(text: []const u8, from: usize) usize {
    var i = from;
    if (i >= text.len or !std.ascii.isWhitespace(text[i])) return i;
    i += 1;
    if (i >= text.len or !std.ascii.isWhitespace(text[i])) return i;
    i += 1;
    const sp: V16 = @splat(' ');
    const lo: V16 = @splat(0x09);
    const span: V16 = @splat(0x0D - 0x09);
    while (i + 16 <= text.len) : (i += 16) {
        const v: V16 = text[i..][0..16].*;
        const ws: @Vector(16, bool) = (v == sp) | ((v -% lo) <= span);
        if (!@reduce(.And, ws)) return i + std.simd.firstTrue(~ws).?;
    }
    while (i < text.len and std.ascii.isWhitespace(text[i])) i += 1;
    return i;
}

// ── DeepSeek-V4 native DSML markers ──
// `｜` is the FULLWIDTH vertical bar (U+FF5C, 3 bytes) — the dsml_token "｜DSML｜" appears in no other family.
// V4.1 puts a space before every tag name (`<｜DSML｜ invoke`); both spellings parse.

pub const DsmlTag = struct { open: []const u8, name: []const u8 };
pub const DSML_INVOKE_TAG: DsmlTag = .{ .open = "<｜DSML｜", .name = "invoke" };
pub const DSML_INVOKE_CLOSE: DsmlTag = .{ .open = "</｜DSML｜", .name = "invoke>" };
pub const DSML_PARAM_TAG: DsmlTag = .{ .open = "<｜DSML｜", .name = "parameter" };
pub const DSML_PARAM_CLOSE: DsmlTag = .{ .open = "</｜DSML｜", .name = "parameter>" };
pub const DSML_CALLS_CLOSE: DsmlTag = .{ .open = "</｜DSML｜", .name = "calls>" };
pub const DSML_TOOL_CALLS_CLOSE: DsmlTag = .{ .open = "</｜DSML｜", .name = "tool_calls>" };
pub const DSML_FUNCTION_CALLS_CLOSE: DsmlTag = .{ .open = "</｜DSML｜", .name = "function_calls>" };

pub const DsmlHit = struct { at: usize, end: usize };

pub fn dsmlFind(text: []const u8, from: usize, comptime tag: DsmlTag) ?DsmlHit {
    var p = from;
    while (std.mem.indexOfPos(u8, text, p, tag.open)) |at| {
        if (dsmlAt(text, at, tag)) |end| return .{ .at = at, .end = end };
        p = at + 1;
    }
    return null;
}

/// The end of `tag` when it starts at `at`.
pub fn dsmlAt(text: []const u8, at: usize, comptime tag: DsmlTag) ?usize {
    if (!std.mem.startsWith(u8, text[at..], tag.open)) return null;
    var q = at + tag.open.len;
    if (q < text.len and text[q] == ' ') q += 1;
    if (!std.mem.startsWith(u8, text[q..], tag.name)) return null;
    return q + tag.name.len;
}

/// The parameter close that ends the value starting at `vstart`: the first one the next parameter or the call's close
/// follows (a value may spell any tag, its own close included); with none, the first close.
pub fn dsmlParamClose(text: []const u8, vstart: usize) ?DsmlHit {
    var from = vstart;
    while (dsmlFind(text, from, DSML_PARAM_CLOSE)) |hit| : (from = hit.at + 1) {
        if (dsmlParamEndsAt(text, hit.end)) return hit;
    }
    return dsmlFind(text, vstart, DSML_PARAM_CLOSE);
}

fn dsmlParamEndsAt(text: []const u8, p: usize) bool {
    var i = skipSpace(text, p);
    if (i == text.len) return true;
    if (dsmlAt(text, i, DSML_PARAM_TAG) != null or dsmlAt(text, i, DSML_INVOKE_TAG) != null) return true;
    var closed = false;
    while (true) {
        const end = dsmlAt(text, i, DSML_INVOKE_CLOSE) orelse dsmlAt(text, i, DSML_CALLS_CLOSE) orelse dsmlAt(text, i, DSML_TOOL_CALLS_CLOSE) orelse dsmlAt(text, i, DSML_FUNCTION_CALLS_CLOSE) orelse break;
        closed = true;
        i = skipSpace(text, end);
    }
    return closed and dsmlAt(text, i, DSML_PARAM_CLOSE) == null;
}

fn isAttrNameBoundaryBefore(seg: []const u8, at: usize) bool {
    if (at == 0) return true;
    const before = seg[at - 1];
    return !(std.ascii.isAlphanumeric(before) or before == '_' or before == '-');
}

/// Tolerant quoted-attribute extraction from a tag-attribute segment:
/// `name="X"` / `name='X'` / mangled unquoted `name=X` (to whitespace/`>`).
/// Walks left-to-right outside quoted values so `key=` inside another attribute's
/// quoted value cannot spoof a real attribute.
pub fn dsmlAttr(seg: []const u8, comptime key: []const u8) ?[]const u8 {
    const pat = key ++ "=";
    var i: usize = 0;
    while (i < seg.len) {
        const c = seg[i];
        if (c == '"' or c == '\'') {
            const close = std.mem.indexOfScalarPos(u8, seg, i + 1, c) orelse return null;
            i = close + 1;
            continue;
        }
        if (c == '>') return null;
        if (std.mem.startsWith(u8, seg[i..], pat) and isAttrNameBoundaryBefore(seg, i)) {
            var v = i + pat.len;
            if (v >= seg.len) return null;
            const q = seg[v];
            if (q == '"' or q == '\'') {
                v += 1;
                const end = std.mem.indexOfScalarPos(u8, seg, v, q) orelse seg.len;
                return seg[v..end];
            }
            const end = std.mem.indexOfAnyPos(u8, seg, v, " \t\n>") orelse seg.len;
            return seg[v..end];
        }
        i += 1;
    }
    return null;
}

// ── Bare <invoke> / <function_calls> dialect ──

pub const InvokeDialect = struct {
    invoke: []const u8,
    param: []const u8,
    param_close: []const u8,
    invoke_close: []const u8,
    /// Not the model's own dialect: kept only when it names a declared tool (`filterInferredBySchema`).
    inferred: bool,
};

/// Claude's spelling of the same grammar (`<function_calls><invoke name="X"><parameter name="k">`),
/// which models trained on Claude transcripts emit in place of their own.
pub const BARE_INVOKE: InvokeDialect = .{ .invoke = "<invoke", .param = "<parameter", .param_close = "</parameter>", .invoke_close = "</invoke>", .inferred = true };
pub const FUNCTION_CALLS_TAG = "<function_calls>";

// ── ATEM (<atem:function_calls> / <atem:invoke> / <atem:parameter>) dialect ──

pub const ATEM_CALLS_OPEN = "<atem:function_calls>";
pub const ATEM_CALLS_CLOSE = "</atem:function_calls>";
pub const ATEM_INVOKE: InvokeDialect = .{
    .invoke = "<atem:invoke",
    .param = "<atem:parameter",
    .param_close = "</atem:parameter>",
    .invoke_close = "</atem:invoke>",
    .inferred = false,
};

/// Single-pass XML attribute entity unescaper matching Glimmer's `esc_attr`:
/// `&quot;` -> `"`, `&#39;` / `&apos;` -> `'`, `&lt;` -> `<`, `&gt;` -> `>`, `&amp;` -> `&`.
/// Returns an owned slice (always caller-freed) without double-unescaping `&amp;quot;`.
pub fn unescapeXmlAttr(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    if (std.mem.indexOfScalar(u8, raw, '&') == null) return allocator.dupe(u8, raw);
    const entities = [_]struct { seq: []const u8, ch: u8 }{
        .{ .seq = "&quot;", .ch = '"' },
        .{ .seq = "&#39;", .ch = '\'' },
        .{ .seq = "&apos;", .ch = '\'' },
        .{ .seq = "&lt;", .ch = '<' },
        .{ .seq = "&gt;", .ch = '>' },
        .{ .seq = "&amp;", .ch = '&' },
    };
    var out = try std.ArrayList(u8).initCapacity(allocator, raw.len);
    errdefer out.deinit(allocator);
    var i: usize = 0;
    while (i < raw.len) {
        if (raw[i] == '&') {
            const rest = raw[i..];
            for (entities) |ent| {
                if (std.mem.startsWith(u8, rest, ent.seq)) {
                    out.appendAssumeCapacity(ent.ch);
                    i += ent.seq.len;
                    break;
                }
            } else {
                out.appendAssumeCapacity('&');
                i += 1;
            }
            continue;
        }
        out.appendAssumeCapacity(raw[i]);
        i += 1;
    }
    return out.toOwnedSlice(allocator);
}

/// Append `raw` escaped with Glimmer's `esc_header` (and optionally `esc_attr` XML attribute entities)
/// matching `chat_template.jinja:17-35`.
pub fn appendAtemEscaped(allocator: std.mem.Allocator, out: *std.ArrayList(u8), raw: []const u8, comptime xml_attr: bool) !void {
    var i: usize = 0;
    while (i < raw.len) {
        const rest = raw[i..];
        if (std.mem.startsWith(u8, rest, "<|")) {
            try out.appendSlice(allocator, if (xml_attr) "&lt; |" else "< |");
            i += 2;
        } else if (std.mem.startsWith(u8, rest, "<image>")) {
            try out.appendSlice(allocator, if (xml_attr) "&lt; image&gt;" else "< image>");
            i += "<image>".len;
        } else if (std.mem.startsWith(u8, rest, "<video>")) {
            try out.appendSlice(allocator, if (xml_attr) "&lt; video&gt;" else "< video>");
            i += "<video>".len;
        } else {
            const c = raw[i];
            i += 1;
            if (c == '\r' or c == '\n') {
                try out.append(allocator, ' ');
            } else if (xml_attr) {
                switch (c) {
                    '&' => try out.appendSlice(allocator, "&amp;"),
                    '"' => try out.appendSlice(allocator, "&quot;"),
                    '\'' => try out.appendSlice(allocator, "&#39;"),
                    '<' => try out.appendSlice(allocator, "&lt;"),
                    '>' => try out.appendSlice(allocator, "&gt;"),
                    else => try out.append(allocator, c),
                }
            } else {
                try out.append(allocator, c);
            }
        }
    }
}

/// Linear monotonic cursor for ATEM `<atem:parameter>` / `</atem:parameter>` scanning.
pub const AtemParamCursor = struct {
    param_open: reply_tags.Next = .{ .needle = ATEM_INVOKE.param },
    param_close: reply_tags.Next = .{ .needle = ATEM_INVOKE.param_close },
    no_qualifying_close: bool = false,
};

fn atemTagFollows(body: []const u8, i: usize, comptime tag: []const u8) bool {
    return std.mem.startsWith(u8, body[i..], tag) and
        (i + tag.len == body.len or std.ascii.isWhitespace(body[i + tag.len]));
}

fn atemParamEndsAt(body: []const u8, p: usize) bool {
    var i = skipSpace(body, p);
    if (i == body.len or reply_tags.leadLenAt(body, i) > 0) return true;
    if (atemTagFollows(body, i, ATEM_INVOKE.param) or
        atemTagFollows(body, i, ATEM_INVOKE.invoke) or
        std.mem.startsWith(u8, body[i..], "<|eom|>") or
        std.mem.startsWith(u8, body[i..], "<|eot|>")) return true;
    var closed = false;
    while (true) {
        const close_len: usize = if (std.mem.startsWith(u8, body[i..], ATEM_INVOKE.invoke_close))
            ATEM_INVOKE.invoke_close.len
        else if (std.mem.startsWith(u8, body[i..], ATEM_CALLS_CLOSE))
            ATEM_CALLS_CLOSE.len
        else
            break;
        closed = true;
        i = skipSpace(body, i + close_len);
    }
    if (!closed) return false;
    return i == body.len or
        reply_tags.leadLenAt(body, i) > 0 or
        atemTagFollows(body, i, ATEM_INVOKE.invoke) or
        std.mem.startsWith(u8, body[i..], ATEM_CALLS_OPEN) or
        std.mem.startsWith(u8, body[i..], "<|eom|>") or
        std.mem.startsWith(u8, body[i..], "<|eot|>");
}

/// Linear closer scan for one ATEM parameter value starting at `vstart` via `reply_tags.Next`:
/// selects the first `</atem:parameter>` followed by the next parameter, call close, framing marker, or EOF;
/// falls back to the first `</atem:parameter>` if none qualifies.
pub fn atemParamClose(body: []const u8, vstart: usize, cursor: *AtemParamCursor) ?usize {
    const first = cursor.param_close.find(body, vstart) orelse return null;
    if (cursor.no_qualifying_close or atemParamEndsAt(body, first + ATEM_INVOKE.param_close.len)) return first;
    var probe = first + ATEM_INVOKE.param_close.len;
    while (cursor.param_close.find(body, probe)) |at| {
        if (atemParamEndsAt(body, at + ATEM_INVOKE.param_close.len)) return at;
        probe = at + ATEM_INVOKE.param_close.len;
    }
    cursor.no_qualifying_close = true;
    return first;
}

/// Next `<atem:parameter name="K">V</atem:parameter>` in `body` from `from` using a linear `AtemParamCursor`.
pub fn nextAtemParam(body: []const u8, from: usize, cursor: *AtemParamCursor) ?InvokeParam {
    var pos = from;
    while (cursor.param_open.find(body, pos)) |p| {
        const after = p + ATEM_INVOKE.param.len;
        const seg = body[after..];
        if (seg.len > 0 and !std.ascii.isWhitespace(seg[0])) {
            pos = after;
            continue;
        }
        const te = std.mem.indexOfScalar(u8, seg, '>') orelse return null;
        const pname = dsmlAttr(seg[0 .. te + 1], "name") orelse {
            pos = after;
            continue;
        };
        const vstart = after + te + 1;
        const vend = atemParamClose(body, vstart, cursor);
        return .{ .open = p, .name = pname, .vstart = vstart, .vend = vend };
    }
    return null;
}

/// First `</atem:invoke>` outside every ATEM parameter value, scanned linearly via `reply_tags.Next`.
pub fn atemInvokeCloserOutsideValue(body: []const u8) ?usize {
    var close_next: reply_tags.Next = .{ .needle = ATEM_INVOKE.invoke_close };
    var pcur: AtemParamCursor = .{};
    var closer = close_next.find(body, 0) orelse return null;
    var pos: usize = 0;
    while (true) {
        if (closer < pos) {
            closer = close_next.find(body, pos) orelse return null;
        }
        const param = nextAtemParam(body, pos, &pcur) orelse return closer;
        if (closer < param.open) return closer;
        const vend = param.vend orelse return null;
        pos = vend + ATEM_INVOKE.param_close.len;
    }
}

fn atemValueEndAt(text: []const u8, from: usize, at: usize) ?usize {
    var pcur: AtemParamCursor = .{};
    var pos = from;
    while (nextAtemParam(text, pos, &pcur)) |param| {
        if (param.open >= at) return null;
        const vend = param.vend orelse return never;
        if (at < vend) return vend;
        pos = vend + ATEM_INVOKE.param_close.len;
    }
    return null;
}

/// One `<parameter name="k">` of an invoke body: where its value starts and where it ends, with no end when the text
/// stops inside the value.
pub const InvokeParam = struct { open: usize, name: []const u8, vstart: usize, vend: ?usize };

/// The next parameter of `body` from `from`, null when none is left or its open tag was cut. A value runs to the first
/// parameter close, the one rule the parser, the call's end and the open-call finder all read.
pub fn nextInvokeParam(body: []const u8, from: usize, d: InvokeDialect) ?InvokeParam {
    var pos = from;
    while (std.mem.indexOfPos(u8, body, pos, d.param)) |p| {
        const after = p + d.param.len;
        const seg = body[after..];
        const te = std.mem.indexOfScalar(u8, seg, '>') orelse return null; // truncated open tag
        const pname = dsmlAttr(seg[0 .. te + 1], "name") orelse {
            pos = after;
            continue;
        };
        const vstart = after + te + 1;
        const vend = if (std.mem.indexOf(u8, body[vstart..], d.param_close)) |rel| vstart + rel else null;
        return .{ .open = p, .name = pname, .vstart = vstart, .vend = vend };
    }
    return null;
}

/// Where the call whose body is `body` ends: its first `invoke_close` outside every parameter value. A value that
/// spells the closer is the model's text, so the call ends after it; null when the text stops before the closer, inside
/// a value included.
pub fn invokeCloserOutsideValue(body: []const u8, d: InvokeDialect) ?usize {
    var closer = std.mem.indexOfPos(u8, body, 0, d.invoke_close) orelse return null;
    var pos: usize = 0;
    while (true) {
        if (closer < pos) {
            closer = std.mem.indexOfPos(u8, body, pos, d.invoke_close) orelse return null;
        }
        const param = nextInvokeParam(body, pos, d) orelse return closer;
        if (closer < param.open) return closer;
        const vend = param.vend orelse return null;
        pos = vend + d.param_close.len;
    }
}

/// Where the parameter value of the invoke text from `from` that `at` falls inside ends; null when `at` is in none.
fn invokeValueEndAt(text: []const u8, from: usize, at: usize) ?usize {
    var pos = from;
    while (nextInvokeParam(text, pos, BARE_INVOKE)) |param| {
        if (param.open >= at) return null;
        const vend = param.vend orelse return never;
        if (at < vend) return vend;
        pos = vend + BARE_INVOKE.param_close.len;
    }
    return null;
}

// ── <arg_value> boundaries ──

/// The `</arg_value>` that ends the value starting at `val_start`: the first the next key or the call's close
/// follows (a value may spell any tag, its own close included); with none, the first close.
pub fn argValueClose(reading: reply_tags.Reading, text: []const u8, val_start: usize) ?usize {
    var from = val_start;
    while (std.mem.indexOfPos(u8, text, from, "</arg_value")) |at| : (from = at + 1) {
        const len = tagLenAt(text[at..], "</arg_value") orelse continue;
        if (argValueEndsAt(reading, text, at + len)) return at;
    }
    return std.mem.indexOfPos(u8, text, val_start, "</arg_value");
}

fn argValueEndsAt(reading: reply_tags.Reading, text: []const u8, p: usize) bool {
    const i = skipSpace(text, p);
    if (i == text.len) return true;
    inline for (.{ "<arg_key", "<|", "</tool_calls:opensource>" }) |opener| {
        if (std.mem.startsWith(u8, text[i..], opener)) return true;
    }
    const lead = reply_tags.leadLenAt(text, i);
    if (if (reading == .call_token) lead > 0 and tagLenAt(text[i + lead ..], "<tool_call") != null else tagLenAt(text[i..], "<tool_call") != null) return true;
    const close = tagLenAt(text[i..], "</tool_call") orelse return false;
    return !std.mem.startsWith(u8, text[skipSpace(text, i + close)..], "</arg_");
}

// ── Hermes <parameter=...> boundaries ──

/// End of a `<parameter=…>` value: the first `</parameter>` that the next parameter or the call's close follows (a
/// value may spell any tag, its own close included); with none, the LAST close before the next opener.
pub fn hermesValueEnd(reading: reply_tags.Reading, body: []const u8, val_start: usize) ?usize {
    var from = val_start;
    while (std.mem.indexOfPos(u8, body, from, "</parameter>")) |at| : (from = at + 1) {
        if (hermesParamEndsAt(reading, body, at + "</parameter>".len)) return at;
    }
    const bound = std.mem.indexOfPos(u8, body, val_start, "<parameter=") orelse body.len;
    var best: ?usize = null;
    var i = val_start;
    while (std.mem.indexOfPos(u8, body, i, "</parameter>")) |at| {
        if (at >= bound) break;
        best = at;
        i = at + 1;
    }
    return best orelse std.mem.indexOfPos(u8, body, val_start, "</parameter>");
}

/// Whether a parameter may end at `p`, just past a `</parameter>`: the next parameter, or the call's close that no
/// further `</parameter>` follows, or the end of the text.
fn hermesParamEndsAt(reading: reply_tags.Reading, body: []const u8, p: usize) bool {
    var i = skipSpace(body, p);
    if (i == body.len) return true;
    inline for (.{ "<parameter=", "<function=" }) |opener| {
        if (std.mem.startsWith(u8, body[i..], opener)) return true;
    }
    const lead = reply_tags.leadLenAt(body, i);
    if (if (reading == .call_token) lead > 0 and std.mem.startsWith(u8, body[i + lead ..], "<tool_call>") else std.mem.startsWith(u8, body[i..], "<tool_call>")) return true;
    var closed = false;
    while (true) {
        const close = inline for (.{ "</function>", "</tool_call>" }) |c| {
            if (std.mem.startsWith(u8, body[i..], c)) break c;
        } else break;
        closed = true;
        i = skipSpace(body, i + close.len);
    }
    return closed and !std.mem.startsWith(u8, body[i..], "</parameter>");
}

/// If `at` falls inside a `<parameter=…>` value, the position just past that value's close; else null.
pub fn hermesParamSpanEnclosing(body: []const u8, at: usize) ?usize {
    const open = std.mem.lastIndexOf(u8, body[0..at], "<parameter=") orelse return null;
    const gt = std.mem.indexOfScalarPos(u8, body, open, '>') orelse return null;
    if (gt >= at) return null;
    const end = hermesValueEnd(.text, body, gt + 1) orelse return null;
    if (end <= at) return null;
    return end + "</parameter>".len;
}

// ── Quoted XML-style tag attributes ──

/// Extract `key="value"` or `key='value'` from an opening tag's attribute
/// span (the text strictly between the tag name and its closing `>`).
/// Walks left-to-right outside quoted values and requires a word boundary
/// before `key` so neither `data-name=` nor `other="name='evil'"` can match.
/// An unquoted `key=value` yields null, same as a missing key.
pub fn quotedAttrValue(tag_attrs: []const u8, key: []const u8) ?[]const u8 {
    if (key.len == 0) return null;
    var i: usize = 0;
    while (i < tag_attrs.len) {
        const c = tag_attrs[i];
        if (c == '"' or c == '\'') {
            const close = std.mem.indexOfScalarPos(u8, tag_attrs, i + 1, c) orelse return null;
            i = close + 1;
            continue;
        }
        if (c == '>') return null;
        if (i + key.len < tag_attrs.len and
            std.mem.startsWith(u8, tag_attrs[i..], key) and
            tag_attrs[i + key.len] == '=' and
            isAttrNameBoundaryBefore(tag_attrs, i))
        {
            const q_pos = i + key.len + 1;
            if (q_pos >= tag_attrs.len) return null;
            const quote = tag_attrs[q_pos];
            if (quote != '"' and quote != '\'') {
                i = q_pos;
                continue;
            }
            const val_start = q_pos + 1;
            const val_end_rel = std.mem.indexOfScalar(u8, tag_attrs[val_start..], quote) orelse return null;
            return tag_attrs[val_start .. val_start + val_end_rel];
        }
        i += 1;
    }
    return null;
}

// ── Unified closer-in-value predicates ──

/// How a dialect writes a parameter value, so a closer spelled inside one is told from the call's own.
pub const ValueSpans = enum {
    /// `<tool_call>`, `<tool …>`, `<tool_request>`: the body is JSON, Hermes' function tags, or GLM's `<arg_value>`.
    wrapper,
    dsml,
    invoke,
    /// Bare `<function=…>` (Hermes).
    function_tag,
    /// `[TOOL_CALLS]NAME([CALL_ID]ID)?[ARGS]{...}` JSON object body.
    mistral,
    /// `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>`.
    atem,
};

/// The end of a value that never ends: the text stops inside it.
pub const never = std.math.maxInt(usize);

inline fn isJsonWs(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

/// Incremental monotonic cursor for `jsonBodyStringEnd`, maintaining quote/escape state and raw brace-close state
/// across rising `at` positions so checking `K` candidate closers in one JSON body stays O(N) instead of O(K*N).
pub const JsonCloserCursor = struct {
    start: usize,
    is_json: bool,
    pos: usize,
    in_string: bool = false,
    escape: bool = false,
    brace_depth: usize = 0,
    first_close_at: ?usize = null,
    non_ws_after_close: bool = false,

    pub fn init(body: []const u8) JsonCloserCursor {
        return initAt(body, 0);
    }

    pub fn initAt(text: []const u8, from: usize) JsonCloserCursor {
        var s = from;
        while (s < text.len and isJsonWs(text[s])) : (s += 1) {}
        return .{
            .start = s,
            .is_json = s < text.len and text[s] == '{',
            .pos = s,
        };
    }

    pub fn reset(self: *JsonCloserCursor) void {
        self.pos = self.start;
        self.in_string = false;
        self.escape = false;
        self.brace_depth = 0;
        self.first_close_at = null;
        self.non_ws_after_close = false;
    }

    inline fn stepBrace(self: *JsonCloserCursor, c: u8, idx: usize) void {
        if (self.first_close_at == null) {
            if (c == '{') {
                self.brace_depth += 1;
            } else if (c == '}') {
                if (self.brace_depth > 0) {
                    self.brace_depth -= 1;
                    if (self.brace_depth == 0) self.first_close_at = idx;
                }
            }
        } else if (!self.non_ws_after_close) {
            if (!isJsonWs(c)) self.non_ws_after_close = true;
        }
    }

    fn advanceTo(self: *JsonCloserCursor, text: []const u8, at: usize) void {
        const v_quote: V16 = @splat('"');
        const v_bslash: V16 = @splat('\\');
        const v_lbrace: V16 = @splat('{');
        const v_rbrace: V16 = @splat('}');
        var i = self.pos;
        while (i < at) {
            if (self.escape) {
                self.stepBrace(text[i], i);
                self.escape = false;
                i += 1;
                continue;
            }
            if (self.first_close_at == null) {
                if (self.in_string) {
                    while (i + 16 <= at) {
                        const v: V16 = text[i..][0..16].*;
                        const hit = maskOf16(v == v_quote) | maskOf16(v == v_bslash) | maskOf16(v == v_lbrace) | maskOf16(v == v_rbrace);
                        if (hit != 0) {
                            i += @ctz(hit);
                            break;
                        }
                        i += 16;
                    }
                    if (i >= at) break;
                    const c = text[i];
                    self.stepBrace(c, i);
                    i += 1;
                    if (c == '\\') {
                        self.escape = true;
                    } else if (c == '"') {
                        self.in_string = false;
                    }
                } else {
                    while (i + 16 <= at) {
                        const v: V16 = text[i..][0..16].*;
                        const hit = maskOf16(v == v_quote) | maskOf16(v == v_lbrace) | maskOf16(v == v_rbrace);
                        if (hit != 0) {
                            i += @ctz(hit);
                            break;
                        }
                        i += 16;
                    }
                    if (i >= at) break;
                    const c = text[i];
                    self.stepBrace(c, i);
                    i += 1;
                    if (c == '"') self.in_string = true;
                }
            } else if (!self.non_ws_after_close) {
                const c = text[i];
                if (!isJsonWs(c)) self.non_ws_after_close = true;
                i += 1;
                if (self.in_string) {
                    if (c == '\\') {
                        self.escape = true;
                    } else if (c == '"') {
                        self.in_string = false;
                    }
                } else if (c == '"') {
                    self.in_string = true;
                }
            } else {
                if (self.in_string) {
                    while (i + 16 <= at) {
                        const v: V16 = text[i..][0..16].*;
                        const hit = maskOf16(v == v_quote) | maskOf16(v == v_bslash);
                        if (hit != 0) {
                            i += @ctz(hit);
                            break;
                        }
                        i += 16;
                    }
                    if (i >= at) break;
                    const c = text[i];
                    i += 1;
                    if (c == '\\') {
                        self.escape = true;
                    } else if (c == '"') {
                        self.in_string = false;
                    }
                } else {
                    while (i + 16 <= at) {
                        const v: V16 = text[i..][0..16].*;
                        const hit = maskOf16(v == v_quote);
                        if (hit != 0) {
                            i += @ctz(hit);
                            break;
                        }
                        i += 16;
                    }
                    if (i >= at) break;
                    if (text[i] == '"') self.in_string = true;
                    i += 1;
                }
            }
        }
        self.pos = i;
    }

    /// Exact incremental equivalent of `jsonBodyStringEnd` for offset `at` into `text`: returns the position just past
    /// the closing quote (`never` if unterminated), or `null` when `at` is outside strings or raw braces closed there.
    pub fn stringEndAt(self: *JsonCloserCursor, text: []const u8, at: usize) ?usize {
        if (!self.is_json or at <= self.start) return null;
        if (at < self.pos) self.reset();
        self.advanceTo(text, at);
        if (!self.in_string) return null;
        if (self.first_close_at != null and !self.non_ws_after_close) return null;
        return findOpenStringEnd(text, at, self.escape);
    }
};

/// Monotonic per-call closer-in-value cursor for `firstEndBefore` and `opensourceContainerEnd`:
/// carries `JsonCloserCursor` for JSON wrappers and monotonic param cursors for `.dsml` and `.invoke`,
/// turning O(K*N) repeated `closerValueEnd` rescans into O(N) total across all candidate closers in a call.
pub const CloserCursor = struct {
    reading: reply_tags.Reading,
    from: usize,
    mode: Mode,
    gt: ?usize = null,
    json: JsonCloserCursor = .{ .start = 0, .is_json = false, .pos = 0 },
    dsml_pos: usize = 0,
    dsml_last: ?DsmlHit = null,
    dsml_next: ?DsmlHit = null,
    dsml_next_known: bool = false,
    invoke_pos: usize = 0,
    invoke_cur: ?InvokeParam = null,
    invoke_known: bool = false,
    atem_cursor: AtemParamCursor = .{},

    const Mode = enum { none, json, hermes, arg_value, dsml, invoke, atem };

    pub fn init(reading: reply_tags.Reading, spans: ValueSpans, text: []const u8, from: usize) CloserCursor {
        var cur: CloserCursor = .{ .reading = reading, .from = from, .mode = .none };
        switch (spans) {
            .wrapper => {
                const gt = std.mem.indexOfScalarPos(u8, text, from, '>') orelse return cur;
                cur.gt = gt;
                const jc = JsonCloserCursor.initAt(text, gt + 1);
                if (jc.is_json) {
                    cur.mode = .json;
                    cur.json = jc;
                } else if (jc.start < text.len and std.mem.startsWith(u8, text[jc.start..], "<function=")) {
                    cur.mode = .hermes;
                } else {
                    cur.mode = .arg_value;
                }
            },
            .dsml => {
                cur.mode = .dsml;
                cur.dsml_pos = from;
            },
            .invoke => {
                cur.mode = .invoke;
                cur.invoke_pos = from;
            },
            .function_tag => {
                cur.mode = .hermes;
            },
            .mistral => {
                if (mistralCallSpan(text, from)) |span| {
                    const jc = JsonCloserCursor.initAt(text, span.args_start);
                    if (jc.is_json) {
                        cur.gt = span.args_start;
                        cur.mode = .json;
                        cur.json = jc;
                    }
                }
            },
            .atem => {
                cur.mode = .atem;
                cur.invoke_pos = from;
            },
        }
        return cur;
    }

    pub fn valueEndAt(self: *CloserCursor, text: []const u8, at: usize) ?usize {
        return switch (self.mode) {
            .none => null,
            .json => blk: {
                if (at <= self.gt.?) break :blk null;
                if (at <= self.json.start) break :blk argValueEndAt(self.reading, text, self.from, at);
                break :blk self.json.stringEndAt(text, at);
            },
            .hermes => blk: {
                if (self.gt) |g| {
                    if (at <= g) break :blk null;
                    const body = std.mem.trimStart(u8, text[g + 1 .. at], " \t\r\n");
                    if (!std.mem.startsWith(u8, body, "<function=")) break :blk argValueEndAt(self.reading, text, self.from, at);
                }
                break :blk hermesValueEndAt(self.reading, text, self.from, at);
            },
            .arg_value => blk: {
                if (at <= self.gt.?) break :blk null;
                break :blk argValueEndAt(self.reading, text, self.from, at);
            },
            .dsml => blk: {
                if (self.dsml_last) |last| if (last.at >= at) {
                    self.dsml_pos = self.from;
                    self.dsml_last = null;
                    self.dsml_next = null;
                    self.dsml_next_known = false;
                };
                while (true) {
                    if (!self.dsml_next_known) {
                        self.dsml_next = dsmlFind(text, self.dsml_pos, DSML_PARAM_TAG);
                        self.dsml_next_known = true;
                    }
                    const hit = self.dsml_next orelse break;
                    if (hit.at >= at) break;
                    self.dsml_last = hit;
                    self.dsml_pos = hit.end;
                    self.dsml_next_known = false;
                }
                const open = self.dsml_last orelse break :blk null;
                const gt = std.mem.indexOfScalarPos(u8, text, open.end, '>') orelse break :blk at + 1;
                if (gt >= at) break :blk at + 1;
                const end = (dsmlParamClose(text, gt + 1) orelse break :blk never).at;
                break :blk if (end >= at) end else null;
            },
            .invoke => blk: {
                if (at < self.invoke_pos) {
                    self.invoke_pos = self.from;
                    self.invoke_cur = null;
                    self.invoke_known = false;
                }
                while (true) {
                    if (!self.invoke_known) {
                        self.invoke_cur = nextInvokeParam(text, self.invoke_pos, BARE_INVOKE);
                        self.invoke_known = true;
                    }
                    const param = self.invoke_cur orelse break :blk null;
                    if (param.open >= at) break :blk null;
                    const vend = param.vend orelse break :blk never;
                    if (at < vend) break :blk vend;
                    self.invoke_pos = vend + BARE_INVOKE.param_close.len;
                    self.invoke_known = false;
                }
            },
            .atem => blk: {
                if (at < self.invoke_pos) {
                    self.invoke_pos = self.from;
                    self.invoke_cur = null;
                    self.invoke_known = false;
                    self.atem_cursor = .{};
                }
                while (true) {
                    if (!self.invoke_known) {
                        self.invoke_cur = nextAtemParam(text, self.invoke_pos, &self.atem_cursor);
                        self.invoke_known = true;
                    }
                    const param = self.invoke_cur orelse break :blk null;
                    if (param.open >= at) break :blk null;
                    const vend = param.vend orelse break :blk never;
                    if (at < vend) break :blk vend;
                    self.invoke_pos = vend + ATEM_INVOKE.param_close.len;
                    self.invoke_known = false;
                }
            },
        };
    }
};

/// Where the value the closer at `at` stands inside ends (`never` when the text stops inside it), or null when the closer
/// is outside every value. Every closer before that end stands inside the same value, so a reader asks once per value.
pub fn closerValueEnd(reading: reply_tags.Reading, spans: ValueSpans, text: []const u8, from: usize, at: usize) ?usize {
    return switch (spans) {
        .wrapper => blk: {
            const gt = std.mem.indexOfScalarPos(u8, text, from, '>') orelse break :blk null;
            if (gt >= at) break :blk null;
            const body = std.mem.trimStart(u8, text[gt + 1 .. at], " \t\r\n");
            if (std.mem.startsWith(u8, body, "{")) break :blk if (jsonBodyStringEnd(text[gt + 1 ..], at - (gt + 1))) |e| gt + 1 +| e else null;
            if (std.mem.startsWith(u8, body, "<function=")) break :blk hermesValueEndAt(reading, text, from, at);
            break :blk argValueEndAt(reading, text, from, at);
        },
        .dsml => dsmlValueEndAt(text, from, at),
        .invoke => invokeValueEndAt(text, from, at),
        .function_tag => hermesValueEndAt(reading, text, from, at),
        .mistral => blk: {
            const span = mistralCallSpan(text, from) orelse break :blk null;
            if (at <= span.args_start) break :blk null;
            break :blk if (jsonBodyStringEnd(text[span.args_start..], at - span.args_start)) |e| span.args_start +| e else null;
        },
        .atem => atemValueEndAt(text, from, at),
    };
}

/// Where the string of the JSON object `body` opens with that `at` falls in ends (just past its closing quote; `never` for
/// a string the text stops inside), or null when `at` is in none. Judged from the bytes before `at` only, so a longer text
/// never turns an end into a value: a model that mangles a quote flips every string after it, so text before `at` that is
/// the object's own closed braces is a finished object whatever the quotes count (`bracesCloseObject`).
pub fn jsonBodyStringEnd(body: []const u8, at: usize) ?usize {
    const trimmed = std.mem.trimStart(u8, body[0..at], " \t\r\n");
    if (!std.mem.startsWith(u8, trimmed, "{")) return null;
    const end = jsonStringEnd(body, at - trimmed.len, at) orelse return null;
    return if (bracesCloseObject(std.mem.trimEnd(u8, trimmed, " \t\r\n"))) null else end;
}

/// Whether `text` counts braces, whatever the quotes say, down to the first object's own `}` at its very end.
fn bracesCloseObject(text: []const u8) bool {
    const v_lbrace: V16 = @splat('{');
    const v_rbrace: V16 = @splat('}');
    var depth: usize = 0;
    var i: usize = 0;
    while (i < text.len) {
        while (i + 16 <= text.len) {
            const v: V16 = text[i..][0..16].*;
            const hit = maskOf16(v == v_lbrace) | maskOf16(v == v_rbrace);
            if (hit != 0) {
                i += @ctz(hit);
                break;
            }
            i += 16;
        }
        if (i >= text.len) break;
        switch (text[i]) {
            '{' => depth += 1,
            '}' => {
                if (depth == 0) return false;
                depth -= 1;
                if (depth == 0) return i + 1 == text.len;
            },
            else => {},
        }
        i += 1;
    }
    return false;
}

/// Where the JSON string the text from `start` leaves open at `at` ends, or null when none is open there.
fn jsonStringEnd(text: []const u8, start: usize, at: usize) ?usize {
    const v_quote: V16 = @splat('"');
    const v_bslash: V16 = @splat('\\');
    var in_string = false;
    var escape = false;
    var i = start;
    while (i < at) {
        if (escape) {
            escape = false;
            i += 1;
        } else if (in_string) {
            while (i + 16 <= at) {
                const v: V16 = text[i..][0..16].*;
                const hit = maskOf16(v == v_quote) | maskOf16(v == v_bslash);
                if (hit != 0) {
                    i += @ctz(hit);
                    break;
                }
                i += 16;
            }
            if (i >= at) break;
            const c = text[i];
            i += 1;
            if (c == '\\') escape = true else if (c == '"') in_string = false;
        } else {
            while (i + 16 <= at) {
                const v: V16 = text[i..][0..16].*;
                const hit = maskOf16(v == v_quote);
                if (hit != 0) {
                    i += @ctz(hit);
                    break;
                }
                i += 16;
            }
            if (i >= at) break;
            if (text[i] == '"') in_string = true;
            i += 1;
        }
    }
    if (!in_string) return null;
    return findOpenStringEnd(text, at, escape);
}

fn findOpenStringEnd(text: []const u8, at: usize, init_escape: bool) usize {
    const v_quote: V16 = @splat('"');
    const v_bslash: V16 = @splat('\\');
    var escape = init_escape;
    var i = at;
    while (i < text.len) {
        if (escape) {
            escape = false;
            i += 1;
            continue;
        }
        while (i + 16 <= text.len) {
            const v: V16 = text[i..][0..16].*;
            const hit = maskOf16(v == v_quote) | maskOf16(v == v_bslash);
            if (hit != 0) {
                i += @ctz(hit);
                break;
            }
            i += 16;
        }
        if (i >= text.len) break;
        const c = text[i];
        i += 1;
        if (c == '\\') {
            escape = true;
        } else if (c == '"') {
            return i;
        }
    }
    return never;
}

fn hermesValueEndAt(reading: reply_tags.Reading, text: []const u8, from: usize, at: usize) ?usize {
    const open = std.mem.lastIndexOf(u8, text[from..at], "<parameter=") orelse return null;
    const gt = std.mem.indexOfScalarPos(u8, text, from + open, '>') orelse return at + 1;
    if (gt >= at) return at + 1;
    const end = hermesValueEnd(reading, text, gt + 1) orelse return never;
    return if (end >= at) end else null;
}

fn argValueEndAt(reading: reply_tags.Reading, text: []const u8, from: usize, at: usize) ?usize {
    const open = std.mem.lastIndexOf(u8, text[from..at], "<arg_value") orelse return null;
    const len = tagLenAt(text[from + open ..], "<arg_value") orelse return at + 1;
    const end = argValueClose(reading, text, from + open + len) orelse return never;
    return if (end >= at) end else null;
}

fn dsmlValueEndAt(text: []const u8, from: usize, at: usize) ?usize {
    if (at <= from) return null;
    var end_bound = @min(text.len, at +| (DSML_PARAM_TAG.open.len - 1));
    var open: ?DsmlHit = null;
    while (end_bound > from) {
        const rel = std.mem.lastIndexOf(u8, text[from..end_bound], DSML_PARAM_TAG.open) orelse break;
        const hit_at = from + rel;
        if (hit_at < at) {
            if (dsmlAt(text, hit_at, DSML_PARAM_TAG)) |hit_end| {
                open = .{ .at = hit_at, .end = hit_end };
                break;
            }
        }
        if (hit_at == from) break;
        end_bound = hit_at + (DSML_PARAM_TAG.open.len - 1);
    }
    const found = open orelse return null;
    const gt = std.mem.indexOfScalarPos(u8, text, found.end, '>') orelse return at + 1;
    if (gt >= at) return at + 1;
    const end = (dsmlParamClose(text, gt + 1) orelse return never).at;
    return if (end >= at) end else null;
}

test "r174-f-closer-monotone: a closer judged outside every value stays outside as the text grows, in every dialect's value reader" {
    // A thought a stream latched at one length must be the one the whole reply reads: a verdict that later bytes flip is not a verdict.
    const dsml = "\u{ff5c}DSML\u{ff5c}";
    // `grammar`: the tag dialects keep their documented lookahead (a close right after the closers makes them the value's
    // own bytes), so those closers flip; the stream holds a thought that holds such a call to the reply's end instead.
    const Probe = struct { name: []const u8, spans: ValueSpans, text: []const u8, from: usize = 0, grammar: bool = false };
    const probes = [_]Probe{
        .{ .name = "json mangled quote", .spans = .wrapper, .text = "<tool_call>{\"name\":\"f\",\"arguments\":{\"k\":\"v}}</tool_call> done</think>answer \"q" },
        .{ .name = "json whole", .spans = .wrapper, .text = "<tool_call>{\"name\":\"f\",\"arguments\":{\"k\":\"v\"}}</tool_call> after \"x\"" },
        .{ .name = "json value spells }", .spans = .wrapper, .text = "<tool_call>{\"name\":\"w\",\"arguments\":{\"c\":\"x = {}</tool_call> y\"}}</tool_call> z \"q" },
        .{ .name = "json value spells its closer", .spans = .wrapper, .text = "<tool_call>{\"name\":\"w\",\"arguments\":{\"c\":\"a </tool_call> b\"}}</tool_call> z \"q" },
        .{ .name = "hermes whole", .spans = .wrapper, .text = "<tool_call>\n<function=f>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>\nthen </parameter>" },
        .{ .name = "hermes value spells its closer", .spans = .wrapper, .text = "<tool_call>\n<function=f>\n<parameter=k>\na </tool_call> b\n</parameter>\n</function>\n</tool_call> then </parameter>" },
        .{ .name = "arg_value whole", .spans = .wrapper, .text = "<tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value></tool_call> x </arg_value>" },
        .{ .name = "arg_value value spells its closer", .spans = .wrapper, .text = "<tool_call>f<arg_key>k</arg_key><arg_value>a </tool_call> b</arg_value></tool_call> x </arg_value>" },
        .{ .name = "dsml whole", .spans = .dsml, .text = "<" ++ dsml ++ "tool_calls>\n<" ++ dsml ++ "invoke name=\"f\">\n<" ++ dsml ++ "parameter name=\"k\" string=\"true\">v</" ++ dsml ++ "parameter>\n</" ++ dsml ++ "invoke>\n</" ++ dsml ++ "tool_calls> t </" ++ dsml ++ "parameter>" },
        .{ .name = "dsml value spells its closer", .spans = .dsml, .text = "<" ++ dsml ++ "invoke name=\"f\"><" ++ dsml ++ "parameter name=\"k\" string=\"true\">a </" ++ dsml ++ "invoke> b</" ++ dsml ++ "parameter></" ++ dsml ++ "invoke> t </" ++ dsml ++ "parameter>" },
        .{ .name = "invoke whole", .spans = .invoke, .text = "<function_calls>\n<invoke name=\"f\">\n<parameter name=\"k\">v</parameter>\n</invoke>\n</function_calls> t </parameter>" },
        .{ .name = "invoke value spells its closer", .spans = .invoke, .text = "<invoke name=\"f\"><parameter name=\"k\">a </invoke> b</parameter></invoke> t </parameter>" },
        .{ .name = "function_tag hermes", .spans = .function_tag, .text = "<function=f>\n<parameter=k>\nv\n</parameter>\n</function> t </parameter>" },
        // A parameter close right after the call's own closers.
        .{ .name = "hermes close follows the closers", .spans = .wrapper, .text = "<tool_call>\n<function=f>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call></parameter>", .grammar = true },
        .{ .name = "arg_value close follows the closers", .spans = .wrapper, .text = "<tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value></tool_call></arg_value>", .grammar = true },
        .{ .name = "dsml close follows the closers", .spans = .dsml, .text = "<" ++ dsml ++ "invoke name=\"f\"><" ++ dsml ++ "parameter name=\"k\" string=\"true\">v</" ++ dsml ++ "parameter></" ++ dsml ++ "invoke></" ++ dsml ++ "parameter>", .grammar = true },
        .{ .name = "invoke close follows the closers", .spans = .invoke, .text = "<invoke name=\"f\"><parameter name=\"k\">v</parameter></invoke></parameter>" },
        .{ .name = "function_tag hermes close follows the closers", .spans = .function_tag, .text = "<function=f>\n<parameter=k>\nv\n</parameter>\n</function></parameter>", .grammar = true },
    };
    const closers = [_][]const u8{ "</tool_call>", "</tool>", "</function>", "</invoke>", "</" ++ dsml ++ "invoke>", "</" ++ dsml ++ "tool_calls>" };
    var bad: usize = 0;
    for (probes) |p| for (closers) |c| {
        var from: usize = 0;
        while (std.mem.indexOfPos(u8, p.text, from, c)) |at| : (from = at + 1) {
            var outside_at: ?usize = null;
            var flipped = false;
            for (at + c.len..p.text.len + 1) |n| {
                const outside = closerValueEnd(.text, p.spans, p.text[0..n], p.from, at) == null;
                if (outside and outside_at == null) outside_at = n;
                if (outside_at) |first| if (!outside and !flipped) {
                    flipped = true;
                    if (!p.grammar) {
                        bad += 1;
                        std.debug.print("{s}: the closer at {d} is outside at length {d} and inside at {d}\n", .{ p.name, at, first, n });
                    }
                };
            }
            // A grammar probe holds closers the family's own lookahead turns into value bytes: only those flip.
            if (p.grammar and outside_at != null and !flipped) {
                bad += 1;
                std.debug.print("{s}: the closer at {d} no longer reads as the value's own bytes once the close follows\n", .{ p.name, at });
            }
        }
    };
    try testing.expectEqual(@as(usize, 0), bad);
}

test "closerValueEnd returns never without overflow for an unclosed JSON string in a wrapper" {
    const raw = "<tool_call>{\"k\":\"unterminated </tool_call> tail";
    const at = std.mem.indexOf(u8, raw, "</tool_call>").?;
    try testing.expectEqual(@as(?usize, never), closerValueEnd(.text, .wrapper, raw, 0, at));
}

test "dsmlAttr and quotedAttrValue skip keys spelled inside another attribute's quoted value" {
    try testing.expectEqualStrings("city", dsmlAttr("<parameter description=\"name=evil\" name=\"city\">", "name").?);
    try testing.expectEqualStrings("city", dsmlAttr("<parameter description='name=\"evil\"' name='city'>", "name").?);
    try testing.expectEqualStrings("city", dsmlAttr("<parameter description=\"a>b name=evil\" name=city>", "name").?);
    try testing.expectEqualStrings("city", dsmlAttr("<parameter data-name=\"evil\" name=\"city\">", "name").?);
    try testing.expectEqual(@as(?[]const u8, null), dsmlAttr("<parameter description=\"name=evil\">", "name"));
    try testing.expectEqual(@as(?[]const u8, null), dsmlAttr("<invoke description=\"x\"><parameter name=\"city\">", "name"));

    try testing.expectEqualStrings("city", quotedAttrValue(" description=\"name='evil'\" name=\"city\"", "name").?);
    try testing.expectEqualStrings("city", quotedAttrValue(" description='name=\"evil\"' name='city'", "name").?);
    try testing.expectEqualStrings("city", quotedAttrValue(" data-name=\"evil\" name=unquoted name=\"city\"", "name").?);
    try testing.expectEqual(@as(?[]const u8, null), quotedAttrValue(" description=\"name='evil'\"", "name"));

    const body = "<invoke description=\"name=evil\" name=\"get_weather\"><parameter description=\"name=bad\" name=\"city\">Oslo</parameter></invoke>";
    try testing.expectEqualStrings("get_weather", dsmlAttr(body["<invoke".len..], "name").?);
    const p = nextInvokeParam(body, 0, BARE_INVOKE).?;
    try testing.expectEqualStrings("city", p.name);
    try testing.expectEqualStrings("Oslo", body[p.vstart..p.vend.?]);
}

fn balancedJsonObjectScalarRef(content: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, content, " \t\n\r");
    const start = std.mem.indexOfScalar(u8, trimmed, '{') orelse return null;
    var depth: i32 = 0;
    var in_string: bool = false;
    var escape: bool = false;
    var i: usize = start;
    while (i < trimmed.len) : (i += 1) {
        const c = trimmed[i];
        if (escape) {
            escape = false;
            continue;
        }
        if (in_string) {
            if (c == '\\') {
                escape = true;
                continue;
            }
            if (c == '"') in_string = false;
            continue;
        }
        if (c == '"') {
            in_string = true;
            continue;
        }
        if (c == '{') {
            depth += 1;
        } else if (c == '}') {
            depth -= 1;
            if (depth == 0) return trimmed[start .. i + 1];
            if (depth < 0) return null;
        }
    }
    return null;
}

fn bracesCloseObjectScalarRef(text: []const u8) bool {
    var depth: usize = 0;
    for (text, 0..) |c, i| switch (c) {
        '{' => depth += 1,
        '}' => {
            if (depth == 0) return false;
            depth -= 1;
            if (depth == 0) return i + 1 == text.len;
        },
        else => {},
    };
    return false;
}

fn jsonStringEndScalarRef(text: []const u8, start: usize, at: usize) ?usize {
    var in_string = false;
    var escape = false;
    for (text[start..at]) |c| {
        if (escape) {
            escape = false;
        } else if (in_string) {
            if (c == '\\') escape = true else if (c == '"') in_string = false;
        } else if (c == '"') {
            in_string = true;
        }
    }
    if (!in_string) return null;
    for (text[at..], at..) |c, i| {
        if (escape) {
            escape = false;
        } else if (c == '\\') {
            escape = true;
        } else if (c == '"') {
            return i + 1;
        }
    }
    return never;
}

test "tool_syntax: SIMD balancedJsonObject, bracesCloseObject, and jsonStringEnd match scalar reference across lanes and lengths" {
    const lengths = [_]usize{ 0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 257 };
    var buf: [300]u8 = undefined;

    // 1. Plain filler + balanced object at every length and closing brace at every lane 0..15 + tail.
    for (lengths) |len| {
        @memset(buf[0..len], 'a');
        try testing.expectEqual(balancedJsonObjectScalarRef(buf[0..len]), balancedJsonObject(buf[0..len]));
        try testing.expectEqual(bracesCloseObjectScalarRef(buf[0..len]), bracesCloseObject(buf[0..len]));
        if (len >= 2) {
            buf[0] = '{';
            buf[len - 1] = '}';
            const want = balancedJsonObjectScalarRef(buf[0..len]);
            const got = balancedJsonObject(buf[0..len]);
            try testing.expectEqual(want != null, got != null);
            if (want) |w| try testing.expectEqualStrings(w, got.?);
            try testing.expectEqual(bracesCloseObjectScalarRef(buf[0..len]), bracesCloseObject(buf[0..len]));
        }
    }

    // 2. Quoted strings with `\"`, `\\`, `{`, `}` at every lane 0..16, straddling 15->16, and in tail.
    const specials = [_][]const u8{ "\"", "\\\"", "\\\\\"", "\\", "{", "}", "}\"", "{\"" };
    for (specials) |sp| {
        for (0..18) |lane| {
            @memset(buf[0..64], 'x');
            buf[0] = '{';
            buf[1] = '"';
            buf[2] = 'k';
            buf[3] = '"';
            buf[4] = ':';
            buf[5] = '"';
            @memcpy(buf[6 + lane ..][0..sp.len], sp);
            buf[50] = '"';
            buf[51] = '}';
            const s = buf[0..64];
            const want = balancedJsonObjectScalarRef(s);
            const got = balancedJsonObject(s);
            try testing.expectEqual(want != null, got != null);
            if (want) |w| try testing.expectEqualStrings(w, got.?);
            try testing.expectEqual(bracesCloseObjectScalarRef(s), bracesCloseObject(s));
            for ([_]usize{ 0, 1, 6, 6 + lane, 20, 22, 32, 50, 52, 64 }) |at| {
                try testing.expectEqual(jsonStringEndScalarRef(s, 0, at), jsonStringEnd(s, 0, at));
            }
        }
    }

    // 3. Unterminated string and deeply nested braces across 16-byte boundaries.
    const tricky = [_][]const u8{
        "",
        "{}",
        "{   \"0123456789abcdef\": \"0123456789abcdef\\\"0123456789abcdef}\"   } extra",
        "{\"a\":\"unterminated 0123456789abcdef0123456789abcdef",
        "{\"a\":\"0123456789abcde\\\"",
        "{\"a\":{\"b\":{\"c\":\"0123456789abcdef\"}}}",
        "}{}",
        "{\"a\":1}{\"b\":2}",
    };
    for (tricky) |s| {
        const want = balancedJsonObjectScalarRef(s);
        const got = balancedJsonObject(s);
        try testing.expectEqual(want != null, got != null);
        if (want) |w| try testing.expectEqualStrings(w, got.?);
        try testing.expectEqual(bracesCloseObjectScalarRef(s), bracesCloseObject(s));
        for (0..s.len + 1) |at| {
            try testing.expectEqual(jsonStringEndScalarRef(s, 0, at), jsonStringEnd(s, 0, at));
        }
    }
}

fn invokeCloserOutsideValueRef(body: []const u8, d: InvokeDialect) ?usize {
    var pos: usize = 0;
    while (true) {
        const closer = std.mem.indexOfPos(u8, body, pos, d.invoke_close);
        const param = nextInvokeParam(body, pos, d) orelse return closer;
        if (closer) |c| if (c < param.open) return c;
        const vend = param.vend orelse return null;
        pos = vend + d.param_close.len;
    }
}

fn dsmlValueEndAtRef(text: []const u8, from: usize, at: usize) ?usize {
    var last: ?DsmlHit = null;
    var p = from;
    while (dsmlFind(text, p, DSML_PARAM_TAG)) |hit| : (p = hit.end) {
        if (hit.at >= at) break;
        last = hit;
    }
    const open = last orelse return null;
    const gt = std.mem.indexOfScalarPos(u8, text, open.end, '>') orelse return at + 1;
    if (gt >= at) return at + 1;
    const end = (dsmlParamClose(text, gt + 1) orelse return never).at;
    return if (end >= at) end else null;
}

test "TC5 parity: invokeCloserOutsideValue matches reference on empty, closed, truncated, nested-closer, and 32 KiB payloads" {
    const a = testing.allocator;
    const static_cases = [_][]const u8{
        "",
        "</invoke>",
        "prefix </invoke> <parameter name=\"a\">v</parameter>",
        "<parameter name=\"a\">val </invoke> more</parameter></invoke>",
        "<parameter name=\"a\">val </invoke> more</parameter><parameter name=\"b\">x</parameter>",
        "<parameter name=\"a\">unterminated </invoke> tail",
        "<parameter name=\"a\">v1</parameter><parameter name=\"b\">v2</parameter></invoke> extra </invoke>",
    };
    for (static_cases) |body| {
        try testing.expectEqual(invokeCloserOutsideValueRef(body, BARE_INVOKE), invokeCloserOutsideValue(body, BARE_INVOKE));
    }

    // Multi-param + 32 KiB final parameter (both closed and truncated, and with embedded `</invoke>`).
    for ([_]bool{ false, true }) |closed| {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        for (0..80) |idx| {
            try buf.print(a, "<parameter name=\"p{d}\">v{d}{s}</parameter>", .{
                idx,
                idx,
                if (idx % 10 == 0) " </invoke> inner" else "",
            });
        }
        try buf.appendSlice(a, "<parameter name=\"content\">");
        try buf.appendNTimes(a, 'x', 32 * 1024);
        try buf.appendSlice(a, "</parameter>");
        if (closed) try buf.appendSlice(a, "</invoke>");
        try testing.expectEqual(
            invokeCloserOutsideValueRef(buf.items, BARE_INVOKE),
            invokeCloserOutsideValue(buf.items, BARE_INVOKE),
        );
    }
}

test "TC2 parity: JsonCloserCursor, CloserCursor, and backward dsmlValueEndAt match reference across all dialects and 32 KiB payloads" {
    const a = testing.allocator;
    const dsml = "\u{ff5c}DSML\u{ff5c}";

    // 1. Exhaustive every-byte sweep of JsonCloserCursor vs jsonBodyStringEnd on tricky JSON shapes
    //    (mangled quote, escaped quotes/braces, whitespace/non-ws after final `}`, non-JSON, unterminated).
    const json_bodies = [_][]const u8{
        "",
        "   ",
        "not json",
        "{}",
        "  {\"name\":\"f\",\"arguments\":{\"k\":\"v}}</tool_call> done\"}}</tool_call>",
        "{\"name\":\"f\",\"arguments\":{\"k\":\"v}}  \n </tool_call>",
        "{\"name\":\"f\",\"arguments\":{\"k\":\"v}} x </tool_call>\"}}",
        "{\"a\":\"\\{\\}\\\"0123456789abcdef</tool_call>\\\"\",\"b\":\"0123456789abcdef</tool_call>\"}}</tool_call>",
        "{\"k\":\"unterminated </tool_call> tail",
        "{}\"x",
    };
    for (json_bodies) |body| {
        var cur = JsonCloserCursor.init(body);
        for (0..body.len + 1) |at| {
            try testing.expectEqual(jsonBodyStringEnd(body, at), cur.stringEndAt(body, at));
        }
        // Also verify non-monotonic rewind safety (descending positions).
        var at = body.len;
        while (true) : (at -= 1) {
            try testing.expectEqual(jsonBodyStringEnd(body, at), cur.stringEndAt(body, at));
            if (at == 0) break;
        }
    }

    // 2. Large 32 KiB JSON wrapper payload with 120 embedded `</tool_call>` occurrences across strings.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "<tool_call>{\"name\":\"edit\",\"arguments\":{\"edits\":[");
        for (0..120) |k| {
            if (k > 0) try buf.append(a, ',');
            try buf.appendSlice(a, "{\"old\":\"a </tool_call> \\\"b\\\"\",\"new\":\"");
            try buf.appendNTimes(a, 'z', 256);
            try buf.appendSlice(a, "\"}");
        }
        try buf.appendSlice(a, "]}}</tool_call>");

        var cc = CloserCursor.init(.text, .wrapper, buf.items, 0);
        var from: usize = 0;
        while (std.mem.indexOfPos(u8, buf.items, from, "</tool_call>")) |at| : (from = at + 1) {
            try testing.expectEqual(
                closerValueEnd(.text, .wrapper, buf.items, 0, at),
                cc.valueEndAt(buf.items, at),
            );
        }
    }

    // 3. Multi-param DSML (with spaced & unspaced tags + 32 KiB payload) and Invoke parity.
    {
        var dsml_buf: std.ArrayList(u8) = .empty;
        defer dsml_buf.deinit(a);
        try dsml_buf.appendSlice(a, "<" ++ dsml ++ "invoke name=\"w\">");
        for (0..60) |k| {
            try dsml_buf.print(a, "<" ++ dsml ++ "{s}parameter name=\"k{d}\" string=\"true\">a </" ++ dsml ++ "invoke> ", .{
                if (k % 2 == 0) "" else " ",
                k,
            });
            try dsml_buf.appendNTimes(a, 'q', 512);
            try dsml_buf.appendSlice(a, "</" ++ dsml ++ "parameter>");
        }
        try dsml_buf.appendSlice(a, "</" ++ dsml ++ "invoke>");

        var cc = CloserCursor.init(.text, .dsml, dsml_buf.items, 0);
        var from: usize = 0;
        while (std.mem.indexOfPos(u8, dsml_buf.items, from, "</" ++ dsml ++ "invoke>")) |at| : (from = at + 1) {
            const ref = dsmlValueEndAtRef(dsml_buf.items, 0, at);
            try testing.expectEqual(ref, dsmlValueEndAt(dsml_buf.items, 0, at));
            try testing.expectEqual(ref, cc.valueEndAt(dsml_buf.items, at));
        }
    }
    {
        var inv_buf: std.ArrayList(u8) = .empty;
        defer inv_buf.deinit(a);
        try inv_buf.appendSlice(a, "<invoke name=\"w\">");
        for (0..60) |k| {
            try inv_buf.print(a, "<parameter name=\"k{d}\">a </invoke> ", .{k});
            try inv_buf.appendNTimes(a, 'm', 512);
            try inv_buf.appendSlice(a, "</parameter>");
        }
        try inv_buf.appendSlice(a, "</invoke>");

        var cc = CloserCursor.init(.text, .invoke, inv_buf.items, 0);
        var from: usize = 0;
        while (std.mem.indexOfPos(u8, inv_buf.items, from, "</invoke>")) |at| : (from = at + 1) {
            try testing.expectEqual(
                closerValueEnd(.text, .invoke, inv_buf.items, 0, at),
                cc.valueEndAt(inv_buf.items, at),
            );
        }
    }
}

test "tool_syntax.skipSpace: 16-lane SIMD matches std.ascii.isWhitespace across all 256 byte values and offsets" {
    const refSkip = struct {
        fn of(text: []const u8, from: usize) usize {
            var i = from;
            while (i < text.len and std.ascii.isWhitespace(text[i])) i += 1;
            return i;
        }
    }.of;

    var buf: [96]u8 = undefined;
    // Exhaustive 256-byte parity at scalar fast-exit, SIMD lane 0..15, and tail positions.
    const stops = [_]usize{ 0, 1, 2, 3, 17, 18, 33, 47, 64 };
    for (stops) |stop| {
        for (0..256) |b| {
            @memset(&buf, ' ');
            buf[stop] = @intCast(b);
            for ([_]usize{ 0, 1, 2, 15, 16 }) |from| {
                const slice = buf[0 .. stop + 20];
                if (from > slice.len) continue;
                try testing.expectEqual(refSkip(slice, from), skipSpace(slice, from));
            }
        }
    }
    // Mixed whitespace including \v (0x0B) and \f (0x0C) with all-whitespace and empty edges.
    const ws = [_]u8{ ' ', '\t', '\n', '\r', 0x0B, 0x0C };
    for (&buf, 0..) |*c, idx| c.* = ws[idx % ws.len];
    for ([_]usize{ 0, 1, 2, 3, 16, 17, 18, 34, 96 }) |n| {
        try testing.expectEqual(n, skipSpace(buf[0..n], 0));
    }
}

test "tool_syntax.mistralCallSpan: tolerates repeated [ARGS] delimiters before JSON object" {
    const cases = [_]struct {
        input: []const u8,
        name: []const u8,
        args: []const u8,
    }{
        .{ .input = "[TOOL_CALLS]todo_write[ARGS][ARGS]{\"todos\":[{\"id\":\"1\"}]}", .name = "todo_write", .args = "{\"todos\":[{\"id\":\"1\"}]}" },
        .{ .input = "[TOOL_CALLS]find[CALL_ID]c1[ARGS] [ARGS] {\"q\":\"x\"}", .name = "find", .args = "{\"q\":\"x\"}" },
        .{ .input = "[TOOL_CALLS]run[ARGS][ARGS][ARGS]{}", .name = "run", .args = "{}" },
    };
    for (cases) |c| {
        const span = mistralCallSpan(c.input, 0).?;
        try testing.expectEqualStrings(c.name, span.name);
        try testing.expectEqualStrings(c.args, c.input[span.args_start..span.end.?]);
    }
    // Non-JSON or unclosed JSON after repeated [ARGS] still yields end == null.
    for ([_][]const u8{
        "[TOOL_CALLS]f[ARGS][ARGS]not_json",
        "[TOOL_CALLS]f[ARGS][ARGS]{",
        "[TOOL_CALLS]f[ARGS][ARGS]",
    }) |bad| {
        const span = mistralCallSpan(bad, 0).?;
        try testing.expect(span.end == null);
    }
    // `/` and punctuation atom characters (`+`, `=`, `$`, `@`, `!`) are valid Mistral atoms.
    const slash = mistralCallSpan("[TOOL_CALLS]mcp/read[CALL_ID]id-1:a/b[ARGS]{\"p\":1}", 0).?;
    try testing.expectEqualStrings("mcp/read", slash.name);
    for ([_][]const u8{
        "[TOOL_CALLS]a+b=c$d@e!f[ARGS]{}",
        "[TOOL_CALLS]fn[CALL_ID]id+1=2$3@4[ARGS]{}",
    }) |ok| {
        const sp = mistralCallSpan(ok, 0).?;
        try testing.expect(sp.end != null);
    }
    // Invalid header atoms (`[`, `]`, whitespace, control), empty/duplicate [CALL_ID], and prose before [ARGS] are rejected.
    for ([_][]const u8{
        "[TOOL_CALLS]foo bar[ARGS]{}",
        "[TOOL_CALLS]f[CALL_ID][ARGS]{}",
        "[TOOL_CALLS]f[CALL_ID]id extra[ARGS]{}",
        "[TOOL_CALLS]f[CALL_ID]a[CALL_ID]b[ARGS]{}",
        "[TOOL_CALLS]bad]name[ARGS]{}",
        "[TOOL_CALLS]bad[name[ARGS]{}",
        "[TOOL_CALLS]bad\x00name[ARGS]{}",
        "[TOOL_CALLS]bad\x7fname[ARGS]{}",
    }) |bad| {
        try testing.expect(mistralCallSpan(bad, 0) == null);
    }
    // CloserCursor.init(.mistral) keeps `gt` at `args_start` (`{`) so querying `{` returns null instead of argValueEndAt.
    const call = "[TOOL_CALLS]f[ARGS]{\"k\":\"</think>\"}";
    const span = mistralCallSpan(call, 0).?;
    var cur = CloserCursor.init(.token, .mistral, call, 0);
    try testing.expectEqual(@as(?usize, span.args_start), cur.gt);
    try testing.expectEqual(@as(?usize, null), cur.valueEndAt(call, span.args_start));
    const close_at = std.mem.indexOf(u8, call, "</think>").?;
    try testing.expect(cur.valueEndAt(call, close_at) != null);
}
