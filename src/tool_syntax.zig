//! Pure tool-call dialect syntax, data types, and parameter value-span scanners.
//! Shared leaf below `tool_reading`, `think_tags`, `tool_calls`, `tool_schema`,
//! and `chat`, importing only `std` and `reply_tags.zig` so the entire chat/parse
//! subsystem stays strictly acyclic.
const std = @import("std");
const testing = std.testing;
const reply_tags = @import("reply_tags.zig");
const tagLenAt = reply_tags.callTagLenAt;

/// A tool-call family a chat template teaches (`chat.callDialect`).
pub const Dialect = enum {
    /// `<tool_call><function=NAME><parameter=KEY>V</parameter>` (Qwen, MiMo).
    function_tag,
    /// `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>` (GLM).
    arg_key,
    /// `<｜DSML｜ invoke name="NAME"><｜DSML｜ parameter name="K">V</｜DSML｜ parameter>` (DeepSeek).
    dsml,
};

pub const ParsedToolCall = struct {
    name: []const u8,
    arguments: []const u8, // JSON string
    /// True when the call was HEURISTICALLY inferred from bare JSON in the
    /// output (no tag syntax — the model never said "this is a tool call").
    /// The request chokepoint validates inferred names against the declared
    /// tools schema: a truncated DATA object like {"name": "George
    /// Washington", "num": 1, …} must never become a tool call (live pi
    /// capture 2026-07-13). Explicit tag-format calls keep flowing even with
    /// unknown names — "tool not found" is feedback the model corrects from.
    inferred: bool = false,
};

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

/// JSON read so that a rewrite never reprints a number: every number stays its spelling (`number_string`), `1.50` is
/// not `1.5`.
pub fn parseArgs(allocator: std.mem.Allocator, text: []const u8) !std.json.Parsed(std.json.Value) {
    return std.json.parseFromSlice(std.json.Value, allocator, text, .{ .parse_numbers = false });
}

/// Does the OpenAI-shaped tools array declare a function with this name?
/// Accepts both the wrapped ({"type":"function","function":{…}}) and flat
/// forms, mirroring `toolPropertiesFor`. An unparseable/odd `tools_json`
/// returns TRUE — never drop a call because OUR schema parse failed.
pub fn toolNameIsDeclared(allocator: std.mem.Allocator, tools_json: []const u8, name: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, tools_json, .{}) catch return true;
    defer parsed.deinit();
    if (parsed.value != .array) return true;
    for (parsed.value.array.items) |tool_val| {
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

/// Tolerant quoted-attribute extraction from a tag-attribute segment:
/// `name="X"` / `name='X'` / mangled unquoted `name=X` (to whitespace/`>`).
pub fn dsmlAttr(seg: []const u8, comptime key: []const u8) ?[]const u8 {
    const pat = key ++ "=";
    var start: usize = 0;
    while (std.mem.indexOfPos(u8, seg, start, pat)) |at| {
        if (at > 0 and (std.ascii.isAlphanumeric(seg[at - 1]) or seg[at - 1] == '_')) {
            start = at + pat.len;
            continue;
        }
        var v = at + pat.len;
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
    var pos: usize = 0;
    while (true) {
        const closer = std.mem.indexOfPos(u8, body, pos, d.invoke_close);
        const param = nextInvokeParam(body, pos, d) orelse return closer;
        if (closer) |c| if (c < param.open) return c;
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

// ── GLM / Hy4 <arg_value> boundaries ──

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

// ── MiniCPM5 <function name=...> / <param name=...> boundaries ──

/// Locate `close_tag` starting at `from`, skipping over any `<![CDATA[...]]>`
/// sections so a close tag embedded inside CDATA doesn't terminate the element
/// early. If a CDATA section is opened without a matching `]]>`, give
/// up (null) rather than guess — the caller's existing truncation path
/// already treats "no close found" as EOS/max_tokens truncation.
pub fn miniCpm5FindCloseTag(haystack: []const u8, from: usize, close_tag: []const u8) ?usize {
    var i = from;
    while (true) {
        const cdata_at = std.mem.indexOfPos(u8, haystack, i, "<![CDATA[");
        const close_at = std.mem.indexOfPos(u8, haystack, i, close_tag);
        if (cdata_at) |cd| {
            if (close_at == null or cd < close_at.?) {
                const payload_start = cd + "<![CDATA[".len;
                const end_pos = std.mem.indexOfPos(u8, haystack, payload_start, "]]>") orelse return null;
                i = end_pos + "]]>".len;
                continue;
            }
        }
        return close_at;
    }
}

/// Extract `key="value"` or `key='value'` from an opening tag's attribute
/// span (the text strictly between the tag name and its closing `>`).
/// Requires a word boundary before `key` so `data-name=` can't match `name=`.
/// An unquoted `key=value` is malformed (MiniCPM5 always quotes) and yields
/// null, same as a missing key.
pub fn miniCpm5AttrValue(tag_attrs: []const u8, key: []const u8) ?[]const u8 {
    var buf: [40]u8 = undefined;
    if (key.len + 1 > buf.len) return null;
    const needle = std.fmt.bufPrint(&buf, "{s}=", .{key}) catch return null;
    var search_from: usize = 0;
    while (std.mem.indexOf(u8, tag_attrs[search_from..], needle)) |rel| {
        const at = search_from + rel;
        if (at > 0) {
            const before = tag_attrs[at - 1];
            if (std.ascii.isAlphanumeric(before) or before == '_' or before == '-') {
                search_from = at + needle.len;
                continue;
            }
        }
        const q_pos = at + needle.len;
        if (q_pos >= tag_attrs.len) return null;
        const quote = tag_attrs[q_pos];
        if (quote != '"' and quote != '\'') {
            search_from = q_pos;
            continue;
        }
        const val_start = q_pos + 1;
        const val_end_rel = std.mem.indexOfScalar(u8, tag_attrs[val_start..], quote) orelse return null;
        return tag_attrs[val_start .. val_start + val_end_rel];
    }
    return null;
}

/// Where the MiniCPM5 call whose body starts at `from` ends: its first `</function>` outside every `<param>` value
/// (a value runs to its `</param>`, CDATA skipped), the one rule `closerValueEnd` reads. Null when the text stops
/// before it, inside a value included.
pub fn miniCpm5CallClose(text: []const u8, from: usize) ?usize {
    var i = from;
    while (true) {
        const close = miniCpm5FindCloseTag(text, i, "</function>");
        const open = miniCpm5NextParamValue(text, i) orelse return close;
        if (close) |c| if (c < open.tag) return c;
        const end = miniCpm5FindCloseTag(text, open.vstart, "</param>") orelse return null;
        i = end + "</param>".len;
    }
}

/// The next `<param name=…>` of `text` from `from`: where its tag opens and where its value starts.
pub fn miniCpm5NextParamValue(text: []const u8, from: usize) ?struct { tag: usize, vstart: usize } {
    var pscan = from;
    while (std.mem.indexOfPos(u8, text, pscan, "<param")) |pp| {
        const p_after = pp + "<param".len;
        if (p_after >= text.len or !std.ascii.isWhitespace(text[p_after])) {
            pscan = p_after;
            continue;
        }
        const gt = std.mem.indexOfScalarPos(u8, text, p_after, '>') orelse return null;
        if (miniCpm5AttrValue(text[p_after..gt], "name") == null) {
            pscan = gt + 1;
            continue;
        }
        return .{ .tag = pp, .vstart = gt + 1 };
    }
    return null;
}

// ── Unified closer-in-value predicates ──

/// How a dialect writes a parameter value, so a closer spelled inside one is told from the call's own.
pub const ValueSpans = enum {
    /// `<tool_call>`, `<tool …>`, `<tool_request>`: the body is JSON, Hermes' function tags, or GLM's `<arg_value>`.
    wrapper,
    gemma,
    dsml,
    invoke,
    /// `<function=…>` (Hermes) or `<function name=…>` (MiniCPM5).
    function_tag,
};

/// The end of a value that never ends: the text stops inside it.
pub const never = std.math.maxInt(usize);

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
        .gemma => gemmaStringEnd(text, from, at),
        .dsml => dsmlValueEndAt(text, from, at),
        .invoke => invokeValueEndAt(text, from, at),
        .function_tag => if (std.mem.startsWith(u8, text[from..], "<function=")) hermesValueEndAt(reading, text, from, at) else miniCpm5ValueEndAt(text, from, at),
    };
}

/// Where the `<|"|>` string the closer at `at` of the Gemma call that starts at `from` stands in ends (`never` when the text
/// stops inside it), or null when it stands in none. Judged from the bytes before `at` only. A model that drops one
/// delimiter flips every string after it, so arguments whose braces close before the closer are a finished call.
fn gemmaStringEnd(text: []const u8, from: usize, at: usize) ?usize {
    const before = text[from..at];
    if (std.mem.count(u8, before, "<|\"|>") % 2 == 0) return null;
    if (bracesCloseObject(std.mem.trim(u8, before, " \t\r\n"))) return null;
    return std.mem.indexOfPos(u8, text, at, "<|\"|>") orelse never;
}

/// Where the Gemma call whose body starts at `from` ends, relative to `from`: its first `<tool_call|>` outside every
/// `<|"|>` string, the one rule `closerValueEnd` reads. Null when the text stops before it.
pub fn gemmaCloserOutsideValue(text: []const u8, from: usize) ?usize {
    var p = from;
    while (std.mem.indexOfPos(u8, text, p, "<tool_call|>")) |at| {
        p = @min(closerValueEnd(.text, .gemma, text, from, at) orelse return at - from, text.len);
    }
    return null;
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

/// Where the JSON string the text from `start` leaves open at `at` ends, or null when none is open there.
fn jsonStringEnd(text: []const u8, start: usize, at: usize) ?usize {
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

fn miniCpm5ValueEndAt(text: []const u8, from: usize, at: usize) ?usize {
    const gt = std.mem.indexOfScalarPos(u8, text, from, '>') orelse return null;
    if (gt >= at) return null;
    const close = miniCpm5CallClose(text, gt + 1) orelse return never;
    return if (at < close) close else null;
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
        .{ .name = "gemma whole", .spans = .gemma, .from = 12, .text = "<|tool_call>call:w{c:<|\"|>a<|\"|>}<tool_call|> t <|\"|>" },
        .{ .name = "gemma mangled delimiter", .spans = .gemma, .from = 12, .text = "<|tool_call>call:w{c:a<|\"|>}<tool_call|> x<|\"|>" },
        .{ .name = "gemma value spells }", .spans = .gemma, .from = 12, .text = "<|tool_call>call:w{c:<|\"|>f() {}<tool_call|> tail<|\"|>}<tool_call|> u<|\"|>" },
        .{ .name = "hermes whole", .spans = .wrapper, .text = "<tool_call>\n<function=f>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>\nthen </parameter>" },
        .{ .name = "hermes value spells its closer", .spans = .wrapper, .text = "<tool_call>\n<function=f>\n<parameter=k>\na </tool_call> b\n</parameter>\n</function>\n</tool_call> then </parameter>" },
        .{ .name = "arg_value whole", .spans = .wrapper, .text = "<tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value></tool_call> x </arg_value>" },
        .{ .name = "arg_value value spells its closer", .spans = .wrapper, .text = "<tool_call>f<arg_key>k</arg_key><arg_value>a </tool_call> b</arg_value></tool_call> x </arg_value>" },
        .{ .name = "dsml whole", .spans = .dsml, .text = "<" ++ dsml ++ "tool_calls>\n<" ++ dsml ++ "invoke name=\"f\">\n<" ++ dsml ++ "parameter name=\"k\" string=\"true\">v</" ++ dsml ++ "parameter>\n</" ++ dsml ++ "invoke>\n</" ++ dsml ++ "tool_calls> t </" ++ dsml ++ "parameter>" },
        .{ .name = "dsml value spells its closer", .spans = .dsml, .text = "<" ++ dsml ++ "invoke name=\"f\"><" ++ dsml ++ "parameter name=\"k\" string=\"true\">a </" ++ dsml ++ "invoke> b</" ++ dsml ++ "parameter></" ++ dsml ++ "invoke> t </" ++ dsml ++ "parameter>" },
        .{ .name = "invoke whole", .spans = .invoke, .text = "<function_calls>\n<invoke name=\"f\">\n<parameter name=\"k\">v</parameter>\n</invoke>\n</function_calls> t </parameter>" },
        .{ .name = "invoke value spells its closer", .spans = .invoke, .text = "<invoke name=\"f\"><parameter name=\"k\">a </invoke> b</parameter></invoke> t </parameter>" },
        .{ .name = "function_tag hermes", .spans = .function_tag, .text = "<function=f>\n<parameter=k>\nv\n</parameter>\n</function> t </parameter>" },
        .{ .name = "function_tag minicpm5", .spans = .function_tag, .text = "<function name=\"f\"><param name=\"k\">v</param></function> t </param>" },
        // A parameter close right after the call's own closers.
        .{ .name = "hermes close follows the closers", .spans = .wrapper, .text = "<tool_call>\n<function=f>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call></parameter>", .grammar = true },
        .{ .name = "arg_value close follows the closers", .spans = .wrapper, .text = "<tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value></tool_call></arg_value>", .grammar = true },
        .{ .name = "dsml close follows the closers", .spans = .dsml, .text = "<" ++ dsml ++ "invoke name=\"f\"><" ++ dsml ++ "parameter name=\"k\" string=\"true\">v</" ++ dsml ++ "parameter></" ++ dsml ++ "invoke></" ++ dsml ++ "parameter>", .grammar = true },
        .{ .name = "invoke close follows the closers", .spans = .invoke, .text = "<invoke name=\"f\"><parameter name=\"k\">v</parameter></invoke></parameter>" },
        .{ .name = "function_tag hermes close follows the closers", .spans = .function_tag, .text = "<function=f>\n<parameter=k>\nv\n</parameter>\n</function></parameter>", .grammar = true },
        .{ .name = "function_tag minicpm5 close follows the closer", .spans = .function_tag, .text = "<function name=\"f\"><param name=\"k\">v</param></function></param>" },
        .{ .name = "function_tag minicpm5 value spells its closer", .spans = .function_tag, .text = "<function name=\"f\"><param name=\"k\">a </function> b</param></function> t </param>" },
    };
    const closers = [_][]const u8{ "</tool_call>", "</tool>", "</function>", "<tool_call|>", "</invoke>", "</" ++ dsml ++ "invoke>", "</" ++ dsml ++ "tool_calls>" };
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
