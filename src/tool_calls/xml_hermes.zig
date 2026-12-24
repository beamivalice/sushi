//! Hermes `<function=...>`, XML parameter extraction, `<tool_write>`, DSML/arg_key/invoke,
//! and self-closing tool-tag parsers.
//! Rank 4 in the `chat-parse-layer` DAG (imports only L0..L2; does NOT import `json_repair`).
const std = @import("std");
const json_text = @import("../text/json_text.zig");
const reply_tags = @import("../reply_tags.zig");
const tool_syntax = @import("../tool_syntax.zig");
const tool_reading = @import("../tool_reading.zig");
const tagLenAt = reply_tags.callTagLenAt;
const appendJsonString = json_text.appendJsonString;
const ParsedToolCall = tool_syntax.ParsedToolCall;
const balancedJsonObject = tool_syntax.balancedJsonObject;
const DSML_INVOKE_TAG = tool_syntax.DSML_INVOKE_TAG;
const DSML_INVOKE_CLOSE = tool_syntax.DSML_INVOKE_CLOSE;
const DSML_PARAM_TAG = tool_syntax.DSML_PARAM_TAG;
const dsmlFind = tool_syntax.dsmlFind;
const dsmlParamClose = tool_syntax.dsmlParamClose;
const dsmlAttr = tool_syntax.dsmlAttr;
const InvokeDialect = tool_syntax.InvokeDialect;
const nextInvokeParam = tool_syntax.nextInvokeParam;
const invokeCloserOutsideValue = tool_syntax.invokeCloserOutsideValue;
const argValueClose = tool_syntax.argValueClose;
const hermesValueEnd = tool_syntax.hermesValueEnd;
const hermesParamSpanEnclosing = tool_syntax.hermesParamSpanEnclosing;

/// `:opensource` tag spelling: `<tool_calls:opensource>` around `<tool_call:opensource>NAME<arg_key:opensource>K
/// </arg_key:opensource><arg_value:opensource>V</arg_value:opensource></tool_call:opensource>`. The copy in GLM's
/// plain tags with the wrapper dropped, or null when the text has none. A value (as `argValueClose` ends it) and a call
/// of another dialect are copied as written: the repair changes call structure, never a value's bytes.
pub fn opensourceTagRepair(think_reading: reply_tags.Reading, allocator: std.mem.Allocator, text: []const u8) !?[]u8 {
    if (std.mem.indexOf(u8, text, ":opensource>") == null) return null;
    const pairs = [_][2][]const u8{
        .{ "<tool_calls:opensource>", "" },           .{ "</tool_calls:opensource>", "" },
        .{ "<tool_call:opensource>", "<tool_call>" }, .{ "</tool_call:opensource>", "</tool_call>" },
        .{ "<arg_key:opensource>", "<arg_key>" },     .{ "</arg_key:opensource>", "</arg_key>" },
        .{ "<arg_value:opensource>", "<arg_value>" }, .{ "</arg_value:opensource>", "</arg_value>" },
    };
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var reader = tool_reading.Reader.init(think_reading, text, true);
    var foreign: ?tool_reading.Call = null;
    var reading = true;
    var key_closed = false;
    var i: usize = 0;
    outer: while (i < text.len) {
        while (reading and (foreign == null or foreign.?.start < i)) {
            const c = reader.next() orelse {
                reading = false;
                foreign = null;
                break;
            };
            if (!tool_reading.isArgKeyCall(text, c)) foreign = c;
        }
        if (foreign) |c| if (c.start == i) {
            const end = c.end orelse text.len;
            try out.appendSlice(allocator, text[i..end]);
            i = end;
            continue;
        };
        if (text[i] == '<') {
            if (key_closed) if (tagLenAt(text[i..], "<arg_value")) |len| {
                const start = i + len;
                const end = argValueClose(think_reading, text, start) orelse text.len;
                try out.appendSlice(allocator, "<arg_value>");
                try out.appendSlice(allocator, text[start..end]);
                i = end;
                key_closed = false;
                continue;
            };
            for (pairs) |p| if (std.mem.startsWith(u8, text[i..], p[0])) {
                try out.appendSlice(allocator, p[1]);
                i += p[0].len;
                key_closed = std.mem.eql(u8, p[1], "</arg_key>");
                continue :outer;
            };
            if (tagLenAt(text[i..], "</arg_key")) |len| {
                try out.appendSlice(allocator, text[i .. i + len]);
                i += len;
                key_closed = true;
                continue;
            }
        }
        if (!std.ascii.isWhitespace(text[i])) key_closed = false;
        try out.append(allocator, text[i]);
        i += 1;
    }
    return try out.toOwnedSlice(allocator);
}

/// A `<tool_call>` at `wrapper` whose body opens with a special token (`token`..`token_end`) spelled where `<` belongs.
const SpecialOpener = struct { wrapper: usize, token: usize, token_end: usize };

/// `text` with the token of each opener read as `<`, those `accept` leaves out kept as written.
fn spliceSpecialOpeners(allocator: std.mem.Allocator, text: []const u8, openers: []const SpecialOpener, accept: ?[]const bool) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var copied: usize = 0;
    for (openers, 0..) |o, k| {
        if (accept) |a| if (!a[k]) continue;
        try out.appendSlice(allocator, text[copied..o.token]);
        try out.append(allocator, '<');
        copied = o.token_end;
    }
    try out.appendSlice(allocator, text[copied..]);
    return try out.toOwnedSlice(allocator);
}

/// `<tool_call>` followed by a special token spelled where `<` belongs
/// (`<|im_start|>function=x>`): the copy with that token read as `<`, or null when none. Only an opener that starts a
/// call is read so: one a value spells is the value's own bytes.
pub fn hermesSpecialOpenerRepair(think_reading: reply_tags.Reading, allocator: std.mem.Allocator, text: []const u8) !?[]u8 {
    const wrapper = "<tool_call>";
    var found: std.ArrayList(SpecialOpener) = .empty;
    defer found.deinit(allocator);
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, text, from, wrapper)) |at| {
        var p = at + wrapper.len;
        from = p;
        while (p < text.len and std.ascii.isWhitespace(text[p])) p += 1;
        if (!std.mem.startsWith(u8, text[p..], "<|")) continue;
        const close = std.mem.indexOfPos(u8, text, p + 2, "|>") orelse continue;
        if (close - p > 32 or std.mem.indexOfAny(u8, text[p + 2 .. close], "<>\n ") != null) continue;
        if (!std.mem.startsWith(u8, text[close + 2 ..], "function=")) continue;
        try found.append(allocator, .{ .wrapper = at, .token = p, .token_end = close + 2 });
        from = close + 2;
    }
    if (found.items.len == 0) return null;

    // Only the text with every opener read ends a call by the call's own value rules; a call opens at a start it reads.
    const all = try spliceSpecialOpeners(allocator, text, found.items, null);
    defer allocator.free(all);
    const starts = try allocator.alloc(bool, found.items.len);
    defer allocator.free(starts);
    @memset(starts, false);
    var reader = tool_reading.Reader.init(think_reading, all, true);
    var k: usize = 0;
    var shift: usize = 0;
    var any = false;
    while (reader.next()) |c| {
        while (k < found.items.len and found.items[k].wrapper - shift < c.start) {
            shift += found.items[k].token_end - found.items[k].token - 1;
            k += 1;
        }
        if (k < found.items.len and found.items[k].wrapper - shift == c.start) {
            starts[k] = true;
            any = true;
        }
    }
    if (!any) return null;
    return try spliceSpecialOpeners(allocator, text, found.items, starts);
}

/// Strip a leading `<parameters>` / trailing `</parameters>` pair if both
/// are present. DSV4 occasionally wraps the args object in this XML
/// container — leaving it in place would defeat the JSON parser. Trims
/// surrounding whitespace.
pub fn stripParametersWrapper(content: []const u8) []const u8 {
    const trimmed = std.mem.trim(u8, content, " \t\n\r");
    const open = "<parameters>";
    const close = "</parameters>";
    if (trimmed.len < open.len + close.len) return trimmed;
    if (!std.mem.startsWith(u8, trimmed, open)) return trimmed;
    if (!std.mem.endsWith(u8, trimmed, close)) return trimmed;
    const inner = trimmed[open.len .. trimmed.len - close.len];
    return std.mem.trim(u8, inner, " \t\n\r");
}

/// Try to parse a tool tag whose body lives entirely in XML-ish
/// attributes. Two terminator shapes are accepted:
///
///   Self-closing /> :
///     <tool name="shell" arguments="{...}"/>
///     <tool name="X" arguments='{...}' />
///     <tool name="X" arguments="{...}'/>             (broken quote — DSV4)
///
///   Empty-body explicit close ></tool*> :
///     <tool_call name="cwd" arguments="{...}"></tool_call>
///     <tool name="X" arguments="{...}"></tool_calls>  (mismatched close OK)
///
/// `slice` MUST start with `<tool` (the caller has already validated the
/// terminator char after that prefix). Returns name + arguments slices into
/// `slice` plus the number of bytes consumed (up to and including the final
/// `>` or `</tool*>` close), or null if this isn't a shape we can parse.
///
/// We never trust the XML quoting around `arguments=` — the model frequently
/// uses `"` to open and `'` to close, or doesn't escape inner `"` at all.
/// Instead we expect a `{` immediately (optionally after a single opening
/// quote) and snap a balanced JSON object via `balancedJsonObject`. That
/// strategy is what makes the DSV4 fragment parse cleanly even though the
/// surrounding XML is malformed.
pub fn parseSelfClosingToolTag(slice: []const u8) ?struct { name: []const u8, arguments: []const u8, consumed: usize } {
    if (slice.len < "<tool".len) return null;
    if (!std.mem.startsWith(u8, slice, "<tool")) return null;
    // Bound the scan window so a runaway tag can't pin us forever.
    const limit = @min(slice.len, 8192);

    // Match the exact opening tag name (`<tool`, `<tool_call`, `<tool_calls`,
    // `<tool_request`, `<tool_requests`) and require ASCII whitespace right
    // after it. A tag like `<tool_call>` has no attributes — scanning past `>`
    // would hijack `name=`/`arguments=` attributes from a parameter payload or
    // a later call.
    var attr_start: usize = "<tool".len;
    const suffixes = [_][]const u8{ "_requests", "_request", "_calls", "_call" };
    for (suffixes) |suf| {
        if (attr_start + suf.len <= limit and std.mem.eql(u8, slice[attr_start .. attr_start + suf.len], suf)) {
            attr_start += suf.len;
            break;
        }
    }
    if (attr_start >= limit) return null;
    const after_name = slice[attr_start];
    if (after_name != ' ' and after_name != '\t' and after_name != '\n' and after_name != '\r') return null;

    // Single-pass scan inside the opening tag header for `name=` and
    // `arguments=` in either order. Stop immediately at `>` or `/>` outside
    // quotes and JSON braces so we never cross into the element body.
    var name: ?[]const u8 = null;
    var args: ?[]const u8 = null;
    var i: usize = attr_start;
    var k: ?usize = null;
    while (i < limit) {
        while (i < limit and (slice[i] == ' ' or slice[i] == '\t' or slice[i] == '\n' or slice[i] == '\r')) i += 1;
        if (i >= limit) return null;
        if (slice[i] == '>') {
            k = i;
            break;
        }
        if (slice[i] == '/' and i + 1 < limit and slice[i + 1] == '>') {
            k = i;
            break;
        }
        const at_attr_boundary = i == attr_start or
            slice[i - 1] == ' ' or slice[i - 1] == '\t' or slice[i - 1] == '\n' or slice[i - 1] == '\r' or
            slice[i - 1] == '"' or slice[i - 1] == '\'';
        if (at_attr_boundary and name == null and i + "name=".len < limit and std.mem.eql(u8, slice[i .. i + "name=".len], "name=")) {
            const q_pos = i + "name=".len;
            const quote = slice[q_pos];
            if (quote == '"' or quote == '\'') {
                const val_start = q_pos + 1;
                const val_end_rel = std.mem.indexOfScalar(u8, slice[val_start..limit], quote) orelse return null;
                name = slice[val_start .. val_start + val_end_rel];
                i = val_start + val_end_rel + 1;
                continue;
            }
        }
        if (at_attr_boundary and args == null and i + "arguments=".len < limit and std.mem.eql(u8, slice[i .. i + "arguments=".len], "arguments=")) {
            var j: usize = i + "arguments=".len;
            // Skip an opening quote if present.
            if (j < limit and (slice[j] == '"' or slice[j] == '\'')) j += 1;
            // Skip whitespace between the quote and the JSON object.
            while (j < limit and (slice[j] == ' ' or slice[j] == '\t')) j += 1;
            if (j >= limit or slice[j] != '{') return null;
            const sub = slice[j..limit];
            const json = balancedJsonObject(sub) orelse return null;
            args = json;
            const json_off = @intFromPtr(json.ptr) - @intFromPtr(sub.ptr);
            i = j + json_off + json.len;
            // Tolerate a stray or mismatched closing quote (model often closes
            // args with `'` even though the opener was `"`).
            while (i < limit and (slice[i] == '"' or slice[i] == '\'')) i += 1;
            continue;
        }
        if (slice[i] == '"' or slice[i] == '\'') {
            const q = slice[i];
            const next_q = std.mem.indexOfScalar(u8, slice[i + 1 .. limit], q) orelse return null;
            i = i + 1 + next_q + 1;
            continue;
        }
        i += 1;
    }

    if (name == null or args == null or k == null) return null;
    const term = k.?;

    // Accept either:
    //   a) `/>` — self-closing.
    //   b) `>` followed (possibly across whitespace) by `</tool*>` —
    //      empty body, explicit close marker.
    if (slice[term] == '/') {
        if (term + 1 >= limit or slice[term + 1] != '>') return null;
        return .{ .name = name.?, .arguments = args.?, .consumed = term + 2 };
    }
    if (slice[term] == '>') {
        var w: usize = term + 1;
        while (w < slice.len and (slice[w] == ' ' or slice[w] == '\t' or slice[w] == '\n' or slice[w] == '\r')) w += 1;
        const close_markers = [_][]const u8{
            "</tool_call>",    "</tool_calls>",
            "</tool_request>", "</tool_requests>",
            "</tool>",
        };
        for (close_markers) |m| {
            if (w + m.len <= slice.len and std.mem.eql(u8, slice[w .. w + m.len], m)) {
                return .{ .name = name.?, .arguments = args.?, .consumed = w + m.len };
            }
        }
    }
    return null;
}

/// DSV4-Flash XML-element tool form: the body of a `<tool_calls>`-style
/// wrapper carries the tool name and each argument as plain child elements —
/// no JSON anywhere (captured live, 2026-06-10):
///     <tool_name>shell</tool_name>
///     <command>df -h / | grep -v "Filesystem"</command>
/// The name comes from a <tool_name>, <name>, or <tool> element; every other
/// simple `<key>text</key>` pair becomes a string argument. Strict on shape:
/// non-whitespace between elements, an unclosed element, a duplicate name
/// element, or a missing name returns null so prose-ish markup can't
/// half-execute.
/// Tag suffixes after `tool_` that mark tool RESULTS or metadata, never tool
/// names. `<tool_output>…</tool_output>` is DSV4 hallucinating the result of
/// a call it never made — mapping it onto a tool named "output" would
/// fabricate a call out of thin air. `name` guards the bare XML-element-form
/// child (`<tool_name>shell</tool_name>`) appearing outside its wrapper.
const xml_tag_reserved_names = [_][]const u8{
    "output", "outputs", "result", "results", "response", "responses", "error", "errors", "name",
};

/// XML-element-TAG tool form: `<tool_NAME><key>value</key>…</tool_NAME>`,
/// the tool name embedded in the tag itself (DSV4 training-bias family;
/// captured live 2026-06-10: `<tool_read>` / `<tool_edit>`). `slice` starts
/// at `<tool`. Returns the parsed call plus bytes consumed through the close
/// tag, or null when the shape doesn't hold (no attributes allowed, exact
/// close required, reserved names rejected, body must be all elements).
pub fn parseXmlElementTagToolCall(
    allocator: std.mem.Allocator,
    slice: []const u8,
) !?struct { call: ParsedToolCall, consumed: usize } {
    std.debug.assert(std.mem.startsWith(u8, slice, "<tool"));
    const name_start = "<tool_".len;
    if (slice.len <= name_start) return null;
    var name_end = name_start;
    while (name_end < slice.len and
        (std.ascii.isAlphanumeric(slice[name_end]) or slice[name_end] == '_')) : (name_end += 1)
    {}
    if (name_end == name_start) return null; // bare `<tool_>`
    if (name_end >= slice.len or slice[name_end] != '>') return null; // attributes → not this form
    const tool_name = slice[name_start..name_end];
    for (xml_tag_reserved_names) |reserved| {
        if (std.ascii.eqlIgnoreCase(tool_name, reserved)) return null;
    }
    var close_buf: [72]u8 = undefined;
    if (tool_name.len + "</tool_>".len > close_buf.len) return null;
    const close_tag = std.fmt.bufPrint(&close_buf, "</tool_{s}>", .{tool_name}) catch return null;
    const body_start = name_end + 1;
    const close_rel = std.mem.indexOf(u8, slice[body_start..], close_tag) orelse return null;
    const body = slice[body_start .. body_start + close_rel];
    const args = parseXmlElementArgsJson(allocator, body) orelse blk: {
        // JSON-args body variant of the same form, also captured live:
        // `<tool_write>\n{"path": …, "content": …}\n</tool_write>`. The whole
        // object IS the args. The trimmed body must START with `{` so prose
        // that merely contains braces never produces arguments.
        const trimmed = std.mem.trim(u8, body, " \t\n\r");
        if (trimmed.len == 0 or trimmed[0] != '{') return null;
        const json_body = balancedJsonObject(trimmed) orelse return null;
        const parsed = tool_syntax.parseArgs(allocator, json_body) catch return null;
        defer parsed.deinit();
        if (parsed.value != .object) return null;
        break :blk std.json.Stringify.valueAlloc(allocator, parsed.value, .{}) catch return null;
    };
    const name_owned = allocator.dupe(u8, tool_name) catch {
        allocator.free(args);
        return null;
    };
    return .{
        .call = .{ .name = name_owned, .arguments = args },
        .consumed = body_start + close_rel + close_tag.len,
    };
}

/// Parse a body consisting ENTIRELY of `<key>value</key>` child elements into
/// a JSON args string. Values are kept verbatim, so nested markup (DSV4's
/// `<edits><oldText>…</oldText>…</edits>`) survives as the arg's string
/// value. Returns null unless every non-whitespace byte belongs to an element
/// and at least one element is present — a plain-text body must never
/// produce arguments.
fn parseXmlElementArgsJson(allocator: std.mem.Allocator, body: []const u8) ?[]u8 {
    var args_map: std.json.ObjectMap = .empty;
    defer args_map.deinit(allocator);
    var count: usize = 0;
    var i: usize = 0;
    while (i < body.len) {
        while (i < body.len and std.ascii.isWhitespace(body[i])) i += 1;
        if (i >= body.len) break;
        if (body[i] != '<') return null;
        const key_start = i + 1;
        var j = key_start;
        while (j < body.len and (std.ascii.isAlphanumeric(body[j]) or body[j] == '_')) j += 1;
        if (j == key_start or j >= body.len or body[j] != '>') return null;
        const key = body[key_start..j];
        const val_start = j + 1;
        var close_buf: [64]u8 = undefined;
        if (key.len + 3 > close_buf.len) return null;
        const close_tag = std.fmt.bufPrint(&close_buf, "</{s}>", .{key}) catch return null;
        const rel = std.mem.indexOf(u8, body[val_start..], close_tag) orelse return null;
        args_map.put(allocator, key, .{ .string = body[val_start .. val_start + rel] }) catch return null;
        count += 1;
        i = val_start + rel + close_tag.len;
    }
    if (count == 0) return null;
    return std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = args_map }, .{}) catch null;
}

/// Earliest position at/after `from` where any of `needles` occurs, or null.
fn isBareToolName(body: []const u8) bool {
    const name = std.mem.trim(u8, body, " \t\n\r");
    if (name.len == 0) return false;
    for (name) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.')) return false;
    }
    return true;
}

fn earliestIndexOfAny(text: []const u8, from: usize, needles: []const []const u8) ?usize {
    if (from > text.len) return null;
    var best: ?usize = null;
    for (needles) |n| {
        if (n.len == 0) return from;
        const limit = if (best) |b| blk: {
            if (b == from) return from;
            break :blk @min(text.len, b +| (n.len - 1));
        } else text.len;
        if (from >= limit) continue;
        if (std.mem.indexOfPos(u8, text[0..limit], from, n)) |q| {
            if (best == null or q < best.?) best = q;
        }
    }
    return best;
}

/// A tool-name character per the identifier alphabet every template family's
/// names draw from. Anything outside this set (a channel marker's `>`, a
/// payload's `}`, prose punctuation) terminates a name run.
fn toolNameChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '.' or c == '-';
}

/// The trailing identifier run ending at `end` (exclusive): a name that
/// echoed a channel marker (`<|marker|>bash`) resolves to the bare NAME.
fn trailingNameRun(text: []const u8, end: usize) []const u8 {
    var start = end;
    while (start > 0 and toolNameChar(text[start - 1])) start -= 1;
    return text[start..end];
}

/// Monotonic forward-cached cursor for `dsmlFind` so repeated probes across parameters and calls stay O(N).
const DsmlCursor = struct {
    hit: ?tool_syntax.DsmlHit = null,
    known: bool = false,

    inline fn find(self: *DsmlCursor, text: []const u8, from: usize, comptime tag: tool_syntax.DsmlTag) ?tool_syntax.DsmlHit {
        if (self.known) {
            if (self.hit) |h| {
                if (h.at >= from) return h;
            } else {
                return null;
            }
        }
        self.hit = dsmlFind(text, from, tag);
        self.known = true;
        return self.hit;
    }
};

/// DeepSeek-V4 DSML tool calls:
///   `<｜DSML｜tool_calls>` wrapping
///   `<｜DSML｜invoke name="X">` +
///   `<｜DSML｜parameter name="k" string="true|false">v</｜DSML｜parameter>`.
/// string="true" values are raw text (JSON-escaped here); string="false"
/// values are already JSON (validated; invalid degrades to an honest string).
/// House conventions: the parser keys on the INVOKE marker (a dropped
/// wrapper or invoke-close still parses — delimiter-drop class), values run
/// to the CONFIRMED closing tag (rich values with `<`/newlines survive),
/// truncation salvages NAME + completed pairs (fragments dropped), keys are
/// escaped + deduped (last wins) so emitted arguments are ALWAYS valid JSON.
pub fn parseDsmlToolCalls(allocator: std.mem.Allocator, text: []const u8, calls: *std.ArrayList(ParsedToolCall)) !void {
    const ParamVal = struct { value: []const u8, is_string: bool };
    var invoke_cur: DsmlCursor = .{};
    var param_cur: DsmlCursor = .{};
    var close_cur: DsmlCursor = .{};
    var pos: usize = 0;
    while (invoke_cur.find(text, pos, DSML_INVOKE_TAG)) |inv| {
        var p = inv.end;
        const tag_end = std.mem.indexOfScalarPos(u8, text, p, '>') orelse break;
        const name = dsmlAttr(text[p..tag_end], "name") orelse {
            pos = tag_end + 1;
            continue;
        };
        p = tag_end + 1;

        var params: std.StringArrayHashMapUnmanaged(ParamVal) = .empty;
        defer params.deinit(allocator);
        while (true) {
            const next_param = param_cur.find(text, p, DSML_PARAM_TAG);
            const next_close = close_cur.find(text, p, DSML_INVOKE_CLOSE);
            const next_invoke = invoke_cur.find(text, p, DSML_INVOKE_TAG);
            const np = if (next_param) |h| h.at else std.math.maxInt(usize);
            const nc = if (next_close) |h| h.at else std.math.maxInt(usize);
            const ni = if (next_invoke) |h| h.at else std.math.maxInt(usize);
            if (np == std.math.maxInt(usize) and nc == std.math.maxInt(usize) and ni == std.math.maxInt(usize)) {
                // truncated invoke: ship NAME + completed pairs
                p = text.len;
                break;
            }
            if (nc <= np and nc <= ni) {
                p = next_close.?.end;
                break;
            }
            if (ni < np) {
                // dropped invoke-close — the next call starts here; the outer
                // loop picks it up from `p`.
                p = ni;
                break;
            }
            // parameter
            var q = next_param.?.end;
            const ptag_end = std.mem.indexOfScalarPos(u8, text, q, '>') orelse {
                p = text.len;
                break;
            };
            const attrs = text[q..ptag_end];
            const pkey = dsmlAttr(attrs, "name");
            const pstring = dsmlAttr(attrs, "string");
            const vstart = ptag_end + 1;
            const vclose = dsmlParamClose(text, vstart) orelse {
                // unterminated value = server-cut fragment; drop it, end scan
                p = text.len;
                break;
            };
            q = vclose.end;
            if (pkey) |k| {
                const value = text[vstart..vclose.at];
                // Only the template's own `string="false"` marks a JSON value; an absent attr is a string.
                const is_string = if (pstring) |sf| !std.mem.eql(u8, sf, "false") else true;
                // dedup: last wins while preserving first-seen key order
                try params.put(allocator, k, .{ .value = value, .is_string = is_string });
            }
            p = q;
        }

        // Build the arguments object: escaped keys, escaped string values,
        // raw (validated) JSON values.
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);
        try out.append(allocator, '{');
        const keys = params.keys();
        const vals = params.values();
        for (keys, vals, 0..) |k, prm, i| {
            if (i > 0) try out.append(allocator, ',');
            try appendJsonString(allocator, &out, k);
            try out.append(allocator, ':');
            if (!prm.is_string) {
                if (try dsmlJsonValue(allocator, prm.value)) |json_val| {
                    defer allocator.free(json_val);
                    try out.appendSlice(allocator, json_val);
                } else {
                    try appendJsonString(allocator, &out, prm.value);
                }
            } else {
                try appendJsonString(allocator, &out, prm.value);
            }
        }
        try out.append(allocator, '}');
        const name_owned = try allocator.dupe(u8, name);
        errdefer allocator.free(name_owned);
        const args_owned = try out.toOwnedSlice(allocator);
        errdefer allocator.free(args_owned);
        try calls.append(allocator, .{ .name = name_owned, .arguments = args_owned });
        pos = p;
    }
}

/// Validates a DSML `string="false"` parameter value as JSON, preserving exact trimmed
/// spelling when already duplicate-free and re-emitting deduplicated JSON via `parseArgs`
/// when duplicate keys are present.
fn dsmlJsonValue(allocator: std.mem.Allocator, value: []const u8) !?[]u8 {
    const trimmed = std.mem.trim(u8, value, " \t\n\r");
    if (trimmed.len == 0) return null;
    if (std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{ .parse_numbers = false })) |strict| {
        strict.deinit();
        return try allocator.dupe(u8, trimmed);
    } else |_| {}
    const parsed = tool_syntax.parseArgs(allocator, trimmed) catch return null;
    defer parsed.deinit();
    return try std.json.Stringify.valueAlloc(allocator, parsed.value, .{});
}

// ── Claude-style `<invoke>` tool calls ──
//
// Every parameter is a RAW string (the reference explicitly does not strip
// spaces — the Hermes trim gap stays Hermes'); the schema coercion chokepoint
// types it, never its spelling. The parser keys on the
// INVOKE tag so a dropped wrapper still parses (delimiter-drop class), and
// truncation salvages NAME + completed parameters — never fragment values.
pub fn parseInvokeToolCalls(allocator: std.mem.Allocator, text: []const u8, calls: *std.ArrayList(ParsedToolCall), comptime d: InvokeDialect) !void {
    // An inferred dialect's opener alone is prose ("wrap it in <invoke name=\"bash\">", even naming a declared
    // tool): a call also carries a parameter or its close, as the reading's cut (`tool_reading.markupStart`) demands.
    if (d.inferred and std.mem.indexOf(u8, text, d.param ++ " ") == null and std.mem.indexOf(u8, text, d.invoke_close) == null) return;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, text, pos, d.invoke)) |inv| {
        const after_tag = inv + d.invoke.len;
        const seg = text[after_tag..];
        // `<invoked>` is a word, not the tag.
        if (seg.len > 0 and !std.ascii.isWhitespace(seg[0])) {
            pos = after_tag;
            continue;
        }
        // Attribute scan bounded so a runaway unclosed quote can't eat the
        // rest of the output.
        const raw_name = dsmlAttr(seg[0..@min(seg.len, 512)], "name") orelse {
            pos = after_tag;
            continue;
        };
        // No real tool name carries a channel marker (corpus invariant —
        // the marker-echo class).
        var name_slice = raw_name;
        if (std.mem.indexOf(u8, name_slice, "<|") != null) {
            name_slice = trailingNameRun(name_slice, name_slice.len);
        }
        if (name_slice.len == 0) {
            pos = after_tag;
            continue;
        }

        var args_json: ?[]const u8 = null;
        errdefer if (args_json) |aj| allocator.free(aj);
        if (std.mem.indexOfScalar(u8, seg, '>')) |te| {
            const body_all = seg[te + 1 ..];
            // An inferred opener must own a parameter or close before the next opener,
            // else it is prose and would borrow the next call's body.
            if (d.inferred) {
                const own = body_all[0 .. std.mem.indexOf(u8, body_all, d.invoke) orelse body_all.len];
                if (std.mem.indexOf(u8, own, d.param ++ " ") == null and std.mem.indexOf(u8, own, d.invoke_close) == null) {
                    pos = after_tag;
                    continue;
                }
            }
            const closer = invokeCloserOutsideValue(body_all, d);
            args_json = try invokeParamsToJson(allocator, body_all[0 .. closer orelse body_all.len], d);
            pos = if (closer) |c|
                after_tag + te + 1 + c + d.invoke_close.len
            else
                text.len; // truncated body — completed params already salvaged
        } else {
            pos = text.len; // truncated inside the opening tag: NAME + {}
        }

        const name = try allocator.dupe(u8, name_slice);
        errdefer allocator.free(name);
        const arguments = if (args_json) |aj| blk: {
            args_json = null;
            break :blk aj;
        } else try allocator.dupe(u8, "{}");
        errdefer allocator.free(arguments);
        try calls.append(allocator, .{ .name = name, .arguments = arguments, .inferred = d.inferred });
    }
}

/// Assemble `<parameter name="k">v</parameter>` runs into a JSON
/// object string of raw string values, exact bytes. Keys are escaped + deduped
/// (last wins) via ObjectMap+Stringify, so emitted arguments are ALWAYS valid
/// JSON. Returns null when no complete parameter was found.
fn invokeParamsToJson(allocator: std.mem.Allocator, body: []const u8, comptime d: InvokeDialect) !?[]const u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var map: std.json.ObjectMap = .empty;
    var pos: usize = 0;
    var found = false;
    // No close by end of text = fragment, dropped.
    while (nextInvokeParam(body, pos, d)) |param| {
        const vend = param.vend orelse break;
        try map.put(aa, param.name, .{ .string = body[param.vstart..vend] });
        found = true;
        pos = vend + d.param_close.len;
    }
    if (!found) return null;
    return try std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = map }, .{});
}

/// Muse-Glimmer-1.5 ATEM XML tool-call parser:
///   `<atem:function_calls>\n<atem:invoke name="NAME">\n<atem:parameter name="K">V</atem:parameter>\n</atem:invoke>\n</atem:function_calls>`
/// Exact ATEM semantics (`chat_template.jinja:108`):
///   - Unescapes XML entities in `name` attributes (`&quot;`, `&#39;`, `&apos;`, `&lt;`, `&gt;`, `&amp;`).
///   - Preserves parameter value whitespace verbatim (never trims spaces or newlines).
///   - Linear closer scanning via `reply_tags.Next` (`AtemParamCursor` + `atemInvokeCloserOutsideValue`).
///   - Emits raw string parameter values into valid JSON; `tool_schema.coerceToolArgsToSchema` types scalars/containers.
fn findTagCloseOutsideQuotes(seg: []const u8) ?usize {
    var i: usize = 0;
    while (i < seg.len) {
        const c = seg[i];
        if (c == '"' or c == '\'') {
            const close = std.mem.indexOfScalarPos(u8, seg, i + 1, c) orelse return null;
            i = close + 1;
            continue;
        }
        if (c == '>') return i;
        i += 1;
    }
    return null;
}

pub fn parseAtemToolCalls(allocator: std.mem.Allocator, text: []const u8, calls: *std.ArrayList(ParsedToolCall)) !void {
    const d = tool_syntax.ATEM_INVOKE;
    var inv_next: reply_tags.Next = .{ .needle = d.invoke };
    var pos: usize = 0;
    while (inv_next.find(text, pos)) |inv| {
        const after_tag = inv + d.invoke.len;
        const seg = text[after_tag..];
        if (seg.len == 0 or !std.ascii.isWhitespace(seg[0])) {
            pos = after_tag;
            continue;
        }
        const tag_limit = @min(seg.len, 512);
        const te = findTagCloseOutsideQuotes(seg[0..tag_limit]) orelse {
            // Unterminated `<atem:invoke ...` opening tag: never emit a half-typed prefix name
            // (e.g. `<atem:invoke name="read` matching `"read"` before `"read_file"` arrives).
            pos = text.len;
            break;
        };
        const raw_name = tool_syntax.quotedAttrValue(seg[0..te], "name") orelse
            dsmlAttr(seg[0..te], "name") orelse {
            pos = after_tag + te + 1;
            continue;
        };
        var name_slice = raw_name;
        if (std.mem.indexOf(u8, name_slice, "<|") != null) {
            name_slice = trailingNameRun(name_slice, name_slice.len);
        }
        if (name_slice.len == 0) {
            pos = after_tag + te + 1;
            continue;
        }
        const name = try tool_syntax.unescapeXmlAttr(allocator, name_slice);
        errdefer allocator.free(name);
        if (name.len == 0) {
            allocator.free(name);
            pos = after_tag + te + 1;
            continue;
        }

        const body_all = seg[te + 1 ..];
        const closer = tool_syntax.atemInvokeCloserOutsideValue(body_all);
        var args_json: ?[]const u8 = try atemParamsToJson(allocator, body_all[0 .. closer orelse body_all.len]);
        errdefer if (args_json) |aj| allocator.free(aj);
        pos = if (closer) |c|
            after_tag + te + 1 + c + d.invoke_close.len
        else
            text.len;

        const arguments = if (args_json) |aj| blk: {
            args_json = null;
            break :blk aj;
        } else try allocator.dupe(u8, "{}");
        errdefer allocator.free(arguments);
        try calls.append(allocator, .{ .name = name, .arguments = arguments, .inferred = false });
    }
}

fn atemParamsToJson(allocator: std.mem.Allocator, body: []const u8) !?[]const u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var map: std.json.ObjectMap = .empty;
    var pcur: tool_syntax.AtemParamCursor = .{};
    var pos: usize = 0;
    var found = false;
    while (tool_syntax.nextAtemParam(body, pos, &pcur)) |param| {
        const vend = param.vend orelse break;
        const key = try tool_syntax.unescapeXmlAttr(aa, param.name);
        try map.put(aa, key, .{ .string = body[param.vstart..vend] });
        found = true;
        pos = vend + tool_syntax.ATEM_INVOKE.param_close.len;
    }
    if (!found) return null;
    return try std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = map }, .{});
}

/// GLM's tag-format tool calls: a BARE `<tool_call>` opener, the NAME, then
/// `<arg_key>K</arg_key><arg_value>V</arg_value>` pairs:
///   <tool_call>NAME
///   <arg_key>KEY</arg_key>
///   <arg_value>VALUE</arg_value> …
///   </tool_call> …
/// Values are kept as RAW STRINGS: the template `tojson`s non-string values on
/// the way in, and the schema-driven coercion at the server chokepoint types
/// them on the way back (types come from the SCHEMA, never the value's
/// spelling). Args build through ObjectMap + Stringify — keys escaped,
/// duplicates first-wins — per the tag-format-converter class rule. Truncation
/// (max_tokens mid-call, the big-file-write class) recovers with the CLOSED
/// key/value pairs only; partial values are never salvaged.
pub fn parseArgKeyToolCalls(allocator: std.mem.Allocator, text: []const u8, calls: *std.ArrayList(ParsedToolCall)) !void {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, text, pos, "<tool_call>")) |p| {
        const after_base = p + "<tool_call".len;
        // Bare `<tool_call>` has two sub-formats sharing this opener:
        //   • Hermes JSON `<tool_call>{…}` / function-tag `<tool_call><function=…>`
        //     → the generic scan reads those; fall through.
        //   • GLM: `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>…`
        //     — bare opener, NAME, then arg_key/arg_value pairs. Route HERE only
        //     when an `<arg_key` precedes this call's close (the unambiguous GLM
        //     signal a JSON/function body never has), so the Hermes path is
        //     untouched.
        const body = after_base + 1;
        const this_close = std.mem.indexOfPos(u8, text, body, "</tool_call") orelse text.len;
        const ak_probe_limit = @min(text.len, this_close +| ("<arg_key".len - 1));
        const ak_probe = std.mem.indexOfPos(u8, text[0..ak_probe_limit], body, "<arg_key") orelse text.len;
        // A parameterless GLM call has no <arg_key>: its whole body is
        // the bare NAME, a shape neither the JSON nor `<function=` arms read.
        if (!(ak_probe < this_close or isBareToolName(text[body..this_close]))) {
            pos = after_base;
            continue;
        }
        const name_start = body;

        // NAME runs to the first structural marker after the opener. A mangled
        // call (weak model) closes the name with </arg_value> instead of
        // newline/<arg_key>, so accept any of them. No marker at all → the cut
        // happened inside the name; nothing to recover.
        const name_bound = @min(this_close, ak_probe);
        const other_limit = @min(text.len, name_bound +| ("</arg_value".len - 1));
        const other_end = earliestIndexOfAny(text[0..other_limit], name_start, &.{
            "<arg_value", "</arg_key", "</arg_value",
        });
        const name_end: usize = blk: {
            if (other_end) |oe| {
                if (oe < name_bound) break :blk oe;
            }
            if (name_bound < text.len) break :blk name_bound;
            pos = name_start;
            continue;
        };
        const name = std.mem.trim(u8, text[name_start..name_end], " \t\n\r");
        if (name.len == 0) {
            pos = name_start;
            continue;
        }

        var args_map: std.json.ObjectMap = .empty;
        defer args_map.deinit(allocator);

        // Parse <arg_key>/<arg_value> pairs, bounded by this call's </tool_call>.
        // SCAN to the next <arg_key> (rather than requiring it right here) so a
        // stray name-close tag between the name and the first key is skipped, and
        // match the KEY block's close TOLERANTLY (</arg_key> OR </arg_value>), as
        // a weak model closes it with </arg_value>. The well-formed path is
        // unchanged: </arg_key> is the earliest close.
        var call_end: usize = this_close;
        var i: usize = name_end;
        var truncated_value = false;
        while (true) {
            // Past the previous value, so a close a value spelled is not this call's.
            if (call_end < i) {
                call_end = std.mem.indexOfPos(u8, text, i, "</tool_call") orelse text.len;
            }
            const ak_limit = @min(text.len, call_end +| ("<arg_key".len - 1));
            const ak_at = std.mem.indexOfPos(u8, text[0..ak_limit], i, "<arg_key") orelse break;
            if (ak_at >= call_end) break;
            const ak_len = tagLenAt(text[ak_at..], "<arg_key") orelse {
                i = ak_at + "<arg_key".len;
                continue;
            };
            const key_start = ak_at + ak_len;
            const ak_close = earliestIndexOfAny(text, key_start, &.{ "</arg_key", "</arg_value" }) orelse {
                truncated_value = true;
                break;
            };
            const ak_close_len = tagLenAt(text[ak_close..], "</arg_key") orelse
                tagLenAt(text[ak_close..], "</arg_value") orelse {
                truncated_value = true;
                break;
            };
            // A doubled opener (`<arg_key><arg_key>K`) keys on the last one.
            var real_start = key_start;
            const dup_limit = @min(text.len, ak_close +| ("<arg_key".len - 1));
            while (real_start < ak_close) {
                const n = std.mem.indexOfPos(u8, text[0..dup_limit], real_start, "<arg_key") orelse break;
                if (n >= ak_close) break;
                real_start = n + (tagLenAt(text[n..], "<arg_key") orelse break);
            }
            const key = std.mem.trim(u8, text[real_start..ak_close], " \t\n\r");
            i = ak_close + ak_close_len;
            while (i < text.len and std.ascii.isWhitespace(text[i])) i += 1;
            const av_len = tagLenAt(text[i..], "<arg_value") orelse {
                if (tagLenAt(text[i..], "</tool_call") == null) truncated_value = true;
                break;
            };
            const val_start = i + av_len;
            const av_close = argValueClose(.text, text, val_start) orelse {
                truncated_value = true;
                break;
            };
            const av_close_len = tagLenAt(text[av_close..], "</arg_value") orelse {
                truncated_value = true;
                break;
            };
            const value = text[val_start..av_close];
            i = av_close + av_close_len;
            if (key.len > 0 and args_map.getEntry(key) == null) {
                try args_map.put(allocator, key, .{ .string = value });
            }
        }

        const args_str = try std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = args_map }, .{});
        errdefer allocator.free(args_str);
        const name_owned = try allocator.dupe(u8, name);
        errdefer allocator.free(name_owned);
        try calls.append(allocator, .{ .name = name_owned, .arguments = args_str });

        if (truncated_value) {
            pos = text.len;
        } else {
            if (call_end < i) {
                call_end = std.mem.indexOfPos(u8, text, i, "</tool_call") orelse text.len;
            }
            if (call_end < text.len) {
                const cl_len = tagLenAt(text[call_end..], "</tool_call") orelse 0;
                pos = if (cl_len > 0) call_end + cl_len else call_end + "</tool_call".len;
            } else {
                pos = i;
            }
        }
    }
}

pub fn parseXmlElementToolCall(allocator: std.mem.Allocator, body: []const u8) ?ParsedToolCall {
    var name: ?[]const u8 = null;
    var args_map: std.json.ObjectMap = .empty;
    defer args_map.deinit(allocator);

    var i: usize = 0;
    while (i < body.len) {
        while (i < body.len and std.ascii.isWhitespace(body[i])) i += 1;
        if (i >= body.len) break;
        if (body[i] != '<') return null;
        const key_start = i + 1;
        var j = key_start;
        while (j < body.len and (std.ascii.isAlphanumeric(body[j]) or body[j] == '_')) j += 1;
        if (j == key_start or j >= body.len or body[j] != '>') return null;
        const key = body[key_start..j];
        const val_start = j + 1;
        var close_buf: [64]u8 = undefined;
        if (key.len + 3 > close_buf.len) return null;
        const close_tag = std.fmt.bufPrint(&close_buf, "</{s}>", .{key}) catch return null;
        const rel = std.mem.indexOf(u8, body[val_start..], close_tag) orelse return null;
        const value = body[val_start .. val_start + rel];
        i = val_start + rel + close_tag.len;

        if (std.mem.eql(u8, key, "tool_name") or std.mem.eql(u8, key, "name") or std.mem.eql(u8, key, "tool")) {
            if (name != null) return null;
            const trimmed_name = std.mem.trim(u8, value, " \t\n\r");
            if (trimmed_name.len == 0) return null;
            name = trimmed_name;
        } else {
            args_map.put(allocator, key, .{ .string = value }) catch return null;
        }
    }

    const n = name orelse return null;
    const args_str = std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = args_map }, .{}) catch return null;
    const name_owned = allocator.dupe(u8, n) catch {
        allocator.free(args_str);
        return null;
    };
    return .{ .name = name_owned, .arguments = args_str };
}

pub const HermesCallSpan = struct {
    call: ParsedToolCall,
    consumed: usize,
};

pub fn parseHermesToolCall(allocator: std.mem.Allocator, block: []const u8) ?ParsedToolCall {
    return (parseHermesToolCallSpan(allocator, block) orelse return null).call;
}

pub fn parseHermesToolCallSpan(allocator: std.mem.Allocator, block: []const u8) ?HermesCallSpan {
    const fn_start_tag = "<function=";
    const fn_start = std.mem.indexOf(u8, block, fn_start_tag) orelse return null;
    var name_start = fn_start + fn_start_tag.len;
    while (name_start < block.len and std.ascii.isWhitespace(block[name_start])) name_start += 1;
    // A name never spans a line or a tag: a newline or `<` before the `>` means the model
    // dropped the `>`, so the name ends there and the body starts there.
    const name_end = std.mem.indexOfAnyPos(u8, block, name_start, ">\n\r<") orelse return null;
    const fn_name = std.mem.trim(u8, block[name_start..name_end], " \t");
    if (!isPlausibleParamName(fn_name)) return null;

    var args_map = std.ArrayList(u8).empty;
    defer args_map.deinit(allocator);
    args_map.append(allocator, '{') catch return null;

    const fn_body_start = if (block[name_end] == '>') name_end + 1 else name_end;
    var fn_end: usize = block.len - fn_body_start;
    var consumed: usize = block.len;
    {
        var from = fn_body_start;
        while (std.mem.indexOfPos(u8, block, from, "</function>")) |found| {
            if (hermesParamSpanEnclosing(block, found)) |past| {
                from = past;
                continue;
            }
            fn_end = found - fn_body_start;
            consumed = found + "</function>".len;
            break;
        }
    }
    const fn_body = block[fn_body_start .. fn_body_start + fn_end];
    // Qwen3.8 frames the body and every value with newlines; MiMo writes both bare,
    // so there a value's edge newlines are its own bytes.
    const framed = std.mem.startsWith(u8, fn_body, "\n") or std.mem.startsWith(u8, fn_body, "\r\n");

    // Track emitted parameter names so a repeated `<parameter=NAME>` can't
    // produce a duplicate JSON key (std.json rejects those with DuplicateField —
    // invalid JSON to the client; live soak record 443, a 0.8B model emitting two
    // `<parameter=edits>` blocks). First occurrence wins.
    var seen_names: std.StringHashMapUnmanaged(void) = .empty;
    defer seen_names.deinit(allocator);

    var param_search: usize = 0;
    var first_param = true;
    while (std.mem.indexOf(u8, fn_body[param_search..], "<parameter=")) |ps| {
        const p_name_start = param_search + ps + "<parameter=".len;
        const p_name_end = std.mem.indexOf(u8, fn_body[p_name_start..], ">") orelse break;
        const p_name = std.mem.trim(u8, fn_body[p_name_start .. p_name_start + p_name_end], " \n");

        // A well-formed `<parameter=NAME>` name is a clean token. When the model
        // malforms the tag — e.g. `<parameter=limit=1` with no closing `>` — the
        // `>`-scan spills across a newline into `</parameter`, and interpolating
        // that raw would emit INVALID JSON (live soak record 317). Detect the
        // malformed name and skip just this opener, so the well-formed sibling
        // parameter after it is still recovered. Advancing to p_name_start (past
        // the `<parameter=` we matched) guarantees forward progress.
        if (!isPlausibleParamName(p_name)) {
            param_search = p_name_start;
            continue;
        }

        const p_val_start = p_name_start + p_name_end + 1;
        const p_val_end = (hermesValueEnd(.text, fn_body, p_val_start) orelse break) - p_val_start;
        const raw_val = fn_body[p_val_start .. p_val_start + p_val_end];
        const p_val = if (framed) stripHermesValueFraming(raw_val) else raw_val;

        // Skip a duplicate name (first wins); still advance past its block.
        const gop = seen_names.getOrPut(allocator, p_name) catch return null;
        if (gop.found_existing) {
            param_search = p_val_start + p_val_end + "</parameter>".len;
            continue;
        }

        if (!first_param) args_map.append(allocator, ',') catch return null;
        first_param = false;

        // Escape the NAME too — belt-and-braces so no parameter name can ever
        // produce invalid JSON, even if a future malformed shape slips the guard.
        appendJsonString(allocator, &args_map, p_name) catch return null;
        args_map.append(allocator, ':') catch return null;

        // Every value is a string, its own whitespace payload: the schema types it at the chokepoint.
        appendJsonString(allocator, &args_map, p_val) catch return null;

        param_search = p_val_start + p_val_end + "</parameter>".len;
    }

    args_map.append(allocator, '}') catch return null;

    const name_owned = allocator.dupe(u8, fn_name) catch return null;
    const args_owned = allocator.dupe(u8, args_map.items) catch {
        allocator.free(name_owned);
        return null;
    };
    return .{
        .call = .{ .name = name_owned, .arguments = args_owned },
        .consumed = consumed,
    };
}

/// The Hermes/Qwen XML tool-call template frames a parameter value with EXACTLY
/// one newline on each side (`<parameter=NAME>\nVALUE\n</parameter>` — pinned by the
/// Qwen3.8 render test in this file), so exactly that framing is what the parser
/// may remove. Everything else between the tags is the value's own bytes: eating
/// a run of newlines, or the spaces an `old_string` needs to match a file
/// "exactly, including indentation", silently mis-edits.
fn stripHermesValueFraming(raw: []const u8) []const u8 {
    var v = raw;
    if (std.mem.startsWith(u8, v, "\r\n")) {
        v = v[2..];
    } else if (std.mem.startsWith(u8, v, "\n")) {
        v = v[1..];
    }
    if (std.mem.endsWith(u8, v, "\r\n")) {
        v = v[0 .. v.len - 2];
    } else if (std.mem.endsWith(u8, v, "\n")) {
        v = v[0 .. v.len - 1];
    }
    return v;
}

/// A parameter name from a well-formed `<parameter=NAME>` tag is a short token
/// with no whitespace or markup. Reject names carrying a newline, angle bracket,
/// quote, or whitespace — those signal the `>`-scan spilled past a malformed tag.
fn isPlausibleParamName(name: []const u8) bool {
    if (name.len == 0 or name.len > 128) return false;
    for (name) |c| {
        switch (c) {
            '\n', '\r', '\t', ' ', '<', '>', '"' => return false,
            else => {},
        }
    }
    return true;
}
