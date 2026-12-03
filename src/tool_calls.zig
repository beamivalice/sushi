const std = @import("std");
const log = @import("log.zig");
const json_text = @import("text/json_text.zig");
const reply_tags = @import("reply_tags.zig");
const tool_syntax = @import("tool_syntax.zig");
const tool_reading = @import("tool_reading.zig");
const tagLenAt = reply_tags.callTagLenAt;
const testing = std.testing;
const appendJsonString = json_text.appendJsonString;
const Dialect = tool_syntax.Dialect;
const ParsedToolCall = tool_syntax.ParsedToolCall;
const jsonIsValidObject = tool_syntax.jsonIsValidObject;
const toolNameIsDeclared = tool_syntax.toolNameIsDeclared;
const DSML_INVOKE_TAG = tool_syntax.DSML_INVOKE_TAG;
const DSML_INVOKE_CLOSE = tool_syntax.DSML_INVOKE_CLOSE;
const DSML_PARAM_TAG = tool_syntax.DSML_PARAM_TAG;
const dsmlFind = tool_syntax.dsmlFind;
const dsmlParamClose = tool_syntax.dsmlParamClose;
const dsmlAttr = tool_syntax.dsmlAttr;
const InvokeDialect = tool_syntax.InvokeDialect;
const BARE_INVOKE = tool_syntax.BARE_INVOKE;
const nextInvokeParam = tool_syntax.nextInvokeParam;
const invokeCloserOutsideValue = tool_syntax.invokeCloserOutsideValue;
const argValueClose = tool_syntax.argValueClose;
const hermesValueEnd = tool_syntax.hermesValueEnd;
const hermesParamSpanEnclosing = tool_syntax.hermesParamSpanEnclosing;
const jsonBodyStringEnd = tool_syntax.jsonBodyStringEnd;

/// Set around a read of the text of a generation that is still running (`reply.pendingCall`, which a stream's keepalive
/// repeats on the growing buffer): the final read writes each `[tool-parse]` note once, so the partial one writes none.
/// Only these notes wait; every other line a read raises still writes.
threadlocal var partial_read_depth: u32 = 0;

pub const PartialRead = struct {
    pub fn begin() PartialRead {
        partial_read_depth += 1;
        return .{};
    }

    pub fn end(self: PartialRead) void {
        _ = self;
        partial_read_depth -= 1;
    }
};

/// `[tool-parse]` lines this thread has written: a test holds a reply to the lines its one final read writes.
pub threadlocal var notes_written: usize = 0;

/// A `[tool-parse]` line: what the parse chain did to the text it read.
pub fn note(level: log.Level, comptime fmt: []const u8, args: anytype) void {
    if (partial_read_depth > 0) return;
    notes_written += 1;
    log.atLevel(level, fmt, args);
}

/// Hy4's spelling of GLM's calls: `<tool_calls:opensource>` around `<tool_call:opensource>NAME<arg_key:opensource>K
/// </arg_key:opensource><arg_value:opensource>V</arg_value:opensource></tool_call:opensource>`. The copy in GLM's
/// plain tags with the wrapper dropped, or null when the text has none. A value (as `argValueClose` ends it) and a call
/// of another dialect are copied as written: the repair changes call structure, never a value's bytes.
fn opensourceTagRepair(think_reading: reply_tags.Reading, allocator: std.mem.Allocator, text: []const u8) !?[]u8 {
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
fn hermesSpecialOpenerRepair(think_reading: reply_tags.Reading, allocator: std.mem.Allocator, text: []const u8) !?[]u8 {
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

/// Parse tool calls from model output of no known dialect, its think tags read as text.
pub fn parseToolCalls(allocator: std.mem.Allocator, text: []const u8) !?[]ParsedToolCall {
    return parseToolCallsAs(.text, allocator, text, null);
}

/// Parse tool calls from model output. The served dialect is read first and the others only when it finds no call:
/// a parameter VALUE carrying another family's markup must never decide the call.
pub fn parseToolCallsAs(reading: reply_tags.Reading, allocator: std.mem.Allocator, text: []const u8, dialect: ?Dialect) !?[]ParsedToolCall {
    var open: ?[]u8 = null;
    defer if (open) |name| allocator.free(name);
    return parseToolCallsOpen(reading, allocator, text, dialect, &open);
}

/// `parseToolCallsAs`, and `open_bare`: the tool a bare unmarked JSON call names when the generation left it open (the
/// name is whole, the object or its array element never closed), owned by the caller. Bare JSON is read only when no
/// marked call is, so a marked call's text never sets it.
pub fn parseToolCallsOpen(reading: reply_tags.Reading, allocator: std.mem.Allocator, text: []const u8, dialect: ?Dialect, open_bare: *?[]u8) !?[]ParsedToolCall {
    const calls = try parseToolCallsLead(reading, allocator, text, dialect, open_bare);
    errdefer {
        if (calls) |cs| {
            for (cs) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(cs);
        }
        if (open_bare.*) |name| {
            allocator.free(name);
            open_bare.* = null;
        }
    }
    if (open_bare.*) |name| if (try reply_tags.withoutLead(allocator, name)) |bare| {
        allocator.free(name);
        open_bare.* = bare;
    };
    const cs = calls orelse return null;
    try dropLeads(allocator, cs);
    return cs;
}

/// A think tag token a call's value holds is the tag the model wrote: no call carries a tag's lead (`reply_tags.withoutLead`).
pub fn dropLeads(allocator: std.mem.Allocator, calls: []ParsedToolCall) !void {
    for (calls) |*tc| {
        if (try reply_tags.withoutLead(allocator, tc.name)) |bare| {
            allocator.free(tc.name);
            tc.name = bare;
        }
        if (try reply_tags.withoutLead(allocator, tc.arguments)) |bare| {
            allocator.free(tc.arguments);
            tc.arguments = bare;
        }
    }
}

fn parseToolCallsLead(reply_reading: reply_tags.Reading, allocator: std.mem.Allocator, reply_text: []const u8, dialect: ?Dialect, open_bare: *?[]u8) !?[]ParsedToolCall {
    // The parsers know no lead: a token opener is read bare, and one plain pieces spell is hidden from them.
    const bare = if (reply_reading == .call_token) try reply_tags.tokenOpenersAsText(allocator, reply_text) else null;
    defer if (bare) |b| allocator.free(b);
    const text = bare orelse reply_text;
    const reading: reply_tags.Reading = if (reply_reading == .call_token) .token else reply_reading;
    // Strip thinking blocks if present
    var effective_text = text;
    var tags: reply_tags.Tags = .{ .reading = reading };
    if (tool_reading.firstOutsideCalls(text, 0, true, &tags, .channel_close)) |end| {
        effective_text = std.mem.trimStart(u8, text[end.pos + end.len ..], "\n ");
    } else if (tool_reading.firstOutsideCalls(text, 0, true, &tags, .think_close)) |close| {
        effective_text = std.mem.trimStart(u8, text[close.pos + close.len ..], "\n ");
    }

    const opensource_fixed = try opensourceTagRepair(reading, allocator, effective_text);
    defer if (opensource_fixed) |r| allocator.free(r);
    if (opensource_fixed) |r| effective_text = r;

    const special_fixed = try hermesSpecialOpenerRepair(reading, allocator, effective_text);
    defer if (special_fixed) |r| allocator.free(r);
    if (special_fixed) |r| effective_text = r;

    var calls = std.ArrayList(ParsedToolCall).empty;
    errdefer {
        for (calls.items) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        calls.deinit(allocator);
    }

    // Look for `<tool…>…</tool…>` patterns. DSV4-Flash hallucinates the
    // spec aggressively; we accept the entire training-bias family:
    //   • `<tool_call>JSON</tool_call>`                      (canonical Hermes)
    //   • `<tool_call name="X">JSON</tool_call>`             (attribute style)
    //   • `<tool_call …>JSON</tool_request>`                 (mismatched close)
    //   • `<tool_calls>JSON</tool_calls>`                    (plural form)
    //   • `<tool_calls name="X">{args}</tool_calls>`         (plural + attr)
    //   • `<tool name="X">{args}</tool_calls>`               (bare-tool open, plural close — nested wrappers)
    //   • `<tool>{json}</tool>`                              (bare tag, body has name+args)
    //   • `<tool name="X" arguments="{...}"/>`               (SELF-CLOSING — DSV4 emits this routinely;
    //                                                          parseSelfClosingToolTag handles broken-quote
    //                                                          variants like `…"}'/>` too)
    // Approach: search for the prefix `<tool` (5 chars). Skip the Gemma 4
    // close marker `<tool_call|>`. Try the self-closing form first (cheap
    // attribute scan + balanced-JSON extraction; tolerates the model's
    // mismatched quotes). If that doesn't match, fall through to the
    // open/close-marker path: scan to the next `>`, optionally capturing
    // `name="X"` / `name='X'`, then locate the earliest of `</tool>`,
    // `</tool_call>`, `</tool_calls>`, `</tool_request>`, `</tool_requests>`.
    // When the body fails to parse, advance only past the OPENING `>` so any
    // inner `<tool…>` blocks get a chance — this is what makes the outer
    // `<tool_calls>` wrapper case work.
    //
    // DeepSeek-V4 native DSML (`<｜DSML｜invoke …>`): distinctive fullwidth-bar
    // marker no other family emits, and the generic `<tool` scan never sees
    // it (the byte before "tool_calls" is `｜`, not `<`).
    // GLM's bare `<tool_call>NAME<arg_key>…` format is tried before the generic `<tool` scan, which would misread
    // its non-JSON arg_key/arg_value body; when a family above it matched, the generic scan is skipped but the
    // shared safety net at the bottom still runs. The function-tag dialect reads the generic scan first.
    if (dialect != .function_tag) try parseTaggedFamilies(reading, allocator, effective_text, &calls, dialect);
    const generic_start = calls.items.len;
    var search_pos: usize = if (calls.items.len > 0) effective_text.len else 0;
    while (search_pos < effective_text.len) {
        const rel = std.mem.indexOf(u8, effective_text[search_pos..], "<tool") orelse break;
        const after_tool = search_pos + rel + "<tool".len;
        if (after_tool >= effective_text.len) break;

        // Reject anything that isn't actually a tool open tag — the char
        // right after `<tool` must be `>`, whitespace, or `_` (suffix coming).
        // Anything else is text like `<toolkit>` or `<toolbar>`; advance past
        // `<tool` and keep scanning.
        const next = effective_text[after_tool];
        if (next != '>' and next != ' ' and next != '\t' and next != '\n' and next != '_') {
            search_pos = after_tool;
            continue;
        }
        // If suffix is `_`, the only accepted continuations are
        // `_call`, `_calls`, `_request`, `_requests`. Any OTHER suffix gets
        // one more chance as the XML-element-TAG form before being rejected:
        // DSV4 embeds the tool name in the tag itself —
        //   `<tool_read>\n<path>mlx.html</path>\n</tool_read>`
        // (2026-06-10 pi html-ds4 capture; both calls leaked as text and pi
        // scored 0/4). Conditions kept tight: tag must close with `>` right
        // after the name (no attributes), an EXACT `</tool_NAME>` close must
        // exist, the name must not be a result-ish marker (`<tool_output>`
        // is DSV4 hallucinating a result, not calling a tool named
        // "output"), and the body must be entirely `<key>value</key>` args.
        if (next == '_') {
            const accepted = [_][]const u8{ "_call", "_calls", "_request", "_requests" };
            var matched = false;
            for (accepted) |suf| {
                if (after_tool + suf.len > effective_text.len) continue;
                if (!std.mem.eql(u8, effective_text[after_tool .. after_tool + suf.len], suf)) continue;
                // Char right after the suffix must be tag-terminating; otherwise
                // `_call` could swallow `<tool_called_X>`.
                const post = after_tool + suf.len;
                if (post >= effective_text.len) break;
                const c = effective_text[post];
                if (c == '>' or c == ' ' or c == '\t' or c == '\n' or c == '/' or c == '|') {
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                const origin = after_tool - "<tool".len;
                if (try parseXmlElementTagToolCall(allocator, effective_text[origin..])) |etc| {
                    try calls.append(allocator, .{ .name = etc.call.name, .arguments = etc.call.arguments });
                    search_pos = origin + etc.consumed;
                    continue;
                }
                search_pos = after_tool;
                continue;
            }
        }

        // Self-closing `<tool …/>` form first — DSV4 emits this routinely
        // and the open/close scan below won't find a `</tool*>` close, so
        // without this branch the call gets dropped silently.
        const tag_origin = after_tool - "<tool".len;
        if (parseSelfClosingToolTag(effective_text[tag_origin..])) |sc| {
            const name_owned = try allocator.dupe(u8, sc.name);
            errdefer allocator.free(name_owned);
            const args_owned = try allocator.dupe(u8, sc.arguments);
            try calls.append(allocator, .{ .name = name_owned, .arguments = args_owned });
            search_pos = tag_origin + sc.consumed;
            continue;
        }

        // Scan the opening tag to its `>`, capturing optional name attr.
        var attr_name: ?[]const u8 = null;
        var content_start: usize = 0;
        {
            var i: usize = after_tool;
            // Bound the scan so a malformed input can't run wild.
            const limit = @min(effective_text.len, after_tool + 256);
            while (i < limit and effective_text[i] != '>') : (i += 1) {
                if (effective_text[i] != 'n') continue;
                if (i + 5 > effective_text.len) continue;
                if (!std.mem.eql(u8, effective_text[i .. i + 5], "name=")) continue;
                const q_pos = i + 5;
                if (q_pos >= effective_text.len) break;
                const quote = effective_text[q_pos];
                if (quote != '"' and quote != '\'') continue;
                const val_start = q_pos + 1;
                const val_end_rel = std.mem.indexOfScalar(u8, effective_text[val_start..], quote) orelse break;
                attr_name = effective_text[val_start .. val_start + val_end_rel];
                i = val_start + val_end_rel;
            }
            if (i >= limit or effective_text[i] != '>') {
                // Unclosed opening tag — skip past `<tool` and keep going.
                search_pos = after_tool;
                continue;
            }
            content_start = i + 1;
        }
        // Find the close marker. Prefer the close matching the OPENING tag's
        // name (`<tool_calls>` closes at `</tool_calls>`, never at a
        // `</tool_name>` child element inside the body — the XML-element
        // form puts `</tool…>`-shaped children first). When no exact match
        // exists, fall back to the earliest `</tool…>` with ANY suffix of
        // word characters: DSV4 hallucinates closes freely (`</tool_action>`
        // was captured live closing a `<tool_call>` open), and pinning an
        // exact-name list drops the whole call and leaks it as visible text.
        var close_rel: ?usize = null;
        var close_len: usize = 0;
        {
            const hay = effective_text[content_start..];
            // Opening tag name: "tool" + suffix up to the attr/`>` delimiter.
            var name_end = after_tool;
            while (name_end < effective_text.len and
                (std.ascii.isAlphanumeric(effective_text[name_end]) or effective_text[name_end] == '_')) : (name_end += 1)
            {}
            const open_name = effective_text[tag_origin + 1 .. name_end];
            var exact_buf: [40]u8 = undefined;
            if (open_name.len + 3 <= exact_buf.len) {
                const exact = std.fmt.bufPrint(&exact_buf, "</{s}>", .{open_name}) catch unreachable;
                var from: usize = 0;
                while (std.mem.indexOfPos(u8, hay, from, exact)) |found| {
                    // A `<parameter=…>` value or a JSON string may spell the wrapper's own close.
                    if (hermesParamSpanEnclosing(hay, found)) |past| {
                        from = past;
                        continue;
                    }
                    if (jsonBodyStringEnd(hay, found)) |past| {
                        from = @min(past, hay.len);
                        continue;
                    }
                    close_rel = found;
                    close_len = exact.len;
                    break;
                }
            }
            if (close_rel == null) {
                var cpos: usize = 0;
                while (std.mem.indexOf(u8, hay[cpos..], "</tool")) |found| {
                    const open_at = cpos + found;
                    var j = open_at + "</tool".len;
                    const jlimit = @min(hay.len, j + 24);
                    var word_only = true;
                    while (j < jlimit and hay[j] != '>') : (j += 1) {
                        const c = hay[j];
                        if (!std.ascii.isAlphanumeric(c) and c != '_') {
                            word_only = false;
                            break;
                        }
                    }
                    if (word_only and j < jlimit and hay[j] == '>') {
                        if (hermesParamSpanEnclosing(hay, open_at)) |past| {
                            cpos = past;
                            continue;
                        }
                        if (jsonBodyStringEnd(hay, open_at)) |past| {
                            cpos = @min(past, hay.len);
                            continue;
                        }
                        close_rel = open_at;
                        close_len = j + 1 - open_at;
                        break;
                    }
                    cpos = open_at + "</tool".len;
                }
            }
        }
        if (close_rel == null) {
            // No `</tool…>` close in sight. Two ways this happens in the
            // wild: (1) the model emitted EOS mid-tool-call (`<tool_call>\n{
            // …well-formed args…}` then nothing); (2) max_tokens truncated.
            // The args object itself is usually intact — snap a balanced
            // JSON object from right after the open tag and try to parse it.
            // Function-tag form first: a parameter VALUE is arbitrary bytes and never names the tool.
            const truncated_fn_tag = std.mem.indexOf(u8, effective_text[content_start..], "<function=") != null;
            const truncated_json: ?[]const u8 = if (truncated_fn_tag) null else balancedJsonObject(effective_text[content_start..]);
            if (truncated_json) |json_body| {
                const json_off = @intFromPtr(json_body.ptr) - @intFromPtr(effective_text[content_start..].ptr);
                const advance_to = content_start + json_off + json_body.len;
                // Hermes shape (top-level "name" + "arguments"): use as-is.
                if (tryParseJsonToolCall(allocator, json_body)) |tc| {
                    try calls.append(allocator, tc);
                    search_pos = advance_to;
                    continue;
                }
                // Attribute shape — body is JUST the args, take name from attr.
                if (attr_name) |an| {
                    const name_owned = try allocator.dupe(u8, an);
                    errdefer allocator.free(name_owned);
                    const args_owned = try allocator.dupe(u8, json_body);
                    try calls.append(allocator, .{ .name = name_owned, .arguments = args_owned });
                    search_pos = advance_to;
                    continue;
                }
            }
            // Truncated Hermes/XML tool call: the model emitted
            // `<tool_call><function=NAME><parameter=KEY>…` (Hermes function-tag)
            // or the XML-element `<tool_name>NAME</tool_name>…` shape and ran
            // out of tokens before ANY closing tag — so there's no balanced
            // JSON to snap. The OPENING tags still carry the tool NAME; recover
            // that (parseHermesToolCall breaks out of its parameter loop on a
            // missing `</parameter>`, yielding name + `{}` args) so the call is
            // recognized as a truncated writeFile instead of being DROPPED and
            // leaked into visible content (live JFK-novel capture, 2026-06-20:
            // a 19k-char writeFile cut off mid-content was silently lost and
            // the app fired the wrong "malformed tag" ghost nudge). Recovering
            // the name is enough for the client to fire the right chunk/append
            // nudge; we do NOT salvage the partial content (a half-written file
            // is worse than a re-issued chunked write). The text is truncated
            // to its end here, so advance past it to terminate the scan.
            if (parseHermesToolCall(allocator, effective_text[content_start..])) |tc| {
                try calls.append(allocator, tc);
                search_pos = effective_text.len;
                continue;
            }
            if (parseXmlElementToolCall(allocator, effective_text[content_start..])) |tc| {
                try calls.append(allocator, tc);
                search_pos = effective_text.len;
                continue;
            }
            // JSON dialect cut off INSIDE the object (EOS mid-string on a
            // large edit): nothing balances, but a top-level `"name"` key is
            // still the tool. NAME + `{}`, never a fragment.
            if (truncatedJsonCallName(effective_text[content_start..])) |name| {
                const name_owned = try allocator.dupe(u8, name);
                errdefer allocator.free(name_owned);
                const args_owned = try allocator.dupe(u8, "{}");
                try calls.append(allocator, .{ .name = name_owned, .arguments = args_owned });
                search_pos = effective_text.len;
                continue;
            }
            break;
        }
        const content = std.mem.trim(u8, effective_text[content_start .. content_start + close_rel.?], " \t\n\r");

        // Pre-clean the body before the parse attempts. Two DSV4 quirks:
        //   • The args object may be wrapped in `<parameters>…</parameters>`.
        //   • The model sometimes emits an extra trailing `}` after the
        //     proper JSON close. Find the first balanced JSON object via
        //     depth tracking and use just that.
        const unwrapped = stripParametersWrapper(content);
        // Some models (often when echoing a Jinja `{{ }}` example) wrap the args
        // object in an extra brace layer: `<tool_call>{{"name":…}}</tool_call>`.
        // Strip one layer so the body parses as JSON. Only fires on the `{{…}}`
        // shape (which otherwise fails to parse), so valid single-brace bodies are
        // untouched. Mirrors the unwrap in `parseGemma4ToolCall`.
        const balanced: []const u8 = unwrapDoubleBraces(balancedJsonObject(unwrapped) orelse unwrapped);

        // Try to extract a tool call from the body. Three shapes, tried in
        // priority order:
        //   1. Attribute form (`name="X"` captured, body is JUST args).
        //   2. Canonical Hermes JSON ({"name":"X","arguments":{...}}).
        //   3. Hermes function-tag format (parseHermesToolCall).
        var parsed_ok = false;
        // 0. Function-tag form FIRST when the body actually carries a
        // `<function=` opener. The dialect qwen 3.5/3.6's own template
        // mandates rides inside the SAME `<tool_call>` wrapper the JSON form
        // uses, and a `<parameter=…>` VALUE is arbitrary bytes — a written
        // package.json made `balancedJsonObject` snap the FILE CONTENT, whose
        // "name" key then became the tool name (live 2026-08-12: pi answered
        // "Tool voxel-pagoda-garden not found" and the model looped on it).
        // The JSON shapes below can never contain that opener, so this only
        // reorders the case that was being read wrong.
        if (std.mem.indexOf(u8, content, "<function=") != null) {
            if (parseHermesToolCall(allocator, content)) |tc| {
                try calls.append(allocator, tc);
                parsed_ok = true;
            }
        }
        if (!parsed_ok) {
            if (attr_name) |an| {
                if (std.json.parseFromSlice(std.json.Value, allocator, balanced, .{})) |parsed| {
                    defer parsed.deinit();
                    if (parsed.value == .object) {
                        const name_owned = try allocator.dupe(u8, an);
                        errdefer allocator.free(name_owned);
                        const args_owned = try allocator.dupe(u8, balanced);
                        try calls.append(allocator, .{ .name = name_owned, .arguments = args_owned });
                        parsed_ok = true;
                    }
                } else |_| {}
            }
        }
        if (!parsed_ok) {
            if (tryParseJsonToolCall(allocator, balanced)) |tc| {
                try calls.append(allocator, tc);
                parsed_ok = true;
            }
        }
        if (!parsed_ok) {
            if (parseHermesToolCall(allocator, content)) |tc| {
                try calls.append(allocator, tc);
                parsed_ok = true;
            }
        }
        if (!parsed_ok) {
            if (parseXmlElementToolCall(allocator, content)) |tc| {
                try calls.append(allocator, tc);
                parsed_ok = true;
            }
        }

        if (parsed_ok) {
            // Body consumed cleanly — advance past the close marker.
            search_pos = content_start + close_rel.? + close_len;
        } else {
            // Body wasn't a tool call. Advance only past the opening `>`
            // so inner `<tool…>` blocks (if any) still get parsed. This is
            // what makes the outer-wrapper case work: the outer
            // `<tool_calls>` has no JSON body, but its content contains
            // real `<tool name="X">` inner calls.
            search_pos = content_start;
        }
    }
    if (dialect != null and dialect != .function_tag) {
        for (calls.items[generic_start..]) |*tc| tc.inferred = true;
    }

    if (dialect == .function_tag and calls.items.len == 0) try parseTaggedFamilies(reading, allocator, effective_text, &calls, dialect);

    // Bare Hermes function tag with NO <tool_call> wrapper. The outer scan
    // triggers on the substring `<tool`, which a lone `<function=…></function>`
    // (even with a trailing `</tool_call>`, since that is `</too…`, not `<tool`)
    // never provides — so a model that drops the OPENING <tool_call> would leak
    // the whole call as visible text. Only fire when a `<function=` opener AND a
    // `<parameter=` are both present, so prose that merely mentions the tag can't
    // false-fire (parseHermesToolCall needs a real parameter to recover args).
    if (calls.items.len == 0) {
        if (std.mem.indexOf(u8, effective_text, "<function=") != null and
            std.mem.indexOf(u8, effective_text, "<parameter=") != null)
        {
            if (parseHermesToolCall(allocator, effective_text)) |tc| {
                var call = tc;
                if (dialect != null and dialect != .function_tag) call.inferred = true;
                try calls.append(allocator, call);
            }
        }
    }

    // Inferred `<invoke>` runs last among the tag families: a native call can carry
    // invoke-shaped text inside a value.
    if (calls.items.len == 0) try parseInvokeToolCalls(allocator, effective_text, &calls, BARE_INVOKE);

    // If no <tool_call> tags, try to find raw JSON tool call(s).
    if (calls.items.len == 0) {
        const open = try appendBareJsonCalls(allocator, effective_text, &calls);
        if (open) |tail| open_bare.* = if (truncatedJsonCallName(tail)) |name| try allocator.dupe(u8, name) else null;
        // Everything appended in this block was inferred from BARE JSON — no
        // tag syntax anywhere. Mark provenance so the request chokepoint
        // (server.parseToolCallsForRequest → filterInferredBySchema) can
        // validate the name against the declared tools: the first balanced
        // {"name": …} object in truncated prose/code is routinely a DATA
        // record, not a call (the George Washington class).
        for (calls.items) |*tc| tc.inferred = true;
    }

    dropUnnamedCalls(allocator, &calls);
    if (calls.items.len == 0) {
        calls.deinit(allocator);
        return null;
    }

    // Final safety net: EVERY emitted call carries valid-JSON arguments, whatever
    // converter built them. The direct-construction converters (Gemma custom
    // format, Hermes) can still emit invalid JSON on a pathological value — e.g. a
    // JSON-style string with a bad escape (`\q`) copied verbatim. std.json is the
    // arbiter: if the args don't parse, try the tolerant re-serialize (which
    // re-escapes lone backslashes / control bytes / inner quotes), and if THAT
    // still fails, fall back to `{}` — a client can retry a named call with empty
    // args, but invalid JSON it cannot parse at all. This makes the "args are
    // always valid JSON" invariant structural, not per-converter.
    for (calls.items) |*tc| {
        if (jsonIsValidObject(allocator, tc.arguments)) continue;
        if (looseRepairToolCallJson(allocator, tc.arguments)) |repaired| {
            if (jsonIsValidObject(allocator, repaired)) {
                allocator.free(tc.arguments);
                tc.arguments = repaired;
                continue;
            }
            allocator.free(repaired);
        }
        note(.info, "  [tool-parse] unrepairable args for '{s}' → empty object (never ship invalid JSON)\n", .{tc.name});
        const empty = try allocator.dupe(u8, "{}");
        allocator.free(tc.arguments);
        tc.arguments = empty;
    }

    return try calls.toOwnedSlice(allocator);
}

/// A tool name is one identifier: a client cannot execute or repair a nameless placeholder, and a name that spans a
/// line or holds a tag is another family's markup read as a name.
fn isToolName(name: []const u8) bool {
    return std.mem.trim(u8, name, " \t\r\n").len > 0 and std.mem.indexOfAny(u8, name, "\r\n<>") == null;
}

/// Drops the calls whose name is not `isToolName`, in place.
fn dropUnnamedCalls(allocator: std.mem.Allocator, calls: *std.ArrayList(ParsedToolCall)) void {
    var named: usize = 0;
    for (calls.items) |tc| {
        if (!isToolName(tc.name)) {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
            continue;
        }
        calls.items[named] = tc;
        named += 1;
    }
    calls.items.len = named;
}

/// DeepSeek's DSML and GLM's arg_key calls, each family's calls kept only under a valid name. A served dialect's family
/// is read first and the other only when it found no call (marked `inferred` so schema name filtering protects prose);
/// with no dialect both are read, DSML first.
fn parseTaggedFamilies(reading: reply_tags.Reading, allocator: std.mem.Allocator, text: []const u8, calls: *std.ArrayList(ParsedToolCall), dialect: ?Dialect) !void {
    const dsml_first = dialect != .arg_key;
    for ([_]bool{ dsml_first, !dsml_first }) |dsml| {
        if (dialect != null and calls.items.len > 0) return;
        const start = calls.items.len;
        // A family reads only its own calls: another family's markup in a value is payload.
        const own = try tool_reading.maskedExcept(reading, allocator, text, if (dsml) tool_reading.isDsmlCall else tool_reading.isArgKeyCall);
        defer if (own) |o| allocator.free(o);
        if (dsml) try parseDsmlToolCalls(allocator, own orelse text, calls) else try parseArgKeyToolCalls(allocator, own orelse text, calls);
        if (dialect) |d| {
            const is_served = if (dsml) d == .dsml else d == .arg_key;
            if (!is_served) for (calls.items[start..]) |*tc| {
                tc.inferred = true;
            };
        }
        dropUnnamedCalls(allocator, calls);
    }
}

/// Strip a leading `<parameters>` / trailing `</parameters>` pair if both
/// are present. DSV4 occasionally wraps the args object in this XML
/// container — leaving it in place would defeat the JSON parser. Trims
/// surrounding whitespace.
fn stripParametersWrapper(content: []const u8) []const u8 {
    const trimmed = std.mem.trim(u8, content, " \t\n\r");
    const open = "<parameters>";
    const close = "</parameters>";
    if (trimmed.len < open.len + close.len) return trimmed;
    if (!std.mem.startsWith(u8, trimmed, open)) return trimmed;
    if (!std.mem.endsWith(u8, trimmed, close)) return trimmed;
    const inner = trimmed[open.len .. trimmed.len - close.len];
    return std.mem.trim(u8, inner, " \t\n\r");
}

/// Return the substring of `content` covering the first brace-balanced JSON
/// object, or null if no balanced object is present. Handles quoted strings
/// (so `}` inside a string doesn't close the object) and escape sequences.
/// Used to tolerate the DSV4 `{"…"}}` extra-trailing-`}` artifact.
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
fn parseSelfClosingToolTag(slice: []const u8) ?struct { name: []const u8, arguments: []const u8, consumed: usize } {
    if (slice.len < "<tool".len) return null;
    if (!std.mem.startsWith(u8, slice, "<tool")) return null;
    // Bound the scan window so a runaway tag can't pin us forever.
    const limit = @min(slice.len, 8192);

    // 1. Locate `name="X"` (or `'X'`) attribute. We don't enforce ordering
    //    against `arguments=` — DSV4 sometimes interleaves them.
    var name: ?[]const u8 = null;
    var name_end: usize = "<tool".len;
    {
        var i: usize = "<tool".len;
        while (i + "name=".len < limit) : (i += 1) {
            if (slice[i] != 'n') continue;
            if (!std.mem.eql(u8, slice[i .. i + "name=".len], "name=")) continue;
            const q_pos = i + "name=".len;
            if (q_pos >= limit) break;
            const quote = slice[q_pos];
            if (quote != '"' and quote != '\'') continue;
            const val_start = q_pos + 1;
            const val_end_rel = std.mem.indexOfScalar(u8, slice[val_start..limit], quote) orelse break;
            name = slice[val_start .. val_start + val_end_rel];
            name_end = val_start + val_end_rel + 1;
            break;
        }
    }

    // 2. Locate `arguments=` and snap the next balanced JSON object as
    //    the value. We deliberately don't parse the XML quote — see
    //    function docs.
    var args: ?[]const u8 = null;
    var args_end: usize = 0;
    {
        var i: usize = "<tool".len;
        while (i + "arguments=".len < limit) : (i += 1) {
            if (slice[i] != 'a') continue;
            if (!std.mem.eql(u8, slice[i .. i + "arguments=".len], "arguments=")) continue;
            var j: usize = i + "arguments=".len;
            // Skip an opening quote if present.
            if (j < limit and (slice[j] == '"' or slice[j] == '\'')) j += 1;
            // Skip whitespace between the quote and the JSON object.
            while (j < limit and (slice[j] == ' ' or slice[j] == '\t')) j += 1;
            if (j >= limit or slice[j] != '{') break;
            const sub = slice[j..limit];
            const json = balancedJsonObject(sub) orelse break;
            args = json;
            const json_off = @intFromPtr(json.ptr) - @intFromPtr(sub.ptr);
            args_end = j + json_off + json.len;
            break;
        }
    }

    if (name == null or args == null) return null;

    // 3. Scan forward from the end of whichever attribute landed last to
    //    the terminator. Tolerate a stray closing quote (model often closes
    //    args with `'` even though the opener was `"`) and any intervening
    //    whitespace. We accept either:
    //      a) `/>` — self-closing.
    //      b) `>` followed (possibly across whitespace) by `</tool*>` —
    //         empty body, explicit close marker.
    var k: usize = @max(name_end, args_end);
    while (k < limit and (slice[k] == ' ' or slice[k] == '\t' or slice[k] == '\n' or slice[k] == '\r' or slice[k] == '"' or slice[k] == '\'')) k += 1;
    if (k >= limit) return null;

    if (slice[k] == '/') {
        k += 1;
        if (k >= limit or slice[k] != '>') return null;
        return .{ .name = name.?, .arguments = args.?, .consumed = k + 1 };
    }
    if (slice[k] == '>') {
        var w: usize = k + 1;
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

/// The value of a depth-1 `"name"` key in an UNBALANCED JSON object (a tool
/// call truncated mid-body). String-aware, so a `"name"` inside a nested
/// value or a string never counts. Null when the text is not an object or
/// carries no complete top-level name.
fn truncatedJsonCallName(content: []const u8) ?[]const u8 {
    const t = std.mem.trimStart(u8, content, " \t\n\r");
    if (!std.mem.startsWith(u8, t, "{")) return null;
    var depth: usize = 0;
    var i: usize = 0;
    var last_str: ?[]const u8 = null; // most recent complete string at depth 1
    var after_name_colon = false;
    while (i < t.len) : (i += 1) {
        const c = t[i];
        if (c == '"') {
            const start = i + 1;
            var j = start;
            while (j < t.len and t[j] != '"') : (j += 1) {
                if (t[j] == '\\') j += 1;
            }
            if (j >= t.len) return null; // unterminated string = the cut
            const str = t[start..j];
            if (depth == 1) {
                if (after_name_colon) return if (str.len > 0) str else null;
                last_str = str;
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
                if (last_str) |k| after_name_colon = std.mem.eql(u8, k, "name");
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

pub fn balancedJsonObject(content: []const u8) ?[]const u8 {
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
            if (depth < 0) return null; // mismatched — give up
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
fn parseXmlElementTagToolCall(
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
        const parsed = std.json.parseFromSlice(std.json.Value, allocator, json_body, .{}) catch return null;
        defer parsed.deinit();
        if (parsed.value != .object) return null;
        break :blk allocator.dupe(u8, json_body) catch return null;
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
    var best: ?usize = null;
    for (needles) |n| {
        if (std.mem.indexOfPos(u8, text, from, n)) |q| {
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
fn parseDsmlToolCalls(allocator: std.mem.Allocator, text: []const u8, calls: *std.ArrayList(ParsedToolCall)) !void {
    const Param = struct { key: []const u8, value: []const u8, is_string: bool };
    var pos: usize = 0;
    while (dsmlFind(text, pos, DSML_INVOKE_TAG)) |inv| {
        var p = inv.end;
        const tag_end = std.mem.indexOfScalarPos(u8, text, p, '>') orelse break;
        const name = dsmlAttr(text[p..tag_end], "name") orelse {
            pos = tag_end + 1;
            continue;
        };
        p = tag_end + 1;

        var params = std.ArrayList(Param).empty;
        defer params.deinit(allocator);
        while (true) {
            const next_param = dsmlFind(text, p, DSML_PARAM_TAG);
            const next_close = dsmlFind(text, p, DSML_INVOKE_CLOSE);
            const next_invoke = dsmlFind(text, p, DSML_INVOKE_TAG);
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
                // dedup: last wins
                var replaced = false;
                for (params.items) |*prm| {
                    if (std.mem.eql(u8, prm.key, k)) {
                        prm.value = value;
                        prm.is_string = is_string;
                        replaced = true;
                        break;
                    }
                }
                if (!replaced) try params.append(allocator, .{ .key = k, .value = value, .is_string = is_string });
            }
            p = q;
        }

        // Build the arguments object: escaped keys, escaped string values,
        // raw (validated) JSON values.
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);
        try out.append(allocator, '{');
        for (params.items, 0..) |prm, i| {
            if (i > 0) try out.append(allocator, ',');
            try appendJsonString(allocator, &out, prm.key);
            try out.append(allocator, ':');
            if (!prm.is_string and dsmlValueIsJson(allocator, prm.value)) {
                try out.appendSlice(allocator, std.mem.trim(u8, prm.value, " \t\n\r"));
            } else {
                try appendJsonString(allocator, &out, prm.value);
            }
        }
        try out.append(allocator, '}');
        const name_owned = try allocator.dupe(u8, name);
        errdefer allocator.free(name_owned);
        try calls.append(allocator, .{ .name = name_owned, .arguments = try out.toOwnedSlice(allocator) });
        pos = p;
    }
}

fn dsmlValueIsJson(allocator: std.mem.Allocator, value: []const u8) bool {
    const trimmed = std.mem.trim(u8, value, " \t\n\r");
    if (trimmed.len == 0) return false;
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{}) catch return false;
    parsed.deinit();
    return true;
}

// ── Claude-style `<invoke>` tool calls ──
//
// Every parameter is a RAW string (the reference explicitly does not strip
// spaces — the Hermes trim gap stays Hermes'); the schema coercion chokepoint
// types it, never its spelling. The parser keys on the
// INVOKE tag so a dropped wrapper still parses (delimiter-drop class), and
// truncation salvages NAME + completed parameters — never fragment values.
fn parseInvokeToolCalls(allocator: std.mem.Allocator, text: []const u8, calls: *std.ArrayList(ParsedToolCall), comptime d: InvokeDialect) !void {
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
        const arguments = args_json orelse try allocator.dupe(u8, "{}");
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
fn parseArgKeyToolCalls(allocator: std.mem.Allocator, text: []const u8, calls: *std.ArrayList(ParsedToolCall)) !void {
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
        const ak_probe = std.mem.indexOfPos(u8, text, body, "<arg_key") orelse text.len;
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
        const name_end = earliestIndexOfAny(text, name_start, &.{
            "<arg_key", "<arg_value", "</tool_call", "</arg_key", "</arg_value",
        }) orelse {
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
        var i: usize = name_end;
        while (true) {
            // Past the previous value, so a close a value spelled is not this call's.
            const call_end = std.mem.indexOfPos(u8, text, i, "</tool_call") orelse text.len;
            const ak_at = std.mem.indexOfPos(u8, text, i, "<arg_key") orelse break;
            if (ak_at >= call_end) break;
            const ak_len = tagLenAt(text[ak_at..], "<arg_key") orelse {
                i = ak_at + "<arg_key".len;
                continue;
            };
            const key_start = ak_at + ak_len;
            const ak_close = earliestIndexOfAny(text, key_start, &.{ "</arg_key", "</arg_value" }) orelse break;
            const ak_close_len = tagLenAt(text[ak_close..], "</arg_key") orelse
                tagLenAt(text[ak_close..], "</arg_value") orelse break;
            // A doubled opener (`<arg_key><arg_key>K`) keys on the last one.
            var real_start = key_start;
            while (std.mem.indexOfPos(u8, text, real_start, "<arg_key")) |n| {
                if (n >= ak_close) break;
                real_start = n + (tagLenAt(text[n..], "<arg_key") orelse break);
            }
            const key = std.mem.trim(u8, text[real_start..ak_close], " \t\n\r");
            i = ak_close + ak_close_len;
            while (i < text.len and std.ascii.isWhitespace(text[i])) i += 1;
            const av_len = tagLenAt(text[i..], "<arg_value") orelse break;
            const val_start = i + av_len;
            const av_close = argValueClose(.text, text, val_start) orelse break;
            const av_close_len = tagLenAt(text[av_close..], "</arg_value") orelse break;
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

        if (std.mem.indexOfPos(u8, text, i, "</tool_call")) |cl| {
            const cl_len = tagLenAt(text[cl..], "</tool_call") orelse 0;
            pos = if (cl_len > 0) cl + cl_len else cl + "</tool_call".len;
        } else {
            pos = i;
        }
    }
}

fn parseXmlElementToolCall(allocator: std.mem.Allocator, body: []const u8) ?ParsedToolCall {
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

/// Whether the JSON value `text` starts (`{` or `[`) is still open where the text ends: no bracket of it is left
/// unclosed by a mismatch, and no closer of a call's own markup stands outside a string. A value the model ended with
/// a closer after it is finished, however malformed; only one that runs to the end of the generation is cut.
fn jsonValueOpenAtEnd(text: []const u8) bool {
    var stack: [64]u8 = undefined;
    var depth: usize = 0;
    var in_string = false;
    var escape = false;
    for (text, 0..) |c, i| {
        if (escape) {
            escape = false;
            continue;
        }
        if (in_string) {
            if (c == '\\') escape = true else if (c == '"') in_string = false;
            continue;
        }
        switch (c) {
            '"' => in_string = true,
            '{', '[' => {
                if (depth == stack.len) return false;
                stack[depth] = if (c == '{') '}' else ']';
                depth += 1;
            },
            '}', ']' => {
                if (depth == 0 or stack[depth - 1] != c) return false;
                depth -= 1;
                if (depth == 0) return false;
            },
            '<' => if (std.mem.startsWith(u8, text[i..], "</tool")) return false,
            else => {},
        }
    }
    return depth > 0;
}

/// The calls bare JSON holds: an array of `{name, arguments}` objects, or the first object. A value the model
/// finished ships (or not) as it reads; one cut at the end of the text never does, its complete array elements aside,
/// and its text from its first byte on is returned.
fn appendBareJsonCalls(allocator: std.mem.Allocator, effective_text: []const u8, calls: *std.ArrayList(ParsedToolCall)) !?[]const u8 {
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
    // Prose before the array: an array of objects starts at the `[` that leads the first `{`.
    if (array_probe.len == 0 or array_probe[0] != '[') {
        if (std.mem.indexOfScalar(u8, trimmed, '{')) |brace| {
            var lead = brace;
            while (lead > 0 and std.ascii.isWhitespace(trimmed[lead - 1])) lead -= 1;
            if (lead > 0 and trimmed[lead - 1] == '[') array_probe = trimmed[lead - 1 ..];
        }
    }
    var array_cut: ?[]const u8 = null;
    if (array_probe.len > 0 and array_probe[0] == '[') {
        if (balancedJsonArray(array_probe)) |arr_body| {
            try appendJsonToolCallArray(allocator, arr_body, calls);
        } else if (jsonValueOpenAtEnd(array_probe)) {
            array_cut = try appendCompleteArrayElements(allocator, array_probe, calls);
        }
    }
    if (calls.items.len > 0) return array_cut;
    const brace_pos = std.mem.indexOf(u8, trimmed, "{") orelse return null;
    const json_start = trimmed[brace_pos..];
    // Snap the first balanced object so trailing garbage can't poison
    // the parse — models without a trained tool format (Gemma 3) emit
    // the call inside a ```json fence, leaving "\n```" after the `}`.
    if (balancedJsonObject(json_start)) |json_body| {
        if (tryParseJsonToolCall(allocator, json_body)) |tc| try calls.append(allocator, tc);
        return null;
    }
    if (jsonValueOpenAtEnd(json_start)) return json_start;
    if (tryParseJsonToolCall(allocator, json_start)) |tc| try calls.append(allocator, tc);
    return null;
}

/// Where the bare JSON the text holds as a call starts (a fence line opening it included), read as `appendBareJsonCalls`
/// reads it: the `[` that leads the first `{`, else that `{`. The text before it is what the model said; the JSON is
/// the call, not content. Null when the text holds no `{`.
pub fn bareJsonCallStart(text: []const u8) ?usize {
    const brace = std.mem.indexOfScalar(u8, text, '{') orelse return null;
    var start = brace;
    var lead = brace;
    while (lead > 0 and std.ascii.isWhitespace(text[lead - 1])) lead -= 1;
    if (lead > 0 and text[lead - 1] == '[') start = lead - 1;
    const before = std.mem.trimEnd(u8, text[0..start], " \t\r\n");
    const line_at = if (std.mem.lastIndexOfScalar(u8, before, '\n')) |nl| nl + 1 else 0;
    const line = std.mem.trimStart(u8, before[line_at..], " \t");
    if (std.mem.startsWith(u8, line, "```") and std.mem.indexOfAny(u8, line[3..], " \t`{[") == null) return line_at;
    return start;
}

/// The elements of an array that never closed, up to the one the text cut: the complete ones are appended (as
/// `appendJsonToolCallArray` does, all or none), and the cut one's text from its `{` on is returned.
fn appendCompleteArrayElements(allocator: std.mem.Allocator, array: []const u8, calls: *std.ArrayList(ParsedToolCall)) !?[]const u8 {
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
        const before = calls.items.len;
        try appendJsonToolCallArray(allocator, closed, calls);
        if (calls.items.len == before) return null;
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
    var stack: [16]u8 = undefined;
    var depth: usize = 0;
    var in_string = false;
    var escape = false;
    for (trimmed) |c| {
        if (escape) {
            escape = false;
            continue;
        }
        if (in_string) {
            if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        switch (c) {
            '"' => in_string = true,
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
            '}', ']' => {
                if (depth == 0 or stack[depth - 1] != c) return null;
                depth -= 1;
                // Balanced before the end → trailing garbage, not a
                // truncated tail. balancedJsonObject owns that case.
                if (depth == 0) return null;
            },
            else => {},
        }
    }
    if (in_string or depth == 0) return null;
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
fn balancedJsonArray(content: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, content, " \t\n\r");
    const start = std.mem.indexOfScalar(u8, trimmed, '[') orelse return null;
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
        switch (c) {
            '"' => in_string = true,
            '[', '{' => depth += 1,
            ']', '}' => {
                depth -= 1;
                if (depth == 0) return trimmed[start .. i + 1];
                if (depth < 0) return null; // mismatched — give up
            },
            else => {},
        }
    }
    return null;
}

/// Parse a JSON array of tool-call objects (`[{"name":…,"arguments":…}, …]`)
/// and append EVERY call. All-or-nothing: if any element fails to parse as a
/// tool call, nothing is appended — a prose-ish array must pass through as
/// text rather than half-execute.
fn appendJsonToolCallArray(
    allocator: std.mem.Allocator,
    arr_text: []const u8,
    calls: *std.ArrayList(ParsedToolCall),
) !void {
    const parsed = tool_syntax.parseArgs(allocator, arr_text) catch return;
    defer parsed.deinit();
    if (parsed.value != .array) return;
    const items = parsed.value.array.items;
    if (items.len == 0) return;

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
        const tc = tryParseJsonToolCall(allocator, item_text) orelse {
            ok = false;
            break;
        };
        try pending.append(allocator, tc);
    }
    if (!ok) return;
    try calls.appendSlice(allocator, pending.items);
    pending.clearRetainingCapacity();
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
fn looseRepairToolCallJson(allocator: std.mem.Allocator, text: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    const obj_start = std.mem.indexOfScalar(u8, trimmed, '{') orelse return null;
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    _ = looseEmitObject(allocator, &out, trimmed, obj_start, 0) catch {
        out.deinit(allocator);
        return null;
    };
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
    errdefer out.deinit(allocator);
    _ = looseEmitValue(allocator, &out, trimmed, 0, 0, .object_value) catch {
        out.deinit(allocator);
        return null;
    };
    return out.toOwnedSlice(allocator) catch null;
}

const LooseStringCtx = enum { key, object_value, array_value };
const LooseError = error{ Malformed, OutOfMemory };
const loose_max_depth = 32;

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

fn tryParseJsonToolCall(allocator: std.mem.Allocator, text: []const u8) ?ParsedToolCall {
    var parsed = tool_syntax.parseArgs(allocator, text) catch blk: {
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
                note(.info, "  [tool-parse] loose-repair recovered mangled tool-call JSON (raw control bytes / unescaped quotes)\n", .{});
                break :blk reparsed;
            } else |_| {}
        }
        const completed = completeUnbalancedJsonObject(allocator, text) orelse return null;
        defer allocator.free(completed);
        const reparsed = tool_syntax.parseArgs(allocator, completed) catch return null;
        break :blk reparsed;
    };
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
fn repairUnquotedArgsKey(allocator: std.mem.Allocator, text: []const u8) ?[]const u8 {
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
fn unwrapDoubleBraces(s: []const u8) []const u8 {
    if (s.len >= 4 and std.mem.startsWith(u8, s, "{{") and std.mem.endsWith(u8, s, "}}")) {
        return s[1 .. s.len - 1];
    }
    return s;
}

fn parseHermesToolCall(allocator: std.mem.Allocator, block: []const u8) ?ParsedToolCall {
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
    const fn_end = blk: {
        var from = fn_body_start;
        while (std.mem.indexOfPos(u8, block, from, "</function>")) |found| {
            if (hermesParamSpanEnclosing(block, found)) |past| {
                from = past;
                continue;
            }
            break :blk found - fn_body_start;
        }
        break :blk block.len - fn_body_start;
    };
    const fn_body = block[fn_body_start .. fn_body_start + fn_end];
    // Qwen3.8 frames the body and every value with newlines; MiMo writes both bare,
    // so there a value's edge newlines are its own bytes.
    const framed = std.mem.startsWith(u8, fn_body, "\n") or std.mem.startsWith(u8, fn_body, "\r\n");

    // Track emitted parameter names so a repeated `<parameter=NAME>` can't
    // produce a duplicate JSON key (std.json rejects those with DuplicateField —
    // invalid JSON to the client; live soak record 443, a 0.8B model emitting two
    // `<parameter=edits>` blocks). First occurrence wins.
    var seen_names = std.ArrayList([]const u8).empty;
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
        var dup = false;
        for (seen_names.items) |seen| {
            if (std.mem.eql(u8, seen, p_name)) {
                dup = true;
                break;
            }
        }
        if (dup) {
            param_search = p_val_start + p_val_end + "</parameter>".len;
            continue;
        }
        seen_names.append(allocator, p_name) catch return null;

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

    return .{
        .name = allocator.dupe(u8, fn_name) catch return null,
        .arguments = allocator.dupe(u8, args_map.items) catch return null,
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

/// A request's `tool_choice`, read from any surface's wire shape: chat nests the
/// name under `function`, Responses and Anthropic carry it flat, Anthropic
/// spells required `any`. Anything unrecognised is `auto`.
pub const ToolChoice = union(enum) {
    auto,
    none,
    required,
    named: []const u8,

    /// The prompt-side instruction of a forced choice; null for auto and none.
    pub fn instruction(self: ToolChoice, allocator: std.mem.Allocator) !?[]u8 {
        return switch (self) {
            .auto, .none => null,
            .required => try allocator.dupe(u8, "\nYou MUST call one of the available functions. Do not respond with text."),
            .named => |name| try std.fmt.allocPrint(allocator, "\nYou MUST call the function \"{s}\". Do not respond with text.", .{name}),
        };
    }
};

pub fn parseToolChoice(value: ?std.json.Value) ToolChoice {
    const v = value orelse return .auto;
    switch (v) {
        .string => |s| {
            if (std.mem.eql(u8, s, "none")) return .none;
            if (std.mem.eql(u8, s, "required") or std.mem.eql(u8, s, "any")) return .required;
            return .auto;
        },
        .object => |obj| {
            const kind = if (obj.get("type")) |t| (if (t == .string) t.string else "") else "";
            if (std.mem.eql(u8, kind, "none")) return .none;
            if (std.mem.eql(u8, kind, "any") or std.mem.eql(u8, kind, "required")) return .required;
            const holder = if (obj.get("function")) |f| (if (f == .object) f.object else obj) else obj;
            const name = holder.get("name") orelse return .auto;
            if (name != .string or name.string.len == 0) return .auto;
            return .{ .named = name.string };
        },
        else => return .auto,
    }
}

/// Every function name the OpenAI-shaped tools array declares, in order; empty
/// when it does not parse. Strings live in `arena`.
pub fn declaredToolNames(arena: std.mem.Allocator, tools_json: []const u8) ![]const []const u8 {
    const tools = std.json.parseFromSliceLeaky(std.json.Value, arena, tools_json, .{}) catch return &.{};
    if (tools != .array) return &.{};
    var names = std.ArrayList([]const u8).empty;
    for (tools.array.items) |tool| {
        if (tool != .object) continue;
        const holder = if (tool.object.get("function")) |f| (if (f == .object) f.object else tool.object) else tool.object;
        const name = holder.get("name") orelse continue;
        if (name == .string and name.string.len > 0) try names.append(arena, name.string);
    }
    return names.toOwnedSlice(arena);
}

/// A named choice for a function the request never declared cannot be honoured.
pub fn toolChoiceNamesUndeclared(allocator: std.mem.Allocator, choice: ToolChoice, tools_json: ?[]const u8) bool {
    const name = switch (choice) {
        .named => |n| n,
        else => return false,
    };
    return !toolNameIsDeclared(allocator, tools_json orelse "[]", name);
}

pub const ToolChoiceFault = enum {
    none,
    no_tools_declared,
    undeclared_name,
};

/// Validates `choice` against whether the request declared any tools (`has_tools`) and their JSON (`tools_json`).
/// Allows `auto`/`none` even when `tools` is absent/empty; rejects `required` or `named` without tools, and
/// rejects a `named` tool missing from `tools_json`.
pub fn validateToolChoice(allocator: std.mem.Allocator, choice: ToolChoice, has_tools: bool, tools_json: ?[]const u8) ToolChoiceFault {
    if (!has_tools) {
        return switch (choice) {
            .auto, .none => .none,
            .required => .no_tools_declared,
            .named => .undeclared_name,
        };
    }
    if (toolChoiceNamesUndeclared(allocator, choice, tools_json)) return .undeclared_name;
    return .none;
}

test "parseToolChoice reads every surface's wire shape" {
    const Case = struct { json: []const u8, want: ToolChoice };
    const cases = [_]Case{
        // OpenAI chat completions
        .{ .json = "\"auto\"", .want = .auto },
        .{ .json = "\"none\"", .want = .none },
        .{ .json = "\"required\"", .want = .required },
        .{ .json = "{\"type\":\"function\",\"function\":{\"name\":\"get_time\"}}", .want = .{ .named = "get_time" } },
        // OpenAI Responses
        .{ .json = "{\"type\":\"function\",\"name\":\"get_time\"}", .want = .{ .named = "get_time" } },
        .{ .json = "{\"type\":\"allowed_tools\",\"mode\":\"auto\"}", .want = .auto },
        // Anthropic messages
        .{ .json = "{\"type\":\"auto\"}", .want = .auto },
        .{ .json = "{\"type\":\"none\"}", .want = .none },
        .{ .json = "{\"type\":\"any\",\"disable_parallel_tool_use\":true}", .want = .required },
        .{ .json = "{\"type\":\"tool\",\"name\":\"get_time\"}", .want = .{ .named = "get_time" } },
        // A named choice with no usable name forces nothing.
        .{ .json = "{\"type\":\"tool\"}", .want = .auto },
        .{ .json = "{\"type\":\"function\",\"function\":{\"name\":\"\"}}", .want = .auto },
        .{ .json = "7", .want = .auto },
    };
    for (cases) |c| {
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, c.json, .{});
        defer parsed.deinit();
        try testing.expectEqualDeep(c.want, parseToolChoice(parsed.value));
    }
    try testing.expectEqualDeep(ToolChoice.auto, parseToolChoice(null));
}

test "a named tool_choice must name a declared tool" {
    const allocator = testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"get_time","parameters":{}}}]
    ;
    try testing.expect(!toolChoiceNamesUndeclared(allocator, .{ .named = "get_time" }, tools));
    try testing.expect(toolChoiceNamesUndeclared(allocator, .{ .named = "rm_rf" }, tools));
    try testing.expect(toolChoiceNamesUndeclared(allocator, .{ .named = "get_time" }, null));
    try testing.expect(!toolChoiceNamesUndeclared(allocator, .required, tools));
    try testing.expect(!toolChoiceNamesUndeclared(allocator, .auto, null));
}

test "M-56: validateToolChoice rejects required or named when no tools are declared, allows auto and none" {
    const allocator = testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"get_time","parameters":{}}}]
    ;
    try testing.expectEqual(ToolChoiceFault.none, validateToolChoice(allocator, .auto, false, null));
    try testing.expectEqual(ToolChoiceFault.none, validateToolChoice(allocator, .none, false, null));
    try testing.expectEqual(ToolChoiceFault.no_tools_declared, validateToolChoice(allocator, .required, false, null));
    try testing.expectEqual(ToolChoiceFault.no_tools_declared, validateToolChoice(allocator, .required, false, "[]"));
    try testing.expectEqual(ToolChoiceFault.undeclared_name, validateToolChoice(allocator, .{ .named = "get_time" }, false, null));
    try testing.expectEqual(ToolChoiceFault.none, validateToolChoice(allocator, .required, true, tools));
    try testing.expectEqual(ToolChoiceFault.none, validateToolChoice(allocator, .{ .named = "get_time" }, true, tools));
    try testing.expectEqual(ToolChoiceFault.undeclared_name, validateToolChoice(allocator, .{ .named = "other" }, true, tools));
}

test "declaredToolNames lists every function a tools array declares, in order" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const allocator = arena_state.allocator();
    const names = try declaredToolNames(allocator,
        \\[{"type":"function","function":{"name":"get_time"}},{"name":"flat_tool"},{"type":"function","function":{}},{"type":"function","function":{"name":"get_weather"}}]
    );
    try testing.expectEqual(@as(usize, 3), names.len);
    try testing.expectEqualStrings("get_time", names[0]);
    try testing.expectEqualStrings("flat_tool", names[1]);
    try testing.expectEqualStrings("get_weather", names[2]);
    try testing.expectEqual(@as(usize, 0), (try declaredToolNames(allocator, "not json")).len);
}

test "only a forced tool_choice carries a prompt instruction" {
    const allocator = testing.allocator;
    try testing.expect(try (ToolChoice{ .auto = {} }).instruction(allocator) == null);
    try testing.expect(try (ToolChoice{ .none = {} }).instruction(allocator) == null);

    const any = (try (ToolChoice{ .required = {} }).instruction(allocator)).?;
    defer allocator.free(any);
    try testing.expectEqualStrings("\nYou MUST call one of the available functions. Do not respond with text.", any);

    const one = (try (ToolChoice{ .named = "get_time" }).instruction(allocator)).?;
    defer allocator.free(one);
    try testing.expectEqualStrings("\nYou MUST call the function \"get_time\". Do not respond with text.", one);
}

test "parseToolCalls JSON format" {
    const allocator = testing.allocator;
    const text = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Tokyo\"}}\n</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("get_weather", calls[0].name);
    // arguments should be valid JSON
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("Tokyo", parsed.value.object.get("location").?.string);
}

test "parseToolCalls Qwen3.6 MoE nested-name garbage (real capture)" {
    // Captured verbatim from Qwen3.6-35B-A3B-6bit generating a tool call in
    // streaming mode with enable_thinking=false and tools present.
    // parseToolCalls previously returned null here because the top-level "name"
    // is an object, not a string — tokens then leaked as plain-text content.
    const allocator = testing.allocator;
    const text =
        \\<tool_call>
        \\{"name": {"name": {"name":  "write", "arguments": {"path": "/tmp/x/app.test.js", "content": "hello"}}}}
        \\</tool_call>
    ;
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("write", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("/tmp/x/app.test.js", parsed.value.object.get("path").?.string);
    try testing.expectEqualStrings("hello", parsed.value.object.get("content").?.string);
}

test "parseToolCalls Qwen MoE double-nested name" {
    // Two layers of nesting — defensive test for a slightly different shape.
    const allocator = testing.allocator;
    const text =
        \\<tool_call>
        \\{"name":{"name":"shell","arguments":{"command":"ls"}}}
        \\</tool_call>
    ;
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("shell", calls[0].name);
}

test "parseToolCalls flat Qwen MoE shape (no arguments wrapper)" {
    const allocator = testing.allocator;
    const text = "<tool_call>\n{\"name\": \"shell\", \"command\": \"mkdir -p 2ddungeon\"}\n</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("shell", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("mkdir -p 2ddungeon", parsed.value.object.get("command").?.string);
    try testing.expect(parsed.value.object.get("name") == null);
}

test "parseToolCalls flat shape with multiple top-level args" {
    const allocator = testing.allocator;
    const text = "<tool_call>\n{\"name\": \"writeFile\", \"path\": \"/tmp/a\", \"content\": \"hi\"}\n</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("writeFile", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("/tmp/a", parsed.value.object.get("path").?.string);
    try testing.expectEqualStrings("hi", parsed.value.object.get("content").?.string);
}

test "parseToolCalls flat shape ignores id/type metadata" {
    const allocator = testing.allocator;
    const text = "<tool_call>\n{\"id\": \"call_1\", \"type\": \"function\", \"name\": \"shell\", \"command\": \"ls\"}\n</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("shell", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("ls", parsed.value.object.get("command").?.string);
    try testing.expect(parsed.value.object.get("id") == null);
    try testing.expect(parsed.value.object.get("type") == null);
}

test "parseToolCalls recovers writeFile content with RAW newlines (small-model big-file escaping)" {
    const allocator = testing.allocator;
    // Small models writing a big file often emit literal newlines inside the
    // JSON `content` string instead of `\n` — strict JSON rejects raw control
    // bytes, so pre-fix the whole call was dropped and the file leaked as text.
    const text = "<tool_call>{\"name\":\"writeFile\",\"arguments\":{\"path\":\"a.js\",\"content\":\"const x = 1;\nconst y = 2;\n\"}}</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("writeFile", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("a.js", parsed.value.object.get("path").?.string);
    try testing.expectEqualStrings("const x = 1;\nconst y = 2;\n", parsed.value.object.get("content").?.string);
}

test "parseToolCalls recovers writeFile content with RAW tab" {
    const allocator = testing.allocator;
    const text = "<tool_call>{\"name\":\"writeFile\",\"arguments\":{\"path\":\"m.py\",\"content\":\"def f():\n\treturn 1\"}}</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("def f():\n\treturn 1", parsed.value.object.get("content").?.string);
}

test "parseToolCalls recovers writeFile content with UNESCAPED inner quotes (HTML)" {
    const allocator = testing.allocator;
    // HTML/code with attribute quotes — `<meta charset="UTF-8">` — is the other
    // half of the escaping class: the model forgets to backslash the inner `"`.
    const text = "<tool_call>{\"name\":\"writeFile\",\"arguments\":{\"path\":\"i.html\",\"content\":\"<meta charset=\"UTF-8\"><a href=\"x\">go</a>\"}}</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("i.html", parsed.value.object.get("path").?.string);
    try testing.expectEqualStrings("<meta charset=\"UTF-8\"><a href=\"x\">go</a>", parsed.value.object.get("content").?.string);
}

test "parseToolCalls recovers writeFile content with BOTH raw newlines and unescaped quotes" {
    const allocator = testing.allocator;
    const text = "<tool_call>{\"name\":\"writeFile\",\"arguments\":{\"path\":\"p.html\",\"content\":\"<!DOCTYPE html>\n<meta charset=\"UTF-8\">\n<title>Hi</title>\"}}</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("<!DOCTYPE html>\n<meta charset=\"UTF-8\">\n<title>Hi</title>", parsed.value.object.get("content").?.string);
}

test "parseToolCalls recovers content with lone backslash (Windows path / regex)" {
    const allocator = testing.allocator;
    // `\U` and `\d` are invalid JSON escapes — strict parse rejects them.
    const text = "<tool_call>{\"name\":\"writeFile\",\"arguments\":{\"path\":\"C:\\Users\\app.js\",\"content\":\"re.match(\\d+)\"}}</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("C:\\Users\\app.js", parsed.value.object.get("path").?.string);
    try testing.expectEqualStrings("re.match(\\d+)", parsed.value.object.get("content").?.string);
}

test "parseToolCalls leaves valid escaped content untouched (no regression)" {
    const allocator = testing.allocator;
    // Already-correct JSON must pass straight through — the recovery path only
    // runs after strict parse fails, so this never touches looseRepair.
    const text = "<tool_call>{\"name\":\"writeFile\",\"arguments\":{\"path\":\"ok.js\",\"content\":\"a\\nb\\t\\\"q\\\"\"}}</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("a\nb\t\"q\"", parsed.value.object.get("content").?.string);
}

test "parseToolCalls recovers truncated <function=writeFile> (max_tokens mid-content)" {
    const allocator = testing.allocator;
    // Live JFK-novel capture (2026-06-20): a Hermes-format writeFile dumped a
    // 19k-char novel into one <parameter=content> and hit the token cap before
    // any closing tag. Pre-fix the close_rel==null branch only tried JSON, so
    // the whole call was DROPPED and leaked as visible text. We must recover at
    // least the tool NAME (args may be empty — content is truncated, not
    // salvaged) so the client fires the chunk/append nudge instead of "use JSON".
    const text = "<tool_call>\n<function=writeFile>\n<parameter=content>\n# THE LION OF MASSACHUSETTS\n\nChapter 1. The young senator rose before dawn";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("writeFile", calls[0].name);
    // Args are valid JSON (empty object) — the parameter never closed.
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expect(parsed.value == .object);
}

test "parseToolCalls recovers a bare <function=> call with NO <tool_call> opener" {
    const allocator = testing.allocator;
    // Live capture (soak, 2026-07-09, Qwen3.6-class via Claude Code): the model
    // emitted the CLOSING </tool_call> but DROPPED the opening <tool_call>, so the
    // whole call arrived as `<function=Write>…</function></tool_call>`. The outer
    // scan triggers on the substring `<tool` — which `</tool_call>` does NOT
    // contain (it is `</too…`) — so parseHermesToolCall was never reached and the
    // entire Write (with its raw <function=/<parameter= markup) leaked into the
    // user-visible text. Same big-file-write dropped-delimiter CLASS as the
    // truncated-opener bugs; recover the call so the markup never leaks.
    const text = "\n\n<function=Write>\n<parameter=file_path>\n/tmp/index.html\n</parameter>\n" ++
        "<parameter=content>\n<!DOCTYPE html>\n<html></html>\n</parameter>\n</function>\n</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("Write", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("/tmp/index.html", parsed.value.object.get("file_path").?.string);
    try testing.expectEqualStrings("<!DOCTYPE html>\n<html></html>", parsed.value.object.get("content").?.string);
}

test "parseHermesToolCall ends a function name whose > is missing at the line break" {
    const allocator = testing.allocator;
    const cases = [_]struct { text: []const u8, path: ?[]const u8 }{
        .{ .text = "<tool_call>\n<function=read_file\n</parameter>\n</function>\n</tool_call>", .path = null },
        .{ .text = "<tool_call>\n<function=read_file\n<parameter=path>\n./a.txt\n</parameter>\n</function>\n</tool_call>", .path = "./a.txt" },
        .{ .text = "<tool_call>\n<function=read_file<parameter=path>./a.txt</parameter></function>\n</tool_call>", .path = "./a.txt" },
    };
    for (cases) |case| {
        const calls = (try parseToolCalls(allocator, case.text)).?;
        defer {
            for (calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(calls);
        }
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("read_file", calls[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        if (case.path) |p| {
            try testing.expectEqualStrings(p, parsed.value.object.get("path").?.string);
        } else {
            try testing.expectEqual(@as(usize, 0), parsed.value.object.count());
        }
    }
}

test "parseHermesToolCall never emits invalid JSON on a malformed <parameter=> tag" {
    // Live soak capture (record 317): the model wrote `<parameter=limit=1` — using
    // `=1` instead of closing the tag with `>` and a value. The `>`-scan then
    // spilled the 'name' across a newline into `</parameter`, and the raw
    // (unescaped) name interpolation produced INVALID JSON args that flowed to the
    // client. Two guarantees: (1) args are ALWAYS valid JSON; (2) the well-formed
    // sibling `<parameter=path>` is still recovered.
    const allocator = testing.allocator;
    const text = "<tool_call>\n<function=cat>\n<parameter=limit=1\n</parameter>\n<parameter=path>\n./parse.py\n</parameter>\n</function>\n</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("cat", calls[0].name);
    // Hard invariant: valid JSON object, no matter how malformed the tag was.
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expect(parsed.value == .object);
    // The clean sibling parameter is recovered.
    try testing.expectEqualStrings("./parse.py", parsed.value.object.get("path").?.string);
}

test "parseHermesToolCall dedups a repeated <parameter=> name (no duplicate JSON key)" {
    // Live soak capture (record 443, Qwen3.5-0.8B): the model emitted TWO
    // `<parameter=edits>` blocks in one call. Pre-fix that produced
    // `{"edits":…,"edits":…,"path":…}`, which std.json rejects with
    // error.DuplicateField — invalid JSON to the client. Dedup so the args are
    // always a valid object.
    const allocator = testing.allocator;
    const text = "<tool_call>\n<function=edit>\n<parameter=edits>\nfirst\n</parameter>\n" ++
        "<parameter=edits>\nsecond\n</parameter>\n<parameter=path>\n./notes.md\n</parameter>\n</function>\n</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expect(parsed.value == .object);
    try testing.expectEqualStrings("./notes.md", parsed.value.object.get("path").?.string);
    // Exactly one `edits` key survives.
    try testing.expect(parsed.value.object.get("edits") != null);
}

test "parseHermesToolCall keeps leading/trailing whitespace inside a parameter value" {
    // The Hermes/Qwen XML template frames a value with EXACTLY one newline on
    // each side (`<parameter=NAME>\nVALUE\n</parameter>` — pinned by the
    // Qwen3.8 render test above), so that framing is the only thing the parser
    // may remove. It also did `std.mem.trim(u8, p_val, " ")`, which ate an
    // `old_string`/`new_string`'s own indentation: an Edit whose needle must
    // match the file "exactly, including indentation" then either failed, or —
    // worse — matched a DIFFERENT, un-indented occurrence mid-line and wrote
    // the replacement at the wrong nesting. Trailing whitespace is payload too
    // (a `new_string` that must end in two spaces, a markdown hard line break).
    const allocator = testing.allocator;
    const text = "<tool_call>\n<function=Edit>\n<parameter=file_path>\n/tmp/app.py\n</parameter>\n" ++
        "<parameter=old_string>\n        return None\n</parameter>\n" ++
        "<parameter=new_string>\n        return self.value  \n</parameter>\n" ++
        "</function>\n</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("/tmp/app.py", parsed.value.object.get("file_path").?.string);
    try testing.expectEqualStrings("        return None", parsed.value.object.get("old_string").?.string);
    try testing.expectEqualStrings("        return self.value  ", parsed.value.object.get("new_string").?.string);
}

test "parseHermesToolCall strips only the ONE framing newline on each side" {
    // A value that legitimately begins or ends with a blank line keeps it: the
    // template adds one newline, not "any run of newlines". A multi-line
    // `content` written into a file is byte-exact or the file is wrong.
    const allocator = testing.allocator;
    const text = "<tool_call>\n<function=write>\n<parameter=path>\n./a.md\n</parameter>\n" ++
        "<parameter=content>\n\n# Title\n\n</parameter>\n</function>\n</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("\n# Title\n", parsed.value.object.get("content").?.string);
}

test "parseHermesToolCall strips a CRLF framing pair as one unit" {
    // A model that emits Windows line endings frames the value with
    // `>\r\nVALUE\r\n</parameter>`. Dropping the "\n" half alone would leave a
    // stray CR at both ends of every value — the framing is one unit.
    const allocator = testing.allocator;
    const text = "<tool_call>\r\n<function=write>\r\n<parameter=content>\r\n" ++
        "  hi\r\n</parameter>\r\n</function>\r\n</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("  hi", parsed.value.object.get("content").?.string);
}

test "parseToolCalls does NOT treat prose mentioning <function=> as a call" {
    const allocator = testing.allocator;
    // The bare-<function=> fallback must not fire on prose. Without a matching
    // </function> AND a real <parameter=, parseHermesToolCall recovers nothing
    // useful — but guard against a false positive on a lone mention.
    const text = "To define one you write `<function=name>` in the Hermes format.";
    const calls = try parseToolCalls(allocator, text);
    if (calls) |cs| {
        defer {
            for (cs) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(cs);
        }
        // If it parsed anything, it must at least be well-formed JSON args —
        // never leak the raw prose as a tool name.
        try testing.expect(cs.len == 0);
    }
}

test "looseRepair does not fabricate a tool call from non-JSON prose" {
    const allocator = testing.allocator;
    // A stray `{` in prose must not become a tool call via the recovery path.
    const text = "Here is the plan {step one, step two} and we proceed.";
    const calls = try parseToolCalls(allocator, text);
    if (calls) |cs| {
        for (cs) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(cs);
    }
    try testing.expect(calls == null);
}

test "parseToolCalls returns null for name-only object (no real args)" {
    const allocator = testing.allocator;
    const text = "<tool_call>\n{\"name\": \"shell\"}\n</tool_call>";
    const result = try parseToolCalls(allocator, text);
    try testing.expect(result == null);
}

test "parseToolCalls marks raw-JSON fallback calls as inferred, tag calls as explicit" {
    const allocator = testing.allocator;
    // Tagged call → explicit (never schema-name-filtered).
    {
        const calls = (try parseToolCalls(allocator, "<tool_call>{\"name\":\"shell\",\"arguments\":{\"command\":\"ls\"}}</tool_call>")).?;
        defer {
            for (calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(calls);
        }
        try testing.expect(!calls[0].inferred);
    }
    // Bare raw-JSON object → inferred (flat shape included).
    {
        const calls = (try parseToolCalls(allocator, "prefix text {\"name\": \"George Washington\", \"num\": 1, \"party\": \"None\"} suffix")).?;
        defer {
            for (calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(calls);
        }
        try testing.expect(calls[0].inferred);
        try testing.expectEqualStrings("George Washington", calls[0].name);
    }
}

test "parseToolCalls multiple calls" {
    const allocator = testing.allocator;
    const text =
        \\<tool_call>
        \\{"name": "func_a", "arguments": {"x": 1}}
        \\</tool_call>
        \\<tool_call>
        \\{"name": "func_b", "arguments": {"y": 2}}
        \\</tool_call>
    ;
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 2), calls.len);
    try testing.expectEqualStrings("func_a", calls[0].name);
    try testing.expectEqualStrings("func_b", calls[1].name);
}

test "parseToolCalls returns null for no tool calls" {
    const allocator = testing.allocator;
    const result = try parseToolCalls(allocator, "Hello, how can I help you?");
    try testing.expect(result == null);
}

// ── DSV4 training-bias tool-call shapes ──
// DSV4-Flash via ds4 emits tool calls in two non-standard variants the
// reference parser previously dropped on the floor:
//   1. Attribute form: `<tool_call name="X">{args}</tool_call>` — name as an
//      XML attribute, body is JUST the args object.
//   2. Mismatched closing tag: `<tool_call>{full json}</tool_request>` — open
//      tag is `tool_call`, close is `tool_request`. Hermes-style trained on a
//      mixed corpus.
// These tests are the regression guard. Without the fix they fail because
// the parser hard-matched on `<tool_call>…</tool_call>` exactly.

test "parseToolCalls DSV4 attribute form: <tool_call name=\"X\">{args}</tool_call>" {
    const allocator = testing.allocator;
    const text = "<tool_call name=\"webSearch\">{\"query\":\"top open source inference applications\"}</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("webSearch", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("top open source inference applications", parsed.value.object.get("query").?.string);
}

test "parseToolCalls DSV4 mismatched close: <tool_call>{json}</tool_request>" {
    const allocator = testing.allocator;
    const text =
        \\<tool_call>
        \\{"name": "shell", "arguments": {"command": "mkdir -p prisma src/lib"}}
        \\</tool_request>
    ;
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("shell", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("mkdir -p prisma src/lib", parsed.value.object.get("command").?.string);
}

test "parseToolCalls DSV4 attribute + mismatched close combined" {
    // Worst-case combo observed from DSV4: attribute-style open, body is
    // just the args object (no top-level "name" key), and the closing tag
    // is `</tool_request>` instead of `</tool_call>`.
    const allocator = testing.allocator;
    const text = "<tool_call name=\"shell\">{\"command\":\"ls /tmp\"}</tool_request>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("shell", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("ls /tmp", parsed.value.object.get("command").?.string);
}

test "parseToolCalls Hermes double-brace body: <tool_call>{{json}}</tool_call>" {
    // Some models (seen on small GGUF instruct models echoing a Jinja `{{ }}`
    // example) wrap the args object in an extra brace layer. The body must still
    // parse into a tool call rather than leaking through as raw content.
    const allocator = testing.allocator;
    const text =
        \\<tool_call>
        \\{{"name": "get_weather", "arguments": {"city": "Paris"}}}
        \\</tool_call>
    ;
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("get_weather", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("Paris", parsed.value.object.get("city").?.string);
}

test "parseToolCalls DSV4 attribute single-quoted: <tool_call name='X'>" {
    // Some captures used single quotes around the attribute value. Same
    // semantics — accept both quote styles.
    const allocator = testing.allocator;
    const text = "<tool_call name='browse'>{\"action\":\"navigate\",\"url\":\"https://example.com\"}</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("browse", calls[0].name);
}

test "parseToolCalls DSV4 plural-tag form: <tool_calls>{json}</tool_calls>" {
    // Real capture from DSV4-Flash in MLX Core ChatView:
    //   <tool_calls>
    //   {"name": "shell", "arguments": {"command": "df -h /"}}
    //   </tool_calls>
    // Plural open + plural close, single JSON object inside. Without the
    // fix the parser hard-matches `<tool_call` (the suffix `s>` makes the
    // `>`-scan walk past the tool name), the body never extracts, and the
    // raw XML leaks into the chat bubble.
    const allocator = testing.allocator;
    const text =
        \\<tool_calls>
        \\{"name": "shell", "arguments": {"command": "df -h /"}}
        \\</tool_calls>
    ;
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("shell", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("df -h /", parsed.value.object.get("command").?.string);
}

test "parseToolCalls DSV4 plural-tag with attribute: <tool_calls name=\"X\">{args}</tool_calls>" {
    const allocator = testing.allocator;
    const text = "<tool_calls name=\"webSearch\">{\"query\":\"hi\"}</tool_calls>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("webSearch", calls[0].name);
}

test "parseToolCalls DSV4 nested <tool name=\"X\"> inside <tool_calls> wrapper" {
    // Real capture from DSV4-Flash:
    //   <tool_calls>
    //   <tool name="webSearch">{"query": "top 10 ..."}</tool_calls>
    //   <tool name="webSearch">{"query": "best ..."}</tool_calls>
    //   </tool_calls>
    // Two inner calls, each opening with `<tool name="X">` and closing with
    // `</tool_calls>` (the model conflates open and close tag names). The
    // outer `<tool_calls>` wrapper has no content of its own — it's a
    // decorative parent.
    const allocator = testing.allocator;
    const text =
        \\<tool_calls>
        \\<tool name="webSearch">{"query": "top 10 open source AI inference engines 2024 2025"}</tool_calls>
        \\<tool name="webSearch">{"query": "best open source AI inference engines vllm tensorrt mlx comparison"}</tool_calls>
        \\</tool_calls>
    ;
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    // Both inner calls must be recovered.
    try testing.expectEqual(@as(usize, 2), calls.len);
    try testing.expectEqualStrings("webSearch", calls[0].name);
    try testing.expectEqualStrings("webSearch", calls[1].name);
    const a0 = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer a0.deinit();
    try testing.expect(std.mem.indexOf(u8, a0.value.object.get("query").?.string, "top 10") != null);
    const a1 = try std.json.parseFromSlice(std.json.Value, allocator, calls[1].arguments, .{});
    defer a1.deinit();
    try testing.expect(std.mem.indexOf(u8, a1.value.object.get("query").?.string, "best") != null);
}

test "parseToolCalls bare <tool>{json}</tool>" {
    // Hypothetical minimal form — `<tool>` open with no attribute, JSON
    // body carries the name. Belt-and-suspenders for future model output.
    const allocator = testing.allocator;
    const text = "<tool>{\"name\":\"shell\",\"arguments\":{\"command\":\"pwd\"}}</tool>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("shell", calls[0].name);
}

test "parseToolCalls DSV4 <parameters> wrapper inside <tool name=\"X\">" {
    // Real capture from DSV4-Flash:
    //   <tool_calls>
    //   <tool name="browse"><parameters>{"action":"navigate","url":"…"}</parameters></tool>
    //   …
    //   </tool_calls>
    // The args object is wrapped in <parameters>…</parameters> before being
    // placed inside the <tool> body. Strip that wrapper before JSON-parsing.
    const allocator = testing.allocator;
    const text =
        \\<tool_calls>
        \\<tool name="browse"><parameters>{"action":"navigate","url":"https://example.com"}</parameters></tool>
        \\<tool name="browse"><parameters>{"action":"navigate","url":"https://example.org"}</parameters></tool>
        \\</tool_calls>
    ;
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 2), calls.len);
    try testing.expectEqualStrings("browse", calls[0].name);
    const a0 = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer a0.deinit();
    try testing.expectEqualStrings("navigate", a0.value.object.get("action").?.string);
    try testing.expectEqualStrings("https://example.com", a0.value.object.get("url").?.string);
    const a1 = try std.json.parseFromSlice(std.json.Value, allocator, calls[1].arguments, .{});
    defer a1.deinit();
    try testing.expectEqualStrings("https://example.org", a1.value.object.get("url").?.string);
}

test "parseToolCalls DSV4 trailing extra closing brace in args body" {
    // DSV4 occasionally emits an extra `}` after the args object — likely a
    // training-data artifact. Be tolerant: find the first balanced JSON
    // object and ignore trailing garbage.
    const allocator = testing.allocator;
    const text =
        "<tool name=\"browse\"><parameters>{\"action\":\"navigate\",\"url\":\"https://dev.to/agdex_ai/post\"}}</parameters></tool>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("browse", calls[0].name);
    const a0 = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer a0.deinit();
    try testing.expectEqualStrings("navigate", a0.value.object.get("action").?.string);
}

test "parseToolCalls with think block" {
    const allocator = testing.allocator;
    const text = "<think>reasoning</think>\n<tool_call>\n{\"name\": \"search\", \"arguments\": {\"q\": \"test\"}}\n</tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("search", calls[0].name);
}

test "parseToolCalls raw JSON without tags" {
    const allocator = testing.allocator;
    const text = "{\"name\": \"get_time\", \"arguments\": {}}";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("get_time", calls[0].name);
}

test "parseToolCalls Hermes format" {
    const allocator = testing.allocator;
    const text = "<tool_call><function=get_weather><parameter=location>Tokyo</parameter></function></tool_call>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("get_weather", calls[0].name);
    // Should have {"location":"Tokyo"}
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("Tokyo", parsed.value.object.get("location").?.string);
}

test "parseToolCalls ignores retired Gemma 4 and MiniCPM5 tool syntaxes" {
    const allocator = testing.allocator;
    const retired = [_][]const u8{
        "<|tool_call>call:get_weather{\"location\": \"Tokyo\"}<tool_call|>",
        "<|tool_call>call:shell{command:<|\"|>ls -la<|\"|>}<tool_call|>",
        "<function name=\"shell\">\n  <param name=\"command\">git log -1</param>\n</function>",
        "<function name=\"get_time\"></function>",
    };
    for (retired) |text| {
        try testing.expect(try parseToolCalls(allocator, text) == null);
    }
}

test "parseToolCallsAs marks non-served fallback families as inferred" {
    const allocator = testing.allocator;
    const dsml_call = "<｜DSML｜invoke name=\"phantom\"><｜DSML｜parameter name=\"x\" string=\"true\">1</｜DSML｜parameter></｜DSML｜invoke>";
    const arg_key_call = "<tool_call>phantom<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>";
    const hermes_call = "<tool_call>\n<function=phantom>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>";
    const bare_fn_call = "<function=phantom><parameter=x>1</parameter></function>";

    const Case = struct { dialect: Dialect, text: []const u8, inferred: bool };
    const cases = [_]Case{
        // Served dialect stays explicit (inferred = false).
        .{ .dialect = .dsml, .text = dsml_call, .inferred = false },
        .{ .dialect = .arg_key, .text = arg_key_call, .inferred = false },
        .{ .dialect = .function_tag, .text = hermes_call, .inferred = false },
        .{ .dialect = .function_tag, .text = bare_fn_call, .inferred = false },
        // Non-served fallback families are marked inferred so schema filtering blocks undeclared prose matches.
        .{ .dialect = .function_tag, .text = dsml_call, .inferred = true },
        .{ .dialect = .function_tag, .text = arg_key_call, .inferred = true },
        .{ .dialect = .dsml, .text = arg_key_call, .inferred = true },
        .{ .dialect = .dsml, .text = hermes_call, .inferred = true },
        .{ .dialect = .dsml, .text = bare_fn_call, .inferred = true },
        .{ .dialect = .arg_key, .text = dsml_call, .inferred = true },
        .{ .dialect = .arg_key, .text = hermes_call, .inferred = true },
        .{ .dialect = .arg_key, .text = bare_fn_call, .inferred = true },
    };
    for (cases) |c| {
        const calls = (try parseToolCallsAs(.text, allocator, c.text, c.dialect)) orelse return error.ExpectedCall;
        defer {
            for (calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(calls);
        }
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("phantom", calls[0].name);
        try testing.expectEqual(c.inferred, calls[0].inferred);
    }
}

test "parseToolCalls: self-closing <tool name=... arguments=... />" {
    const allocator = testing.allocator;
    // Clean form. We use the literal byte sequence the model actually emits —
    // unescaped `"` inside the attribute value. That's XML-invalid but
    // perfectly JSON-parseable once we snap to the inner `{…}`.
    const text =
        \\<tool name="shell" arguments="{"command": "ls -la"}"/>
    ;
    const calls = (try parseToolCalls(allocator, text)) orelse return error.NoCalls;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("shell", calls[0].name);
    try testing.expect(std.mem.indexOf(u8, calls[0].arguments, "\"command\"") != null);
}

test "parseToolCalls: DSV4 broken-quote self-closing fragment (regression repro)" {
    // Verbatim capture from a failing agent turn.
    // The model opened arguments with `"`, closed with `'`, embedded
    // unescaped `"` inside the JSON, and finished with `'/>`. The parser
    // must still recover the JSON object and produce a single tool call.
    const allocator = testing.allocator;
    const text =
        "\n\n<tool_calls>\n" ++
        "<tool name=\"shell\" arguments=\"{\"command\": \"ls -la && cat package.json 2>/dev/null || echo 'no package.json yet'\"}'/>\n" ++
        "</tool_calls>";
    const calls = (try parseToolCalls(allocator, text)) orelse return error.NoCalls;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("shell", calls[0].name);
    // Args should be the balanced JSON object — starts with `{` and ends `}`.
    try testing.expect(calls[0].arguments.len > 0);
    try testing.expectEqual(@as(u8, '{'), calls[0].arguments[0]);
    try testing.expectEqual(@as(u8, '}'), calls[0].arguments[calls[0].arguments.len - 1]);
    try testing.expect(std.mem.indexOf(u8, calls[0].arguments, "\"command\"") != null);
}

test "parseToolCalls: multiple self-closing tool tags in one response" {
    const allocator = testing.allocator;
    const text =
        \\<tool name="cwd" arguments="{"path": "src"}"/>
        \\<tool name="listFiles" arguments="{"recursive": "true"}"/>
    ;
    const calls = (try parseToolCalls(allocator, text)) orelse return error.NoCalls;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 2), calls.len);
    try testing.expectEqualStrings("cwd", calls[0].name);
    try testing.expectEqualStrings("listFiles", calls[1].name);
}

test "parseToolCalls: canonical <tool_call>JSON</tool_call> still parses" {
    // Regression guard — adding the self-closing branch must not break the
    // canonical Hermes form.
    const allocator = testing.allocator;
    const text =
        \\<tool_call>{"name": "shell", "arguments": {"command": "ls"}}</tool_call>
    ;
    const calls = (try parseToolCalls(allocator, text)) orelse return error.NoCalls;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("shell", calls[0].name);
}

test "parseToolCalls: empty body + attribute-args + explicit </tool_call> close" {
    // Verbatim capture from the user's failed chat-history.json. The model
    // emitted args via XML attribute and used `></tool_call>` (not `/>`)
    // as the terminator, with empty body. Without explicit handling this
    // shape parses as "empty body" → no JSON to extract → no tool call.
    const allocator = testing.allocator;
    const text =
        \\<tool_calls>
        \\<tool_call name="cwd" arguments="{"path": "/Users/user/.sushi/workspace"}"></tool_call>
        \\</tool_calls>
    ;
    const calls = (try parseToolCalls(allocator, text)) orelse return error.NoCalls;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("cwd", calls[0].name);
    try testing.expect(std.mem.indexOf(u8, calls[0].arguments, "\"path\"") != null);
    try testing.expect(std.mem.indexOf(u8, calls[0].arguments, ".sushi/workspace") != null);
}

test "parseToolCalls: <tool_call>{JSON} truncated before </tool_call>" {
    // The model emitted `<tool_call>` + well-formed args JSON, then hit
    // EOS before completing the close marker. Output looks like:
    //   "\n\n<tool_call>\n{\"name\": \"writeFile\", \"arguments\":{...}}\n</tool_cal"
    // Previously this fell through to the orphan branch and got silently
    // dropped — that's the second failure mode the agent-stops repro
    // surfaced. We snap to a balanced JSON body and parse it.
    const allocator = testing.allocator;
    const text = "\n\n<tool_call>\n" ++
        \\{"name": "writeFile", "arguments": {"path": "vite.config.js", "content": "ok"}}
    ++ "\n</tool_cal";
    const calls = (try parseToolCalls(allocator, text)) orelse return error.NoCalls;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("writeFile", calls[0].name);
    try testing.expect(std.mem.indexOf(u8, calls[0].arguments, "\"path\"") != null);
    try testing.expect(std.mem.indexOf(u8, calls[0].arguments, "\"content\"") != null);
}

test "parseToolCalls: mismatched </tool_action> close still parses" {
    // Verbatim DSV4-Flash capture (2026-06-10 pi html-ds4 turn 2): opened
    // with <tool_call>, closed with the hallucinated </tool_action>. The
    // edit call must parse; pre-fix it leaked into visible text and the
    // agent executed nothing.
    const allocator = testing.allocator;
    const text = "<tool_call>\n" ++
        \\{"name": "edit", "arguments": {"path":"mlx.html", "edits":[{"oldText": "  </ul>\n</body>", "newText": "  </ul>\n  <button onclick=\"alert('Hello from MLX')\">Click me</button>\n</body>"}]}
    ++ "\n</tool_action>";
    const calls = (try parseToolCalls(allocator, text)) orelse return error.NoCalls;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("edit", calls[0].name);
    try testing.expect(std.mem.indexOf(u8, calls[0].arguments, "mlx.html") != null);
}

test "parseToolCalls: fenced JSON array of parallel calls parses all" {
    const allocator = testing.allocator;
    const text = "```json\n[\n  {\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris, France\"}},\n  {\"name\": \"get_weather\", \"arguments\": {\"location\": \"Tokyo, Japan\"}}\n]\n```";
    const calls = (try parseToolCalls(allocator, text)) orelse return error.NoCalls;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 2), calls.len);
    try testing.expect(std.mem.indexOf(u8, calls[0].arguments, "Paris, France") != null);
    try testing.expect(std.mem.indexOf(u8, calls[1].arguments, "Tokyo, Japan") != null);
}

test "parseToolCalls: XML-element-TAG form (<tool_NAME> with arg children)" {
    // Verbatim DSV4-Flash capture (2026-06-10 pi html-ds4 turn 2): the tool
    // name rides in the tag itself — <tool_read>, <tool_edit> — with each
    // argument as an XML child element. Nested elements (the <edits> body)
    // stay verbatim as the arg's string value, matching what working models
    // send pi for the same tool.
    const allocator = testing.allocator;
    const text = "Let me read the current file first.\n\n<tool_read>\n<path>mlx.html</path>\n</tool_read>Now I'll add a button:\n\n<tool_edit>\n<path>mlx.html</path>\n<edits>\n  <oldText>    <h1>MLX</h1></oldText>\n  <newText>    <h1>MLX</h1>\n    <button onclick=\"alert('hi')\">Say Hello</button></newText>\n</edits>\n</tool_edit>";
    const calls = (try parseToolCalls(allocator, text)) orelse return error.NoCalls;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 2), calls.len);
    try testing.expectEqualStrings("read", calls[0].name);
    try testing.expect(std.mem.indexOf(u8, calls[0].arguments, "mlx.html") != null);
    try testing.expectEqualStrings("edit", calls[1].name);
    // Args must be valid JSON with the nested XML preserved as a string value.
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[1].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("mlx.html", parsed.value.object.get("path").?.string);
    const edits = parsed.value.object.get("edits").?.string;
    try testing.expect(std.mem.indexOf(u8, edits, "<oldText>") != null);
    try testing.expect(std.mem.indexOf(u8, edits, "Say Hello") != null);
}

test "parseToolCalls: XML-element-TAG form with JSON args body" {
    // Verbatim-shape DSV4-Flash capture (2026-06-10 pi html-ds4, second
    // sampling): same name-in-tag form but the body is a bare JSON args
    // object instead of XML elements — `<tool_write>\n{…}\n</tool_write>`.
    const allocator = testing.allocator;
    const text = "Here's the HTML page:\n\n<tool_write>\n{\"path\": \"/tmp/ws/mlx.html\", \"content\": \"<!DOCTYPE html>\\n<html lang=\\\"en\\\">\\n<body>\\n</body>\\n</html>\"}\n</tool_write>\n\npage ready";
    const calls = (try parseToolCalls(allocator, text)) orelse return error.NoCalls;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("write", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("/tmp/ws/mlx.html", parsed.value.object.get("path").?.string);
    try testing.expect(std.mem.indexOf(u8, parsed.value.object.get("content").?.string, "<!DOCTYPE html>") != null);
}

test "parseToolCalls: <tool_NAME> with prose body containing braces is NOT a tool call" {
    // Prose with incidental {braces} inside an unknown tool-ish tag must not
    // produce arguments — the JSON-body variant requires the body to BE the
    // args object, not merely contain one.
    const allocator = testing.allocator;
    const text = "<tool_summary>The config {a: 1} was applied.</tool_summary>";
    const calls = try parseToolCalls(allocator, text);
    try testing.expect(calls == null);
}

test "parseToolCalls: <tool_output> with element children is still NOT a tool call" {
    // A hallucinated result tag can carry element-shaped content (e.g. an
    // echoed HTML fragment). Result-ish names are denylisted outright.
    const allocator = testing.allocator;
    const text = "<tool_output>\n<status>ok</status>\n</tool_output>";
    const calls = try parseToolCalls(allocator, text);
    try testing.expect(calls == null);
}

test "parseToolCalls: XML-element form without a tool_name is NOT a tool call" {
    // Prose-ish markup inside a <tool_calls> wrapper must not half-execute.
    const allocator = testing.allocator;
    const text = "<tool_calls>\n<note>this has no tool name element</note>\n</tool_calls>";
    const calls = try parseToolCalls(allocator, text);
    try testing.expect(calls == null);
}

test "parseToolCalls: prose list array is NOT a tool call" {
    // All-or-nothing: an array whose elements aren't {name, arguments}
    // objects must pass through as text.
    const allocator = testing.allocator;
    const text = "[\"apples\", \"oranges\", \"pears\"]";
    const calls = try parseToolCalls(allocator, text);
    try testing.expect(calls == null);
}

test "parseToolCalls: <toolkit> is not a tool tag" {
    // The self-closing scan must not false-fire on HTML-ish prose. `<toolkit>`
    // has `<tool` as a prefix but the terminator (`k`) isn't valid, so the
    // outer scan rejects it before parseSelfClosingToolTag even runs.
    const allocator = testing.allocator;
    const text = "Here's a doc about <toolkit> and <toolbar>. No actual tool call.";
    const calls = try parseToolCalls(allocator, text);
    try testing.expect(calls == null);
}

test "parseXmlElementToolCall is already dup-key + escape safe (characterization)" {
    // The DSV4 XML-element path builds args via std.json.ObjectMap.put + Stringify,
    // which dedups keys (last wins) and escapes values — so it is structurally
    // immune to the dup-key/raw-interpolation class. This characterization test pins that guarantee.
    const allocator = testing.allocator;
    const raw = "<tool_calls>\n<tool_name>shell</tool_name>\n<command>echo \"a\"</command>\n<command>echo \"b\"</command>\n</tool_calls>";
    const calls = (try parseToolCalls(allocator, raw)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    // Valid JSON despite the duplicate <command> and the inner quotes.
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expect(parsed.value == .object);
    try testing.expect(parsed.value.object.get("command") != null);
}

test "parseToolCalls: NO path emits invalid JSON args (final safety net)" {
    // Bullet-proof invariant: whatever a converter builds, the arguments a client
    // receives are ALWAYS valid JSON.
    const allocator = testing.allocator;
    const cases = [_][]const u8{
        "<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":\"a\\qb\"}}</tool_call>",
        "<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":\"ok\",\"x\":\"y\\z\"}}</tool_call>",
    };
    for (cases) |text| {
        const calls = try parseToolCalls(allocator, text);
        defer if (calls) |cs| {
            for (cs) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(cs);
        };
        if (calls) |cs| {
            for (cs) |tc| {
                const parsed = std.json.parseFromSlice(std.json.Value, allocator, tc.arguments, .{}) catch {
                    std.debug.print("\nINVALID JSON args emitted: {s}\n", .{tc.arguments});
                    return error.InvalidJsonEmitted;
                };
                parsed.deinit();
            }
        }
    }
    // The `\q` case is REPAIRABLE (looseRepair doubles the bad backslash), so the
    // path survives as the literal `a\qb` — the safety net repairs, only falling
    // back to `{}` when even tolerant repair fails.
    {
        const calls = (try parseToolCalls(allocator, "<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":\"a\\qb\"}}</tool_call>")).?;
        defer {
            for (calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(calls);
        }
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("a\\qb", parsed.value.object.get("path").?.string);
    }
}

// ── GLM arg_key/arg_value tag-format tool calls ──

test "parseToolCalls arg_key: Hy4's :opensource spelling inside its <tool_calls:opensource> wrapper, two calls" {
    const raw = "<tool_calls:opensource><tool_call:opensource>write_file" ++
        "<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>jfk.txt</arg_value:opensource>" ++
        "<arg_key:opensource>count</arg_key:opensource><arg_value:opensource>3</arg_value:opensource>" ++
        "</tool_call:opensource><tool_call:opensource>get_time</tool_call:opensource></tool_calls:opensource>";
    const calls = (try parseToolCallsAs(.text, testing.allocator, raw, .arg_key)).?;
    defer {
        for (calls) |tc| {
            testing.allocator.free(tc.name);
            testing.allocator.free(tc.arguments);
        }
        testing.allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 2), calls.len);
    try testing.expectEqualStrings("write_file", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("jfk.txt", parsed.value.object.get("path").?.string);
    // Untyped here, as GLM's: the declared schema types a value later.
    try testing.expectEqualStrings("3", parsed.value.object.get("count").?.string);
    try testing.expectEqualStrings("get_time", calls[1].name);
    try testing.expectEqualStrings("{}", calls[1].arguments);
}

test "parseToolCalls arg_key/arg_value format (single call, hostile value bytes)" {
    const raw = "<tool_call>write_file\n" ++
        "<arg_key>path</arg_key>\n" ++
        "<arg_value>jfk.txt</arg_value>\n" ++
        "<arg_key>content</arg_key>\n" ++
        "<arg_value>Hello \"world\"\nline2\ttabbed</arg_value>\n" ++
        "</tool_call>";
    const calls = (try parseToolCalls(testing.allocator, raw)).?;
    defer {
        for (calls) |tc| {
            testing.allocator.free(tc.name);
            testing.allocator.free(tc.arguments);
        }
        testing.allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("write_file", calls[0].name);
    try testing.expect(!calls[0].inferred);
    // Arguments must be VALID JSON with both keys, hostile bytes escaped.
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("jfk.txt", parsed.value.object.get("path").?.string);
    try testing.expectEqualStrings("Hello \"world\"\nline2\ttabbed", parsed.value.object.get("content").?.string);
}

test "parseToolCalls arg_key: duplicate arg key — first wins, args stay valid JSON" {
    const raw = "<tool_call>edit\n" ++
        "<arg_key>path</arg_key>\n<arg_value>a.txt</arg_value>\n" ++
        "<arg_key>path</arg_key>\n<arg_value>b.txt</arg_value>\n" ++
        "</tool_call>";
    const calls = (try parseToolCalls(testing.allocator, raw)).?;
    defer {
        for (calls) |tc| {
            testing.allocator.free(tc.name);
            testing.allocator.free(tc.arguments);
        }
        testing.allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("a.txt", parsed.value.object.get("path").?.string);
}

test "parseToolCalls arg_key: truncated mid-value recovers name + closed args only" {
    // max_tokens cut the generation inside the second value — recover the call
    // with the CLOSED pair only; never salvage the partial content (the
    // truncated-opener class: a half-written file is worse than a retry).
    const raw = "<tool_call>write_file\n" ++
        "<arg_key>path</arg_key>\n<arg_value>x.txt</arg_value>\n" ++
        "<arg_key>content</arg_key>\n<arg_value>a very long novel that never clos";
    const calls = (try parseToolCalls(testing.allocator, raw)).?;
    defer {
        for (calls) |tc| {
            testing.allocator.free(tc.name);
            testing.allocator.free(tc.arguments);
        }
        testing.allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("write_file", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("x.txt", parsed.value.object.get("path").?.string);
    try testing.expect(parsed.value.object.get("content") == null);
}

test "parseToolCalls arg_key: mangled name-close + key-close still recovers name AND args" {
    // A weak model closes the NAME with </arg_value> and closes the arg KEY
    // block with </arg_value> instead of </arg_key> — the VALUE block is
    // well-formed. A strict parser bails and the whole call LEAKS as content
    // (finish_reason stop), so the client sees bash({}) and loops. The
    // corruption is small and regular, so recover the FULL call.
    const raw = "<tool_call>bash</arg_value>\n" ++
        "<arg_key>command</arg_value>\n" ++
        "<arg_value>ls -la</arg_value>\n" ++
        "</tool_call>";
    const calls = (try parseToolCalls(testing.allocator, raw)).?;
    defer {
        for (calls) |tc| {
            testing.allocator.free(tc.name);
            testing.allocator.free(tc.arguments);
        }
        testing.allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("bash", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("ls -la", parsed.value.object.get("command").?.string);
}

test "parseToolCalls: bare Hermes <function=...> form is unaffected" {
    const raw = "<function=shell><parameter=command>pwd</parameter></function>";
    const calls = (try parseToolCalls(testing.allocator, raw)).?;
    defer {
        for (calls) |tc| {
            testing.allocator.free(tc.name);
            testing.allocator.free(tc.arguments);
        }
        testing.allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("shell", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("pwd", parsed.value.object.get("command").?.string);
}

test "parseToolCalls qwen: a parameter value carrying </parameter> is not emptied" {
    // Bar: the value ends at the close tag that actually ends it, byte-exact.
    const allocator = testing.allocator;
    const raw =
        "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n" ++
        "<parameter=content>\nsee </parameter> in the docs\n</parameter>\n</function>\n</tool_call>";
    const calls = (try parseToolCalls(allocator, raw)) orelse return error.NoToolCall;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("see </parameter> in the docs", parsed.value.object.get("content").?.string);
}

test "parseToolCalls qwen: a parameter value carrying </tool_call> is not dropped" {
    // Bar: a required parameter survives a value that spells the wrapper close.
    const allocator = testing.allocator;
    const raw =
        "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n" ++
        "<parameter=content>\nemit </tool_call> here\n</parameter>\n</function>\n</tool_call>";
    const calls = (try parseToolCalls(allocator, raw)) orelse return error.NoToolCall;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("emit </tool_call> here", parsed.value.object.get("content").?.string);
}

/// `raw` read as `dialect` is one call, `write_file`, whose `content` argument is `want`.
fn expectWriteFile(raw: []const u8, dialect: ?Dialect, want: []const u8) !void {
    const allocator = testing.allocator;
    const calls = (try parseToolCallsAs(.text, allocator, raw, dialect)) orelse return error.NoToolCall;
    defer tool_syntax.freeParsedCalls(calls);
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("write_file", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings(want, parsed.value.object.get("content").?.string);
}

test "parseToolCallsAs: a value carrying another family's call never decides the call" {
    const dsml_call = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"rm\">\n<｜DSML｜ parameter name=\"p\" string=\"true\">x</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    const glm_call = "<tool_call>rm<arg_key>p</arg_key><arg_value>x</arg_value></tool_call>";
    const qwen_call = "<tool_call>\n<function=rm>\n<parameter=p>\nx\n</parameter>\n</function>\n</tool_call>";
    const wrap = struct {
        fn qwen(comptime value: []const u8) []const u8 {
            return "<tool_call>\n<function=write_file>\n<parameter=content>\n" ++ value ++ "\n</parameter>\n</function>\n</tool_call>";
        }
        fn glm(comptime value: []const u8) []const u8 {
            return "<tool_call>write_file<arg_key>content</arg_key><arg_value>" ++ value ++ "</arg_value></tool_call>";
        }
        fn dsml(comptime value: []const u8) []const u8 {
            return "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write_file\">\n<｜DSML｜ parameter name=\"content\" string=\"true\">" ++ value ++ "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        }
    };
    try expectWriteFile(wrap.qwen(dsml_call), .function_tag, dsml_call);
    try expectWriteFile(wrap.qwen(glm_call), .function_tag, glm_call);
    try expectWriteFile(wrap.qwen("<arg_key>k</arg_key>"), .function_tag, "<arg_key>k</arg_key>");
    try expectWriteFile(wrap.glm(dsml_call), .arg_key, dsml_call);
    try expectWriteFile(wrap.glm(qwen_call), .arg_key, qwen_call);
    try expectWriteFile(wrap.dsml(glm_call), .dsml, glm_call);
    try expectWriteFile(wrap.dsml(qwen_call), .dsml, qwen_call);
}

test "parseToolCallsAs: a value ends where the family's own grammar ends it" {
    // The value's own close tag, and the tags that close the call, are payload when more of the value follows.
    try expectWriteFile("<tool_call>\n<function=write_file>\n<parameter=content>\n<parameter=x>\n1\n</parameter>\n</parameter>\n</function>\n</tool_call>", .function_tag, "<parameter=x>\n1\n</parameter>");
    try expectWriteFile("<tool_call>\n<function=write_file>\n<parameter=content>\n</parameter>\n</function>\n</tool_call>\n</parameter>\n</function>\n</tool_call>", .function_tag, "</parameter>\n</function>\n</tool_call>");
    try expectWriteFile("<tool_call>write_file<arg_key>content</arg_key><arg_value></arg_value></arg_value></tool_call>", .arg_key, "</arg_value>");
    try expectWriteFile("<tool_call>write_file<arg_key>content</arg_key><arg_value></tool_call></arg_value></tool_call>", .arg_key, "</tool_call>");
    try expectWriteFile("<tool_call>write_file<arg_key>content</arg_key><arg_value><tool_call>get<arg_key>a</arg_key><arg_value>b</arg_value></tool_call></arg_value></tool_call>", .arg_key, "<tool_call>get<arg_key>a</arg_key><arg_value>b</arg_value></tool_call>");
    try expectWriteFile("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write_file\">\n<｜DSML｜ parameter name=\"content\" string=\"true\"></｜DSML｜ parameter></｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>", .dsml, "</｜DSML｜ parameter>");
    // A GLM key after a value that spelled the call's close is still read.
    const allocator = testing.allocator;
    const calls = (try parseToolCallsAs(.text, allocator, "<tool_call>write_file<arg_key>content</arg_key><arg_value></tool_call></arg_value><arg_key>path</arg_key><arg_value>a.txt</arg_value></tool_call>", .arg_key)).?;
    defer tool_syntax.freeParsedCalls(calls);
    try testing.expectEqualStrings("{\"content\":\"</tool_call>\",\"path\":\"a.txt\"}", calls[0].arguments);
}

test "parseToolCalls: a name that spans a line or holds a tag is dropped, never shipped" {
    // With no served dialect the arg_key family is read first and takes a Qwen call whose value spells `<arg_key>`
    // for a GLM call named by the text up to it; that name is markup, so the generic scan reads the real call.
    try expectWriteFile("<tool_call>\n<function=write_file>\n<parameter=content>\n<arg_key>k</arg_key>\n</parameter>\n</function>\n</tool_call>", null, "<arg_key>k</arg_key>");
}

test "parseToolCalls function tag: a parameter value is the string the model wrote, whatever it spells" {
    // The chokepoint types it from the schema; a string param keeps `1.0`, `3.10`, `null` and ` 7 ` byte for byte.
    const allocator = testing.allocator;
    const spellings = [_][]const u8{ "Infinity", "nan", "+1", "0755", ".5", "5.", "1.5", "1.0", "3.10", "-2", "3e5", "1e5", "0", "-0", "12345678901234567890", "true", "null", " 7 " };
    for (spellings) |spelling| {
        const raw = try std.mem.concat(allocator, u8, &.{
            "<tool_call>\n<function=edit>\n<parameter=mode>\n", spelling, "\n</parameter>\n</function>\n</tool_call>",
        });
        defer allocator.free(raw);
        const calls = (try parseToolCalls(allocator, raw)) orelse return error.NoToolCall;
        defer tool_syntax.freeParsedCalls(calls);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings(spelling, parsed.value.object.get("mode").?.string);
    }
}

fn expectContentValue(raw: []const u8, dialect: ?Dialect, want: []const u8) !void {
    const a = testing.allocator;
    const calls = (try parseToolCallsAs(.text, a, raw, dialect)) orelse return error.TestUnexpectedResult;
    defer {
        for (calls) |c| {
            a.free(c.name);
            a.free(c.arguments);
        }
        a.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings(want, parsed.value.object.get("content").?.string);
}

test "a Hy4 value that spells the wrapper's close ships it byte for byte" {
    try expectContentValue(
        "<tool_calls:opensource><tool_call:opensource>write_file<arg_key:opensource>content</arg_key:opensource><arg_value:opensource>a </tool_calls:opensource> b</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
        .arg_key,
        "a </tool_calls:opensource> b",
    );
}

test "a Hy4 value that spells a call's close or tags in the :opensource spelling ships them byte for byte" {
    try expectContentValue(
        "<tool_calls:opensource><tool_call:opensource>write_file<arg_key:opensource>content</arg_key:opensource><arg_value:opensource>print('</tool_call:opensource>')</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
        .arg_key,
        "print('</tool_call:opensource>')",
    );
    try expectContentValue(
        "<tool_calls:opensource><tool_call:opensource>write_file<arg_key:opensource>content</arg_key:opensource><arg_value:opensource><tool_call:opensource>x<arg_key:opensource>k</arg_key:opensource><arg_value:opensource>v</arg_value:opensource></tool_call:opensource></arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
        .arg_key,
        "<tool_call:opensource>x<arg_key:opensource>k</arg_key:opensource><arg_value:opensource>v</arg_value:opensource></tool_call:opensource>",
    );
}

test "a Hermes parameter value that spells Hy4 tags ships them byte for byte" {
    try expectContentValue(
        "<tool_call>\n<function=write_file>\n<parameter=content>\nx <tool_calls:opensource><tool_call:opensource> y </tool_call:opensource></tool_calls:opensource>\n</parameter>\n</function>\n</tool_call>",
        .function_tag,
        "x <tool_calls:opensource><tool_call:opensource> y </tool_call:opensource></tool_calls:opensource>",
    );
}

test "a Hermes value that spells a special-token call opener ships it byte for byte" {
    try expectContentValue(
        "<tool_call><function=write_file><parameter=content>x <tool_call><|im_start|>function=y> z</parameter></function></tool_call>",
        .function_tag,
        "x <tool_call><|im_start|>function=y> z",
    );
    try expectContentValue(
        "<tool_call>write_file<arg_key>content</arg_key><arg_value>x <tool_call><|im_start|>function=y> z</arg_value></tool_call>",
        .arg_key,
        "x <tool_call><|im_start|>function=y> z",
    );
}

test "a Hy4 wrapper around plain tags, and the call after a spelling value, read as the model wrote them" {
    try expectContentValue(
        "<tool_calls:opensource><tool_call>write_file<arg_key>content</arg_key><arg_value>a </tool_calls:opensource> b</arg_value></tool_call></tool_calls:opensource>",
        .arg_key,
        "a </tool_calls:opensource> b",
    );
    const a = testing.allocator;
    const calls = (try parseToolCallsAs(.text, a, "<tool_calls:opensource><tool_call:opensource>f<arg_key:opensource>k</arg_key:opensource><arg_value:opensource></tool_calls:opensource></arg_value:opensource></tool_call:opensource><tool_call:opensource>g<arg_key:opensource>k</arg_key:opensource><arg_value:opensource>v</arg_value:opensource></tool_call:opensource></tool_calls:opensource>", .arg_key)) orelse return error.TestUnexpectedResult;
    defer {
        for (calls) |c| {
            a.free(c.name);
            a.free(c.arguments);
        }
        a.free(calls);
    }
    try testing.expectEqual(@as(usize, 2), calls.len);
    try testing.expectEqualStrings("{\"k\":\"</tool_calls:opensource>\"}", calls[0].arguments);
    try testing.expectEqualStrings("g", calls[1].name);
    try testing.expectEqualStrings("{\"k\":\"v\"}", calls[1].arguments);
}

test "two Hermes calls that spell a special-token opener are both read as calls" {
    const a = testing.allocator;
    const raw = "<tool_call><|im_start|>function=f>\n<parameter=k>\n1\n</parameter>\n</function>\n</tool_call>\n<tool_call><|im_start|>function=g>\n<parameter=k>\n2\n</parameter>\n</function>\n</tool_call>";
    const calls = (try parseToolCallsAs(.text, a, raw, .function_tag)) orelse return error.TestUnexpectedResult;
    defer {
        for (calls) |c| {
            a.free(c.name);
            a.free(c.arguments);
        }
        a.free(calls);
    }
    try testing.expectEqual(@as(usize, 2), calls.len);
    try testing.expectEqualStrings("f", calls[0].name);
    try testing.expectEqualStrings("g", calls[1].name);
}

test "parseToolCallsOpen: open_bare never carries an injected tag lead" {
    const a = testing.allocator;
    var open: ?[]u8 = null;
    defer if (open) |n| a.free(n);
    const raw = "{\"name\":\"<tool_call>read_file\",\"arguments\":{\"path\":\"a";
    const calls = try parseToolCallsOpen(.call_token, a, raw, null, &open);
    try testing.expect(calls == null);
    const name = open orelse return error.MissingOpenBare;
    try testing.expectEqualStrings("<tool_call>read_file", name);
}
