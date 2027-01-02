//! Top-level multi-dialect tool-call scan loop and dialect dispatch.
//! Rank 5 in the `chat-parse-layer` DAG (may import L0..L2, `json_repair` Rank 3, and `xml_hermes` Rank 4).
const std = @import("std");
const reply_tags = @import("../reply_tags.zig");
const tool_syntax = @import("../tool_syntax.zig");
const tool_reading = @import("../tool_reading.zig");
const json_repair = @import("json_repair.zig");
const xml_hermes = @import("xml_hermes.zig");
const Dialect = tool_syntax.Dialect;
const ParsedToolCall = tool_syntax.ParsedToolCall;
const jsonIsValidObject = tool_syntax.jsonIsValidObject;
const balancedJsonArray = json_repair.balancedJsonArray;
const balancedJsonObject = tool_syntax.balancedJsonObject;
const BARE_INVOKE = tool_syntax.BARE_INVOKE;
const hermesParamSpanEnclosing = tool_syntax.hermesParamSpanEnclosing;
const JsonCloserCursor = tool_syntax.JsonCloserCursor;
const NoteSink = json_repair.NoteSink;
const truncatedJsonCallName = json_repair.truncatedJsonCallName;
const unwrapDoubleBraces = json_repair.unwrapDoubleBraces;
const tryParseJsonToolCall = json_repair.tryParseJsonToolCall;
const parseAttributeToolCall = json_repair.parseAttributeToolCall;
const appendBareJsonCalls = json_repair.appendBareJsonCalls;
const looseRepairToolCallJson = json_repair.looseRepairToolCallJson;
const opensourceTagRepair = xml_hermes.opensourceTagRepair;
const hermesSpecialOpenerRepair = xml_hermes.hermesSpecialOpenerRepair;
const stripParametersWrapper = xml_hermes.stripParametersWrapper;
const parseSelfClosingToolTag = xml_hermes.parseSelfClosingToolTag;
const parseXmlElementTagToolCall = xml_hermes.parseXmlElementTagToolCall;
const parseDsmlToolCalls = xml_hermes.parseDsmlToolCalls;
const parseInvokeToolCalls = xml_hermes.parseInvokeToolCalls;
const parseArgKeyToolCalls = xml_hermes.parseArgKeyToolCalls;
const parseXmlElementToolCall = xml_hermes.parseXmlElementToolCall;
const parseHermesToolCall = xml_hermes.parseHermesToolCall;
const parseHermesToolCallSpan = xml_hermes.parseHermesToolCallSpan;

/// `parseToolCallsAs`, and `open_bare`: the tool a bare unmarked JSON call names when the generation left it open (the
/// name is whole, the object or its array element never closed), owned by the caller. Bare JSON is read only when no
/// marked call is, so a marked call's text never sets it.
pub fn parseToolCallsOpen(reading: reply_tags.Reading, allocator: std.mem.Allocator, text: []const u8, dialect: ?Dialect, open_bare: *?[]u8, sink: NoteSink) !?[]ParsedToolCall {
    const calls = try parseToolCallsLead(reading, allocator, text, dialect, open_bare, sink);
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

/// Appends an owned `ParsedToolCall` to `list`, freeing `tc.name` and `tc.arguments` on OOM.
fn appendOwnedCall(allocator: std.mem.Allocator, list: *std.ArrayList(ParsedToolCall), tc: ParsedToolCall) !void {
    list.append(allocator, tc) catch |err| {
        allocator.free(tc.name);
        allocator.free(tc.arguments);
        return err;
    };
}

/// Whether `s` begins a JSON object with a quoted key (`{` + optional whitespace + `"`),
/// matching `tool_reading.genericToolTagReadsAsCall` so empty `<tool name="X">`, `<tool name="X">{`,
/// and prose mentions never fabricate a synthetic `{}` call.
fn startsJsonObjectKey(s: []const u8) bool {
    return std.mem.startsWith(u8, s, "{") and
        std.mem.startsWith(u8, std.mem.trimStart(u8, s[1..], " \t\n\r"), "\"");
}

fn bareJsonEncloses(text: []const u8, target_pos: usize) bool {
    var prefix = std.mem.trimStart(u8, text[0..target_pos], " \t\n\r");
    if (std.mem.startsWith(u8, prefix, "```")) {
        if (std.mem.indexOfScalar(u8, prefix, '\n')) |nl| prefix = prefix[nl + 1 ..];
    }
    const start = target_pos - prefix.len;
    var pos: usize = 0;
    while (pos < prefix.len) {
        const rel = std.mem.indexOfAnyPos(u8, prefix, pos, "[{") orelse break;
        const at = start + rel;
        const body = if (prefix[rel] == '[') balancedJsonArray(text[at..]) else balancedJsonObject(text[at..]);
        if (body) |b| {
            if (at + b.len > target_pos) return true;
            pos = rel + b.len;
        } else {
            pos = rel + 1;
        }
    }
    return false;
}

fn parseToolCallsLead(reply_reading: reply_tags.Reading, allocator: std.mem.Allocator, reply_text: []const u8, dialect: ?Dialect, open_bare: *?[]u8, sink: NoteSink) !?[]ParsedToolCall {
    // The parsers know no lead: a token opener is read bare, and one plain pieces spell is hidden from them.
    const bare = if (reply_reading == .call_token) try reply_tags.tokenOpenersAsText(allocator, reply_text) else null;
    defer if (bare) |b| allocator.free(b);
    const text = bare orelse reply_text;
    const reading: reply_tags.Reading = if (reply_reading == .call_token) .token else reply_reading;
    // Strip leading thinking block, matching the closer to the opener family.
    var effective_text = tool_reading.stripLeadingThought(reading, text);

    const opensource_fixed = try opensourceTagRepair(reading, allocator, effective_text);
    defer if (opensource_fixed) |r| allocator.free(r);
    if (opensource_fixed) |r| effective_text = r;

    const special_fixed = try hermesSpecialOpenerRepair(reading, allocator, effective_text);
    defer if (special_fixed) |r| allocator.free(r);
    if (special_fixed) |r| effective_text = r;

    var calls = std.ArrayList(ParsedToolCall).empty;
    var owned_open_bare = false;
    errdefer {
        for (calls.items) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        calls.deinit(allocator);
        if (owned_open_bare) {
            if (open_bare.*) |name| {
                allocator.free(name);
                open_bare.* = null;
            }
        }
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
    if (dialect != .function_tag) try parseTaggedFamilies(reading, allocator, effective_text, &calls, dialect, sink);
    var saw_non_hermes_tool_body = false;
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
        // Only a function or JSON body in a native wrapper is explicit for function_tag.
        const before = calls.items.len;
        var fallback = true;
        defer if (dialect != null and fallback) {
            for (calls.items[before..]) |*tc| tc.inferred = true;
        };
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
                    fallback = dialect != .function_tag or !(std.mem.eql(u8, suf, "_call") or std.mem.eql(u8, suf, "_calls"));
                    break;
                }
            }
            if (!matched) {
                const origin = after_tool - "<tool".len;
                if (try parseXmlElementTagToolCall(allocator, effective_text[origin..])) |etc| {
                    try appendOwnedCall(allocator, &calls, etc.call);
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
            fallback = true;
            const name_owned = try allocator.dupe(u8, sc.name);
            errdefer allocator.free(name_owned);
            const args_owned = try allocator.dupe(u8, sc.arguments);
            errdefer allocator.free(args_owned);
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
                const ch = effective_text[i];
                if (ch == '"' or ch == '\'') {
                    const val_start = i + 1;
                    const val_end_rel = std.mem.indexOfScalar(u8, effective_text[val_start..limit], ch) orelse {
                        i = limit;
                        break;
                    };
                    i = val_start + val_end_rel;
                    continue;
                }
                if (ch != 'n' or attr_name != null) continue;
                const at_attr_boundary = i > after_tool and switch (effective_text[i - 1]) {
                    ' ', '\t', '\n', '\r', '"', '\'' => true,
                    else => false,
                };
                if (!at_attr_boundary) continue;
                if (i + 5 >= limit) continue;
                if (!std.mem.eql(u8, effective_text[i .. i + 5], "name=")) continue;
                const q_pos = i + 5;
                const quote = effective_text[q_pos];
                if (quote != '"' and quote != '\'') continue;
                const val_start = q_pos + 1;
                const val_end_rel = std.mem.indexOfScalar(u8, effective_text[val_start..limit], quote) orelse {
                    i = limit;
                    break;
                };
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
            var json_cursor = JsonCloserCursor.init(hay);
            var exact_buf: [40]u8 = undefined;
            if (open_name.len + 3 <= exact_buf.len) {
                const exact = std.fmt.bufPrint(&exact_buf, "</{s}>", .{open_name}) catch unreachable;
                var from: usize = 0;
                while (std.mem.indexOfPos(u8, hay, from, exact)) |found| {
                    // A `<parameter=…>` value or a JSON string may spell the wrapper's own close.
                    if (json_cursor.is_json) {
                        if (json_cursor.stringEndAt(hay, found)) |past| {
                            from = @min(past, hay.len);
                            continue;
                        }
                    } else if (hermesParamSpanEnclosing(hay, found)) |past| {
                        from = past;
                        continue;
                    }
                    close_rel = found;
                    close_len = exact.len;
                    break;
                }
            }
            if (close_rel == null) {
                if (json_cursor.is_json) json_cursor.reset();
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
                        if (json_cursor.is_json) {
                            if (json_cursor.stringEndAt(hay, open_at)) |past| {
                                cpos = @min(past, hay.len);
                                continue;
                            }
                        } else if (hermesParamSpanEnclosing(hay, open_at)) |past| {
                            cpos = past;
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
            // Function-tag form first only when the trimmed body actually opens with `<function=` (never on a substring
            // inside a JSON string argument or an attribute-named `<tool_call name=...>` body).
            const trimmed_tail = std.mem.trimStart(u8, effective_text[content_start..], " \t\r\n");
            var truncated_json_tail = trimmed_tail;
            if (std.mem.startsWith(u8, truncated_json_tail, "<parameters>")) {
                truncated_json_tail = std.mem.trimStart(u8, truncated_json_tail["<parameters>".len..], " \t\r\n");
            } else if (std.mem.startsWith(u8, truncated_json_tail, "```")) {
                if (std.mem.indexOfScalar(u8, truncated_json_tail, '\n')) |nl| {
                    truncated_json_tail = std.mem.trimStart(u8, truncated_json_tail[nl + 1 ..], " \t\r\n");
                }
            }
            const truncated_fn_tag = attr_name == null and std.mem.startsWith(u8, trimmed_tail, "<function=");
            if (attr_name != null or std.mem.startsWith(u8, truncated_json_tail, "{") or std.mem.startsWith(u8, trimmed_tail, "<tool_name>")) {
                saw_non_hermes_tool_body = true;
            }
            const truncated_json: ?[]const u8 = if (truncated_fn_tag) null else balancedJsonObject(truncated_json_tail);
            if (truncated_json) |json_body| {
                const json_off = @intFromPtr(json_body.ptr) - @intFromPtr(effective_text[content_start..].ptr);
                const advance_to = content_start + json_off + json_body.len;
                // Attribute shape takes precedence so legitimate `"name"` parameters are not stolen by flat-shape recovery.
                if (attr_name) |an| {
                    if (parseAttributeToolCall(allocator, an, json_body, sink)) |tc| {
                        fallback = true;
                        try appendOwnedCall(allocator, &calls, tc);
                        search_pos = advance_to;
                        continue;
                    }
                } else if (tryParseJsonToolCall(allocator, json_body, sink)) |tc| {
                    // Hermes shape (top-level "name" + "arguments"): use as-is.
                    try appendOwnedCall(allocator, &calls, tc);
                    search_pos = advance_to;
                    continue;
                }
            } else if (!truncated_fn_tag and attr_name == null and std.mem.startsWith(u8, truncated_json_tail, "{")) {
                // Missing opening quote on `arguments"`/`parameters"` flips quote parity so both
                // closer scanning and `balancedJsonObject` think `</tool_call>` sits inside an
                // unclosed string. Inject the missing quote and snap the balanced object without
                // loosening `JsonCloserCursor` on embedded `}}` inside real JSON strings.
                if (json_repair.repairUnquotedArgsKey(allocator, truncated_json_tail)) |repaired| {
                    defer allocator.free(repaired);
                    if (balancedJsonObject(repaired)) |json_body| {
                        if (tryParseJsonToolCall(allocator, json_body, sink)) |tc| {
                            const tail_off = @intFromPtr(truncated_json_tail.ptr) - @intFromPtr(effective_text[content_start..].ptr);
                            const orig_len = @min(truncated_json_tail.len, json_body.len -| 1);
                            try appendOwnedCall(allocator, &calls, tc);
                            search_pos = content_start + tail_off + orig_len;
                            continue;
                        }
                    }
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
            if (truncated_fn_tag) {
                if (parseHermesToolCall(allocator, effective_text[content_start..])) |tc| {
                    try appendOwnedCall(allocator, &calls, tc);
                    search_pos = effective_text.len;
                    continue;
                }
            }
            if (parseXmlElementToolCall(allocator, effective_text[content_start..])) |tc| {
                fallback = true;
                try appendOwnedCall(allocator, &calls, tc);
                search_pos = effective_text.len;
                continue;
            }
            // Attribute shape (`<tool_call name="X">{...` cut off mid-body) takes
            // precedence so a legitimate `"name"` parameter is never stolen as the tool name.
            // Otherwise, JSON dialect cut off INSIDE the object (EOS mid-string on a
            // large edit): nothing balances, but a top-level `"name"` key is still the tool.
            // NAME + `{}`, never a fragment.
            if (attr_name) |an| {
                if (an.len > 0 and startsJsonObjectKey(truncated_json_tail)) {
                    fallback = true;
                    const name_owned = try allocator.dupe(u8, an);
                    errdefer allocator.free(name_owned);
                    const args_owned = try allocator.dupe(u8, "{}");
                    errdefer allocator.free(args_owned);
                    try calls.append(allocator, .{ .name = name_owned, .arguments = args_owned });
                    search_pos = effective_text.len;
                    continue;
                }
            } else if (try truncatedJsonCallName(allocator, truncated_json_tail)) |name_owned| {
                errdefer allocator.free(name_owned);
                const args_owned = try allocator.dupe(u8, "{}");
                errdefer allocator.free(args_owned);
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
        if (attr_name != null or std.mem.startsWith(u8, unwrapped, "{") or std.mem.startsWith(u8, content, "<tool_name>")) {
            saw_non_hermes_tool_body = true;
        }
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
        // 0. Function-tag form FIRST only when the body actually starts with
        // `<function=` and has no `name=` attribute. The dialect qwen 3.5/3.6's
        // own template mandates rides inside the SAME `<tool_call>` wrapper the
        // JSON form uses, and a `<parameter=…>` VALUE is arbitrary bytes — a
        // written package.json made `balancedJsonObject` snap the FILE CONTENT,
        // whose "name" key then became the tool name (live 2026-08-12: pi
        // answered "Tool voxel-pagoda-garden not found" and the model looped on
        // it). Checking `startsWith` (never `indexOf`) prevents a JSON string
        // argument containing `<function=…>` from hijacking the call.
        if (attr_name == null and std.mem.startsWith(u8, content, "<function=")) {
            if (parseHermesToolCall(allocator, content)) |tc| {
                try appendOwnedCall(allocator, &calls, tc);
                parsed_ok = true;
            }
        }
        if (!parsed_ok) {
            if (attr_name) |an| {
                if (parseAttributeToolCall(allocator, an, balanced, sink)) |tc| {
                    fallback = true;
                    try appendOwnedCall(allocator, &calls, tc);
                    parsed_ok = true;
                }
            } else if (tryParseJsonToolCall(allocator, balanced, sink)) |tc| {
                try appendOwnedCall(allocator, &calls, tc);
                parsed_ok = true;
            }
        }
        if (!parsed_ok) {
            if (parseXmlElementToolCall(allocator, content)) |tc| {
                fallback = true;
                try appendOwnedCall(allocator, &calls, tc);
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

    if (dialect == .function_tag and calls.items.len == 0) try parseTaggedFamilies(reading, allocator, effective_text, &calls, dialect, sink);

    // A bare JSON call can quote a complete Hermes example in its arguments.
    const first_fn = if (calls.items.len == 0 and !saw_non_hermes_tool_body)
        std.mem.indexOf(u8, effective_text, "<function=")
    else
        null;
    const json_first = if (first_fn) |at| bareJsonEncloses(effective_text, at) else false;
    const early_open = if (json_first) try appendBareJsonCalls(allocator, effective_text, &calls, sink) else null;
    const parsed_json = json_first and calls.items.len != 0;

    // Bare Hermes function tag with NO <tool_call> wrapper. The outer scan
    // triggers on the substring `<tool`, which a lone `<function=…></function>`
    // (even with a trailing `</tool_call>`, since that is `</too…`, not `<tool`)
    // never provides — so a model that drops the OPENING <tool_call> would leak
    // the whole call as visible text. Only fire when a `<function=` opener AND a
    // `<parameter=` are both present, so prose that merely mentions the tag can't
    // false-fire (parseHermesToolCall needs a real parameter to recover args).
    if (calls.items.len == 0 and first_fn != null and std.mem.indexOf(u8, effective_text, "<parameter=") != null) {
        var bare_pos = first_fn.?;
        while (std.mem.indexOfPos(u8, effective_text, bare_pos, "<function=")) |fn_at| {
            const tail = effective_text[fn_at..];
            if (calls.items.len > 0 and
                std.mem.indexOf(u8, tail, "<parameter=") == null and
                std.mem.indexOf(u8, tail, "</function>") == null)
            {
                break;
            }
            if (parseHermesToolCallSpan(allocator, tail)) |res| {
                var call = res.call;
                if (dialect != null and dialect != .function_tag) call.inferred = true;
                try appendOwnedCall(allocator, &calls, call);
                bare_pos = fn_at + res.consumed;
            } else {
                bare_pos = fn_at + "<function=".len;
            }
        }
    }

    // Inferred `<invoke>` runs last among the tag families: a native call can carry
    // invoke-shaped text inside a value.
    if (calls.items.len == 0) try parseInvokeToolCalls(allocator, effective_text, &calls, BARE_INVOKE);

    // If no <tool_call> tags, try to find raw JSON tool call(s).
    if (parsed_json or calls.items.len == 0) {
        const open = if (json_first) early_open else try appendBareJsonCalls(allocator, effective_text, &calls, sink);
        if (open) |tail| {
            open_bare.* = try truncatedJsonCallName(allocator, tail);
            owned_open_bare = open_bare.* != null;
        }
        // Everything appended in this block was inferred from BARE JSON — no
        // tag syntax anywhere. Mark provenance so the request chokepoint
        // (server.parseToolCallsForRequest → filterInferredBySchema) can
        // validate the name against the declared tools: the first balanced
        // {"name": …} object in truncated prose/code is routinely a DATA
        // record, not a call (the George Washington class).
        for (calls.items) |*tc| {
            tc.inferred = true;
            tc.bare_json = true;
        }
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
        // Deduplicate duplicate keys (RFC 8259 last-wins) via `parseArgs` before attempting
        // loose repair or `{}` fallback so stringified `arguments`, self-closing tags, and
        // `<tool_write>` never lose arguments on duplicate fields.
        if (tool_syntax.parseArgs(allocator, tc.arguments)) |parsed| {
            defer parsed.deinit();
            if (parsed.value == .object) {
                if (std.json.Stringify.valueAlloc(allocator, parsed.value, .{})) |deduped| {
                    if (jsonIsValidObject(allocator, deduped)) {
                        allocator.free(tc.arguments);
                        tc.arguments = deduped;
                        continue;
                    }
                    allocator.free(deduped);
                } else |_| {}
            }
        } else |_| {}
        if (looseRepairToolCallJson(allocator, tc.arguments)) |repaired| {
            if (jsonIsValidObject(allocator, repaired)) {
                allocator.free(tc.arguments);
                tc.arguments = repaired;
                continue;
            }
            if (tool_syntax.parseArgs(allocator, repaired)) |parsed| {
                defer parsed.deinit();
                if (parsed.value == .object) {
                    if (std.json.Stringify.valueAlloc(allocator, parsed.value, .{})) |deduped| {
                        if (jsonIsValidObject(allocator, deduped)) {
                            allocator.free(repaired);
                            allocator.free(tc.arguments);
                            tc.arguments = deduped;
                            continue;
                        }
                        allocator.free(deduped);
                    } else |_| {}
                }
            } else |_| {}
            allocator.free(repaired);
        }
        sink.on_unrepairable_args(tc.name);
        const empty = try allocator.dupe(u8, "{}");
        allocator.free(tc.arguments);
        tc.arguments = empty;
    }

    return try calls.toOwnedSlice(allocator);
}

/// Drops the calls whose name is not `isToolName`, in place.
fn dropUnnamedCalls(allocator: std.mem.Allocator, calls: *std.ArrayList(ParsedToolCall)) void {
    var named: usize = 0;
    for (calls.items) |tc| {
        if (!json_repair.isToolName(tc.name)) {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
            continue;
        }
        calls.items[named] = tc;
        named += 1;
    }
    calls.items.len = named;
}

const TaggedFamily = enum { dsml, arg_key, mistral };

/// Parse Mistral 5 Tekken v15 tool calls:
///   `[TOOL_CALLS]NAME([CALL_ID]ID)?[ARGS]{...}` or `[TOOL_CALLS][{...}, ...]`
/// Parallel calls appear back-to-back with no closing delimiter after the balanced JSON object.
fn parseMistralToolCalls(allocator: std.mem.Allocator, masked: []const u8, text: []const u8, calls: *std.ArrayList(ParsedToolCall), sink: NoteSink) !void {
    // Mask foreign calls during marker discovery, but their tags can be literal array string content.
    std.debug.assert(masked.len == text.len);
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, masked, pos, tool_syntax.MISTRAL_CALL_OPEN)) |at| {
        const span = tool_syntax.mistralCallSpan(masked, at) orelse {
            pos = at + tool_syntax.MISTRAL_CALL_OPEN.len;
            const after = std.mem.trimStart(u8, text[pos..], " \t\r\n");
            if (after.len > 0 and after[0] == '[') {
                if (balancedJsonArray(after)) |arr_body| {
                    if (try json_repair.appendJsonToolCallArray(allocator, arr_body, calls, sink) != .not_json_array) {
                        pos = (@intFromPtr(arr_body.ptr) - @intFromPtr(text.ptr)) + arr_body.len;
                    }
                } else if (json_repair.jsonValueOpenAtEnd(after)) {
                    _ = try json_repair.appendCompleteArrayElements(allocator, after, calls, sink);
                    return;
                }
            }
            continue;
        };
        const end = span.end orelse {
            pos = @max(span.args_start, at + tool_syntax.MISTRAL_CALL_OPEN.len);
            continue;
        };
        const name_copy = try allocator.dupe(u8, span.name);
        errdefer allocator.free(name_copy);
        const args_copy = try allocator.dupe(u8, text[span.args_start..end]);
        errdefer allocator.free(args_copy);
        try calls.append(allocator, .{ .name = name_copy, .arguments = args_copy });
        pos = end;
    }
}

/// DeepSeek's DSML, GLM's arg_key, and Mistral 5's `[TOOL_CALLS]` calls, each family's calls kept only under a valid
/// name. A served dialect's family is read first and the others only when it found no call (marked `inferred` so schema
/// name filtering protects prose); with no dialect all three are read, DSML first.
fn parseTaggedFamilies(reading: reply_tags.Reading, allocator: std.mem.Allocator, text: []const u8, calls: *std.ArrayList(ParsedToolCall), dialect: ?Dialect, sink: NoteSink) !void {
    const order: [3]TaggedFamily = switch (dialect orelse .dsml) {
        .mistral => .{ .mistral, .dsml, .arg_key },
        .arg_key => .{ .arg_key, .dsml, .mistral },
        .dsml, .function_tag => .{ .dsml, .arg_key, .mistral },
    };
    for (order) |fam| {
        if (dialect != null and calls.items.len > 0) return;
        if (fam == .mistral and std.mem.indexOf(u8, text, tool_syntax.MISTRAL_CALL_OPEN) == null) continue;
        const start = calls.items.len;
        const keep: *const fn ([]const u8, tool_reading.Call) bool = switch (fam) {
            .dsml => tool_reading.isDsmlCall,
            .arg_key => tool_reading.isArgKeyCall,
            .mistral => tool_reading.isMistralCall,
        };
        // A family reads only its own calls: another family's markup in a value is payload.
        const own = try tool_reading.maskedExcept(reading, allocator, text, keep);
        defer if (own) |o| allocator.free(o);
        switch (fam) {
            .dsml => try parseDsmlToolCalls(allocator, own orelse text, calls),
            .arg_key => try parseArgKeyToolCalls(allocator, own orelse text, calls),
            .mistral => try parseMistralToolCalls(allocator, own orelse text, text, calls, sink),
        }
        if (dialect) |d| {
            const is_served = switch (fam) {
                .dsml => d == .dsml,
                .arg_key => d == .arg_key,
                .mistral => d == .mistral,
            };
            if (!is_served) for (calls.items[start..]) |*tc| {
                tc.inferred = true;
            };
        }
        dropUnnamedCalls(allocator, calls);
    }
}
