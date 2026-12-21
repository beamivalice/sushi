//! Mistral 5 chat framing. The pinned template keeps protocol tokens separate
//! from message bytes when Sushi renders spans for the tokenizer.
const std = @import("std");
const eff = @import("../effort.zig");
const chat = @import("../chat.zig");
const tpl = @import("../template/template.zig");
const tool_syntax = @import("../tool_syntax.zig");
const expectError = @import("../test_expect.zig").expectError;
const testing = std.testing;

pub const model_types = [_][]const u8{ "mistral5", "mistral_large5" };
pub const fixtures = @import("mistral5_fixtures.zig");
pub const default_effort: eff.Effort = .high;
pub const think_off_refusal = "Mistral 5 supports low, high and max reasoning effort. Thinking cannot be disabled.";
pub const effort: eff.Offer = .{ .table = eff.makeSpec("mistral5", "Mistral 5", &.{ .low, .high, .max }, &.{}, false, .{ .default = .high, .rows = .{
    .{ .offered = false },
    .{ .offered = true, .sends = .{ .word = .low } },
    .{ .offered = false },
    .{ .offered = true, .sends = .{ .word = .high } },
    .{ .offered = false },
    .{ .offered = true, .sends = .{ .word = .max } },
} }) };
pub const think_open = "[THINK]";
pub const think_close = "[/THINK]";
pub const call_opener = "[TOOL_CALLS]";
pub const call_id = "[CALL_ID]";
pub const args_opener = "[ARGS]";
pub const sampling_defaults = .{ .temperature = 1.0, .top_p = 1.0, .min_p = 0.005 };

pub fn samplingDefaults(config: anytype) void {
    if (config.gen_temperature == null) config.gen_temperature = sampling_defaults.temperature;
    if (config.gen_top_p == null) config.gen_top_p = sampling_defaults.top_p;
    if (@hasField(@TypeOf(config.*), "gen_min_p") and config.gen_min_p == null) config.gen_min_p = sampling_defaults.min_p;
}

/// Images reach the template as typed parts, so it places `[IMG]` the way mistral_common does.
pub const pin: @import("../arch/chat.zig").Pin = .{ .template = release_template };

/// mistral_common's v15 encoding (`tests/dump_mistral5_template.py`): consecutive user or assistant turns render as
/// one, their texts joined by a blank line; a user turn of one text and then one image puts the image first; tools
/// render as mistral_common's `Tool` dump and call arguments as `json.dumps`.
pub const release_template =
    \\<s>
    \\{%- set level = reasoning_effort | default('high', true) -%}
    \\{%- if level not in ['low','high','max'] -%}{{ raise_exception('Unsupported Mistral reasoning effort') }}{%- endif -%}
    \\{%- set ns = namespace(first=true, start=0, pending=false, sep=false, images=0, before=false, after=false) -%}
    \\{%- for m in messages -%}
    \\  {%- if loop.first or loop.previtem.role != m.role -%}{%- set ns.start = loop.index0 -%}{%- endif -%}
    \\  {%- set closes = loop.last or loop.nextitem.role != m.role -%}
    \\  {%- if m.role != 'system' and ns.first -%}
    \\    {%- if tools is defined and tools -%}
    \\      [AVAILABLE_TOOLS][
    \\      {%- for t in tools -%}
    \\        {%- set f = t.function -%}
    \\        {{- ', ' if not loop.first -}}
    \\        {"type": "function", "function": {"name": {{ f.name | tojson(ensure_ascii=false) }}, "description": {{ (f.description or '') | tojson(ensure_ascii=false) }}, "parameters": {{ (f.parameters if f.parameters is defined and f.parameters is not none else {}) | tojson(ensure_ascii=false) }}}}
    \\      {%- endfor -%}
    \\      ][/AVAILABLE_TOOLS]
    \\    {%- endif -%}
    \\    [MODEL_SETTINGS]{"reasoning_effort": "{{ level }}"}[/MODEL_SETTINGS]
    \\    {%- set ns.first = false -%}
    \\  {%- endif -%}
    \\  {%- if m.role == 'system' -%}
    \\    [SYSTEM_PROMPT]
    \\    {%- for p in ([m.content] if m.content is string else (m.content or [])) -%}
    \\      {%- if p is string -%}{{ p }}{%- elif p.type == 'text' -%}{{ p.text }}{%- else -%}{{ raise_exception('A Mistral system message holds only text') }}{%- endif -%}
    \\    {%- endfor -%}
    \\    [/SYSTEM_PROMPT]
    \\  {%- elif m.role == 'tool' -%}
    \\    [TOOL_RESULTS]
    \\    {%- for p in ([m.content] if m.content is string else (m.content or [])) -%}
    \\      {%- if p is string -%}{{ p }}{%- elif p.type == 'text' -%}{{ p.text }}{%- elif p.type in ['image', 'image_url'] -%}[IMG]{%- else -%}{{ raise_exception('A Mistral tool message holds only text and images') }}{%- endif -%}
    \\    {%- endfor -%}
    \\    [/TOOL_RESULTS]
    \\  {%- elif m.role == 'user' -%}
    \\    {%- if closes -%}
    \\      {%- set ns.images = 0 -%}{%- set ns.before = false -%}{%- set ns.after = false -%}
    \\      {%- for g in messages[ns.start:loop.index0 + 1] -%}
    \\        {%- for p in ([g.content] if g.content is string else (g.content or [])) -%}
    \\          {%- set piece = p if p is string else (p.text if p.type == 'text' else none) -%}
    \\          {%- if piece is none -%}
    \\            {%- if p.type not in ['image', 'image_url'] -%}{{ raise_exception('A Mistral user message holds only text and images') }}{%- endif -%}
    \\            {%- set ns.images = ns.images + 1 -%}
    \\          {%- elif piece -%}
    \\            {%- if ns.images -%}{%- set ns.after = true -%}{%- else -%}{%- set ns.before = true -%}{%- endif -%}
    \\          {%- endif -%}
    \\        {%- endfor -%}
    \\      {%- endfor -%}
    \\      {%- set image_first = ns.images == 1 and ns.before and not ns.after -%}
    \\      [INST]
    \\      {%- if image_first -%}[IMG]{%- endif -%}
    \\      {%- set ns.pending = false -%}
    \\      {%- for g in messages[ns.start:loop.index0 + 1] -%}
    \\        {%- set ns.sep = ns.pending -%}
    \\        {%- for p in ([g.content] if g.content is string else (g.content or [])) -%}
    \\          {%- set piece = p if p is string else (p.text if p.type == 'text' else none) -%}
    \\          {%- if piece is none -%}
    \\            {%- if not image_first -%}[IMG]{%- endif -%}
    \\            {%- set ns.pending = false -%}
    \\          {%- elif piece -%}
    \\            {%- if ns.pending and ns.sep -%}{{ '\n\n' }}{%- endif -%}
    \\            {{- piece -}}
    \\            {%- set ns.pending = true -%}{%- set ns.sep = false -%}
    \\          {%- endif -%}
    \\        {%- endfor -%}
    \\      {%- endfor -%}
    \\      [/INST]
    \\    {%- endif -%}
    \\  {%- elif m.role == 'assistant' -%}
    \\    {%- if closes -%}
    \\      {%- set ns.pending = false -%}
    \\      {%- for g in messages[ns.start:loop.index0 + 1] -%}
    \\        {%- set ns.sep = ns.pending -%}
    \\        {%- if g.reasoning_content is defined and g.reasoning_content -%}
    \\          [THINK]{{ g.reasoning_content }}[/THINK]
    \\          {%- set ns.pending = false -%}
    \\        {%- endif -%}
    \\        {%- for p in ([g.content] if g.content is string else (g.content or [])) -%}
    \\          {%- set piece = p if p is string else (p.text if p.type == 'text' else none) -%}
    \\          {%- if piece is none -%}{{ raise_exception('A Mistral assistant message holds only text') }}
    \\          {%- elif piece -%}
    \\            {%- if ns.pending and ns.sep -%}{{ '\n\n' }}{%- endif -%}
    \\            {{- piece -}}
    \\            {%- set ns.pending = true -%}{%- set ns.sep = false -%}
    \\          {%- endif -%}
    \\        {%- endfor -%}
    \\      {%- endfor -%}
    \\      {%- for g in messages[ns.start:loop.index0 + 1] -%}
    \\        {%- for c in g.tool_calls or [] -%}
    \\          [TOOL_CALLS]{{ c.function.name }}
    \\          {%- set args = c.function.arguments -%}
    \\          [ARGS]{%- if args is string -%}{{- (args | fromjson if (args | trim) else {}) | tojson(ensure_ascii=false) -}}{%- else -%}{{- (args if args is not none else {}) | tojson(ensure_ascii=false) -}}{%- endif -%}
    \\        {%- endfor -%}
    \\      {%- endfor -%}
    \\      </s>
    \\    {%- endif -%}
    \\  {%- else -%}{{ raise_exception('Unsupported Mistral role') }}
    \\  {%- endif -%}
    \\{%- endfor -%}
    \\{%- if ns.first -%}
    \\  {%- if tools is defined and tools -%}
    \\    [AVAILABLE_TOOLS][
    \\    {%- for t in tools -%}
    \\      {%- set f = t.function -%}
    \\      {{- ', ' if not loop.first -}}
    \\      {"type": "function", "function": {"name": {{ f.name | tojson(ensure_ascii=false) }}, "description": {{ (f.description or '') | tojson(ensure_ascii=false) }}, "parameters": {{ (f.parameters if f.parameters is defined and f.parameters is not none else {}) | tojson(ensure_ascii=false) }}}}
    \\    {%- endfor -%}
    \\    ][/AVAILABLE_TOOLS]
    \\  {%- endif -%}
    \\  [MODEL_SETTINGS]{"reasoning_effort": "{{ level }}"}[/MODEL_SETTINGS]
    \\{%- endif -%}
;

/// Render OpenAI JSON in the caller's request arena. Serving uses the same
/// template through pin so it can retain the provenance of input bytes.
pub fn renderPrompt(arena: std.mem.Allocator, messages: []const u8, tools: ?[]const u8, level: ?eff.Effort) ![]const u8 {
    const arms = effort.table.table.offeredArms();
    const chosen = eff.findEffortArm(arms.slice(), level orelse default_effort) orelse return error.UnsupportedEffort;
    const extra = try std.json.Stringify.valueAlloc(arena, .{ .reasoning_effort = eff.templateValue(chosen) }, .{});
    var diag: tpl.Diagnostic = .{};
    return tpl.renderJson(arena, .{ .template = release_template, .messages_json = messages, .tools_json = tools, .extra_json = extra, .add_generation_prompt = true }, &diag);
}

/// A partial thought is never answer text. Only an initial opener is
/// structural, since the answer or a JSON string may quote the tags.
pub fn splitThinking(text: []const u8) @import("../think_tags.zig").ThinkSplit {
    const start = std.mem.trimStart(u8, text, " \t\r\n");
    if (!std.mem.startsWith(u8, start, think_open)) return .{ .reasoning_content = null, .content = text };
    const rest = start[think_open.len..];
    const end = std.mem.indexOf(u8, rest, think_close) orelse return .{ .reasoning_content = rest, .content = "" };
    return .{ .reasoning_content = rest[0..end], .content = rest[end + think_close.len ..], .closed = true };
}

/// Puts each run of tool results in the order of the calls they answer, in place, as mistral_common's v15 normalizer
/// does before it encodes (`_inplace_sort_tool_messages`): the prompt carries no call id, so the model reads a result
/// as the answer of the call at its place. The calls are those made since the previous run; a result answering none
/// goes last, and results of one call keep their order.
pub fn orderMessages(messages: anytype) void {
    var calls_from: usize = 0;
    var i: usize = 0;
    while (i < messages.len) {
        if (!std.mem.eql(u8, messages[i].role, "tool")) {
            i += 1;
            continue;
        }
        var end = i;
        while (end < messages.len and std.mem.eql(u8, messages[end].role, "tool")) end += 1;
        const run = messages[i..end];
        var stack_keys: [64][2]usize = undefined;
        const keys = if (run.len <= stack_keys.len) stack_keys[0..run.len] else std.heap.page_allocator.alloc([2]usize, run.len) catch return;
        defer if (run.len > stack_keys.len) std.heap.page_allocator.free(keys);
        for (run, keys) |msg, *key| key.* = .{ callPlace(messages[calls_from..i], msg.tool_call_id), lastResult(run, msg.tool_call_id) };
        var k: usize = 1;
        while (k < run.len) : (k += 1) {
            const msg = run[k];
            const key = keys[k];
            var j = k;
            while (j > 0 and (key[0] < keys[j - 1][0] or (key[0] == keys[j - 1][0] and key[1] < keys[j - 1][1]))) : (j -= 1) {
                run[j] = run[j - 1];
                keys[j] = keys[j - 1];
            }
            run[j] = msg;
            keys[j] = key;
        }
        calls_from = end;
        i = end;
    }
}

/// The place of the last call `id` names among those `made` carries, past every call when none does.
fn callPlace(made: anytype, id: ?[]const u8) usize {
    var place: usize = std.math.maxInt(usize);
    const want = id orelse return place;
    var at: usize = 0;
    for (made) |msg| for (msg.tool_calls orelse continue) |call| {
        if (std.mem.eql(u8, call.id, want)) place = at;
        at += 1;
    };
    return place;
}

/// Where the last result in `run` answering `id` sits.
fn lastResult(run: anytype, id: ?[]const u8) usize {
    var last: usize = 0;
    for (run, 0..) |msg, at| {
        const same = if (id) |want| (if (msg.tool_call_id) |got| std.mem.eql(u8, got, want) else false) else msg.tool_call_id == null;
        if (same) last = at;
    }
    return last;
}

fn validAtom(s: []const u8) bool {
    return tool_syntax.isMistralAtom(s);
}

/// The caller owns the array. Its strings borrow text. Native ID-less
/// v15 calls leave id empty for the wire layer to assign.
pub fn parseToolCalls(a: std.mem.Allocator, text: []const u8) !?[]chat.ToolCall {
    const content = splitThinking(text).content;
    var tail = content[std.mem.indexOf(u8, content, call_opener) orelse return null ..];
    var calls: std.ArrayList(chat.ToolCall) = .empty;
    defer calls.deinit(a);
    while (std.mem.startsWith(u8, tail, call_opener)) {
        tail = tail[call_opener.len..];
        const args = std.mem.indexOf(u8, tail, args_opener) orelse return null;
        const header = tail[0..args];
        const split = std.mem.indexOf(u8, header, call_id);
        const name = header[0 .. split orelse header.len];
        const id = if (split) |i| header[i + call_id.len ..] else "";
        if (!validAtom(name) or (split != null and !validAtom(id))) return null;
        tail = std.mem.trimStart(u8, tail[args + args_opener.len ..], " \t\r\n");
        while (std.mem.startsWith(u8, tail, args_opener)) {
            tail = std.mem.trimStart(u8, tail[args_opener.len..], " \t\r\n");
        }
        if (tail.len == 0 or tail[0] != '{') return null;
        var scanner = std.json.Scanner.initCompleteInput(a, tail);
        defer scanner.deinit();
        scanner.skipValue() catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
        try calls.append(a, .{ .id = id, .name = name, .arguments = tail[0..scanner.cursor] });
        tail = std.mem.trimStart(u8, tail[scanner.cursor..], " \t\r\n");
    }
    if (tail.len != 0 and !std.mem.eql(u8, tail, "</s>")) return null;
    return try calls.toOwnedSlice(a);
}

fn isEdgeTrimSpace(c: u8) bool {
    return c == ' ' or c == '\n' or c == '\r' or c == '\t';
}

fn hasAddedToken(tok: *const @import("../text/tokenizer.zig").Tokenizer, ids: []const u32) bool {
    for (ids) |id| if (tok.isAddedId(id)) return true;
    return false;
}

fn tokenSliceEdgesClean(allocator: std.mem.Allocator, tok: *const @import("../text/tokenizer.zig").Tokenizer, ids: []const u32) bool {
    if (ids.len == 0) return false;
    const first = tok.decode(allocator, ids[0..1]) catch return false;
    defer allocator.free(first);
    if (first.len == 0 or isEdgeTrimSpace(first[0])) return false;
    const last = if (ids.len == 1)
        first
    else
        tok.decode(allocator, ids[ids.len - 1 ..]) catch return false;
    defer if (ids.len > 1) allocator.free(last);
    if (last.len == 0 or isEdgeTrimSpace(last[last.len - 1])) return false;
    return true;
}

fn canonicalToolCallsSurvive(
    allocator: std.mem.Allocator,
    tok: *const @import("../text/tokenizer.zig").Tokenizer,
    calls_toks: []const u32,
    call_open_id: u32,
    args_open_id: u32,
) bool {
    if (calls_toks.len == 0 or calls_toks[0] != call_open_id) return false;
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tojson = @import("../template/tojson.zig");
    var meter: @import("../template/value.zig").Meter = .{ .max = 1_000_000 };
    var rendered: std.ArrayList(u8) = .empty;
    defer rendered.deinit(arena);

    var i: usize = 0;
    while (i < calls_toks.len) {
        if (calls_toks[i] != call_open_id) return false;
        i += 1;
        const name_start = i;
        while (i < calls_toks.len and !tok.isAddedId(calls_toks[i])) : (i += 1) {}
        if (i == name_start or i >= calls_toks.len or calls_toks[i] != args_open_id) return false;
        const name_text = tok.decode(allocator, calls_toks[name_start..i]) catch return false;
        defer allocator.free(name_text);
        if (!validAtom(name_text)) return false;

        i += 1;
        const args_start = i;
        while (i < calls_toks.len and !tok.isAddedId(calls_toks[i])) : (i += 1) {}
        if (i == args_start) return false;
        if (i < calls_toks.len and calls_toks[i] != call_open_id) return false;

        const args_text = tok.decode(allocator, calls_toks[args_start..i]) catch return false;
        defer allocator.free(args_text);
        if (args_text.len == 0 or args_text[0] != '{') return false;
        const val = tpl.fromJson(arena, args_text, .input) catch return false;
        if (val != .dict) return false;
        rendered.clearRetainingCapacity();
        tojson.dumps(&meter, &rendered, arena, val, .{ .ensure_ascii = false, .max_len = args_text.len + 64 }, 0) catch return false;
        if (!std.mem.eql(u8, rendered.items, args_text)) return false;
    }
    return true;
}

/// Does Mistral 5's v15 template repeat `generated` token for token on the next turn?
/// Handles optional trailing `</s>` (when a drafted EOS was accepted into `generated`),
/// `[THINK]...[/THINK]` boundaries, content trimming edges, and `[TOOL_CALLS]...[ARGS]{...}` canonical JSON.
pub fn replyEdgesSurvive(
    allocator: std.mem.Allocator,
    tok: *const @import("../text/tokenizer.zig").Tokenizer,
    full_prompt: []const u32,
    generated: []const u32,
    stop: u32,
    has_tools: bool,
) bool {
    if (generated.len == 0) return false;
    const eos_id = tok.specialTokenId("</s>");
    const has_trailing_stop = generated[generated.len - 1] == stop;
    if (has_trailing_stop and (eos_id == null or stop != eos_id.?)) return false;
    const reply = if (has_trailing_stop) generated[0 .. generated.len - 1] else generated;
    if (reply.len == 0) return false;

    const think_open_id = tok.specialTokenId(think_open);
    const think_close_id = tok.specialTokenId(think_close);
    const call_open_id = tok.specialTokenId(call_opener);
    const args_open_id = tok.specialTokenId(args_opener);
    const prompt_opened_think = think_open_id != null and full_prompt.len > 0 and full_prompt[full_prompt.len - 1] == think_open_id.?;

    var after_think: []const u32 = reply;
    const thought_start: ?usize = if (prompt_opened_think)
        0
    else if (think_open_id != null and reply[0] == think_open_id.?)
        1
    else
        null;
    if (thought_start) |start| {
        const close_id = think_close_id orelse return false;
        const close_idx = std.mem.indexOfScalarPos(u32, reply, start, close_id) orelse return false;
        const thought = reply[start..close_idx];
        if (thought.len == 0 or hasAddedToken(tok, thought)) return false;
        if (!tokenSliceEdgesClean(allocator, tok, thought)) return false;
        after_think = reply[close_idx + 1 ..];
    }

    if (after_think.len == 0) return true;
    if (call_open_id) |cid| {
        if (std.mem.indexOfScalar(u32, after_think, cid)) |call_idx| {
            if (!has_tools) return false;
            const prose = after_think[0..call_idx];
            if (prose.len > 0) {
                if (hasAddedToken(tok, prose)) return false;
                if (!tokenSliceEdgesClean(allocator, tok, prose)) return false;
            }
            const args_id = args_open_id orelse return false;
            return canonicalToolCallsSurvive(allocator, tok, after_think[call_idx..], cid, args_id);
        }
    }
    if (hasAddedToken(tok, after_think)) return false;
    return tokenSliceEdgesClean(allocator, tok, after_think);
}

test "Mistral v15 effort and prompt bytes" {
    const messages =
        \\[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}]
    ;
    const arms = effort.table.table.offeredArms();
    try testing.expectEqual(@as(usize, 3), arms.len);
    try testing.expect(!effort.table.off_offerable);
    try testing.expectEqual(eff.Effort.high, effort.table.table.default);
    for ([_]?eff.Effort{ null, .low, .high, .max }) |word| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const expected = try std.fmt.allocPrint(a, "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{{\"reasoning_effort\": \"{s}\"}}[/MODEL_SETTINGS][INST]Hi[/INST]", .{@tagName(word orelse .high)});
        try testing.expectEqualStrings(expected, try renderPrompt(a, messages, null, word));
    }
    try expectError(error.UnsupportedEffort, renderPrompt(testing.allocator, messages, null, .medium));
}

test "Mistral v15 thoughts and parallel tool calls preserve JSON strings and IDs" {
    const text =
        \\[THINK][TOOL_CALLS]fake[CALL_ID]bad[ARGS]{}[/THINK]ok[TOOL_CALLS]find[CALL_ID]abc[ARGS]{"s":"}[TOOL_CALLS]"}[TOOL_CALLS]next[CALL_ID]xyz[ARGS]{"n":[{}]}</s>
    ;
    const split = splitThinking(text);
    try testing.expect(split.closed);
    try testing.expectEqualStrings("[TOOL_CALLS]fake[CALL_ID]bad[ARGS]{}", split.reasoning_content.?);
    try testing.expect(std.mem.startsWith(u8, split.content, "ok"));
    try testing.expectEqualStrings("", splitThinking("[THINK]partial").content);
    try testing.expectEqualStrings("plain", splitThinking("plain").content);
    const calls = (try parseToolCalls(testing.allocator, text)).?;
    defer testing.allocator.free(calls);
    try testing.expectEqual(2, calls.len);
    try testing.expectEqualStrings("find", calls[0].name);
    try testing.expectEqualStrings("abc", calls[0].id);
    try testing.expectEqualStrings("{\"s\":\"}[TOOL_CALLS]\"}", calls[0].arguments);
    try testing.expectEqualStrings("xyz", calls[1].id);
    for ([_][]const u8{ "[TOOL_CALLS]f[CALL_ID][ARGS]{}", "[TOOL_CALLS]f[CALL_ID]a[ARGS]{bad}", "[TOOL_CALLS]f[CALL_ID]a[ARGS]{", "[THINK][TOOL_CALLS]f[CALL_ID]a[ARGS]{}" }) |bad|
        try testing.expect(try parseToolCalls(testing.allocator, bad) == null);
}

test "Mistral v15 settings only on first user, tool history and native ID-less calls" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const messages =
        \\[{"role":"user","content":"Hi"},{"role":"assistant","reasoning_content":"why","tool_calls":[{"id":"a","function":{"name":"f","arguments":"{\"x\":1}"}}]},{"role":"tool","content":"yes","tool_call_id":"a"},{"role":"assistant","content":"ok"},{"role":"user","content":"Bye"}]
    ;
    const expected =
        \\<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "", "parameters": {}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK]why[/THINK][TOOL_CALLS]f[ARGS]{"x": 1}</s>[TOOL_RESULTS]yes[/TOOL_RESULTS]ok</s>[INST]Bye[/INST]
    ;
    try testing.expectEqualStrings(expected, try renderPrompt(arena.allocator(), messages, "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{}}}]", null));
    const calls = (try parseToolCalls(testing.allocator, "[TOOL_CALLS]f[ARGS]{}")).?;
    defer testing.allocator.free(calls);
    try testing.expectEqualStrings("", calls[0].id);
    try testing.expectEqualStrings("{}", calls[0].arguments);

    const dup_calls = (try parseToolCalls(testing.allocator, "[TOOL_CALLS]todo_write[ARGS][ARGS]{\"todos\":[]}[TOOL_CALLS]next[CALL_ID]c2[ARGS] [ARGS]{\"n\":2}")).?;
    defer testing.allocator.free(dup_calls);
    try testing.expectEqual(@as(usize, 2), dup_calls.len);
    try testing.expectEqualStrings("todo_write", dup_calls[0].name);
    try testing.expectEqualStrings("{\"todos\":[]}", dup_calls[0].arguments);
    try testing.expectEqualStrings("next", dup_calls[1].name);
    try testing.expectEqualStrings("c2", dup_calls[1].id);
    try testing.expectEqualStrings("{\"n\":2}", dup_calls[1].arguments);
}

test "Mistral v15 sampling defaults preserve explicit settings" {
    var config = struct { gen_temperature: ?f32 = null, gen_top_p: ?f32 = null, gen_min_p: ?f32 = null }{};
    samplingDefaults(&config);
    try testing.expectEqual(@as(f32, 1), config.gen_temperature.?);
    try testing.expectEqual(@as(f32, 1), config.gen_top_p.?);
    try testing.expectEqual(@as(f32, 0.005), config.gen_min_p.?);
    var existing = struct { gen_temperature: ?f32 = 0, gen_top_p: ?f32 = 0.75 }{};
    samplingDefaults(&existing);
    try testing.expectEqual(@as(f32, 0), existing.gen_temperature.?);
    try testing.expectEqual(@as(f32, 0.75), existing.gen_top_p.?);
}

test "Mistral v15 chat config loads without tokenizer_config.json and reports dialect/think facts" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const dir_path = path_buf[0..dir_len];

    var cfg = try chat.loadChatConfig(io, a, dir_path, "mistral5");
    defer cfg.deinit();

    try testing.expect(chat.templateSupportsThinking(&cfg));
    try testing.expectEqualStrings("[THINK]", chat.templateThinkOpener(&cfg).?);
    try testing.expectEqual(@as(?tool_syntax.Dialect, .mistral), try chat.callDialect(a, &cfg));
    const opener = (try chat.callOpener(a, &cfg)).?;
    defer a.free(opener);
    try testing.expectEqualStrings("[TOOL_CALLS]", opener);
    const sep = (try chat.answerSeparator(a, &cfg)).?;
    defer a.free(sep);
    try testing.expectEqualStrings("", sep);

    // Real printedFacts() from assistantTurnRenders must mask framing ([INST], [SYSTEM_PROMPT],
    // [MODEL_SETTINGS], unused [CALL_ID]) while keeping [THINK], [/THINK], [TOOL_CALLS], [ARGS], and </s> unmasked.
    const tokenizer_mod = @import("../text/tokenizer.zig");
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena.allocator(), &.{
        "<s>",              "</s>",              "[INST]",            "[/INST]",            "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
        "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",  "[/TOOL_RESULTS]",
        "[TOOL_CALLS]",     "[CALL_ID]",         "[ARGS]",            "[THINK]",            "[/THINK]",        "[IMG]",
    });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.special_tokens.get("</s>").?;
    const img_id = tok.special_tokens.get("[IMG]").?;
    try tok.bindTemplate(cfg.printedFacts(), &.{eos_id}, &.{img_id});
    for ([_][]const u8{ "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[IMG]" }) |sp| {
        try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, tok.special_tokens.get(sp).?) != null);
    }
    for ([_][]const u8{ "</s>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]" }) |sp| {
        try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, tok.special_tokens.get(sp).?) == null);
    }
}

test "Mistral v15 serving reply.settle and ReplyStream parse Tekken [THINK] and parallel [TOOL_CALLS]" {
    const reply_tags = @import("../reply_tags.zig");
    const think_tags = @import("../think_tags.zig");
    const reply = @import("../reply.zig");
    const reply_stream = @import("../reply_stream.zig");
    const tokenizer_mod = @import("../text/tokenizer.zig");
    const a = testing.allocator;

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena.allocator(), &.{
        "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[CALL_ID]", "[ARGS]",
    });
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    const reading = reply_tags.readingOf(&tok);
    try testing.expectEqual(reply_tags.Reading.call_token, reading);

    const think_open_id = tok.special_tokens.get("[THINK]").?;
    const think_close_id = tok.special_tokens.get("[/THINK]").?;
    const call_open_id = tok.special_tokens.get("[TOOL_CALLS]").?;
    const call_id_tok = tok.special_tokens.get("[CALL_ID]").?;
    const args_tok = tok.special_tokens.get("[ARGS]").?;

    // Build a realistic token stream:
    //   [THINK]plan with [TOOL_CALLS] prose[/THINK]Sure, checking.[TOOL_CALLS]find[CALL_ID]abc[ARGS]{"s":"}[TOOL_CALLS]"}[TOOL_CALLS]next[ARGS]{"n":1}
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(a);
    try ids.append(a, think_open_id);
    for ("plan with [TOOL_CALLS] prose") |ch| try ids.append(a, ch);
    try ids.append(a, think_close_id);
    for ("Sure, checking.") |ch| try ids.append(a, ch);
    try ids.append(a, call_open_id);
    for ("find") |ch| try ids.append(a, ch);
    try ids.append(a, call_id_tok);
    for ("abc") |ch| try ids.append(a, ch);
    try ids.append(a, args_tok);
    for ("{\"s\":\"}[TOOL_CALLS]\"}") |ch| try ids.append(a, ch);
    try ids.append(a, call_open_id);
    for ("next") |ch| try ids.append(a, ch);
    try ids.append(a, args_tok);
    for ("{\"n\":1}") |ch| try ids.append(a, ch);

    const decoded = try reply_tags.decodeReply(a, &tok, reading, ids.items);
    defer a.free(decoded);

    const tools_json =
        \\[{"type":"function","function":{"name":"find","parameters":{"type":"object"}}},{"type":"function","function":{"name":"next","parameters":{"type":"object"}}}]
    ;

    // 1. Non-streaming settle path.
    const settled = try reply.settle(a, .{
        .text = decoded,
        .source = .whole,
        .finish_reason = "stop",
        .finish_details = null,
    }, .{
        .reading = reading,
        .stops = &.{},
        .normalize = true,
        .has_tools = true,
        .tools_json = tools_json,
        .allow_parallel = true,
        .dialect = .mistral,
        .opens_think = false,
    });
    defer settled.deinit(a);

    const split = think_tags.splitThinkBlock(reading, settled.text, true, false);
    try testing.expect(split.closed);
    try testing.expectEqualStrings("plan with [TOOL_CALLS] prose", split.reasoning_content.?);
    try testing.expect(settled.reply != null);
    const tr = settled.reply.?;
    try testing.expectEqualStrings("Sure, checking.", tr.preamble);
    try testing.expectEqual(@as(usize, 2), tr.calls.len);
    try testing.expectEqualStrings("find", tr.calls[0].name);
    try testing.expectEqualStrings("{\"s\":\"}[TOOL_CALLS]\"}", tr.calls[0].arguments);
    try testing.expectEqualStrings("next", tr.calls[1].name);
    try testing.expectEqualStrings("{\"n\":1}", tr.calls[1].arguments);

    // 2. Token-by-token streaming ReplyStream path.
    var rs = reply_stream.ReplyStream.init(.{
        .reading = reading,
        .prompt_opened_think = false,
        .enable_thinking = true,
        .has_tools = true,
        .live_tool_gate = true,
        .tools_json = tools_json,
        .allow_parallel_tools = true,
        .dialect = .mistral,
    });
    defer rs.deinit(a);

    var dec: reply_tags.ReplyDecoder = .{ .reading = reading };
    var tok_buf: std.ArrayList(u8) = .empty;
    defer tok_buf.deinit(a);
    var streamed_reason: std.ArrayList(u8) = .empty;
    defer streamed_reason.deinit(a);
    for (ids.items) |id| {
        const piece = try dec.decodeInto(a, &tok, id, &tok_buf);
        const evs = try rs.pushChunk(a, &tok, piece, false);
        for (evs) |ev| switch (ev) {
            .reasoning_delta => |s| try streamed_reason.appendSlice(a, s),
            else => {},
        };
    }
    var g = try rs.settleGated(a, &tok, null, "stop", null);
    defer g.deinit(a);
    for (g.events) |ev| switch (ev) {
        .reasoning_delta => |s| try streamed_reason.appendSlice(a, s),
        else => {},
    };
    try testing.expectEqualStrings("plan with [TOOL_CALLS] prose", streamed_reason.items);
    try testing.expect(g.settled != null);
    const s_tr = g.settled.?.reply.?;
    try testing.expectEqualStrings("Sure, checking.", s_tr.preamble);
    try testing.expectEqual(@as(usize, 2), s_tr.calls.len);
    try testing.expectEqualStrings("find", s_tr.calls[0].name);
    try testing.expectEqualStrings("next", s_tr.calls[1].name);

    // 3. Leaked [TOOL_CALLS] cut when no tools are declared (and plain BPE prose is NOT cut).
    const no_tools_split = think_tags.splitThinkBlock(reading, decoded, true, false);
    try testing.expectEqualStrings("Sure, checking.", no_tools_split.content);

    // 4. Repeated consecutive [ARGS] control token (e.g. [TOOL_CALLS]find[ARGS][ARGS]{...}) settles and streams cleanly.
    var dup_ids: std.ArrayList(u32) = .empty;
    defer dup_ids.deinit(a);
    for ("Building now.") |ch| try dup_ids.append(a, ch);
    try dup_ids.append(a, call_open_id);
    for ("find") |ch| try dup_ids.append(a, ch);
    try dup_ids.append(a, args_tok);
    try dup_ids.append(a, args_tok);
    for ("{\"s\":\"ok\"}") |ch| try dup_ids.append(a, ch);

    const dup_decoded = try reply_tags.decodeReply(a, &tok, reading, dup_ids.items);
    defer a.free(dup_decoded);
    const dup_settled = try reply.settle(a, .{
        .text = dup_decoded,
        .source = .whole,
        .finish_reason = "stop",
        .finish_details = null,
    }, .{
        .reading = reading,
        .stops = &.{},
        .normalize = true,
        .has_tools = true,
        .tools_json = tools_json,
        .allow_parallel = true,
        .dialect = .mistral,
        .opens_think = false,
    });
    defer dup_settled.deinit(a);
    try testing.expect(dup_settled.reply != null);
    try testing.expectEqualStrings("Building now.", dup_settled.reply.?.preamble);
    try testing.expectEqual(@as(usize, 1), dup_settled.reply.?.calls.len);
    try testing.expectEqualStrings("find", dup_settled.reply.?.calls[0].name);
    try testing.expectEqualStrings("{\"s\":\"ok\"}", dup_settled.reply.?.calls[0].arguments);

    var dup_rs = reply_stream.ReplyStream.init(.{
        .reading = reading,
        .prompt_opened_think = false,
        .enable_thinking = true,
        .has_tools = true,
        .live_tool_gate = true,
        .tools_json = tools_json,
        .allow_parallel_tools = true,
        .dialect = .mistral,
    });
    defer dup_rs.deinit(a);
    var dup_dec: reply_tags.ReplyDecoder = .{ .reading = reading };
    for (dup_ids.items) |id| {
        const piece = try dup_dec.decodeInto(a, &tok, id, &tok_buf);
        _ = try dup_rs.pushChunk(a, &tok, piece, false);
    }
    var dup_g = try dup_rs.settleGated(a, &tok, null, "stop", null);
    defer dup_g.deinit(a);
    try testing.expect(dup_g.settled != null);
    try testing.expectEqual(@as(usize, 1), dup_g.settled.?.reply.?.calls.len);
    try testing.expectEqualStrings("find", dup_g.settled.?.reply.?.calls[0].name);
    try testing.expectEqualStrings("{\"s\":\"ok\"}", dup_g.settled.?.reply.?.calls[0].arguments);
}

fn testChatConfig() !chat.ChatConfig {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    return chat.loadChatConfig(io, testing.allocator, path_buf[0..dir_len], "mistral5");
}

test "mistral5 empty system and tool content render empty" {
    const a = testing.allocator;
    var cfg = try testChatConfig();
    defer cfg.deinit();

    const calls = [_]chat.ToolCall{.{ .id = "c1", .name = "mkdir", .arguments = "{\"dir\":\"x\"}" }};
    const msgs = [_]chat.Message{
        .{ .role = "system", .content = "" },
        .{ .role = "user", .content = "create dir" },
        .{ .role = "assistant", .content = "", .tool_calls = &calls },
        .{ .role = "tool", .content = "", .tool_call_id = "c1" },
    };
    const rendered = try chat.renderChatTemplate(a, &msgs, &cfg, null, null, true, "high", false);
    defer a.free(rendered);

    const want = "<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]create dir[/INST][TOOL_CALLS]mkdir[ARGS]{\"dir\": \"x\"}</s>[TOOL_RESULTS][/TOOL_RESULTS]";
    try testing.expectEqualStrings(want, rendered);
}

test "mistral5 forced calls use native Tekken v15 [ARGS] framing" {
    const a = testing.allocator;
    var cfg = try testChatConfig();
    defer cfg.deinit();

    var named = (try chat.forcedCallText(a, &cfg, "get_weather")).?;
    defer named.deinit(a);
    try testing.expectEqualStrings("[TOOL_CALLS]get_weather[ARGS]", named.call);

    var req = (try chat.forcedCallText(a, &cfg, null)).?;
    defer req.deinit(a);
    try testing.expectEqualStrings(call_opener, req.call);
    try testing.expectEqual(1, req.name_tails.len);
    try testing.expectEqualStrings(args_opener, req.name_tails[0]);
}

test "mistral5 pinned prompt includes one BOS with add_bos_token" {
    const tokenizer_mod = @import("../text/tokenizer.zig");
    const a = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena.allocator(), &.{
        "<s>", "</s>", "[INST]", "[/INST]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
    });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    tok.bos_id = tok.special_tokens.get("<s>").?;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"add_bos_token\": true, \"bos_token\": \"<s>\", \"eos_token\": \"</s>\"}" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);

    var cfg = try chat.loadChatConfig(io, a, path_buf[0..dir_len], "mistral5");
    defer cfg.deinit();

    const msgs = [_]chat.Message{.{ .role = "user", .content = "Hi" }};
    const ids = try chat.formatChat(a, &tok, &msgs, &cfg, null, null, true, "high", false);
    defer a.free(ids);

    const bos = tok.bos_id.?;
    try testing.expect(ids.len >= 2);
    try testing.expectEqual(bos, ids[0]);
    try testing.expect(ids[1] != bos);
}

test "mistral5 model settings preserve effort and default offline requests to high" {
    const a = testing.allocator;
    var cfg = try testChatConfig();
    defer cfg.deinit();

    const msgs = [_]chat.Message{.{ .role = "user", .content = "" }};
    for ([_]?[]const u8{ "low", "high", "max", null }) |level| {
        const rendered = try chat.renderChatTemplate(a, &msgs, &cfg, null, null, level != null, level, false);
        defer a.free(rendered);
        const want = try std.mem.concat(a, u8, &.{ "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"", level orelse "high", "\"}[/MODEL_SETTINGS][INST][/INST]" });
        defer a.free(want);
        try testing.expectEqualStrings(want, rendered);
    }
}

test "mistral5 prompt-opened reasoning uses the bracket closer" {
    const tokenizer_mod = @import("../text/tokenizer.zig");
    const request_arm = @import("../request_arm.zig");
    const rp_mod = @import("../reasoning_protocol.zig");
    const a = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena.allocator(), &.{
        "<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
    });
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    var cfg = try testChatConfig();
    defer cfg.deinit();

    const think_open_id = tok.special_tokens.get("[THINK]").?;
    const think_close_id = tok.special_tokens.get("[/THINK]").?;
    const prompt_ids = [_]u32{ tok.special_tokens.get("<s>").?, tok.special_tokens.get("[INST]").?, 'h', 'i', tok.special_tokens.get("[/INST]").?, think_open_id };

    try testing.expect(request_arm.promptOpensThink(a, &tok, &prompt_ids));

    const FakeMarker = struct {
        text: []const u8,
        atomic: ?u32,
        open_candidates: []const u32,
        close_candidates: []const u32,
        suffix: []const rp_mod.SuffixRun,
        tokens: []const u32,
    };
    const FakeProvider = struct {
        seen_text: ?[]const u8 = null,
        close_id: u32,
        pub fn reasoningMarker(self: *@This(), _: std.mem.Allocator, _: std.Io, text: []const u8) !FakeMarker {
            self.seen_text = text;
            const atomic: ?u32 = if (std.mem.eql(u8, text, "[/THINK]")) self.close_id else null;
            return .{
                .text = text,
                .atomic = atomic,
                .tokens = &.{},
                .suffix = &.{.{ .offset = 0, .len = 0 }},
                .open_candidates = &.{},
                .close_candidates = &.{},
            };
        }
    };
    var provider = FakeProvider{ .close_id = think_close_id };
    var proto: rp_mod.Protocol = .{};
    const ok = request_arm.resolveReasoningProtocol(a, io, true, &provider, &tok, &cfg, &prompt_ids, &proto, true);
    try testing.expectEqualStrings("[/THINK]", provider.seen_text orelse "(none)");
    try testing.expect(ok);
    try testing.expectEqualStrings("[/THINK]", proto.closerText());
}

test "mistral5 template emits tools and settings without a user turn and accepts empty string arguments" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"ping\",\"description\":\"\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]";
    // System-only prompt (no user turn).
    const sys_only = try renderPrompt(ar, "[{\"role\":\"system\",\"content\":\"Be brief.\"}]", tools, .low);
    try testing.expect(std.mem.indexOf(u8, sys_only, "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][") != null);
    try testing.expect(std.mem.indexOf(u8, sys_only, "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]") != null);
    // System + assistant with empty string tool-call arguments (no user turn).
    const no_user = try renderPrompt(ar,
        \\[{"role":"system","content":"S"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"ping","arguments":""}}]}]
    , tools, .high);
    try testing.expect(std.mem.indexOf(u8, no_user, "[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS][") != null);
    try testing.expect(std.mem.indexOf(u8, no_user, "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]") != null);
    try testing.expect(std.mem.indexOf(u8, no_user, "[TOOL_CALLS]ping[ARGS]{}</s>") != null);
    // Whitespace-only arguments also render as {}.
    const ws_args = try renderPrompt(ar,
        \\[{"role":"user","content":"Go"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"ping","arguments":"   "}}]}]
    , tools, .high);
    try testing.expect(std.mem.indexOf(u8, ws_args, "[TOOL_CALLS]ping[ARGS]{}</s>") != null);
}

test "mistral5 renders every mistral_common case byte-exact, and id-exact through the release tekken.json" {
    const tokenizer_mod = @import("../text/tokenizer.zig");
    const a = testing.allocator;
    const Call = struct { id: []const u8, name: []const u8, arguments: []const u8 };
    const Part = struct { at: usize, kind: []const u8 };
    const Msg = struct {
        role: []const u8,
        content: []const u8,
        reasoning_content: ?[]const u8 = null,
        tool_calls: ?[]const Call = null,
        tool_call_id: ?[]const u8 = null,
        media_parts: ?[]const Part = null,
    };
    const Case = struct { label: []const u8, messages: []const Msg, tools: ?std.json.Value = null, effort: ?[]const u8 = null, want: []const u8, ids: []const u32 };
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    const doc = try std.json.parseFromSliceLeaky(struct { cases: []const Case }, ar, fixtures.template_cases, .{ .ignore_unknown_fields = true });
    try testing.expectEqual(@as(usize, 29), doc.cases.len);

    var cfg = try testChatConfig();
    defer cfg.deinit();
    // The release vocabulary is read where a checkout is on this box; the text holds everywhere.
    var tok: ?tokenizer_mod.Tokenizer = null;
    defer if (tok) |*t| t.deinit();
    if (std.c.getenv("SUSHI_MODELS_DIR")) |root| {
        const dir = try std.fs.path.join(ar, &.{ std.mem.span(root), "NemoChonk-Nano-95B-A7B-Preview" });
        if (std.Io.Dir.cwd().access(testing.io, try std.fs.path.join(ar, &.{ dir, "tekken.json" }), .{})) |_| {
            tok = try tokenizer_mod.loadTokenizer(testing.io, a, dir);
        } else |_| {}
    }

    var failed: usize = 0;
    for (doc.cases) |c| {
        const msgs = try ar.alloc(chat.Message, c.messages.len);
        for (c.messages, msgs) |m, *out| {
            var calls: ?[]chat.ToolCall = null;
            if (m.tool_calls) |tc| {
                calls = try ar.alloc(chat.ToolCall, tc.len);
                for (tc, calls.?) |t, *o| o.* = .{ .id = t.id, .name = t.name, .arguments = t.arguments };
            }
            var parts: ?[]chat.MediaPart = null;
            if (m.media_parts) |mp| {
                parts = try ar.alloc(chat.MediaPart, mp.len);
                for (mp, parts.?) |p, *o| o.* = .{ .at = p.at, .kind = std.meta.stringToEnum(chat.MediaPart.Kind, p.kind).? };
            }
            out.* = .{ .role = m.role, .content = m.content, .reasoning_content = m.reasoning_content, .tool_calls = calls, .tool_call_id = m.tool_call_id, .media_parts = parts };
        }
        chat.orderMessages("mistral5", msgs);
        const tools: ?[]const u8 = if (c.tools) |t| (if (t == .null) null else try std.json.Stringify.valueAlloc(ar, t, .{})) else null;
        const got = chat.renderChatTemplate(a, msgs, &cfg, tools, null, true, c.effort, false) catch |e| {
            std.debug.print("[{s}] refused: {t}\n", .{ c.label, e });
            failed += 1;
            continue;
        };
        defer a.free(got);
        if (!std.mem.eql(u8, got, c.want)) {
            const at = std.mem.indexOfDiff(u8, got, c.want) orelse 0;
            std.debug.print("[{s}] differs at byte {d}:\n  want: {s}\n  got:  {s}\n", .{ c.label, at, c.want[at..@min(c.want.len, at + 120)], got[at..@min(got.len, at + 120)] });
            failed += 1;
            continue;
        }
        const t = if (tok) |*t| t else continue;
        const ids = try chat.formatChat(a, t, msgs, &cfg, tools, null, true, c.effort, false);
        defer a.free(ids);
        if (!std.mem.eql(u32, ids, c.ids)) {
            std.debug.print("[{s}] ids differ at {d}: {d} ids, want {d}\n", .{ c.label, std.mem.indexOfDiff(u32, ids, c.ids) orelse 0, ids.len, c.ids.len });
            failed += 1;
        }
    }
    try testing.expectEqual(@as(usize, 0), failed);
}

test "mistral5 renders zero-arg tools without parameters and shares atom validation with tool_syntax" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const ar = arena.allocator();
    const zero_arg_tools = "[{\"type\":\"function\",\"function\":{\"name\":\"ping\",\"description\":\"Ping\"}}]";
    const null_param_tools = "[{\"type\":\"function\",\"function\":{\"name\":\"ping\",\"description\":\"Ping\",\"parameters\":null}}]";
    const want = "{\"type\": \"function\", \"function\": {\"name\": \"ping\", \"description\": \"Ping\", \"parameters\": {}}}";

    // Both template branches: with a non-system message (line 55) and system-only (line 145).
    for ([_][]const u8{ zero_arg_tools, null_param_tools }) |tools| {
        const with_user = try renderPrompt(ar, "[{\"role\":\"user\",\"content\":\"Hi\"}]", tools, .high);
        try testing.expect(std.mem.indexOf(u8, with_user, want) != null);
        const sys_only = try renderPrompt(ar, "[{\"role\":\"system\",\"content\":\"S\"}]", tools, .high);
        try testing.expect(std.mem.indexOf(u8, sys_only, want) != null);
    }

    // Shared atom validation accepts `+`, `=`, `$`, `@` and rejects `[`, `]`, whitespace, and control bytes.
    const valid = "[TOOL_CALLS]a+b=c$d@e[CALL_ID]id+1=2$3@4[ARGS]{\"k\":1}";
    const calls = (try parseToolCalls(testing.allocator, valid)).?;
    defer testing.allocator.free(calls);
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("a+b=c$d@e", calls[0].name);
    try testing.expectEqualStrings("id+1=2$3@4", calls[0].id);
    const span = tool_syntax.mistralCallSpan(valid, 0).?;
    try testing.expectEqualStrings(calls[0].name, span.name);

    for ([_][]const u8{
        "[TOOL_CALLS]bad[name[ARGS]{}",
        "[TOOL_CALLS]bad]name[ARGS]{}",
        "[TOOL_CALLS]bad name[ARGS]{}",
        "[TOOL_CALLS]bad\x00name[ARGS]{}",
        "[TOOL_CALLS]bad\x7fname[ARGS]{}",
    }) |bad| {
        try testing.expect(try parseToolCalls(testing.allocator, bad) == null);
        try testing.expect(tool_syntax.mistralCallSpan(bad, 0) == null);
    }
}

test "think_tags: normalizeEmbeddedThinkBlocks handles bracket closer when falling back to angle wrap" {
    const think_tags = @import("../think_tags.zig");
    const reply_tags = @import("../reply_tags.zig");
    const a = testing.allocator;
    const lead = comptime reply_tags.Reading.token.lead();
    // Both angle and bracket tokens appear in `text`, forcing `use_bracket_wrap = false` (angle wrap).
    // Even with a stray `[/THINK]` token in the reply, normalization and split stay consistent and preserve content.
    const text = "pre " ++ lead ++ "<think>first" ++ lead ++ "</think> mid " ++
        lead ++ "[THINK]second" ++ lead ++ "[/THINK] post";
    const norm = (try think_tags.normalizeEmbeddedThinkBlocks(.token, a, text, false)).?;
    defer a.free(norm);
    try testing.expect(std.mem.startsWith(u8, norm, lead ++ "<think>"));
    const split = think_tags.splitThinkBlock(.token, norm, true, false);
    const got_r = (try reply_tags.withoutLead(a, split.reasoning_content.?)) orelse try a.dupe(u8, split.reasoning_content.?);
    defer a.free(got_r);
    try testing.expectEqualStrings("first\n\nsecond", got_r);
    try testing.expectEqualStrings("pre\nmid\npost", split.content);
    try testing.expect(split.closed);
}

test "think_tags: prompt tail helpers handle trailing [THINK] consistently" {
    const think_tags = @import("../think_tags.zig");
    const prompt = "<s>[INST]hi[/INST][THINK]\n";
    try testing.expectEqual(think_tags.ThinkTailClass.bracket, think_tags.promptThinkTailClass(prompt));
    try testing.expect(think_tags.promptTailOpensThink(prompt));
    const at = think_tags.tailThinkOpener(prompt).?;
    try testing.expectEqualStrings("[THINK]", prompt[at.start..at.end]);
    try testing.expectEqualStrings("[/THINK]", think_tags.contentChannelTail(prompt));
    try testing.expectEqualStrings("[/THINK]", think_tags.noThinkTailSuffix(prompt, false).?);
    try testing.expectEqual(@as(?[]const u8, null), think_tags.noThinkTailSuffix(prompt, true));
    // Bare `<think>` keeps `</think>`.
    try testing.expectEqualStrings("</think>", think_tags.contentChannelTail("<|im_start|>assistant\n<think>\n"));
}

test "mistral5 replyEdgesSurvive: validates [THINK], prose, [TOOL_CALLS]/[ARGS], and optional trailing </s>" {
    const tokenizer_mod = @import("../text/tokenizer.zig");
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena.allocator(), &.{
        "<s>", "</s>", "<|alt_eos|>", "[INST]", "[/INST]", "[TOOL_RESULTS]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]", "[THINK]", "[/THINK]",
    });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const bos_id = tok.specialTokenId("<s>").?;
    const eos_id = tok.specialTokenId("</s>").?;
    const alt_eos_id = tok.specialTokenId("<|alt_eos|>").?;
    const inst_open_id = tok.specialTokenId("[INST]").?;
    const inst_close_id = tok.specialTokenId("[/INST]").?;
    const tool_results_id = tok.specialTokenId("[TOOL_RESULTS]").?;
    const call_open_id = tok.specialTokenId("[TOOL_CALLS]").?;
    const args_open_id = tok.specialTokenId("[ARGS]").?;
    const call_id_tok = tok.specialTokenId("[CALL_ID]").?;
    const think_open_id = tok.specialTokenId("[THINK]").?;
    const think_close_id = tok.specialTokenId("[/THINK]").?;

    const appendAscii = struct {
        fn push(al: std.mem.Allocator, out: *std.ArrayList(u32), s: []const u8) !void {
            for (s) |c| try out.append(al, c);
        }
    }.push;

    const base_prompt = [_]u32{ 'H', 'i', inst_close_id };
    const think_prompt = [_]u32{ 'H', 'i', inst_close_id, think_open_id };

    // 1. Standard [THINK]reason[/THINK]answer (with and without accepted trailing </s>).
    {
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(a);
        try ids.append(a, think_open_id);
        try appendAscii(a, &ids, "plan");
        try ids.append(a, think_close_id);
        try appendAscii(a, &ids, "answer.");
        try testing.expect(replyEdgesSurvive(a, &tok, &base_prompt, ids.items, eos_id, false));
        try ids.append(a, eos_id);
        try testing.expect(replyEdgesSurvive(a, &tok, &base_prompt, ids.items, eos_id, false));
    }

    // 2. Thought-only [THINK]plan[/THINK], plain answer, and prompt-opened [THINK] continuation.
    {
        var thought_only: std.ArrayList(u32) = .empty;
        defer thought_only.deinit(a);
        try thought_only.append(a, think_open_id);
        try appendAscii(a, &thought_only, "plan");
        try thought_only.append(a, think_close_id);
        try testing.expect(replyEdgesSurvive(a, &tok, &base_prompt, thought_only.items, eos_id, false));

        var plain: std.ArrayList(u32) = .empty;
        defer plain.deinit(a);
        try appendAscii(a, &plain, "Hello!");
        try testing.expect(replyEdgesSurvive(a, &tok, &base_prompt, plain.items, eos_id, false));

        var opened: std.ArrayList(u32) = .empty;
        defer opened.deinit(a);
        try appendAscii(a, &opened, "plan");
        try opened.append(a, think_close_id);
        try appendAscii(a, &opened, "ok");
        try testing.expect(replyEdgesSurvive(a, &tok, &think_prompt, opened.items, eos_id, false));
        // Without prompt-opened [THINK], stray [/THINK] is rejected.
        try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, opened.items, eos_id, false));
    }

    // 3. Canonical [TOOL_CALLS]...[ARGS]{...} (with thought, preamble, parallel calls, and literal tag in JSON).
    {
        var calls: std.ArrayList(u32) = .empty;
        defer calls.deinit(a);
        try calls.append(a, think_open_id);
        try appendAscii(a, &calls, "plan with [TOOL_CALLS] prose");
        try calls.append(a, think_close_id);
        try appendAscii(a, &calls, "Checking.");
        try calls.append(a, call_open_id);
        try appendAscii(a, &calls, "find");
        try calls.append(a, args_open_id);
        try appendAscii(a, &calls, "{\"s\": \"}[TOOL_CALLS]\"}");
        try calls.append(a, call_open_id);
        try appendAscii(a, &calls, "next");
        try calls.append(a, args_open_id);
        try appendAscii(a, &calls, "{\"n\": [1, 2]}");
        try testing.expect(replyEdgesSurvive(a, &tok, &base_prompt, calls.items, eos_id, true));
        // Leaked [TOOL_CALLS] with has_tools=false is stripped on delivery -> must reject.
        try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, calls.items, eos_id, false));
        // Accepted trailing </s> still survives.
        try calls.append(a, eos_id);
        try testing.expect(replyEdgesSurvive(a, &tok, &base_prompt, calls.items, eos_id, true));
    }

    // 4. Rejections: empty, only </s>, non-</s> trailing stop, unclosed [THINK], empty [THINK][/THINK].
    try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, &.{}, eos_id, false));
    try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, &.{eos_id}, eos_id, false));
    try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, &.{ 'o', 'k', alt_eos_id }, alt_eos_id, false));
    try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, &.{ think_open_id, 'x' }, eos_id, false));
    try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, &.{ think_open_id, think_close_id, 'o', 'k' }, eos_id, false));

    // 5. Rejections: whitespace edges on thought, answer, or preamble before [TOOL_CALLS].
    try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, &.{ think_open_id, ' ', 'x', think_close_id, 'o', 'k' }, eos_id, false));
    try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, &.{ think_open_id, '\n', 'x', think_close_id, 'o', 'k' }, eos_id, false));
    try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, &.{ think_open_id, 'x', ' ', think_close_id, 'o', 'k' }, eos_id, false));
    try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, &.{ think_open_id, 'x', '\n', think_close_id, 'o', 'k' }, eos_id, false));
    try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, &.{ think_open_id, 'x', think_close_id, '\n', 'o', 'k' }, eos_id, false));
    try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, &.{ think_open_id, 'x', think_close_id, 'o', 'k', '\n' }, eos_id, false));
    try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, &.{ ' ', 'o', 'k' }, eos_id, false));
    try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, &.{ 'o', 'k', ' ' }, eos_id, false));

    // 6. Rejections: [CALL_ID], duplicate [ARGS], non-canonical JSON spacing, malformed JSON, preamble tail ws.
    {
        var bad_call_id: std.ArrayList(u32) = .empty;
        defer bad_call_id.deinit(a);
        try bad_call_id.append(a, call_open_id);
        try appendAscii(a, &bad_call_id, "f");
        try bad_call_id.append(a, call_id_tok);
        try appendAscii(a, &bad_call_id, "c1");
        try bad_call_id.append(a, args_open_id);
        try appendAscii(a, &bad_call_id, "{}");
        try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, bad_call_id.items, eos_id, true));

        var dup_args: std.ArrayList(u32) = .empty;
        defer dup_args.deinit(a);
        try dup_args.append(a, call_open_id);
        try appendAscii(a, &dup_args, "f");
        try dup_args.append(a, args_open_id);
        try dup_args.append(a, args_open_id);
        try appendAscii(a, &dup_args, "{}");
        try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, dup_args.items, eos_id, true));

        var compact_json: std.ArrayList(u32) = .empty;
        defer compact_json.deinit(a);
        try compact_json.append(a, call_open_id);
        try appendAscii(a, &compact_json, "f");
        try compact_json.append(a, args_open_id);
        try appendAscii(a, &compact_json, "{\"x\":1}");
        try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, compact_json.items, eos_id, true));

        var bad_json: std.ArrayList(u32) = .empty;
        defer bad_json.deinit(a);
        try bad_json.append(a, call_open_id);
        try appendAscii(a, &bad_json, "f");
        try bad_json.append(a, args_open_id);
        try appendAscii(a, &bad_json, "{bad");
        try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, bad_json.items, eos_id, true));

        var ws_preamble: std.ArrayList(u32) = .empty;
        defer ws_preamble.deinit(a);
        try appendAscii(a, &ws_preamble, "ok\n");
        try ws_preamble.append(a, call_open_id);
        try appendAscii(a, &ws_preamble, "f");
        try ws_preamble.append(a, args_open_id);
        try appendAscii(a, &ws_preamble, "{}");
        try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, ws_preamble.items, eos_id, true));

        // 7. Rejections: non-listed added tokens (<s>, [INST], [TOOL_RESULTS]) in thought, prose, or tool args.
        try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, &.{ think_open_id, 'a', inst_open_id, 'b', think_close_id, 'o', 'k' }, eos_id, false));
        try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, &.{ 'a', bos_id, 'b' }, eos_id, false));
        try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, &.{ 'a', tool_results_id, call_open_id, 'f', args_open_id, '{', '}' }, eos_id, true));
        {
            var added_in_args: std.ArrayList(u32) = .empty;
            defer added_in_args.deinit(a);
            try added_in_args.append(a, call_open_id);
            try appendAscii(a, &added_in_args, "f");
            try added_in_args.append(a, args_open_id);
            try appendAscii(a, &added_in_args, "{\"s\": \"");
            try added_in_args.append(a, inst_open_id);
            try appendAscii(a, &added_in_args, "\"}");
            try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, added_in_args.items, eos_id, true));
        }

        // 8. Rejection: swapped delimiter (literal "[ARGS]" in name + real [ARGS] control token inside JSON string).
        {
            var swapped: std.ArrayList(u32) = .empty;
            defer swapped.deinit(a);
            try swapped.append(a, call_open_id);
            try appendAscii(a, &swapped, "fn[ARGS]{\"s\": \"");
            try swapped.append(a, args_open_id);
            try appendAscii(a, &swapped, "\"}");
            try testing.expect(!replyEdgesSurvive(a, &tok, &base_prompt, swapped.items, eos_id, true));
        }
    }
}
