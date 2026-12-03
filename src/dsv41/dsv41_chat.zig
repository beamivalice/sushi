//! DeepSeek-V4.1's chat face (`arch/chat.zig` reads it): its effort scale, the encoder-pinned template, and the
//! pre-tokenizer its tokenizer.json spells (shared with Hy4-Flash, `tokenizer_deepseek.face`).
const std = @import("std");
const eff = @import("../effort.zig");
const arch_chat = @import("../arch/chat.zig");
const pretok = @import("../text/tokenizer_deepseek.zig");

pub const model_types = [_][]const u8{"deepseek_v41"};

/// The template takes a 1-100 scale; its own three steps are low 50, high 75 and max 100.
pub const effort: eff.Offer = .{ .table = eff.makeSpec("deepseek_v41", "DeepSeek", &.{}, &.{ .{ .word = .low, .value = 50 }, .{ .word = .high, .value = 75 }, .{ .word = .max, .value = 100 } }, true, .{ .default = .high, .rows = .{
    .{ .offered = true },
    .{ .offered = true, .sends = .{ .scale = 50 } },
    .{ .offered = true, .sends = .{ .scale = 62 } },
    .{ .offered = true, .sends = .{ .scale = 75 } },
    .{ .offered = true, .sends = .{ .scale = 87 } },
    .{ .offered = true, .sends = .{ .scale = 100 } },
} }) };

/// The release's image placeholder, which the processor expands into the image's span.
pub const image_atom = "<\xef\xbd\x9cdeepseek_image\xef\xbd\x9c>";

/// The turn the client names the latest reminder under: the encoder renders it as its own header, so only this arch
/// declares the role (`arch_chat.reminderRole`); every other arch refuses it at the render, by name.
pub const reminder_role = "latest_reminder";

/// The quick instructions the encoder writes as a token of their own (`task` on a message), which only this arch's
/// template renders (`arch_chat.taskNames`); every other arch refuses the field at the render, by name.
pub const tasks = arch_chat.task_names;

// The checkpoint's template merges dicts with `**`, which the template engine cannot parse; this one is pinned to the
// encoder.
pub const fixtures = @import("dsv41_fixtures.zig");

pub const pin: arch_chat.Pin = .{ .template = @embedFile("../fixtures/dsv41_chat_template.jinja"), .image_placeholder = image_atom };

pub const pretokenizer = pretok.face;

fn userSide(role: []const u8) bool {
    return std.mem.eql(u8, role, "user") or std.mem.eql(u8, role, "tool");
}

/// The place among `calls` of the call `msg` answers: the last one of its id, or the first's where no call has it.
fn callPlace(msg: anytype, calls: anytype) usize {
    const id = msg.tool_call_id orelse return 0;
    var place: usize = 0;
    for (calls, 0..) |call, i| {
        if (call.id.len > 0 and std.mem.eql(u8, call.id, id)) place = i;
    }
    return place;
}

/// Linearizes tool-result ordering in O(C + |turn|) via a call-id hash index and stable counting sort,
/// keeping every user message in place and preserving relative order for equal places.
fn orderTurnLinear(alloc: std.mem.Allocator, turn: anytype, calls: anytype) !void {
    const Msg = std.meta.Elem(@TypeOf(turn));
    var map: std.StringHashMapUnmanaged(usize) = .empty;
    defer map.deinit(alloc);
    try map.ensureTotalCapacity(alloc, @intCast(calls.len));
    for (calls, 0..) |call, idx| {
        if (call.id.len > 0) map.putAssumeCapacity(call.id, idx);
    }
    if (map.count() == 0) return;

    const counts = try alloc.alloc(usize, calls.len);
    defer alloc.free(counts);
    @memset(counts, 0);

    var tool_count: usize = 0;
    for (turn) |msg| {
        if (!std.mem.eql(u8, msg.role, "tool")) continue;
        const place = if (msg.tool_call_id) |id| (map.get(id) orelse 0) else 0;
        counts[place] += 1;
        tool_count += 1;
    }
    if (tool_count <= 1) return;

    var sum: usize = 0;
    for (counts) |*c| {
        const n = c.*;
        c.* = sum;
        sum += n;
    }

    const sorted = try alloc.alloc(Msg, tool_count);
    defer alloc.free(sorted);
    for (turn) |msg| {
        if (!std.mem.eql(u8, msg.role, "tool")) continue;
        const place = if (msg.tool_call_id) |id| (map.get(id) orelse 0) else 0;
        sorted[counts[place]] = msg;
        counts[place] += 1;
    }

    var k: usize = 0;
    for (turn) |*slot| {
        if (!std.mem.eql(u8, slot.role, "tool")) continue;
        slot.* = sorted[k];
        k += 1;
    }
}

/// Puts each user turn's tool results in the order of the calls they answer, in place, as the release's encoder does
/// before it renders a prompt or collects an image (`sort_tool_results_by_call_order`). The prompt carries no call
/// id, so the model reads a result as the answer of the call at its place. A turn is the user and tool messages in a
/// row, whose user messages keep their places; the calls are those of the last assistant message that made any;
/// results of one place keep their order.
pub fn orderMessages(messages: anytype) void {
    const Msg = std.meta.Elem(@TypeOf(messages));
    var calls: @FieldType(Msg, "tool_calls") = null;
    var i: usize = 0;
    while (i < messages.len) {
        if (!userSide(messages[i].role)) {
            if (std.mem.eql(u8, messages[i].role, "assistant")) if (messages[i].tool_calls) |made| {
                if (made.len > 0) calls = made;
            };
            i += 1;
            continue;
        }
        var end = i;
        while (end < messages.len and userSide(messages[end].role)) end += 1;
        if (calls) |made| {
            const turn = messages[i..end];
            var stack_buf: [4096]u8 = undefined;
            var fba = std.heap.FixedBufferAllocator.init(&stack_buf);
            orderTurnLinear(fba.allocator(), turn, made) catch orderTurnLinear(std.heap.page_allocator, turn, made) catch {
                // OOM fallback: preserve exact ordering semantics in place without allocation.
                const known = for (made) |call| {
                    if (call.id.len > 0) break true;
                } else false;
                if (known) {
                    for (turn, 0..) |msg, at| {
                        if (!std.mem.eql(u8, msg.role, "tool")) continue;
                        const place = callPlace(msg, made);
                        var hole = at;
                        var back = at;
                        while (back > 0) {
                            back -= 1;
                            if (!std.mem.eql(u8, turn[back].role, "tool")) continue;
                            if (callPlace(turn[back], made) <= place) break;
                            turn[hole] = turn[back];
                            hole = back;
                        }
                        turn[hole] = msg;
                    }
                }
            };
        }
        i = end;
    }
}

test "DeepSeek's built-in effort table is the encoder's 1-100 ladder" {
    const d = effort.table.table;
    for ([_]eff.Effort{ .low, .medium, .high, .xhigh, .max }, [_]u8{ 50, 62, 75, 87, 100 }) |w, n| try std.testing.expectEqualDeep(eff.Row{ .offered = true, .sends = .{ .scale = n } }, d.row(w));
}

test "the pinned template and image atom are the encoder's" {
    try std.testing.expectEqualStrings("<\u{ff5c}deepseek_image\u{ff5c}>", image_atom);
    try std.testing.expect(std.mem.indexOf(u8, pin.template, "thinking_mode") != null);
}

test "DeepSeek's Sequence of Splits is read as its own pre-tokenizer, any other spelling is not" {
    if (@import("../arch/registry.zig").ofModelType("deepseek_v41") == null) return error.SkipZigTest;
    const a = std.testing.allocator;
    const j = std.json.fmt;
    const deepseek = try std.fmt.allocPrint(a,
        \\{{"type":"Sequence","pretokenizers":[
        \\{{"type":"Split","pattern":{{"Regex":{f}}},"behavior":"Isolated","invert":false}},
        \\{{"type":"Split","pattern":{{"Regex":{f}}},"behavior":"Isolated","invert":false}},
        \\{{"type":"Split","pattern":{{"Regex":{f}}},"behavior":"Isolated","invert":false}},
        \\{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}}]}}
    , .{ j(pretok.digits_regex, .{}), j(pretok.cjk_regex, .{}), j(pretok.main_regex, .{}) });
    defer a.free(deepseek);
    var d = try std.json.parseFromSlice(std.json.Value, a, deepseek, .{});
    defer d.deinit();
    try std.testing.expect(pretokenizer.matches(d.value));
    try std.testing.expectEqualStrings("deepseek", @tagName(arch_chat.pretokStyleOf(d.value)));

    var other = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"ByteLevel\"}]}", .{});
    defer other.deinit();
    try std.testing.expect(!pretokenizer.matches(other.value));
}

test "the pinned template renders a prompt's text before its last assistant opener the same once the turn is history" {
    // What `dsv41_prefix.snapshotBackoff` stands on: the prompt-end snapshot before the opener is one a follow-up reaches.
    const template_engine = @import("../template/template.zig");
    const a = std.testing.allocator;
    const opener = "<\u{ff5c}Assistant\u{ff5c}>";
    const tools = "[{\"type\": \"function\", \"function\": {\"name\": \"read\", \"description\": \"Read.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\"}}}}}]";
    const call = "{\"role\": \"assistant\", \"content\": \"\", \"reasoning_content\": \"I should read it.\", \"tool_calls\": [{\"id\": \"c1\", \"type\": \"function\", \"function\": {\"name\": \"read\", \"arguments\": {\"path\": \"a.md\"}}}]}";
    const Turn = struct { now: []const u8, next: []const u8, tools: ?[]const u8 = null };
    const turns = [_]Turn{
        .{ .now = "[{\"role\": \"system\", \"content\": \"Be brief.\"}, {\"role\": \"user\", \"content\": \"Hi\"}]", .next = "[{\"role\": \"system\", \"content\": \"Be brief.\"}, {\"role\": \"user\", \"content\": \"Hi\"}, {\"role\": \"assistant\", \"content\": \"Hello.\", \"reasoning_content\": \"A greeting.\"}, {\"role\": \"user\", \"content\": \"More\"}]" },
        .{ .now = "[{\"role\": \"user\", \"content\": \"Hi\"}]", .next = "[{\"role\": \"user\", \"content\": \"Hi\"}, {\"role\": \"user\", \"content\": \"Are you there?\"}]" },
        .{ .tools = tools, .now = "[{\"role\": \"user\", \"content\": \"Read a.md\"}]", .next = "[{\"role\": \"user\", \"content\": \"Read a.md\"}, " ++ call ++ ", {\"role\": \"tool\", \"tool_call_id\": \"c1\", \"content\": \"text\"}]" },
        .{ .tools = tools, .now = "[{\"role\": \"user\", \"content\": \"Read a.md\"}, " ++ call ++ ", {\"role\": \"tool\", \"tool_call_id\": \"c1\", \"content\": \"text\"}]", .next = "[{\"role\": \"user\", \"content\": \"Read a.md\"}, " ++ call ++ ", {\"role\": \"tool\", \"tool_call_id\": \"c1\", \"content\": \"text\"}, {\"role\": \"assistant\", \"content\": \"It says text.\", \"reasoning_content\": \"Done.\"}, {\"role\": \"user\", \"content\": \"Thanks\"}]" },
    };
    for ([_][]const u8{ "{\"thinking_mode\": \"thinking\"}", "{\"thinking_mode\": \"chat\"}" }) |extra| for (turns) |t| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        var diag = template_engine.Diagnostic{};
        const now = try template_engine.renderJson(arena.allocator(), .{ .template = pin.template, .messages_json = t.now, .tools_json = t.tools, .extra_json = extra, .add_generation_prompt = true }, &diag);
        const next = try template_engine.renderJson(arena.allocator(), .{ .template = pin.template, .messages_json = t.next, .tools_json = t.tools, .extra_json = extra, .add_generation_prompt = true }, &diag);
        const at = std.mem.lastIndexOf(u8, now, opener).?;
        // The opener and one think tag end the prompt: the two rows of its last forward.
        const tail = now[at + opener.len ..];
        try std.testing.expect(std.mem.eql(u8, tail, "<think>") or std.mem.eql(u8, tail, "</think>"));
        try std.testing.expect(std.mem.startsWith(u8, next, now[0..at]));
    };
}

const OrderCall = struct { id: []const u8 };
const OrderMsg = struct { role: []const u8, content: []const u8 = "", tool_calls: ?[]const OrderCall = null, tool_call_id: ?[]const u8 = null };

fn expectOrder(want: []const []const u8, got: []const OrderMsg) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| try std.testing.expectEqualStrings(w, g.content);
}

test "orderMessages: a turn's tool results take the order of the calls they answer" {
    const calls = [_]OrderCall{ .{ .id = "a" }, .{ .id = "b" }, .{ .id = "c" } };
    var msgs = [_]OrderMsg{
        .{ .role = "user", .content = "q" },
        .{ .role = "assistant", .content = "calls", .tool_calls = &calls },
        .{ .role = "tool", .content = "C", .tool_call_id = "c" },
        .{ .role = "tool", .content = "A", .tool_call_id = "a" },
        .{ .role = "tool", .content = "B", .tool_call_id = "b" },
    };
    orderMessages(@as([]OrderMsg, &msgs));
    try expectOrder(&.{ "q", "calls", "A", "B", "C" }, &msgs);
}

test "orderMessages: a user message keeps its place, a result of no known call sorts with the first call's, equal places keep their order" {
    const calls = [_]OrderCall{ .{ .id = "a" }, .{ .id = "b" } };
    var msgs = [_]OrderMsg{
        .{ .role = "assistant", .content = "calls", .tool_calls = &calls },
        .{ .role = "tool", .content = "B", .tool_call_id = "b" },
        .{ .role = "user", .content = "also" },
        .{ .role = "tool", .content = "stale", .tool_call_id = "zz" },
        .{ .role = "tool", .content = "none" },
        .{ .role = "tool", .content = "A", .tool_call_id = "a" },
    };
    orderMessages(@as([]OrderMsg, &msgs));
    try expectOrder(&.{ "calls", "stale", "also", "none", "A", "B" }, &msgs);
}

test "M-86: orderMessages linearizes large turns while keeping user positions, last duplicate call id, and stability" {
    const a = std.testing.allocator;
    const n: usize = 512;
    const ids = try a.alloc([]u8, n);
    defer {
        for (ids) |id| a.free(id);
        a.free(ids);
    }
    const calls = try a.alloc(OrderCall, n);
    defer a.free(calls);
    for (0..n) |idx| {
        ids[idx] = try std.fmt.allocPrint(a, "call_{d}", .{idx});
        calls[idx] = .{ .id = ids[idx] };
    }
    // Duplicate id "call_0" at the end must map "call_0" to the LAST place (n - 1).
    calls[n - 1] = .{ .id = ids[0] };

    var msgs = std.ArrayList(OrderMsg).empty;
    defer msgs.deinit(a);
    try msgs.append(a, .{ .role = "assistant", .content = "calls", .tool_calls = calls });
    // Reverse order with user messages anchored in the middle.
    var k: usize = n - 1;
    while (k > 0) {
        k -= 1;
        if (k == 256) try msgs.append(a, .{ .role = "user", .content = "anchor" });
        try msgs.append(a, .{ .role = "tool", .content = ids[k], .tool_call_id = ids[k] });
    }
    // Two unknown results must sort to place 0 in original relative order.
    try msgs.append(a, .{ .role = "tool", .content = "unknown_1", .tool_call_id = "nope" });
    try msgs.append(a, .{ .role = "tool", .content = "unknown_2", .tool_call_id = null });

    orderMessages(msgs.items);
    // User anchor stays at its exact original slot (1 + (510 - 256) = 255).
    try std.testing.expectEqualStrings("user", msgs.items[255].role);
    try std.testing.expectEqualStrings("anchor", msgs.items[255].content);
    // First two tool slots are unknown_1, unknown_2 (place 0), followed by call_1..call_510, then call_0 (last place 511).
    try std.testing.expectEqualStrings("unknown_1", msgs.items[1].content);
    try std.testing.expectEqualStrings("unknown_2", msgs.items[2].content);
    try std.testing.expectEqualStrings("call_1", msgs.items[3].content);
    try std.testing.expectEqualStrings("call_0", msgs.items[msgs.items.len - 1].content);
}

test "orderMessages: the last calls order a later turn past an assistant turn without calls, and a system turn ends a turn" {
    const calls = [_]OrderCall{ .{ .id = "a" }, .{ .id = "b" } };
    var msgs = [_]OrderMsg{
        .{ .role = "assistant", .content = "calls", .tool_calls = &calls },
        .{ .role = "tool", .content = "B1", .tool_call_id = "b" },
        .{ .role = "system", .content = "note" },
        .{ .role = "tool", .content = "A1", .tool_call_id = "a" },
        .{ .role = "assistant", .content = "said" },
        .{ .role = "tool", .content = "B2", .tool_call_id = "b" },
        .{ .role = "tool", .content = "A2", .tool_call_id = "a" },
    };
    orderMessages(@as([]OrderMsg, &msgs));
    try expectOrder(&.{ "calls", "B1", "note", "A1", "said", "A2", "B2" }, &msgs);
}

test "orderMessages: calls without an id order nothing, and results before any call stay as sent" {
    const blank = [_]OrderCall{ .{ .id = "" }, .{ .id = "" } };
    var msgs = [_]OrderMsg{
        .{ .role = "tool", .content = "x", .tool_call_id = "b" },
        .{ .role = "tool", .content = "y", .tool_call_id = "a" },
        .{ .role = "assistant", .content = "calls", .tool_calls = &blank },
        .{ .role = "tool", .content = "B", .tool_call_id = "b" },
        .{ .role = "tool", .content = "A", .tool_call_id = "a" },
    };
    orderMessages(@as([]OrderMsg, &msgs));
    try expectOrder(&.{ "x", "y", "calls", "B", "A" }, &msgs);
}

test "the DeepSeek-V4.1 template renders every encoder case, task and reminder included" {
    if (@import("../arch/registry.zig").ofModelType("deepseek_v41") == null) return error.SkipZigTest;
    const chat = @import("../chat.zig");
    var doc_arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer doc_arena.deinit();
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, doc_arena.allocator(), @embedFile("../fixtures/dsv41_template_cases.json"), .{});
    var cc = chat.ChatConfig{
        .chat_template = pin.template,
        .bos_token = null,
        .eos_token = "<｜end▁of▁sentence｜>",
        .add_bos_token = false,
        .allocator = std.testing.allocator,
        .model_type = "deepseek_v41",
    };
    try cc.compile();
    defer cc.dropCompiled();
    for (doc.array.items) |case| {
        const o = case.object;
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var msgs = std.ArrayList(chat.Message).empty;
        for (o.get("messages").?.array.items) |mv| {
            const m = mv.object;
            var tcs: ?[]const chat.ToolCall = null;
            if (m.get("tool_calls")) |list| {
                var built = std.ArrayList(chat.ToolCall).empty;
                for (list.array.items) |tv| {
                    const f = tv.object.get("function").?.object;
                    const args = f.get("arguments").?;
                    try built.append(a, .{
                        .id = if (tv.object.get("id")) |id| id.string else "",
                        .name = f.get("name").?.string,
                        .arguments = if (args == .string) args.string else try std.json.Stringify.valueAlloc(a, args, .{}),
                    });
                }
                tcs = built.items;
            }
            try msgs.append(a, .{
                .role = m.get("role").?.string,
                .content = if (m.get("content")) |c| (if (c == .string) c.string else "") else "",
                .tool_calls = tcs,
                .tool_call_id = if (m.get("tool_call_id")) |t| (if (t == .string) t.string else null) else null,
                .reasoning_content = if (m.get("reasoning_content")) |r| (if (r == .string) r.string else null) else null,
                .task = if (m.get("task")) |t| (if (t == .string) t.string else null) else null,
            });
        }
        chat.orderMessages("deepseek_v41", msgs.items);
        const effort_v = o.get("reasoning_effort").?;
        const req_effort: ?[]const u8 = if (effort_v == .string) effort_v.string else try std.fmt.allocPrint(a, "{d}", .{effort_v.integer});
        const tools: ?[]const u8 = if (o.get("tools").? == .null) null else try std.json.Stringify.valueAlloc(a, o.get("tools").?, .{});
        const got = try chat.renderChatTemplate(a, msgs.items, &cc, tools, null, std.mem.eql(u8, o.get("thinking_mode").?.string, "thinking"), req_effort, false);
        if (!std.mem.eql(u8, got, o.get("expected").?.string)) {
            std.debug.print("\ndsv41 case {s} differs\n", .{o.get("label").?.string});
            try std.testing.expectEqualStrings(o.get("expected").?.string, got);
        }
    }
}
