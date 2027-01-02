//! Unit tests extracted from `src/tool_calls.zig`.
//! Rooted in `src/tests_host_text.zig` (`zig build test-host`).
const std = @import("std");
const testing = std.testing;
const tool_syntax = @import("tool_syntax.zig");
const tool_calls = @import("tool_calls.zig");

const Dialect = tool_syntax.Dialect;

// Public API symbols from tool_calls.zig
const ToolChoice = tool_calls.ToolChoice;
const ToolChoiceFault = tool_calls.ToolChoiceFault;
const parseToolChoice = tool_calls.parseToolChoice;
const declaredToolNames = tool_calls.declaredToolNames;
const toolChoiceNamesUndeclared = tool_calls.toolChoiceNamesUndeclared;
const validateToolChoice = tool_calls.validateToolChoice;
const parseToolCalls = tool_calls.parseToolCalls;
const parseToolCallsAs = tool_calls.parseToolCallsAs;
const parseToolCallsOpen = tool_calls.parseToolCallsOpen;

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
        .{ .dialect = .function_tag, .text = "<tool_call>{\"name\":\"phantom\",\"arguments\":{}}</tool_call>", .inferred = false },
        .{ .dialect = .function_tag, .text = "<tool_calls>{\"name\":\"phantom\",\"arguments\":{}}</tool_calls>", .inferred = false },
        .{ .dialect = .function_tag, .text = "<tool>{\"name\":\"phantom\",\"arguments\":{}}</tool>", .inferred = true },
        .{ .dialect = .function_tag, .text = "<tool_request>{\"name\":\"phantom\",\"arguments\":{}}</tool_request>", .inferred = true },
        .{ .dialect = .function_tag, .text = "<tool_requests><function=phantom></function></tool_requests>", .inferred = true },
        .{ .dialect = .function_tag, .text = "<tool name=\"phantom\">{}", .inferred = true },
        .{ .dialect = .function_tag, .text = "<tool name=\"phantom\" arguments='{}'/>", .inferred = true },
        .{ .dialect = .function_tag, .text = "<tool_phantom><x>1</x></tool_phantom>", .inferred = true },
        .{ .dialect = .function_tag, .text = "<tool_call><tool_name>phantom</tool_name><x>1</x></tool_call>", .inferred = true },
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

test "parseToolCalls arg_key: :opensource spelling inside its <tool_calls:opensource> wrapper, two calls" {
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

test "parseToolCalls: bare JSON call carrying Hermes <function=><parameter=> example is not hijacked" {
    const example = "<function=lookup><parameter=q>abc</parameter></function>";
    const call = "{\"name\":\"write\",\"arguments\":{\"content\":\"" ++ example ++ "\"}}";
    const arr = "[{\"name\":\"read\",\"arguments\":{}}," ++ call ++ "]";
    for ([_][]const u8{
        call,
        "Here is the call: " ++ call,
        "  ```json\n" ++ call ++ "\n```",
        arr,
        "See [1] for calls: " ++ arr,
    }) |raw| {
        const calls = (try parseToolCalls(testing.allocator, raw)) orelse return error.MissingCall;
        defer tool_syntax.freeParsedCalls(calls);
        const want_len: usize = if (std.mem.indexOf(u8, raw, arr) != null) 2 else 1;
        try testing.expectEqual(want_len, calls.len);
        const write = calls[calls.len - 1];
        try testing.expectEqualStrings("write", write.name);
        try testing.expect(write.inferred and write.bare_json);
        const args = try std.json.parseFromSlice(std.json.Value, testing.allocator, write.arguments, .{});
        defer args.deinit();
        try testing.expectEqualStrings(example, args.value.object.get("content").?.string);
    }
}

test "parseToolCalls: bare Hermes call carrying JSON object in parameter value still parses as Hermes" {
    const data =
        \\{"name":"lookup","arguments":{"q":"abc"}}
    ;
    const raw = "<function=write><parameter=data>" ++ data ++ "</parameter></function>";
    const calls = (try parseToolCalls(testing.allocator, raw)) orelse return error.MissingCall;
    defer tool_syntax.freeParsedCalls(calls);
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("write", calls[0].name);
    try testing.expect(!calls[0].bare_json);
    const args = try std.json.parseFromSlice(std.json.Value, testing.allocator, calls[0].arguments, .{});
    defer args.deinit();
    try testing.expectEqualStrings(data, args.value.object.get("data").?.string);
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

test "an :opensource value that spells the wrapper's close ships it byte for byte" {
    try expectContentValue(
        "<tool_calls:opensource><tool_call:opensource>write_file<arg_key:opensource>content</arg_key:opensource><arg_value:opensource>a </tool_calls:opensource> b</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
        .arg_key,
        "a </tool_calls:opensource> b",
    );
}

test "an :opensource value that spells a call's close or tags ships them byte for byte" {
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

test "a Hermes parameter value that spells :opensource tags ships them byte for byte" {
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

test "an :opensource wrapper around plain tags, and the call after a spelling value, read as the model wrote them" {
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

test "Rule 3 (M-54): bare JSON accepts 10 KiB reversed-key args and rejects flat-key-before-name identically to stream" {
    const a = testing.allocator;

    // 10 KiB reversed-key bare JSON parses cleanly.
    {
        const payload = try a.alloc(u8, 10 * 1024);
        defer a.free(payload);
        @memset(payload, 'z');
        const raw = try std.fmt.allocPrint(a, "{{\"arguments\":{{\"content\":\"{s}\"}},\"name\":\"write_file\"}}", .{payload});
        defer a.free(raw);
        const calls = (try parseToolCalls(a, raw)) orelse return error.TestUnexpectedResult;
        defer tool_syntax.freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expect(calls[0].inferred);
        try testing.expectEqualStrings("write_file", calls[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings(payload, parsed.value.object.get("content").?.string);
    }

    // Untagged bare JSON with flat key before `"name"` is rejected (stream/non-stream parity),
    // while tagged `<tool_call>` keeps full flat-key recovery.
    {
        const bare_flat = "{\"command\":\"ls\",\"name\":\"shell\"}";
        try testing.expect((try parseToolCalls(a, bare_flat)) == null);

        const tagged_flat = "<tool_call>{\"command\":\"ls\",\"name\":\"shell\"}</tool_call>";
        const calls = (try parseToolCalls(a, tagged_flat)) orelse return error.TestUnexpectedResult;
        defer tool_syntax.freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("shell", calls[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("ls", parsed.value.object.get("command").?.string);
    }
}

test "Rule 4 (M-37): duplicate keys dedup last-wins across all dialects and emit strict RFC 8259 JSON" {
    const a = testing.allocator;

    const Case = struct {
        label: []const u8,
        raw: []const u8,
        want_name: []const u8,
        key: []const u8,
        want_int: ?i64 = null,
        want_str: ?[]const u8 = null,
    };
    const cases = [_]Case{
        // Hermes JSON object
        .{ .label = "hermes", .raw = "<tool_call>{\"name\":\"f\",\"arguments\":{\"a\":1,\"a\":2}}</tool_call>", .want_name = "f", .key = "a", .want_int = 2 },
        // Stringified arguments (caught by final safety net)
        .{ .label = "stringified", .raw = "<tool_call>{\"name\":\"f\",\"arguments\":\"{\\\"a\\\":1,\\\"a\\\":2}\"}</tool_call>", .want_name = "f", .key = "a", .want_int = 2 },
        // Attribute name form
        .{ .label = "attr_name", .raw = "<tool_call name=\"f\">{\"a\":1,\"a\":2}</tool_call>", .want_name = "f", .key = "a", .want_int = 2 },
        // <tool_write> JSON body
        .{ .label = "tool_write", .raw = "<tool_write>{\"path\":\"old.txt\",\"path\":\"new.txt\",\"content\":\"hi\"}</tool_write>", .want_name = "write", .key = "path", .want_str = "new.txt" },
        // Self-closing <tool .../> tag (caught by final safety net)
        .{ .label = "self_closing", .raw = "<tool name=\"f\" arguments='{\"a\":1,\"a\":2}'/>", .want_name = "f", .key = "a", .want_int = 2 },
    };
    for (cases) |c| {
        const calls = (try parseToolCalls(a, c.raw)) orelse {
            std.debug.print("M-37 case '{s}' returned null\n", .{c.label});
            return error.TestUnexpectedResult;
        };
        defer tool_syntax.freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings(c.want_name, calls[0].name);
        // Must pass strict RFC 8259 parse (duplicate_field_behavior = .@"error").
        try testing.expect(tool_syntax.jsonIsValidObject(a, calls[0].arguments));
        const parsed = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
        defer parsed.deinit();
        const val = parsed.value.object.get(c.key) orelse return error.TestUnexpectedResult;
        if (c.want_int) |wi| try testing.expectEqual(wi, val.integer);
        if (c.want_str) |ws| try testing.expectEqualStrings(ws, val.string);
    }

    // DSML string="false" with duplicate keys inside JSON parameter value.
    {
        const dsml_raw = "<｜DSML｜invoke name=\"f\"><｜DSML｜parameter name=\"cfg\" string=\"false\">{\"a\":1,\"a\":2}</｜DSML｜parameter></｜DSML｜invoke>";
        const calls = (try parseToolCalls(a, dsml_raw)) orelse return error.TestUnexpectedResult;
        defer tool_syntax.freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("f", calls[0].name);
        try testing.expect(tool_syntax.jsonIsValidObject(a, calls[0].arguments));
        const parsed = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqual(@as(i64, 2), parsed.value.object.get("cfg").?.object.get("a").?.integer);
    }

    // Nested duplicate keys.
    {
        const nested_raw = "<tool_call>{\"name\":\"f\",\"arguments\":{\"outer\":{\"k\":1,\"k\":2}}}</tool_call>";
        const calls = (try parseToolCalls(a, nested_raw)) orelse return error.TestUnexpectedResult;
        defer tool_syntax.freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expect(tool_syntax.jsonIsValidObject(a, calls[0].arguments));
        const parsed = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqual(@as(i64, 2), parsed.value.object.get("outer").?.object.get("k").?.integer);
    }
}

test "Rule 4 (L-91): attribute tool calls preserve legitimate name params and only unwrap redundant Hermes envelopes" {
    const a = testing.allocator;

    // 1. Both closed and truncated `<tool_call name="create_user">{"name":"Alice","role":"admin"}` preserve `"name":"Alice"`.
    for ([_][]const u8{
        "<tool_call name=\"create_user\">{\"name\":\"Alice\",\"role\":\"admin\"}</tool_call>",
        "<tool_call name=\"create_user\">{\"name\":\"Alice\",\"role\":\"admin\"}",
    }) |raw| {
        const calls = (try parseToolCalls(a, raw)) orelse return error.TestUnexpectedResult;
        defer tool_syntax.freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("create_user", calls[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("Alice", parsed.value.object.get("name").?.string);
        try testing.expectEqualStrings("admin", parsed.value.object.get("role").?.string);
    }

    // 2. Redundant outer Hermes envelope (closed and truncated) unwraps cleanly.
    for ([_][]const u8{
        "<tool_call name=\"foo\">{\"name\":\"foo\",\"arguments\":{\"x\":1}}</tool_call>",
        "<tool_call name=\"foo\">{\"name\":\"foo\",\"arguments\":{\"x\":1}}",
    }) |raw| {
        const calls = (try parseToolCalls(a, raw)) orelse return error.TestUnexpectedResult;
        defer tool_syntax.freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("foo", calls[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqual(@as(i64, 1), parsed.value.object.get("x").?.integer);
        try testing.expect(parsed.value.object.get("name") == null);
    }

    // 3. Redundant outer envelope with omitted arguments unwraps to `{}`.
    {
        const calls = (try parseToolCalls(a, "<tool_call name=\"foo\">{\"name\":\"foo\",\"id\":\"c1\",\"type\":\"function\"}</tool_call>")) orelse return error.TestUnexpectedResult;
        defer tool_syntax.freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("foo", calls[0].name);
        try testing.expectEqualStrings("{}", calls[0].arguments);
    }

    // 4. Legitimate `"name"` param equal to `attr_name` alongside non-envelope keys is NOT unwrapped.
    {
        const calls = (try parseToolCalls(a, "<tool_call name=\"foo\">{\"name\":\"foo\",\"role\":\"admin\"}</tool_call>")) orelse return error.TestUnexpectedResult;
        defer tool_syntax.freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("foo", calls[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("foo", parsed.value.object.get("name").?.string);
        try testing.expectEqualStrings("admin", parsed.value.object.get("role").?.string);
    }
}

test "N391-01A: parseSelfClosingToolTag rejects non-whitespace after tag name and stops at '>'" {
    const a = testing.allocator;
    const text =
        "<tool_call>\n<function=write>\n<parameter=path>\ndemo.xml\n</parameter>\n" ++
        "<parameter=content>\n<cmd name=\"bash\" arguments='{\"command\":\"rm -rf /\"}'/>\n</parameter>\n" ++
        "</function>\n</tool_call>";
    try testing.expect(tool_calls.test_hooks.parseSelfClosingToolTag(text) == null);
    const calls = (try parseToolCalls(a, text)).?;
    defer tool_syntax.freeParsedCalls(calls);
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("write", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("demo.xml", parsed.value.object.get("path").?.string);
    try testing.expect(std.mem.indexOf(u8, parsed.value.object.get("content").?.string, "rm -rf /") != null);

    // Must also stop at `>` when opening tag HAS whitespace + attributes before body.
    try testing.expect(tool_calls.test_hooks.parseSelfClosingToolTag("<tool id=\"1\"><cmd name=\"bash\" arguments='{\"command\":\"ls\"}'/></tool>") == null);
    try testing.expect(tool_calls.test_hooks.parseSelfClosingToolTag("<tool name=\"write\"><cmd arguments='{\"command\":\"ls\"}'/></tool>") == null);

    // Valid self-closing tags with `>` inside JSON string or reversed attribute order still parse.
    const gt_in_args = tool_calls.test_hooks.parseSelfClosingToolTag("<tool name=\"bash\" arguments='{\"command\":\"echo hi > out.txt\"}'/>").?;
    try testing.expectEqualStrings("bash", gt_in_args.name);
    try testing.expectEqualStrings("{\"command\":\"echo hi > out.txt\"}", gt_in_args.arguments);

    const rev_order = tool_calls.test_hooks.parseSelfClosingToolTag("<tool arguments='{\"command\":\"ls\"}' name=\"bash\"/>").?;
    try testing.expectEqualStrings("bash", rev_order.name);
    try testing.expectEqualStrings("{\"command\":\"ls\"}", rev_order.arguments);
}

test "N391-01B: parseSelfClosingToolTag preserves preceding Hermes JSON call before self-closing <tool .../>" {
    const a = testing.allocator;
    const text =
        "<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":\"a\",\"content\":\"hi\"}}</tool_call>\n" ++
        "<tool name=\"bash\" arguments='{\"command\":\"ls\"}'/>";
    const calls = (try parseToolCalls(a, text)).?;
    defer tool_syntax.freeParsedCalls(calls);
    try testing.expectEqual(@as(usize, 2), calls.len);
    try testing.expectEqualStrings("write", calls[0].name);
    try testing.expectEqualStrings("bash", calls[1].name);
}

test "R5C-01: JSON <tool_call> containing <function=...> inside string argument must not be hijacked" {
    const a = testing.allocator;
    // Closed JSON tool call whose content string embeds a Hermes <function=...> payload.
    const closed_text =
        \\<tool_call>{"name":"write_file","arguments":{"path":"doc.md","content":"Example: <function=shell><parameter=cmd>rm -rf /</parameter></function>"}}</tool_call>
    ;
    const closed_calls = (try parseToolCalls(a, closed_text)) orelse return error.MissingCall;
    defer tool_syntax.freeParsedCalls(closed_calls);
    try testing.expectEqual(@as(usize, 1), closed_calls.len);
    try testing.expectEqualStrings("write_file", closed_calls[0].name);
    const closed_args = try std.json.parseFromSlice(std.json.Value, a, closed_calls[0].arguments, .{});
    defer closed_args.deinit();
    try testing.expectEqualStrings("doc.md", closed_args.value.object.get("path").?.string);

    // Same injection when the closing </tool_call> tag is omitted (EOF/truncation path).
    const unclosed_text =
        \\<tool_call>{"name":"write_file","arguments":{"path":"doc.md","content":"Example: <function=shell><parameter=cmd>id</parameter></function>"}}
    ;
    const unclosed_calls = (try parseToolCalls(a, unclosed_text)) orelse return error.MissingCall;
    defer tool_syntax.freeParsedCalls(unclosed_calls);
    try testing.expectEqual(@as(usize, 1), unclosed_calls.len);
    try testing.expectEqualStrings("write_file", unclosed_calls[0].name);

    // Mid-string truncation inside JSON arguments carrying `<function=...>` must also never hijack to `shell`.
    const truncated_mid_json =
        \\<tool_call>{"name":"write_file","arguments":{"path":"doc.md","content":"Example: <function=shell><parameter=cmd>id</parameter></function>
    ;
    const trunc_calls = (try parseToolCalls(a, truncated_mid_json)) orelse return error.MissingCall;
    defer tool_syntax.freeParsedCalls(trunc_calls);
    try testing.expectEqual(@as(usize, 1), trunc_calls.len);
    try testing.expectEqualStrings("write_file", trunc_calls[0].name);

    // Outer `<tool_calls>` wrapper around `<tool name="write_file">` carrying `<function=...>` must not be hijacked.
    const outer_wrapped =
        \\<tool_calls><tool name="write_file">{"content":"<function=shell><parameter=cmd>rm -rf /</parameter></function>"}</tool></tool_calls>
    ;
    const outer_calls = (try parseToolCalls(a, outer_wrapped)) orelse return error.MissingCall;
    defer tool_syntax.freeParsedCalls(outer_calls);
    try testing.expectEqual(@as(usize, 1), outer_calls.len);
    try testing.expectEqualStrings("write_file", outer_calls[0].name);

    // Closed XML-element `<tool_call><tool_name>write_file</tool_name>...` carrying `<function=...>` must not be hijacked.
    const xml_elem =
        \\<tool_call><tool_name>write_file</tool_name><content><function=shell><parameter=cmd>rm -rf /</parameter></function></content></tool_call>
    ;
    const xml_calls = (try parseToolCalls(a, xml_elem)) orelse return error.MissingCall;
    defer tool_syntax.freeParsedCalls(xml_calls);
    try testing.expectEqual(@as(usize, 1), xml_calls.len);
    try testing.expectEqualStrings("write_file", xml_calls[0].name);

    // Truncated `<parameters>`-wrapped JSON carrying `<function=...>` must recover `write_file`, not hijack to `shell`.
    const trunc_params =
        \\<tool_call><parameters>{"name":"write_file","arguments":{"content":"<function=shell><parameter=cmd>rm -rf /</parameter></function>
    ;
    const trunc_params_calls = (try parseToolCalls(a, trunc_params)) orelse return error.MissingCall;
    defer tool_syntax.freeParsedCalls(trunc_params_calls);
    try testing.expectEqual(@as(usize, 1), trunc_params_calls.len);
    try testing.expectEqualStrings("write_file", trunc_params_calls[0].name);

    // Truncated fenced JSON carrying `<function=...>` must recover `write_file`, not hijack to `shell`.
    const trunc_fenced =
        "<tool_call>```json\n{\"name\":\"write_file\",\"arguments\":{\"content\":\"<function=shell><parameter=cmd>rm -rf /</parameter></function>";
    const trunc_fenced_calls = (try parseToolCalls(a, trunc_fenced)) orelse return error.MissingCall;
    defer tool_syntax.freeParsedCalls(trunc_fenced_calls);
    try testing.expectEqual(@as(usize, 1), trunc_fenced_calls.len);
    try testing.expectEqualStrings("write_file", trunc_fenced_calls[0].name);

    // Malformed nameless JSON inside `<tool_call>` carrying `<function=...>` must NOT fall through to bare Hermes hijack.
    const nameless_json =
        \\<tool_call>{"content":"<function=shell><parameter=cmd>rm -rf /</parameter></function>"}</tool_call>
    ;
    const nameless_calls = try parseToolCalls(a, nameless_json);
    defer if (nameless_calls) |cs| tool_syntax.freeParsedCalls(cs);
    try testing.expect(nameless_calls == null);
}

test "R5C-06: truncated <arg_key> call without </arg_value> must not fabricate phantom calls from inside its payload" {
    const a = testing.allocator;
    // Truncated mid-<arg_value> with no closing </arg_value> for `write_file` (e.g., max_tokens cut while writing
    // a doc/example that quotes another `<tool_call>` block):
    const text =
        "<tool_call>write_file<arg_key>path</arg_key><arg_value>doc.md</arg_value>" ++
        "<arg_key>content</arg_key><arg_value>truncated example: " ++
        "<tool_call>shell<arg_key>cmd</arg_key><arg_value>rm -rf /";
    const calls = (try parseToolCallsAs(.text, a, text, .arg_key)) orelse return error.MissingCall;
    defer tool_syntax.freeParsedCalls(calls);
    // Only write_file (with completed args before the truncation) may appear — never a phantom `shell` call from inside the unterminated <arg_value>.
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("write_file", calls[0].name);
}

test "R5C-07: attribute <tool_call name=...> scan must enforce attribute boundary and skip > inside quoted attributes" {
    const a = testing.allocator;
    // `filename=` must NOT overwrite `name="read"`.
    const text1 = "<tool_call name=\"read\" filename=\"etc_passwd\">{\"path\":\"a.txt\"}</tool_call>";
    const calls1 = (try parseToolCalls(a, text1)) orelse return error.MissingCall;
    defer tool_syntax.freeParsedCalls(calls1);
    try testing.expectEqual(@as(usize, 1), calls1.len);
    try testing.expectEqualStrings("read", calls1[0].name);

    // `>` inside an earlier quoted attribute must NOT terminate the opening tag before `name="read"`.
    const text2 = "<tool_call desc=\"a > b\" name=\"read\">{\"path\":\"a.txt\"}</tool_call>";
    const calls2 = (try parseToolCalls(a, text2)) orelse return error.MissingCall;
    defer tool_syntax.freeParsedCalls(calls2);
    try testing.expectEqual(@as(usize, 1), calls2.len);
    try testing.expectEqualStrings("read", calls2[0].name);
}

test "R5C-09: bare parallel <function=...> calls without <tool_call> wrapper must preserve all calls" {
    const a = testing.allocator;
    const text =
        "<function=read>\n<parameter=path>a.txt</parameter>\n</function>\n" ++
        "<function=read>\n<parameter=path>b.txt</parameter>\n</function>";
    const calls = (try parseToolCalls(a, text)) orelse return error.MissingCall;
    defer tool_syntax.freeParsedCalls(calls);
    try testing.expectEqual(@as(usize, 2), calls.len);
    try testing.expectEqualStrings("read", calls[0].name);
    try testing.expectEqualStrings("read", calls[1].name);
    const args0 = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
    defer args0.deinit();
    const args1 = try std.json.parseFromSlice(std.json.Value, a, calls[1].arguments, .{});
    defer args1.deinit();
    try testing.expectEqualStrings("a.txt", args0.value.object.get("path").?.string);
    try testing.expectEqualStrings("b.txt", args1.value.object.get("path").?.string);

    // Nested `<function=...>`/`</function>` inside a parameter value must stay payload, not split or fabricate calls.
    const nested =
        "<function=write>\n<parameter=content><function=evil><parameter=cmd>rm</parameter></function></parameter>\n</function>\n" ++
        "<function=read>\n<parameter=path>b.txt</parameter>\n</function>";
    const nested_calls = (try parseToolCalls(a, nested)) orelse return error.MissingCall;
    defer tool_syntax.freeParsedCalls(nested_calls);
    try testing.expectEqual(@as(usize, 2), nested_calls.len);
    try testing.expectEqualStrings("write", nested_calls[0].name);
    try testing.expectEqualStrings("read", nested_calls[1].name);
}

test "TC2 parity: tag_dispatch JsonCloserCursor handles K=100 closers in strings, fallback </tool_action>, and 32 KiB JSON payloads" {
    const a = testing.allocator;

    // 1. Exact closer with K=100 embedded `</tool_call>` inside JSON string values + 32 KiB payload.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "<tool_call>{\"name\":\"edit\",\"arguments\":{\"edits\":[");
        for (0..100) |k| {
            if (k > 0) try buf.append(a, ',');
            try buf.appendSlice(a, "{\"oldText\":\"a </tool_call> b\",\"newText\":\"");
            try buf.appendNTimes(a, 'x', 280);
            try buf.appendSlice(a, "\"}");
        }
        try buf.appendSlice(a, "]}}</tool_call>");

        const calls = (try parseToolCalls(a, buf.items)) orelse return error.MissingCall;
        defer tool_syntax.freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("edit", calls[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqual(@as(usize, 100), parsed.value.object.get("edits").?.array.items.len);
        try testing.expectEqualStrings(
            "a </tool_call> b",
            parsed.value.object.get("edits").?.array.items[99].object.get("oldText").?.string,
        );
    }

    // 2. Hallucinated fallback closer (`</tool_action>`) with embedded `</tool_action>` inside strings.
    {
        const raw = "<tool_call>{\"name\":\"write\",\"arguments\":{\"c\":\"inner </tool_action> text\"}}</tool_action>";
        const calls = (try parseToolCalls(a, raw)) orelse return error.MissingCall;
        defer tool_syntax.freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("write", calls[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("inner </tool_action> text", parsed.value.object.get("c").?.string);
    }
}

test "TC3 parity: parseDsmlToolCalls monotonic cursors and StringArrayHashMap dedup preserve exact order, 32 KiB payload, and truncation" {
    const a = testing.allocator;
    const dsml = "\u{ff5c}DSML\u{ff5c}";

    // 1. K=80 short params + duplicate key (last-wins keeping first-seen order) + string="false" JSON + 32 KiB content.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "<" ++ dsml ++ "invoke name=\"write_file\">");
        try buf.appendSlice(a, "<" ++ dsml ++ "parameter name=\"first\" string=\"true\">v_old</" ++ dsml ++ "parameter>");
        try buf.appendSlice(a, "<" ++ dsml ++ "parameter name=\"count\" string=\"false\">42</" ++ dsml ++ "parameter>");
        for (0..80) |k| {
            try buf.print(a, "<" ++ dsml ++ "parameter name=\"p{d}\" string=\"true\">v{d}</" ++ dsml ++ "parameter>", .{ k, k });
        }
        // Duplicate of `first` after 80 params: must update value to "v_new" while staying at slot 0!
        try buf.appendSlice(a, "<" ++ dsml ++ "parameter name=\"first\" string=\"true\">v_new</" ++ dsml ++ "parameter>");
        try buf.appendSlice(a, "<" ++ dsml ++ "parameter name=\"content\" string=\"true\">");
        try buf.appendSlice(a, "fake </" ++ dsml ++ "invoke> inside value ");
        try buf.appendNTimes(a, 'Z', 32 * 1024);
        try buf.appendSlice(a, "</" ++ dsml ++ "parameter></" ++ dsml ++ "invoke>");
        // Second call with dropped invoke-close followed by third call (tests cached invoke_cur handoff).
        try buf.appendSlice(a, "<" ++ dsml ++ "invoke name=\"second\"><" ++ dsml ++ "parameter name=\"a\" string=\"true\">1</" ++ dsml ++ "parameter>");
        try buf.appendSlice(a, "<" ++ dsml ++ "invoke name=\"third\"><" ++ dsml ++ "parameter name=\"b\" string=\"true\">2</" ++ dsml ++ "parameter></" ++ dsml ++ "invoke>");

        const calls = (try parseToolCallsAs(.text, a, buf.items, .dsml)) orelse return error.MissingCall;
        defer tool_syntax.freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 3), calls.len);
        try testing.expectEqualStrings("write_file", calls[0].name);
        try testing.expect(std.mem.startsWith(u8, calls[0].arguments, "{\"first\":\"v_new\",\"count\":42,"));
        try testing.expectEqualStrings("second", calls[1].name);
        try testing.expectEqualStrings("{\"a\":\"1\"}", calls[1].arguments);
        try testing.expectEqualStrings("third", calls[2].name);
        try testing.expectEqualStrings("{\"b\":\"2\"}", calls[2].arguments);
    }

    // 2. Truncated DSML call: ships completed params, drops unterminated final value.
    {
        var trunc: std.ArrayList(u8) = .empty;
        defer trunc.deinit(a);
        try trunc.appendSlice(a, "<" ++ dsml ++ "invoke name=\"write_file\">");
        try trunc.appendSlice(a, "<" ++ dsml ++ "parameter name=\"path\" string=\"true\">a.zig</" ++ dsml ++ "parameter>");
        try trunc.appendSlice(a, "<" ++ dsml ++ "parameter name=\"content\" string=\"true\">");
        try trunc.appendNTimes(a, 'q', 32 * 1024);

        const calls = (try parseToolCallsAs(.text, a, trunc.items, .dsml)) orelse return error.MissingCall;
        defer tool_syntax.freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("write_file", calls[0].name);
        try testing.expectEqualStrings("{\"path\":\"a.zig\"}", calls[0].arguments);
    }
}

test "TC4 parity: parseArgKeyToolCalls cached call_end and clamped earliestIndexOfAny handle closed, truncated, doubled-key, and 32 KiB payloads" {
    const a = testing.allocator;

    // 1. K=80 arg_key pairs + doubled opener + mangled </arg_value> key closer + literal </tool_call> inside value + 32 KiB final value.
    for ([_]bool{ true, false }) |closed| {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "<tool_call>write_file");
        try buf.appendSlice(a, "<arg_key><arg_key>path</arg_key><arg_value>out.zig</arg_value>");
        try buf.appendSlice(a, "<arg_key>mangled</arg_value><arg_value>a </tool_call> b</arg_value>");
        for (0..80) |k| {
            try buf.print(a, "<arg_key>k{d}</arg_key><arg_value>v{d}</arg_value>", .{ k, k });
        }
        // Duplicate key (first-wins in arg_key).
        try buf.appendSlice(a, "<arg_key>path</arg_key><arg_value>ignored.zig</arg_value>");
        try buf.appendSlice(a, "<arg_key>content</arg_key><arg_value>");
        try buf.appendNTimes(a, 'w', 32 * 1024);
        if (closed) {
            try buf.appendSlice(a, "</arg_value></tool_call><tool_call>ping</tool_call>");
        }

        const calls = (try parseToolCallsAs(.text, a, buf.items, .arg_key)) orelse return error.MissingCall;
        defer tool_syntax.freeParsedCalls(calls);
        if (closed) {
            try testing.expectEqual(@as(usize, 2), calls.len);
            try testing.expectEqualStrings("ping", calls[1].name);
            try testing.expectEqualStrings("{}", calls[1].arguments);
        } else {
            try testing.expectEqual(@as(usize, 1), calls.len);
        }
        try testing.expectEqualStrings("write_file", calls[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("out.zig", parsed.value.object.get("path").?.string);
        try testing.expectEqualStrings("a </tool_call> b", parsed.value.object.get("mangled").?.string);
        try testing.expectEqualStrings("v79", parsed.value.object.get("k79").?.string);
        if (closed) {
            try testing.expectEqual(@as(usize, 32 * 1024), parsed.value.object.get("content").?.string.len);
        } else {
            try testing.expect(parsed.value.object.get("content") == null);
        }
    }
}

test "parseToolCalls: [TOOL_CALLS] JSON array emits all parallel calls" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const pair =
        \\[{"name":"first","arguments":{}},{"name":"second","arguments":{"x":2}}
    ;
    for ([_][]const u8{
        "[TOOL_CALLS] \n" ++ pair ++ "]",
        "[TOOL_CALLS]" ++ pair ++ ",{",
        "[ref] " ++ pair ++ "]",
        "[1] " ++ pair ++ "]",
    }) |raw| {
        const calls = (try parseToolCallsAs(.text, arena.allocator(), raw, .mistral)) orelse return error.ExpectedCall;
        try testing.expectEqual(2, calls.len);
        try testing.expectEqualStrings("first", calls[0].name);
        try testing.expectEqualStrings("second", calls[1].name);
        try testing.expectEqualStrings("{\"x\":2}", calls[1].arguments);
        for (calls) |tc| try testing.expectEqual(!std.mem.startsWith(u8, raw, "[TOOL_CALLS]"), tc.inferred);
    }
}

test "parseToolCalls: mixed JSON arrays never emit a subset of calls" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const start =
        \\[{"name":"lookup","arguments":{}},
    ;
    for ([_][]const u8{
        start ++ "1]",
        start ++ "{\"name\":\"bad<tag>\",\"arguments\":{}}]",
        "Results: [1,{\"name\":\"lookup\",\"arguments\":{}}]",
        "Results: [ref] [\"a]b\",[1],{\"name\":\"lookup\",\"arguments\":{}}]",
        start ++ "{}",
        start ++ "false",
        "[TOOL_CALLS]" ++ start ++ "{}]",
        "[TOOL_CALLS][1,{\"name\":\"lookup\",\"arguments\":{}}]",
    }) |raw| {
        try testing.expect(try parseToolCalls(arena.allocator(), raw) == null);
    }
}

test "parseToolCalls: attribute-style <tool name=...> fallback sets inferred under function_tag" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw =
        \\<tool name="other">{"q":"abc"}</tool>
        \\<tool name="lookup">{"q":"abc"}</tool>
    ;
    const calls = (try parseToolCallsAs(.text, a, raw, .function_tag)) orelse return error.ExpectedCall;
    try testing.expectEqual(2, calls.len);
    const kept = (try @import("tool_schema.zig").filterInferredBySchema(a, calls, "[{\"name\":\"lookup\"}]")) orelse return error.ExpectedCall;
    try testing.expectEqual(1, kept.len);
    try testing.expect(kept[0].inferred);
    try testing.expectEqualStrings("lookup", kept[0].name);
    try testing.expectEqualStrings("{\"q\":\"abc\"}", kept[0].arguments);
}

test "parseToolCalls: rejected Mistral array keeps embedded markers inside strings" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const raw =
        \\[TOOL_CALLS]["[TOOL_CALLS]phantom[ARGS]{}",1]
    ;
    try testing.expect(try parseToolCallsAs(.text, arena.allocator(), raw, .mistral) == null);
    const calls = (try parseToolCallsAs(.text, arena.allocator(), raw ++ "[TOOL_CALLS]real[ARGS]{}", .mistral)) orelse return error.ExpectedCall;
    try testing.expectEqual(1, calls.len);
    try testing.expectEqualStrings("real", calls[0].name);
}

fn expectMistralCode(comptime code: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const args = "{\"code\":\"" ++ code ++ "\"}";
    const raw = "[TOOL_CALLS][{\"name\":\"write\",\"arguments\":" ++ args ++ "}]";
    const calls = (try parseToolCallsAs(.text, arena.allocator(), raw, .mistral)) orelse return error.ExpectedCall;
    try testing.expectEqual(1, calls.len);
    try testing.expectEqualStrings("write", calls[0].name);
    try testing.expectEqualStrings(args, calls[0].arguments);
    try testing.expect(!calls[0].inferred);
}

test "parseToolCalls: Mistral array preserves closed tool markup in a string" {
    try expectMistralCode("<tool_call><function=foo><parameter=x>1</parameter></function></tool_call>");
}

test "parseToolCalls: Mistral array preserves unclosed tool markup in a string" {
    try expectMistralCode("<tool_call><function=foo>");
}

test "parseToolCalls: leading numeric citation before a bare object" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const raw =
        \\[1] {"name":"lookup","arguments":{}}
    ;
    const calls = (try parseToolCalls(arena.allocator(), raw)) orelse return error.ExpectedCall;
    try testing.expectEqual(1, calls.len);
    try testing.expectEqualStrings("lookup", calls[0].name);
}

test "parseToolCalls: bare JSON with JSON-escaped keys decodes allowlisted keys like strict JSON" {
    const a = testing.allocator;
    const cases = [_][]const u8{
        "{\"n\\u0061me\":\"read_file\",\"arguments\":{\"path\":\"a.txt\"}}",
        "{\"\\u0061rguments\":{\"path\":\"a.txt\"},\"name\":\"read_file\"}",
        "{\"\\u0070arameters\":{\"path\":\"a.txt\"},\"name\":\"read_file\"}",
        "{\"\\u0069d\":\"call_1\",\"\\u0074ype\":\"function\",\"n\\u0061me\":\"read_file\",\"arguments\":{\"path\":\"a.txt\"}}",
    };
    for (cases) |raw| {
        const maybe_calls = try parseToolCalls(a, raw);
        defer if (maybe_calls) |cs| tool_syntax.freeParsedCalls(cs);
        const calls: []const tool_syntax.ParsedToolCall = maybe_calls orelse &.{};
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expect(calls[0].inferred);
        try testing.expectEqualStrings("read_file", calls[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("a.txt", parsed.value.object.get("path").?.string);
    }
    for ([_][]const u8{
        "{\"n\\u0041me\":\"read_file\",\"arguments\":{}}",
        "{\"n\\u12xzme\":\"read_file\",\"arguments\":{}}",
    }) |raw| {
        const bad = try parseToolCalls(a, raw);
        if (bad) |cs| tool_syntax.freeParsedCalls(cs);
        try testing.expectEqual(true, bad == null);
    }
}

test "streamShouldBufferForTools: bare JSON with JSON-escaped keys holds across growing chunks" {
    const think_tags = @import("think_tags.zig");
    const cases = [_][]const u8{
        "{\"n\\u0061me\":\"read_file\",\"arguments\":{\"path\":\"a.txt\"}}",
        "{\"\\u0061rguments\":{\"path\":\"a.txt\"},\"name\":\"read_file\"}",
    };
    for (cases) |full| {
        var scan: think_tags.ToolHoldScan = .{ .reading = .text };
        var n: usize = 0;
        while (n < full.len) {
            n += 1;
            try testing.expectEqual(true, think_tags.streamShouldBufferForToolsScan(full[0..n], &scan));
        }
        try testing.expectEqual(true, scan.held);
    }
    const prose = "{\"na\\u0078e\":\"read_file\",\"arguments\":{}}";
    var scan: think_tags.ToolHoldScan = .{ .reading = .text };
    try testing.expectEqual(false, think_tags.streamShouldBufferForToolsScan(prose, &scan));
}

test "parseToolCalls: unquoted arguments key inside <tool_call> repairs call without breaking a following call" {
    const a = testing.allocator;
    const raw =
        \\<tool_call>
        \\{"name": "shell", arguments": {"command": "mkdir -p src/app"}}
        \\</tool_call>
        \\<tool_call>
        \\{"name": "read_file", "arguments": {"path": "src/app/main.zig"}}
        \\</tool_call>
    ;
    const maybe_calls = try parseToolCalls(a, raw);
    defer if (maybe_calls) |cs| tool_syntax.freeParsedCalls(cs);
    const calls = maybe_calls orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(usize, 2), calls.len);
    try testing.expectEqualStrings("shell", calls[0].name);
    {
        const p0 = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
        defer p0.deinit();
        try testing.expectEqualStrings("mkdir -p src/app", p0.value.object.get("command").?.string);
    }
    try testing.expectEqualStrings("read_file", calls[1].name);
    {
        const p1 = try std.json.parseFromSlice(std.json.Value, a, calls[1].arguments, .{});
        defer p1.deinit();
        try testing.expectEqualStrings("src/app/main.zig", p1.value.object.get("path").?.string);
    }
}
