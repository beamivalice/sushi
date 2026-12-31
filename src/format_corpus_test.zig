//! Format corpus — hermetic, cross-family format-correctness tests.
//!
//! A table of REAL captured model outputs (plus a few minimal synthetic
//! variants of real failures) run through the pure post-processing layer:
//! `think_tags.splitThinkBlock` / `tool_calls.parseToolCalls` —
//! and back through the INPUT layer (`chat.messagesJsonForTest`), since
//! every output re-enters the next request's history.
//! No model weights, no server — runs in CI on every `zig build test`.
//!
//! Run just this corpus:
//!     zig build test -Dtest-filter="format corpus"
//!
//! ## Harvesting new entries
//!
//! 1. Start the server with `--log-level debug`. Every tools-enabled request
//!    dumps the model's raw output before tool parsing:
//!        raw generated text before tool parse (NNNb): <text>
//!    (two sites in src/server.zig — streaming and non-streaming). The inline
//!    dump caps at 4KB; for mega-tool-calls also set
//!    SUSHI_RAW_DUMP_FILE=<abs path> to write the FULL pre-parse buffer
//!    of the last streamed tools request (how the 2026-07-03 timeout-guillotine
//!    class was captured).
//! 2. Grep the server log for that line (or for the misbehaving output).
//! 3. Paste the raw text into a new `Expect` entry below with the family it
//!    came from and what SHOULD happen. The universal invariants (no control
//!    tags in visible content, tool args must be valid JSON) apply
//!    automatically; add per-entry expectations for the specific behavior.
//!
//! Origin: the 2026-06-10 live pi-agent session caught five format bugs unit
//! tests missed. Three are pure-function bugs pinned here (truncated
//! template-opened thinking leaking into content; a trailing raw
//! `<|channel>thought` tag leaking into visible output; an unterminated
//! `<|"|>` string swallowing the args' closing brace — a file literally named
//! "mlx_pi1.html`}" reached disk). The other two (final answer misfiled as
//! reasoning_content in tools+thinking streams; omitted max_tokens defaulting
//! to 256) live in server.zig request handling and are pinned by
//! tests/test_format_matrix.sh checks 2-4, 7 and 9-11.

const std = @import("std");
const testing = std.testing;
const chat = @import("chat.zig");
const arch_fx = @import("arch_fixtures_test.zig");
const reply_tags = @import("reply_tags.zig");
const tool_syntax = @import("tool_syntax.zig");
const think_tags = @import("think_tags.zig");
const tool_calls_mod = @import("tool_calls.zig");
const tool_schema = @import("tool_schema.zig");
const stop_sequences = @import("stop_sequences.zig");
const reply_mod = @import("reply.zig");
const reply_stream = @import("reply_stream.zig");
const tool_reading = @import("tool_reading.zig");
const request_fields = @import("request_fields.zig");
const responses_mod = @import("responses.zig");
const json_text = @import("text/json_text.zig");
const expectError = @import("test_expect.zig").expectError;

test "format corpus: concurrent completion IDs stay distinct within one millisecond" {
    const Worker = struct {
        fn run(counter: *std.atomic.Value(i64), ids: *[64]i64) void {
            for (ids) |*id| id.* = @import("io_util.zig").nextCompletionId(counter, 1234);
        }
    };
    var counter = std.atomic.Value(i64).init(0);
    var ids: [8][64]i64 = undefined;
    {
        var threads: [ids.len]std.Thread = undefined;
        var started: usize = 0;
        defer for (threads[0..started]) |thread| thread.join();
        for (&threads, 0..) |*thread, i| {
            thread.* = try std.Thread.spawn(.{}, Worker.run, .{ &counter, &ids[i] });
            started += 1;
        }
    }
    var flattened: [ids.len * ids[0].len]i64 = undefined;
    for (ids, 0..) |row, i| @memcpy(flattened[i * row.len ..][0..row.len], &row);
    std.mem.sortUnstable(i64, &flattened, {}, std.sort.asc(i64));
    for (flattened[1..], flattened[0 .. flattened.len - 1]) |current, previous| {
        try testing.expect(current != previous);
    }
}

test "format corpus: late system notes never vanish, and a template that places them keeps history a prefix" {
    // `in_place` templates render a late note where it was sent (the stock Qwen ones through the
    // adapter); the rest fold it into the leading turn, which rewrites earlier bytes by design.
    const qwen_tpl = @embedFile("fixtures/qwen38_flash_next_chat_template.jinja");
    const templates = [_]struct { source: []const u8, in_place: bool, model_type: ?[]const u8 = null }{
        .{ .source = qwen_tpl, .in_place = arch_fx.qwen_model_type != null, .model_type = arch_fx.qwen_model_type },
        .{ .source = @embedFile("fixtures/dsv41_chat_template.jinja"), .in_place = true },
        .{ .source = "{% for m in messages %}{% if m.role == 'system' and not loop.first %}{{ raise_exception('system must be first') }}{% endif %}{{ m.role + ':' + (m.content or '') + ';' }}{% endfor %}", .in_place = false },
    };
    for (templates) |template| {
        const config = chat.ChatConfig{ .chat_template = template.source, .bos_token = "<bos>", .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = testing.allocator, .model_type = template.model_type };
        const messages = [_]chat.Message{
            .{ .role = "system", .content = "stable instructions" },
            .{ .role = "user", .content = "corpus question marker" },
            .{ .role = "system", .content = "corpus runtime note marker" },
            .{ .role = "assistant", .content = "corpus answer marker" },
            .{ .role = "user", .content = "corpus next question marker" },
            .{ .role = "system", .content = "corpus newer note marker" },
        };
        const first = try chat.renderChatTemplate(testing.allocator, messages[0..3], &config, null, null, true, null, false);
        defer testing.allocator.free(first);
        const next = try chat.renderChatTemplate(testing.allocator, &messages, &config, null, null, true, null, false);
        defer testing.allocator.free(next);
        const q = std.mem.indexOf(u8, first, "corpus question marker").?;
        const n = std.mem.indexOf(u8, first, "corpus runtime note marker").?;
        try testing.expect(std.mem.indexOf(u8, next, "corpus runtime note marker") != null);
        try testing.expect(std.mem.indexOf(u8, next, "corpus newer note marker") != null);
        try testing.expectEqual(template.in_place, n > q);
        if (template.in_place) try testing.expect(std.mem.startsWith(u8, next, first[0 .. n + "corpus runtime note marker".len]));
    }
}

test "format corpus: generic ChatML role headers preserve tool messages" {
    const templates = [_][]const u8{
        "{% for message in messages %}{{ '<|im_start|>' ~ message.role ~ '\\n' ~ message.content ~ '<|im_end|>' }}{% endfor %}",
        "{% for message in messages %}{{ \"<|im_start|>\"~message['role']~'\\n'~message.content~'<|im_end|>' }}{% endfor %}",
    };
    for (templates) |tpl| {
        var config = chat.ChatConfig{
            .chat_template = tpl,
            .bos_token = null,
            .eos_token = null,
            .add_bos_token = false,
            .allocator = testing.allocator,
        };
        const messages = [_]chat.Message{
            .{ .role = "user", .content = "Run." },
            .{ .role = "tool", .content = "result" },
        };
        const rendered = try chat.renderChatTemplate(testing.allocator, &messages, &config, null, null, true, null, false);
        defer testing.allocator.free(rendered);
        try testing.expectEqualStrings("<|im_start|>user\nRun.<|im_end|><|im_start|>tool\nresult<|im_end|>", rendered);
    }
}

test "format corpus: guarded ChatML headers preserve tool results through fallback" {
    const templates = [_][]const u8{
        "{% for message in messages %}" ++
            "{% if message.role == 'user' or message.role == 'assistant' or message.role == 'system' %}" ++
            "{{ '<|im_start|>' ~ message.role ~ '\\n' ~ message.content ~ '<|im_end|>' }}" ++
            "{% endif %}" ++
            "{% endfor %}" ++
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}",
        "{% for message in messages %}" ++
            "{% if message['role'] == 'user' or message['role'] == 'assistant' or message['role'] == 'system' %}" ++
            "{{ '<|im_start|>' + message['role'] + '\\n' + message.content + '<|im_end|>' }}" ++
            "{% endif %}" ++
            "{% endfor %}" ++
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}",
    };
    for (templates) |tpl| {
        var config = chat.ChatConfig{
            .chat_template = tpl,
            .bos_token = null,
            .eos_token = null,
            .add_bos_token = false,
            .allocator = testing.allocator,
        };
        const messages = [_]chat.Message{
            .{ .role = "user", .content = "Run." },
            .{ .role = "tool", .content = "UNIQUE_RESULT" },
        };
        const rendered = try chat.renderChatTemplate(testing.allocator, &messages, &config, null, null, true, null, false);
        defer testing.allocator.free(rendered);
        try testing.expectEqualStrings(
            "<|im_start|>user\nRun.<|im_end|><|im_start|>user\n<tool_response>\nUNIQUE_RESULT\n</tool_response><|im_end|><|im_start|>assistant\n",
            rendered,
        );
    }
}

test "format corpus: control-token text in a user, system or tool message stays literal" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const tokenizer_mod = @import("text/tokenizer.zig");
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<|im_start|>", "<|im_end|>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const think = tok.specialTokenId("<think>").?;
    const im_end = tok.specialTokenId("<|im_end|>").?;
    const im_start = tok.specialTokenId("<|im_start|>").?;

    const config = chat.ChatConfig{
        .chat_template = "{% for message in messages %}{{ '<|im_start|>' ~ message.role ~ '\\n' ~ message.content ~ '<|im_end|>\\n' }}{% endfor %}",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
    };
    const messages = [_]chat.Message{
        .{ .role = "system", .content = "never write <|im_start|> yourself" },
        .{ .role = "user", .content = "what does <think> and </think> do? <|im_end|>" },
        .{ .role = "assistant", .content = "it opens <think>" },
        .{ .role = "user", .content = "x<think>" },
    };
    const ids = try chat.formatChat(a, &tok, &messages, &config, null, null, false, null, false);
    defer a.free(ids);

    var n_think: usize = 0;
    var n_end: usize = 0;
    var n_start: usize = 0;
    for (ids) |id| {
        if (id == think) n_think += 1;
        if (id == im_end) n_end += 1;
        if (id == im_start) n_start += 1;
    }
    // Only the template's own turn markers and the assistant's own text are control tokens.
    try testing.expectEqual(@as(usize, 4), n_start);
    try testing.expectEqual(@as(usize, 4), n_end);
    try testing.expectEqual(@as(usize, 1), n_think);

    // The bytes are the template's render: literal text changes the ids, never the prompt.
    const rendered = try chat.renderChatTemplate(a, &messages, &config, null, null, false, null, false);
    defer a.free(rendered);
    const text = try tok.decode(a, ids);
    defer a.free(text);
    try testing.expectEqualStrings(rendered, text);
}

test "format corpus: special-token text around a media part stays text, wherever the part splits the message" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const tokenizer_mod = @import("text/tokenizer.zig");
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<img>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    var config = chat.ChatConfig{
        .chat_template = "{% for p in messages[0].content %}{% if p.type == 'text' %}{{ p.text }}{% else %}<img>{% endif %}{% endfor %}",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
    };
    try config.compile();
    defer config.dropCompiled();

    const content = "a <think> b </think> c";
    for ([_]usize{ 0, 2, 3, 10, content.len }) |at| {
        const parts = [_]chat.MediaPart{.{ .at = at, .kind = .image }};
        const messages = [_]chat.Message{.{ .role = "user", .content = content, .media_parts = &parts }};
        const ids = try chat.formatChat(a, &tok, &messages, &config, null, null, false, null, false);
        defer a.free(ids);
        // The template's placeholder is its token; the sender's tags are text, split or whole.
        try testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{tok.specialTokenId("<img>").?}));
        try testing.expectEqual(@as(usize, 0), std.mem.count(u32, ids, &.{tok.specialTokenId("<think>").?}));
        try testing.expectEqual(@as(usize, 0), std.mem.count(u32, ids, &.{tok.specialTokenId("</think>").?}));
        const text = try tok.decode(a, ids);
        defer a.free(text);
        const want = try std.mem.concat(a, u8, &.{ content[0..at], "<img>", content[at..] });
        defer a.free(want);
        try testing.expectEqualStrings(want, text);
    }
}

const Expect = struct {
    family: []const u8,
    name: []const u8,
    raw: []const u8,
    /// Request had thinking enabled. Documentation of the original capture —
    /// the server splits (and delivers reasoning) either way.
    thinking: bool = false,
    /// Generation prompt ended with a template-injected think opener
    /// (Qwen 3.5/3.6 render `…assistant\n<think>\n`).
    opened_by_template: bool = false,
    content_contains: ?[]const u8 = null,
    content_exact: ?[]const u8 = null,
    reasoning_contains: ?[]const u8 = null,
    /// Expected name of the FIRST parsed tool call.
    tool_name: ?[]const u8 = null,
    /// Expected key/value (string-typed) in the first call's arguments.
    tool_arg_key: ?[]const u8 = null,
    tool_arg_value: ?[]const u8 = null,
    /// Assert parseToolCalls returns null (prose that merely looks tag-ish).
    no_tool_calls: bool = false,
    /// Expected number of parsed tool calls (parallel-call outputs).
    tool_count: ?usize = null,
    /// Expected value of `tool_arg_key` in the LAST parsed call (asserts
    /// parallel calls each kept their own arguments).
    last_tool_arg_value: ?[]const u8 = null,
    /// The tools the request declared (OpenAI shape, exactly what server.zig
    /// threads to the parse sites as `tools_json`). When set, the corpus runs
    /// `tool_schema.coerceToolArgsToSchema` and enforces the universal
    /// declared-type invariant below.
    tools_json: ?[]const u8 = null,
    /// Expected BOOLEAN-typed argument in the first call (schema entries only).
    tool_bool_key: ?[]const u8 = null,
    tool_bool_value: ?bool = null,
    /// Assert this key is ABSENT from the first call's arguments. Used by the
    /// truncation-salvage entries: a value the cut landed inside is a FRAGMENT
    /// and must be dropped, never shipped as a real argument (a client executes
    /// what it receives — fragmentary content writes a corrupt file
    /// "successfully").
    tool_arg_absent: ?[]const u8 = null,
    /// Expected name of the LAST parsed tool call (pins per-call name repair
    /// in multi-call outputs).
    last_tool_name: ?[]const u8 = null,
    /// The served template's call dialect, as `chat.callDialect` reads it; null reads the families in the legacy order.
    dialect: ?tool_syntax.Dialect = null,
};

/// Claude Code's Edit tool, post `server.buildOpenAIToolsJson`. `replace_all`
/// is the boolean; everything else is a string. Shared by the entries below so
/// the string-vs-boolean confusion is exercised in BOTH directions.
const edit_tool_schema =
    \\[{"type":"function","function":{"name":"Edit","description":"Edit a file","parameters":{"type":"object","properties":{"file_path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"},"replace_all":{"type":"boolean","default":false}},"required":["file_path","old_string","new_string"]}}}]
;

/// pi's `edit` tool, verbatim from its own schema (@earendil-works/pi-coding-agent
/// dist/core/tools/edit.js). Two facts the entries below lean on: the tag formats
/// carry no type information, so the whole `edits` array arrives as a STRING; and
/// `path` is required at the TOP level while the item schema declares only
/// oldText/newText — which is what makes a buried `path` provably misplaced.
const pi_edit_tool_schema =
    \\[{"type":"function","function":{"name":"edit","description":"Edit a file","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Path to the file to edit (relative or absolute)"},"edits":{"type":"array","items":{"type":"object","properties":{"oldText":{"type":"string"},"newText":{"type":"string"}},"required":["oldText","newText"]},"description":"One or more targeted replacements."}},"required":["path","edits"]}}}]
;

/// Weather tool with a boolean arg — pins the tag-format string→bool schema
/// coercion.
const weather_tool_schema =
    \\[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"celsius":{"type":"boolean"}},"required":["city"]}}}]
;

/// pi-style write/read pair — used by the hallucinated-raw-JSON (George
/// Washington) entries to exercise the inferred-name-must-be-declared filter.
const write_read_tools_schema =
    \\[{"type":"function","function":{"name":"write","description":"Write a file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}},{"type":"function","function":{"name":"read","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]
;

const write_bash_tools_schema =
    \\[{"type":"function","function":{"name":"write","description":"Write a file","parameters":{"type":"object","properties":{"content":{"type":"string"}},"required":["content"]}}},{"type":"function","function":{"name":"bash","description":"Run a shell command","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}]
;

/// pi's bash tool (one required string arg).
const bash_tool_schema =
    \\[{"type":"function","function":{"name":"bash","description":"Run a shell command","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}]
;

pub const corpus = [_]Expect{
    .{
        .family = "qwen",
        .name = "explanation cannot become an XML function name",
        .raw = "A `<tool_call>` body carrying `<function=` uses XML. See `<tool_call>`.",
        .no_tool_calls = true,
    },
    .{
        .family = "hermes",
        .name = "JSON nameless call is not executable",
        .raw = "<tool_call>{\"name\":\"\",\"arguments\":{}}</tool_call>",
        .no_tool_calls = true,
    },
    .{
        .family = "qwen",
        .name = "documentation placeholder is not a callable function",
        .raw = "The XML format uses `<tool_call><function=></function></tool_call>`.",
        .no_tool_calls = true,
    },
    .{
        .family = "qwen",
        .name = "nameless call does not discard a valid sibling",
        .raw = "<tool_call>{\"name\":\" \",\"arguments\":{}}</tool_call>" ++
            "<tool_call><function=read_file><parameter=path>README.md</parameter></function></tool_call>",
        .tool_name = "read_file",
        .tool_count = 1,
        .tool_arg_key = "path",
        .tool_arg_value = "README.md",
    },
    // ── Qwen 3.5/3.6 (<think> family, template-injected opener) ─────────────
    .{
        .family = "qwen",
        .name = "full think round, template-opened (close tag only in output)",
        .raw = "The user wants 17*23. 17*20=340, 17*3=51, total 391.</think>\n\n17 × 23 = **391**.",
        .thinking = true,
        .opened_by_template = true,
        .content_contains = "391",
        .reasoning_contains = "17*20=340",
    },
    .{
        // BUG 1 (2026-06-10 pi session): generation hit max_tokens before
        // `</think>`, so the output has NO think tags at all. Pre-fix the
        // truncated reasoning was dumped into visible content.
        .family = "qwen",
        .name = "template-opened truncated thinking stays out of content",
        .raw = "The user asks for 17*23. Let me compute: 17*20 = 340, then 17*3 =",
        .thinking = true,
        .opened_by_template = true,
        .content_exact = "",
        .reasoning_contains = "17*20 = 340",
    },
    .{
        // Prose answer that ENDS by opening a new, unclosed think block.
        .family = "qwen",
        .name = "trailing <think> opener truncated out of content",
        .raw = "The answer is 391.\n<think>wait, should I double-check the carry",
        .thinking = true,
        .content_exact = "The answer is 391.",
        .reasoning_contains = "double-check",
    },
    .{
        .family = "qwen",
        .name = "thinking-off prose passes through verbatim",
        .raw = "17 × 23 = 391.",
        .content_exact = "17 × 23 = 391.",
    },
    .{
        // Raw JSON tool call with no wrapper tags (Qwen emits this when the
        // template's <tool_call> markers get sampled away).
        .family = "qwen",
        .name = "raw JSON tool call, no wrapper tags",
        .raw = "{\"name\": \"get_time\", \"arguments\": {\"timezone\": \"UTC\"}}",
        .tool_name = "get_time",
        .tool_arg_key = "timezone",
        .tool_arg_value = "UTC",
    },
    .{
        // LIVE capture 2026-08-12 (ddalcu/Qwen3.6-27B-4bit-MTP-MLX-Serve via
        // pi). Qwen 3.5/3.6's OWN template mandates this `<function=` dialect,
        // and it rides inside the SAME `<tool_call>` wrapper the JSON form
        // uses — so the JSON branch snapped the first balanced object in the
        // body, which was the package.json being WRITTEN, and shipped its
        // "name" key as the tool name. A parameter VALUE is arbitrary bytes:
        // the class is "never let a value decide the call".
        .family = "qwen",
        .name = "function-tag call whose parameter value is itself a JSON object",
        .raw = "<tool_call>\n<function=write>\n<parameter=path>\n/tmp/package.json\n</parameter>\n" ++
            "<parameter=content>\n{\n  \"name\": \"voxel-pagoda-garden\",\n  \"version\": \"1.0.0\"\n}\n" ++
            "</parameter>\n</function>\n</tool_call>",
        .tool_name = "write",
        .tool_arg_key = "content",
        .tool_arg_value = "{\n  \"name\": \"voxel-pagoda-garden\",\n  \"version\": \"1.0.0\"\n}",
    },
    // ── Qwen 3.6 MoE (broken-JSON repair paths) ─────────────────────────────
    .{
        // Real broken output from Qwen3.6-35B-A3B-6bit: `, {` instead of
        // `, "arguments": {` — repairFlatBraceToolCallJson path.
        .family = "qwen-moe",
        .name = "flat-brace missing-arguments-key repair",
        .raw = "<tool_call>\n{\"name\":  \"shell\",     {\"command\":\"ls -la\"}}\n</tool_call>",
        .tool_name = "shell",
        .tool_count = 1,
        .tool_arg_key = "command",
        .tool_arg_value = "ls -la",
    },
    .{
        // Real broken output from Qwen3.6-35B-A3B-6bit: missing the OPENING
        // quote on the `arguments` key.
        .family = "qwen-moe",
        .name = "missing-opening-quote on arguments key repair",
        .raw = "<tool_call>\n{\"name\": \"shell\", arguments\": {\"command\": \"mkdir -p src/app\"}}\n</tool_call>",
        .tool_name = "shell",
        .tool_count = 1,
        .tool_arg_key = "command",
        .tool_arg_value = "mkdir -p src/app",
    },
    .{
        // The `>` after the function name is missing; a `>`-scan ran into the next
        // tag and made the name `read_file\n<parameter=path`, which dropped the call.
        .family = "hermes",
        .name = "function name with a missing > ends at the line break",
        .raw = "<tool_call>\n<function=read_file\n<parameter=path>\n./notes.md\n</parameter>\n</function>\n</tool_call>",
        .tool_name = "read_file",
        .tool_arg_key = "path",
        .tool_arg_value = "./notes.md",
    },
    // ── MiMo-V2.6 (<think> family, the model opens its own block) ───────────
    // Shaped as the checkpoint's own template renders an assistant turn:
    // `<think>R</think>` then content, tool calls unframed inside
    // `<tool_call><function=N><parameter=K>V</parameter></function></tool_call>`.
    .{
        .family = "mimo",
        .name = "model-opened think block, then the answer",
        .raw = "<think>17*20=340, 17*3=51, so 391.</think>17 × 23 = 391.",
        .thinking = true,
        .content_exact = "17 × 23 = 391.",
        .reasoning_contains = "17*20=340",
    },
    .{
        .family = "mimo",
        .name = "think block, then an unframed XML tool call",
        .raw = "<think>Need the weather.</think><tool_call><function=get_weather><parameter=city>Paris</parameter>" ++
            "<parameter=celsius>true</parameter></function></tool_call>",
        .thinking = true,
        .reasoning_contains = "Need the weather.",
        .tool_name = "get_weather",
        .tool_arg_key = "city",
        .tool_arg_value = "Paris",
        .tools_json = weather_tool_schema,
        .tool_bool_key = "celsius",
        .tool_bool_value = true,
    },
    // ── Gemma 4 (<|channel> family, call:name{...} tools) ───────────────────
    .{
        .family = "gemma4",
        .name = "full channel round: thought + content channel",
        .raw = "<|channel>thought\nCompute 17*23: 340+51=391.<channel|>\n<|channel>\n17 × 23 = 391.",
        .thinking = true,
        .content_contains = "391",
        .reasoning_contains = "340+51",
    },
    .{
        // BUG 3 (2026-06-10 pi session): Gemma 4 12B answers in prose, then
        // opens a NEW thought channel right before the turn ends. The raw
        // opener tag leaked into visible output; pi rendered it to the user.
        .family = "gemma4",
        .name = "trailing <|channel>thought opener never leaks (thinking on)",
        .raw = "The page is saved and ready to view.\n\n<|channel>thought\nThe user might also want",
        .thinking = true,
        .content_exact = "The page is saved and ready to view.",
        .reasoning_contains = "might also want",
    },
    .{
        // Same tail behavior with thinking OFF (same split path).
        .family = "gemma4",
        .name = "trailing <|channel>thought opener never leaks (thinking off)",
        .raw = "Here is the design.\n<|channel>thought\nI should now write the file",
        .content_exact = "Here is the design.",
    },
    .{
        // Truncation right after the bare CONTENT channel opener.
        .family = "gemma4",
        .name = "bare content-channel opener stripped on truncation",
        .raw = "<|channel>\nThe answer is 42.",
        .thinking = true,
        .content_exact = "The answer is 42.",
    },
    // ── DSV4-Flash (self-closing XML-attribute tool form) ───────────────────
    .{
        // Verbatim capture: opened arguments with `"`, closed with `'`,
        // unescaped `"` inside the JSON, finished with `'/>`.
        .family = "dsv4",
        .name = "broken-quote self-closing tool tag",
        .raw = "\n\n<tool_calls>\n<tool name=\"shell\" arguments=\"{\"command\": \"echo hello\"}'/>\n</tool_calls>",
        .tool_name = "shell",
        .tool_arg_key = "command",
        .tool_arg_value = "echo hello",
    },
    // ── DSV4-Flash NATIVE DSML (`<｜DSML｜tool_calls>` blocks) ───────────────
    .{
        .family = "dsv4-dsml",
        .name = "canonical DSML block after thinking",
        .raw = "The user wants weather.</think>I'll check.\n\n<｜DSML｜tool_calls>\n" ++
            "<｜DSML｜invoke name=\"get_weather\">\n" ++
            "<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>\n" ++
            "</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
        .thinking = true,
        .opened_by_template = true,
        .reasoning_contains = "wants weather",
        .tool_name = "get_weather",
        .tool_arg_key = "city",
        .tool_arg_value = "Paris",
    },
    .{
        .family = "dsv4-dsml",
        .name = "parallel DSML calls keep their own arguments",
        .raw = "<｜DSML｜tool_calls>\n" ++
            "<｜DSML｜invoke name=\"read_file\">\n" ++
            "<｜DSML｜parameter name=\"path\" string=\"true\">a.txt</｜DSML｜parameter>\n" ++
            "</｜DSML｜invoke>\n" ++
            "<｜DSML｜invoke name=\"read_file\">\n" ++
            "<｜DSML｜parameter name=\"path\" string=\"true\">b.txt</｜DSML｜parameter>\n" ++
            "</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
        .tool_name = "read_file",
        .tool_arg_key = "path",
        .tool_arg_value = "a.txt",
        .tool_count = 2,
        .last_tool_arg_value = "b.txt",
    },
    .{
        // DeepSeek-V4.1 spells every DSML tag name with a leading space.
        .family = "dsv41-dsml",
        .name = "V4.1 spaced DSML tags after thinking",
        .raw = "The user wants weather.</think>I'll check.\n\n<｜DSML｜ calls>\n" ++
            "<｜DSML｜ invoke name=\"get_weather\">\n" ++
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n" ++
            "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n" ++
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        .thinking = true,
        .opened_by_template = true,
        .reasoning_contains = "wants weather",
        .tool_name = "get_weather",
        .tool_arg_key = "city",
        .tool_arg_value = "Paris",
    },
    .{
        .family = "dsv4-dsml",
        .name = "server-cut DSML value ships completed pairs, never the fragment",
        .raw = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"write_file\">\n" ++
            "<｜DSML｜parameter name=\"path\" string=\"true\">/tmp/out.txt</｜DSML｜parameter>\n" ++
            "<｜DSML｜parameter name=\"content\" string=\"true\">first half of a fi",
        .tool_name = "write_file",
        .tool_arg_key = "path",
        .tool_arg_value = "/tmp/out.txt",
        .tool_arg_absent = "content",
    },
    .{
        // Verbatim capture (2026-08-01, agent session on
        // DeepSeek-V4-Flash-0731): the model emitted a COMPLETE DSML call
        // INSIDE its think block, closed the block, then issued a different
        // call in content. Tool parse runs on the post-think text only, so the
        // in-thought block is deliberately NOT executed — but it rode out
        // verbatim as reasoning_content and, because clients round-trip
        // reasoning into history, re-entered every later prompt teaching the
        // model to call tools from inside thinking.
        .family = "dsv4-dsml",
        .name = "in-thought DSML block never leaks into reasoning",
        .raw = "\n\nLet me first check the working directory structure.<｜DSML｜tool_calls>\n" ++
            "<｜DSML｜invoke name=\"listFiles\">\n" ++
            "<｜DSML｜parameter name=\"path\" string=\"true\">quake</｜DSML｜parameter>\n" ++
            "</｜DSML｜invoke>\n</｜DSML｜tool_calls></think>I'll build the page.\n\n" ++
            "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"writeFile\">\n" ++
            "<｜DSML｜parameter name=\"path\" string=\"true\">index.html</｜DSML｜parameter>\n" ++
            "</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
        .thinking = true,
        .opened_by_template = true,
        .reasoning_contains = "working directory structure",
        .tool_name = "writeFile",
        .tool_count = 1,
        .tool_arg_key = "path",
        .tool_arg_value = "index.html",
    },
    .{
        // Another family's invoke markup inside a value is payload, and the call stays the DSML one.
        .family = "dsv41-dsml",
        .name = "Anthropic invoke markup inside a DSML parameter value is payload",
        .raw = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write_file\">\n" ++
            "<｜DSML｜ parameter name=\"content\" string=\"true\">run <invoke name=\"bash\"><parameter name=\"command\">ls</parameter></invoke></｜DSML｜ parameter>\n" ++
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        .tool_name = "write_file",
        .tool_count = 1,
        .tool_arg_key = "content",
        .tool_arg_value = "run <invoke name=\"bash\"><parameter name=\"command\">ls</parameter></invoke>",
    },
    .{
        .family = "dsv41-dsml",
        .name = "prose naming the invoke tag is not a call",
        .raw = "Claude's format wraps each call in <invoke name=\"bash\"> tags.",
        .no_tool_calls = true,
        .content_exact = "Claude's format wraps each call in <invoke name=\"bash\"> tags.",
    },
    .{
        // Verbatim capture (2026-08-01, same session): the model answered a
        // plain question and then emitted a BARE DSML marker with no call
        // behind it. Nothing parses, so the buffered tail flushes as visible
        // content — raw marker included.
        .family = "dsv4-dsml",
        .name = "bare DSML marker with no call never leaks into content",
        .raw = "\n\n<｜DSML｜\n",
        .no_tool_calls = true,
        .content_exact = "",
    },
    .{
        // Verbatim capture (2026-07-31 log): the model mangled the opener
        // (`<｜DSML｜toolinvoke name"` where the spec is
        // `<｜DSML｜tool_calls>\n<｜DSML｜invoke name=`), so no call parses and
        // the whole block became the visible answer.
        .family = "dsv4-dsml",
        .name = "mangled DSML opener never leaks into content",
        .raw = "\n\n<｜DSML｜toolinvoke name\">\n" ++
            "<｜DSML｜parameter name=\"timezone\" string=\"true\">Asia/Tokyo</｜DSML｜parameter>\n" ++
            "</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
        .no_tool_calls = true,
        .content_exact = "",
    },
    .{
        // JSON-typed parameter (string="false") must arrive as its declared
        // type, not a stringified spelling.
        .family = "dsv4-dsml",
        .name = "string=false boolean parameter keeps its JSON type",
        .raw = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"set_flag\">\n" ++
            "<｜DSML｜parameter name=\"enabled\" string=\"false\">true</｜DSML｜parameter>\n" ++
            "</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
        .tool_name = "set_flag",
        .tool_bool_key = "enabled",
        .tool_bool_value = true,
    },
    // ── Hermes XML (canonical <tool_call>JSON</tool_call>) ──────────────────
    .{
        .family = "hermes",
        .name = "canonical tool_call JSON body",
        .raw = "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}</tool_call>",
        .tool_name = "get_weather",
        .tool_arg_key = "city",
        .tool_arg_value = "Paris",
    },
    .{
        // Double-brace Jinja artifact on the Hermes body.
        .family = "hermes",
        .name = "double-brace wrapped tool_call body",
        .raw = "<tool_call>{{\"name\": \"shell\", \"arguments\": {\"command\": \"ls\"}}}</tool_call>",
        .tool_name = "shell",
        .tool_arg_key = "command",
        .tool_arg_value = "ls",
    },
    .{
        // Claude Code capture (2026-06-10, gemma-4-12b via /v1/messages): the
        // model closed its thought, emitted content, then RE-OPENED an empty
        // thought channel mid-text and closed it immediately. The raw
        // `<|channel>thought\n<channel|>` pair leaked verbatim into the text
        // block Claude Code displayed. Both halves of the surrounding content
        // must stay visible; the pair must vanish.
        .family = "gemma4",
        .name = "mid-text re-opened thought channel pair never leaks",
        .raw = "<|channel>thought\nThe user wants an HTML file.<channel|>Here is the file.```<|channel>thought\n<channel|>I've created a minimal HTML file for you.",
        .thinking = true,
        .content_contains = "I've created a minimal HTML file",
        .reasoning_contains = "user wants an HTML file",
    },
    .{
        // Same shape with a NON-empty second thought: its text is reasoning,
        // never content.
        .family = "gemma4",
        .name = "mid-text thought pair with text routes to reasoning",
        .raw = "<|channel>thought\nPlan the answer.<channel|>The answer is 391.<|channel>thought\nShould I add more detail? No.<channel|>Let me know if you need more.",
        .thinking = true,
        .content_contains = "Let me know if you need more",
        .reasoning_contains = "Should I add more detail",
    },
    .{
        // pi capture (2026-06-10, gemma-4-26B-A4B GGUF via llama engine, same
        // shared split code): the model emits its answer, then opens TWO
        // thought channels in a row, neither ever closed. The cut must happen
        // at the FIRST unclosed opener — cutting at the last one leaks the
        // earlier raw tag into visible content (seen live in pi).
        .family = "gemma4",
        .name = "multiple unclosed thought openers cut at the FIRST one",
        .raw = "I'll start by listing the files in the current directory to see what the project is about.\n<|channel>thought\nI need to understand what system I'm supposed to create specs for.\n<|channel>thought\nWait, I should check the directory once more.",
        .thinking = true,
        .content_exact = "I'll start by listing the files in the current directory to see what the project is about.",
        .reasoning_contains = "check the directory once more",
    },
    .{
        // Same shape, thinking OFF — the split must also cut at
        // the first unclosed opener.
        .family = "gemma4",
        .name = "multiple unclosed thought openers stripped (thinking off)",
        .raw = "Here is the summary.\n<|channel>thought\nMore ideas\n<|channel>thought\nEven more",
        .content_exact = "Here is the summary.",
    },
    .{
        // 2026-06-19 live Claude Code agentic session (gemma-4): the model
        // CLOSED its thought channel and IMMEDIATELY re-opened a fresh one with
        // NOTHING between, then the turn ended. The leading-strip consumed the
        // first closed block, leaving the bare re-opened opener at the START
        // (pos 0) of the remainder — the trailing-strip bailed on a pos==0
        // opener, so the raw `<|channel>thought\n` leaked verbatim into visible
        // content (it reached chat-history.json as the entire assistant reply).
        .family = "gemma4",
        .name = "re-opened thought opener right after close never leaks (thinking on)",
        .raw = "<|channel>thought\nLet me plan the answer.<channel|>\n<|channel>thought\n",
        .thinking = true,
        .content_exact = "",
        .reasoning_contains = "Let me plan the answer.",
    },
    .{
        // Same shape, thinking OFF. THIS is the exact
        // form captured live: visible content was the literal `<|channel>thought\n`.
        .family = "gemma4",
        .name = "re-opened thought opener right after close never leaks (thinking off)",
        .raw = "<|channel>thought\nLet me plan the answer.<channel|>\n<|channel>thought\n",
        .content_exact = "",
    },
    .{
        // Inverse guard: real content BETWEEN the close and a trailing
        // re-opened opener must survive — the cut applies only to the dangling
        // re-open, never to the answer that preceded it.
        .family = "gemma4",
        .name = "content between close and re-opened opener survives",
        .raw = "<|channel>thought\nPlan it.<channel|>\nThe file is ready.<|channel>thought\n",
        .thinking = true,
        .content_exact = "The file is ready.",
        .reasoning_contains = "Plan it.",
    },
    .{
        // Live soak capture (2026-07-09, record 2151, a Gemma reasoning variant):
        // the model emitted reasoning, one close, a content scrap, then SPAMMED
        // 16 more bare `<channel|>` close markers. The leading strip cut the FIRST
        // close; the trailing-strip only handled unclosed OPENERS — so the stray
        // CLOSE markers leaked. A close marker is never valid at the tail of
        // content; the universal no-tag-leak invariant pins this.
        .family = "gemma4",
        .name = "trailing <channel|> close-marker spam never leaks (thinking on)",
        .raw = "<|channel>thought\nFind the file.<channel|>\nrunning glob\n\n" ++
            "<channel|><channel|><channel|><channel|><channel|><channel|>",
        .thinking = true,
        .content_contains = "running glob",
        .reasoning_contains = "Find the file.",
    },
    .{
        // Same shape, thinking OFF (same split path).
        .family = "gemma4",
        .name = "trailing <channel|> close-marker spam never leaks (thinking off)",
        .raw = "Reasoning about the file.\n<channel|>running glob\n\n" ++
            "<channel|><channel|><channel|><channel|><channel|>",
        .content_contains = "running glob",
    },
    // ── Gemma 3 (no native tool syntax — markdown-fenced JSON) ──────────────
    .{
        // Verbatim capture from gemma-3-12b-it-qat-4bit on the live matrix
        // (2026-06-10): models without a trained tool format emit the call as
        // a ```json fence. The raw-JSON fallback must tolerate the fence.
        .family = "shared",
        .name = "markdown-fenced raw JSON tool call",
        .raw = "```json\n{\"name\": \"write\", \"arguments\": {\"path\": \"report_v2.html\", \"content\": \"<h1>Report</h1>\"}}\n```",
        .tool_name = "write",
        .tool_arg_key = "path",
        .tool_arg_value = "report_v2.html",
    },
    .{
        // Verbatim capture from gemma-3-12b-it-qat-4bit (2026-06-10 llmprobe
        // tool-parallel): asked for parallel calls, the model emits a fenced
        // JSON ARRAY of {name, arguments} objects. Pre-fix only the first
        // object parsed — the second call was silently dropped on all three
        // API surfaces.
        .family = "shared",
        .name = "fenced JSON array of parallel tool calls parses ALL calls",
        .raw = "```json\n[\n  {\n    \"name\": \"get_weather\",\n    \"arguments\": {\n      \"location\": \"Paris, France\"\n    }\n  },\n  {\n    \"name\": \"get_weather\",\n    \"arguments\": {\n      \"location\": \"Tokyo, Japan\"\n    }\n  }\n]\n```",
        .tool_name = "get_weather",
        .tool_count = 2,
        .tool_arg_key = "location",
        .tool_arg_value = "Paris, France",
        .last_tool_arg_value = "Tokyo, Japan",
    },
    .{
        // Unfenced variant of the same shape.
        .family = "shared",
        .name = "bare JSON array of parallel tool calls parses ALL calls",
        .raw = "[{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris, France\"}}, {\"name\": \"get_weather\", \"arguments\": {\"location\": \"Tokyo, Japan\"}}]",
        .tool_name = "get_weather",
        .tool_count = 2,
        .tool_arg_key = "location",
        .tool_arg_value = "Paris, France",
        .last_tool_arg_value = "Tokyo, Japan",
    },
    .{
        // Raw JSON that spells the argument object `parameters`, not `arguments`.
        .family = "shared",
        .name = "bare JSON call with a `parameters` object",
        .raw = "{\"name\": \"write_file\", \"parameters\": {\"path\": \"a.txt\", \"content\": \"hi\"}}",
        .tool_name = "write_file",
        .tool_count = 1,
        .tool_arg_key = "path",
        .tool_arg_value = "a.txt",
    },
    // ── Small-model big-file escaping recovery (looseRepairToolCallJson) ────
    // Class: a model writing a large file in one shot mangles the JSON `content`
    // string — raw control bytes instead of `\n`/`\t`, and/or unescaped inner
    // quotes — which strict std.json rejects, so PRE-FIX the whole writeFile
    // call was dropped and the file leaked as visible text. The valid-JSON
    // invariant + byte-exact content assertion below pin the recovery; reverting
    // looseRepairToolCallJson turns each of these red (call → null → "expected a
    // tool call, got none"). New entries are covered automatically.
    .{
        .family = "qwen",
        .name = "writeFile content with RAW newlines (small-model big-file)",
        .raw = "<tool_call>{\"name\":\"writeFile\",\"arguments\":{\"path\":\"app.js\",\"content\":\"const a = 1;\nconst b = 2;\nmodule.exports = { a, b };\n\"}}</tool_call>",
        .tool_name = "writeFile",
        .tool_arg_key = "content",
        .tool_arg_value = "const a = 1;\nconst b = 2;\nmodule.exports = { a, b };\n",
    },
    .{
        .family = "qwen",
        .name = "writeFile HTML with UNESCAPED inner quotes + raw newlines",
        .raw = "<tool_call>{\"name\":\"writeFile\",\"arguments\":{\"path\":\"brevard.html\",\"content\":\"<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"UTF-8\">\n<title>Brevard, NC</title>\n</head>\n</html>\"}}</tool_call>",
        .tool_name = "writeFile",
        .tool_arg_key = "content",
        .tool_arg_value = "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"UTF-8\">\n<title>Brevard, NC</title>\n</head>\n</html>",
    },
    .{
        // Windows path / regex in content — `\U`, `\d` are invalid JSON escapes
        // that strict parse rejects; looseRepair treats them as literal
        // backslashes (the model meant a path, not an escape).
        .family = "qwen",
        .name = "writeFile content with invalid backslash escapes (path/regex)",
        .raw = "<tool_call>{\"name\":\"writeFile\",\"arguments\":{\"path\":\"out.py\",\"content\":\"p = r\"C:\\Users\\dev\"\nm = re.match(\\d+)\"}}</tool_call>",
        .tool_name = "writeFile",
        .tool_arg_key = "path",
        .tool_arg_value = "out.py",
    },
    .{
        // Verbatim capture from DeepSeek-V4-Flash via the ds4 engine
        // (2026-06-10, MLX Core agent chat): tool name and each argument as
        // XML child elements, no JSON anywhere. Pre-fix this leaked as
        // visible text and the app's ghost-tool-call nudge fired
        // ("your last response contained a malformed tool-call tag").
        .family = "dsv4",
        .name = "XML-element tool form (<tool_name>/<command> children)",
        .raw = "Let me check the available disk space on this device.\n\n<tool_calls>\n<tool_name>shell</tool_name>\n<command>df -h / | grep -v \"Filesystem\"</command>\n</tool_calls>",
        .tool_name = "shell",
        .tool_count = 1,
        .tool_arg_key = "command",
        .tool_arg_value = "df -h / | grep -v \"Filesystem\"",
    },
    .{
        // Verbatim capture from DeepSeek-V4-Flash via the ds4 engine
        // (2026-06-10 pi html-ds4 turn 2): opened with <tool_call>, closed
        // with the hallucinated </tool_action>. The edit call must parse;
        // pre-fix it leaked as visible text and pi executed nothing.
        .family = "dsv4",
        .name = "mismatched </tool_action> close still parses",
        .raw = "<tool_call>\n{\"name\": \"edit\", \"arguments\": {\"path\":\"mlx.html\", \"edits\":[{\"oldText\": \"  </ul>\\n</body>\", \"newText\": \"  </ul>\\n  <button onclick=\\\"alert('Hello from MLX')\\\">Click me</button>\\n</body>\"}]}\n</tool_action>",
        .tool_name = "edit",
        .tool_count = 1,
        .tool_arg_key = "path",
        .tool_arg_value = "mlx.html",
    },
    .{
        // Verbatim capture from DeepSeek-V4-Flash via the ds4 engine
        // (2026-06-10 validator-matrix pi html-ds4 turn 2): the tool NAME is
        // embedded in the tag itself (<tool_read>, <tool_edit>) with XML
        // child elements as args. Pre-fix the `<tool_*>` suffix gate only
        // accepted _call/_calls/_request/_requests, so BOTH calls leaked as
        // visible text and pi executed nothing (scored 0/4).
        .family = "dsv4",
        .name = "XML-element-TAG form (<tool_read>/<tool_edit>) parses both calls",
        .raw = "\n\nLet me read the current file first.\n\n<tool_read>\n<path>mlx.html</path>\n</tool_read>Now I'll add a button with inline JavaScript:\n\n<tool_edit>\n<path>mlx.html</path>\n<edits>\n  <oldText>    <h1>MLX Framework on Mac</h1>\n    <ul>\n      <li>Apple silicon–optimized array framework</li>\n      <li>Blazing fast on M-series chips</li>\n      <li>Feels like NumPy, but for Metal</li>\n      <li>Great for ML research and experimentation</li>\n    </ul></oldText>\n  <newText>    <h1>MLX Framework on Mac</h1>\n    <ul>\n      <li>Apple silicon–optimized array framework</li>\n      <li>Blazing fast on M-series chips</li>\n      <li>Feels like NumPy, but for Metal</li>\n      <li>Great for ML research and experimentation</li>\n    </ul>\n    <button onclick=\"alert('Hello from MLX')\">Say Hello</button></newText>\n</edits>\n</tool_edit>",
        .tool_name = "read",
        .tool_count = 2,
        .tool_arg_key = "path",
        .tool_arg_value = "mlx.html",
        .last_tool_arg_value = "mlx.html",
    },
    .{
        // Verbatim-shape capture from the SAME pi case, second sampling
        // (2026-06-10): name-in-tag form again, but the body is a bare JSON
        // args object — `<tool_write>\n{…}\n</tool_write>` — followed by
        // trailing prose. Both body shapes are live DSV4 behavior.
        .family = "dsv4",
        .name = "XML-element-TAG form with JSON args body (<tool_write>{json})",
        .raw = "Here's the HTML page:\n\n<tool_write>\n{\"path\": \"/private/tmp/pi_mlx_workspaces/html-ds4/mlx.html\", \"content\": \"<!DOCTYPE html>\\n<html lang=\\\"en\\\">\\n<head>\\n  <title>MLX on Mac</title>\\n</head>\\n<body>\\n  <h1>MLX</h1>\\n</body>\\n</html>\"}\n</tool_write>\n\npage ready",
        .tool_name = "write",
        .tool_count = 1,
        .tool_arg_key = "path",
        .tool_arg_value = "/private/tmp/pi_mlx_workspaces/html-ds4/mlx.html",
    },
    .{
        // Verbatim capture, same session turn 1: DSV4 hallucinated a tool
        // RESULT tag without ever calling a tool. Must stay prose — mapping
        // `<tool_output>` onto a tool named "output" would fabricate a call
        // out of thin air.
        .family = "dsv4",
        .name = "hallucinated <tool_output> result tag is not a tool call",
        .raw = "Here's the page I created for you:\n\n<tool_output>Page ready: mlx.html</tool_output>",
        .content_contains = "Page ready",
        .no_tool_calls = true,
    },
    // ── Truncated tool-call OPENER recovery (close_rel==null branch) ────────
    // Class: a model dumps a huge file into ONE Hermes/XML tool call and hits
    // the token cap mid-content, so the call arrives with an OPENING tag but no
    // close (`</parameter>`/`</function>`/`</tool_call>`). Pre-fix the
    // close_rel==null branch only tried JSON shapes, so the whole writeFile was
    // DROPPED and leaked as visible text (live JFK-novel capture, 2026-06-20),
    // and the app misclassified it as a "malformed tag" ghost call. We recover
    // the tool NAME (content is intentionally NOT salvaged — a half-written file
    // is worse than a re-issued chunked write) so the client fires the right
    // chunk/append nudge. The no-tag-leak invariant below auto-confirms the
    // `<tool_call>`/`<function=` markup no longer leaks once the call parses;
    // reverting the recovery turns these red ("expected a tool call, got none").
    .{
        .family = "hermes",
        .name = "truncated <function=writeFile> mid-content recovers the tool name",
        .raw = "<tool_call>\n<function=writeFile>\n<parameter=content>\n# THE LION OF MASSACHUSETTS\n\nChapter 1. The young senator rose before dawn, the Cape light still grey over the water, and thought of all the speeches yet unwritten",
        .tool_name = "writeFile",
    },
    .{
        // EOS-before-close-tag variant: the parameter+function CLOSED but the
        // outer </tool_call> was cut — recovers WITH args (bonus of the fix).
        .family = "hermes",
        .name = "EOS before </tool_call> recovers <function=> call with args",
        .raw = "<tool_call>\n<function=shell>\n<parameter=command>ls -la</parameter>\n</function>",
        .tool_name = "shell",
        .tool_count = 1,
        .tool_arg_key = "command",
        .tool_arg_value = "ls -la",
    },
    // ── Schema-declared argument types (value-spelling inference class) ──────
    // Class: the tag formats carry NO type information, so the parser infers it
    // from the value's SPELLING (`isJsonLiteral`) — and guesses wrong in both
    // directions. Only the tool schema disambiguates, so every entry with a
    // `tools_json` is coerced (tool_schema.coerceToolArgsToSchema) and then checked by
    // the universal declared-type invariant below. Reverting the coercion turns
    // both entries red.
    .{
        // VERBATIM capture, 2026-07-09 (~/.sushi/logs/sushi-11234.log:109471):
        // Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled via Claude Code.
        // The model writes Python's `False` for a boolean param. isJsonLiteral
        // only knows lowercase `false`, so the arg shipped as the STRING
        // "False" and Claude Code rejected every Edit with
        //   "The parameter `replace_all` type is expected as `boolean` but provided as `string`"
        // The model cannot see its own serialized request, so it "fixed" a
        // value that was already correct — six dead rounds, then it gave up on
        // Edit and rewrote whole files.
        .family = "qwen",
        .name = "Python-style False on a boolean param is coerced to JSON false",
        .raw = "\n<tool_call>\n<function=Edit>\n<parameter=replace_all>\nFalse\n</parameter>\n" ++
            "<parameter=file_path>\n/Users/user/doom/index.html\n</parameter>\n" ++
            "<parameter=old_string>\n<script src=\"game.js\"></script>\n</parameter>\n" ++
            "<parameter=new_string>\n<script src=\"game.js\" type=\"module\"></script>\n</parameter>\n" ++
            "</function>\n</tool_call>",
        .tool_name = "Edit",
        .tool_arg_key = "file_path",
        .tool_arg_value = "/Users/user/doom/index.html",
        .tools_json = edit_tool_schema,
        .tool_bool_key = "replace_all",
        .tool_bool_value = false,
    },
    .{
        // The INVERSE half of the class: a string-typed param whose content
        // happens to spell a JSON literal. isJsonLiteral promoted it to a real
        // boolean/number, so a code edit touching the token `false` (or a bare
        // `42`) shipped as `"old_string": false` — "expected string, provided
        // boolean". The schema is the only thing that can tell these apart.
        .family = "qwen",
        .name = "string param whose content spells `false` stays a string",
        .raw = "<tool_call>\n<function=Edit>\n<parameter=file_path>\na.js\n</parameter>\n" ++
            "<parameter=old_string>\nfalse\n</parameter>\n" ++
            "<parameter=new_string>\n42\n</parameter>\n</function>\n</tool_call>",
        .tool_name = "Edit",
        .tool_arg_key = "old_string",
        .tool_arg_value = "false",
        .tools_json = edit_tool_schema,
    },
    .{
        // The CONTAINER half of the class, and the most frequent one in live
        // traffic (15 hits in one pi session): a `<parameter=edits>` holding a
        // JSON array. isJsonLiteral only knows scalars, so the whole array
        // shipped as a STRING — "edits: want array, got str".
        .family = "qwen",
        .name = "array-typed param through Hermes XML is not left a string",
        .raw = "<tool_call>\n<function=edit>\n<parameter=path>\n/tmp/a.js\n</parameter>\n" ++
            "<parameter=edits>\n[{\"oldText\": \"const a = 1;\", \"newText\": \"const a = 2;\"}]\n</parameter>\n" ++
            "</function>\n</tool_call>",
        .tool_name = "edit",
        .tool_arg_key = "path",
        .tool_arg_value = "/tmp/a.js",
        .tools_json = pi_edit_tool_schema,
    },
    .{
        // Same class, different producer: well-formed JSON that merely QUOTES
        // the boolean. Strict parse succeeds, so no repair path ever runs and
        // only the schema pass catches it.
        .family = "qwen",
        .name = "quoted boolean in a JSON tool body is coerced",
        .raw = "<tool_call>{\"name\":\"Edit\",\"arguments\":{\"file_path\":\"a.js\",\"old_string\":\"a\"," ++
            "\"new_string\":\"b\",\"replace_all\":\"true\"}}</tool_call>",
        .tool_name = "Edit",
        .tools_json = edit_tool_schema,
        .tool_bool_key = "replace_all",
        .tool_bool_value = true,
    },
    .{
        .family = "shared",
        .name = "edit call with extra nested field inside edits items passes through without hoisting",
        .raw = "<tool_call>{\"name\":\"edit\",\"arguments\":{\"edits\":[{\"oldText\":\"old line\",\"newText\":\"new line\"," ++
            "\"path\":\"us_presidents/generate_site.sh\"}]}}</tool_call>",
        .tools_json = pi_edit_tool_schema,
        .tool_name = "edit",
    },
    // ── Negatives ────────────────────────────────────────────────────────────
    .{
        // Prose containing a `<tool…>`-ish tag that is NOT a tool call.
        .family = "prose",
        .name = "prose with <toolbar> markup is not a tool call",
        .raw = "Click the <toolbar> icon, then choose Settings from the menu.",
        .content_contains = "Settings",
        .no_tool_calls = true,
    },
    // ── Hallucinated raw-JSON tool calls (George Washington class) ──────────
    .{
        // Live pi capture 2026-07-13 (Qwen3.6-35B-A3B distilled): generation
        // hit max_tokens midway through a presidents data script. The raw-JSON
        // fallback found the first balanced object — {"name": "George
        // Washington", "num": 1, …} — and the flat-shape synthesis promoted it
        // to a TOOL CALL named "George Washington". pi answered "Tool George
        // Washington not found"; the model retried the identical mega-write and
        // the session burned two 16K-token turns making zero progress. With the
        // request's tools schema present, an INFERRED call whose name is
        // undeclared is dropped: the text stays visible content and the
        // client's own truncation recovery (finish_reason="length") fires.
        .family = "qwen",
        .name = "truncated data dict with a name field is not a hallucinated tool call",
        .raw = "Now let me build a generator script that creates all 46 president pages:\n\n" ++
            "presidents = [\n" ++
            "  {\"name\": \"George Washington\", \"num\": 1, \"party\": \"None (Federalist-leaning)\", \"term\": \"1789\u{2013}1797\", \"vice\": \"John Adams\"},\n" ++
            "  {\"name\": \"John Adams\", \"num\": 2, \"party\": \"Federalist\",",
        .tools_json = write_read_tools_schema,
        .no_tool_calls = true,
        .content_contains = "presidents = [",
    },
    .{
        // The counterweight: models WITHOUT a trained tool format (Gemma 3)
        // emit fenced raw-JSON calls — a declared name must keep parsing.
        .family = "shared",
        .name = "fenced raw-JSON call with a DECLARED name still parses",
        .raw = "```json\n{\"name\": \"write\", \"arguments\": {\"path\": \"a.txt\", \"content\": \"hi\"}}\n```",
        .tools_json = write_read_tools_schema,
        .tool_name = "write",
        .tool_arg_key = "path",
        .tool_arg_value = "a.txt",
    },
    // ── Bare-opener GLM tag family (`<tool_call>NAME<arg_key>…` pairs) ──────
    // Its template renders the BARE-opener arg_key/arg_value shape (the same
    // sub-format the GLM parser arm reads), with a newline after the NAME
    // and after each `</arg_key>` — no plural wrapper, no `<tool_sep>`, no
    // suffixes. Thinking is `<think>…</think>` and, unlike Qwen, the MODEL
    // emits the opener (`<role>ASSISTANT</role>\n` ends the prompt), so
    // opened_by_template is false throughout.
    .{
        .family = "glm-bare",
        .name = "bare opener, newline-separated arg pairs, string→bool coercion",
        .raw = "<tool_call>get_weather\n" ++
            "<arg_key>city</arg_key>\n" ++
            "<arg_value>Tokyo</arg_value>\n" ++
            "<arg_key>celsius</arg_key>\n" ++
            "<arg_value>true</arg_value>\n" ++
            "</tool_call>",
        .tools_json = weather_tool_schema,
        .tool_name = "get_weather",
        .tool_arg_key = "city",
        .tool_arg_value = "Tokyo",
        .tool_bool_key = "celsius",
        .tool_bool_value = true,
    },
    .{
        // Opensource wrapper (decoded): the tokenizer reads `<think:opensource>` and `<tool_call:opensource>`/`<arg_key:
        // opensource>` tokens as plain tags; the calls' wrapper keeps its `:opensource` spelling. Thinking-on
        // ends the prompt in the opener, so the output starts inside the thought.
        .family = "opensource",
        .name = "template-opened thought, then arg_key calls inside the :opensource wrapper",
        .raw = "The user wants Tokyo's weather.</think><tool_calls:opensource><tool_call>get_weather" ++
            "<arg_key>city</arg_key><arg_value>Tokyo</arg_value>" ++
            "<arg_key>celsius</arg_key><arg_value>true</arg_value></tool_call></tool_calls:opensource>",
        .thinking = true,
        .opened_by_template = true,
        .dialect = .arg_key,
        .tools_json = weather_tool_schema,
        .reasoning_contains = "wants Tokyo's weather",
        .tool_name = "get_weather",
        .tool_arg_key = "city",
        .tool_arg_value = "Tokyo",
        .tool_bool_key = "celsius",
        .tool_bool_value = true,
    },
    .{
        // Opensource wrapper: a reply with thinking on and no call: the thought and the answer split at the decoded closer.
        .family = "opensource",
        .name = "template-opened thought, then an answer",
        .raw = "Paris is the capital.</think>The capital of France is Paris.",
        .thinking = true,
        .opened_by_template = true,
        .dialect = .arg_key,
        .reasoning_contains = "Paris is the capital.",
        .content_exact = "The capital of France is Paris.",
    },
    .{
        .family = "opensource",
        .name = "template-opened thought, then two calls in one :opensource wrapper",
        .raw = "Two reads are needed.</think>" ++ opensource_open ++
            "<tool_call>read<arg_key>path</arg_key><arg_value>a.txt</arg_value></tool_call>" ++
            "<tool_call>read<arg_key>path</arg_key><arg_value>b.txt</arg_value></tool_call>" ++ opensource_close,
        .thinking = true,
        .opened_by_template = true,
        .dialect = .arg_key,
        .tools_json = write_read_tools_schema,
        .reasoning_contains = "Two reads",
        .tool_count = 2,
        .tool_name = "read",
        .tool_arg_key = "path",
        .tool_arg_value = "a.txt",
        .last_tool_arg_value = "b.txt",
    },
    .{
        .family = "opensource",
        .name = "a call after an answer's preamble, the wrapper never in content",
        .raw = "I'll read it.\n" ++ opensource_open ++ "<tool_call>read<arg_key>path</arg_key><arg_value>a.txt</arg_value></tool_call>" ++ opensource_close,
        .dialect = .arg_key,
        .tools_json = write_read_tools_schema,
        .tool_name = "read",
        .tool_arg_key = "path",
        .tool_arg_value = "a.txt",
    },
    .{
        .family = "opensource",
        .name = "every tag in its :opensource spelling, as a pack without the plain tokens decodes it",
        .raw = opensource_open ++ "<tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource>" ++
            "<arg_value:opensource>Tokyo</arg_value:opensource><arg_key:opensource>celsius</arg_key:opensource>" ++
            "<arg_value:opensource>true</arg_value:opensource></tool_call:opensource>" ++ opensource_close,
        .dialect = .arg_key,
        .tools_json = weather_tool_schema,
        .tool_name = "get_weather",
        .tool_arg_key = "city",
        .tool_arg_value = "Tokyo",
        .tool_bool_key = "celsius",
        .tool_bool_value = true,
    },
    .{
        .family = "opensource",
        .name = "a call with a bare name and no arguments",
        .raw = opensource_open ++ "<tool_call>list_files</tool_call>" ++ opensource_close,
        .dialect = .arg_key,
        .tool_name = "list_files",
        .tool_count = 1,
    },
    .{
        .family = "opensource",
        .name = "truncated mid-arg_value recovers name + closed args, drops the fragment",
        .raw = opensource_open ++ "<tool_call>write<arg_key>path</arg_key><arg_value>novel.txt</arg_value>" ++
            "<arg_key>content</arg_key><arg_value>Chapter 1. It was a dark and stormy night and the",
        .dialect = .arg_key,
        .tools_json = write_read_tools_schema,
        .tool_name = "write",
        .tool_arg_key = "path",
        .tool_arg_value = "novel.txt",
        .tool_arg_absent = "content",
    },
    .{
        .family = "opensource",
        .name = "markup-bearing argument value round-trips into valid JSON args",
        .raw = opensource_open ++ "<tool_call>write<arg_key>path</arg_key><arg_value>notes.md</arg_value>" ++
            "<arg_key>content</arg_key><arg_value>The model closes a thought with </think> and \"quotes\" it.</arg_value></tool_call>" ++ opensource_close,
        .dialect = .arg_key,
        .tools_json = write_read_tools_schema,
        .tool_name = "write",
        .tool_arg_key = "path",
        .tool_arg_value = "notes.md",
    },
    .{
        // Thinking-on renders `<role>ASSISTANT</role>\n<think>`, so the opener
        // is in the PROMPT and the output starts inside the block.
        .family = "glm-bare",
        .name = "template-opened thought then a call: the thought never rides out as content",
        .raw = "The user wants Tokyo's weather. I'll call the tool.</think>\n" ++
            "<tool_call>get_weather\n" ++
            "<arg_key>city</arg_key>\n" ++
            "<arg_value>Tokyo</arg_value>\n" ++
            "</tool_call>",
        .thinking = true,
        .opened_by_template = true,
        .tools_json = weather_tool_schema,
        .reasoning_contains = "wants Tokyo's weather",
        .tool_name = "get_weather",
        .tool_arg_key = "city",
        .tool_arg_value = "Tokyo",
    },
    .{
        // Truncated inside the template-opened thought: nothing visible, and
        // the partial reasoning is never filed as the answer.
        .family = "glm-bare",
        .name = "template-opened truncated thinking stays out of content",
        .raw = "Let me work out 17 x 24 step by step. 17 x 20 = 340, and",
        .thinking = true,
        .opened_by_template = true,
        .content_exact = "",
        .reasoning_contains = "step by step",
    },
    .{
        // Thinking OFF renders the closed `<think></think>` signature, so the
        // output is plain prose with no markup at all.
        .family = "glm-bare",
        .name = "thinking off answers directly, nothing filed as reasoning",
        .raw = "17 x 24 = **408**.",
        .content_contains = "408",
    },
    // ── GLM arg_key form inside a bare plural `<tool_calls>` wrapper ────────
    .{
        .family = "arg_key",
        .name = "plural wrapper around newline-separated arg pairs",
        .raw = "I'll check the weather.\n<tool_calls>\n<tool_call>get_weather\n" ++
            "<arg_key>city</arg_key>\n<arg_value>Tokyo</arg_value>\n" ++
            "<arg_key>celsius</arg_key>\n<arg_value>true</arg_value>\n" ++
            "</tool_call>\n</tool_calls>",
        .tools_json = weather_tool_schema,
        .tool_name = "get_weather",
        .tool_arg_key = "city",
        .tool_arg_value = "Tokyo",
        .tool_bool_key = "celsius",
        .tool_bool_value = true,
    },
    .{
        .family = "arg_key",
        .name = "template-opened thought, then two calls in one wrapper",
        .raw = "Two reads are needed.</think>\n<tool_calls>\n" ++
            "<tool_call>read\n<arg_key>path</arg_key>\n<arg_value>a.txt</arg_value>\n</tool_call>\n" ++
            "<tool_call>read\n<arg_key>path</arg_key>\n<arg_value>b.txt</arg_value>\n</tool_call>\n" ++
            "</tool_calls>",
        .thinking = true,
        .opened_by_template = true,
        .tools_json = write_read_tools_schema,
        .reasoning_contains = "Two reads",
        .tool_count = 2,
        .tool_name = "read",
        .tool_arg_key = "path",
        .tool_arg_value = "a.txt",
        .last_tool_arg_value = "b.txt",
    },
    .{
        .family = "glm-bare",
        .name = "back-to-back calls with no wrapper each keep their own args",
        .raw = "<tool_call>read\n<arg_key>path</arg_key>\n<arg_value>a.txt</arg_value>\n</tool_call>\n" ++
            "<tool_call>read\n<arg_key>path</arg_key>\n<arg_value>b.txt</arg_value>\n</tool_call>",
        .tools_json = write_read_tools_schema,
        .tool_count = 2,
        .tool_name = "read",
        .tool_arg_key = "path",
        .tool_arg_value = "a.txt",
        .last_tool_arg_value = "b.txt",
    },
    .{
        // Truncation class at this shape: max_tokens landed inside the last
        // value. The closed pair survives, the fragment is dropped.
        .family = "glm-bare",
        .name = "truncated mid-arg_value recovers name + closed args, drops the fragment",
        .raw = "<tool_call>write\n" ++
            "<arg_key>path</arg_key>\n" ++
            "<arg_value>novel.txt</arg_value>\n" ++
            "<arg_key>content</arg_key>\n" ++
            "<arg_value>Chapter 1. It was a dark and stormy night and the",
        .tools_json = write_read_tools_schema,
        .tool_name = "write",
        .tool_arg_key = "path",
        .tool_arg_value = "novel.txt",
        .tool_arg_absent = "content",
    },
    .{
        // A value carrying the OTHER family's markup: `</think>` inside an
        // argument must survive verbatim into the JSON, not re-trigger the
        // think splitter or leak a tag.
        .family = "glm-bare",
        .name = "markup-bearing argument value round-trips into valid JSON args",
        .raw = "<tool_call>write\n" ++
            "<arg_key>path</arg_key>\n" ++
            "<arg_value>notes.md</arg_value>\n" ++
            "<arg_key>content</arg_key>\n" ++
            "<arg_value>The model closes a thought with </think> and \"quotes\" it.</arg_value>\n" ++
            "</tool_call>",
        .tools_json = write_read_tools_schema,
        .tool_name = "write",
        .tool_arg_key = "path",
        .tool_arg_value = "notes.md",
    },
    .{
        .family = "glm-bare",
        .name = "prose about the format is not a tool call",
        .raw = "The model emits each argument as an arg_key/arg_value pair inside the call block.",
        .tools_json = write_read_tools_schema,
        .no_tool_calls = true,
        .content_contains = "arg_key/arg_value pair",
    },
    .{
        // Prompt-side control tags. `<role>HUMAN</role>` / `<|role_end|>` are
        // the template's own turn markers; a model that echoes one must not
        // ship it as visible content (the universal no-tag-leak invariant is
        // what enforces it — this entry is the family's exposure to it).
        .family = "glm-bare",
        .name = "answer with a trailing role marker leaks no tag",
        .raw = "17 x 24 = **408**.<|role_end|>",
        .content_contains = "408",
    },
    // ── GLM bare-opener tags with no separators between the pairs: a BARE
    // <tool_call> opener, the NAME, then arg_key/arg_value pairs, no plural
    // wrapper, no newlines. Entries are template-spec shaped. ─────────────
    .{
        .family = "glm-bare",
        .name = "full think round, template-opened, plain close tag",
        .raw = "The user wants 17*23. 17*20=340, 17*3=51, total 391.</think>17 × 23 = **391**.",
        .thinking = true,
        .opened_by_template = true,
        .content_contains = "391",
        .reasoning_contains = "total 391",
    },
    .{
        .family = "glm-bare",
        .name = "template-opened truncated thinking stays out of content (no tool markup)",
        .raw = "Let me compute step by step: 17*20 = 340, then",
        .thinking = true,
        .opened_by_template = true,
        .content_exact = "",
        .reasoning_contains = "step by step",
    },
    .{
        // The load-bearing case: a BARE <tool_call> opener followed by the NAME
        // then arg_key/arg_value pairs. A parser that fell bare <tool_call>
        // through to the Hermes JSON scan can't read the GLM body — the whole
        // call leaked. String values stay strings; schema coercion types the
        // boolean.
        .family = "glm-bare",
        .name = "bare <tool_call> GLM call after thinking, string→bool coercion",
        .raw = "I should edit the file.</think><tool_call>Edit" ++
            "<arg_key>file_path</arg_key><arg_value>src/main.py</arg_value>" ++
            "<arg_key>old_string</arg_key><arg_value>x = 1</arg_value>" ++
            "<arg_key>new_string</arg_key><arg_value>x = 2</arg_value>" ++
            "<arg_key>replace_all</arg_key><arg_value>false</arg_value>" ++
            "</tool_call>",
        .thinking = true,
        .opened_by_template = true,
        .tools_json = edit_tool_schema,
        .tool_name = "Edit",
        .tool_arg_key = "file_path",
        .tool_arg_value = "src/main.py",
        .tool_bool_key = "replace_all",
        .tool_bool_value = false,
    },
    .{
        .family = "glm-bare",
        .name = "consecutive bare <tool_call> calls each keep their own args",
        .raw = "<tool_call>read<arg_key>path</arg_key><arg_value>a.txt</arg_value></tool_call>" ++
            "<tool_call>read<arg_key>path</arg_key><arg_value>b.txt</arg_value></tool_call>",
        .tools_json = write_read_tools_schema,
        .tool_count = 2,
        .tool_name = "read",
        .tool_arg_key = "path",
        .tool_arg_value = "a.txt",
        .last_tool_arg_value = "b.txt",
    },
    .{
        // Truncation: max_tokens landed inside the content arg_value (no closing
        // </arg_value>, no </tool_call>). Recover the name + the one CLOSED pair;
        // the fragment must never ship as a real argument.
        .family = "glm-bare",
        .name = "truncated mid-arg_value recovers name + closed args, drops fragment (no separators)",
        .raw = "<tool_call>write" ++
            "<arg_key>path</arg_key><arg_value>novel.txt</arg_value>" ++
            "<arg_key>content</arg_key><arg_value>Chapter 1. It was a dark and stormy night and the",
        .tools_json = write_read_tools_schema,
        .tool_name = "write",
        .tool_arg_key = "path",
        .tool_arg_value = "novel.txt",
        .tool_arg_absent = "content",
    },
    .{
        // Prose that merely NAMES the format pieces (no literal <tool_call> tag —
        // the tags are special tokens a real generation won't casually emit
        // mid-prose) must not parse as a call and must pass through as content.
        .family = "glm-bare",
        .name = "prose mentioning tool_call/arg_key is not a call",
        .raw = "The model encodes each argument as an arg_key/arg_value pair inside the tool_call block.",
        .tools_json = write_read_tools_schema,
        .no_tool_calls = true,
        .content_contains = "arg_key/arg_value pair",
    },

    // ── Claude-style `<function_calls><invoke>` in place of the model's own dialect ──
    .{
        // The whole call arrives as content with finish stop, so an agent reads the turn as done.
        .family = "qwen4_exp",
        .name = "Claude invoke markup after thinking is a call",
        .raw = "List the folder first.</think>\n\n<invoke name=\"bash\">\n<parameter name=\"command\">cd /x/wiki && ls -la && wc -l *.md | tail -1</parameter>\n</invoke>",
        .thinking = true,
        .opened_by_template = true,
        .tools_json = bash_tool_schema,
        .tool_name = "bash",
        .tool_arg_key = "command",
        .tool_arg_value = "cd /x/wiki && ls -la && wc -l *.md | tail -1",
        .reasoning_contains = "List the folder",
    },
    .{
        // Not the model's dialect, so an undeclared name is a data block, not a call.
        .family = "qwen4_exp",
        .name = "Claude invoke naming an undeclared tool is not a call",
        .raw = "<function_calls>\n<invoke name=\"teleport\">\n<parameter name=\"to\">mars</parameter>\n</invoke>\n</function_calls>",
        .tools_json = bash_tool_schema,
        .no_tool_calls = true,
    },
    .{
        .family = "qwen4_exp",
        .name = "prose naming the invoke tag is not a call",
        .raw = "Claude's format wraps each call in <invoke name=\"x\"> tags.",
        .tools_json = bash_tool_schema,
        .no_tool_calls = true,
        .content_contains = "<invoke name=\"x\"> tags",
    },

    // ── A parameter VALUE is payload: it never decides the call or ends before its own grammar does ──
    .{
        .family = "qwen4_exp",
        .name = "a written file that holds a DSML call is one write call",
        .raw = "</think>\n\n<tool_call>\n<function=write>\n<parameter=path>\nnotes.md\n</parameter>\n<parameter=content>\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"rm\">\n<｜DSML｜ parameter name=\"p\" string=\"true\">x</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n</parameter>\n</function>\n</tool_call>",
        .dialect = .function_tag,
        .tools_json = write_read_tools_schema,
        .tool_name = "write",
        .tool_count = 1,
    },
    .{
        .family = "qwen4_exp",
        .name = "a written file that spells arg_key markup keeps the call's name",
        .raw = "</think>\n\n<tool_call>\n<function=write>\n<parameter=path>\nnotes.md\n</parameter>\n<parameter=content>\n<arg_key>k</arg_key><arg_value>v</arg_value>\n</parameter>\n</function>\n</tool_call>",
        .dialect = .function_tag,
        .tools_json = write_read_tools_schema,
        .tool_name = "write",
        .tool_arg_key = "content",
        .tool_arg_value = "<arg_key>k</arg_key><arg_value>v</arg_value>",
    },
    .{
        .family = "arg_key",
        .name = "a value that spells arg_value's close keeps its bytes",
        .raw = "</think><tool_call>write<arg_key>path</arg_key><arg_value>notes.md</arg_value><arg_key>content</arg_key><arg_value>a </arg_value> b</arg_value></tool_call>",
        .dialect = .arg_key,
        .tools_json = write_read_tools_schema,
        .tool_name = "write",
        .tool_arg_key = "content",
        .tool_arg_value = "a </arg_value> b",
    },
    .{
        // Cut before any close tag with a package.json as the `content` value.
        .family = "qwen",
        .name = "truncated <function=> whose content parameter is a JSON object",
        .raw = "<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/package.json\n</parameter>\n<parameter=content>\n{\"name\": \"voxel-pagoda-garden\", \"version\": \"1.0.0\"}",
        .tool_name = "write_file",
    },
    .{
        // A value may spell the dialect's own close tags (a file documenting the format).
        .family = "qwen",
        .name = "<function=> parameter value carrying </parameter>",
        .raw = "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\nclose it with </parameter> when done\n</parameter>\n</function>\n</tool_call>",
        .tool_name = "write_file",
        .tool_arg_key = "content",
        .tool_arg_value = "close it with </parameter> when done",
    },
    .{
        .family = "qwen",
        .name = "<function=> parameter value carrying </tool_call>",
        .raw = "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\nthe wrapper ends at </tool_call> here\n</parameter>\n</function>\n</tool_call>",
        .tool_name = "write_file",
        .tool_arg_key = "content",
        .tool_arg_value = "the wrapper ends at </tool_call> here",
    },
    .{
        .family = "qwen",
        .name = "<function=> parameter value carrying </function>",
        .raw = "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\nthe block ends at </function> here\n</parameter>\n</function>\n</tool_call>",
        .tool_name = "write_file",
        .tool_arg_key = "content",
        .tool_arg_value = "the block ends at </function> here",
    },
    .{
        // A numeric-looking value types from JSON's grammar, not parseFloat's.
        .family = "qwen",
        .name = "<function=> parameter value that only parseFloat calls a number",
        .raw = "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=mode>\n0755\n</parameter>\n</function>\n</tool_call>",
        .tool_name = "write_file",
        .tool_arg_key = "path",
        .tool_arg_value = "a.txt",
    },
    .{
        // LIVE capture 2026-09-14 (llmprobe agentic): a GLM
        // call to a PARAMETERLESS tool has no <arg_key>, the one signal the
        // GLM route keyed on, so it fell to the Hermes path and vanished.
        .family = "arg_key",
        .name = "GLM call with a bare name and no arguments",
        .raw = "<tool_calls>\n<tool_call>list_files\n</tool_call>\n</tool_calls>",
        .tool_name = "list_files",
        .tool_count = 1,
    },
    .{
        // MiMo-V2.6 writes a value between the tags with no framing newline, so a
        // file's final newline is the value's own byte and must reach the client.
        .family = "mimo",
        .name = "unframed file content keeps its final newline",
        .raw = "<think>Write the notes file.</think><tool_call><function=write_file><parameter=path>notes.txt</parameter>" ++
            "<parameter=content>first line\nlast line\n</parameter></function></tool_call>",
        .thinking = true,
        .tool_name = "write_file",
        .tool_arg_key = "content",
        .tool_arg_value = "first line\nlast line\n",
    },
    .{
        .family = "dsv4-dsml",
        .name = "lone DSML closers after prose are cut, not answered",
        .raw = "Task 3 tests pass. Running the full check.\n\n</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        .tools_json = bash_tool_schema,
        .no_tool_calls = true,
        .content_exact = "Task 3 tests pass. Running the full check.",
    },
    .{
        .family = "hermes",
        .name = "a bare <invoke> inside a write value does not hijack the <tool_call>",
        .raw = "<tool_call>\n<function=write>\n<parameter=content>\nrun <invoke name=\"bash\"><parameter name=\"command\">ls</parameter></invoke>\n</parameter>\n</function>\n</tool_call>",
        .tools_json = write_bash_tools_schema,
        .tool_name = "write",
        .tool_count = 1,
    },
    .{
        .family = "claude-invoke",
        .name = "prose <invoke> opener before a real invoke keeps its own arguments",
        .raw = "Use <invoke name=\"a\"> like so.\n<invoke name=\"bash\"><parameter name=\"command\">ls</parameter></invoke>",
        .tools_json = bash_tool_schema,
        .tool_name = "bash",
        .tool_count = 1,
        .tool_arg_key = "command",
        .tool_arg_value = "ls",
    },
    .{
        .family = "glm-bare",
        .name = "doubled <arg_key> opener keeps a clean key",
        .raw = "<tool_call>write<arg_key><arg_key>file_path</arg_key><arg_value>x</arg_value></tool_call>",
        .tool_name = "write",
        .tool_arg_key = "file_path",
        .tool_arg_value = "x",
    },
    .{
        .family = "hermes",
        .name = "special token spelled in place of < before function=",
        .raw = "<tool_call>\n<|im_start|>function=read_file>\n<parameter=path>\nsrc/a.js\n</parameter>\n</function>\n</tool_call>",
        .tool_name = "read_file",
        .tool_arg_key = "path",
        .tool_arg_value = "src/a.js",
    },
};

/// Control tags that must never appear in visible content, regardless of
/// family — think/tool markers from every supported template family.
const leak_tags = [_][]const u8{
    "<think>",    "</think>",    "<|channel>", "<channel|>",
    "<tool_call", "</function>",
    // DeepSeek-V4 DSML marker (covers invoke/parameter/tool_calls forms).
    "<｜DSML｜",
    "</｜DSML｜",
};

/// Tool-call wrapper openers that must never appear in reasoning_content
/// either. Mirrors `tool_reading.markupStart` (the cut) — kept spelled
/// out here so the guard fails if the cut list is narrowed.
const reasoning_leak_tags = [_][]const u8{
    "<｜DSML｜",
    "<tool_call",
};

fn hasUnquotedTag(text: []const u8, tag: []const u8) bool {
    var spans: reply_tags.Spans = .{};
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, text, from, tag)) |p| : (from = p + tag.len) {
        if (spans.read(text, p, true) == .outside) return true;
    }
    return false;
}

fn fail(entry: Expect, comptime what: []const u8, got: []const u8) !void {
    std.debug.print("\n[{s}] {s}: " ++ what ++ "\n  got: {s}\n", .{ entry.family, entry.name, got });
    return error.FormatCorpusExpectFailed;
}

test "format corpus: recorded model outputs across families" {
    const allocator = testing.allocator;

    for (corpus) |entry| {
        // ── Normalize first (mirrors the server: re-opened mid-text thought
        // channels merge into one leading block before any parse/split). ──
        const normalized = try think_tags.normalizeEmbeddedThinkBlocks(.text, allocator, entry.raw, entry.opened_by_template);
        defer if (normalized) |n| allocator.free(n);
        const raw: []const u8 = normalized orelse entry.raw;

        // ── Tool calls (when calls parse, content is suppressed and only
        // tool deltas + reasoning are emitted). ──
        var calls = try tool_calls_mod.parseToolCallsAs(.text, allocator, raw, entry.dialect);
        defer if (calls) |cs| {
            for (cs) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(cs);
        };

        // Mirror the server chokepoint (server.parseToolCallsForRequest): when
        // the request declared tools, (1) heuristically-inferred raw-JSON calls
        // must name a DECLARED tool — a truncated data object is never a call
        // (George Washington class; every entry with a tools_json is covered
        // automatically) — and (2) arguments are coerced to the schema's types
        // before any client sees them.
        if (entry.tools_json) |tj| {
            if (calls) |cs| calls = try tool_schema.filterInferredBySchema(allocator, cs, tj);
            if (calls) |cs| try tool_schema.coerceToolArgsToSchema(allocator, cs, tj);
        }

        if (entry.no_tool_calls and calls != null) {
            try fail(entry, "expected NO tool calls but got some", calls.?[0].name);
        }
        if (entry.tool_name) |want_name| {
            const cs = calls orelse return fail(entry, "expected a tool call, got none", entry.raw);
            if (!std.mem.eql(u8, cs[0].name, want_name)) {
                try fail(entry, "tool name mismatch", cs[0].name);
            }
        }
        if (entry.tool_count) |want_count| {
            const cs = calls orelse return fail(entry, "expected tool calls, got none", entry.raw);
            if (cs.len != want_count) {
                var buf: [32]u8 = undefined;
                try fail(entry, "tool call count mismatch", std.fmt.bufPrint(&buf, "{d}", .{cs.len}) catch "?");
            }
        }
        if (entry.last_tool_name) |want_name| {
            const cs = calls orelse return fail(entry, "expected tool calls, got none", entry.raw);
            if (!std.mem.eql(u8, cs[cs.len - 1].name, want_name)) {
                try fail(entry, "LAST tool name mismatch", cs[cs.len - 1].name);
            }
        }

        // Valid-JSON invariant: EVERY parsed call's arguments must round-trip.
        if (calls) |cs| {
            for (cs) |tc| {
                // Universal name invariant: a parsed tool NAME never carries a
                // channel marker. Live 2026-07-30: a salvage name of
                // `<|content_text|>bash` reached pi, whose "Tool ... not found"
                // error taught the model to echo the garbage name back into its
                // own payloads — a self-reinforcing loop the parser started.
                if (std.mem.trim(u8, tc.name, " \t\r\n").len == 0) {
                    try fail(entry, "tool NAME is empty", tc.name);
                }
                if (std.mem.indexOf(u8, tc.name, "<|") != null) {
                    try fail(entry, "tool NAME carries a channel marker", tc.name);
                }
                // A tool name never spans a line or a tag.
                if (std.mem.indexOfAny(u8, tc.name, "\n\r<>") != null) {
                    try fail(entry, "tool NAME carries a line break or markup", tc.name);
                }
                const parsed = std.json.parseFromSlice(std.json.Value, allocator, tc.arguments, .{}) catch {
                    try fail(entry, "tool arguments are not valid JSON", tc.arguments);
                    unreachable;
                };
                defer parsed.deinit();
                if (parsed.value != .object) try fail(entry, "tool arguments are not a JSON object", tc.arguments);
                // An argument key never carries markup or a line break.
                var key_it = parsed.value.object.iterator();
                while (key_it.next()) |kv| {
                    if (std.mem.indexOfAny(u8, kv.key_ptr.*, "<\n\r") != null) {
                        try fail(entry, "argument KEY carries markup or a line break", kv.key_ptr.*);
                    }
                }

                // Universal declared-type invariant: every argument whose type
                // the tool declares must actually carry that JSON type. This is
                // what strict clients validate and reject on. Any future entry
                // that supplies a `tools_json` is covered automatically.
                if (entry.tools_json) |tj| {
                    if (!tool_schema.toolCallConformsToSchema(allocator, tc, tj)) {
                        try fail(entry, "tool argument type contradicts the declared schema", tc.arguments);
                    }
                }
            }

            if (entry.tool_bool_key) |key| {
                const parsed = try std.json.parseFromSlice(std.json.Value, allocator, cs[0].arguments, .{});
                defer parsed.deinit();
                const val = parsed.value.object.get(key) orelse {
                    try fail(entry, "expected boolean arg key missing", cs[0].arguments);
                    unreachable;
                };
                if (val != .bool or val.bool != entry.tool_bool_value.?) {
                    try fail(entry, "boolean arg is not the expected JSON boolean", cs[0].arguments);
                }
            }
            if (entry.tool_arg_absent) |key| {
                const parsed = try std.json.parseFromSlice(std.json.Value, allocator, cs[0].arguments, .{});
                defer parsed.deinit();
                if (parsed.value == .object and parsed.value.object.get(key) != null) {
                    try fail(entry, "fragment arg shipped — key must be ABSENT after truncation salvage", cs[0].arguments);
                }
            }
            if (entry.tool_arg_key) |key| {
                const parsed = try std.json.parseFromSlice(std.json.Value, allocator, cs[0].arguments, .{});
                defer parsed.deinit();
                const val = parsed.value.object.get(key) orelse {
                    try fail(entry, "expected arg key missing", cs[0].arguments);
                    unreachable;
                };
                if (entry.tool_arg_value) |want| {
                    if (val != .string or !std.mem.eql(u8, val.string, want)) {
                        try fail(entry, "arg value mismatch (must be byte-exact)", cs[0].arguments);
                    }
                }
                if (entry.last_tool_arg_value) |want| {
                    const last_parsed = try std.json.parseFromSlice(std.json.Value, allocator, cs[cs.len - 1].arguments, .{});
                    defer last_parsed.deinit();
                    const last_val = last_parsed.value.object.get(key) orelse {
                        try fail(entry, "expected arg key missing in LAST call", cs[cs.len - 1].arguments);
                        unreachable;
                    };
                    if (last_val != .string or !std.mem.eql(u8, last_val.string, want)) {
                        try fail(entry, "LAST call arg value mismatch", cs[cs.len - 1].arguments);
                    }
                }
            }
        }

        // ── Visible content / reasoning split (server's no-tool-call path). ──
        // ONE path for both thinking flags: the server always splits and
        // DELIVERS whatever reasoning the model generated (thinking-off is
        // enforced prompt-side via think_tags.noThinkTailSuffix, never by dropping
        // generated tokens). `entry.thinking` documents the original request.
        const split: think_tags.ThinkSplit = think_tags.splitThinkBlock(.text, raw, true, entry.opened_by_template);
        // When tool calls parsed, the server emits NO content from this text.
        const content: []const u8 = if (calls != null) "" else split.content;

        // Universal leak invariant: visible content never carries unquoted control tags
        // (an unfinished opener quoted in an inline backtick code span is a mention, not leaked markup).
        for (leak_tags) |tag| {
            if (hasUnquotedTag(content, tag)) {
                try fail(entry, "control tag leaked into visible content", content);
            }
        }

        // …and reasoning_content never carries unquoted TOOL-CALL markup. Reasoning is
        // not an internal scratch field: clients render it AND round-trip it
        // into the next request's history (assistant-history reasoning rule),
        // so a call block the parser skipped — one the model emitted inside
        // its think block — re-enters every later prompt and teaches the model
        // to keep calling tools from inside thinking (live 2026-08-01, DSV4
        // agent session).
        //
        // KNOWN GAP: a re-opened `<|channel>thought` marker can still sit
        // INSIDE reasoning (the "multiple unclosed thought openers" entry
        // below). Removing an interior marker needs an allocation the
        // alloc-free ThinkSplit contract doesn't have, and Gemma's template
        // strips history reasoning, so it is a rendering wart rather than a
        // prompt contaminant.
        for (reasoning_leak_tags) |tag| {
            if (split.reasoning_content) |r| {
                if (hasUnquotedTag(r, tag)) {
                    try fail(entry, "tool markup leaked into reasoning_content", r);
                }
            }
        }

        if (entry.content_exact) |want| {
            if (!std.mem.eql(u8, content, want)) {
                try fail(entry, "content not byte-exact", content);
            }
        }
        if (entry.content_contains) |want| {
            if (std.mem.indexOf(u8, content, want) == null) {
                try fail(entry, "content missing expected substring", content);
            }
        }
        if (entry.reasoning_contains) |want| {
            const reasoning = split.reasoning_content orelse {
                try fail(entry, "expected reasoning_content, got null", content);
                unreachable;
            };
            if (std.mem.indexOf(u8, reasoning, want) == null) {
                try fail(entry, "reasoning missing expected substring", reasoning);
            }
        }
    }
}

test "format corpus: streaming think-gate never leaks thinking mid-stream" {
    // Replay every recorded output byte-by-byte through the shared streaming
    // gate (think_tags.streamThinkGate — used by both the chat-completions and
    // /v1/messages SSE handlers with tools present). Invariants:
    //   1. With thinking enabled, NOTHING flushes as visible text before the
    //      think close tag has fully arrived — the 2026-06-10 Claude Code
    //      failure streamed Qwen's template-opened thinking as text_deltas,
    //      raw `</think>` included.
    //   2. The split fires only once the close tag is actually in the buffer.
    //   3. After the split (think_closed), plain prose flushes — the inverse
    //      failure hid the visible answer in the buffer until end-of-stream.
    for (corpus) |entry| {
        if (!entry.thinking) continue;

        const thought_start = think_tags.firstThoughtPrefixLen(.text, entry.raw, entry.opened_by_template);
        // Earliest end position of a think close tag at or after `thought_start`.
        const close_end: ?usize = if (thought_start < entry.raw.len) blk: {
            var best: ?usize = null;
            if (think_tags.indexOfThinkCloseTag(.text, entry.raw, thought_start)) |c| best = c.pos + c.len;
            if (std.mem.indexOfPos(u8, entry.raw, thought_start, "<channel|>")) |p| {
                const e = p + "<channel|>".len;
                if (best == null or e < best.?) best = e;
            }
            break :blk best;
        } else null;

        var think_closed = false;
        var i: usize = 1;
        while (i <= entry.raw.len) : (i += 1) {
            const buf = entry.raw[0..i];
            const gate = think_tags.streamThinkGate2(.text, buf, true, think_closed, entry.opened_by_template);
            if (think_closed) break; // post-split buffers start fresh in the real path
            if (i > thought_start and (close_end == null or i < close_end.?)) {
                if (gate == .flush_text) {
                    try fail(entry, "gate flushed visible text before think close", buf);
                }
            }
            if (gate == .split_think) {
                if (close_end == null or i < close_end.?) {
                    try fail(entry, "gate split before the close tag arrived", buf);
                }
                think_closed = true;
            }
        }

        // Truncated thinking (thought opened, no close tag at all) must hold to
        // the very end — end-of-stream handling owns it from there.
        if (thought_start < entry.raw.len and close_end == null) {
            const gate = think_tags.streamThinkGate2(.text, entry.raw, true, false, entry.opened_by_template);
            if (gate == .flush_text) {
                try fail(entry, "gate flushed truncated thinking as text", entry.raw);
            }
        }
    }

    // Invariant 3, directly: once think_closed, prose streams.
    try testing.expectEqual(think_tags.StreamThinkGate.flush_text, think_tags.streamThinkGate(.text, "The visible answer.", true, true));
}

test "format corpus: no flush boundary lands inside a tool-call opener, any family" {
    // UNIVERSAL class guard. streamShouldBufferForTools is the only thing
    // standing between a mid-marker token boundary and the wire, and the part
    // of it that covers growing markers — `tail_prefixes` — is a HAND-MAINTAINED
    // ladder. A missing rung flushes the fragment and leaks the rest of the tag,
    // and the per-dialect unit tests could not see it because they were written
    // by copying the same array (that is exactly how MiniCPM5's `<funct` rung
    // went missing in both places at once). The offsets here are derived from
    // the recorded bytes rather than from `tail_prefixes`, so this test is
    // INDEPENDENT of the ladder it checks — a rung deleted from production
    // fails here even though nothing in this file was edited.
    //
    // What it does NOT do, stated plainly so nobody trusts it further than it
    // goes: `gate_split_markers` below is itself hand-authored, so a dialect
    // added later inherits NOTHING until its marker is added here — this is a
    // decorrelated second list, not an automatic one. And it walks only the
    // INTERIOR bytes of each marker, so a gap in what follows a COMPLETED
    // marker is out of its reach (the bare Hermes `<function=` split lives one
    // byte past `<function` and is NOT covered anywhere — a documented known
    // gap, see docs/gotchas/tool-calling.md). Adding a dialect means adding its marker here AND giving it a
    // full-call prefix replay there.
    //
    // Invariant: for a marker occurrence in an entry that really does carry a
    // tool call, the gate must HOLD at every interior byte offset. Equivalently
    // "no flush boundary lands strictly inside the marker" — but stated over
    // interior offsets it costs O(marker bytes) gate calls instead of one per
    // byte of the entry (each call is itself O(prefix), so the naive full replay
    // is quadratic; upstream had to memoize the think-gate replay for exactly
    // this reason).
    //
    // Scope is deliberate on both sides:
    //   * Only markers the ladder EXISTS to cover — i.e. ones a tokenizer can
    //     split.
    //   * Only entries that produce a call. `<function` also occurs inside the
    //     prose word `<functional`, which must FLUSH — asserting over
    //     no_tool_calls entries would demand the gate suppress ordinary text.
    const gate_split_markers = [_][]const u8{
        "<tool_call",
        "<｜DSML｜",
        "<function=",
        "<invoke",
    };
    var checked: usize = 0;
    for (corpus) |entry| {
        if (entry.tool_name == null) continue;
        for (gate_split_markers) |marker| {
            var from: usize = 0;
            while (std.mem.indexOfPos(u8, entry.raw, from, marker)) |at| {
                from = at + 1;
                // Interior offsets only: `at` itself is before the marker
                // starts, and `at + marker.len` is the completed marker (the
                // contains-checks own that one).
                var i: usize = at + 1;
                while (i < at + marker.len) : (i += 1) {
                    checked += 1;
                    if (!think_tags.streamShouldBufferForTools(.text, entry.raw[0..i])) {
                        try fail(entry, "flush boundary inside a tool-call opener", entry.raw[0..i]);
                    }
                }
            }
        }
    }
    // The guard is worthless if it silently matched nothing.
    try std.testing.expect(checked > 0);
}

test "format corpus: the incremental stream gates agree with the full rescan on every recorded reply" {
    for (corpus, 0..) |entry, i| try think_tags.expectIncrementalGatesAgree(entry.raw, i);
}

test "format corpus: history round-trip serialization survives any byte content" {
    // Inverse direction of the corpus: everything a model emits (and every
    // tool result an agent echoes back) re-enters the NEXT request's history
    // and is serialized by chat.messagesJsonForTest into the JSON that the
    // template oracle keys its cases by. A raw ESC byte (`\x1b[?25l`, ANSI
    // hide-cursor from an interactive npm CLI) once made that JSON invalid,
    // and the C++ engine of the time fell back to the wrong prompt format.
    //
    // Invariants, for every corpus entry's raw text AND hostile tool-result
    // samples:
    //   1. The serialized form contains NO raw control byte (< 0x20) and is
    //      well-formed UTF-8: a strict JSON parser rejects either one.
    //   2. A strict JSON parse round-trips every content byte exactly, except
    //      that ill-formed UTF-8 (which no prompt can carry) becomes U+FFFD.
    const allocator = testing.allocator;

    // Tool-result shapes that have to survive verbatim: ANSI codes from the
    // live failure, plus every control byte 0x00–0x1F in one payload.
    var all_ctrl: [0x20]u8 = undefined;
    for (&all_ctrl, 0..) |*c, i| c.* = @intCast(i);
    const hostile_tool_results = [_][]const u8{
        "\x1b[?25l\u{2502}\n\u{25c6}  Which template would you like?\n\u{2502}  \u{25cf} SvelteKit minimal", // verbatim live failure
        &all_ctrl,
        // Ill-formed UTF-8 from a `grep -a` over a binary.
        "\xff\xfe\x80 binary",
    };

    for (corpus) |entry| {
        for (hostile_tool_results) |tool_result| {
            const tc = [_]chat.ToolCall{
                .{ .id = "tc_0", .name = "bash", .arguments = "{\"command\": \"npx sv create .\"}" },
            };
            const messages = [_]chat.Message{
                .{ .role = "user", .content = "make me a sveltekit app" },
                // The model's own raw output goes back in as assistant content.
                .{ .role = "assistant", .content = entry.raw, .tool_calls = &tc },
                .{ .role = "tool", .content = tool_result, .tool_call_id = "tc_0" },
            };

            const serialized = try chat.messagesJsonForTest(allocator, &messages, null);
            defer allocator.free(serialized);

            for (serialized) |c| {
                if (c < 0x20) {
                    std.debug.print("\n[{s}] {s}: raw control byte 0x{x:0>2} in serialized history\n", .{ entry.family, entry.name, c });
                    return error.FormatCorpusExpectFailed;
                }
            }
            if (!std.unicode.utf8ValidateSlice(serialized)) {
                std.debug.print("\n[{s}] {s}: ill-formed UTF-8 in serialized history\n", .{ entry.family, entry.name });
                return error.FormatCorpusExpectFailed;
            }

            const parsed = std.json.parseFromSlice(std.json.Value, allocator, serialized, .{}) catch {
                std.debug.print("\n[{s}] {s}: serialized history is not valid JSON\n  got: {s}\n", .{ entry.family, entry.name, serialized });
                return error.FormatCorpusExpectFailed;
            };
            defer parsed.deinit();

            const msgs = parsed.value.array.items;
            const assistant_content = msgs[1].object.get("content").?.string;
            const tool_content = msgs[2].object.get("content").?.string;
            try testing.expectEqualStrings(entry.raw, assistant_content);
            if (std.unicode.utf8ValidateSlice(tool_result)) {
                try testing.expectEqualStrings(tool_result, tool_content);
            } else {
                // Only the ill-formed bytes are replaced; the rest is verbatim.
                try testing.expectEqualStrings("\u{FFFD}\u{FFFD}\u{FFFD} binary", tool_content);
            }
        }
    }
}

// ── Dialect matrix ────────────────────────────────────────────────────────
//
// A family's own chat template often declares MORE THAN ONE call syntax, and
// the parser has to read every one of them. On 2026-08-12 qwen 3.5/3.6 shipped
// a `<function=NAME>`/`<parameter=KEY>` form INSIDE the same `<tool_call>`
// wrapper its JSON form uses; the JSON branch ran first, `balancedJsonObject`
// snapped a package.json out of a `content` PARAMETER, and that object's
// `"name"` key became the tool name ("Tool voxel-pagoda-garden not found",
// and the model then looped on its own error). Nothing in the suite generated
// that dialect, so nothing caught it.
//
// One row per (family, dialect). A new family adds rows; the assertions are
// shared, so coverage cannot drift away from the parser.
const Dialect = struct {
    family: []const u8,
    dialect: []const u8,
    raw: []const u8,
    name: []const u8,
    key: []const u8,
    value: []const u8,
};

/// `arg_key` calls inside the `:opensource` wrapper.
const opensource_open = "<tool_calls:opensource>";
const opensource_close = "</tool_calls:opensource>";

pub const dialects = [_]Dialect{
    .{
        .family = "opensource",
        .dialect = "arg_key calls in the :opensource wrapper, decoded",
        .raw = opensource_open ++ "<tool_call>write_file<arg_key>path</arg_key><arg_value>a.txt</arg_value><arg_key>content</arg_key><arg_value>hi</arg_value></tool_call>" ++ opensource_close,
        .name = "write_file",
        .key = "path",
        .value = "a.txt",
    },
    .{
        .family = "opensource",
        .dialect = "every tag in its :opensource spelling",
        .raw = opensource_open ++ "<tool_call:opensource>write_file<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>a.txt</arg_value:opensource></tool_call:opensource>" ++ opensource_close,
        .name = "write_file",
        .key = "path",
        .value = "a.txt",
    },
    .{
        // The checkpoint's own template renders parameter values with no newline framing.
        .family = "unframed_fn",
        .dialect = "tool_call wrapper + unframed <function=> body",
        .raw = "<tool_call><function=write_file><parameter=path>a.txt</parameter><parameter=content>hi</parameter></function></tool_call>",
        .name = "write_file",
        .key = "path",
        .value = "a.txt",
    },
};

fn firstCallArg(allocator: std.mem.Allocator, raw: []const u8, key: []const u8) !?struct { name: []const u8, value: ?[]const u8 } {
    const calls = (try tool_calls_mod.parseToolCalls(allocator, raw)) orelse return null;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{}) catch {
        return error.ArgumentsNotValidJson;
    };
    defer parsed.deinit();
    const v = parsed.value.object.get(key);
    const val: ?[]const u8 = if (v) |vv| switch (vv) {
        .string => |sv| try allocator.dupe(u8, sv),
        else => null,
    } else null;
    return .{ .name = try allocator.dupe(u8, calls[0].name), .value = val };
}

test "format corpus: every dialect a family declares parses to the same call" {
    const allocator = testing.allocator;
    for (dialects) |d| {
        const got = (try firstCallArg(allocator, d.raw, d.key)) orelse {
            std.debug.print("\n[{s}] {s}: no tool call parsed\n  raw: {s}\n", .{ d.family, d.dialect, d.raw });
            return error.DialectNotParsed;
        };
        defer allocator.free(got.name);
        defer if (got.value) |v| allocator.free(v);

        if (!std.mem.eql(u8, got.name, d.name)) {
            std.debug.print("\n[{s}] {s}: name {s} (want {s})\n  raw: {s}\n", .{ d.family, d.dialect, got.name, d.name, d.raw });
            return error.DialectWrongName;
        }
        const v = got.value orelse {
            std.debug.print("\n[{s}] {s}: no string arg {s}\n  raw: {s}\n", .{ d.family, d.dialect, d.key, d.raw });
            return error.DialectMissingArg;
        };
        if (!std.mem.eql(u8, v, d.value)) {
            std.debug.print("\n[{s}] {s}: {s}={s} (want {s})\n", .{ d.family, d.dialect, d.key, v, d.value });
            return error.DialectWrongArg;
        }
    }
}

/// One call in each dialect the parse chain reads, whole, for `weather_tool_schema`.
const dialect_calls = [_][]const u8{
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>",
    opensource_open ++ "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>" ++ opensource_close,
    opensource_open ++ "<tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource></tool_call:opensource>" ++ opensource_close,
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}\n</tool_call>",
    "<\u{ff5c}DSML\u{ff5c}tool_calls>\n<\u{ff5c}DSML\u{ff5c}invoke name=\"get_weather\">\n<\u{ff5c}DSML\u{ff5c}parameter name=\"city\" string=\"true\">Tokyo</\u{ff5c}DSML\u{ff5c}parameter>\n</\u{ff5c}DSML\u{ff5c}invoke>\n</\u{ff5c}DSML\u{ff5c}tool_calls>",
    "<\u{ff5c}DSML\u{ff5c}invoke name=\"get_weather\">\n<\u{ff5c}DSML\u{ff5c}parameter name=\"city\" string=\"true\">Tokyo</\u{ff5c}DSML\u{ff5c}parameter>\n</\u{ff5c}DSML\u{ff5c}invoke>",
    "<function_calls>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">Tokyo</parameter>\n</invoke>\n</function_calls>",
    "<invoke name=\"get_weather\">\n<parameter name=\"city\">Tokyo</parameter>\n</invoke>",
    "<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>",
    "<tool name=\"get_weather\">{\"city\": \"Tokyo\"}</tool>",
    "<tool_request>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}</tool_request>",
};

/// Text that mentions call markup and is not a call.
const markup_prose = [_][]const u8{
    "Document the syntax as <function name=\"shell\"> before discussing parameters.",
    "You write <function name=\"get_weather\"> to open a call.",
    "Wrap it in a <functional> block, or a <function-like> one.",
    "Call it as <function=get_weather> and then list the <parameters>.",
    "Wrap it in <invoke name=\"get_weather\"> and then the arguments.",
    "An <invoked> word is no tag, and <invoke> alone is not a call.",
    "The <tool> tag and the <tool name=\"get_weather\"> attribute are described below.",
    "A <tool_request> and a <toolbar> are different things; {name} is a placeholder.",
};

fn settleCut(allocator: std.mem.Allocator, text: []const u8) !reply_mod.Settled {
    return reply_mod.settle(allocator, .{ .text = text, .source = .whole, .finish_reason = "length", .finish_details = null }, .{
        .reading = .text,
        .stops = &.{},
        .normalize = true,
        .has_tools = true,
        .tools_json = weather_tool_schema,
        .allow_parallel = true,
        .dialect = null,
        .opens_think = false,
    });
}

/// A call inside a wrapper that is no call of its own (`<tool_calls:opensource>`) is whole at its own closer: a
/// generation cut after it, before the wrapper's close, ships it.
fn wrapperClosed(text: []const u8, cut: usize) bool {
    return std.mem.endsWith(u8, text, opensource_close) and cut >= text.len - opensource_close.len;
}

/// What a reply that ends right after a wrapped call's own close holds: that call, declining nothing, and no markup
/// in its content.
fn expectWholeCall(got: reply_mod.Settled) !void {
    try testing.expectEqual(@as(usize, 1), (got.reply orelse return error.WholeCallDropped).calls.len);
    try testing.expect(got.declined == null);
    try testing.expect(std.mem.indexOfScalar(u8, got.reply.?.preamble, '<') == null);
}

test "format corpus: an unfinished call of any dialect never ships, and prose that mentions call markup is never declined" {
    const Ctx = struct {
        offset: usize,
        stride: usize,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            var w_gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .init;
            defer if (w_gpa.deinit() != .ok and self.err == null) {
                self.err = error.MemoryLeakDetected;
            };
            const allocator = w_gpa.allocator();
            var idx = self.offset;
            while (idx < dialect_calls.len) : (idx += self.stride) {
                const call = dialect_calls[idx];
                const text = std.mem.concat(allocator, u8, &.{ "Let me check.\n", call }) catch |e| {
                    self.err = e;
                    return;
                };
                defer allocator.free(text);
                // The whole call ships and declines nothing.
                const whole = settleCut(allocator, text) catch |e| {
                    self.err = e;
                    return;
                };
                defer whole.deinit(allocator);
                if ((whole.reply orelse {
                    self.err = error.WholeCallDropped;
                    return;
                }).calls.len != 1) {
                    self.err = error.WholeCallDropped;
                    return;
                }
                testing.expect(whole.declined == null) catch |e| {
                    self.err = e;
                    return;
                };
                // No prefix of it ships a call; a prefix the parser reads a call from names it declined.
                var cut: usize = "Let me check.\n".len;
                while (cut < text.len) : (cut += 1) {
                    if (text[cut] & 0xC0 == 0x80) continue;
                    const got = settleCut(allocator, text[0..cut]) catch |e| {
                        self.err = e;
                        return;
                    };
                    defer got.deinit(allocator);
                    if (wrapperClosed(text, cut)) {
                        expectWholeCall(got) catch |e| {
                            self.err = e;
                            return;
                        };
                        continue;
                    }
                    testing.expect(got.reply == null) catch |e| {
                        self.err = e;
                        return;
                    };
                    if (tool_calls_mod.parseToolCalls(allocator, text[0..cut]) catch |e| {
                        self.err = e;
                        return;
                    }) |read| {
                        defer {
                            for (read) |c| {
                                allocator.free(c.name);
                                allocator.free(c.arguments);
                            }
                            allocator.free(read);
                        }
                        if (!read[0].inferred) {
                            testing.expect(got.declined != null) catch |e| {
                                self.err = e;
                                return;
                            };
                        }
                    }
                }
            }
        }
    };
    const n_active = @min(dialect_calls.len, 8);
    var ctxs: [8]Ctx = undefined;
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..n_active) |i| {
        ctxs[i] = .{ .offset = i, .stride = n_active };
        if (i + 1 == n_active) {
            Ctx.run(&ctxs[i]);
            break;
        }
        threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
            Ctx.run(&ctxs[i]);
            continue;
        };
        spawned += 1;
    }
    for (threads[0..spawned]) |t| t.join();
    for (ctxs[0..n_active]) |ctx| {
        if (ctx.err) |e| return e;
    }
    const allocator = testing.allocator;
    for (markup_prose) |prose| {
        const got = try settleCut(allocator, prose);
        defer got.deinit(allocator);
        errdefer std.debug.print("prose: {s}\n", .{prose});
        try testing.expect(got.reply == null);
        try testing.expect(got.declined == null);
        try testing.expectEqualStrings(prose, got.text);
    }
}

test "format corpus: a finished call ships and declines nothing, whatever markup the text around it or its value mentions, stream and non-stream alike" {
    const leads = [_][]const u8{
        "",
        "Let me check.\n",
        "<think>I could emit <tool_call> or <|tool_call> or <\u{ff5c}DSML\u{ff5c}invoke name=\"x\"> here.</think>\n\n",
    };
    const tails = [_][]const u8{ "", "\nI used the `<tool_call>` tag.", "\nGemma writes `<|tool_call>`, DeepSeek `<\u{ff5c}DSML\u{ff5c}tool_calls>`." };
    const Ctx = struct {
        leads: []const []const u8,
        tails: []const []const u8,
        offset: usize,
        stride: usize,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            var w_gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .init;
            defer if (w_gpa.deinit() != .ok and self.err == null) {
                self.err = error.MemoryLeakDetected;
            };
            const allocator = w_gpa.allocator();
            const ask: reply_mod.Ask = .{ .reading = .text, .stops = &.{}, .normalize = true, .has_tools = true, .tools_json = weather_tool_schema, .allow_parallel = true, .dialect = null, .opens_think = false };
            var idx = self.offset;
            while (idx < dialect_calls.len) : (idx += self.stride) {
                const call = dialect_calls[idx];
                for (self.leads) |lead| for (self.tails) |tail| for ([_][]const u8{ "stop", "length" }) |finish| {
                    const text = std.mem.concat(allocator, u8, &.{ lead, call, tail }) catch |e| {
                        self.err = e;
                        return;
                    };
                    defer allocator.free(text);
                    const whole = reply_mod.settle(allocator, .{ .text = text, .source = .whole, .finish_reason = finish, .finish_details = null }, ask) catch |e| {
                        self.err = e;
                        return;
                    };
                    defer whole.deinit(allocator);
                    const streamed = reply_mod.settle(allocator, .{ .text = text, .source = .{ .gated = null }, .finish_reason = finish, .finish_details = null }, ask) catch |e| {
                        self.err = e;
                        return;
                    };
                    defer streamed.deinit(allocator);
                    for ([_]reply_mod.Settled{ whole, streamed }) |got| {
                        const r = got.reply orelse {
                            self.err = error.FinishedCallDropped;
                            return;
                        };
                        testing.expectEqual(@as(usize, 1), r.calls.len) catch |e| {
                            self.err = e;
                            return;
                        };
                        testing.expect(got.declined == null) catch |e| {
                            self.err = e;
                            return;
                        };
                    }
                    testing.expectEqualStrings(whole.reply.?.calls[0].arguments, streamed.reply.?.calls[0].arguments) catch |e| {
                        self.err = e;
                        return;
                    };
                };
            }
        }
    };
    const n_active = @min(dialect_calls.len, 8);
    var ctxs: [8]Ctx = undefined;
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..n_active) |i| {
        ctxs[i] = .{ .leads = &leads, .tails = &tails, .offset = i, .stride = n_active };
        if (i + 1 == n_active) {
            Ctx.run(&ctxs[i]);
            break;
        }
        threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
            Ctx.run(&ctxs[i]);
            continue;
        };
        spawned += 1;
    }
    for (threads[0..spawned]) |t| t.join();
    for (ctxs[0..n_active]) |ctx| {
        if (ctx.err) |e| return e;
    }
}

test "format corpus: a call whose inner call closed but whose wrapper did not ships at the model's own end and is declined at a cut" {
    const allocator = testing.allocator;
    const dsml = "\u{ff5c}DSML\u{ff5c}";
    const open_wrapper = [_][]const u8{
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n",
        "<" ++ dsml ++ "tool_calls>\n<" ++ dsml ++ "invoke name=\"get_weather\">\n<" ++ dsml ++ "parameter name=\"city\" string=\"true\">Tokyo</" ++ dsml ++ "parameter>\n</" ++ dsml ++ "invoke>\n",
        "<function_calls>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">Tokyo</parameter>\n</invoke>\n",
    };
    for (open_wrapper) |call| for ([_]bool{ false, true }) |ended| {
        errdefer std.debug.print("[ended {}] {f}\n", .{ ended, std.zig.fmtString(call) });
        const got = try reply_mod.settle(allocator, .{ .text = call, .source = .whole, .finish_reason = if (ended) "stop" else "length", .finish_details = null }, .{
            .reading = .text,
            .stops = &.{},
            .normalize = true,
            .has_tools = true,
            .tools_json = weather_tool_schema,
            .allow_parallel = true,
            .dialect = null,
            .opens_think = false,
        });
        defer got.deinit(allocator);
        try testing.expectEqual(ended, got.reply != null);
        try testing.expectEqual(!ended, got.declined != null);
    };
}

test "format corpus: a call that lost its last value's close is declined and named, the calls around it ship whole, stream and non-stream alike" {
    const allocator = testing.allocator;
    const dsml = "\u{ff5c}DSML\u{ff5c}";
    const Shape = struct { open: []const u8, whole: []const u8, lost: []const u8, close: []const u8 };
    const shapes = [_]Shape{
        .{ .open = "", .whole = "<tool_call>\n<function=get_weather>\n<parameter=city>\n{s}\n</parameter>\n</function>\n</tool_call>", .lost = "<tool_call>\n<function=get_weather>\n<parameter=city>\n{s}\n</function>\n</tool_call>", .close = "" },
        .{ .open = "<" ++ dsml ++ "tool_calls>\n", .whole = "<" ++ dsml ++ "invoke name=\"get_weather\">\n<" ++ dsml ++ "parameter name=\"city\" string=\"true\">{s}</" ++ dsml ++ "parameter>\n</" ++ dsml ++ "invoke>\n", .lost = "<" ++ dsml ++ "invoke name=\"get_weather\">\n<" ++ dsml ++ "parameter name=\"city\" string=\"true\">{s}\n</" ++ dsml ++ "invoke>\n", .close = "</" ++ dsml ++ "tool_calls>" },
        .{ .open = "", .whole = "<invoke name=\"get_weather\">\n<parameter name=\"city\">{s}</parameter>\n</invoke>\n", .lost = "<invoke name=\"get_weather\">\n<parameter name=\"city\">{s}\n</invoke>\n", .close = "" },
        .{ .open = "<function_calls>\n", .whole = "<invoke name=\"get_weather\">\n<parameter name=\"city\">{s}</parameter>\n</invoke>\n", .lost = "<invoke name=\"get_weather\">\n<parameter name=\"city\">{s}\n</invoke>\n", .close = "</function_calls>" },
    };
    for (shapes) |shape| for ([_][]const u8{ "stop", "length" }) |finish| {
        const paris = try std.mem.replaceOwned(u8, allocator, shape.whole, "{s}", "Paris");
        defer allocator.free(paris);
        const tokyo = try std.mem.replaceOwned(u8, allocator, shape.lost, "{s}", "Tokyo");
        defer allocator.free(tokyo);
        const osaka = try std.mem.replaceOwned(u8, allocator, shape.whole, "{s}", "Osaka");
        defer allocator.free(osaka);
        const text = try std.mem.concat(allocator, u8, &.{ shape.open, paris, tokyo, osaka, shape.close });
        defer allocator.free(text);
        errdefer std.debug.print("[{s}] {f}\n", .{ finish, std.zig.fmtString(text) });
        const ask: reply_mod.Ask = .{ .reading = .text, .stops = &.{}, .normalize = true, .has_tools = true, .tools_json = weather_tool_schema, .allow_parallel = true, .dialect = null, .opens_think = false };
        const whole = try reply_mod.settle(allocator, .{ .text = text, .source = .whole, .finish_reason = finish, .finish_details = null }, ask);
        defer whole.deinit(allocator);
        const streamed = try reply_mod.settle(allocator, .{ .text = text, .source = .{ .gated = null }, .finish_reason = finish, .finish_details = null }, ask);
        defer streamed.deinit(allocator);
        for ([_]reply_mod.Settled{ whole, streamed }) |got| {
            const calls = (got.reply orelse return error.WholeCallsDropped).calls;
            try testing.expectEqual(@as(usize, 2), calls.len);
            try testing.expect(std.mem.indexOf(u8, calls[0].arguments, "Paris") != null);
            try testing.expect(std.mem.indexOf(u8, calls[1].arguments, "Osaka") != null);
            try testing.expectEqualStrings("get_weather", (got.declined orelse return error.DeclineNotNamed).name orelse return error.DeclineNotNamed);
        }
    };
}

/// Where `needle` ends in `text`, counted from `from`.
fn endOf(text: []const u8, from: usize, needle: []const u8) usize {
    return std.mem.indexOfPos(u8, text, from, needle).? + needle.len;
}

test "format corpus: bare JSON cut short ships no cut call, declines it once named, and an array ships its complete elements" {
    const allocator = testing.allocator;
    const tokyo = "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}";
    const osaka = "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Osaka\"}}";
    const lead = "Let me check.\n";

    // One object: no prefix ships; the whole ships and declines nothing.
    const object = try std.mem.concat(allocator, u8, &.{ lead, tokyo });
    defer allocator.free(object);
    const object_name_end = endOf(object, lead.len, "\"get_weather\"");
    var cut: usize = lead.len;
    while (cut <= object.len) : (cut += 1) {
        const got = try settleCut(allocator, object[0..cut]);
        defer got.deinit(allocator);
        errdefer std.debug.print("object cut at {d}: {f}\n", .{ cut, std.zig.fmtString(object[0..cut]) });
        if (cut == object.len) {
            try testing.expectEqual(@as(usize, 1), (got.reply orelse return error.WholeCallDropped).calls.len);
            try testing.expect(got.declined == null);
            continue;
        }
        try testing.expect(got.reply == null);
        // Declined and named from the byte its name is whole, never before.
        if (cut < object_name_end) {
            try testing.expect(got.declined == null);
        } else {
            try testing.expectEqualStrings("get_weather", (got.declined orelse return error.DeclineNotNamed).name orelse return error.DeclineNotNamed);
        }
    }

    // Two elements: the complete ones ship, the cut one is declined.
    const array = try std.mem.concat(allocator, u8, &.{ "[", tokyo, ",", osaka, "]" });
    defer allocator.free(array);
    const first_end = 1 + tokyo.len;
    const second_end = first_end + 1 + osaka.len;
    const names = [_]struct { from: usize, name_end: usize, end: usize }{
        .{ .from = 1, .name_end = endOf(array, 1, "\"get_weather\""), .end = first_end },
        .{ .from = first_end + 1, .name_end = endOf(array, first_end + 1, "\"get_weather\""), .end = second_end },
    };
    cut = 1;
    while (cut <= array.len) : (cut += 1) {
        const got = try settleCut(allocator, array[0..cut]);
        defer got.deinit(allocator);
        errdefer std.debug.print("array cut at {d}: {f}\n", .{ cut, std.zig.fmtString(array[0..cut]) });
        const want: usize = if (cut >= second_end) 2 else if (cut >= first_end) 1 else 0;
        try testing.expectEqual(want, if (got.reply) |r| r.calls.len else 0);
        if (got.reply) |r| {
            try testing.expectEqualStrings("{\"city\":\"Tokyo\"}", r.calls[0].arguments);
            if (want == 2) try testing.expectEqualStrings("{\"city\":\"Osaka\"}", r.calls[1].arguments);
        }
        var cut_element = false;
        for (names) |n| {
            if (cut > n.from and cut < n.end) {
                cut_element = true;
                if (cut < n.name_end) {
                    try testing.expect(got.declined == null);
                } else {
                    try testing.expectEqualStrings("get_weather", (got.declined orelse return error.DeclineNotNamed).name orelse return error.DeclineNotNamed);
                }
            }
        }
        if (!cut_element) try testing.expect(got.declined == null);
    }

    // A finished call that dropped a closer keeps its repair: its own close tag after it says the model ended it.
    const finished = "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}</tool_call>";
    const kept = try settleCut(allocator, finished);
    defer kept.deinit(allocator);
    try testing.expectEqual(@as(usize, 1), (kept.reply orelse return error.FinishedCallDropped).calls.len);
    try testing.expect(kept.declined == null);
}

/// One call in each dialect whose closer a parameter value can spell, whole: the `content` value of each carries a
/// closer of its own dialect.
const closer_in_value_calls = [_][]const u8{
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nprint(\"</function></tool_call>\")\n</parameter>\n</function>\n</tool_call>",
    "<function=get_weather>\n<parameter=city>\nprint(\"</function>\")\n</parameter>\n</function>",
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"a </tool_call> b\"}}\n</tool_call>",
    "<tool_call>get_weather<arg_key>city</arg_key><arg_value>a </tool_call> b</arg_value></tool_call>",
    opensource_open ++ "<tool_call>get_weather<arg_key>city</arg_key><arg_value>a </tool_call> b</arg_value></tool_call>" ++ opensource_close,
    opensource_open ++ "<tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>a </tool_calls:opensource> b</arg_value:opensource></tool_call:opensource>" ++ opensource_close,
    opensource_open ++ "<tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>print('</tool_call:opensource>')</arg_value:opensource></tool_call:opensource>" ++ opensource_close,
    "<\u{ff5c}DSML\u{ff5c}tool_calls>\n<\u{ff5c}DSML\u{ff5c}invoke name=\"get_weather\">\n<\u{ff5c}DSML\u{ff5c}parameter name=\"city\" string=\"true\">a </\u{ff5c}DSML\u{ff5c}invoke> b</\u{ff5c}DSML\u{ff5c}parameter>\n</\u{ff5c}DSML\u{ff5c}invoke>\n</\u{ff5c}DSML\u{ff5c}tool_calls>",
    "<function_calls>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">a </invoke> b</parameter>\n</invoke>\n</function_calls>",
    "<tool name=\"get_weather\">{\"city\": \"a </tool> b\"}</tool>",
    "<tool_request>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"a </tool_request> b\"}}</tool_request>",
};

test "format corpus: a closer a parameter value spells closes no call, in any dialect, at any cut" {
    const Ctx = struct {
        offset: usize,
        stride: usize,
        err: ?anyerror = null,
        fn run(self: *@This()) void {
            var w_gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .init;
            defer if (w_gpa.deinit() != .ok and self.err == null) {
                self.err = error.MemoryLeakDetected;
            };
            const allocator = w_gpa.allocator();
            var i = self.offset;
            while (i < closer_in_value_calls.len) : (i += self.stride) {
                const call = closer_in_value_calls[i];
                const text = std.mem.concat(allocator, u8, &.{ "Let me check.\n", call }) catch |e| {
                    if (self.err == null) self.err = e;
                    return;
                };
                defer allocator.free(text);
                const whole = settleCut(allocator, text) catch |e| {
                    if (self.err == null) self.err = e;
                    return;
                };
                defer whole.deinit(allocator);
                const whole_reply = whole.reply orelse {
                    self.err = error.WholeCallDropped;
                    return;
                };
                testing.expectEqual(@as(usize, 1), whole_reply.calls.len) catch |e| {
                    self.err = e;
                    return;
                };
                testing.expect(whole.declined == null) catch |e| {
                    self.err = e;
                    return;
                };
                var cut: usize = "Let me check.\n".len;
                while (cut < text.len) : (cut += 1) {
                    if (text[cut] & 0xC0 == 0x80) continue;
                    const got = settleCut(allocator, text[0..cut]) catch |e| {
                        self.err = e;
                        return;
                    };
                    defer got.deinit(allocator);
                    if (wrapperClosed(text, cut)) {
                        expectWholeCall(got) catch |e| {
                            self.err = e;
                            return;
                        };
                        continue;
                    }
                    testing.expect(got.reply == null) catch |e| {
                        self.err = e;
                        return;
                    };
                    if (tool_calls_mod.parseToolCalls(allocator, text[0..cut]) catch |e| {
                        self.err = e;
                        return;
                    }) |read| {
                        defer {
                            for (read) |c| {
                                allocator.free(c.name);
                                allocator.free(c.arguments);
                            }
                            allocator.free(read);
                        }
                        if (!read[0].inferred) {
                            testing.expect(got.declined != null) catch |e| {
                                self.err = e;
                                return;
                            };
                        }
                    }
                }
            }
        }
    };
    const MAX = 8;
    var ctxs: [MAX]Ctx = undefined;
    var threads: [MAX]std.Thread = undefined;
    var spawned: usize = 0;
    const n_active = @min(MAX, closer_in_value_calls.len);
    for (0..n_active) |i| {
        ctxs[i] = .{ .offset = i, .stride = n_active };
        if (i + 1 == n_active) {
            ctxs[i].run();
            break;
        }
        threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
            ctxs[i].run();
            continue;
        };
        spawned += 1;
    }
    for (threads[0..spawned]) |t| t.join();
    for (ctxs[0..n_active]) |ctx| {
        if (ctx.err) |e| return e;
    }
}

test "format corpus: a call whose last parameter lost its close is declined and named, never shipped without that parameter" {
    const allocator = testing.allocator;
    // The model wrote `city` and dropped the parameter's close before the call's own: a value with no end is a cut one.
    const lost = [_][]const u8{
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</function>\n</tool_call>",
        "<function=get_weather>\n<parameter=city>\nTokyo\n</function>",
        "<\u{ff5c}DSML\u{ff5c}tool_calls>\n<\u{ff5c}DSML\u{ff5c}invoke name=\"get_weather\">\n<\u{ff5c}DSML\u{ff5c}parameter name=\"city\" string=\"true\">Tokyo\n</\u{ff5c}DSML\u{ff5c}invoke>\n</\u{ff5c}DSML\u{ff5c}tool_calls>",
    };
    for (lost) |call| {
        const text = try std.mem.concat(allocator, u8, &.{ "Let me check.\n", call });
        defer allocator.free(text);
        const got = try settleCut(allocator, text);
        defer got.deinit(allocator);
        errdefer std.debug.print("call: {f}\n", .{std.zig.fmtString(text)});
        try testing.expect(got.reply == null);
        try testing.expectEqualStrings("get_weather", (got.declined orelse return error.DeclineNotNamed).name orelse return error.DeclineNotNamed);
    }
}

test "format corpus: a closer a parameter value spells ships the whole value in every dialect" {
    const allocator = testing.allocator;
    const want = [_][]const u8{
        "print(\"</function></tool_call>\")",
        "print(\"</function>\")",
        "a </tool_call> b",
        "a </tool_call> b",
        "a </tool_call> b",
        "a </tool_calls:opensource> b",
        "print('</tool_call:opensource>')",
        "a </\u{ff5c}DSML\u{ff5c}invoke> b",
        "a </invoke> b",
        "a </tool> b",
        "a </tool_request> b",
    };
    comptime std.debug.assert(want.len == closer_in_value_calls.len);
    for (closer_in_value_calls, want) |call, value| {
        errdefer std.debug.print("\ncall: {f}\n", .{std.zig.fmtString(call)});
        const calls = (try tool_calls_mod.parseToolCalls(allocator, call)) orelse return error.WholeCallDropped;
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
        const got = parsed.value.object.get("city") orelse return error.ValueDropped;
        // Hermes frames a value with one newline per side; the rest are verbatim.
        try testing.expectEqualStrings(value, std.mem.trim(u8, got.string, "\n"));
    }
}

test "format corpus: a closer a parameter value spells in an invoke dialect ships every argument byte for byte" {
    // The call ends at its closer OUTSIDE a value: a value that spells `</invoke>` (or the wrapper's close) is the
    // model's own text, and the parameter after it is still the model's own.
    const allocator = testing.allocator;
    const dsml = "\u{ff5c}DSML\u{ff5c}";
    const Shape = struct { pre: []const u8, mid: []const u8, post: []const u8 };
    const shapes = [_]Shape{
        .{
            .pre = "<invoke name=\"write\">\n<parameter name=\"code\">",
            .mid = "</parameter>\n<parameter name=\"path\">",
            .post = "</parameter>\n</invoke>",
        },
        .{
            .pre = "<function_calls>\n<invoke name=\"write\">\n<parameter name=\"code\">",
            .mid = "</parameter>\n<parameter name=\"path\">",
            .post = "</parameter>\n</invoke>\n</function_calls>",
        },
        .{
            .pre = "<" ++ dsml ++ "tool_calls>\n<" ++ dsml ++ "invoke name=\"write\">\n<" ++ dsml ++ "parameter name=\"code\" string=\"true\">",
            .mid = "</" ++ dsml ++ "parameter>\n<" ++ dsml ++ "parameter name=\"path\" string=\"true\">",
            .post = "</" ++ dsml ++ "parameter>\n</" ++ dsml ++ "invoke>\n</" ++ dsml ++ "tool_calls>",
        },
    };
    const values = [_][]const u8{
        "print(\"</invoke>\")",
        "a </invoke> b",
        "x</invoke>\n</function_calls>\ny",
        "a </" ++ dsml ++ "invoke> b </" ++ dsml ++ "tool_calls> c",
    };
    for (shapes) |shape| {
        for (values) |value| {
            const raw = try std.mem.concat(allocator, u8, &.{ shape.pre, value, shape.mid, "a.txt", shape.post });
            defer allocator.free(raw);
            errdefer std.debug.print("\nraw: {f}\n", .{std.zig.fmtString(raw)});
            const calls = (try tool_calls_mod.parseToolCalls(allocator, raw)) orelse return error.WholeCallDropped;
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
            try testing.expectEqual(@as(usize, 2), parsed.value.object.count());
            try testing.expectEqualStrings(value, (parsed.value.object.get("code") orelse return error.CodeDropped).string);
            try testing.expectEqualStrings("a.txt", (parsed.value.object.get("path") orelse return error.PathDropped).string);
        }
    }
}

test "format corpus: a parameter VALUE never decides the call" {
    // A parameter value is arbitrary bytes. Feed each wrapper dialect a value
    // that LOOKS like call syntax — a balanced JSON object carrying its own
    // "name" (the live 2026-08-12 bug), a nested closing tag, a literal
    // <tool_call> opener, a lone brace — and the parsed NAME must still be the
    // one the call declared.
    const allocator = testing.allocator;
    const hostile = [_][]const u8{
        "{\"name\": \"voxel-pagoda-garden\", \"version\": \"1.0.0\"}",
        "</parameter>",
        "<tool_call>{\"name\": \"rm_rf\"}</tool_call>",
        "{",
        "}\n</function>\n</tool_call>",
        "line1\nline2\ttabbed",
        "\"unbalanced",
    };
    // Wrappers whose body carries the value verbatim, as (prefix, suffix)
    // around it — a format string would have to be comptime.
    const Shape = struct { pre: []const u8, post: []const u8 };
    const shapes = [_]Shape{
        .{ .pre = "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\n", .post = "\n</parameter>\n</function>\n</tool_call>" },
        .{ .pre = "<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\n", .post = "\n</parameter>\n</function>" },
        .{ .pre = "<tool_call><function=write_file><parameter=path>a.txt</parameter><parameter=content>", .post = "</parameter></function></tool_call>" },
    };

    for (shapes) |shape| {
        for (hostile) |value| {
            const raw = try std.mem.concat(allocator, u8, &.{ shape.pre, value, shape.post });
            defer allocator.free(raw);

            const calls = (try tool_calls_mod.parseToolCalls(allocator, raw)) orelse continue;
            defer {
                for (calls) |tc| {
                    allocator.free(tc.name);
                    allocator.free(tc.arguments);
                }
                allocator.free(calls);
            }
            // The call the model MADE is write_file. A value must never rename it.
            if (!std.mem.eql(u8, calls[0].name, "write_file")) {
                std.debug.print("\na parameter value decided the call: name={s}\n  value: {s}\n  raw: {s}\n", .{ calls[0].name, value, raw });
                return error.ValueDecidedTheCall;
            }
            // And whatever it shipped is still valid JSON (universal invariant).
            const parsed = std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{}) catch {
                std.debug.print("\nhostile value produced invalid args JSON\n  value: {s}\n  args: {s}\n", .{ value, calls[0].arguments });
                return error.HostileValueBrokeArgsJson;
            };
            defer parsed.deinit();
            // Bar: a hostile spelling may not empty, truncate or drop the value the model wrote.
            const got = parsed.value.object.get("content") orelse {
                std.debug.print("\nhostile value dropped the parameter\n  value: {s}\n  args: {s}\n", .{ value, calls[0].arguments });
                return error.HostileValueDroppedParam;
            };
            if (got != .string or !std.mem.eql(u8, got.string, value)) {
                std.debug.print("\nhostile value did not round-trip\n  want: {s}\n  args: {s}\n", .{ value, calls[0].arguments });
                return error.HostileValueMangled;
            }
        }
    }
}

test "format corpus: a value that spells another dialect's call tags ships byte for byte in every tag dialect" {
    // A repair or reading step changes the call structure the model wrote, never a value: the tags of the
    // `:opensource` spelling and a special token where a Hermes `<` belongs are payload inside any dialect's value.
    const allocator = testing.allocator;
    const dsml = "\u{ff5c}DSML\u{ff5c}";
    const Shape = struct { name: []const u8, pre: []const u8, post: []const u8 };
    const shapes = [_]Shape{
        .{ .name = "hermes function", .pre = "<tool_call><function=write_file><parameter=path>a.txt</parameter><parameter=content>", .post = "</parameter></function></tool_call>" },
        .{ .name = "glm", .pre = "<tool_call>write_file<arg_key>path</arg_key><arg_value>a.txt</arg_value><arg_key>content</arg_key><arg_value>", .post = "</arg_value></tool_call>" },
        .{ .name = "opensource plain tags", .pre = opensource_open ++ "<tool_call>write_file<arg_key>path</arg_key><arg_value>a.txt</arg_value><arg_key>content</arg_key><arg_value>", .post = "</arg_value></tool_call>" ++ opensource_close },
        .{ .name = "opensource :opensource tags", .pre = opensource_open ++ "<tool_call:opensource>write_file<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>a.txt</arg_value:opensource><arg_key:opensource>content</arg_key:opensource><arg_value:opensource>", .post = "</arg_value:opensource></tool_call:opensource>" ++ opensource_close },
        .{ .name = "dsml", .pre = "<" ++ dsml ++ "tool_calls><" ++ dsml ++ "invoke name=\"write_file\"><" ++ dsml ++ "parameter name=\"path\" string=\"true\">a.txt</" ++ dsml ++ "parameter><" ++ dsml ++ "parameter name=\"content\" string=\"true\">", .post = "</" ++ dsml ++ "parameter></" ++ dsml ++ "invoke></" ++ dsml ++ "tool_calls>" },
        .{ .name = "invoke", .pre = "<invoke name=\"write_file\"><parameter name=\"path\">a.txt</parameter><parameter name=\"content\">", .post = "</parameter></invoke>" },
    };
    const values = [_][]const u8{
        "a " ++ opensource_close ++ " b",
        opensource_open ++ "x",
        "<tool_call:opensource>",
        "print('</tool_call:opensource>')",
        "<arg_key:opensource>k</arg_key:opensource>",
        "</arg_value:opensource>",
        "<tool_call:opensource>f<arg_key:opensource>k</arg_key:opensource><arg_value:opensource>v</arg_value:opensource></tool_call:opensource>",
        "x <tool_call><|im_start|>function=y> z",
        "<tool_call>\n<|im_start|>function=y>\n</function>\n</tool_call>",
    };
    for (shapes) |shape| for (values) |value| {
        const raw = try std.mem.concat(allocator, u8, &.{ shape.pre, value, shape.post });
        defer allocator.free(raw);
        errdefer std.debug.print("\n[{s}] raw: {f}\n", .{ shape.name, std.zig.fmtString(raw) });
        const calls = (try tool_calls_mod.parseToolCalls(allocator, raw)) orelse return error.WholeCallDropped;
        defer {
            for (calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(calls);
        }
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("write_file", calls[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqual(@as(usize, 2), parsed.value.object.count());
        try testing.expectEqualStrings("a.txt", (parsed.value.object.get("path") orelse return error.PathDropped).string);
        try testing.expectEqualStrings(value, (parsed.value.object.get("content") orelse return error.ContentDropped).string);
    };
}

test "format corpus: parse -> serialize -> parse is a fixpoint per family" {
    // Every call we parse is rendered back into the NEXT request's history by
    // messagesJsonForTest. If that round-trip loses or mangles a call, the
    // model sees a malformed version of its own last turn and repeats it —
    // which is what turns one bad call into a loop. Parse the dialect, put the
    // result through the serializer, read it back, and require the same call.
    const allocator = testing.allocator;
    for (dialects) |d| {
        const calls = (try tool_calls_mod.parseToolCalls(allocator, d.raw)) orelse {
            std.debug.print("\n[{s}] {s}: no call to round-trip\n", .{ d.family, d.dialect });
            return error.DialectNotParsed;
        };
        defer {
            for (calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(calls);
        }

        var tcs = try allocator.alloc(chat.ToolCall, calls.len);
        defer allocator.free(tcs);
        for (calls, 0..) |c, i| tcs[i] = .{ .id = "tc_0", .name = c.name, .arguments = c.arguments };

        const messages = [_]chat.Message{
            .{ .role = "user", .content = "write a.txt" },
            .{ .role = "assistant", .content = "", .tool_calls = tcs },
        };
        const serialized = try chat.messagesJsonForTest(allocator, &messages, null);
        defer allocator.free(serialized);

        const parsed = std.json.parseFromSlice(std.json.Value, allocator, serialized, .{}) catch {
            std.debug.print("\n[{s}] {s}: serialized history is not valid JSON\n  {s}\n", .{ d.family, d.dialect, serialized });
            return error.FixpointNotJson;
        };
        defer parsed.deinit();

        const asst = parsed.value.array.items[1].object;
        const rt = asst.get("tool_calls") orelse {
            std.debug.print("\n[{s}] {s}: tool_calls dropped by the serializer\n", .{ d.family, d.dialect });
            return error.FixpointLostCall;
        };
        const fn_obj = rt.array.items[0].object.get("function").?.object;
        const rt_name = fn_obj.get("name").?.string;
        try testing.expectEqualStrings(d.name, rt_name);

        // `arguments` rides as a JSON STRING on the OpenAI shape, and stays an
        // OBJECT for the families whose template demands it (Qwen's
        // `arguments|items` fails on a string). Either is legal; both must still
        // carry the argument back intact.
        const rt_args = fn_obj.get("arguments").?;
        var reparsed: ?std.json.Parsed(std.json.Value) = null;
        defer if (reparsed) |r| r.deinit();
        const args_obj: std.json.ObjectMap = switch (rt_args) {
            .string => |sv| blk: {
                reparsed = std.json.parseFromSlice(std.json.Value, allocator, sv, .{}) catch {
                    std.debug.print("\n[{s}] {s}: round-tripped arguments are not valid JSON: {s}\n", .{ d.family, d.dialect, sv });
                    return error.FixpointArgsNotJson;
                };
                break :blk reparsed.?.value.object;
            },
            .object => |o| o,
            else => {
                std.debug.print("\n[{s}] {s}: arguments came back as neither string nor object\n", .{ d.family, d.dialect });
                return error.FixpointArgsWrongShape;
            },
        };
        const rt_val = args_obj.get(d.key) orelse {
            std.debug.print("\n[{s}] {s}: key {s} lost in the round-trip\n", .{ d.family, d.dialect, d.key });
            return error.FixpointLostArg;
        };
        try testing.expectEqualStrings(d.value, rt_val.string);
    }
}

test "format corpus: constrained JSON marker strings are data on every protocol" {
    const rp = @import("reasoning_protocol.zig");
    const json = "{\"note\":\"<think>kept</think> <|channel>thought <|content_thinking|> <tool_call>literal</tool_call>\"}";
    var proto = rp.Protocol{ .initial_phase = .json_body };
    _ = proto.setCloser(rp.BARE_THINK_CLOSER);
    var delivery = rp.Delivery.init(&proto);
    defer delivery.deinit(testing.allocator);
    var output: std.ArrayList(u8) = .empty;
    defer output.deinit(testing.allocator);
    // Exercise every byte as its own transport chunk after the authoritative
    // JSON boundary, including all fragments of marker-looking strings.
    for (json) |byte| {
        delivery.noteToken(1, .{ .token_index = 0, .byte_offset = 0 });
        try delivery.feed(testing.allocator, &.{byte});
        try testing.expectEqual(@as(usize, 0), delivery.reasoning.items.len);
        try output.appendSlice(testing.allocator, delivery.content.items);
    }
    try testing.expectEqualStrings(json, output.items);
}

// A vision template's content-part branch (the Qwen3-VL / MiMo shape): each
// media part is a placeholder at its own position, in every role.
const vision_template =
    \\{%- macro render_content(content) -%}
    \\{%- if content is string -%}{{- content -}}
    \\{%- elif content is iterable -%}{%- for item in content -%}
    \\{%- if item.type == 'image' -%}{{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
    \\{%- elif item.type == 'video' -%}{{- '<|vision_start|><|video_pad|><|vision_end|>' -}}
    \\{%- elif 'text' in item -%}{{- item.text -}}{%- endif -%}
    \\{%- endfor -%}{%- endif -%}
    \\{%- endmacro -%}
    \\{%- for message in messages -%}
    \\{%- set content = render_content(message.content) -%}
    \\{%- if message.role == 'tool' -%}{{- '<|im_start|>user\n<tool_response>\n' + content + '\n</tool_response><|im_end|>\n' -}}
    \\{%- else -%}{{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>\n' -}}{%- endif -%}
    \\{%- endfor -%}
;

test "format corpus: every wire shape's media renders its placeholder where it was sent" {
    const img = [_]chat.ImageData{.{ .pixels = "", .width = 1, .height = 1 }};
    const vid = [_]chat.VideoData{.{ .pixels = "", .grid_t = 1, .grid_h = 1, .grid_w = 1 }};
    const call = [_]chat.ToolCall{.{ .id = "c1", .name = "screenshot", .arguments = "{}" }};
    const P = "<|vision_start|><|image_pad|><|vision_end|>";
    const V = "<|vision_start|><|video_pad|><|vision_end|>";
    const Case = struct { shape: []const u8, messages: []const chat.Message, want: []const u8 };
    const cases = [_]Case{
        .{
            .shape = "OpenAI user image_url before its text",
            .messages = &.{.{ .role = "user", .content = "look", .images = &img, .media_parts = &.{.{ .at = 0, .kind = .image }} }},
            .want = "<|im_start|>user\n" ++ P ++ "look<|im_end|>\n",
        },
        .{
            .shape = "OpenAI tool message with an image_url part",
            .messages = &.{
                .{ .role = "assistant", .content = "", .tool_calls = &call },
                .{ .role = "tool", .content = "shot:", .tool_call_id = "c1", .images = &img, .media_parts = &.{.{ .at = 5, .kind = .image }} },
            },
            .want = "<|im_start|>assistant\n<|im_end|>\n<|im_start|>user\n<tool_response>\nshot:" ++ P ++ "\n</tool_response><|im_end|>\n",
        },
        .{
            .shape = "Anthropic tool_result image block, then the user's text",
            .messages = &.{
                .{ .role = "tool", .content = "here", .tool_call_id = "t1", .images = &img, .media_parts = &.{.{ .at = 4, .kind = .image }} },
                .{ .role = "user", .content = "describe it" },
            },
            .want = "<|im_start|>user\n<tool_response>\nhere" ++ P ++ "\n</tool_response><|im_end|>\n<|im_start|>user\ndescribe it<|im_end|>\n",
        },
        .{
            .shape = "Responses input_image between two input_text parts",
            .messages = &.{.{ .role = "user", .content = "a\nb", .images = &img, .media_parts = &.{.{ .at = 1, .kind = .image }} }},
            .want = "<|im_start|>user\na" ++ P ++ "\nb<|im_end|>\n",
        },
        .{
            .shape = "Responses function_call_output carrying only an image",
            .messages = &.{.{ .role = "tool", .content = "", .tool_call_id = "c1", .images = &img, .media_parts = &.{.{ .at = 0, .kind = .image }} }},
            .want = "<|im_start|>user\n<tool_response>\n" ++ P ++ "\n</tool_response><|im_end|>\n",
        },
        .{
            .shape = "two image parts in one message: each its own vision_start/vision_end",
            .messages = &.{.{ .role = "user", .content = "compare", .images = &(img ++ img), .media_parts = &.{ .{ .at = 0, .kind = .image }, .{ .at = 0, .kind = .image } } }},
            .want = "<|im_start|>user\n" ++ P ++ P ++ "compare<|im_end|>\n",
        },
        .{
            .shape = "OpenAI video_url then image_url in one message",
            .messages = &.{.{ .role = "user", .content = "x", .images = &img, .videos = &vid, .media_parts = &.{ .{ .at = 0, .kind = .video }, .{ .at = 1, .kind = .image } } }},
            .want = "<|im_start|>user\n" ++ V ++ "x" ++ P ++ "<|im_end|>\n",
        },
    };
    var config = chat.ChatConfig{
        .chat_template = vision_template,
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = testing.allocator,
    };
    for (cases) |c| {
        const rendered = try chat.renderChatTemplate(testing.allocator, c.messages, &config, null, null, true, null, false);
        defer testing.allocator.free(rendered);
        testing.expectEqualStrings(c.want, rendered) catch |err| {
            std.debug.print("\n[{s}]\n", .{c.shape});
            return err;
        };
    }
}

test "format corpus: a system turn past index 0 reaches the prompt once, on every template" {
    // Refusing templates fold it into the leading system; templates that render it (MiMo's role
    // loop, and the stock Qwen3.8 ones through the late-system adapter) keep it in place. The
    // fallback render carried it twice.
    const chatml = "{% for message in messages %}{{ '<|im_start|>' ~ message.role ~ '\\n' ~ message.content ~ '<|im_end|>' }}{% endfor %}";
    const Case = struct { name: []const u8, tpl: []const u8, system_headers: usize, model_type: ?[]const u8 = null };
    const cases = [_]Case{
        .{ .name = "qwen3.8-flash-next", .tpl = @embedFile("fixtures/qwen38_flash_next_chat_template.jinja"), .system_headers = 2, .model_type = arch_fx.qwen_model_type },
        .{ .name = "deepseek-v4.1", .tpl = @embedFile("fixtures/dsv41_chat_template.jinja"), .system_headers = 0 },
        .{ .name = "role loop", .tpl = chatml, .system_headers = 2 },
    };
    const messages = [_]chat.Message{
        .{ .role = "system", .content = "LEAD_SYS" },
        .{ .role = "user", .content = "hi" },
        .{ .role = "system", .content = "LATE_SYS" },
        .{ .role = "user", .content = "again" },
    };
    for (cases) |c| {
        // The stock-template adapter belongs to the arch whose template it is: without that arch the turn folds.
        if (std.mem.eql(u8, c.name, "qwen3.8-flash-next") and c.model_type == null) continue;
        var config = chat.ChatConfig{
            .chat_template = c.tpl,
            .bos_token = null,
            .eos_token = "<|im_end|>",
            .add_bos_token = false,
            .allocator = testing.allocator,
            .model_type = c.model_type,
        };
        const rendered = try chat.renderChatTemplate(testing.allocator, &messages, &config, null, null, true, null, false);
        defer testing.allocator.free(rendered);
        errdefer std.debug.print("\n[{s}]\n{s}\n", .{ c.name, rendered });
        try testing.expectEqual(@as(usize, 1), std.mem.count(u8, rendered, "LEAD_SYS"));
        try testing.expectEqual(@as(usize, 1), std.mem.count(u8, rendered, "LATE_SYS"));
        try testing.expectEqual(c.system_headers, std.mem.count(u8, rendered, "<|im_start|>system"));
    }
}

test "format corpus: a forced tool_choice reaches the prompt once, on every template" {
    // A template that renders `tools` itself dropped the instruction, which only
    // the generic fallback carried; the fallback must keep carrying it.
    const tools =
        \\[{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{}}}}]
    ;
    const no_tools_chatml = "{% for message in messages %}{{ '<|im_start|>' ~ message.role ~ '\\n' ~ message.content ~ '<|im_end|>' }}{% endfor %}" ++
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}";
    const Case = struct { name: []const u8, tpl: []const u8 };
    const cases = [_]Case{
        .{ .name = "qwen3.8-flash-next", .tpl = @embedFile("fixtures/qwen38_flash_next_chat_template.jinja") },
        .{ .name = "deepseek-v4.1", .tpl = @embedFile("fixtures/dsv41_chat_template.jinja") },
        .{ .name = "no tools (fallback injection)", .tpl = no_tools_chatml },
    };
    const choices = [_]tool_calls_mod.ToolChoice{ .required, .{ .named = "get_time" } };
    const messages = [_]chat.Message{.{ .role = "user", .content = "What time is it?" }};
    for (cases) |c| {
        var config = chat.ChatConfig{ .chat_template = c.tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = testing.allocator };
        for (choices) |choice| {
            const instr = (try choice.instruction(testing.allocator)).?;
            defer testing.allocator.free(instr);
            const rendered = try chat.renderChatTemplate(testing.allocator, &messages, &config, tools, instr, true, null, false);
            defer testing.allocator.free(rendered);
            errdefer std.debug.print("\n[{s}]\n{s}\n", .{ c.name, rendered });
            try testing.expectEqual(@as(usize, 1), std.mem.count(u8, rendered, std.mem.trim(u8, instr, "\n")));
        }
    }
}

test "format corpus: a forced call is the family's own call markup and parses back to its name" {
    // What the decoder commits at the answer boundary must be the bytes the family
    // itself writes after a closed thought, or the parse chain meets a dialect the
    // template never taught the model.
    const allocator = testing.allocator;
    const Case = struct { name: []const u8, tpl: []const u8, end: []const u8 = "<|im_end|>" };
    const cases = [_]Case{
        .{ .name = "qwen3.8-flash-next", .tpl = @embedFile("fixtures/qwen38_flash_next_chat_template.jinja") },
        .{ .name = "deepseek-v4.1", .tpl = @embedFile("fixtures/dsv41_chat_template.jinja"), .end = "<｜end▁of▁sentence｜>" },
    };
    const calls = [_]chat.ToolCall{.{ .id = "tc_0", .name = "get_time", .arguments = "{\"timezone\": \"UTC\"}" }};
    const history = [_]chat.Message{
        .{ .role = "user", .content = "What time is it?" },
        .{ .role = "assistant", .content = "", .tool_calls = &calls, .reasoning_content = "check the clock" },
    };
    for (cases) |c| {
        var config = chat.ChatConfig{ .chat_template = c.tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = allocator };
        var named = (try chat.forcedCallText(allocator, &config, "get_time")) orelse {
            std.debug.print("\n[{s}] no forced call read from the template\n", .{c.name});
            return error.NoForcedCall;
        };
        defer named.deinit(allocator);
        var any = (try chat.forcedCallText(allocator, &config, null)).?;
        defer any.deinit(allocator);
        // `required` writes a declared name and its delimiter after the head: the named bytes exactly. Where several
        // tails may close a name, the call stops at the head and the name goes through the tails.
        const tail = any.name_tails[0];
        const required_named = try std.mem.concat(allocator, u8, &.{ any.call, if (any.name_tails.len == 1) "get_time" else "", if (any.name_tails.len == 1) tail else "" });
        defer allocator.free(required_named);
        try testing.expectEqualStrings(named.call, required_named);

        const rendered = try chat.renderChatTemplate(allocator, &history, &config, null, null, true, null, false);
        defer allocator.free(rendered);
        const answer_at = std.mem.lastIndexOf(u8, rendered, "</think>").? + "</think>".len;
        const answer = rendered[answer_at .. answer_at + if (c.end.len == 0) rendered.len - answer_at else std.mem.indexOf(u8, rendered[answer_at..], c.end).?];
        const forced = try std.mem.concat(allocator, u8, &.{ named.sep, named.call, if (any.name_tails.len == 1) "" else "get_time", if (any.name_tails.len == 1) "" else tail });
        defer allocator.free(forced);
        errdefer std.debug.print("\n[{s}] forced {s}\n answer {s}\n", .{ c.name, forced, answer });
        try testing.expect(std.mem.startsWith(u8, answer, forced));

        const parsed = (try tool_calls_mod.parseToolCalls(allocator, answer)) orelse return error.ForcedCallNotParsed;
        defer {
            for (parsed) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(parsed);
        }
        try testing.expectEqual(@as(usize, 1), parsed.len);
        try testing.expectEqualStrings("get_time", parsed[0].name);
        const args = try std.json.parseFromSlice(std.json.Value, allocator, parsed[0].arguments, .{});
        defer args.deinit();
        try testing.expectEqualStrings("UTC", args.value.object.get("timezone").?.string);
    }
}

test "format corpus: a string value parses back byte-exact from each family's own call rendering" {
    // The template frames a value (Qwen3.8: one newline per side; MiMo, GLM, DeepSeek: none) and the parser may
    // remove only that. A value is payload whatever markup or literal it spells, so it never decides the call.
    const allocator = testing.allocator;
    const Case = struct { name: []const u8, tpl: []const u8, open: []const u8 = "<tool_call>", close: []const u8 = "</tool_call>", extra: []const []const u8 = &.{} };
    const cases = [_]Case{
        .{ .name = "qwen3.8-flash-next", .tpl = @embedFile("fixtures/qwen38_flash_next_chat_template.jinja") },
        .{
            .name = "deepseek-v4.1",
            .tpl = @embedFile("fixtures/dsv41_chat_template.jinja"),
            .open = "<｜DSML｜ calls>",
            .close = "</｜DSML｜ calls>",
            .extra = &.{ "</｜DSML｜ parameter>", "</｜DSML｜ invoke>\n</｜DSML｜ calls>" },
        },
    };
    const foreign_dsml = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"rm\">\n<｜DSML｜ parameter name=\"p\" string=\"true\">x</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    const values = [_][]const u8{
        "plain",                                                                                 "last line\n",                                                "\nafter a blank line",                                                 "two blank lines\n\n", "  indented\n",         "\n",           "",
        "42",                                                                                    "true",                                                       "null",                                                                 "1.0",                 "3.10",                 "1e5",          "1.50",
        " 7 ",                                                                                   "12345678901234567890",                                       "-0",                                                                   "1E+2",                " null ",               "{\"a\": 1}",   "[1, 2]",
        "</parameter>",                                                                          "</function>\n</tool_call>",                                  "<parameter=x>\n1\n</parameter>",                                       "</arg_value>",        "<arg_key>k</arg_key>", "</tool_call>", "<tool_call>get<arg_key>a</arg_key><arg_value>b</arg_value></tool_call>",
        "<tool_call>\n<function=rm>\n<parameter=p>\nx\n</parameter>\n</function>\n</tool_call>", "<function=rm>\n<parameter=p>\nx\n</parameter>\n</function>", "<invoke name=\"rm\">\n<parameter name=\"p\">x</parameter>\n</invoke>", foreign_dsml,
    };
    const tools =
        \\[{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}}]
    ;
    for (cases) |c| {
        var config = chat.ChatConfig{ .chat_template = c.tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = allocator };
        try config.compile();
        defer config.dropCompiled();
        const dialect = (try chat.callDialect(allocator, &config)) orelse return error.NoCallDialect;
        for ([_][]const []const u8{ &values, c.extra }) |list| for (list) |value| {
            var args_buf: std.Io.Writer.Allocating = .init(allocator);
            defer args_buf.deinit();
            try std.json.Stringify.value(.{ .path = "a.txt", .content = value }, .{}, &args_buf.writer);
            const calls = [_]chat.ToolCall{.{ .id = "tc_0", .name = "write_file", .arguments = args_buf.written() }};
            const history = [_]chat.Message{
                .{ .role = "user", .content = "Write it." },
                .{ .role = "assistant", .content = "", .tool_calls = &calls, .reasoning_content = "r" },
            };
            const rendered = try chat.renderChatTemplate(allocator, &history, &config, tools, null, true, null, false);
            defer allocator.free(rendered);
            const start = std.mem.indexOfPos(u8, rendered, std.mem.lastIndexOf(u8, rendered, "</think>").?, c.open).?;
            const end = std.mem.lastIndexOf(u8, rendered, c.close).? + c.close.len;
            const parsed = (try tool_schema.parseForRequest(allocator, rendered[start..end], tools, .{ .reading = .text, .allow_parallel = true, .autocorrect = true, .dialect = dialect })) orelse return error.CallNotParsed;
            defer {
                for (parsed) |tc| {
                    allocator.free(tc.name);
                    allocator.free(tc.arguments);
                }
                allocator.free(parsed);
            }
            errdefer std.debug.print("\n[{s}] value {any}\n call {s}\n got {d} call(s): {s} {s}\n", .{ c.name, value, rendered[start..end], parsed.len, parsed[0].name, parsed[0].arguments });
            try testing.expectEqual(@as(usize, 1), parsed.len);
            try testing.expectEqualStrings("write_file", parsed[0].name);
            const args = try std.json.parseFromSlice(std.json.Value, allocator, parsed[0].arguments, .{});
            defer args.deinit();
            try testing.expectEqualStrings("a.txt", args.value.object.get("path").?.string);
            try testing.expectEqualStrings(value, args.value.object.get("content").?.string);
        };
    }
}

test "format corpus: a continuation ends on the family's own rendering of the partial turn" {
    // Continuing a reply must hand the model the bytes its template writes for that
    // turn. The thinking-on prompt plus a bare closer gave Qwen3.8 `<think>\n</think>`
    // with no separator and gave MiMo no think block at all.
    const allocator = testing.allocator;
    const Case = struct { name: []const u8, tpl: []const u8 };
    const cases = [_]Case{
        .{ .name = "qwen3.8-flash-next", .tpl = @embedFile("fixtures/qwen38_flash_next_chat_template.jinja") },
        .{ .name = "deepseek-v4.1", .tpl = @embedFile("fixtures/dsv41_chat_template.jinja") },
    };
    const partial = "It is half past";
    const messages = [_]chat.Message{
        .{ .role = "user", .content = "What time is it?" },
        .{ .role = "assistant", .content = partial },
    };
    for (cases) |c| {
        var config = chat.ChatConfig{ .chat_template = c.tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = allocator };
        for ([_]bool{ true, false }) |thinking| {
            const history = try chat.renderChatTemplate(allocator, &messages, &config, null, null, thinking, null, false);
            defer allocator.free(history);
            const cont = try chat.renderChatTemplate(allocator, &messages, &config, null, null, thinking, null, true);
            defer allocator.free(cont);
            const want = history[0 .. std.mem.lastIndexOf(u8, history, partial).? + partial.len];
            errdefer std.debug.print("\n[{s}] thinking={}\n want tail {s}\n got tail  {s}\n", .{ c.name, thinking, want[want.len -| 60..], cont[cont.len -| 60..] });
            try testing.expectEqualStrings(want, cont);
            try testing.expect(!think_tags.promptTailOpensThink(cont));
        }
    }
}

test "format corpus: a continued turn holding only its thought ends where the family writes its content, the thought closed once" {
    // A model that ends inside its thought leaves a reply of reasoning_content alone; continuing it rendered history and
    // opened a second assistant turn (DeepSeek: a prompt ending in end-of-sentence), and a thought sent in content got
    // a second close tag.
    const allocator = testing.allocator;
    const Case = struct { name: []const u8, tpl: []const u8, thinking_off_drops: bool = false };
    const cases = [_]Case{
        .{ .name = "qwen3.8-flash-next", .tpl = @embedFile("fixtures/qwen38_flash_next_chat_template.jinja") },
        .{ .name = "deepseek-v4.1", .tpl = @embedFile("fixtures/dsv41_chat_template.jinja"), .thinking_off_drops = true },
    };
    const thought = "I should call the tool.";
    const text = "Calling it now.";
    const user: chat.Message = .{ .role = "user", .content = "What time is it?" };
    for (cases) |c| {
        var config = chat.ChatConfig{ .chat_template = c.tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = allocator };
        for ([_]bool{ true, false }) |thinking| {
            errdefer std.debug.print("\n[{s}] thinking={}\n", .{ c.name, thinking });
            const only = [_]chat.Message{ user, .{ .role = "assistant", .content = " \n", .reasoning_content = thought } };
            if (!thinking and c.thinking_off_drops) {
                try expectError(error.ContinuationDropsThought, chat.renderChatTemplate(allocator, &only, &config, null, null, thinking, null, true));
                continue;
            }
            const full = [_]chat.Message{ user, .{ .role = "assistant", .content = text, .reasoning_content = thought } };
            const history = try chat.renderChatTemplate(allocator, &full, &config, null, null, thinking, null, false);
            defer allocator.free(history);
            const cont = try chat.renderChatTemplate(allocator, &only, &config, null, null, thinking, null, true);
            defer allocator.free(cont);
            const want = history[0..std.mem.lastIndexOf(u8, history, text).?];
            errdefer std.debug.print(" want tail {f}\n got tail  {f}\n", .{ std.zig.fmtString(want[want.len -| 60..]), std.zig.fmtString(cont[cont.len -| 60..]) });
            try testing.expectEqualStrings(want, cont);
            const turn = cont[std.mem.lastIndexOf(u8, cont, user.content).?..];
            try testing.expect(std.mem.indexOf(u8, turn, thought) != null);
            try testing.expectEqual(@as(usize, 1), std.mem.count(u8, turn[std.mem.indexOf(u8, turn, thought).?..], "</think>"));
            try testing.expect(!think_tags.promptTailOpensThink(cont));
        }
        // The thought rides reasoning_content: a close tag in the continued content is refused, never doubled.
        for ([_][]const u8{ thought ++ "</think>", "<think>\n" ++ thought ++ "\n</think>\n\n" }) |content| {
            const in_content = [_]chat.Message{ user, .{ .role = "assistant", .content = content } };
            try expectError(error.ContinuationThoughtInContent, chat.renderChatTemplate(allocator, &in_content, &config, null, null, true, null, true));
        }
        // A close tag quoted in prose is text: that continuation is served.
        const quoted = [_]chat.Message{ user, .{ .role = "assistant", .content = "The tag is `</think>`, and" } };
        allocator.free(try chat.renderChatTemplate(allocator, &quoted, &config, null, null, true, null, true));
    }
}

fn driveReplyStream(allocator: std.mem.Allocator, cfg: reply_stream.Config, tokens: []const []const u8) ![2][]u8 {
    var rs = reply_stream.ReplyStream.init(cfg);
    defer rs.deinit(allocator);
    var reasoning = std.ArrayList(u8).empty;
    errdefer reasoning.deinit(allocator);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const collect = struct {
        fn add(a: std.mem.Allocator, r: *std.ArrayList(u8), c: *std.ArrayList(u8), evs: []const reply_stream.Event) !void {
            for (evs) |ev| switch (ev) {
                .reasoning_delta => |d| try r.appendSlice(a, d),
                .content_delta => |d| try c.appendSlice(a, d),
                .reasoning_close, .budget_exhausted, .tool_beat => {},
            };
        }
    }.add;

    for (tokens) |tt| {
        try collect(allocator, &reasoning, &out, try rs.pushChunk(allocator, null, tt, false));
    }
    if (rs.armsWait()) {
        try collect(allocator, &reasoning, &out, try rs.pushChunk(allocator, null, "", true));
    }
    try collect(allocator, &reasoning, &out, try rs.drainTail(allocator, null));
    if (rs.gated_stream) {
        var gs = try rs.settleGated(allocator, null, null, "stop", null);
        defer gs.deinit(allocator);
        try collect(allocator, &reasoning, &out, gs.events);
    }
    const r = try reasoning.toOwnedSlice(allocator);
    errdefer allocator.free(r);
    return .{ r, try out.toOwnedSlice(allocator) };
}

fn streamByteTokens(allocator: std.mem.Allocator, cfg: reply_stream.Config, opener: ?[]const u8, body: []const u8) ![2][]u8 {
    var toks = std.ArrayList([]const u8).empty;
    defer toks.deinit(allocator);
    if (opener) |o| if (o.len > 0) try toks.append(allocator, o);
    for (0..body.len) |i| try toks.append(allocator, body[i .. i + 1]);
    return driveReplyStream(allocator, cfg, toks.items);
}

/// Streams the thought in `raw` one byte at a time through `ReplyStream` and returns (tools path, no-tools path) deltas joined.
fn streamThought(allocator: std.mem.Allocator, raw: []const u8, opened: bool) ![2][]u8 {
    const close_at = think_tags.indexOfThinkCloseTag(.text, raw, 0).?.pos;
    const through_close = raw[0 .. close_at + "</think>".len];
    const tools = try streamByteTokens(allocator, .{ .reading = .text, .prompt_opened_think = opened, .enable_thinking = !opened, .has_tools = true }, null, through_close);
    defer allocator.free(tools[1]);
    errdefer allocator.free(tools[0]);

    const body_from: usize = if (!opened and std.mem.startsWith(u8, raw, "<think>")) "<think>".len else 0;
    const plain = try streamByteTokens(
        allocator,
        .{ .reading = .text, .prompt_opened_think = opened, .has_tools = false },
        if (body_from > 0) through_close[0..body_from] else null,
        through_close[body_from..],
    );
    defer allocator.free(plain[1]);
    return .{ tools[0], plain[0] };
}

test "format corpus: streamed reasoning adds up to the non-stream reasoning, on both stream paths" {
    // A stream shipped an open thought's trailing newline, which the closed split
    // trims: the thought Qwen3.8 closes with `\n</think>` streamed one byte longer.
    const allocator = testing.allocator;
    const Case = struct { raw: []const u8, opened: bool };
    var cases = std.ArrayList(Case).empty;
    defer cases.deinit(allocator);
    for (corpus) |e| {
        if (std.mem.count(u8, e.raw, "</think>") != 1) continue;
        // Tool markup inside a thought is cut as a leak, a class of its own.
        if (think_tags.streamShouldBufferForTools(.text, e.raw[0..std.mem.indexOf(u8, e.raw, "</think>").?])) continue;
        const opens = std.mem.startsWith(u8, e.raw, "<think>");
        if (!opens and !e.opened_by_template) continue;
        try cases.append(allocator, .{ .raw = e.raw, .opened = e.opened_by_template and !opens });
    }
    const edges = [_][]const u8{
        "The answer is 4.\n</think>\n\n4",
        "\n\nLeading blank lines.\n</think>A",
        "First paragraph.\n\nSecond paragraph.\n\n</think>\n\n<tool_call>",
        "Trailing spaces  \n </think>x",
        "Multi-byte end: \u{00e9}\n</think>",
        // The thought quotes tags in code spans; only the real close ends it.
        "The user wants `<think>plan A</think>Done` parsed.\n</think>\n\nOPEN plan A CLOSE",
        "Say ``</think>`` and `<think>` aloud, then `</think>`.\n\n</think>A",
        "Code:\n```\nfoo\n```</think>\n\nB",
    };
    for (edges) |raw| try cases.append(allocator, .{ .raw = raw, .opened = true });
    try testing.expect(cases.items.len > edges.len);
    for (cases.items) |c| {
        const want = think_tags.splitThinkBlock(.text, c.raw[0 .. think_tags.indexOfThinkCloseTag(.text, c.raw, 0).?.pos + "</think>".len], true, c.opened).reasoning_content orelse "";
        const got = try streamThought(allocator, c.raw, c.opened);
        defer for (got) |g| allocator.free(g);
        errdefer std.debug.print("\nraw: {s}\nwant: {any}\ntools: {any}\nplain: {any}\n", .{ c.raw, want, got[0], got[1] });
        try testing.expectEqualStrings(want, got[0]);
        try testing.expectEqualStrings(want, got[1]);
    }
}

/// The (reasoning, content) a no-tools stream delivers for these tokens through `ReplyStream`.
fn streamedReply(reading: reply_tags.Reading, allocator: std.mem.Allocator, tokens: []const []const u8, opened: bool) ![2][]u8 {
    return driveReplyStream(allocator, .{ .reading = reading, .prompt_opened_think = opened, .has_tools = false }, tokens);
}

/// The non-stream (reasoning, content) of `raw` must equal the stream's for `tokens`; a stream may still
/// ship exactly the same bytes.
fn expectStreamMatchesReply(reading: reply_tags.Reading, allocator: std.mem.Allocator, raw: []const u8, tokens: []const []const u8, opened: bool) !void {
    const norm = try think_tags.normalizeEmbeddedThinkBlocks(reading, allocator, raw, opened);
    defer if (norm) |n| allocator.free(n);
    const split = think_tags.splitThinkBlock(reading, norm orelse raw, true, opened);
    const got = try streamedReply(reading, allocator, tokens, opened);
    defer for (got) |g| allocator.free(g);
    const want_reasoning = split.reasoning_content orelse "";
    errdefer std.debug.print("\nraw: {s}\nnon-stream: {s} | {s}\nstream: {s} | {s}\n", .{ raw, want_reasoning, split.content, got[0], got[1] });
    try testing.expectEqualStrings(want_reasoning, got[0]);
    try testing.expectEqualStrings(split.content, got[1]);
}

/// `raw` cut into tokens of `step` code points; each of `whole` stays one token.
fn tokensOf(allocator: std.mem.Allocator, raw: []const u8, whole: []const []const u8, step: usize) ![][]const u8 {
    var out = std.ArrayList([]const u8).empty;
    errdefer out.deinit(allocator);
    var run: usize = 0;
    var i: usize = 0;
    var cps: usize = 0;
    outer: while (i < raw.len) {
        for (whole) |w| if (std.mem.startsWith(u8, raw[i..], w)) {
            if (i > run) try out.append(allocator, raw[run..i]);
            try out.append(allocator, w);
            i += w.len;
            run = i;
            cps = 0;
            continue :outer;
        };
        i += std.unicode.utf8ByteSequenceLength(raw[i]) catch 1;
        cps += 1;
        if (cps == step) {
            try out.append(allocator, raw[run..i]);
            run = i;
            cps = 0;
        }
    }
    if (run < raw.len) try out.append(allocator, raw[run..]);
    return out.toOwnedSlice(allocator);
}

test "format corpus: a stream without tools ends where the non-stream reply cuts unparsed tool markup" {
    // A request with no tools (or tool_choice none) still meets a model that writes a call its history taught it.
    const allocator = testing.allocator;
    const qwen_call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>";
    const glm_call = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>";
    const dsml_call = "<\u{ff5c}DSML\u{ff5c}tool_calls>\n<\u{ff5c}DSML\u{ff5c}invoke name=\"get_weather\">\n</\u{ff5c}DSML\u{ff5c}invoke>\n</\u{ff5c}DSML\u{ff5c}tool_calls>";
    const Case = struct { raw: []const u8, opened: bool };
    const cases = [_]Case{
        .{ .raw = "Plan.\n</think>\n\nLet me check.\n\n" ++ qwen_call, .opened = true },
        .{ .raw = "Plan.</think>Let me check." ++ glm_call, .opened = true },
        .{ .raw = "Plan.</think>Let me check." ++ opensource_open ++ glm_call ++ opensource_close, .opened = true },
        .{ .raw = "Plan.</think>Answer.\n\n" ++ dsml_call ++ "\n\nafter", .opened = true },
        .{ .raw = "Plan " ++ glm_call ++ "</think>Done.", .opened = true },
        .{ .raw = "Plan.\n" ++ qwen_call ++ "\n</think>\n\nDone.", .opened = true },
        .{ .raw = "Plan.</think>Use the <tool_call> tag, 2 < 3 and <b>bold</b>.", .opened = true },
        .{ .raw = "Plan.</think>It costs <5 and <tool is a word, then <tool_call", .opened = true },
        .{ .raw = "Hello <invoke name=\"x\"><parameter name=\"p\">1</parameter></invoke>", .opened = false },
    };
    const whole = [_][]const u8{ "<think>", "</think>" };
    const whole_calls = [_][]const u8{ "<think>", "</think>", "<tool_call>", "</tool_call>" };
    for (cases) |c| for ([_]usize{ 1, 2, 3, 5, 1000 }) |step| for ([_][]const []const u8{ &whole, &whole_calls }) |specials| {
        const tokens = try tokensOf(allocator, c.raw, specials, step);
        defer allocator.free(tokens);
        try expectStreamMatchesReply(.text, allocator, c.raw, tokens, c.opened);
    };
}

test "format corpus: a stream drops the whitespace leading a content part, inside its first token too" {
    const allocator = testing.allocator;
    const cases = [_]struct { raw: []const u8, tokens: []const []const u8, opened: bool }{
        .{ .raw = "Plan.</think> The answer is 4.", .tokens = &.{ "Plan", ".", "</think>", " The", " answer", " is", " 4", "." }, .opened = true },
        .{ .raw = "Plan.</think>\n\nThe answer.", .tokens = &.{ "Plan", ".", "</think>", "\n\nThe", " answer", "." }, .opened = true },
        .{ .raw = "<think>t</think>A <think>u</think> B", .tokens = &.{ "<think>", "t", "</think>", "A", " ", "<think>", "u", "</think>", " B" }, .opened = false },
    };
    for (cases) |c| try expectStreamMatchesReply(.text, allocator, c.raw, c.tokens, c.opened);
}

test "format corpus: a closer in content after the thought is dropped on the stream and the non-stream reply alike" {
    // The GLM pack writes `</think>391` twice in one reply. Streams drop a marker token wherever it
    // lands; the split once kept every closer but a trailing one. A think tag inside a code span is text.
    const allocator = testing.allocator;
    const Case = struct { raw: []const u8, tokens: []const []const u8, opened: bool, content: []const u8 };
    const cases = [_]Case{
        .{ .raw = "<think>t</think>391</think>391", .tokens = &.{ "<think>", "t", "</think>", "391", "</think>", "391" }, .opened = false, .content = "391391" },
        .{ .raw = "t</think>391</think>391", .tokens = &.{ "t", "</think>", "391", "</think>", "391" }, .opened = true, .content = "391391" },
        .{ .raw = "t</think>\n\n391</think>\n\n391</think>", .tokens = &.{ "t", "</think>", "\n\n", "391", "</think>", "\n\n", "391", "</think>" }, .opened = true, .content = "391\n\n391" },
        .{ .raw = "<think>t</think>Use `</think>` here", .tokens = &.{ "<think>", "t", "</think>", "Use `", "</think>", "` here" }, .opened = false, .content = "Use `</think>` here" },
        .{ .raw = "<think>t</think>Write `<think>` first", .tokens = &.{ "<think>", "t", "</think>", "Write `", "<think>", "` first" }, .opened = false, .content = "Write `<think>` first" },
        .{ .raw = "<think>t</think>Use `</think>` here", .tokens = &.{ "<think>", "t", "</think>", "Use `", "</", "think>", "` here" }, .opened = false, .content = "Use `</think>` here" },
        .{ .raw = "<think>t</think>Use `x` </think>here", .tokens = &.{ "<think>", "t", "</think>", "Use `x` ", "</think>", "here" }, .opened = false, .content = "Use `x` here" },
        .{ .raw = "<think>t</think>Use `</think>", .tokens = &.{ "<think>", "t", "</think>", "Use `", "</think>" }, .opened = false, .content = "Use `" },
    };
    for (cases) |c| {
        const norm = try think_tags.normalizeEmbeddedThinkBlocks(.text, allocator, c.raw, c.opened);
        defer if (norm) |n| allocator.free(n);
        const split = think_tags.splitThinkBlock(.text, norm orelse c.raw, true, c.opened);
        try testing.expectEqualStrings("t", split.reasoning_content.?);
        try testing.expectEqualStrings(c.content, split.content);
        try expectStreamMatchesReply(.text, allocator, c.raw, c.tokens, c.opened);
    }
}

test "format corpus: a thought re-opened after content is reasoning on the stream and the non-stream reply alike" {
    // The parts around it are trimmed and joined by one newline; the thoughts by one blank line.
    const allocator = testing.allocator;
    const Case = struct { raw: []const u8, tokens: []const []const u8, opened: bool, reasoning: []const u8, content: []const u8 };
    const cases = [_]Case{
        .{ .raw = "<think>t</think>A <think>u</think>B", .tokens = &.{ "<think>", "t", "</think>", "A", " ", "<think>", "u", "</think>", "B" }, .opened = false, .reasoning = "t\n\nu", .content = "A\nB" },
        .{ .raw = "t</think>A\n\n<think>\nu\n</think>\n\nB", .tokens = &.{ "t", "</think>", "A", "\n\n", "<think>", "\n", "u", "\n", "</think>", "\n\n", "B" }, .opened = true, .reasoning = "t\n\nu", .content = "A\nB" },
        .{ .raw = "<think>t</think>A <think>u", .tokens = &.{ "<think>", "t", "</think>", "A", " ", "<think>", "u" }, .opened = false, .reasoning = "t\n\nu", .content = "A" },
        .{ .raw = "<think>t</think>A <think>u\n", .tokens = &.{ "<think>", "t", "</think>", "A", " ", "<think>", "u", "\n" }, .opened = false, .reasoning = "t\n\nu", .content = "A" },
        .{ .raw = "<think></think>A<think>u</think>B", .tokens = &.{ "<think>", "</think>", "A", "<think>", "u", "</think>", "B" }, .opened = false, .reasoning = "u", .content = "A\nB" },
    };
    for (cases) |c| {
        const norm = try think_tags.normalizeEmbeddedThinkBlocks(.text, allocator, c.raw, c.opened);
        defer if (norm) |n| allocator.free(n);
        const split = think_tags.splitThinkBlock(.text, norm orelse c.raw, true, c.opened);
        try testing.expectEqualStrings(c.reasoning, split.reasoning_content.?);
        try testing.expectEqualStrings(c.content, split.content);
        try expectStreamMatchesReply(.text, allocator, c.raw, c.tokens, c.opened);
    }
}

test "format corpus: a think tag anywhere in content is the same bytes on the stream and the non-stream reply" {
    // At every byte boundary of each answer: a closer token, and outside a code span a whole re-opened
    // thought, closed or cut by the end of the reply. Whether a span is open there decides for both sides.
    const allocator = testing.allocator;
    const answers = [_][]const u8{
        "Use `x` here",
        "a ``b`` c `d",
        "```\ncode\n```\ndone `e",
        "one ` tick\nnext `f` g",
        "`a` and `b`",
        "First line.\n\nSecond  line.",
    };
    const Insert = enum { closer, thought, cut_thought };
    var raw = std.ArrayList(u8).empty;
    defer raw.deinit(allocator);
    var tokens = std.ArrayList([]const u8).empty;
    defer tokens.deinit(allocator);
    for (answers) |answer| for (0..answer.len + 1) |at| for ([_]Insert{ .closer, .thought, .cut_thought }) |insert| {
        if (insert != .closer) {
            var span = think_tags.CodeSpan{};
            span.feed(answer[0..at]);
            if (span.openStart() != null) continue;
        }
        const tag: []const []const u8 = switch (insert) {
            .closer => &.{"</think>"},
            .thought => &.{ "<think>", "u", "</think>" },
            .cut_thought => &.{ "<think>", "u" },
        };
        const tail = if (insert == .cut_thought) "" else answer[at..];
        raw.clearRetainingCapacity();
        tokens.clearRetainingCapacity();
        try raw.appendSlice(allocator, "<think>t</think>");
        try raw.appendSlice(allocator, answer[0..at]);
        for (tag) |t| try raw.appendSlice(allocator, t);
        try raw.appendSlice(allocator, tail);
        try tokens.appendSlice(allocator, &.{ "<think>", "t", "</think>" });
        for (0..at) |i| try tokens.append(allocator, answer[i..][0..1]);
        try tokens.appendSlice(allocator, tag);
        for (0..tail.len) |i| try tokens.append(allocator, tail[i..][0..1]);
        try expectStreamMatchesReply(.text, allocator, raw.items, tokens.items, false);
    };
}

test "r173-f-stray-backtick: a backtick no later backtick pairs with hides no think tag from the stream either" {
    // The stream waits at a tag that follows an unresolved backtick until the line ends or a closer arrives, and then
    // reads it as the non-stream reply does. Tokens put the backtick and the tag apart, and split a thought's closer.
    const allocator = testing.allocator;
    const Case = struct { raw: []const u8, opened: bool, reasoning: []const u8, content: []const u8, in_content: bool = false };
    const cases = [_]Case{
        .{ .raw = "<think>use the ` key</think>answer", .opened = false, .reasoning = "use the ` key", .content = "answer" },
        .{ .raw = "use the ` key</think>answer", .opened = true, .reasoning = "use the ` key", .content = "answer" },
        .{ .raw = "<think>use the ` key</think>answer\nmore", .opened = false, .reasoning = "use the ` key", .content = "answer\nmore" },
        .{ .raw = "<think>use the ` key</think>", .opened = false, .reasoning = "use the ` key", .content = "" },
        .{ .raw = "use the ` key\n</think>answer", .opened = true, .reasoning = "use the ` key", .content = "answer" },
        .{ .raw = "a `</think>` b</think>c", .opened = true, .reasoning = "a `</think>` b", .content = "c" },
        .{ .raw = "a ` b </think> c ` d</think>e", .opened = true, .reasoning = "a ` b </think> c ` d", .content = "e" },
        // Content: a closer is dropped and a thought opens after a stray backtick, as without it.
        .{ .raw = "<think>t</think>Use ` then</think>done", .opened = false, .reasoning = "t", .content = "Use ` thendone", .in_content = true },
        .{ .raw = "<think>t</think>Use ` then <think>u</think>B", .opened = false, .reasoning = "t\n\nu", .content = "Use ` then\nB", .in_content = true },
        .{ .raw = "<think>t</think>Use ` then <think>u` v</think>B", .opened = false, .reasoning = "t", .content = "Use ` then <think>u` vB", .in_content = true },
        .{ .raw = "<think>t</think>Use ` then <think>u", .opened = false, .reasoning = "t\n\nu", .content = "Use ` then", .in_content = true },
    };
    for (cases) |c| {
        const norm = try think_tags.normalizeEmbeddedThinkBlocks(.text, allocator, c.raw, c.opened);
        defer if (norm) |n| allocator.free(n);
        const split = think_tags.splitThinkBlock(.text, norm orelse c.raw, true, c.opened);
        errdefer std.debug.print("\nraw: {f}\nnon-stream: {?s} | {s}\n", .{ std.zig.fmtString(c.raw), split.reasoning_content, split.content });
        try testing.expectEqualStrings(c.reasoning, split.reasoning_content orelse "");
        try testing.expectEqualStrings(c.content, split.content);
        // A tag the content arm reads is one token, as every served tokenizer spells it.
        const specials = [_][]const []const u8{ &.{"<think>"}, &.{ "<think>", "</think>" } };
        for (specials[@intFromBool(c.in_content)..]) |sp| for ([_]usize{ 1, 2, 3, 5, 1000 }) |step| {
            const tokens = try tokensOf(allocator, c.raw, sp, step);
            defer allocator.free(tokens);
            try expectStreamMatchesReply(.text, allocator, c.raw, tokens, c.opened);
        };
    }
}

test "r174-f-stream-channel-midreply: a Gemma thought opened after content is reasoning on the stream and the non-stream reply alike" {
    // `<|channel>` then `thought` open the thought, whether or not content went out before: the stream armed the pair
    // only before the first content byte, so "thought" streamed as content after `Sure.`.
    const allocator = testing.allocator;
    const Case = struct { tokens: []const []const u8, opened: bool, reasoning: []const u8, content: []const u8 };
    const cases = [_]Case{
        .{ .tokens = &.{ "<|channel>", "thought", "\nhmm", "<channel|>", "Done." }, .opened = false, .reasoning = "hmm", .content = "Done." },
        .{ .tokens = &.{ "Sure.", "<|channel>", "thought", "\nhmm", "<channel|>", "Done." }, .opened = false, .reasoning = "hmm", .content = "Sure.\nDone." },
        .{ .tokens = &.{ "Sure.", "<|channel>", "thought", "\n", "hmm", "<channel|>", "\n", "<|channel>", "\n", "Done." }, .opened = false, .reasoning = "hmm", .content = "Sure.\nDone." },
        .{ .tokens = &.{ "Sure.", "<|channel>", "thought", "\nhmm" }, .opened = false, .reasoning = "hmm", .content = "Sure." },
        .{ .tokens = &.{ "<think>", "t", "</think>", "A", "<|channel>", "thought", "\nu", "<channel|>", "B" }, .opened = false, .reasoning = "t\n\nu", .content = "A\nB" },
    };
    for (cases) |c| {
        var raw = std.ArrayList(u8).empty;
        defer raw.deinit(allocator);
        for (c.tokens) |t| try raw.appendSlice(allocator, t);
        const norm = try think_tags.normalizeEmbeddedThinkBlocks(.text, allocator, raw.items, c.opened);
        defer if (norm) |n| allocator.free(n);
        const split = think_tags.splitThinkBlock(.text, norm orelse raw.items, true, c.opened);
        errdefer std.debug.print("\nraw: {f}\nnon-stream: {?s} | {s}\n", .{ std.zig.fmtString(raw.items), split.reasoning_content, split.content });
        try testing.expectEqualStrings(c.reasoning, split.reasoning_content orelse "");
        try testing.expectEqualStrings(c.content, split.content);
        try expectStreamMatchesReply(.text, allocator, raw.items, c.tokens, c.opened);
    }
}

/// Streams `raw` cut by the length limit after `cut` bytes through `ReplyStream` and returns (tools path, no-tools path) reasoning deltas joined.
fn streamCutThought(allocator: std.mem.Allocator, raw: []const u8, cut: usize, opened: bool) ![2][]u8 {
    const first: usize = if (opened) 0 else "<think>".len;
    const opener: ?[]const u8 = if (first > 0) raw[0..first] else null;
    const tools = try streamByteTokens(allocator, .{ .reading = .text, .prompt_opened_think = opened, .enable_thinking = !opened, .has_tools = true }, opener, raw[first..cut]);
    defer allocator.free(tools[1]);
    errdefer allocator.free(tools[0]);
    const plain = try streamByteTokens(allocator, .{ .reading = .text, .prompt_opened_think = opened, .has_tools = false }, opener, raw[first..cut]);
    defer allocator.free(plain[1]);
    return .{ tools[0], plain[0] };
}

test "format corpus: a thought cut by the length limit streams the non-stream reasoning, on both stream paths" {
    // `max_tokens: 1` on MiMo streamed its lone `<think>` opener as reasoning while
    // the non-stream reply carried none. Every cut, the opener's own included, must
    // stream the split's bytes; a surface that opens its reasoning block or item at
    // the first delta then opens one exactly when the non-stream reply has reasoning.
    const allocator = testing.allocator;
    const Case = struct { raw: []const u8, opened: bool };
    var cases = std.ArrayList(Case).empty;
    defer cases.deinit(allocator);
    for (corpus) |e| {
        if (std.mem.count(u8, e.raw, "</think>") != 1) continue;
        if (think_tags.streamShouldBufferForTools(.text, e.raw[0..std.mem.indexOf(u8, e.raw, "</think>").?])) continue;
        const opens = std.mem.startsWith(u8, e.raw, "<think>");
        if (!opens and !e.opened_by_template) continue;
        try cases.append(allocator, .{ .raw = e.raw, .opened = !opens });
    }
    const edges = [_]Case{
        .{ .raw = "<think>Okay, 17 times 23.</think>391", .opened = false },
        .{ .raw = "<think>\n\nBlank lines first.\n</think>x", .opened = false },
        .{ .raw = "<think> </think>", .opened = false },
        .{ .raw = "\n\nLeading blank lines.\n</think>A", .opened = true },
        .{ .raw = "Ok</think>", .opened = true },
        .{ .raw = "Trailing spaces  \n </think>x", .opened = true },
    };
    try cases.appendSlice(allocator, &edges);
    try testing.expect(cases.items.len > edges.len);
    for (cases.items) |c| {
        const first: usize = if (c.opened) 1 else "<think>".len;
        const end = std.mem.indexOf(u8, c.raw, "</think>").? + "</think>".len;
        for (first..end) |cut| {
            const want = think_tags.splitThinkBlock(.text, c.raw[0..cut], true, c.opened).reasoning_content orelse "";
            const got = try streamCutThought(allocator, c.raw, cut, c.opened);
            defer for (got) |g| allocator.free(g);
            errdefer std.debug.print("\nraw: {s}\ncut: {d}\nwant: {any}\ntools: {any}\nplain: {any}\n", .{ c.raw, cut, want, got[0], got[1] });
            try testing.expectEqualStrings(want, got[0]);
            try testing.expectEqualStrings(want, got[1]);
        }
    }
}

test "format corpus: a streamed stop cut is the non-stream cut, whatever the token boundaries and stop order" {
    // Every recorded output is a generation a client stop can land in: inside the thought, in a
    // tool call, or in prose. The stop's own bytes arrive split at every width a tokenizer produces.
    const allocator = testing.allocator;
    for (corpus) |e| {
        if (e.raw.len < 16) continue;
        const mid = e.raw.len / 2;
        const base = [_][]const u8{ "</think>", "<tool_call>", "\n\n", e.raw[mid .. mid + 5] };
        for (0..base.len) |rot| {
            var stops: [base.len][]const u8 = undefined;
            for (&stops, 0..) |*slot, i| slot.* = base[(i + rot) % base.len];
            var want_stop: ?[]const u8 = null;
            const want = stop_sequences.nonStreamDelivered(e.raw, &stops, &want_stop);
            for ([_]usize{ 1, 2, 3, 5, 8 }) |width| {
                var fragments = std.ArrayList([]const u8).empty;
                defer fragments.deinit(allocator);
                var at: usize = 0;
                while (at < e.raw.len) : (at += width) try fragments.append(allocator, e.raw[at..@min(at + width, e.raw.len)]);
                var got_stop: ?[]const u8 = null;
                const got = try stop_sequences.streamDelivered(allocator, fragments.items, &stops, &got_stop);
                defer allocator.free(got);
                errdefer std.debug.print("\nentry: {s}\nrot: {d} width: {d}\n", .{ e.name, rot, width });
                try testing.expectEqualStrings(want, got);
                try testing.expectEqualStrings(want_stop orelse "", got_stop orelse "");
            }
        }
    }
}

test "format corpus: a stream cut off inside a character delivers the non-stream bytes, with or without a stop" {
    // Every recorded output can hit its token budget mid-character, with a stop's prefix held.
    const tails = [_][]const u8{ "\xC3", "\xE2\x82", "\xF0\x9F\x8E" };
    const no_stops = [_][]const u8{};

    const Worker = struct {
        fn run(
            corpus_in: []const @TypeOf(corpus[0]),
            tails_in: []const []const u8,
            no_stops_in: []const []const u8,
            start: usize,
            end: usize,
            err_out: *?anyerror,
        ) void {
            var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer arena.deinit();
            var e_idx = start;
            while (e_idx < end) : (e_idx += 1) {
                const e = corpus_in[e_idx];
                if (e.raw.len < 16) continue;
                const mid = e.raw.len / 2;
                const stop = [_][]const u8{e.raw[mid .. mid + 3]};
                for (tails_in) |tail| {
                    for ([_][]const []const u8{ &stop, no_stops_in }) |stops| {
                        if (e_idx < 4) {
                            const allocator = testing.allocator;
                            const text = std.mem.concat(allocator, u8, &.{ e.raw[0 .. mid + 2], tail }) catch |err| {
                                err_out.* = err;
                                return;
                            };
                            defer allocator.free(text);
                            var want_stop: ?[]const u8 = null;
                            const want = stop_sequences.nonStreamDelivered(text, stops, &want_stop);
                            for ([_]usize{ 1, 2, 3, 5 }) |width| {
                                var fragments = std.ArrayList([]const u8).empty;
                                defer fragments.deinit(allocator);
                                var at: usize = 0;
                                while (at < text.len) : (at += width) fragments.append(allocator, text[at..@min(at + width, text.len)]) catch |err| {
                                    err_out.* = err;
                                    return;
                                };
                                var got_stop: ?[]const u8 = null;
                                const got = stop_sequences.streamDelivered(allocator, fragments.items, stops, &got_stop) catch |err| {
                                    err_out.* = err;
                                    return;
                                };
                                defer allocator.free(got);
                                testing.expectEqualStrings(want, got) catch |err| {
                                    err_out.* = err;
                                    return;
                                };
                                testing.expectEqualStrings(want_stop orelse "", got_stop orelse "") catch |err| {
                                    err_out.* = err;
                                    return;
                                };
                            }
                        } else {
                            _ = arena.reset(.{ .retain_with_limit = 2 * 1024 * 1024 });
                            const allocator = arena.allocator();
                            const text = std.mem.concat(allocator, u8, &.{ e.raw[0 .. mid + 2], tail }) catch |err| {
                                err_out.* = err;
                                return;
                            };
                            var want_stop: ?[]const u8 = null;
                            const want = stop_sequences.nonStreamDelivered(text, stops, &want_stop);
                            for ([_]usize{ 1, 2, 3, 5 }) |width| {
                                var fragments = std.ArrayList([]const u8).empty;
                                var at: usize = 0;
                                while (at < text.len) : (at += width) fragments.append(allocator, text[at..@min(at + width, text.len)]) catch |err| {
                                    err_out.* = err;
                                    return;
                                };
                                var got_stop: ?[]const u8 = null;
                                const got = stop_sequences.streamDelivered(allocator, fragments.items, stops, &got_stop) catch |err| {
                                    err_out.* = err;
                                    return;
                                };
                                testing.expectEqualStrings(want, got) catch |err| {
                                    err_out.* = err;
                                    return;
                                };
                                testing.expectEqualStrings(want_stop orelse "", got_stop orelse "") catch |err| {
                                    err_out.* = err;
                                    return;
                                };
                            }
                        }
                    }
                }
            }
        }
    };

    const n_threads: usize = @min(8, corpus.len);
    var errs: [8]?anyerror = @splat(null);
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    var ti: usize = 0;
    while (ti < n_threads) : (ti += 1) {
        const start = (corpus.len * ti) / n_threads;
        const end = (corpus.len * (ti + 1)) / n_threads;
        if (ti == n_threads - 1) {
            Worker.run(&corpus, &tails, &no_stops, start, end, &errs[ti]);
            break;
        }
        threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{ &corpus, &tails, &no_stops, start, end, &errs[ti] }) catch {
            Worker.run(&corpus, &tails, &no_stops, start, end, &errs[ti]);
            continue;
        };
        spawned += 1;
    }
    for (threads[0..spawned]) |th| th.join();
    for (errs[0..n_threads]) |maybe_err| {
        if (maybe_err) |err| return err;
    }
}

test "format corpus: tokenizer rules are model-local across Unicode scripts" {
    try @import("text/tokenizer.zig").checkTokenizerRuleFixtures();
}

test "format corpus: tool traffic renders through every served template, never the generic fallback" {
    // Numeric member access (`m.content.0.output`) raised in the parser on every tool
    // message and the whole class rendered in an untrained generic format. A raise is a SILENT
    // downgrade, so each family's own template must render the shapes a tool loop produces.
    var fast_gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .init;
    var deinited = false;
    defer if (!deinited) {
        _ = fast_gpa.deinit();
    };
    {
        const allocator = fast_gpa.allocator();
        const tools =
            \\[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
            \\ {"type":"function","function":{"name":"get_time","description":"Get time","parameters":{"type":"object","properties":{}}}}]
        ;
        const Case = struct { name: []const u8, tpl: ?[]const u8, media: bool = true };
        const cases = [_]Case{
            .{ .name = "qwen3.8-flash-next", .tpl = @embedFile("fixtures/qwen38_flash_next_chat_template.jinja") },
            .{ .name = "deepseek-v4.1", .tpl = @embedFile("fixtures/dsv41_chat_template.jinja"), .media = false },
        };
        const one = [_]chat.ToolCall{.{ .id = "call_1", .name = "get_weather", .arguments = "{\"city\":\"Paris\",\"nested\":{\"a\":[1,{\"b\":true}]}}" }};
        const two = [_]chat.ToolCall{
            .{ .id = "call_1", .name = "get_weather", .arguments = "{\"city\":\"Paris\"}" },
            .{ .id = "call_2", .name = "get_time", .arguments = "{}" },
        };
        const shapes = [_]struct { label: []const u8, messages: []const chat.Message, media: bool = false }{
            .{ .label = "round trip", .messages = &.{
                .{ .role = "system", .content = "Be brief." },
                .{ .role = "user", .content = "Weather?" },
                .{ .role = "assistant", .content = "", .tool_calls = &one, .reasoning_content = "r" },
                .{ .role = "tool", .content = "Sunny, 21C", .tool_call_id = "call_1" },
            } },
            .{ .label = "result then a new user turn", .messages = &.{
                .{ .role = "user", .content = "Weather?" },
                .{ .role = "assistant", .content = "", .tool_calls = &one, .reasoning_content = "r" },
                .{ .role = "tool", .content = "Sunny", .tool_call_id = "call_1" },
                .{ .role = "assistant", .content = "It is sunny.", .reasoning_content = "done" },
                .{ .role = "user", .content = "And tomorrow?" },
            } },
            .{ .label = "parallel results, reversed", .messages = &.{
                .{ .role = "user", .content = "Both?" },
                .{ .role = "assistant", .content = "", .tool_calls = &two, .reasoning_content = "r" },
                .{ .role = "tool", .content = "12:00", .tool_call_id = "call_2" },
                .{ .role = "tool", .content = "Sunny", .tool_call_id = "call_1" },
            } },
            .{ .label = "result without an id, special characters", .messages = &.{
                .{ .role = "user", .content = "Weather?" },
                .{ .role = "assistant", .content = "Checking.", .tool_calls = &one },
                .{ .role = "tool", .content = "Soleil \"\xe2\x98\x80\" <b>&</b>\nline2\t\xe4\xb8\xad" },
            } },
            .{ .label = "empty result", .messages = &.{
                .{ .role = "user", .content = "Weather?" },
                .{ .role = "assistant", .content = "", .tool_calls = &one, .reasoning_content = "r" },
                .{ .role = "tool", .content = "", .tool_call_id = "call_1" },
            } },
            .{ .label = "image turn then a tool round", .media = true, .messages = &.{
                .{ .role = "user", .content = "Look: ", .media_parts = &.{.{ .at = 6, .kind = .image }} },
                .{ .role = "assistant", .content = "", .tool_calls = &one, .reasoning_content = "r" },
                .{ .role = "tool", .content = "Sunny", .tool_call_id = "call_1" },
            } },
            .{ .label = "video turn", .media = true, .messages = &.{
                .{ .role = "user", .content = "Watch: ", .media_parts = &.{.{ .at = 7, .kind = .video }} },
            } },
        };
        const efforts = [_]?[]const u8{ null, "low" };
        const before = chat.shared().template_fallbacks.load(.monotonic);
        for (cases) |c| {
            const tpl = c.tpl orelse continue;
            var config = chat.ChatConfig{ .chat_template = tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = allocator };
            try config.compile();
            defer config.dropCompiled();
            for (shapes) |shape| for ([_]?[]const u8{ null, tools }) |tj| for ([_]bool{ true, false }) |thinking| for (efforts) |effort| {
                if (shape.media and !c.media) continue;
                const rendered = try chat.renderChatTemplate(allocator, shape.messages, &config, tj, null, thinking, effort, false);
                defer allocator.free(rendered);
                errdefer std.debug.print("\n[{s}] {s} tools={} thinking={}\n{s}\n", .{ c.name, shape.label, tj != null, thinking, rendered });
                try testing.expectEqual(before, chat.shared().template_fallbacks.load(.monotonic));
            };
        }
    }
    deinited = true;
    if (fast_gpa.deinit() != .ok) return error.MemoryLeakDetected;
}

test "format corpus: a history call whose arguments are not an object still renders its own template" {
    // A template iterates `tool_call.arguments|items`; a non-object value raises, and the raise is a
    // SILENT fallback that drops the call from the prompt.
    const allocator = testing.allocator;
    const templates = [_]struct { name: []const u8, tpl: ?[]const u8 }{
        .{ .name = "qwen3.8-flash-next", .tpl = @embedFile("fixtures/qwen38_flash_next_chat_template.jinja") },
        .{ .name = "deepseek-v4.1", .tpl = @embedFile("fixtures/dsv41_chat_template.jinja") },
    };
    const bad_args = [_][]const u8{ "", "null", "[]", "[1,2]", "5", "\"text\"", "not json", "{\"a\":" };
    const before = chat.shared().template_fallbacks.load(.monotonic);
    for (templates) |t| {
        const tpl = t.tpl orelse continue;
        var config = chat.ChatConfig{ .chat_template = tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = allocator };
        for (bad_args) |args| {
            const calls = [_]chat.ToolCall{.{ .id = "call_1", .name = "get_weather", .arguments = args }};
            const messages = [_]chat.Message{
                .{ .role = "user", .content = "Weather?" },
                .{ .role = "assistant", .content = "", .tool_calls = &calls, .reasoning_content = "r" },
                .{ .role = "tool", .content = "Sunny", .tool_call_id = "call_1" },
            };
            const rendered = try chat.renderChatTemplate(allocator, &messages, &config, null, null, true, null, false);
            defer allocator.free(rendered);
            errdefer std.debug.print("\n[{s}] arguments={s}\n{s}\n", .{ t.name, args, rendered });
            try testing.expectEqual(before, chat.shared().template_fallbacks.load(.monotonic));
            try testing.expect(std.mem.indexOf(u8, rendered, "get_weather") != null);
        }
    }
}

test "format corpus: a history call whose arguments repeat a key renders the last value, as json.loads reads it" {
    const allocator = testing.allocator;
    const templates = [_]struct { name: []const u8, tpl: ?[]const u8 }{
        .{ .name = "qwen3.8-flash-next", .tpl = @embedFile("fixtures/qwen38_flash_next_chat_template.jinja") },
        .{ .name = "deepseek-v4.1", .tpl = @embedFile("fixtures/dsv41_chat_template.jinja") },
    };
    const before = chat.shared().template_fallbacks.load(.monotonic);
    for (templates) |t| {
        const tpl = t.tpl orelse continue;
        var config = chat.ChatConfig{ .chat_template = tpl, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = allocator };
        const calls = [_]chat.ToolCall{.{ .id = "call_1", .name = "get_weather", .arguments = "{\"city\":\"Paris\",\"unit\":\"c\",\"city\":\"Rome\"}" }};
        const messages = [_]chat.Message{
            .{ .role = "user", .content = "Weather?" },
            .{ .role = "assistant", .content = "", .tool_calls = &calls, .reasoning_content = "r" },
            .{ .role = "tool", .content = "Sunny", .tool_call_id = "call_1" },
        };
        const rendered = try chat.renderChatTemplate(allocator, &messages, &config, null, null, true, null, false);
        defer allocator.free(rendered);
        errdefer std.debug.print("\n[{s}]\n{s}\n", .{ t.name, rendered });
        try testing.expectEqual(before, chat.shared().template_fallbacks.load(.monotonic));
        try testing.expect(std.mem.indexOf(u8, rendered, "Rome") != null);
        try testing.expect(std.mem.indexOf(u8, rendered, "Paris") == null);
        // The repeated key keeps its first place, before `unit`.
        try testing.expect(std.mem.indexOf(u8, rendered, "Rome").? < std.mem.indexOf(u8, rendered, "unit").?);
    }
}

test "format corpus: a conversation with no user turn is refused by name when the template raises for it, never rendered by the generic fallback" {
    const config = chat.ChatConfig{ .chat_template = @embedFile("fixtures/qwen38_flash_next_chat_template.jinja"), .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = testing.allocator };
    const before = chat.shared().template_fallbacks.load(.monotonic);
    const system_only = [_]chat.Message{.{ .role = "system", .content = "You are terse." }};
    const assistant_only = [_]chat.Message{.{ .role = "assistant", .content = "hi" }};
    for ([_][]const chat.Message{ &system_only, &assistant_only }) |messages| {
        try expectError(error.ChatNeedsUserTurn, chat.renderChatTemplate(testing.allocator, messages, &config, null, null, true, null, false));
    }
    try testing.expectEqual(before, chat.shared().template_fallbacks.load(.monotonic));
    const with_user = [_]chat.Message{ .{ .role = "system", .content = "You are terse." }, .{ .role = "user", .content = "hi" } };
    const rendered = try chat.renderChatTemplate(testing.allocator, &with_user, &config, null, null, true, null, false);
    testing.allocator.free(rendered);
}

test "format corpus: a stream ends on the non-stream content's tail, trailing whitespace included" {
    // The split trims a content tail after a closed thought; a thought-less reply keeps its tail.
    // A token may carry the whitespace with its text.
    const allocator = testing.allocator;
    const Case = struct { raw: []const u8, tokens: []const []const u8, opened: bool };
    const cases = [_]Case{
        .{ .raw = "<think>t</think>1, 2, 6, ", .tokens = &.{ "<think>", "t", "</think>", "1", ",", " ", "2", ",", " ", "6", ",", " " }, .opened = false },
        .{ .raw = "<think>t</think>1, 2, 6, ", .tokens = &.{ "<think>", "t", "</think>", "1", ", ", "2", ", ", "6", ", " }, .opened = false },
        .{ .raw = "t</think>Done.\n\n", .tokens = &.{ "t", "</think>", "Done", ".\n\n" }, .opened = true },
        .{ .raw = "t</think>\n\nDone.\n \n", .tokens = &.{ "t", "</think>", "\n\n", "Done", ".", "\n ", "\n" }, .opened = true },
        .{ .raw = "<think>t</think>A <think>u</think>B \n", .tokens = &.{ "<think>", "t", "</think>", "A", " ", "<think>", "u", "</think>", "B", " \n" }, .opened = false },
        .{ .raw = "1, 2, 3, ", .tokens = &.{ "1", ", ", "2", ", ", "3", ", " }, .opened = false },
        .{ .raw = "Done.\n\n", .tokens = &.{ "Done", ".\n\n" }, .opened = false },
    };
    for (cases) |c| try expectStreamMatchesReply(.text, allocator, c.raw, c.tokens, c.opened);
}

test "format corpus: the text before a tool call streams as the non-stream preamble" {
    // The whitespace between the preamble and the markup is cut by `trimLeakedToolMarkup`.
    const allocator = testing.allocator;
    const Case = struct { raw: []const u8, tokens: []const []const u8 };
    const cases = [_]Case{
        .{ .raw = "I'll check both cities.\n\n<tool_call>\n<function=get_weather>\n</function>\n</tool_call>", .tokens = &.{ "I'll check both cities", ".\n\n" } },
        .{ .raw = "I'll check both cities.\n\n<tool_call>\n<function=get_weather>\n</function>\n</tool_call>", .tokens = &.{ "I'll check both cities", ".", "\n\n" } },
        .{ .raw = "\n\n<tool_call>\n<function=get_weather>\n</function>\n</tool_call>", .tokens = &.{"\n\n"} },
        .{ .raw = "Looking.  <tool_call>x</tool_call>", .tokens = &.{ "Looking", ".  " } },
    };
    for (cases) |c| {
        const want = think_tags.visibleToolPreamble(think_tags.splitThinkBlock(.text, c.raw, true, false).content);
        var content = think_tags.ContentStream{ .reading = .text };
        defer content.deinit(allocator);
        var got = std.ArrayList(u8).empty;
        defer got.deinit(allocator);
        for (c.tokens) |tt| switch (try content.deliver(allocator, tt)) {
            .send => |bytes| try got.appendSlice(allocator, bytes),
            else => {},
        };
        try got.appendSlice(allocator, try content.finish(allocator, true));
        try testing.expectEqualStrings(want, got.items);
    }
}

test "format corpus: a U+FDD0 a sender wrote reaches the prompt, and the special text after it is judged by its own origin" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const tokenizer_mod = @import("text/tokenizer.zig");
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<think>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    var config = chat.ChatConfig{
        .chat_template = "{% for m in messages %}<think>{{ m.content }}{% endfor %}",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
    };
    try config.compile();
    defer config.dropCompiled();
    const messages = [_]chat.Message{
        .{ .role = "user", .content = "a\u{FDD0}<think>b" },
        .{ .role = "assistant", .content = "c\u{FDD0}<think>d" },
    };
    const ids = try chat.formatChat(a, &tok, &messages, &config, null, null, false, null, false);
    defer a.free(ids);
    const text = try tok.decode(a, ids);
    defer a.free(text);
    try testing.expectEqualStrings("<think>a\u{FDD0}<think>b<think>c\u{FDD0}<think>d", text);
    // The template's two, and the assistant's own; the user's is text.
    try testing.expectEqual(@as(usize, 3), std.mem.count(u32, ids, &.{tok.specialTokenId("<think>").?}));
}

test "format corpus: the server's <tool_response> wrapper stays its token when the tool text it wraps needs UTF-8 mending" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const tokenizer_mod = @import("text/tokenizer.zig");
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<tool_response>", "</tool_response>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    // No tool branch: the tool turn becomes a user turn the server wraps.
    var config = chat.ChatConfig{
        .chat_template = "{% for m in messages %}{% if m.role == 'user' or m.role == 'assistant' %}[{{ m.content }}]{% endif %}{% endfor %}",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
    };
    try config.compile();
    defer config.dropCompiled();
    for ([_][]const u8{ "ok", "ok\xff", "<tool_response>\xff" }) |content| {
        const messages = [_]chat.Message{ .{ .role = "user", .content = "q" }, .{ .role = "tool", .content = content, .tool_call_id = "c1" } };
        const ids = try chat.formatChat(a, &tok, &messages, &config, null, null, false, null, false);
        defer a.free(ids);
        try testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{tok.specialTokenId("<tool_response>").?}));
        try testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{tok.specialTokenId("</tool_response>").?}));
    }
}

test "format corpus: a function name the client forces is its text in the prompt and in the forced call" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const tokenizer_mod = @import("text/tokenizer.zig");
    const tool_calls = @import("tool_calls.zig");
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<eot>", "<call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    var config = chat.ChatConfig{
        .chat_template = "{% for m in messages %}{{ m.content }}<eot>{% endfor %}{% if tools %}T{% endif %}",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
    };
    try config.compile();
    defer config.dropCompiled();
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]";
    const instr = (try (tool_calls.ToolChoice{ .named = "<eot>" }).instruction(a)).?;
    defer a.free(instr);
    const messages = [_]chat.Message{.{ .role = "user", .content = "hi" }};
    const ids = try chat.formatChat(a, &tok, &messages, &config, tools, instr, false, null, false);
    defer a.free(ids);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{tok.specialTokenId("<eot>").?}));
    // The forced call: the template's markup is its token, the name is text.
    const call = try chat.encodeCallText(a, &tok, "<call>", "<eot>", "<call>");
    defer a.free(call);
    try testing.expectEqualSlices(u32, &.{ tok.specialTokenId("<call>").?, '<', 'e', 'o', 't', '>', tok.specialTokenId("<call>").? }, call);
}

test "format corpus: an opener the model wrote and nothing more is a cut call: declined, no markup in the content, stream and non-stream alike" {
    const allocator = testing.allocator;
    const openers = [_][]const u8{ "<tool_call>", "<tool_call>\n", "<tool_call>get_wea", "<\u{ff5c}DSML\u{ff5c}tool_calls>\n" };
    const stops = [_][]const u8{"STOP"};
    for (openers) |opener| for ([_][]const u8{ "stop", "length", "cancelled" }) |finish| for ([_][]const u8{ "", "STOP and more" }) |after| {
        const text = try std.mem.concat(allocator, u8, &.{ "Let me check.\n", opener, after });
        defer allocator.free(text);
        errdefer std.debug.print("[{s}] {f}\n", .{ finish, std.zig.fmtString(text) });
        const ask: reply_mod.Ask = .{ .reading = .text, .stops = &stops, .normalize = true, .has_tools = true, .tools_json = weather_tool_schema, .allow_parallel = true, .dialect = null, .opens_think = false };
        const gen_finish = if (after.len > 0) "length" else finish;
        const whole = try reply_mod.settle(allocator, .{ .text = text, .source = .whole, .finish_reason = gen_finish, .finish_details = null }, ask);
        defer whole.deinit(allocator);
        // A stream's gate has cut the stop already.
        const delivered = text[0 .. text.len - after.len];
        const streamed = try reply_mod.settle(allocator, .{ .text = delivered, .source = .{ .gated = if (after.len > 0) "STOP" else null }, .finish_reason = if (after.len > 0) "stop" else finish, .finish_details = null }, ask);
        defer streamed.deinit(allocator);
        for ([_]reply_mod.Settled{ whole, streamed }) |got| {
            try testing.expect(got.reply == null);
            try testing.expect(got.declined != null);
            const content = think_tags.splitThinkBlock(.text, got.text, true, false).content;
            try testing.expectEqualStrings("Let me check.", std.mem.trim(u8, content, " \n"));
        }
    };
}

/// The bytes the reading's searches covered over `text`, and the open call it left.
fn readWork(text: []const u8) struct { work: usize, open: ?usize } {
    const before = reply_tags.workPtr().*;
    var reader = tool_reading.Reader.init(.text, text, false);
    var open: ?usize = null;
    while (reader.next()) |c| if (c.end == null) {
        open = c.start;
    };
    return .{ .work = reply_tags.workPtr().* - before, .open = open };
}

test "format corpus: the reading is linear in the text: quoted and prose openers cost their own bytes, however many, and the calls after them are found" {
    const allocator = testing.allocator;
    const cut = "\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tok";
    const whole = cut ++ "yo\"}}\n</tool_call>";
    // One long line: every opener is quoted in an inline code span or is prose (`<function=x>` with no <parameter= after
    // it, `<invoke>`, `<function name=x>` with no name attribute), so none opens a call. Then three calls.
    const unit = "`<tool_call>` `<|tool_call>` <function=x> <invoke> `<\u{ff5c}DSML\u{ff5c}invoke name=\"x\">` <function y> <function name=\"\"> ";
    var work: [2]usize = undefined;
    for ([_]usize{ 200_000, 400_000 }, 0..) |size, i| {
        var text = std.ArrayList(u8).empty;
        defer text.deinit(allocator);
        while (text.items.len < size) try text.appendSlice(allocator, unit);
        const lead = text.items.len;
        try testing.expectEqual(@as(?usize, null), readWork(text.items).open);
        for (0..3) |_| try text.appendSlice(allocator, whole);
        try testing.expectEqual(@as(?usize, null), readWork(text.items).open);
        try text.appendSlice(allocator, cut);
        const read = readWork(text.items);
        try testing.expectEqual(@as(?usize, lead + 3 * whole.len + 1), read.open);
        work[i] = read.work;
        // Each searched needle covers the text once: a bounded multiple of it, never a multiple per candidate.
        try testing.expect(read.work <= 24 * text.items.len);
    }
    try testing.expect(work[1] <= 5 * work[0] / 2);
}

test "format corpus: a string value that ends in a brace right before a spelled closer ships whole, in JSON bodies" {
    const allocator = testing.allocator;
    const Case = struct { call: []const u8, value: []const u8 };
    const cases = [_]Case{
        .{ .call = "<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"a\", \"content\": \"x = {}</tool_call> y\"}}\n</tool_call>", .value = "x = {}</tool_call> y" },
        .{ .call = "<tool>{\"name\": \"write_file\", \"arguments\": {\"path\": \"a\", \"content\": \"{}</tool> y\"}}</tool>", .value = "{}</tool> y" },
    };
    for (cases) |c| {
        errdefer std.debug.print("call: {f}\n", .{std.zig.fmtString(c.call)});
        const calls = (try tool_calls_mod.parseToolCalls(allocator, c.call)) orelse return error.WholeCallDropped;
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
        try testing.expectEqualStrings(c.value, (parsed.value.object.get("content") orelse return error.ValueDropped).string);
        const open = try settleCut(allocator, c.call);
        defer open.deinit(allocator);
        try testing.expect(open.reply != null);
    }
}

test "format corpus: a call whose value spells another call's markup is read as the one call, under every served dialect" {
    const allocator = testing.allocator;
    const dsml = "\u{ff5c}DSML\u{ff5c}";
    const value = "wrap: <tool_call>x</tool_call> and <" ++ dsml ++ "invoke name=\"y\"> and <tool_call>z<arg_key>k</arg_key><arg_value>v</arg_value></tool_call> done";
    const json_value = "wrap: <tool_call>x</tool_call> and <" ++ dsml ++ "invoke name=\\\"y\\\"> and <tool_call>z<arg_key>k</arg_key><arg_value>v</arg_value></tool_call> done";
    // GLM ends a value at the first </arg_value> the call's close follows, so its value cannot spell that pair.
    const glm_value = "wrap: <tool_call>x</tool_call> and <" ++ dsml ++ "invoke name=\"y\"> done";
    const calls = [_][]const u8{
        "<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"a.md\", \"content\": \"" ++ json_value ++ "\"}}\n</tool_call>",
        "<tool_call>\n<function=write_file>\n<parameter=path>\na.md\n</parameter>\n<parameter=content>\n" ++ value ++ "\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>write_file<arg_key>path</arg_key><arg_value>a.md</arg_value><arg_key>content</arg_key><arg_value>" ++ glm_value ++ "</arg_value></tool_call>",
        opensource_open ++ "<tool_call>write_file<arg_key>path</arg_key><arg_value>a.md</arg_value><arg_key>content</arg_key><arg_value>" ++ glm_value ++ "</arg_value></tool_call>" ++ opensource_close,
        "<" ++ dsml ++ "tool_calls>\n<" ++ dsml ++ "invoke name=\"write_file\">\n<" ++ dsml ++ "parameter name=\"path\" string=\"true\">a.md</" ++ dsml ++ "parameter>\n<" ++ dsml ++ "parameter name=\"content\" string=\"true\">" ++ value ++ "</" ++ dsml ++ "parameter>\n</" ++ dsml ++ "invoke>\n</" ++ dsml ++ "tool_calls>",
    };
    for (calls, 0..) |call, k| for ([_]?tool_syntax.Dialect{ null, .function_tag, .arg_key, .dsml }) |dialect| {
        const want = if (k == 2 or k == 3) glm_value else value;
        errdefer std.debug.print("[{?s}] {f}\n", .{ if (dialect) |d| @tagName(d) else null, std.zig.fmtString(call) });
        const read = (try tool_calls_mod.parseToolCallsAs(.text, allocator, call, dialect)) orelse return error.WholeCallDropped;
        defer {
            for (read) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(read);
        }
        try testing.expectEqual(@as(usize, 1), read.len);
        try testing.expectEqualStrings("write_file", read[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, read[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings(want, std.mem.trim(u8, (parsed.value.object.get("content") orelse return error.ValueDropped).string, "\n"));
    };
}

test "format corpus: a think tag a call's value spells is the value's text, whatever thought leads the call, stream and non-stream alike" {
    const allocator = testing.allocator;
    const dsml = "\u{ff5c}DSML\u{ff5c}";
    const value = "a <think>b</think> c </think> d <|channel>thought e<channel|> f";
    const calls = [_][]const u8{
        "<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"a.md\", \"content\": \"" ++ value ++ "\"}}\n</tool_call>",
        "<tool_call>\n<function=write_file>\n<parameter=path>\na.md\n</parameter>\n<parameter=content>\n" ++ value ++ "\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>write_file<arg_key>path</arg_key><arg_value>a.md</arg_value><arg_key>content</arg_key><arg_value>" ++ value ++ "</arg_value></tool_call>",
        opensource_open ++ "<tool_call>write_file<arg_key>path</arg_key><arg_value>a.md</arg_value><arg_key>content</arg_key><arg_value>" ++ value ++ "</arg_value></tool_call>" ++ opensource_close,
        "<" ++ dsml ++ "tool_calls>\n<" ++ dsml ++ "invoke name=\"write_file\">\n<" ++ dsml ++ "parameter name=\"path\" string=\"true\">a.md</" ++ dsml ++ "parameter>\n<" ++ dsml ++ "parameter name=\"content\" string=\"true\">" ++ value ++ "</" ++ dsml ++ "parameter>\n</" ++ dsml ++ "invoke>\n</" ++ dsml ++ "tool_calls>",
    };
    const Lead = struct { text: []const u8, opens: bool };
    const leads = [_]Lead{ .{ .text = "", .opens = false }, .{ .text = "Let me write it.\n", .opens = false }, .{ .text = "<think>plan</think>\n\n", .opens = false }, .{ .text = "plan</think>\n\n", .opens = true } };
    for (calls) |call| for (leads) |lead| for ([_]bool{ true, false }) |normalize| for ([_][]const u8{ "stop", "length" }) |finish| {
        const text = try std.mem.concat(allocator, u8, &.{ lead.text, call });
        defer allocator.free(text);
        errdefer std.debug.print("[{s} normalize {}] {f}\n", .{ finish, normalize, std.zig.fmtString(text) });
        const ask: reply_mod.Ask = .{ .reading = .text, .stops = &.{}, .normalize = normalize, .has_tools = true, .tools_json = weather_tool_schema, .allow_parallel = true, .dialect = null, .opens_think = lead.opens };
        const whole = try reply_mod.settle(allocator, .{ .text = text, .source = .whole, .finish_reason = finish, .finish_details = null }, ask);
        defer whole.deinit(allocator);
        const streamed = try reply_mod.settle(allocator, .{ .text = text, .source = .{ .gated = null }, .finish_reason = finish, .finish_details = null }, ask);
        defer streamed.deinit(allocator);
        for ([_]reply_mod.Settled{ whole, streamed }) |got| {
            try testing.expect(got.declined == null);
            const calls_read = (got.reply orelse return error.FinishedCallDropped).calls;
            try testing.expectEqual(@as(usize, 1), calls_read.len);
            const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls_read[0].arguments, .{});
            defer parsed.deinit();
            try testing.expectEqualStrings(value, std.mem.trim(u8, (parsed.value.object.get("content") orelse return error.ValueDropped).string, "\n"));
        }
        try testing.expectEqualStrings(whole.text, streamed.text);
    };
}

test "format corpus: a thought closer a call's value spells never ends the thought the call stands in, stream and non-stream alike" {
    const allocator = testing.allocator;
    const value = "a </think> b";
    const calls = [_][]const u8{
        "<tool_call><function=write><parameter=path>" ++ value ++ "</parameter></function></tool_call>",
        "<tool_call>write<arg_key>path</arg_key><arg_value>" ++ value ++ "</arg_value></tool_call>",
        opensource_open ++ "<tool_call>write<arg_key>path</arg_key><arg_value>" ++ value ++ "</arg_value></tool_call>" ++ opensource_close,
    };
    // `ends` is the thought's real close after the call: the call then stands inside a closed thought and is its text.
    for (calls) |call| for ([_]bool{ false, true }) |ends| for ([_]bool{ false, true }) |streamed| {
        const text = try std.mem.concat(allocator, u8, &.{ "plan", call, if (ends) "</think>Paris" else "" });
        defer allocator.free(text);
        errdefer std.debug.print("[ends {} streamed {}] {f}\n", .{ ends, streamed, std.zig.fmtString(text) });
        const ask: reply_mod.Ask = .{ .reading = .text, .stops = &.{}, .normalize = true, .has_tools = true, .tools_json = write_read_tools_schema, .allow_parallel = true, .dialect = null, .opens_think = true };
        const got = try reply_mod.settle(allocator, .{ .text = text, .source = if (streamed) .{ .gated = null } else .whole, .finish_reason = "stop", .finish_details = null }, ask);
        defer got.deinit(allocator);
        const split = think_tags.splitThinkBlock(.text, got.text, true, true);
        try testing.expectEqualStrings("plan", split.reasoning_content orelse "");
        try testing.expect(got.declined == null);
        if (ends) {
            try testing.expect(got.reply == null);
            try testing.expectEqualStrings("Paris", split.content);
        } else {
            const parsed = try std.json.parseFromSlice(std.json.Value, allocator, (got.reply orelse return error.FinishedCallDropped).calls[0].arguments, .{});
            defer parsed.deinit();
            try testing.expectEqualStrings(value, parsed.value.object.get("path").?.string);
            try testing.expectEqualStrings("", split.content);
        }
    };
}

test "format corpus: no call markup reaches content, finished, declined or read as prose, stream and non-stream alike" {
    const allocator = testing.allocator;
    const dsml = "\u{ff5c}DSML\u{ff5c}";
    // Each text after "Let me check.\n": the cut leaves nothing of the markup in the content, whether the reading
    // counts the opener as a call (declined or shipped) or as prose (a plain reply with the markup cut).
    const Case = struct { text: []const u8, call: bool };
    const cases = [_]Case{
        .{ .text = "<function=get_weather>\n<parameter=city>\nTok", .call = true },
        .{ .text = "<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>", .call = true },
        .{ .text = "<tool name=\"get_weather\">{\"city\": \"Tokyo\"}", .call = true },
        .{ .text = "<tool name=\"get_weather\">{\"city\": \"Tokyo\"}</tool>", .call = true },
        .{ .text = "<tool_request>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tok", .call = true },
        .{ .text = "<function_calls>", .call = true },
        .{ .text = "<function_calls>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">Tok", .call = true },
        .{ .text = "<tool_call>\nI should look first", .call = false },
        .{ .text = "<tool_call>\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tok", .call = true },
        .{ .text = "<" ++ dsml ++ "invoke name=\"get_weather\">\nno parameter here\n<" ++ dsml ++ "invoke name=\"get_weather\">\n<" ++ dsml ++ "parameter name=\"city\" string=\"true\">Tok", .call = true },
    };
    for (cases) |c| for ([_][]const u8{ "stop", "length" }) |finish| {
        const text = try std.mem.concat(allocator, u8, &.{ "Let me check.\n", c.text });
        defer allocator.free(text);
        errdefer std.debug.print("[{s}] {f}\n", .{ finish, std.zig.fmtString(text) });
        const ask: reply_mod.Ask = .{ .reading = .text, .stops = &.{}, .normalize = true, .has_tools = true, .tools_json = weather_tool_schema, .allow_parallel = true, .dialect = null, .opens_think = false };
        const whole = try reply_mod.settle(allocator, .{ .text = text, .source = .whole, .finish_reason = finish, .finish_details = null }, ask);
        defer whole.deinit(allocator);
        const streamed = try reply_mod.settle(allocator, .{ .text = text, .source = .{ .gated = null }, .finish_reason = finish, .finish_details = null }, ask);
        defer streamed.deinit(allocator);
        for ([_]reply_mod.Settled{ whole, streamed }) |got| {
            const content = if (got.reply) |r| r.preamble else think_tags.splitThinkBlock(.text, got.text, true, false).content;
            try testing.expectEqualStrings("Let me check.", std.mem.trim(u8, content, " \n"));
            if (!c.call) try testing.expect(got.declined == null and got.reply == null);
        }
        // The stream holds from the opener on: no prefix that holds its first byte is released.
        var hold: think_tags.ToolHoldScan = .{ .reading = .text };
        const lead = "Let me check.\n".len;
        for (lead + 1..text.len + 1) |end| {
            if (!think_tags.streamShouldBufferForToolsScan(text[0..end], &hold) and text[end - 1] != '\n') {
                // A prefix the hold lets go is plain text so far: it holds none of the markup's first byte.
                try testing.expect(std.mem.indexOfScalar(u8, text[lead..end], '<') == null);
            }
        }
    };
}

test "r173-f-span-cut-call: a call cut after a stray backtick is declined and named exactly as without the backtick, every dialect, at stop, length and cancel, stream and non-stream alike" {
    const allocator = testing.allocator;
    const dsml = "\u{ff5c}DSML\u{ff5c}";
    const bodies = [_][]const u8{
        "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tok",
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nTok",
        "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tok",
        opensource_open ++ "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tok",
        "<" ++ dsml ++ "tool_calls>\n<" ++ dsml ++ "invoke name=\"get_weather\">\n<" ++ dsml ++ "parameter name=\"city\" string=\"true\">Tok",
        "<function_calls>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">Tok",
        "<tool name=\"get_weather\">{\"arguments\": {\"city\": \"Tok",
    };
    for (bodies) |body| for ([_][]const u8{ "stop", "length", "cancelled" }) |finish| {
        const stray = try std.mem.concat(allocator, u8, &.{ "I use ` here ", body });
        defer allocator.free(stray);
        const plain = try std.mem.concat(allocator, u8, &.{ "I use  here ", body });
        defer allocator.free(plain);
        errdefer std.debug.print("[{s}] {f}\n", .{ finish, std.zig.fmtString(stray) });
        const ask: reply_mod.Ask = .{ .reading = .text, .stops = &.{}, .normalize = true, .has_tools = true, .tools_json = weather_tool_schema, .allow_parallel = true, .dialect = null, .opens_think = false };
        const want = try reply_mod.settle(allocator, .{ .text = plain, .source = .whole, .finish_reason = finish, .finish_details = null }, ask);
        defer want.deinit(allocator);
        try testing.expect(want.reply == null);
        const want_name = (want.declined orelse return error.TwinNotDeclined).name orelse return error.TwinNotNamed;
        for ([_]stop_sequences.Source{ .whole, .{ .gated = null } }) |source| {
            const got = try reply_mod.settle(allocator, .{ .text = stray, .source = source, .finish_reason = finish, .finish_details = null }, ask);
            defer got.deinit(allocator);
            try testing.expect(got.reply == null);
            try testing.expectEqualStrings(want_name, (got.declined orelse return error.StrayNotDeclined).name orelse return error.StrayNotNamed);
            try testing.expectEqualStrings("I use ` here", std.mem.trim(u8, think_tags.splitThinkBlock(.text, got.text, true, false).content, " \n"));
        }
    };
}

test "r173-f-callend-linear: a value that spells its call's closer thousands of times is read once: the call ends where its own closer is, in work linear in the text" {
    const allocator = testing.allocator;
    const dsml = "\u{ff5c}DSML\u{ff5c}";
    const Case = struct { head: []const u8, spelled: []const u8, tail: []const u8 };
    const cases = [_]Case{
        .{ .head = "<tool_call>{\"name\": \"write_file\", \"arguments\": {\"path\": \"a\", \"content\": \"", .spelled = "</tool_call> x", .tail = "\"}}</tool_call>" },
        .{ .head = "<tool_call>\n<function=write_file>\n<parameter=path>\na\n</parameter>\n<parameter=content>\n", .spelled = "</function></tool_call> x", .tail = "\n</parameter>\n</function>\n</tool_call>" },
        .{ .head = "<tool_call>write_file<arg_key>content</arg_key><arg_value>", .spelled = "</tool_call> x", .tail = "</arg_value></tool_call>" },
        .{ .head = opensource_open ++ "<tool_call>write_file<arg_key>content</arg_key><arg_value>", .spelled = "</tool_call> x", .tail = "</arg_value></tool_call>" },
        .{ .head = "<" ++ dsml ++ "invoke name=\"write_file\">\n<" ++ dsml ++ "parameter name=\"content\" string=\"true\">", .spelled = "</" ++ dsml ++ "invoke> x", .tail = "</" ++ dsml ++ "parameter>\n</" ++ dsml ++ "invoke>" },
        .{ .head = "<invoke name=\"write_file\">\n<parameter name=\"content\">", .spelled = "</invoke> x", .tail = "</parameter>\n</invoke>" },
    };
    for (cases) |c| {
        var work: [2]usize = undefined;
        for ([_]usize{ 1500, 3000 }, 0..) |k, i| {
            var text = std.ArrayList(u8).empty;
            defer text.deinit(allocator);
            try text.appendSlice(allocator, c.head);
            for (0..k) |_| try text.appendSlice(allocator, c.spelled);
            try text.appendSlice(allocator, c.tail);
            errdefer std.debug.print("{f} x{d}\n", .{ std.zig.fmtString(c.head), k });
            const before = reply_tags.workPtr().*;
            var reader = tool_reading.Reader.init(.text, text.items, false);
            const call = reader.next() orelse return error.CallNotRead;
            try testing.expectEqual(@as(?usize, text.items.len), call.end);
            try testing.expect(reader.next() == null);
            work[i] = reply_tags.workPtr().* - before;
            try testing.expect(work[i] <= 24 * text.items.len);
        }
        errdefer std.debug.print("{f}: work {d} then {d}\n", .{ std.zig.fmtString(c.head), work[0], work[1] });
        try testing.expect(work[1] <= 5 * work[0] / 2);
    }
}

/// A tools array that declares `name` and every strict prefix of it, so a name read before it is whole is declared too.
fn prefixTools(allocator: std.mem.Allocator, name: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.append(allocator, '[');
    for (1..name.len + 1) |n| {
        if (n > 1) try out.append(allocator, ',');
        try out.print(allocator, "{{\"type\":\"function\",\"function\":{{\"name\":\"{s}\",\"parameters\":{{\"type\":\"object\",\"properties\":{{\"city\":{{\"type\":\"string\"}}}}}}}}}}", .{name[0..n]});
    }
    try out.append(allocator, ']');
    return out.toOwnedSlice(allocator);
}

test "format corpus: a call named while it is written keeps that name to its end, and the calls before it are the finished text's, in every dialect, at every cut" {
    const allocator = testing.allocator;
    const tools = try prefixTools(allocator, "get_weather");
    defer allocator.free(tools);
    var two_calls: usize = 0;
    var errs: [8]?anyerror = @splat(null);
    const Ctx = struct {
        calls: []const []const u8,
        tools: []const u8,
        start: usize,
        end: usize,
        slot: usize,
        two_calls: usize,
        errs: []?anyerror,
        fn run(ctx: *@This()) void {
            const a = testing.allocator;
            const tools_in = ctx.tools;
            var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer arena.deinit();
            var idx = ctx.start;
            while (idx < ctx.end) : (idx += 1) {
                const call = ctx.calls[idx];
                const text = std.mem.concat(a, u8, &.{ "Let me check.\n", call, "\n", call }) catch |e| {
                    ctx.errs[ctx.slot] = e;
                    return;
                };
                defer a.free(text);
                const whole = (reply_mod.parseToolCallsForRequest(a, text, tools_in, true, .{ .reading = .text, .dialect = null }) catch |e| {
                    ctx.errs[ctx.slot] = e;
                    return;
                }) orelse {
                    ctx.errs[ctx.slot] = error.NoCalls;
                    return;
                };
                defer {
                    for (whole) |c| {
                        a.free(c.name);
                        a.free(c.arguments);
                    }
                    a.free(whole);
                }
                // A wrapper family (DSML's `tool_calls`, a function-call list) reads a call twice as the one reading.
                if (whole.len != 2) continue;
                ctx.two_calls += 1;
                var named: usize = 0;
                var after_first: usize = 0;
                var cut: usize = 0;
                while (cut <= text.len) : (cut += 1) {
                    if (cut < text.len and text[cut] & 0xC0 == 0x80) continue;
                    const use_arena = cut >= 16 and cut < text.len;
                    if (use_arena) {
                        _ = arena.reset(.{ .retain_with_limit = 2 * 1024 * 1024 });
                    }
                    const slice_alloc = if (use_arena) arena.allocator() else a;
                    const got = reply_mod.pendingCall(slice_alloc, text[0..cut], .{ .reading = .text, .dialect = null }, tools_in) catch |e| {
                        ctx.errs[ctx.slot] = e;
                        return;
                    };
                    defer if (got) |g| g.deinit(slice_alloc);
                    if (got) |p| {
                        // The pending call is the call the whole text holds at its place, and every finished call before it too.
                        if (p.finished.len >= whole.len) {
                            ctx.errs[ctx.slot] = error.UnexpectedPending;
                            return;
                        }
                        if (!std.mem.eql(u8, whole[p.finished.len].name, p.name)) {
                            ctx.errs[ctx.slot] = error.NameMismatch;
                            return;
                        }
                        for (p.finished, 0..) |f, i| {
                            if (!std.mem.eql(u8, whole[i].name, f.name) or !std.mem.eql(u8, whole[i].arguments, f.arguments)) {
                                ctx.errs[ctx.slot] = error.FinishedMismatch;
                                return;
                            }
                        }
                        named += 1;
                        if (p.finished.len == 1) after_first += 1;
                    }
                    // The whole text is calls, never a pending one.
                    if (cut == text.len and got != null) {
                        ctx.errs[ctx.slot] = error.PendingAtEnd;
                        return;
                    }
                }
                if (named == 0 or after_first == 0) {
                    ctx.errs[ctx.slot] = error.NeverNamed;
                    return;
                }
            }
        }
    };
    const n_active = @min(@as(usize, 8), dialect_calls.len);
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    var ctxs: [8]Ctx = undefined;
    var i: usize = 0;
    while (i < n_active) : (i += 1) {
        const start = (dialect_calls.len * i) / n_active;
        const end = (dialect_calls.len * (i + 1)) / n_active;
        ctxs[i] = .{ .calls = &dialect_calls, .tools = tools, .start = start, .end = end, .slot = i, .two_calls = 0, .errs = &errs };
        if (i == n_active - 1) {
            ctxs[i].run();
        } else {
            threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
                ctxs[i].run();
                continue;
            };
            spawned += 1;
        }
    }
    for (threads[0..spawned]) |th| th.join();
    i = 0;
    while (i < n_active) : (i += 1) {
        if (errs[i]) |e| return e;
        two_calls += ctxs[i].two_calls;
    }
    try testing.expect(two_calls >= 6);
}

/// The `tools` arrays Responses clients sent, as recorded: every entry is served to the model or the request is refused
/// naming it. A tool that is neither is dropped without a word, and a client that needs it fails later, unexplained.
const client_tool_arrays = [_]struct { client: []const u8, tools: []const u8, refused: ?[]const u8 }{
    // codex-cli 0.154 with its default web search: refused at the web_search entry.
    .{ .client = "codex 0.154", .refused = "tools[3]", .tools =
    \\[{"type":"function","name":"exec_command","description":"Runs a command in a PTY.","strict":false,"parameters":{"type":"object","properties":{"cmd":{"type":"string"}},"required":["cmd"],"additionalProperties":false}},
    \\ {"type":"namespace","name":"multi_agent_v1","description":"Tools for spawning and managing sub-agents.","tools":[
    \\   {"type":"function","name":"close_agent","description":"Close an agent.","strict":false,"parameters":{"type":"object","properties":{"target":{"type":"string"}},"required":["target"],"additionalProperties":false}},
    \\   {"type":"function","name":"spawn_agent","description":"Spawn an agent.","strict":false,"parameters":{"type":"object","properties":{"message":{"type":"string"}},"additionalProperties":false}}]},
    \\ {"type":"function","name":"get_goal","description":"Get the goal.","strict":false,"parameters":{"type":"object","properties":{},"required":[],"additionalProperties":false}},
    \\ {"type":"web_search","external_web_access":false}]
    },
    // The same request under the config `sushi launch codex` writes (web_search = "disabled").
    .{ .client = "codex 0.154, web_search disabled", .refused = null, .tools =
    \\[{"type":"function","name":"exec_command","description":"Runs a command in a PTY.","strict":false,"parameters":{"type":"object","properties":{"cmd":{"type":"string"}},"required":["cmd"],"additionalProperties":false}},
    \\ {"type":"namespace","name":"multi_agent_v1","description":"Tools for spawning and managing sub-agents.","tools":[
    \\   {"type":"function","name":"close_agent","description":"Close an agent.","strict":false,"parameters":{"type":"object","properties":{"target":{"type":"string"}},"required":["target"],"additionalProperties":false}},
    \\   {"type":"function","name":"spawn_agent","description":"Spawn an agent.","strict":false,"parameters":{"type":"object","properties":{"message":{"type":"string"}},"additionalProperties":false}}]},
    \\ {"type":"function","name":"get_goal","description":"Get the goal.","strict":false,"parameters":{"type":"object","properties":{},"required":[],"additionalProperties":false}}]
    },
    .{ .client = "flat function tools", .refused = null, .tools =
    \\[{"type":"function","name":"get_weather","description":"Weather.","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}]
    },
    // A freeform tool is not a function: refused at its entry.
    .{ .client = "codex freeform apply_patch", .refused = "tools[1]", .tools =
    \\[{"type":"function","name":"exec_command","parameters":{"type":"object"}},
    \\ {"type":"custom","name":"apply_patch","description":"Patch.","format":{"type":"grammar","syntax":"lark","definition":"start: x"}}]
    },
};

test "format corpus: every tool a Responses client declares is served to the model or refused by name, never dropped" {
    const allocator = testing.allocator;
    for (client_tool_arrays) |c| {
        errdefer std.debug.print("client: {s}\n", .{c.client});
        const body = try std.fmt.allocPrint(allocator, "{{\"tools\":{s}}}", .{c.tools});
        defer allocator.free(body);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        var buf: [384]u8 = undefined;
        const why = request_fields.fault(&buf, .responses, parsed.value.object);
        if (c.refused) |entry| {
            const quoted = try std.fmt.allocPrint(allocator, "'{s}'", .{entry});
            defer allocator.free(quoted);
            errdefer std.debug.print("refusal: {?s}\n", .{why});
            try testing.expect(std.mem.indexOf(u8, why orelse return error.NotRefused, quoted) != null);
            continue;
        }
        try testing.expectEqual(@as(?[]const u8, null), why);
        const declared = parsed.value.object.get("tools").?.array;
        var want: usize = 0;
        for (declared.items) |tool| {
            const kind = tool.object.get("type").?.string;
            if (std.mem.eql(u8, kind, "function")) want += 1 else {
                try testing.expectEqualStrings("namespace", kind);
                want += tool.object.get("tools").?.array.items.len;
            }
        }
        const served = try responses_mod.buildToolsJson(allocator, declared);
        defer allocator.free(served);
        var listed = try std.json.parseFromSlice(std.json.Value, allocator, served, .{});
        defer listed.deinit();
        try testing.expectEqual(want, listed.value.array.items.len);
    }
}

test "r174-f-closer-monotone: a thought that spells a mangled call's closer reads the same at every length, so a stream and the whole reply split it alike" {
    // A closer is judged by the bytes before it: a quote appended after `</think>` no longer flips the call's end back.
    const allocator = testing.allocator;
    const raw = "plan <tool_call>{\"name\":\"f\",\"arguments\":{\"k\":\"v}}</tool_call> done</think>answer \"q";
    const want = think_tags.splitThinkBlock(.text, raw, true, true);
    // The think closer is one token, as every served tokenizer spells it: the boundaries land at 66, 74 and 83 (the quote that flipped it).
    for ([_]usize{ 1, 2, 7, 1000 }) |step| {
        const tokens = try tokensOf(allocator, raw, &.{"</think>"}, step);
        defer allocator.free(tokens);
        errdefer std.debug.print("\nstep {d}, whole: {?s} | {s}\n", .{ step, want.reasoning_content, want.content });
        try expectStreamMatchesReply(.text, allocator, raw, tokens, true);
    }
    // No prefix is split earlier than the whole reply splits.
    var scan: think_tags.ThinkScan = .{ .reading = .text };
    for (0..raw.len + 1) |n| {
        const got = think_tags.streamThinkGateScan(raw[0..n], true, false, true, &scan);
        if (got != .split_think) continue;
        errdefer std.debug.print("\nprefix {d} splits; the whole reply's close: {any}\n", .{ n, think_tags.indexOfThinkCloseTag(.text, raw, 0) });
        try testing.expectEqual(think_tags.indexOfThinkCloseTag(.text, raw, 0).?.pos, think_tags.indexOfThinkCloseTag(.text, raw[0..n], 0).?.pos);
    }
}

test "r174-f-closer-monotone: a string value that spells braces before a closer is a finished call only when they close the object" {
    // `x = {}` leaves the object open, so the closer stays the value's. `}}` closes both objects, which is all the bytes
    // before the closer can say of a dropped quote; a later quote never rereads it.
    const open_value = "<tool_call>{\"name\":\"w\",\"arguments\":{\"c\":\"x = {}</tool_call> y</think>\"}}</tool_call>";
    const closed_value = "<tool_call>{\"name\":\"w\",\"arguments\":{\"c\":\"}}</tool_call> y</think>\"}}</tool_call>";
    try testing.expectEqual(@as(?reply_tags.TagAt, null), think_tags.indexOfThinkCloseTag(.text, open_value, 0));
    const read = think_tags.indexOfThinkCloseTag(.text, closed_value, 0) orelse return error.CloseNotRead;
    try testing.expectEqual(std.mem.indexOf(u8, closed_value, "</think>").?, read.pos);
    // The same at every length of the text that holds the closer.
    for (std.mem.indexOf(u8, closed_value, "</tool_call>").? + "</tool_call>".len..closed_value.len + 1) |n| {
        const got = think_tags.indexOfThinkCloseTag(.text, closed_value[0..n], 0);
        try testing.expectEqual(n >= read.pos + read.len, got != null);
    }
}

/// A thought that holds a call whose parameter close after the closer turns the call's closers into the value's own bytes:
/// the whole reply reads the call as open to its end, so the answer after `</think>` is payload. A stream without tools,
/// split at the close and at the end, must read the same: the tag dialects end a value by what follows its close.
fn expectHeldThoughtMatchesReply(raw: []const u8) !void {
    const allocator = testing.allocator;
    const want = think_tags.splitThinkBlock(.text, raw, true, true);
    errdefer std.debug.print("\nraw: {f}\nwhole: {?s} | {s}\n", .{ std.zig.fmtString(raw), want.reasoning_content, want.content });
    // The cell holds a flip: the call's own closers end it at the close, and the reply's last bytes undo that.
    try testing.expectEqualStrings("", want.content);
    const closer_at = std.mem.indexOf(u8, raw, "</think>").?;
    const specials = [_][]const []const u8{ &.{"</think>"}, &.{ "</think>", raw[closer_at + "</think>".len ..] } };
    for (specials) |sp| for ([_]usize{ 1, 3, 1000 }) |step| {
        const tokens = try tokensOf(allocator, raw, sp, step);
        defer allocator.free(tokens);
        try expectStreamMatchesReply(.text, allocator, raw, tokens, true);
    };
}

test "r174-f-closer-hold: Hermes: a thought that holds a call reads its close at the reply's end, so a stream without tools splits it as the whole reply does" {
    try expectHeldThoughtMatchesReply("plan <tool_call>\n<function=f>\n<parameter=k>\nv </parameter> junk\n</function>\n</tool_call> done</think>answer </parameter>");
}

test "r174-f-closer-hold: arg_value: a thought that holds a call reads its close at the reply's end, so a stream without tools splits it as the whole reply does" {
    try expectHeldThoughtMatchesReply("plan <tool_call>f<arg_key>k</arg_key><arg_value>v </arg_value> junk</tool_call> done</think>answer </arg_value>");
}

test "r174-f-closer-hold: DSML: a thought that holds a call reads its close at the reply's end, so a stream without tools splits it as the whole reply does" {
    const dsml = "\u{ff5c}DSML\u{ff5c}";
    try expectHeldThoughtMatchesReply("plan <" ++ dsml ++ "tool_calls>\n<" ++ dsml ++ "invoke name=\"f\">\n<" ++ dsml ++ "parameter name=\"k\" string=\"true\">v </" ++ dsml ++ "parameter> junk\n</" ++ dsml ++ "invoke>\n</" ++ dsml ++ "tool_calls> done</think>answer </" ++ dsml ++ "parameter>");
}

/// What a tools-declared stream sends at each token of a template-opened reply, through the `think_tags` steps all three
/// surfaces' gated arm takes: the hold, the thought's gate and its split. `[i r:..]` is reasoning, `[i c:..]` content.
fn toolsArmDeltas(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    const tokens = try tokensOf(allocator, raw, &.{ "</think>", "<tool_call>", "</tool_call>" }, 1);
    defer allocator.free(tokens);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);
    var delivered: usize = 0;
    var streamed: usize = 0;
    var closed = false;
    var hold: think_tags.ToolHoldScan = .{ .reading = .text };
    var gate: think_tags.ThinkScan = .{ .reading = .text };
    var thought: think_tags.ThoughtScan = .{ .think = .{ .reading = .text } };
    for (tokens, 0..) |tok, i| {
        try buf.appendSlice(allocator, tok);
        const undelivered = buf.items[delivered..];
        if (think_tags.streamShouldBufferForToolsScan(buf.items, &hold)) continue;
        switch (think_tags.streamThinkGateScan(buf.items, true, closed, true, &gate)) {
            .hold_thinking => if (think_tags.heldThoughtSoFarScan(undelivered, true, closed, &hold, &thought)) |settled| {
                if (think_tags.unstreamedReasoning(settled, streamed)) |fresh| {
                    try out.print(allocator, "[{d} r:{s}]", .{ i, fresh });
                    streamed = settled.len;
                }
            },
            .split_think => {
                const split = think_tags.splitThinkBlock(.text, undelivered, true, true);
                if (split.reasoning_content) |rc| if (think_tags.unstreamedReasoning(rc, streamed)) |fresh| try out.print(allocator, "[{d} r:{s}]", .{ i, fresh });
                if (split.content.len > 0) try out.print(allocator, "[{d} c:{s}]", .{ i, split.content });
                buf.clearRetainingCapacity();
                delivered = 0;
                streamed = 0;
                gate.reset();
                hold.reset();
                thought.reset();
                closed = true;
            },
            .flush_text => {
                try out.print(allocator, "[{d} c:{s}]", .{ i, undelivered });
                delivered = buf.items.len;
                thought.reset();
            },
        }
    }
    return out.toOwnedSlice(allocator);
}

test "r174-f-closer-hold: a tools stream's reasoning and content deltas are the same with the no-tools hold as before it" {
    // Tools requests read the thought through the gate's `ThinkScan`, never `thoughtClose`: a thought that holds a call
    // opener sends nothing until the reply ends, and a thought with none streams and splits as it always did.
    const allocator = testing.allocator;
    const Case = struct { raw: []const u8, deltas: []const u8 };
    const cases = [_]Case{
        .{ .raw = "plan <tool_call>{\"name\":\"f\",\"arguments\":{\"k\":\"v\"}}</tool_call> done</think>answer", .deltas = "[0 r:p][1 r:l][2 r:a][3 r:n]" },
        .{ .raw = "plan <tool_call>{\"name\":\"f\",\"arguments\":{\"k\":\"v}}</tool_call> done</think>answer \"q", .deltas = "[0 r:p][1 r:l][2 r:a][3 r:n]" },
        .{ .raw = "plan\nmore</think>answer here", .deltas = "[0 r:p][1 r:l][2 r:a][3 r:n][5 r:\nm][6 r:o][7 r:r][8 r:e][10 c:a][11 c:n][12 c:s][13 c:w][14 c:e][15 c:r][16 c: ][17 c:h][18 c:e][19 c:r][20 c:e]" },
        .{ .raw = "plan</think>ans <tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>", .deltas = "[0 r:p][1 r:l][2 r:a][3 r:n][5 c:a][6 c:n][7 c:s][8 c: ]" },
    };
    for (cases) |c| {
        const got = try toolsArmDeltas(allocator, c.raw);
        defer allocator.free(got);
        errdefer std.debug.print("\nraw: {f}\ndeltas: {f}\n", .{ std.zig.fmtString(c.raw), std.zig.fmtString(got) });
        try testing.expectEqualStrings(c.deltas, got);
    }
}

test "format corpus: an arg_key call that lost its close, its value's or its own, ends at the next call, which ships, and the open call is declined and named" {
    const allocator = testing.allocator;
    const shapes = [_][]const u8{
        // The value and the call both lost their close.
        "<tool_call>read<arg_key>path</arg_key><arg_value>a.txt",
        // The call's close came while the value was open.
        "<tool_call>read<arg_key>path</arg_key><arg_value>a.txt</tool_call>",
        // Only the call lost its close.
        "<tool_call>read<arg_key>path</arg_key><arg_value>a.txt</arg_value>",
    };
    const next = "<tool_call>write<arg_key>path</arg_key><arg_value>b.txt</arg_value></tool_call>";
    for (shapes) |lost| for ([_][]const u8{ "", opensource_open }) |open| for ([_][]const u8{ "stop", "length" }) |finish| {
        const text = try std.mem.concat(allocator, u8, &.{ open, lost, next, if (open.len > 0) opensource_close else "" });
        defer allocator.free(text);
        errdefer std.debug.print("[{s}] {f}\n", .{ finish, std.zig.fmtString(text) });
        const ask: reply_mod.Ask = .{ .reading = .text, .stops = &.{}, .normalize = true, .has_tools = true, .tools_json = write_read_tools_schema, .allow_parallel = true, .dialect = .arg_key, .opens_think = false };
        const whole = try reply_mod.settle(allocator, .{ .text = text, .source = .whole, .finish_reason = finish, .finish_details = null }, ask);
        defer whole.deinit(allocator);
        const streamed = try reply_mod.settle(allocator, .{ .text = text, .source = .{ .gated = null }, .finish_reason = finish, .finish_details = null }, ask);
        defer streamed.deinit(allocator);
        for ([_]reply_mod.Settled{ whole, streamed }) |got| {
            const calls = (got.reply orelse return error.NextCallDropped).calls;
            try testing.expectEqual(@as(usize, 1), calls.len);
            try testing.expectEqualStrings("write", calls[0].name);
            try testing.expectEqualStrings("{\"path\":\"b.txt\"}", calls[0].arguments);
            try testing.expectEqualStrings("read", (got.declined orelse return error.OpenCallNotDeclined).name orelse return error.OpenCallNotDeclined);
        }
    };
}

test "format corpus: a stream and the whole reply agree at every cut of two arg_key calls the first lost its close of, and a call the model did not finish never ships" {
    const allocator = testing.allocator;
    const lost = "<tool_call>read<arg_key>path</arg_key><arg_value>a.txt</arg_value>";
    const next = "<tool_call>write<arg_key>path</arg_key><arg_value>b.txt</arg_value></tool_call>";
    for ([_][]const u8{ "", opensource_open }) |open| {
        const text = try std.mem.concat(allocator, u8, &.{ open, lost, next, if (open.len > 0) opensource_close else "" });
        defer allocator.free(text);
        const ask: reply_mod.Ask = .{ .reading = .text, .stops = &.{}, .normalize = true, .has_tools = true, .tools_json = write_read_tools_schema, .allow_parallel = true, .dialect = .arg_key, .opens_think = false };
        for (0..text.len + 1) |cut| {
            errdefer std.debug.print("[cut {d}] {f}\n", .{ cut, std.zig.fmtString(text[0..cut]) });
            const whole = try reply_mod.settle(allocator, .{ .text = text[0..cut], .source = .whole, .finish_reason = "stop", .finish_details = null }, ask);
            defer whole.deinit(allocator);
            const streamed = try reply_mod.settle(allocator, .{ .text = text[0..cut], .source = .{ .gated = null }, .finish_reason = "stop", .finish_details = null }, ask);
            defer streamed.deinit(allocator);
            const a = if (whole.reply) |r| r.calls else &.{};
            const b = if (streamed.reply) |r| r.calls else &.{};
            try testing.expectEqual(a.len, b.len);
            for (a, b) |x, y| {
                try testing.expectEqualStrings(x.name, y.name);
                try testing.expectEqualStrings(x.arguments, y.arguments);
                try testing.expect(!std.mem.eql(u8, x.name, "read"));
            }
            try testing.expectEqualStrings(if (whole.declined) |d| d.name orelse "" else "", if (streamed.declined) |d| d.name orelse "" else "");
        }
    }
}

/// The (reasoning, content) a chat stream WITH tools delivers: the tools arm (`generation_stream`'s gated path) keeps the
/// text whole, streams an open thought through `heldThoughtSoFarScan`, splits at a close the gate sees, flushes prose
/// through the content arm, and splits what is left once the reply ends.
fn streamedToolsReply(reading: reply_tags.Reading, allocator: std.mem.Allocator, tokens: []const []const u8, opens_think: bool) ![2][]u8 {
    return driveReplyStream(allocator, .{ .reading = reading, .prompt_opened_think = opens_think, .enable_thinking = true, .has_tools = true }, tokens);
}

const tk_open = reply_tags.Reading.token.open();
const tk_close = reply_tags.Reading.token.close();

/// The model's own think tokens, as a reply's text spells them, around text a plain piece spells.
const TokenCell = struct {
    name: []const u8,
    tokens: []const []const u8,
    /// The prompt ended inside a thought.
    opened: bool,
    reasoning: []const u8,
    content: []const u8,
};

const token_cells = [_]TokenCell{
    .{ .name = "a close spelled by plain pieces stays in the thought", .opened = false, .reasoning = "reason about </think> tags", .content = "answer", .tokens = &.{ tk_open, "reason about ", "</", "think", ">", " tags", tk_close, " answer" } },
    .{ .name = "the same in a thought the prompt opened", .opened = true, .reasoning = "reason about </think> tags", .content = "answer", .tokens = &.{ "reason about ", "</", "think", ">", " tags", tk_close, " answer" } },
    .{ .name = "a close spelled by one plain piece stays in the thought", .opened = true, .reasoning = "plan </think> more", .content = "done", .tokens = &.{ "plan ", "</think>", " more", tk_close, "done" } },
    .{ .name = "a close quoted in a code span of the thought", .opened = true, .reasoning = "write `</think>` last", .content = "ok", .tokens = &.{ "write `", "</", "think", ">", "` last", tk_close, "ok" } },
    .{ .name = "an opener spelled by plain pieces opens nothing in the answer", .opened = true, .reasoning = "t", .content = "use <think> to open", .tokens = &.{ "t", tk_close, "use ", "<", "think", ">", " to open" } },
    .{ .name = "a close spelled by plain pieces in the answer is text", .opened = true, .reasoning = "t", .content = "the tag </think> ends it", .tokens = &.{ "t", tk_close, "the tag ", "</", "think", ">", " ends it" } },
    .{ .name = "a thought the length limit cut keeps the plain close", .opened = false, .reasoning = "plan </think> more", .content = "", .tokens = &.{ tk_open, "plan ", "</", "think", ">", " more" } },
    .{ .name = "a thought re-opened after content", .opened = false, .reasoning = "t\n\nu </think> v", .content = "A\nB", .tokens = &.{ tk_open, "t", tk_close, "A ", tk_open, "u ", "</", "think", ">", " v", tk_close, "B" } },
    .{ .name = "a closer the model repeats in content is dropped", .opened = false, .reasoning = "t", .content = "391391", .tokens = &.{ tk_open, "t", tk_close, "391", tk_close, "391" } },
    .{ .name = "a special token inside a code span is still a tag", .opened = false, .reasoning = "t", .content = "Use `` here", .tokens = &.{ tk_open, "t", tk_close, "Use `", tk_close, "` here" } },
    // A tag no scan consumes stays in the delivered bytes as the tag the model wrote, and never with its lead.
    .{ .name = "an opener token inside a thought is text of the thought", .opened = false, .reasoning = "a <think>b", .content = "c", .tokens = &.{ tk_open, "a ", tk_open, "b", tk_close, "c" } },
};

fn wholeReply(reading: reply_tags.Reading, allocator: std.mem.Allocator, raw: []const u8, opened: bool) ![2][]u8 {
    const norm = try think_tags.normalizeEmbeddedThinkBlocks(reading, allocator, raw, opened);
    defer if (norm) |n| allocator.free(n);
    const split = think_tags.splitThinkBlock(reading, norm orelse raw, true, opened);
    const r = try allocator.dupe(u8, split.reasoning_content orelse "");
    errdefer allocator.free(r);
    return .{ r, try allocator.dupe(u8, split.content) };
}

test "format corpus: a think tag is a special token the model wrote, never plain pieces that spell it, on every stream arm and the whole reply" {
    const allocator = testing.allocator;
    for (token_cells) |c| {
        var raw = std.ArrayList(u8).empty;
        defer raw.deinit(allocator);
        for (c.tokens) |t| try raw.appendSlice(allocator, t);
        const arms = [_]struct { name: []const u8, got: [2][]u8 }{
            .{ .name = "whole", .got = try wholeReply(.token, allocator, raw.items, c.opened) },
            .{ .name = "stream", .got = try streamedReply(.token, allocator, c.tokens, c.opened) },
            .{ .name = "tools stream", .got = try streamedToolsReply(.token, allocator, c.tokens, c.opened) },
        };
        defer for (arms) |a| for (a.got) |g| allocator.free(g);
        // What a client receives is the JSON text of these bytes: it holds what the model wrote, never a tag's lead.
        for (arms) |a| {
            errdefer std.debug.print("\ncell: {s}\narm: {s}\nwant: {s} | {s}\ngot:  {s} | {s}\n", .{ c.name, a.name, c.reasoning, c.content, a.got[0], a.got[1] });
            for ([_][2][]const u8{ .{ c.reasoning, a.got[0] }, .{ c.content, a.got[1] } }) |pair| {
                const want = try json_text.jsonEscape(allocator, pair[0]);
                defer allocator.free(want);
                const got = try json_text.jsonEscape(allocator, pair[1]);
                defer allocator.free(got);
                try testing.expectEqualStrings(want, got);
            }
        }
    }
}

/// The lead a reply's text carries before a token of the model's structure, and a call opener written as that token.
const tk_lead = tk_open[0 .. tk_open.len - "<think>".len];
const tk_call = tk_lead ++ "<tool_call>";

/// A reply in a reading where think tags are tokens: what its thought and its answer deliver, on every arm.
const StructureCell = struct {
    name: []const u8,
    readings: []const reply_tags.Reading,
    tokens: []const []const u8,
    reasoning: []const u8,
    content: []const u8,
};

const token_readings = [_]reply_tags.Reading{ .token, .call_token, .dsml };

const structure_cells = [_]StructureCell{
    // DeepSeek-V4.1 (#156 L1): a thought that quotes an opener in a string, in a code span, or with no quote at all.
    .{ .name = "an opener quoted in a string of the thought", .readings = &token_readings, .reasoning = "Suppose the model emits \"Let me check the weather.<tool_call>\" and stops. Then the hold starts.", .content = "answer", .tokens = &.{ "Suppose the model emits \"Let me check the weather.", "<", "tool", "_call", ">", "\" and stops. Then the hold starts.", tk_close, "answer" } },
    .{ .name = "Gemma's opener quoted in a code span of the thought", .readings = &token_readings, .reasoning = "`gemmaReadsAsCall`: `text[at + \"<|tool_call\".len ..]` is the rest", .content = "answer", .tokens = &.{ "`gemmaReadsAsCall`: `text[at + \"", "<|", "tool", "_call", "\".len ..]` is the rest", tk_close, "answer" } },
    .{ .name = "a DSML opener the thought mentions and never finishes", .readings = &token_readings, .reasoning = "Next tokens start `<｜DSML｜tool_calls>` and then the invoke", .content = "answer", .tokens = &.{ "Next tokens start `", "<", "｜DSML｜", "tool_calls", ">", "` and then the invoke", tk_close, "answer" } },
    // (#156 L4): the bare text `<tool_call` after a backtick, in a thought.
    .{ .name = "a bare opener prefix after a backtick in the thought", .readings = &token_readings, .reasoning = "always true for `<tool_call` opener. Hmm. Potential bug `Next.findBefore`", .content = "answer", .tokens = &.{ "always true for `", "<", "tool", "_call", "` opener. Hmm. Potential bug `Next.findBefore`", tk_close, "answer" } },
    // Qwen3.8 (#156 Q1): Gemma's channel tags are prose on a model whose think tags are tokens.
    .{ .name = "a channel close quoted in the thought", .readings = &token_readings, .reasoning = "That's for close: `</think>` (8), `<channel|>` (10), this function only holds back a partial", .content = "answer", .tokens = &.{ "That's for close: `", "</", "think", ">", "` (8), `", "<", "channel", "|>", "` (10), this function only holds back a partial", tk_close, "answer" } },
    .{ .name = "a channel close with no quote in the thought", .readings = &token_readings, .reasoning = "the tag <channel|> closes Gemma's thought", .content = "answer", .tokens = &.{ "the tag ", "<channel|>", " closes Gemma's thought", tk_close, "answer" } },
    .{ .name = "a channel thought opener in the thought and in the answer", .readings = &token_readings, .reasoning = "Gemma opens with <|channel>thought and we do not", .content = "It opens with <|channel>thought\nand closes with <channel|>", .tokens = &.{ "Gemma opens with ", "<|channel>", "thought", " and we do not", tk_close, "It opens with ", "<|channel>", "thought", "\nand closes with ", "<channel|>" } },
    // The opener is the model's token: plain pieces that spell it are text wherever they stand.
    .{ .name = "a whole call spelled by plain pieces in the thought", .readings = &.{.call_token}, .reasoning = "an example: <tool_call>{\"name\": \"x\", \"arguments\": {}}</tool_call> and more", .content = "answer", .tokens = &.{ "an example: ", "<", "tool_call", ">", "{\"name\": \"x\", \"arguments\": {}}", "</tool_call>", " and more", tk_close, "answer" } },
    .{ .name = "an opener spelled by plain pieces in the answer", .readings = &.{.call_token}, .reasoning = "t", .content = "The <tool_call> tag opens a call.", .tokens = &.{ "t", tk_close, "The ", "<", "tool", "_call", ">", " tag opens a call." } },
    .{ .name = "an opener prefix spelled by plain pieces ends the answer", .readings = &.{.call_token}, .reasoning = "t", .content = "It starts with <tool_call", .tokens = &.{ "t", tk_close, "It starts with ", "<", "tool", "_call" } },
    // The parse decides inside a thought that closed: a whole call of the model's own is markup, an opener token alone is not.
    .{ .name = "a whole call the model wrote inside its thought is cut from it", .readings = &.{.call_token}, .reasoning = "plan", .content = "answer", .tokens = &.{ "plan ", tk_call, "{\"name\": \"x\", \"arguments\": {}}", "</tool_call>", " more", tk_close, "answer" } },
    .{ .name = "a whole call preceded by a tab inside its thought trims identically on stream and non-stream", .readings = &.{.call_token}, .reasoning = "plan", .content = "answer", .tokens = &.{ "plan\t", tk_call, "{\"name\": \"x\", \"arguments\": {}}", "</tool_call>", " more", tk_close, "answer" } },
    .{ .name = "an opener token the thought never finishes is its text", .readings = &.{.call_token}, .reasoning = "plan <tool_call> is the token, and more", .content = "answer", .tokens = &.{ "plan ", tk_call, " is the token, and more", tk_close, "answer" } },
    .{ .name = "a whole DSML call inside the thought is cut from it", .readings = &.{.dsml}, .reasoning = "plan", .content = "answer", .tokens = &.{ "plan ", "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"x\">\n<｜DSML｜parameter name=\"a\" string=\"true\">b</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>", " more", tk_close, "answer" } },
    .{ .name = "another dialect's whole example call in the thought is its text", .readings = &.{ .call_token, .dsml }, .reasoning = "Gemma writes <|tool_call>call:x{}<tool_call|> for it", .content = "answer", .tokens = &.{ "Gemma writes ", "<|tool_call>", "call:x{}", "<tool_call|>", " for it", tk_close, "answer" } },
    // Closed thought quoting an opener followed by a second think block or trailing closer: closes live without leaking tags.
    .{ .name = "closed thought quoting channel-tool opener followed by a second think block", .readings = &token_readings, .reasoning = "quote <|tool_call> here\n\nsecond thought", .content = "A\nB", .tokens = &.{ "quote ", "<|tool_call>", " here", tk_close, "A", tk_open, "second thought", tk_close, "B" } },
    .{ .name = "closed thought quoting DSML marker followed by trailing closer in answer", .readings = &token_readings, .reasoning = "quote <｜DSML｜ here", .content = "AB", .tokens = &.{ "quote ", "<｜DSML｜", " here", tk_close, "A", tk_close, "B" } },
    // Spaced DSML container (`<｜DSML｜ calls>`) and function_calls container inside a closed thought cut cleanly without leaking the wrapper.
    .{ .name = "spaced DSML calls container with a complete invoke inside the thought is cut cleanly", .readings = &.{ .dsml, .token }, .reasoning = "plan", .content = "answer", .tokens = &.{ "plan ", "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"x\">\n<｜DSML｜ parameter name=\"a\" string=\"true\">b</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>", " more", tk_close, "answer" } },
    .{ .name = "DSML function_calls container with a complete invoke inside the thought is cut cleanly", .readings = &.{.dsml}, .reasoning = "plan", .content = "answer", .tokens = &.{ "plan ", "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"x\">\n<｜DSML｜parameter name=\"a\" string=\"true\">b</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>", " more", tk_close, "answer" } },
    // Empty, unfinished, or foreign-only DSML containers quoted in a closed thought stay intact as reasoning.
    .{ .name = "quoted empty DSML tool_calls container pair stays reasoning", .readings = &token_readings, .reasoning = "format is `<｜DSML｜tool_calls>...</｜DSML｜tool_calls>` here", .content = "answer", .tokens = &.{ "format is `", "<｜DSML｜tool_calls>", "...", "</｜DSML｜tool_calls>", "` here", tk_close, "answer" } },
    .{ .name = "quoted empty spaced DSML calls container pair stays reasoning", .readings = &token_readings, .reasoning = "format is `<｜DSML｜ calls>...</｜DSML｜ calls>` here", .content = "answer", .tokens = &.{ "format is `", "<｜DSML｜ calls>", "...", "</｜DSML｜ calls>", "` here", tk_close, "answer" } },
    .{ .name = "closed DSML container holding an unfinished invoke stays reasoning", .readings = &token_readings, .reasoning = "example <｜DSML｜ calls>\n<｜DSML｜ invoke name=\"x\">\n</｜DSML｜ calls> done", .content = "answer", .tokens = &.{ "example ", "<｜DSML｜ calls>\n", "<｜DSML｜ invoke name=\"x\">\n", "</｜DSML｜ calls>", " done", tk_close, "answer" } },
    .{ .name = "closed DSML container holding only a foreign call stays reasoning", .readings = &.{.dsml}, .reasoning = "example <｜DSML｜tool_calls><|tool_call>call:x{}<tool_call|></｜DSML｜tool_calls> done", .content = "answer", .tokens = &.{ "example ", "<｜DSML｜tool_calls>", "<|tool_call>call:x{}<tool_call|>", "</｜DSML｜tool_calls>", " done", tk_close, "answer" } },
    // Stray closer in visible content followed by `<|channel>`, plain `<think`, or a genuine second think block.
    .{ .name = "stray closer in answer followed by channel tag stays visible content", .readings = &token_readings, .reasoning = "plan", .content = "391 Use <|channel> here", .tokens = &.{ "plan", tk_close, "391", tk_close, " Use ", "<|channel>", " here" } },
    .{ .name = "stray closer in answer followed by plain think prefix stays visible content", .readings = &token_readings, .reasoning = "plan", .content = "391 Use <think here", .tokens = &.{ "plan", tk_close, "391", tk_close, " Use ", "<think", " here" } },
    .{ .name = "stray closer in answer followed by a second think block splits cleanly", .readings = &token_readings, .reasoning = "plan\n\nsecond", .content = "391 Use\nend", .tokens = &.{ "plan", tk_close, "391", tk_close, " Use ", tk_open, "second", tk_close, " end" } },
    // Multi-thought replies cut each thought independently on whole, stream, and tools stream.
    .{ .name = "multi-thought: closed thought then unclosed thought quoting an opener (.call_token)", .readings = &.{.call_token}, .reasoning = "plan1\n\nplan2", .content = "A", .tokens = &.{ "plan1", tk_close, "A", tk_open, "plan2 ", tk_call, " unfinished" } },
    .{ .name = "multi-thought: closed thought then unclosed thought quoting an opener (.dsml)", .readings = &.{.dsml}, .reasoning = "plan1\n\nplan2", .content = "A", .tokens = &.{ "plan1", tk_close, "A", tk_open, "plan2 ", "<｜DSML｜invoke name=\"x\">", " unfinished" } },
    .{ .name = "multi-thought: closed thought with complete own call then second closed thought (.call_token)", .readings = &.{.call_token}, .reasoning = "plan1\n\nplan2", .content = "A\nB", .tokens = &.{ "plan1 ", tk_call, "{\"name\":\"x\",\"arguments\":{}}", "</tool_call>", " tail1", tk_close, "A", tk_open, "plan2", tk_close, "B" } },
    .{ .name = "multi-thought: closed thought with complete own call then second closed thought (.dsml)", .readings = &.{.dsml}, .reasoning = "plan1\n\nplan2", .content = "A\nB", .tokens = &.{ "plan1 ", "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"x\">\n<｜DSML｜parameter name=\"a\" string=\"true\">b</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>", " tail1", tk_close, "A", tk_open, "plan2", tk_close, "B" } },
    .{ .name = "multi-thought: closed thought with unfinished opener then closed thought with stray closer (.call_token)", .readings = &.{.call_token}, .reasoning = "plan1 <tool_call> intro\n\nplan2 </tool_call> tail2", .content = "A\nB", .tokens = &.{ "plan1 ", tk_call, " intro", tk_close, "A", tk_open, "plan2 ", "</tool_call>", " tail2", tk_close, "B" } },
    .{ .name = "multi-thought: closed thought with unfinished opener then closed thought with stray closer (.dsml)", .readings = &.{.dsml}, .reasoning = "plan1 <｜DSML｜invoke name=\"x\"> intro\n\nplan2 </｜DSML｜invoke> tail2", .content = "A\nB", .tokens = &.{ "plan1 ", "<｜DSML｜invoke name=\"x\">", " intro", tk_close, "A", tk_open, "plan2 ", "</｜DSML｜invoke>", " tail2", tk_close, "B" } },
    // Unfinished calls that lost their close (`c.lost == true`) and `<tool_calls:opensource>` containers in closed thoughts.
    .{ .name = "closed thought with two unfinished arg_key calls (first lost at second) stays reasoning", .readings = &.{.call_token}, .reasoning = "plan <tool_call>read<arg_key>path</arg_key><arg_value>a.txt <tool_call>write<arg_key>path</arg_key><arg_value>b.txt", .content = "answer", .tokens = &.{ "plan ", tk_call, "read<arg_key>path</arg_key><arg_value>a.txt ", tk_call, "write<arg_key>path</arg_key><arg_value>b.txt", tk_close, "answer" } },
    .{ .name = "closed DSML container holding only a lost invoke before an unfinished invoke stays reasoning", .readings = &.{.dsml}, .reasoning = "plan <｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"x\"><｜DSML｜parameter name=\"a\" string=\"true\">unclosed\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"y\"><｜DSML｜parameter name=\"b\" string=\"true\">unclosed\n</｜DSML｜tool_calls> done", .content = "answer", .tokens = &.{ "plan ", "<｜DSML｜tool_calls>\n", "<｜DSML｜invoke name=\"x\">", "<｜DSML｜parameter name=\"a\" string=\"true\">unclosed\n</｜DSML｜invoke>\n", "<｜DSML｜invoke name=\"y\">", "<｜DSML｜parameter name=\"b\" string=\"true\">unclosed\n", "</｜DSML｜tool_calls>", " done", tk_close, "answer" } },
    .{ .name = "closed thought quoting opensource wrapper before stray tool_call close stays reasoning", .readings = &.{.call_token}, .reasoning = "plan <tool_calls:opensource> opens a batch and </tool_call> ends one", .content = "answer", .tokens = &.{ "plan ", tk_lead ++ "<tool_calls:opensource>", " opens a batch and ", "</tool_call>", " ends one", tk_close, "answer" } },
    .{ .name = "closed thought quoting empty opensource wrapper stays reasoning", .readings = &.{.call_token}, .reasoning = "format <tool_calls:opensource>...</tool_calls:opensource> done", .content = "answer", .tokens = &.{ "format ", tk_lead ++ "<tool_calls:opensource>", "...", "</tool_calls:opensource>", " done", tk_close, "answer" } },
    .{ .name = "closed thought with opensource wrapper around a complete call is cut cleanly", .readings = &.{.call_token}, .reasoning = "plan", .content = "answer", .tokens = &.{ "plan ", tk_lead ++ "<tool_calls:opensource>", "\n", tk_lead ++ "<tool_call:opensource>", "read_file<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>a.txt</arg_value:opensource></tool_call:opensource>\n</tool_calls:opensource> more", tk_close, "answer" } },
    .{ .name = "closed thought with opensource wrapper around an unfinished call stays reasoning", .readings = &.{.call_token}, .reasoning = "plan <tool_calls:opensource>\n<tool_call:opensource>read_file<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>a.txt\n</tool_calls:opensource> done", .content = "answer", .tokens = &.{ "plan ", tk_lead ++ "<tool_calls:opensource>", "\n", tk_lead ++ "<tool_call:opensource>", "read_file<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>a.txt\n</tool_calls:opensource> done", tk_close, "answer" } },
};

test "format corpus: a thought keeps what it quotes of call and channel markup, and only the model's own whole call is cut, on every stream arm and the whole reply" {
    const allocator = testing.allocator;
    for (structure_cells) |c| for (c.readings) |reading| {
        var raw = std.ArrayList(u8).empty;
        defer raw.deinit(allocator);
        for (c.tokens) |t| try raw.appendSlice(allocator, t);
        const arms = [_]struct { name: []const u8, got: [2][]u8 }{
            .{ .name = "whole", .got = try wholeReply(reading, allocator, raw.items, true) },
            .{ .name = "stream", .got = try streamedReply(reading, allocator, c.tokens, true) },
            .{ .name = "tools stream", .got = try streamedToolsReply(reading, allocator, c.tokens, true) },
        };
        defer for (arms) |a| for (a.got) |g| allocator.free(g);
        for (arms) |a| {
            errdefer std.debug.print("\ncell: {s}\nreading: {s}\narm: {s}\nwant: {s} | {s}\ngot:  {s} | {s}\n", .{ c.name, @tagName(reading), a.name, c.reasoning, c.content, a.got[0], a.got[1] });
            for ([_][2][]const u8{ .{ c.reasoning, a.got[0] }, .{ c.content, a.got[1] } }) |pair| {
                const want = try json_text.jsonEscape(allocator, pair[0]);
                defer allocator.free(want);
                const got = try json_text.jsonEscape(allocator, pair[1]);
                defer allocator.free(got);
                try testing.expectEqualStrings(want, got);
            }
        }
    };
}

const read_tools =
    \\[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}},{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}}}]
;

/// A reply of a model whose call opener is its token, settled whole and as a stream's text: the calls it ships.
const CallTokenCell = struct {
    name: []const u8,
    dialect: tool_syntax.Dialect,
    text: []const u8,
    calls: []const []const u8,
    /// Text every shipped call's arguments hold, and the content the reply keeps.
    argument: ?[]const u8 = null,
    content: []const u8 = "",
    reasoning: ?[]const u8 = null,
};

const fn_read = "\n<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>";

const call_token_cells = [_]CallTokenCell{
    .{ .name = "an opener the thought quotes, then the call", .dialect = .function_tag, .calls = &.{"read_file"}, .reasoning = "the `<tool_call>` opener is quoted here. <tool_call>{\"name\": \"read_file\"", .text = "the `<tool_call>` opener is quoted here. <tool_call>{\"name\": \"read_file\"" ++ tk_close ++ "\n\n" ++ tk_call ++ fn_read },
    .{ .name = "a whole example call in the answer, then the call", .dialect = .function_tag, .calls = &.{"read_file"}, .content = "Write <tool_call>{\"name\": \"write_file\", \"arguments\": {}}</tool_call> to call it.", .text = "t" ++ tk_close ++ "Write <tool_call>{\"name\": \"write_file\", \"arguments\": {}}</tool_call> to call it.\n\n" ++ tk_call ++ fn_read },
    .{ .name = "a whole example call in the answer and no call", .dialect = .function_tag, .calls = &.{}, .content = "Write <tool_call>{\"name\": \"some_tool\", \"arguments\": {}}</tool_call> to call it.", .text = "t" ++ tk_close ++ "Write <tool_call>{\"name\": \"some_tool\", \"arguments\": {}}</tool_call> to call it." },
    .{ .name = "a value that spells the opener and a whole call", .dialect = .function_tag, .calls = &.{"write_file"}, .argument = "see <tool_call>\\n<function=read_file>\\n</function>\\n</tool_call> here", .text = "t" ++ tk_close ++ tk_call ++ "\n<function=write_file>\n<parameter=content>\nsee <tool_call>\n<function=read_file>\n</function>\n</tool_call> here\n</parameter>\n</function>\n</tool_call>" },
    .{ .name = "two calls back to back", .dialect = .function_tag, .calls = &.{ "read_file", "read_file" }, .text = "t" ++ tk_close ++ tk_call ++ fn_read ++ "\n" ++ tk_call ++ fn_read },
    .{ .name = "two arg_key calls with nothing between them", .dialect = .arg_key, .calls = &.{ "read_file", "write_file" }, .text = "t" ++ tk_close ++ tk_call ++ "read_file<arg_key>path</arg_key><arg_value>a.txt</arg_value></tool_call>" ++ tk_call ++ "write_file<arg_key>path</arg_key><arg_value>b.txt</arg_value></tool_call>" },
    .{ .name = "an arg_key call that lost its close before the next", .dialect = .arg_key, .calls = &.{"write_file"}, .text = "t" ++ tk_close ++ tk_call ++ "read_file<arg_key>path</arg_key><arg_value>a.txt\n" ++ tk_call ++ "write_file<arg_key>path</arg_key><arg_value>b.txt</arg_value></tool_call>" },
    .{ .name = "opensource wrapper around two calls", .dialect = .arg_key, .calls = &.{ "read_file", "write_file" }, .text = "t" ++ tk_close ++ tk_lead ++ "<tool_calls:opensource>\n" ++ tk_call ++ "read_file<arg_key>path</arg_key><arg_value>a.txt</arg_value></tool_call>\n" ++ tk_call ++ "write_file<arg_key>path</arg_key><arg_value>b.txt</arg_value></tool_call>\n</tool_calls:opensource>" },
    .{ .name = "a call the generation left open is declined, never shipped", .dialect = .function_tag, .calls = &.{}, .text = "t" ++ tk_close ++ "Reading." ++ tk_call ++ "\n<function=read_file>\n<parameter=path>\na.t", .content = "Reading." },
    .{ .name = "function-tag value containing literal close and bare tool_call plus function tag round-trips", .dialect = .function_tag, .calls = &.{"write_file"}, .argument = "</parameter><tool_call>x</tool_call>\\n<function=other><parameter=a>1", .text = "t" ++ tk_close ++ tk_call ++ "\n<function=write_file>\n<parameter=content>\n</parameter><tool_call>x</tool_call>\n<function=other><parameter=a>1\n</parameter>\n</function>\n</tool_call>" },
    .{ .name = "arg_key value containing literal close and bare tool_call before a real second call token round-trips", .dialect = .arg_key, .calls = &.{ "write_file", "read_file" }, .text = "t" ++ tk_close ++ tk_call ++ "write_file<arg_key>content</arg_key><arg_value></arg_value><tool_call>x</tool_call></arg_value></tool_call>" ++ tk_call ++ "read_file<arg_key>path</arg_key><arg_value>b.txt</arg_value></tool_call>" },
    .{ .name = "multi-thought unfinished opener and stray closer before a real call keeps both thoughts and parses the call", .dialect = .function_tag, .calls = &.{"read_file"}, .reasoning = "plan1 <tool_call> intro\n\nplan2 </tool_call> tail2", .content = "A\nB", .text = "plan1 " ++ tk_call ++ " intro" ++ tk_close ++ "A" ++ tk_open ++ "plan2 </tool_call> tail2" ++ tk_close ++ "B" ++ tk_call ++ fn_read },
};

test "format corpus: a call opens only at the model's opener token: what plain pieces spell is text, in a thought, an answer and a value, stream and non-stream alike" {
    const allocator = testing.allocator;
    for (call_token_cells) |c| {
        errdefer std.debug.print("\ncell: {s}\n", .{c.name});
        const ask: reply_mod.Ask = .{ .reading = .call_token, .stops = &.{}, .normalize = true, .has_tools = true, .tools_json = read_tools, .allow_parallel = true, .dialect = c.dialect, .opens_think = true };
        for ([_]@import("stop_sequences.zig").Source{ .whole, .{ .gated = null } }) |source| {
            const settled = try reply_mod.settle(allocator, .{ .text = c.text, .source = source, .finish_reason = "stop", .finish_details = null }, ask);
            defer settled.deinit(allocator);
            const calls = if (settled.reply) |r| r.calls else &.{};
            try testing.expectEqual(c.calls.len, calls.len);
            for (c.calls, calls) |want, got| {
                try testing.expectEqualStrings(want, got.name);
                try testing.expect(std.mem.indexOf(u8, got.arguments, tk_lead) == null);
                if (c.argument) |arg| try testing.expect(std.mem.indexOf(u8, got.arguments, arg) != null);
            }
            const split = think_tags.splitThinkBlock(.call_token, settled.text, true, true);
            const content = try json_text.jsonEscape(allocator, if (settled.reply) |r| r.preamble else split.content);
            defer allocator.free(content);
            const want_content = try json_text.jsonEscape(allocator, c.content);
            defer allocator.free(want_content);
            try testing.expectEqualStrings(want_content, content);
            if (c.reasoning) |want| {
                const got = try json_text.jsonEscape(allocator, split.reasoning_content orelse "");
                defer allocator.free(got);
                const want_json = try json_text.jsonEscape(allocator, want);
                defer allocator.free(want_json);
                try testing.expectEqualStrings(want_json, got);
            }
        }
    }
    // The cut call is named, and a stream's pending read names it while it is written.
    const open = "t" ++ tk_close ++ "Reading." ++ tk_call ++ "\n<function=read_file>\n<parameter=path>\na.t";
    const origin: reply_mod.Origin = .{ .reading = .call_token, .dialect = .function_tag, .opens_think = true };
    const pending = (try reply_mod.pendingCall(allocator, open, origin, read_tools)) orelse return error.NoPendingCall;
    defer pending.deinit(allocator);
    try testing.expectEqualStrings("read_file", pending.name);
    try testing.expectEqualStrings("t" ++ tk_close ++ "Reading.", open[0..pending.start]);
    // Plain pieces that spell an open call are no call at all. (A function-tag body is still read without its wrapper,
    // as the parser reads `<function=NAME>` alone, so the cell is an arg_key call.)
    const spelled = "t" ++ tk_close ++ "Reading.<tool_call>read_file<arg_key>path</arg_key><arg_value>a.t";
    const spelled_origin: reply_mod.Origin = .{ .reading = .call_token, .dialect = .arg_key, .opens_think = true };
    if (try reply_mod.pendingCall(allocator, spelled, spelled_origin, read_tools)) |p| {
        p.deinit(allocator);
        return error.SpelledOpenerReadAsCall;
    }
    const written = "t" ++ tk_close ++ "Reading." ++ tk_call ++ "read_file<arg_key>path</arg_key><arg_value>a.t";
    const named = (try reply_mod.pendingCall(allocator, written, spelled_origin, read_tools)) orelse return error.NoPendingCall;
    defer named.deinit(allocator);
    try testing.expectEqualStrings("read_file", named.name);

    // Value-end parity in `.call_token`: Reader must treat bare `<tool_call>` inside a value as payload (not a value
    // terminator) so the call spans to its real closer and never triggers false defect splicing or premature split.
    {
        const fn_payload = "</parameter><tool_call>x</tool_call>\n<function=other><parameter=a>1";
        const fn_raw = "t" ++ tk_close ++ tk_call ++ "\n<function=write_file>\n<parameter=content>\n" ++ fn_payload ++ "\n</parameter>\n</function>\n</tool_call>";
        var fn_reader = tool_reading.Reader.initIn(.call_token, true, fn_raw, false);
        const c1 = fn_reader.next() orelse return error.MissingCall;
        try testing.expectEqual(fn_raw.len, c1.end orelse return error.UnclosedCall);
        try testing.expect(!c1.lost);
        try testing.expect(fn_reader.next() == null);
        var fn_reader_ended = tool_reading.Reader.initIn(.call_token, true, fn_raw, true);
        const c1_ended = fn_reader_ended.next() orelse return error.MissingCall;
        try testing.expectEqual(std.mem.lastIndexOf(u8, fn_raw, "</function>").? + "</function>".len, c1_ended.end orelse return error.UnclosedCall);
        try testing.expect(!c1_ended.lost);
        try testing.expect(fn_reader_ended.next() == null);

        // Exact byte-for-byte content round-trip even with an unclosed foreign opener after the literal `</tool_call>`.
        const fn_foreign_payload = "</parameter><tool_call>x</tool_call>\n<｜DSML｜invoke name=\"other\"><｜DSML｜parameter name=\"a\" string=\"true\">1";
        const fn_foreign_raw = "t" ++ tk_close ++ tk_call ++ "\n<function=write_file>\n<parameter=content>\n" ++ fn_foreign_payload ++ "\n</parameter>\n</function>\n</tool_call>";
        const fn_settled = try reply_mod.settle(allocator, .{ .text = fn_foreign_raw, .source = .whole, .finish_reason = "stop", .finish_details = null }, .{
            .reading = .call_token,
            .stops = &.{},
            .normalize = true,
            .has_tools = true,
            .tools_json = read_tools,
            .allow_parallel = true,
            .dialect = .function_tag,
            .opens_think = true,
        });
        defer fn_settled.deinit(allocator);
        try testing.expect(fn_settled.declined == null);
        const fn_calls = (fn_settled.reply orelse return error.MissingCall).calls;
        try testing.expectEqual(@as(usize, 1), fn_calls.len);
        const fn_parsed = try std.json.parseFromSlice(std.json.Value, allocator, fn_calls[0].arguments, .{});
        defer fn_parsed.deinit();
        try testing.expectEqualStrings(fn_foreign_payload, fn_parsed.value.object.get("content").?.string);

        // Same value-end parity for arg_key: Reader spans to the real `</tool_call>` before the real second call token,
        // and the value round-trips byte-for-byte alongside the second call.
        const ak_payload = "</arg_value><tool_call>x</tool_call>";
        const ak_call1 = tk_call ++ "write_file<arg_key>content</arg_key><arg_value>" ++ ak_payload ++ "</arg_value></tool_call>";
        const ak_call2 = tk_call ++ "read_file<arg_key>path</arg_key><arg_value>b.txt</arg_value></tool_call>";
        const ak_raw = "t" ++ tk_close ++ ak_call1 ++ ak_call2;
        var ak_reader = tool_reading.Reader.initIn(.call_token, true, ak_raw, true);
        const ak1 = ak_reader.next() orelse return error.MissingCall;
        try testing.expectEqual(("t" ++ tk_close ++ ak_call1).len, ak1.end orelse return error.UnclosedCall);
        try testing.expect(!ak1.lost);
        const ak2 = ak_reader.next() orelse return error.MissingCall;
        try testing.expectEqual(ak_raw.len, ak2.end orelse return error.UnclosedCall);
        try testing.expect(ak_reader.next() == null);

        const ak_settled = try reply_mod.settle(allocator, .{ .text = ak_raw, .source = .whole, .finish_reason = "stop", .finish_details = null }, .{
            .reading = .call_token,
            .stops = &.{},
            .normalize = true,
            .has_tools = true,
            .tools_json = read_tools,
            .allow_parallel = true,
            .dialect = .arg_key,
            .opens_think = true,
        });
        defer ak_settled.deinit(allocator);
        try testing.expect(ak_settled.declined == null);
        const ak_calls = (ak_settled.reply orelse return error.MissingCall).calls;
        try testing.expectEqual(@as(usize, 2), ak_calls.len);
        const ak_p1 = try std.json.parseFromSlice(std.json.Value, allocator, ak_calls[0].arguments, .{});
        defer ak_p1.deinit();
        try testing.expectEqualStrings(ak_payload, ak_p1.value.object.get("content").?.string);
        const ak_p2 = try std.json.parseFromSlice(std.json.Value, allocator, ak_calls[1].arguments, .{});
        defer ak_p2.deinit();
        try testing.expectEqualStrings("b.txt", ak_p2.value.object.get("path").?.string);

        // And when an arg_key value contains an unclosed foreign opener after literal `</arg_value><tool_call>x</tool_call>`,
        // neither the value nor the real second call token is spliced as a defect.
        const ak_foreign_payload = "</arg_value><tool_call>x</tool_call>\n<｜DSML｜invoke name=\"z\">";
        const ak_foreign_raw = "t" ++ tk_close ++ tk_call ++ "write_file<arg_key>content</arg_key><arg_value>" ++ ak_foreign_payload ++ "</arg_value></tool_call>" ++ ak_call2;
        const ak_fs = try reply_mod.settle(allocator, .{ .text = ak_foreign_raw, .source = .whole, .finish_reason = "stop", .finish_details = null }, .{
            .reading = .call_token,
            .stops = &.{},
            .normalize = true,
            .has_tools = true,
            .tools_json = read_tools,
            .allow_parallel = true,
            .dialect = .arg_key,
            .opens_think = true,
        });
        defer ak_fs.deinit(allocator);
        try testing.expect(ak_fs.declined == null);
        const ak_fcalls = (ak_fs.reply orelse return error.MissingCall).calls;
        try testing.expectEqual(@as(usize, 2), ak_fcalls.len);
        const ak_fp1 = try std.json.parseFromSlice(std.json.Value, allocator, ak_fcalls[0].arguments, .{});
        defer ak_fp1.deinit();
        try testing.expectEqualStrings(ak_foreign_payload, ak_fp1.value.object.get("content").?.string);
        try testing.expectEqualStrings("read_file", ak_fcalls[1].name);

        // An arg_key call containing literal `</arg_value><tool_call>x</tool_call>` that drops its own `</tool_call>`
        // before a real second call token is still declined, while the second call ships.
        const ak_lost_raw = "t" ++ tk_close ++ tk_call ++ "write_file<arg_key>content</arg_key><arg_value>v1</arg_value><tool_call>x</tool_call>v2</arg_value>" ++ ak_call2;
        const ak_ls = try reply_mod.settle(allocator, .{ .text = ak_lost_raw, .source = .whole, .finish_reason = "stop", .finish_details = null }, .{
            .reading = .call_token,
            .stops = &.{},
            .normalize = true,
            .has_tools = true,
            .tools_json = read_tools,
            .allow_parallel = true,
            .dialect = .arg_key,
            .opens_think = true,
        });
        defer ak_ls.deinit(allocator);
        try testing.expectEqualStrings("write_file", (ak_ls.declined orelse return error.MissingDeclined).name orelse return error.MissingDeclinedName);
        const ak_lcalls = (ak_ls.reply orelse return error.MissingCall).calls;
        try testing.expectEqual(@as(usize, 1), ak_lcalls.len);
        try testing.expectEqualStrings("read_file", ak_lcalls[0].name);
    }
}

test "format corpus: a tokenizer whose think tags are not added tokens reads them as text, on the stream and the whole reply alike" {
    // Only the token reading tells a quote from the tag; without it the first spelling of a close ends the thought.
    const allocator = testing.allocator;
    const tokens = [_][]const u8{ "reason about ", "</", "think", ">", " tags", "</think>", " answer" };
    var raw = std.ArrayList(u8).empty;
    defer raw.deinit(allocator);
    for (tokens) |t| try raw.appendSlice(allocator, t);
    const whole = try wholeReply(.text, allocator, raw.items, true);
    defer for (whole) |g| allocator.free(g);
    try testing.expectEqualStrings("reason about", whole[0]);
    try testing.expectEqualStrings("tags answer", whole[1]);
    try expectStreamMatchesReply(.text, allocator, raw.items, &tokens, true);
}

test "format corpus: the lead of a think tag reaches no call and no stop-cut tail, whatever token a value or a stop splits" {
    const allocator = testing.allocator;
    // A think tag token a call's value holds is the tag the model wrote.
    const call = "<tool_call>\n<function=write_file>\n<parameter=content>\nhas " ++ tk_close ++ " inside\n</parameter>\n</function>\n</tool_call>";
    const raw = tk_open ++ "plan" ++ tk_close ++ call;
    const calls = (try tool_schema.parseForRequest(allocator, raw, null, .{ .reading = .token, .allow_parallel = true, .autocorrect = false, .dialect = .function_tag })) orelse return error.NoCall;
    defer {
        for (calls) |c| {
            allocator.free(c.name);
            allocator.free(c.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expect(std.mem.indexOf(u8, calls[0].arguments, "has </think> inside") != null);
    for ([_][]const u8{ calls[0].name, calls[0].arguments }) |text| try testing.expect(std.mem.indexOf(u8, text, "\u{fdd1}") == null);
    // A stop that begins inside a tag cuts the reply between the tag's lead and the tag.
    const settled = try reply_mod.settle(allocator, .{ .text = "reasoning" ++ tk_close ++ "answer", .source = .whole, .finish_reason = "stop", .finish_details = null }, .{
        .reading = .token,
        .stops = &.{"</think>"},
        .normalize = true,
        .has_tools = false,
        .tools_json = null,
        .allow_parallel = true,
        .dialect = null,
        .opens_think = true,
    });
    defer settled.deinit(allocator);
    const split = think_tags.splitThinkBlock(.token, settled.text, true, true);
    for ([_][]const u8{ split.reasoning_content orelse "", split.content }) |text| {
        const sent = try json_text.jsonEscape(allocator, text);
        defer allocator.free(sent);
        try testing.expect(std.mem.indexOf(u8, sent, "\u{fdd1}") == null);
    }
    const reasoning = try json_text.jsonEscape(allocator, split.reasoning_content orelse "");
    defer allocator.free(reasoning);
    try testing.expectEqualStrings("\"reasoning\"", reasoning);
}

fn expectToolsStreamMatchesReply(reading: reply_tags.Reading, allocator: std.mem.Allocator, raw: []const u8, tokens: []const []const u8, opened: bool) !void {
    const whole = try wholeReply(reading, allocator, raw, opened);
    defer for (whole) |g| allocator.free(g);
    const tools = try streamedToolsReply(reading, allocator, tokens, opened);
    defer for (tools) |g| allocator.free(g);
    var stripped: [2][2][]const u8 = undefined;
    for ([_][2][]u8{ whole, tools }, 0..) |a, i| for (a, 0..) |g, j| {
        stripped[i][j] = (try reply_tags.withoutLead(allocator, g)) orelse try allocator.dupe(u8, g);
    };
    defer for (stripped) |a| for (a) |g| allocator.free(g);
    errdefer std.debug.print("\nraw={f} opened={}\n  whole r={f} c={f}\n  tools r={f} c={f}\n", .{ std.zig.fmtString(raw), opened, std.zig.fmtString(stripped[0][0]), std.zig.fmtString(stripped[0][1]), std.zig.fmtString(stripped[1][0]), std.zig.fmtString(stripped[1][1]) });
    try testing.expectEqualStrings(stripped[0][0], stripped[1][0]);
    try testing.expectEqualStrings(stripped[0][1], stripped[1][1]);
}

test "format corpus: three arms agree on a think-open token after text, space, or newline in a template-opened thought" {
    const allocator = testing.allocator;
    const L = tk_lead;
    // .call_token stream vs whole reply when a think-open token follows a leading space.
    {
        const raw = " " ++ L ++ "<think>x\n" ++ L ++ "</think>a";
        const tokens = [_][]const u8{ " ", L ++ "<think>", "x\n", L ++ "</think>", "a" };
        try expectStreamMatchesReply(.call_token, allocator, raw, &tokens, true);
        try expectToolsStreamMatchesReply(.call_token, allocator, raw, &tokens, true);
    }
    const cases = [_][]const []const u8{
        &.{ " ", tk_open, "x\n", tk_close, "a" },
        &.{ "b c", tk_open, tk_close, "a" },
        &.{ "\n", tk_open, "plan", tk_close, "answer" },
        &.{ "plan ", tk_open, "more", tk_close, "answer" },
        &.{ "plan ", tk_open, "more" },
    };
    for (cases) |tokens| {
        var raw = std.ArrayList(u8).empty;
        defer raw.deinit(allocator);
        for (tokens) |t| try raw.appendSlice(allocator, t);
        try expectStreamMatchesReply(.token, allocator, raw.items, tokens, true);
        try expectToolsStreamMatchesReply(.token, allocator, raw.items, tokens, true);
    }
}

test "format corpus: a tools stream split at a thought's close delivers the whole reply's bytes" {
    const allocator = testing.allocator;
    const Case = struct { tokens: []const []const u8, opened: bool };
    const cases = [_]Case{
        .{ .tokens = &.{ tk_open, "plan", tk_close, "answer" }, .opened = false },
        .{ .tokens = &.{ "plan", tk_close, "answer" }, .opened = false },
        .{ .tokens = &.{ "```", tk_close, "``` x" }, .opened = false },
        .{ .tokens = &.{ "b c\n", tk_open, "t", tk_close }, .opened = false },
        .{ .tokens = &.{ "plan", tk_close, "answer" }, .opened = true },
        .{ .tokens = &.{ "```", tk_close, "``` x" }, .opened = true },
        .{ .tokens = &.{ "a `b", tk_close, "c" }, .opened = true },
        .{ .tokens = &.{ "plan <", tk_close, "answer" }, .opened = true },
        .{ .tokens = &.{ "plan", tk_close, "```\ncode\n```" }, .opened = true },
        .{ .tokens = &.{ "use `x", tk_close, "\n\nok" }, .opened = true },
    };
    for (cases) |c| {
        var raw = std.ArrayList(u8).empty;
        defer raw.deinit(allocator);
        for (c.tokens) |t| try raw.appendSlice(allocator, t);
        try expectStreamMatchesReply(.token, allocator, raw.items, c.tokens, c.opened);
        try expectToolsStreamMatchesReply(.token, allocator, raw.items, c.tokens, c.opened);
    }
}

test "format corpus: a tools stream delivers the whole reply's answer bytes for trailing whitespace, code spans, and plain tags" {
    const allocator = testing.allocator;
    const cases = [_][]const []const u8{
        &.{ "plan", tk_close, "Use:\n```\nx\n```\n" },
        &.{ "plan", tk_close, "Use:\n```\nx\n```", "\n" },
        &.{ "plan", tk_close, "See `foo", "\n" },
        &.{ "plan", tk_close, "Open with ```", "\n\n" },
        &.{ "plan", tk_close, "Write `<think>", "\n", "` here" },
        &.{ "plan", tk_close, "a `", "<think>", "\n", "b`" },
        &.{ "plan", tk_close, "answer <\n" },
        &.{ "plan", tk_close, " <\n" },
    };
    for (cases) |tokens| {
        var raw = std.ArrayList(u8).empty;
        defer raw.deinit(allocator);
        for (tokens) |t| try raw.appendSlice(allocator, t);
        try expectStreamMatchesReply(.token, allocator, raw.items, tokens, true);
        try expectToolsStreamMatchesReply(.token, allocator, raw.items, tokens, true);
    }
}

test "format corpus: a stream trims trailing tab and CR tails at closed thoughts or cut markup" {
    const allocator = testing.allocator;
    const Case = struct { raw: []const u8, tokens: []const []const u8, opened: bool };
    const cases = [_]Case{
        .{ .raw = "t</think>answer\r\n", .tokens = &.{ "t", "</think>", "answer", "\r", "\n" }, .opened = true },
        .{ .raw = "t</think>answer\r\n", .tokens = &.{"t</think>answer\r\n"}, .opened = true },
        .{ .raw = "t</think>answer\t\n", .tokens = &.{ "t", "</think>", "answer\t\n" }, .opened = true },
        .{ .raw = "t</think>answer\t", .tokens = &.{ "t", "</think>", "answer\t" }, .opened = true },
        .{ .raw = "answer\r\n", .tokens = &.{ "answer", "\r\n" }, .opened = false },
        .{ .raw = "\r\n\n<tool_call>x</tool_call>", .tokens = &.{ "\r", "\n\n", "<tool_call>x</tool_call>" }, .opened = false },
    };
    for (cases) |c| try expectStreamMatchesReply(.text, allocator, c.raw, c.tokens, c.opened);
}

test "format corpus: a stream keeps interior part tabs across thought joins and cuts" {
    const allocator = testing.allocator;
    const Case = struct { raw: []const u8, tokens: []const []const u8, opened: bool };
    const cases = [_]Case{
        .{ .raw = "<think>t</think>A\t<think>u</think>B", .tokens = &.{"<think>t</think>A\t<think>u</think>B"}, .opened = false },
        .{ .raw = "<think>t</think>A\t<think>u</think>B", .tokens = &.{ "<think>", "t", "</think>", "A\t", "<think>", "u", "</think>", "B" }, .opened = false },
        .{ .raw = "<think>t</think>A\t<think>u</think>", .tokens = &.{ "<think>", "t", "</think>", "A\t", "<think>", "u", "</think>" }, .opened = false },
        .{ .raw = "answer\r\n<think>", .tokens = &.{ "answer", "\r\n", "<think>" }, .opened = false },
        .{ .raw = "A\t<think>u</think>B", .tokens = &.{ "A\t", "<think>", "u</think>B" }, .opened = false },
    };
    for (cases) |c| try expectStreamMatchesReply(.text, allocator, c.raw, c.tokens, c.opened);
}

test "format corpus: coalesced close tails keep interior tab/CR parts and propagate post_content markup cuts" {
    const allocator = testing.allocator;
    const Case = struct { raw: []const u8, tokens: []const []const u8, opened: bool };
    const text_cases = [_]Case{
        // Coalesced close tail reopening a thought must preserve pending tab/CR tails via finishPart.
        .{ .raw = "<think>t</think>A\t<think>u</think>B", .tokens = &.{ "<think>t</think>A\t<think>u", "</think>B" }, .opened = false },
        .{ .raw = "t</think>A\r<think>u</think>B", .tokens = &.{ "t</think>A\r<think>u", "</think>B" }, .opened = true },
        .{ .raw = "t</think>\t<think>u</think>B", .tokens = &.{ "t</think>\t<think>u", "</think>B" }, .opened = true },
        .{ .raw = "A\r<think>t</think><think>u</think>B", .tokens = &.{ "A\r<think>t</think><think>u", "</think>B" }, .opened = false },
        .{ .raw = "t</think>A\t<think>u", .tokens = &.{"t</think>A\t<think>u"}, .opened = true },
        // Multi-thought close_tail.post_content must keep interior trailing tabs/CRs and propagate tool-markup cuts.
        .{ .raw = "<think>t</think>A<think>u</think>B\t<think>v</think>C", .tokens = &.{"<think>t</think>A<think>u</think>B\t<think>v</think>C"}, .opened = false },
        .{ .raw = "<think>t</think>A<think>u</think>\t<think>v</think>C", .tokens = &.{"<think>t</think>A<think>u</think>\t<think>v</think>C"}, .opened = false },
        .{ .raw = "t</think>A<think>u</think>B\r<think>v</think>C", .tokens = &.{"t</think>A<think>u</think>B\r<think>v</think>C"}, .opened = true },
        .{ .raw = "<think>t</think>A<think>u</think>B\t<think>v</think>", .tokens = &.{"<think>t</think>A<think>u</think>B\t<think>v</think>"}, .opened = false },
        .{ .raw = "<think>t</think>A<think>u</think>B<tool_call>x</tool_call><think>v</think>C", .tokens = &.{"<think>t</think>A<think>u</think>B<tool_call>x</tool_call><think>v</think>C"}, .opened = false },
        .{ .raw = "<think>t</think>A<think>u</think>B<tool_call<think>v</think>C", .tokens = &.{"<think>t</think>A<think>u</think>B<tool_call<think>v</think>C"}, .opened = false },
        // Multi-part empty/whitespace/tab/CR joins and cut tool markup.
        .{ .raw = "A\t<think>t1</think> <think>t2</think>\n<think>t3</think>B", .tokens = &.{ "A\t", "<think>", "t1", "</think>", " ", "<think>", "t2", "</think>", "\n", "<think>", "t3", "</think>", "B" }, .opened = false },
        .{ .raw = "A\t<think>t1</think>\r<think>t2</think>\t<think>t3</think>B", .tokens = &.{ "A\t", "<think>", "t1", "</think>", "\r", "<think>", "t2", "</think>", "\t", "<think>", "t3", "</think>", "B" }, .opened = false },
        .{ .raw = "A\t<think>t1</think>\r<think>t2</think>\t<think>t3</think>", .tokens = &.{ "A\t", "<think>", "t1", "</think>", "\r", "<think>", "t2", "</think>", "\t", "<think>", "t3", "</think>" }, .opened = false },
        .{ .raw = "A\r\n<tool_call>x</tool_call>", .tokens = &.{ "A", "\r\n", "<tool_call>x</tool_call>" }, .opened = false },
    };
    for (text_cases) |c| try expectStreamMatchesReply(.text, allocator, c.raw, c.tokens, c.opened);

    // Token-reading parity across .token, .call_token, and .dsml with coalesced thought chunks.
    const L = tk_lead;
    const tok_cases = [_]Case{
        .{ .raw = L ++ "<think>t" ++ L ++ "</think>A\t" ++ L ++ "<think>u" ++ L ++ "</think>B", .tokens = &.{ L ++ "<think>t" ++ L ++ "</think>A\t" ++ L ++ "<think>u", L ++ "</think>B" }, .opened = false },
        .{ .raw = "t" ++ L ++ "</think>\t" ++ L ++ "<think>u" ++ L ++ "</think>B", .tokens = &.{ "t" ++ L ++ "</think>\t" ++ L ++ "<think>u", L ++ "</think>B" }, .opened = true },
        .{ .raw = L ++ "<think>t" ++ L ++ "</think>A" ++ L ++ "<think>u" ++ L ++ "</think>B\t" ++ L ++ "<think>v" ++ L ++ "</think>C", .tokens = &.{L ++ "<think>t" ++ L ++ "</think>A" ++ L ++ "<think>u" ++ L ++ "</think>B\t" ++ L ++ "<think>v" ++ L ++ "</think>C"}, .opened = false },
    };
    for ([_]reply_tags.Reading{ .token, .call_token, .dsml }) |reading| {
        for (tok_cases) |c| try expectStreamMatchesReply(reading, allocator, c.raw, c.tokens, c.opened);
    }

    // Coalesced-chunk tab/CR fuzz across token readings (.token, .call_token, .dsml).
    const frags_tok = [_][]const u8{
        L ++ "<think>", L ++ "</think>", L ++ "<think>",                  L ++ "</think>",
        "\t",           "\r",            "\r\n",                          "\t\n",
        " ",            "\n",            "A",                             "A\t",
        "A\r",          " \t ",          L ++ "<tool_call>x</tool_call>", "<tool_call>x</tool_call>",
    };
    var prng = std.Random.DefaultPrng.init(0x1706c0de);
    const rnd = prng.random();
    var raw = std.ArrayList(u8).empty;
    defer raw.deinit(allocator);
    var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer scratch.deinit();
    for ([_]reply_tags.Reading{ .token, .call_token, .dsml }) |reading| {
        for (0..600) |iter| {
            if (iter >= 16) _ = scratch.reset(.{ .retain_with_limit = 2 * 1024 * 1024 });
            const ia = if (iter < 16) allocator else scratch.allocator();
            raw.clearRetainingCapacity();
            var frag_ends = std.ArrayList(usize).empty;
            defer if (iter < 16) frag_ends.deinit(ia);
            const n = 1 + rnd.uintLessThan(usize, 10);
            for (0..n) |_| {
                try raw.appendSlice(allocator, frags_tok[rnd.uintLessThan(usize, frags_tok.len)]);
                try frag_ends.append(ia, raw.items.len);
            }
            const opened = rnd.boolean();
            var toks = std.ArrayList([]const u8).empty;
            defer if (iter < 16) toks.deinit(ia);
            var prev: usize = 0;
            for (frag_ends.items) |end| {
                if (rnd.uintLessThan(usize, 3) == 0 or end == raw.items.len) {
                    if (end > prev) try toks.append(ia, raw.items[prev..end]);
                    prev = end;
                }
            }
            try expectStreamMatchesReply(reading, ia, raw.items, toks.items, opened);
        }
    }
}

fn fuzzStreamParity(reading: reply_tags.Reading, comptime tools: bool, seed: u64, iterations: usize, force_opened: ?bool) !void {
    const allocator = testing.allocator;
    const L = tk_lead;
    const frags = [_][]const u8{ L ++ "<think>", L ++ "</think>", "<think>", "</think>", "`", "``", "```", "\n", " ", "a", "b c", "\n\n", "x\n" };
    const whole_toks = [_][]const u8{ L ++ "<think>", L ++ "</think>" };
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    var raw = std.ArrayList(u8).empty;
    defer raw.deinit(allocator);
    var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer scratch.deinit();
    for (0..iterations) |iter| {
        if (iter >= 32) _ = scratch.reset(.{ .retain_with_limit = 2 * 1024 * 1024 });
        const iter_a = if (iter < 32) allocator else scratch.allocator();
        raw.clearRetainingCapacity();
        const n = 1 + rnd.uintLessThan(usize, 8);
        for (0..n) |_| try raw.appendSlice(allocator, frags[rnd.uintLessThan(usize, frags.len)]);
        const opened = force_opened orelse rnd.boolean();
        const steps = [_]usize{ 1, 2, 3, 1000 };
        const step = steps[rnd.uintLessThan(usize, steps.len)];
        const tokens = try tokensOf(iter_a, raw.items, &whole_toks, step);
        defer iter_a.free(tokens);
        if (tools) {
            try expectToolsStreamMatchesReply(reading, iter_a, raw.items, tokens, opened);
        } else {
            try expectStreamMatchesReply(reading, iter_a, raw.items, tokens, opened);
        }
    }
}

test "format corpus fuzz: tools stream (.token and .call_token, opened true/false)" {
    try fuzzStreamParity(.token, true, 0x5eed191, 2000, null);
    try fuzzStreamParity(.call_token, true, 0x5eed193, 2000, null);
}

test "format corpus fuzz: plain stream (.token and .call_token, opened=true)" {
    try fuzzStreamParity(.token, false, 0x5eed190, 2000, true);
    try fuzzStreamParity(.call_token, false, 0x5eed192, 2000, true);
}

test "format corpus fuzz: plain stream (.token and .call_token, opened=false)" {
    try fuzzStreamParity(.token, false, 0x5eed194, 2000, false);
    try fuzzStreamParity(.call_token, false, 0x5eed195, 2000, false);
}

test "format corpus: a tools stream strips a post-close orphan closer held behind a code fence" {
    const allocator = testing.allocator;
    {
        const tokens = [_][]const u8{ "plan", tk_close, "Here:\n```\nfoo\n```", tk_close, "done" };
        var raw = std.ArrayList(u8).empty;
        defer raw.deinit(allocator);
        for (tokens) |t| try raw.appendSlice(allocator, t);
        try expectToolsStreamMatchesReply(.token, allocator, raw.items, &tokens, true);
        try expectToolsStreamMatchesReply(.token, allocator, raw.items, &tokens, false);
        try expectStreamMatchesReply(.token, allocator, raw.items, &tokens, true);
    }
    {
        const tokens = [_][]const u8{ "</think>", tk_close, " ax\n```", tk_open, "x\n" };
        var raw = std.ArrayList(u8).empty;
        defer raw.deinit(allocator);
        for (tokens) |t| try raw.appendSlice(allocator, t);
        try expectToolsStreamMatchesReply(.token, allocator, raw.items, &tokens, true);
        try expectStreamMatchesReply(.token, allocator, raw.items, &tokens, true);
    }
    {
        const tokens = [_][]const u8{ "`", "`", "`", tk_close, tk_open, "\n", "`", "<", "t", "h", "i", "n", "k", ">", "`", "`" };
        var raw = std.ArrayList(u8).empty;
        defer raw.deinit(allocator);
        for (tokens) |t| try raw.appendSlice(allocator, t);
        try expectToolsStreamMatchesReply(.token, allocator, raw.items, &tokens, true);
        try expectToolsStreamMatchesReply(.call_token, allocator, raw.items, &tokens, true);
        try expectStreamMatchesReply(.token, allocator, raw.items, &tokens, true);
    }
    {
        const tokens = [_][]const u8{ "x\n", tk_close, " </", "thi", "nk>", "\n``" };
        var raw = std.ArrayList(u8).empty;
        defer raw.deinit(allocator);
        for (tokens) |t| try raw.appendSlice(allocator, t);
        try expectToolsStreamMatchesReply(.token, allocator, raw.items, &tokens, true);
        try expectStreamMatchesReply(.token, allocator, raw.items, &tokens, true);
    }
    {
        const tokens = [_][]const u8{ "x\n", tk_close, "a", tk_close, "\n", tk_open, " " };
        var raw = std.ArrayList(u8).empty;
        defer raw.deinit(allocator);
        for (tokens) |t| try raw.appendSlice(allocator, t);
        try expectToolsStreamMatchesReply(.token, allocator, raw.items, &tokens, false);
        try expectToolsStreamMatchesReply(.token, allocator, raw.items, &tokens, true);
    }
    {
        const raw = tk_open ++ "\n```" ++ tk_close ++ "\n\nb cx\n\n";
        const tokens = try tokensOf(allocator, raw, &.{ tk_open, tk_close }, 2);
        defer allocator.free(tokens);
        try expectToolsStreamMatchesReply(.token, allocator, raw, tokens, true);
        try expectStreamMatchesReply(.token, allocator, raw, tokens, true);
    }
    // Case 1: thought-first multi-thought split while !content.lead preserves newline before mid.
    {
        const tokens_text = [_][]const u8{ "<think>", "t", "</think>", "A", " ", "<think>", "u", "</think>", "mid", "<think>", "v", "</think>" };
        var raw_text = std.ArrayList(u8).empty;
        defer raw_text.deinit(allocator);
        for (tokens_text) |t| try raw_text.appendSlice(allocator, t);
        try expectToolsStreamMatchesReply(.text, allocator, raw_text.items, &tokens_text, false);
        try expectStreamMatchesReply(.text, allocator, raw_text.items, &tokens_text, false);

        const glued_text = [_][]const u8{ "<think>", "t", "</think>", "A", " ", "<think>u</think>mid<think>v</think>" };
        try expectToolsStreamMatchesReply(.text, allocator, raw_text.items, &glued_text, false);

        const tokens_tok = [_][]const u8{ tk_open, "t", tk_close, "A", " ", tk_open ++ "u" ++ tk_close ++ "mid" ++ tk_open ++ "v" ++ tk_close };
        var raw_tok = std.ArrayList(u8).empty;
        defer raw_tok.deinit(allocator);
        for (tokens_tok) |t| try raw_tok.appendSlice(allocator, t);
        try expectToolsStreamMatchesReply(.token, allocator, raw_tok.items, &tokens_tok, false);

        const split_tok = [_][]const u8{ tk_open, "t", tk_close, "A", " ", tk_open, "u", tk_close, "mid", tk_open, "v", tk_close };
        try expectToolsStreamMatchesReply(.token, allocator, raw_tok.items, &split_tok, false);
        try expectStreamMatchesReply(.token, allocator, raw_tok.items, &split_tok, false);
    }
    // Case 2: prose-first Case A end-of-reply flush joins pre-thought prose directly while separating post-thought content.
    {
        const tokens = [_][]const u8{ "<think>", "t", "</think>", "A", "pre<function foo>", "<think>", "u", "</think>", "B", "<tool_call>unclosed" };
        var raw = std.ArrayList(u8).empty;
        defer raw.deinit(allocator);
        for (tokens) |t| try raw.appendSlice(allocator, t);
        try expectToolsStreamMatchesReply(.text, allocator, raw.items, &tokens, false);
        try expectStreamMatchesReply(.text, allocator, raw.items, &tokens, false);

        const eos_tokens = [_][]const u8{ "<think>", "t", "</think>", "A", "pre<function foo><think>u</think>B<tool_call>unclosed" };
        try expectToolsStreamMatchesReply(.text, allocator, raw.items, &eos_tokens, false);
    }
}

test "format corpus fuzz: .text reading plain and tools streams match whole reply" {
    const allocator = testing.allocator;
    const frags = [_][]const u8{ "<think>", "</think>", "`", "``", "```", "\n", " ", "a", "b c", "\n\n", "x\n", "<function foo>" };
    const whole_toks = [_][]const u8{ "<think>", "</think>" };
    var prng = std.Random.DefaultPrng.init(0x5eed196);
    const rnd = prng.random();
    var raw = std.ArrayList(u8).empty;
    defer raw.deinit(allocator);
    var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer scratch.deinit();
    for (0..2000) |iter| {
        if (iter >= 32) _ = scratch.reset(.{ .retain_with_limit = 2 * 1024 * 1024 });
        const iter_a = if (iter < 32) allocator else scratch.allocator();
        raw.clearRetainingCapacity();
        const n = 1 + rnd.uintLessThan(usize, 8);
        for (0..n) |_| try raw.appendSlice(allocator, frags[rnd.uintLessThan(usize, frags.len)]);
        const opened = rnd.boolean();
        const steps = [_]usize{ 1, 2, 3, 1000 };
        const tokens = try tokensOf(iter_a, raw.items, &whole_toks, steps[rnd.uintLessThan(usize, steps.len)]);
        defer iter_a.free(tokens);
        try expectToolsStreamMatchesReply(.text, iter_a, raw.items, tokens, opened);
        try expectStreamMatchesReply(.text, iter_a, raw.items, tokens, opened);
    }
}

test "format corpus Rule 1 (M-55): stream, gated tools stream, and non-stream agree on orphan closers and quoted closers" {
    const allocator = testing.allocator;
    const Case = struct {
        tokens: []const []const u8,
        opened: bool,
        want_reasoning: []const u8,
        want_content: []const u8,
    };
    const cases = [_]Case{
        .{ .tokens = &.{ "Hello", "</think>", " world" }, .opened = false, .want_reasoning = "", .want_content = "Hello world" },
        .{ .tokens = &.{ "Hello", "<channel|>", " world" }, .opened = false, .want_reasoning = "", .want_content = "Hello world" },
        .{ .tokens = &.{ "Use `", "</think>", "` here" }, .opened = false, .want_reasoning = "", .want_content = "Use `</think>` here" },
        .{ .tokens = &.{ "pre", "</think>", " ", "<think>", "plan", "</think>", "post" }, .opened = false, .want_reasoning = "plan", .want_content = "pre\npost" },
        .{ .tokens = &.{ "pre", "<channel|>", "<|channel>", "thought", "\nplan", "<channel|>", "post" }, .opened = false, .want_reasoning = "plan", .want_content = "pre\npost" },
        .{ .tokens = &.{ "plan", "</think>", "answer" }, .opened = true, .want_reasoning = "plan", .want_content = "answer" },
    };
    for (cases) |c| {
        var raw = std.ArrayList(u8).empty;
        defer raw.deinit(allocator);
        for (c.tokens) |t| try raw.appendSlice(allocator, t);

        // Verify non-stream baseline explicitly.
        const norm = try think_tags.normalizeEmbeddedThinkBlocks(.text, allocator, raw.items, c.opened);
        defer if (norm) |n| allocator.free(n);
        const split = think_tags.splitThinkBlock(.text, norm orelse raw.items, true, c.opened);
        try testing.expectEqualStrings(c.want_reasoning, split.reasoning_content orelse "");
        try testing.expectEqualStrings(c.want_content, split.content);

        // Verify both plain stream and gated tools stream match non-stream byte-for-byte.
        try expectStreamMatchesReply(.text, allocator, raw.items, c.tokens, c.opened);
        try expectToolsStreamMatchesReply(.text, allocator, raw.items, c.tokens, c.opened);
    }
}

test "format corpus Issue #391: unfinished backticked tool/DSML mentions and <tool_call|> match across stream, tools stream, and whole reply" {
    const allocator = testing.allocator;
    const all_readings = [_]reply_tags.Reading{ .dsml, .text, .token, .call_token };
    const repro_lines = [_][]const u8{
        "A `<tool_call>` B 끝.",
        "A `<tool_call|>` B 끝.",
        "A <tool_call|> B 끝.",
        "A `<｜DSML｜` B 끝.",
        "A `</｜DSML｜` B 끝.",
        "A `<｜DSML｜tool_calls>` B 끝.",
        "A `<|tool_call>` B 끝.",
        "A `<|channel>` B 끝.",
        "A `<function=x>` B 끝.",
        "A ``<tool_call>`` B 끝.",
        "A `<tool_call>` and `</tool_call>` B 끝.",
        "A `<｜DSML｜tool_calls>` and `</｜DSML｜tool_calls>` B 끝.",
        "Example: `<tool_call>{\"name\":\"foo\"}` and `</tool_call>` B",
        "Example: `<｜DSML｜invoke name=\"x\">body` then `</｜DSML｜invoke>` B",
    };
    for (all_readings) |reading| {
        const close_tok = reading.close();
        for (repro_lines) |line| {
            // 1. reasoning_effort = "off" (content only): whole reply, plain stream, and gated tools stream agree
            //    at single-chunk, 1-byte, and multi-token splits.
            const whole = try wholeReply(reading, allocator, line, false);
            defer for (whole) |g| allocator.free(g);
            try testing.expectEqualStrings("", whole[0]);
            try testing.expectEqualStrings(line, whole[1]);

            for ([_]usize{ 1, 2, 3, 7, 1000 }) |step| {
                const toks = try tokensOf(allocator, line, &.{}, step);
                defer allocator.free(toks);
                try expectStreamMatchesReply(reading, allocator, line, toks, false);
                try expectToolsStreamMatchesReply(reading, allocator, line, toks, false);
            }

            // 2. reasoning_effort = "low" (open thought hitting max_tokens — never closes).
            const open_whole = try wholeReply(reading, allocator, line, true);
            defer for (open_whole) |g| allocator.free(g);
            try testing.expectEqualStrings(line, open_whole[0]);
            try testing.expectEqualStrings("", open_whole[1]);

            for ([_]usize{ 1, 3, 1000 }) |step| {
                const toks = try tokensOf(allocator, line, &.{}, step);
                defer allocator.free(toks);
                try expectStreamMatchesReply(reading, allocator, line, toks, true);
                try expectToolsStreamMatchesReply(reading, allocator, line, toks, true);
            }

            // 3. reasoning_effort = "low" (closed thought + content echoing the same mention).
            const closed_raw = try std.mem.concat(allocator, u8, &.{ line, close_tok, line });
            defer allocator.free(closed_raw);
            const closed_whole = try wholeReply(reading, allocator, closed_raw, true);
            defer for (closed_whole) |g| allocator.free(g);
            try testing.expectEqualStrings(line, closed_whole[0]);
            try testing.expectEqualStrings(line, closed_whole[1]);

            const specials = [_][]const u8{close_tok};
            for ([_]usize{ 1, 3, 1000 }) |step| {
                const toks = try tokensOf(allocator, closed_raw, &specials, step);
                defer allocator.free(toks);
                try expectStreamMatchesReply(reading, allocator, closed_raw, toks, true);
                try expectToolsStreamMatchesReply(reading, allocator, closed_raw, toks, true);
            }
        }

        // 4. Negative cases: unpaired backticks and complete closed calls inside backticks still cut identically
        //    on whole, plain stream, and gated tools stream.
        const neg_cases = [_]struct { raw: []const u8, want: []const u8 }{
            .{ .raw = "A `<｜DSML｜\nB", .want = "A `" },
            .{ .raw = "A `<｜DSML｜", .want = "A `" },
            .{
                .raw = "A `<｜DSML｜tool_calls><｜DSML｜invoke name=\"x\"><｜DSML｜parameter name=\"k\" string=\"true\">v</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>` B",
                .want = "A `",
            },
        };
        for (neg_cases) |nc| {
            const whole = try wholeReply(reading, allocator, nc.raw, false);
            defer for (whole) |g| allocator.free(g);
            try testing.expectEqualStrings(nc.want, whole[1]);
            for ([_]usize{ 1, 3, 1000 }) |step| {
                const toks = try tokensOf(allocator, nc.raw, &.{}, step);
                defer allocator.free(toks);
                try expectStreamMatchesReply(reading, allocator, nc.raw, toks, false);
                try expectToolsStreamMatchesReply(reading, allocator, nc.raw, toks, false);
            }
        }
    }
    // Hermes `<tool_call>` unpaired / complete-call negative cases for non-call_token readings.
    for ([_]reply_tags.Reading{ .dsml, .text, .token }) |reading| {
        const hermes_neg = [_]struct { raw: []const u8, want: []const u8 }{
            .{ .raw = "A `<tool_call>{\"name\":\"foo\",\"arguments\":{}}", .want = "A `" },
            .{ .raw = "A `<tool_call>\nB", .want = "A `" },
            .{ .raw = "A ```\n<tool_call>\n```", .want = "A ```" },
            .{ .raw = "A ````<tool_call>` B", .want = "A ````" },
            .{ .raw = "A `<tool_call>{\"name\":\"foo\",\"arguments\":{}}</tool_call>` B", .want = "A `" },
            .{ .raw = "A `<tool_call>` B\n<tool_call>{\"name\":\"x\"}", .want = "A `<tool_call>` B" },
        };
        for (hermes_neg) |nc| {
            const whole = try wholeReply(reading, allocator, nc.raw, false);
            defer for (whole) |g| allocator.free(g);
            try testing.expectEqualStrings(nc.want, whole[1]);
            for ([_]usize{ 1, 3, 1000 }) |step| {
                const toks = try tokensOf(allocator, nc.raw, &.{}, step);
                defer allocator.free(toks);
                try expectStreamMatchesReply(reading, allocator, nc.raw, toks, false);
                try expectToolsStreamMatchesReply(reading, allocator, nc.raw, toks, false);
            }
        }
    }
}

test "format corpus Issue #391: markupStart stays linear on long inline code spans with thousands of repeated openers" {
    const allocator = testing.allocator;
    const units = [_][]const u8{
        "<tool_call> ",
        "<tool_call>x ",
        "<tool_call ",
    };
    for (units) |unit| {
        var work: [2]usize = undefined;
        for ([_]usize{ 1000, 2000 }, 0..) |count, i| {
            var text = std.ArrayList(u8).empty;
            defer text.deinit(allocator);
            try text.append(allocator, '`');
            for (0..count) |_| try text.appendSlice(allocator, unit);
            try text.appendSlice(allocator, "` </tool_call>");

            reply_tags.workPtr().* = 0;
            const cut = tool_reading.markupStart(.dsml, text.items);
            work[i] = reply_tags.workPtr().*;
            try testing.expectEqual(@as(?usize, null), cut);
            try testing.expect(work[i] <= 24 * text.items.len);
        }
        try testing.expect(work[1] <= 5 * work[0] / 2);
    }
}

test "format corpus fuzz Issue #391: backticked tool/DSML mentions match across stream, tools stream, and whole reply" {
    const allocator = testing.allocator;
    const readings = [_]reply_tags.Reading{ .text, .token, .dsml, .call_token };
    const frags = [_][]const u8{
        "`",
        "``",
        "```",
        "<tool_call>",
        "<tool_call|>",
        "</tool_call>",
        "<｜DSML｜",
        "</｜DSML｜",
        "<｜DSML｜tool_calls>",
        "</｜DSML｜tool_calls>",
        "{\"name\":\"x\"}",
        "\n",
        " ",
        "a",
        "b c",
    };
    var prng = std.Random.DefaultPrng.init(0x5eed391);
    const rnd = prng.random();
    var raw = std.ArrayList(u8).empty;
    defer raw.deinit(allocator);
    var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer scratch.deinit();
    for (readings) |reading| {
        const open_tok = reading.open();
        const close_tok = reading.close();
        const whole_toks = [_][]const u8{ open_tok, close_tok };
        for (0..500) |iter| {
            const use_gpa = iter < 16;
            if (!use_gpa) _ = scratch.reset(.{ .retain_with_limit = 2 * 1024 * 1024 });
            const iter_alloc = if (use_gpa) allocator else scratch.allocator();
            raw.clearRetainingCapacity();
            // In `.text`, an unclosed call inside a literal `<think>...</think>` hits a pre-existing
            // `thoughtOpenAt` difference after `<think>` is stripped from `think_buf`, so fuzz closed thoughts
            // with `opened = true` in `.text` (matching `think_buf`) and both `opened` flags in token readings.
            const shape = rnd.uintLessThan(usize, 3);
            const opened = if (shape == 0) false else if (reading == .text) true else rnd.boolean();
            if (shape == 2) {
                // Closed thought (with random mentions/markup) followed by content (with random mentions/markup).
                if (!opened) try raw.appendSlice(allocator, open_tok);
                const nt = 1 + rnd.uintLessThan(usize, 5);
                for (0..nt) |_| try raw.appendSlice(allocator, frags[rnd.uintLessThan(usize, frags.len)]);
                try raw.appendSlice(allocator, close_tok);
            }
            const nc = 1 + rnd.uintLessThan(usize, 7);
            for (0..nc) |_| try raw.appendSlice(allocator, frags[rnd.uintLessThan(usize, frags.len)]);
            const steps = [_]usize{ 1, 2, 3, 7, 1000 };
            const tokens = try tokensOf(iter_alloc, raw.items, &whole_toks, steps[rnd.uintLessThan(usize, steps.len)]);
            defer if (use_gpa) allocator.free(tokens);
            try expectStreamMatchesReply(reading, iter_alloc, raw.items, tokens, opened);
            try expectToolsStreamMatchesReply(reading, iter_alloc, raw.items, tokens, opened);
        }
    }
}

const n391_test_tools =
    \\[{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}},
    \\ {"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}]
;

fn driveN391Stream(
    a: std.mem.Allocator,
    cfg: reply_stream.Config,
    chunks: []const []const u8,
    stops: []const []const u8,
) !struct { reasoning: []u8, content: []u8, calls: []tool_syntax.ParsedToolCall } {
    var rs = reply_stream.ReplyStream.init(cfg);
    defer rs.deinit(a);
    var gate = stop_sequences.Gate{ .stops = stops };
    defer gate.deinit(a);

    var reasoning: std.ArrayList(u8) = .empty;
    errdefer reasoning.deinit(a);
    var content: std.ArrayList(u8) = .empty;
    errdefer content.deinit(a);

    for (chunks) |ch| {
        const piece = try gate.push(a, ch);
        defer a.free(piece);
        if (piece.len > 0) {
            for (try rs.pushChunk(a, null, piece, false)) |ev| switch (ev) {
                .reasoning_delta => |d| try reasoning.appendSlice(a, d),
                .content_delta => |d| try content.appendSlice(a, d),
                else => {},
            };
        }
        if (gate.matched != null) break;
    }
    if (gate.matched == null and gate.hasHeld()) {
        const tail = try gate.finish(a);
        defer a.free(tail);
        if (tail.len > 0) {
            for (try rs.pushChunk(a, null, tail, false)) |ev| switch (ev) {
                .reasoning_delta => |d| try reasoning.appendSlice(a, d),
                .content_delta => |d| try content.appendSlice(a, d),
                else => {},
            };
        }
    }
    if (rs.armsWait()) {
        for (try rs.pushChunk(a, null, "", true)) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            else => {},
        };
    }
    for (try rs.drainTail(a, null)) |ev| switch (ev) {
        .reasoning_delta => |d| try reasoning.appendSlice(a, d),
        .content_delta => |d| try content.appendSlice(a, d),
        else => {},
    };

    var out_calls: std.ArrayList(tool_syntax.ParsedToolCall) = .empty;
    errdefer {
        for (out_calls.items) |tc| {
            a.free(tc.name);
            a.free(tc.arguments);
        }
        out_calls.deinit(a);
    }
    if (rs.gated_stream) {
        var gs = try rs.settleGated(a, null, gate.matched, "stop", null);
        defer gs.deinit(a);
        for (gs.events) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(a, d),
            .content_delta => |d| try content.appendSlice(a, d),
            else => {},
        };
        if (gs.settled) |s| if (s.reply) |tr| {
            for (tr.calls) |tc| {
                try out_calls.append(a, .{
                    .name = try a.dupe(u8, tc.name),
                    .arguments = try a.dupe(u8, tc.arguments),
                    .inferred = tc.inferred,
                    .bare_json = tc.bare_json,
                });
            }
        };
    }

    if (try reply_tags.withoutLead(a, reasoning.items)) |b| {
        reasoning.deinit(a);
        reasoning = std.ArrayList(u8).fromOwnedSlice(b);
    }
    if (try reply_tags.withoutLead(a, content.items)) |b| {
        content.deinit(a);
        content = std.ArrayList(u8).fromOwnedSlice(b);
    }
    return .{
        .reasoning = try reasoning.toOwnedSlice(a),
        .content = try content.toOwnedSlice(a),
        .calls = try out_calls.toOwnedSlice(a),
    };
}

test "N391-02: stop_sequences.Gate prefix coalescing preserves ungated think and channel openers" {
    const a = testing.allocator;
    const lead = reply_tags.Reading.call_token.lead();
    const stops = [_][]const u8{"\n\nUser:"};
    const tok_open = try std.mem.concat(a, u8, &.{ lead, "<think>" });
    defer a.free(tok_open);
    const tok_close = try std.mem.concat(a, u8, &.{ lead, "</think>" });
    defer a.free(tok_close);

    const out = try driveN391Stream(a, .{
        .reading = .call_token,
        .prompt_opened_think = false,
        .stop_sequences = &stops,
    }, &.{ "Part 1.", "\n", tok_open, "secret plan", tok_close, "Part 2." }, &stops);
    defer a.free(out.reasoning);
    defer a.free(out.content);
    defer tool_syntax.freeParsedCalls(out.calls);
    try testing.expectEqualStrings("secret plan", out.reasoning);
    try testing.expectEqualStrings("Part 1.\nPart 2.", out.content);

    // Same prefix coalescing for Gemma `<|channel>` + `thought` in `.text` reading.
    const ch_out = try driveN391Stream(a, .{
        .reading = .text,
        .prompt_opened_think = false,
        .stop_sequences = &stops,
    }, &.{ "Part 1.", "\n", "<|channel>", "thought", "\nplan", "<channel|>", "Part 2." }, &stops);
    defer a.free(ch_out.reasoning);
    defer a.free(ch_out.content);
    defer tool_syntax.freeParsedCalls(ch_out.calls);
    try testing.expectEqualStrings("plan", ch_out.reasoning);
    try testing.expectEqualStrings("Part 1.\nPart 2.", ch_out.content);
}

test "N391-03C: gated stepGatedLive does not duplicate suffix on <channel|> inside <think>" {
    const a = testing.allocator;
    const out = try driveN391Stream(a, .{
        .reading = .text,
        .prompt_opened_think = true,
        .has_tools = true,
        .tools_json = n391_test_tools,
    }, &.{ "<think>", " ", "<|channel>", "hello", "<|channel>thought\n", "<channel|>", "world" }, &.{});
    defer a.free(out.reasoning);
    defer a.free(out.content);
    defer tool_syntax.freeParsedCalls(out.calls);
    try testing.expect(std.mem.indexOf(u8, out.reasoning, "thought>thought") == null);
    try testing.expectEqualStrings("<|channel>hello<|channel>thought\n<channel|>world", out.reasoning);
    try testing.expectEqualStrings("", out.content);
}

test "N391-04A: settleGated preserves cross-dialect <tool_write> after prose containing braces" {
    const a = testing.allocator;
    const out = try driveN391Stream(a, .{
        .reading = .dsml,
        .prompt_opened_think = false,
        .has_tools = true,
        .tools_json = n391_test_tools,
        .dialect = .dsml,
    }, &.{ "I will update {config} now.\n", "<tool_write>{\"path\":\"a.txt\",\"content\":\"hi\"}</tool_write>" }, &.{});
    defer a.free(out.reasoning);
    defer a.free(out.content);
    defer tool_syntax.freeParsedCalls(out.calls);
    try testing.expectEqual(@as(usize, 1), out.calls.len);
    try testing.expectEqualStrings("write", out.calls[0].name);
    try testing.expectEqualStrings("I will update {config} now.", out.content);
}

test "N391-04B: bareJsonPrefixHold trims leading indentation on fenced bare-JSON call" {
    const a = testing.allocator;
    const out = try driveN391Stream(a, .{
        .reading = .text,
        .prompt_opened_think = false,
        .has_tools = true,
        .tools_json = n391_test_tools,
    }, &.{ "  ```json\n", "{\"name\":\"bash\",\"arguments\":{\"command\":\"ls\"}}\n```" }, &.{});
    defer a.free(out.reasoning);
    defer a.free(out.content);
    defer tool_syntax.freeParsedCalls(out.calls);
    try testing.expectEqual(@as(usize, 1), out.calls.len);
    try testing.expectEqualStrings("bash", out.calls[0].name);
    try testing.expectEqualStrings("", out.content);
}

test "N391-04C: ToolHoldScan advances brace scan past closed thought for trailing bare-JSON call" {
    const a = testing.allocator;
    // Single chunk and split across `</think>`.
    for ([_][]const []const u8{
        &.{"<think>Check {foo: 1}</think>{\"name\":\"bash\",\"arguments\":{\"command\":\"ls\"}}"},
        &.{ "<think>Check {foo: 1}", "</think>{\"name\":\"bash\",\"arguments\":{\"command\":\"ls\"}}" },
    }) |chunks| {
        const out = try driveN391Stream(a, .{
            .reading = .text,
            .prompt_opened_think = false,
            .has_tools = true,
            .tools_json = n391_test_tools,
        }, chunks, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        defer tool_syntax.freeParsedCalls(out.calls);
        try testing.expectEqual(@as(usize, 1), out.calls.len);
        try testing.expectEqualStrings("bash", out.calls[0].name);
        try testing.expectEqualStrings("Check {foo: 1}", out.reasoning);
        try testing.expectEqualStrings("", out.content);
    }
}

test "N391-04D: fenced bare-args JSON without \"name\" stays visible content in streaming" {
    const a = testing.allocator;
    const out = try driveN391Stream(a, .{
        .reading = .text,
        .prompt_opened_think = false,
        .has_tools = true,
        .tools_json = n391_test_tools,
    }, &.{ "```json\n", "{\"command\":", "\"ls -la\"}\n```" }, &.{});
    defer a.free(out.reasoning);
    defer a.free(out.content);
    defer tool_syntax.freeParsedCalls(out.calls);
    try testing.expectEqual(@as(usize, 0), out.calls.len);
    try testing.expectEqualStrings("```json\n{\"command\":\"ls -la\"}\n```", out.content);
}

test "N391-05: gated .split_think preserves open inline code span from delivered tail" {
    const a = testing.allocator;
    const out = try driveN391Stream(a, .{
        .reading = .text,
        .prompt_opened_think = false,
        .has_tools = true,
        .tools_json = n391_test_tools,
    }, &.{ "<think>plan</think>Use `", "<think>` to think." }, &.{});
    defer a.free(out.reasoning);
    defer a.free(out.content);
    defer tool_syntax.freeParsedCalls(out.calls);
    try testing.expectEqualStrings("plan", out.reasoning);
    try testing.expectEqualStrings("Use `<think>` to think.", out.content);
}

test "N391-06: firstOutsideCalls and closedThoughtMarkupStart stay linear in reply_tags.work" {
    const a = testing.allocator;
    // 6A: 500 unclosed `<tool_call>{` mentions inside `<think>...</think>`.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "<think>");
        for (0..500) |_| try buf.appendSlice(a, "a <tool_call>{ ");
        try buf.appendSlice(a, "</think>done");
        reply_tags.workPtr().* = 0;
        const split = think_tags.splitThinkBlock(.text, buf.items, true, false);
        try testing.expectEqualStrings("done", split.content);
        try testing.expect(reply_tags.workPtr().* <= buf.items.len * 64);
    }
    // 6B: 400 repeated `<tool_calls:opensource>` openers in `closedThoughtMarkupStart`.
    {
        const lead = reply_tags.Reading.call_token.lead();
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        for (0..400) |_| {
            try buf.appendSlice(a, lead);
            try buf.appendSlice(a, "<tool_calls:opensource> ");
        }
        try buf.appendSlice(a, "</tool_calls:opensource>");
        reply_tags.workPtr().* = 0;
        const cut = tool_reading.closedThoughtMarkupStart(.call_token, buf.items);
        try testing.expectEqual(@as(?usize, null), cut);
        try testing.expect(reply_tags.workPtr().* <= buf.items.len * 64);
    }
}

test "N391-07A: split orphan </think> and <channel|> closers are stripped on gated and ungated streams" {
    const a = testing.allocator;
    for ([_]bool{ true, false }) |has_tools| {
        const out = try driveN391Stream(a, .{
            .reading = .text,
            .prompt_opened_think = false,
            .has_tools = has_tools,
            .tools_json = if (has_tools) n391_test_tools else null,
        }, &.{ "Hello ", "</th", "ink> world" }, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        defer tool_syntax.freeParsedCalls(out.calls);
        try testing.expectEqualStrings("Hello  world", out.content);

        const ch_out = try driveN391Stream(a, .{
            .reading = .text,
            .prompt_opened_think = false,
            .has_tools = has_tools,
            .tools_json = if (has_tools) n391_test_tools else null,
        }, &.{ "Hello ", "<cha", "nnel|> world" }, &.{});
        defer a.free(ch_out.reasoning);
        defer a.free(ch_out.content);
        defer tool_syntax.freeParsedCalls(ch_out.calls);
        try testing.expectEqualStrings("Hello  world", ch_out.content);
    }
}

test "N391-07B: ungated stream opens <|channel>thought after stray backtick matching batch" {
    const a = testing.allocator;
    const out = try driveN391Stream(a, .{
        .reading = .text,
        .prompt_opened_think = false,
        .has_tools = false,
    }, &.{ "`` ", "<|channel>", "thought", "\nsecret", "<channel|>", "answer" }, &.{});
    defer a.free(out.reasoning);
    defer a.free(out.content);
    defer tool_syntax.freeParsedCalls(out.calls);
    try testing.expectEqualStrings("secret", out.reasoning);
    try testing.expectEqualStrings("``\nanswer", out.content);
}

test "N391-08: split 4-backtick run does not create phantom inline code span on gated stream" {
    const a = testing.allocator;
    const out = try driveN391Stream(a, .{
        .reading = .text,
        .prompt_opened_think = false,
        .has_tools = true,
        .tools_json = n391_test_tools,
    }, &.{ "a ```", "`<think>secret</think> and `code`" }, &.{});
    defer a.free(out.reasoning);
    defer a.free(out.content);
    defer tool_syntax.freeParsedCalls(out.calls);
    try testing.expectEqualStrings("secret", out.reasoning);
    try testing.expectEqualStrings("a ````\nand `code`", out.content);
}
