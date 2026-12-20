//! The template oracle: every call `chat.formatChat` makes into the template engine over a corpus of requests,
//! through each served template, rendered by Python Jinja2 under transformers' chat-template rules
//! (`tests/dump_template_oracle.py`, committed as `fixtures/template_oracle.json`).
//!
//! The requests: the shapes of the template tests in `format_corpus_test.zig` and its recorded model outputs,
//! `fixtures/tool_traffic.jsonl` (every tools table and a selection of its outputs), the V4.1 encoder cases of
//! `fixtures/dsv41_template_cases.json`, and edge inputs (control bytes, U+FDD0, special-token text in every role,
//! empty and missing fields, large integers and floats). Each runs at the thinking, effort and preserve-thinking
//! settings the server sends, and the probes formatChat and the forced-call reader make are captured with them.

const std = @import("std");
const testing = std.testing;
const zig_template = @import("template/template.zig");
const chat = @import("chat.zig");
const json_text = @import("text/json_text.zig");
const arch_chat = @import("arch/chat.zig");
const tokenizer_mod = @import("text/tokenizer.zig");
const tool_calls_mod = @import("tool_calls.zig");
const format_corpus = @import("format_corpus_test.zig");
const arch_fx = @import("arch_fixtures_test.zig");

const oracle_json = @embedFile("fixtures/template_oracle.json");

const Message = chat.Message;
const ToolCall = chat.ToolCall;

/// One engine call as the fixture holds it; `id` is a hash of the inputs.
const Case = struct {
    id: []const u8,
    label: []const u8,
    template: []const u8,
    messages: []const u8,
    tools: ?[]const u8,
    extra: []const u8,
    add_generation_prompt: bool,
};

const OracleCase = struct {
    id: []const u8,
    label: []const u8,
    template: []const u8,
    messages: []const u8,
    tools: ?[]const u8,
    extra: []const u8,
    add_generation_prompt: bool,
    python: ?[]const u8,
    python_error: ?[]const u8,
};

const Oracle = struct {
    generator: []const u8,
    templates: std.json.ArrayHashMap([]const u8),
    cases: []const OracleCase,
};

/// A template as a pack serves it. `tok` null: no tokenizer of that pack on the release box, rendered unmarked.
const Served = struct { id: []const u8, config: chat.ChatConfig, tok: ?*tokenizer_mod.Tokenizer, stops: []const u32 = &.{} };

const Arm = struct { thinking: bool, effort: ?[]const u8 = null, preserve: ?bool = null };
const both_arms = [_]Arm{ .{ .thinking = true }, .{ .thinking = false } };
const on_arm = [_]Arm{.{ .thinking = true }};

const Request = struct {
    label: []const u8,
    messages: []const Message,
    tools: ?[]const u8 = null,
    instr: ?[]const u8 = null,
    continue_final: bool = false,
    arms: []const Arm = &both_arms,
    /// A request only one served template is written for: the arch's own role (the V4.1 reminder) no other gate admits.
    only: ?[]const u8 = null,
};

/// A template text the capture names: a served one, or its arch-adapted copy (`+late_system`).
const Known = struct { id: []const u8, text: []const u8 };

const Capture = struct {
    arena: std.mem.Allocator,
    known: []const Known,
    label: []const u8 = "",
    cases: std.ArrayList(Case) = .empty,
    seen: std.StringHashMapUnmanaged(void) = .empty,
    failure: ?anyerror = null,

    fn see(ctx: *anyopaque, call: chat.EngineCall) void {
        const self: *Capture = @ptrCast(@alignCast(ctx));
        self.record(call) catch |e| {
            self.failure = e;
        };
    }

    fn record(self: *Capture, call: chat.EngineCall) !void {
        const template = for (self.known) |k| {
            if (std.mem.eql(u8, k.text, call.template)) break k.id;
        } else return error.TemplateNotServed;
        const id = caseId(template, call.messages, call.tools, call.extra, call.add_generation_prompt);
        const gop = try self.seen.getOrPut(self.arena, try self.arena.dupe(u8, &id));
        if (gop.found_existing) return;
        try self.cases.append(self.arena, .{
            .id = gop.key_ptr.*,
            .label = self.label,
            .template = template,
            .messages = try self.arena.dupe(u8, call.messages),
            .tools = if (call.tools) |t| try self.arena.dupe(u8, t) else null,
            .extra = try self.arena.dupe(u8, call.extra),
            .add_generation_prompt = call.add_generation_prompt,
        });
    }
};

fn caseId(template: []const u8, messages: []const u8, tools: ?[]const u8, extra: []const u8, add_generation_prompt: bool) [24]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for ([_][]const u8{ template, messages, tools orelse "\x01", extra, if (add_generation_prompt) "1" else "0" }) |part| {
        h.update(part);
        h.update("\x00");
    }
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return std.fmt.bytesToHex(digest[0..12].*, .lower);
}

fn testTokenizer(a: std.mem.Allocator, arena: std.mem.Allocator, pack: []const u8) !struct { tok: *tokenizer_mod.Tokenizer, stops: []const u32 } {
    const pt = try tokenizer_mod.packTokenizerForTests(a, arena, pack);
    const tok = try arena.create(tokenizer_mod.Tokenizer);
    tok.* = pt.tok;
    return .{ .tok = tok, .stops = pt.stops };
}

/// The four templates with the bos/eos their packs' tokenizer_config.json carries (DeepSeek's are objects, read as
/// none). A template whose serving arch is not in the build is left out: its arch adapts or pins it.
fn servedTemplates(a: std.mem.Allocator, arena: std.mem.Allocator, toks: *std.ArrayList(*tokenizer_mod.Tokenizer)) ![]Served {
    var out = std.ArrayList(Served).empty;
    if (arch_fx.qwen_template) |qwen| {
        const pt = try testTokenizer(a, arena, "qwen38_flash_next");
        try toks.append(arena, pt.tok);
        try out.append(arena, .{ .id = "qwen38_flash_next", .tok = pt.tok, .stops = pt.stops, .config = .{ .chat_template = qwen, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a, .model_type = arch_fx.qwen_model_type } });
    }
    {
        const pt = try testTokenizer(a, arena, "glm53");
        try toks.append(arena, pt.tok);
        try out.append(arena, .{ .id = "glm53", .tok = pt.tok, .stops = pt.stops, .config = .{ .chat_template = @embedFile("fixtures/glm53_chat_template.jinja"), .bos_token = null, .eos_token = "<|endoftext|>", .add_bos_token = false, .allocator = a } });
    }
    try out.append(arena, .{ .id = "mimo_v26", .tok = null, .config = .{ .chat_template = @embedFile("fixtures/mimo_v26_chat_template.jinja"), .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a } });
    if (arch_chat.pinOf("deepseek_v41")) |pin| {
        const pt = try testTokenizer(a, arena, "dsv41");
        try toks.append(arena, pt.tok);
        try out.append(arena, .{ .id = "dsv41", .tok = pt.tok, .stops = pt.stops, .config = .{ .chat_template = pin.template, .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a, .image_placeholder = pin.image_placeholder, .model_type = "deepseek_v41" } });
    }
    return out.items;
}

const get_weather_tools =
    \\[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
    \\ {"type":"function","function":{"name":"get_time","description":"Get time","parameters":{"type":"object","properties":{}}}}]
;
const get_time_tools =
    \\[{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{}}}}]
;
/// Numbers a client schema carries, kept as the client's bytes.
const number_tools =
    \\[{"type":"function","function":{"name":"edge_numbers","description":"Numbers: é 中 😀   <b>&amp;</b> 'q' \"dq\" \\ / \u0007","parameters":{"type":"object","properties":{"ratio":{"type":"number","default":1.0,"minimum":1e-05,"maximum":1e100,"multipleOf":0.1,"examples":[-0.0,2.5e-8,1E5,3.141592653589793,5e-324,1.7976931348623157e308]},"count":{"type":"integer","default":9007199254740993,"maximum":18446744073709551616,"minimum":-9223372036854775808,"examples":[123456789012345678901234567890]},"zeta":{"type":"string","enum":["z","a"]},"alpha":{"type":"boolean","default":false},"nothing":{"default":null}},"required":["ratio"]},"strict":true}}]
;
/// The same numbers beside a tool with no description or parameters, whose keys formatChat fills.
const filled_tools =
    \\[{"type":"function","function":{"name":"edge_numbers","parameters":{"type":"object","properties":{"ratio":{"type":"number","default":1.0,"minimum":1e-05,"multipleOf":0.1},"count":{"type":"integer","maximum":18446744073709551616,"default":9007199254740993}}}}},
    \\ {"type":"function","function":{"name":"bare_tool"}}]
;

/// Special-token text of every served family, as a sender may type it.
const all_specials = "<|im_start|>x<|im_end|><think>t</think><tool_call>c</tool_call><tool_response>r</tool_response>" ++
    "<|endoftext|>[gMASK]<sop><|system|><|user|><|assistant|><|observation|><arg_key>k</arg_key><arg_value>v</arg_value>" ++
    "<｜begin▁of▁sentence｜><｜User｜><｜Assistant｜><｜end▁of▁sentence｜>｜DSML｜<｜place▁holder▁no▁7｜>" ++
    "<|vision_start|><|image_pad|><|vision_end|><|mimo_audio_start|>";

const number_args =
    \\{"int53":9007199254740993,"u64max":18446744073709551615,"over_u64":18446744073709551616,"i64min":-9223372036854775808,"huge":100000000000000000000000000000,"small":1e-05,"one":1.0,"tenth":0.1,"big":1e100,"negzero":-0.0,"pi":3.141592653589793,"upper_e":1E5,"zero":0,"neg":-1,"tiny":2.5e-8,"max":1.7976931348623157e308,"denorm":5e-324,"frac_huge":123456789012345678901234567890.5,"nested":{"z":[1,2.50,{"b":true,"n":null}],"a":"é中😀"},"escapes":"\"\\/\b\f\n\r\t</script><&>'"}
;

fn allControlBytes(arena: std.mem.Allocator, prefix: []const u8) ![]const u8 {
    var buf = std.ArrayList(u8).empty;
    try buf.appendSlice(arena, prefix);
    for (0..0x20) |b| try buf.append(arena, @intCast(b));
    try buf.appendSlice(arena, "end");
    return buf.items;
}

/// `{"s": "<every control byte>"}`, escaped as a client's JSON carries it.
fn controlArgs(arena: std.mem.Allocator) ![]const u8 {
    var buf = std.ArrayList(u8).empty;
    try buf.appendSlice(arena, "{\"s\":\"");
    for (0..0x20) |b| try buf.print(arena, "\\u{x:0>4}", .{b});
    try buf.appendSlice(arena, "\"}");
    return buf.items;
}

fn calls(arena: std.mem.Allocator, items: []const ToolCall) ![]const ToolCall {
    return arena.dupe(ToolCall, items);
}

fn msgs(arena: std.mem.Allocator, items: []const Message) ![]const Message {
    return arena.dupe(Message, items);
}

/// The template shapes `format_corpus_test.zig` renders, one request per shape (the test named beside it).
fn formatCorpusShapes(arena: std.mem.Allocator, out: *std.ArrayList(Request)) !void {
    const img = try arena.dupe(chat.ImageData, &.{.{ .pixels = "", .width = 1, .height = 1 }});
    const img2 = try arena.dupe(chat.ImageData, &.{ .{ .pixels = "", .width = 1, .height = 1 }, .{ .pixels = "", .width = 1, .height = 1 } });
    const vid = try arena.dupe(chat.VideoData, &.{.{ .pixels = "", .grid_t = 1, .grid_h = 1, .grid_w = 1 }});
    const one = try calls(arena, &.{.{ .id = "call_1", .name = "get_weather", .arguments = "{\"city\":\"Paris\",\"nested\":{\"a\":[1,{\"b\":true}]}}" }});
    const two = try calls(arena, &.{ .{ .id = "call_1", .name = "get_weather", .arguments = "{\"city\":\"Paris\"}" }, .{ .id = "call_2", .name = "get_time", .arguments = "{}" } });
    const shot = try calls(arena, &.{.{ .id = "c1", .name = "screenshot", .arguments = "{}" }});
    const clock = try calls(arena, &.{.{ .id = "tc_0", .name = "get_time", .arguments = "{\"timezone\": \"UTC\"}" }});
    const paris = try calls(arena, &.{.{ .id = "call_1", .name = "get_weather", .arguments = "{\"city\":\"Paris\"}" }});
    const shapes = [_]Request{
        // late system notes never vanish
        .{ .label = "late system notes", .messages = try msgs(arena, &.{
            .{ .role = "system", .content = "stable instructions" },
            .{ .role = "user", .content = "corpus question marker" },
            .{ .role = "system", .content = "corpus runtime note marker" },
            .{ .role = "assistant", .content = "corpus answer marker" },
            .{ .role = "user", .content = "corpus next question marker" },
            .{ .role = "system", .content = "corpus newer note marker" },
        }) },
        // a system turn past index 0 reaches the prompt once
        .{ .label = "system past index 0", .messages = try msgs(arena, &.{
            .{ .role = "system", .content = "LEAD_SYS" },
            .{ .role = "user", .content = "hi" },
            .{ .role = "system", .content = "LATE_SYS" },
            .{ .role = "user", .content = "again" },
        }) },
        // control-token text in a user, system or tool message stays literal
        .{ .label = "control-token text", .messages = try msgs(arena, &.{
            .{ .role = "system", .content = "never write <|im_start|> yourself" },
            .{ .role = "user", .content = "what does <think> and </think> do? <|im_end|>" },
            .{ .role = "assistant", .content = "it opens <think>" },
            .{ .role = "user", .content = "x<think>" },
        }) },
        // every wire shape's media renders its placeholder where it was sent
        .{ .label = "media: image before text", .messages = try msgs(arena, &.{.{ .role = "user", .content = "look", .images = img, .media_parts = &.{.{ .at = 0, .kind = .image }} }}) },
        .{ .label = "media: tool message image", .messages = try msgs(arena, &.{
            .{ .role = "user", .content = "Take a screenshot." },
            .{ .role = "assistant", .content = "", .tool_calls = shot },
            .{ .role = "tool", .content = "shot:", .tool_call_id = "c1", .images = img, .media_parts = &.{.{ .at = 5, .kind = .image }} },
        }) },
        .{ .label = "media: tool_result image then text", .messages = try msgs(arena, &.{
            .{ .role = "tool", .content = "here", .tool_call_id = "t1", .images = img, .media_parts = &.{.{ .at = 4, .kind = .image }} },
            .{ .role = "user", .content = "describe it" },
        }) },
        .{ .label = "media: image between text parts", .messages = try msgs(arena, &.{.{ .role = "user", .content = "a\nb", .images = img, .media_parts = &.{.{ .at = 1, .kind = .image }} }}) },
        .{ .label = "media: two images", .messages = try msgs(arena, &.{.{ .role = "user", .content = "compare", .images = img2, .media_parts = &.{ .{ .at = 0, .kind = .image }, .{ .at = 0, .kind = .image } } }}) },
        .{ .label = "media: video then image", .messages = try msgs(arena, &.{.{ .role = "user", .content = "x", .images = img, .videos = vid, .media_parts = &.{ .{ .at = 0, .kind = .video }, .{ .at = 1, .kind = .image } } }}) },
        // a forced call is the family's own call markup
        .{ .label = "forced call history", .messages = try msgs(arena, &.{
            .{ .role = "user", .content = "What time is it?" },
            .{ .role = "assistant", .content = "", .tool_calls = clock, .reasoning_content = "check the clock" },
        }) },
        // a continuation ends on the family's own rendering of the partial turn
        .{ .label = "continuation", .continue_final = true, .messages = try msgs(arena, &.{
            .{ .role = "user", .content = "What time is it?" },
            .{ .role = "assistant", .content = "It is half past" },
        }) },
        .{ .label = "continuation history", .messages = try msgs(arena, &.{
            .{ .role = "user", .content = "What time is it?" },
            .{ .role = "assistant", .content = "It is half past" },
        }) },
        // GLM-5.3 gives a reasoning-less assistant turn an empty think
        .{ .label = "reasoning-less assistant turn", .messages = try msgs(arena, &.{
            .{ .role = "user", .content = "Weather?" },
            .{ .role = "assistant", .content = "", .tool_calls = paris, .reasoning_content = "EARLIER_THOUGHT" },
            .{ .role = "tool", .content = "Sunny", .tool_call_id = "call_1" },
            .{ .role = "assistant", .content = "final answer" },
            .{ .role = "user", .content = "Thanks" },
        }) },
        // a conversation with no user turn is refused by name
        .{ .label = "no user turn: system only", .messages = try msgs(arena, &.{.{ .role = "system", .content = "You are terse." }}) },
        .{ .label = "no user turn: assistant only", .messages = try msgs(arena, &.{.{ .role = "assistant", .content = "hi" }}) },
        .{ .label = "no user turn: system then user", .messages = try msgs(arena, &.{ .{ .role = "system", .content = "You are terse." }, .{ .role = "user", .content = "hi" } }) },
    };
    try out.appendSlice(arena, &shapes);

    // a forced tool_choice reaches the prompt once
    for ([_]tool_calls_mod.ToolChoice{ .required, .{ .named = "get_time" } }) |choice| {
        const instr = (try choice.instruction(arena)).?;
        try out.append(arena, .{ .label = "forced tool_choice", .tools = get_time_tools, .instr = instr, .messages = try msgs(arena, &.{.{ .role = "user", .content = "What time is it?" }}) });
    }
    // a string value parses back byte-exact from each family's own call rendering
    for ([_][]const u8{ "plain", "last line\n", "\nafter a blank line", "two blank lines\n\n", "  indented\n", "\n" }) |value| {
        const args = try std.json.Stringify.valueAlloc(arena, .{ .path = "a.txt", .content = value }, .{});
        try out.append(arena, .{ .label = "string value round trip", .arms = &on_arm, .messages = try msgs(arena, &.{
            .{ .role = "user", .content = "Write it." },
            .{ .role = "assistant", .content = "", .tool_calls = try calls(arena, &.{.{ .id = "tc_0", .name = "write_file", .arguments = args }}), .reasoning_content = "r" },
        }) });
    }
    // a history call whose arguments are not an object still renders its own template
    for ([_][]const u8{ "", "null", "[]", "[1,2]", "5", "\"text\"", "not json", "{\"a\":" }) |args| {
        try out.append(arena, .{ .label = "history call arguments not an object", .arms = &on_arm, .messages = try msgs(arena, &.{
            .{ .role = "user", .content = "Weather?" },
            .{ .role = "assistant", .content = "", .tool_calls = try calls(arena, &.{.{ .id = "call_1", .name = "get_weather", .arguments = args }}), .reasoning_content = "r" },
            .{ .role = "tool", .content = "Sunny", .tool_call_id = "call_1" },
        }) });
    }
    // tool traffic renders through every served template
    const traffic_shapes = [_]struct { label: []const u8, messages: []const Message }{
        .{ .label = "tool round trip", .messages = try msgs(arena, &.{
            .{ .role = "system", .content = "Be brief." },
            .{ .role = "user", .content = "Weather?" },
            .{ .role = "assistant", .content = "", .tool_calls = one, .reasoning_content = "r" },
            .{ .role = "tool", .content = "Sunny, 21C", .tool_call_id = "call_1" },
        }) },
        .{ .label = "tool result then a new user turn", .messages = try msgs(arena, &.{
            .{ .role = "user", .content = "Weather?" },
            .{ .role = "assistant", .content = "", .tool_calls = one, .reasoning_content = "r" },
            .{ .role = "tool", .content = "Sunny", .tool_call_id = "call_1" },
            .{ .role = "assistant", .content = "It is sunny.", .reasoning_content = "done" },
            .{ .role = "user", .content = "And tomorrow?" },
        }) },
        .{ .label = "parallel results, reversed", .messages = try msgs(arena, &.{
            .{ .role = "user", .content = "Both?" },
            .{ .role = "assistant", .content = "", .tool_calls = two, .reasoning_content = "r" },
            .{ .role = "tool", .content = "12:00", .tool_call_id = "call_2" },
            .{ .role = "tool", .content = "Sunny", .tool_call_id = "call_1" },
        }) },
        .{ .label = "tool result without an id, special characters", .messages = try msgs(arena, &.{
            .{ .role = "user", .content = "Weather?" },
            .{ .role = "assistant", .content = "Checking.", .tool_calls = one },
            .{ .role = "tool", .content = "Soleil \"\xe2\x98\x80\" <b>&</b>\nline2\t\xe4\xb8\xad" },
        }) },
        .{ .label = "empty tool result", .messages = try msgs(arena, &.{
            .{ .role = "user", .content = "Weather?" },
            .{ .role = "assistant", .content = "", .tool_calls = one, .reasoning_content = "r" },
            .{ .role = "tool", .content = "", .tool_call_id = "call_1" },
        }) },
        .{ .label = "image turn then a tool round", .messages = try msgs(arena, &.{
            .{ .role = "user", .content = "Look: ", .images = img, .media_parts = &.{.{ .at = 6, .kind = .image }} },
            .{ .role = "assistant", .content = "", .tool_calls = one, .reasoning_content = "r" },
            .{ .role = "tool", .content = "Sunny", .tool_call_id = "call_1" },
        }) },
        .{ .label = "video turn", .messages = try msgs(arena, &.{.{ .role = "user", .content = "Watch: ", .videos = vid, .media_parts = &.{.{ .at = 7, .kind = .video }} }}) },
    };
    const effort_arms = [_]Arm{ .{ .thinking = true }, .{ .thinking = false }, .{ .thinking = true, .effort = "low" }, .{ .thinking = false, .effort = "low" } };
    for (traffic_shapes) |s| for ([_]?[]const u8{ null, get_weather_tools }) |tools| {
        try out.append(arena, .{ .label = s.label, .messages = s.messages, .tools = tools, .arms = &effort_arms });
    };
}

/// The recorded model outputs of the format corpus, as the assistant turns of a history, eight to a conversation,
/// and the hostile tool results its round-trip test sends back.
fn recordedOutputs(arena: std.mem.Allocator, out: *std.ArrayList(Request)) !void {
    var raws = std.ArrayList([]const u8).empty;
    for (format_corpus.corpus) |e| try raws.append(arena, e.raw);
    for (format_corpus.dialects) |d| try raws.append(arena, d.raw);
    try historiesOf(arena, out, "format corpus output", raws.items, 8);

    const bash = try calls(arena, &.{.{ .id = "tc_0", .name = "bash", .arguments = "{\"command\": \"npx sv create .\"}" }});
    for ([_][]const u8{
        "\x1b[?25l\u{2502}\n\u{25c6}  Which template would you like?\n\u{2502}  \u{25cf} SvelteKit minimal",
        try allControlBytes(arena, ""),
        "\xff\xfe\x80 binary",
    }) |result| {
        try out.append(arena, .{ .label = "hostile tool result", .arms = &on_arm, .messages = try msgs(arena, &.{
            .{ .role = "user", .content = "make me a sveltekit app" },
            .{ .role = "assistant", .content = format_corpus.corpus[0].raw, .tool_calls = bash },
            .{ .role = "tool", .content = result, .tool_call_id = "tc_0" },
        }) });
    }
}

fn historiesOf(arena: std.mem.Allocator, out: *std.ArrayList(Request), label: []const u8, raws: []const []const u8, per: usize) !void {
    var i: usize = 0;
    while (i < raws.len) : (i += per) {
        const group = raws[i..@min(raws.len, i + per)];
        var history = std.ArrayList(Message).empty;
        for (group) |raw| {
            try history.append(arena, .{ .role = "user", .content = "Go on." });
            try history.append(arena, .{ .role = "assistant", .content = raw });
        }
        try history.append(arena, .{ .role = "user", .content = "Next." });
        try out.append(arena, .{ .label = try std.fmt.allocPrint(arena, "{s} {d}..{d}", .{ label, i, i + group.len }), .messages = history.items, .arms = &on_arm });
    }
}

/// Every tools table of the traffic fixture in one short turn; of its model outputs, every one carrying a think tag,
/// a served family's turn-marker text or a control byte, and the first of each other kind per model (tool-call
/// markup or not, `<|` markup or not, ASCII or not).
fn toolTraffic(arena: std.mem.Allocator, out: *std.ArrayList(Request)) !void {
    const greet = try msgs(arena, &.{ .{ .role = "system", .content = "Be brief." }, .{ .role = "user", .content = "Weather?" } });
    var kinds_seen = std.StringHashMapUnmanaged(void).empty;
    var raws = std.ArrayList([]const u8).empty;
    var lines = std.mem.splitScalar(u8, @embedFile("fixtures/tool_traffic.jsonl"), '\n');
    while (lines.next()) |line| {
        if (std.mem.trim(u8, line, " \t\r").len == 0) continue;
        const rec = (try std.json.parseFromSliceLeaky(std.json.Value, arena, line, .{})).object;
        const raw = if (rec.get("raw")) |r| r.string else {
            const tools = try std.json.Stringify.valueAlloc(arena, rec.get("tools").?, .{});
            try out.append(arena, .{ .label = try std.fmt.allocPrint(arena, "tool traffic tools {s}", .{rec.get("tools_id").?.string}), .messages = greet, .tools = tools, .arms = &on_arm });
            continue;
        };
        const has = struct {
            fn has(text: []const u8, needle: []const u8) bool {
                return std.mem.indexOf(u8, text, needle) != null;
            }
        }.has;
        const rare = has(raw, "<think>") or has(raw, "</think>") or has(raw, "<|im_") or has(raw, "<|endoftext|>") or
            has(raw, "<\u{ff5c}") or for (raw) |c| {
            if (c < 0x20 and c != '\n' and c != '\t') break true;
        } else false;
        if (!rare) {
            const non_ascii = for (raw) |c| {
                if (c >= 0x80) break true;
            } else false;
            const model = if (rec.get("model")) |m| m.string else "";
            const kind = try std.fmt.allocPrint(arena, "{s}|{}|{}|{}", .{ model, has(raw, "<tool_call"), has(raw, "<|"), non_ascii });
            if ((try kinds_seen.getOrPut(arena, kind)).found_existing) continue;
        }
        try raws.append(arena, raw);
    }
    try historiesOf(arena, out, "tool traffic output", raws.items, 6);
}

/// The V4.1 encoder cases, each at its own thinking mode and effort.
fn dsv41Cases(arena: std.mem.Allocator, out: *std.ArrayList(Request)) !void {
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, arena, @embedFile("fixtures/dsv41_template_cases.json"), .{});
    for (doc.array.items) |case| {
        const o = case.object;
        var history = std.ArrayList(Message).empty;
        for (o.get("messages").?.array.items) |mv| {
            const m = mv.object;
            var tcs: ?[]const ToolCall = null;
            if (m.get("tool_calls")) |list| {
                var built = std.ArrayList(ToolCall).empty;
                for (list.array.items) |tv| {
                    const f = tv.object.get("function").?.object;
                    const args = f.get("arguments").?;
                    try built.append(arena, .{
                        .id = if (tv.object.get("id")) |id| id.string else "",
                        .name = f.get("name").?.string,
                        .arguments = if (args == .string) args.string else try std.json.Stringify.valueAlloc(arena, args, .{}),
                    });
                }
                tcs = built.items;
            }
            try history.append(arena, .{
                .role = m.get("role").?.string,
                .content = if (m.get("content")) |c| (if (c == .string) c.string else "") else "",
                .tool_calls = tcs,
                .tool_call_id = if (m.get("tool_call_id")) |t| t.string else null,
                .reasoning_content = if (m.get("reasoning_content")) |r| r.string else null,
                .task = if (m.get("task")) |t| (if (t == .string) t.string else null) else null,
            });
        }
        const effort = o.get("reasoning_effort").?;
        const arm = try arena.dupe(Arm, &.{.{
            .thinking = std.mem.eql(u8, o.get("thinking_mode").?.string, "thinking"),
            .effort = if (effort == .string) effort.string else try std.fmt.allocPrint(arena, "{d}", .{effort.integer}),
        }});
        // A reminder turn and a quick instruction are shapes only the arch that declares them renders: every other
        // served template refuses the role or the field, by name. The rest of the encoder's cases are ordinary
        // conversation, and cross-check every served template as they always did.
        const own_shape = for (history.items) |m| {
            if (std.mem.eql(u8, m.role, "latest_reminder") or m.task != null) break true;
        } else false;
        try out.append(arena, .{
            .label = try std.fmt.allocPrint(arena, "dsv41 case {s}", .{o.get("label").?.string}),
            .messages = history.items,
            .tools = if (o.get("tools").? == .null) null else try std.json.Stringify.valueAlloc(arena, o.get("tools").?, .{}),
            .arms = arm,
            .only = if (own_shape) "dsv41" else null,
        });
    }
}

fn edgeInputs(arena: std.mem.Allocator, out: *std.ArrayList(Request)) !void {
    const ctrl = try allControlBytes(arena, "ctrl:");
    const ctrl_call = try calls(arena, &.{.{ .id = "call_\x01", .name = "get_weather", .arguments = try controlArgs(arena) }});
    const special_call = try calls(arena, &.{.{ .id = "call_s", .name = "get_weather", .arguments = try std.json.Stringify.valueAlloc(arena, .{ .city = all_specials }, .{}) }});
    const number_call = try calls(arena, &.{.{ .id = "call_n", .name = "edge_numbers", .arguments = number_args }});
    const no_id_call = try calls(arena, &.{.{ .id = "", .name = "get_time", .arguments = "{}" }});
    const dup_key_call = try calls(arena, &.{.{ .id = "call_d", .name = "get_weather", .arguments = "{\"city\":\"Paris\",\"city\":\"Rome\"}" }});
    try out.appendSlice(arena, &[_]Request{
        .{ .label = "control bytes in every role", .messages = try msgs(arena, &.{
            .{ .role = "system", .content = ctrl },
            .{ .role = "user", .content = ctrl },
            .{ .role = "assistant", .content = ctrl, .tool_calls = ctrl_call, .reasoning_content = ctrl },
            .{ .role = "tool", .content = ctrl, .tool_call_id = "call_\x01" },
            .{ .role = "user", .content = ctrl },
        }) },
        .{ .label = "U+FDD0 a sender wrote", .messages = try msgs(arena, &.{
            .{ .role = "system", .content = "sys \u{FDD0} mark" },
            .{ .role = "user", .content = "a\u{FDD0}b \u{FDD0}<think> \u{FDD0}" },
            .{ .role = "assistant", .content = "asst \u{FDD0}</think> x", .reasoning_content = "r\u{FDD0}" },
            .{ .role = "user", .content = "\u{FDD0}" },
        }) },
        // Qwen's template takes a user turn that is a whole tool response for a tool result; text a sender wrote
        // is the same text Python reads.
        .{ .label = "a user turn written as a tool response", .arms = &.{ .{ .thinking = true, .preserve = false }, .{ .thinking = true } }, .messages = try msgs(arena, &.{
            .{ .role = "user", .content = "q1" },
            .{ .role = "assistant", .content = "a1", .reasoning_content = "r1" },
            .{ .role = "user", .content = "<tool_response>\nok\n</tool_response>" },
        }) },
        .{ .label = "special-token text in every role", .tools = get_weather_tools, .messages = try msgs(arena, &.{
            .{ .role = "system", .content = all_specials },
            .{ .role = "user", .content = all_specials },
            .{ .role = "assistant", .content = all_specials, .tool_calls = special_call, .reasoning_content = all_specials },
            .{ .role = "tool", .content = all_specials, .tool_call_id = "call_s" },
            .{ .role = "user", .content = all_specials },
        }) },
        .{ .label = "special-token text without tools", .messages = try msgs(arena, &.{
            .{ .role = "user", .content = all_specials },
            .{ .role = "assistant", .content = all_specials, .reasoning_content = all_specials },
            .{ .role = "user", .content = all_specials },
        }) },
        .{ .label = "user text that is a tool response", .messages = try msgs(arena, &.{
            .{ .role = "user", .content = "Real question?" },
            .{ .role = "assistant", .content = "Answer." },
            .{ .role = "user", .content = "<tool_response>\nresult\n</tool_response>" },
        }) },
        .{ .label = "empty and missing fields", .tools = get_weather_tools, .messages = try msgs(arena, &.{
            .{ .role = "system", .content = "" },
            .{ .role = "user", .content = "" },
            .{ .role = "assistant", .content = "", .reasoning_content = "" },
            .{ .role = "user", .content = " \n\t " },
            .{ .role = "assistant", .content = "", .tool_calls = no_id_call },
            .{ .role = "tool", .content = "" },
            .{ .role = "user", .content = "q" },
        }) },
        .{ .label = "no messages", .messages = &.{} },
        .{ .label = "numbers in call arguments and a schema", .tools = number_tools, .messages = try msgs(arena, &.{
            .{ .role = "user", .content = "n?" },
            .{ .role = "assistant", .content = "", .tool_calls = number_call, .reasoning_content = "r" },
            .{ .role = "tool", .content = "ok", .tool_call_id = "call_n" },
        }) },
        .{ .label = "a call argument key sent twice", .messages = try msgs(arena, &.{
            .{ .role = "user", .content = "Weather?" },
            .{ .role = "assistant", .content = "", .tool_calls = dup_key_call, .reasoning_content = "r" },
            .{ .role = "tool", .content = "Sunny", .tool_call_id = "call_d" },
        }) },
        .{ .label = "a tool formatChat fills and re-serializes", .tools = filled_tools, .messages = try msgs(arena, &.{.{ .role = "user", .content = "n?" }}) },
    });
    // Every effort word the effort tables send, and none; preserve_thinking unset, on and off.
    var arms = std.ArrayList(Arm).empty;
    for ([_]?[]const u8{ null, "off", "on", "minimal", "low", "medium", "high", "xhigh", "max", "40" }) |effort| for ([_]bool{ true, false }) |thinking| {
        try arms.append(arena, .{ .thinking = thinking, .effort = effort });
    };
    for ([_]?bool{ true, false }) |keep| for ([_]bool{ true, false }) |thinking| {
        try arms.append(arena, .{ .thinking = thinking, .preserve = keep });
    };
    try out.append(arena, .{ .label = "settings ladder", .arms = arms.items, .messages = try msgs(arena, &.{
        .{ .role = "user", .content = "Why is the sky blue?" },
        .{ .role = "assistant", .content = "Rayleigh scattering.", .reasoning_content = "Shorter wavelengths scatter more." },
        .{ .role = "user", .content = "And sunsets?" },
    }) });
}

fn corpusRequests(arena: std.mem.Allocator) ![]const Request {
    var out = std.ArrayList(Request).empty;
    try formatCorpusShapes(arena, &out);
    try recordedOutputs(arena, &out);
    try toolTraffic(arena, &out);
    try dsv41Cases(arena, &out);
    try edgeInputs(arena, &out);
    return out.items;
}

/// Runs every request through every served template as the server does, `capture` watching the engine.
fn runCorpus(a: std.mem.Allocator, arena: std.mem.Allocator, capture: *Capture, served: []const Served) !void {
    _ = a;
    var fast_gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .{};
    var fast_gpa_deinited = false;
    defer if (!fast_gpa_deinited) { _ = fast_gpa.deinit(); };
    const fast_a = fast_gpa.allocator();
    const requests = try corpusRequests(arena);
    chat.engine_spy = .{ .ctx = capture, .see = Capture.see };
    defer chat.engine_spy = null;
    var scratch_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer scratch_state.deinit();
    for (served) |s| {
        const saved_spy = chat.engine_spy;
        chat.engine_spy = null;
        var compiled_cfg = s.config;
        try compiled_cfg.compile();
        if (compiled_cfg.compiled) |c| c.clearProbeMemo();
        chat.engine_spy = saved_spy;
        defer compiled_cfg.dropCompiled();
        var iter_idx: usize = 0;
        for (requests) |r| for (r.arms) |arm| {
            if (r.only) |only| if (!std.mem.eql(u8, only, s.id)) continue;
            iter_idx += 1;
            const use_gpa = iter_idx <= 4 or iter_idx % 64 == 0;
            if (!use_gpa) _ = scratch_state.reset(.{ .retain_with_limit = 2 * 1024 * 1024 });
            const iter_a = if (use_gpa) fast_a else scratch_state.allocator();
            capture.label = try std.fmt.allocPrint(arena, "{s} | {s} | thinking={} effort={s} preserve={?}{s}", .{
                s.id, r.label, arm.thinking, arm.effort orelse "none", arm.preserve, if (r.continue_final) " continue" else "",
            });
            var cfg = compiled_cfg;
            cfg.preserve_thinking = arm.preserve;
            if (s.tok) |tok| {
                const ids = chat.formatChat(iter_a, tok, r.messages, &cfg, r.tools, r.instr, arm.thinking, arm.effort, r.continue_final) catch |e| switch (e) {
                    error.ChatNeedsUserTurn, error.ChatTemplateUnusable => continue,
                    else => return e,
                };
                defer if (use_gpa) fast_a.free(ids);
                // The prompt the tokenizer encodes is the rendered text, byte for byte: the spans after the think-tag
                // collapse, the thinking-off tail and the continuation cut join to what `renderChatTemplate` gives.
                const text = try chat.renderChatTemplate(iter_a, r.messages, &cfg, r.tools, r.instr, arm.thinking, arm.effort, r.continue_final);
                defer if (use_gpa) fast_a.free(text);
                const decoded = try tok.decode(iter_a, ids);
                defer if (use_gpa) fast_a.free(decoded);
                testing.expectEqualStrings(text, decoded) catch |e| {
                    std.debug.print("spans differ from the text: {s}\n", .{capture.label});
                    return e;
                };
            } else {
                const text = chat.renderChatTemplate(iter_a, r.messages, &cfg, r.tools, r.instr, arm.thinking, arm.effort, r.continue_final) catch |e| switch (e) {
                    error.ChatNeedsUserTurn, error.ChatTemplateUnusable => continue,
                    else => return e,
                };
                if (use_gpa) fast_a.free(text);
            }
            if (capture.failure) |e| return e;
        };
        capture.label = try std.fmt.allocPrint(arena, "{s} | forced-call reader", .{s.id});
        if (try chat.forcedCallText(fast_a, &s.config, "get_time")) |fc| {
            var owned = fc;
            owned.deinit(fast_a);
        }
        if (try chat.callOpener(fast_a, &s.config)) |o| fast_a.free(o);
        if (capture.failure) |e| return e;
    }
    fast_gpa_deinited = true;
    if (fast_gpa.deinit() != .ok) return error.MemoryLeakDetected;
}

const Dump = struct {
    templates: std.json.ArrayHashMap([]const u8),
    cases: []const Case,
};

test "template oracle: the corpus is every call formatChat makes into the engine over its requests" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var toks = std.ArrayList(*tokenizer_mod.Tokenizer).empty;
    defer for (toks.items) |t| tokenizer_mod.deinitTestTokenizer(t);
    const served = try servedTemplates(a, arena, &toks);

    var known = std.ArrayList(Known).empty;
    for (served) |s| try known.append(arena, .{ .id = s.id, .text = s.config.chat_template });
    if (arch_fx.qwen_template) |qwen| {
        const adapted = (try arch_chat.lateSystemTemplate(arch_fx.qwen_model_type.?, arena, qwen)) orelse return error.LateSystemAdapterDisengaged;
        try known.append(arena, .{ .id = "qwen38_flash_next+late_system", .text = adapted });
    }
    var capture = Capture{ .arena = arena, .known = known.items };
    try runCorpus(a, arena, &capture, served);

    if (std.c.getenv("SUSHI_TEMPLATE_ORACLE_DUMP")) |path| {
        var templates = std.json.ArrayHashMap([]const u8){};
        for (known.items) |k| try templates.map.put(arena, k.id, k.text);
        const text = try std.json.Stringify.valueAlloc(arena, Dump{ .templates = templates, .cases = capture.cases.items }, .{});
        const file = try std.Io.Dir.createFileAbsolute(testing.io, std.mem.span(path), .{});
        defer file.close(testing.io);
        try file.writeStreamingAll(testing.io, text);
        return;
    }

    const oracle = try std.json.parseFromSliceLeaky(Oracle, arena, oracle_json, .{});
    var by_id = std.StringHashMapUnmanaged(OracleCase).empty;
    for (oracle.cases) |c| try by_id.put(arena, c.id, c);
    var missing: usize = 0;
    for (capture.cases.items) |c| {
        const o = by_id.get(c.id) orelse {
            missing += 1;
            if (missing <= 5) std.debug.print("\nnot in the oracle fixture: {s} [{s}]\n", .{ c.id, c.label });
            continue;
        };
        try testing.expectEqualStrings(c.template, o.template);
        try testing.expectEqualStrings(c.messages, o.messages);
        try testing.expectEqualStrings(c.extra, o.extra);
        try testing.expectEqualStrings(c.tools orelse "", o.tools orelse "");
        try testing.expectEqual(c.add_generation_prompt, o.add_generation_prompt);
    }
    if (missing > 0) {
        std.debug.print("{d} engine calls are not in the oracle fixture: rerun tests/dump_template_oracle.py\n", .{missing});
        return error.OracleFixtureStale;
    }
    // Every fixture case of a template this build serves is still made.
    var unreached: usize = 0;
    for (oracle.cases) |o| {
        const served_here = for (known.items) |k| {
            if (std.mem.eql(u8, k.id, o.template)) break true;
        } else false;
        if (served_here and !capture.seen.contains(o.id)) {
            unreached += 1;
            if (unreached <= 5) std.debug.print("\noracle case no request makes: {s} [{s}]\n", .{ o.id, o.label });
        }
    }
    if (unreached > 0) return error.OracleFixtureStale;
}

test "template oracle: the Zig engine renders the corpus as Python Jinja2 does, on every case" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const oracle = try std.json.parseFromSliceLeaky(Oracle, arena, oracle_json, .{});
    try testing.expect(oracle.cases.len > 0);

    var failed: usize = 0;
    var fast_case_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer fast_case_arena.deinit();
    for (oracle.cases, 0..) |c, ci| {
        const use_gpa = ci < 16;
        var gpa_case_arena = if (use_gpa) std.heap.ArenaAllocator.init(a) else undefined;
        defer if (use_gpa) gpa_case_arena.deinit();
        if (!use_gpa) _ = fast_case_arena.reset(.{ .retain_with_limit = 2 * 1024 * 1024 });
        const case_alloc = if (use_gpa) gpa_case_arena.allocator() else fast_case_arena.allocator();
        var diag = zig_template.Diagnostic{};
        const got = zig_template.renderJson(case_alloc, .{
            .template = oracle.templates.map.get(c.template).?,
            .messages_json = c.messages,
            .tools_json = c.tools,
            .extra_json = c.extra,
            .add_generation_prompt = c.add_generation_prompt,
        }, &diag);
        const same = if (got) |text|
            c.python != null and std.mem.eql(u8, text, c.python.?)
        else |e| e == error.TemplateRaised and c.python_error != null and
            std.mem.eql(u8, c.python_error.?, try std.fmt.allocPrint(case_alloc, "TemplateError: {s}", .{diag.message()}));
        if (same) continue;
        failed += 1;
        if (failed > 5) continue;
        if (got) |text| {
            const want = c.python orelse "";
            const at = std.mem.indexOfDiff(u8, text, want) orelse 0;
            const from = at -| 60;
            std.debug.print("\n[{s}] {s}\n  zig    at {d}: {s}\n  python at {d}: {s} {?s}\n", .{
                c.id,                            c.label,
                at,                              text[from..@min(text.len, at + 120)],
                at,                              want[@min(want.len, from)..@min(want.len, at + 120)],
                c.python_error,
            });
        } else |e| std.debug.print("\n[{s}] {s}\n  zig: {s} at {d}:{d}: {s}\n  python: {?s}\n", .{ c.id, c.label, @errorName(e), diag.line, diag.column, diag.message(), c.python_error });
    }
    if (failed > 0) std.debug.print("\n{d} of {d} cases differ\n", .{ failed, oracle.cases.len });
    try testing.expectEqual(@as(usize, 0), failed);
}

const BuiltinCase = struct {
    covers: []const u8,
    label: []const u8,
    template: []const u8,
    extra: []const u8,
    python: ?[]const u8,
    python_error: ?[]const u8,
};

/// Names Python's sandbox refuses and jinja.cpp/serving stacks serve: every case of one is pinned below.
const jinja_cpp_names = [_][]const u8{ "filter fromjson", "filter strip", "method indent", "method append" };

/// Each case of `jinja_cpp_names` with its pinned render: the engine gives it.
const jinja_cpp_only = [_]struct { label: []const u8, want: []const u8 }{
    .{ .label = "filter fromjson #1", .want = "2 True None" },
    .{ .label = "filter strip #1", .want = "x|a" },
    .{ .label = "method indent #1", .want = "a\n  b\n\n  c\n|  a\n  b|a\n>\n>b" },
    .{ .label = "method append #1", .want = "2 1,2 1,2,3" },
    .{ .label = "method append #2", .want = "12[1,2,3,4]" },
};

/// A builtin case whose Zig render is not Python's, and why. Every listed case must still differ.
const builtin_differences = [_]struct { label: []const u8, why: []const u8 }{
    .{ .label = "filter lower #2", .why = "case mapping is ASCII-only, as jinja.cpp's" },
    .{ .label = "filter upper #2", .why = "case mapping is ASCII-only, as jinja.cpp's" },
    .{ .label = "filter wordcount #3", .why = "`\\w` past ASCII is approximated: symbols such as an arrow count as word characters, and Latin-1 numerics such as one half do not" },
    .{ .label = "filter string #2", .why = "repr's isprintable is approximated: an unassigned code point prints as itself, not as a \\u escape" },
    .{ .label = "operator + #2", .why = "arithmetic on an integer past 64 bits is a TemplateRuntime error, never a wrong number" },
    .{ .label = "filter int #2", .why = "an integer past 64 bits from int() is a TemplateRuntime error, never a wrong number" },
    .{ .label = "filter sort #4", .why = "a NaN sort key fails by name: the order Python gives it depends on its sort algorithm" },
    .{ .label = "operator slice #10", .why = "Jinja2 folds an all-literal slice at compile time through getitem, which makes one Python refuses undefined; the engine raises as Python does at run time" },
    .{ .label = "operator slice #11", .why = "Jinja2 folds an all-literal slice at compile time through getitem, which makes one Python refuses undefined; the engine raises as Python does at run time" },
    .{ .label = "method title #2", .why = "case mapping is ASCII-only: a non-ASCII letter does not join a word, so the letter after it starts one" },
    .{ .label = "test sameas #2", .why = "`sameas` is identity of the engine's values: equal literals are not one object as CPython's interned constants are" },
    .{ .label = "attribute #6", .why = "a number's methods (`bit_length`, `is_integer`, ...) are refused by name: no served template calls one" },
};

fn requiredBuiltinNames(arena: std.mem.Allocator) ![]const []const u8 {
    const builtins = @import("template/builtins.zig");
    const value = @import("template/value.zig");
    var names = std.ArrayList([]const u8).empty;
    inline for (.{ .{ "filter", builtins.Filter }, .{ "test", builtins.Test }, .{ "method", value.Method }, .{ "global", value.Global } }) |kind| {
        inline for (comptime std.meta.tags(kind[1])) |tag| try names.append(arena, kind[0] ++ " " ++ @tagName(tag));
    }
    for ([_][]const u8{ "index", "index0", "revindex", "revindex0", "first", "last", "length", "previtem", "nextitem" }) |f|
        try names.append(arena, try std.fmt.allocPrint(arena, "loop {s}", .{f}));
    for ([_][]const u8{ "in", "not in", "~", "==", "!=", "<", "<=", ">", ">=", "and", "or", "not", "+", "-", "*", "/", "%", "unary -", "unary +", "slice", "subscript", "if else", "literals" }) |o|
        try names.append(arena, try std.fmt.allocPrint(arena, "operator {s}", .{o}));
    for ([_][]const u8{ "if", "for", "break", "continue", "set", "set block", "macro", "call", "filter", "generation", "comment", "whitespace" }) |s|
        try names.append(arena, try std.fmt.allocPrint(arena, "statement {s}", .{s}));
    return names.items;
}

test "template builtins: every filter, test, method, global, loop field, operator and statement renders as Python Jinja2 does" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const doc = try std.json.parseFromSliceLeaky(struct { generator: []const u8, cases: []const BuiltinCase }, arena, @embedFile("fixtures/template_builtins.json"), .{});

    var uncovered: usize = 0;
    for (try requiredBuiltinNames(arena)) |name| {
        const hit = for (doc.cases) |c| {
            if (std.mem.eql(u8, c.covers, name)) break true;
        } else false;
        if (!hit) {
            uncovered += 1;
            std.debug.print("\nno builtin case covers '{s}': add one to tests/dump_template_oracle.py\n", .{name});
        }
    }

    var failed: usize = 0;
    var differ_seen: [builtin_differences.len]bool = @splat(false);
    var pinned_seen: [jinja_cpp_only.len]bool = @splat(false);
    for (doc.cases) |c| {
        var case_arena = std.heap.ArenaAllocator.init(a);
        defer case_arena.deinit();
        const ca = case_arena.allocator();
        var diag = zig_template.Diagnostic{};
        const got = zig_template.renderJson(ca, .{ .template = c.template, .messages_json = "[]", .tools_json = null, .extra_json = c.extra, .add_generation_prompt = false }, &diag);

        const pinned = for (jinja_cpp_only, 0..) |p, i| {
            if (std.mem.eql(u8, p.label, c.label)) break i;
        } else null;
        const cpp_only = for (jinja_cpp_names) |n| {
            if (std.mem.eql(u8, n, c.covers)) break true;
        } else false;
        if (pinned) |i| pinned_seen[i] = true;
        if (cpp_only and pinned == null) {
            std.debug.print("\n[{s}] covers a jinja.cpp-only name and has no pinned render\n", .{c.label});
            failed += 1;
            continue;
        }
        const want: ?[]const u8 = if (pinned) |i| jinja_cpp_only[i].want else c.python;
        const same = if (got) |text| (want != null and std.mem.eql(u8, text, want.?)) else |e| blk: {
            if (cpp_only or c.python_error == null) break :blk false;
            const perr = c.python_error.?;
            if (std.mem.startsWith(u8, perr, "TemplateError: "))
                break :blk e == error.TemplateRaised and std.mem.eql(u8, perr["TemplateError: ".len..], diag.message());
            const syntax = std.mem.startsWith(u8, perr, "TemplateSyntaxError") or std.mem.startsWith(u8, perr, "TemplateAssertionError") or
                std.mem.startsWith(u8, perr, "SyntaxError");
            break :blk e == if (syntax) error.TemplateSyntax else error.TemplateRuntime;
        };
        const listed = for (builtin_differences, 0..) |d, i| {
            if (std.mem.eql(u8, d.label, c.label)) break i;
        } else null;
        if (listed) |i| {
            differ_seen[i] = !same;
            if (!same) continue;
        } else if (same) continue;
        failed += 1;
        if (got) |text| {
            std.debug.print("\n[{s}] {s}\n  zig:    {s}\n  expect: {?s} {?s}\n", .{ c.label, if (listed != null) "is listed as a difference and renders the same now" else "", text, want, if (cpp_only) "(jinja.cpp)" else c.python_error });
        } else |e| std.debug.print("\n[{s}]\n  zig: {s} at {d}:{d}: {s}\n  expect: {?s} {?s}\n", .{ c.label, @errorName(e), diag.line, diag.column, diag.message(), want, c.python_error });
    }
    for (jinja_cpp_only, pinned_seen) |p, seen| if (!seen) {
        std.debug.print("\npinned jinja.cpp case not in the fixture: {s}\n", .{p.label});
        failed += 1;
    };
    for (builtin_differences, differ_seen) |d, seen| if (!seen) {
        std.debug.print("\nlisted builtin difference not found or renders the same: {s}\n", .{d.label});
        failed += 1;
    };
    try testing.expectEqual(@as(usize, 0), uncovered);
    try testing.expectEqual(@as(usize, 0), failed);
}

test "template oracle: a special spelled in an assistant turn is its token only if the template prints it inside a turn" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var toks = std.ArrayList(*tokenizer_mod.Tokenizer).empty;
    defer for (toks.items) |t| tokenizer_mod.deinitTestTokenizer(t);
    const served = try servedTemplates(a, arena, &toks);
    // Per pack: what an assistant turn reads as text (a stop, a special the template prints only outside a turn, or
    // a flagged one it never prints) and what stays its token (one it prints inside a turn, or an unflagged one it
    // never prints). `masked`: text the sampler never draws (the stops it does draw, to stop).
    const Rule = struct { pack: []const u8, text: []const []const u8, token: []const []const u8, masked: []const []const u8 };
    const rules = [_]Rule{
        .{
            .pack = "qwen38_flash_next",
            .text = &.{ "<|im_end|>", "<|im_start|>", "<tool_response>", "<|endoftext|>", "<|box_start|>" },
            .token = &.{ "<tool_call>", "</tool_call>", "<think>", "</think>" },
            .masked = &.{ "<|im_start|>", "<tool_response>", "<|box_start|>" },
        },
        .{
            .pack = "glm53",
            .text = &.{ "<|user|>", "<|observation|>", "<|assistant|>", "<|endoftext|>", "<|system|>", "[gMASK]", "<sop>", "<tool_response>" },
            .token = &.{ "<tool_call>", "<arg_key>", "/nothink", "<think>" },
            .masked = &.{ "<|system|>", "[gMASK]", "<sop>", "<tool_response>" },
        },
        .{
            .pack = "dsv41",
            .text = &.{ "<｜end▁of▁sentence｜>", "<｜place▁holder▁no▁7｜>", "<｜User｜>", "<｜Assistant｜>" },
            .token = &.{ "<｜tool▁calls▁begin｜>", "<think>", "</think>", "｜DSML｜" },
            .masked = &.{ "<｜place▁holder▁no▁7｜>", "<｜User｜>", "<｜Assistant｜>" },
        },
    };
    var checked: usize = 0;
    for (served) |s| {
        const rule = for (rules) |r| {
            if (std.mem.eql(u8, r.pack, s.id)) break r;
        } else continue;
        const pt = try tokenizer_mod.packTokenizerForTests(a, arena, s.id);
        const tok = try arena.create(tokenizer_mod.Tokenizer);
        tok.* = pt.tok;
        try toks.append(arena, tok);
        var cfg = s.config;
        try cfg.compile();
        defer cfg.dropCompiled();
        try tok.bindTemplate(cfg.printedFacts(), pt.stops, &.{});
        for (rule.masked) |special| try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, tok.specialTokenId(special).?) != null);
        for (rule.token) |special| try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, tok.specialTokenId(special).?) == null);
        for ([_][]const []const u8{ rule.text, rule.token }, [_]bool{ false, true }) |specials, is_token| for (specials) |special| {
            const id = tok.specialTokenId(special).?;
            for ([_][]const u8{ "assistant", "user" }) |role| {
                const with = try std.mem.concat(arena, u8, &.{ "say ", special, " now" });
                var counts: [2]usize = undefined;
                for ([_][]const u8{ "say  now", with }, &counts) |content, *n| {
                    const turn = [_]Message{
                        .{ .role = "user", .content = if (std.mem.eql(u8, role, "user")) content else "hi" },
                        .{ .role = "assistant", .content = if (std.mem.eql(u8, role, "assistant")) content else "hello" },
                        .{ .role = "user", .content = "ok" },
                    };
                    const ids = try chat.formatChat(a, tok, &turn, &cfg, null, null, true, null, false);
                    defer a.free(ids);
                    n.* = std.mem.count(u32, ids, &.{id});
                }
                const want: usize = if (is_token and std.mem.eql(u8, role, "assistant")) 1 else 0;
                testing.expectEqual(want, counts[1] - counts[0]) catch |e| {
                    std.debug.print("{s}: {s} spelled in a {s} turn\n", .{ s.id, special, role });
                    return e;
                };
                checked += 1;
            }
        };
    }
    try testing.expect(checked > 0);
}

test "template oracle: MiMo's turn opener is never sampled and its in-turn markers stay tokens" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    var cfg = chat.ChatConfig{ .chat_template = @embedFile("fixtures/mimo_v26_chat_template.jinja"), .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };
    try cfg.compile();
    defer cfg.dropCompiled();
    const im_end = tok.specialTokenId("<|im_end|>").?;
    try tok.bindTemplate(cfg.printedFacts(), &.{im_end}, &.{});
    try testing.expectEqualSlices(u32, &.{tok.specialTokenId("<|im_start|>").?}, tok.reserved_ids);
    try testing.expectEqualSlices(u32, &.{ tok.specialTokenId("<|im_start|>").?, im_end }, tok.assistant_blocked);
}

test "template oracle: a prompt encoded through the segment cache is the prompt encoded without it, from eight threads at once" {
    const a = std.heap.page_allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var toks = std.ArrayList(*tokenizer_mod.Tokenizer).empty;
    defer for (toks.items) |t| tokenizer_mod.deinitTestTokenizer(t);
    const served = try servedTemplates(a, arena, &toks);
    const requests = try corpusRequests(arena);
    const Call = struct { r: Request, arm: Arm, want: []const u32 };
    const segment_cache = @import("text/segment_cache.zig");
    const cache_stats = @import("cache_stats.zig");
    var checked: usize = 0;
    var small_budget_evictions: u64 = 0;
    for (served) |s| {
        const tok = s.tok orelse continue;
        var cfg = s.config;
        try cfg.compile();
        defer cfg.dropCompiled();
        try tok.bindTemplate(cfg.printedFacts(), s.stops, &.{});
        // A representative 32-prompt slice of the corpus, encoded without a cache.
        var prompts = std.ArrayList(Call).empty;
        const req_stride: usize = @max(1, requests.len / 20);
        const Job = struct { r: Request, arm: Arm };
        var jobs = std.ArrayList(Job).empty;
        defer jobs.deinit(arena);
        var ri: usize = 0;
        while (ri < requests.len) : (ri += req_stride) {
            const r = requests[ri];
            for (r.arms) |arm| {
                if (r.only) |only| if (!std.mem.eql(u8, only, s.id)) continue;
                try jobs.append(arena, .{ .r = r, .arm = arm });
            }
        }
        const enc_results = try arena.alloc(?[]const u32, jobs.items.len);
        @memset(enc_results, null);
        defer for (enc_results) |maybe_ids| if (maybe_ids) |ids| std.heap.page_allocator.free(ids);
        // Encode all candidate prompts in parallel across up to 8 threads.
        const EncCtx = struct {
            tok: *const tokenizer_mod.Tokenizer,
            cfg: *const chat.ChatConfig,
            jobs: []const Job,
            results: []?[]const u32,
            offset: usize,
            stride: usize,
            err: ?anyerror = null,

            fn run(ctx: *@This()) void {
                var i = ctx.offset;
                while (i < ctx.jobs.len) : (i += ctx.stride) {
                    const j = ctx.jobs[i];
                    var c2 = ctx.cfg.*;
                    c2.preserve_thinking = j.arm.preserve;
                    const ids = chat.formatChat(std.heap.page_allocator, ctx.tok, j.r.messages, &c2, j.r.tools, j.r.instr, j.arm.thinking, j.arm.effort, j.r.continue_final) catch |e| switch (e) {
                        error.ChatNeedsUserTurn, error.ChatTemplateUnusable => continue,
                        else => {
                            ctx.err = e;
                            return;
                        },
                    };
                    ctx.results[i] = ids;
                }
            }
        };
        const n_enc = @min(jobs.items.len, 8);
        if (n_enc > 0) {
            var enc_ctxs: [8]EncCtx = undefined;
            var enc_threads: [8]std.Thread = undefined;
            var enc_spawned: usize = 0;
            for (0..n_enc) |k| {
                enc_ctxs[k] = .{
                    .tok = tok,
                    .cfg = &cfg,
                    .jobs = jobs.items,
                    .results = enc_results,
                    .offset = k,
                    .stride = n_enc,
                };
                if (k + 1 == n_enc) {
                    EncCtx.run(&enc_ctxs[k]);
                    break;
                }
                enc_threads[enc_spawned] = std.Thread.spawn(.{}, EncCtx.run, .{&enc_ctxs[k]}) catch {
                    EncCtx.run(&enc_ctxs[k]);
                    continue;
                };
                enc_spawned += 1;
            }
            for (enc_threads[0..enc_spawned]) |t| t.join();
            for (enc_ctxs[0..n_enc]) |ctx| if (ctx.err) |e| return e;
        }
        for (enc_results, jobs.items) |maybe_ids, j| {
            if (prompts.items.len >= 32) break;
            const ids = maybe_ids orelse continue;
            try prompts.append(arena, .{ .r = j.r, .arm = j.arm, .want = ids });
        }
        // The default budget, and one small enough that the threads evict each other's segments.
        for ([_]usize{ segment_cache.default_budget, 64 << 10 }) |budget| {
            const evict_before = cache_stats.shared().process.snapshot().token_evictions;
            try tok.enableSegmentCache(budget);
            const Worker = struct {
                /// Every `stride`th call from `offset`.
                fn run(t: *const tokenizer_mod.Tokenizer, config: *const chat.ChatConfig, list: []const Call, offset: usize, stride: usize, ok: *bool) void {
                    var i = offset;
                    while (i < list.len) : (i += stride) {
                        const c = list[i];
                        var c2 = config.*;
                        c2.preserve_thinking = c.arm.preserve;
                        const ids = chat.formatChat(std.heap.page_allocator, t, c.r.messages, &c2, c.r.tools, c.r.instr, c.arm.thinking, c.arm.effort, c.r.continue_final) catch return;
                        defer std.heap.page_allocator.free(ids);
                        if (!std.mem.eql(u32, ids, c.want)) return;
                    }
                    ok.* = true;
                }
            };
            // Cold and warm on one thread, every prompt; then eight at once, each a quarter of the corpus, so every prompt
            // runs on two threads together and the threads share the segments of the prompts beside it.
            for (0..2) |_| {
                var ok = false;
                Worker.run(tok, &cfg, prompts.items, 0, 1, &ok);
                try testing.expect(ok);
            }
            var oks: [8]bool = @splat(false);
            var threads: [8]std.Thread = undefined;
            for (&threads, &oks, 0..) |*t, *ok, k| t.* = try std.Thread.spawn(.{}, Worker.run, .{ tok, &cfg, prompts.items, k % 4, 4, ok });
            for (threads) |t| t.join();
            for (oks) |ok| try testing.expect(ok);
            try testing.expect(tok.segment_cache.?.bytes() <= budget);
            if (budget == (64 << 10)) {
                small_budget_evictions += cache_stats.shared().process.snapshot().token_evictions - evict_before;
            }
        }
        checked += prompts.items.len;
    }
    try testing.expect(checked > 0);
    try testing.expect(small_budget_evictions > 0);
}

test "served templates: every role a request may carry reaches the prompt on every served template, never a fallback" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var toks = std.ArrayList(*tokenizer_mod.Tokenizer).empty;
    defer for (toks.items) |t| tokenizer_mod.deinitTestTokenizer(t);
    const served = try servedTemplates(a, arena_state.allocator(), &toks);
    for (served) |s| {
        var cfg = s.config;
        try cfg.compile();
        defer cfg.dropCompiled();
        for (chat.request_roles) |raw_role| {
            const call = [_]ToolCall{.{ .id = "c1", .name = "get_time", .arguments = "{}" }};
            const m = [_]Message{
                .{ .role = "user", .content = "q" },
                .{ .role = "assistant", .content = "", .tool_calls = &call },
                .{ .role = chat.canonicalRole(raw_role), .content = "FUNCRESULT", .tool_call_id = "c1" },
                .{ .role = "user", .content = "next" },
            };
            const before = chat.shared().template_fallbacks.load(.monotonic);
            const out = try chat.renderChatTemplate(a, &m, &cfg, get_time_tools, null, true, null, false);
            defer a.free(out);
            try testing.expectEqual(before, chat.shared().template_fallbacks.load(.monotonic));
            try testing.expect(std.mem.indexOf(u8, out, "FUNCRESULT") != null);
        }
    }
}

// ── Client text spelled as every special, in every field ──

const PoisonField = enum {
    system,
    user,
    tool_content,
    tool_call_id,
    tool_description,
    param_description,
    forced_name,
    effort_word,
    text_around_image,
    late_system,
    assistant_content,
    assistant_reasoning,
    assistant_arg_value,
    assistant_arg_key,
    assistant_call_name,
};

fn poisonSpecials(arena: std.mem.Allocator, tok: *const tokenizer_mod.Tokenizer, blocked_only: bool) ![]const u8 {
    var buf = std.ArrayList(u8).empty;
    var it = tok.special_tokens.iterator();
    var n: usize = 0;
    while (it.next()) |e| {
        const id = e.value_ptr.*;
        const blocked = std.sort.binarySearch(u32, tok.assistant_blocked, id, struct {
            fn order(x: u32, y: u32) std.math.Order {
                return std.math.order(x, y);
            }
        }.order) != null;
        if (blocked_only and !blocked) continue;
        // DeepSeek-V4.1 holds 1283 specials: every blocked one, and a sample of the rest.
        if (tok.special_tokens.count() > 200 and !blocked and n > 60) continue;
        if (tok.special_tokens.count() > 200 and blocked and n > 120) continue;
        try buf.appendSlice(arena, e.key_ptr.*);
        try buf.append(arena, ' ');
        n += 1;
    }
    return buf.items;
}

fn specialIds(a: std.mem.Allocator, ids: []const u32) ![]u32 {
    var out = std.ArrayList(u32).empty;
    for (ids) |id| if (id >= 256) try out.append(a, id);
    std.mem.sort(u32, out.items, {}, std.sort.asc(u32));
    return out.toOwnedSlice(a);
}

fn jsonText(arena: std.mem.Allocator, s: []const u8) ![]const u8 {
    var buf = std.ArrayList(u8).empty;
    try json_text.appendJsonString(arena, &buf, s);
    return buf.items;
}

const PoisonOut = struct { ids: []u32, text: []const u8 };

fn poisonRender(a: std.mem.Allocator, arena: std.mem.Allocator, tok: *const tokenizer_mod.Tokenizer, cfg: *const chat.ChatConfig, field: PoisonField, x: []const u8, xb: []const u8) !PoisonOut {
    const P = struct {
        fn pick(f: PoisonField, want: PoisonField, poison: []const u8) []const u8 {
            return if (f == want) poison else "x";
        }
    };
    const xx = x;
    const name = try std.mem.concat(arena, u8, &.{ "g", P.pick(field, .forced_name, xx) });
    const tools = try std.mem.concat(arena, u8, &.{
        "[{\"type\":\"function\",\"function\":{\"name\":\"fn\",\"description\":",
        try jsonText(arena, try std.mem.concat(arena, u8, &.{ "d ", P.pick(field, .tool_description, xx), " d" })),
        ",\"parameters\":{\"type\":\"object\",\"properties\":{\"k\":{\"type\":\"string\",\"description\":",
        try jsonText(arena, try std.mem.concat(arena, u8, &.{ "p ", P.pick(field, .param_description, xx), " p" })),
        "}}}}},{\"type\":\"function\",\"function\":{\"name\":",
        try jsonText(arena, name),
        ",\"description\":\"g\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]",
    });
    const arg_key = try std.mem.concat(arena, u8, &.{ "k", P.pick(field, .assistant_arg_key, xb) });
    const args = try std.mem.concat(arena, u8, &.{ "{", try jsonText(arena, arg_key), ":", try jsonText(arena, try std.mem.concat(arena, u8, &.{ "v ", P.pick(field, .assistant_arg_value, xb), " v" })), "}" });
    const call_name = try std.mem.concat(arena, u8, &.{ "fn", P.pick(field, .assistant_call_name, xb) });
    const call_id = try std.mem.concat(arena, u8, &.{ "c1", P.pick(field, .tool_call_id, xx) });
    const h_calls = try arena.dupe(ToolCall, &.{.{ .id = call_id, .name = call_name, .arguments = args }});
    const img = try arena.dupe(chat.ImageData, &.{.{ .pixels = "", .width = 1, .height = 1 }});
    const around = try std.mem.concat(arena, u8, &.{ "look ", P.pick(field, .text_around_image, xx), " here" });
    const parts = try arena.dupe(chat.MediaPart, &.{.{ .at = 5, .kind = .image }});
    var h_msgs = std.ArrayList(Message).empty;
    try h_msgs.append(arena, .{ .role = "system", .content = try std.mem.concat(arena, u8, &.{ "s ", P.pick(field, .system, xx), " s" }) });
    try h_msgs.append(arena, .{ .role = "user", .content = try std.mem.concat(arena, u8, &.{ "u ", P.pick(field, .user, xx), " u" }) });
    try h_msgs.append(arena, .{
        .role = "assistant",
        .content = try std.mem.concat(arena, u8, &.{ "a ", P.pick(field, .assistant_content, xb), " a" }),
        .reasoning_content = try std.mem.concat(arena, u8, &.{ "r ", P.pick(field, .assistant_reasoning, xb), " r" }),
        .tool_calls = h_calls,
    });
    try h_msgs.append(arena, .{ .role = "tool", .content = try std.mem.concat(arena, u8, &.{ "t ", P.pick(field, .tool_content, xx), " t" }), .tool_call_id = call_id });
    if (field == .late_system) try h_msgs.append(arena, .{ .role = "system", .content = try std.mem.concat(arena, u8, &.{ "late ", xx, " late" }) });
    if (field == .text_around_image) {
        try h_msgs.append(arena, .{ .role = "user", .content = around, .images = img, .media_parts = parts });
    } else try h_msgs.append(arena, .{ .role = "user", .content = "u2" });
    const instr = (try (tool_calls_mod.ToolChoice{ .named = name }).instruction(arena)).?;
    const effort: ?[]const u8 = if (field == .effort_word) try std.mem.concat(arena, u8, &.{ "e", xx }) else "ex";
    const ids = try chat.formatChat(a, tok, h_msgs.items, cfg, tools, instr, true, effort, false);
    const text = try chat.renderChatTemplate(arena, h_msgs.items, cfg, tools, instr, true, effort, false);
    return .{ .ids = ids, .text = text };
}


// Every special of a served pack spelled in each client field: a field the client writes adds no special id, an
// assistant field only what the model writes in a turn, and the ids decode to the rendered text.
test "served packs: client text in any field adds no special id, assistant text only what the model can write" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var toks = std.ArrayList(*tokenizer_mod.Tokenizer).empty;
    defer for (toks.items) |t| tokenizer_mod.deinitTestTokenizer(t);
    const served = try servedTemplates(a, arena, &toks);
    var checked: usize = 0;

    if (served.len == 0) return error.SkipZigTest;

    const Ctx = struct {
        served: []const Served,
        start: usize,
        end: usize,
        checked: usize = 0,
        err: ?anyerror = null,

        fn run(ctx: *@This(), use_gpa: bool) void {
            var w_gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .init;
            defer if (w_gpa.deinit() != .ok and ctx.err == null) {
                ctx.err = error.MemoryLeakDetected;
            };
            var worker_arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer worker_arena_state.deinit();
            const worker_arena = worker_arena_state.allocator();
            const worker_alloc = if (use_gpa) w_gpa.allocator() else worker_arena;
            var idx = ctx.start;
            while (idx < ctx.end) : (idx += 1) {
                const s = ctx.served[idx];
                if (s.tok == null) continue;
                const pt = tokenizer_mod.packTokenizerForTests(worker_alloc, worker_arena, s.id) catch |e| {
                    ctx.err = e;
                    return;
                };
                var tok = pt.tok;
                defer tokenizer_mod.deinitTestTokenizer(&tok);
                var cfg = s.config;
                cfg.allocator = worker_alloc;
                cfg.compile() catch |e| {
                    ctx.err = e;
                    return;
                };
                defer cfg.dropCompiled();
                tok.bindTemplate(cfg.printedFacts(), pt.stops, &.{}) catch |e| {
                    ctx.err = e;
                    return;
                };
                const x = poisonSpecials(worker_arena, &tok, false) catch |e| {
                    ctx.err = e;
                    return;
                };
                const xb = poisonSpecials(worker_arena, &tok, true) catch |e| {
                    ctx.err = e;
                    return;
                };
                for (std.enums.values(PoisonField)) |field| {
                    const clean = poisonRender(worker_alloc, worker_arena, &tok, &cfg, field, "x", "x") catch |e| {
                        ctx.err = e;
                        return;
                    };
                    defer worker_alloc.free(clean.ids);
                    const got = poisonRender(worker_alloc, worker_arena, &tok, &cfg, field, x, xb) catch |e| {
                        ctx.err = e;
                        return;
                    };
                    defer worker_alloc.free(got.ids);
                    const decoded = tok.decode(worker_alloc, got.ids) catch |e| {
                        ctx.err = e;
                        return;
                    };
                    defer worker_alloc.free(decoded);
                    testing.expectEqualStrings(got.text, decoded) catch |e| {
                        ctx.err = e;
                        return;
                    };
                    const want_sp = specialIds(worker_alloc, clean.ids) catch |e| {
                        ctx.err = e;
                        return;
                    };
                    defer worker_alloc.free(want_sp);
                    const got_sp = specialIds(worker_alloc, got.ids) catch |e| {
                        ctx.err = e;
                        return;
                    };
                    defer worker_alloc.free(got_sp);
                    testing.expectEqualSlices(u32, want_sp, got_sp) catch |e| {
                        ctx.err = e;
                        return;
                    };
                    ctx.checked += 1;
                }
            }
        }
    };

    const n_active = @min(served.len, 8);
    var ctxs: [8]Ctx = undefined;
    for (0..n_active) |i| {
        ctxs[i] = Ctx{
            .served = served,
            .start = (served.len * i) / n_active,
            .end = (served.len * (i + 1)) / n_active,
        };
    }
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    if (n_active > 1) {
        for (0..n_active - 1) |i| {
            const use_gpa = i == 0;
            threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{ &ctxs[i], use_gpa }) catch {
                Ctx.run(&ctxs[i], use_gpa);
                continue;
            };
            spawned += 1;
        }
    }
    {
        const i = n_active - 1;
        const use_gpa = i == 0;
        Ctx.run(&ctxs[i], use_gpa);
    }
    for (threads[0..spawned]) |th| th.join();
    for (0..n_active) |i| {
        if (ctxs[i].err) |e| return e;
        checked += ctxs[i].checked;
    }
    if (checked == 0) return error.SkipZigTest;
}

test "served packs: the fallbacks (ChatML after a raise, a template with no tool branch, no template) keep client text text" {
    var fast_gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .init;
    var deinited = false;
    defer if (!deinited) {
        _ = fast_gpa.deinit();
    };
    {
        const a = fast_gpa.allocator();
        var arena_state = std.heap.ArenaAllocator.init(a);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const cfgs = [_][]const u8{
            // A template that raises.
            "{{ raise_exception('no turn format') }}",
            "{% for m in messages %}{% if m.role in ['system','user','assistant'] %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endif %}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
            "",
        };
        const pt = try tokenizer_mod.packTokenizerForTests(a, arena, "qwen38_flash_next");
        var tok = pt.tok;
        defer tokenizer_mod.deinitTestTokenizer(&tok);
        const fields = std.enums.values(PoisonField);
        const Ctx = struct {
            tok: *const tokenizer_mod.Tokenizer,
            cfg: *const chat.ChatConfig,
            x: []const u8,
            xb: []const u8,
            fields: []const PoisonField,
            offset: usize,
            stride: usize,
            err: ?anyerror = null,

            fn run(self: *@This()) void {
                var w_gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .init;
                defer if (w_gpa.deinit() != .ok and self.err == null) {
                    self.err = error.MemoryLeakDetected;
                };
                const wa = w_gpa.allocator();
                var w_arena_state = std.heap.ArenaAllocator.init(wa);
                defer w_arena_state.deinit();
                const w_arena = w_arena_state.allocator();
                var idx = self.offset;
                while (idx < self.fields.len) : (idx += self.stride) {
                    const field = self.fields[idx];
                    const clean = poisonRender(wa, w_arena, self.tok, self.cfg, field, "x", "x") catch |e| {
                        self.err = e;
                        return;
                    };
                    defer wa.free(clean.ids);
                    const got = poisonRender(wa, w_arena, self.tok, self.cfg, field, self.x, self.xb) catch |e| {
                        self.err = e;
                        return;
                    };
                    defer wa.free(got.ids);
                    const want_sp = specialIds(wa, clean.ids) catch |e| {
                        self.err = e;
                        return;
                    };
                    defer wa.free(want_sp);
                    const got_sp = specialIds(wa, got.ids) catch |e| {
                        self.err = e;
                        return;
                    };
                    defer wa.free(got_sp);
                    testing.expectEqualSlices(u32, want_sp, got_sp) catch |e| {
                        self.err = e;
                        return;
                    };
                }
            }
        };
        for (cfgs) |text| {
            var cfg: chat.ChatConfig = .{ .chat_template = text, .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a, .model_type = arch_fx.qwen_model_type };
            try cfg.compile();
            defer cfg.dropCompiled();
            try tok.bindTemplate(cfg.printedFacts(), pt.stops, &.{});
            const x = try poisonSpecials(arena, &tok, false);
            const xb = try poisonSpecials(arena, &tok, true);
            const n_workers = @min(fields.len, 8);
            var ctxs: [8]Ctx = undefined;
            var threads: [8]std.Thread = undefined;
            var spawned: usize = 0;
            for (0..n_workers) |wi| {
                ctxs[wi] = .{
                    .tok = &tok,
                    .cfg = &cfg,
                    .x = x,
                    .xb = xb,
                    .fields = fields,
                    .offset = wi,
                    .stride = n_workers,
                };
                if (wi + 1 == n_workers) {
                    Ctx.run(&ctxs[wi]);
                    break;
                }
                threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[wi]}) catch {
                    Ctx.run(&ctxs[wi]);
                    continue;
                };
                spawned += 1;
            }
            for (threads[0..spawned]) |th| th.join();
            for (ctxs[0..n_workers]) |ctx| if (ctx.err) |e| return e;
        }
    }
    deinited = true;
    if (fast_gpa.deinit() != .ok) return error.MemoryLeakDetected;
}

test "served templates: ill-formed UTF-8 in any message field renders mended, with no fallback, and encodes to the render" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var toks = std.ArrayList(*tokenizer_mod.Tokenizer).empty;
    defer for (toks.items) |t| tokenizer_mod.deinitTestTokenizer(t);
    const served = try servedTemplates(a, arena, &toks);
    const bad = "x\xff\xc0\x80\xed\xa0\x80\xe2\x82 y\xf0\x9f\x98";
    const img = [_]chat.ImageData{.{ .pixels = "", .width = 1, .height = 1 }};
    for (served) |s| {
        var cfg = s.config;
        try cfg.compile();
        defer cfg.dropCompiled();
        const tok: ?*tokenizer_mod.Tokenizer = if (s.tok != null) blk: {
            const pt = try tokenizer_mod.packTokenizerForTests(a, arena, s.id);
            const t = try arena.create(tokenizer_mod.Tokenizer);
            t.* = pt.tok;
            try toks.append(arena, t);
            try t.bindTemplate(cfg.printedFacts(), pt.stops, &.{});
            break :blk t;
        } else null;
        const call = [_]ToolCall{.{ .id = "c" ++ bad, .name = "get" ++ bad, .arguments = "{\"k\": \"" ++ bad ++ "\"}" }};
        const m = [_]Message{
            .{ .role = "system", .content = bad },
            .{ .role = "user", .content = "look" ++ bad, .images = &img, .media_parts = &.{.{ .at = 6, .kind = .image }} },
            .{ .role = "assistant", .content = bad, .reasoning_content = bad, .tool_calls = &call },
            .{ .role = "tool", .content = bad, .tool_call_id = "c" ++ bad },
            .{ .role = "user", .content = bad },
            .{ .role = "assistant", .content = "partial " ++ bad },
        };
        for ([_]bool{ false, true }) |cont| {
            const before = chat.shared().template_fallbacks.load(.monotonic);
            const text = try chat.renderChatTemplate(a, &m, &cfg, get_weather_tools, null, true, null, cont);
            defer a.free(text);
            try testing.expectEqual(before, chat.shared().template_fallbacks.load(.monotonic));
            try testing.expect(std.unicode.utf8ValidateSlice(text));
            if (tok) |t| {
                const ids = try chat.formatChat(a, t, &m, &cfg, get_weather_tools, null, true, null, cont);
                defer a.free(ids);
                const dec = try t.decode(a, ids);
                defer a.free(dec);
                try testing.expectEqualStrings(text, dec);
            }
        }
    }
}
