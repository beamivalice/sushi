//! Unit tests extracted from `src/think_tags.zig`.
//! Rooted in `src/tests_host_text.zig` (`zig build test-host`).
const std = @import("std");
const testing = std.testing;
const tokenizer_mod = @import("text/tokenizer.zig");
const Tokenizer = tokenizer_mod.Tokenizer;
const reply_tags = @import("reply_tags.zig");
const reply_stream = @import("reply_stream.zig");
const Reading = reply_tags.Reading;
const readingOf = reply_tags.readingOf;
const think_tags = @import("think_tags.zig");
const hooks = think_tags.test_hooks;

// Public API symbols from think_tags.zig
const BARE_THINK_CLOSER = think_tags.BARE_THINK_CLOSER;
const BARE_THINK_OPENER = think_tags.BARE_THINK_OPENER;
const CodeSpan = think_tags.CodeSpan;
const ContentStream = think_tags.ContentStream;
const StreamThinkGate = think_tags.StreamThinkGate;
const ThinkScan = think_tags.ThinkScan;
const ThinkTailClass = think_tags.ThinkTailClass;
const ThoughtJoin = think_tags.ThoughtJoin;
const ThoughtScan = think_tags.ThoughtScan;
const ToolHoldScan = think_tags.ToolHoldScan;
const cutThoughtDelta = think_tags.cutThoughtDelta;
const endsWithPartialThinkOpen = think_tags.endsWithPartialThinkOpen;
const expectIncrementalGatesAgree = think_tags.expectIncrementalGatesAgree;
const firstThoughtPrefixLen = think_tags.firstThoughtPrefixLen;
const heldThoughtSoFar = think_tags.heldThoughtSoFar;
const heldThoughtSoFarScan = think_tags.heldThoughtSoFarScan;
const indexOfThinkCloseTag = think_tags.indexOfThinkCloseTag;
const lastClosedThoughtEnd = think_tags.lastClosedThoughtEnd;
const modelThinkOpener = think_tags.modelThinkOpener;
const normalizeEmbeddedThinkBlocks = think_tags.normalizeEmbeddedThinkBlocks;
const openCodeSpanStart = think_tags.openCodeSpanStart;
const openThoughtFlush = think_tags.openThoughtFlush;
const partialThinkCloseSuffixLen = think_tags.partialThinkCloseSuffixLen;
const promptTailOpensThink = think_tags.promptTailOpensThink;
const promptThinkTailClass = think_tags.promptThinkTailClass;
const reasoningTokenCount = think_tags.reasoningTokenCount;
const reasoningWithinBudget = think_tags.reasoningWithinBudget;
const settledReasoning = think_tags.settledReasoning;
const splitThinkBlock = think_tags.splitThinkBlock;
const splitThinkBlockKeepingMarkup = think_tags.splitThinkBlockKeepingMarkup;
const streamContentLead = think_tags.streamContentLead;
const streamShouldBufferForTools = think_tags.streamShouldBufferForTools;
const streamShouldBufferForToolsScan = think_tags.streamShouldBufferForToolsScan;
const streamTailIsReasoning = think_tags.streamTailIsReasoning;
const streamThinkGate = think_tags.streamThinkGate;
const streamThinkGate2 = think_tags.streamThinkGate2;
const streamThinkGateScan = think_tags.streamThinkGateScan;
const stripLeadingOrphanClosers = think_tags.stripLeadingOrphanClosers;
const thinkOpenerPossible = think_tags.thinkOpenerPossible;
const thoughtBodySpans = think_tags.thoughtBodySpans;
const thoughtClose = think_tags.thoughtClose;
const trimLeakedToolMarkup = think_tags.trimLeakedToolMarkup;
const trimTrailingThinkClosers = think_tags.trimTrailingThinkClosers;
const unstreamedBudgetedReasoning = think_tags.unstreamedBudgetedReasoning;
const unstreamedReasoning = think_tags.unstreamedReasoning;

// Private helpers via test_hooks
const indexOfThinkOpenTag = hooks.indexOfThinkOpenTag;

test "thinkOpenerPossible: a thought no opener can start is delivered without waiting for more bytes" {
    try std.testing.expect(!thinkOpenerPossible(.text, "The"));
    try std.testing.expect(!thinkOpenerPossible(.text, "Okay"));
    try std.testing.expect(!thinkOpenerPossible(.text, "\nWe"));
    try std.testing.expect(thinkOpenerPossible(.text, ""));
    try std.testing.expect(thinkOpenerPossible(.text, " \n"));
    try std.testing.expect(thinkOpenerPossible(.text, "<"));
    try std.testing.expect(thinkOpenerPossible(.text, "<thi"));
    try std.testing.expect(thinkOpenerPossible(.text, "\n<|chan"));
    try std.testing.expect(!thinkOpenerPossible(.text, "too"));
}

test "partialThinkCloseSuffixLen holds back growing close tags, ignores prose" {
    try testing.expectEqual(@as(usize, 0), partialThinkCloseSuffixLen(.text, "plain reasoning text"));
    try testing.expectEqual(@as(usize, 7), partialThinkCloseSuffixLen(.text, "thinking…</think"));
    try testing.expectEqual(@as(usize, 5), partialThinkCloseSuffixLen(.text, "thinking…<chan"));
    // A COMPLETE tag is not a partial — the scan-side indexOf owns it.
    try testing.expectEqual(@as(usize, 0), partialThinkCloseSuffixLen(.text, "done</think>"));
    // A '<' too far back is prose, not a growing tag.
    try testing.expectEqual(@as(usize, 0), partialThinkCloseSuffixLen(.text, "a < b and then lots of ordinary words follow here"));
    for ([_]Reading{ .token, .call_token, .dsml }) |r| {
        try testing.expectEqual(@as(usize, 0), partialThinkCloseSuffixLen(r, "thinking…</think"));
        try testing.expectEqual(@as(usize, 0), partialThinkCloseSuffixLen(r, "thinking…<chan"));
    }
}

test "split content: think tags never reach content" {
    try testing.expectEqualStrings("Hello", splitThinkBlock(.text, "<think>reasoning</think>Hello", true, false).content);
    try testing.expectEqualStrings("Hello", splitThinkBlock(.text, "<think>reasoning</think>\nHello", true, false).content);
    try testing.expectEqualStrings("Hello", splitThinkBlock(.text, "<think>reasoning</think>\n\nHello", true, false).content);
}

test "split content: empty for open think tag (truncated thought is never content)" {
    try testing.expectEqualStrings("", splitThinkBlock(.text, "<think>still thinking...", true, false).content);
}

test "indexOfThinkCloseTag: a literal tool close inside the argument does not end the call" {
    const literal_close = "<tool_call>write<arg_value>see </tool_call> and </think> here</arg_value></tool_call>";
    try testing.expect(indexOfThinkCloseTag(.text, literal_close, 0) == null);
    const hermes = "<tool_call><function=write><parameter=content>see </tool_call> and </think> here</parameter></function></tool_call>";
    try testing.expect(indexOfThinkCloseTag(.text, hermes, 0) == null);
}

test "indexOfThinkCloseTag: a close inside an OPEN tool call is argument payload, not a block close" {
    // Agent traffic writes files about prompts, and the think split runs
    // BEFORE the tool parse — so this cut used to destroy the whole call.
    const payload = "<tool_call>write\n<arg_key>content</arg_key>\n" ++
        "<arg_value>a thought ends with </think> here</arg_value>\n</tool_call>";
    try testing.expect(indexOfThinkCloseTag(.text, payload, 0) == null);

    // A call the model emitted and CLOSED inside its thought: the `</think>`
    // after it is a REAL close and the answer stays content.
    const in_thought = "<think>let me try <tool_call>read</tool_call> hmm</think>The answer is 4.";
    const c = indexOfThinkCloseTag(.text, in_thought, 0) orelse return error.MissingClose;
    try testing.expectEqualStrings("The answer is 4.", in_thought[c.pos + c.len ..]);
    try testing.expectEqualStrings("The answer is 4.", splitThinkBlock(.text, in_thought, true, false).content);

    // An opener that NEVER closes is leaked markup, not a payload container:
    // the close still ends the block, and trimLeakedToolMarkup takes the tail.
    const unclosed = "<think>starting <tool_call>partial</think>Answer.";
    try testing.expect(indexOfThinkCloseTag(.text, unclosed, 0) != null);

    // Ordinary shapes are untouched.
    try testing.expect(indexOfThinkCloseTag(.text, "<think>r</think>a", 0).?.pos == 8);
    try testing.expect(indexOfThinkCloseTag(.text, "<think>r</think>a<tool_call>x</tool_call>", 0).?.pos == 8);
}

test "indexOfThinkCloseTag: a close quoted in a code span does not end the thought" {
    // The model's reasoning quoting the raw string it was asked about.
    const quoted = "The user wants `<think>plan A</think>Done` parsed.\n</think>\n\nOPEN plan A CLOSE";
    const split = splitThinkBlock(.text, quoted, true, true);
    try testing.expectEqualStrings("The user wants `<think>plan A</think>Done` parsed.", split.reasoning_content.?);
    try testing.expectEqualStrings("OPEN plan A CLOSE", split.content);
    // Double backticks are a span too; a span ends with its line.
    try testing.expect(indexOfThinkCloseTag(.text, "see ``</think>`` here", 0) == null);
    try testing.expect(indexOfThinkCloseTag(.text, "a stray ` tick\n</think>x", 0) != null);
    // A fence is not a span, so the close after it is the real one.
    try testing.expect(indexOfThinkCloseTag(.text, "```\ncode\n```</think>x", 0) != null);
    // A closed span is behind the tag.
    try testing.expect(indexOfThinkCloseTag(.text, "the `tag` is done</think>x", 0) != null);
    // A span opens only where its closing run follows on the line: a backtick nothing pairs with is literal.
    try testing.expect(indexOfThinkCloseTag(.text, "a `</think>", 0) != null);
    try testing.expect(indexOfThinkCloseTag(.text, "a `</think>`", 0) == null);
}

test "r173-f-stray-backtick: a backtick no later backtick pairs with hides no think tag" {
    const a = testing.allocator;
    const Case = struct { text: []const u8, opened: bool, reasoning: []const u8, content: []const u8 };
    const cases = [_]Case{
        // The thought's last line holds one stray backtick before its close.
        .{ .text = "<think>use the ` key</think>answer", .opened = false, .reasoning = "use the ` key", .content = "answer" },
        .{ .text = "use the ` key</think>answer", .opened = true, .reasoning = "use the ` key", .content = "answer" },
        .{ .text = "<think>plan\nuse the ` key</think>\nanswer", .opened = false, .reasoning = "plan\nuse the ` key", .content = "answer" },
        // A newline before the close ended it already.
        .{ .text = "<think>use the ` key\n</think>answer", .opened = false, .reasoning = "use the ` key", .content = "answer" },
        // A span a later run closes still hides the tag between the two.
        .{ .text = "a `</think>` b</think>c", .opened = true, .reasoning = "a `</think>` b", .content = "c" },
        .{ .text = "a ``</think>`` b</think>c", .opened = true, .reasoning = "a ``</think>`` b", .content = "c" },
        .{ .text = "a ` b </think> c ` d</think>e", .opened = true, .reasoning = "a ` b </think> c ` d", .content = "e" },
        // A fence is no span, so it pairs with nothing.
        .{ .text = "a ``` ` b</think>c", .opened = true, .reasoning = "a ``` ` b", .content = "c" },
    };
    for (cases) |c| {
        const norm = try normalizeEmbeddedThinkBlocks(.text, a, c.text, c.opened);
        defer if (norm) |n| a.free(n);
        const split = splitThinkBlock(.text, norm orelse c.text, true, c.opened);
        errdefer std.debug.print("\nin={f} reasoning={?s} content={s}\n", .{ std.zig.fmtString(c.text), split.reasoning_content, split.content });
        try testing.expectEqualStrings(c.reasoning, split.reasoning_content orelse "");
        try testing.expectEqualStrings(c.content, split.content);
    }
}

test "CodeSpan: fed a byte at a time, it reads every prefix as the whole-text scan does" {
    const texts = [_][]const u8{ "a `b` c `d", "``x`` `y\nz `", "```\nq\n``` `r", "` ` `", "x ``` y `z", "`a``b`" };
    for (texts) |text| for (0..text.len + 1) |n| {
        var span = CodeSpan{};
        for (text[0..n]) |b| span.feed(&.{b});
        try testing.expectEqual(openCodeSpanStart(text[0..n]), span.openStart());
    };
}

test "ContentStream: a think tag after a backtick waits for its closing backtick or the line's end" {
    const allocator = testing.allocator;
    var content = ContentStream{ .reading = .text };
    defer content.deinit(allocator);
    try content.arrive(allocator, BARE_THINK_CLOSER);
    try testing.expect((try content.ready(allocator, false, false)).?.step.step == .marker);
    try content.arrive(allocator, "say `");
    try testing.expectEqualStrings("say `", (try content.ready(allocator, false, false)).?.step.step.send);
    // The closing backtick arrives: the tag between is text.
    try content.arrive(allocator, BARE_THINK_CLOSER);
    try testing.expect(try content.ready(allocator, false, false) == null);
    try testing.expect(content.waiting());
    try content.arrive(allocator, "` done");
    try testing.expectEqualStrings(BARE_THINK_CLOSER, (try content.ready(allocator, false, false)).?.step.step.send);
    try testing.expectEqualStrings("` done", (try content.ready(allocator, false, false)).?.step.step.send);
    try testing.expect(try content.ready(allocator, false, false) == null);
    // A stray backtick: the line's end makes the tag structure, and the opener after it opens a thought.
    try content.arrive(allocator, " a `");
    try testing.expectEqualStrings(" a `", (try content.ready(allocator, false, false)).?.step.step.send);
    try content.arrive(allocator, BARE_THINK_OPENER);
    try content.arrive(allocator, "plan\n");
    try testing.expectEqualStrings(BARE_THINK_OPENER, (try content.ready(allocator, false, false)).?.opens);
    const rest = content.takeWaiting();
    try testing.expectEqualStrings("plan\n", rest.bytes);
    try testing.expectEqual(@as(usize, 1), rest.tokens);
    try testing.expect(!content.waiting());
    // Subsequent arrival reclaims the drained queue without keeping stale bytes.
    content.endPart();
    try content.arrive(allocator, "after");
    try testing.expectEqual(@as(usize, 0), content.head);
    try testing.expectEqualStrings("\nafter", (try content.ready(allocator, false, false)).?.step.step.send);
}

test "ContentStream: a tag that waits when the reply ends is read as the whole reply reads it" {
    const allocator = testing.allocator;
    var content = ContentStream{ .reading = .text };
    defer content.deinit(allocator);
    try content.arrive(allocator, "say `");
    _ = try content.ready(allocator, false, false);
    try content.arrive(allocator, BARE_THINK_CLOSER);
    try content.arrive(allocator, "x");
    try testing.expect(try content.ready(allocator, false, false) == null);
    try testing.expect((try content.ready(allocator, false, true)).?.step.step == .marker);
    try testing.expectEqualStrings("x", (try content.ready(allocator, false, true)).?.step.step.send);
    // A tag a stream's thought arm opens never reaches this arm's marker.
    var tools = ContentStream{ .reading = .text, .opens_thoughts = false };
    defer tools.deinit(allocator);
    try tools.arrive(allocator, BARE_THINK_OPENER);
    try testing.expect((try tools.ready(allocator, false, false)).?.step.step == .marker);
}

test "ContentStream: parts around a thought are trimmed and joined by one newline" {
    const allocator = testing.allocator;
    var content = ContentStream{ .reading = .text };
    defer content.deinit(allocator);
    try testing.expect((try content.deliver(allocator, "\n\n")) == .drop);
    try testing.expectEqualStrings("A", (try content.deliver(allocator, "A")).send);
    try testing.expect((try content.deliver(allocator, " ")) == .hold);
    try testing.expect((try content.deliver(allocator, "\n")) == .hold);
    content.endPart();
    try testing.expect((try content.deliver(allocator, "\n")) == .drop);
    try testing.expectEqualStrings("\nB", (try content.deliver(allocator, "B")).send);
    try testing.expect((try content.deliver(allocator, " ")) == .hold);
    try testing.expectEqualStrings(" C", (try content.deliver(allocator, "C")).send);
    try testing.expect((try content.deliver(allocator, "\n")) == .hold);
    try testing.expectEqualStrings("\n", try content.finish(testing.allocator, false));
}

test "ContentStream: a token's trailing whitespace waits, and a trimmed tail never ships" {
    const allocator = testing.allocator;
    var content = ContentStream{ .reading = .text };
    defer content.deinit(allocator);
    try testing.expectEqualStrings("Checking.", (try content.deliver(allocator, "Checking.\n\n")).send);
    try testing.expectEqualStrings("\n\nNext", (try content.deliver(allocator, "Next")).send);
    try testing.expectEqualStrings("end", (try content.deliver(allocator, "end \n")).send);
    try testing.expectEqualStrings("", try content.finish(testing.allocator, true));
    try testing.expectEqualStrings("", try content.finish(testing.allocator, false));
    try testing.expectEqualStrings("more", (try content.deliver(allocator, "more \n")).send);
    try testing.expectEqualStrings(" \n", try content.finish(testing.allocator, false));
}

test "ContentStream: mark-on keeps tail tabs and carriage returns for finish" {
    const allocator = testing.allocator;
    var content = ContentStream{ .reading = .text, .mark = .{ .on = true } };
    defer content.deinit(allocator);
    try testing.expectEqualStrings("end", (try content.deliver(allocator, "end \t\r")).send);
    try testing.expectEqualStrings("", try content.finish(allocator, true));
    try testing.expectEqualStrings("", try content.finish(allocator, false));
    try testing.expectEqualStrings("more", (try content.deliver(allocator, "more \t")).send);
    try testing.expectEqualStrings(" \t", try content.finish(allocator, false));
}

test "ContentStream: finishPart flushes unsent markup holds, keeps part-tail tabs, and clears held on cut" {
    const allocator = testing.allocator;
    // Plain partial tail in unsent + pending tab in held: finishPart flushes unsent once and keeps tab for the next part join.
    {
        var content = ContentStream{ .reading = .text, .mark = .{ .on = true } };
        defer content.deinit(allocator);
        try testing.expect((try content.deliver(allocator, "A<function")) == .hold);
        try testing.expect((try content.deliver(allocator, "\t")) == .hold);
        try testing.expectEqualStrings("A<function", try content.finishPart(allocator));
        try testing.expectEqualStrings("", try content.finishPart(allocator));
        content.endPart();
        // Empty/space-only intermediate parts must not drop the held tab or double-insert content_join.
        try testing.expect((try content.deliver(allocator, " ")) == .drop);
        content.endPart();
        try testing.expect((try content.deliver(allocator, "\r")) == .hold);
        content.endPart();
        try testing.expectEqualStrings("\t\n\r\nB", (try content.deliver(allocator, "B")).send);
        try testing.expectEqualStrings("", try content.finish(allocator, false));
        try testing.expectEqualStrings("", try content.finish(allocator, false));
    }
    // Partial tool opener cut by finishPart sets mark.cut and clears held so subsequent deliver/finish emit nothing.
    {
        var content = ContentStream{ .reading = .text, .mark = .{ .on = true } };
        defer content.deinit(allocator);
        try testing.expect((try content.deliver(allocator, "A\t<tool_call")) == .hold);
        try testing.expect((try content.deliver(allocator, "\t")) == .hold);
        try testing.expectEqualStrings("A", try content.finishPart(allocator));
        try testing.expect(content.mark.cut);
        try testing.expectEqual(@as(usize, 0), content.held.items.len);
        content.endPart();
        try testing.expect((try content.deliver(allocator, "B")) == .hold);
        try testing.expectEqualStrings("", try content.finish(allocator, false));
    }
    // Tool-enabled (!mark.on) stream behavior is unchanged: tabs ship immediately and endPart clears held spaces.
    {
        var content = ContentStream{ .reading = .text };
        defer content.deinit(allocator);
        try testing.expectEqualStrings("A\t", (try content.deliver(allocator, "A\t ")).send);
        content.endPart();
        try testing.expectEqualStrings("\nB\r", (try content.deliver(allocator, "B\r")).send);
        try testing.expectEqualStrings("", try content.finish(allocator, false));
    }
}

test "ThoughtJoin: a later thought's first delta follows one blank line" {
    var join = ThoughtJoin{};
    try testing.expectEqualStrings("", join.lead("t"));
    try testing.expectEqualStrings("", join.lead("u"));
    join.close();
    try testing.expectEqualStrings("", join.lead(""));
    join.close();
    try testing.expectEqualStrings("\n\n", join.lead("v"));
    try testing.expectEqualStrings("", join.lead("w"));
    try testing.expectEqualStrings("w", join.cutTail("w\n "));
    try testing.expectEqualStrings("w\n", (ThoughtJoin{}).cutTail("w\n"));
}

test "normalizeEmbeddedThinkBlocks: a thought re-opened and cut by the end of the reply is reasoning" {
    const merged = (try normalizeEmbeddedThinkBlocks(.text, testing.allocator, "<think>t</think>A\n<think>\nu", false)).?;
    defer testing.allocator.free(merged);
    const split = splitThinkBlock(.text, merged, true, false);
    try testing.expectEqualStrings("t\n\nu", split.reasoning_content.?);
    try testing.expectEqualStrings("A", split.content);
}

test "normalizeEmbeddedThinkBlocks: prompt-opened thought quoting an unclosed opener still merges a later think block" {
    const a = testing.allocator;
    for ([_]Reading{ .token, .call_token, .dsml }) |reading| {
        const raw = try std.mem.concat(a, u8, &.{ "quote <tool_call>{ here", reading.close(), "A", reading.open(), "second", reading.close(), "B" });
        defer a.free(raw);
        const merged = (try normalizeEmbeddedThinkBlocks(reading, a, raw, true)) orelse return error.ExpectedNormalization;
        defer a.free(merged);
        const split = splitThinkBlock(reading, merged, true, true);
        try testing.expectEqualStrings("quote <tool_call>{ here\n\nsecond", split.reasoning_content.?);
        try testing.expectEqualStrings("A\nB", split.content);
    }
}

test "trimTrailingThinkClosers: a closer after a backtick nothing pairs with is a closer" {
    try testing.expectEqualStrings("Use `", trimTrailingThinkClosers(.text, "Use `</think>"));
    try testing.expectEqualStrings("Use `x`", trimTrailingThinkClosers(.text, "Use `x`</think>\n</think>"));
}

test "a visible answer quoting a think block in a code span stays one answer" {
    // The answer after a closed thought writes the tags it was asked not to; they are text, not a second thought.
    const answer = "Reading `<think>plan A</think>Done` gives plan A and Done.";
    try testing.expect(indexOfThinkOpenTag(.text, answer, 0) == null);
    try testing.expect(try normalizeEmbeddedThinkBlocks(.text, testing.allocator, answer, false) == null);
    // The same tags outside a span still open and close a thought.
    try testing.expect(indexOfThinkOpenTag(.text, "Answer.\n<think>plan A</think>Done", 0) != null);
    const merged = (try normalizeEmbeddedThinkBlocks(.text, testing.allocator, "Answer.\n<think>plan A</think>Done", false)).?;
    defer testing.allocator.free(merged);
    try testing.expectEqualStrings("<think>\nplan A</think>\nAnswer.\nDone", merged);
}

test "openThoughtFlush: an open code span waits so the tag inside it stays quoted" {
    // `` ` `` + `<think>x` arrived: the span's backtick must still be in the buffer when `</think>` lands.
    const open = openThoughtFlush(.text, "the string `<think>plan", false);
    try testing.expectEqual(@as(usize, 0), open.skip);
    try testing.expectEqual(@as(usize, "the string ".len), open.ship);
    // A run of backticks may still grow; a closed span ships.
    try testing.expectEqual(@as(usize, "word ".len), openThoughtFlush(.text, "word `", false).ship);
    try testing.expectEqual(@as(usize, "word `x`y".len), openThoughtFlush(.text, "word `x`y", false).ship);
    // A line break ends the span.
    try testing.expectEqual(@as(usize, "a ` b\nc".len), openThoughtFlush(.text, "a ` b\nc", false).ship);
}

test "split content: text without think tags passes through" {
    try testing.expectEqualStrings("Hello world", splitThinkBlock(.text, "Hello world", true, false).content);
}

test "splitThinkBlock with complete think block" {
    const result = splitThinkBlock(.text, "<think>reasoning here</think>answer here", false, false);
    try testing.expectEqualStrings("reasoning here", result.reasoning_content.?);
    try testing.expectEqualStrings("answer here", result.content);
}

test "splitThinkBlock with empty reasoning" {
    const result = splitThinkBlock(.text, "<think>\n\n</think>\n\nactual content", false, false);
    try testing.expect(result.reasoning_content == null);
    try testing.expectEqualStrings("actual content", result.content);
}

test "splitThinkBlock thinking=true no close tag, literal opener present" {
    // Model entered thinking but ran out of tokens before closing.
    const result = splitThinkBlock(.text, "<think>partial reasoning", true, false);
    try testing.expectEqualStrings("partial reasoning", result.reasoning_content.?);
    try testing.expectEqualStrings("", result.content);
}

test "splitThinkBlock thinking=true no close tag, template-opened block" {
    // Qwen 3.6 truncated-thinking leak (regression): the chat template injects
    // `<think>\n` into the generation prompt, so the model's output starts
    // INSIDE the think block with no literal opener. If generation stops
    // (length) before `</think>`, every token so far is reasoning — it must
    // land in reasoning_content, never in content. Matches the streaming path.
    const result = splitThinkBlock(.text, "The user wants 17*23. Let me compute", true, true);
    try testing.expectEqualStrings("The user wants 17*23. Let me compute", result.reasoning_content.?);
    try testing.expectEqualStrings("", result.content);
}

test "splitThinkBlock thinking=true no close tag, no opener, template did NOT open" {
    // Gemma-style direct answer: thinking enabled but the template injects no
    // opener and the model answered without a thought channel. The answer must
    // stay visible as content.
    const result = splitThinkBlock(.text, "It is currently 8:15 AM PDT.", true, false);
    try testing.expect(result.reasoning_content == null);
    try testing.expectEqualStrings("It is currently 8:15 AM PDT.", result.content);
}

test "splitThinkBlock template-opened block with close tag still splits" {
    // Normal Qwen 3.6 round: no literal opener (template-injected), close tag
    // present — reasoning before it, content after.
    const result = splitThinkBlock(.text, "compute 340+51=391</think>\n\n391.", true, true);
    try testing.expectEqualStrings("compute 340+51=391", result.reasoning_content.?);
    try testing.expectEqualStrings("391.", result.content);
}

test "splitThinkBlock thinking=false no tags" {
    const result = splitThinkBlock(.text, "just content", false, false);
    try testing.expect(result.reasoning_content == null);
    try testing.expectEqualStrings("just content", result.content);
}

test "splitThinkBlock strips think prefix in thinking mode" {
    const result = splitThinkBlock(.text, "<think>my reasoning", true, false);
    try testing.expectEqualStrings("my reasoning", result.reasoning_content.?);
    try testing.expectEqualStrings("", result.content);
}

test "promptTailOpensThink detects template-injected opener" {
    // Qwen 3.6 generation prompt tail with thinking on
    try testing.expect(promptTailOpensThink("<|im_start|>assistant\n<think>\n"));
    try testing.expect(promptTailOpensThink("<|im_start|>assistant\n<think>"));
    // Thinking off renders a CLOSED empty block — must not match
    try testing.expect(!promptTailOpensThink("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    // Gemma 4 prompt tail (no injected opener)
    try testing.expect(!promptTailOpensThink("<|turn>model\n"));
    try testing.expect(!promptTailOpensThink(""));
}

test "promptThinkTailClass resolves bare, opensource, and plain tails" {
    try testing.expectEqual(ThinkTailClass.bare, promptThinkTailClass("<|im_start|>assistant\n<think>\n"));
    try testing.expectEqual(ThinkTailClass.bare, promptThinkTailClass("<think:opensource>"));
    try testing.expectEqual(ThinkTailClass.bare, promptThinkTailClass("<｜hy_middle:opensource｜><think:opensource>\n"));
    try testing.expectEqual(ThinkTailClass.none, promptThinkTailClass("<think:opensource></think:opensource>"));
    try testing.expectEqual(ThinkTailClass.none, promptThinkTailClass("<think:custom>"));
    try testing.expectEqual(ThinkTailClass.none, promptThinkTailClass("<|im_start|>assistant\n"));
    try testing.expectEqual(ThinkTailClass.none, promptThinkTailClass("<|start|>assistant"));
    try testing.expectEqual(ThinkTailClass.none, promptThinkTailClass(""));
    try testing.expectEqual(ThinkTailClass.none, promptThinkTailClass("<think"));

    const hy4_open = "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>";
    try testing.expect(promptTailOpensThink(hy4_open));
    try testing.expect(!promptTailOpensThink(hy4_open ++ "</think:opensource>"));
    try testing.expect(!promptTailOpensThink("<think:custom>"));
    const span = think_tags.tailThinkOpener(hy4_open).?;
    try testing.expectEqualStrings("<think:opensource>", hy4_open[span.start..span.end]);
    try testing.expectEqualStrings("</think:opensource>", think_tags.contentChannelTail(hy4_open));
    try testing.expectEqualStrings("</think:opensource>", think_tags.noThinkTailSuffix(hy4_open, false).?);
    try testing.expectEqual(@as(?[]const u8, null), think_tags.noThinkTailSuffix(hy4_open, true));
}

test "endsWithPartialThinkOpen holds back partial opener tails (pi GGUF leak repro)" {
    // The exact failure shape: `<|channel>` flushed as content before
    // "thought" arrived; the buffer tail was a partial opener at every step.
    try testing.expect(endsWithPartialThinkOpen(.text, "prose ends here.<|channel>"));
    try testing.expect(endsWithPartialThinkOpen(.text, "prose ends here.<|chan"));
    try testing.expect(endsWithPartialThinkOpen(.text, "prose ends here.<|channel>thoug"));
    try testing.expect(endsWithPartialThinkOpen(.text, "prose <"));
    try testing.expect(endsWithPartialThinkOpen(.text, "prose <think"));
    try testing.expect(endsWithPartialThinkOpen(.text, "<th"));
    // Prose and HTML-ish tags keep flowing.
    try testing.expect(!endsWithPartialThinkOpen(.text, "just prose."));
    try testing.expect(!endsWithPartialThinkOpen(.text, "prose <table"));
    try testing.expect(!endsWithPartialThinkOpen(.text, "a > b"));
    try testing.expect(!endsWithPartialThinkOpen(.text, ""));
    // Token readings emit think openers as one special token and never open channels.
    for ([_]Reading{ .token, .call_token, .dsml }) |r| {
        try testing.expect(!endsWithPartialThinkOpen(r, "prose ends here.<|channel>"));
        try testing.expect(!endsWithPartialThinkOpen(r, "prose <think"));
        try testing.expect(!endsWithPartialThinkOpen(r, "<think"));
    }
}

test "streamThinkGateScan ignores stray closers in prose after think_closed before a reopened thought" {
    // In `.text`, a stray closer followed by a partial or real opener must hold until a closer AFTER that opener.
    var scan: ThinkScan = .{ .reading = .text };
    try testing.expectEqual(StreamThinkGate.flush_text, streamThinkGateScan("391</think>", true, true, true, &scan));
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGateScan("391</think> Use <think", true, true, true, &scan));
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGateScan("391</think> Use <think>second", true, true, true, &scan));
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGateScan("391</think> Use <think>second</think>", true, true, true, &scan));
    // Same with Gemma channel markers in `.text`.
    var ch_scan: ThinkScan = .{ .reading = .text };
    try testing.expectEqual(StreamThinkGate.flush_text, streamThinkGateScan("391<channel|>", true, true, true, &ch_scan));
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGateScan("391<channel|> Use <|channel>", true, true, true, &ch_scan));
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGateScan("391<channel|> Use <|channel>thought\np", true, true, true, &ch_scan));
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGateScan("391<channel|> Use <|channel>thought\np<channel|>", true, true, true, &ch_scan));
}

test "splitThinkBlock with think block before tool call" {
    const text = "<think>I need to call the calculator</think>\n<tool_call>\n{\"name\": \"calc\", \"arguments\": {\"a\": 5}}\n</tool_call>";
    const result = splitThinkBlock(.text, text, false, false);
    try testing.expectEqualStrings("I need to call the calculator", result.reasoning_content.?);
    // `content` is VISIBLE text, so the call block is cut: parseToolCalls runs
    // on the raw output, and whatever it leaves behind is markup the client
    // must never render.
    try testing.expectEqualStrings("", result.content);
    // The keeping-markup variant is what the one parse-from-content caller
    // (/v1/messages non-streaming) uses, and it still hands over the block.
    const raw = splitThinkBlockKeepingMarkup(.text, text, false, false);
    try testing.expect(std.mem.startsWith(u8, raw.content, "<tool_call>"));
}

test "splitThinkBlock with think block before regular content" {
    const text = "<think>Let me think about this</think>\n\nThe answer is 42.";
    const result = splitThinkBlock(.text, text, false, false);
    try testing.expectEqualStrings("Let me think about this", result.reasoning_content.?);
    try testing.expectEqualStrings("The answer is 42.", result.content);
}

test "splitThinkBlock with empty think block" {
    const text = "<think>\n\n</think>\n\nJust content here.";
    const result = splitThinkBlock(.text, text, false, false);
    try testing.expect(result.reasoning_content == null);
    try testing.expectEqualStrings("Just content here.", result.content);
}

test "splitThinkBlock no think tags with tool call" {
    const text = "<tool_call>\n{\"name\": \"search\", \"arguments\": {}}\n</tool_call>";
    const result = splitThinkBlock(.text, text, false, false);
    try testing.expect(result.reasoning_content == null);
    try testing.expectEqualStrings("", result.content);
    try testing.expectEqualStrings(text, splitThinkBlockKeepingMarkup(.text, text, false, false).content);
}

test "split content: Gemma 4 channel tags never reach content" {
    try testing.expectEqualStrings("Hello", splitThinkBlock(.text, "<|channel>thought\nreasoning here<channel|>Hello", true, false).content);
    try testing.expectEqualStrings("Hello", splitThinkBlock(.text, "<|channel>thought\nreasoning<channel|>\nHello", true, false).content);
    try testing.expectEqualStrings("", splitThinkBlock(.text, "<|channel>thought\nstill thinking...", true, false).content);
}

test "splitThinkBlock Gemma 4 channel tags" {
    const result = splitThinkBlock(.text, "<|channel>thought\nmy reasoning<channel|>answer here", false, false);
    try testing.expectEqualStrings("my reasoning", result.reasoning_content.?);
    try testing.expectEqualStrings("answer here", result.content);
}

test "splitThinkBlock Gemma 4 thinking in progress" {
    const result = splitThinkBlock(.text, "<|channel>thought\npartial reasoning", true, false);
    try testing.expectEqualStrings("partial reasoning", result.reasoning_content.?);
    try testing.expectEqualStrings("", result.content);
}

test "splitThinkBlock truncated mid-thinking does not leak channel tag" {
    // Truncation regression: the model emitted the Gemma 4 *content* channel
    // opener (`<|channel>\n…`) directly — no thought block and no `<channel|>`
    // close — then hit the output cap. The raw `<|channel>` control tag must
    // never reach visible content (it used to leak straight through).
    {
        const r = splitThinkBlock(.text, "<|channel>\nThe answer is 42.", true, false);
        try testing.expect(r.reasoning_content == null);
        try testing.expectEqualStrings("The answer is 42.", r.content);
    }
    // Bare dangling opener (cut off right after the tag) → nothing visible.
    {
        const r = splitThinkBlock(.text, "<|channel>", true, false);
        try testing.expectEqualStrings("", r.content);
    }
    {
        const r = splitThinkBlock(.text, "<|channel>\n", true, false);
        try testing.expectEqualStrings("", r.content);
    }
    // The template-injected-but-no-tags case must still pass through untouched.
    {
        const r = splitThinkBlock(.text, "It is currently 8:15 AM PDT.", true, false);
        try testing.expect(r.reasoning_content == null);
        try testing.expectEqualStrings("It is currently 8:15 AM PDT.", r.content);
    }
}

test "splitThinkBlock trailing unclosed thought opener does not leak (Gemma 12B pi regression)" {
    // Gemma 4 12B answers in prose, then opens a NEW thought channel right
    // before the turn ends (its known channel-thought tail behavior). The raw
    // `<|channel>thought` opener — and any unclosed thought text after it —
    // must never reach visible content; pi rendered the literal tag to users.
    {
        // Bare trailing opener, nothing after.
        const r = splitThinkBlock(.text, "Here is the design.\n<|channel>thought", true, false);
        try testing.expectEqualStrings("Here is the design.", r.content);
        try testing.expect(r.reasoning_content == null);
    }
    {
        // Trailing opener with unclosed thought text → thought is reasoning.
        const r = splitThinkBlock(.text, "Here is the design.\n<|channel>thought\nI should now write the file", true, false);
        try testing.expectEqualStrings("Here is the design.", r.content);
        try testing.expectEqualStrings("I should now write the file", r.reasoning_content.?);
    }
    {
        // Same shape for the <think> family.
        const r = splitThinkBlock(.text, "Done.\n<think>wait, maybe I", true, false);
        try testing.expectEqualStrings("Done.", r.content);
        try testing.expectEqualStrings("wait, maybe I", r.reasoning_content.?);
    }
}

test "split content: trailing unclosed thought opener does not leak" {
    // The visible text must be truncated at a trailing unclosed opener (the
    // tag and dangling thought are reasoning, never content).
    try testing.expectEqualStrings("Here is the design.", splitThinkBlock(.text, "Here is the design.\n<|channel>thought", true, false).content);
    try testing.expectEqualStrings("Here is the design.", splitThinkBlock(.text, "Here is the design.\n<|channel>thought\nI should now write", true, false).content);
    try testing.expectEqualStrings("Done.", splitThinkBlock(.text, "Done.\n<think>hmm", true, false).content);
}

test "trimLeakedToolMarkup cuts at the first unparsed tool-call opener" {
    // Untouched when there is no marker (the overwhelmingly common case —
    // the returned slice must be the input itself, not a trimmed copy).
    try testing.expectEqualStrings("plain prose", trimLeakedToolMarkup(.text, "plain prose"));
    try testing.expectEqualStrings("ends in a tag <b>", trimLeakedToolMarkup(.text, "ends in a tag <b>"));

    // Every wrapper family cuts, and the trailing whitespace before the
    // marker goes with it.
    try testing.expectEqualStrings("Done.", trimLeakedToolMarkup(.text, "Done.\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"x\">"));
    try testing.expectEqualStrings("Done.", trimLeakedToolMarkup(.text, "Done.\n<tool_call>{}"));
    try testing.expectEqualStrings("Done.", trimLeakedToolMarkup(.text, "Done.\n<tool_calls>"));

    // A marker with nothing before it leaves nothing behind — a bare marker
    // is not an answer (live: DSV4 answered a question and then emitted a
    // lone `<｜DSML｜` with no call behind it).
    try testing.expectEqualStrings("", trimLeakedToolMarkup(.text, "\n\n<｜DSML｜\n"));

    // Earliest marker wins when several families appear.
    try testing.expectEqualStrings("a", trimLeakedToolMarkup(.text, "a<tool_call>b<｜DSML｜c"));
}

test "in-thought tool markup never rides out as reasoning" {
    // Live 2026-08-01 (DeepSeek-V4-Flash-0731 agent session): the model
    // emitted a complete DSML call INSIDE its think block, closed the block,
    // then issued a different call in content. parseToolCalls works on the
    // post-think text, so the in-thought call is deliberately skipped — but
    // it rode out verbatim in reasoning_content, and the client round-tripped
    // it into every later prompt.
    const raw = "Let me check the directory.<｜DSML｜tool_calls>\n" ++
        "<｜DSML｜invoke name=\"listFiles\">\n" ++
        "<｜DSML｜parameter name=\"path\" string=\"true\">quake</｜DSML｜parameter>\n" ++
        "</｜DSML｜invoke>\n</｜DSML｜tool_calls></think>I'll build it.";
    const split = splitThinkBlock(.text, raw, true, true);
    try testing.expectEqualStrings("Let me check the directory.", split.reasoning_content.?);
    try testing.expectEqualStrings("I'll build it.", split.content);

    // Reasoning that is NOTHING but markup reports no reasoning at all.
    const only_markup = splitThinkBlock(.text, "<｜DSML｜tool_calls>\n</｜DSML｜tool_calls></think>answer", true, true);
    try testing.expectEqual(@as(?[]const u8, null), only_markup.reasoning_content);
    try testing.expectEqualStrings("answer", only_markup.content);
}

test "a tool marker split across tokens is only visible once concatenated" {
    // The streaming tools flush holds a tail that looked like a tool call and
    // ships it when nothing parses. DSV4 spells the DSML marker as `<` then
    // `｜DSML｜` (two tokens), so a per-token filter sees neither piece as a
    // marker and both went out as visible content (live 2026-08-01). The
    // flush concatenates first for exactly this reason.
    const pieces = [_][]const u8{ "My name is", "<", "｜DSML｜", "\n" };
    var joined: [64]u8 = undefined;
    var n: usize = 0;
    for (pieces) |p| {
        @memcpy(joined[n .. n + p.len], p);
        n += p.len;
    }
    for (pieces) |p| try testing.expectEqualStrings(p, trimLeakedToolMarkup(.text, p));
    try testing.expectEqualStrings("My name is", trimLeakedToolMarkup(.text, joined[0..n]));
}

test "splitThinkBlock re-opened thought opener right after close does not leak" {
    // 2026-06-19 live regression (gemma-4): the model closed its thought
    // channel and IMMEDIATELY re-opened a fresh one with nothing between, then
    // the turn ended. The leading-strip consumed the first closed block,
    // leaving the bare re-opened opener at pos 0 of the remainder — it must
    // still vanish, and `<|channel>thought` must never be mis-stripped as a
    // CONTENT channel (`<|channel>`), which leaked a glued "thought".
    {
        const r = splitThinkBlock(.text, "<|channel>thought\nLet me plan.<channel|>\n<|channel>thought\n", true, false);
        try testing.expectEqualStrings("", r.content);
        try testing.expectEqualStrings("Let me plan.", r.reasoning_content.?);
    }
    {
        // <think> family equivalent.
        const r = splitThinkBlock(.text, "<think>plan</think>\n<think>", true, false);
        try testing.expectEqualStrings("", r.content);
    }
    {
        // Content BETWEEN the close and the re-open must survive the cut.
        const r = splitThinkBlock(.text, "<|channel>thought\nPlan.<channel|>\nReady.<|channel>thought\n", true, false);
        try testing.expectEqualStrings("Ready.", r.content);
    }
}

test "split content: re-opened thought opener right after close does not leak" {
    // Same regression, content side — this is the exact form that reached
    // chat-history.json (`<|channel>thought\n` as the whole content).
    try testing.expectEqualStrings("", splitThinkBlock(.text, "<|channel>thought\nLet me plan.<channel|>\n<|channel>thought\n", true, false).content);
    try testing.expectEqualStrings("Ready.", splitThinkBlock(.text, "<|channel>thought\nPlan.<channel|>\nReady.<|channel>thought\n", true, false).content);
    try testing.expectEqualStrings("", splitThinkBlock(.text, "<think>plan</think>\n<think>", true, false).content);
}

test "streamShouldBufferForTools: empty + plain prose" {
    try testing.expect(!streamShouldBufferForTools(.text, ""));
    try testing.expect(!streamShouldBufferForTools(.text, "hello world"));
    try testing.expect(!streamShouldBufferForTools(.text, "Let me look at this."));
}

test "streamShouldBufferForTools: trailing partial prefixes of <tool" {
    // The exact regression from the screenshot: model emits `<tool` as a
    // single BPE token, server must buffer instead of streaming it as
    // content (so the next token can either complete the open or be flushed
    // together as harmless prose).
    try testing.expect(streamShouldBufferForTools(.text, "<"));
    try testing.expect(streamShouldBufferForTools(.text, "<t"));
    try testing.expect(streamShouldBufferForTools(.text, "<to"));
    try testing.expect(streamShouldBufferForTools(.text, "<too"));
    try testing.expect(streamShouldBufferForTools(.text, "<tool"));
    try testing.expect(streamShouldBufferForTools(.text, "Let me look at the CLI help:\n<tool"));
}

test "streamShouldBufferForTools: bare <tool> open (DSV4)" {
    try testing.expect(streamShouldBufferForTools(.text, "<tool>"));
    try testing.expect(streamShouldBufferForTools(.text, "<tool>{\"name\":\"shell\""));
    try testing.expect(streamShouldBufferForTools(.text, "<tool name=\"shell\">"));
    try testing.expect(streamShouldBufferForTools(.text, "hello <tool>{}"));
}

test "streamShouldBufferForTools: canonical <tool_call*> opens" {
    try testing.expect(streamShouldBufferForTools(.text, "<tool_call>"));
    try testing.expect(streamShouldBufferForTools(.text, "<tool_call>{\"name\":"));
    try testing.expect(streamShouldBufferForTools(.text, "<tool_calls>"));
    try testing.expect(streamShouldBufferForTools(.text, "<tool_request>"));
    try testing.expect(streamShouldBufferForTools(.text, "prose first then <tool_call>"));
}

test "streamShouldBufferForTools: false positives — <toolkit> etc." {
    // `<toolkit>` and `<toolbar>` have `<tool` as a prefix but the char
    // after is `k` / `b` — not a tag terminator. Must NOT buffer.
    try testing.expect(!streamShouldBufferForTools(.text, "here is <toolkit>"));
    try testing.expect(!streamShouldBufferForTools(.text, "here is <toolbar>"));
    try testing.expect(!streamShouldBufferForTools(.text, "HTML: <toolset>"));
    // But a later real `<tool>` should still trip detection:
    try testing.expect(streamShouldBufferForTools(.text, "HTML: <toolset> then <tool>{"));
}

test "streamShouldBufferForTools: raw JSON shape" {
    try testing.expect(streamShouldBufferForTools(.text, "{\"name\":\"shell\",\"arguments\":{}}"));
    try testing.expect(streamShouldBufferForTools(.text, "{\"name\":\"shell\""));
    // JSON without `"name"` shouldn't false-trigger; a `{` that may still grow into `{"name"` waits, as the whole reply
    // cuts the call's JSON from the content.
    try testing.expect(streamShouldBufferForTools(.text, "{"));
    try testing.expect(streamShouldBufferForTools(.text, "{\"na"));
    try testing.expect(!streamShouldBufferForTools(.text, "{\"foo\":1}"));
}

test "streamThinkGate: template-opened thinking holds tag-free prose" {
    // The Claude Code leak class: with the opener injected by the template,
    // the model's prose has NO tags — it must still be held, never flushed as
    // visible text.
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate2(.text, "The user is asking about their system specs.", true, false, true));
    // …and split exactly when the close tag arrives.
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGate2(.text, "The user is asking.\n</think>\n\nI don't have direct access.", true, false, true));
    // Without a template opener or literal opener, tag-free prose flushes immediately.
    try testing.expectEqual(StreamThinkGate.flush_text, streamThinkGate2(.text, "The user is asking about their system specs.", true, false, false));
}

test "streamThinkGate: after the split, prose flushes (hidden-answer guard)" {
    try testing.expectEqual(StreamThinkGate.flush_text, streamThinkGate(.text, "The visible answer streams normally.", true, true));
}

test "streamThinkGate: explicit openers hold even with thinking off or closed" {
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate(.text, "Sure.<|channel>thought\nlet me reconsider", true, true));
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate(.text, "<think>hmm", false, false));
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGate(.text, "<|channel>thought\nplan<channel|>done", false, false));
}

test "streamThinkGate: partial opener at the buffer tail holds" {
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate(.text, "The answer is 391.\n<|channel>", false, false));
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate(.text, "Done. <thi", false, false));
}

test "streamThinkGate: plain prose with thinking off flushes" {
    try testing.expectEqual(StreamThinkGate.flush_text, streamThinkGate(.text, "17 × 23 = 391.", false, false));
}

test "streamThinkGate: a prompt-opened block is held even with thinking OFF" {
    // LFM2.5 renders `…assistant\n<think>` UNCONDITIONALLY — there is no
    // enable_thinking branch in its template, so the model always reasons and
    // the opener is never in the OUTPUT. The gate saw tag-free prose with
    // thinking off and flushed the entire chain-of-thought as the answer
    // (live 2026-08-04, streaming only — non-streaming strips it because the
    // `</think>` is present by the time the text is split).
    //
    // Whether the prompt ends inside a think block is a fact about the
    // RENDERED BYTES, not about our request flag, which is why it needs its
    // own argument rather than riding `enable_thinking`.
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate2(.text, "The user wants me to say hi in 5 words.", false, false, true));
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGate2(.text, "The user wants 5 words.</think>Hi there, how are you?", false, false, true));

    // Containment, both directions. Same buffers with the prompt flag FALSE
    // behave exactly as before — every other family's template renders the
    // closed `<think></think>` signature (or no tag) when thinking is off, so
    // `promptTailOpensThink` is false for them and this term can never fire.
    try testing.expectEqual(StreamThinkGate.flush_text, streamThinkGate2(.text, "The user wants me to say hi in 5 words.", false, false, false));
    // And once the block has closed, a prompt-opened flag must not re-hold the
    // visible answer — that would hide every reply after the first.
    try testing.expectEqual(StreamThinkGate.flush_text, streamThinkGate2(.text, "Hi there, how are you?", false, true, true));
}

test "unstreamedReasoning: only the remainder, and never a resend" {
    try testing.expectEqualStrings("cde", unstreamedReasoning("abcde", 2).?);
    try testing.expectEqualStrings("abcde", unstreamedReasoning("abcde", 0).?);
    // Nothing new since the last delta.
    try testing.expect(unstreamedReasoning("abcde", 5) == null);
    // The split SHRANK (a tool marker appeared mid-thought and the leaked-markup
    // cut took the tail). Deltas cannot be retracted, so send nothing more —
    // resending from the top would duplicate the whole thought.
    try testing.expect(unstreamedReasoning("ab", 5) == null);
    try testing.expect(unstreamedReasoning("", 0) == null);
}

test "streamTailIsReasoning: an unopened block was content all along" {
    // Gemma 4 with enable_thinking:true answering "391" directly — no opener
    // in the prompt (its template renders a bare `<|turn>model\n`) and none in
    // the output. Streamed, the whole answer arrived as reasoning_content with
    // EMPTY content while non-streaming returned it as content (live
    // 2026-08-04). Content is the correct reading: nothing ever opened.
    try testing.expect(!streamTailIsReasoning(true, false, false));

    // A template-opened block that never closed IS reasoning — the truncated
    // thought must not leak into content (Qwen/LFM2.5 pre-inject the opener).
    try testing.expect(streamTailIsReasoning(true, true, false));
    // A model-emitted opener is the same evidence (Gemma's `<|channel>thought`,
    // a `<think>` the model writes itself), even with no prompt opener.
    try testing.expect(streamTailIsReasoning(true, false, true));
    // Already closed and split ⇒ the tail is the visible answer.
    try testing.expect(!streamTailIsReasoning(false, true, true));
}

test "cutThoughtDelta: a thought cut at its opener delivers nothing, as the split does" {
    // `max_tokens: 1` on a model that opens its own block: the stream holds only the seeded opener.
    try testing.expectEqualStrings("", cutThoughtDelta(.text, "<think>", false, false));
    try testing.expectEqualStrings("", cutThoughtDelta(.text, "<|channel>thought", false, false));
    try testing.expectEqualStrings("", splitThinkBlock(.text, "<think>", true, false).reasoning_content orelse "");
    // A prompt-opened thought cut before its first word, and one cut after it.
    try testing.expectEqualStrings("", cutThoughtDelta(.text, "\n", false, false));
    try testing.expectEqualStrings("Ok", cutThoughtDelta(.text, "\nOk", false, false));
    // Once the opener is consumed, the same bytes are the thought's own text.
    try testing.expectEqualStrings("<think>", cutThoughtDelta(.text, "<think>", true, false));
    // After a delta shipped, the held run (withheld whitespace, a partial close) goes out as is.
    try testing.expectEqualStrings(" \n</thi", cutThoughtDelta(.text, " \n</thi", true, true));
}

test "promptTailOpensThink does not match Gemma's channel opener" {
    // The containment boundary for the prompt-opened-think stream arm: it
    // detects the close with `</think>` ONLY, which is sound exactly because
    // the flag can only be set by a `<think`-family opener. Gemma 4 opens with
    // `<|channel>thought` and closes with `<channel|>`, so it never enters
    // that arm and its streaming is byte-unchanged.
    //
    // If `thinkOpenTagLenAt` ever grows the channel opener, this test fails —
    // and `server.zig`'s arm then needs `<channel|>` in its close check, or a
    // Gemma turn would be held forever waiting for a tag that never arrives.
    try testing.expect(!promptTailOpensThink("<|turn>model\n<|channel>thought\n"));
    try testing.expect(!promptTailOpensThink("<|turn>model\n"));
    // The `<think>` family it DOES match.
    try testing.expect(promptTailOpensThink("<|im_start|>assistant\n<think>"));
}

test "streamThinkGate: the 3-arg form is the 4-arg form with no prompt opener" {
    // The old signature is kept as the no-prompt-opener case so every existing
    // call site and test pins the SAME behavior it always did.
    const cases = [_][]const u8{
        "The user is asking about their system specs.",
        "The user is asking.\n</think>\n\nI don't have direct access.",
        "<think>hmm",
        "17 × 23 = 391.",
        "The answer is 391.\n<|channel>",
    };
    for (cases) |c| {
        for ([_]bool{ true, false }) |think| {
            for ([_]bool{ true, false }) |closed| {
                try testing.expectEqual(streamThinkGate(.text, c, think, closed), streamThinkGate2(.text, c, think, closed, false));
            }
        }
    }
}

test "split content: trailing <channel|> close-marker spam never leaks (degenerate model output)" {
    // Live soak capture (record 2151, a Gemma reasoning variant): the model emitted
    // reasoning, one <channel|> close, a scrap of content, then SPAMMED 16 more bare
    // <channel|> close markers. The leading cut takes the FIRST close, and the
    // trailing-open cut only handles unclosed OPENERS — so the 16 stray CLOSE markers
    // leaked into visible content. A close marker is never valid at the tail of
    // content; trailing closers (and openers) are trimmed so <channel|> can't leak.
    const text = "Reasoning here about the file.\n<channel|>`glob` `./game.js`\n\n" ++
        "<channel|><channel|><channel|><channel|><channel|>";
    // Template-opened: leading close splits reasoning from content and trailing spam is trimmed.
    const opened_content = splitThinkBlock(.text, text, true, true).content;
    try testing.expect(std.mem.indexOf(u8, opened_content, "<channel|>") == null);
    try testing.expect(std.mem.indexOf(u8, opened_content, "glob") != null);
    // Unopened (Rule 1): normalize + split strips all orphan <channel|> closers while keeping content visible.
    const norm = (try normalizeEmbeddedThinkBlocks(.text, testing.allocator, text, false)).?;
    defer testing.allocator.free(norm);
    const unopened = splitThinkBlock(.text, norm, true, false);
    try testing.expect(unopened.reasoning_content == null);
    try testing.expect(std.mem.indexOf(u8, unopened.content, "<channel|>") == null);
    try testing.expect(std.mem.indexOf(u8, unopened.content, "glob") != null);
}

test "split content: trailing </think> close spam never leaks" {
    const text = "<think>plan</think>The answer.</think></think></think>";
    const content = splitThinkBlock(.text, text, true, false).content;
    try testing.expect(std.mem.indexOf(u8, content, "</think>") == null);
    try testing.expect(std.mem.indexOf(u8, content, "The answer.") != null);
}

test "splitThinkBlock content never keeps trailing channel close spam" {
    const text = "<|channel>thought\nplan<channel|>\n<|channel>\nThe answer.<channel|><channel|><channel|>";
    const split = splitThinkBlock(.text, text, true, false);
    try testing.expect(std.mem.indexOf(u8, split.content, "<channel|>") == null);
    try testing.expect(std.mem.indexOf(u8, split.content, "The answer.") != null);
}

test "streamThinkGate holds a partial re-opened <think at the tail" {
    // Template-opened thinking: reasoning streams in with no literal opener.
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate2(.text, "partial reasoning", true, false, true));
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGate2(.text, "reasoning</think>ans", true, false, true));
    // Mid-text re-open arriving token by token: the partial tail must hold the
    // flush (leaking "<thin" into visible text is the tag-leak class).
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate(.text, "visible<thin", false, true));
    // Prose that merely mentions "<think about it" is NOT a partial opener.
    try testing.expectEqual(StreamThinkGate.flush_text, streamThinkGate(.text, "let's <think about it", false, true));
}

test "streamShouldBufferForTools: lone DSML closer holds, ordinary closing tags flush" {
    try testing.expect(streamShouldBufferForTools(.text, "Done.\n\n</｜DSML｜ parameter>"));
    try testing.expect(streamShouldBufferForTools(.text, "Done. </"));
    try testing.expect(streamShouldBufferForTools(.text, "Done. </｜DS"));
    try testing.expect(streamShouldBufferForTools(.text, "Done. </｜DSML\xef\xbd"));
    try testing.expect(!streamShouldBufferForTools(.text, "Use </div> here"));
    try testing.expect(!streamShouldBufferForTools(.text, "a </b> then more"));
    try testing.expectEqualStrings("Done.", trimLeakedToolMarkup(.text, "Done.\n\n</｜DSML｜ calls>"));
}

test "streamShouldBufferForTools: DSML marker and partial fullwidth prefixes hold" {
    try testing.expect(streamShouldBufferForTools(.text, "Sure.\n\n<｜DSML｜tool_calls>"));
    try testing.expect(streamShouldBufferForTools(.text, "<｜DSML｜invoke name=\"x\">"));
    // partial fullwidth-bar prefix at the tail — next token may complete it
    try testing.expect(streamShouldBufferForTools(.text, "answer text <｜DSML"));
    try testing.expect(streamShouldBufferForTools(.text, "answer text <｜"));
    // plain prose with a fullwidth bar elsewhere must NOT hold
    try testing.expect(!streamShouldBufferForTools(.text, "the ｜ character is fun"));
}

test "streamShouldBufferForTools: every prefix of a bare <invoke> call holds; prose releases" {
    const text = "<function_calls>\n<invoke name=\"bash\">\n<parameter name=\"command\">ls</parameter>\n</invoke>\n</function_calls>";
    for ([_]usize{ 0, std.mem.indexOf(u8, text, "<invoke").? }) |start| {
        var end = start + 2;
        while (end <= text.len) : (end += 1) {
            testing.expect(streamShouldBufferForTools(.text, text[start..end])) catch |e| {
                std.debug.print("gate flushed a prefix of an accepted call: '{s}'\n", .{text[start..end]});
                return e;
            };
        }
    }
    try testing.expect(!streamShouldBufferForTools(.text, "I <invoked> the <function_callback> helper"));
}

test "ThinkScan: incremental gate matches the fresh gate at every prefix length" {
    // The gate is O(buffer) per token today (measured 47.99 us/token at 113 KB
    // with no close in the buffer), i.e. O(n^2) over a reasoning block. A
    // cursor makes it O(new bytes) — but only if it is EXACT, and the failure
    // a naive cursor introduces is a marker split across two token arrivals.
    // Feeding prefix-by-prefix IS that case, at every possible split point.
    const corpus = [_][]const u8{
        "plain visible prose with no markup at all",
        "<think>reasoning here</think>the answer",
        // A </think> inside a tool ARGUMENT is payload, not a block close.
        "<think>plan<tool_call>f<arg_key>k</arg_key><arg_value>closes with </think> inside</arg_value></tool_call>done</think>visible",
        "<|channel>thought hidden<channel|>visible",
        "prose where a < b and nothing else happens",
        "trailing partial opener at the end <thi",
        "trailing partial close </thin",
    };
    const flags = [_][2]bool{ .{ true, false }, .{ false, false }, .{ false, true } };
    for (corpus) |full| {
        for (flags) |f| {
            const enable_thinking = f[0];
            const prompt_opened = f[1];
            var scan: ThinkScan = .{ .reading = .text };
            var n: usize = 0;
            while (n <= full.len) : (n += 1) {
                const buf = full[0..n];
                const want = streamThinkGate2(.text, buf, enable_thinking, false, prompt_opened);
                const got = streamThinkGateScan(buf, enable_thinking, false, prompt_opened, &scan);
                if (want != got) {
                    std.debug.print("prefix {d} of \"{s}\" (think={}, opened={}): {any} != {any}\n", .{ n, full, enable_thinking, prompt_opened, got, want });
                    return error.IncrementalGateDiverged;
                }
            }
        }
    }
}

test "ThinkScan: a think tag after a backtick nothing pairs with splits only where the whole reply closes" {
    // The gate holds until the line ends or a closing backtick arrives, so it never splits at a close the rest of the line quotes.
    const corpus = [_][]const u8{
        "use the ` key</think>answer\nmore",
        "use the ` key</think>answer ` more</think>",
        "a ` b </think> c ` d</think>e",
        "a ``` ` b</think>c",
        "x `<think>y` z</think>w",
        "x ` y\n</think>w",
    };
    for (corpus) |full| {
        const want = thoughtClose(.text, full, true);
        var scan: ThinkScan = .{ .reading = .text };
        for (0..full.len + 1) |n| {
            const got = streamThinkGateScan(full[0..n], true, false, true, &scan);
            if (got != .split_think) continue;
            errdefer std.debug.print("prefix {d} of {f}\n", .{ n, std.zig.fmtString(full) });
            try testing.expectEqual(want.?.pos, thoughtClose(.text, full[0..n], true).?.pos);
        }
        // A reply that ends on a backtick nothing pairs is settled by its end, not by the gate.
        if (openCodeSpanStart(full) == null) try testing.expectEqual(streamThinkGate2(.text, full, true, false, true), streamThinkGateScan(full, true, false, true, &scan));
    }
}

test "ThinkScan: per-token work is FLAT in buffer size, not linear" {
    // The whole point. A smaller constant is not the fix — the re-examined
    // span must not grow with the buffer, or a 32K-token thought pays 8x what
    // the 113 KB bench measured.
    var scan: ThinkScan = .{ .reading = .text };
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(testing.allocator);
    var max_span: usize = 0;
    var i: usize = 0;
    while (i < 400) : (i += 1) {
        // A think block that never closes — the expensive arm of the bench.
        try buf.appendSlice(testing.allocator, if (i == 0) "<think>" else "token words and more ");
        _ = streamThinkGateScan(buf.items, true, false, false, &scan);
        if (i > 0 and scan.last_scan_span > max_span) max_span = scan.last_scan_span;
    }
    try testing.expect(buf.items.len > 8_000);
    // Bounded by one token's bytes plus the trailing partial-marker candidate.
    try testing.expect(max_span <= 64);

    // A growing partial marker at the tail is re-examined, and only it.
    var scan2: ThinkScan = .{ .reading = .text };
    var buf2 = std.ArrayList(u8).empty;
    defer buf2.deinit(testing.allocator);
    try buf2.appendSlice(testing.allocator, "<think>");
    var j: usize = 0;
    while (j < 500) : (j += 1) try buf2.appendSlice(testing.allocator, "filler ");
    _ = streamThinkGateScan(buf2.items, true, false, false, &scan2);
    for ("</think:opensou") |c| {
        try buf2.append(testing.allocator, c);
        _ = streamThinkGateScan(buf2.items, true, false, false, &scan2);
        try testing.expect(scan2.last_scan_span <= 64);
    }

    // In `.call_token`, split plain pieces spelling `<tool_call>` must not latch `saw_tool_marker` into O(N^2) rescans.
    var scan3: ThinkScan = .{ .reading = .call_token };
    var buf3 = std.ArrayList(u8).empty;
    defer buf3.deinit(testing.allocator);
    try buf3.appendSlice(testing.allocator, Reading.call_token.open());
    var k: usize = 0;
    while (k < 400) : (k += 1) try buf3.appendSlice(testing.allocator, "filler ");
    _ = streamThinkGateScan(buf3.items, true, false, false, &scan3);
    for ([_][]const u8{ "<tool", "_cal", "l>", " more words", " still flat" }) |piece| {
        try buf3.appendSlice(testing.allocator, piece);
        _ = streamThinkGateScan(buf3.items, true, false, false, &scan3);
        try testing.expect(scan3.last_scan_span <= 64);
    }
}

test "ThinkScan: reset() re-arms the cursor when the stream buffer is cleared" {
    // The buffer is NOT append-only — the stream loop trims and resets it at
    // every emit. A stale cursor then points past the end or into different
    // bytes, which is the second failure mode a naive cursor introduces.
    var scan: ThinkScan = .{ .reading = .text };
    const first = "<think>reasoning</think>";
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGateScan(first, true, false, false, &scan));
    scan.reset();
    // Same scan struct, fresh (shorter) buffer: must not carry the old close.
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGateScan("<think>more", true, false, false, &scan));
}

test "ToolHoldScan and ThoughtScan: incremental verdicts match the full rescan at every split" {
    const corpus = [_][]const u8{
        "plain visible prose with no markup at all",
        "<think>reasoning here</think>the answer",
        "<think>plan <tool_call>f</tool_call> done",
        "<think>use `<function name=\"x\">` here\n<param>a</param> then <function name=\"shell\">",
        "<think>say <function foo> then <function bar baz> and <functional> and <function\tname=\"\"> end",
        "<think>x <function name=> <param a> y <function name=\"s\"> z",
        "<think>a < b, <functio, <tool, <toolkit>, <tools> end</think>ok",
        "<think>write <invoke> then <invoked> and <invoke name=\"a\"><parameter name=\"b\">1</parameter></invoke>",
        "<think>note </invoke> and <parameter x> only",
        "<think>call <function_calls><invoke name=\"a\"></invoke></function_calls>",
        "{\"name\":\"shell\",\"arguments\":{}}",
        "{\"a\":1} and later \"name\" appears",
        "<think>dsml <\xef\xbd\x9cDSML\xef\xbd\x9ctool_calls> and </\xef\xbd\x9cDSML\xef\xbd\x9c end",
        "<|channel>thought plan<channel|>visible <tool_call>{\"name\":\"x\"}</tool_call>",
        "<think>  \n  spaced   </think>  after",
        "<think>a</think>b<think>c <function name=\"q\"> <param>",
        "<think>\n\n  <think>nested",
        comptime (Reading.token.open() ++ "plan <tool_call>spelled</tool_call> and <channel|> tail" ++ Reading.token.close() ++ "answer " ++ Reading.token.lead() ++ "<tool_call>f</tool_call>"),
        comptime (Reading.token.open() ++ "plan <｜DSML｜ calls> text" ++ Reading.token.close() ++ "answer"),
    };
    for (corpus, 0..) |raw, i| try expectIncrementalGatesAgree(raw, i);
}

test "ToolHoldScan and ThoughtScan: per-token work does not grow with the reply" {
    var hold: ToolHoldScan = .{ .reading = .text };
    var thought: ThoughtScan = .{ .think = .{ .reading = .text } };
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(testing.allocator);
    var max_hold: usize = 0;
    var max_thought: usize = 0;
    var i: usize = 0;
    while (i < 20_000) : (i += 1) {
        const token = if (i == 0) "<think>" else if (i % 50 == 0) " <functional> <function foo> " else "reasoning words ";
        try buf.appendSlice(testing.allocator, token);
        try testing.expect(!streamShouldBufferForToolsScan(buf.items, &hold));
        _ = heldThoughtSoFarScan(buf.items, false, false, &hold, &thought);
        if (i == 0) continue;
        max_hold = @max(max_hold, hold.last_scan_span);
        max_thought = @max(max_thought, thought.last_scan_span);
    }
    try testing.expect(buf.items.len > 300_000);
    // One token plus the longest marker's overlap, not the 300 KB reply.
    try testing.expect(max_hold <= 64);
    try testing.expect(max_thought <= 128);
}

test "streaming content agrees with the non-streaming split on leading whitespace" {
    // LFM2.5 class: the template opens <think> unconditionally, so the first
    // generated token is the newline pair after the closer. The non-streaming
    // split drops it; the stream must reach the same bytes.
    const out = "\n\nOne, two, three.";
    const expected = splitThinkBlock(.text, out, true, false).content;
    try testing.expectEqualStrings("One, two, three.", expected);

    const tokens = [_][]const u8{ "\n\n", "One", ", two", ", three." };
    var streamed: std.ArrayList(u8) = .empty;
    defer streamed.deinit(testing.allocator);
    var content_started = false;
    for (tokens) |tt| {
        const emit = streamContentLead(tt, content_started);
        if (emit.len == 0) continue;
        content_started = true;
        try streamed.appendSlice(testing.allocator, emit);
    }
    try testing.expectEqualStrings(expected, streamed.items);
}
test "streamContentLead never touches whitespace inside the answer" {
    // Only the LEAD is suppressed: once anything visible has been sent, a
    // newline token is ordinary content (markdown paragraphs, code blocks).
    try testing.expectEqualStrings("\n\n", streamContentLead("\n\n", true));
    try testing.expectEqualStrings("  x", streamContentLead("  x", true));
    // And a lead that is not whitespace is untouched.
    try testing.expectEqualStrings("Hello", streamContentLead("Hello", false));
    // The lead of a token that carries text goes too, as the split trims it.
    try testing.expectEqualStrings("Hello", streamContentLead("\nHello", false));
    try testing.expectEqualStrings("\nHello", streamContentLead("\nHello", true));
}

test "streamShouldBufferForTools: EVERY growing prefix of <function holds" {
    const marker = "<function";
    var i: usize = 2;
    while (i <= marker.len) : (i += 1) {
        try testing.expect(streamShouldBufferForTools(.text, marker[0..i]));
    }
    try testing.expect(streamShouldBufferForTools(.text, "<function=shell>"));
}

test "streamShouldBufferForTools: false positive — bare <function> or attribute <function name=...> releases" {
    const release = [_][]const u8{
        "<functional",
        "<function-like>",
        "<function>",
        "<function foo>",
        "<function >",
        "<function name=\"shell\">",
        "here is <function>",
        "Wrap it in a <functional> block",
        "Use a <function foo> block to wrap it, then carry on writing prose.",
    };
    for (release) |buf| {
        testing.expect(!streamShouldBufferForTools(.text, buf)) catch |e| {
            std.debug.print("expected RELEASE, got hold: '{s}'\n", .{buf});
            return e;
        };
    }
}

test "a model-opened think block latches from its own opener token" {
    // Both openers are dropped from visible deltas as channel markers, so without
    // this latch the whole thought streams as the answer (LFM2.5-8B-A1B, Gemma 4).
    try std.testing.expectEqualStrings("<think>", modelThinkOpener(.text, false, "<think>").?);
    try std.testing.expectEqualStrings("<think>", modelThinkOpener(.text, false, "<think>\n").?);
    try std.testing.expectEqualStrings("<|channel>thought", modelThinkOpener(.text, true, "thought").?);
    try std.testing.expect(modelThinkOpener(.text, false, "thought") == null);
    // Prose that merely BEGINS with the word is not the opener token.
    try std.testing.expect(modelThinkOpener(.text, true, "thoughts") == null);
    try std.testing.expect(modelThinkOpener(.text, true, "\n") == null);
    try std.testing.expect(modelThinkOpener(.text, false, "<think>x") == null);
}

test "heldThoughtSoFar: a held thought streams only while its start cannot move" {
    try testing.expectEqualStrings("The user asks", heldThoughtSoFar(.text, "The user asks\n</thi", true, false).?);
    try testing.expectEqualStrings("plan", heldThoughtSoFar(.text, "<think>plan", false, true).?);
    try testing.expect(heldThoughtSoFar(.text, "Done. <think>plan", true, true) == null);
    try testing.expect(heldThoughtSoFar(.text, "Done. <th", true, true) == null);
}

test "normalizeEmbeddedThinkBlocks: a closer cut from a part splits it, and the parts around the thoughts are joined" {
    const raw = "Sure.<think>hmm</think>X</think>Y<think>q</think>\n\nDone.\n";
    const plain = (try normalizeEmbeddedThinkBlocks(.text, testing.allocator, raw, false)).?;
    defer testing.allocator.free(plain);
    try testing.expectEqualStrings("Sure.\nX" ++ "Y\nDone.", splitThinkBlock(.text, plain, true, false).content);
}

test "thoughtClose: token readings close live after a quoted opener instead of deferring to end of reply" {
    const quoted_cases = [_][]const u8{
        "quote <tool_call> here now",
        "quote <｜DSML｜ here",
    };
    for ([_]Reading{ .token, .call_token, .dsml }) |reading| {
        for (quoted_cases) |prefix| {
            const buf = try std.mem.concat(testing.allocator, u8, &.{ prefix, reading.close(), "answer tokens" });
            defer testing.allocator.free(buf);
            const live = thoughtClose(reading, buf, false) orelse return error.ThoughtCloseDeferred;
            try testing.expectEqual(prefix.len, live.pos);
            try testing.expectEqual(reading.close().len, live.len);
            try testing.expect(!live.is_channel);
        }
    }
    // Text reading keeps deferring after a call opener until the reply ends.
    try testing.expect(thoughtClose(.text, "quote <tool_call> here now</think>answer", false) == null);
    try testing.expect(thoughtClose(.text, "quote <tool_call> here now</think>answer", true) != null);
}

test "openThoughtFlush and settledReasoning hold back trailing tabs and carriage returns" {
    try testing.expectEqualStrings("plan", settledReasoning(.text, "plan\t"));
    try testing.expectEqualStrings("plan", settledReasoning(.text, "plan\r"));
    try testing.expectEqualStrings("plan", settledReasoning(.text, "plan \t\r\n"));
    try testing.expectEqual(@as(usize, "plan".len), openThoughtFlush(.text, "plan\t", false).ship);
    try testing.expectEqual(@as(usize, "plan".len), openThoughtFlush(.text, "plan\r", false).ship);
    try testing.expectEqual(@as(usize, "plan\tmore".len), openThoughtFlush(.text, "plan\tmore", false).ship);
}

test "reasoningTokenCount: counts split thought tokens without tag/content collisions or tok.encode fallback" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena, &.{ "<think>", "</think>", "<tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    // Add merged vocab tokens so any accidental tok.encode fallback would return a smaller merged count.
    try tok.vocab.put("ab", 300);
    try tok.id_to_token.put(300, "ab");
    try tok.merge_ranks.put(.{ .left = "a", .right = "b" }, 0);
    try tok.vocab.put("cd", 301);
    try tok.id_to_token.put(301, "cd");
    try tok.merge_ranks.put(.{ .left = "c", .right = "d" }, 1);
    try tok.vocab.put("ok", 302);
    try tok.id_to_token.put(302, "ok");
    try tok.merge_ranks.put(.{ .left = "o", .right = "k" }, 2);
    try tok.vocab.put("think", 303);
    try tok.id_to_token.put(303, "think");
    const open_id = tok.special_tokens.get("<think>").?;
    const close_id = tok.special_tokens.get("</think>").?;
    const reading = readingOf(&tok);
    try testing.expectEqual(Reading.call_token, reading);

    // (a) Thought text "think" inside <think>think</think>ok split into 5 tokens -> 5 (never 1 inside `<think>`).
    const gen_a = [_]u32{ open_id, 't', 'h', 'i', 'n', 'k', close_id, 302 };
    try testing.expectEqual(@as(usize, 5), try reasoningTokenCount(a, &tok, reading, false, &gen_a, "think"));
    try testing.expectEqual(@as(usize, 5), try reasoningTokenCount(a, &tok, .text, false, &gen_a, "think"));

    // (b) Prior visible content "ok" (1 token) + thought "o"+"k" (2 tokens) -> 2 (never 1 matching prior content).
    const gen_b = [_]u32{ 302, open_id, 'o', 'k', close_id };
    try testing.expectEqual(@as(usize, 2), try reasoningTokenCount(a, &tok, reading, false, &gen_b, "ok"));
    try testing.expectEqual(@as(usize, 2), try reasoningTokenCount(a, &tok, .text, false, &gen_b, "ok"));

    // (c) Multi-thought <think>a+b</think>mid<think>c+d</think> joined by "\n\n" -> 4 generated tokens
    // (never merged via tok.encode and never billing synthetic "\n\n").
    const gen_c = [_]u32{ open_id, 'a', 'b', close_id, 'm', 'i', 'd', open_id, 'c', 'd', close_id };
    try testing.expectEqual(@as(usize, 4), try reasoningTokenCount(a, &tok, reading, false, &gen_c, "ab\n\ncd"));
    try testing.expectEqual(@as(usize, 4), try reasoningTokenCount(a, &tok, .text, false, &gen_c, "ab\n\ncd"));

    // (d) Split UTF-8 tag_lead (U+FDD1 -> U+FFFD) inside thought counts all 3 generated byte tokens;
    // partial 0xEF right before </think> counts 1 (never counting </think>).
    const gen_d = [_]u32{ open_id, 0xEF, 0xB7, 0x91, close_id, 'x' };
    try testing.expectEqual(@as(usize, 3), try reasoningTokenCount(a, &tok, reading, false, &gen_d, "\u{fffd}"));
    const gen_d2 = [_]u32{ open_id, 0xEF, close_id };
    try testing.expectEqual(@as(usize, 1), try reasoningTokenCount(a, &tok, reading, false, &gen_d2, "\xef"));

    // (e) Budget-capped prefix and merged token cut: counts only delivered prefix tokens; empty -> 0; absent -> 0.
    try testing.expectEqual(@as(usize, 2), try reasoningTokenCount(a, &tok, reading, false, &gen_c, "ab"));
    try testing.expectEqual(@as(usize, 1), try reasoningTokenCount(a, &tok, reading, false, &.{ open_id, 300, 'c', close_id }, "a"));
    try testing.expectEqual(@as(usize, 0), try reasoningTokenCount(a, &tok, reading, false, &gen_c, ""));
    try testing.expectEqual(@as(usize, 0), try reasoningTokenCount(a, &tok, reading, false, &gen_c, "zzz"));

    // (f) Template-opened thought (opens_think = true): closed and unclosed.
    try testing.expectEqual(@as(usize, 2), try reasoningTokenCount(a, &tok, reading, true, &.{ 'a', 'b', close_id, 'x' }, "ab"));
    try testing.expectEqual(@as(usize, 2), try reasoningTokenCount(a, &tok, reading, true, &.{ 'a', 'b' }, "ab"));

    // (g) Gemma channel multi-thought & tag word collision ("thought" inside `<|channel>thought\nthought<channel|>`).
    try tok.vocab.put("<|channel>thought\n", 304);
    try tok.id_to_token.put(304, "<|channel>thought\n");
    try tok.vocab.put("<channel|>", 305);
    try tok.id_to_token.put(305, "<channel|>");
    const gen_g = [_]u32{ 304, 't', 'h', 'o', 'u', 'g', 'h', 't', 305, 'm', 304, 'a', 'b', 305 };
    try testing.expectEqual(@as(usize, 9), try reasoningTokenCount(a, &tok, .text, false, &gen_g, "thought\n\nab"));

    // (h) Closed thought trimmed by `trimThoughtMarkup` counts only the delivered prefix tokens.
    const call_id = tok.special_tokens.get("<tool_call>").?;
    const gen_h = [_]u32{ open_id, 'a', 'b', call_id, 'x', '<', '/', 't', 'o', 'o', 'l', '_', 'c', 'a', 'l', 'l', '>', close_id, 'o', 'k' };
    try testing.expectEqual(@as(usize, 2), try reasoningTokenCount(a, &tok, reading, false, &gen_h, "ab"));
}

test "thoughtBodySpans and reasoningTokenCount: template-opened thought containing an inner <think> token keeps leading text through close or end" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena, &.{ "<think>", "</think>", "<tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const open_id = tok.special_tokens.get("<think>").?;
    const close_id = tok.special_tokens.get("</think>").?;
    const reading = readingOf(&tok);
    try testing.expectEqual(Reading.call_token, reading);

    // Closed inner opener in a template-opened thought (.text and .call_token).
    const closed_text = " " ++ "<think>xy\n</think>ans";
    const closed_spans = try thoughtBodySpans(.text, a, closed_text, true);
    defer a.free(closed_spans);
    try testing.expectEqual(@as(usize, 1), closed_spans.len);
    try testing.expectEqualStrings("<think>xy", closed_text[closed_spans[0].from..closed_spans[0].to]);

    const closed_tok_text = comptime (" " ++ Reading.token.open() ++ "xy\n" ++ Reading.token.close() ++ "ans");
    const closed_tok_spans = try thoughtBodySpans(reading, a, closed_tok_text, true);
    defer a.free(closed_tok_spans);
    try testing.expectEqual(@as(usize, 1), closed_tok_spans.len);
    try testing.expectEqualStrings(comptime (Reading.token.open() ++ "xy"), closed_tok_text[closed_tok_spans[0].from..closed_tok_spans[0].to]);

    const gen_closed = [_]u32{ ' ', open_id, 'x', 'y', '\n', close_id, 'a' };
    try testing.expectEqual(@as(usize, 3), try reasoningTokenCount(a, &tok, reading, true, &gen_closed, "<think>xy"));

    // Unclosed inner opener in a template-opened thought (.text and .call_token).
    const unclosed_text = "plan <think>more";
    const unclosed_spans = try thoughtBodySpans(.text, a, unclosed_text, true);
    defer a.free(unclosed_spans);
    try testing.expectEqual(@as(usize, 1), unclosed_spans.len);
    try testing.expectEqualStrings("plan <think>more", unclosed_text[unclosed_spans[0].from..unclosed_spans[0].to]);

    const unclosed_tok_text = comptime (" " ++ Reading.token.open() ++ "more");
    const unclosed_tok_spans = try thoughtBodySpans(reading, a, unclosed_tok_text, true);
    defer a.free(unclosed_tok_spans);
    try testing.expectEqual(@as(usize, 1), unclosed_tok_spans.len);
    try testing.expectEqualStrings(comptime (Reading.token.open() ++ "more"), unclosed_tok_text[unclosed_tok_spans[0].from..unclosed_tok_spans[0].to]);

    const gen_unclosed = [_]u32{ ' ', open_id, 'm', 'o', 'r', 'e' };
    try testing.expectEqual(@as(usize, 5), try reasoningTokenCount(a, &tok, reading, true, &gen_unclosed, "<think>more"));
}

test "stripLeadingOrphanClosers: strips closers before first opener while preserving code spans and calls" {
    const a = testing.allocator;
    // Zero-alloc null when no leading closer or when opener precedes closer.
    try testing.expectEqual(@as(?[]u8, null), try stripLeadingOrphanClosers(.text, a, "plain text"));
    try testing.expectEqual(@as(?[]u8, null), try stripLeadingOrphanClosers(.text, a, "<think>a</think>b"));
    try testing.expectEqual(@as(?[]u8, null), try stripLeadingOrphanClosers(.text, a, "pre<think>a</think>b"));
    try testing.expectEqual(@as(?[]u8, null), try stripLeadingOrphanClosers(.text, a, "code `</think>` ok"));
    try testing.expectEqual(@as(?[]u8, null), try stripLeadingOrphanClosers(.text, a, "<tool_call>{\"a\":\"</think>\"}</tool_call>"));

    // Strips orphan close(s) before opener and before end, preserving trailing opener block.
    const s1 = (try stripLeadingOrphanClosers(.text, a, "x\n```</think>\n`")).?;
    defer a.free(s1);
    try testing.expectEqualStrings("x\n```\n`", s1);

    const s2 = (try stripLeadingOrphanClosers(.text, a, "a</think>b</think><think>t</think>c")).?;
    defer a.free(s2);
    try testing.expectEqualStrings("ab<think>t</think>c", s2);

    const s3 = (try stripLeadingOrphanClosers(.token, a, comptime ("a" ++ Reading.token.close() ++ "b" ++ Reading.token.open() ++ "t" ++ Reading.token.close() ++ "c"))).?;
    defer a.free(s3);
    try testing.expectEqualStrings(comptime ("ab" ++ Reading.token.open() ++ "t" ++ Reading.token.close() ++ "c"), s3);
}

test "streamThinkGate2: close followed by unclosed or partial opener keeps holding" {
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate2(.text, "```</think><think>\n`", true, false, true));
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate2(.text, "plan</think>mid<thin", true, false, true));
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGate2(.token, comptime ("```" ++ Reading.token.close() ++ Reading.token.open() ++ "\n`<th"), true, false, true));
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGate2(.text, "```</think><think>x</think>", true, false, true));
}

test "lastClosedThoughtEnd: finds end past last closed thought and ignores trailing unclosed openers" {
    const a = testing.allocator;
    _ = a;
    try testing.expectEqual(@as(?usize, null), lastClosedThoughtEnd(.text, "plain text", false));
    try testing.expectEqual(@as(?usize, null), lastClosedThoughtEnd(.text, "<think>unclosed", false));
    try testing.expectEqual(@as(?usize, "a</think> ".len), lastClosedThoughtEnd(.text, "a</think> b ", true));
    try testing.expectEqual(@as(?usize, "<think>t</think>\n\n".len), lastClosedThoughtEnd(.text, "<think>t</think>\n\nb ", false));
    try testing.expectEqual(@as(?usize, "pre<think>t1</think>mid<think>t2</think>\n".len), lastClosedThoughtEnd(.text, "pre<think>t1</think>mid<think>t2</think>\ntail", false));
    try testing.expectEqual(@as(?usize, "a</think>".len), lastClosedThoughtEnd(.text, "a</think><think>unclosed", true));
    const tok_sample = comptime (Reading.token.open() ++ "\n```" ++ Reading.token.close() ++ "\n\nb ");
    try testing.expectEqual(@as(?usize, comptime (Reading.token.open() ++ "\n```" ++ Reading.token.close() ++ "\n\n").len), lastClosedThoughtEnd(.token, tok_sample, true));
}

test "firstThoughtPrefixLen: separates pre-first-thought prose from leading thought blocks" {
    try testing.expectEqual(@as(usize, 0), firstThoughtPrefixLen(.text, "pre<think>u</think>", true));
    try testing.expectEqual(@as(usize, 0), firstThoughtPrefixLen(.text, "<think>u</think>", false));
    try testing.expectEqual(@as(usize, 0), firstThoughtPrefixLen(.text, "plan</think>mid", true));
    try testing.expectEqual(@as(usize, "plan</think>mid".len), firstThoughtPrefixLen(.text, "plan</think>mid", false));
    try testing.expectEqual(@as(usize, 1), firstThoughtPrefixLen(.text, " <think>u</think>mid", false));
    try testing.expectEqual(@as(usize, "pre<function foo>".len), firstThoughtPrefixLen(.text, "pre<function foo><think>u</think>B", false));
    try testing.expectEqual(@as(usize, "plain".len), firstThoughtPrefixLen(.text, "plain", false));
}

test "ThinkScan: per-token work stays flat after a close while holding a reopened unclosed thought" {
    var scan: ThinkScan = .{ .reading = .text };
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(testing.allocator);
    try buf.appendSlice(testing.allocator, "<think>first</think>mid<think>");
    try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGateScan(buf.items, true, false, false, &scan));
    var max_span: usize = 0;
    for (0..400) |_| {
        try buf.appendSlice(testing.allocator, "token words and more ");
        try testing.expectEqual(StreamThinkGate.hold_thinking, streamThinkGateScan(buf.items, true, false, false, &scan));
        max_span = @max(max_span, scan.last_scan_span);
    }
    try testing.expect(max_span <= 64);
    try buf.appendSlice(testing.allocator, "</think>");
    try testing.expectEqual(StreamThinkGate.split_think, streamThinkGateScan(buf.items, true, false, false, &scan));
}

test "reasoningWithinBudget cuts a thought at the budget and keeps a shorter one whole" {
    const a = std.testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer tok.vocab.deinit();
    defer tok.id_to_token.deinit();
    defer tok.merge_ranks.deinit();
    defer tok.special_tokens.deinit();
    defer tok.unicode_to_byte.deinit();
    try tok.special_tokens.put("aa", 1);
    try tok.special_tokens.put("bb", 2);
    try tok.special_tokens.put("cc", 3);
    try tok.id_to_token.put(1, "aa");
    try tok.id_to_token.put(2, "bb");
    try tok.id_to_token.put(3, "cc");
    const thought = "aabbcc";
    const under = try reasoningWithinBudget(a, &tok, thought, 3);
    defer if (under.owned) a.free(under.text);
    try std.testing.expect(!under.owned);
    try std.testing.expectEqualStrings(thought, under.text);
    const over = try reasoningWithinBudget(a, &tok, thought, 2);
    defer if (over.owned) a.free(over.text);
    try std.testing.expectEqualStrings("aabb", over.text);
}

test "reasoningWithinBudget never cuts inside a character" {
    const a = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const thought = "a\u{e9}\u{4e2d}\u{1F600}b";
    const ids = try tok.encode(a, thought);
    defer a.free(ids);
    for (0..ids.len) |n| {
        const cut = try reasoningWithinBudget(a, &tok, thought, @intCast(n));
        defer if (cut.owned) a.free(cut.text);
        try std.testing.expect(std.unicode.utf8ValidateSlice(cut.text));
        try std.testing.expect(std.mem.startsWith(u8, thought, cut.text));
    }
}

test "reasoningWithinBudget strips structural tag leads before encoding and never splits them" {
    const a = std.testing.allocator;
    const lead = Reading.call_token.lead();
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const bare = "ab<tool_call>cd";
    const thought = try std.mem.concat(a, u8, &.{ "ab", lead, "<tool_call>cd" });
    defer a.free(thought);
    const bare_ids = try tok.encode(a, bare);
    defer a.free(bare_ids);
    try std.testing.expectEqual(@as(usize, 5), bare_ids.len);
    const full = try reasoningWithinBudget(a, &tok, thought, @intCast(bare_ids.len));
    defer if (full.owned) a.free(full.text);
    try std.testing.expectEqualStrings(bare, full.text);
    for (0..bare_ids.len + 1) |n| {
        const cut = try reasoningWithinBudget(a, &tok, thought, @intCast(n));
        defer if (cut.owned) a.free(cut.text);
        try std.testing.expect(std.unicode.utf8ValidateSlice(cut.text));
        try std.testing.expect(std.mem.indexOf(u8, cut.text, lead) == null);
        try std.testing.expect(std.mem.indexOf(u8, cut.text, "\u{fffd}") == null);
        try std.testing.expect(std.mem.startsWith(u8, bare, cut.text));
    }
}

test "unstreamedBudgetedReasoning aligns already-streamed offset across structural tag leads" {
    const a = std.testing.allocator;
    const lead = Reading.call_token.lead();
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>", "<tool_call>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const streamed_prefix = try std.mem.concat(a, u8, &.{ "plan ", lead, "<tool_call> " });
    defer a.free(streamed_prefix);
    const full = try std.mem.concat(a, u8, &.{ streamed_prefix, "more" });
    defer a.free(full);

    const unbounded = try unstreamedBudgetedReasoning(a, &tok, full, streamed_prefix.len, -1);
    defer if (unbounded.capped.owned) a.free(unbounded.capped.text);
    try std.testing.expectEqualStrings("more", unbounded.rest.?);

    const within = try unstreamedBudgetedReasoning(a, &tok, full, streamed_prefix.len, 100);
    defer if (within.capped.owned) a.free(within.capped.text);
    try std.testing.expectEqualStrings("more", within.rest.?);

    // Bare text is "plan <tool_call> more": 5 ("plan ") + 1 (<tool_call>) + 1 (" ") + 2 ("mo") = 9 tokens.
    const cut = try unstreamedBudgetedReasoning(a, &tok, full, streamed_prefix.len, 9);
    defer if (cut.capped.owned) a.free(cut.capped.text);
    try std.testing.expectEqualStrings("mo", cut.rest.?);
}

test "Rule 1 (M-55): orphan closers never split thoughts or bill reasoning tokens; backtick-quoted closers stay literal" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const open_id = tok.special_tokens.get("<think>").?;
    const close_id = tok.special_tokens.get("</think>").?;

    // Unquoted orphan `</think>` with opened=false: zero thought spans, zero reasoning tokens, closer stripped from content.
    {
        const raw = "Hello</think> world";
        const norm = (try normalizeEmbeddedThinkBlocks(.text, a, raw, false)).?;
        defer a.free(norm);
        const split = splitThinkBlock(.text, norm, true, false);
        try testing.expect(split.reasoning_content == null);
        try testing.expect(!split.closed);
        try testing.expectEqualStrings("Hello world", split.content);

        const spans = try thoughtBodySpans(.text, a, raw, false);
        defer a.free(spans);
        try testing.expectEqual(@as(usize, 0), spans.len);

        const gen = [_]u32{ 'H', 'e', 'l', 'l', 'o', close_id, ' ', 'w' };
        try testing.expectEqual(@as(usize, 0), try reasoningTokenCount(a, &tok, .text, false, &gen, ""));
        // Even if someone asked to match prose text, unopened orphan closer yields 0 spans.
        try testing.expectEqual(@as(?usize, null), lastClosedThoughtEnd(.text, raw, false));
        try testing.expectEqual(raw.len, firstThoughtPrefixLen(.text, raw, false));
    }

    // Unquoted orphan `<channel|>` with opened=false: zero thought spans, closer stripped from content.
    {
        const raw = "Hello<channel|> world";
        const norm = (try normalizeEmbeddedThinkBlocks(.text, a, raw, false)).?;
        defer a.free(norm);
        const split = splitThinkBlock(.text, norm, true, false);
        try testing.expect(split.reasoning_content == null);
        try testing.expect(!split.closed);
        try testing.expectEqualStrings("Hello world", split.content);

        const spans = try thoughtBodySpans(.text, a, raw, false);
        defer a.free(spans);
        try testing.expectEqual(@as(usize, 0), spans.len);
        try testing.expectEqual(@as(?usize, null), lastClosedThoughtEnd(.text, raw, false));
    }

    // Orphan closer before an explicit `<think>`: only the explicit thought body is billed.
    {
        const raw = "pre</think> <think>xy</think>post";
        const spans = try thoughtBodySpans(.text, a, raw, false);
        defer a.free(spans);
        try testing.expectEqual(@as(usize, 1), spans.len);
        try testing.expectEqualStrings("xy", raw[spans[0].from..spans[0].to]);

        const gen = [_]u32{ 'p', 'r', 'e', close_id, ' ', open_id, 'x', 'y', close_id, 'p' };
        try testing.expectEqual(@as(usize, 2), try reasoningTokenCount(a, &tok, .text, false, &gen, "xy"));
    }

    // Backtick-quoted `</think>` with opened=false: preserved literally, zero reasoning tokens.
    {
        const raw = "Use `</think>` literally.";
        try testing.expectEqual(@as(?[]u8, null), try normalizeEmbeddedThinkBlocks(.text, a, raw, false));
        const split = splitThinkBlock(.text, raw, true, false);
        try testing.expect(split.reasoning_content == null);
        try testing.expect(!split.closed);
        try testing.expectEqualStrings(raw, split.content);

        const spans = try thoughtBodySpans(.text, a, raw, false);
        defer a.free(spans);
        try testing.expectEqual(@as(usize, 0), spans.len);
    }
}

test "Rule 3 (M-54): ToolHoldScan handles 10 KiB reversed-key args, immediate prose rejection, and 256B metadata cap" {
    const a = testing.allocator;

    // Reversed-key 10 KiB payload: `{"arguments":{"content":"<10KiB>"},"name":"write_file"}`
    // stays buffered cleanly past 4 KiB until `"name":` latches `.call`.
    {
        const payload = try a.alloc(u8, 10 * 1024);
        defer a.free(payload);
        @memset(payload, 'x');
        const full = try std.fmt.allocPrint(a, "{{\"arguments\":{{\"content\":\"{s}\"}},\"name\":\"write_file\"}}", .{payload});
        defer a.free(full);

        var scan: ToolHoldScan = .{ .reading = .text };
        var pos: usize = 1;
        while (true) {
            const end = @min(pos, full.len);
            try testing.expect(streamShouldBufferForToolsScan(full[0..end], &scan));
            if (end == full.len) break;
            pos += 512;
        }
        try testing.expect(scan.held);
    }

    // Prose JSON `{"id":1,"status":"ok"}`: holds during `"id"`, rejects immediately on `"status"`.
    {
        const prose = "{\"id\":1,\"status\":\"ok\"}";
        var scan: ToolHoldScan = .{ .reading = .text };
        try testing.expect(streamShouldBufferForToolsScan(prose[0..8], &scan)); // `{"id":1,`
        try testing.expect(!streamShouldBufferForToolsScan(prose[0..10], &scan)); // `{"id":1,"s` rejects immediately
        try testing.expect(!streamShouldBufferForToolsScan(prose, &scan));
    }

    // Non-payload metadata (`"id"`) > 256 bytes before `"name"`/`"arguments"`/`"parameters"` releases cleanly.
    {
        const long_id = try a.alloc(u8, 300);
        defer a.free(long_id);
        @memset(long_id, 'a');
        const full = try std.fmt.allocPrint(a, "{{\"id\":\"{s}\",\"name\":\"shell\",\"arguments\":{{}}}}", .{long_id});
        defer a.free(full);

        var scan: ToolHoldScan = .{ .reading = .text };
        try testing.expect(streamShouldBufferForToolsScan(full[0..128], &scan));
        try testing.expect(!streamShouldBufferForToolsScan(full[0..260], &scan));
        try testing.expect(!streamShouldBufferForToolsScan(full, &scan));
    }

    // Flat key before `"name"` (`{"command":"ls","name":"shell"}`) rejects immediately in stream.
    {
        const flat = "{\"command\":\"ls\",\"name\":\"shell\"}";
        var scan: ToolHoldScan = .{ .reading = .text };
        try testing.expect(!streamShouldBufferForToolsScan(flat[0..3], &scan)); // `{"c`
        try testing.expect(!streamShouldBufferForToolsScan(flat, &scan));
    }
}

test "Issue #391: strict <tool_call opener syntax rejects <tool_call|> and <tool_callfoo" {
    for ([_]Reading{ .text, .token, .call_token, .dsml }) |r| {
        try testing.expectEqualStrings("A <tool_call|> B 끝.", trimLeakedToolMarkup(r, "A <tool_call|> B 끝."));
        try testing.expectEqualStrings("A `<tool_call|>` B 끝.", trimLeakedToolMarkup(r, "A `<tool_call|>` B 끝."));
        try testing.expectEqualStrings("A <tool_callfoo> B", trimLeakedToolMarkup(r, "A <tool_callfoo> B"));
        try testing.expectEqualStrings("A <tool_calls|> B", trimLeakedToolMarkup(r, "A <tool_calls|> B"));
    }
    for ([_]Reading{ .text, .token, .dsml }) |r| {
        try testing.expectEqualStrings("A", trimLeakedToolMarkup(r, "A <tool_call> B"));
        try testing.expectEqualStrings("A", trimLeakedToolMarkup(r, "A <tool_calls> B"));
        try testing.expectEqualStrings("A", trimLeakedToolMarkup(r, "A <tool_call name=\"x\"> B"));
        try testing.expectEqualStrings("A", trimLeakedToolMarkup(r, "A <tool_call"));
        try testing.expectEqualStrings("A", trimLeakedToolMarkup(r, "A <tool_call:opensource> B"));
    }
}

test "Issue #391: backtick-quoted unfinished mentions survive trimLeakedToolMarkup while unpaired backticks and complete calls cut" {
    const keep_cases = [_][]const u8{
        "A `<tool_call>` B 끝.",
        "A `<tool_call|>` B 끝.",
        "A `<｜DSML｜` B 끝.",
        "A `</｜DSML｜` B 끝.",
        "A `<｜DSML｜tool_calls>` B 끝.",
        "A `<｜DSML｜invoke name=\"x\">` B 끝.",
        "A `<function_calls>` B 끝.",
        "A ``<tool_call>`` B 끝.",
        "A `<tool_call>` and `</tool_call>` B 끝.",
        "A `<｜DSML｜tool_calls>` and `</｜DSML｜tool_calls>` B 끝.",
        "A `<tool_call>{\"name\":\"x\"` B",
        "A `<tool_call>`",
    };
    for ([_]Reading{ .text, .token, .call_token, .dsml }) |r| {
        for (keep_cases) |raw| {
            try testing.expectEqualStrings(raw, trimLeakedToolMarkup(r, raw));
        }
    }

    // Negative cases: unpaired backticks, 3+ backtick fences, complete closed calls, and unquoted follow-ups STILL cut.
    for ([_]Reading{ .text, .token, .dsml }) |r| {
        try testing.expectEqualStrings("A `", trimLeakedToolMarkup(r, "A `<tool_call>{\"name\":\"foo\",\"arguments\":{}}"));
        try testing.expectEqualStrings("A `", trimLeakedToolMarkup(r, "A `<tool_call>\nB"));
        try testing.expectEqualStrings("A ```", trimLeakedToolMarkup(r, "A ```\n<tool_call>\n```"));
        try testing.expectEqualStrings("A `", trimLeakedToolMarkup(r, "A `<tool_call>{\"name\":\"foo\",\"arguments\":{}}</tool_call>` B"));
        try testing.expectEqualStrings("A `<tool_call>` B", trimLeakedToolMarkup(r, "A `<tool_call>` B\n<tool_call>{\"name\":\"x\"}"));
    }
    for ([_]Reading{ .text, .token, .call_token, .dsml }) |r| {
        try testing.expectEqualStrings("A `", trimLeakedToolMarkup(r, "A `<｜DSML｜\nB"));
        try testing.expectEqualStrings(
            "A `",
            trimLeakedToolMarkup(r, "A `<｜DSML｜tool_calls><｜DSML｜invoke name=\"x\"><｜DSML｜parameter name=\"k\" string=\"true\">v</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>` B"),
        );
    }
}

test "Issue #391: ContentStream with MarkupCut preserves split backtick-quoted mentions and cuts unpaired/complete calls" {
    const a = testing.allocator;
    const Case = struct {
        reading: Reading,
        tokens: []const []const u8,
        want: []const u8,
    };
    const cases = [_]Case{
        .{ .reading = .dsml, .tokens = &.{ "A ", "`", "<tool_call>", "`", " B 끝." }, .want = "A `<tool_call>` B 끝." },
        .{ .reading = .dsml, .tokens = &.{ "A `", "<tool_call", ">` B 끝." }, .want = "A `<tool_call>` B 끝." },
        .{ .reading = .dsml, .tokens = &.{ "A `", "<tool_call|>", "` B 끝." }, .want = "A `<tool_call|>` B 끝." },
        .{ .reading = .dsml, .tokens = &.{ "A `", "<", "｜DSML｜", "` B 끝." }, .want = "A `<｜DSML｜` B 끝." },
        .{ .reading = .dsml, .tokens = &.{ "A ", "`", "</", "｜DSML｜", "`", " B 끝." }, .want = "A `</｜DSML｜` B 끝." },
        .{ .reading = .dsml, .tokens = &.{ "A ", "`", "<tool_call>", "`" }, .want = "A `<tool_call>`" },
        .{ .reading = .text, .tokens = &.{ "A ", "`", "<tool_call>", "`", " B 끝." }, .want = "A `<tool_call>` B 끝." },
        .{ .reading = .dsml, .tokens = &.{ "A ", "`", "<tool_call>", "\nB" }, .want = "A `" },
        .{ .reading = .dsml, .tokens = &.{ "A ", "`", "<tool_call>" }, .want = "A `" },
        .{ .reading = .dsml, .tokens = &.{ "A ", "`", "<tool_call>{\"name\":\"x\",\"arguments\":{}}</tool_call>", "`", " B" }, .want = "A `" },
    };
    for (cases) |c| {
        var cs = ContentStream{ .reading = c.reading, .mark = .{ .on = true } };
        defer cs.deinit(a);
        var out = std.ArrayList(u8).empty;
        defer out.deinit(a);
        for (c.tokens) |tok| {
            try cs.arrive(a, tok);
            while (try cs.ready(a, false, false)) |r| switch (r) {
                .opens => return error.UnexpectedThoughtOpen,
                .step => |st| switch (st.step) {
                    .send => |bytes| try out.appendSlice(a, bytes),
                    else => {},
                },
            };
        }
        while (try cs.ready(a, false, true)) |r| switch (r) {
            .opens => return error.UnexpectedThoughtOpen,
            .step => |st| switch (st.step) {
                .send => |bytes| try out.appendSlice(a, bytes),
                else => {},
            },
        };
        try out.appendSlice(a, try cs.finish(a, false));
        try testing.expectEqualStrings(c.want, out.items);
    }
}

test "N391-03A: splitThinkBlockKeepingMarkup keeps <channel|> inside <think> when opened_by_template=true" {
    const split = splitThinkBlock(.text, "<think>Check <channel|> tag</think>Final answer.", true, true);
    try testing.expectEqualStrings("Check <channel|> tag", split.reasoning_content orelse "");
    try testing.expectEqualStrings("Final answer.", split.content);

    // Template-opened without literal opener: earlier `</think>` beats later `<channel|>`.
    const earlier = splitThinkBlock(.text, "plan</think>Check <channel|> tag", true, true);
    try testing.expectEqualStrings("plan", earlier.reasoning_content orelse "");
    try testing.expectEqualStrings("Check <channel|> tag", earlier.content);
}

test "N391-03B: normalizeEmbeddedThinkBlocks never wraps body containing unescaped closer of chosen style" {
    const a = testing.allocator;
    {
        const text = "</think>plan\n<|channel>thought\nworld <think> </think> tail";
        const norm = (try normalizeEmbeddedThinkBlocks(.text, a, text, true)).?;
        defer a.free(norm);
        const split = splitThinkBlock(.text, norm, true, true);
        try testing.expectEqualStrings("world <think> </think> tail", split.reasoning_content orelse "");
        try testing.expectEqualStrings("plan", split.content);
    }
    // Both closer families inside reasoning blocks: escaping preserves exact content and restores literal bytes via withoutLead.
    {
        const text = "<think>see <channel|> here</think>part1<|channel>thought\nsee </think> here<channel|>part2";
        const norm = (try normalizeEmbeddedThinkBlocks(.text, a, text, false)).?;
        defer a.free(norm);
        const split = splitThinkBlock(.text, norm, true, false);
        try testing.expectEqualStrings("part1\npart2", split.content);
        const raw_r = split.reasoning_content orelse "";
        const unled = (try reply_tags.withoutLead(a, raw_r)) orelse try a.dupe(u8, raw_r);
        defer a.free(unled);
        try testing.expectEqualStrings("see <channel|> here\n\nsee </think> here", unled);
    }
}

test "N391-07B: ContentStream.quotedTag never suppresses <|channel>thought after stray backtick" {
    const a = testing.allocator;
    var cs = ContentStream{ .reading = .text };
    defer cs.deinit(a);
    try cs.arrive(a, "`` ");
    try testing.expectEqualStrings("``", (try cs.ready(a, false, false)).?.step.step.send);
    try cs.arrive(a, "<|channel>");
    try testing.expect(try cs.ready(a, false, false) == null);
    try cs.arrive(a, "thought");
    // The whole 17-byte opener waits for the byte that tells it from a word like "thoughts".
    try testing.expect(try cs.ready(a, false, false) == null);
    try cs.arrive(a, "\nsecret");
    try testing.expect((try cs.ready(a, false, false)).?.step.step == .marker);
    const r = (try cs.ready(a, true, false)).?;
    try testing.expect(r == .opens);
    try testing.expectEqualStrings("<|channel>thought", r.opens);
    try testing.expectEqualStrings("\nsecret", cs.takeWaiting().bytes);
}

test "ContentStream: a split think opener is held, never leaked as content" {
    const a = testing.allocator;
    var content = ContentStream{ .reading = .text };
    defer content.deinit(a);
    // A BPE token splits the opener: the half the chunk ends on waits instead of shipping as visible content.
    try content.arrive(a, "<t");
    try testing.expect(try content.ready(a, false, false) == null);
    try testing.expect(content.waiting());
    try content.arrive(a, "hink>");
    const opened = (try content.ready(a, false, false)).?;
    try testing.expectEqualStrings(BARE_THINK_OPENER, opened.opens);
    try testing.expect(!content.waiting());
    // `<|channel>thought` split before, at, or past `<|channel>` waits until complete.
    try content.arrive(a, "<|chan");
    try testing.expect(try content.ready(a, false, false) == null);
    try content.arrive(a, "nel>thou");
    try testing.expect(try content.ready(a, false, false) == null);
    try content.arrive(a, "ght");
    // The whole 17-byte opener waits for the byte that tells it from a word like "thoughts".
    try testing.expect(try content.ready(a, false, false) == null);
    try content.arrive(a, "\n");
    try testing.expect((try content.ready(a, false, false)).?.step.step == .marker);
    const channel = (try content.ready(a, true, false)).?;
    try testing.expectEqualStrings("<|channel>thought", channel.opens);
    // The opener consumed `"<|channel>"` and `"thought"`, leaving `"\n"` queued for the thought arm.
    try testing.expectEqualStrings("\n", content.takeWaiting().bytes);
    try testing.expect(!content.waiting());
    content.endPart();
    // `<|channel>` followed by split `"thou"` + `"ght"` waits and opens a thought without leaking `"thou"`.
    try content.arrive(a, "<|channel>");
    try testing.expect(try content.ready(a, false, false) == null);
    try content.arrive(a, "thou");
    try testing.expect(try content.ready(a, false, false) == null);
    try content.arrive(a, "ght");
    try testing.expect(try content.ready(a, false, false) == null);
    try content.arrive(a, "\n");
    try testing.expect((try content.ready(a, false, false)).?.step.step == .marker);
    const channel2 = (try content.ready(a, true, false)).?;
    try testing.expectEqualStrings("<|channel>thought", channel2.opens);
    try testing.expectEqualStrings("\n", content.takeWaiting().bytes);
    try testing.expect(!content.waiting());
    content.endPart();
    // A tail that diverges from the opener is text, and one the reply ends on ships too.
    try content.arrive(a, "a <t");
    try testing.expectEqualStrings("a", (try content.ready(a, false, false)).?.step.step.send);
    try content.arrive(a, "able");
    try testing.expectEqualStrings(" <table", (try content.ready(a, false, false)).?.step.step.send);
    try content.arrive(a, " <thi");
    try testing.expect((try content.ready(a, false, false)).?.step.step == .hold);
    try content.flushPartial(a);
    try testing.expectEqualStrings(" <thi", (try content.ready(a, false, true)).?.step.step.send);
}

test "ContentStream & ReplyStream: split <think> and <|channel>thought openers, backticked <|channel>, and non-.text readings" {
    const a = testing.allocator;
    const driveUngated = struct {
        fn run(alloc: std.mem.Allocator, reading: Reading, chunks: []const []const u8) !struct { reasoning: []u8, content: []u8 } {
            var rs = reply_stream.ReplyStream.init(.{
                .reading = reading,
                .prompt_opened_think = false,
                .has_tools = false,
            });
            defer rs.deinit(alloc);
            var reasoning: std.ArrayList(u8) = .empty;
            errdefer reasoning.deinit(alloc);
            var content: std.ArrayList(u8) = .empty;
            errdefer content.deinit(alloc);
            for (chunks) |ch| {
                for (try rs.pushChunk(alloc, null, ch, false)) |ev| switch (ev) {
                    .reasoning_delta => |d| try reasoning.appendSlice(alloc, d),
                    .content_delta => |d| try content.appendSlice(alloc, d),
                    else => {},
                };
            }
            for (try rs.pushChunk(alloc, null, "", true)) |ev| switch (ev) {
                .reasoning_delta => |d| try reasoning.appendSlice(alloc, d),
                .content_delta => |d| try content.appendSlice(alloc, d),
                else => {},
            };
            return .{
                .reasoning = try reasoning.toOwnedSlice(alloc),
                .content = try content.toOwnedSlice(alloc),
            };
        }

        fn splitBytes(alloc: std.mem.Allocator, text: []const u8) ![][]const u8 {
            const out = try alloc.alloc([]const u8, text.len);
            for (text, 0..) |_, i| out[i] = text[i .. i + 1];
            return out;
        }
    };

    // 1-byte splits of `<think>` and `<|channel>thought` open thoughts and never leak tag bytes into content.
    for ([_]struct { raw: []const u8, want_r: []const u8, want_c: []const u8 }{
        .{ .raw = "<think>secret</think>answer", .want_r = "secret", .want_c = "answer" },
        .{ .raw = "Pre<think>secret</think>Post", .want_r = "secret", .want_c = "Pre\nPost" },
        .{ .raw = "<|channel>thought\nsecret<channel|>answer", .want_r = "secret", .want_c = "answer" },
        .{ .raw = "Pre<|channel>thought\nsecret<channel|>Post", .want_r = "secret", .want_c = "Pre\nPost" },
        .{ .raw = "A `<|channel>` B", .want_r = "", .want_c = "A `<|channel>` B" },
        .{ .raw = "A <|channel>", .want_r = "", .want_c = "A <|channel>" },
        .{ .raw = "<|channel>\nDone.", .want_r = "", .want_c = "Done." },
        .{ .raw = "<|channel>", .want_r = "", .want_c = "" },
    }) |c| {
        const bytes = try driveUngated.splitBytes(a, c.raw);
        defer a.free(bytes);
        const got = try driveUngated.run(a, .text, bytes);
        defer a.free(got.reasoning);
        defer a.free(got.content);
        try testing.expectEqualStrings(c.want_r, got.reasoning);
        try testing.expectEqualStrings(c.want_c, got.content);
    }

    // Multi-chunk splits across `<|channel>` and `thought`, plus backticked literal `"A `<|channel>` B"`.
    for ([_]struct { chunks: []const []const u8, want_r: []const u8, want_c: []const u8 }{
        .{ .chunks = &.{ "<|chan", "nel>thought\nsecret<channel|>answer" }, .want_r = "secret", .want_c = "answer" },
        .{ .chunks = &.{ "<|channel>", "thou", "ght\nsecret<channel|>answer" }, .want_r = "secret", .want_c = "answer" },
        .{ .chunks = &.{ "Sure.", "<|channel>", "thou", "ght\nsecret<channel|>\n<|channel>\nDone." }, .want_r = "secret", .want_c = "Sure.\nDone." },
        .{ .chunks = &.{ "A `", "<|channel>", "` B" }, .want_r = "", .want_c = "A `<|channel>` B" },
    }) |c| {
        const got = try driveUngated.run(a, .text, c.chunks);
        defer a.free(got.reasoning);
        defer a.free(got.content);
        try testing.expectEqualStrings(c.want_r, got.reasoning);
        try testing.expectEqualStrings(c.want_c, got.content);
    }

    // Non-.text readings never buffer partial plain-text openers/closers: tags are special tokens with tag_lead.
    for ([_]Reading{ .token, .call_token, .dsml }) |reading| {
        var cs = ContentStream{ .reading = reading };
        defer cs.deinit(a);
        for ([_][]const u8{ "<t", "<think", "</thi", "<|chan", "<|channel>thou" }) |piece| {
            try cs.arrive(a, piece);
            const st = (try cs.ready(a, false, false)).?;
            try testing.expectEqualStrings(piece, st.step.step.send);
            try testing.expect(!cs.waiting());
        }
    }
}

const StreamSplit = struct { reasoning: []u8, content: []u8 };

/// Drive a `.text` ReplyStream over `chunks` and the reply's end, collecting what it shows.
fn driveTextStream(alloc: std.mem.Allocator, chunks: []const []const u8) !StreamSplit {
    var rs = reply_stream.ReplyStream.init(.{ .reading = .text, .prompt_opened_think = false, .has_tools = false });
    defer rs.deinit(alloc);
    var reasoning: std.ArrayList(u8) = .empty;
    errdefer reasoning.deinit(alloc);
    var content: std.ArrayList(u8) = .empty;
    errdefer content.deinit(alloc);
    for (chunks) |ch| {
        for (try rs.pushChunk(alloc, null, ch, false)) |ev| switch (ev) {
            .reasoning_delta => |d| try reasoning.appendSlice(alloc, d),
            .content_delta => |d| try content.appendSlice(alloc, d),
            else => {},
        };
    }
    for (try rs.pushChunk(alloc, null, "", true)) |ev| switch (ev) {
        .reasoning_delta => |d| try reasoning.appendSlice(alloc, d),
        .content_delta => |d| try content.appendSlice(alloc, d),
        else => {},
    };
    for (try rs.drainTail(alloc, null)) |ev| switch (ev) {
        .reasoning_delta => |d| try reasoning.appendSlice(alloc, d),
        .content_delta => |d| try content.appendSlice(alloc, d),
        else => {},
    };
    return .{ .reasoning = try reasoning.toOwnedSlice(alloc), .content = try content.toOwnedSlice(alloc) };
}

test "ReplyStream: a chunk ending on the whole <|channel>thought opener keeps a word like thoughts as content" {
    const a = testing.allocator;
    // `<|channel>thought` is 17 bytes: a chunk may end on ALL of it, and only the byte after it tells a real opener
    // from a word that merely starts with `"thought"`. The word stays visible text, however the chunk splits.
    for ([_]struct { chunks: []const []const u8, want_c: []const u8 }{
        .{ .chunks = &.{"<|channel>thoughts are here"}, .want_c = "<|channel>thoughts are here" },
        .{ .chunks = &.{ "<|channel>thought", "s are here" }, .want_c = "<|channel>thoughts are here" },
        .{ .chunks = &.{ "<|channel>thou", "ght", "s are here" }, .want_c = "<|channel>thoughts are here" },
        .{ .chunks = &.{ "Pre <|channel>thought", "s are here" }, .want_c = "Pre <|channel>thoughts are here" },
    }) |c| {
        const got = try driveTextStream(a, c.chunks);
        defer a.free(got.reasoning);
        defer a.free(got.content);
        try testing.expectEqualStrings("", got.reasoning);
        try testing.expectEqualStrings(c.want_c, got.content);
    }
    // The same text a byte at a time: the opener's 17th byte waits for the byte that decides it.
    const raw = "<|channel>thoughts are here";
    const bytes = try a.alloc([]const u8, raw.len);
    defer a.free(bytes);
    for (raw, 0..) |_, i| bytes[i] = raw[i .. i + 1];
    const got = try driveTextStream(a, bytes);
    defer a.free(got.reasoning);
    defer a.free(got.content);
    try testing.expectEqualStrings("", got.reasoning);
    try testing.expectEqualStrings(raw, got.content);
}

test "ContentStream: a held 17-byte <|channel>thought opener opens a thought at the reply's end" {
    const a = testing.allocator;
    // The reply ends on the whole opener: no byte follows to read, so it is the opener it spells.
    var cs = ContentStream{ .reading = .text };
    defer cs.deinit(a);
    try cs.arrive(a, "<|channel>thought");
    try testing.expect(try cs.ready(a, false, false) == null);
    try testing.expect(cs.waiting());
    try cs.flushPartial(a);
    try testing.expect((try cs.ready(a, false, false)).?.step.step == .marker);
    const r = (try cs.ready(a, true, false)).?;
    try testing.expectEqualStrings("<|channel>thought", r.opens);
    // Whole arrival and a chunk that ends on the opener read the same at the reply's end.
    for ([_]struct { chunks: []const []const u8, want_c: []const u8 }{
        .{ .chunks = &.{"<|channel>thought"}, .want_c = "" },
        .{ .chunks = &.{ "<|channel>thought", "" }, .want_c = "" },
        .{ .chunks = &.{ "Pre <|channel>thought", "" }, .want_c = "Pre" },
        .{ .chunks = &.{"Pre <|channel>thought"}, .want_c = "Pre" },
    }) |c| {
        const got = try driveTextStream(a, c.chunks);
        defer a.free(got.reasoning);
        defer a.free(got.content);
        try testing.expectEqualStrings("", got.reasoning);
        try testing.expectEqualStrings(c.want_c, got.content);
    }
}

test "ContentStream: a mid-prose <|channel> before another marker or a held tag tail stays visible text" {
    const a = testing.allocator;
    // `nextEmbeddedMarker` already excluded the structural marker from the text before it, so a `<|channel>` there is
    // prose the reply spells: it must not be stripped as a marker (which armed the channel and hid it).
    for ([_]struct { chunks: []const []const u8, want_c: []const u8 }{
        .{ .chunks = &.{"hello <|channel><think>"}, .want_c = "hello <|channel>" },
        .{ .chunks = &.{ "hello <|channel>", "<think>" }, .want_c = "hello <|channel>" },
        .{ .chunks = &.{"hello <|channel><channel|>"}, .want_c = "hello <|channel>" },
        .{ .chunks = &.{ "hello <|channel>", "<channel|>" }, .want_c = "hello <|channel>" },
        .{ .chunks = &.{"hello <|channel><t"}, .want_c = "hello <|channel><t" },
        .{ .chunks = &.{ "hello <|channel>", "<t" }, .want_c = "hello <|channel><t" },
        .{ .chunks = &.{"hello <|channel> world"}, .want_c = "hello <|channel> world" },
    }) |c| {
        const got = try driveTextStream(a, c.chunks);
        defer a.free(got.reasoning);
        defer a.free(got.content);
        try testing.expectEqualStrings("", got.reasoning);
        try testing.expectEqualStrings(c.want_c, got.content);
    }
}

test "ReplyStream: a coalesced <|channel> + thought opener still opens the thought" {
    const a = testing.allocator;
    // A gate that holds `"\n"` releases it with the marker, and the word arrives in its own chunk: the opener still
    // opens, and the text after it is reasoning.
    const got = try driveTextStream(a, &.{ "Part 1.", "\n<|channel>", "thought", "\nplan", "<channel|>", "Part 2." });
    defer a.free(got.reasoning);
    defer a.free(got.content);
    try testing.expectEqualStrings("plan", got.reasoning);
    try testing.expectEqualStrings("Part 1.\nPart 2.", got.content);
}

test "ContentStream & ReplyStream: whole vs 1-byte parity for <|channel>thought boundary and mid-prose <|channel>" {
    const a = testing.allocator;
    // Any alphanumeric byte after `"<|channel>thought"` keeps it literal prose; any non-alphanumeric byte (or EOF)
    // opens a thought. Whole arrival and 1-byte-chunked arrival must produce identical reasoning and content.
    for ([_]struct { raw: []const u8, want_r: []const u8, want_c: []const u8 }{
        // Alphanumeric continuations stay literal content.
        .{ .raw = "<|channel>thoughts are here", .want_r = "", .want_c = "<|channel>thoughts are here" },
        .{ .raw = "<|channel>thoughtx", .want_r = "", .want_c = "<|channel>thoughtx" },
        .{ .raw = "<|channel>thoughtsx", .want_r = "", .want_c = "<|channel>thoughtsx" },
        .{ .raw = "<|channel>thought2", .want_r = "", .want_c = "<|channel>thought2" },
        .{ .raw = "<|channel>thoughtthought", .want_r = "", .want_c = "<|channel>thoughtthought" },
        .{ .raw = "<|channel>thoughtS", .want_r = "", .want_c = "<|channel>thoughtS" },
        .{ .raw = "<|channel>thoughtFUL", .want_r = "", .want_c = "<|channel>thoughtFUL" },
        .{ .raw = "<|channel>thoughting", .want_r = "", .want_c = "<|channel>thoughting" },
        .{ .raw = "<|channel>thoughted", .want_r = "", .want_c = "<|channel>thoughted" },
        // Real openers followed by newline (closed and unclosed) open thoughts regardless of first body byte.
        .{ .raw = "<|channel>thought\nfirst", .want_r = "first", .want_c = "" },
        .{ .raw = "<|channel>thought\nfirst<channel|>done", .want_r = "first", .want_c = "done" },
        .{ .raw = "<|channel>thought\nlet me think", .want_r = "let me think", .want_c = "" },
        .{ .raw = "<|channel>thought\nlet me think<channel|>done", .want_r = "let me think", .want_c = "done" },
        .{ .raw = "<|channel>thought\nsecret<channel|>answer", .want_r = "secret", .want_c = "answer" },
        .{ .raw = "<|channel>thought plan<channel|>answer", .want_r = "plan", .want_c = "answer" },
        // Exact 17-byte opener at EOF opens an empty thought without leaking tag bytes.
        .{ .raw = "<|channel>thought", .want_r = "", .want_c = "" },
        .{ .raw = "Pre <|channel>thought", .want_r = "", .want_c = "Pre" },
        // Mid-prose `<|channel>` stays visible text before another marker, partial tail, or prose.
        .{ .raw = "hello <|channel><think>", .want_r = "", .want_c = "hello <|channel>" },
        .{ .raw = "hello <|channel><channel|>", .want_r = "", .want_c = "hello <|channel>" },
        .{ .raw = "hello <|channel><t", .want_r = "", .want_c = "hello <|channel><t" },
        .{ .raw = "hello <|channel> world", .want_r = "", .want_c = "hello <|channel> world" },
        .{ .raw = "A `<|channel>` B", .want_r = "", .want_c = "A `<|channel>` B" },
    }) |c| {
        const whole = try driveTextStream(a, &.{c.raw});
        defer a.free(whole.reasoning);
        defer a.free(whole.content);
        try testing.expectEqualStrings(c.want_r, whole.reasoning);
        try testing.expectEqualStrings(c.want_c, whole.content);

        const bytes = try a.alloc([]const u8, c.raw.len);
        defer a.free(bytes);
        for (c.raw, 0..) |_, i| bytes[i] = c.raw[i .. i + 1];
        const chunked = try driveTextStream(a, bytes);
        defer a.free(chunked.reasoning);
        defer a.free(chunked.content);
        try testing.expectEqualStrings(whole.reasoning, chunked.reasoning);
        try testing.expectEqualStrings(whole.content, chunked.content);
    }

    // Direct `ready` check when `channel_armed` is true: `"thought\n"` opens and leaves `"\n"` waiting,
    // while an alphanumeric continuation (`"thoughtx"`) delivers as literal text.
    var cs = ContentStream{ .reading = .text };
    defer cs.deinit(a);
    try cs.arrive(a, "thought\n");
    try testing.expectEqualStrings("<|channel>thought", (try cs.ready(a, true, false)).?.opens);
    try testing.expectEqualStrings("\n", cs.takeWaiting().bytes);
    try testing.expect(!cs.waiting());
    cs.endPart();
    try cs.arrive(a, "thoughtx");
    try testing.expectEqualStrings("thoughtx", (try cs.ready(a, true, false)).?.step.step.send);
    try testing.expect(!cs.waiting());
}

test "reasoningTokenCount: carried lead bytes track exact token spans across consecutive 0xEF and multi-byte completions" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<think>", "</think>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    try testing.expectEqual(Reading.token, readingOf(&tok));
    const open_id = tok.special_tokens.get("<think>").?;
    const close_id = tok.special_tokens.get("</think>").?;

    const addPlainToken = struct {
        fn run(t: *Tokenizer, arena: std.mem.Allocator, id: u32, raw_bytes: []const u8) !void {
            var enc = std.ArrayList(u8).empty;
            defer enc.deinit(arena);
            for (raw_bytes) |b| {
                var buf: [4]u8 = undefined;
                const n = try std.unicode.utf8Encode(t.byte_to_unicode[b], &buf);
                try enc.appendSlice(arena, buf[0..n]);
            }
            try t.id_to_token.put(id, try arena.dupe(u8, enc.items));
        }
    }.run;
    const comp_x_id: u32 = 300;
    const comp_ef_id: u32 = 301;
    try addPlainToken(&tok, arena_state.allocator(), comp_x_id, "\x91x");
    try addPlainToken(&tok, arena_state.allocator(), comp_ef_id, "\x91\xef");

    // [0xEF, 'b']: diverged carry flushes raw 0xEF for token 1 and 'b' for token 2.
    try testing.expectEqual(@as(usize, 1), try reasoningTokenCount(a, &tok, .token, false, &.{ open_id, 0xEF, 'b', close_id }, "\xef"));
    try testing.expectEqual(@as(usize, 2), try reasoningTokenCount(a, &tok, .token, false, &.{ open_id, 0xEF, 'b', close_id }, "\xefb"));

    // ['a', 0xEF, 0xEF, 'b']: second 0xEF starts a fresh carry instead of reaching backward into 'a' / first 0xEF.
    const dup_ef = [_]u32{ open_id, 'a', 0xEF, 0xEF, 'b', close_id };
    try testing.expectEqual(@as(usize, 2), try reasoningTokenCount(a, &tok, .token, false, &dup_ef, "a\xef"));
    try testing.expectEqual(@as(usize, 3), try reasoningTokenCount(a, &tok, .token, false, &dup_ef, "a\xef\xef"));
    try testing.expectEqual(@as(usize, 4), try reasoningTokenCount(a, &tok, .token, false, &dup_ef, "a\xef\xefb"));

    // [0xEF, 0xEF, 0xEF, 0xEF]: each 0xEF owns only its own 1-byte span, including the tail flushed at EOF.
    const quad_ef = [_]u32{ open_id, 0xEF, 0xEF, 0xEF, 0xEF, close_id };
    try testing.expectEqual(@as(usize, 1), try reasoningTokenCount(a, &tok, .token, false, &quad_ef, "\xef"));
    try testing.expectEqual(@as(usize, 2), try reasoningTokenCount(a, &tok, .token, false, &quad_ef, "\xef\xef"));
    try testing.expectEqual(@as(usize, 4), try reasoningTokenCount(a, &tok, .token, false, &quad_ef, "\xef\xef\xef\xef"));

    // [0xEF, 0xEF, 0xB7, 0x91]: first 0xEF stays independent of the `\u{fffd}` completed by the next 3 tokens.
    const ef_then_lead = [_]u32{ open_id, 0xEF, 0xEF, 0xB7, 0x91, close_id };
    try testing.expectEqual(@as(usize, 1), try reasoningTokenCount(a, &tok, .token, false, &ef_then_lead, "\xef"));
    try testing.expectEqual(@as(usize, 4), try reasoningTokenCount(a, &tok, .token, false, &ef_then_lead, "\xef\u{fffd}"));

    // [0xEF, 0xB7, "\x91x"]: multi-byte completing token is counted when delivered_text is capped at "\u{fffd}".
    const multi_complete = [_]u32{ open_id, 0xEF, 0xB7, comp_x_id, close_id };
    try testing.expectEqual(@as(usize, 3), try reasoningTokenCount(a, &tok, .token, false, &multi_complete, "\u{fffd}"));
    try testing.expectEqual(@as(usize, 3), try reasoningTokenCount(a, &tok, .token, false, &multi_complete, "\u{fffd}x"));

    // [0xEF, 0xB7, "\x91\xef", 'b']: token completing `\u{fffd}` AND starting a new carry tracks both spans cleanly.
    const complete_and_carry = [_]u32{ open_id, 0xEF, 0xB7, comp_ef_id, 'b', close_id };
    try testing.expectEqual(@as(usize, 3), try reasoningTokenCount(a, &tok, .token, false, &complete_and_carry, "\u{fffd}"));
    try testing.expectEqual(@as(usize, 3), try reasoningTokenCount(a, &tok, .token, false, &complete_and_carry, "\u{fffd}\xef"));
    try testing.expectEqual(@as(usize, 4), try reasoningTokenCount(a, &tok, .token, false, &complete_and_carry, "\u{fffd}\xefb"));
}

test "C11 parity: CodeSpan.feed SIMD matches scalar reference across all 16 lanes, backtick runs, newlines, UTF-8, and chunking" {
    const ScalarSpan = struct {
        at: usize = 0,
        open: ?usize = null,
        run_start: usize = 0,
        run: usize = 0,

        fn feed(self: *@This(), bytes: []const u8) void {
            for (bytes) |b| {
                if (b == '`') {
                    if (self.run == 0) self.run_start = self.at;
                    self.run += 1;
                } else {
                    if (self.run > 0 and self.run < 3) self.open = if (self.open == null) self.run_start else null;
                    self.run = 0;
                    if (b == '\n') self.open = null;
                }
                self.at += 1;
            }
        }

        fn openStart(self: @This()) ?usize {
            var s = self;
            if (s.run > 0 and s.run < 3) s.open = if (s.open == null) s.run_start else null;
            s.run = 0;
            return s.open;
        }
    };

    const cases = [_][]const u8{
        "",
        "`",
        "``",
        "```",
        "````",
        "\n",
        "0123456789abcdef0123456789abcdef",
        "0123456789abcdef`0123456789abcdef",
        "0123456789abcdef`0123456789abcdef`0123456789abcdef",
        "0123456789abcdef```code fence```0123456789abcdef`open",
        "0123456789abcdef`open\n0123456789abcdef``two``0123456789abcdef`",
        "你好世界🚀0123456789abcdef`日本語🚀`0123456789abcdef\n`tail",
    };

    for (cases) |s| {
        // Whole-buffer parity
        var got: CodeSpan = .{};
        var ref: ScalarSpan = .{};
        got.feed(s);
        ref.feed(s);
        try testing.expectEqual(ref.at, got.at);
        try testing.expectEqual(ref.open, got.open);
        try testing.expectEqual(ref.run_start, got.run_start);
        try testing.expectEqual(ref.run, got.run);
        try testing.expectEqual(ref.openStart(), got.openStart());

        // Chunked parity (chunk sizes 1, 3, 7, 15, 16, 17)
        for ([_]usize{ 1, 3, 7, 15, 16, 17 }) |step| {
            var g: CodeSpan = .{};
            var r: ScalarSpan = .{};
            var pos: usize = 0;
            while (pos < s.len) {
                const end = @min(s.len, pos + step);
                g.feed(s[pos..end]);
                r.feed(s[pos..end]);
                try testing.expectEqual(r.openStart(), g.openStart());
                try testing.expectEqual(r.open, g.open);
                try testing.expectEqual(r.run, g.run);
                pos = end;
            }
        }
    }

    // Sweep every lane 0..33 for backtick runs 1..4 and newline placement.
    var buf: [64]u8 = undefined;
    const markers = [_][]const u8{ "`", "``", "```", "````", "\n", "`\n", "\n`" };
    for (markers) |m| {
        for (0..34) |lane| {
            @memset(&buf, 'x');
            @memcpy(buf[lane..][0..m.len], m);
            var got: CodeSpan = .{};
            var ref: ScalarSpan = .{};
            got.feed(&buf);
            ref.feed(&buf);
            try testing.expectEqual(ref.openStart(), got.openStart());
            try testing.expectEqual(ref.open, got.open);
            try testing.expectEqual(ref.run, got.run);
        }
    }
}

test "C7 parity: endsWithPartialThinkOpen, toolOrInvokeTailHolds/invokeTailHolds, and ContentStream.arrive match reference" {
    const tool_syntax = @import("tool_syntax.zig");
    const refEndsPartialThinkOpen = struct {
        fn call(reading: Reading, buf: []const u8) bool {
            if (reading != .text) return false;
            for ([_][]const u8{ "<|channel>thought", "<think>" }) |tag| {
                var l = @min(buf.len, tag.len - 1);
                while (l > 0) : (l -= 1) {
                    if (std.mem.endsWith(u8, buf, tag[0..l])) return true;
                }
            }
            return false;
        }
    }.call;

    const refInvokeTail = struct {
        fn call(buf: []const u8) bool {
            inline for (.{ tool_syntax.FUNCTION_CALLS_TAG, tool_syntax.BARE_INVOKE.invoke }) |marker| {
                var k: usize = 2;
                while (k < marker.len) : (k += 1) if (std.mem.endsWith(u8, buf, marker[0..k])) return true;
            }
            return false;
        }
    }.call;

    const refToolTail = struct {
        fn call(buf: []const u8) bool {
            const tail_prefixes = [_][]const u8{
                "<",       "<t",       "<to",        "<too",  "<tool",
                "<f",      "<fu",      "<fun",       "<func", "<funct",
                "<functi", "<functio", "<function",  "<\xef", "<\xef\xbd",
                "<｜",
                "<｜D",
                "<｜DS",
                "<｜DSM",
                "<｜DSML",
                "<｜DSML\xef",
                "<｜DSML\xef\xbd",
                "</",      "</\xef",   "</\xef\xbd",
                "</｜",
                "</｜D",
                "</｜DS",
                "</｜DSM",
                "</｜DSML",
                "</｜DSML\xef",
                "</｜DSML\xef\xbd",
            };
            for (tail_prefixes) |p| if (std.mem.endsWith(u8, buf, p)) return true;
            return false;
        }
    }.call;

    // Exhaustively test every prefix (0..full+1) of every marker + noise suffixes + UTF-8.
    const roots = [_][]const u8{
        "<think>x",
        "</think>x",
        "<|channel>thoughts",
        "<channel|>x",
        "<tool_call>",
        "<toolkit>",
        "<function=foo>",
        "<function_calls>x",
        "<invoke name=\"a\">",
        "<｜DSML｜invoke>",
        "</｜DSML｜invoke>",
        "plain prose without angle brackets 你好🚀",
        "a < b and c > d",
    };
    for (roots) |root| {
        for (0..root.len + 1) |n| {
            const s = root[0..n];
            for ([_]Reading{ .text, .token, .call_token, .dsml }) |r| {
                try testing.expectEqual(refEndsPartialThinkOpen(r, s), endsWithPartialThinkOpen(r, s));
            }
            try testing.expectEqual(refInvokeTail(s), hooks.invokeTailHolds(s));
            try testing.expectEqual(refToolTail(s) or refInvokeTail(s), hooks.toolOrInvokeTailHolds(s));
        }
    }

    // ContentStream.arrive chunk-splitting parity across prose, embedded <think>/<channel>, and split tails.
    const a = testing.allocator;
    const streams = [_][]const u8{
        "plain prose only with utf8 你好🚀",
        "before<think>inner</think>after",
        "<|channel>thought\nplan<channel|>answer",
        "prose <|channel>thoughts stay literal and <think>ok</think> done",
        "<|channel>hello world",
    };
    for (streams) |full| {
        // Whole arrival vs 1-byte arrival must produce identical ready/deliver sequence.
        var whole: ContentStream = .{ .reading = .text };
        defer whole.deinit(a);
        try whole.arrive(a, full);
        try whole.flushPartial(a);

        var split: ContentStream = .{ .reading = .text };
        defer split.deinit(a);
        for (0..full.len) |i| try split.arrive(a, full[i .. i + 1]);
        try split.flushPartial(a);

        const drain = struct {
            fn call(alloc: std.mem.Allocator, cs: *ContentStream) ![]u8 {
                var out = std.ArrayList(u8).empty;
                errdefer out.deinit(alloc);
                var armed = false;
                while (try cs.ready(alloc, armed, true)) |r| switch (r) {
                    .opens => |op| {
                        try out.appendSlice(alloc, try cs.finish(alloc, true));
                        try out.appendSlice(alloc, "[OPEN:");
                        try out.appendSlice(alloc, op);
                        try out.append(alloc, ':');
                        try out.appendSlice(alloc, cs.takeWaiting().bytes);
                        try out.append(alloc, ']');
                        return out.toOwnedSlice(alloc);
                    },
                    .step => |st| {
                        armed = st.step == .marker and std.mem.eql(u8, st.text, "<|channel>");
                        if (st.step == .send) try out.appendSlice(alloc, st.step.send);
                    },
                };
                try out.appendSlice(alloc, try cs.finish(alloc, true));
                return out.toOwnedSlice(alloc);
            }
        }.call;

        const out_whole = try drain(a, &whole);
        defer a.free(out_whole);
        const out_split = try drain(a, &split);
        defer a.free(out_split);
        try testing.expectEqualStrings(out_whole, out_split);
    }
}

test "C5 parity: ThinkScan rejects <toolkit>/<toolbar> false-latch, tracks last_attr_opener, and matches streamThinkGate2" {
    const a = testing.allocator;

    // 1. <toolkit> / <toolbar> inside long reasoning must NOT latch saw_tool_marker or cause O(N^2) scan spans.
    {
        var scan: ThinkScan = .{ .reading = .text };
        var buf = std.ArrayList(u8).empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "<think>Discussing <toolkit> and <toolbar> widgets. ");
        _ = streamThinkGateScan(buf.items, true, false, false, &scan);
        try testing.expect(!scan.saw_tool_marker);

        var max_span: usize = 0;
        for (0..500) |_| {
            try buf.appendSlice(a, "more reasoning tokens here ");
            const got = streamThinkGateScan(buf.items, true, false, false, &scan);
            try testing.expectEqual(StreamThinkGate.hold_thinking, got);
            max_span = @max(max_span, scan.last_scan_span);
        }
        try testing.expect(!scan.saw_tool_marker);
        try testing.expect(max_span <= 64);

        try buf.appendSlice(a, "</think>final answer");
        try testing.expectEqual(StreamThinkGate.split_think, streamThinkGateScan(buf.items, true, false, false, &scan));
    }

    // 2. Prefix-by-prefix differential parity vs fresh streamThinkGate2 across tricky tool markers:
    //    - split <tool + _call> vs <tool + kit>
    //    - <function ... name= arriving >16B and <256B later vs >256B later
    //    - <invoke ... name= wrapping </think>
    const corpus = [_][]const u8{
        "<think>mention <toolkit> then </think>ok",
        "<think>split <tool_call>{\"a\":\"</think>\"}</tool_call></think>ok",
        "<think>attr <function foo bar baz qux 01234567890123456789 name=\"run\"> </think></function></think>ok",
        "<think>attr <invoke alpha beta gamma 01234567890123456789 name=\"run\"> </think></invoke></think>ok",
        "<think>plain <function no_attr_here>0123456789abcdef0123456789abcdef</think>ok",
    };
    for (corpus) |text| {
        for ([_]Reading{ .text, .token, .call_token }) |reading| {
            var scan: ThinkScan = .{ .reading = reading };
            for (1..text.len + 1) |n| {
                const prefix = text[0..n];
                const got = streamThinkGateScan(prefix, true, false, false, &scan);
                const want = streamThinkGate2(reading, prefix, true, false, false);
                try testing.expectEqual(want, got);
            }
        }
    }
}

test "C4 parity: MarkupCut incremental sendable, thoughtSendable, and thoughtClose match stateless scans byte-by-byte" {
    const a = testing.allocator;

    const corpus = [_][]const u8{
        "plain reasoning without any tags or backticks 你好🚀",
        "prose `unpaired backtick with many words 0123456789abcdef0123456789abcdef` then settled",
        "prose `<tool_call>` settled after trailing backtick!",
        "prose `<tool_call> still open\nnow newline closes span",
        "prose <function=run><parameter=x>hello</parameter></function> tail",
        "prose <function foo> not a call and keeps flowing",
        "prose <invoke name=\"f\"><parameter name=\"a\">v</parameter></invoke>",
        "prose <tool> {\"name\":\"x\"}</tool>",
        "prose <tool_write>{\"path\":\"a\"}</tool_write>",
        "prose `</think>` quoted close then more prose then </think>after",
        "prose `</think> unclosed span\n</think>after",
        "quote <tool_call> here now</think>answer",
        "channel thought body <channel|>after",
    };

    for (corpus) |full| {
        for ([_]Reading{ .text, .token, .call_token }) |reading| {
            // 1. Interleaved thoughtClose + thoughtSendable (mirrors ReplyStream.stepUngated) vs fresh MarkupCut.
            var inc_t: think_tags.MarkupCut = .{ .on = true };
            for (1..full.len + 1) |n| {
                const prefix = full[0..n];
                // Feed slightly shorter slice to thoughtSendable (simulating openThoughtFlush holding partial closer)
                const send_slice = prefix[0..n -| 2];
                for ([_]think_tags.ThoughtStyle{ .any, .think, .channel }) |style| {
                    var fresh_close: think_tags.MarkupCut = .{ .on = true };
                    const want_close = fresh_close.thoughtClose(reading, prefix, false, style);
                    const got_close = inc_t.thoughtClose(reading, prefix, false, style);
                    try testing.expectEqual(want_close, got_close);
                }
                var fresh_send: think_tags.MarkupCut = .{ .on = true };
                const want_send = fresh_send.thoughtSendable(reading, send_slice);
                const got_send = inc_t.thoughtSendable(reading, send_slice);
                try testing.expectEqual(want_send, got_send);
            }
            // End-of-reply (`over = true`) must also match fresh.
            var fresh_end: think_tags.MarkupCut = .{ .on = true };
            try testing.expectEqual(fresh_end.thoughtClose(reading, full, true, .any), inc_t.thoughtClose(reading, full, true, .any));

            // 2. Content sendable prefix-by-prefix vs fresh MarkupCut (stopping once cut latches).
            var inc_c: think_tags.MarkupCut = .{ .on = true };
            var ref_cut = false;
            for (1..full.len + 1) |n| {
                const prefix = full[0..n];
                var fresh_c: think_tags.MarkupCut = .{ .on = true, .cut = ref_cut };
                const want = fresh_c.sendable(reading, prefix);
                ref_cut = fresh_c.cut;
                const got = inc_c.sendable(reading, prefix);
                try testing.expectEqual(want, got);
                try testing.expectEqual(ref_cut, inc_c.cut);
            }
        }
    }

    // 3. Buffer consume/shift/shrink parity (same-length replacement at interior offsets + repetitive shift/refill).
    {
        var inc: think_tags.MarkupCut = .{ .on = true };
        var buf = std.ArrayList(u8).empty;
        defer buf.deinit(a);
        const steps = [_][]const u8{
            "hello world",
            "hello world",
            "<tool_call>{\"name\":\"a\"}",
            "short",
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
            "0123456789abcdef<tool_call>789abcdef0123456789abcdef0123456789abcdef012345",
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
            "0123456789abcdef</think>89abcdef0123456789abcdef0123456789abcdef0123456789",
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
            "0123456789abcdef0123456789abcdef0123456789abcdef<tool_call>789abcdef012345",
            "0123456789abcdef0123456789<tool_call>6789abcdef0123456789abcdef0123456789",
            // Repetitive text after consumption (`thoughtSendable > 0`) refilled with longer buffer carrying interior markup.
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "aaaaaaaaaaaaaaaaaaaaaaaa<tool_call>aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "aaaaaaaaaaaaaaaaaaaaaaaa</think>aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        };
        for (steps) |s| {
            buf.clearRetainingCapacity();
            try buf.appendSlice(a, s);
            var fresh: think_tags.MarkupCut = .{ .on = true };
            try testing.expectEqual(fresh.thoughtSendable(.text, buf.items), inc.thoughtSendable(.text, buf.items));
            try testing.expectEqual(fresh.thoughtClose(.text, buf.items, false, .any), inc.thoughtClose(.text, buf.items, false, .any));
        }
    }

    // 4. Regression: `<invoke` with `name=` arriving past `last_trigger_pos + 16` (quoted & unquoted split).
    {
        const chunk_cases = [_][2][]const u8{
            .{ "hi <invoke x=\"<parameter \"01234567890123456789 ", "name=\"f\"" },
            .{ "hi <invoke x=\"<parameter \"01234567890123456789 name=", "f" },
        };
        for (chunk_cases) |cc| {
            var buf = std.ArrayList(u8).empty;
            defer buf.deinit(a);
            try buf.appendSlice(a, cc[0]);

            var inc_s: think_tags.MarkupCut = .{ .on = true };
            var inc_t: think_tags.MarkupCut = .{ .on = true };
            var fresh1: think_tags.MarkupCut = .{ .on = true };
            try testing.expectEqual(fresh1.sendable(.text, buf.items), inc_s.sendable(.text, buf.items));
            try testing.expectEqual(fresh1.cut, inc_s.cut);
            var fresh1_t: think_tags.MarkupCut = .{ .on = true };
            try testing.expectEqual(fresh1_t.thoughtSendable(.text, buf.items), inc_t.thoughtSendable(.text, buf.items));

            try buf.appendSlice(a, cc[1]);
            var fresh2: think_tags.MarkupCut = .{ .on = true };
            const want2 = fresh2.sendable(.text, buf.items);
            const got2 = inc_s.sendable(.text, buf.items);
            try testing.expectEqual(@as(usize, 2), want2);
            try testing.expectEqual(want2, got2);
            try testing.expect(inc_s.cut);
            var fresh2_t: think_tags.MarkupCut = .{ .on = true };
            try testing.expectEqual(fresh2_t.thoughtSendable(.text, buf.items), inc_t.thoughtSendable(.text, buf.items));
        }
    }
}

test "reasoningWithinBudget strips trailing synthetic U+FFFD from Tekken mid-codepoint cut and keeps real U+FFFD" {
    const a = testing.allocator;
    const tekken_mod = @import("text/tokenizer_tekken.zig");
    const json = try std.fmt.allocPrint(
        a,
        "{{\"config\":{{\"version\":\"v15\",\"default_vocab_size\":8,\"default_num_special_tokens\":1,\"pattern\":{f}}},\"special_tokens\":[{{\"rank\":0,\"token_str\":\"<unk>\",\"is_control\":true}}],\"vocab\":[{{\"rank\":0,\"token_bytes\":\"aA==\"}},{{\"rank\":1,\"token_bytes\":\"ww==\"}},{{\"rank\":2,\"token_bytes\":\"qQ==\"}},{{\"rank\":3,\"token_bytes\":\"7w==\"}},{{\"rank\":4,\"token_bytes\":\"vw==\"}},{{\"rank\":5,\"token_bytes\":\"vQ==\"}},{{\"rank\":6,\"token_bytes\":\"77+9\"}}]}}",
        .{std.json.fmt(tekken_mod.pattern, .{})},
    );
    defer a.free(json);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena.allocator(), &.{});
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    tok.tekken = try tekken_mod.parse(a, json);
    defer if (tok.tekken) |*tk| {
        tk.deinit();
        tok.tekken = null;
    };

    // "hé" = [0x68, 0xC3, 0xA9] -> 3 tokens; cutting at 2 tokens leaves dangling 0xC3 which Tekken decodes as U+FFFD.
    const synth = try think_tags.reasoningWithinBudget(a, &tok, "h\xc3\xa9", 2);
    defer if (synth.owned) a.free(synth.text);
    try testing.expect(synth.truncated);
    try testing.expectEqualStrings("h", synth.text);

    // Real U+FFFD in the input followed by another token must be preserved when cut right after U+FFFD.
    // Note: without the 2-byte merge 0xEF+0xBF in this minimal vocab, U+FFFD encodes as 3 byte tokens [0xEF, 0xBF, 0xBD].
    // Test with budget 4 so we cut cleanly after the real U+FFFD token sequence before trailing "h".
    const real = try think_tags.reasoningWithinBudget(a, &tok, "h\u{fffd}h", 4);
    defer if (real.owned) a.free(real.text);
    try testing.expect(real.truncated);
    try testing.expectEqualStrings("h\u{fffd}", real.text);
}

test "MarkupCut: streaming prose mentioning [TOOL_CALLS] emits full reply without truncation" {
    const prose = "The token is [TOOL_CALLS] abcdefghijklmnopqrstuvwxyzabcdefghijklmn in prose.";
    var cut: think_tags.MarkupCut = .{ .on = true };
    var sent: usize = 0;
    for (1..prose.len + 1) |end| {
        sent += cut.sendable(.text, prose[sent..end]);
        try testing.expect(!cut.cut);
    }
    try testing.expectEqual(prose.len, sent);

    const call = "[TOOL_CALLS]lookup[ARGS]{}";
    for (1..call.len + 1) |end| {
        try testing.expectEqual(0, cut.sendable(.text, call[0..end]));
        try testing.expectEqual(end >= "[TOOL_CALLS]lookup[ARGS]".len, cut.cut);
    }
}

test "MarkupCut: streaming open thought mentioning [TOOL_CALLS] does not freeze cached_cut_ret" {
    var cut: think_tags.MarkupCut = .{ .on = true };
    const prose = "[TOOL_CALLS] in prose";
    try testing.expectEqual(0, cut.thoughtSendable(.text, "[TOOL_CALLS]"));
    try testing.expectEqual(prose.len, cut.thoughtSendable(.text, prose));

    const prefix = "[TOOL_CALLS] `abcdefghijklmnopqrstuvwxyzabcdefghijklmn";
    const after_bt = prefix ++ " in prose";
    var inc: think_tags.MarkupCut = .{ .on = true };
    var fresh: think_tags.MarkupCut = .{ .on = true };
    try testing.expectEqual(0, inc.thoughtSendable(.text, prefix));
    try testing.expectEqual(fresh.thoughtSendable(.text, after_bt), inc.thoughtSendable(.text, after_bt));
}

test "MarkupCut: streaming backtick-quoted or post-newline [TOOL_CALLS] prose never freezes" {
    const cases = [_][]const u8{
        "Use `[TOOL_CALLS]` in prose.",
        "Look at `[TOOL_CALLS] foo` in prose.",
        "`[TOOL_CALLS]\nfoo bar baz",
    };
    for (cases) |sample| {
        var cut: think_tags.MarkupCut = .{ .on = true };
        var sent: usize = 0;
        for (1..sample.len + 1) |end| {
            sent += cut.sendable(.text, sample[sent..end]);
            try testing.expect(!cut.cut);
        }
        try testing.expectEqual(sample.len, sent);

        var tcut: think_tags.MarkupCut = .{ .on = true };
        var tsent: usize = 0;
        for (1..sample.len + 1) |end| {
            tsent += tcut.thoughtSendable(.text, sample[tsent..end]);
            try testing.expect(!tcut.cut);
        }
        try testing.expectEqual(sample.len, tsent);
    }
}

test "repro: ThinkScan diverges from streamThinkGate2 when chunk has think tags before unresolved code span" {
    // Chunk 1 carries a complete `<think>...</think>` followed >16B later by an unclosed backtick span
    // containing `<think>`; chunk 2 grows while still unresolved; chunk 3 closes the backtick.
    const c1 = "<think>secret</think>0123456789abcdefghij`inside <think> still open";
    const c2 = c1 ++ " more text inside backtick 0123456789abcdefghij";
    const c3 = c2 ++ "` done";

    var scan: ThinkScan = .{ .reading = .text };
    try testing.expectEqual(streamThinkGate2(.text, c1, false, false, false), streamThinkGateScan(c1, false, false, false, &scan));
    try testing.expectEqual(streamThinkGate2(.text, c2, false, false, false), streamThinkGateScan(c2, false, false, false, &scan));
    const final_ref = streamThinkGate2(.text, c3, false, false, false);
    const final_inc = streamThinkGateScan(c3, false, false, false, &scan);
    try testing.expectEqual(StreamThinkGate.split_think, final_ref);
    try testing.expectEqual(final_ref, final_inc);
}

test "repro: ThinkScan.scanCallMarkers latches <function_calls> and 512B <invoke name=> window" {
    // Inside initial thought, `</think>` inside `<function_calls>` payload MUST hold (never split_think).
    const fc_inside = "plan <function_calls><invoke name=\"bash\"><parameter name=\"cmd\">echo '</think>'</parameter></invoke></function_calls> done";
    const fc_close_end = std.mem.indexOf(u8, fc_inside, "</think>").? + "</think>".len;
    {
        var scan: ThinkScan = .{ .reading = .text };
        for (1..fc_inside.len + 1) |end| {
            const p = fc_inside[0..end];
            const got = streamThinkGateScan(p, true, false, true, &scan);
            try testing.expectEqual(streamThinkGate2(.text, p, true, false, true), got);
            if (end >= fc_close_end) try testing.expectEqual(StreamThinkGate.hold_thinking, got);
        }
    }

    // `<invoke` with a 260B attribute before `name="bash"` (past 256B, within 512B `invokeReadsAsCall` window).
    const pad: [260]u8 = @splat('a');
    const inv_inside = "plan <invoke id=\"" ++ pad ++ "\" name=\"bash\"><parameter name=\"cmd\">echo '</think>'</parameter></invoke> done";
    const inv_close_end = std.mem.indexOf(u8, inv_inside, "</think>").? + "</think>".len;
    {
        var scan: ThinkScan = .{ .reading = .text };
        for (1..inv_inside.len + 1) |end| {
            const p = inv_inside[0..end];
            const got = streamThinkGateScan(p, true, false, true, &scan);
            try testing.expectEqual(streamThinkGate2(.text, p, true, false, true), got);
            if (end >= inv_close_end) try testing.expectEqual(StreamThinkGate.hold_thinking, got);
        }
    }
}

test "repro: truncated attribute <tool_call name=...> preserves attr_name and does not steal JSON name param" {
    const tag_dispatch = @import("tool_calls/tag_dispatch.zig");
    const a = testing.allocator;

    const c1 = "<tool_call name=\"create_user\">{\"name\":\"Alice\",\"bio\":\"truncated";
    var open1: ?[]u8 = null;
    defer if (open1) |o| a.free(o);
    const res1 = (try tag_dispatch.parseToolCallsOpen(.text, a, c1, null, &open1, .{})).?;
    defer {
        for (res1) |tc| {
            a.free(tc.name);
            a.free(tc.arguments);
        }
        a.free(res1);
    }
    try testing.expectEqual(@as(usize, 1), res1.len);
    try testing.expectEqualStrings("create_user", res1[0].name);
    try testing.expectEqualStrings("{}", res1[0].arguments);

    const c2 = "<tool_call name=\"write_file\">{\"path\":\"a.zig\",\"content\":\"truncated";
    var open2: ?[]u8 = null;
    defer if (open2) |o| a.free(o);
    const res2 = (try tag_dispatch.parseToolCallsOpen(.text, a, c2, null, &open2, .{})).?;
    defer {
        for (res2) |tc| {
            a.free(tc.name);
            a.free(tc.arguments);
        }
        a.free(res2);
    }
    try testing.expectEqual(@as(usize, 1), res2.len);
    try testing.expectEqualStrings("write_file", res2[0].name);
    try testing.expectEqualStrings("{}", res2[0].arguments);

    // Bare attribute opener without a started JSON object key (empty body, lone `{`, or prose) must not fabricate a call.
    for ([_][]const u8{
        "Let me check.\n<tool name=\"get_weather\">",
        "Let me check.\n<tool name=\"get_weather\">{",
        "The <tool name=\"get_weather\"> attribute is described below.",
    }) |non_call| {
        var open_n: ?[]u8 = null;
        defer if (open_n) |o| a.free(o);
        const res_n = try tag_dispatch.parseToolCallsOpen(.text, a, non_call, null, &open_n, .{});
        try testing.expect(res_n == null);
    }
}

test "repro: a1-truncated-escaped-name unescapes JSON tool names in tagged and bare truncated calls" {
    const tag_dispatch = @import("tool_calls/tag_dispatch.zig");
    const a = testing.allocator;

    const complete = "<tool_call>{\"name\":\"r\\u0065ad\",\"arguments\":{\"path\":\"a.zig\"}}</tool_call>";
    const trunc_tagged = "<tool_call>{\"name\":\"r\\u0065ad\",\"arguments\":{\"path\":\"unfin";
    const trunc_bare = "{\"name\":\"r\\u0065ad\",\"arguments\":{\"path\":\"unfin";

    var open_c: ?[]u8 = null;
    defer if (open_c) |o| a.free(o);
    const rc = (try tag_dispatch.parseToolCallsOpen(.text, a, complete, null, &open_c, .{})).?;
    defer {
        for (rc) |tc| {
            a.free(tc.name);
            a.free(tc.arguments);
        }
        a.free(rc);
    }
    try testing.expectEqualStrings("read", rc[0].name);

    var open_t: ?[]u8 = null;
    defer if (open_t) |o| a.free(o);
    const rt = (try tag_dispatch.parseToolCallsOpen(.text, a, trunc_tagged, null, &open_t, .{})).?;
    defer {
        for (rt) |tc| {
            a.free(tc.name);
            a.free(tc.arguments);
        }
        a.free(rt);
    }
    try testing.expectEqualStrings("read", rt[0].name);

    var open_b: ?[]u8 = null;
    defer if (open_b) |o| a.free(o);
    const rb = try tag_dispatch.parseToolCallsOpen(.text, a, trunc_bare, null, &open_b, .{});
    try testing.expect(rb == null);
    try testing.expect(open_b != null);
    try testing.expectEqualStrings("read", open_b.?);
}
